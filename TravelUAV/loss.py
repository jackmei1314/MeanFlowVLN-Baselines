# Copyright (c) OpenMMLab. All rights reserved.
import functools
from typing import Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from utils.box_ops import generalized_box_iou,box_cxcywh_to_xyxy

class RotatedDetectionLoss(nn.Module):
    """
    旋转目标检测的损失函数
    """
    def __init__(self, num_classes, matcher, eos_coef=0.1):
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.eos_coef = eos_coef  # 背景类别权重

        self.cost_class = self.matcher.cost_class
        self.cost_bbox = self.matcher.cost_bbox
        self.cost_giou = self.matcher.cost_giou
        self.cost_angle = self.matcher.cost_angle
        assert self.cost_class != 0 or self.cost_bbox != 0 or self.cost_giou != 0, "all costs cant be 0"

        
        # 分类损失权重
        empty_weight = torch.ones(num_classes)
        empty_weight[-1] = eos_coef  # 假设最后一个类别是背景
        self.register_buffer('empty_weight', empty_weight)
        
    def forward(self, bbox_ouput, targets):
        """
        Args:
            pred_logits: [batch_size, num_queries, num_classes]
            pred_boxes: [batch_size, num_queries, 5] (cx, cy, w, h, θ)
            targets: List[dict] (每个dict包含 'labels' 和 'boxes' 键)
        Returns:
            dict: 包含各项损失的字典
        """
        # 匈牙利匹配
        indices = self.matcher(bbox_ouput, targets)
        pred_logits,pred_boxes,pred_angles = bbox_ouput['pred_logits'],bbox_ouput['pred_boxes'],bbox_ouput['pred_angle']
    
        
        # 边界框损失 (L1 + GIoU)
        loss_bbox = 0
        loss_giou = 0
        loss_angle = 0

         # 分类损失 (focal loss)
        target_classes = torch.full(pred_logits.shape[:2], self.num_classes - 1, 
                                  dtype=torch.int64, device=pred_logits.device)
        
        for batch_idx, (pred_idx, target_idx) in enumerate(indices):
            pred_box = pred_boxes[batch_idx, pred_idx]
            target_box = targets[batch_idx]["boxes"][target_idx]

            # cls loss
            target_classes[batch_idx, pred_idx] = targets[batch_idx]["labels"][target_idx]

            # L1损失
            loss_bbox += F.l1_loss(pred_box, target_box, reduction='sum')
                        
            # GIoU损失
            # print(pred_box.shape,target_box.shape)
            giou = generalized_box_iou(box_cxcywh_to_xyxy(pred_box), box_cxcywh_to_xyxy(target_box))
            # print('giou:',giou.diag())
            loss_giou += (1 - giou.diag()).sum()

             # angle 损失
            pred_angle = pred_angles[batch_idx, pred_idx]
            target_angle = targets[batch_idx]["rotate_angle"][target_idx]
            # 角度损失 (考虑周期性)
            angle_diff = torch.abs(pred_angle - target_angle)
            angle_diff = torch.minimum(angle_diff, 2 * torch.pi - angle_diff)
            loss_angle += angle_diff.sum()
            
        
        # print(src_logits, target_classes)
        loss_class = F.cross_entropy(pred_logits.transpose(1, 2), target_classes, 
                                    weight=self.empty_weight.to(pred_logits.device))
        
        num_boxes = sum(len(t["boxes"]) for t in targets)
        num_boxes = torch.as_tensor(num_boxes, dtype=torch.float, 
                                   device=pred_logits.device)
        
       
        # 归一化损失
        loss_bbox = loss_bbox / num_boxes
        loss_giou = loss_giou / num_boxes
        loss_angle = loss_angle / num_boxes
        
        # print('loss_class:',loss_class)
        # print('loss_bbox:',loss_bbox)
        # print('loss_giou:',loss_giou)
        # print('loss_angle:',loss_angle)

        return {
            "loss_class": loss_class,
            "loss_bbox": loss_bbox,
            "loss_giou": loss_giou,
            "loss_angle": loss_angle,
            "total_loss": self.cost_bbox * loss_bbox + self.cost_class * loss_class + self.cost_giou * loss_giou + self.cost_angle * loss_angle
        }
    
class MultiTaskLoss(nn.Module):
    def __init__(self, task_num=3):
        super(MultiTaskLoss, self).__init__()
        self.task_num = task_num
        self.log_vars = nn.Parameter(torch.zeros((task_num)))

    def forward(self, loss1, loss2, loss3):
        precision1 = torch.exp(-self.log_vars[0])
        total_loss = torch.sum(precision1 * loss1 + self.log_vars[0], -1)

        precision2 = torch.exp(-self.log_vars[1])
        total_loss += torch.sum(precision2 * loss2 + self.log_vars[1], -1)

        # precision3 = torch.exp(-self.log_vars[1])
        # total_loss += torch.sum(precision3 * loss3 + self.log_vars[2], -1)

        return total_loss
    
class MultiTaskLossWrapper(nn.Module):
    def __init__(self, task_num, model):
        super(MultiTaskLossWrapper, self).__init__()
        self.model = model
        self.task_num = task_num
        self.log_vars = nn.Parameter(torch.zeros((task_num)))

    def forward(self, input, targets):

        outputs = self.model(input)

        precision1 = torch.exp(-self.log_vars[0])
        loss = torch.sum(precision1 * (targets[0] - outputs[0]) ** 2. + self.log_vars[0], -1)

        precision2 = torch.exp(-self.log_vars[1])
        loss += torch.sum(precision2 * (targets[1] - outputs[1]) ** 2. + self.log_vars[1], -1)

        loss = torch.mean(loss)

        return loss, self.log_vars.data.tolist()

class MultiLossLayer(nn.Module):
    def __init__(self, loss_list):
        super(MultiLossLayer, self).__init__()
        self._loss_list = loss_list
        self._sigmas_sq = nn.ParameterList([nn.Parameter(torch.rand(1) * 0.8 + 0.2) for _ in range(len(loss_list))])

    def forward(self):
        loss = 0
        for i in range(len(self._loss_list)):
            factor = 1.0 / (2.0 * self._sigmas_sq[i])
            loss += factor * self._loss_list[i] + torch.log(self._sigmas_sq[i])
        return loss
    

def reduce_loss(loss: Tensor, reduction: str) -> Tensor:
    """Reduce loss as specified.

    Args:
        loss (Tensor): Elementwise loss tensor.
        reduction (str): Options are "none", "mean" and "sum".

    Return:
        Tensor: Reduced loss tensor.
    """
    reduction_enum = F._Reduction.get_enum(reduction)
    # none: 0, elementwise_mean:1, sum: 2
    if reduction_enum == 0:
        return loss
    elif reduction_enum == 1:
        return loss.mean()
    elif reduction_enum == 2:
        return loss.sum()


def weight_reduce_loss(loss: Tensor,
                       weight: Optional[Tensor] = None,
                       reduction: str = 'mean',
                       avg_factor: Optional[float] = None) -> Tensor:
    """Apply element-wise weight and reduce loss.

    Args:
        loss (Tensor): Element-wise loss.
        weight (Optional[Tensor], optional): Element-wise weights.
            Defaults to None.
        reduction (str, optional): Same as built-in losses of PyTorch.
            Defaults to 'mean'.
        avg_factor (Optional[float], optional): Average factor when
            computing the mean of losses. Defaults to None.

    Returns:
        Tensor: Processed loss values.
    """
    # if weight is specified, apply element-wise weight
    if weight is not None:
        loss = loss * weight

    # if avg_factor is not specified, just reduce the loss
    if avg_factor is None:
        loss = reduce_loss(loss, reduction)
    else:
        # if reduction is mean, then average the loss by avg_factor
        if reduction == 'mean':
            # Avoid causing ZeroDivisionError when avg_factor is 0.0,
            # i.e., all labels of an image belong to ignore index.
            eps = torch.finfo(torch.float32).eps
            loss = loss.sum() / (avg_factor + eps)
        # if reduction is 'none', then do nothing, otherwise raise an error
        elif reduction != 'none':
            raise ValueError('avg_factor can not be used with reduction="sum"')
    return loss


def weighted_loss(loss_func):
    """Create a weighted version of a given loss function.

    To use this decorator, the loss function must have the signature like
    `loss_func(pred, target, **kwargs)`. The function only needs to compute
    element-wise loss without any reduction. This decorator will add weight
    and reduction arguments to the function. The decorated function will have
    the signature like `loss_func(pred, target, weight=None, reduction='mean',
    avg_factor=None, **kwargs)`.

    :Example:

    >>> import torch
    >>> @weighted_loss
    >>> def l1_loss(pred, target):
    >>>     return (pred - target).abs()

    >>> pred = torch.Tensor([0, 2, 3])
    >>> target = torch.Tensor([1, 1, 1])
    >>> weight = torch.Tensor([1, 0, 1])

    >>> l1_loss(pred, target)
    tensor(1.3333)
    >>> l1_loss(pred, target, weight)
    tensor(1.)
    >>> l1_loss(pred, target, reduction='none')
    tensor([1., 1., 2.])
    >>> l1_loss(pred, target, weight, avg_factor=2)
    tensor(1.5000)
    """

    @functools.wraps(loss_func)
    def wrapper(pred: Tensor,
                target: Tensor,
                weight: Optional[Tensor] = None,
                reduction: str = 'mean',
                avg_factor: Optional[int] = None,
                **kwargs) -> Tensor:
        """
        Args:
            pred (Tensor): The prediction.
            target (Tensor): Target bboxes.
            weight (Optional[Tensor], optional): The weight of loss for each
                prediction. Defaults to None.
            reduction (str, optional): Options are "none", "mean" and "sum".
                Defaults to 'mean'.
            avg_factor (Optional[int], optional): Average factor that is used
                to average the loss. Defaults to None.

        Returns:
            Tensor: Loss tensor.
        """
        # get element-wise loss
        loss = loss_func(pred, target, **kwargs)
        loss = weight_reduce_loss(loss, weight, reduction, avg_factor)
        return loss

    return wrapper


@weighted_loss
def smooth_l1_loss(pred: Tensor, target: Tensor, beta: float = 1.0) -> Tensor:
    """Smooth L1 loss.

    Args:
        pred (Tensor): The prediction.
        target (Tensor): The learning target of the prediction.
        beta (float, optional): The threshold in the piecewise function.
            Defaults to 1.0.

    Returns:
        Tensor: Calculated loss
    """
    assert beta > 0
    if target.numel() == 0:
        return pred.sum() * 0

    assert pred.size() == target.size()
    diff = torch.abs(pred - target)
    loss = torch.where(diff < beta, 0.5 * diff * diff / beta,
                       diff - 0.5 * beta)
    return loss


@weighted_loss
def l1_loss(pred: Tensor, target: Tensor) -> Tensor:
    """L1 loss.

    Args:
        pred (Tensor): The prediction.
        target (Tensor): The learning target of the prediction.

    Returns:
        Tensor: Calculated loss
    """
    if target.numel() == 0:
        return pred.sum() * 0

    assert pred.size() == target.size()
    loss = torch.abs(pred - target)
    return loss


class SmoothL1Loss(nn.Module):
    """Smooth L1 loss.

    Args:
        beta (float, optional): The threshold in the piecewise function.
            Defaults to 1.0.
        reduction (str, optional): The method to reduce the loss.
            Options are "none", "mean" and "sum". Defaults to "mean".
        loss_weight (float, optional): The weight of loss.
    """

    def __init__(self,
                 beta: float = 1.0,
                 reduction: str = 'mean',
                 loss_weight: float = 1.0) -> None:
        super().__init__()
        self.beta = beta
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self,
                pred: Tensor,
                target: Tensor,
                weight: Optional[Tensor] = None,
                avg_factor: Optional[int] = None,
                reduction_override: Optional[str] = None,
                **kwargs) -> Tensor:
        """Forward function.

        Args:
            pred (Tensor): The prediction.
            target (Tensor): The learning target of the prediction.
            weight (Tensor, optional): The weight of loss for each
                prediction. Defaults to None.
            avg_factor (int, optional): Average factor that is used to average
                the loss. Defaults to None.
            reduction_override (str, optional): The reduction method used to
                override the original reduction method of the loss.
                Defaults to None.

        Returns:
            Tensor: Calculated loss
        """
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        loss_bbox = self.loss_weight * smooth_l1_loss(
            pred,
            target,
            weight,
            beta=self.beta,
            reduction=reduction,
            avg_factor=avg_factor,
            **kwargs)
        return loss_bbox


class L1Loss(nn.Module):
    """L1 loss.

    Args:
        reduction (str, optional): The method to reduce the loss.
            Options are "none", "mean" and "sum".
        loss_weight (float, optional): The weight of loss.
    """

    def __init__(self,
                 reduction: str = 'mean',
                 loss_weight: float = 1.0) -> None:
        super().__init__()
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self,
                pred: Tensor,
                target: Tensor,
                weight: Optional[Tensor] = None,
                avg_factor: Optional[int] = None,
                reduction_override: Optional[str] = None) -> Tensor:
        """Forward function.

        Args:
            pred (Tensor): The prediction.
            target (Tensor): The learning target of the prediction.
            weight (Tensor, optional): The weight of loss for each
                prediction. Defaults to None.
            avg_factor (int, optional): Average factor that is used to average
                the loss. Defaults to None.
            reduction_override (str, optional): The reduction method used to
                override the original reduction method of the loss.
                Defaults to None.

        Returns:
            Tensor: Calculated loss
        """
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        loss_bbox = self.loss_weight * l1_loss(
            pred, target, weight, reduction=reduction, avg_factor=avg_factor)
        return loss_bbox


# -------------------------------------------------------------------------------------- #
# iou loss
# -------------------------------------------------------------------------------------- #
# @weighted_loss
# def giou_loss(pred: Tensor, target: Tensor, eps: float = 1e-7) -> Tensor:
#     r"""`Generalized Intersection over Union: A Metric and A Loss for Bounding
#     Box Regression <https://arxiv.org/abs/1902.09630>`_.

#     Args:
#         pred (Tensor): Predicted bboxes of format (x1, y1, x2, y2),
#             shape (n, 4).
#         target (Tensor): Corresponding gt bboxes, shape (n, 4).
#         eps (float): Epsilon to avoid log(0).

#     Return:
#         Tensor: Loss tensor.
#     """
#     gious = bbox_overlaps(pred, target, mode='giou', is_aligned=True, eps=eps)
#     loss = 1 - gious
#     return loss

# @weighted_loss
# def siou_loss(pred: Tensor, target: Tensor, eps: float = 1e-7) -> Tensor:
#     sious = bbox_overlaps(pred, target, mode='giou', is_aligned=True, eps=eps)
#     return sious


# class GIoULoss(nn.Module):
#     r"""`Generalized Intersection over Union: A Metric and A Loss for Bounding
#     Box Regression <https://arxiv.org/abs/1902.09630>`_.

#     Args:
#         eps (float): Epsilon to avoid log(0).
#         reduction (str): Options are "none", "mean" and "sum".
#         loss_weight (float): Weight of loss.
#     """

#     def __init__(self,
#                  eps: float = 1e-6,
#                  reduction: str = 'mean',
#                  loss_weight: float = 1.0) -> None:
#         super().__init__()
#         self.eps = eps
#         self.reduction = reduction
#         self.loss_weight = loss_weight

#     def forward(self,
#                 pred: Tensor,
#                 target: Tensor,
#                 weight: Optional[Tensor] = None,
#                 avg_factor: Optional[int] = None,
#                 reduction_override: Optional[str] = None,
#                 **kwargs) -> Tensor:
#         """Forward function.

#         Args:
#             pred (Tensor): Predicted bboxes of format (x1, y1, x2, y2),
#                 shape (n, 4).
#             target (Tensor): The learning target of the prediction,
#                 shape (n, 4).
#             weight (Optional[Tensor], optional): The weight of loss for each
#                 prediction. Defaults to None.
#             avg_factor (Optional[int], optional): Average factor that is used
#                 to average the loss. Defaults to None.
#             reduction_override (Optional[str], optional): The reduction method
#                 used to override the original reduction method of the loss.
#                 Defaults to None. Options are "none", "mean" and "sum".

#         Returns:
#             Tensor: Loss tensor.
#         """
#         if weight is not None and not torch.any(weight > 0):
#             if pred.dim() == weight.dim() + 1:
#                 weight = weight.unsqueeze(1)
#             return (pred * weight).sum()  # 0
#         assert reduction_override in (None, 'none', 'mean', 'sum')
#         reduction = (
#             reduction_override if reduction_override else self.reduction)
#         if weight is not None and weight.dim() > 1:
#             # TODO: remove this in the future
#             # reduce the weight of shape (n, 4) to (n,) to match the
#             # giou_loss of shape (n,)
#             assert weight.shape == pred.shape
#             weight = weight.mean(-1)
#         # print('pred',pred.shape)
#         # print('target',target.shape)
#         loss = self.loss_weight * giou_loss(
#             pred,
#             target,
#             weight,
#             eps=self.eps,
#             reduction=reduction,
#             avg_factor=avg_factor,
#             **kwargs)
#         return loss


# def fp16_clamp(x, min=None, max=None):
#     if not x.is_cuda and x.dtype == torch.float16:
#         # clamp for cpu float16, tensor fp16 has no clamp implementation
#         return x.float().clamp(min, max).half()

#     return x.clamp(min, max)

# class SIoULoss(nn.Module):
#     def __init__(self,
#                  eps: float = 1e-6,
#                  reduction: str = 'mean',
#                  loss_weight: float = 1.0) -> None:
#         super().__init__()
#         self.loss_weight = loss_weight

#     # angle cost
#     def forward(self,box1, box2, theta=4):
#         eps = 1e-7
#         cx_pred = (box1[:, 0] + box1[:, 2]) / 2
#         cy_pred = (box1[:, 1] + box1[:, 3]) / 2
#         cx_gt = (box2[:, 0] + box2[:, 2]) / 2
#         cy_gt = (box2[:, 1] + box2[:, 3]) / 2

#         dist = ((cx_pred - cx_gt)**2 + (cy_pred - cy_gt)**2) ** 0.5
#         ch = torch.max(cy_gt, cy_pred) - torch.min(cy_gt, cy_pred)
#         x = ch / (dist + eps)

#         angle = 1 - 2*torch.sin(torch.arcsin(x)-torch.pi/4)**2
#         # distance cost
#         xmin = torch.min(box1[:, 0], box2[:, 0])
#         xmax = torch.max(box1[:, 2], box2[:, 2])
#         ymin = torch.min(box1[:, 1], box2[:, 1])
#         ymax = torch.max(box1[:, 3], box2[:, 3])
#         cw = xmax - xmin
#         ch = ymax - ymin
#         px = ((cx_gt - cx_pred) / (cw+eps))**2
#         py = ((cy_gt - cy_pred) / (ch+eps))**2
#         gama = 2 - angle
#         dis = (1 - torch.exp(-1 * gama * px)) + (1 - torch.exp(-1 * gama * py))

#         #shape cost
#         w_pred = box1[:, 2] - box1[:, 0]
#         h_pred = box1[:, 3] - box1[:, 1]
#         w_gt = box2[:, 2] - box2[:, 0]
#         h_gt = box2[:, 3] - box2[:, 1]
#         ww = torch.abs(w_pred - w_gt) / (torch.max(w_pred, w_gt) + eps)
#         wh = torch.abs(h_gt - h_pred) / (torch.max(h_gt, h_pred) + eps)
#         omega = (1 - torch.exp(-1 * wh)) ** theta + (1 - torch.exp(-1 * ww)) ** theta

#         #IoU loss
#         lt = torch.max(box1[..., :2], box2[..., :2])  # [B, rows, 2]
#         rb = torch.min(box1[..., 2:], box2[..., 2:])  # [B, rows, 2]

#         wh = fp16_clamp(rb - lt, min=0)
#         overlap = wh[..., 0] * wh[..., 1]
#         area1 = (box1[..., 2] - box1[..., 0]) * (
#                 box1[..., 3] - box1[..., 1])
#         area2 = (box2[..., 2] - box2[..., 0]) * (
#                 box2[..., 3] - box2[..., 1])
#         iou = overlap / (area1 + area2 - overlap)

#         SIoU = 1 - iou + (omega + dis) / 2
#         return (self.loss_weight * SIoU).mean()


# def bbox_overlaps(bboxes1, bboxes2, mode='iou', is_aligned=False, eps=1e-6):
#     """Calculate overlap between two set of bboxes.

#     FP16 Contributed by https://github.com/open-mmlab/mmdetection/pull/4889
#     Note:
#         Assume bboxes1 is M x 4, bboxes2 is N x 4, when mode is 'iou',
#         there are some new generated variable when calculating IOU
#         using bbox_overlaps function:

#         1) is_aligned is False
#             area1: M x 1
#             area2: N x 1
#             lt: M x N x 2
#             rb: M x N x 2
#             wh: M x N x 2
#             overlap: M x N x 1
#             union: M x N x 1
#             ious: M x N x 1

#             Total memory:
#                 S = (9 x N x M + N + M) * 4 Byte,

#             When using FP16, we can reduce:
#                 R = (9 x N x M + N + M) * 4 / 2 Byte
#                 R large than (N + M) * 4 * 2 is always true when N and M >= 1.
#                 Obviously, N + M <= N * M < 3 * N * M, when N >=2 and M >=2,
#                            N + 1 < 3 * N, when N or M is 1.

#             Given M = 40 (ground truth), N = 400000 (three anchor boxes
#             in per grid, FPN, R-CNNs),
#                 R = 275 MB (one times)

#             A special case (dense detection), M = 512 (ground truth),
#                 R = 3516 MB = 3.43 GB

#             When the batch size is B, reduce:
#                 B x R

#             Therefore, CUDA memory runs out frequently.

#             Experiments on GeForce RTX 2080Ti (11019 MiB):

#             |   dtype   |   M   |   N   |   Use    |   Real   |   Ideal   |
#             |:----:|:----:|:----:|:----:|:----:|:----:|
#             |   FP32   |   512 | 400000 | 8020 MiB |   --   |   --   |
#             |   FP16   |   512 | 400000 |   4504 MiB | 3516 MiB | 3516 MiB |
#             |   FP32   |   40 | 400000 |   1540 MiB |   --   |   --   |
#             |   FP16   |   40 | 400000 |   1264 MiB |   276MiB   | 275 MiB |

#         2) is_aligned is True
#             area1: N x 1
#             area2: N x 1
#             lt: N x 2
#             rb: N x 2
#             wh: N x 2
#             overlap: N x 1
#             union: N x 1
#             ious: N x 1

#             Total memory:
#                 S = 11 x N * 4 Byte

#             When using FP16, we can reduce:
#                 R = 11 x N * 4 / 2 Byte

#         So do the 'giou' (large than 'iou').

#         Time-wise, FP16 is generally faster than FP32.

#         When gpu_assign_thr is not -1, it takes more time on cpu
#         but not reduce memory.
#         There, we can reduce half the memory and keep the speed.

#     If ``is_aligned`` is ``False``, then calculate the overlaps between each
#     bbox of bboxes1 and bboxes2, otherwise the overlaps between each aligned
#     pair of bboxes1 and bboxes2.

#     Args:
#         bboxes1 (Tensor): shape (B, m, 4) in <x1, y1, x2, y2> format or empty.
#         bboxes2 (Tensor): shape (B, n, 4) in <x1, y1, x2, y2> format or empty.
#             B indicates the batch dim, in shape (B1, B2, ..., Bn).
#             If ``is_aligned`` is ``True``, then m and n must be equal.
#         mode (str): "iou" (intersection over union), "iof" (intersection over
#             foreground) or "giou" (generalized intersection over union).
#             Default "iou".
#         is_aligned (bool, optional): If True, then m and n must be equal.
#             Default False.
#         eps (float, optional): A value added to the denominator for numerical
#             stability. Default 1e-6.

#     Returns:
#         Tensor: shape (m, n) if ``is_aligned`` is False else shape (m,)

#     Example:
#         >>> bboxes1 = torch.FloatTensor([
#         >>>     [0, 0, 10, 10],
#         >>>     [10, 10, 20, 20],
#         >>>     [32, 32, 38, 42],
#         >>> ])
#         >>> bboxes2 = torch.FloatTensor([
#         >>>     [0, 0, 10, 20],
#         >>>     [0, 10, 10, 19],
#         >>>     [10, 10, 20, 20],
#         >>> ])
#         >>> overlaps = bbox_overlaps(bboxes1, bboxes2)
#         >>> assert overlaps.shape == (3, 3)
#         >>> overlaps = bbox_overlaps(bboxes1, bboxes2, is_aligned=True)
#         >>> assert overlaps.shape == (3, )

#     Example:
#         >>> empty = torch.empty(0, 4)
#         >>> nonempty = torch.FloatTensor([[0, 0, 10, 9]])
#         >>> assert tuple(bbox_overlaps(empty, nonempty).shape) == (0, 1)
#         >>> assert tuple(bbox_overlaps(nonempty, empty).shape) == (1, 0)
#         >>> assert tuple(bbox_overlaps(empty, empty).shape) == (0, 0)
#     """

#     assert mode in ['iou', 'iof', 'giou'], f'Unsupported mode {mode}'
#     # Either the boxes are empty or the length of boxes' last dimension is 4
#     assert (bboxes1.size(-1) == 4 or bboxes1.size(0) == 0)
#     assert (bboxes2.size(-1) == 4 or bboxes2.size(0) == 0)

#     # Batch dim must be the same
#     # Batch dim: (B1, B2, ... Bn)
#     assert bboxes1.shape[:-2] == bboxes2.shape[:-2]
#     batch_shape = bboxes1.shape[:-2]

#     rows = bboxes1.size(-2)
#     cols = bboxes2.size(-2)
#     if is_aligned:
#         assert rows == cols

#     if rows * cols == 0:
#         if is_aligned:
#             return bboxes1.new(batch_shape + (rows,))
#         else:
#             return bboxes1.new(batch_shape + (rows, cols))

#     area1 = (bboxes1[..., 2] - bboxes1[..., 0]) * (
#             bboxes1[..., 3] - bboxes1[..., 1])
#     area2 = (bboxes2[..., 2] - bboxes2[..., 0]) * (
#             bboxes2[..., 3] - bboxes2[..., 1])

#     if is_aligned:
#         lt = torch.max(bboxes1[..., :2], bboxes2[..., :2])  # [B, rows, 2]
#         rb = torch.min(bboxes1[..., 2:], bboxes2[..., 2:])  # [B, rows, 2]

#         wh = fp16_clamp(rb - lt, min=0)
#         overlap = wh[..., 0] * wh[..., 1]

#         if mode in ['iou', 'giou']:
#             union = area1 + area2 - overlap
#         else:
#             union = area1
#         if mode == 'giou':
#             enclosed_lt = torch.min(bboxes1[..., :2], bboxes2[..., :2])
#             enclosed_rb = torch.max(bboxes1[..., 2:], bboxes2[..., 2:])
#     else:
#         lt = torch.max(bboxes1[..., :, None, :2],
#                        bboxes2[..., None, :, :2])  # [B, rows, cols, 2]
#         rb = torch.min(bboxes1[..., :, None, 2:],
#                        bboxes2[..., None, :, 2:])  # [B, rows, cols, 2]

#         wh = fp16_clamp(rb - lt, min=0)
#         overlap = wh[..., 0] * wh[..., 1]

#         if mode in ['iou', 'giou']:
#             union = area1[..., None] + area2[..., None, :] - overlap
#         else:
#             union = area1[..., None]
#         if mode == 'giou':
#             enclosed_lt = torch.min(bboxes1[..., :, None, :2],
#                                     bboxes2[..., None, :, :2])
#             enclosed_rb = torch.max(bboxes1[..., :, None, 2:],
#                                     bboxes2[..., None, :, 2:])

#     eps = union.new_tensor([eps])
#     union = torch.max(union, eps)
#     ious = overlap / union
#     if mode in ['iou', 'iof']:
#         return ious
#     # calculate gious
#     enclose_wh = fp16_clamp(enclosed_rb - enclosed_lt, min=0)
#     enclose_area = enclose_wh[..., 0] * enclose_wh[..., 1]
#     enclose_area = torch.max(enclose_area, eps)
#     gious = ious - (enclose_area - union) / enclose_area
#     return gious


def bbox_overlaps(bboxes1, bboxes2, mode='iou', is_aligned=False, eps=1e-6):
    """Calculate overlap between two set of bboxes.

    If ``is_aligned `` is ``False``, then calculate the overlaps between each
    bbox of bboxes1 and bboxes2, otherwise the overlaps between each aligned
    pair of bboxes1 and bboxes2.

    Args:
        bboxes1 (Tensor): shape (B, m, 4) in <x1, y1, x2, y2> format or empty.
        bboxes2 (Tensor): shape (B, n, 4) in <x1, y1, x2, y2> format or empty.
            B indicates the batch dim, in shape (B1, B2, ..., Bn).
            If ``is_aligned `` is ``True``, then m and n must be equal.
        mode (str): "iou" (intersection over union) or "iof" (intersection over
            foreground).
        is_aligned (bool, optional): If True, then m and n must be equal.
            Default False.
        eps (float, optional): A value added to the denominator for numerical
            stability. Default 1e-6.

    Returns:
        Tensor: shape (m, n) if ``is_aligned `` is False else shape (m,)

    Example:
        >>> bboxes1 = torch.FloatTensor([
        >>>     [0, 0, 10, 10],
        >>>     [10, 10, 20, 20],
        >>>     [32, 32, 38, 42],
        >>> ])
        >>> bboxes2 = torch.FloatTensor([
        >>>     [0, 0, 10, 20],
        >>>     [0, 10, 10, 19],
        >>>     [10, 10, 20, 20],
        >>> ])
        >>> bbox_overlaps(bboxes1, bboxes2)
        tensor([[0.5000, 0.0000, 0.0000],
                [0.0000, 0.0000, 1.0000],
                [0.0000, 0.0000, 0.0000]])
        >>> bbox_overlaps(bboxes1, bboxes2, mode='giou', eps=1e-7)
        tensor([[0.5000, 0.0000, -0.5000],
                [-0.2500, -0.0500, 1.0000],
                [-0.8371, -0.8766, -0.8214]])

    Example:
        >>> empty = torch.FloatTensor([])
        >>> nonempty = torch.FloatTensor([
        >>>     [0, 0, 10, 9],
        >>> ])
        >>> assert tuple(bbox_overlaps(empty, nonempty).shape) == (0, 1)
        >>> assert tuple(bbox_overlaps(nonempty, empty).shape) == (1, 0)
        >>> assert tuple(bbox_overlaps(empty, empty).shape) == (0, 0)
    """

    assert mode in ['iou', 'iof', 'giou'], f'Unsupported mode {mode}'
    # Either the boxes are empty or the length of boxes's last dimenstion is 4
    assert (bboxes1.size(-1) == 4 or bboxes1.size(0) == 0)
    assert (bboxes2.size(-1) == 4 or bboxes2.size(0) == 0)

    # Batch dim must be the same
    # Batch dim: (B1, B2, ... Bn)
    assert bboxes1.shape[:-2] == bboxes2.shape[:-2]
    batch_shape = bboxes1.shape[:-2]

    rows = bboxes1.size(-2)
    cols = bboxes2.size(-2)
    if is_aligned:
        assert rows == cols

    if rows * cols == 0:
        if is_aligned:
            return bboxes1.new(batch_shape + (rows, ))
        else:
            return bboxes1.new(batch_shape + (rows, cols))

    area1 = (bboxes1[..., 2] - bboxes1[..., 0]) * (
        bboxes1[..., 3] - bboxes1[..., 1])
    area2 = (bboxes2[..., 2] - bboxes2[..., 0]) * (
        bboxes2[..., 3] - bboxes2[..., 1])

    if is_aligned:
        lt = torch.max(bboxes1[..., :2], bboxes2[..., :2])  # [B, rows, 2]
        rb = torch.min(bboxes1[..., 2:], bboxes2[..., 2:])  # [B, rows, 2]

        wh = (rb - lt).clamp(min=0)  # [B, rows, 2]
        overlap = wh[..., 0] * wh[..., 1]

        if mode in ['iou', 'giou']:
            union = area1 + area2 - overlap
        else:
            union = area1
        if mode == 'giou':
            enclosed_lt = torch.min(bboxes1[..., :2], bboxes2[..., :2])
            enclosed_rb = torch.max(bboxes1[..., 2:], bboxes2[..., 2:])
    else:
        lt = torch.max(bboxes1[..., :, None, :2],
                       bboxes2[..., None, :, :2])  # [B, rows, cols, 2]
        rb = torch.min(bboxes1[..., :, None, 2:],
                       bboxes2[..., None, :, 2:])  # [B, rows, cols, 2]

        wh = (rb - lt).clamp(min=0)  # [B, rows, cols, 2]
        overlap = wh[..., 0] * wh[..., 1]

        if mode in ['iou', 'giou']:
            union = area1[..., None] + area2[..., None, :] - overlap
        else:
            union = area1[..., None]
        if mode == 'giou':
            enclosed_lt = torch.min(bboxes1[..., :, None, :2],
                                    bboxes2[..., None, :, :2])
            enclosed_rb = torch.max(bboxes1[..., :, None, 2:],
                                    bboxes2[..., None, :, 2:])

    eps = union.new_tensor([eps])
    union = torch.max(union, eps)
    ious = overlap / union
    if mode in ['iou', 'iof']:
        return ious
    # calculate gious
    enclose_wh = (enclosed_rb - enclosed_lt).clamp(min=0)
    enclose_area = enclose_wh[..., 0] * enclose_wh[..., 1]
    enclose_area = torch.max(enclose_area, eps)
    gious = ious - (enclose_area - union) / enclose_area
    return gious

@weighted_loss
def iou_loss(pred, target, eps=1e-6):
    """IoU loss.

    Computing the IoU loss between a set of predicted bboxes and target bboxes.
    The loss is calculated as negative log of IoU.

    Args:
        pred (torch.Tensor): Predicted bboxes of format (x1, y1, x2, y2),
            shape (n, 4).
        target (torch.Tensor): Corresponding gt bboxes, shape (n, 4).
        eps (float): Eps to avoid log(0).

    Return:
        torch.Tensor: Loss tensor.
    """
    ious = bbox_overlaps(pred, target, is_aligned=True).clamp(min=eps)
    loss = -ious.log()
    return loss


@weighted_loss
def bounded_iou_loss(pred, target, beta=0.2, eps=1e-3):
    """BIoULoss.

    This is an implementation of paper
    `Improving Object Localization with Fitness NMS and Bounded IoU Loss.
    <https://arxiv.org/abs/1711.00164>`_.

    Args:
        pred (torch.Tensor): Predicted bboxes.
        target (torch.Tensor): Target bboxes.
        beta (float): beta parameter in smoothl1.
        eps (float): eps to avoid NaN.
    """
    pred_ctrx = (pred[:, 0] + pred[:, 2]) * 0.5
    pred_ctry = (pred[:, 1] + pred[:, 3]) * 0.5
    pred_w = pred[:, 2] - pred[:, 0]
    pred_h = pred[:, 3] - pred[:, 1]
    with torch.no_grad():
        target_ctrx = (target[:, 0] + target[:, 2]) * 0.5
        target_ctry = (target[:, 1] + target[:, 3]) * 0.5
        target_w = target[:, 2] - target[:, 0]
        target_h = target[:, 3] - target[:, 1]

    dx = target_ctrx - pred_ctrx
    dy = target_ctry - pred_ctry

    loss_dx = 1 - torch.max(
        (target_w - 2 * dx.abs()) /
        (target_w + 2 * dx.abs() + eps), torch.zeros_like(dx))
    loss_dy = 1 - torch.max(
        (target_h - 2 * dy.abs()) /
        (target_h + 2 * dy.abs() + eps), torch.zeros_like(dy))
    loss_dw = 1 - torch.min(target_w / (pred_w + eps), pred_w /
                            (target_w + eps))
    loss_dh = 1 - torch.min(target_h / (pred_h + eps), pred_h /
                            (target_h + eps))
    loss_comb = torch.stack([loss_dx, loss_dy, loss_dw, loss_dh],
                            dim=-1).view(loss_dx.size(0), -1)

    loss = torch.where(loss_comb < beta, 0.5 * loss_comb * loss_comb / beta,
                       loss_comb - 0.5 * beta)
    return loss


@weighted_loss
def giou_loss(pred, target, eps=1e-7):
    r"""`Generalized Intersection over Union: A Metric and A Loss for Bounding
    Box Regression <https://arxiv.org/abs/1902.09630>`_.

    Args:
        pred (torch.Tensor): Predicted bboxes of format (x1, y1, x2, y2),
            shape (n, 4).
        target (torch.Tensor): Corresponding gt bboxes, shape (n, 4).
        eps (float): Eps to avoid log(0).

    Return:
        Tensor: Loss tensor.
    """
    gious = bbox_overlaps(pred, target, mode='giou', is_aligned=True, eps=eps)
    loss = 1 - gious
    return loss


@weighted_loss
def diou_loss(pred, target, eps=1e-7):
    r"""`Implementation of Distance-IoU Loss: Faster and Better
    Learning for Bounding Box Regression, https://arxiv.org/abs/1911.08287`_.

    Code is modified from https://github.com/Zzh-tju/DIoU.

    Args:
        pred (Tensor): Predicted bboxes of format (x1, y1, x2, y2),
            shape (n, 4).
        target (Tensor): Corresponding gt bboxes, shape (n, 4).
        eps (float): Eps to avoid log(0).
    Return:
        Tensor: Loss tensor.
    """
    # overlap
    lt = torch.max(pred[:, :2], target[:, :2])
    rb = torch.min(pred[:, 2:], target[:, 2:])
    wh = (rb - lt).clamp(min=0)
    overlap = wh[:, 0] * wh[:, 1]

    # union
    ap = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    ag = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
    union = ap + ag - overlap + eps

    # IoU
    ious = overlap / union

    # enclose area
    enclose_x1y1 = torch.min(pred[:, :2], target[:, :2])
    enclose_x2y2 = torch.max(pred[:, 2:], target[:, 2:])
    enclose_wh = (enclose_x2y2 - enclose_x1y1).clamp(min=0)

    cw = enclose_wh[:, 0]
    ch = enclose_wh[:, 1]

    c2 = cw**2 + ch**2 + eps

    b1_x1, b1_y1 = pred[:, 0], pred[:, 1]
    b1_x2, b1_y2 = pred[:, 2], pred[:, 3]
    b2_x1, b2_y1 = target[:, 0], target[:, 1]
    b2_x2, b2_y2 = target[:, 2], target[:, 3]

    left = ((b2_x1 + b2_x2) - (b1_x1 + b1_x2))**2 / 4
    right = ((b2_y1 + b2_y2) - (b1_y1 + b1_y2))**2 / 4
    rho2 = left + right

    # DIoU
    dious = ious - rho2 / c2
    loss = 1 - dious
    return loss


@weighted_loss
def ciou_loss(pred, target, eps=1e-7):
    r"""`Implementation of paper `Enhancing Geometric Factors into
    Model Learning and Inference for Object Detection and Instance
    Segmentation <https://arxiv.org/abs/2005.03572>`_.

    Code is modified from https://github.com/Zzh-tju/CIoU.

    Args:
        pred (Tensor): Predicted bboxes of format (x1, y1, x2, y2),
            shape (n, 4).
        target (Tensor): Corresponding gt bboxes, shape (n, 4).
        eps (float): Eps to avoid log(0).
    Return:
        Tensor: Loss tensor.
    """
    # overlap
    lt = torch.max(pred[:, :2], target[:, :2])
    rb = torch.min(pred[:, 2:], target[:, 2:])
    wh = (rb - lt).clamp(min=0)
    overlap = wh[:, 0] * wh[:, 1]

    # union
    ap = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    ag = (target[:, 2] - target[:, 0]) * (target[:, 3] - target[:, 1])
    union = ap + ag - overlap + eps

    # IoU
    ious = overlap / union

    # enclose area
    enclose_x1y1 = torch.min(pred[:, :2], target[:, :2])
    enclose_x2y2 = torch.max(pred[:, 2:], target[:, 2:])
    enclose_wh = (enclose_x2y2 - enclose_x1y1).clamp(min=0)

    cw = enclose_wh[:, 0]
    ch = enclose_wh[:, 1]

    c2 = cw**2 + ch**2 + eps

    b1_x1, b1_y1 = pred[:, 0], pred[:, 1]
    b1_x2, b1_y2 = pred[:, 2], pred[:, 3]
    b2_x1, b2_y1 = target[:, 0], target[:, 1]
    b2_x2, b2_y2 = target[:, 2], target[:, 3]

    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps

    left = ((b2_x1 + b2_x2) - (b1_x1 + b1_x2))**2 / 4
    right = ((b2_y1 + b2_y2) - (b1_y1 + b1_y2))**2 / 4
    rho2 = left + right

    factor = 4 / math.pi**2
    v = factor * torch.pow(torch.atan(w2 / h2) - torch.atan(w1 / h1), 2)

    # CIoU
    cious = ious - (rho2 / c2 + v**2 / (1 - ious + v))
    loss = 1 - cious
    return loss


class IoULoss(nn.Module):
    """IoULoss.

    Computing the IoU loss between a set of predicted bboxes and target bboxes.

    Args:
        eps (float): Eps to avoid log(0).
        reduction (str): Options are "none", "mean" and "sum".
        loss_weight (float): Weight of loss.
    """

    def __init__(self, eps=1e-6, reduction='mean', loss_weight=1.0):
        super(IoULoss, self).__init__()
        self.eps = eps
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self,
                pred,
                target,
                weight=None,
                avg_factor=None,
                reduction_override=None,
                **kwargs):
        """Forward function.

        Args:
            pred (torch.Tensor): The prediction.
            target (torch.Tensor): The learning target of the prediction.
            weight (torch.Tensor, optional): The weight of loss for each
                prediction. Defaults to None.
            avg_factor (int, optional): Average factor that is used to average
                the loss. Defaults to None.
            reduction_override (str, optional): The reduction method used to
                override the original reduction method of the loss.
                Defaults to None. Options are "none", "mean" and "sum".
        """
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        if (weight is not None) and (not torch.any(weight > 0)) and (
                reduction != 'none'):
            return (pred * weight).sum()  # 0
        if weight is not None and weight.dim() > 1:
            # TODO: remove this in the future
            # reduce the weight of shape (n, 4) to (n,) to match the
            # iou_loss of shape (n,)
            assert weight.shape == pred.shape
            weight = weight.mean(-1)
        loss = self.loss_weight * iou_loss(
            pred,
            target,
            weight,
            eps=self.eps,
            reduction=reduction,
            avg_factor=avg_factor,
            **kwargs)
        return loss


class BoundedIoULoss(nn.Module):

    def __init__(self, beta=0.2, eps=1e-3, reduction='mean', loss_weight=1.0):
        super(BoundedIoULoss, self).__init__()
        self.beta = beta
        self.eps = eps
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self,
                pred,
                target,
                weight=None,
                avg_factor=None,
                reduction_override=None,
                **kwargs):
        if weight is not None and not torch.any(weight > 0):
            return (pred * weight).sum()  # 0
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        loss = self.loss_weight * bounded_iou_loss(
            pred,
            target,
            weight,
            beta=self.beta,
            eps=self.eps,
            reduction=reduction,
            avg_factor=avg_factor,
            **kwargs)
        return loss


class GIoULoss(nn.Module):

    def __init__(self, eps=1e-6, reduction='mean', loss_weight=1.0):
        super(GIoULoss, self).__init__()
        self.eps = eps
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self,
                pred,
                target,
                weight=None,
                avg_factor=None,
                reduction_override=None,
                **kwargs):
        if weight is not None and not torch.any(weight > 0):
            # return (pred * weight).sum()  # 0 #TODO: fix bug
            return pred.sum() * 0.  # 0
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        if weight is not None and weight.dim() > 1:
            # TODO: remove this in the future
            # reduce the weight of shape (n, 4) to (n,) to match the
            # giou_loss of shape (n,)
            assert weight.shape == pred.shape
            weight = weight.mean(-1)
        loss = self.loss_weight * giou_loss(
            pred,
            target,
            weight,
            eps=self.eps,
            reduction=reduction,
            avg_factor=avg_factor,
            **kwargs)
        return loss


class DIoULoss(nn.Module):

    def __init__(self, eps=1e-6, reduction='mean', loss_weight=1.0):
        super(DIoULoss, self).__init__()
        self.eps = eps
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self,
                pred,
                target,
                weight=None,
                avg_factor=None,
                reduction_override=None,
                **kwargs):
        if weight is not None and not torch.any(weight > 0):
            return (pred * weight).sum()  # 0
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        if weight is not None and weight.dim() > 1:
            # TODO: remove this in the future
            # reduce the weight of shape (n, 4) to (n,) to match the
            # giou_loss of shape (n,)
            assert weight.shape == pred.shape
            weight = weight.mean(-1)
        loss = self.loss_weight * diou_loss(
            pred,
            target,
            weight,
            eps=self.eps,
            reduction=reduction,
            avg_factor=avg_factor,
            **kwargs)
        return loss


class CIoULoss(nn.Module):

    def __init__(self, eps=1e-6, reduction='mean', loss_weight=1.0):
        super(CIoULoss, self).__init__()
        self.eps = eps
        self.reduction = reduction
        self.loss_weight = loss_weight

    def forward(self,
                pred,
                target,
                weight=None,
                avg_factor=None,
                reduction_override=None,
                **kwargs):
        if weight is not None and not torch.any(weight > 0):
            return (pred * weight).sum()  # 0
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        if weight is not None and weight.dim() > 1:
            # TODO: remove this in the future
            # reduce the weight of shape (n, 4) to (n,) to match the
            # giou_loss of shape (n,)
            assert weight.shape == pred.shape
            weight = weight.mean(-1)
        loss = self.loss_weight * ciou_loss(
            pred,
            target,
            weight,
            eps=self.eps,
            reduction=reduction,
            avg_factor=avg_factor,
            **kwargs)
        return loss
    