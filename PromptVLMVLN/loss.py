#
# Modified by Peize Sun, Rufeng Zhang
# Contact: {sunpeize, cxrfzhang}@foxmail.com
#
# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
SparseRCNN model and criterion classes.
"""
import torch
import torch.nn.functional as F
from torch import nn
from fvcore.nn import sigmoid_focal_loss_jit

from utils import box_ops
from utils.misc import (NestedTensor, nested_tensor_from_tensor_list,
                       accuracy, get_world_size, interpolate,
                       is_dist_avail_and_initialized)
from utils.box_ops import box_cxcywh_to_xyxy, generalized_box_iou

from scipy.optimize import linear_sum_assignment


class SetCriterion(nn.Module):
    """ This class computes the loss for SparseRCNN.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """
    def __init__(self, cfg, num_classes, matcher, weight_dict, eos_coef, losses, use_focal):
        """ Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            eos_coef: relative classification weight applied to the no-object category
            losses: list of all the losses to be applied. See get_loss for list of available losses.
        """
        super().__init__()
        self.cfg = cfg
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        self.use_focal = use_focal
        if self.use_focal:
            self.focal_loss_alpha = cfg.MODEL.SparseRCNN.ALPHA
            self.focal_loss_gamma = cfg.MODEL.SparseRCNN.GAMMA
        else:
            empty_weight = torch.ones(self.num_classes + 1)
            empty_weight[-1] = self.eos_coef
            self.register_buffer('empty_weight', empty_weight)

    def loss_labels(self, outputs, targets, indices, num_boxes, log=False):
        """Classification loss (NLL)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert 'pred_logits' in outputs
        src_logits = outputs['pred_logits']

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(src_logits.shape[:2], self.num_classes,
                                    dtype=torch.int64, device=src_logits.device)
        target_classes[idx] = target_classes_o

        if self.use_focal:
            src_logits = src_logits.flatten(0, 1)
            # prepare one_hot target.
            target_classes = target_classes.flatten(0, 1)
            pos_inds = torch.nonzero(target_classes != self.num_classes, as_tuple=True)[0]
            labels = torch.zeros_like(src_logits)
            labels[pos_inds, target_classes[pos_inds]] = 1
            # comp focal loss.
            class_loss = sigmoid_focal_loss_jit(
                src_logits,
                labels,
                alpha=self.focal_loss_alpha,
                gamma=self.focal_loss_gamma,
                reduction="sum",
            ) / num_boxes
            losses = {'loss_ce': class_loss}
        else:
            loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)
            losses = {'loss_ce': loss_ce}

        if log:
            # TODO this should probably be a separate loss, not hacked in this one here
            losses['class_error'] = 100 - accuracy(src_logits[idx], target_classes_o)[0]
        return losses


    def loss_boxes(self, outputs, targets, indices, num_boxes):
        """Compute the losses related to the bounding boxes, the L1 regression loss and the GIoU loss
           targets dicts must contain the key "boxes" containing a tensor of dim [nb_target_boxes, 4]
           The target boxes are expected in format (center_x, center_y, w, h), normalized by the image size.
        """
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes_xyxy'][i] for t, (_, i) in zip(targets, indices)], dim=0)

        losses = {}
        loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(src_boxes, target_boxes))
        losses['loss_giou'] = loss_giou.sum() / num_boxes

        image_size = torch.cat([v["image_size_xyxy_tgt"] for v in targets])
        # print(src_boxes.shape, image_size.shape)
        src_boxes_ = src_boxes / image_size
        target_boxes_ = target_boxes / image_size

        loss_bbox = F.l1_loss(src_boxes_, target_boxes_, reduction='none')
        losses['loss_bbox'] = loss_bbox.sum() / num_boxes

        return losses


    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_boxes, **kwargs):
        loss_map = {
            'labels': self.loss_labels,
            'boxes': self.loss_boxes,
        }
        assert loss in loss_map, f'do you really want to compute {loss} loss?'
        return loss_map[loss](outputs, targets, indices, num_boxes, **kwargs)

    def forward(self, outputs, targets):
        """ This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if k != 'aux_outputs'}

        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets)

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_boxes = sum(len(t["labels"]) for t in targets)
        num_boxes = torch.as_tensor([num_boxes], dtype=torch.float, device=next(iter(outputs.values())).device)
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_boxes)
        num_boxes = torch.clamp(num_boxes / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_boxes))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if 'aux_outputs' in outputs:
            for i, aux_outputs in enumerate(outputs['aux_outputs']):
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    if loss == 'masks':
                        # Intermediate masks losses are too costly to compute, we ignore them.
                        continue
                    kwargs = {}
                    if loss == 'labels':
                        # Logging is enabled only for the last layer
                        kwargs = {'log': False}
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_boxes, **kwargs)
                    l_dict = {k + f'_{i}': v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses



class HungarianMatcher(nn.Module):
    """This class computes an assignment between the targets and the predictions of the network

    For efficiency reasons, the targets don't include the no_object. Because of this, in general,
    there are more predictions than targets. In this case, we do a 1-to-1 matching of the best predictions,
    while the others are un-matched (and thus treated as non-objects).
    """

    def __init__(self, cfg, cost_class: float = 1, cost_bbox: float = 1, cost_giou: float = 1, use_focal: bool = False):
        """Creates the matcher

        Params:
            cost_class: This is the relative weight of the classification error in the matching cost
            cost_bbox: This is the relative weight of the L1 error of the bounding box coordinates in the matching cost
            cost_giou: This is the relative weight of the giou loss of the bounding box in the matching cost
        """
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        self.use_focal = use_focal
        if self.use_focal:
            self.focal_loss_alpha = cfg.MODEL.SparseRCNN.ALPHA
            self.focal_loss_gamma = cfg.MODEL.SparseRCNN.GAMMA
        assert cost_class != 0 or cost_bbox != 0 or cost_giou != 0, "all costs cant be 0"

    @torch.no_grad()
    def forward(self, outputs, targets):
        """ Performs the matching

        Params:
            outputs: This is a dict that contains at least these entries:
                 "pred_logits": Tensor of dim [batch_size, num_queries, num_classes] with the classification logits
                 "pred_boxes": Tensor of dim [batch_size, num_queries, 4] with the predicted box coordinates

            targets: This is a list of targets (len(targets) = batch_size), where each target is a dict containing:
                 "labels": Tensor of dim [num_target_boxes] (where num_target_boxes is the number of ground-truth
                           objects in the target) containing the class labels
                 "boxes": Tensor of dim [num_target_boxes, 4] containing the target box coordinates

        Returns:
            A list of size batch_size, containing tuples of (index_i, index_j) where:
                - index_i is the indices of the selected predictions (in order)
                - index_j is the indices of the corresponding selected targets (in order)
            For each batch element, it holds:
                len(index_i) = len(index_j) = min(num_queries, num_target_boxes)
        """
        bs, num_queries = outputs["pred_logits"].shape[:2]

        # We flatten to compute the cost matrices in a batch
        if self.use_focal:
            out_prob = outputs["pred_logits"].flatten(0, 1).sigmoid()  # [batch_size * num_queries, num_classes]
            out_bbox = outputs["pred_boxes"].flatten(0, 1)  # [batch_size * num_queries, 4]
        else:
            out_prob = outputs["pred_logits"].flatten(0, 1).softmax(-1)  # [batch_size * num_queries, num_classes]
            out_bbox = outputs["pred_boxes"].flatten(0, 1)  # [batch_size * num_queries, 4]

        # Also concat the target labels and boxes
        tgt_ids = torch.cat([v["labels"] for v in targets])
        tgt_bbox = torch.cat([v["boxes_xyxy"] for v in targets])

        # Compute the classification cost. Contrary to the loss, we don't use the NLL,
        # but approximate it in 1 - proba[target class].
        # The 1 is a constant that doesn't change the matching, it can be ommitted.
        if self.use_focal:
            # Compute the classification cost.
            alpha = self.focal_loss_alpha
            gamma = self.focal_loss_gamma
            neg_cost_class = (1 - alpha) * (out_prob ** gamma) * (-(1 - out_prob + 1e-8).log())
            pos_cost_class = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
            cost_class = pos_cost_class[:, tgt_ids] - neg_cost_class[:, tgt_ids]
        else:
            cost_class = -out_prob[:, tgt_ids]

        # Compute the L1 cost between boxes
        image_size_out = torch.cat([v["image_size_xyxy"].unsqueeze(0) for v in targets])
        image_size_out = image_size_out.unsqueeze(1).repeat(1, num_queries, 1).flatten(0, 1)
        image_size_tgt = torch.cat([v["image_size_xyxy_tgt"] for v in targets])

        out_bbox_ = out_bbox / image_size_out
        tgt_bbox_ = tgt_bbox / image_size_tgt
        cost_bbox = torch.cdist(out_bbox_, tgt_bbox_, p=1)

        # Compute the giou cost betwen boxes
        # cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox))
        cost_giou = -generalized_box_iou(out_bbox, tgt_bbox)

        # Final cost matrix
        C = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou
        C = C.view(bs, num_queries, -1).cpu()

        sizes = [len(v["boxes"]) for v in targets]
        indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]
        return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) for i, j in indices]

class NavCriterion(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.position_loss = nn.MSELoss(reduction='sum').to(args.device_id) 

    def forward(self, position_output_all, target, gt_progress):
        
        navigation_loss = 0
        target_pos = torch.tensor([t[0] for t in target]).to(self.args.device_id)
        target_altitude  = torch.tensor([t[1] for t in target]).to(self.args.device_id)
        gt_progress_gpu = torch.tensor(gt_progress[:, 0]).to(self.args.device_id)


        # weight_list = [1,1.5,2,2.5]
        # weight_list = [1,1,1,1]
        weight_list = [0.4,0.6,0.8,1]
        for iter_number in range(position_output_all.shape[0]):

        # if True:
        #     weight_list = [1,1,1,1]
        #     iter_number = -1
            
            position_output = position_output_all[iter_number].squeeze(1)
            # print(iter_number, position_output.shape)
            pred_next_pos_ratio = position_output[:, 0:2]
            pred_altitude = position_output[:, 2]
            pred_progress = position_output[:, 3]
            #################### deal output
            # Predicted progress
            pred_progress = torch.clip(pred_progress,0,1)
            # Predicted altitude
            pred_altitude = torch.clip(pred_altitude,0,1)
            # Predicted waypoint
            max_of_a_t_next_pos_ratio = torch.max(torch.abs(pred_next_pos_ratio), torch.tensor(1.0))
            pred_next_pos_ratio = pred_next_pos_ratio / max_of_a_t_next_pos_ratio
            
            # 计算位置损失
            loss_pos = self.position_loss(pred_next_pos_ratio, target_pos)
            # # 计算 atan2 的损失
            # pred_angle = (torch.atan2(pred_next_pos_ratio[:, 0], pred_next_pos_ratio[:, 1]) / torch.pi + 2) / 2 % 1
            # target_angle = (torch.atan2(target_pos[:, 0], target_pos[:, 1]) / torch.pi + 2) / 2 % 1
            # loss_pos_atan = self.position_loss(pred_angle, target_angle)
            # 计算高度损失
            loss_altitude = self.position_loss(pred_altitude, target_altitude)
            # 计算进度损失
            loss_progress = self.position_loss(pred_progress, gt_progress_gpu)
            # 累加各项损失
            navigation_loss += (loss_pos + loss_altitude + loss_progress) * weight_list[iter_number]

        return navigation_loss


##########################
# seg loss
##########################

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from scipy.optimize import linear_sum_assignment
# import numpy as np

# class SEGHungarianMatcher(nn.Module):
#     """
#     匈牙利匹配器：将预测的Queries与GT masks进行最优匹配
#     """
#     def __init__(self, cost_class: float = 1.0, cost_mask: float = 1.0, cost_dice: float = 1.0):
#         super().__init__()
#         self.cost_class = cost_class
#         self.cost_mask = cost_mask
#         self.cost_dice = cost_dice
        
#     @torch.no_grad()
#     def forward(self, class_logits, mask_logits, gt_labels, gt_masks):
#         """
#         Args:
#             class_logits: [B, num_queries, num_classes]  (例如：[2, 30, 62])
#             mask_logits: [B, num_queries, H, W]  (例如：[2, 30, 224, 224])
#             gt_labels: list of tensors or numpy arrays, each [num_gts] (例如：[7])
#             gt_masks: list of tensors or numpy arrays, each [num_gts, H, W] (例如：[7, 224, 224])
#         Returns:
#             indices: list of tuples (query_indices, gt_indices) for each image
#         """
#         B, num_queries, _ = class_logits.shape
#         device = class_logits.device
        
#         indices = []
        
#         for b in range(B):
#             # 当前图像的预测
#             out_class = class_logits[b]  # [num_queries, num_classes]
#             out_mask = mask_logits[b]    # [num_queries, H, W]
            
#             # 获取当前图像的GT
#             tgt_labels = gt_labels[b]
#             tgt_masks = gt_masks[b]
            
#             # 转换为tensor（如果是numpy）
#             if isinstance(tgt_labels, np.ndarray):
#                 tgt_labels = torch.from_numpy(tgt_labels).to(device)
#             if isinstance(tgt_masks, np.ndarray):
#                 tgt_masks = torch.from_numpy(tgt_masks).to(device)
            
#             # 确保维度正确
#             if tgt_labels.dim() == 2 and tgt_labels.shape[1] == 1:
#                 tgt_labels = tgt_labels.squeeze(1)  # [num_gts]
            
#             if tgt_masks.dim() == 3:
#                 # [num_gts, H, W] 已经是正确格式
#                 pass
#             elif tgt_masks.dim() == 4 and tgt_masks.shape[1] == 1:
#                 # [num_gts, 1, H, W] -> [num_gts, H, W]
#                 tgt_masks = tgt_masks.squeeze(1)
            
#             num_gts = len(tgt_labels)
            
#             # 如果没有GT，跳过这个batch
#             if num_gts == 0:
#                 indices.append((np.array([], dtype=np.int64), np.array([], dtype=np.int64)))
#                 continue
            
#             # 1. 计算分类损失成本
#             # out_class: [num_queries, num_classes]
#             # 对于每个GT类别，取对应的logit
#             class_cost = -out_class[:, tgt_labels]  # [num_queries, num_gts]
            
#             # 2. 计算Mask损失成本（BCE）
#             # 扩展tgt_masks用于广播计算
#             tgt_masks_expanded = tgt_masks.unsqueeze(0)  # [1, num_gts, H, W]
#             out_mask_expanded = out_mask.unsqueeze(1)    # [num_queries, 1, H, W]
            
#             # BCE loss: 对每个query-gt对计算
#             bce_loss = F.binary_cross_entropy_with_logits(
#                 out_mask_expanded.expand(-1, num_gts, -1, -1),
#                 tgt_masks_expanded.expand(num_queries, -1, -1, -1),
#                 reduction='none'
#             )  # [num_queries, num_gts, H, W]
            
#             mask_cost = bce_loss.mean(dim=(2, 3))  # [num_queries, num_gts]
            
#             # 3. 计算Dice损失成本
#             pred_sigmoid = torch.sigmoid(out_mask_expanded.expand(-1, num_gts, -1, -1))  # [num_queries, num_gts, H, W]
#             gt_expanded = tgt_masks_expanded.expand(num_queries, -1, -1, -1)  # [num_queries, num_gts, H, W]
            
#             intersection = (pred_sigmoid * gt_expanded).sum(dim=(2, 3))
#             union = pred_sigmoid.sum(dim=(2, 3)) + gt_expanded.sum(dim=(2, 3))
#             dice = (2 * intersection + 1e-6) / (union + 1e-6)
#             dice_cost = 1 - dice  # [num_queries, num_gts]
            
#             # 4. 总成本矩阵
#             cost_matrix = (self.cost_class * class_cost + 
#                           self.cost_mask * mask_cost + 
#                           self.cost_dice * dice_cost)
            
#             # 5. 匈牙利匹配（转换为numpy）
#             cost_numpy = cost_matrix.detach().cpu().numpy()
#             query_idx, gt_idx = linear_sum_assignment(cost_numpy)
            
#             indices.append((query_idx, gt_idx))
            
#         return indices



# # 适配您当前代码的简化版本
# class SimpleSegLossWithHungarian(nn.Module):
#     """
#     简化的分割损失，适配您的数据格式：
#     - outputs_cls: [2, 30, 62]
#     - outputs_seg: [2, 30, 224, 224]
#     - gt_seg_cls: list of [7, 1]
#     - gt_seg_masks: list of [7, 224, 224]
#     """
#     def __init__(self, num_classes=62):
#         super().__init__()
#         self.num_classes = num_classes
#         self.matcher = SEGHungarianMatcher()
#         self.bce_loss = nn.BCEWithLogitsLoss()
#         self.ce_loss = nn.CrossEntropyLoss()
    
#     def dice_loss(self, pred, target):
#         pred_sigmoid = torch.sigmoid(pred)
#         pred_flat = pred_sigmoid.view(pred_sigmoid.size(0), -1)
#         target_flat = target.view(target.size(0), -1)
#         intersection = (pred_flat * target_flat).sum(dim=1)
#         union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
#         dice = (2 * intersection + 1e-6) / (union + 1e-6)
#         return (1 - dice).mean()
    
#     def forward(self, outputs_cls_list, outputs_seg_list, gt_seg_cls, gt_seg_masks):
#         """
#         Args:
#             outputs_cls: [B, num_queries, num_classes] 例如 [2, 30, 62]
#             outputs_seg: [B, num_queries, H, W] 例如 [2, 30, 224, 224]
#             gt_seg_cls: list of arrays, each [num_gts, 1] 例如 [7, 1]
#             gt_seg_masks: list of arrays, each [num_gts, H, W] 例如 [7, 224, 224]
#         """
#         # 确保在正确设备上
#         device = outputs_cls_list[-1].device
        
#         iter_weights = [0.4, 0.6]
#         full_loss = 0
#         for iter_idx in range(len(outputs_cls_list)):
#             outputs_seg = outputs_seg_list[iter_idx]
#             outputs_cls = outputs_cls_list[iter_idx]

#             # 处理GT数据
#             gt_labels = []
#             gt_masks = []
            
#             for i in range(len(gt_seg_cls)):
#                 # 处理labels
#                 labels = gt_seg_cls[i]
#                 if isinstance(labels, np.ndarray):
#                     labels = torch.from_numpy(labels)
#                 if labels.dim() == 2 and labels.shape[1] == 1:
#                     labels = labels.squeeze(1)
#                 gt_labels.append(labels.to(device))
                
#                 # 处理masks
#                 masks = gt_seg_masks[i]
#                 if isinstance(masks, np.ndarray):
#                     masks = torch.from_numpy(masks)
#                 if masks.dim() == 4 and masks.shape[1] == 1:
#                     masks = masks.squeeze(1)
#                 if masks.dim() == 3:
#                     masks = masks.float()
#                 gt_masks.append(masks.to(device))
            
#             # 匈牙利匹配
#             indices = self.matcher(outputs_cls, outputs_seg, gt_labels, gt_masks)
            
#             total_loss = 0
#             num_valid = 0
            
#             for b in range(len(indices)):
#                 query_idx, gt_idx = indices[b]
                
#                 if len(query_idx) == 0 or len(gt_idx) == 0:
#                     continue
                
#                 num_valid += 1
                
#                 # 获取匹配的预测
#                 matched_cls = outputs_cls[b][query_idx]
#                 matched_seg = outputs_seg[b][query_idx]
                
#                 # 获取匹配的GT
#                 matched_gt_cls = gt_labels[b][gt_idx]
#                 matched_gt_mask = gt_masks[b][gt_idx]
                
#                 # 分类损失
#                 cls_loss = self.ce_loss(matched_cls, matched_gt_cls)
                
#                 # 分割损失（BCE + Dice）
#                 seg_bce_loss = self.bce_loss(matched_seg, matched_gt_mask)
#                 seg_dice_loss = self.dice_loss(matched_seg, matched_gt_mask)
#                 seg_loss = seg_bce_loss + seg_dice_loss
                
#                 total_loss += cls_loss + seg_loss
            
#             if num_valid > 0:
#                 total_loss /= num_valid

#             full_loss += total_loss * iter_weights[iter_idx]
        
#         return full_loss


# # 使用示例
# if __name__ == "__main__":
#     # 模拟您的数据
#     B = 2
#     num_queries = 30
#     H, W = 224, 224
#     num_classes = 62
#     num_gts_per_batch = [7, 5]  # 不同batch的GT数量
    
#     # 创建预测
#     outputs_cls = torch.randn(B, num_queries, num_classes)
#     outputs_seg = torch.randn(B, num_queries, H, W)
    
#     # 创建GT
#     gt_seg_cls = []
#     gt_seg_masks = []
    
#     for i in range(B):
#         num_gts = num_gts_per_batch[i]
#         gt_cls = np.random.randint(0, num_classes, (num_gts, 1))
#         gt_masks = np.random.randint(0, 2, (num_gts, H, W)).astype(np.float32)
#         gt_seg_cls.append(gt_cls)
#         gt_seg_masks.append(gt_masks)
    
#     print(f"outputs_cls shape: {outputs_cls.shape}")
#     print(f"outputs_seg shape: {outputs_seg.shape}")
#     print(f"gt_seg_cls[0] shape: {gt_seg_cls[0].shape}")
#     print(f"gt_seg_masks[0] shape: {gt_seg_masks[0].shape}")
    
#     # 使用损失函数
#     criterion = SimpleSegLossWithHungarian(num_classes=num_classes)
#     loss = criterion(outputs_cls, outputs_seg, gt_seg_cls, gt_seg_masks)
    
#     print(f"\nTotal loss: {loss.item():.4f}")


#########################################
# Copyright (c) Facebook, Inc. and its affiliates.
# Modified by Bowen Cheng from https://github.com/facebookresearch/detr/blob/master/models/matcher.py
"""
Modules to compute the matching cost and solve the corresponding LSAP.
"""
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.cuda.amp import autocast

from detectron2.projects.point_rend.point_features import point_sample


def batch_dice_loss(inputs: torch.Tensor, targets: torch.Tensor):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * torch.einsum("nc,mc->nm", inputs, targets)
    denominator = inputs.sum(-1)[:, None] + targets.sum(-1)[None, :]
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss


batch_dice_loss_jit = torch.jit.script(
    batch_dice_loss
)  # type: torch.jit.ScriptModule


def batch_sigmoid_ce_loss(inputs: torch.Tensor, targets: torch.Tensor):
    """
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    Returns:
        Loss tensor
    """
    hw = inputs.shape[1]

    pos = F.binary_cross_entropy_with_logits(
        inputs, torch.ones_like(inputs), reduction="none"
    )
    neg = F.binary_cross_entropy_with_logits(
        inputs, torch.zeros_like(inputs), reduction="none"
    )

    loss = torch.einsum("nc,mc->nm", pos, targets) + torch.einsum(
        "nc,mc->nm", neg, (1 - targets)
    )

    return loss / hw


batch_sigmoid_ce_loss_jit = torch.jit.script(
    batch_sigmoid_ce_loss
)  # type: torch.jit.ScriptModule


class SegHungarianMatcher(nn.Module):
    """This class computes an assignment between the targets and the predictions of the network

    For efficiency reasons, the targets don't include the no_object. Because of this, in general,
    there are more predictions than targets. In this case, we do a 1-to-1 matching of the best predictions,
    while the others are un-matched (and thus treated as non-objects).
    """

    def __init__(self, cost_class: float = 1, cost_mask: float = 1, cost_dice: float = 1, num_points: int = 0):
        """Creates the matcher

        Params:
            cost_class: This is the relative weight of the classification error in the matching cost
            cost_mask: This is the relative weight of the focal loss of the binary mask in the matching cost
            cost_dice: This is the relative weight of the dice loss of the binary mask in the matching cost
        """
        super().__init__()
        self.cost_class = cost_class
        self.cost_mask = cost_mask
        self.cost_dice = cost_dice

        assert cost_class != 0 or cost_mask != 0 or cost_dice != 0, "all costs cant be 0"

        self.num_points = num_points

    @torch.no_grad()
    def memory_efficient_forward(self, outputs, targets):
        """More memory-friendly matching"""
        bs, num_queries = outputs["pred_logits"].shape[:2]

        indices = []

        # Iterate through batch size
        for b in range(bs):

            out_prob = outputs["pred_logits"][b].softmax(-1)  # [num_queries, num_classes]
            tgt_ids = targets[b]["labels"]

            # Compute the classification cost. Contrary to the loss, we don't use the NLL,
            # but approximate it in 1 - proba[target class].
            # The 1 is a constant that doesn't change the matching, it can be ommitted.
            cost_class = -out_prob[:, tgt_ids]

            out_mask = outputs["pred_masks"][b]  # [num_queries, H_pred, W_pred]
            # gt masks are already padded when preparing target
            tgt_mask = targets[b]["masks"].to(out_mask)

            out_mask = out_mask[:, None]
            tgt_mask = tgt_mask[:, None]
            # all masks share the same set of points for efficient matching!
            point_coords = torch.rand(1, self.num_points, 2, device=out_mask.device)
            # get gt labels
            tgt_mask = point_sample(
                tgt_mask,
                point_coords.repeat(tgt_mask.shape[0], 1, 1),
                align_corners=False,
            ).squeeze(1)

            out_mask = point_sample(
                out_mask,
                point_coords.repeat(out_mask.shape[0], 1, 1),
                align_corners=False,
            ).squeeze(1)

            with autocast(enabled=False):
                out_mask = out_mask.float()
                tgt_mask = tgt_mask.float()
                # Compute the focal loss between masks
                cost_mask = batch_sigmoid_ce_loss_jit(out_mask, tgt_mask)

                # Compute the dice loss betwen masks
                cost_dice = batch_dice_loss_jit(out_mask, tgt_mask)
            
            # Final cost matrix
            C = (
                self.cost_mask * cost_mask
                + self.cost_class * cost_class
                + self.cost_dice * cost_dice
            )
            C = C.reshape(num_queries, -1).cpu()

            indices.append(linear_sum_assignment(C))

        return [
            (torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64))
            for i, j in indices
        ]

    @torch.no_grad()
    def forward(self, outputs, targets):
        """Performs the matching

        Params:
            outputs: This is a dict that contains at least these entries:
                 "pred_logits": Tensor of dim [batch_size, num_queries, num_classes] with the classification logits
                 "pred_masks": Tensor of dim [batch_size, num_queries, H_pred, W_pred] with the predicted masks

            targets: This is a list of targets (len(targets) = batch_size), where each target is a dict containing:
                 "labels": Tensor of dim [num_target_boxes] (where num_target_boxes is the number of ground-truth
                           objects in the target) containing the class labels
                 "masks": Tensor of dim [num_target_boxes, H_gt, W_gt] containing the target masks

        Returns:
            A list of size batch_size, containing tuples of (index_i, index_j) where:
                - index_i is the indices of the selected predictions (in order)
                - index_j is the indices of the corresponding selected targets (in order)
            For each batch element, it holds:
                len(index_i) = len(index_j) = min(num_queries, num_target_boxes)
        """
        return self.memory_efficient_forward(outputs, targets)

    def __repr__(self, _repr_indent=4):
        head = "Matcher " + self.__class__.__name__
        body = [
            "cost_class: {}".format(self.cost_class),
            "cost_mask: {}".format(self.cost_mask),
            "cost_dice: {}".format(self.cost_dice),
        ]
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)
    
# Copyright (c) Facebook, Inc. and its affiliates.
# Modified by Bowen Cheng from https://github.com/facebookresearch/detr/blob/master/models/detr.py
"""
MaskFormer criterion.
"""
import logging

import torch
import torch.nn.functional as F
from torch import nn

from detectron2.utils.comm import get_world_size
from detectron2.projects.point_rend.point_features import (
    get_uncertain_point_coords_with_randomness,
    point_sample,
)

from typing import List, Optional

import torch
import torch.distributed as dist
import torchvision
from torch import Tensor
import numpy as np

def _max_by_axis(the_list):
    # type: (List[List[int]]) -> List[int]
    maxes = the_list[0]
    for sublist in the_list[1:]:
        for index, item in enumerate(sublist):
            maxes[index] = max(maxes[index], item)
    return maxes


class NestedTensor(object):
    def __init__(self, tensors, mask: Optional[Tensor]):
        self.tensors = tensors
        self.mask = mask

    def to(self, device):
        # type: (Device) -> NestedTensor # noqa
        cast_tensor = self.tensors.to(device)
        mask = self.mask
        if mask is not None:
            assert mask is not None
            cast_mask = mask.to(device)
        else:
            cast_mask = None
        return NestedTensor(cast_tensor, cast_mask)

    def decompose(self):
        return self.tensors, self.mask

    def __repr__(self):
        return str(self.tensors)


def nested_tensor_from_tensor_list(tensor_list: List[Tensor]):
    # TODO make this more general
    if tensor_list[0].ndim == 3:
        if torchvision._is_tracing():
            # nested_tensor_from_tensor_list() does not export well to ONNX
            # call _onnx_nested_tensor_from_tensor_list() instead
            return _onnx_nested_tensor_from_tensor_list(tensor_list)

        # TODO make it support different-sized images
        max_size = _max_by_axis([list(img.shape) for img in tensor_list])
        # min_size = tuple(min(s) for s in zip(*[img.shape for img in tensor_list]))
        batch_shape = [len(tensor_list)] + max_size
        b, c, h, w = batch_shape
        dtype = tensor_list[0].dtype
        device = tensor_list[0].device
        tensor = torch.zeros(batch_shape, dtype=dtype, device=device)
        mask = torch.ones((b, h, w), dtype=torch.bool, device=device)
        for img, pad_img, m in zip(tensor_list, tensor, mask):
            pad_img[: img.shape[0], : img.shape[1], : img.shape[2]].copy_(img)
            m[: img.shape[1], : img.shape[2]] = False
    else:
        raise ValueError("not supported")
    return NestedTensor(tensor, mask)


# _onnx_nested_tensor_from_tensor_list() is an implementation of
# nested_tensor_from_tensor_list() that is supported by ONNX tracing.
@torch.jit.unused
def _onnx_nested_tensor_from_tensor_list(tensor_list: List[Tensor]) -> NestedTensor:
    max_size = []
    for i in range(tensor_list[0].dim()):
        max_size_i = torch.max(
            torch.stack([img.shape[i] for img in tensor_list]).to(torch.float32)
        ).to(torch.int64)
        max_size.append(max_size_i)
    max_size = tuple(max_size)

    # work around for
    # pad_img[: img.shape[0], : img.shape[1], : img.shape[2]].copy_(img)
    # m[: img.shape[1], :img.shape[2]] = False
    # which is not yet supported in onnx
    padded_imgs = []
    padded_masks = []
    for img in tensor_list:
        padding = [(s1 - s2) for s1, s2 in zip(max_size, tuple(img.shape))]
        padded_img = torch.nn.functional.pad(img, (0, padding[2], 0, padding[1], 0, padding[0]))
        padded_imgs.append(padded_img)

        m = torch.zeros_like(img[0], dtype=torch.int, device=img.device)
        padded_mask = torch.nn.functional.pad(m, (0, padding[2], 0, padding[1]), "constant", 1)
        padded_masks.append(padded_mask.to(torch.bool))

    tensor = torch.stack(padded_imgs)
    mask = torch.stack(padded_masks)

    return NestedTensor(tensor, mask=mask)


def is_dist_avail_and_initialized():
    if not dist.is_available():
        return False
    if not dist.is_initialized():
        return False
    return True


def dice_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
    ):
    """
    Compute the DICE loss, similar to generalized IOU for masks
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    """
    inputs = inputs.sigmoid()
    inputs = inputs.flatten(1)
    numerator = 2 * (inputs * targets).sum(-1)
    denominator = inputs.sum(-1) + targets.sum(-1)
    loss = 1 - (numerator + 1) / (denominator + 1)
    return loss.sum() / num_masks


dice_loss_jit = torch.jit.script(
    dice_loss
)  # type: torch.jit.ScriptModule


def sigmoid_ce_loss(
        inputs: torch.Tensor,
        targets: torch.Tensor,
        num_masks: float,
    ):
    """
    Args:
        inputs: A float tensor of arbitrary shape.
                The predictions for each example.
        targets: A float tensor with the same shape as inputs. Stores the binary
                 classification label for each element in inputs
                (0 for the negative class and 1 for the positive class).
    Returns:
        Loss tensor
    """
    loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")

    return loss.mean(1).sum() / num_masks


sigmoid_ce_loss_jit = torch.jit.script(
    sigmoid_ce_loss
)  # type: torch.jit.ScriptModule


def calculate_uncertainty(logits):
    """
    We estimate uncerainty as L1 distance between 0.0 and the logit prediction in 'logits' for the
        foreground class in `classes`.
    Args:
        logits (Tensor): A tensor of shape (R, 1, ...) for class-specific or
            class-agnostic, where R is the total number of predicted masks in all images and C is
            the number of foreground classes. The values are logits.
    Returns:
        scores (Tensor): A tensor of shape (R, 1, ...) that contains uncertainty scores with
            the most uncertain locations having the highest uncertainty score.
    """
    assert logits.shape[1] == 1
    gt_class_logits = logits.clone()
    return -(torch.abs(gt_class_logits))


class SegSetCriterion(nn.Module):
    """This class computes the loss for DETR.
    The process happens in two steps:
        1) we compute hungarian assignment between ground truth boxes and the outputs of the model
        2) we supervise each pair of matched ground-truth / prediction (supervise class and box)
    """

    def __init__(self, num_classes, matcher, weight_dict, eos_coef, losses,
                 num_points, oversample_ratio, importance_sample_ratio):
        """Create the criterion.
        Parameters:
            num_classes: number of object categories, omitting the special no-object category
            matcher: module able to compute a matching between targets and proposals
            weight_dict: dict containing as key the names of the losses and as values their relative weight.
            eos_coef: relative classification weight applied to the no-object category
            losses: list of all the losses to be applied. See get_loss for list of available losses.
        """
        super().__init__()
        self.num_classes = num_classes
        self.matcher = matcher
        self.weight_dict = weight_dict
        self.eos_coef = eos_coef
        self.losses = losses
        empty_weight = torch.ones(self.num_classes + 1)
        empty_weight[-1] = self.eos_coef
        self.register_buffer("empty_weight", empty_weight)

        # pointwise mask loss parameters
        self.num_points = num_points
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio

    def loss_labels(self, outputs, targets, indices, num_masks):
        """Classification loss (NLL)
        targets dicts must contain the key "labels" containing a tensor of dim [nb_target_boxes]
        """
        assert "pred_logits" in outputs
        src_logits = outputs["pred_logits"].float()

        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(
            src_logits.shape[:2], self.num_classes, dtype=torch.int64, device=src_logits.device
        )
        target_classes[idx] = target_classes_o

        loss_ce = F.cross_entropy(src_logits.transpose(1, 2), target_classes, self.empty_weight)
        losses = {"loss_ce": loss_ce}
        return losses
    
    def loss_masks(self, outputs, targets, indices, num_masks):
        """Compute the losses related to the masks: the focal loss and the dice loss.
        targets dicts must contain the key "masks" containing a tensor of dim [nb_target_boxes, h, w]
        """
        assert "pred_masks" in outputs

        src_idx = self._get_src_permutation_idx(indices)
        tgt_idx = self._get_tgt_permutation_idx(indices)
        src_masks = outputs["pred_masks"]
        src_masks = src_masks[src_idx]
        masks = [t["masks"] for t in targets]
        # TODO use valid to mask invalid areas due to padding in loss
        target_masks, valid = nested_tensor_from_tensor_list(masks).decompose()
        target_masks = target_masks.to(src_masks)
        target_masks = target_masks[tgt_idx]

        # No need to upsample predictions as we are using normalized coordinates :)
        # N x 1 x H x W
        src_masks = src_masks[:, None]
        target_masks = target_masks[:, None]

        with torch.no_grad():
            # sample point_coords
            point_coords = get_uncertain_point_coords_with_randomness(
                src_masks,
                lambda logits: calculate_uncertainty(logits),
                self.num_points,
                self.oversample_ratio,
                self.importance_sample_ratio,
            )
            # get gt labels
            point_labels = point_sample(
                target_masks,
                point_coords,
                align_corners=False,
            ).squeeze(1)

        point_logits = point_sample(
            src_masks,
            point_coords,
            align_corners=False,
        ).squeeze(1)

        losses = {
            "loss_mask": sigmoid_ce_loss_jit(point_logits, point_labels, num_masks),
            "loss_dice": dice_loss_jit(point_logits, point_labels, num_masks),
        }

        del src_masks
        del target_masks
        return losses

    def _get_src_permutation_idx(self, indices):
        # permute predictions following indices
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

    def _get_tgt_permutation_idx(self, indices):
        # permute targets following indices
        batch_idx = torch.cat([torch.full_like(tgt, i) for i, (_, tgt) in enumerate(indices)])
        tgt_idx = torch.cat([tgt for (_, tgt) in indices])
        return batch_idx, tgt_idx

    def get_loss(self, loss, outputs, targets, indices, num_masks):
        loss_map = {
            'labels': self.loss_labels,
            'masks': self.loss_masks,
        }
        assert loss in loss_map, f"do you really want to compute {loss} loss?"
        return loss_map[loss](outputs, targets, indices, num_masks)

    def forward(self, outputs, targets):
        """This performs the loss computation.
        Parameters:
             outputs: dict of tensors, see the output specification of the model for the format
             targets: list of dicts, such that len(targets) == batch_size.
                      The expected keys in each dict depends on the losses applied, see each loss' doc
        """
        outputs_without_aux = {k: v for k, v in outputs.items() if k != "aux_outputs"}

        # Retrieve the matching between the outputs of the last layer and the targets
        indices = self.matcher(outputs_without_aux, targets)

        # Compute the average number of target boxes accross all nodes, for normalization purposes
        num_masks = sum(len(t["labels"]) for t in targets)
        num_masks = torch.as_tensor(
            [num_masks], dtype=torch.float, device=next(iter(outputs.values())).device
        )
        if is_dist_avail_and_initialized():
            torch.distributed.all_reduce(num_masks)
        num_masks = torch.clamp(num_masks / get_world_size(), min=1).item()

        # Compute all the requested losses
        losses = {}
        for loss in self.losses:
            losses.update(self.get_loss(loss, outputs, targets, indices, num_masks))

        # In case of auxiliary losses, we repeat this process with the output of each intermediate layer.
        if "aux_outputs" in outputs:
            for i, aux_outputs in enumerate(outputs["aux_outputs"]):
                indices = self.matcher(aux_outputs, targets)
                for loss in self.losses:
                    l_dict = self.get_loss(loss, aux_outputs, targets, indices, num_masks)
                    l_dict = {k + f"_{i}": v for k, v in l_dict.items()}
                    losses.update(l_dict)

        return losses

    def __repr__(self):
        head = "Criterion " + self.__class__.__name__
        body = [
            "matcher: {}".format(self.matcher.__repr__(_repr_indent=8)),
            "losses: {}".format(self.losses),
            "weight_dict: {}".format(self.weight_dict),
            "num_classes: {}".format(self.num_classes),
            "eos_coef: {}".format(self.eos_coef),
            "num_points: {}".format(self.num_points),
            "oversample_ratio: {}".format(self.oversample_ratio),
            "importance_sample_ratio: {}".format(self.importance_sample_ratio),
        ]
        _repr_indent = 4
        lines = [head] + [" " * _repr_indent + line for line in body]
        return "\n".join(lines)
    
from typing import List, Dict, Tuple
# 适配您当前代码的简化版本
class SimpleSegLossWithHungarian(nn.Module):
    """
    简化的分割损失，适配您的数据格式：
    - outputs_cls_list: list of [B, num_queries, num_classes] 例如 [2, 30, 62]
    - outputs_seg_list: list of [B, num_queries, H, W] 例如 [2, 30, 224, 224]
    - gt_seg_cls: list of arrays, each [num_gts, 1] 或 [num_gts]
    - gt_seg_masks: list of arrays, each [num_gts, H, W] 例如 [7, 224, 224]
    """
    def __init__(self, 
                 num_classes: int = 62,
                 cost_class: float = 2.0,
                 cost_mask: float = 5.0,
                 cost_dice: float = 5.0,
                 num_points: int = 12544,
                 eos_coef: float = 0.1,
                 losses: List[str] = ["labels", "masks"],
                 weight_dict: Dict[str, float] = None,
                 oversample_ratio: float = 3.0,
                 importance_sample_ratio: float = 0.75):
        """
        Args:
            num_classes: 类别数量（包括背景？）
            cost_class: 匈牙利匹配中分类损失的权重
            cost_mask: 匈牙利匹配中mask损失的权重
            cost_dice: 匈牙利匹配中dice损失的权重
            num_points: 点采样数量
            eos_coef: 无物体类别的相对分类权重
            losses: 要计算的损失列表
            weight_dict: 损失权重字典
            oversample_ratio: 不确定点过采样比例
            importance_sample_ratio: 重要点采样比例
        """
        super().__init__()
        self.num_classes = num_classes
        
        # 创建匹配器
        self.matcher = SegHungarianMatcher(
            cost_class=cost_class,
            cost_mask=cost_mask,
            cost_dice=cost_dice,
            num_points=min(num_points, 12544)  # 限制最大点数
        )
        
        # 设置损失权重
        if weight_dict is None:
            weight_dict = {
                "loss_ce": 2.0,
                "loss_mask": 5.0,
                "loss_dice": 5.0
            }
        
        # 创建损失计算器
        self.criterion = SegSetCriterion(
            num_classes=num_classes,
            matcher=self.matcher,
            weight_dict=weight_dict,
            eos_coef=eos_coef,
            losses=losses,
            num_points=num_points,
            oversample_ratio=oversample_ratio,
            importance_sample_ratio=importance_sample_ratio
        )
    
    def _prepare_targets(self, gt_cls_list: List, gt_mask_list: List, device: torch.device):
        """
        准备目标数据，转换为模型期望的格式
        
        Args:
            gt_cls_list: list of tensors/ndarrays, each [num_gts] 或 [num_gts, 1]
            gt_mask_list: list of tensors/ndarrays, each [num_gts, H, W]
            device: 目标设备
            
        Returns:
            targets: list of dict，每个dict包含"labels"和"masks"
        """
        targets = []
        
        for i in range(len(gt_cls_list)):
            # 处理labels
            labels = gt_cls_list[i]
            if isinstance(labels, np.ndarray):
                labels = torch.from_numpy(labels)
            if labels.dim() == 2 and labels.shape[1] == 1:
                labels = labels.squeeze(1)
            # 确保labels是long类型
            labels = labels.long().to(device)
            
            # 处理masks
            masks = gt_mask_list[i]
            if isinstance(masks, np.ndarray):
                masks = torch.from_numpy(masks)
            if masks.dim() == 4 and masks.shape[1] == 1:
                masks = masks.squeeze(1)
            # 确保masks是float类型，值在[0,1]范围
            masks = masks.float().to(device)
            
            targets.append({
                "labels": labels,
                "masks": masks
            })
        
        return targets
    
    def _prepare_outputs(self, cls_output: torch.Tensor, seg_output: torch.Tensor):
        """
        准备模型输出，转换为criterion期望的格式
        
        Args:
            cls_output: [B, num_queries, num_classes]
            seg_output: [B, num_queries, H, W]
            
        Returns:
            outputs: dict包含"pred_logits"和"pred_masks"
        """
        # 确保数据类型正确
        cls_output = cls_output.float()
        seg_output = seg_output.float()
        
        return {
            "pred_logits": cls_output,
            "pred_masks": seg_output
        }
    
    def forward(self, 
                outputs_cls_list: List[torch.Tensor], 
                outputs_seg_list: List[torch.Tensor], 
                gt_seg_cls: List,
                gt_seg_masks: List,
                aux_loss: bool = True,
                iter_weights: List[float] = None) -> torch.Tensor:
        """
        计算匈牙利匹配损失
        
        Args:
            outputs_cls_list: 列表，每个元素为[B, num_queries, num_classes]
            outputs_seg_list: 列表，每个元素为[B, num_queries, H, W]
            gt_seg_cls: 列表，每个元素为[num_gts] 或 [num_gts, 1]
            gt_seg_masks: 列表，每个元素为[num_gts, H, W]
            aux_loss: 是否使用辅助损失（中间层输出）
            iter_weights: 各迭代层输出的权重列表，默认为均匀分布
            
        Returns:
            total_loss: 总损失
        """
        # 确保输入列表长度一致
        assert len(outputs_cls_list) == len(outputs_seg_list), \
            "cls and seg output lists must have same length"
        
        # 设置默认权重
        if iter_weights is None:
            num_iters = len(outputs_cls_list)
            # iter_weights = [1.0 / num_iters] * num_iters
            iter_weights = [1]
        
        device = outputs_cls_list[0].device
        
        # 准备目标数据
        targets = self._prepare_targets(gt_seg_cls, gt_seg_masks, device)
        
        # 构建完整输出
        outputs = self._prepare_outputs(outputs_cls_list[-1], outputs_seg_list[-1])
        
        # 添加辅助输出
        if aux_loss and len(outputs_cls_list) > 1:
            aux_outputs = []
            for i in range(len(outputs_cls_list) - 1):
                aux_outputs.append(
                    self._prepare_outputs(outputs_cls_list[i], outputs_seg_list[i])
                )
            outputs["aux_outputs"] = aux_outputs
        
        # 计算损失
        losses = self.criterion(outputs, targets)
        
        # 加权求和
        total_loss = 0.0
        
        # 计算主损失
        for loss_name, loss_value in losses.items():
            if not loss_name.startswith("loss_"):
                continue
            
            # 处理辅助损失
            if "_" in loss_name and not loss_name.endswith("_0"):
                # 辅助损失的格式如 "loss_mask_0", "loss_mask_1" 等
                parts = loss_name.rsplit("_", 1)
                if len(parts) == 2 and parts[1].isdigit():
                    iter_idx = int(parts[1])
                    if iter_idx < len(iter_weights):
                        weight = iter_weights[iter_idx]
                    else:
                        weight = 0.0
                    
                    loss_weight = self.criterion.weight_dict.get(parts[0], 1.0)
                    total_loss += loss_value * loss_weight * weight
                else:
                    loss_weight = self.criterion.weight_dict.get(loss_name, 1.0)
                    total_loss += loss_value * loss_weight
            else:
                # 主损失
                loss_weight = self.criterion.weight_dict.get(loss_name, 1.0)
                total_loss += loss_value * loss_weight
        
        return total_loss
    
    def forward_single_stage(self,
                            outputs_cls: torch.Tensor,
                            outputs_seg: torch.Tensor,
                            gt_seg_cls: List,
                            gt_seg_masks: List) -> Dict[str, torch.Tensor]:
        """
        单阶段前向传播，返回详细损失（用于调试）
        
        Args:
            outputs_cls: [B, num_queries, num_classes]
            outputs_seg: [B, num_queries, H, W]
            gt_seg_cls: 列表，每个元素为[num_gts]
            gt_seg_masks: 列表，每个元素为[num_gts, H, W]
            
        Returns:
            losses_dict: 包含各项损失的字典
        """
        device = outputs_cls.device
        
        # 准备数据
        targets = self._prepare_targets(gt_seg_cls, gt_seg_masks, device)
        outputs = self._prepare_outputs(outputs_cls, outputs_seg)
        
        # 计算损失
        losses = self.criterion(outputs, targets)
        
        return losses