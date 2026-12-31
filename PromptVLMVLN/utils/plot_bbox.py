import cv2
import numpy as np
import torch
from matplotlib import pyplot as plt

object_list = ['Fixed-wing Aircraft', 'Private Aircraft', 'Cargo Plane', 'Helicopter', 
                       'Passenger Vehicle', 'Private Car', 'Bus', 'Pickup Truck', 'Utility Truck',
                         'Truck', 'Cargo Truck', 'Truck w/Box', 'Truck Tractor', 'Trailer', 'Truck w/Flatbed', 
                         'Truck w/Liquid', 'Crane Truck', 'Railway Vehicle', 'Passenger Car', 'Cargo Car', 'Flat Car', 
                         'Tank car', 'Locomotive', 'Maritime Vessel', 'Motorboat', 'Sailboat', 'Tugboat', 'Barge', 
                         'Fishing Vessel', 'Ferry', 'Yacht', 'Container Ship', 'Oil Tanker', 'Engineering Vehicle', 
                         'Tower crane', 'Container Crane', 'Reach Stacker', 'Straddle Carrier', 'Mobile Crane', 'Dump Truck', 
                         'Haul Truck', 'Scraper/Tractor', 'Front loader/Bulldozer', 'Excavator', 'Cement Mixer', 'Ground Grader', 
                         'Hut/Tent', 'Shed', 'Building', 'Aircraft Hangar', 'Damaged Building', 'Facility', 'Construction Site', 'Vehicle Lot', 
                         'Helipad', 'Storage Tank', 'Shipping container lot', 'Shipping Container', 'Pylon', 'Tower','background']

def filter_predictions(outputs, batch_idx=0, threshold=0.7):
    """
    过滤预测结果，返回分离的组件
    
    Args:
        outputs: list of dict, 每个dict包含'instances' key
        batch_idx: 批次索引
        threshold: 置信度阈值
    
    Returns:
        boxes: 过滤后的边界框 [N, 4]
        labels: 过滤后的类别标签 [N]
        scores: 过滤后的置信度 [N]
    """
    instances = outputs[batch_idx]['instances']
    
    # 获取预测信息
    scores = instances.scores
    pred_boxes = instances.pred_boxes.tensor  # 转换为tensor
    pred_classes = instances.pred_classes
    
    # 根据阈值过滤
    keep = scores > threshold

    boxes = pred_boxes[keep]
    labels = pred_classes[keep]
    scores = scores[keep]
    
    return boxes, labels, scores

def unnormalize_bbox(bbox, img_size):
    """
    bbox: [cx, cy, w, h] (0~1)
    img_size: (width, height)
    """
    cx, cy, w, h = bbox
    w_pixels = w * img_size[0]
    h_pixels = h * img_size[1]
    xmin = (cx - w/2) * img_size[0]
    ymin = (cy - h/2) * img_size[1]
    xmax = xmin + w_pixels
    ymax = ymin + h_pixels
    return [xmin, ymin, xmax, ymax]

def nms_bbox(labels, boxes, scores, iou_thresh=0.5):
    import torchvision.ops as ops
    #------------------------------------------#
    #   获得预测结果中包含的所有种类
    #------------------------------------------#
    # print(boxes.shape, labels.shape, scores.shape)
    detections = torch.cat((boxes,  scores.unsqueeze(1), labels.unsqueeze(1)), 1)
    unique_labels = detections[:, -1].cpu().unique()

    labels_list, boxes_list, scores_list = [], [], []
    for c in unique_labels:
        #------------------------------------------#
        #   获得某一类得分筛选后全部的预测结果
        #------------------------------------------#
        detections_class = detections[detections[:, -1] == c]

        # print(detections_class.shape)
        #------------------------------------------#
        #   使用官方自带的非极大抑制会速度更快一些！
        #   筛选出一定区域内，属于同一种类得分最大的框
        #------------------------------------------#
        keep = ops.nms(
            detections_class[:, :4],
            detections_class[:, 4],
            iou_thresh
        )
        max_detections = detections_class[keep]
        # print(max_detections.shape)
        boxes_list.append(max_detections[:,:4])
        scores_list.append(max_detections[:,4])
        labels_list.append(max_detections[:,5])


    # print(boxes_list[0].shape)
    return torch.concat(boxes_list,dim=0), torch.concat(labels_list,dim=0), torch.concat(scores_list,dim=0)

def plot_detr_bbox_plt(images, obs, t, bbox_ouputs, save_path_prefix, select_data=None, threshold=0.7):
    for batch_idx in range(len(obs)):
        save_path = '{}_{}_{}_{}.jpg'.format(save_path_prefix,obs[batch_idx]['map_name'],obs[batch_idx]['route_index'],t)
        if select_data is None:
            pass
        else:
            if select_data in save_path:
                pass
            else:
                continue
        
        image = images[batch_idx,...].transpose(1,2,0)/255.
        image = np.clip(image,0,1)
        # print(image.shape,image.max())
        # print(outputs['pred_boxes'].shape)
        fig, ax = plt.subplots(1)
        ax.imshow(image)
        
        # 过滤预测结果
        boxes, labels, scores = filter_predictions(bbox_ouputs, batch_idx, threshold)

        # print(boxes)
        # print(boxes.shape)
        # boxes, labels, scores = nms_bbox(labels, boxes, scores, iou_thresh=0.5)
        # print(boxes.shape)
        
        for box, label, score in zip(boxes, labels, scores):
            # print(label, score)
            # filter background
            if label == 60:
                continue

            # 坐标转换
            # xmin, ymin, xmax, ymax = unnormalize_bbox(box.cpu().detach().numpy(), (image.shape[1], image.shape[0]))
            box = box.cpu().detach().numpy()
            xmin, ymin, xmax, ymax = box[0], box[1], box[2], box[3]
            
            # 创建矩形Patch
            rect = plt.Rectangle(
                (xmin, ymin), xmax-xmin, ymax-ymin,
                linewidth=2, edgecolor='lime', facecolor='none'
            )
            ax.add_patch(rect)
            
            # 添加标签
            class_names = object_list
            text = f"{class_names[int(label)]}: {score:.2f}"
            ax.text(xmin, ymin-5, text, 
                fontsize=8, color='white',
                bbox=dict(facecolor='lime', alpha=0.5))
        
        plt.axis('off')
        plt.show()
        # plt.savefig(save_path)

def plot_gt_bbox_plt(images, obs, t, bbox_ouputs, save_path_prefix, select_data=None, threshold=0.7):
    for batch_idx in range(images.shape[0]):
        save_path = '{}_{}_{}_{}.jpg'.format(save_path_prefix,obs[batch_idx]['map_name'],obs[batch_idx]['route_index'],t)
        if select_data is None:
            pass
        else:
            if select_data in save_path:
                pass
            else:
                continue
        
        image = images[batch_idx,...].transpose(1,2,0)/255.
        image = np.clip(image,0,1)
        # print(image.shape,image.max())
        # print(outputs['pred_boxes'].shape)
        fig, ax = plt.subplots(1)
        ax.imshow(image)
        
        # 过滤预测结果
        boxes, labels, scores = bbox_ouputs['pred_boxes'], bbox_ouputs['pred_logits'], np.ones_like(bbox_ouputs['pred_logits'])

        # print(boxes.shape)
        # boxes, labels, scores = nms_bbox(labels, boxes, scores, iou_thresh=0.5)
        # print(boxes.shape)
        
        for box, label in zip(boxes, labels):
            
            # 坐标转换
            xmin, ymin, xmax, ymax = unnormalize_bbox(box.cpu().detach().numpy(), (image.shape[1], image.shape[0]))
            
            # 创建矩形Patch
            rect = plt.Rectangle(
                (xmin, ymin), xmax-xmin, ymax-ymin,
                linewidth=2, edgecolor='lime', facecolor='none'
            )
            ax.add_patch(rect)
            
            # 添加标签
            class_names = object_list
            text = f"{class_names[int(label)]}"
            ax.text(xmin, ymin-5, text, 
                fontsize=8, color='white',
                bbox=dict(facecolor='lime', alpha=0.5))
        
        plt.axis('off')
        plt.show()
        # plt.savefig(save_path)