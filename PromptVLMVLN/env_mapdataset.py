import importlib
import json
import os
import pkgutil
import random
import sys
import numpy as np
from collections import defaultdict
import torch
from functools import lru_cache
import cv2

@lru_cache(maxsize=64)
def _load_map_image(img_path):
    return cv2.imread(img_path, 1)
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from typing import Tuple, List
import shapely
import shapely.geometry
from shapely.geometry import Point, Polygon, LineString, MultiPoint
from shapely.ops import nearest_points
from detectron2.structures import BoxMode, Instances, Boxes
import base64
import time


def _ensure_numpy_core_compat():
    """Make npz files pickled by NumPy 2.x loadable on NumPy 1.x."""
    if hasattr(np, "_core"):
        return
    sys.modules.setdefault("numpy._core", np.core)
    for module in pkgutil.iter_modules(np.core.__path__):
        try:
            sys.modules["numpy._core." + module.name] = importlib.import_module(
                "numpy.core." + module.name
            )
        except (ImportError, OSError):
            pass


class ObjInfoDataSet(Dataset):
    def __init__(self, dataset_dir):
        self.dataset_dir = dataset_dir

        self.object_name_list = ['Fixed-wing Aircraft', 'Private Aircraft', 'Cargo Plane', 'Helicopter', 
                    'Passenger Vehicle', 'Private Car', 'Bus', 'Pickup Truck', 'Utility Truck',
                        'Truck', 'Cargo Truck', 'Truck w/Box', 'Truck Tractor', 'Trailer', 'Truck w/Flatbed', 
                        'Truck w/Liquid', 'Crane Truck', 'Railway Vehicle', 'Passenger Car', 'Cargo Car', 'Flat Car', 
                        'Tank car', 'Locomotive', 'Maritime Vessel', 'Motorboat', 'Sailboat', 'Tugboat', 'Barge', 
                        'Fishing Vessel', 'Ferry', 'Yacht', 'Container Ship', 'Oil Tanker', 'Engineering Vehicle', 
                        'Tower crane', 'Container Crane', 'Reach Stacker', 'Straddle Carrier', 'Mobile Crane', 'Dump Truck', 
                        'Haul Truck', 'Scraper/Tractor', 'Front loader/Bulldozer', 'Excavator', 'Cement Mixer', 'Ground Grader', 
                        'Hut/Tent', 'Shed', 'Building', 'Aircraft Hangar', 'Damaged Building', 'Facility', 'Construction Site', 'Vehicle Lot', 
                        'Helipad', 'Storage Tank', 'Shipping container lot', 'Shipping Container', 'Pylon', 'Tower' ,'Background']

        self.data = json.load(open(dataset_dir))[0]
        print('obj info len:',len(self.data))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]
    

class SegInfoDataSet(Dataset):
    def __init__(self, dataset_dir):
        self.dataset_dir = dataset_dir

        _ensure_numpy_core_compat()
        self.data = np.load(dataset_dir, allow_pickle=True)
        print('seg info len:',len(self.data))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

import h5py
class SimulatorMapDataSet(object):
    def __init__(self, input_batch, seg_dir, dataset_type, num_queries, is_load=False, is_load_seg= False, use_detect=True, use_seg=True, train_obj_dataset=None, dataset_dir=None):
        self.num_queries = num_queries
        self.batch = input_batch
        self.seg_dir = seg_dir
        self.dataset_dir = dataset_dir

        self.is_load = is_load
        self.use_detect = use_detect
        self.train_obj_dataset = train_obj_dataset

        self.is_load_seg = is_load_seg
        self.use_seg = use_seg

        self.object_name_list = ['Fixed-wing Aircraft', 'Private Aircraft', 'Cargo Plane', 'Helicopter', 
                    'Passenger Vehicle', 'Private Car', 'Bus', 'Pickup Truck', 'Utility Truck',
                        'Truck', 'Cargo Truck', 'Truck w/Box', 'Truck Tractor', 'Trailer', 'Truck w/Flatbed', 
                        'Truck w/Liquid', 'Crane Truck', 'Railway Vehicle', 'Passenger Car', 'Cargo Car', 'Flat Car', 
                        'Tank car', 'Locomotive', 'Maritime Vessel', 'Motorboat', 'Sailboat', 'Tugboat', 'Barge', 
                        'Fishing Vessel', 'Ferry', 'Yacht', 'Container Ship', 'Oil Tanker', 'Engineering Vehicle', 
                        'Tower crane', 'Container Crane', 'Reach Stacker', 'Straddle Carrier', 'Mobile Crane', 'Dump Truck', 
                        'Haul Truck', 'Scraper/Tractor', 'Front loader/Bulldozer', 'Excavator', 'Cement Mixer', 'Ground Grader', 
                        'Hut/Tent', 'Shed', 'Building', 'Aircraft Hangar', 'Damaged Building', 'Facility', 'Construction Site', 'Vehicle Lot', 
                        'Helipad', 'Storage Tank', 'Shipping container lot', 'Shipping Container', 'Pylon', 'Tower' ,'Background']

        # for storing the complete remotesencing images and attention maps;
        self.map_batch = {}
        self.obj_batch = {}
        self.seg_batch = {}

        self.view_size = (224,224)

        # for dataset-L, set 48 * 48, for dataset-S, set 44*44
        dataset_type = 'data_small'
        if dataset_type == 'data_large_scale':
            self.filter_obj_size_thresheld = 44*44
        elif dataset_type == 'data_small':
            self.filter_obj_size_thresheld = 48*48
        else:
            print('warning: your should set new thresheld  (filter_obj_size_thresheld)  in currnt dataset !!!!!!')
            # self.filter_obj_size_thresheld = 48*48

        self.use_contrastive_description = False

        # load images and attention maps;
        self._load_images_maps()
        # NOTE: the legacy training augmentation transform is intentionally NOT
        # built here.  _get_obs() never applied it (``img_aug`` is unused), and
        # constructing it only emitted a misleading albumentations RandomFog
        # warning.  Prompt-VLM images go through warp -> CLAHE -> annotations.
        # self.aug_transform = self._init_aug_transform()


    def rle_to_binary_mask(self, rle):
        """
        将RLE编码解码回二值掩码
        
        Args:
            rle: RLE编码的字典或数组，包含'counts'和'size'字段
        
        Returns:
            binary_mask: 二值掩码 (H, W) numpy数组，值为0或1
        """
            
        # 处理可能的0维数组
        if isinstance(rle, np.ndarray) and rle.shape == ():
            rle = rle.item()
            
        counts = rle['counts']
        size = rle['size']  # [height, width]

        # 处理counts可能是bytes的情况
        if isinstance(counts, bytes):
            counts = list(counts)
        
        # 重建像素序列
        mask = np.zeros(np.prod(size), dtype=np.uint8)
        start = 0
        for i, count in enumerate(counts):
            if i % 2 == 1:  # 奇数索引对应前景像素（值为1）
                mask[start:start+count] = 1
            start += count
            
        return mask.reshape(size)

    def batch_rle_to_masks(self, rles_list):
        """
        批量将RLE列表转换为二值掩码列表
        
        Args:
            rles_list: RLE编码列表
        
        Returns:
            masks_list: 二值掩码列表
        """
        masks = []
        # print('len:',len(rles_list))
        for rle in rles_list:
            mask = self.rle_to_binary_mask(rle)
            
            masks.append(mask)
            # mask_center.append((center_x, center_y))
        return masks

    def load_segmentation_data(self, map_name, min_size_threshold):
        npz_path = os.path.join(self.dataset_dir.replace('train_images', 'seg_labels0813'), map_name + '.npz')
        
        # npz_path = os.path.join(self.dataset_dir.replace('train_images', 'filtered_seg_labels_v2'), map_name + '.npz')
        # npz_path = os.path.join(self.dataset_dir.replace('train_images', 'seg_labels'), map_name + '.npz')
        _ensure_numpy_core_compat()
        data = np.load(npz_path, allow_pickle=True)

        # print('data:',data.keys())

        masks_rle = data['masks_rle']
        scores = data['scores']
        class_ids = data['class_ids']
        # time1 = time.time()
        # binary_masks = self.batch_rle_to_masks(masks_rle)
        # time2 = time.time()
        # print('convert sot time:',(time2 - time1), len(masks_rle))
        # print('scores:',len(scores))
        scores = scores.tolist()
        class_ids = class_ids.tolist()

        if 'center' not in data.keys():
            # print('center not in')
            mask_center = []
            binary_masks = self.batch_rle_to_masks(masks_rle)
            for mask in binary_masks:
                if mask is not None and np.count_nonzero(mask) > 0:
                    y_indices, x_indices = np.where(mask > 0)
                    center_x = (x_indices.max() + x_indices.min()) / 2
                    center_y = (y_indices.max() + y_indices.min()) / 2
                    mask_center.append((center_x, center_y))
                else:
                    mask_center.append((0, 0))
        else:
            mask_center = data['center']
        # return binary_masks, class_ids, scores, mask_center
        return masks_rle, class_ids, scores, mask_center



    def _load_images_maps(self):
        used_map_names = set()
        for item in self.batch:
            map_name = item['map_name']

            # 加载分割数据（使用原始图像尺寸）
            if self.use_seg:
                seg_name = '{}_{}'.format(item['map_name'], item['route_index'])
                # seg_main_pth = './tmp_teacher_seg_info_data_small'
                # seg_file_path = os.path.join(seg_main_pth, seg_name + '.npz')
                if  self.is_load_seg:
                    # seg_masks, 
                    time1 = time.time()
                    masks_rle, seg_class_ids, seg_scores, seg_center = self.load_segmentation_data(
                        map_name, 
                        min_size_threshold=self.filter_obj_size_thresheld
                    )
                    time2 = time.time()
                    # print('time:',(time2 - time1))
                    # seg_masks, 
                    self.seg_batch[map_name] = (masks_rle, seg_class_ids, seg_scores, seg_center)

                    # # # 可视化：在原图上绘制所有分割掩码
                    # if len(seg_center) > 0:
                    #     self._visualize_segmentation_on_original(map_name, im, seg_masks, seg_class_ids, seg_scores, seg_center)
                    # else:
                    #     print(' no seg info !')
                else:
                    # # time1 = time.time()
                    # seg_info = np.load(seg_file_path, allow_pickle=True)
                    # # time2 = time.time()
                    # # print('seg time:',(time2 - time1))
                    # # print('load seg_name:',seg_name)
                    # # print('seg_info:',seg_info['info'])
                    # self.seg_batch[seg_name] = seg_info['info']


                    seg_name = '{}_{}'.format(item['map_name'], item['route_index'])
                    seg_main_pthv2 = self.seg_dir
                    h5_path = os.path.join(seg_main_pthv2, seg_name + '.h5')
                 
                    self.seg_batch[seg_name] = {}
                    with h5py.File(h5_path, 'r') as f:
                        for step_key in f.keys():
                            step_group = f[step_key]
                            
                            # 加载masks和class_ids
                            masks = step_group['masks'][:]  # (N, H, W)
                            class_ids = step_group['class_ids'][:]  # (N,)
                            step = int(step_group.attrs['step'])
                            
                            # 转换为原格式（列表形式）
                            if len(masks) > 0:
                                # 将 (N, H, W) 转换为列表
                                seg_masks_list = [masks[i] for i in range(masks.shape[0])]
                                seg_class_ids_list = class_ids.tolist()
                            else:
                                seg_masks_list = []
                                seg_class_ids_list = []
                            
                            self.seg_batch[seg_name][step] = {
                                'seg_masks': seg_masks_list,
                                'seg_class_ids': seg_class_ids_list,
                                'step': str(step)
                            }

            
            if map_name not in used_map_names:
                used_map_names.add(map_name)
                if map_name not in self.map_batch:
                    # 加载原始图像（不进行resize）
                    # time1 = time.time()
                    im = _load_map_image(os.path.join(self.dataset_dir, map_name + '.tif'))
                    # time2 = time.time()
                    # print('img time:',(time2 - time1))
                    # 保存原始尺寸的图像
                    self.map_batch[map_name] = im
                    
                    # print(f'Loaded image {map_name}: shape={im.shape}')
                            
                    
                    # 加载目标检测数据（如果需要）
                    if self.use_detect and self.is_load:
                        max_h, max_w = im.shape[0], im.shape[1]
                        label_path = os.path.join(self.dataset_dir.replace('train_images', 'labels'), map_name + '.txt')
                        if os.path.exists(label_path):
                            with open(label_path) as f:
                                content = f.readlines()
                                filtered_content = []
                                for str_info in content:
                                    each_info = list(map(float, str_info.strip('\n').split(' ')))
                                    goal_cls, x_c, y_c, width, height = each_info[0], each_info[1]*max_w, each_info[2]*max_h, each_info[3]*max_w, each_info[4]*max_h
                                    
                                    if width*height > self.filter_obj_size_thresheld:
                                        filtered_content.append((goal_cls, x_c, y_c, width, height))
                                self.obj_batch[map_name] = filtered_content
                        else:
                            self.obj_batch[map_name] = []

        return used_map_names
    
    def _visualize_segmentation_on_original(self, map_name, image, seg_masks, seg_class_ids, seg_scores, seg_center):
        """在原图上可视化分割掩码"""
        vis_image = image.copy()
        
        print(f"\n=== Segmentation Check for {map_name} ===")
        print(f"Total segmentation objects loaded: {len(seg_masks)}")
        
        # 为每个类别分配颜色
        np.random.seed(42)
        colors = {}
        
        for idx, (mask, class_id, score, center) in enumerate(zip(seg_masks, seg_class_ids, seg_scores, seg_center)):
            if mask is None or np.count_nonzero(mask) == 0:
                print(f"  Warning: Mask {idx} is empty!")
                continue
            
            # 分配颜色
            if class_id not in colors:
                colors[class_id] = (
                    np.random.randint(0, 255),
                    np.random.randint(0, 255),
                    np.random.randint(0, 255)
                )
            
            color = colors[class_id]
            
            # 找到mask的轮廓并绘制
            mask_uint8 = (mask > 0).astype(np.uint8) * 255
            contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                # 绘制轮廓
                cv2.drawContours(vis_image, contours, -1, color, 2)
                
                # 半透明填充
                overlay = vis_image.copy()
                cv2.fillPoly(overlay, contours, color)
                vis_image = cv2.addWeighted(vis_image, 0.7, overlay, 0.3, 0)
            
            # 绘制中心点
            center_x, center_y = int(center[0]), int(center[1])
            cv2.drawMarker(vis_image, (center_x, center_y), color, 
                          markerType=cv2.MARKER_CROSS, 
                          markerSize=15, thickness=2)
            
            # 添加标签
            class_name = self.object_name_list[class_id] if class_id < len(self.object_name_list) else f"Class_{class_id}"
            label = f"{class_name}({score:.2f})"
            
            text_pos = (center_x - 20, center_y - 10)
            cv2.putText(vis_image, label, text_pos, 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.putText(vis_image, label, text_pos, 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            
            # 计算bounding box信息
            y_indices, x_indices = np.where(mask > 0)
            bbox_width = x_indices.max() - x_indices.min()
            bbox_height = y_indices.max() - y_indices.min()
            bbox_area = bbox_width * bbox_height
            pixel_count = np.count_nonzero(mask)
            
            print(f"  Object {idx}: Class={class_name}({class_id}), "
                  f"Score={score:.3f}, "
                  f"Center=({center_x:.1f}, {center_y:.1f}), "
                  f"Size={bbox_width}x{bbox_height}, "
                  f"Area={bbox_area}, "
                  f"Pixels={pixel_count}")
        
        # 保存可视化结果
        output_path = f'./segmentation_check_{map_name}.png'
        cv2.imwrite(output_path, vis_image)
        print(f"Segmentation visualization saved to: {output_path}")
        print("=== End of segmentation check ===\n")
    
    def get_rotation_angle_from_M(self, M):
        # 提取仿射部分
        R = M[:2, :2]
        
        # SVD 分解
        U, S, Vt = np.linalg.svd(R)
        
        # 旋转矩阵是 U * Vt
        rotation_matrix = U @ Vt
        
        # 计算角度 (弧度)
        angle = np.arctan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
        
        # 转换为角度制
        angle_deg = np.degrees(angle)
        
        return angle_deg
    
    def get_obj_boundary(self, x_c, y_c, width, height):
        scale = 1
        x_start2 = int(x_c - width/2 * scale)
        y_start2 = int(y_c - height/2 * scale)
        x_end2 = int(x_c + width/2 * scale)
        y_end2 = int(y_c + height/2 * scale)
        
        start_point_array = np.array([
            [x_start2, y_start2],
            [x_end2, y_start2],
            [x_end2, y_end2],
            [x_start2, y_end2],
        ])
        return start_point_array

    def _get_obs(self, corners=None, directions=None, t=None, not_in_train=False, img_aug=False, feedback='student'):
        obs = []
        for i in range(len(self.batch)):
            item = self.batch[i]
            if t is None:
                t_input = 0
            else:
                if t < len(item['gt_path_corners']):
                    t_input = t
                else:
                    t_input = len(item['gt_path_corners']) - 1
            if corners is None:
                view_area_corners = item['gt_path_corners'][t_input]
            else:
                view_area_corners = corners[i]

            # -------------------------------------------------------------------------------------- #
            # 1. generate view area
            # -------------------------------------------------------------------------------------- #
            width = self.view_size[0]
            height = self.view_size[1]
            dst_pts = np.array([[0, 0],
                                [width - 1, 0],
                                [width - 1, height - 1],
                                [0, height - 1]], dtype="float32")

            view_area_corners = np.array(view_area_corners)
            img_coord_view_area_corners = view_area_corners
            for xx in range(view_area_corners.shape[0]):
                img_coord_view_area_corners[xx] = self.gps_to_img_coords(view_area_corners[xx], item)
            img_coord_view_area_corners = np.array(img_coord_view_area_corners, dtype="float32")

            # 透视变换矩阵
            M = cv2.getPerspectiveTransform(img_coord_view_area_corners, dst_pts)
            
            # 变换图像
            im_view = cv2.warpPerspective(self.map_batch[item['map_name']], M, (width, height))

            # -------------------------------------------------------------------------------------- #
            # 2. 变换分割掩码到当前视图
            # -------------------------------------------------------------------------------------- #
            # 存储当前视图中的分割数据
            view_seg_masks = []
            view_seg_class_ids = []
            # view_seg_scores = []
            # view_seg_centers = []

            if not not_in_train and self.use_seg:
                if self.is_load_seg or feedback == 'student':
                    (seg_masks_rle, seg_class_ids, seg_scores, seg_center) = self.seg_batch[item['map_name']]

                    # 创建视图区域的掩码（用于快速判断）
                    view_area_polygon = img_coord_view_area_corners.astype(np.int32)

                    for seg_idx in range(len(seg_center)):
                        seg_x, seg_y = seg_center[seg_idx]
                        
                        # 检查分割中心是否在当前视图区域内
                        if cv2.pointPolygonTest(view_area_polygon, (float(seg_x), float(seg_y)), False) >= 0:
                            # 获取原始掩码
                            # time1 = time.time()
                            original_mask = self.batch_rle_to_masks([seg_masks_rle[seg_idx]])[0]
                            # time2 = time.time()
                            # print('original_mask:',len(original_mask), (time2 - time1))
                            
                            if original_mask is not None and np.count_nonzero(original_mask) > 0:
                                # 方法：直接对掩码进行透视变换
                                # 将掩码缩放到与地图相同尺寸（如果需要）
                                if original_mask.shape != self.map_batch[item['map_name']].shape[:2]:
                                    original_mask = cv2.resize(original_mask, 
                                                            (self.map_batch[item['map_name']].shape[1], 
                                                                self.map_batch[item['map_name']].shape[0]),
                                                            interpolation=cv2.INTER_NEAREST)
                                
                                # 应用透视变换到掩码
                                transformed_mask = cv2.warpPerspective(
                                    original_mask.astype(np.float32), 
                                    M, 
                                    (width, height),
                                    flags=cv2.INTER_NEAREST
                                )
                                
                                # 二值化
                                transformed_mask = (transformed_mask > 0.5).astype(np.uint8)
                                
                                # # 可选：形态学操作清理
                                # kernel = np.ones((2, 2), np.uint8)
                                # transformed_mask = cv2.morphologyEx(transformed_mask, cv2.MORPH_CLOSE, kernel)
                                # transformed_mask = cv2.morphologyEx(transformed_mask, cv2.MORPH_OPEN, kernel)
                                
                                # 检查变换后是否还有有效像素
                                if np.count_nonzero(transformed_mask) > 0:
                                    view_seg_masks.append(transformed_mask)
                                    view_seg_class_ids.append(seg_class_ids[seg_idx])
                                #     view_seg_scores.append(seg_scores[seg_idx])
                                    
                                #     # 变换中心点
                                #     center_point = np.array([[[seg_x, seg_y]]], dtype=np.float32)
                                #     transformed_center = cv2.perspectiveTransform(center_point, M).reshape(-1, 2)[0]
                                #     view_seg_centers.append(transformed_center)

                    # # 创建分割可视化
                    # seg_view = im_view.copy()
                    # if len(view_seg_masks) > 0:
                    #     overlay = seg_view.copy()
                    #     for mask_idx, mask in enumerate(view_seg_masks):
                    #         # 为每个分割区域分配颜色
                    #         color = (
                    #             np.random.randint(0, 255),
                    #             np.random.randint(0, 255),
                    #             np.random.randint(0, 255)
                    #         )
                    #         overlay[mask > 0] = color
                    #     seg_view = cv2.addWeighted(seg_view, 0.6, overlay, 0.4, 0)
                        
                    #     # 保存调试图像
                    #     debug_path = f'./seg_view_debug_{item["map_name"]}_t{t_input}.png'
                    #     cv2.imwrite(debug_path, seg_view)
                    #     print(f"Saved segmentation view to: {debug_path}")
                else:
                    seg_name = '{}_{}'.format(item['map_name'], item['route_index'])
                    seg_info = self.seg_batch[seg_name][t_input]
                    # print('seg info:',len(self.seg_batch[seg_name]), seg_info.keys())
                    if seg_info['step'] != str(t_input):
                        print('warning !!! error match step in seg label !!')
                    # else:
                    #     print('match!')
                    
                    # for seg_masks, seg_class_ids in zip(seg_info['seg_masks'], seg_info['seg_class_ids']):
                    #     view_seg_masks.append(seg_masks)
                    #     view_seg_class_ids.append(seg_class_ids)

                    
                    view_seg_masks = seg_info['seg_masks']
                    view_seg_class_ids = seg_info['seg_class_ids']

                    # # 创建分割可视化
                    # seg_view = im_view.copy()
                    # if len(view_seg_masks) > 0:
                    #     overlay = seg_view.copy()
                    #     for mask_idx, mask in enumerate(view_seg_masks):
                    #         # 为每个分割区域分配颜色
                    #         color = (
                    #             np.random.randint(0, 255),
                    #             np.random.randint(0, 255),
                    #             np.random.randint(0, 255)
                    #         )
                    #         overlay[mask > 0] = color
                    #     seg_view = cv2.addWeighted(seg_view, 0.6, overlay, 0.4, 0)
                        
                    #     # 保存调试图像
                    #     debug_path = f'./seg_view_debug_{item["map_name"]}_t{t_input}.png'
                    #     cv2.imwrite(debug_path, seg_view)
                    #     print(f"Saved segmentation view to: {debug_path}")
                   
                     
            
            # 转换为张量格式
            if len(view_seg_masks) > 0:
                seg_masks_tensor = np.stack(view_seg_masks, axis=0)
                seg_class_ids_tensor = np.array(view_seg_class_ids)
                # seg_scores_tensor = np.array(view_seg_scores)
                # seg_centers_tensor = np.array(view_seg_centers)
            else:
                seg_masks_tensor = np.zeros((0, height, width), dtype=np.uint8)
                seg_class_ids_tensor = np.array([])
                # seg_scores_tensor = np.array([])
                # seg_centers_tensor = np.array([])

            # print('seg_masks_tensor:',seg_masks_tensor.shape)
            # print('seg_class_ids_tensor:', len(seg_class_ids_tensor))
            # -------------------------------------------------------------------------------------- #
            # 4. object info (保持不变)
            # -------------------------------------------------------------------------------------- #
            view_obj_bbox = []
            view_obj_cls = []
            view_obj_description = {}
            view_obj_count = {}
            
            if not not_in_train and self.use_detect:
                if self.train_obj_dataset is None or feedback == 'student':
                    current_aera = Polygon(img_coord_view_area_corners)
                    for each_info in self.obj_batch.get(item['map_name'], []):
                        (goal_cls, x_c, y_c, width, height) = each_info
                        obj_range = self.get_obj_boundary(x_c, y_c, width, height)
                        
                        obj_aera = Polygon(obj_range)
                        if current_aera.contains(obj_aera):
                            aff_des_corners = cv2.perspectiveTransform(obj_range.reshape([-1, 1, 2]).astype(np.float32), M)    
                            aff_des_corners = aff_des_corners.reshape([4, 2]).astype(np.int16)
                            x_min, x_max, y_min, y_max = \
                                np.min(aff_des_corners[:, 0]), np.max(aff_des_corners[:, 0]), np.min(aff_des_corners[:, 1]), np.max(aff_des_corners[:, 1])

                            view_obj_bbox.append([x_min, y_min, x_max, y_max])
                            view_obj_cls.append(int(goal_cls))

                            if self.use_contrastive_description:
                                relative_pos = self.get_relative_position(
                                    ref_x=self.view_size[0]/2, ref_y=self.view_size[1]/2,
                                    target_x=(x_min + x_max)/2, target_y=(y_min + y_max)/2,
                                    img_width=self.view_size[0], img_height=self.view_size[1]
                                )
                                obj_description = 'large {} in the {}'.format(self.object_name_list[int(goal_cls)], relative_pos)

                                if obj_description not in view_obj_count.keys():
                                    view_obj_count[obj_description] = 1
                                else:
                                    view_obj_count[obj_description] += 1
                                    
                else:
                    name = '{}_{}_{}'.format(item['map_name'], item['route_index'], str(t))
                    obj_info = self.train_obj_dataset[name]

                    view_obj_bbox = obj_info['view_obj_bbox']
                    view_obj_cls = obj_info['view_obj_cls']

                    # for bbox, cls in zip(obj_info['view_obj_bbox'], obj_info['view_obj_cls']):
                    #     x_min, y_min, x_max, y_max = bbox[0], bbox[1], bbox[2], bbox[3]
                    #     bbox = [x_min, y_min, x_max, y_max]
                    #     view_obj_bbox.append(bbox)
                    #     view_obj_cls.append(int(cls))

                    #     if self.use_contrastive_description:
                    #         relative_pos = self.get_relative_position(
                    #             ref_x=self.view_size[0]/2, ref_y=self.view_size[1]/2,
                    #             target_x=(x_min + x_max)/2, target_y=(y_min + y_max)/2,
                    #             img_width=self.view_size[0], img_height=self.view_size[1]
                    #         )
                    #         obj_description = 'large {} in the {}'.format(self.object_name_list[int(cls)], relative_pos)

                    #         if obj_description not in view_obj_count.keys():
                    #             view_obj_count[obj_description] = 1
                    #         else:
                    #             view_obj_count[obj_description] += 1 

            if len(view_obj_cls) == 0:
                view_obj_bbox.append([0, 0, 1e-6, 1e-6])
                view_obj_cls.append(60)

            # 生成对象描述
            if len(view_obj_count) == 0:
                obj_des = 'there are no visible targets.'
            else:
                center_des = []
                surrounding_des = []
                if len(view_obj_count) > 3:
                    view_obj_count = dict(list(view_obj_count.items())[:3])

                for key, value in view_obj_count.items():
                    des = ' {} {}'.format(value, key)
                    if 'center' in key.lower():
                        center_des.append(des.split(' in')[0])
                    else:
                        surrounding_des.append(des.split(' in')[0])

                if len(center_des) > 0 and len(surrounding_des) > 0:
                    obj_des = 'there are {} in the center, {} in the surrounding.'.format(' and'.join(center_des), ' and'.join(surrounding_des))
                elif len(center_des) == 0:
                    obj_des = 'there are {} in the surrounding.'.format(' and'.join(surrounding_des))
                elif len(surrounding_des) == 0:
                    obj_des = 'there are {} in the center.'.format(' and'.join(center_des))
                else:
                    obj_des = 'there are no visible targets.'

            boxes = torch.tensor(view_obj_bbox)
            labels = torch.tensor(view_obj_cls)
            
            max_bbox_number = self.num_queries
            if len(boxes) > max_bbox_number:
                boxes = boxes[:max_bbox_number]
                labels = labels[:max_bbox_number]

            # 创建 Instances 对象
            image_size = self.view_size
            instances = Instances(image_size)
            instances.gt_boxes = Boxes(boxes)
            instances.gt_classes = labels

            obs.append({
                'map_name': item['map_name'],
                'map_size': self.map_batch[item['map_name']].shape,
                'route_index': item['route_index'],

                'gps_botm_left': item['gps_botm_left'],
                'gps_top_right': item['gps_top_right'],

                'lng_ratio': item['lng_ratio'],
                'lat_ratio': item['lat_ratio'],
                'starting_angle': item['angle'],

                'current_view': im_view,
                # 'current_seg_view': seg_view,

                'gt_path_corners': item['gt_path_corners'],
                'view_area_corners': view_area_corners,

                'instructions': item['instructions'],
                'obj_des': obj_des,

                'view_obj_bbox': np.array(view_obj_bbox),
                'view_obj_cls': np.array(view_obj_cls),
                'instances': instances,

                'img_w': self.view_size[0],
                'img_h': self.view_size[1],
                'des_object_name': item['des_object_name'],

                # 添加分割数据到输出
                'seg_masks': seg_masks_tensor,
                'seg_class_ids': seg_class_ids_tensor.reshape(seg_class_ids_tensor.shape[0],1),
                # 'seg_scores': seg_scores_tensor,
                # 'seg_centers': seg_centers_tensor,

            })

        return obs
    
    def get_relative_position(self, ref_x, ref_y, target_x, target_y, img_width, img_height):
        """
        基于图像尺寸的九宫格判断目标点相对于参考点的位置
        
        参数:
            ref_x, ref_y: 参考点坐标
            target_x, target_y: 目标点坐标
            img_width, img_height: 图像宽度和高度
        
        返回:
            'Center' 或 'Surrounding'
        """
        
        # 计算九宫格每个区域的边界（将图像分为3x3网格）
        col_width = img_width / 3
        row_height = img_height / 3
        
        # 判断目标点是否在中心区域
        target_in_center = (col_width <= target_x < 2 * col_width and 
                            row_height <= target_y < 2 * row_height)
        
        if target_in_center:
            return "Center"
        else:
            return "Surrounding"
    

    @staticmethod
    def _init_aug_transform():
        # image aug transforme
        aug_list = list()
        # image blur/
        aug_list.append(A.OneOf([A.GaussianBlur(blur_limit=(3, 5), p=0.3),
                                 A.MotionBlur((3, 5), p=0.3)],
                                p=0.5))

        aug_list.append(A.OneOf([
                                 A.MultiplicativeNoise(p=0.5),
                                A.ISONoise(color_shift=(0.01, 0.05), 
                                           intensity=(0.1, 0.5), p=0.5)],
                                            p=0.4))

        aug_list.append(A.OneOf([A.RandomBrightnessContrast(
                                    brightness_limit=(-0.5, 0.5),
                                    contrast_limit=(-0.3, 0.3), 
                                    p=0.5),
                                 A.RandomGamma(gamma_limit=(90, 118), p=0.5)],
                                p=0.5))
        # image sharpen/ image boss/ image shear/
        aug_list.append(A.OneOf([A.Sharpen(alpha=(0.2, 0.4), lightness=(0.6, 1.2), p=0.5),
                                 A.Emboss(p=0.5), ],
                                p=0.5))
        # image random color and fog
        aug_list.append(A.OneOf([A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.5),
                                A.RandomFog(fog_coef_lower=0.4, fog_coef_upper=0.5, alpha_coef=0.1, p=0.5),
                                A.RGBShift(r_shift_limit=30, g_shift_limit=30, b_shift_limit=30, p=0.5)],
                                p=0.5))

        return A.Compose(aug_list)


    @staticmethod
    def gps_to_img_coords(gps, ob):
        gps_botm_left, gps_top_right = ob['gps_botm_left'], ob['gps_top_right']
        lng_ratio, lat_ratio = ob['lng_ratio'], ob['lat_ratio']

        return int(round((gps[1] - gps_botm_left[1]) / lat_ratio)), int(round((gps_top_right[0] - gps[0]) / lat_ratio))

#################


class SimulatorBatchMap(Dataset):
    def __init__(self, anno_dir, dataset_dir, splits, seed=0, iou=0.5):
        self.iou_thresheld = iou
        self.dataset_dir = dataset_dir
        self.data_list = []

        for split in splits:
            # data = json.load(open(os.path.join(anno_dir, '%s_data_woDirection.json' % split)))
            data = json.load(open(os.path.join(anno_dir, '%s_data.json' % split))) # [:50]
            for item in data:
                item['angle'] = round(item['angle']) % 360
                for i in range(len(item['gt_path_corners'])):
                    item['gt_path_corners'][i] = np.array(item['gt_path_corners'][i])


                self.data_list.append(item)

            print('%s loaded with %d instructions, using splits: %s' % (self.__class__.__name__, len(data), split))


    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        return self.data_list[idx]

    # Nav Evaluation
    @staticmethod
    def _eval_item(gt_path, gt_corners, path, corners, progress, iou_thresheld):
        def path_fid(exec_path, gt_path):
            div_sum = 0
            for i in range(len(exec_path)):
                poly = LineString(gt_path)
                point = Point(exec_path[i])
                p1, p2 = nearest_points(poly, point)
                div_sum += np.linalg.norm(np.array(p1.coords) - exec_path[i])
            return div_sum / len(exec_path)

        scores = {}
        scores['trajectory_lengths'] = np.sum([np.linalg.norm(a - b) for a, b in zip(path[:-1], path[1:])])
        scores['trajectory_lengths'] = scores['trajectory_lengths'] * 11.13 * 1e4
        gt_whole_lengths = np.sum([np.linalg.norm(a - b) for a, b in zip(gt_path[:-1], gt_path[1:])]) * 11.13 * 1e4
        gt_net_lengths = np.linalg.norm(gt_path[0] - gt_path[-1]) * 11.13 * 1e4

        scores['iou'] = progress[-1]  # same as compute_iou(corners[-1], gt_corners[-1]）

        scores['gp'] = gt_net_lengths - np.linalg.norm(path[-1] - gt_path[-1]) * 11.13 * 1e4
        scores['oracle_gp'] = gt_net_lengths - np.min([np.linalg.norm(path[x] - gt_path[-1]) for x in range(len(path))]) * 11.13 * 1e4
        
        scores['success'] = float(progress[-1] >= iou_thresheld)
        # if the end point center not be included, it will be set for not arrived.
        _center = np.mean(gt_corners[-1], axis=0)
        _point = Point(_center)
        _poly = Polygon(np.array(corners[-1]))
        if not _poly.contains(_point):
            scores['success'] = float(0)

        _center = np.mean(corners[-1], axis=0)
        _point = Point(_center)
        _poly = Polygon(np.array(gt_corners[-1]))
        if not _poly.contains(_point):
            scores['success'] = float(0)

        scores['oracle_success'] = float(any(np.array(progress) >= iou_thresheld))
        scores['gt_length'] = gt_whole_lengths
        scores['spl'] = scores['success'] * gt_net_lengths / max(scores['trajectory_lengths'], gt_net_lengths, 0.01)

        return scores

    def eval_metrics(self, preds, human_att_eval=False):
        """ Evaluate each agent trajectory based on how close it got to the goal location
        the path contains [view_id, angle, vofv]"""
        # print('eval %d predictions' % (len(preds)))

        metrics = defaultdict(list)
        if human_att_eval:
            for k in preds.keys():
                if 'human_att_performance' in preds[k].keys():
                    metrics['human_att_performance'] += preds[k]['human_att_performance']
                    nss = np.mean(preds[k]['nss'])
                    if nss == nss:
                        metrics['nss'].append(nss)
            metrics['human_att_performance'] = np.mean(metrics['human_att_performance'], axis=0)
            metrics['nss'] = np.mean(metrics['nss'])
            if metrics['nss'] == metrics['nss']:
                avg_metrics = {"HA_precision": metrics['human_att_performance'][0],
                               "HA_recall": metrics['human_att_performance'][0],
                               "nss": metrics['nss']}
            else:
                avg_metrics = {"HA_precision": 0, "HA_recall": 0, "nss": 0}
            return avg_metrics, metrics

        for k in preds.keys():
            item = preds[k]
            
            instr_id = item['instr_id']
            # print(instr_id)
            dia_number = 0
            if 'num_dia' in preds[k].keys():
                dia_number = preds[k]['num_dia']
            traj = [np.mean(x[0], axis=0) for x in item['path_corners']]  # x = (corners, directions)
            corners = [np.array(x[0]) for x in item['path_corners']]  # x = (corners, directions)
            progress = [x for x in item['gt_progress']]
            gt_corners = [np.array(x) for x in item['gt_path_corners']]
            gt_trajs = [np.mean(x, axis=0) for x in item['gt_path_corners']]

            traj_scores = self._eval_item(gt_trajs, gt_corners, traj, corners, progress, self.iou_thresheld)
   
            for k, v in traj_scores.items():
                if k == 'iou' and traj_scores['success']:
                    metrics[k].append(v)
                else:
                    metrics[k].append(v)

            if dia_number == 1:
                metrics['success_1'].append(traj_scores['success'])
                metrics['spl_1'].append(traj_scores['spl'])
                metrics['gp_1'].append(traj_scores['gp'])
            elif dia_number == 2:
                metrics['success_2'].append(traj_scores['success'])
                metrics['spl_2'].append(traj_scores['spl'])
                metrics['gp_2'].append(traj_scores['gp'])
            else:
                metrics['success_else'].append(traj_scores['success'])
                metrics['spl_else'].append(traj_scores['spl'])
                metrics['gp_else'].append(traj_scores['gp'])

            if traj_scores['trajectory_lengths'] > 150:
                metrics['success_long'].append(traj_scores['success'])
                metrics['spl_long'].append(traj_scores['spl'])
                metrics['gp_long'].append(traj_scores['gp'])
            else:
                metrics['success_short'].append(traj_scores['success'])
                metrics['spl_short'].append(traj_scores['spl'])
                metrics['gp_short'].append(traj_scores['gp'])
            metrics['instr_id'].append(instr_id)

        avg_metrics = {
            # 'steps': np.mean(metrics['trajectory_steps']),
            'lengths': np.mean(metrics['trajectory_lengths']),
            'sr': np.mean(metrics['success']) * 100,
            'oracle_sr': np.mean(metrics['oracle_success']) * 100,
            'spl': np.mean(metrics['spl']) * 100,
            'gp': np.mean(metrics['gp']),
            'oracle_gp': np.mean(metrics['oracle_gp']),
            'gt_length': np.mean(metrics['gt_length']),
            'iou': np.mean(metrics['iou']),
        }
        if len(metrics['success_1']) != 0:
            avg_metrics['num_1'] = len(metrics['success_1'])
            avg_metrics['spl_1'] = np.mean(metrics['spl_1']) * 100
            avg_metrics['sr_1'] = np.mean(metrics['success_1']) * 100
            avg_metrics['gp_1'] = np.mean(metrics['gp_1'])

        if len(metrics['success_2']) != 0:
            avg_metrics['num_2'] = len(metrics['success_2'])
            avg_metrics['spl_2'] = np.mean(metrics['spl_2']) * 100
            avg_metrics['sr_2'] = np.mean(metrics['success_2']) * 100
            avg_metrics['gp_2'] = np.mean(metrics['gp_2'])

        if len(metrics['success_else']) != 0:
            avg_metrics['num_else'] = len(metrics['success_else'])
            avg_metrics['spl_else'] = np.mean(metrics['spl_else']) * 100
            avg_metrics['sr_else'] = np.mean(metrics['success_else']) * 100
            avg_metrics['gp_else'] = np.mean(metrics['gp_else'])

        return avg_metrics, metrics


def simple_cat_collate(data):
    if isinstance(data, list):
        return data
    elif isinstance(data, dict):
        return [data]


    
