import os
import sys
import math
from collections import defaultdict
from thop import profile
import cv2
import copy
import scipy
import random
import numpy as np
import shapely
import shapely.geometry
from shapely.geometry import Polygon, MultiPoint
import torch
import torch.nn as nn
import torch.distributed as dist
import matplotlib.pyplot as plt
from shapely.ops import nearest_points
from matplotlib.patches import Circle, Polygon as MplPolygon
from torch.nn.parallel import DistributedDataParallel as DDP
from collections import deque
from utils.compute_iou import compute_inscribed_circle_iou
from utils.plot_bbox import plot_detr_bbox_plt, plot_gt_bbox_plt, object_list
from PromptVLMPolicy import PromptVLMPolicy

def is_default_gpu(opts) -> bool:
    return opts.local_rank == -1 or dist.get_rank() == 0


def get_direction(start, end):
    vec = np.array(end) - np.array(start)
    _angle = np.arctan2(vec[0], vec[1])  # 返回弧度值，范围 [-π, π]
    _angle = np.degrees(_angle)  # 转换为角度，范围 [-180°, 180°]
    _angle = (360 - _angle + 90) % 360  # 转换为 [0, 360) 范围
    return _angle


class NavCMTAgent(nn.Module):
    def __init__(self, args, allow_ngpus=True, rank=0, is_distributed=False, accelerator=None):
        super().__init__()
        self.args = args
        self.rank = rank
        self.Scheduled_Sampling_threshled = 0
        self.env = None
        self.ds = None
        self.env_name = ''

        # prepare dataset
        self.prepare_dataset = False
        self.collect_dataset = {}
        self.collect_seg_dataset = {}

        self.student_loss = 0
        self.teacher_loss = 0
        self.results = {}

        # -------------------------------------------------------------------------------------- #
        # # Models
        # -------------------------------------------------------------------------------------- #
        # Prompt-VLM navigation: the "policy" is a remote multimodal LLM.  The
        # per-provider transport lives in PromptDeepSeek.py / PromptGLM.py /
        # PromptQwen.py, the shared instructions in PromptTemplate.py.
        self.action_model = None
        self.vlm_policy = None          # lazily built on the first prompt_rollout()
        self.feedback = getattr(args, 'feedback', 'student')
        self.img_aug = False
        self.use_detect = False
        self.use_seg = False
        self.env_name = ''

    def get_results(self):
        return self.results

    def NSS(self, sal, fix):
        m = torch.mean(sal.view(-1, 224 * 224), 1).view(-1, 1, 1)
        std = torch.std(sal.view(-1, 224 * 224), 1).view(-1, 1, 1) + 1e-12
        if self.args.nss_r == 0:
            n_sal = (sal - m) / std
        elif self.args.nss_r == 1:
            n_sal = (sal - m) / std / 2 + 1
        elif self.args.nss_r == -1:
            n_sal = (sal - m) / std / 2 - 1

        s_fix = torch.sum(fix.view(-1, 224 * 224), 1) + 1e-12
        ns = n_sal * fix
        s_ns = torch.sum(ns.view(-1, 224 * 224), 1)
        nss = torch.mean(s_ns / s_fix)
        return -nss

    # rotate first and then move forward;
    # return the unchanged if hit the map edge
    def move_view_corners(self, corners, angle, distance, altitude, gps_botm_left, gps_top_right, input_current_direction=None):
        """
        Rotate first and then move forward; return unchanged if hitting the map edge.
        :param corners: The current corners of the view.
        :param angle: The angle to rotate.
        :param distance: The distance to move forward.
        :param altitude: The altitude for zoom calculation.
        :param gps_botm_left: Bottom-left GPS coordinates of the map.
        :param gps_top_right: Top-right GPS coordinates of the map.
        :param input_current_direction: Optional input for the current direction.
        :return: The new corners and the updated direction.
        """

        def move_view_corner_forward(cs, change):  # corners => cs
            new_cs = np.zeros((4, 2))
            new_cs[0] = cs[0] + (cs[0] - cs[3]) / np.linalg.norm((cs[3] - cs[0])) * change
            new_cs[1] = cs[1] + (cs[1] - cs[2]) / np.linalg.norm((cs[2] - cs[1])) * change
            new_cs[2] = cs[2] + (cs[1] - cs[2]) / np.linalg.norm((cs[2] - cs[1])) * change
            new_cs[3] = cs[3] + (cs[0] - cs[3]) / np.linalg.norm((cs[3] - cs[0])) * change
            return new_cs

        def rotation_anticlock(theta, p):
            """Rotate a point counterclockwise by a specified angle."""
            radians = np.radians(theta)
            rotation_matrix = np.array([[np.cos(radians), np.sin(radians)], [-np.sin(radians), np.cos(radians)]])
            return np.dot(rotation_matrix, p)

        def change_corner(cs, change):  # corners = cs
            new_cs = np.zeros((4, 2))
            new_cs[0] = cs[0] + (cs[0] - cs[1]) / np.linalg.norm((cs[1] - cs[0])) * change
            new_cs[0] += (cs[0] - cs[3]) / np.linalg.norm((cs[3] - cs[0])) * change

            new_cs[1] = cs[1] + (cs[1] - cs[0]) / np.linalg.norm((cs[1] - cs[0])) * change
            new_cs[1] += (cs[1] - cs[2]) / np.linalg.norm((cs[2] - cs[1])) * change

            new_cs[2] = cs[2] + (cs[2] - cs[3]) / np.linalg.norm((cs[2] - cs[3])) * change
            new_cs[2] += (cs[2] - cs[1]) / np.linalg.norm((cs[2] - cs[1])) * change

            new_cs[3] = cs[3] + (cs[3] - cs[2]) / np.linalg.norm((cs[2] - cs[3])) * change
            new_cs[3] += (cs[3] - cs[0]) / np.linalg.norm((cs[3] - cs[0])) * change
            return new_cs

        # Calculate current direction
        current_direction = round(get_direction(np.mean(corners, axis=0), (corners[0] + corners[1]) / 2)) % 360
        if input_current_direction is not None and abs(input_current_direction - current_direction) > 2:
            print('Warning: correcting the view area by:', input_current_direction - current_direction)
            angle += input_current_direction

        # Zoom
        current_view_area_edge_length = np.linalg.norm(corners[1] - corners[0]) * 11.13 * 1e4
        step_change_of_view_zoom = 0.5 * (altitude - current_view_area_edge_length) / 11.13 / 1e4
        zoom_corners = change_corner(corners, step_change_of_view_zoom)

        # Check boundaries after zoom
        if not (all(gps_botm_left[0] < zoom_corners[:, 0]) and all(zoom_corners[:, 0] < gps_top_right[0]) and all(gps_botm_left[1] < zoom_corners[:, 1]) and all(zoom_corners[:, 1] < gps_top_right[1])):
            return np.array(corners), current_direction
        else:
            corners = zoom_corners

        # Rotate
        mean_im_coords = np.mean(corners, axis=0)
        centered_corners = corners - mean_im_coords
        rotated_corners = mean_im_coords + np.array([rotation_anticlock(-angle, corner) for corner in centered_corners])

        # Check boundaries after rotate
        if not (all(gps_botm_left[0] < rotated_corners[:, 0]) and all(rotated_corners[:, 0] < gps_top_right[0]) and all(gps_botm_left[1] < rotated_corners[:, 1]) and all(rotated_corners[:, 1] < gps_top_right[1])):
            return np.array(corners), current_direction
        else:
            corners = rotated_corners

        # Move forward
        move_corners = move_view_corner_forward(corners, distance)

        # Check boundaries after move
        if all(gps_botm_left[0] < move_corners[:, 0]) and all(move_corners[:, 0] < gps_top_right[0]) and all(gps_botm_left[1] < move_corners[:, 1]) and all(move_corners[:, 1] < gps_top_right[1]):
            return move_corners, (current_direction + angle) % 360

        return corners, (current_direction + angle) % 360
    
    def haversine(self, coord1, coord2):
        # 将经纬度从度转换为弧度
        lat1, lon1 = map(math.radians, coord1)
        lat2, lon2 = map(math.radians, coord2)

        # 哈弗辛公式
        dlon = lon2 - lon1
        dlat = lat2 - lat1
        a = math.sin(dlat / 2)**2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2)**2
        c = 2 * math.asin(math.sqrt(a))

        # 地球半径，单位为米
        r = 6371000  
        distance = r * c

        return distance
    

    def teacher_action(self, obs, ended, corners, directions, view_point=None):
        """
        Extract teacher actions into variable.
        :param obs: The observation.
        :param ended: Whether the action seq is ended
        :return:
        """

        teacher_a = [['0', '0'] for x in range(len(obs))]
        progress = np.zeros((len(obs), 1), dtype=np.float32)
        for i in range(len(obs)):
            current_pos = np.mean(corners[i], axis=0)

            # -------- calculate the progress (iou) --------   
            iou = compute_inscribed_circle_iou(corners[i], obs[i]['gt_path_corners'][-1])
            progress[i] = np.float32(iou)  #(np.float32(iou) > self.args.iou_thresheld)
            # print('progress gt:',progress[i])

            # # -------- find teacher altitude --------
            min_dis = float('inf')  # 使用无穷大初始化最小距离
            closest_step_index = -1  # 初始化最近的步骤索引

            # 使用 enumerate 从后向前遍历 gt_path_corners
            for j, gt_corner in enumerate(reversed(obs[i]['gt_path_corners'])):
                gt_pos = np.mean(gt_corner, axis=0)
                dis_to_current = np.linalg.norm(gt_pos - current_pos)
                temp_idx = len(obs[i]['gt_path_corners']) - 1 - j
                if (view_point[i][temp_idx] == True):
                    continue
                if dis_to_current + 1e-7 < min_dis:
                    min_dis = dis_to_current
                    closest_step_index = len(obs[i]['gt_path_corners']) - 1 - j  # 计算原始索引

            # teacher_a[i][1] = float( np.linalg.norm(corners[i][1] - corners[i][0])  * 11.13 * 1e4 - 10) / (650 - 10)
            # teacher_a[i][1] = float((np.linalg.norm(obs[i]['gt_path_corners'][closest_step_index][0] - obs[i]['gt_path_corners'][closest_step_index][1]) * 11.13 * 1e4 - 10) / (650 - 10))
            # if ended[i] or progress[i] >= self.args.iou_thresheld:
            #     teacher_a[i][0] = np.array([0, 0], dtype=np.float32)
            #     continue

            # # -------- find teacher altitude --------
            start_altitude = np.linalg.norm(obs[i]['gt_path_corners'][0][0] - obs[i]['gt_path_corners'][0][1])
            end_altitude = np.linalg.norm(obs[i]['gt_path_corners'][-1][0] - obs[i]['gt_path_corners'][-1][1])
            total_distance = self.haversine(np.mean(obs[i]['gt_path_corners'][0], axis=0),np.mean(obs[i]['gt_path_corners'][-1], axis=0))
            move_distance = self.haversine(np.mean(obs[i]['gt_path_corners'][0], axis=0),current_pos)
            if total_distance == 0:
                alpha = 1
            else:
                alpha = round(move_distance / total_distance,1)
            if progress[i] > 0.1:
                alpha = 1 
            current_altitude = start_altitude + (end_altitude - start_altitude) * (alpha / max(1.0, alpha))
            # teacher_a[i][1] = float((current_altitude * 11.13 * 1e4 - 40) / (400 - 40))
            teacher_a[i][1] = float((current_altitude * 11.13 * 1e4 - 10) / (650 - 10))

            # if ended[i] or progress[i] >= self.args.iou_thresheld:
            #     teacher_a[i][0] = np.array([0, 0], dtype=np.float32)
            #     continue

            # if np.linalg.norm(current_pos - np.mean(obs[i]['gt_path_corners'][-1], axis=0)) < 1e-8:
            #     progress[i] = 1
            #     teacher_a[i][0] = np.array([0, 0], dtype=np.float32)
            #     continue
    
            # -------- find teacher next_pos --------
            # if self.haversine(current_pos, np.mean(obs[i]['gt_path_corners'][closest_step_index], axis=0)) > 0.01:
            #     teacher_point = np.mean(obs[i]['gt_path_corners'][closest_step_index], axis=0)
            #     line = [current_pos,teacher_point]
            # else:
            # line = [np.mean(obs[i]['gt_path_corners'][j], axis=0) for j in range(len(obs[i]['gt_path_corners']))]

            teacher_point = np.mean(obs[i]['gt_path_corners'][closest_step_index], axis=0)
            line = [current_pos,teacher_point]

            # if self.feedback == 'student':
            #     # -------- find teacher next_pos --------
            #     # shortest path, from current location to destination
            #     line = [current_pos,np.mean(obs[i]['gt_path_corners'][-1], axis=0)]
            # else:
            #     # -------- find teacher next_pos --------
            #     if self.haversine(current_pos, np.mean(obs[i]['gt_path_corners'][closest_step_index], axis=0)) > 0.01:
            #         teacher_point = np.mean(obs[i]['gt_path_corners'][closest_step_index], axis=0)
            #         line = [current_pos,teacher_point]
            #     else:
            #         line = [np.mean(obs[i]['gt_path_corners'][j], axis=0) for j in range(len(obs[i]['gt_path_corners']))]

            # shortest path
            # line = [current_pos,np.mean(obs[i]['gt_path_corners'][-1], axis=0)]

            view_point[i][closest_step_index] =True
            goal_corner_center = np.mean(obs[i]['gt_path_corners'][-1], axis=0)
            polygon = corners[i]
            shapely_poly = shapely.geometry.Polygon(polygon)

            # in teacher forcing learning, the trajectory will be followed step by step
            intersection_line = []

            shapely_line = shapely.geometry.LineString(line)
            # 计算交集
            intersection = shapely_poly.intersection(shapely_line)
            # 根据交集类型处理
            if intersection.is_empty:
                print("No intersection found.")
            else:
                if intersection.geom_type == 'LineString':
                    intersection_line = list(intersection.coords)
                elif intersection.geom_type == 'MultiLineString':
                    intersection_line = [coord for line_string in intersection.geoms for coord in line_string.coords]


            if intersection_line == []:
                print(line, closest_step_index)

            min_distance = 1
            closest_point = None
            # 将 intersection_line 转换为 NumPy 数组以便进行向量化操作
            intersection_array = np.array(intersection_line)
            # 计算所有点到 goal_corner_center 的距离
            distances = np.linalg.norm(intersection_array - goal_corner_center, axis=1)
            # 找到最小距离的索引
            min_index = np.argmin(distances)
            # 更新最小距离和 teacher_a[i][0]
            if distances[min_index] < min_distance:
                min_distance = distances[min_index]
                closest_point = intersection_array[min_index]

            if closest_point is not None:
                teacher_a[i][0] = closest_point

    
            _net_next_pos = 1e5 * (teacher_a[i][0] - current_pos)
            _net_y = (1e5 * ((corners[i][0] + corners[i][1]) / 2 - current_pos))
            _net_x = (1e5 * ((corners[i][1] + corners[i][2]) / 2 - current_pos))

            A = np.asmatrix([[_net_x[0], _net_y[0]], [_net_x[1], _net_y[1]]])
            b = np.asmatrix([_net_next_pos[0], _net_next_pos[1]]).T
            r = np.linalg.solve(A, b)
            # print('--------------r:',r)
            gt_next_pos_ratio = [r[0, 0], r[1, 0]]

            if max(gt_next_pos_ratio) > 1.1:
                print('greater 1:',teacher_a[i][0])

            max_of_gt_next_pos_ratio = max(abs(gt_next_pos_ratio[0]), abs(gt_next_pos_ratio[1]), 1)  # in [-1,1]
            gt_next_pos_ratio[0] /= max_of_gt_next_pos_ratio
            gt_next_pos_ratio[1] /= max_of_gt_next_pos_ratio

            teacher_a[i][0] = np.array(gt_next_pos_ratio, dtype=np.float32)
            # print('gt_next_pos_ratio:',teacher_a[i])
            
        return teacher_a, progress, view_point


    def gps_to_img_coords(self, gps, gps_botm_left, gps_top_right, lat_ratio):
        return int(round((gps[1] - gps_botm_left[1]) / lat_ratio)), int(round((gps_top_right[0] - gps[0]) / lat_ratio))
    
    # def create_detectron2_instances(self, obs, full_features):
    #     """
    #     直接从目标创建 Detectron2 Instances 对象
        
    #     Args:
    #         targets: 您的目标格式列表
    #         image_size: (height, width) 元组
    #         transforms: 可选的变换对象
        
    #     Returns:
    #         Instances 对象
    #     """
    #     image_size = obs[0]['current_view'].shape[:2]
    #     # print('image_size:',image_size)
    #     all_instances = []
        
    #     max_bbox_number = self.action_model.cfg.MODEL.SparseRCNN.NUM_PROPOSALS
    #     for ob in obs:
    #         boxes = ob['view_obj_bbox']
    #         labels = ob['view_obj_cls']
    #         # 确保是 tensor 格式
    #         if isinstance(boxes, np.ndarray):
    #             boxes = torch.from_numpy(boxes)
    #         if isinstance(labels, np.ndarray):
    #             labels = torch.from_numpy(labels)
            
    #         # print('boxes：',boxes.shape)
            
    #         if len(boxes) > max_bbox_number:
    #             boxes = boxes[:max_bbox_number]
    #             labels = labels[:max_bbox_number]

    #         # 创建 Instances 对象
    #         instances = Instances(image_size)
    #         instances.gt_boxes = Boxes(boxes)
    #         instances.gt_classes = labels
    #         all_instances.append(instances.to(self.args.device_id))
        

    #     res_h_w = self.action_model.cfg.MODEL.ROI_BOX_HEAD.POOLER_RESOLUTION
    #     # print('full_features:',full_features.shape)
    #     images_whwh = list()
    #     for ob in obs:
    #         h, w = ob['current_view'].shape[:2]
    #         images_whwh.append(torch.tensor([w, h, w, h], dtype=torch.float32, device=self.args.device_id))
    #     images_whwh = torch.stack(images_whwh)
    #     batch_inputs = {
    #         'features':[full_features.reshape(full_features.shape[0], res_h_w, res_h_w, -1).permute(0,3,1,2)],
    #         'images_whwh':images_whwh,
    #         'instances':all_instances
    #     }
    #     return batch_inputs

    def create_detectron2_instances(self, obs, full_features):
        """
        直接从目标创建 Detectron2 Instances 对象
        
        Args:
            targets: 您的目标格式列表
            image_size: (height, width) 元组
            transforms: 可选的变换对象
        
        Returns:
            Instances 对象
        """
        
        all_instances = []
        for ob in obs:
            instances = ob['instances']
            all_instances.append(instances.to(self.args.device_id))

        seq_len = full_features.shape[1]
        res_h_w = int(round(math.sqrt(seq_len)))
        if res_h_w * res_h_w != seq_len:
            raise ValueError(
                'full_features must be a square spatial grid, got {} tokens'.format(seq_len)
            )
        images_whwh = list()
        for ob in obs:
            h, w = ob['current_view'].shape[:2]
            images_whwh.append(torch.tensor([w, h, w, h], dtype=torch.float32, device=self.args.device_id))
        images_whwh = torch.stack(images_whwh)
        name_to_id = {name.lower(): idx for idx, name in enumerate(object_list)}
        des_object_ids = []
        for ob in obs:
            des_name = str(ob.get('des_object_name', '')).strip().lower()
            des_object_ids.append(name_to_id.get(des_name, len(object_list) - 1))
        batch_inputs = {
            'features':[full_features.reshape(full_features.shape[0], res_h_w, res_h_w, -1).permute(0,3,1,2)],
            'images_whwh':images_whwh,
            'instances':all_instances,
            'des_object_ids':torch.tensor(des_object_ids, dtype=torch.long),
        }
        return batch_inputs

    def rollout(self, train_ml=None, not_in_train=False, is_collect_dataset=False, nss_w=0, **kwargs):
        # Prompt-VLM inference path (the learned CMT rollout below is kept only
        # for reference; it needs the original checkpointed tokenizer/vision
        # models which are not part of the PromptVLMVLN baseline).
        if str(getattr(self.args, 'nav_model', 'deepseek')).lower() != 'none':
            return self.prompt_rollout(not_in_train=not_in_train)

        raise RuntimeError(
            'the legacy learned CMT policy needs the original tokenizer/lang/vision '
            'checkpoints, which are not wired into PromptVLMVLN; use '
            '--nav_model deepseek|glm|qwen (or --vlm_dry_run for an offline loop test)')

        obs = self.env._get_obs(t=0, not_in_train=not_in_train, img_aug=self.img_aug, feedback=self.feedback)
        batch_size = len(obs)
        view_point = []
        for i in range(len(obs)):
            each_view = [True if j == 0  else False for j in range(len(obs[i]['gt_path_corners'])) ]
            view_point.append(each_view)

        # -------------------------------------------------------------------------------------- #
        # # Language input
        # -------------------------------------------------------------------------------------- #
        lang_inputs = []
        for i, ob in enumerate(obs):
            # print('instructions:',ob['instructions'],ob['gt_path_corners'][0])
            lang_inputs.append(ob['instructions'].lower())

        encoding = self.tokenizer(lang_inputs, padding=True, return_tensors="pt")
        input_ids = encoding['input_ids'].to(self.args.device_id)
        attention_mask = encoding['attention_mask'].to(self.args.device_id)
        lang_features = self.lang_model(input_ids, attention_mask)
        # self.update_class_text_embeddings()

            
        # Record starting points of the current batch
        current_view_corners = [np.array(ob['gt_path_corners'][0]) for ob in obs]
        current_directions = [np.array(ob['starting_angle']) for ob in obs]
        direction_t = torch.from_numpy(np.array(current_directions))
        traj = [defaultdict(list) for ob in obs]
        for i, ob in enumerate(obs):
            traj[i]['instr_id'] = ob['map_name'] + '__' + ob['route_index']
            rounds = lang_inputs[i].split('[QUE]')
            remove = 0
            for r in rounds:
                if 'Yes' in r[0:5]:
                    remove += 1
            traj[i]['num_dia'] = len(rounds) - remove
            # print('gt path cornaers:',np.array(ob['gt_path_corners']).shape)
            traj[i]['path_corners'] = [(np.array(ob['gt_path_corners'][0]), ob['starting_angle'])]
            traj[i]['gt_path_corners'] = ob['gt_path_corners']
            traj[i]['des_object_name'] = ob['des_object_name']

        # for multi path strategy
        is_show = self.args.is_show
        if self.args.inference == True and is_show:
            use_multi_traj = True
        else:
            use_multi_traj = False
        if use_multi_traj:
            multi_traj = traj.copy()

        # Initialization the finishing status
        ended = np.array([False] * batch_size)

        # Init the logs
        navigation_loss = torch.tensor(0.0).to(self.args.device_id)
        detect_loss = torch.tensor(0.0).to(self.args.device_id)
        obj_sel_sums = {'topk_hit': 0, 'topk_pos': 0,
                        'margin_sum': 0.0, 'pos_score_sum': 0.0,
                        'neg_score_sum': 0.0, 'loss_sum': 0.0,
                        'cov_hit': 0, 'cov_total': 0}
        obj_sel_n = 0
        input = {
            'directions': deque(maxlen=self.args.use_history_len),
            'frames': deque(maxlen=self.args.use_history_len),
            'pos': deque(maxlen=self.args.use_history_len),
            'lenths': [0 for _ in range(batch_size)],
            'lang': lang_features,
            'lang_mask': attention_mask,
            'full_actions': [],
            'full_progress': []
        }

        # -------------------------------------------------------------------------------------- #
        # begin iteration;
        # -------------------------------------------------------------------------------------- #
        for t in range(self.args.max_action_len):
            # -------------------------------------------------------------------------------------- #
            # # collect dataset
            # -------------------------------------------------------------------------------------- #
            if is_collect_dataset:
                for  ob in obs:
                    # print(ob['view_obj_bbox'])
                    assert (ob['view_obj_bbox'][:, 2:] >= ob['view_obj_bbox'][:, :2]).all()

                    name = '{}_{}_{}'.format(ob['map_name'], ob['route_index'], str(t))
                    self.collect_dataset[name] = {
                            # 'view_obj_bbox' :(ob['view_obj_bbox'] * self.env.view_size[0]).tolist(),
                            'view_obj_bbox' :(ob['view_obj_bbox']).tolist(),
                            'view_obj_cls' :ob['view_obj_cls'].tolist(),
                    }
                    
                    seg_name = '{}_{}'.format(ob['map_name'], ob['route_index'])
                    if seg_name not in self.collect_seg_dataset.keys():
                        self.collect_seg_dataset[seg_name] = [
                                    {
                                'seg_masks': (ob['seg_masks']).tolist(),
                                'seg_class_ids': (ob['seg_class_ids']).tolist(),
                                'step': str(t),
                            }
                        ]
                    else:
                        self.collect_seg_dataset[seg_name].append(
                                    {
                                'seg_masks': (ob['seg_masks']).tolist(),
                                'seg_class_ids': (ob['seg_class_ids']).tolist(),
                                'step': str(t),
                            }
                        )
                   
            # -------------------------------------------------------------------------------------- #
            # # image input
            # -------------------------------------------------------------------------------------- #
            ################################################
            # 直接从 obs 提取 'current_view' 并进行处理
            images = np.array([ob['current_view'] for ob in obs], dtype=np.float32)
            # 反转颜色通道 (从 BGR 到 RGB)
            images = images[:, :, :, ::-1]
            # 转换形状，从 (N, W, H, C) 到 (N, C, W, H)
            images = images.transpose(0, 3, 1, 2)
            # 确保数据是内存连续的
            images = np.ascontiguousarray(images)

            # [4, 49, 768]
            # with torch.autocast(enabled=is_enabled,device_type='cuda'):
            im_feature, full_features, spatial_features, current_dense_features = self.vision_model(
                torch.from_numpy(images).to(self.args.device_id)
            )#.flatten(-2, -1)
            # print('im_feature:',im_feature.shape)
            
            # -------------------------------------------------------------------------------------- #
            # # direction input
            # -------------------------------------------------------------------------------------- #
            # direction embeddings;
            current_direct = direction_t.view(-1, 1).to(self.args.device_id)
            direction = torch.concat([torch.sin(current_direct / 180 * np.pi), torch.cos(current_direct / 180 * np.pi)], dim=1)

            # -------------------------------------------------------------------------------------- #
            # # action prediction
            # -------------------------------------------------------------------------------------- #
            input['lenths'] = [input['lenths'][i] + 1 if (not ended[i] and input['lenths'][i] < self.args.use_history_len) else input['lenths'][i] for i in range(len(obs))]

            # current postion, used for the graph aware attention, like duet;
            # [bs, 2] reletive pos from start point, at time t;
            pos_tensor = []
            for i in range(len(obs)):
                pos_tensor.append((np.mean(traj[i]['path_corners'][0][0], axis=0) - np.mean(current_view_corners[i], axis=0)) / 0.001)
            pos_tensor = np.array(pos_tensor, dtype=np.float32)
            input['pos'].append(pos_tensor)

            ###
            # temp save im_feature and direction
            if current_dense_features is not None:
                input['frames'].append(current_dense_features)
            else:
                input['frames'].append(full_features)
            input['directions'].append(direction)
            # input['object'].append(0)
            # view_description = [ob['view_description'] for ob in obs]

            # -------------------------------------------------------------------------------------- #
            # # Get ground truth
            # -------------------------------------------------------------------------------------- #
            if not 'test' in self.env_name:
                # Get ground truth
                target, gt_progress,view_point = self.teacher_action(obs, ended, current_view_corners,  current_directions,view_point=view_point)  # Retrun gt action for every batch that have not reached the end
            else:
                target, gt_progress = None, None

            if not self.prepare_dataset:
                batch_inputs =  self.create_detectron2_instances(obs, full_features)

                input['full_actions'].append(target)
                input['full_progress'].append(gt_progress)
                # self.use_detect = True

                gt_seg_masks_list = [torch.tensor(ob['seg_masks']).to(self.args.device_id) for ob in obs]
                gt_seg_cls_list = [torch.tensor(ob['seg_class_ids']).to(self.args.device_id) for ob in obs]
                # print('gt_seg_masks:',gt_seg_masks.shape)
                
                batch_navigation_loss, bbox_output, position_output, direction_g, im_feature_g = self.action_model(
                    directions=input['directions'],
                    frames=input['frames'],
                    pos = input['pos'],
                    lenths=input['lenths'],
                    lang=input['lang'],
                    lang_mask=input['lang_mask'],
                    object_cond_topk=getattr(self, 'current_anneal_topk', self.args.object_cond_topk),
                    timestep = t,
                    batch_inputs=batch_inputs,
                    target=input['full_actions'], 
                    gt_progress=input['full_progress'],
                    use_detect = self.use_detect,
                    use_seg = self.use_seg,
                    spatial_features= spatial_features,
                    lang_inputs = lang_inputs,
                    gt_seg_masks = gt_seg_masks_list,
                    gt_seg_cls = gt_seg_cls_list,
                )

                obj_stats = getattr(
                    self.action_model.detection_action_model, 'last_obj_sel_stats', None)
                if self.use_detect and obj_stats is not None and obj_stats['n'] > 0:
                    for key in obj_sel_sums:
                        obj_sel_sums[key] += obj_stats[key]
                    obj_sel_n += obj_stats['n']
                
                # update them
                # 当前帧的 dense 特征只用于本次决策，历史帧统一存 compact 49 token
                input['frames'][-1] = full_features
                input['directions'][-1] = direction_g
                # for idx, kk in enumerate(input['frames']):
                #     print('frames:',idx, kk.shape)
            else:
                position_output = torch.randn(len(obs),4).to(self.args.device_id) * 0
                # print('prepare dataset in teacher mode !!')

            # input['object'][-1] = object_embeding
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
  
            a_t_next_pos_ratio = pred_next_pos_ratio.cpu().detach().numpy()
            a_t_altitude = pred_altitude.cpu().detach().numpy()
            # pred_progress_t = pred_progress.sigmoid().cpu().detach().numpy()
            pred_progress_t = pred_progress.cpu().detach().numpy()

            
            # -------------------------------------------------------------------------------------- #
            # # calculate loss
            # -------------------------------------------------------------------------------------- #
            if not not_in_train and not self.prepare_dataset:
                ## detection task: bbox loss
                
                # print('bbox_cls_loss:',bbox_cls_loss)
                if self.use_detect:
                    detect_loss += bbox_output
                    if torch.isnan(bbox_output):
                        print('bbox_cls_loss is NaN! ', bbox_output)
                    # print((loss_pos + loss_pos_atan + loss_altitude + loss_progress),detection_loss)

                # batch_navigation_loss= self.get_loss(obs, position_output, pred_next_pos_ratio, pred_altitude, pred_progress, target, gt_progress)
                navigation_loss += batch_navigation_loss
          


            # # -------------------------------------------------------------------------------------- #
            # # # plot object detection results
            # # -------------------------------------------------------------------------------------- #
            # self.use_detect = True
            # if self.args.inference == True and self.use_detect:
            #     # select_data = '{}_{}'.format('647','0_2')
            #     select_data = None
            #     if self.args.inference == True and not 'test' in self.env_name:
            #     # if True:


            #         # print(bbox_output)
            #         images *= self.rgb_std
            #         images += self.rgb_mean

            #         # check gt bbox
            #         # for idx, ob in enumerate(obs):  
            #         #     tmp_img = images[idx]
            #         #     tmp_img = tmp_img[np.newaxis, :]
            #         #     # print('tmp_img：',tmp_img.shape)
            #         #     targets = {
            #         #         "pred_logits": torch.tensor(ob['view_obj_cls']).float().cpu().detach().numpy(),
            #         #         "pred_boxes": torch.tensor(ob['view_obj_bbox']).to(self.args.device_id),
            #         #     }
            #         #     # print('targets:',targets['pred_boxes'].shape, targets['pred_boxes'])
            #         #     save_path_prefix = '{}/pred_obj_detect/{}_'.format(self.args.pred_dir, self.env_name)
            #         #     plot_gt_bbox_plt(tmp_img, obs, t, targets, save_path_prefix,select_data=select_data)

            #         save_path_prefix = '{}/pred_obj_detect/{}_'.format(self.args.pred_dir, self.env_name)
            #         plot_detr_bbox_plt(images, obs, t, bbox_output, save_path_prefix,select_data=select_data,threshold=0.3)

            
            # -------------------------------------------------------------------------------------- #
            # # Log the trajectory
            # -------------------------------------------------------------------------------------- #
            is_test_env = 'test' in self.env_name

            # 使用列表推导式和条件语句优化循环
            for i, ob in enumerate(obs):
                if ended[i]:
                    continue  # 如果已经结束，跳过当前循环

                # 直接添加动作和进度
                traj[i]['actions'].append([a_t_next_pos_ratio[i],a_t_altitude[i]])
                traj[i]['progress'].append(pred_progress[i].item())
                
                # # for debug or get gt path
                # traj[i]['actions'].append(target[i])
                # traj[i]['progress'].append(gt_progress[i].item())

                # 在非测试环境中添加 gt_actions 和 gt_progress
                if not is_test_env:
                    traj[i]['gt_actions'].append(target[i])
                    traj[i]['gt_progress'].append(gt_progress[i].item())

            # -------------------------------------------------------------------------------------- #
            # obtain the action and iteract with the simulator;
            # -------------------------------------------------------------------------------------- #
            if self.feedback == 'teacher':
                a_t = target
                pred_progress_t = gt_progress

            elif self.feedback == 'student':  # student
                a_t = [[a_t_next_pos_ratio[j], a_t_altitude[j]] for j in range(len(obs))]

                # for debug or get gt path
                # a_t = target
                # pred_progress_t = gt_progress
            else:
                sys.exit('Invalid feedback option')

            # # -------------------------------------------------------------------------------------- #
            # # obtain the action and iteract with the simulator;
            # # -------------------------------------------------------------------------------------- #
            # Interact with the simulator with actions
            for i in range(len(obs)):
                if pred_progress_t[i] >= self.args.iou_thresheld and self.feedback == 'teacher':
                    # Updated 'ended' list and make environment action
                    ended[i] = True
                    continue
                elif pred_progress_t[i] >= self.args.iou_thresheld and self.feedback == 'student':
                    # Updated 'ended' list and make environment action
                    ended[i] = True
                    continue
                elif t == self.args.max_action_len - 1:
                    ended[i] = True
                    continue

                # action: theta distance altitude;
                a_direction = (math.atan2(a_t[i][0][0], a_t[i][0][1]) / np.pi + 2) / 2 % 1
                a_distance = np.linalg.norm(a_t[i][0]) * (np.linalg.norm(current_view_corners[i][0] - current_view_corners[i][1]) / 2)  # * view_coner edge lenth
                a_altitude = a_t[i][1]
                

                new_current_view_corners, current_directions[i] = self.move_view_corners(
                    current_view_corners[i],
                    round(a_direction * 360),
                    a_distance,
                    # round(a_altitude * 360) + 40,
                    round(a_altitude * 640) + 10,
                    obs[i]['gps_botm_left'],
                    obs[i]['gps_top_right'],
                    current_directions[i])
                
                current_view_corners[i] = new_current_view_corners


            # Save trajectory output
            for i, ob in enumerate(obs):
                if not ended[i]:
                    traj[i]['path_corners'].append((current_view_corners[i], current_directions[i]))

                        # -------------------------------------------------------------------------------------- #
            # # record trajectory for multi path
            # -------------------------------------------------------------------------------------- #
            if use_multi_traj:
                for i, ob in enumerate(obs):
                    # 如果已经结束，跳过当前循环
                    if ended[i]:
                        continue  
                    
                    ###############
                    multi_selected_position_output = position_output
                    multi_pred_next_pos_ratio = multi_selected_position_output[..., 0:2]
                    multi_pred_altitude = multi_selected_position_output[..., 2]
                    multi_conf = multi_selected_position_output[:, :, 3]
                    # predicted progress
                    arg_score_idx = torch.argmax(position_output[:, :, 4], dim=1)
                    batch_indices = torch.arange(batch_size, device=position_output.device)
                    selected_position_output = position_output[batch_indices, arg_score_idx, :]
                    pred_progress = selected_position_output[:, 3]
                    pred_progress = torch.clip(pred_progress,0,1)
                    # Predicted altitude
                    multi_pred_altitude = torch.clip(multi_pred_altitude,0,1)
                    # Predicted waypoint
                    multi_max_of_a_t_next_pos_ratio = torch.max(torch.abs(multi_pred_next_pos_ratio), torch.tensor(1.0))
                    multi_pred_next_pos_ratio = multi_pred_next_pos_ratio / multi_max_of_a_t_next_pos_ratio
                    # to numpy
                    multi_a_t_next_pos_ratio = multi_pred_next_pos_ratio.cpu().detach().numpy()
                    multi_a_t_altitude = multi_pred_altitude.cpu().detach().numpy()
                    multi_conf = multi_conf.cpu().detach().numpy()
                    ###############
                    # print('multi_selected_position_output',multi_selected_position_output.shape)
                    # print('multi_a_t_next_pos_ratio',multi_a_t_next_pos_ratio.shape)
                    # print('multi_a_t_altitude',multi_a_t_altitude.shape)
                    # 直接添加动作和进度
                    multi_traj[i]['actions'].append([multi_a_t_next_pos_ratio[i],multi_a_t_altitude[i],multi_conf[i]])
                    multi_traj[i]['progress'].append(pred_progress[i].item())

                    # 在非测试环境中添加 gt_actions 和 gt_progress
                    if not is_test_env:
                        multi_traj[i]['gt_actions'].append(target[i])
                        multi_traj[i]['gt_progress'].append(gt_progress[i].item())


                    # ############
                    # multi_current_view_corners_list = []
                    # multi_current_directions_list = []

                    # multi_a_t = [[a_t_next_pos_ratio[j], a_t_altitude[j]] for j in range(len(obs))]
                    # for idx_query in range(multi_a_t[0][0].shape[1]):
                    #     # action: theta distance altitude;
                    #     a_direction = (math.atan2(multi_a_t[i][0][0][idx_query], multi_a_t[i][0][1][idx_query]) / np.pi + 2) / 2 % 1
                    #     a_distance = np.linalg.norm(multi_a_t[i][0][idx_query]) * (np.linalg.norm(current_view_corners[i][0] - current_view_corners[i][1]) / 2)  # * view_coner edge lenth
                    #     a_altitude = multi_a_t[i][1][idx_query]
                        
                    #     multi_new_current_view_corners, multi_current_directions = self.move_view_corners(
                    #         current_view_corners[i],
                    #         round(a_direction * 360),
                    #         a_distance,
                    #         # round(a_altitude * 360) + 40,
                    #         round(a_altitude * 640) + 10,
                    #         obs[i]['gps_botm_left'],
                    #         obs[i]['gps_top_right'],
                    #         current_directions[i])

                    #     multi_current_view_corners_list.append(multi_new_current_view_corners)
                    #     multi_current_directions_list.append(multi_current_directions)
                    # multi_traj[i]['path_corners'].append((np.stack(multi_current_view_corners_list,axis=0), np.stack(multi_current_directions_list,axis=0)))
                    # ############
                    multi_traj[i]['path_corners'].append((current_view_corners[i], current_directions[i]))
                    


            # when collecting dataset, run max_step_len to get the maxinimize object detect labels in case of different batch padding. 
            if is_collect_dataset:
                pass
            else:
                # Early exit if all ended   
                if ended.all():
                    break

            # -------------------------------------------------------------------------------------- #
            # # Update the status
            # -------------------------------------------------------------------------------------- #
            direction_t = torch.from_numpy(np.array(current_directions))
            obs = self.env._get_obs(corners=current_view_corners, directions=current_directions, t=t+1, not_in_train=not_in_train, img_aug=self.img_aug, feedback=self.feedback)  # get gt_obs


        # -------------------------------------------------------------------------------------- #
        # # total loss
        # -------------------------------------------------------------------------------------- #
        if train_ml is not None:
            total_loss = ( navigation_loss + detect_loss * self.detect_wight ) * train_ml / batch_size
            if self.feedback == 'teacher':
                self.teacher_loss += total_loss
            elif self.feedback == 'student':
                self.student_loss += total_loss
            else:
                assert False

            self.logs['navigation_loss'].append((navigation_loss * train_ml / batch_size).item())
            self.logs['detect_loss'].append(( (detect_loss * self.detect_wight) * train_ml / batch_size).item())
            self.logs['total_loss'].append(( (navigation_loss + detect_loss * self.detect_wight) * train_ml / batch_size).item())
            if obj_sel_n > 0:
                self.logs['object_sel_recall'].append(
                    obj_sel_sums['topk_hit'] / max(1, obj_sel_sums['topk_pos']))
                self.logs['object_sel_margin'].append(
                    obj_sel_sums['margin_sum'] / obj_sel_n)
                self.logs['object_sel_pos_score'].append(
                    obj_sel_sums['pos_score_sum'] / obj_sel_n)
                self.logs['object_sel_neg_score'].append(
                    obj_sel_sums['neg_score_sum'] / obj_sel_n)
                self.logs['object_sel_loss'].append(
                    obj_sel_sums['loss_sum'] / obj_sel_n)
                self.logs['object_sel_coverage'].append(
                    obj_sel_sums['cov_hit'] / max(1, obj_sel_sums['cov_total']))
                self.logs['object_sel_terms'].append(obj_sel_n)

        
        # -------------------------------------------------------------------------------------- #
        # # For inference. Visualization is saved.
        # -------------------------------------------------------------------------------------- #
        if self.args.inference == True and not 'test' in self.env_name:
            if use_multi_traj:
                self.plot_multi_traj(obs, multi_traj, not_in_train)
            else:
                self.plot_traj(obs, traj, not_in_train)
  
        return traj
    

    def get_loss(self, obs, position_output, pred_next_pos_ratio, pred_altitude, pred_progress, target, gt_progress):
        navigation_loss = 0

        target_pos = torch.tensor([t[0] for t in target]).to(self.args.device_id)
        target_altitude  = torch.tensor([t[1] for t in target]).to(self.args.device_id)
        gt_progress_gpu = torch.tensor(gt_progress[:, 0]).to(self.args.device_id)

        # 计算位置损失
        loss_pos = self.position_loss(pred_next_pos_ratio, target_pos)
        # 计算 atan2 的损失
        pred_angle = (torch.atan2(pred_next_pos_ratio[:, 0], pred_next_pos_ratio[:, 1]) / torch.pi + 2) / 2 % 1
        target_angle = (torch.atan2(pred_next_pos_ratio[:, 0], target_pos[:, 1]) / torch.pi + 2) / 2 % 1
        loss_pos_atan = self.position_loss(pred_angle, target_angle)
        # 计算高度损失
        loss_altitude = self.position_loss(pred_altitude, target_altitude)
        # 计算进度损失
        loss_progress = self.progress_loss(pred_progress, gt_progress_gpu)
        # 累加各项损失
        navigation_loss += (loss_pos + loss_pos_atan + loss_altitude + loss_progress)

        # pred_info = position_output
        # # print(target_pos.shape,target_altitude.unsqueeze(1).shape,gt_progress_gpu.unsqueeze(1).shape)
        # # print(target_pos.max(),target_pos.min())
        # gt_info = torch.cat([target_pos,target_altitude.unsqueeze(1),gt_progress_gpu.unsqueeze(1)],dim=1)
        # nav_loss, all_matched_indices = self.progress_regression(pred_info, gt_info)
        # navigation_loss += nav_loss

        # 检查是否存在 NaN 损失
        if torch.isnan(navigation_loss):
            print('navigation_loss is NaN! ', navigation_loss)

        return navigation_loss
    
    def plot_traj(self,obs, traj, not_in_train):
        for i in range(len(obs)):
            img = self.env.map_batch[obs[i]['map_name']].copy()
            ###############################################
            # Draw is not arrive the destination

            start_point_array = traj[i]['path_corners'][0][0]
            start_center = np.mean(start_point_array, axis=0)
            end_center = np.mean(traj[i]['path_corners'][-1][0], axis=0)
            start_angle = round(get_direction(start_center, (start_point_array[0] + start_point_array[1]) / 2) ) % 360
            
            relative_angle = round(get_direction(start_center, end_center) ) % 360
            move_angle  = (-start_angle + relative_angle + 360) % 360
            # view_range = self.haversine(obs[i]['gt_path_corners'][-1][0],obs[i]['gt_path_corners'][-1][1])
            if traj[i]['gt_progress'][-1] >= self.args.iou_thresheld:
                long_text = "{}. start angle:{},relative angle:{},move angle:{}. Instruction: {}".format("Arrived",start_angle,relative_angle,move_angle,obs[i]['instructions'])
                put_multiline_text(img, long_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            else:
                # print("map name:{}, progress:{}".format(obs[i]['map_name'] + '_' + obs[i]['route_index'], traj[i]['gt_progress'][-1]),len(traj[i]['progress']))
                long_text = "{}. start angle:{},relative angle:{},move angle:{}. Instruction: {}".format("Not arrived",start_angle,relative_angle,move_angle,obs[i]['instructions'])
                put_multiline_text(img, long_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            # if traj[i]['gt_progress'][-1] >= self.args.iou_thresheld:
            #     long_text = "{}. start angle:{},relative angle:{},move angle:{}.".format("Arrived",start_angle,relative_angle,move_angle)
            #     put_multiline_text(img, long_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            # else:
            #     # print("map name:{}, progress:{}".format(obs[i]['map_name'] + '_' + obs[i]['route_index'], traj[i]['gt_progress'][-1]),len(traj[i]['progress']))
            #     long_text = "{}. start angle:{},relative angle:{},move angle:{}.".format("Not arrived",start_angle,relative_angle,move_angle)
            #     put_multiline_text(img, long_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

            
            # Draw destination aera
            color_point = (255, 165, 0)
            color_text = (255, 255, 255)
            
            start_color_arrow = (255,0,0)
            start_color_rectangle = (255,0,0)
            end_color_arrow = (51, 153, 255)
            end_color_rectangle = (51, 153, 255)
            mid_color_arrow = (255, 165, 0)
            mid_color_rectangle = (255, 255, 255)

            gt_color_rectangle = (0, 0, 255)
            gt_color_point = (0, 0, 255)
            j = -1
            # for j in range(1,len(traj[i]['gt_path_corners'])):
            if True:
                line_w = 5
                cv2.drawContours(img, [np.array(
                    [[self.gps_to_img_coords([traj[i]['gt_path_corners'][j][0][0], traj[i]['gt_path_corners'][j][0][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['gt_path_corners'][j][1][0], traj[i]['gt_path_corners'][j][1][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['gt_path_corners'][j][2][0], traj[i]['gt_path_corners'][j][2][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['gt_path_corners'][j][3][0], traj[i]['gt_path_corners'][j][3][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])]])], 0, gt_color_rectangle, line_w)
                destination_coord = self.gps_to_img_coords(
                        np.mean(traj[i]['gt_path_corners'][j], axis=0),
                        obs[i]['gps_botm_left'],
                        obs[i]['gps_top_right'],
                        obs[i]['lat_ratio'])
                destination_coord = np.array(destination_coord, dtype=np.int32)
                cv2.circle(img, destination_coord, color=gt_color_point, thickness=-1, radius=10)

                # cv2.putText(img, 'Destination: '+str(j),
                #                 self.gps_to_img_coords([traj[i]['gt_path_corners'][j][0][0], traj[i]['gt_path_corners'][j][0][1]], obs[i]['gps_botm_left'],
                #                                         obs[i]['gps_top_right'],
                #                                         obs[i]['lat_ratio']),
                #                 cv2.FONT_HERSHEY_SIMPLEX, 1, color_text, 1, cv2.LINE_AA)
            
            ################################################
            for j in range(len(traj[i]['actions'])):
                # Draw the bounding box for view area.
                if j == 0:
                    color_rectangle = start_color_rectangle
                    line_w = 5
                elif j == len(traj[i]['actions']) - 1:
                    color_rectangle = end_color_rectangle
                    line_w = 5
                else:
                    color_rectangle = mid_color_rectangle
                    line_w = 1
                cv2.drawContours(img, [np.array(
                    [[self.gps_to_img_coords([traj[i]['path_corners'][j][0][0][0], traj[i]['path_corners'][j][0][0][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['path_corners'][j][0][1][0], traj[i]['path_corners'][j][0][1][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['path_corners'][j][0][2][0], traj[i]['path_corners'][j][0][2][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['path_corners'][j][0][3][0], traj[i]['path_corners'][j][0][3][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])]])], 0, color_rectangle, line_w)
                
                # if j == 0 or j == len(traj[i]['actions']) - 1:
                cv2.putText(img, 'step: '+str(j),
                                self.gps_to_img_coords([traj[i]['path_corners'][j][0][0][0], traj[i]['path_corners'][j][0][0][1]], obs[i]['gps_botm_left'],
                                                        obs[i]['gps_top_right'],
                                                        obs[i]['lat_ratio']),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, color_text, 1, cv2.LINE_AA)

                # Draw a line connecting the current aera center and the next aera center
                current_coord = self.gps_to_img_coords(
                    np.mean(traj[i]['path_corners'][j][0], axis=0),
                    obs[i]['gps_botm_left'],
                    obs[i]['gps_top_right'],
                    obs[i]['lat_ratio'])
                current_coord = np.array(current_coord, dtype=np.int32)
                cv2.circle(img, current_coord, color=color_point, thickness=-1, radius=10)

                if j == 0 or j == (len(traj[i]['actions']) - 1):
                    if j == 0:
                        current_color_arrow = start_color_arrow
                    if j == (len(traj[i]['actions']) - 1):
                        current_color_arrow = end_color_arrow

                    head_coord = self.gps_to_img_coords(
                        (traj[i]['path_corners'][j][0][0] + traj[i]['path_corners'][j][0][1])/2,
                        obs[i]['gps_botm_left'],
                        obs[i]['gps_top_right'],
                        obs[i]['lat_ratio'])
                    head_coord = np.array(head_coord, dtype=np.int32)
                    cv2.arrowedLine(img, current_coord, np.array((current_coord * 2 / 3 + np.array(head_coord) / 3), dtype=np.int32) , current_color_arrow, thickness = 4)
                    
                if j <= (len(traj[i]['actions']) - 1):
                    a_direction = (math.atan2(traj[i]['actions'][j][0][0], traj[i]['actions'][j][0][1]) / np.pi + 2) / 2 % 1
                    a_distance = np.linalg.norm(traj[i]['actions'][j][0]) * (
                        np.linalg.norm(traj[i]['path_corners'][j][0][0] - traj[i]['path_corners'][j][0][1]) / 2)  # * view_coner edge lenth
                    a_altitude = traj[i]['actions'][j][1]

                    next_coord, _ = self.move_view_corners(
                        traj[i]['path_corners'][j][0],
                        round(a_direction * 360),
                        a_distance,
                        # round(a_altitude * 360) + 40,
                        round(a_altitude * 640) + 10,
                        obs[i]['gps_botm_left'],
                        obs[i]['gps_top_right'])
                    
                    # print('j:',j)
                    # print('current_coord:',np.mean(traj[i]['path_corners'][j][0], axis=0))
                    # print('next_coord:',np.mean(next_coord, axis=0))

                    next_coord = self.gps_to_img_coords(
                        np.mean(next_coord, axis=0),
                        obs[i]['gps_botm_left'],
                        obs[i]['gps_top_right'],
                        obs[i]['lat_ratio'])
                    cv2.arrowedLine(img, current_coord, next_coord, mid_color_arrow, thickness = 4)                        
                


            if not_in_train == True:
                save_path = '{}/pred_images/{}_{}_{}.jpg'.format(self.args.pred_dir, self.env_name,obs[i]['map_name'],obs[i]['route_index'])
                cv2.imwrite(save_path,img)
                # save_path = '{}/gt_images/{}_{}_{}.jpg'.format(self.args.pred_dir, self.env_name,obs[i]['map_name'],obs[i]['route_index'])
                # cv2.imwrite(save_path,img)
                

    def plot_multi_traj(self,obs, traj, not_in_train):
        for i in range(len(obs)):
            img = self.env.map_batch[obs[i]['map_name']].copy()
            ###############################################
            # Draw is not arrive the destination

            start_point_array = traj[i]['path_corners'][0][0]
            start_center = np.mean(start_point_array, axis=0)
            end_center = np.mean(traj[i]['path_corners'][-1][0], axis=0)
            start_angle = round(get_direction(start_center, (start_point_array[0] + start_point_array[1]) / 2) ) % 360
            
            relative_angle = round(get_direction(start_center, end_center) ) % 360
            move_angle  = (-start_angle + relative_angle + 360) % 360
            # view_range = self.haversine(obs[i]['gt_path_corners'][-1][0],obs[i]['gt_path_corners'][-1][1])
            if traj[i]['gt_progress'][-1] >= self.args.iou_thresheld:
                long_text = "{}. start angle:{},relative angle:{},move angle:{}. Instruction: {}".format("Arrived",start_angle,relative_angle,move_angle,obs[i]['instructions'])
                put_multiline_text(img, long_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            else:
                # print("map name:{}, progress:{}".format(obs[i]['map_name'] + '_' + obs[i]['route_index'], traj[i]['gt_progress'][-1]),len(traj[i]['progress']))
                long_text = "{}. start angle:{},relative angle:{},move angle:{}. Instruction: {}".format("Not arrived",start_angle,relative_angle,move_angle,obs[i]['instructions'])
                put_multiline_text(img, long_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)


            # Draw destination aera
            color_point = (255, 165, 0)
            color_text = (255, 255, 255)
            
            start_color_arrow = (255,0,0)
            start_color_rectangle = (255,0,0)
            end_color_arrow = (51, 153, 255)
            end_color_rectangle = (51, 153, 255)
            mid_color_arrow = (255, 165, 0)
            mid_color_rectangle = (255, 255, 255)

            gt_color_rectangle = (0, 0, 255)
            gt_color_point = (0, 0, 255)
            j = -1
            # for j in range(1,len(traj[i]['gt_path_corners'])):
            if True:
                line_w = 5
                cv2.drawContours(img, [np.array(
                    [[self.gps_to_img_coords([traj[i]['gt_path_corners'][j][0][0], traj[i]['gt_path_corners'][j][0][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['gt_path_corners'][j][1][0], traj[i]['gt_path_corners'][j][1][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['gt_path_corners'][j][2][0], traj[i]['gt_path_corners'][j][2][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['gt_path_corners'][j][3][0], traj[i]['gt_path_corners'][j][3][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])]])], 0, gt_color_rectangle, line_w)
                destination_coord = self.gps_to_img_coords(
                        np.mean(traj[i]['gt_path_corners'][j], axis=0),
                        obs[i]['gps_botm_left'],
                        obs[i]['gps_top_right'],
                        obs[i]['lat_ratio'])
                destination_coord = np.array(destination_coord, dtype=np.int32)
                cv2.circle(img, destination_coord, color=gt_color_point, thickness=-1, radius=10)


            for j in range(len(traj[i]['actions'])):
                # Draw the bounding box for view area.
                if j == 0:
                    color_rectangle = start_color_rectangle
                    line_w = 5
                elif j == len(traj[i]['actions']) - 1:
                    color_rectangle = end_color_rectangle
                    line_w = 5
                else:
                    color_rectangle = mid_color_rectangle
                    line_w = 1
                cv2.drawContours(img, [np.array(
                    [[self.gps_to_img_coords([traj[i]['path_corners'][j][0][0][0], traj[i]['path_corners'][j][0][0][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['path_corners'][j][0][1][0], traj[i]['path_corners'][j][0][1][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['path_corners'][j][0][2][0], traj[i]['path_corners'][j][0][2][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])],
                        [self.gps_to_img_coords([traj[i]['path_corners'][j][0][3][0], traj[i]['path_corners'][j][0][3][1]], obs[i]['gps_botm_left'],
                                                obs[i]['gps_top_right'],
                                                obs[i]['lat_ratio'])]])], 0, color_rectangle, line_w)
                
                # if j == 0 or j == len(traj[i]['actions']) - 1:
                cv2.putText(img, 'step: '+str(j),
                                self.gps_to_img_coords([traj[i]['path_corners'][j][0][0][0], traj[i]['path_corners'][j][0][0][1]], obs[i]['gps_botm_left'],
                                                        obs[i]['gps_top_right'],
                                                        obs[i]['lat_ratio']),
                                cv2.FONT_HERSHEY_SIMPLEX, 1, color_text, 1, cv2.LINE_AA)

                # Draw a line connecting the current aera center and the next aera center
                current_coord = self.gps_to_img_coords(
                    np.mean(traj[i]['path_corners'][j][0], axis=0),
                    obs[i]['gps_botm_left'],
                    obs[i]['gps_top_right'],
                    obs[i]['lat_ratio'])
                current_coord = np.array(current_coord, dtype=np.int32)
                cv2.circle(img, current_coord, color=color_point, thickness=-1, radius=10)

                if j == 0 or j == (len(traj[i]['actions']) - 1):
                    if j == 0:
                        current_color_arrow = start_color_arrow
                    if j == (len(traj[i]['actions']) - 1):
                        current_color_arrow = end_color_arrow

                    head_coord = self.gps_to_img_coords(
                        (traj[i]['path_corners'][j][0][0] + traj[i]['path_corners'][j][0][1])/2,
                        obs[i]['gps_botm_left'],
                        obs[i]['gps_top_right'],
                        obs[i]['lat_ratio'])
                    head_coord = np.array(head_coord, dtype=np.int32)
                    cv2.arrowedLine(img, current_coord, np.array((current_coord * 2 / 3 + np.array(head_coord) / 3), dtype=np.int32) , current_color_arrow, thickness = 4)
                    
                if j <= (len(traj[i]['actions']) - 1):
                    traj[i]['actions'][j][0] = traj[i]['actions'][j][0].reshape(-1,2)
                    traj[i]['actions'][j][1] = traj[i]['actions'][j][1].reshape(-1,1)
                    arg_score_idx = None
                    if len(traj[i]['actions'][j]) == 3:
                        arg_score_idx = np.argmax(traj[i]['actions'][j][2], axis=-1)
                    query_len = traj[i]['actions'][j][0].shape[0]
                    # print('query len:',query_len)
                    for kk in range(query_len):
                        a_direction = (math.atan2(traj[i]['actions'][j][0][kk][0], traj[i]['actions'][j][0][kk][1]) / np.pi + 2) / 2 % 1
                        a_distance = np.linalg.norm(traj[i]['actions'][j][0][kk]) * (
                            np.linalg.norm(traj[i]['path_corners'][j][0][0] - traj[i]['path_corners'][j][0][1]) / 2)  # * view_coner edge lenth
                        a_altitude = traj[i]['actions'][j][1][kk][0]

                        # print('a_direction:',a_direction)
                        # print('a_distance:',a_distance)
                        # print('a_altitude:',a_altitude)
                        # print('arg_score_idx:',arg_score_idx)

                        next_coord, _ = self.move_view_corners(
                            traj[i]['path_corners'][j][0],
                            round(a_direction * 360),
                            a_distance,
                            # round(a_altitude * 360) + 40,
                            round(a_altitude * 640) + 10,
                            obs[i]['gps_botm_left'],
                            obs[i]['gps_top_right'])
                        
                        next_coord = self.gps_to_img_coords(
                            np.mean(next_coord, axis=0),
                            obs[i]['gps_botm_left'],
                            obs[i]['gps_top_right'],
                            obs[i]['lat_ratio'])
                        
                        if arg_score_idx is None:
                            cv2.arrowedLine(img, current_coord, next_coord, mid_color_arrow, thickness = 4) 
                        else:
                            cv2.arrowedLine(img, current_coord, next_coord, (192, 192, 192), thickness = 2) 
                


            if not_in_train == True:
                save_path = '{}/pred_images/{}_{}_{}.jpg'.format(self.args.pred_dir, self.env_name,obs[i]['map_name'],obs[i]['route_index'])
                cv2.imwrite(save_path,img)
                # save_path = '{}/gt_images/{}_{}_{}.jpg'.format(self.args.pred_dir, self.env_name,obs[i]['map_name'],obs[i]['route_index'])
                # cv2.imwrite(save_path,img)
    
    
 
    # ====================================================================== #
    # Prompt-VLM rollout
    # ====================================================================== #
    def prompt_rollout(self, not_in_train=True):
        """Run one episode with a remote prompt-VLM policy.

        At every step the policy receives the navigation instruction, the current
        heading, the last ``--vlm_history_len`` frames and the action history,
        and answers with one discrete ``Dx-Ly`` candidate (or ``STOP``).  The
        candidate is applied with ``move_view_corners``; the altitude / ground
        coverage is handled separately by ``--vlm_altitude_mode`` (auto, hold or
        vlm), so the horizontal planning task stays discrete.

        Batch size is fixed to 1: the history buffer and the per-step prompt are
        episode-local, and batching would mix frames from different maps.
        """
        if len(self.env.batch) != 1:
            raise ValueError('prompt_rollout requires batch_size=1, got {}'.format(len(self.env.batch)))
        if str(getattr(self.args, 'nav_model', 'deepseek')).lower() == 'none':
            raise RuntimeError('prompt_rollout needs --nav_model deepseek|glm|qwen')

        if self.vlm_policy is None:
            self.vlm_policy = PromptVLMPolicy(self.args)
        policy = self.vlm_policy
        policy.reset()

        max_steps = int(getattr(self.args, 'prompt_max_action_len',
                                3 * int(getattr(self.args, 'max_action_len', 10))))
        stop_on_success = bool(getattr(self.args, 'vlm_stop_on_success', False))
        iou_threshold = float(getattr(self.args, 'iou_thresheld', 0.6))

        obs = self.env._get_obs(t=0, not_in_train=not_in_train, img_aug=False, feedback='student')
        ob = obs[0]
        item = self.env.batch[0]

        corners = np.array(ob['gt_path_corners'][0], dtype=np.float64)
        heading = float(ob['starting_angle']) % 360.0
        initial_heading = heading

        # Altitude in this simulator is represented by the ground coverage of the
        # view (the edge length of the view quad).  The dataset annotates the
        # goal altitude and the last GT quad has exactly that edge length, so a
        # deterministic controller can zoom the view toward it while the VLM
        # only plans the horizontal direction/length.
        start_edge_m = float(np.linalg.norm(corners[1] - corners[0]) * 11.13 * 1e4)
        last_gt_corners = np.asarray(ob['gt_path_corners'][-1], dtype=np.float64)
        goal_edge_from_gt = float(np.linalg.norm(last_gt_corners[1] - last_gt_corners[0]) * 11.13 * 1e4)
        des_altitude = item.get('des_altitude')
        try:
            des_altitude = float(des_altitude)
        except (TypeError, ValueError):
            des_altitude = goal_edge_from_gt
        if des_altitude <= 0:
            des_altitude = goal_edge_from_gt
        des_altitude = float(np.clip(des_altitude, 10.0, 650.0))
        alt_mode = str(getattr(self.args, 'vlm_altitude_mode', 'auto')).lower()
        des_distance = item.get('des_distance')
        try:
            des_distance = float(des_distance)
        except (TypeError, ValueError):
            des_distance = 0.0

        # Non-privileged safety boundary: the target is guaranteed to lie inside
        # the map, whose larger side is a natural upper bound on the search
        # radius.  This is map metadata (not the GT goal coordinate), so it does
        # not leak the answer into the prompt.  0 disables the limit.
        map_limit_m = 0.0
        if int(getattr(self.args, 'vlm_map_limit', 1)):
            try:
                map_h, map_w = float(ob['map_size'][0]), float(ob['map_size'][1])
                map_ratio = float(ob['lat_ratio'])
                map_limit_m = (max(map_h, map_w) * map_ratio * 11.13e4
                               * float(getattr(self.args, 'vlm_map_limit_factor', 1.0)))
            except (TypeError, ValueError, IndexError):
                map_limit_m = 0.0
        # Prompt-level search-range hint.  ``map`` is a non-privileged upper
        # bound (the target is inside the map, so the map diagonal bounds its
        # distance from the start); ``annotation`` uses the dataset's
        # des_distance and is therefore privileged -- diagnostic use only.
        range_hint_mode = str(getattr(self.args, 'vlm_range_hint', 'map')).lower()
        range_hint_m = None
        range_hint_kind = range_hint_mode
        if range_hint_mode != 'off':
            try:
                map_h, map_w = float(ob['map_size'][0]), float(ob['map_size'][1])
                map_ratio = float(ob['lat_ratio'])
                if range_hint_mode == 'annotation':
                    if des_distance > 0:
                        range_hint_m = float(des_distance)
                else:
                    range_hint_m = float(np.hypot(map_w, map_h) * map_ratio * 11.13e4)
            except (TypeError, ValueError, IndexError):
                range_hint_m = None
        start_center = np.mean(corners, axis=0)

        traj = defaultdict(list)
        traj['instr_id'] = ob['map_name'] + '__' + ob['route_index']
        traj['num_dia'] = 1
        traj['instructions'] = ob['instructions']
        traj['des_object_name'] = ob['des_object_name']
        traj['gt_path_corners'] = ob['gt_path_corners']
        traj['start_altitude_m'] = start_edge_m
        traj['goal_altitude_m'] = des_altitude
        traj['path_corners'] = [(corners.copy(), heading)]
        traj['actions'] = []
        traj['vlm_choices'] = []
        traj['map_limit_m'] = float(map_limit_m)
        traj['range_hint_m'] = (float(range_hint_m) if range_hint_m is not None else None)
        traj['range_hint_kind'] = range_hint_kind
        traj['radial_m'] = [0.0]
        traj['gt_progress'] = [float(compute_inscribed_circle_iou(corners, ob['gt_path_corners'][-1]))]
        traj['progress'] = list(traj['gt_progress'])
        traveled_m = 0.0
        last_blocked = False
        ended_by = 'max_action_len'

        print('[prompt_rollout] {} | model={} | max_steps={} ({} x original {}, cap {}) | map_limit={:.0f} m'.format(
            traj['instr_id'], policy.model_name, max_steps,
            getattr(self.args, 'vlm_action_len_scale', 3), getattr(self.args, 'max_action_len', 10),
            getattr(self.args, 'vlm_max_steps', 30), map_limit_m))

        for t in range(max_steps):
            edge_m = float(np.linalg.norm(corners[1] - corners[0]) * 11.13 * 1e4)
            ob_for_prompt = dict(ob)
            ob_for_prompt.setdefault('obj_description', str(item.get('obj_description', '')))
            ob_for_prompt.setdefault('des_distance', item.get('des_distance'))

            record = policy.act(
                ob_for_prompt, step=t, heading_deg=heading, max_steps=max_steps,
                view_edge_m=edge_m, initial_heading_deg=initial_heading,
                traveled_m=traveled_m, des_altitude=des_altitude,
                altitude_mode=alt_mode, start_edge_m=start_edge_m,
                last_action_blocked=last_blocked,
                range_hint_m=range_hint_m, range_hint_kind=range_hint_kind,
            )

            # altitude target for this step
            if alt_mode == 'auto':
                # Keep the initial (wide) view for most of the route and only
                # zoom toward the goal altitude during the final approach: the
                # target-scale view is what matters at the stop, and a wide view
                # keeps landmarks/target visible while far away.
                if des_distance <= 0:
                    frac = min(1.0, max(0.0, traveled_m / max(1.0, float(max_steps))))
                else:
                    remaining = max(0.0, des_distance - traveled_m)
                    span = max(1.0, des_altitude)
                    frac = 1.0 - min(1.0, remaining / span)
                frac = max(0.0, min(1.0, frac))
                target_edge_m = start_edge_m + (des_altitude - start_edge_m) * frac
            elif alt_mode == 'vlm':
                target_edge_m = float(record.get('target_edge_m', edge_m))
            else:  # hold
                target_edge_m = edge_m
            target_edge_m = float(np.clip(target_edge_m, 10.0, 650.0))
            record['target_edge_m'] = target_edge_m
            record['range_hint_m'] = (float(range_hint_m) if range_hint_m is not None else None)
            record['range_hint_kind'] = range_hint_kind
            record['planned_altitude_m'] = target_edge_m
            record['start_altitude_m'] = start_edge_m
            record['des_altitude_m'] = des_altitude
            traj['actions'].append(record)
            traj['vlm_choices'].append(record['choice'])

            if record['stop']:
                # A stop still allows a pure altitude/view-scale adjustment:
                # "Stop 114 m above the target" means the final view should have
                # the goal coverage even if no horizontal move is made.
                if abs(target_edge_m - edge_m) > 1e-3:
                    new_corners, new_heading = self.move_view_corners(
                        corners, 0, 0.0, target_edge_m,
                        ob['gps_botm_left'], ob['gps_top_right'], heading,
                    )
                    corners = np.asarray(new_corners, dtype=np.float64)
                    heading = float(new_heading) % 360.0
                    traj['path_corners'].append((corners.copy(), heading))
                    traj['radial_m'].append(
                        float(self.haversine(start_center, np.mean(corners, axis=0))))
                    progress = float(compute_inscribed_circle_iou(corners, ob['gt_path_corners'][-1]))
                    traj['gt_progress'].append(progress)
                    traj['progress'].append(progress)
                    record['stop_zoom_edge_m'] = float(
                        np.linalg.norm(corners[1] - corners[0]) * 11.13 * 1e4)
                record['blocked'] = False
                if policy.history:
                    policy.history[-1]['blocked'] = False
                ended_by = 'stop'
                break

            # candidate distance is a fraction of half the current view edge,
            # i.e. the same unit the learned agent used for its normalized action
            half_edge = np.linalg.norm(corners[0] - corners[1]) / 2.0
            new_corners, new_heading = self.move_view_corners(
                corners,
                int(round(record['direction_deg'])),
                float(record['distance_ratio']) * half_edge,
                target_edge_m,                # desired ground coverage after the zoom
                ob['gps_botm_left'],
                ob['gps_top_right'],
                heading,
            )
            moved_m = self.haversine(np.mean(corners, axis=0), np.mean(new_corners, axis=0))
            traveled_m += moved_m
            # The simulator returns the same centre for a blocked translation
            # (it may still have rotated the view).  Treat a zero-metre move as
            # blocked so the next prompt can tell the model not to repeat it.
            blocked = bool(moved_m < 0.5 and float(record.get('distance_m', 0.0)) > 0.0)
            record['blocked'] = blocked
            if policy.history:
                policy.history[-1]['blocked'] = blocked
            last_blocked = blocked
            if blocked:
                print('[prompt_rollout] warning: step {} was blocked by the map edge'.format(t))

            corners = np.asarray(new_corners, dtype=np.float64)
            heading = float(new_heading) % 360.0
            traj['path_corners'].append((corners.copy(), heading))
            radial_m = float(self.haversine(start_center, np.mean(corners, axis=0)))
            traj['radial_m'].append(radial_m)
            record['radial_m'] = radial_m
            progress = float(compute_inscribed_circle_iou(corners, ob['gt_path_corners'][-1]))
            traj['gt_progress'].append(progress)
            traj['progress'].append(progress)

            if map_limit_m > 0 and radial_m > map_limit_m:
                ended_by = 'map_search_limit'
                print('[prompt_rollout] search limit reached: radial={:.0f} m > {:.0f} m'.format(
                    radial_m, map_limit_m))
                break
            if stop_on_success and progress >= iou_threshold:
                ended_by = 'success_stop'
                break
            if t == max_steps - 1:
                break

            obs = self.env._get_obs(corners=[corners], directions=[heading], t=t + 1,
                                    not_in_train=not_in_train, img_aug=False, feedback='student')
            ob = obs[0]

        traj['gt_progress'] = list(traj['gt_progress'])
        traj['progress'] = list(traj['gt_progress'])
        traj['traveled_m'] = float(traveled_m)
        traj['max_radial_m'] = float(max(traj['radial_m']) if traj['radial_m'] else 0.0)
        traj['ended_by'] = ended_by
        traj['max_steps'] = max_steps
        traj['final_progress'] = float(traj['gt_progress'][-1])
        traj['vlm_summary'] = policy.summary()
        self.vlm_call_log = list(policy.call_log)
        print('[prompt_rollout] done: steps={} ended_by={} final_progress={:.3f} '
              'traveled={:.0f} m'.format(len(traj['actions']), ended_by,
                                        traj['final_progress'], traveled_m))
        return [traj]

    # ====================================================================== #


def put_multiline_text(img, text, pos, font, font_scale, color, thickness, line_spacing=30):
    x, y = pos
    words = text.split(' ')
    lines = []
    current_line = ""

    for word in words:
        # 检查当前行宽度是否超出图像宽度
        (w, _), _ = cv2.getTextSize(current_line + " " + word, font, font_scale, thickness)
        if w < img.shape[1] - x:  # 如果未超出边界，继续添加单词
            current_line += (" " + word) if current_line else word
        else:  # 否则换行
            lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)

    # 逐行绘制文字
    for line in lines:
        (w, h), _ = cv2.getTextSize(line, font, font_scale, thickness)
        cv2.putText(img, line, (x, y), font, font_scale, color, thickness)
        y += h + line_spacing  # 更新y坐标，换行
