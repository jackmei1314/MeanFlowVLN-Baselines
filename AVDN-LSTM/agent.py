import os
import sys
import math
from collections import defaultdict
from thop import profile
import cv2
import scipy
import numpy as np
import shapely
import shapely.geometry
from shapely.geometry import Polygon, MultiPoint
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from models.vln_models import BERTModel,VISIONModel, ActionModel
from transformers import  BertTokenizerFast, AutoTokenizer, DebertaV2Tokenizer
from env_mapdataset import SimulatorAVDN
import numpy as np
from utils.matcher import HungarianMatcher
from shapely.geometry import Polygon, MultiPoint
from shapely.ops import unary_union
import shapely.geos
from shapely.ops import nearest_points
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon as MplPolygon
from loss import RotatedDetectionLoss

def compute_inscribed_circle_iou(a, b, plot = False):
    """
    计算两个四边形的最大内接圆的交并比(IoU)
    
    参数:
        a, b: 四边形坐标列表，格式为[[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
    
    返回:
        最大内接圆的IoU值(0-1之间)
    """
    # 转换为numpy数组
    a = np.array(a)
    b = np.array(b)
    
    # 创建多边形对象
    poly1 = Polygon(a).convex_hull
    poly2 = Polygon(b).convex_hull
    
    # 检查多边形有效性
    if not poly1.is_valid or not poly2.is_valid:
        return 0.0
    
    try:
        # 计算最大内接圆
        def largest_inscribed_circle(poly):
            """计算多边形的最大内接圆"""
            centroid = poly.centroid
            boundary = poly.boundary
            nearest_pt = nearest_points(centroid, boundary)[1]
            radius = centroid.distance(nearest_pt)
            if plot:
                return centroid.buffer(radius), {"center": centroid, "radius": radius}
            else:
                return centroid.buffer(radius),None
        
        circle1,plot_c1 = largest_inscribed_circle(poly1)
        circle2,plot_c2 = largest_inscribed_circle(poly2)
        
        # 计算交集和并集面积
        intersection = circle1.intersection(circle2).area
        union = circle1.union(circle2).area
        
        # 计算IoU
        iou = intersection / union if union > 0 else 0.0
        
    except (shapely.geos.TopologicalError, ValueError) as e:
        print(f'Error computing inscribed circle IoU: {e}, setting to 0')
        iou = 0.0

    if plot:
        # the original methods to calculate iou by quadrilateral.
        union_poly = np.concatenate((a, b))  # Merge two box coordinates to become 8*2
        if not poly1.intersects(poly2):  # If the two quadrilaterals do not intersect
            iou_2 = 0
        else:
            try:
                inter_area = poly1.intersection(poly2).area  # intersection area
                # union_area = poly1.area + poly2.area - inter_area
                union_area = MultiPoint(union_poly).convex_hull.area
                if union_area == 0:
                    iou_2 = 0
                # iou = float(inter_area)/(union_area-inter_area)  #wrong
                iou_2 = float(inter_area) / union_area
                # iou=float(inter_area) /(poly1.area+poly2.area-inter_area)
                # The source code gives two ways to calculate IOU, the first one is: intersection part / area of the smallest polygon containing two quadrilaterals
                # The second one: intersection/merge (common way to calculate IOU of rectangular box)
            except shapely.geos.TopologicalError:
                print('shapely.geos.TopologicalError occured, iou set to 0')
                iou_2 = 0
        
        # if iou_2 < iou and iou > 0.4 and iou_2 < 0.4:
        #     plot_result(a, b, plot_c1, plot_c2, iou, iou_2)
        if iou > 0.9 and iou_2 < 0.9:
            plot_result(a, b, plot_c1, plot_c2, iou, iou_2)
    return iou


def plot_result(a, b, circle1, circle2, iou, iou_2):
    """绘制四边形和它们的最大内接圆"""
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 绘制原始四边形
    patch1 = MplPolygon(a, closed=True, fill=False, 
                       edgecolor='blue', linewidth=2, label='Polygon 1')
    patch2 = MplPolygon(b, closed=True, fill=False, 
                       edgecolor='green', linewidth=2, label='Polygon 2')
    ax.add_patch(patch1)
    ax.add_patch(patch2)
    
    # 绘制最大内接圆
    if circle1 and circle1["radius"] > 0:
        circ1 = Circle((circle1["center"].x, circle1["center"].y), circle1["radius"],
                      fill=False, edgecolor='red', linewidth=2, 
                      linestyle='--', label='Inscribed Circle 1')
        ax.add_patch(circ1)
    
    if circle2 and circle2["radius"] > 0:
        circ2 = Circle((circle2["center"].x, circle2["center"].y), circle2["radius"],
                      fill=False, edgecolor='purple', linewidth=2, 
                      linestyle='--', label='Inscribed Circle 2')
        ax.add_patch(circ2)
    
    # 设置图形属性
    ax.set_aspect('equal')
    ax.autoscale_view()
    plt.title(f"Inscribed Circle IoU: {iou:.4f}. origainal IOU:{iou_2:.4f}")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(True)
    plt.show()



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
        self.default_gpu = is_default_gpu(self.args)

        self.env = None
        self.ds = None
        self.env_name = ''

        self.losses = []  # For learning agents
        self.results = {}

        # -------------------------------------------------------------------------------------- #
        # # RGB normalization values
        # -------------------------------------------------------------------------------------- #
        self.rgb_mean = np.array([60.134, 49.697, 40.746], dtype=np.float32).reshape((3, 1, 1))
        self.rgb_std = np.array([29.99, 24.498, 22.046], dtype=np.float32).reshape((3, 1, 1))

        # -------------------------------------------------------------------------------------- #
        # # Models
        # -------------------------------------------------------------------------------------- #
        # tokenizer
        self.tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
        # language model
        self.lang_model = BERTModel(self.args).to(self.args.device_id)
        # vision model
        self.vision_model = VISIONModel(self.args).to(args.device_id)
        self.action_model = ActionModel(self.args).to(args.device_id)
        # -------------------------------------------------------------------------------------- #
        # loading pretrained parameters
        # -------------------------------------------------------------------------------------- #
        model = torch.load(self.args.backbone_weight_file)

        # # for yolov11-L
        temp_state_dict = self.vision_model.state_dict()
        # for yolov3
        new_state = model['model']
        # new_state = model
        filter_state_dict = {}
        for k, v in new_state.items():
            name = k.replace('encoder.', 'model.')
            # for yolov5 and yolov3 weights
            name =  'model.' + name
            if name in temp_state_dict.keys():
                # print('name:',name)
                filter_state_dict[name] = v
        new_state = filter_state_dict

        msg = self.vision_model.load_state_dict(new_state, strict=False)
        print('loading vision model weights, msg:',msg, len(new_state),len(temp_state_dict))


        # -------------------------------------------------------------------------------------- #
        # loss functions
        # -------------------------------------------------------------------------------------- #
        self.losses = []
        self.progress_regression = nn.MSELoss(reduction='sum').to(args.device_id) #
        # self.matcher = HungarianMatcher(cost_class = 1, cost_bbox = 5, cost_giou = 2, cost_angle = 2).to(args.device_id)
        # self.detect_loss = RotatedDetectionLoss(num_classes=60, matcher=self.matcher).to(args.device_id)
        # Logs
        sys.stdout.flush()
        self.logs = defaultdict(list)

        # -------------------------------------------------------------------------------------- #
        # max grad in model
        # -------------------------------------------------------------------------------------- #
        weights = [param.data for param in self.lang_model.parameters()]
        max_weight = max([torch.max(weight).item() for weight in weights])
        print("max weight in lang_model:", max_weight)

        weights = [param.data for param in self.vision_model.parameters()]
        max_weight = max([torch.max(weight).item() for weight in weights])
        print("max weight in vision_model:", max_weight)

        weights = [param.data for param in self.action_model.parameters()]
        max_weight = max([torch.max(weight).item() for weight in weights])
        print("max weight in action_model:", max_weight)

        if is_distributed:
            self.lang_model = DDP(self.lang_model, broadcast_buffers=False, find_unused_parameters=True, device_ids=[self.args.local_rank], output_device=self.args.local_rank)
            self.vision_model = DDP(self.vision_model, broadcast_buffers=False, find_unused_parameters=True, device_ids=[self.args.local_rank], output_device=self.args.local_rank)
            self.action_model = DDP(self.action_model, broadcast_buffers=False, find_unused_parameters=True, device_ids=[self.args.local_rank], output_device=self.args.local_rank)


        # -------------------------------------------------------------------------------------- #
        # calculate mdoel params
        # -------------------------------------------------------------------------------------- #
        lang_inputs = ['hello word!']
        encoding = self.tokenizer(lang_inputs,  padding=True, return_tensors="pt")
        input_ids = encoding['input_ids'].to(args.device_id)
        attention_mask = encoding['attention_mask'].to(args.device_id)
        self.calculate_params(self.lang_model,(input_ids,attention_mask),'lang model')

        inputs = (torch.randn((1, 3,224,224)).to(args.device_id),)
        self.calculate_params(self.vision_model,inputs,'vision model')
        # -------------------------------------------------------------------------------------- #

    
    def calculate_params(self,model,inputs,model_name=None):
        # from torchstat import stat
        # print(stat(model, input))
        flops, params = profile(model, inputs)
        print(model_name,', params:{}, flops:{}'.format(params,flops))

    def get_results(self):
        return self.results

    def forward(self, batch_data, nss_w_weighting, feedback = 'teacher', **kwargs):
        self.loss = 0
        self.feedback = feedback
        
        self.env = SimulatorAVDN(batch_data, self.args.batch_size, dataset_dir=self.args.train_dataset_dir)
        if feedback == 'teacher':
            self.feedback = 'teacher'
            self.rollout(train_ml=self.args.teacher_weight, not_in_train=False, train_rl=False, nss_w = self.args.nss_w*nss_w_weighting, **kwargs)
        elif feedback == 'student':  # agents in teacher and student separately
            self.feedback = 'teacher'
            self.rollout(train_ml=self.args.ml_weight, not_in_train=False, train_rl=False, nss_w = 0, **kwargs)#self.args.nss_w*nss_w_weighting, **kwargs)
            self.feedback = 'student'
            self.rollout(train_ml=self.args.ml_weight, not_in_train=False, train_rl=False, nss_w = self.args.nss_w*nss_w_weighting, **kwargs)
        else:
            assert False

        return self.loss
            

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
            progress[i] = np.float32(iou)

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

            if ended[i] or progress[i] >= self.args.iou_thresheld:
                teacher_a[i][0] = np.array([0, 0], dtype=np.float32)
                continue

            if np.linalg.norm(current_pos - np.mean(obs[i]['gt_path_corners'][-1], axis=0)) < 1e-8:
                progress[i] = 1
                teacher_a[i][0] = np.array([0, 0], dtype=np.float32)
                continue
    
            # -------- find teacher next_pos --------
            # if self.haversine(current_pos, np.mean(obs[i]['gt_path_corners'][closest_step_index], axis=0)) > 0.01:
            #     teacher_point = np.mean(obs[i]['gt_path_corners'][closest_step_index], axis=0)
            #     line = [current_pos,teacher_point]
            # else:
            #     line = [np.mean(obs[i]['gt_path_corners'][j], axis=0) for j in range(len(obs[i]['gt_path_corners']))]

            # shortest path
            line = [current_pos,np.mean(obs[i]['gt_path_corners'][-1], axis=0)]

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

    def rollout(self, train_ml=None, not_in_train=False, nss_w=0, **kwargs):
        obs = self.env._get_obs(t=0, not_in_train=not_in_train)
        batch_size = len(obs)
        view_point = []
        for i in range(len(obs)):
            each_view = [True if j == 0  else False for j in range(len(obs[i]['gt_path_corners'])) ]
            view_point.append(each_view)

        # -------------------------------------------------------------------------------------- #
        # # Language input
        # -------------------------------------------------------------------------------------- #
        if not_in_train:
            lang_inputs = []
            for i, ob in enumerate(obs):
                lang_inputs.append(ob['instructions'].lower() )

            encoding = self.tokenizer(lang_inputs, padding=True, return_tensors="pt")
            input_ids = encoding['input_ids'].to(self.args.device_id)
            attention_mask = encoding['attention_mask'].to(self.args.device_id)
            # with torch.autocast(enabled=is_enabled,device_type='cuda'):
            lang_features, _, cls_hidden = self.lang_model(input_ids, attention_mask)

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
        else:
            lang_inputs = []
            for i, ob in enumerate(obs):
                lang_inputs.append(ob['instructions'].lower())

            encoding = self.tokenizer(lang_inputs, padding=True, return_tensors="pt")
            input_ids = encoding['input_ids'].to(self.args.device_id)
            attention_mask = encoding['attention_mask'].to(self.args.device_id)
            # with torch.autocast(enabled=is_enabled,device_type='cuda'):
            lang_features, _, cls_hidden = self.lang_model(input_ids, attention_mask)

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

            
        # Initialization the finishing status
        ended = np.array([False] * batch_size)

        # Init the logs
        ml_loss = 0.
        input = {
            'directions': [],
            'frames': [],
            'lenths': [0 for _ in range(batch_size)],
            'lang': lang_features,
            'lang_cls': cls_hidden, 
            }

        # -------------------------------------------------------------------------------------- #
        # begin iteration;
        # -------------------------------------------------------------------------------------- #
        # Zero init lstm
        h_0 = None
        c_0 = None
        hh_0 = None
        cc_0 = None

        for t in range(self.args.max_action_len):
            ################################################
            # 直接从 obs 提取 'current_view' 并进行处理
            images = np.array([ob['current_view'] for ob in obs], dtype=np.float32)
            # 反转颜色通道 (从 BGR 到 RGB)
            images = images[:, :, :, ::-1]
            # 转换形状，从 (N, W, H, C) 到 (N, C, W, H)
            images = images.transpose(0, 3, 1, 2)
            # 确保数据是内存连续的
            images = np.ascontiguousarray(images)
            # 减去均值和除以标准差
            images -= self.rgb_mean
            images /= self.rgb_std

            # [4, 49, 768]
            # with torch.autocast(enabled=is_enabled,device_type='cuda'):
            im_feature = self.vision_model(torch.from_numpy(images).to(self.args.device_id))#.flatten(-2, -1)
            # print('im_feature:',im_feature.shape)

            # direction embeddings;
            current_direct = direction_t.view(-1, 1).to(self.args.device_id)
            direction = torch.concat([torch.sin(current_direct / 180 * np.pi), torch.cos(current_direct / 180 * np.pi)], dim=1)
            #################################################################
            input['lenths'] = [input['lenths'][i] + 1 if not ended[i] else input['lenths'][i] for i in range(len(obs))]
            
            ###
            h_0, c_0, hh_0, cc_0, position_output = self.action_model(
                direction = direction, 
                im_feature = im_feature,
                cls_hidden = cls_hidden,
                lang_feature = lang_features,
                h_0=h_0, 
                c_0=c_0,
                hh_0 = hh_0,
                cc_0 = cc_0)
          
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
            pred_progress_t = pred_progress.cpu().detach().numpy()
            
            if not 'test' in self.env_name:
                # Get ground truth
                target, gt_progress,view_point = self.teacher_action(obs, ended, current_view_corners,  current_directions,view_point=view_point)  # Retrun gt action for every batch that have not reached the end
                # print(t, target, gt_progress)
                # print('target:',np.array(target).shape)

            if not not_in_train:
                target_pos = [torch.from_numpy(t[0]).to(self.args.device_id) for t in target]
                target_altitude  = [torch.tensor(t[1]).to(self.args.device_id) for t in target]
                gt_progress_gpu = torch.tensor(gt_progress[:, 0]).to(self.args.device_id)

                for i in range(len(obs)):
                    # 获取 ground truth 的下一个位置比例
                    cuda_gt_next_pos_ratio = target_pos[i]
                    cuda_gt_next_altitude = target_altitude[i]
                    
                    # 计算位置损失
                    loss_pos = self.progress_regression(pred_next_pos_ratio[i, :], cuda_gt_next_pos_ratio)
                    # 计算 atan2 的损失
                    pred_angle = (math.atan2(pred_next_pos_ratio[i, 0], pred_next_pos_ratio[i, 1]) / np.pi + 2) / 2 % 1
                    target_angle = (math.atan2(cuda_gt_next_pos_ratio[0], cuda_gt_next_pos_ratio[1]) / np.pi + 2) / 2 % 1
                    loss_pos_atan = self.progress_regression(torch.tensor(pred_angle), torch.tensor(target_angle))
                    # 计算高度损失
                    loss_altitude = self.progress_regression(pred_altitude[i].view(-1), cuda_gt_next_altitude.view(-1))
                    # 计算进度损失
                    loss_progress = self.progress_regression(pred_progress[i].view(-1), gt_progress_gpu[i].view(-1))
                    # 累加各项损失
                    ml_loss += (loss_pos + loss_pos_atan + loss_altitude + loss_progress)
                    
                    # 检查是否存在 NaN 损失
                    if torch.isnan(ml_loss):
                        print('progress loss is NaN! ', ml_loss)

                # ## bbox loss
                # targets = [{
                #     'boxes':torch.from_numpy(ob['view_obj_bbox']).to(position_output.device),
                #     'labels':torch.from_numpy(ob['view_obj_cls']).to(position_output.device),
                #     'rotate_angle':torch.from_numpy(ob['im_angle']).to(position_output.device),
                # } for ob in obs]
                # loss_dict = self.detect_loss(bbox_ouput, targets)
                # detect_loss = loss_dict['total_loss']
                # # print('detect_loss:',loss_dict)
                # # print('ml_loss:',ml_loss)
                # ml_loss += 0.1 * detect_loss

                # print('bbox_ouput:',bbox_ouput)
                # print('targets:',targets)
                # print('detect_loss:',detect_loss,ml_loss)
                # print('loss_dict:',loss_dict)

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
                
                # for debug or get gt path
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
            # # Update the status
            # -------------------------------------------------------------------------------------- #
            direction_t = torch.from_numpy(np.array(current_directions))
            obs = self.env._get_obs(corners=current_view_corners, directions=current_directions, not_in_train=not_in_train)  # get gt_obs

            # Early exit if all ended   
            if ended.all():
                # print('current step:',t)
                break

        # For inference. Visualization is saved.
        if self.args.inference == True and getattr(self.args, 'is_show', False) and not 'test' in self.env_name:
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
                color = (255, 165, 0)
                j = -1
                # for j in range(1,len(traj[i]['gt_path_corners'])):
                if True:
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
                                                    obs[i]['lat_ratio'])]])], 0, color, 2)
                    destination_coord = self.gps_to_img_coords(
                            np.mean(traj[i]['gt_path_corners'][j], axis=0),
                            obs[i]['gps_botm_left'],
                            obs[i]['gps_top_right'],
                            obs[i]['lat_ratio'])
                    destination_coord = np.array(destination_coord, dtype=np.int32)
                    cv2.circle(img, destination_coord, color=color, thickness=2, radius=5)

                    cv2.putText(img, 'Destination: '+str(j),
                                    self.gps_to_img_coords([traj[i]['gt_path_corners'][j][0][0], traj[i]['gt_path_corners'][j][0][1]], obs[i]['gps_botm_left'],
                                                            obs[i]['gps_top_right'],
                                                            obs[i]['lat_ratio']),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 1, cv2.LINE_AA)
                
                ################################################
                for j in range(len(traj[i]['actions'])):
                    # Draw the bounding box for view area.
                    if j == 0:
                        color = (0, 0, 255)
                        line_w = 2
                    elif j == len(traj[i]['actions']) - 1:
                        color = (255, 0, 0)
                        line_w = 2
                    else:
                        color = (255, 255, 255)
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
                                                    obs[i]['lat_ratio'])]])], 0, color, line_w)
                    cv2.putText(img, 'step: '+str(j),
                                    self.gps_to_img_coords([traj[i]['path_corners'][j][0][0][0], traj[i]['path_corners'][j][0][0][1]], obs[i]['gps_botm_left'],
                                                            obs[i]['gps_top_right'],
                                                            obs[i]['lat_ratio']),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 1, cv2.LINE_AA)

                    # Draw a line connecting the current aera center and the next aera center
                    current_coord = self.gps_to_img_coords(
                        np.mean(traj[i]['path_corners'][j][0], axis=0),
                        obs[i]['gps_botm_left'],
                        obs[i]['gps_top_right'],
                        obs[i]['lat_ratio'])
                    current_coord = np.array(current_coord, dtype=np.int32)
                    cv2.circle(img, current_coord, color=(0, 0, 255), thickness=2, radius=5)

                    if j == 0 or j == (len(traj[i]['actions']) - 1):
                        head_coord = self.gps_to_img_coords(
                            (traj[i]['path_corners'][j][0][0] + traj[i]['path_corners'][j][0][1])/2,
                            obs[i]['gps_botm_left'],
                            obs[i]['gps_top_right'],
                            obs[i]['lat_ratio'])
                        head_coord = np.array(head_coord, dtype=np.int32)
                        cv2.line(img, current_coord, np.array((current_coord * 2 / 3 + np.array(head_coord) / 3), dtype=np.int32) , (0, 255, 0), 4)

                    if j <= len(traj[i]['actions']) - 1:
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
                        cv2.line(img, current_coord, next_coord, (255, 0, 255), 4)                        
                    


                if not_in_train == True:
                    cv2.imwrite(self.args.pred_dir + '/pred_images/' + self.env_name + 'val' + obs[i]['map_name'] + '_' + obs[i]['route_index'] + '.jpg',
                                img)
                    # cv2.imwrite(self.args.pred_dir + '/gt_images/' + self.env_name + 'val' + obs[i]['map_name'] + '_' + obs[i]['route_index'] + '.jpg',
                    #             img)
                


        if train_ml is not None:
            # print(block1_loss , block2_loss , block3_loss)
            # ml_loss += block1_loss + block2_loss + block3_loss
            self.loss += ml_loss * train_ml / batch_size
            self.logs['IL_loss'].append((ml_loss * train_ml / batch_size).item())

        if type(self.loss) is int:  # For safety, it will be activated if no losses are added
            self.losses.append(0.)
        else:
            self.losses.append(self.loss.item() / self.args.max_action_len)  # This argument is useless.
  
        return traj

    
 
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


# -------------------------------------------------------------------------------------- #
# bbox utils
# -------------------------------------------------------------------------------------- #
def bbox_xyxy_to_cxcywh(bbox):
    """Convert bbox coordinates from (x1, y1, x2, y2) to (cx, cy, w, h).

    Args:
        bbox (Tensor): Shape (n, 4) for bboxes.

    Returns:
        Tensor: Converted bboxes.
    """
    x1, y1, x2, y2 = bbox.split((1, 1, 1, 1), dim=-1)
    bbox_new = [(x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1), (y2 - y1)]
    return torch.cat(bbox_new, dim=-1)


def bbox_cxcywh_to_xyxy(bbox):
    """Convert bbox coordinates from (cx, cy, w, h) to (x1, y1, x2, y2).

    Args:
        bbox (Tensor): Shape (n, 4) for bboxes.

    Returns:
        Tensor: Converted bboxes.
    """
    cx, cy, w, h = bbox.split((1, 1, 1, 1), dim=-1)
    bbox_new = [(cx - 0.5 * w), (cy - 0.5 * h), (cx + 0.5 * w), (cy + 0.5 * h)]
    return torch.cat(bbox_new, dim=-1)