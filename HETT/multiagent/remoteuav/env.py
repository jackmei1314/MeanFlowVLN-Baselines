"""RemoteUAV environment for HETT, API-compatible with multiagent/env.py CityNavBatch."""
from __future__ import annotations

import random
from collections import defaultdict
from typing import List

import numpy as np
import torch
from shapely.geometry import Point, Polygon

from multiagent.remoteuav import data as rdata
from multiagent.remoteuav.crop import crop_view
from multiagent.remoteuav.maps import RemoteUAVNavMap
from multiagent.remoteuav.metric import compute_inscribed_circle_iou
from multiagent.space import Point2D, Point3D, Pose4D, modulo_radians, view_area_corners


def _pose_with_schedule(episode, pose: Pose4D) -> Pose4D:
    """Recompute z (half view side) from the episode's altitude schedule.

    alpha = arc length of the projection of pose.xy on the GT polyline / route length;
    z = z_start + alpha * (z_end - z_start), matching MeanflowVLN's linear altitude rule.
    """
    pts = np.array([(p.x, p.y) for p in episode.trajectory], dtype=np.float64)
    z = pose.z
    if len(pts) >= 2:
        z0, z1 = float(episode.trajectory[0].z), float(episode.trajectory[-1].z)
        seg = pts[1:] - pts[:-1]
        seg_len = np.linalg.norm(seg, axis=1)
        valid = seg_len > 1e-6
        if valid.any():
            t = np.zeros(len(seg))
            t[valid] = np.clip(
                np.sum((np.array([pose.x, pose.y]) - pts[:-1])[valid] * seg[valid], axis=1)
                / (seg_len[valid] ** 2), 0.0, 1.0)
            proj = pts[:-1] + t[:, None] * seg
            dist = np.linalg.norm(proj - np.array([pose.x, pose.y]), axis=1)
            j = int(np.argmin(dist))
            cum = np.concatenate([[0.0], np.cumsum(seg_len)])
            s = cum[j] + t[j] * seg_len[j]
            total = max(float(cum[-1]), 1e-6)
            alpha = float(np.clip(s / total, 0.0, 1.0))
            z = z0 + alpha * (z1 - z0)
    return Pose4D(float(pose.x), float(pose.y), float(z), float(pose.yaw))


class RemoteUAVBatch(torch.utils.data.IterableDataset):
    def __init__(self, split, args, batch_size=64, seed=0, rank=0, world_size=1):
        super().__init__()
        self.split = split
        self.args = args
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size

        limit = getattr(args, "train_episode_sample_size", -1)
        if split not in ("train", "train_seen"):
            limit = getattr(args, "eval_episode_sample_size", -1)
        limit = limit if (limit and limit > 0) else None
        landmark_mode = getattr(args, "landmark_mode", "none")
        full_data = rdata.build_episodes(split, limit=limit, landmark_mode=landmark_mode)
        if split in ("train", "train_seen"):
            random.seed(seed)
            random.shuffle(full_data)
        self.data = full_data[rank::world_size]
        self.episodes_by_id = {ep.id: ep for ep in full_data}
        self.batch = []
        self.nav_maps = []
        self.ix = 0
        self.max_instruction_length = 0

    def size(self):
        return len(self.data)

    def next_batch(self):
        if len(self.data) == 0:
            return
        for ix in range(0, len(self.data), self.batch_size):
            batch = self.data[ix: ix + self.batch_size]
            if len(batch) < self.batch_size:
                pad = self.batch_size - len(batch)
                batch = batch + self.data[:pad]
            self.batch = batch
            self.ix = ix
            used_map_names = [ep.map_name for ep in self.batch]
            self.max_instruction_length = max(len(ep.target_description) for ep in self.batch)
            yield used_map_names

    def __iter__(self):
        return self.next_batch()

    # --- coordinate helpers (per-map extent; map_meters arg kept for API parity) ---
    def _extent(self, map_name):
        info = rdata.get_map_info(map_name)
        return info.width_m, info.height_m

    def normalize_position(self, pos: Point2D, map_name: str, map_meters: float = None):
        width, height = self._extent(map_name)
        return pos.x / width, (height - pos.y) / height

    def unnormalize_position(self, normalized_xy, map_name: str, map_meters: float = None):
        width, height = self._extent(map_name)
        nx, ny = float(normalized_xy[0]), float(normalized_xy[1])
        return Point2D(nx * width, height - ny * height)

    def normalize_to_real(self, grid_id: int, map_name: str, map_meters: float = None):
        width, height = self._extent(map_name)
        g = self.args.grid_size
        return Point2D((float(grid_id) // g + 0.5) / g * width,
                       height - ((float(grid_id) % g + 0.5) / g) * height)

    def altitude_target(self, pose: Pose4D, idx: int) -> float:
        """GT altitude (z, half view side) for a pose via the GT arc-length schedule."""
        return float(_pose_with_schedule(self.batch[idx], pose).z)

    def local_crop(self, map_name: str, center, side_m: float, shape=(224, 224)):
        """High-resolution orthophoto crop of a square `side_m` around `center`.

        This is used by the coarse-to-fine goal refiner: the 240x240 global map is
        too coarse, so the refiner sees the original GeoTIFF around a candidate
        goal.  The crop is axis-aligned (yaw=0) and centred at `center`; pixels
        outside the GeoTIFF are zero-padded by the perspective warp.
        """
        pose = Pose4D(float(center.x), float(center.y), float(side_m) / 2.0, 0.0)
        return crop_view(str(map_name), pose, shape)

    def _get_obs(self, poses: List[Pose4D] = None, random_direction=False):
        obs = []
        if poses is None:
            poses = [ep.start_pose for ep in self.batch]
            self.nav_maps = [
                RemoteUAVNavMap(ep.map_name, self.args.map_shape, ep.landmark_contours, ep.landmark_names)
                for ep in self.batch]

        for i in range(len(self.batch)):
            episode = self.batch[i]
            if random_direction and random.random() < 0.5:
                poses[i] = Pose4D(poses[i].x, poses[i].y, poses[i].z,
                                  random.random() * (2 * np.pi) - np.pi)
            if getattr(self.args, "predict_altitude", False):
                # The altitude head controls z; keep the agent-provided altitude.
                pose = Pose4D(float(poses[i].x), float(poses[i].y),
                              float(poses[i].z), float(poses[i].yaw))
            else:
                pose = _pose_with_schedule(episode, poses[i])
            poses[i] = pose

            normalized_goal_xys = np.array(self.normalize_position(episode.target_position, episode.map_name))
            g = self.args.grid_size
            normalized_goal_grid = np.clip(np.floor(normalized_goal_xys * g), 0, g - 1)
            normalized_goal_id = int(normalized_goal_grid[0] * g + normalized_goal_grid[1])

            normalized_cur_pos = self.normalize_position(pose.xy, episode.map_name)
            normalized_cur_grid = np.clip(np.floor(np.array(normalized_cur_pos) * g), 0, g - 1)
            normalized_pos_id = int(normalized_cur_grid[0] * g + normalized_cur_grid[1])

            dx = episode.target_position.x - pose.x
            dy = episode.target_position.y - pose.y
            forward_stride = float(np.hypot(dx, dy))
            next_yaw = np.arctan2(dy, dx)
            direction = 0.0 if forward_stride < 0.01 else modulo_radians(next_yaw - pose.yaw)

            self.nav_maps[i].update_observations(pose)
            landmarks = self.nav_maps[i].landmark_map.get_contours()
            centroids = np.mean([np.mean(c, axis=0) for c in landmarks], axis=0) if landmarks else np.zeros(2)

            rgb = crop_view(episode.map_name, pose, (224, 224))
            progress = float(np.clip(1 - forward_stride / max(episode.des_distance, 1e-3), 0, 1))

            obs.append({
                'instruction': episode.target_description,
                'map_name': episode.map_name,
                'id': episode.id,
                'maps': self.nav_maps[i].to_array(),
                'rgb': rgb,
                'pose': pose,
                'goal': episode.target_position,
                'direction': direction,
                'position': normalized_cur_pos,
                'cur_grid': normalized_pos_id,
                'trajectory': episode.trajectory,
                'progress': progress,
                'centroids': np.zeros(2, dtype=np.float32),
                'centroid_goal': centroids,
                'normalized_goal': normalized_goal_xys,
                'grid_goal': normalized_goal_id,
                'altitude_scale': float(rdata.get_map_info(episode.map_name).max_dim),
            })

        return obs

    # --- evaluation (MeanflowVLN success rule) ---
    @staticmethod
    def _success_scores(episode, gt_path_xy, path_xy):
        traj_len = float(np.sum(np.linalg.norm(path_xy[1:] - path_xy[:-1], axis=1))) if len(path_xy) > 1 else 0.0
        gt_whole_len = float(np.sum(np.linalg.norm(gt_path_xy[1:] - gt_path_xy[:-1], axis=1))) if len(gt_path_xy) > 1 else 0.0
        gt_net_len = float(np.linalg.norm(gt_path_xy[0] - gt_path_xy[-1])) if len(gt_path_xy) > 1 else 0.0
        return traj_len, gt_whole_len, gt_net_len

    def _eval_item(self, episode, path: List[Pose4D], gt_path: List[Pose4D]):
        scores = {}
        gt_path_xy = np.array([(p.x, p.y) for p in gt_path], dtype=np.float64)
        if getattr(self.args, "predict_altitude", False):
            # Evaluate with the altitude produced by the rollout (predicted z).
            path_poses = [Pose4D(float(p.x), float(p.y), float(p.z), float(p.yaw)) for p in path]
        else:
            path_poses = [_pose_with_schedule(episode, p) for p in path]
        path_xy = np.array([(p.x, p.y) for p in path_poses], dtype=np.float64)
        traj_len, gt_whole_len, gt_net_len = self._success_scores(episode, gt_path_xy, path_xy)

        gt_poly = np.asarray(episode.target_polygon, dtype=np.float64)
        progress = [compute_inscribed_circle_iou(view_area_corners(p, 0.0), gt_poly) for p in path_poses]
        last_poly = view_area_corners(path_poses[-1], 0.0)

        success = float(progress[-1] >= self.args.iou_threshold)
        if not Polygon(last_poly).contains(Point(tuple(np.mean(gt_poly, axis=0)))):
            success = 0.0
        if not Polygon(gt_poly).contains(Point(tuple(np.mean(last_poly, axis=0)))):
            success = 0.0

        scores['trajectory_lengths'] = traj_len
        scores['iou'] = float(progress[-1])
        scores['success'] = success
        scores['oracle_success'] = float(any(p >= self.args.iou_threshold for p in progress))
        scores['gt_length'] = gt_whole_len
        scores['spl'] = success * gt_net_len / max(traj_len, gt_net_len, 0.01)
        scores['ne'] = float(np.linalg.norm(path_xy[-1] - gt_path_xy[-1]))
        scores['oracle_ne'] = float(np.min(np.linalg.norm(path_xy - gt_path_xy[-1][None, :], axis=1)))
        scores['gp'] = gt_net_len - scores['ne']
        scores['oracle_gp'] = gt_net_len - scores['oracle_ne']
        return scores

    def eval_metrics(self, preds):
        buckets = defaultdict(list)
        for instr_id, item in preds.items():
            episode = self.episodes_by_id[instr_id]
            gt_path = item['gt_trajectory']
            stages = (
                ('trajectory', '', 'lengths', 'sr', 'oracle_sr', 'spl', 'ne', 'oracle_ne'),
                ('stage1_trajectory', 'stage1_', 'stage1_length', 'sr1', 'oracle_sr1', 'spl1',
                 'stage1_ne', 'stage1_oracle_ne'),
                ('stage2_trajectory', 'stage2_', 'stage2_length', 'sr2', 'oracle_sr2', 'spl2',
                 'stage2_ne', 'stage2_oracle_ne'),
            )
            for key, _, k_len, k_sr, k_osr, k_spl, k_ne, k_one in stages:
                path = item.get(key) or item['trajectory']
                scores = self._eval_item(episode, path, gt_path)
                buckets[k_len].append(scores['trajectory_lengths'])
                buckets[k_sr].append(scores['success'] * 100)
                buckets[k_osr].append(scores['oracle_success'] * 100)
                buckets[k_spl].append(scores['spl'] * 100)
                buckets[k_ne].append(scores['ne'])
                buckets[k_one].append(scores['oracle_ne'])
            buckets['gt_length'].append(scores['gt_length'])
            buckets['iou'].append(scores['iou'])
            buckets['gp'].append(scores['gp'])
            buckets['oracle_gp'].append(scores['oracle_gp'])
        metrics = {}
        for key, values in buckets.items():
            metrics[key] = float(np.mean(values)) if values else 0.0
        metrics['cnt'] = float(len(buckets['sr']))
        return metrics, buckets
