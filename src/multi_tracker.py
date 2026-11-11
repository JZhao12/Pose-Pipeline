#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多物体追踪的共享单元：一个物体 = 一个 FoundationPose 估计器 + 一个 KalmanFilter6D。

`run_offline_multi.py`（offline/<testcase> 数据）和 `run_bop_multi.py`（BOP/YCB-V 场景）
都用这里的 ObjectTrack，逐帧逻辑只维护一份。
"""
import logging
import os
import sys

import cv2
import numpy as np
import torch
import trimesh

from utils.kalman_filter_6d import KalmanFilter6D
from utils.pose_utils import (
    mat_to_pose6, pose6_to_mat, is_valid_bbox, is_plausible_pose,
    bbox_center, image_point_to_xy, project_point,
)

src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
foundationpose_path = os.path.join(src_path, "FoundationPose")
if src_path not in sys.path:
    sys.path.append(src_path)
if foundationpose_path not in sys.path:
    sys.path.append(foundationpose_path)

from FoundationPose.estimater import FoundationPose, draw_posed_3d_box, draw_xyz_axis  # noqa: E402

# 多物体可视化用的调色板（RGB），按物体序号循环取用
OBJECT_COLORS = [
    (0, 255, 0), (255, 0, 0), (0, 128, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (255, 128, 0), (128, 0, 255),
]

LOST_WARN_FRAMES = 30   # 连续精修失败这么多帧时打一次"可能已丢失"的 warning


class ObjectTrack:
    """单个物体的追踪状态：FoundationPose 估计器 + KalmanFilter6D + 失败计数 + 画框用 OBB。"""

    def __init__(self, name, mesh, scorer, refiner, glctx, kf_scale, debug_dir, symmetry_tfs=None):
        self.name = name
        if float(np.max(mesh.extents)) > 5.0:
            logging.warning(f"{name}: mesh 最大边长 {np.max(mesh.extents):.1f}，疑似毫米单位；流水线要求米")
        # 画框用的 OBB：to_origin 把 mesh 变换到 OBB 坐标系，bbox 为该系下的 min/max
        self.to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
        self.bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)
        self.est = FoundationPose(
            model_pts=mesh.vertices, model_normals=mesh.vertex_normals,
            mesh=mesh, symmetry_tfs=symmetry_tfs,
            scorer=scorer, refiner=refiner, glctx=glctx,
            debug_dir=debug_dir,
        )
        self.kf = KalmanFilter6D(kf_scale)
        self.kf_state = None     # (mean, cov)，与 est.pose_last 同坐标系（居中 mesh 系）
        self.fail_count = 0

    def register(self, color, depth, K, mask, iteration):
        """首帧注册。mask 为 H×W 0/1 或 bool。返回 (4,4) numpy，原始 mesh 坐标系（register 的返回值）。"""
        ob_mask = (np.asarray(mask) > 0).astype(np.uint8) * 255
        pose = self.est.register(K=K, rgb=color, depth=depth, ob_mask=ob_mask, iteration=iteration)
        if self.est.pose_last is None:
            raise RuntimeError(
                f"register 失败：{self.name} 首帧 mask 内有效深度点不足，请检查其首帧 mask 与深度图")
        # KF 与 pose_last 同坐标系（居中 mesh 系），不要用 register 的返回值初始化
        self.kf_state = self.kf.initiate(mat_to_pose6(self.est.pose_last))
        self.fail_count = 0
        return np.asarray(pose, dtype=np.float64).reshape(4, 4)

    def track(self, color, depth, K, bbox_2d, iteration, frame_id):
        """逐帧精修：KF 预测 → 2D 框中心修正 xy → 精修 → KF 更新。失败返回 None 并回滚 KF。"""
        if self.kf_state is None:
            raise RuntimeError(f"{self.name}: 尚未 register，不能 track")
        kf_prev = self.kf_state
        kf_mean, kf_cov = kf_prev
        # 1. 预测到本帧
        kf_mean, kf_cov = self.kf.predict(kf_mean, kf_cov)
        # 2. 如果 2D 追踪到了，使用中心点修正 KF
        if is_valid_bbox(bbox_2d):
            u, v = bbox_center(bbox_2d)
            tx, ty = image_point_to_xy(K, u, v, depth=kf_mean[2])
            kf_mean, kf_cov = self.kf.update_from_xy(kf_mean, kf_cov, np.array([tx, ty]))
        # 3. 同步到 FoundationPose 并精修；初值不合理或精修失败时本帧记为 NaN，KF 回滚
        init_pose = pose6_to_mat(kf_mean[:6])
        pose = None
        if is_plausible_pose(init_pose):
            self.est.pose_last = torch.as_tensor(init_pose, dtype=torch.float32, device="cuda").reshape(1, 4, 4)
            try:
                pose = self.est.track_one(rgb=color, depth=depth, K=K, iteration=iteration)
            except torch.cuda.OutOfMemoryError:
                raise
            except RuntimeError as e:
                logging.warning(f"frame {frame_id} {self.name}: track_one 失败，本帧记为 NaN：{e}")
            if pose is not None and not is_plausible_pose(pose):
                logging.warning(
                    f"frame {frame_id} {self.name}: track_one 返回不合理位姿 "
                    f"(tz={np.asarray(pose).reshape(4, 4)[2, 3]:.3f} m)，本帧记为 NaN")
                pose = None
        else:
            logging.warning(f"frame {frame_id} {self.name}: 精修初值不合理 (tz={init_pose[2, 3]:.3f} m)，本帧记为 NaN")

        if pose is None:
            self.kf_state = kf_prev
            self.fail_count += 1
            if self.fail_count == LOST_WARN_FRAMES:
                logging.warning(
                    f"{self.name} 已连续 {self.fail_count} 帧精修失败（最近一帧 {frame_id}），"
                    f"该物体可能已丢失；继续运行，这些帧记为 NaN")
            return None

        self.fail_count = 0
        # 4. 用本帧精修结果修正状态
        kf_mean, kf_cov = self.kf.update(kf_mean, kf_cov, mat_to_pose6(self.est.pose_last))
        self.kf_state = (kf_mean, kf_cov)
        return np.asarray(pose, dtype=np.float64).reshape(4, 4)

    def draw(self, K, img, pose, color=(0, 255, 0), label=None):
        """在 RGB 图上画 OBB 框与坐标轴；label 非 None 时在物体原点投影处写名字。绘制失败只打 warning。"""
        pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
        center_pose = pose @ np.linalg.inv(self.to_origin)
        try:
            img = draw_posed_3d_box(K, img=img, ob_in_cam=center_pose, bbox=self.bbox, line_color=color)
            img = draw_xyz_axis(img, ob_in_cam=center_pose, scale=0.1, K=K, thickness=3, is_input_rgb=True)
            if label is not None:
                u, v = project_point(K, pose, [0.0, 0.0, 0.0])
                h, w = img.shape[:2]
                if np.isfinite(u) and np.isfinite(v) and 0 <= u < w and 0 <= v < h:
                    img = np.ascontiguousarray(img)
                    cv2.putText(img, str(label), (int(u), int(v)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        except cv2.error as e:
            logging.warning(f"{self.name}: 绘制失败（物体过近/出界）：{e}")
        return img
