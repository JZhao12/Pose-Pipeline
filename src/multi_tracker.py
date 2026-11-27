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
    MIN_DEPTH_M, MAX_DEPTH_M,
    to_numpy_mat, mat_to_pose6, pose6_to_mat, is_valid_bbox, is_plausible_pose,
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

    def __init__(self, name, mesh, scorer, refiner, glctx, kf_scale, debug_dir, symmetry_tfs=None, continuous_axes=None):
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
        self.continuous_axes = continuous_axes
        self.kf = KalmanFilter6D(kf_scale, continuous_axes=continuous_axes)
        self.kf_state = None     # (mean, cov)，与 est.pose_last 同坐标系（居中 mesh 系）
        self.pose_last_valid = None
        self.fail_count = 0
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        self._mesh_diameter = float(np.linalg.norm(mesh.extents))
        stride = max(1, len(verts) // 256)
        self._proj_pts = verts[::stride].copy() if len(verts) > 0 else np.zeros((0, 3), dtype=np.float64)
        self._last_est_refine_iter = 5
        self._prev_mask_bbox = None

    def register(self, color, depth, K, mask, iteration):
        """首帧注册。mask 为 H×W 0/1 或 bool。返回 (4,4) numpy，原始 mesh 坐标系（register 的返回值）。"""
        if int(iteration) < 1:
            raise ValueError(f"{self.name}: register iteration 必须 >= 1，收到 {iteration}")
        self._last_est_refine_iter = int(iteration)
        bin_mask = np.asarray(mask) > 0
        ob_mask = bin_mask.astype(np.uint8) * 255
        pose = self.est.register(K=K, rgb=color, depth=depth, ob_mask=ob_mask, iteration=iteration)
        if self.est.pose_last is None or not is_plausible_pose(pose) or not is_plausible_pose(self.est.pose_last):
            self.est.pose_last = None
            raise RuntimeError(
                f"register 失败：{self.name} 首帧 mask 内有效深度点不足或估计位姿不合理，请检查其首帧 mask 与深度图")
        # KF 与 pose_last 同坐标系（居中 mesh 系），不要用 register 的返回值初始化
        self.kf_state = self.kf.initiate(mat_to_pose6(self.est.pose_last))
        self.pose_last_valid = self.est.pose_last.detach().clone()
        self.fail_count = 0
        if np.any(bin_mask):
            ys, xs = np.where(bin_mask)
            self._prev_mask_bbox = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
        return np.asarray(pose, dtype=np.float64).reshape(4, 4)

    def _snapshot_pose_last(self):
        if self.pose_last_valid is not None:
            return self.pose_last_valid.detach().clone()
        if torch.is_tensor(self.est.pose_last):
            return self.est.pose_last.detach().clone()
        return None

    def _handle_track_failure(self, kf_prev, pose_last_prev, frame_id):
        """恢复合法 pose_last，速度归零并适度膨胀协方差，累计 fail_count 并返回 None。"""
        if pose_last_prev is not None:
            self.est.pose_last = pose_last_prev
        recovered_mean = kf_prev[0].copy()
        recovered_mean[6:12] = 0.0
        _, inflated_cov = self.kf.predict(recovered_mean, kf_prev[1])
        max_var = np.array([0.25] * 3 + [1.0] * 3 + [0.05] * 3 + [0.25] * 3, dtype=np.float64)
        diag_over = np.maximum(np.diag(inflated_cov) / max_var, 1.0)
        if np.any(diag_over > 1.0):
            scale = 1.0 / np.sqrt(diag_over)
            inflated_cov = inflated_cov * np.outer(scale, scale)
        self.kf_state = (recovered_mean, self.kf._symmetrize(inflated_cov))
        self.fail_count += 1
        if self.fail_count == LOST_WARN_FRAMES:
            logging.warning(
                f"{self.name} 已连续 {self.fail_count} 帧精修失败（最近一帧 {frame_id}），"
                f"该物体可能已丢失；继续运行，这些帧记为 NaN")
        return None

    def _pose_to_orig(self, pose_cent: np.ndarray) -> np.ndarray:
        if hasattr(self.est, "get_tf_to_centered_mesh"):
            tf_c = to_numpy_mat(self.est.get_tf_to_centered_mesh())
            return (np.asarray(pose_cent, dtype=np.float64).reshape(4, 4) @ tf_c).astype(np.float64)
        return np.asarray(pose_cent, dtype=np.float64).reshape(4, 4)

    def _project_points_bbox(self, pose_orig: np.ndarray, K: np.ndarray, H: int, W: int):
        pts = getattr(self, "_proj_pts", None)
        if pts is None or len(pts) == 0:
            return None
        K_mat = np.asarray(K, dtype=np.float64).reshape(3, 3)
        pts_cam = pts @ pose_orig[:3, :3].T + pose_orig[:3, 3]
        front = pts_cam[:, 2] > 1e-4
        if int(np.count_nonzero(front)) < 3:
            return None
        pts_f = pts_cam[front]
        u = K_mat[0, 0] * pts_f[:, 0] / pts_f[:, 2] + K_mat[0, 2]
        v = K_mat[1, 1] * pts_f[:, 1] / pts_f[:, 2] + K_mat[1, 2]
        x1, x2 = float(np.min(u)), float(np.max(u))
        y1, y2 = float(np.min(v)), float(np.max(v))
        return [x1, y1, max(1.0, x2 - x1), max(1.0, y2 - y1)]

    @staticmethod
    def _bbox_iou(b1, b2) -> float:
        if b1 is None or b2 is None:
            return 0.0
        x1 = max(float(b1[0]), float(b2[0]))
        y1 = max(float(b1[1]), float(b2[1]))
        x2 = min(float(b1[0]) + float(b1[2]), float(b2[0]) + float(b2[2]))
        y2 = min(float(b1[1]) + float(b1[3]), float(b2[1]) + float(b2[3]))
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area1 = max(0.0, float(b1[2])) * max(0.0, float(b1[3]))
        area2 = max(0.0, float(b2[2])) * max(0.0, float(b2[3]))
        union = area1 + area2 - inter
        return float(inter / union) if union > 1e-9 else 0.0

    @staticmethod
    def _mask_coverage(bin_mask: np.ndarray, proj_bbox) -> float:
        if proj_bbox is None:
            return 0.0
        n_fg = int(np.count_nonzero(bin_mask))
        if n_fg == 0:
            return 0.0
        H, W = bin_mask.shape[:2]
        x1 = max(0, min(W, int(np.floor(proj_bbox[0]))))
        y1 = max(0, min(H, int(np.floor(proj_bbox[1]))))
        x2 = max(0, min(W, int(np.ceil(proj_bbox[0] + proj_bbox[2]))))
        y2 = max(0, min(H, int(np.ceil(proj_bbox[1] + proj_bbox[3]))))
        if x2 <= x1 or y2 <= y1:
            return 0.0
        covered = int(np.count_nonzero(bin_mask[y1:y2, x1:x2]))
        return float(covered / n_fg)

    def _render_consistency(self, pose_cent: np.ndarray, K: np.ndarray, depth_arr: np.ndarray, bin_mask: np.ndarray, d_med: float):
        glctx = getattr(self.est, "glctx", None)
        mesh_tensors = getattr(self.est, "mesh_tensors", None)
        if glctx is None or mesh_tensors is None or not torch.cuda.is_available():
            return None, None, None
        try:
            from FoundationPose.Utils import nvdiffrast_render
            H, W = bin_mask.shape[:2]
            dev = mesh_tensors["pos"].device if isinstance(mesh_tensors, dict) and "pos" in mesh_tensors else torch.device("cuda")
            ob_t = torch.as_tensor(pose_cent, dtype=torch.float32, device=dev).reshape(1, 4, 4)
            _, ren_depth, _ = nvdiffrast_render(
                K=np.asarray(K, dtype=np.float32).reshape(3, 3),
                H=H,
                W=W,
                ob_in_cams=ob_t,
                glctx=glctx,
                mesh_tensors=mesh_tensors,
                use_light=False,
            )
            ren_d = ren_depth[0].detach().cpu().numpy()
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:
            logging.debug(f"{self.name}: render consistency 检查跳过：{e}")
            return None, None, None

        ren_sil = ren_d > 1e-4
        if not np.any(ren_sil):
            return 0.0, 0.0, float("inf")
        inter = int(np.count_nonzero(ren_sil & bin_mask))
        union = int(np.count_nonzero(ren_sil | bin_mask))
        n_fg = int(np.count_nonzero(bin_mask))
        sil_iou = float(inter / union) if union > 0 else 0.0
        sil_cov = float(inter / n_fg) if n_fg > 0 else 0.0
        overlap_valid = ren_sil & bin_mask & np.isfinite(depth_arr) & (depth_arr >= 0.001) & (depth_arr <= MAX_DEPTH_M)
        if int(np.count_nonzero(overlap_valid)) >= 4:
            render_derr = float(np.median(np.abs(ren_d[overlap_valid] - depth_arr[overlap_valid])))
        else:
            ren_vals = ren_d[ren_sil]
            render_derr = float(abs(float(np.median(ren_vals)) - d_med)) if ren_vals.size > 0 else float("inf")
        return sil_iou, sil_cov, render_derr

    def _score_candidates(self, color, depth, K, cent_a: np.ndarray, cent_b: np.ndarray):
        scorer = getattr(self.est, "scorer", None)
        if scorer is None or not hasattr(scorer, "predict"):
            return None
        try:
            if torch.is_tensor(self.est.pose_last):
                dev = self.est.pose_last.device
            else:
                dev = torch.device("cuda" if (getattr(self.est, "mesh_tensors", None) is not None and torch.cuda.is_available()) else "cpu")
            ob_in_cams = torch.as_tensor(np.stack([cent_a, cent_b], axis=0), dtype=torch.float32, device=dev)
            res = scorer.predict(
                rgb=color,
                depth=depth,
                K=K,
                ob_in_cams=ob_in_cams,
                normal_map=None,
                get_vis=False,
                mesh=getattr(self.est, "mesh", None),
                mesh_tensors=getattr(self.est, "mesh_tensors", None),
                glctx=getattr(self.est, "glctx", None),
                mesh_diameter=getattr(self.est, "diameter", None),
            )
            scores = res[0] if isinstance(res, tuple) else res
            if torch.is_tensor(scores):
                scores = scores.detach().cpu().numpy()
            scores_arr = np.asarray(scores, dtype=np.float64).reshape(-1)
            if scores_arr.size >= 2 and np.all(np.isfinite(scores_arr[:2])):
                return float(scores_arr[0]), float(scores_arr[1])
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:
            logging.warning(f"{self.name}: scorer 比较失败，回退几何一致性比较：{e}")
        return None

    def reregister(self, color, depth, K, mask, iteration=None, *, est_refine_iter=None):
        """重注册位姿并重置 KF 状态（复用 self.kf 以保留 continuous_axes），失败安全回退 None。"""
        iters = est_refine_iter if est_refine_iter is not None else (
            iteration if iteration is not None else getattr(self, "_last_est_refine_iter", 5)
        )
        if int(iters) < 1:
            raise ValueError(f"{self.name}: reregister iteration 必须 >= 1，收到 {iters}")
        iters = int(iters)

        kf_prev = self.kf_state
        pose_last_prev = self._snapshot_pose_last()

        if mask is None:
            return self._handle_track_failure(kf_prev, pose_last_prev, "reregister") if kf_prev is not None else None
        bin_mask = np.asarray(mask) > 0
        if not np.any(bin_mask):
            return self._handle_track_failure(kf_prev, pose_last_prev, "reregister") if kf_prev is not None else None

        depth_arr = np.asarray(depth, dtype=np.float64)
        valid_mask = bin_mask & np.isfinite(depth_arr) & (depth_arr >= 0.001) & (depth_arr <= MAX_DEPTH_M)
        n_valid_d = int(np.count_nonzero(valid_mask))
        if n_valid_d < 4:
            logging.warning(f"{self.name}: reregister mask 内有效深度点不足 ({n_valid_d} < 4)，本帧记为 NaN")
            return self._handle_track_failure(kf_prev, pose_last_prev, "reregister") if kf_prev is not None else None

        saved_fail = self.fail_count
        saved_pose_valid = self.pose_last_valid.detach().clone() if self.pose_last_valid is not None else None
        saved_prev_mb = getattr(self, "_prev_mask_bbox", None)
        try:
            pose_reg = self.register(color, depth, K, bin_mask, iters)
        except torch.cuda.OutOfMemoryError:
            raise
        except RuntimeError as e:
            logging.warning(f"{self.name}: reregister 失败，本帧记为 NaN：{e}")
            if kf_prev is not None:
                return self._handle_track_failure(kf_prev, pose_last_prev, "reregister")
            if pose_last_prev is not None:
                self.est.pose_last = pose_last_prev
            self.fail_count += 1
            return None

        diam = float(getattr(self, "_mesh_diameter", 0.15))
        cent_reg = to_numpy_mat(self.est.pose_last)
        d_med_reg = float(np.median(depth_arr[valid_mask]))
        sil_iou_r, sil_cov_r, render_derr_r = self._render_consistency(
            cent_reg, K, depth_arr, bin_mask, d_med_reg
        )
        if render_derr_r is not None and (
            (sil_iou_r < 0.55 and sil_cov_r < 0.65)
            or render_derr_r > max(0.04, 0.35 * diam)
        ):
            logging.warning(
                f"{self.name}: reregister 候选 2D-3D 几何不匹配 "
                f"(sil_iou={sil_iou_r:.3f}, sil_cov={sil_cov_r:.3f}, derr={render_derr_r:.4f})，拒绝并记为 NaN"
            )
            self.pose_last_valid = saved_pose_valid
            self.fail_count = saved_fail
            self._prev_mask_bbox = saved_prev_mb
            if kf_prev is not None:
                return self._handle_track_failure(kf_prev, pose_last_prev, "reregister")
            if pose_last_prev is not None:
                self.est.pose_last = pose_last_prev
            self.fail_count += 1
            return None
        return pose_reg

    def track(self, color, depth, K, bbox_2d, iteration, frame_id, obj_mask=None, est_refine_iter=None):
        """逐帧精修：失锁/空掩码短路 → KF 预测 → 2D-3D 一致性与大跳变门控 → 精修/重注册 → KF 更新。"""
        if self.kf_state is None:
            raise RuntimeError(f"{self.name}: 尚未 register，不能 track")
        if int(iteration) < 1:
            raise ValueError(f"{self.name}: track iteration 必须 >= 1，收到 {iteration}")
        kf_prev = self.kf_state
        pose_last_prev = self._snapshot_pose_last()

        bin_mask = (np.asarray(obj_mask) > 0) if obj_mask is not None else None
        if not is_valid_bbox(bbox_2d) or (bin_mask is not None and not np.any(bin_mask)):
            return self._handle_track_failure(kf_prev, pose_last_prev, frame_id)

        depth_arr = None
        n_valid_d = 0
        d_med = None
        mask_bbox = None
        if bin_mask is not None:
            depth_arr = np.asarray(depth, dtype=np.float64)
            valid_mask = bin_mask & np.isfinite(depth_arr) & (depth_arr >= 0.001) & (depth_arr <= MAX_DEPTH_M)
            valid_depths = depth_arr[valid_mask]
            n_valid_d = int(valid_depths.size)
            if n_valid_d < 4:
                logging.warning(f"frame {frame_id} {self.name}: mask 内有效深度点不足 ({n_valid_d} < 4)，本帧记为 NaN")
                return self._handle_track_failure(kf_prev, pose_last_prev, frame_id)
            d_med = float(np.median(valid_depths))
            ys, xs = np.where(bin_mask)
            mask_bbox = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]

        diam = float(getattr(self, "_mesh_diameter", 0.15))
        reg_iters = int(est_refine_iter) if est_refine_iter is not None else int(getattr(self, "_last_est_refine_iter", 5))
        if self.fail_count > 0 and bin_mask is not None:
            logging.info(f"frame {frame_id} {self.name}: 从连续失败 ({self.fail_count} 帧) 恢复，触发 reregister")
            saved_fail = self.fail_count
            saved_pose_valid = self.pose_last_valid.detach().clone() if self.pose_last_valid is not None else None
            pose_rec = self.reregister(color, depth, K, bin_mask, iteration=reg_iters)
            if pose_rec is not None:
                cent_rec = to_numpy_mat(self.est.pose_last)
                sil_iou_r, sil_cov_r, render_derr_r = self._render_consistency(
                    cent_rec, K, depth_arr, bin_mask, d_med
                )
                if render_derr_r is not None and (
                    (sil_iou_r < 0.55 and sil_cov_r < 0.65)
                    or render_derr_r > max(0.04, 0.35 * diam)
                ):
                    logging.warning(
                        f"frame {frame_id} {self.name}: 恢复候选 2D-3D 几何不匹配 "
                        f"(sil_iou={sil_iou_r:.3f}, sil_cov={sil_cov_r:.3f}, derr={render_derr_r:.4f})，拒绝并保持 NaN"
                    )
                    self.pose_last_valid = saved_pose_valid
                    self.fail_count = saved_fail
                    return self._handle_track_failure(kf_prev, pose_last_prev, frame_id)
            return pose_rec

        kf_mean, kf_cov = kf_prev
        # 1. 预测到本帧（先在 update_from_xy 之前评估 2D-3D 跳变，避免被跳变框拉偏后再误判为正常）
        kf_mean, kf_cov = self.kf.predict(kf_mean, kf_cov)
        kf_pred_ok = bool(np.all(np.isfinite(kf_mean)) and MIN_DEPTH_M < kf_mean[2] < MAX_DEPTH_M)

        pre_suspect = False
        mask_jump_severe = False
        if bin_mask is not None and kf_pred_ok:
            pred_orig = self._pose_to_orig(pose6_to_mat(kf_mean[:6]))
            pred_tz = float(pred_orig[2, 3])
            pre_depth_bad = (
                abs(d_med - pred_tz) > max(0.06, 0.55 * diam)
                or (d_med - pred_tz) > max(0.03, 0.25 * diam)
            )
            H, W = bin_mask.shape[:2]
            proj_bbox = self._project_points_bbox(pred_orig, K, H, W)
            pre_bbox_bad = False
            if proj_bbox is not None and mask_bbox is not None:
                pre_biou = self._bbox_iou(proj_bbox, mask_bbox)
                mask_cover = self._mask_coverage(bin_mask, proj_bbox)
                pre_bbox_bad = (pre_biou < 0.35 and mask_cover < 0.55)
                prev_mb = getattr(self, "_prev_mask_bbox", None)
                prev_to_cur_biou = self._bbox_iou(prev_mb, mask_bbox) if prev_mb is not None else pre_biou
                mask_jump_severe = (prev_to_cur_biou < 0.25) and (pre_biou < 0.25 and mask_cover < 0.25)
            pre_suspect = pre_depth_bad or pre_bbox_bad

        # 2. 如果 2D 追踪到了且预测深度有效，使用中心点修正 KF
        if kf_pred_ok and is_valid_bbox(bbox_2d):
            u, v = bbox_center(bbox_2d)
            tx, ty = image_point_to_xy(K, u, v, depth=kf_mean[2])
            kf_mean, kf_cov = self.kf.update_from_xy(kf_mean, kf_cov, np.array([tx, ty]))
            kf_pred_ok = bool(np.all(np.isfinite(kf_mean)) and MIN_DEPTH_M < kf_mean[2] < MAX_DEPTH_M)

        # 3. 同步到 FoundationPose 并精修；初值不合理或精修失败时本帧记为 NaN，恢复合法 pose_last
        pose = None
        init_pose = pose6_to_mat(kf_mean[:6]) if kf_pred_ok else None
        if init_pose is not None and is_plausible_pose(init_pose):
            if torch.is_tensor(self.est.pose_last):
                pose_device = self.est.pose_last.device
            elif self.pose_last_valid is not None:
                pose_device = self.pose_last_valid.device
            else:
                pose_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.est.pose_last = torch.as_tensor(init_pose, dtype=torch.float32, device=pose_device).reshape(1, 4, 4)
            try:
                pose = self.est.track_one(rgb=color, depth=depth, K=K, iteration=iteration)
            except torch.cuda.OutOfMemoryError:
                raise
            except RuntimeError as e:
                logging.warning(f"frame {frame_id} {self.name}: track_one 失败，本帧记为 NaN：{e}")
            if pose is not None and (not is_plausible_pose(pose) or not is_plausible_pose(self.est.pose_last)):
                logging.warning(
                    f"frame {frame_id} {self.name}: track_one 返回不合理位姿 "
                    f"(tz={np.asarray(pose).reshape(4, 4)[2, 3]:.3f} m)，本帧记为 NaN")
                pose = None
        else:
            tz_val = float(init_pose[2, 3]) if init_pose is not None else float(kf_mean[2])
            logging.warning(f"frame {frame_id} {self.name}: 精修初值不合理 (tz={tz_val:.3f} m)，本帧记为 NaN")

        if pose is None:
            if bin_mask is not None and n_valid_d >= 4:
                logging.info(f"frame {frame_id} {self.name}: track_one 未产出有效位姿，尝试 reregister")
                return self.reregister(color, depth, K, bin_mask, iteration=reg_iters)
            return self._handle_track_failure(kf_prev, pose_last_prev, frame_id)

        # 3.5 2D-3D 一致性与大跳变门控（仅在传入 obj_mask 时启用）
        if bin_mask is not None:
            pose_track = np.asarray(pose, dtype=np.float64).reshape(4, 4)
            cent_track = to_numpy_mat(self.est.pose_last)
            H, W = bin_mask.shape[:2]
            t_tz = float(pose_track[2, 3])
            post_depth_bad = (
                abs(d_med - t_tz) > max(0.06, 0.55 * diam)
                or (d_med - t_tz) > max(0.03, 0.25 * diam)
            )
            proj_t = self._project_points_bbox(pose_track, K, H, W)
            biou_t = self._bbox_iou(proj_t, mask_bbox) if (proj_t is not None and mask_bbox is not None) else 1.0
            cover_t = self._mask_coverage(bin_mask, proj_t) if proj_t is not None else 1.0
            post_bbox_bad = (proj_t is not None) and (biou_t < 0.35 and cover_t < 0.55)

            sil_iou_t, sil_cov_t, render_derr_t = self._render_consistency(cent_track, K, depth_arr, bin_mask, d_med)
            post_render_bad = (
                render_derr_t is not None
                and (
                    render_derr_t > max(0.025, 0.20 * diam)
                    or (sil_iou_t < 0.55 and sil_cov_t < 0.70)
                    or sil_iou_t < 0.25
                )
            )
            post_suspect = post_depth_bad or post_bbox_bad or post_render_bad

            if pre_suspect or post_suspect:
                saved_kf_state = self.kf_state
                saved_pose_last = self.est.pose_last.detach().clone() if torch.is_tensor(self.est.pose_last) else None
                saved_pose_valid = self.pose_last_valid.detach().clone() if self.pose_last_valid is not None else None
                saved_fail = self.fail_count

                pose_reg = self.reregister(color, depth, K, bin_mask, iteration=reg_iters)
                if pose_reg is not None:
                    cent_reg = to_numpy_mat(self.est.pose_last)
                    sil_iou_r, sil_cov_r, render_derr_r = self._render_consistency(cent_reg, K, depth_arr, bin_mask, d_med)
                    if render_derr_t is not None and render_derr_r is not None:
                        gpu_cost_t = render_derr_t / max(diam, 0.05) + (1.0 - sil_iou_t)
                        gpu_cost_r = render_derr_r / max(diam, 0.05) + (1.0 - sil_iou_r)
                        consistency_improved = (
                            (gpu_cost_r + 0.05 < gpu_cost_t)
                            or (render_derr_r < 0.5 * render_derr_t and sil_iou_r >= sil_iou_t - 0.05)
                        )
                    else:
                        proj_r = self._project_points_bbox(pose_reg, K, H, W)
                        biou_r = self._bbox_iou(proj_r, mask_bbox) if (proj_r is not None and mask_bbox is not None) else 1.0
                        cpu_cost_t = abs(d_med - t_tz) / max(diam, 0.05) + (1.0 - biou_t)
                        cpu_cost_r = abs(d_med - float(pose_reg[2, 3])) / max(diam, 0.05) + (1.0 - biou_r)
                        consistency_improved = (cpu_cost_r + 0.05 < cpu_cost_t)

                    scores = self._score_candidates(color, depth, K, cent_track, cent_reg)
                    if scores is not None:
                        s_track, s_reg = scores
                        accept_reg = (
                            (s_reg > s_track + 1e-6)
                            or (abs(s_reg - s_track) <= 1e-6 and consistency_improved)
                            or (
                                render_derr_r is not None
                                and render_derr_t is not None
                                and render_derr_r < 0.35 * render_derr_t
                                and s_reg >= s_track - 0.5
                            )
                        )
                    else:
                        accept_reg = consistency_improved

                    if accept_reg:
                        if mask_jump_severe and render_derr_r is not None and (
                            (sil_iou_r < 0.55 and sil_cov_r < 0.65)
                            or render_derr_r > max(0.04, 0.35 * diam)
                        ):
                            logging.warning(
                                f"frame {frame_id} {self.name}: 2D 跳变后 track 与 reregister 均无法匹配 2D mask "
                                f"(sil_iou={sil_iou_r:.3f}, sil_cov={sil_cov_r:.3f}, derr={render_derr_r:.4f})，记为 NaN"
                            )
                            self.pose_last_valid = saved_pose_valid
                            self.fail_count = saved_fail
                            return self._handle_track_failure(kf_prev, pose_last_prev, frame_id)
                        logging.info(
                            f"frame {frame_id} {self.name}: 2D-3D 跳变门控接受 reregister 位姿 "
                            f"(pre_suspect={pre_suspect}, post_suspect={post_suspect}, scores={scores})"
                        )
                        return pose_reg

                # 拒绝 reregister 或其失败：若发生 2D 跳变且 track_one 自身几何也严重失配则记为 NaN
                if saved_pose_last is not None:
                    self.est.pose_last = saved_pose_last
                self.pose_last_valid = saved_pose_valid
                self.fail_count = saved_fail
                self.kf_state = saved_kf_state
                if mask_jump_severe and render_derr_t is not None and (
                    (sil_iou_t < 0.55 and sil_cov_t < 0.65)
                    or render_derr_t > max(0.04, 0.35 * diam)
                ):
                    logging.warning(
                        f"frame {frame_id} {self.name}: 2D 跳变后 track_one 严重失配且 reregister 未能改善 "
                        f"(sil_iou={sil_iou_t:.3f}, sil_cov={sil_cov_t:.3f}, derr={render_derr_t:.4f})，记为 NaN"
                    )
                    return self._handle_track_failure(kf_prev, pose_last_prev, frame_id)

        self.fail_count = 0
        if mask_bbox is not None:
            self._prev_mask_bbox = mask_bbox
        # 4. 用本帧精修结果修正状态
        kf_mean, kf_cov = self.kf.update(kf_mean, kf_cov, mat_to_pose6(self.est.pose_last))
        self.kf_state = (kf_mean, kf_cov)
        if getattr(self.kf, "has_continuous_axes", False):
            pose_kf_centered = pose6_to_mat(kf_mean[:6])
            if torch.is_tensor(self.est.pose_last):
                pose_dtype = self.est.pose_last.dtype
                pose_device = self.est.pose_last.device
            else:
                pose_dtype = torch.float32
                pose_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.est.pose_last = torch.as_tensor(
                pose_kf_centered, dtype=pose_dtype, device=pose_device
            ).reshape(1, 4, 4)
            self.pose_last_valid = self.est.pose_last.detach().clone()
            if hasattr(self.est, "get_tf_to_centered_mesh"):
                tf_to_center = to_numpy_mat(self.est.get_tf_to_centered_mesh())
                return (pose_kf_centered @ tf_to_center).astype(np.float64).reshape(4, 4)
            return pose_kf_centered.astype(np.float64).reshape(4, 4)
        self.pose_last_valid = self.est.pose_last.detach().clone()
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
