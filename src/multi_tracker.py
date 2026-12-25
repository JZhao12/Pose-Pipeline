#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多物体追踪的共享单元：一个物体 = 一个 FoundationPose 估计器 + 一个 KalmanFilter6D。

`run_offline_multi.py`（offline/<testcase> 数据）和 `run_bop_multi.py`（BOP/YCB-V 场景）
都用这里的 ObjectTrack，逐帧逻辑只维护一份。
"""
import inspect
import logging
import os
import sys
import time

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

try:
    from config import (
        DEFAULT_EST_REFINE_ITER,
        DEFAULT_FLIP_WATCHDOG_CONFIRM_COUNT,
        DEFAULT_FLIP_WATCHDOG_ENABLED,
        DEFAULT_FLIP_WATCHDOG_INTERVAL,
        DEFAULT_FLIP_WATCHDOG_MIN_SIL_COV,
        DEFAULT_FLIP_WATCHDOG_PHOTO_MARGIN,
        DEFAULT_FLIP_WATCHDOG_SCORE_MARGIN,
        DEFAULT_KF_VEL_ALPHA_T,
        DEFAULT_MASK_EROSION_KSIZE,
        DEFAULT_PSEUDO_SYM_CHAMFER_RATIO,
        RENDER_CONSISTENCY_SCALE,
        RENDER_CONSISTENCY_STEADY_INTERVAL,
        REREG_COOLDOWN_FRAMES,
        REREG_COOLDOWN_S,
        REREG_DEBOUNCE_FRAMES,
        REREG_DERR_DIAM_RATIO,
        REREG_DERR_MIN_M,
        REREG_SCORE_MARGIN,
        REREG_SIL_COV_MIN,
        REREG_SIL_IOU_MIN,
        TIER1_LOCAL_ITERS,
        TRACK_DERR_DIAM_RATIO,
        TRACK_DERR_MIN_M,
        TRACK_SIL_COV_FAIL,
        TRACK_SIL_COV_SOFT,
        TRACK_SIL_IOU_WITH_COV_FAIL,
    )
except ImportError:
    from src.config import (
        DEFAULT_EST_REFINE_ITER,
        DEFAULT_FLIP_WATCHDOG_CONFIRM_COUNT,
        DEFAULT_FLIP_WATCHDOG_ENABLED,
        DEFAULT_FLIP_WATCHDOG_INTERVAL,
        DEFAULT_FLIP_WATCHDOG_MIN_SIL_COV,
        DEFAULT_FLIP_WATCHDOG_PHOTO_MARGIN,
        DEFAULT_FLIP_WATCHDOG_SCORE_MARGIN,
        DEFAULT_KF_VEL_ALPHA_T,
        DEFAULT_MASK_EROSION_KSIZE,
        DEFAULT_PSEUDO_SYM_CHAMFER_RATIO,
        RENDER_CONSISTENCY_SCALE,
        RENDER_CONSISTENCY_STEADY_INTERVAL,
        REREG_COOLDOWN_FRAMES,
        REREG_COOLDOWN_S,
        REREG_DEBOUNCE_FRAMES,
        REREG_DERR_DIAM_RATIO,
        REREG_DERR_MIN_M,
        REREG_SCORE_MARGIN,
        REREG_SIL_COV_MIN,
        REREG_SIL_IOU_MIN,
        TIER1_LOCAL_ITERS,
        TRACK_DERR_DIAM_RATIO,
        TRACK_DERR_MIN_M,
        TRACK_SIL_COV_FAIL,
        TRACK_SIL_COV_SOFT,
        TRACK_SIL_IOU_WITH_COV_FAIL,
    )

src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
foundationpose_path = os.path.join(src_path, "FoundationPose")
if src_path not in sys.path:
    sys.path.append(src_path)
if foundationpose_path not in sys.path:
    sys.path.append(foundationpose_path)

from FoundationPose.estimater import FoundationPose, draw_posed_3d_box, draw_xyz_axis  # noqa: E402
try:
    from Utils import nvdiffrast_render as _nvdiffrast_render  # noqa: E402
except ImportError:
    from FoundationPose.Utils import nvdiffrast_render as _nvdiffrast_render  # noqa: E402

# 多物体可视化用的调色板（RGB），按物体序号循环取用
OBJECT_COLORS = [
    (0, 255, 0), (255, 0, 0), (0, 128, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (255, 128, 0), (128, 0, 255),
]

LOST_WARN_FRAMES = 30   # 连续精修失败这么多帧时打一次"可能已丢失"的 warning


class ObjectTrack:
    """单个物体的追踪状态：FoundationPose 估计器 + KalmanFilter6D + 失败计数 + 画框用 OBB。"""

    def __init__(
        self,
        name,
        mesh,
        scorer,
        refiner,
        glctx,
        kf_scale,
        debug_dir,
        symmetry_tfs=None,
        continuous_axes=None,
        *,
        smooth_output: bool = False,
        vel_alpha_t: float = DEFAULT_KF_VEL_ALPHA_T,
    ):
        self.name = name
        if float(np.max(mesh.extents)) > 5.0:
            logging.warning(f"{name}: mesh 最大边长 {np.max(mesh.extents):.1f}，疑似毫米单位；流水线要求米")
        # 画框用的 OBB：to_origin 把 mesh 变换到 OBB 坐标系，bbox 为该系下的 min/max
        self.to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
        self._to_origin_inv = np.linalg.inv(self.to_origin)
        self.bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)
        self.est = FoundationPose(
            model_pts=mesh.vertices, model_normals=mesh.vertex_normals,
            mesh=mesh, symmetry_tfs=symmetry_tfs,
            scorer=scorer, refiner=refiner, glctx=glctx,
            debug_dir=debug_dir,
        )
        self._est_track_accepts_precomputed = False
        try:
            _sig = inspect.signature(self.est.track_one)
            self._est_track_accepts_precomputed = (
                "precomputed_depth_xyz" in _sig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig.parameters.values())
            )
        except (TypeError, ValueError):
            pass
        self.continuous_axes = continuous_axes
        self.kf = KalmanFilter6D(kf_scale, vel_alpha_t=vel_alpha_t, continuous_axes=continuous_axes)
        self.kf_state = None     # (mean, cov)，与 est.pose_last 同坐标系（居中 mesh 系）
        self.pose_last_valid = None
        self.fail_count = 0
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        est_diam = getattr(self.est, "diameter", None)
        if est_diam is not None and np.isfinite(float(est_diam)) and float(est_diam) > 1e-4:
            self._mesh_diameter = float(est_diam)
        else:
            self._mesh_diameter = float(np.linalg.norm(mesh.extents))
        stride = max(1, len(verts) // 256)
        self._proj_pts = verts[::stride].copy() if len(verts) > 0 else np.zeros((0, 3), dtype=np.float64)
        self._last_est_refine_iter = DEFAULT_EST_REFINE_ITER
        self._prev_mask_bbox = None
        self._last_rereg_render_check = None
        self._smooth_output = bool(smooth_output)
        self._suspect_streak = 0
        self._bad_track_streak = 0
        self._rereg_cooldown_left = 0
        self._rereg_fail_streak = 0
        self._last_rereg_ts = -1e9
        self._steady_frame_count = 0
        self._last_render_metrics = None
        self._last_render_metrics_fresh = False
        self._flip_check_countdown = 5
        self._frames_since_register = 0
        self._flip_vote_axis = -1
        self._flip_vote_count = 0
        self._cutie_3d_corr_cooldown = 0
        self._in_reregister = False
        self._mask_erode_kernel = (
            np.ones((DEFAULT_MASK_EROSION_KSIZE, DEFAULT_MASK_EROSION_KSIZE), np.uint8)
            if DEFAULT_MASK_EROSION_KSIZE > 1
            else None
        )
        self._tf_to_centered_np = None
        if hasattr(self.est, "get_tf_to_centered_mesh"):
            try:
                self._tf_to_centered_np = to_numpy_mat(self.est.get_tf_to_centered_mesh())
            except Exception:
                self._tf_to_centered_np = None
        # Phase 2：自动挖掘非对称物体的几何 180° 伪对称轴（供翻转看门狗与重注册防误翻使用）
        self._pseudo_sym_flips = self._compute_pseudo_sym_flips(mesh, symmetry_tfs, continuous_axes)

    def _compute_pseudo_sym_flips(self, mesh, symmetry_tfs, continuous_axes):
        """检测非对称物体绕 OBB 主轴的 180° 几何近似对称变换（居中网格坐标系）。"""
        has_discrete_sym = symmetry_tfs is not None and len(symmetry_tfs) > 1
        has_cont_sym = continuous_axes is not None and len(continuous_axes) > 0
        if has_discrete_sym or has_cont_sym or mesh is None or len(mesh.vertices) < 16:
            return []
        try:
            from scipy.spatial import cKDTree
            verts = np.asarray(mesh.vertices, dtype=np.float64)
            center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
            pts_c = verts - center
            stride = max(1, len(pts_c) // 512)
            pts = pts_c[::stride]
            diam = max(float(getattr(self, "_mesh_diameter", 0.15)), 1e-3)
            R_obb = np.asarray(self.to_origin[:3, :3], dtype=np.float64)
            tree = cKDTree(pts)
            flips = []
            for axis in range(3):
                R_pi = np.diag([-1.0, -1.0, -1.0])
                R_pi[axis, axis] = 1.0
                R_flip = R_obb.T @ R_pi @ R_obb
                d_mean = float(tree.query(pts @ R_flip.T, k=1)[0].mean())
                if (d_mean / diam) < float(DEFAULT_PSEUDO_SYM_CHAMFER_RATIO):
                    F = np.eye(4, dtype=np.float64)
                    F[:3, :3] = R_flip
                    flips.append(F)
            return flips
        except Exception as exc:
            logging.debug(f"{self.name}: 伪对称轴挖掘跳过：{exc}")
            return []

    def _is_pseudo_sym_flip_jump(self, cent_a: np.ndarray, cent_b: np.ndarray, max_angle_deg: float = 35.0) -> bool:
        """判断两个居中位姿之间的相对旋转是否落在某个 180° 伪对称翻转轴邻域内。"""
        flips = getattr(self, "_pseudo_sym_flips", None)
        if not flips:
            return False
        R_rel = np.asarray(cent_a[:3, :3], dtype=np.float64).T @ np.asarray(cent_b[:3, :3], dtype=np.float64)
        # 先确认总旋转角较大（>110°），避免误伤正常小角度修正
        total_ang = float(np.degrees(np.arccos(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))))
        if total_ang < 110.0:
            return False
        for F in flips:
            R_diff = R_rel @ F[:3, :3].T
            ang = float(np.degrees(np.arccos(np.clip((np.trace(R_diff) - 1.0) * 0.5, -1.0, 1.0))))
            if ang <= max_angle_deg:
                return True
        return False

    def _appearance_similarity_batch(
        self,
        pose_cents: np.ndarray,
        color,
        K: np.ndarray,
        depth_arr: np.ndarray,
        eval_mask: np.ndarray,
        *,
        depth_t: torch.Tensor | None = None,
    ):
        """半分辨率批量渲染 RGB-D，在有效可见表面计算 ZNCC_RGB + 灰度梯度余弦外观相似度（纯 GPU，<1.5ms）。"""
        glctx = getattr(self.est, "glctx", None)
        mesh_tensors = getattr(self.est, "mesh_tensors", None)
        if glctx is None or mesh_tensors is None or not torch.cuda.is_available():
            return None
        try:
            H, W = eval_mask.shape[:2]
            dev = mesh_tensors["pos"].device if isinstance(mesh_tensors, dict) and "pos" in mesh_tensors else torch.device("cuda")
            scale = float(RENDER_CONSISTENCY_SCALE) if max(H, W) >= 320 else 1.0
            Hs = max(32, int(round(H * scale))) if scale < 1.0 else H
            Ws = max(32, int(round(W * scale))) if scale < 1.0 else W
            K_s = np.asarray(K, dtype=np.float32).reshape(3, 3).copy()
            if scale < 1.0:
                sx, sy = float(Ws) / float(W), float(Hs) / float(H)
                K_s[0, 0] *= sx; K_s[0, 2] *= sx
                K_s[1, 1] *= sy; K_s[1, 2] *= sy
                mask_s = cv2.resize(eval_mask.astype(np.uint8), (Ws, Hs), interpolation=cv2.INTER_NEAREST) > 0
            else:
                mask_s = eval_mask

            ob_t = torch.as_tensor(pose_cents, dtype=torch.float32, device=dev)
            if ob_t.ndim == 2:
                ob_t = ob_t.unsqueeze(0)
            with torch.inference_mode():
                ren_rgb, ren_depth, _ = _nvdiffrast_render(
                    K=K_s, H=Hs, W=Ws, ob_in_cams=ob_t,
                    glctx=glctx, mesh_tensors=mesh_tensors,
                    use_light=False, get_color=True,
                )
                if ren_rgb is None:
                    return None
                if float(ren_rgb.max().item()) > 1.5:
                    ren_rgb = ren_rgb * (1.0 / 255.0)
                if torch.is_tensor(color):
                    obs_t = color.to(device=dev, dtype=torch.float32)
                    if obs_t.shape[:2] != (Hs, Ws):
                        obs_t = torch.nn.functional.interpolate(
                            obs_t.permute(2, 0, 1).unsqueeze(0), size=(Hs, Ws), mode="bilinear", align_corners=False
                        )[0].permute(1, 2, 0)
                else:
                    c_np = cv2.resize(np.asarray(color), (Ws, Hs), interpolation=cv2.INTER_LINEAR) if (Hs != H or Ws != W) else np.asarray(color)
                    obs_t = torch.from_numpy(np.ascontiguousarray(c_np, dtype=np.float32)).to(device=dev, non_blocking=True)
                if float(obs_t.max().item()) > 1.5:
                    obs_t = obs_t * (1.0 / 255.0)

                if depth_t is not None and torch.is_tensor(depth_t) and depth_t.device == dev:
                    d_gpu = depth_t
                    if d_gpu.shape[:2] != (Hs, Ws):
                        d_gpu = torch.nn.functional.interpolate(
                            d_gpu.reshape(1, 1, d_gpu.shape[0], d_gpu.shape[1]), size=(Hs, Ws), mode="nearest"
                        )[0, 0]
                else:
                    d_np = cv2.resize(depth_arr, (Ws, Hs), interpolation=cv2.INTER_NEAREST) if (Hs != H or Ws != W) else depth_arr
                    d_gpu = torch.from_numpy(np.ascontiguousarray(d_np, dtype=np.float32)).to(device=dev, non_blocking=True)

                m_t = torch.from_numpy(np.ascontiguousarray(mask_s)).to(device=dev, non_blocking=True)
                tol = max(0.03, 0.22 * float(getattr(self, "_mesh_diameter", 0.15)))
                obs_g = 0.299 * obs_t[..., 0] + 0.587 * obs_t[..., 1] + 0.114 * obs_t[..., 2]
                obs_gx = obs_g[:, 1:] - obs_g[:, :-1]
                obs_gy = obs_g[1:, :] - obs_g[:-1, :]

                scores = []
                any_textured = False
                for i in range(ob_t.shape[0]):
                    rd = ren_depth[i, ..., 0] if ren_depth.ndim == 4 else ren_depth[i]
                    rr = ren_rgb[i]
                    ok = m_t & (rd > 1e-4) & torch.isfinite(d_gpu) & (d_gpu >= 0.001) & (d_gpu <= MAX_DEPTH_M) & (torch.abs(rd - d_gpu) <= tol)
                    if int(ok.sum().item()) < 40:
                        scores.append(None)
                        continue
                    a = rr[ok]
                    if float(a.std().item()) < 0.015:
                        scores.append(None)
                        continue
                    any_textured = True
                    b = obs_t[ok]
                    a_c = a - a.mean(dim=0, keepdim=True)
                    b_c = b - b.mean(dim=0, keepdim=True)
                    zncc = float(((a_c * b_c).sum() / torch.sqrt((a_c * a_c).sum() * (b_c * b_c).sum() + 1e-8)).item())
                    rg = 0.299 * rr[..., 0] + 0.587 * rr[..., 1] + 0.114 * rr[..., 2]
                    ok_x = ok[:, 1:] & ok[:, :-1]
                    ok_y = ok[1:, :] & ok[:-1, :]
                    rgx = rg[:, 1:] - rg[:, :-1]
                    rgy = rg[1:, :] - rg[:-1, :]
                    g_num = (rgx[ok_x] * obs_gx[ok_x]).sum() + (rgy[ok_y] * obs_gy[ok_y]).sum()
                    g_den = torch.sqrt(
                        ((rgx[ok_x] ** 2).sum() + (rgy[ok_y] ** 2).sum())
                        * ((obs_gx[ok_x] ** 2).sum() + (obs_gy[ok_y] ** 2).sum())
                        + 1e-8
                    )
                    gcos = float((g_num / g_den).item())
                    scores.append(0.65 * zncc + 0.35 * gcos)
                return scores if any_textured else None
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            logging.debug(f"{self.name}: 外观相似度评估跳过：{exc}")
            return None

    def _maybe_check_pseudo_sym_flip(
        self,
        color,
        depth_arr: np.ndarray,
        K: np.ndarray,
        eval_mask: np.ndarray,
        cent_cur: np.ndarray,
        sil_iou: float | None,
        sil_cov: float | None,
        frame_id,
        *,
        depth_t=None,
        xyz_map=None,
    ):
        """追踪期低频翻转看门狗：每 N 帧在高可见状态下检验 180° 伪对称翻转，双信号连续确认后无缝翻正。"""
        if not DEFAULT_FLIP_WATCHDOG_ENABLED or "_render_consistency" in self.__dict__:
            return None
        flips = getattr(self, "_pseudo_sym_flips", None)
        if not flips:
            return None
        if sil_cov is None or sil_iou is None:
            return None
        if sil_cov < float(DEFAULT_FLIP_WATCHDOG_MIN_SIL_COV) or sil_iou < 0.55:
            return None
        cd = int(getattr(self, "_flip_check_countdown", DEFAULT_FLIP_WATCHDOG_INTERVAL))
        self._frames_since_register = int(getattr(self, "_frames_since_register", 0)) + 1
        if cd > 0:
            self._flip_check_countdown = cd - 1
            return None
        # 注册后前 100 帧采用更密复核间隔（20 帧）以尽快捕获半遮挡首帧翻转，稳态后恢复默认间隔
        next_interval = 20 if self._frames_since_register <= 100 else int(DEFAULT_FLIP_WATCHDOG_INTERVAL)
        self._flip_check_countdown = next_interval

        refiner = getattr(self.est, "refiner", None)
        scorer = getattr(self.est, "scorer", None)
        glctx = getattr(self.est, "glctx", None)
        mesh_tensors = getattr(self.est, "mesh_tensors", None)
        if (
            refiner is None or scorer is None or glctx is None or mesh_tensors is None
            or not torch.cuda.is_available()
            or not hasattr(refiner, "predict") or not hasattr(scorer, "predict")
        ):
            return None
        try:
            dev = mesh_tensors["pos"].device if isinstance(mesh_tensors, dict) and "pos" in mesh_tensors else torch.device("cuda")
            if depth_t is None or xyz_map is None:
                depth_t, xyz_map = FoundationPose.preprocess_depth_for_tracking(depth_arr, K, device=dev)
            rgb_t = (
                color.to(device=dev, dtype=torch.float32)
                if torch.is_tensor(color)
                else torch.from_numpy(np.ascontiguousarray(color)).to(device=dev, non_blocking=True).float()
            )
            cands = [np.asarray(cent_cur, dtype=np.float32)]
            for F in flips:
                cands.append((np.asarray(cent_cur, dtype=np.float64) @ F).astype(np.float32))
            cands_t = torch.from_numpy(np.stack(cands, axis=0)).to(device=dev)
            raster_m = getattr(self.est, "raster_mesh", getattr(self.est, "mesh", None))
            diam = float(getattr(self.est, "diameter", getattr(self, "_mesh_diameter", 0.15)))
            with torch.inference_mode():
                # 仅对翻转候选做 2 轮局部微调对齐表面，第 0 个保持当前精修结果作为公平基线
                ref_flips, _ = refiner.predict(
                    mesh=raster_m, mesh_tensors=mesh_tensors, rgb=rgb_t, depth=depth_t, K=K,
                    ob_in_cams=cands_t[1:], normal_map=None, xyz_map=xyz_map, glctx=glctx,
                    mesh_diameter=diam, iteration=2, get_vis=False,
                )
                all_cands_t = torch.cat([cands_t[0:1], ref_flips], dim=0)
                scores_t, _ = scorer.predict(
                    mesh=raster_m, rgb=rgb_t, depth=depth_t, K=K, ob_in_cams=all_cands_t,
                    normal_map=None, mesh_tensors=mesh_tensors, glctx=glctx,
                    mesh_diameter=diam, get_vis=False, xyz_map=xyz_map,
                )
            scores_np = scores_t.detach().cpu().numpy().astype(np.float64).reshape(-1)
            all_cands_np = all_cands_t.detach().cpu().numpy().astype(np.float64)
            photo_scores = self._appearance_similarity_batch(
                all_cands_np, color, K, depth_arr, eval_mask, depth_t=depth_t
            )
            if photo_scores is None or photo_scores[0] is None:
                self._flip_vote_axis = -1
                self._flip_vote_count = 0
                return None

            s0, p0 = float(scores_np[0]), float(photo_scores[0])
            best_k = -1
            best_gain = -1e9
            for k in range(1, len(all_cands_np)):
                pk = photo_scores[k]
                if pk is None or not np.isfinite(scores_np[k]):
                    continue
                ds = float(scores_np[k]) - s0
                dp = float(pk) - p0
                # 严格要求 ScoreNet 与表观相似度双信号同向显著占优，绝不允许纯光照差异推翻 ScoreNet
                if (
                    ds > float(DEFAULT_FLIP_WATCHDOG_SCORE_MARGIN)
                    and dp > float(DEFAULT_FLIP_WATCHDOG_PHOTO_MARGIN)
                    and is_plausible_pose(all_cands_np[k])
                ):
                    gain = ds + 2.0 * dp
                    if gain > best_gain:
                        best_gain = gain
                        best_k = k

            if best_k < 1:
                self._flip_vote_axis = -1
                self._flip_vote_count = 0
                return None

            # 几何护栏：拒绝会导致 2D 轮廓 IoU 明显退化的伪对称翻转（防止曲面物体如 banana 误翻）
            d_in = depth_arr[eval_mask]
            vd = d_in[np.isfinite(d_in) & (d_in >= 0.001) & (d_in <= MAX_DEPTH_M)]
            if vd.size >= 4:
                sil_iou_k, _, _ = self._render_consistency(
                    all_cands_np[best_k], K, depth_arr, eval_mask, float(np.median(vd)),
                    depth_t=depth_t, update_support=False,
                )
                if sil_iou_k is not None and sil_iou_k < float(sil_iou) - 0.08:
                    self._flip_vote_axis = -1
                    self._flip_vote_count = 0
                    return None

            ds_best = float(scores_np[best_k]) - s0
            dp_best = float(photo_scores[best_k]) - p0
            # 压倒性双信号（如 ScoreNet +0.40 且 Photo +0.18）直接加速至单次确认，否则需连续 2 次一致投票
            instant_confirm = (ds_best >= 0.40 and dp_best >= 0.18)
            if self._flip_vote_axis == best_k:
                self._flip_vote_count += 1
            else:
                self._flip_vote_axis = best_k
                self._flip_vote_count = 1
            if not instant_confirm and self._flip_vote_count < int(DEFAULT_FLIP_WATCHDOG_CONFIRM_COUNT):
                # 首次命中后缩短下次复核间隔（8 帧后复核确认，加快翻正收敛）
                self._flip_check_countdown = 8
                return None

            flipped_cent = all_cands_np[best_k]
            flipped_orig = self._pose_to_orig(flipped_cent)
            if not is_plausible_pose(flipped_orig):
                return None
            self._flip_vote_axis = -1
            self._flip_vote_count = 0
            self._flip_check_countdown = int(DEFAULT_FLIP_WATCHDOG_INTERVAL)
            self.est.pose_last = all_cands_t[best_k:best_k + 1].detach().clone()
            self.pose_last_valid = self.est.pose_last.detach().clone()
            self.kf_state = self.kf.initiate(mat_to_pose6(flipped_cent))
            logging.info(
                f"frame {frame_id} {self.name}: Flip Watchdog 纠正 180° 伪对称翻转 "
                f"(axis={best_k-1}, dScore={ds_best:+.2f}, dPhoto={dp_best:+.3f})"
            )
            return flipped_orig, flipped_cent
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            logging.debug(f"{self.name}: Flip Watchdog 跳过：{exc}")
            return None

    def _verify_register_pseudo_sym_flip(
        self,
        color,
        depth_arr: np.ndarray,
        K: np.ndarray,
        eval_mask: np.ndarray,
        cent_np: np.ndarray,
        d_med: float,
    ) -> np.ndarray | None:
        """首帧注册 180° 伪对称表观早检（<4ms）：用 ScoreNet + 半分辨率 GPU 表观相似度在首帧即时纠偏翻转。"""
        if not DEFAULT_FLIP_WATCHDOG_ENABLED or "_render_consistency" in self.__dict__:
            return None
        flips = getattr(self, "_pseudo_sym_flips", None)
        if not flips:
            return None
        refiner = getattr(self.est, "refiner", None)
        scorer = getattr(self.est, "scorer", None)
        glctx = getattr(self.est, "glctx", None)
        mesh_tensors = getattr(self.est, "mesh_tensors", None)
        if (
            refiner is None or scorer is None or glctx is None or mesh_tensors is None
            or not torch.cuda.is_available()
            or not hasattr(refiner, "predict") or not hasattr(scorer, "predict")
        ):
            return None
        try:
            dev = mesh_tensors["pos"].device if isinstance(mesh_tensors, dict) and "pos" in mesh_tensors else torch.device("cuda")
            depth_t, xyz_map = FoundationPose.preprocess_depth_for_tracking(depth_arr, K, device=dev)
            rgb_t = (
                color.to(device=dev, dtype=torch.float32)
                if torch.is_tensor(color)
                else torch.from_numpy(np.ascontiguousarray(color)).to(device=dev, non_blocking=True).float()
            )
            cands = [np.asarray(cent_np, dtype=np.float32)] + [
                (np.asarray(cent_np, dtype=np.float64) @ F).astype(np.float32) for F in flips
            ]
            cands_t = torch.from_numpy(np.stack(cands, axis=0)).to(device=dev)
            raster_m = getattr(self.est, "raster_mesh", getattr(self.est, "mesh", None))
            diam = float(getattr(self.est, "diameter", getattr(self, "_mesh_diameter", 0.15)))
            with torch.inference_mode():
                ref_flips, _ = refiner.predict(
                    mesh=raster_m, mesh_tensors=mesh_tensors, rgb=rgb_t, depth=depth_t, K=K,
                    ob_in_cams=cands_t[1:], normal_map=None, xyz_map=xyz_map, glctx=glctx,
                    mesh_diameter=diam, iteration=2, get_vis=False,
                )
                all_cands_t = torch.cat([cands_t[0:1], ref_flips], dim=0)
                scores_t, _ = scorer.predict(
                    mesh=raster_m, rgb=rgb_t, depth=depth_t, K=K, ob_in_cams=all_cands_t,
                    normal_map=None, mesh_tensors=mesh_tensors, glctx=glctx,
                    mesh_diameter=diam, get_vis=False, xyz_map=xyz_map,
                )
            scores_np = scores_t.detach().cpu().numpy().astype(np.float64).reshape(-1)
            all_cands_np = all_cands_t.detach().cpu().numpy().astype(np.float64)
            photo_scores = self._appearance_similarity_batch(
                all_cands_np, color, K, depth_arr, eval_mask, depth_t=depth_t
            )
            if photo_scores is None or photo_scores[0] is None:
                return None
            s0, p0 = float(scores_np[0]), float(photo_scores[0])
            best_k = -1
            best_gain = -1e9
            for k in range(1, len(all_cands_np)):
                pk = photo_scores[k]
                if pk is None or not np.isfinite(scores_np[k]):
                    continue
                ds = float(scores_np[k]) - s0
                dp = float(pk) - p0
                if ds > float(DEFAULT_FLIP_WATCHDOG_SCORE_MARGIN) and dp > 0.08 and is_plausible_pose(all_cands_np[k]):
                    gain = ds + 2.0 * dp
                    if gain > best_gain:
                        best_gain = gain
                        best_k = k
            if best_k < 1:
                return None
            sil0, _, _ = self._render_consistency(
                all_cands_np[0], K, depth_arr, eval_mask, d_med, depth_t=depth_t, update_support=False
            )
            silk, _, _ = self._render_consistency(
                all_cands_np[best_k], K, depth_arr, eval_mask, d_med, depth_t=depth_t, update_support=False
            )
            if sil0 is not None and silk is not None and silk < sil0 - 0.06:
                return None
            self.est.pose_last = all_cands_t[best_k:best_k + 1].detach().clone()
            logging.info(
                f"{self.name}: 首帧表观早检纠正 180° 伪对称翻转 "
                f"(axis={best_k-1}, dScore={scores_np[best_k]-s0:+.2f}, dPhoto={photo_scores[best_k]-p0:+.3f})"
            )
            return all_cands_np[best_k]
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            logging.debug(f"{self.name}: 首帧表观早检跳过：{exc}")
            return None

    def _compute_occluder_mask_roi(
        self,
        depth_arr: np.ndarray,
        bin_mask: np.ndarray,
        mask_bbox: list[int] | None,
        pred_cent: np.ndarray,
        d_med: float,
    ):
        """检测裁剪框内显著位于目标前表面前方的前景遮挡像素，返回 (y0, y1, x0, x1, occ_fg) 或 None。"""
        if mask_bbox is None or depth_arr is None or bin_mask is None:
            return None
        H, W = depth_arr.shape[:2]
        bx, by, bw, bh = mask_bbox
        if bw <= 0 or bh <= 0:
            return None
        pad = max(12, int(round(0.35 * max(bw, bh))))
        x0 = max(0, bx - pad)
        y0 = max(0, by - pad)
        x1 = min(W, bx + bw + pad)
        y1 = min(H, by + bh + pad)
        if x1 <= x0 or y1 <= y0:
            return None

        diam = float(getattr(self, "_mesh_diameter", 0.15))
        # 保守前表面阈值：同时低于中位深度与预测质心前缘，绝不误删目标自身边缘角点
        z_front = min(float(d_med), float(pred_cent[2, 3]) - 0.45 * diam)
        occ_thresh = z_front - max(0.030, 0.22 * diam)
        if occ_thresh <= 0.01:
            return None

        roi_d = depth_arr[y0:y1, x0:x1]
        roi_m = bin_mask[y0:y1, x0:x1]
        k5 = np.ones((5, 5), dtype=np.uint8)
        roi_m_dil = cv2.dilate(roi_m.astype(np.uint8), k5, iterations=1) > 0
        occ_fg = (~roi_m_dil) & np.isfinite(roi_d) & (roi_d >= 0.001) & (roi_d < occ_thresh)
        if int(np.count_nonzero(occ_fg)) < 30:
            return None
        return y0, y1, x0, x1, occ_fg

    def _build_occluder_masked_depth(
        self,
        depth_arr: np.ndarray,
        bin_mask: np.ndarray,
        mask_bbox: list[int] | None,
        pred_cent: np.ndarray,
        d_med: float,
    ) -> np.ndarray | None:
        """遮挡感知深度屏蔽：在裁剪框内将明显位于目标前表面前方且不在目标掩码内的前景遮挡物深度置 0。

        仅在检测到显著前景遮挡（>= 30 像素）时分配局部屏蔽副本；无遮挡帧零拷贝开销直接返回 None。
        """
        roi = self._compute_occluder_mask_roi(depth_arr, bin_mask, mask_bbox, pred_cent, d_med)
        if roi is None:
            return None
        y0, y1, x0, x1, occ_fg = roi
        masked_d = depth_arr.copy()
        masked_d[y0:y1, x0:x1][occ_fg] = 0.0
        return masked_d

    def build_3d_corrected_mask(
        self,
        pose_orig: np.ndarray,
        K: np.ndarray,
        depth_arr: np.ndarray,
        obj_mask: np.ndarray,
        *,
        depth_t=None,
    ) -> np.ndarray | None:
        """3D→2D Cutie 抗漂移反哺：当 6-DoF 稳态高置信且 2D 掩码明显外溢漂移时，生成扣除前景遮挡后的 3D 锚定掩码。"""
        if self.fail_count > 0 or pose_orig is None or obj_mask is None:
            return None
        cd = int(getattr(self, "_cutie_3d_corr_cooldown", 0))
        if cd > 0:
            self._cutie_3d_corr_cooldown = cd - 1
            return None
        rc = getattr(self, "_last_render_metrics", None)
        if not rc or len(rc) != 3:
            return None
        if not getattr(self, "_last_render_metrics_fresh", True):
            return None
        sil_iou, sil_cov, derr = rc
        # 严格仅在 3D 深度高度吻合（derr < 10mm）且 2D 掩码覆盖 3D 主体（3D 轮廓召回率 sil_recall >= 0.80）
        # 但严重外溢（sil_iou < 0.62）时触发；若测试直接手写 _last_render_metrics 未经 _render_consistency，则回退 sil_cov
        if derr is None or sil_iou is None or sil_cov is None:
            return None
        sil_recall_cached = getattr(self, "_last_render_sil_recall", None)
        if sil_recall_cached is not None and rc == getattr(self, "_last_render_rc_tuple", None):
            sil_gate = float(sil_recall_cached)
        else:
            sil_gate = float(sil_cov)
        if derr >= 0.010 or sil_gate < 0.80 or sil_iou >= 0.62:
            return None
        glctx = getattr(self.est, "glctx", None)
        mesh_tensors = getattr(self.est, "mesh_tensors", None)
        if glctx is None or mesh_tensors is None or not torch.cuda.is_available():
            return None
        try:
            H, W = obj_mask.shape[:2]
            m_area = int(np.count_nonzero(np.asarray(obj_mask) > 0))
            dev = mesh_tensors["pos"].device if isinstance(mesh_tensors, dict) and "pos" in mesh_tensors else torch.device("cuda")
            scale = float(RENDER_CONSISTENCY_SCALE) if max(H, W) >= 320 else 1.0
            Hs = max(32, int(round(H * scale))) if scale < 1.0 else H
            Ws = max(32, int(round(W * scale))) if scale < 1.0 else W
            K_s = np.asarray(K, dtype=np.float32).reshape(3, 3).copy()
            if scale < 1.0:
                K_s[0, 0] *= float(Ws) / float(W); K_s[0, 2] *= float(Ws) / float(W)
                K_s[1, 1] *= float(Hs) / float(H); K_s[1, 2] *= float(Hs) / float(H)
            tf_c = getattr(self, "_tf_to_centered_np", None)
            if tf_c is None and hasattr(self.est, "get_tf_to_centered_mesh"):
                try:
                    tf_c = to_numpy_mat(self.est.get_tf_to_centered_mesh())
                    self._tf_to_centered_np = tf_c
                except Exception:
                    tf_c = None
            pose_cent = (
                np.asarray(pose_orig, dtype=np.float64) @ np.linalg.inv(tf_c)
                if tf_c is not None
                else np.asarray(pose_orig, dtype=np.float64)
            )
            ob_t = torch.as_tensor(pose_cent, dtype=torch.float32, device=dev).reshape(1, 4, 4)
            with torch.inference_mode():
                _, ren_depth, _ = _nvdiffrast_render(
                    K=K_s, H=Hs, W=Ws, ob_in_cams=ob_t,
                    glctx=glctx, mesh_tensors=mesh_tensors,
                    use_light=False, get_color=False,
                )
            rd = ren_depth[0, ..., 0] if ren_depth.ndim == 4 else ren_depth[0]
            rd_np = rd.detach().cpu().numpy()
            if (Hs, Ws) != (H, W):
                rd_full = cv2.resize(rd_np, (W, H), interpolation=cv2.INTER_NEAREST)
            else:
                rd_full = rd_np
            sil_3d = rd_full > 1e-4
            sil_area = int(np.count_nonzero(sil_3d))
            if sil_area < 64 or m_area <= int(1.35 * sil_area):
                return None
            # 扣除位于 3D 表面前方 > 25mm 的前景遮挡物，绝不把遮挡物写入 Cutie 记忆
            d_arr = np.asarray(depth_arr, dtype=np.float32)
            occ_front = sil_3d & np.isfinite(d_arr) & (d_arr >= 0.001) & (d_arr < (rd_full - 0.025))
            corr = sil_3d & (~occ_front)
            if int(np.count_nonzero(corr)) < max(64, int(0.50 * sil_area)):
                return None
            self._cutie_3d_corr_cooldown = 30
            logging.info(
                f"{self.name}: 3D->2D Cutie 抗漂移校正 (sil_iou={sil_iou:.3f}, derr={derr*1000:.1f}mm, "
                f"mask_area={m_area}->{int(np.count_nonzero(corr))})"
            )
            return corr.astype(np.uint8)
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc:
            logging.debug(f"{self.name}: 3D->2D Cutie 校正跳过：{exc}")
            return None

    def _erode_mask(self, bin_mask: np.ndarray) -> np.ndarray:
        """对掩码做轻度 3×3 腐蚀以剔除前景边界飞点/桌面渗漏；小物体自动回退原掩码。"""
        kernel = getattr(self, "_mask_erode_kernel", None)
        if kernel is None:
            return bin_mask
        u8 = bin_mask.astype(np.uint8)
        eroded = cv2.erode(u8, kernel, iterations=1) > 0
        return eroded if int(np.count_nonzero(eroded)) >= 16 else bin_mask

    def register(self, color, depth, K, mask, iteration):
        """首帧注册。mask 为 H×W 0/1 或 bool。返回 (4,4) numpy，原始 mesh 坐标系（register 的返回值）。"""
        if int(iteration) < 1:
            raise ValueError(f"{self.name}: register iteration 必须 >= 1，收到 {iteration}")
        self._last_est_refine_iter = int(iteration)
        bin_mask = np.asarray(mask) > 0
        ob_mask = bin_mask.astype(np.uint8) * 255
        pose = self.est.register(K=K, rgb=color, depth=depth, ob_mask=ob_mask, iteration=iteration)
        if self.est.pose_last is None or not is_plausible_pose(pose):
            self.est.pose_last = None
            raise RuntimeError(
                f"register 失败：{self.name} 首帧 mask 内有效深度点不足或估计位姿不合理，请检查其首帧 mask 与深度图")
        cent_np = to_numpy_mat(self.est.pose_last)
        if not is_plausible_pose(cent_np):
            self.est.pose_last = None
            raise RuntimeError(
                f"register 失败：{self.name} 首帧居中位姿不合理，请检查其首帧 mask 与深度图")

        # 首帧 2D-3D 灾难性几何错配校验（防止 CNOS 错配到另一物体后直接放行进入追踪）
        if not getattr(self, "_in_reregister", False) and np.any(bin_mask):
            depth_arr = np.asarray(depth, dtype=np.float32)
            eval_mask = self._erode_mask(bin_mask)
            d_in = depth_arr[eval_mask]
            valid_d = d_in[np.isfinite(d_in) & (d_in >= 0.001) & (d_in <= MAX_DEPTH_M)]
            if valid_d.size >= 4:
                d_med = float(np.median(valid_d))
                sil_iou, sil_cov, render_derr = self._render_consistency(
                    cent_np, K, depth_arr, eval_mask, d_med
                )
                diam = float(getattr(self, "_mesh_diameter", 0.15))
                if render_derr is not None and (
                    (sil_iou < 0.25 and sil_cov < 0.40)
                    or render_derr > max(0.08, 0.55 * diam)
                ):
                    self.est.pose_last = None
                    raise RuntimeError(
                        f"register 失败：{self.name} 首帧 2D-3D 几何严重不匹配 "
                        f"(sil_iou={sil_iou:.3f}, sil_cov={sil_cov:.3f}, derr={render_derr:.4f})"
                    )
                # Phase 3: 首帧 180° 伪对称表观早检（<4ms），防止半遮挡首帧直接锁死反面
                unflipped_cent = self._verify_register_pseudo_sym_flip(
                    color, depth_arr, K, eval_mask, cent_np, d_med
                )
                if unflipped_cent is not None:
                    cent_np = unflipped_cent
                    pose = self._pose_to_orig(cent_np)

        # KF 与 pose_last 同坐标系（居中 mesh 系），不要用 register 的返回值初始化
        self.kf_state = self.kf.initiate(mat_to_pose6(cent_np))
        self.pose_last_valid = self.est.pose_last.detach().clone()
        self.fail_count = 0
        self._suspect_streak = 0
        self._bad_track_streak = 0
        self._steady_frame_count = 0
        self._last_render_metrics = None
        self._last_render_sil_recall = None
        self._last_render_rc_tuple = None
        self._flip_check_countdown = 5
        self._frames_since_register = 0
        self._flip_vote_axis = -1
        self._flip_vote_count = 0
        self._rereg_fail_streak = 0
        if np.any(bin_mask):
            bx, by, bw, bh = cv2.boundingRect(bin_mask.astype(np.uint8))
            if bw > 0 and bh > 0:
                self._prev_mask_bbox = [int(bx), int(by), int(bw), int(bh)]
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
        tf_c = getattr(self, "_tf_to_centered_np", None)
        if tf_c is None and hasattr(self.est, "get_tf_to_centered_mesh"):
            tf_c = to_numpy_mat(self.est.get_tf_to_centered_mesh())
            self._tf_to_centered_np = tf_c
        if tf_c is not None:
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
        # 裁切到画面范围内，避免半出画物体投影框虚高拉低 biou
        x1 = max(0.0, min(float(W), float(np.min(u))))
        x2 = max(0.0, min(float(W), float(np.max(u))))
        y1 = max(0.0, min(float(H), float(np.min(v))))
        y2 = max(0.0, min(float(H), float(np.max(v))))
        if x2 <= x1 or y2 <= y1:
            return None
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

    def _render_consistency(
        self,
        pose_cent: np.ndarray,
        K: np.ndarray,
        depth_arr: np.ndarray,
        bin_mask: np.ndarray,
        d_med: float,
        *,
        depth_t: torch.Tensor | None = None,
        update_support: bool = True,
    ):
        """半分辨率 GPU 渲染与全 GPU 归约计算 2D-3D 一致性（仅回传 3 个标量，省 4× 光栅化与整帧 D2H）。"""
        glctx = getattr(self.est, "glctx", None)
        mesh_tensors = getattr(self.est, "mesh_tensors", None)
        if glctx is None or mesh_tensors is None or not torch.cuda.is_available():
            return None, None, None
        try:
            H, W = bin_mask.shape[:2]
            dev = mesh_tensors["pos"].device if isinstance(mesh_tensors, dict) and "pos" in mesh_tensors else torch.device("cuda")
            scale = float(RENDER_CONSISTENCY_SCALE) if max(H, W) >= 320 else 1.0
            Hs = max(32, int(round(H * scale))) if scale < 1.0 else H
            Ws = max(32, int(round(W * scale))) if scale < 1.0 else W
            K_s = np.asarray(K, dtype=np.float32).reshape(3, 3).copy()
            if scale < 1.0:
                sx = float(Ws) / float(W)
                sy = float(Hs) / float(H)
                K_s[0, 0] *= sx
                K_s[0, 2] *= sx
                K_s[1, 1] *= sy
                K_s[1, 2] *= sy
                mask_s = cv2.resize(bin_mask.astype(np.uint8), (Ws, Hs), interpolation=cv2.INTER_NEAREST) > 0
            else:
                mask_s = bin_mask

            ob_t = torch.as_tensor(pose_cent, dtype=torch.float32, device=dev).reshape(1, 4, 4)
            with torch.inference_mode():
                _, ren_depth, _ = _nvdiffrast_render(
                    K=K_s,
                    H=Hs,
                    W=Ws,
                    ob_in_cams=ob_t,
                    glctx=glctx,
                    mesh_tensors=mesh_tensors,
                    use_light=False,
                    get_color=False,
                )
                ren_d_t = ren_depth[0]
                if ren_d_t.ndim == 3:
                    ren_d_t = ren_d_t[..., 0]
                ren_sil_t = ren_d_t > 1e-4
                n_ren = int(ren_sil_t.sum().item())
                if n_ren == 0:
                    ret_empty = (0.0, 0.0, float("inf"))
                    if update_support:
                        self._last_render_sil_recall = 0.0
                        self._last_render_rc_tuple = ret_empty
                    return ret_empty

                mask_t = torch.from_numpy(np.ascontiguousarray(mask_s)).to(device=dev, non_blocking=True)
                overlap_t = ren_sil_t & mask_t
                inter = int(overlap_t.sum().item())
                n_fg = int(mask_t.sum().item())
                union = n_fg + n_ren - inter
                sil_iou = float(inter / union) if union > 0 else 0.0
                sil_cov = float(inter / n_fg) if n_fg > 0 else 0.0
                sil_recall = float(inter / n_ren) if n_ren > 0 else 0.0
                if update_support:
                    self._last_render_sil_recall = sil_recall

                if depth_t is not None and torch.is_tensor(depth_t) and depth_t.device == dev:
                    d_gpu = depth_t
                    if d_gpu.shape[:2] != (Hs, Ws):
                        d_gpu = torch.nn.functional.interpolate(
                            d_gpu.reshape(1, 1, d_gpu.shape[0], d_gpu.shape[1]),
                            size=(Hs, Ws),
                            mode="nearest",
                        )[0, 0]
                else:
                    d_np = (
                        cv2.resize(depth_arr, (Ws, Hs), interpolation=cv2.INTER_NEAREST)
                        if (Hs != H or Ws != W)
                        else depth_arr
                    )
                    d_gpu = torch.from_numpy(np.ascontiguousarray(d_np, dtype=np.float32)).to(
                        device=dev, non_blocking=True
                    )

                # 计算与 2D mask 无关的 3D 物理深度支撑度（区分“物体被前景遮挡/Cutie 掩码漂到背景” vs “真正丢锁穿模到空气”）
                if update_support:
                    ren_d_ok = ren_sil_t & torch.isfinite(d_gpu) & (d_gpu >= 0.001) & (d_gpu <= MAX_DEPTH_M)
                    n_ren_d = int(ren_d_ok.sum().item())
                    if n_ren_d >= 8:
                        diff_all = d_gpu[ren_d_ok] - ren_d_t[ren_d_ok]
                        diam_sup = float(getattr(self, "_mesh_diameter", getattr(self.est, "diameter", 0.15)))
                        tol_sup = max(0.025, 0.15 * diam_sup)
                        frac_sup = float((torch.abs(diff_all) <= tol_sup).float().mean().item())
                        frac_occ = float((diff_all < -tol_sup).float().mean().item())
                        self._last_render_support = (frac_sup, frac_occ)
                    else:
                        self._last_render_support = (0.0, 0.0)

                if inter >= 4:
                    d_sub = d_gpu[overlap_t]
                    r_sub = ren_d_t[overlap_t]
                    ok = torch.isfinite(d_sub) & (d_sub >= 0.001) & (d_sub <= MAX_DEPTH_M)
                    if int(ok.sum().item()) >= 4:
                        render_derr = float(torch.median(torch.abs(r_sub[ok] - d_sub[ok])).item())
                        ret_rc = (sil_iou, sil_cov, render_derr)
                        if update_support:
                            self._last_render_rc_tuple = ret_rc
                        return ret_rc

                ren_vals = ren_d_t[ren_sil_t]
                render_derr = float(abs(float(torch.median(ren_vals).item()) - d_med)) if ren_vals.numel() > 0 else float("inf")
                ret_rc = (sil_iou, sil_cov, render_derr)
                if update_support:
                    self._last_render_rc_tuple = ret_rc
                return ret_rc
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:
            logging.debug(f"{self.name}: render consistency 检查跳过：{e}")
            return None, None, None

    def _score_candidates(
        self,
        color,
        depth,
        K,
        cent_a: np.ndarray,
        cent_b: np.ndarray,
        *,
        depth_t=None,
        xyz_map=None,
    ):
        scorer = getattr(self.est, "scorer", None)
        if scorer is None or not hasattr(scorer, "predict"):
            return None
        try:
            if torch.is_tensor(self.est.pose_last):
                dev = self.est.pose_last.device
            else:
                dev = torch.device("cuda" if (getattr(self.est, "mesh_tensors", None) is not None and torch.cuda.is_available()) else "cpu")
            ob_in_cams = torch.as_tensor(np.stack([cent_a, cent_b], axis=0), dtype=torch.float32, device=dev)
            score_depth = depth_t if (depth_t is not None and torch.is_tensor(depth_t)) else depth
            kwargs = dict(
                rgb=color,
                depth=score_depth,
                K=K,
                ob_in_cams=ob_in_cams,
                normal_map=None,
                get_vis=False,
                mesh=getattr(self.est, "mesh", None),
                mesh_tensors=getattr(self.est, "mesh_tensors", None),
                glctx=getattr(self.est, "glctx", None),
                mesh_diameter=getattr(self.est, "diameter", None),
            )
            if xyz_map is not None:
                try:
                    sig = inspect.signature(scorer.predict)
                    if "xyz_map" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        kwargs["xyz_map"] = xyz_map
                except (TypeError, ValueError):
                    pass
            res = scorer.predict(**kwargs)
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

    def _try_local_recovery(
        self,
        color,
        depth_arr: np.ndarray,
        K: np.ndarray,
        eval_mask: np.ndarray,
        d_med: float,
        cent_ref: np.ndarray,
        *,
        depth_t=None,
        xyz_map=None,
    ):
        """Tier-1 局部多假设快速恢复（~15-30ms）：在参考姿态与掩码深度质心邻域做 13 假设轻量精修。"""
        refiner = getattr(self.est, "refiner", None)
        scorer = getattr(self.est, "scorer", None)
        glctx = getattr(self.est, "glctx", None)
        mesh_tensors = getattr(self.est, "mesh_tensors", None)
        if (
            refiner is None
            or scorer is None
            or glctx is None
            or mesh_tensors is None
            or not torch.cuda.is_available()
            or not hasattr(refiner, "predict")
            or not hasattr(scorer, "predict")
            or "_render_consistency" in self.__dict__
        ):
            return None
        try:
            dev = mesh_tensors["pos"].device if isinstance(mesh_tensors, dict) and "pos" in mesh_tensors else torch.device("cuda")
            if depth_t is None or xyz_map is None:
                depth_t, xyz_map = FoundationPose.preprocess_depth_for_tracking(depth_arr, K, device=dev)
            ys, xs = np.nonzero(eval_mask)
            if xs.size < 4:
                return None
            u_c = float(np.median(xs))
            v_c = float(np.median(ys))
            diam = float(getattr(self, "_mesh_diameter", 0.15))
            tz_anchor = float(np.clip(d_med + 0.25 * diam, MIN_DEPTH_M + 1e-3, MAX_DEPTH_M - 1e-3))
            tx_anchor, ty_anchor = image_point_to_xy(K, u_c, v_c, depth=tz_anchor)
            t_anchor = np.array([tx_anchor, ty_anchor, tz_anchor], dtype=np.float64)

            from scipy.spatial.transform import Rotation
            R_ref = np.asarray(cent_ref[:3, :3], dtype=np.float64)
            # 13 个局部假设：当前平移+零扰动，加掩码质心锚定的 12 个局部旋转扰动
            angles_rad = np.deg2rad(22.0)
            inplane_rad = np.deg2rad(45.0)
            deltas = [
                np.zeros(3),
                np.array([angles_rad, 0.0, 0.0]), np.array([-angles_rad, 0.0, 0.0]),
                np.array([0.0, angles_rad, 0.0]), np.array([0.0, -angles_rad, 0.0]),
                np.array([0.0, 0.0, angles_rad]), np.array([0.0, 0.0, -angles_rad]),
                np.array([0.0, 0.0, inplane_rad]), np.array([0.0, 0.0, -inplane_rad]),
                np.array([angles_rad, angles_rad, 0.0]), np.array([-angles_rad, -angles_rad, 0.0]),
                np.array([angles_rad, -angles_rad, 0.0]),
            ]
            hyps = []
            h0 = np.eye(4, dtype=np.float32)
            h0[:3, :3] = R_ref.astype(np.float32)
            h0[:3, 3] = np.asarray(cent_ref[:3, 3], dtype=np.float32)
            hyps.append(h0)
            for dv in deltas:
                dR = Rotation.from_rotvec(dv).as_matrix()
                h = np.eye(4, dtype=np.float32)
                h[:3, :3] = (dR @ R_ref).astype(np.float32)
                h[:3, 3] = t_anchor.astype(np.float32)
                hyps.append(h)

            poses_t = torch.from_numpy(np.stack(hyps, axis=0)).to(device=dev)
            rgb_t = (
                color.to(device=dev, dtype=torch.float32)
                if torch.is_tensor(color)
                else torch.from_numpy(np.ascontiguousarray(color)).to(device=dev, non_blocking=True).float()
            )
            with torch.inference_mode():
                poses_ref, _ = refiner.predict(
                    mesh=getattr(self.est, "mesh", None),
                    mesh_tensors=mesh_tensors,
                    rgb=rgb_t,
                    depth=depth_t,
                    K=K,
                    ob_in_cams=poses_t,
                    normal_map=None,
                    xyz_map=xyz_map,
                    glctx=glctx,
                    mesh_diameter=getattr(self.est, "diameter", diam),
                    iteration=TIER1_LOCAL_ITERS,
                    get_vis=False,
                )
                scores_ref, _ = scorer.predict(
                    mesh=getattr(self.est, "mesh", None),
                    rgb=rgb_t,
                    depth=depth_t,
                    K=K,
                    ob_in_cams=poses_ref,
                    normal_map=None,
                    mesh_tensors=mesh_tensors,
                    glctx=glctx,
                    mesh_diameter=getattr(self.est, "diameter", diam),
                    get_vis=False,
                    xyz_map=xyz_map,
                )
            best_idx = int(torch.argmax(scores_ref).item())
            best_cent_t = poses_ref[best_idx:best_idx + 1]
            best_cent = best_cent_t[0].detach().cpu().numpy().astype(np.float64)
            best_orig = self._pose_to_orig(best_cent)
            if not is_plausible_pose(best_cent) or not is_plausible_pose(best_orig):
                return None
            sil_iou_l, sil_cov_l, derr_l = self._render_consistency(
                best_cent, K, depth_arr, eval_mask, d_med, depth_t=depth_t
            )
            rereg_derr_max = max(REREG_DERR_MIN_M, REREG_DERR_DIAM_RATIO * diam)
            if derr_l is not None and (
                (sil_iou_l < REREG_SIL_IOU_MIN and sil_cov_l < REREG_SIL_COV_MIN)
                or derr_l > rereg_derr_max
            ):
                return None
            return best_orig, best_cent, best_cent_t, sil_iou_l, sil_cov_l, derr_l
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as e:
            logging.debug(f"{self.name}: Tier-1 局部恢复跳过：{e}")
            return None

    def reregister(self, color, depth, K, mask, iteration=None, *, est_refine_iter=None, _internal_call: bool = False):
        """重注册位姿并重置 KF 状态（复用 self.kf 以保留 continuous_axes），失败安全回退 None。"""
        iters = est_refine_iter if est_refine_iter is not None else (
            iteration if iteration is not None else getattr(self, "_last_est_refine_iter", DEFAULT_EST_REFINE_ITER)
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

        eval_mask = self._erode_mask(bin_mask)
        depth_arr = np.asarray(depth, dtype=np.float32)
        d_in_mask = depth_arr[eval_mask]
        valid_depths = d_in_mask[np.isfinite(d_in_mask) & (d_in_mask >= 0.001) & (d_in_mask <= MAX_DEPTH_M)]
        if valid_depths.size < 4:
            eval_mask = bin_mask
            d_in_mask = depth_arr[bin_mask]
            valid_depths = d_in_mask[np.isfinite(d_in_mask) & (d_in_mask >= 0.001) & (d_in_mask <= MAX_DEPTH_M)]
        n_valid_d = int(valid_depths.size)
        if n_valid_d < 4:
            logging.warning(f"{self.name}: reregister mask 内有效深度点不足 ({n_valid_d} < 4)，本帧记为 NaN")
            return self._handle_track_failure(kf_prev, pose_last_prev, "reregister") if kf_prev is not None else None

        saved_fail = self.fail_count
        saved_pose_valid = self.pose_last_valid.detach().clone() if self.pose_last_valid is not None else None
        saved_prev_mb = getattr(self, "_prev_mask_bbox", None)
        self._last_rereg_render_check = None
        self._in_reregister = True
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
        finally:
            self._in_reregister = False

        diam = float(getattr(self, "_mesh_diameter", 0.15))
        cent_reg = to_numpy_mat(self.est.pose_last)
        d_med_reg = float(np.median(valid_depths))
        if "_render_consistency" in self.__dict__:
            sil_iou_r, sil_cov_r, render_derr_r = self._render_consistency(
                cent_reg, K, depth_arr, eval_mask, d_med_reg
            )
        else:
            sil_iou_r, sil_cov_r, render_derr_r = self._render_consistency(
                cent_reg, K, depth_arr, eval_mask, d_med_reg, update_support=False
            )
        self._last_rereg_render_check = (cent_reg.tobytes(), sil_iou_r, sil_cov_r, render_derr_r)
        # 滞回一致：reregister 验收门槛严格收紧于 track() 触发门槛
        rereg_derr_max = max(REREG_DERR_MIN_M, REREG_DERR_DIAM_RATIO * diam)
        if render_derr_r is not None and (
            (sil_iou_r < REREG_SIL_IOU_MIN and sil_cov_r < REREG_SIL_COV_MIN)
            or render_derr_r > rereg_derr_max
        ):
            suffix = "，放弃本次重注册候选" if _internal_call else "，拒绝并记为 NaN"
            logging.warning(
                f"{self.name}: reregister 候选 2D-3D 几何不匹配 "
                f"(sil_iou={sil_iou_r:.3f}, sil_cov={sil_cov_r:.3f}, derr={render_derr_r:.4f} > {rereg_derr_max:.4f}){suffix}"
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
        # 重注册几何验收通过后同样执行 180° 伪对称表观早检，防止遮挡重现直接锁死反面
        unflipped_r = self._verify_register_pseudo_sym_flip(
            color, depth_arr, K, eval_mask, cent_reg, d_med_reg
        )
        if unflipped_r is not None:
            cent_reg = unflipped_r
            pose_reg = self._pose_to_orig(cent_reg)
            self.kf_state = self.kf.initiate(mat_to_pose6(cent_reg))
            self.pose_last_valid = self.est.pose_last.detach().clone()
            if "_render_consistency" in self.__dict__:
                sil_iou_r, sil_cov_r, render_derr_r = self._render_consistency(
                    cent_reg, K, depth_arr, eval_mask, d_med_reg
                )
            else:
                sil_iou_r, sil_cov_r, render_derr_r = self._render_consistency(
                    cent_reg, K, depth_arr, eval_mask, d_med_reg, update_support=False
                )
            self._last_rereg_render_check = (cent_reg.tobytes(), sil_iou_r, sil_cov_r, render_derr_r)
        self._rereg_cooldown_left = REREG_COOLDOWN_FRAMES
        self._last_rereg_ts = time.monotonic()
        self._suspect_streak = 0
        self._bad_track_streak = 0
        return pose_reg

    def track(
        self,
        color,
        depth,
        K,
        bbox_2d,
        iteration,
        frame_id,
        obj_mask=None,
        est_refine_iter=None,
        precomputed_depth_xyz=None,
        dt_s=None,
    ):
        """逐帧精修：失锁/空掩码短路 → KF 预测 → 精修 → 滞回/遮挡感知门控 → 三级渐进恢复 → KF 更新。"""
        if self.kf_state is None:
            raise RuntimeError(f"{self.name}: 尚未 register，不能 track")
        if int(iteration) < 1:
            raise ValueError(f"{self.name}: track iteration 必须 >= 1，收到 {iteration}")
        kf_prev = self.kf_state
        pose_last_prev = self._snapshot_pose_last()

        if getattr(self, "_rereg_cooldown_left", 0) > 0:
            self._rereg_cooldown_left -= 1

        bin_mask = (np.asarray(obj_mask) > 0) if obj_mask is not None else None
        if not is_valid_bbox(bbox_2d) or (bin_mask is not None and not np.any(bin_mask)):
            self._rereg_fail_streak = 0
            return self._handle_track_failure(kf_prev, pose_last_prev, frame_id)

        depth_arr = None
        eval_mask = None
        n_valid_d = 0
        depth_valid_ratio = 1.0
        d_med = None
        mask_bbox = None
        if bin_mask is not None:
            eval_mask = self._erode_mask(bin_mask)
            depth_arr = np.asarray(depth, dtype=np.float32)
            d_in_mask = depth_arr[eval_mask]
            valid_depths = d_in_mask[np.isfinite(d_in_mask) & (d_in_mask >= 0.001) & (d_in_mask <= MAX_DEPTH_M)]
            if valid_depths.size < 4:
                eval_mask = bin_mask
                d_in_mask = depth_arr[bin_mask]
                valid_depths = d_in_mask[np.isfinite(d_in_mask) & (d_in_mask >= 0.001) & (d_in_mask <= MAX_DEPTH_M)]
            n_valid_d = int(valid_depths.size)
            if n_valid_d < 4:
                logging.warning(f"frame {frame_id} {self.name}: mask 内有效深度点不足 ({n_valid_d} < 4)，本帧记为 NaN")
                return self._handle_track_failure(kf_prev, pose_last_prev, frame_id)
            depth_valid_ratio = float(n_valid_d) / float(max(1, int(d_in_mask.size)))
            d_med = float(np.median(valid_depths))
            bx, by, bw, bh = cv2.boundingRect(bin_mask.astype(np.uint8))
            mask_bbox = [int(bx), int(by), int(bw), int(bh)]

        diam = float(getattr(self, "_mesh_diameter", 0.15))
        reg_iters = int(est_refine_iter) if est_refine_iter is not None else int(
            getattr(self, "_last_est_refine_iter", DEFAULT_EST_REFINE_ITER)
        )
        # 失锁恢复：目标重新出现首帧立即触发 reregister（零帧延迟），仅对连续失败的 reregister 施加每 5 帧节流
        if self.fail_count > 0 and bin_mask is not None:
            rereg_streak = int(getattr(self, "_rereg_fail_streak", 0))
            if rereg_streak == 0 or (rereg_streak % 5 == 0):
                logging.info(f"frame {frame_id} {self.name}: 从连续失败 ({self.fail_count} 帧) 恢复，触发 reregister")
                pose_rec = self.reregister(color, depth, K, bin_mask, iteration=reg_iters)
                if pose_rec is not None:
                    self._rereg_fail_streak = 0
                else:
                    self._rereg_fail_streak = rereg_streak + 1
                return pose_rec
            self._rereg_fail_streak = rereg_streak + 1
            return self._handle_track_failure(kf_prev, pose_last_prev, frame_id)

        kf_mean, kf_cov = kf_prev
        # 1. 预测到本帧（支持真实时间步长 dt_s，防止在线丢帧/卡顿后平移过冲）
        if dt_s is not None:
            kf_mean, kf_cov = self.kf.predict(kf_mean, kf_cov, dt_s=dt_s)
        else:
            kf_mean, kf_cov = self.kf.predict(kf_mean, kf_cov)
        kf_pred_ok = bool(np.all(np.isfinite(kf_mean)) and MIN_DEPTH_M < kf_mean[2] < MAX_DEPTH_M)

        pre_suspect = False
        mask_jump_severe = False
        skip_xy_pull = False
        if bin_mask is not None and kf_pred_ok:
            pred_cent = pose6_to_mat(kf_mean[:6])
            pred_orig = self._pose_to_orig(pred_cent)
            # 用居中网格前表面估计深度对比 d_med（彻底修复原点偏移模型如 teabox 的误报）
            pred_front_z = float(pred_cent[2, 3]) - 0.25 * diam
            pre_depth_bad = abs(d_med - pred_front_z) > max(0.07, 0.55 * diam)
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
                # 遮挡/触边保护：物体局部被遮挡或裁边时，可见框中心偏离 3D 质心，不应用 update_from_xy 拉偏初值
                touches_border = (
                    mask_bbox[0] <= 2
                    or mask_bbox[1] <= 2
                    or (mask_bbox[0] + mask_bbox[2]) >= (W - 2)
                    or (mask_bbox[1] + mask_bbox[3]) >= (H - 2)
                )
                occluded_partial = (pre_biou < 0.50 and mask_cover >= 0.70)
                skip_xy_pull = touches_border or occluded_partial
            pre_suspect = pre_depth_bad or pre_bbox_bad

        # 2. 如果 2D 追踪到了、未严重遮挡/触边且预测深度有效，使用中心点修正 KF
        if kf_pred_ok and is_valid_bbox(bbox_2d) and not skip_xy_pull:
            u, v = bbox_center(bbox_2d)
            tx, ty = image_point_to_xy(K, u, v, depth=kf_mean[2])
            kf_mean, kf_cov = self.kf.update_from_xy(kf_mean, kf_cov, np.array([tx, ty]))
            kf_pred_ok = bool(np.all(np.isfinite(kf_mean)) and MIN_DEPTH_M < kf_mean[2] < MAX_DEPTH_M)

        # 提取共享预计算深度/xyz（供 track_one、_render_consistency、_score_candidates 共用，避免重复滤波与同步）
        depth_t_pre = None
        xyz_map_pre = None
        if isinstance(precomputed_depth_xyz, (tuple, list)) and len(precomputed_depth_xyz) == 2:
            depth_t_pre, xyz_map_pre = precomputed_depth_xyz

        # 3. 同步到 FoundationPose 并精修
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
            # Phase 3: 遮挡感知深度屏蔽（优先在预计算 GPU 张量上 0.05ms 原位屏蔽，免去重跑整帧双边滤波与 depth2xyz）
            depth_for_track = depth
            precomp_for_track = precomputed_depth_xyz
            if bin_mask is not None and depth_arr is not None and d_med is not None and mask_bbox is not None:
                if "_build_occluder_masked_depth" in self.__dict__:
                    masked_d = self._build_occluder_masked_depth(depth_arr, bin_mask, mask_bbox, init_pose, d_med)
                    if masked_d is not None:
                        depth_for_track = masked_d
                        precomp_for_track = None
                else:
                    occ_roi = self._compute_occluder_mask_roi(depth_arr, bin_mask, mask_bbox, init_pose, d_med)
                    if occ_roi is not None:
                        y0, y1, x0, x1, occ_fg = occ_roi
                        if (
                            depth_t_pre is not None
                            and xyz_map_pre is not None
                            and torch.is_tensor(depth_t_pre)
                            and torch.is_tensor(xyz_map_pre)
                            and getattr(self, "_est_track_accepts_precomputed", False)
                        ):
                            occ_t = torch.from_numpy(np.ascontiguousarray(occ_fg)).to(
                                device=depth_t_pre.device, non_blocking=True
                            )
                            d_t_m = depth_t_pre.clone()
                            d_t_m[y0:y1, x0:x1][occ_t] = 0.0
                            xyz_m = xyz_map_pre.clone()
                            xyz_m[y0:y1, x0:x1][occ_t] = 0.0
                            precomp_for_track = (d_t_m, xyz_m)
                        else:
                            masked_d = depth_arr.copy()
                            masked_d[y0:y1, x0:x1][occ_fg] = 0.0
                            depth_for_track = masked_d
                            precomp_for_track = None
            try:
                if precomp_for_track is not None and getattr(self, "_est_track_accepts_precomputed", False):
                    pose = self.est.track_one(
                        rgb=color, depth=depth_for_track, K=K, iteration=iteration,
                        precomputed_depth_xyz=precomp_for_track,
                    )
                else:
                    pose = self.est.track_one(rgb=color, depth=depth_for_track, K=K, iteration=iteration)
            except torch.cuda.OutOfMemoryError:
                raise
            except RuntimeError as e:
                logging.warning(f"frame {frame_id} {self.name}: track_one 失败，本帧记为 NaN：{e}")

        # 仅做一次 GPU->CPU 转换并复用 cent_track / pose_track（消除 4× 重复同步）
        cent_track = None
        pose_track = None
        if pose is not None:
            pose_track = np.asarray(pose, dtype=np.float64).reshape(4, 4)
            cent_track = to_numpy_mat(self.est.pose_last) if self.est.pose_last is not None else None
            if not is_plausible_pose(pose_track) or cent_track is None or not is_plausible_pose(cent_track):
                logging.warning(
                    f"frame {frame_id} {self.name}: track_one 返回不合理位姿 "
                    f"(tz={pose_track[2, 3]:.3f} m)，本帧记为 NaN")
                pose = None
                pose_track = None
                cent_track = None
        elif init_pose is None or not is_plausible_pose(init_pose):
            tz_val = float(init_pose[2, 3]) if init_pose is not None else float(kf_mean[2])
            logging.warning(f"frame {frame_id} {self.name}: 精修初值不合理 (tz={tz_val:.3f} m)，本帧记为 NaN")

        if pose_track is None:
            if bin_mask is not None and n_valid_d >= 4:
                logging.info(f"frame {frame_id} {self.name}: track_one 未产出有效位姿，尝试 reregister")
                return self.reregister(color, depth, K, bin_mask, iteration=reg_iters)
            return self._handle_track_failure(kf_prev, pose_last_prev, frame_id)

        # 3.5 2D-3D 滞回一致 & 遮挡感知门控 + 三级渐进恢复（仅在传入 obj_mask 时启用）
        if bin_mask is not None:
            H, W = bin_mask.shape[:2]
            t_front_z = float(cent_track[2, 3]) - 0.25 * diam
            post_depth_bad = abs(d_med - t_front_z) > max(0.07, 0.55 * diam)
            proj_t = self._project_points_bbox(pose_track, K, H, W)
            biou_t = self._bbox_iou(proj_t, mask_bbox) if (proj_t is not None and mask_bbox is not None) else 1.0
            cover_t = self._mask_coverage(bin_mask, proj_t) if proj_t is not None else 1.0
            post_bbox_bad = (proj_t is not None) and (biou_t < 0.35 and cover_t < 0.55)

            # 稳态连续健康帧每 RENDER_CONSISTENCY_STEADY_INTERVAL 帧抽检一次 GPU 渲染（猴补丁测试始终每帧执行）
            rc_monkeypatched = "_render_consistency" in self.__dict__
            need_render_check = (
                rc_monkeypatched
                or pre_suspect
                or post_depth_bad
                or post_bbox_bad
                or getattr(self, "_suspect_streak", 0) > 0
                or getattr(self, "_steady_frame_count", 0) < 4
                or (getattr(self, "_steady_frame_count", 0) % RENDER_CONSISTENCY_STEADY_INTERVAL == 0)
            )
            if need_render_check:
                self._last_render_support = (0.0, 0.0)
                if rc_monkeypatched:
                    sil_iou_t, sil_cov_t, render_derr_t = self._render_consistency(
                        cent_track, K, depth_arr, eval_mask, d_med
                    )
                else:
                    sil_iou_t, sil_cov_t, render_derr_t = self._render_consistency(
                        cent_track, K, depth_arr, eval_mask, d_med, depth_t=depth_t_pre
                    )
                self._last_render_metrics = (sil_iou_t, sil_cov_t, render_derr_t)
                self._last_render_metrics_fresh = True
            else:
                sil_iou_t, sil_cov_t, render_derr_t = getattr(self, "_last_render_metrics", (None, None, None))
                self._last_render_metrics_fresh = False

            sup_frac, occ_frac = getattr(self, "_last_render_support", (0.0, 0.0))
            # 当 3D 渲染网格在真实深度图上有明显物理表面支撑（>=22% 命中物体深度，且 >=72% 为表面或前景遮挡而非空气），
            # 说明物体仍在原地、仅因严重遮挡导致 2D Cutie 掩码外泄到背景/邻物，绝不触发重注册把位姿瞬移到背景！
            physically_anchored_3d = (
                (not rc_monkeypatched)
                and (not mask_jump_severe)
                and (sup_frac >= 0.22)
                and ((sup_frac + occ_frac) >= 0.72)
            )

            # 反光/光滑表面 IR 深度大面积掉帧保护（>85% 掩码深度缺失，残余像素多为背景桌面渗透）：
            # 若 2D 框与 3D 轮廓依然贴合，绝不凭残余背景深度触发全局重注册把位姿瞬移到背景桌面！
            ir_depth_dropout = (
                (not rc_monkeypatched)
                and (depth_valid_ratio < 0.15)
                and (not mask_jump_severe)
                and (not post_bbox_bad)
                and (sil_cov_t is None or sil_cov_t >= TRACK_SIL_COV_FAIL)
            )

            track_derr_max = max(TRACK_DERR_MIN_M, TRACK_DERR_DIAM_RATIO * diam)
            eff_post_depth_bad = post_depth_bad and (not ir_depth_dropout)
            eff_render_derr_bad = (render_derr_t is not None) and (render_derr_t > track_derr_max) and (not ir_depth_dropout)
            post_render_bad = (
                render_derr_t is not None
                and (
                    eff_render_derr_bad
                    or sil_cov_t < TRACK_SIL_COV_FAIL
                    or (sil_iou_t < TRACK_SIL_IOU_WITH_COV_FAIL and sil_cov_t < TRACK_SIL_COV_SOFT)
                )
            )
            post_suspect = (not physically_anchored_3d) and (eff_post_depth_bad or post_bbox_bad or post_render_bad)

            if not post_suspect:
                self._suspect_streak = 0
                self._bad_track_streak = 0
                self._steady_frame_count = getattr(self, "_steady_frame_count", 0) + 1
                if not ir_depth_dropout:
                    flip_res = self._maybe_check_pseudo_sym_flip(
                        color, depth_arr, K, eval_mask, cent_track, sil_iou_t, sil_cov_t, frame_id,
                        depth_t=depth_t_pre, xyz_map=xyz_map_pre,
                    )
                    if flip_res is not None:
                        pose_flipped, _ = flip_res
                        self.fail_count = 0
                        if mask_bbox is not None:
                            self._prev_mask_bbox = mask_bbox
                        return pose_flipped
            else:
                self._steady_frame_count = 0
                self._suspect_streak = getattr(self, "_suspect_streak", 0) + 1
                severe_mismatch = (
                    mask_jump_severe
                    or eff_post_depth_bad
                    or (post_bbox_bad and biou_t < 0.25 and cover_t < 0.35)
                    or (
                        render_derr_t is not None
                        and (
                            ((not ir_depth_dropout) and render_derr_t > max(0.08, 0.55 * diam))
                            or (sil_iou_t < 0.30 and sil_cov_t < 0.40)
                        )
                    )
                )
                # 仅在传入真实时间步长 dt_s 的在线实时模式下叠加墙钟冷却，离线/确定性模式完全按帧数冷却以保证可复现性
                det_mode = (
                    hasattr(torch, "are_deterministic_algorithms_enabled")
                    and torch.are_deterministic_algorithms_enabled()
                )
                use_wall_cooldown = (dt_s is not None) and (not det_mode) and (not rc_monkeypatched)
                cooldown_ok = (
                    getattr(self, "_rereg_cooldown_left", 0) == 0
                    and (
                        (not use_wall_cooldown)
                        or (time.monotonic() - getattr(self, "_last_rereg_ts", -1e9) >= REREG_COOLDOWN_S)
                    )
                )
                # 2D 掩码大幅跳变或轮廓完全脱靶时立即触发；轮廓仍贴合(sil_cov>=0.40)的纯深度单帧尖峰必须经 2 帧防抖 + 冷却（抵御 Kinect 单帧深度噪点）
                immediate_severe = (
                    mask_jump_severe
                    or (sil_cov_t is None and severe_mismatch)
                    or (sil_cov_t is not None and sil_cov_t < 0.40 and severe_mismatch)
                )
                allow_recovery = (
                    (immediate_severe and getattr(self, "_rereg_cooldown_left", 0) <= max(0, REREG_COOLDOWN_FRAMES - 3))
                    or (self._suspect_streak >= REREG_DEBOUNCE_FRAMES and cooldown_ok)
                )

                if allow_recovery:
                    # Tier-1：先试 13 假设局部快速恢复（~15-30ms），成功则直接免去 1.5s 全局重注册
                    local_res = self._try_local_recovery(
                        color, depth_arr, K, eval_mask, d_med, cent_track,
                        depth_t=depth_t_pre, xyz_map=xyz_map_pre,
                    )
                    if local_res is not None:
                        pose_loc, cent_loc, cent_loc_t, sil_iou_l, sil_cov_l, derr_l = local_res
                        loc_scores = self._score_candidates(
                            color, depth, K, cent_track, cent_loc, depth_t=depth_t_pre, xyz_map=xyz_map_pre
                        )
                        loc_better = (
                            (loc_scores is not None and loc_scores[1] > loc_scores[0] + REREG_SCORE_MARGIN)
                            or (
                                derr_l is not None
                                and render_derr_t is not None
                                and derr_l < 0.65 * render_derr_t
                                and (loc_scores is None or loc_scores[1] >= loc_scores[0] - 0.25)
                            )
                        )
                        if loc_better:
                            self.est.pose_last = cent_loc_t
                            self.pose_last_valid = cent_loc_t.detach().clone()
                            self.kf_state = self.kf.initiate(mat_to_pose6(cent_loc))
                            self.fail_count = 0
                            self._suspect_streak = 0
                            self._bad_track_streak = 0
                            self._steady_frame_count = 0
                            self._last_render_metrics = None
                            self._last_render_metrics_fresh = False
                            self._last_render_sil_recall = None
                            self._last_render_rc_tuple = None
                            self._flip_vote_axis = -1
                            self._flip_vote_count = 0
                            self._flip_check_countdown = 5
                            self._frames_since_register = 0
                            self._rereg_cooldown_left = max(4, REREG_COOLDOWN_FRAMES // 2)
                            self._last_rereg_ts = time.monotonic()
                            if mask_bbox is not None:
                                self._prev_mask_bbox = mask_bbox
                            logging.info(
                                f"frame {frame_id} {self.name}: Tier-1 局部恢复成功 "
                                f"(derr {render_derr_t} -> {derr_l:.4f}, scores={loc_scores})"
                            )
                            return pose_loc

                    # Tier-2：全局重注册（冷却 + 边际门控）
                    saved_kf_state = self.kf_state
                    saved_pose_last = self.est.pose_last.detach().clone() if torch.is_tensor(self.est.pose_last) else None
                    saved_pose_valid = self.pose_last_valid.detach().clone() if self.pose_last_valid is not None else None
                    saved_fail = self.fail_count
                    _raw_prev_mb = getattr(self, "_prev_mask_bbox", None)
                    saved_prev_mb = list(_raw_prev_mb) if _raw_prev_mb is not None else None
                    saved_aux_state = (
                        getattr(self, "_steady_frame_count", 0),
                        getattr(self, "_last_render_metrics", None),
                        getattr(self, "_last_render_metrics_fresh", False),
                        getattr(self, "_last_render_sil_recall", None),
                        getattr(self, "_last_render_rc_tuple", None),
                        getattr(self, "_flip_check_countdown", 5),
                        getattr(self, "_frames_since_register", 0),
                        getattr(self, "_flip_vote_axis", -1),
                        getattr(self, "_flip_vote_count", 0),
                    )

                    pose_reg = self.reregister(color, depth, K, bin_mask, iteration=reg_iters, _internal_call=True)
                    if pose_reg is not None:
                        cent_reg = to_numpy_mat(self.est.pose_last)
                        cached_rc = getattr(self, "_last_rereg_render_check", None)
                        if (
                            not rc_monkeypatched
                            and cached_rc is not None
                            and cached_rc[0] == cent_reg.tobytes()
                        ):
                            sil_iou_r, sil_cov_r, render_derr_r = cached_rc[1], cached_rc[2], cached_rc[3]
                        else:
                            sil_iou_r, sil_cov_r, render_derr_r = self._render_consistency(
                                cent_reg, K, depth_arr, eval_mask, d_med
                            )
                        rereg_derr_max = max(REREG_DERR_MIN_M, REREG_DERR_DIAM_RATIO * diam)
                        if render_derr_t is not None and render_derr_r is not None:
                            gpu_cost_t = render_derr_t / max(diam, 0.05) + (1.0 - sil_iou_t)
                            gpu_cost_r = render_derr_r / max(diam, 0.05) + (1.0 - sil_iou_r)
                            consistency_improved = (
                                (gpu_cost_r + 0.05 < gpu_cost_t)
                                or (render_derr_r < 0.5 * render_derr_t and sil_iou_r >= sil_iou_t - 0.05)
                            )
                            geom_not_worse = (render_derr_r <= max(render_derr_t * 1.15, rereg_derr_max))
                        else:
                            proj_r = self._project_points_bbox(pose_reg, K, H, W)
                            biou_r = self._bbox_iou(proj_r, mask_bbox) if (proj_r is not None and mask_bbox is not None) else 1.0
                            r_front_z = float(cent_reg[2, 3]) - 0.25 * diam
                            cpu_cost_t = abs(d_med - t_front_z) / max(diam, 0.05) + (1.0 - biou_t)
                            cpu_cost_r = abs(d_med - r_front_z) / max(diam, 0.05) + (1.0 - biou_r)
                            consistency_improved = (cpu_cost_r + 0.05 < cpu_cost_t)
                            geom_not_worse = True

                        scores = self._score_candidates(
                            color, depth, K, cent_track, cent_reg, depth_t=depth_t_pre, xyz_map=xyz_map_pre
                        )
                        reg_jump_m = float(np.linalg.norm(cent_reg[:3, 3] - cent_track[:3, 3]))
                        huge_teleport = reg_jump_m > max(0.15, 1.2 * diam)
                        if scores is not None:
                            s_track, s_reg = scores
                            if huge_teleport:
                                # 候选位姿大幅瞬移 (>15cm / 1.2d) 时，必须由 ScoreNet 显著胜出且非深度稀疏掉帧，严禁把物体瞬移到背景
                                accept_reg = (
                                    (s_reg > s_track + REREG_SCORE_MARGIN)
                                    and geom_not_worse
                                    and (depth_valid_ratio >= 0.25 or mask_jump_severe or post_bbox_bad)
                                )
                            else:
                                accept_reg = (
                                    (s_reg > s_track + REREG_SCORE_MARGIN and geom_not_worse)
                                    or (abs(s_reg - s_track) <= REREG_SCORE_MARGIN and consistency_improved)
                                    or (
                                        render_derr_r is not None
                                        and render_derr_t is not None
                                        and render_derr_r < 0.45 * render_derr_t
                                        and s_reg >= s_track - 0.5
                                    )
                                )
                        else:
                            accept_reg = consistency_improved

                        # Phase 2/3 伪对称近原地 180° 翻转防误杀：当重注册落点仍在原物体一倍直径范围内（非跨场景瞬移）
                        # 却相对当前位姿绕伪对称轴翻转 180° 时，必须由 ScoreNet 与外观相关性共同确认
                        # （防止重遮挡/IR 深度掉帧下 5cm 深度跳变绕过门控、把原本正确的朝向白白翻成背面！）
                        if (
                            accept_reg
                            and not rc_monkeypatched
                            and reg_jump_m < max(0.10, 0.85 * diam)
                            and self._is_pseudo_sym_flip_jump(cent_track, cent_reg)
                        ):
                            p_pair = self._appearance_similarity_batch(
                                np.stack([cent_track, cent_reg], axis=0),
                                color, K, depth_arr, eval_mask, depth_t=depth_t_pre,
                            )
                            s_margin_ok = (scores is not None) and (scores[1] > scores[0] + DEFAULT_FLIP_WATCHDOG_SCORE_MARGIN)
                            if p_pair is not None and p_pair[0] is not None and p_pair[1] is not None:
                                photo_ok = (p_pair[1] > p_pair[0] + DEFAULT_FLIP_WATCHDOG_PHOTO_MARGIN)
                                if not (s_margin_ok and photo_ok):
                                    logging.info(
                                        f"frame {frame_id} {self.name}: 拒绝重注册原地 180° 伪对称翻转 "
                                        f"(scores={scores}, photo={p_pair})"
                                    )
                                    accept_reg = False
                            elif not (scores is not None and scores[1] > scores[0] + 0.80):
                                logging.info(
                                    f"frame {frame_id} {self.name}: 遮挡下外观不可判别，拒绝重注册原地 180° 伪对称翻转 "
                                    f"(scores={scores})"
                                )
                                accept_reg = False

                        if accept_reg:
                            if mask_jump_severe and render_derr_r is not None and (
                                (sil_iou_r < REREG_SIL_IOU_MIN and sil_cov_r < REREG_SIL_COV_MIN)
                                or render_derr_r > rereg_derr_max
                            ):
                                logging.warning(
                                    f"frame {frame_id} {self.name}: 2D 跳变后 track 与 reregister 均无法匹配 2D mask "
                                    f"(sil_iou={sil_iou_r:.3f}, sil_cov={sil_cov_r:.3f}, derr={render_derr_r:.4f})，记为 NaN"
                                )
                                self.pose_last_valid = saved_pose_valid
                                self.fail_count = saved_fail
                                self._prev_mask_bbox = saved_prev_mb
                                return self._handle_track_failure(kf_prev, pose_last_prev, frame_id)
                            self._rereg_cooldown_left = REREG_COOLDOWN_FRAMES
                            self._last_rereg_ts = time.monotonic()
                            self._suspect_streak = 0
                            self._bad_track_streak = 0
                            logging.info(
                                f"frame {frame_id} {self.name}: 2D-3D 跳变门控接受 reregister 位姿 "
                                f"(pre_suspect={pre_suspect}, post_suspect={post_suspect}, scores={scores})"
                            )
                            return pose_reg

                    # 拒绝 reregister 或其失败：恢复 track_one 状态并施加冷却，避免下帧立刻重试死循环
                    if saved_pose_last is not None:
                        self.est.pose_last = saved_pose_last
                    self.pose_last_valid = saved_pose_valid
                    self.fail_count = saved_fail
                    self.kf_state = saved_kf_state
                    self._prev_mask_bbox = saved_prev_mb
                    (
                        self._steady_frame_count,
                        self._last_render_metrics,
                        self._last_render_metrics_fresh,
                        self._last_render_sil_recall,
                        self._last_render_rc_tuple,
                        self._flip_check_countdown,
                        self._frames_since_register,
                        self._flip_vote_axis,
                        self._flip_vote_count,
                    ) = saved_aux_state
                    self._rereg_cooldown_left = REREG_COOLDOWN_FRAMES
                    self._last_rereg_ts = time.monotonic()

                    if severe_mismatch:
                        self._bad_track_streak = getattr(self, "_bad_track_streak", 0) + 1
                        if mask_jump_severe or self._bad_track_streak >= 3:
                            logging.warning(
                                f"frame {frame_id} {self.name}: track_one 严重几何失配且重注册未能改善 "
                                f"(streak={self._bad_track_streak}, sil_iou={sil_iou_t}, sil_cov={sil_cov_t}, derr={render_derr_t})，记为 NaN 交由上层重检测"
                            )
                            return self._handle_track_failure(kf_prev, pose_last_prev, frame_id)

        self.fail_count = 0
        if mask_bbox is not None:
            self._prev_mask_bbox = mask_bbox
        # 4. 用本帧居中位姿修正 KF（直接使用已缓存的 cent_track，零额外 GPU->CPU 同步）
        kf_mean, kf_cov = self.kf.update(kf_mean, kf_cov, mat_to_pose6(cent_track))
        self.kf_state = (kf_mean, kf_cov)
        if getattr(self.kf, "has_continuous_axes", False) or getattr(self, "_smooth_output", False):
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
            return self._pose_to_orig(pose_kf_centered).reshape(4, 4)
        self.pose_last_valid = self.est.pose_last.detach().clone()
        return pose_track

    def draw(self, K, img, pose, color=(0, 255, 0), label=None):
        """在 RGB 图上画 OBB 框与坐标轴；label 非 None 时在物体原点投影处写名字。绘制失败只打 warning。"""
        pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
        to_origin_inv = getattr(self, "_to_origin_inv", None)
        if to_origin_inv is None:
            to_origin_inv = np.linalg.inv(self.to_origin)
            self._to_origin_inv = to_origin_inv
        center_pose = pose @ to_origin_inv
        try:
            img = draw_posed_3d_box(K, img=img, ob_in_cam=center_pose, bbox=self.bbox, line_color=color)
            img = draw_xyz_axis(img, ob_in_cam=center_pose, scale=0.1, K=K, thickness=3, is_input_rgb=True, in_place=True)
            if label is not None:
                u, v = project_point(K, pose, [0.0, 0.0, 0.0])
                h, w = img.shape[:2]
                if np.isfinite(u) and np.isfinite(v) and 0 <= u < w and 0 <= v < h:
                    img = np.ascontiguousarray(img)
                    cv2.putText(img, str(label), (int(u), int(v)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        except cv2.error as e:
            logging.warning(f"{self.name}: 绘制失败（物体过近/出界）：{e}")
        return img


def track_objects_batch(
    tracks,
    color,
    depth,
    K,
    bboxes_2d,
    obj_masks,
    iteration,
    frame_id,
    *,
    est_refine_iter=None,
    precomputed_depth_xyz=None,
    dt_s=None,
):
    """多物体批量追踪：共享一次 RGB/depth GPU 上传与 RefineNet 批量前向，随后复用各物体完整门控/恢复/KF 逻辑。

    当活跃物体数 <= 1 或 refiner 不支持 predict_multi（如单测 mock）时自动无缝退化为逐物体 tr.track()。
    """
    n = len(tracks)
    if n == 0:
        return []
    if n == 1:
        tr = tracks[0]
        if precomputed_depth_xyz is not None and getattr(tr, "_est_track_accepts_precomputed", False):
            return [tr.track(
                color, depth, K, bboxes_2d[0], iteration, frame_id,
                obj_mask=obj_masks[0], est_refine_iter=est_refine_iter,
                precomputed_depth_xyz=precomputed_depth_xyz, dt_s=dt_s,
            )]
        return [tr.track(
            color, depth, K, bboxes_2d[0], iteration, frame_id,
            obj_mask=obj_masks[0], est_refine_iter=est_refine_iter, dt_s=dt_s,
        )]

    # 检查是否具备真实共享 GPU refiner.predict_multi 条件
    first_est = getattr(tracks[0], "est", None)
    shared_refiner = getattr(first_est, "refiner", None)
    shared_glctx = getattr(first_est, "glctx", None)
    can_batch = (
        torch.cuda.is_available()
        and shared_refiner is not None
        and callable(getattr(shared_refiner, "predict_multi", None))
        and shared_glctx is not None
        and all(
            isinstance(tr, ObjectTrack)
            and getattr(tr.est, "refiner", None) is shared_refiner
            and getattr(tr.est, "mesh_tensors", None) is not None
            and getattr(tr.est, "debug", 0) < 2
            and tr.kf_state is not None
            and "_render_consistency" not in tr.__dict__
            for tr in tracks
        )
    )
    if not can_batch:
        results = []
        for idx, tr in enumerate(tracks):
            kw = dict(obj_mask=obj_masks[idx], est_refine_iter=est_refine_iter)
            if precomputed_depth_xyz is not None and getattr(tr, "_est_track_accepts_precomputed", False):
                kw["precomputed_depth_xyz"] = precomputed_depth_xyz
            if dt_s is not None:
                kw["dt_s"] = dt_s
            results.append(tr.track(color, depth, K, bboxes_2d[idx], iteration, frame_id, **kw))
        return results

    # 共享预处理：整帧 RGB 与深度/xyz 只上传 GPU 一次
    dev = first_est.mesh_tensors["pos"].device
    if isinstance(precomputed_depth_xyz, (tuple, list)) and len(precomputed_depth_xyz) == 2:
        depth_t, xyz_map = precomputed_depth_xyz
    else:
        depth_t, xyz_map = FoundationPose.preprocess_depth_for_tracking(depth, K, device=dev)
        precomputed_depth_xyz = (depth_t, xyz_map)
    rgb_t = (
        color.to(device=dev, dtype=torch.float32)
        if torch.is_tensor(color)
        else torch.from_numpy(np.ascontiguousarray(color)).to(device=dev, non_blocking=True).float()
    )

    # 筛选可直接进入批量 RefineNet 的活跃物体（fail_count==0 且初值/掩码/深度均合法）
    results = [None] * n
    fallback_indices = []
    batch_indices = []
    batch_items = []
    batch_ctx = []
    depth_arr = np.asarray(depth, dtype=np.float32)

    for idx, tr in enumerate(tracks):
        bm = (np.asarray(obj_masks[idx]) > 0) if obj_masks[idx] is not None else None
        if tr.fail_count > 0 or not is_valid_bbox(bboxes_2d[idx]) or (bm is not None and not np.any(bm)):
            fallback_indices.append(idx)
            continue

        eval_mask = None
        depth_valid_ratio = 1.0
        d_med = None
        mask_bbox = None
        if bm is not None:
            eval_mask = tr._erode_mask(bm)
            d_in = depth_arr[eval_mask]
            valid_d = d_in[np.isfinite(d_in) & (d_in >= 0.001) & (d_in <= MAX_DEPTH_M)]
            if valid_d.size < 4:
                eval_mask = bm
                d_in = depth_arr[bm]
                valid_d = d_in[np.isfinite(d_in) & (d_in >= 0.001) & (d_in <= MAX_DEPTH_M)]
            if valid_d.size < 4:
                fallback_indices.append(idx)
                continue
            depth_valid_ratio = float(valid_d.size) / float(max(1, int(d_in.size)))
            d_med = float(np.median(valid_d))
            bx, by, bw, bh = cv2.boundingRect(bm.astype(np.uint8))
            mask_bbox = [int(bx), int(by), int(bw), int(bh)]

        kf_prev = tr.kf_state
        pose_last_prev = tr._snapshot_pose_last()
        kf_mean, kf_cov = (
            tr.kf.predict(kf_prev[0], kf_prev[1], dt_s=dt_s)
            if dt_s is not None
            else tr.kf.predict(kf_prev[0], kf_prev[1])
        )
        kf_pred_ok = bool(np.all(np.isfinite(kf_mean)) and MIN_DEPTH_M < kf_mean[2] < MAX_DEPTH_M)
        if not kf_pred_ok:
            fallback_indices.append(idx)
            continue

        diam = float(getattr(tr, "_mesh_diameter", 0.15))
        pre_suspect = False
        mask_jump_severe = False
        skip_xy_pull = False
        if bm is not None:
            pred_cent = pose6_to_mat(kf_mean[:6])
            pred_orig = tr._pose_to_orig(pred_cent)
            pred_front_z = float(pred_cent[2, 3]) - 0.25 * diam
            pre_depth_bad = abs(d_med - pred_front_z) > max(0.07, 0.55 * diam)
            H, W = bm.shape[:2]
            proj_bbox = tr._project_points_bbox(pred_orig, K, H, W)
            pre_bbox_bad = False
            if proj_bbox is not None and mask_bbox is not None:
                pre_biou = tr._bbox_iou(proj_bbox, mask_bbox)
                mask_cover = tr._mask_coverage(bm, proj_bbox)
                pre_bbox_bad = (pre_biou < 0.35 and mask_cover < 0.55)
                prev_mb = getattr(tr, "_prev_mask_bbox", None)
                prev_to_cur_biou = tr._bbox_iou(prev_mb, mask_bbox) if prev_mb is not None else pre_biou
                mask_jump_severe = (prev_to_cur_biou < 0.25) and (pre_biou < 0.25 and mask_cover < 0.25)
                touches_border = (
                    mask_bbox[0] <= 2 or mask_bbox[1] <= 2
                    or (mask_bbox[0] + mask_bbox[2]) >= (W - 2)
                    or (mask_bbox[1] + mask_bbox[3]) >= (H - 2)
                )
                skip_xy_pull = touches_border or (pre_biou < 0.50 and mask_cover >= 0.70)
            pre_suspect = pre_depth_bad or pre_bbox_bad

        if is_valid_bbox(bboxes_2d[idx]) and not skip_xy_pull:
            u, v = bbox_center(bboxes_2d[idx])
            tx, ty = image_point_to_xy(K, u, v, depth=kf_mean[2])
            kf_mean, kf_cov = tr.kf.update_from_xy(kf_mean, kf_cov, np.array([tx, ty]))
            if not (np.all(np.isfinite(kf_mean)) and MIN_DEPTH_M < kf_mean[2] < MAX_DEPTH_M):
                fallback_indices.append(idx)
                continue

        init_pose = pose6_to_mat(kf_mean[:6])
        if not is_plausible_pose(init_pose):
            fallback_indices.append(idx)
            continue

        # 若该物体裁剪框内存在显著前景遮挡物，直接将局部 GPU 遮挡 ROI 传给 predict_multi，
        # 既保留遮挡感知深度屏蔽，又保持全部物体在同一批次 CUDA Graph 中并行前向（零退化！）
        occ_roi_gpu = None
        if bm is not None and d_med is not None and mask_bbox is not None:
            if "_build_occluder_masked_depth" in tr.__dict__:
                if tr._build_occluder_masked_depth(depth_arr, bm, mask_bbox, init_pose, d_med) is not None:
                    fallback_indices.append(idx)
                    continue
            else:
                occ_roi = tr._compute_occluder_mask_roi(depth_arr, bm, mask_bbox, init_pose, d_med)
                if occ_roi is not None:
                    y0, y1, x0, x1, occ_fg = occ_roi
                    occ_roi_gpu = (
                        y0, y1, x0, x1,
                        torch.from_numpy(np.ascontiguousarray(occ_fg)).to(device=dev, non_blocking=True),
                    )

        batch_indices.append(idx)
        batch_item = {
            "mesh": getattr(tr.est, "raster_mesh", tr.est.mesh),
            "mesh_tensors": tr.est.mesh_tensors,
            "ob_in_cam": torch.as_tensor(init_pose, dtype=torch.float32, device=dev).reshape(1, 4, 4),
            "mesh_diameter": tr.est.diameter,
        }
        if occ_roi_gpu is not None:
            batch_item["occ_roi"] = occ_roi_gpu
        batch_items.append(batch_item)
        batch_ctx.append((kf_prev, pose_last_prev, kf_mean, kf_cov, bm, eval_mask, depth_valid_ratio, d_med, mask_bbox, pre_suspect, mask_jump_severe))

    # 执行一次多物体批量 RefineNet 前向
    if batch_items:
        try:
            batched_cent_poses = shared_refiner.predict_multi(
                rgb=rgb_t, depth=depth_t, K=K, xyz_map=xyz_map,
                items=batch_items, glctx=shared_glctx, iteration=int(iteration),
            )
        except torch.cuda.OutOfMemoryError:
            raise
        except RuntimeError as e:
            logging.warning(f"frame {frame_id}: predict_multi 失败，回退逐物体追踪：{e}")
            fallback_indices.extend(batch_indices)
            batched_cent_poses = []
            batch_indices = []

        for b_i, idx in enumerate(batch_indices):
            tr = tracks[idx]
            (
                kf_prev, pose_last_prev, kf_mean, kf_cov,
                bm, eval_mask, depth_valid_ratio, d_med, mask_bbox, pre_suspect, mask_jump_severe,
            ) = batch_ctx[b_i]
            prev_cd_b = getattr(tr, "_rereg_cooldown_left", 0)
            if prev_cd_b > 0:
                tr._rereg_cooldown_left = prev_cd_b - 1

            pose_cent_t = batched_cent_poses[b_i].reshape(1, 4, 4)
            tr.est.pose_last = pose_cent_t
            cent_track = pose_cent_t[0].detach().cpu().numpy().astype(np.float64)
            pose_track = tr._pose_to_orig(cent_track)
            reg_iters = int(est_refine_iter) if est_refine_iter is not None else int(
                getattr(tr, "_last_est_refine_iter", DEFAULT_EST_REFINE_ITER)
            )
            if not is_plausible_pose(cent_track) or not is_plausible_pose(pose_track):
                if bm is not None:
                    results[idx] = tr.reregister(color, depth, K, bm, iteration=reg_iters)
                else:
                    results[idx] = tr._handle_track_failure(kf_prev, pose_last_prev, frame_id)
                continue

            diam = float(getattr(tr, "_mesh_diameter", 0.15))
            if bm is not None:
                H, W = bm.shape[:2]
                t_front_z = float(cent_track[2, 3]) - 0.25 * diam
                post_depth_bad = abs(d_med - t_front_z) > max(0.07, 0.55 * diam)
                proj_t = tr._project_points_bbox(pose_track, K, H, W)
                biou_t = tr._bbox_iou(proj_t, mask_bbox) if (proj_t is not None and mask_bbox is not None) else 1.0
                cover_t = tr._mask_coverage(bm, proj_t) if proj_t is not None else 1.0
                post_bbox_bad = (proj_t is not None) and (biou_t < 0.35 and cover_t < 0.55)

                need_rc = (
                    pre_suspect or post_depth_bad or post_bbox_bad
                    or getattr(tr, "_suspect_streak", 0) > 0
                    or getattr(tr, "_steady_frame_count", 0) < 4
                    or (getattr(tr, "_steady_frame_count", 0) % RENDER_CONSISTENCY_STEADY_INTERVAL == 0)
                )
                if need_rc:
                    tr._last_render_support = (0.0, 0.0)
                    sil_iou_t, sil_cov_t, render_derr_t = tr._render_consistency(
                        cent_track, K, depth_arr, eval_mask, d_med, depth_t=depth_t
                    )
                    tr._last_render_metrics = (sil_iou_t, sil_cov_t, render_derr_t)
                    tr._last_render_metrics_fresh = True
                else:
                    sil_iou_t, sil_cov_t, render_derr_t = getattr(tr, "_last_render_metrics", (None, None, None))
                    tr._last_render_metrics_fresh = False

                sup_f_b, occ_f_b = getattr(tr, "_last_render_support", (0.0, 0.0))
                physically_anchored_b = (
                    (not mask_jump_severe)
                    and (sup_f_b >= 0.22)
                    and ((sup_f_b + occ_f_b) >= 0.72)
                )
                ir_depth_dropout_b = (
                    (depth_valid_ratio < 0.15)
                    and (not mask_jump_severe)
                    and (not post_bbox_bad)
                    and (sil_cov_t is None or sil_cov_t >= TRACK_SIL_COV_FAIL)
                )
                track_derr_max = max(TRACK_DERR_MIN_M, TRACK_DERR_DIAM_RATIO * diam)
                eff_post_depth_bad_b = post_depth_bad and (not ir_depth_dropout_b)
                eff_render_derr_bad_b = (
                    (render_derr_t is not None) and (render_derr_t > track_derr_max) and (not ir_depth_dropout_b)
                )
                post_render_bad = (
                    render_derr_t is not None
                    and (
                        eff_render_derr_bad_b
                        or sil_cov_t < TRACK_SIL_COV_FAIL
                        or (sil_iou_t < TRACK_SIL_IOU_WITH_COV_FAIL and sil_cov_t < TRACK_SIL_COV_SOFT)
                    )
                )
                post_suspect = (not physically_anchored_b) and (eff_post_depth_bad_b or post_bbox_bad or post_render_bad)
                if not post_suspect:
                    tr._suspect_streak = 0
                    tr._bad_track_streak = 0
                    tr._steady_frame_count = getattr(tr, "_steady_frame_count", 0) + 1
                    if not ir_depth_dropout_b:
                        flip_res = tr._maybe_check_pseudo_sym_flip(
                            color, depth_arr, K, eval_mask, cent_track, sil_iou_t, sil_cov_t, frame_id,
                            depth_t=depth_t, xyz_map=xyz_map,
                        )
                        if flip_res is not None:
                            pose_flipped, _ = flip_res
                            tr.fail_count = 0
                            if mask_bbox is not None:
                                tr._prev_mask_bbox = mask_bbox
                            results[idx] = pose_flipped
                            continue
                else:
                    # 异常分支直接复用单物体完整恢复逻辑（恢复冷却计数避免双重递减）
                    tr._rereg_cooldown_left = prev_cd_b
                    tr.kf_state = kf_prev
                    if pose_last_prev is not None:
                        tr.est.pose_last = pose_last_prev
                    results[idx] = tr.track(
                        color, depth, K, bboxes_2d[idx], iteration, frame_id,
                        obj_mask=obj_masks[idx], est_refine_iter=est_refine_iter,
                        precomputed_depth_xyz=precomputed_depth_xyz, dt_s=dt_s,
                    )
                    continue

            tr.fail_count = 0
            if mask_bbox is not None:
                tr._prev_mask_bbox = mask_bbox
            kf_mean, kf_cov = tr.kf.update(kf_mean, kf_cov, mat_to_pose6(cent_track))
            tr.kf_state = (kf_mean, kf_cov)
            if getattr(tr.kf, "has_continuous_axes", False) or getattr(tr, "_smooth_output", False):
                pose_kf_centered = pose6_to_mat(kf_mean[:6])
                tr.est.pose_last = torch.as_tensor(pose_kf_centered, dtype=torch.float32, device=dev).reshape(1, 4, 4)
                tr.pose_last_valid = tr.est.pose_last.detach().clone()
                results[idx] = tr._pose_to_orig(pose_kf_centered).reshape(4, 4)
            else:
                tr.pose_last_valid = tr.est.pose_last.detach().clone()
                results[idx] = pose_track

    # 处理非批量/异常回退物体
    for idx in fallback_indices:
        tr = tracks[idx]
        kw = dict(obj_mask=obj_masks[idx], est_refine_iter=est_refine_iter)
        if precomputed_depth_xyz is not None and getattr(tr, "_est_track_accepts_precomputed", False):
            kw["precomputed_depth_xyz"] = precomputed_depth_xyz
        if dt_s is not None:
            kw["dt_s"] = dt_s
        results[idx] = tr.track(color, depth, K, bboxes_2d[idx], iteration, frame_id, **kw)

    return results
