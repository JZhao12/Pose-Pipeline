"""纯 NumPy + QPainter/QImage 实现的 Model-Free 在线三维重建预览控件。"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
try:
    import cv2 as _cv2  # noqa: F401
except Exception:
    pass
from PySide6.QtCore import QLineF, QPointF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .theme import _ensure_py_none_refcount_floor, _py_incref


def _snap_get(snap: Any, key: str, default: Any = None) -> Any:
    if isinstance(snap, dict):
        return snap.get(key, default)
    return getattr(snap, key, default)


def _safe_int(val: Any, default: int = 0) -> int:
    if val is None:
        return default
    try:
        return int(val)
    except (TypeError, ValueError, OverflowError):
        return default


def _safe_cast_float32(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.float32:
        return arr
    if np.issubdtype(arr.dtype, np.complexfloating):
        arr = np.real(arr)
    if np.issubdtype(arr.dtype, np.floating):
        f64 = arr.astype(np.float64, copy=False)
        f32_max = float(np.finfo(np.float32).max)
        out_of_range = np.isfinite(f64) & (np.abs(f64) > f32_max)
        if np.any(out_of_range):
            f64 = np.where(out_of_range, np.nan, f64)
        return f64.astype(np.float32)
    return arr.astype(np.float32)


def _safe_nx3_float32(raw: Any) -> np.ndarray:
    if raw is None:
        return np.zeros((0, 3), dtype=np.float32)
    try:
        arr = np.asarray(raw)
        if arr.size == 0:
            return np.zeros((0, 3), dtype=np.float32)
        if arr.ndim == 1 and arr.size % 3 == 0:
            arr = arr.reshape(-1, 3)
        if arr.ndim != 2 or arr.shape[1] != 3:
            return np.zeros((0, 3), dtype=np.float32)
        return _safe_cast_float32(arr)
    except (TypeError, ValueError, OverflowError):
        return np.zeros((0, 3), dtype=np.float32)


def _safe_nx3_uint8(raw: Any) -> Optional[np.ndarray]:
    if raw is None:
        return None
    try:
        arr = np.asarray(raw)
    except (TypeError, ValueError):
        return None
    if arr.size == 0:
        return None
    if arr.ndim == 1 and arr.size % 3 == 0:
        arr = arr.reshape(-1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        return None
    try:
        if np.issubdtype(arr.dtype, np.complexfloating):
            arr = np.real(arr)
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.nan_to_num(arr, nan=0.0, posinf=255.0, neginf=0.0)
            if arr.size > 0 and float(arr.max()) <= 1.0:
                arr = arr * 255.0
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    except (TypeError, ValueError):
        return None
    return arr


def _safe_poses_float32(raw: Any) -> np.ndarray:
    if raw is None:
        return np.zeros((0, 4, 4), dtype=np.float32)
    try:
        arr = np.asarray(raw)
        if arr.size == 0:
            return np.zeros((0, 4, 4), dtype=np.float32)
        if arr.ndim == 2 and arr.shape == (4, 4):
            arr = arr.reshape(1, 4, 4)
        if arr.ndim != 3 or arr.shape[1:] != (4, 4):
            return np.zeros((0, 4, 4), dtype=np.float32)
        return _safe_cast_float32(arr)
    except (TypeError, ValueError, OverflowError):
        return np.zeros((0, 4, 4), dtype=np.float32)


def _safe_nx3_int32(raw: Any) -> np.ndarray:
    if raw is None:
        return np.zeros((0, 3), dtype=np.int32)
    try:
        arr = np.asarray(raw)
        if arr.size == 0:
            return np.zeros((0, 3), dtype=np.int32)
        if arr.ndim == 1 and arr.size % 3 == 0:
            arr = arr.reshape(-1, 3)
        if arr.ndim != 2 or arr.shape[1] != 3:
            return np.zeros((0, 3), dtype=np.int32)
        if arr.dtype == np.int32:
            return arr
        if arr.dtype == np.bool_ or np.issubdtype(arr.dtype, np.complexfloating):
            return np.zeros((0, 3), dtype=np.int32)
        if np.issubdtype(arr.dtype, np.integer):
            i32_max = int(np.iinfo(np.int32).max)
            valid = (arr >= 0) & (arr <= i32_max)
            return np.where(valid, arr, -1).astype(np.int32)
        f64 = arr.astype(np.float64, copy=False)
        valid = np.isfinite(f64) & (f64 >= 0.0) & (f64 <= 2147483647.0) & (f64 == np.floor(f64))
        return np.where(valid, f64, -1.0).astype(np.int32)
    except (TypeError, ValueError, OverflowError):
        return np.zeros((0, 3), dtype=np.int32)


class OnboardingPreview3DWidget(QWidget):
    """嵌入式实时三维重建预览画布（支持点云增量预览、相机轨迹/视锥、NOM 网格及鼠标轨道拖拽缩放）。"""

    _BG_RGB = (15, 20, 27)  # #0f141b
    _MAX_DIRECT_FACES = 30_000

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("preview3d_canvas")
        self.setMinimumSize(140, 120)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(False)

        self._snapshot: Optional[Dict[str, Any]] = None
        self._last_version: int = -1
        self._manual_version: int = 1_000_000
        self._yaw_deg: float = 35.0
        self._pitch_deg: float = 22.0
        self._zoom: float = 1.0
        self._dragging: bool = False
        self._last_drag_pos: Optional[QPointF] = None

        self._cached_image: Optional[QImage] = None
        self._cached_size: Tuple[int, int] = (0, 0)
        self._cached_geo_stats: Tuple[bool, bool, int, int] = (False, False, 0, 0)
        self._cached_snap_id: int = 0
        self._cached_geo: Optional[Dict[str, Any]] = None
        self._dirty: bool = True
        self._render_count: int = 0
        _ensure_py_none_refcount_floor()

    def set_mesh(
        self,
        mesh: Any,
        cam_poses: Optional[Any] = None,
        *,
        points_xyz: Optional[Any] = None,
        colors_rgb: Optional[Any] = None,
        collected_count: Optional[int] = None,
        target_count: Optional[int] = None,
        motion_status: str = "reconstructed",
    ) -> None:
        """直接载入重建网格（trimesh.Trimesh / Scene）与相机位姿并刷新三维预览。"""
        if mesh is None:
            self.clear()
            return

        target_mesh = mesh
        if hasattr(mesh, "dump") and not hasattr(mesh, "faces"):
            try:
                import trimesh

                dumped = mesh.dump()
                target_mesh = trimesh.util.concatenate(dumped) if dumped else None
            except Exception:
                target_mesh = None
        if target_mesh is None:
            self.clear()
            return

        verts = np.ascontiguousarray(getattr(target_mesh, "vertices", np.zeros((0, 3))), dtype=np.float32)
        faces = np.ascontiguousarray(getattr(target_mesh, "faces", np.zeros((0, 3))), dtype=np.int32)
        vcols: Optional[np.ndarray] = None
        try:
            visual = getattr(target_mesh, "visual", None)
            kind = getattr(visual, "kind", None)
            if kind == "vertex" and getattr(visual, "vertex_colors", None) is not None:
                vc = np.asarray(visual.vertex_colors)
                if len(vc) == len(verts):
                    vcols = np.ascontiguousarray(vc[:, :3], dtype=np.uint8)
            elif kind == "texture":
                col_vis = visual.to_color()
                vc_raw = getattr(col_vis, "vertex_colors", None)
                if vc_raw is not None:
                    vc = np.asarray(vc_raw)
                    if len(vc) == len(verts):
                        vcols = np.ascontiguousarray(vc[:, :3], dtype=np.uint8)
        except Exception:
            vcols = None

        poses_arr = (
            _safe_poses_float32(cam_poses)
            if cam_poses is not None
            else np.zeros((0, 4, 4), dtype=np.float32)
        )
        n_col = len(poses_arr) if collected_count is None else int(collected_count)
        n_tgt = n_col if target_count is None else int(target_count)
        self._manual_version = max(self._manual_version, self._last_version) + 1
        self.set_preview_snapshot(
            {
                "version": self._manual_version,
                "points_xyz": points_xyz,
                "colors_rgb": colors_rgb,
                "cam_poses": poses_arr,
                "mesh_vertices": verts,
                "mesh_faces": faces,
                "mesh_vertex_colors": vcols,
                "collected_count": n_col,
                "target_count": n_tgt,
                "motion_status": str(motion_status),
            }
        )

    def set_preview_snapshot(self, snap: Optional[Any]) -> None:
        """更新三维预览快照；同一 version 自动短路不触发重绘。"""
        if snap is None:
            self.clear()
            return

        ver = _safe_int(_snap_get(snap, "version", -1), default=-1)
        if ver >= 0 and ver == self._last_version and self._snapshot is not None:
            return

        geom_ver = _safe_int(_snap_get(snap, "geom_version", ver), default=ver)
        prev_geom_ver = getattr(self, "_last_geom_version", -1)
        geom_changed = (self._snapshot is None) or (geom_ver < 0) or (geom_ver != prev_geom_ver)

        self._snapshot = {
            "version": ver,
            "geom_version": geom_ver,
            "points_xyz": _snap_get(snap, "points_xyz"),
            "colors_rgb": _snap_get(snap, "colors_rgb"),
            "cam_poses": _snap_get(snap, "cam_poses"),
            "mesh_vertices": _snap_get(snap, "mesh_vertices"),
            "mesh_faces": _snap_get(snap, "mesh_faces"),
            "mesh_vertex_colors": _snap_get(snap, "mesh_vertex_colors"),
            "collected_count": _safe_int(_snap_get(snap, "collected_count", 0), default=0),
            "target_count": _safe_int(_snap_get(snap, "target_count", 0), default=0),
            "motion_status": str(_snap_get(snap, "motion_status", "") or ""),
        }
        self._last_version = ver
        self._last_geom_version = geom_ver
        if geom_changed:
            self._rebuild_geometry_cache()
            self._dirty = True
            self.update()
        else:
            # 仅元数据（采集计数/运动状态）更新：保留现有几何缓存避免无谓重光栅化，同时触发轻重绘刷新左上角徽章
            self._cached_snap_id = id(self._snapshot)
            self.update()

    def clear(self) -> None:
        """清空预览内容（幂等，已清空时不触发重绘）。"""
        if self._snapshot is None and self._last_version == -1:
            return
        self._snapshot = None
        self._last_version = -1
        self._last_geom_version = -1
        self._cached_snap_id = 0
        self._cached_geo = None
        self._cached_geo_stats = (False, False, 0, 0)
        self._dirty = True
        self.update()

    def reset_view(self) -> None:
        """重置轨道相机视角与缩放。"""
        self._yaw_deg = 35.0
        self._pitch_deg = 22.0
        self._zoom = 1.0
        self._dirty = True
        self.update()

    # -------------------------
    # 鼠标轨道拖拽与滚轮缩放
    # -------------------------
    def mousePressEvent(self, event) -> None:
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            self._dragging = True
            self._last_drag_pos = event.position() if hasattr(event, "position") else QPointF(event.pos())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._dragging and self._last_drag_pos is not None:
            pos = event.position() if hasattr(event, "position") else QPointF(event.pos())
            dx = float(pos.x() - self._last_drag_pos.x())
            dy = float(pos.y() - self._last_drag_pos.y())
            self._last_drag_pos = pos
            self._yaw_deg = (self._yaw_deg + dx * 0.6) % 360.0
            self._pitch_deg = float(np.clip(self._pitch_deg + dy * 0.5, -85.0, 85.0))
            self._dirty = True
            self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._dragging and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton):
            self._dragging = False
            self._last_drag_pos = None
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def wheelEvent(self, event) -> None:
        delta = int(event.angleDelta().y())
        if delta != 0:
            self._zoom = float(np.clip(self._zoom * (1.12 ** (delta / 120.0)), 0.2, 8.0))
            self._dirty = True
            self.update()
        event.accept()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._dirty = True

    # -------------------------
    # 纯 NumPy + QPainter 投影与光栅化
    # -------------------------
    def _extract_valid_geometry(self):
        snap = self._snapshot
        empty_pts = np.zeros((0, 3), dtype=np.float32)
        empty_cols = np.zeros((0, 3), dtype=np.uint8)
        empty_poses = np.zeros((0, 4, 4), dtype=np.float32)

        if snap is None:
            return empty_pts, empty_cols, empty_poses, None, None, None

        pts = _safe_nx3_float32(snap.get("points_xyz"))
        if len(pts) > 0:
            finite_p = np.all(np.isfinite(pts), axis=1)
            pts_valid = pts[finite_p]
            cols = _safe_nx3_uint8(snap.get("colors_rgb"))
            if cols is not None and len(cols) == len(pts):
                cols_valid = cols[finite_p]
            else:
                cols_valid = np.full((len(pts_valid), 3), (120, 200, 255), dtype=np.uint8)
        else:
            pts_valid, cols_valid = empty_pts, empty_cols

        poses = _safe_poses_float32(snap.get("cam_poses"))
        if len(poses) > 0:
            finite_poses = np.all(np.isfinite(poses.reshape(-1, 16)), axis=1)
            poses_valid = poses[finite_poses]
        else:
            poses_valid = empty_poses

        mv_raw = snap.get("mesh_vertices")
        mf_raw = snap.get("mesh_faces")
        mvc_raw = snap.get("mesh_vertex_colors")
        mv_valid = None
        mf_valid = None
        mvc_valid = None
        if mv_raw is not None and mf_raw is not None:
            mv = _safe_nx3_float32(mv_raw)
            mf = _safe_nx3_int32(mf_raw)
            if len(mv) > 0 and len(mf) > 0:
                v_finite = np.all(np.isfinite(mv), axis=1)
                in_bounds = np.all((mf >= 0) & (mf < len(mv)), axis=1)
                mf_b = mf[in_bounds]
                if len(mf_b) > 0:
                    face_ok = np.all(v_finite[mf_b], axis=1)
                    mf_b = mf_b[face_ok]
                if len(mf_b) > 0 and np.any(v_finite):
                    mv_valid = mv
                    mf_valid = mf_b
                    mvc = _safe_nx3_uint8(mvc_raw)
                    if mvc is not None and len(mvc) == len(mv):
                        mvc_valid = mvc

        return pts_valid, cols_valid, poses_valid, mv_valid, mf_valid, mvc_valid

    @staticmethod
    def _safe_dists_from_center(pts: np.ndarray, center: np.ndarray) -> np.ndarray:
        if len(pts) == 0:
            return np.zeros((0,), dtype=np.float64)
        rel = pts.astype(np.float64, copy=False) - center
        max_abs = float(np.max(np.abs(rel))) if len(rel) > 0 else 0.0
        if not np.isfinite(max_abs):
            return np.zeros((0,), dtype=np.float64)
        if max_abs > 1e100:
            scale = max_abs
            return np.linalg.norm(rel / scale, axis=1) * scale
        return np.linalg.norm(rel, axis=1)

    @staticmethod
    def _decimate_mesh_for_preview(
        mv: np.ndarray,
        mf: np.ndarray,
        mvc: Optional[np.ndarray],
        max_faces: int = 30_000,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """超大规模网格的空间均匀简化（体素顶点聚类保连通，永不按索引截断砍掉半边物体）。"""
        if len(mf) <= max_faces:
            return mv, mf, mvc

        # 尝试空间均匀 3D 体素顶点聚类，保持全网格完整连通且无空洞
        used_v_idx = np.unique(mf.reshape(-1))
        used_v = mv[used_v_idx].astype(np.float64, copy=False)
        if len(used_v) >= 4 and np.all(np.isfinite(used_v)):
            bmin = np.min(used_v, axis=0)
            bmax = np.max(used_v, axis=0)
            extent = float(np.max(bmax - bmin))
            if np.isfinite(extent) and 1e-9 < extent < 1e15:
                # 估算目标网格分辨率：三角形数 ~ 2 * N_surface_verts -> grid ~ sqrt(max_faces)
                grid_res = max(16, int(np.sqrt(max_faces * 0.65)))
                vox = extent / float(grid_res)
                if vox > 0.0:
                    # 仅对参与面片的顶点做聚类，避免孤立/NaN顶点溢出
                    v_all = mv.astype(np.float64, copy=False)
                    safe_v = np.where(np.all(np.isfinite(v_all), axis=1, keepdims=True), v_all, bmin)
                    keys = np.floor((safe_v - bmin) / vox).astype(np.int64)
                    _, inv_idx = np.unique(keys, axis=0, return_inverse=True)
                    n_clusters = int(inv_idx.max()) + 1
                    counts = np.bincount(inv_idx, minlength=n_clusters).astype(np.float64)
                    counts_safe = np.maximum(counts, 1.0)[:, None]
                    c_verts = np.zeros((n_clusters, 3), dtype=np.float64)
                    for axis in range(3):
                        np.add.at(c_verts[:, axis], inv_idx, safe_v[:, axis])
                    c_verts = (c_verts / counts_safe).astype(np.float32)

                    c_cols: Optional[np.ndarray] = None
                    if mvc is not None and len(mvc) == len(mv):
                        cc = np.zeros((n_clusters, 3), dtype=np.float64)
                        mvc_f = mvc.astype(np.float64, copy=False)
                        for axis in range(3):
                            np.add.at(cc[:, axis], inv_idx, mvc_f[:, axis])
                        c_cols = np.clip(np.rint(cc / counts_safe), 0, 255).astype(np.uint8)

                    mf_c = inv_idx[mf].astype(np.int32)
                    non_deg = (
                        (mf_c[:, 0] != mf_c[:, 1])
                        & (mf_c[:, 1] != mf_c[:, 2])
                        & (mf_c[:, 0] != mf_c[:, 2])
                    )
                    mf_c = mf_c[non_deg]
                    if len(mf_c) > 0:
                        mf_sorted = np.sort(mf_c, axis=1)
                        _, uniq_f = np.unique(mf_sorted, axis=0, return_index=True)
                        uniq_f.sort()
                        mf_c = mf_c[uniq_f]
                        if len(mf_c) > max_faces:
                            picks = np.linspace(0, len(mf_c) - 1, max_faces, dtype=np.int32)
                            mf_c = mf_c[picks]
                        return c_verts, mf_c, c_cols

        picks = np.linspace(0, len(mf) - 1, max_faces, dtype=np.int32)
        return mv, mf[picks], mvc

    @classmethod
    def _compute_geometry_bounds(
        cls,
        pts_valid: np.ndarray,
        poses_valid: np.ndarray,
        mv_valid: Optional[np.ndarray],
        mf_valid: Optional[np.ndarray],
    ) -> Tuple[np.ndarray, float]:
        has_mesh = mv_valid is not None and mf_valid is not None and len(mf_valid) > 0
        mesh_pts = np.zeros((0, 3), dtype=np.float64)
        if has_mesh:
            used_v = mv_valid[np.unique(mf_valid.reshape(-1))]
            if len(used_v) > 0:
                mesh_pts = used_v.astype(np.float64, copy=False)

        pose_centers = (
            poses_valid[:, :3, 3].astype(np.float64, copy=False)
            if len(poses_valid) > 0
            else np.zeros((0, 3), dtype=np.float64)
        )

        if len(mesh_pts) > 0:
            bmin = np.min(mesh_pts, axis=0)
            bmax = np.max(mesh_pts, axis=0)
            center = 0.5 * (bmin + bmax)
            obj_dists = cls._safe_dists_from_center(mesh_pts, center)
            obj_radius = float(max(0.05, np.percentile(obj_dists, 95))) if len(obj_dists) > 0 else 0.15
            radius = obj_radius
            if len(pose_centers) > 0:
                pose_dists = cls._safe_dists_from_center(pose_centers, center)
                if len(pose_dists) > 0:
                    pose_r = float(np.percentile(pose_dists, 90))
                    if np.isfinite(pose_r) and pose_r > obj_radius:
                        if pose_r <= obj_radius * 2.6:
                            radius = max(radius, pose_r * 0.72)
                        else:
                            radius = max(radius, obj_radius * 1.25)
        elif len(pts_valid) > 0 or len(pose_centers) > 0:
            ref_chunks = []
            if len(pts_valid) > 0:
                ref_chunks.append(pts_valid.astype(np.float64, copy=False))
            if len(pose_centers) > 0:
                ref_chunks.append(pose_centers)
            ref_all = np.concatenate(ref_chunks, axis=0)
            obj_pts = ref_chunks[0]
            bmin = np.min(obj_pts, axis=0)
            bmax = np.max(obj_pts, axis=0)
            center = 0.5 * (bmin + bmax)
            dists = cls._safe_dists_from_center(ref_all, center)
            radius = float(max(0.05, np.percentile(dists, 95))) if len(dists) > 0 else 0.25
        else:
            center = np.zeros(3, dtype=np.float64)
            radius = 0.25
        return center, radius

    def _rebuild_geometry_cache(self) -> Dict[str, Any]:
        """在 set_preview_snapshot / set_mesh 时一次性缓存清洗几何、减面、法向与静态光照。"""
        pts_valid, cols_valid, poses_valid, mv_valid, mf_valid, mvc_valid = (
            self._extract_valid_geometry()
        )
        has_mesh = mf_valid is not None and len(mf_valid) > 0 and mv_valid is not None
        v_count = int(np.sum(np.all(np.isfinite(mv_valid), axis=1))) if has_mesh else 0
        f_count = int(len(mf_valid)) if has_mesh else 0
        has_geo = has_mesh or (len(pts_valid) > 0) or (len(poses_valid) > 0)
        self._cached_geo_stats = (has_geo, has_mesh, v_count, f_count)

        center, radius = self._compute_geometry_bounds(pts_valid, poses_valid, mv_valid, mf_valid)

        mv_draw: Optional[np.ndarray] = None
        faces_draw: Optional[np.ndarray] = None
        lit_c_all: Optional[np.ndarray] = None
        mv_safe_f32 = False
        if has_mesh:
            mv_draw, faces_draw, mvc_draw = self._decimate_mesh_for_preview(
                mv_valid, mf_valid, mvc_valid, max_faces=self._MAX_DIRECT_FACES
            )
            if len(faces_draw) > 0:
                v0 = mv_draw[faces_draw[:, 0]].astype(np.float64)
                v1 = mv_draw[faces_draw[:, 1]].astype(np.float64)
                v2 = mv_draw[faces_draw[:, 2]].astype(np.float64)
                e1 = v1 - v0
                e2 = v2 - v0
                edge_scale = np.maximum(
                    np.maximum(np.max(np.abs(e1), axis=1), np.max(np.abs(e2), axis=1)),
                    1e-12,
                )[:, None]
                norms = np.cross(e1 / edge_scale, e2 / edge_scale)
                n_len = np.linalg.norm(norms, axis=1, keepdims=True)
                n_unit = norms / np.maximum(n_len, 1e-12)
                light_dir = np.array([0.4, -0.7, -0.55], dtype=np.float64)
                light_dir /= np.linalg.norm(light_dir)
                shade = (0.35 + 0.65 * np.abs(np.sum(n_unit * light_dir, axis=1))).astype(np.float32)

                if mvc_draw is not None:
                    base_c = (
                        mvc_draw[faces_draw[:, 0]].astype(np.float32)
                        + mvc_draw[faces_draw[:, 1]].astype(np.float32)
                        + mvc_draw[faces_draw[:, 2]].astype(np.float32)
                    ) / 3.0
                else:
                    base_c = np.full((len(faces_draw), 3), (104.0, 181.0, 232.0), dtype=np.float32)
                lit_c_all = np.clip(base_c * shade[:, None], 0, 255).astype(np.uint8)
                mv_draw = np.ascontiguousarray(mv_draw, dtype=np.float32)
                faces_draw = np.ascontiguousarray(faces_draw, dtype=np.int32)
                mv_safe_f32 = bool(
                    len(mv_draw) > 0
                    and np.all(np.isfinite(mv_draw))
                    and float(np.max(np.abs(mv_draw))) <= 1e5
                    and np.all(np.isfinite(center))
                    and float(np.max(np.abs(center))) <= 1e5
                    and np.isfinite(radius)
                    and radius <= 1e5
                )

        cache = {
            "pts_valid": pts_valid,
            "cols_valid": cols_valid,
            "poses_valid": poses_valid,
            "has_geo": has_geo,
            "has_mesh": has_mesh,
            "center": center,
            "radius": radius,
            "mv_draw": mv_draw,
            "faces_draw": faces_draw,
            "lit_c_all": lit_c_all,
            "mv_safe_f32": mv_safe_f32,
        }
        self._cached_geo = cache
        self._cached_snap_id = id(self._snapshot) if self._snapshot is not None else 0
        return cache

    def _build_camera_basis(
        self,
        w: int,
        h: int,
        pts_valid: np.ndarray,
        poses_valid: np.ndarray,
        mv_valid: Optional[np.ndarray],
        mf_valid: Optional[np.ndarray],
        *,
        cached_bounds: Optional[Tuple[np.ndarray, float]] = None,
    ):
        if cached_bounds is not None:
            center, radius = cached_bounds
        else:
            center, radius = self._compute_geometry_bounds(
                pts_valid, poses_valid, mv_valid, mf_valid
            )

        yaw = float(np.deg2rad(self._yaw_deg))
        pitch = float(np.deg2rad(self._pitch_deg))
        cam_offset_dir = np.array(
            [
                np.cos(pitch) * np.sin(yaw),
                -np.sin(pitch),
                -np.cos(pitch) * np.cos(yaw),
            ],
            dtype=np.float64,
        )
        cam_dist = radius * 2.6 / max(0.2, self._zoom)
        cam_pos = center + cam_offset_dir * cam_dist
        fwd = center - cam_pos
        fwd_norm = float(np.linalg.norm(fwd))
        fwd = fwd / (fwd_norm + 1e-12)

        up_world = np.array([0.0, -1.0, 0.0], dtype=np.float64)
        right = np.cross(fwd, up_world)
        r_norm = float(np.linalg.norm(right))
        if r_norm < 1e-6:
            right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        else:
            right = right / r_norm
        cam_down = np.cross(fwd, right)
        cam_down = cam_down / (float(np.linalg.norm(cam_down)) + 1e-12)

        focal = float(min(w, h)) * 0.92
        basis_64 = np.stack((right, cam_down, fwd), axis=1)  # (3, 3)
        cam_safe_f32 = bool(
            np.all(np.isfinite(cam_pos)) and float(np.max(np.abs(cam_pos))) <= 1e30
        )
        basis_32 = basis_64.astype(np.float32) if cam_safe_f32 else None
        cam_pos_32 = cam_pos.astype(np.float32) if cam_safe_f32 else None
        half_w_32 = np.float32(w * 0.5)
        half_h_32 = np.float32(h * 0.5)
        focal_32 = np.float32(focal)

        def project(pts_3d: np.ndarray, *, fast_f32: bool = False):
            if (
                fast_f32
                and cam_safe_f32
                and isinstance(pts_3d, np.ndarray)
                and pts_3d.dtype == np.float32
            ):
                p32 = pts_3d.reshape(-1, 3)
                cam = (p32 - cam_pos_32) @ basis_32
                xc = cam[:, 0]
                yc = cam[:, 1]
                zc = cam[:, 2]
                valid = zc > np.float32(0.02)
                inv_z = focal_32 / np.maximum(zc, np.float32(0.02))
                sx = half_w_32 + xc * inv_z
                sy = half_h_32 + yc * inv_z
                return sx, sy, zc, valid
            p = np.asarray(pts_3d, dtype=np.float64).reshape(-1, 3)
            cam = (p - cam_pos) @ basis_64
            xc = cam[:, 0]
            yc = cam[:, 1]
            zc = cam[:, 2]
            valid = np.isfinite(zc) & np.isfinite(xc) & np.isfinite(yc) & (zc > 0.02)
            zc_safe = np.maximum(zc, 0.02)
            sx = w * 0.5 + focal * (xc / zc_safe)
            sy = h * 0.5 + focal * (yc / zc_safe)
            return sx, sy, zc, valid

        return center, radius, project

    @staticmethod
    def _rasterize_mesh_numpy(
        rgb_view: np.ndarray,
        w: int,
        h: int,
        vsx: np.ndarray,
        vsy: np.ndarray,
        vzc: np.ndarray,
        faces_vis: np.ndarray,
        lit_c: np.ndarray,
    ) -> None:
        """纯 NumPy 矢量化 Z-Buffer 三角形光栅化（float32/int32 扫描线 + 微三角形快路径 + 极端坐标 float64 保护）。"""
        if w <= 0 or h <= 0 or len(faces_vis) == 0:
            return

        i0, i1, i2 = faces_vis[:, 0], faces_vis[:, 1], faces_vis[:, 2]

        # 顶点数远小于 3*F，先按顶点检查有限性与 float32 安全范围
        vsx_arr = np.asarray(vsx)
        vsy_arr = np.asarray(vsy)
        vzc_arr = np.asarray(vzc)
        all_v_finite = bool(
            len(vsx_arr) > 0
            and np.all(np.isfinite(vsx_arr))
            and np.all(np.isfinite(vsy_arr))
            and np.all(np.isfinite(vzc_arr))
        )
        use_f32 = False
        if all_v_finite:
            max_xy_v = max(float(np.max(np.abs(vsx_arr))), float(np.max(np.abs(vsy_arr))))
            max_z_v = float(np.max(np.abs(vzc_arr)))
            if max_xy_v <= 1e5 and max_z_v <= 1e30:
                use_f32 = True

        if use_f32:
            fd = np.float32
            sx_v = vsx_arr.astype(np.float32, copy=False)
            sy_v = vsy_arr.astype(np.float32, copy=False)
            zc_v = vzc_arr.astype(np.float32, copy=False)
            x0, y0, z0 = sx_v[i0], sy_v[i0], zc_v[i0]
            x1, y1, z1 = sx_v[i1], sy_v[i1], zc_v[i1]
            x2, y2, z2 = sx_v[i2], sy_v[i2], zc_v[i2]
        else:
            x0_64 = np.asarray(vsx_arr[i0], dtype=np.float64)
            y0_64 = np.asarray(vsy_arr[i0], dtype=np.float64)
            z0_64 = np.asarray(vzc_arr[i0], dtype=np.float64)
            x1_64 = np.asarray(vsx_arr[i1], dtype=np.float64)
            y1_64 = np.asarray(vsy_arr[i1], dtype=np.float64)
            z1_64 = np.asarray(vzc_arr[i1], dtype=np.float64)
            x2_64 = np.asarray(vsx_arr[i2], dtype=np.float64)
            y2_64 = np.asarray(vsy_arr[i2], dtype=np.float64)
            z2_64 = np.asarray(vzc_arr[i2], dtype=np.float64)

            finite_tri = (
                np.isfinite(x0_64) & np.isfinite(y0_64) & np.isfinite(z0_64)
                & np.isfinite(x1_64) & np.isfinite(y1_64) & np.isfinite(z1_64)
                & np.isfinite(x2_64) & np.isfinite(y2_64) & np.isfinite(z2_64)
            )
            if not np.any(finite_tri):
                return
            if not np.all(finite_tri):
                x0_64, y0_64, z0_64 = x0_64[finite_tri], y0_64[finite_tri], z0_64[finite_tri]
                x1_64, y1_64, z1_64 = x1_64[finite_tri], y1_64[finite_tri], z1_64[finite_tri]
                x2_64, y2_64, z2_64 = x2_64[finite_tri], y2_64[finite_tri], z2_64[finite_tri]
                lit_c = lit_c[finite_tri]

            max_xy_t = max(
                float(np.max(np.abs(x0_64))), float(np.max(np.abs(y0_64))),
                float(np.max(np.abs(x1_64))), float(np.max(np.abs(y1_64))),
                float(np.max(np.abs(x2_64))), float(np.max(np.abs(y2_64))),
            )
            max_z_t = max(
                float(np.max(np.abs(z0_64))),
                float(np.max(np.abs(z1_64))),
                float(np.max(np.abs(z2_64))),
            )
            use_f32 = (max_xy_t <= 1e5) and (max_z_t <= 1e30)
            fd = np.float32 if use_f32 else np.float64
            x0, y0, z0 = x0_64.astype(fd, copy=False), y0_64.astype(fd, copy=False), z0_64.astype(fd, copy=False)
            x1, y1, z1 = x1_64.astype(fd, copy=False), y1_64.astype(fd, copy=False), z1_64.astype(fd, copy=False)
            x2, y2, z2 = x2_64.astype(fd, copy=False), y2_64.astype(fd, copy=False), z2_64.astype(fd, copy=False)

        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        max_x = fd(w - 1)
        max_y = fd(h - 1)
        min_x = np.minimum(np.minimum(x0, x1), x2)
        max_x_tri = np.maximum(np.maximum(x0, x1), x2)
        min_y = np.minimum(np.minimum(y0, y1), y2)
        max_y_tri = np.maximum(np.maximum(y0, y1), y2)

        if use_f32:
            # 像素中心采样 (px+0.5, py+0.5) 的精确包围盒（较 floor/ceil 减少 2.5x 无效候选）
            eps_x = fd(1e-4) * (max_x_tri - min_x) + fd(1e-4)
            eps_y = fd(1e-4) * (max_y_tri - min_y) + fd(1e-4)
            bx0 = np.clip(np.ceil(min_x - fd(0.5) - eps_x), fd(0.0), max_x).astype(np.int32)
            bx1 = np.clip(np.floor(max_x_tri - fd(0.5) + eps_x), fd(0.0), max_x).astype(np.int32)
            by0 = np.clip(np.ceil(min_y - fd(0.5) - eps_y), fd(0.0), max_y).astype(np.int32)
            by1 = np.clip(np.floor(max_y_tri - fd(0.5) + eps_y), fd(0.0), max_y).astype(np.int32)
        else:
            bx0 = np.clip(np.floor(min_x), fd(0.0), max_x).astype(np.int32)
            bx1 = np.clip(np.ceil(max_x_tri), fd(0.0), max_x).astype(np.int32)
            by0 = np.clip(np.floor(min_y), fd(0.0), max_y).astype(np.int32)
            by1 = np.clip(np.ceil(max_y_tri), fd(0.0), max_y).astype(np.int32)

        valid = (
            np.isfinite(area)
            & (np.abs(area) > fd(1e-4))
            & (max_x_tri >= fd(0.0))
            & (min_x <= max_x)
            & (max_y_tri >= fd(0.0))
            & (min_y <= max_y)
            & (bx1 >= bx0)
            & (by1 >= by0)
        )
        if not np.any(valid):
            return

        x0, y0, z0 = x0[valid], y0[valid], z0[valid]
        x1, y1, z1 = x1[valid], y1[valid], z1[valid]
        x2, y2, z2 = x2[valid], y2[valid], z2[valid]
        inv_area = fd(1.0) / area[valid]
        bx0, bx1, by0, by1 = bx0[valid], bx1[valid], by0[valid], by1[valid]
        cols = lit_c[valid]
        bw = bx1 - bx0 + 1
        bh = by1 - by0 + 1

        # 每三角形一次性预计算线性重心权重与深度增量（相对包围盒左上角 (bx0+0.5, by0+0.5)）
        a0 = (y1 - y2) * inv_area
        b0 = (x2 - x1) * inv_area
        a1 = (y2 - y0) * inv_area
        b1 = (x0 - x2) * inv_area
        a2 = -(a0 + a1)
        b2 = -(b0 + b1)
        fx0 = bx0.astype(fd) + fd(0.5)
        fy0 = by0.astype(fd) + fd(0.5)
        w0b = a0 * (fx0 - x1) + b0 * (fy0 - y1)
        w1b = a1 * (fx0 - x2) + b1 * (fy0 - y2)
        w2b = fd(1.0) - w0b - w1b
        dz0 = z0 - z2
        dz1 = z1 - z2
        zb = z2 + w0b * dz0 + w1b * dz1
        az = a0 * dz0 + a1 * dz1
        bz = b0 * dz0 + b1 * dz1

        zbuf = np.full(h * w, np.inf, dtype=fd)
        # QImage.Format_RGB888 行宽按 4 字节对齐，当 w % 4 != 0 时 rgb_view 非 C 连续；
        # 直接 reshape(-1, 3) 会静默分配临时副本导致光栅化结果全部丢弃，必须使用连续工作缓冲并写回。
        need_writeback = not rgb_view.flags.c_contiguous
        rgb_work = np.ascontiguousarray(rgb_view) if need_writeback else rgb_view
        rgb_flat = rgb_work.reshape(-1, 3)
        tol = fd(-1e-4)

        try:
            # 微三角形快路径 1：1×1（零展开、直接单像素 Z 测试）
            is_1x1 = (bw == 1) & (bh == 1)
            if np.any(is_1x1):
                ins1 = is_1x1 & (w0b >= tol) & (w1b >= tol) & (w2b >= tol)
                if np.any(ins1):
                    h_pix1 = by0[ins1] * w + bx0[ins1]
                    h_z1 = zb[ins1]
                    np.minimum.at(zbuf, h_pix1, h_z1)
                    win1 = h_z1 == zbuf[h_pix1]
                    if np.any(win1):
                        rgb_flat[h_pix1[win1]] = cols[ins1][win1]

            # 微三角形快路径 2：2×2（不含 1×1，4 偏移无 repeat/除法直接评估）
            is_2x2 = (~is_1x1) & (bw <= 2) & (bh <= 2)
            if np.any(is_2x2):
                idx2 = np.flatnonzero(is_2x2)
                bw2, bh2 = bw[idx2], bh[idx2]
                bx02, by02 = bx0[idx2], by0[idx2]
                w02, w12, w22 = w0b[idx2], w1b[idx2], w2b[idx2]
                a02, b02, a12, b12, a22, b22 = (
                    a0[idx2], b0[idx2], a1[idx2], b1[idx2], a2[idx2], b2[idx2]
                )
                zb2, az2, bz2 = zb[idx2], az[idx2], bz[idx2]
                cols2 = cols[idx2]
                for dy in (0, 1):
                    y_ok = dy < bh2
                    if not np.any(y_ok):
                        continue
                    dy_f = fd(dy)
                    w0_y = w02 + b02 * dy_f
                    w1_y = w12 + b12 * dy_f
                    w2_y = w22 + b22 * dy_f
                    z_y = zb2 + bz2 * dy_f
                    for dx in (0, 1):
                        ok = y_ok & (dx < bw2)
                        if not np.any(ok):
                            continue
                        dx_f = fd(dx)
                        ins2 = (
                            ok
                            & ((w0_y + a02 * dx_f) >= tol)
                            & ((w1_y + a12 * dx_f) >= tol)
                            & ((w2_y + a22 * dx_f) >= tol)
                        )
                        if np.any(ins2):
                            h_pix2 = (by02[ins2] + dy) * w + (bx02[ins2] + dx)
                            h_z2 = z_y[ins2] + az2[ins2] * dx_f
                            np.minimum.at(zbuf, h_pix2, h_z2)
                            win2 = h_z2 == zbuf[h_pix2]
                            if np.any(win2):
                                rgb_flat[h_pix2[win2]] = cols2[ins2][win2]

            rem = (~is_1x1) & (~is_2x2)
            if not np.any(rem):
                return
            if not np.all(rem):
                bx0, by0, bw, bh = bx0[rem], by0[rem], bw[rem], bh[rem]
                a0, b0, a1, b1, a2, b2 = a0[rem], b0[rem], a1[rem], b1[rem], a2[rem], b2[rem]
                w0b, w1b, w2b = w0b[rem], w1b[rem], w2b[rem]
                zb, az, bz = zb[rem], az[rem], bz[rem]
                cols = cols[rem]

            # 高缩放下若剩余三角形总扫描行数过大，先按近似深度由近及远截取，避免 np.repeat 展开数百万行阻塞主线程
            max_expanded_rows = 450_000
            if int(np.sum(bh, dtype=np.int64)) > max_expanded_rows:
                tri_z_mid = zb + bz * (fd(0.5) * bh.astype(fd)) + az * (fd(0.5) * bw.astype(fd))
                tri_ord = np.argsort(tri_z_mid)
                cum_bh = np.cumsum(bh[tri_ord], dtype=np.int64)
                keep_t = max(1, int(np.searchsorted(cum_bh, max_expanded_rows, side="right")))
                sel_t = tri_ord[:keep_t]
                bx0, by0, bw, bh = bx0[sel_t], by0[sel_t], bw[sel_t], bh[sel_t]
                a0, b0, a1, b1, a2, b2 = a0[sel_t], b0[sel_t], a1[sel_t], b1[sel_t], a2[sel_t], b2[sel_t]
                w0b, w1b, w2b = w0b[sel_t], w1b[sel_t], w2b[sel_t]
                zb, az, bz = zb[sel_t], az[sel_t], bz[sel_t]
                cols = cols[sel_t]

            # 通用扫描线路径：按行解析求解每条扫描线的精确有效 X 区间 [lx0, lx1]，仅展开内部像素
            eps_a = fd(1e-9) if use_f32 else fd(1e-18)
            inv_a0 = np.where(np.abs(a0) > eps_a, fd(1.0) / np.where(np.abs(a0) > eps_a, a0, fd(1.0)), fd(0.0))
            inv_a1 = np.where(np.abs(a1) > eps_a, fd(1.0) / np.where(np.abs(a1) > eps_a, a1, fd(1.0)), fd(0.0))
            inv_a2 = np.where(np.abs(a2) > eps_a, fd(1.0) / np.where(np.abs(a2) > eps_a, a2, fd(1.0)), fd(0.0))

            row_starts = np.cumsum(bh, dtype=np.int32) - bh
            r_tri = np.repeat(np.arange(len(bh), dtype=np.int32), bh)
            dy = np.arange(len(r_tri), dtype=np.int32) - row_starts[r_tri]
            dy_f = dy.astype(fd)

            lo = np.zeros(len(r_tri), dtype=fd)
            hi_lim = (bw[r_tri] - 1).astype(fd)
            hi = hi_lim.copy()
            for inv_a_arr, b_arr, wb_arr in (
                (inv_a0, b0, w0b),
                (inv_a1, b1, w1b),
                (inv_a2, b2, w2b),
            ):
                ck = wb_arr[r_tri] + b_arr[r_tri] * dy_f
                ia = inv_a_arr[r_tri]
                pos = ia > fd(0.0)
                neg = ia < fd(0.0)
                hi = np.where((ia == fd(0.0)) & (ck < tol), fd(-1.0), hi)
                if np.any(pos):
                    lo[pos] = np.maximum(lo[pos], (tol - ck[pos]) * ia[pos])
                if np.any(neg):
                    hi[neg] = np.minimum(hi[neg], (tol - ck[neg]) * ia[neg])

            row_ok = (lo <= hi) & np.isfinite(lo) & np.isfinite(hi)
            if not np.any(row_ok):
                return
            r_tri = r_tri[row_ok]
            dy = dy[row_ok]
            hi_lim = hi_lim[row_ok]
            lx0 = np.ceil(np.clip(lo[row_ok], fd(0.0), hi_lim)).astype(np.int32)
            lx1 = np.floor(np.clip(hi[row_ok], fd(0.0), hi_lim)).astype(np.int32)
            span = lx1 - lx0 + 1
            span_ok = span > 0
            if not np.any(span_ok):
                return
            r_tri = r_tri[span_ok]
            dy = dy[span_ok]
            lx0 = lx0[span_ok]
            span = span[span_ok]

            row_pix0 = (by0[r_tri] + dy) * w + (bx0[r_tri] + lx0)
            row_az = az[r_tri]
            row_z0 = zb[r_tri] + bz[r_tri] * dy.astype(fd) + row_az * lx0.astype(fd)

            # 若极端退化随机面片汤总像素超大，按深度优先截取 4M 像素，保证交互帧率与峰值内存有界
            cum = np.cumsum(span, dtype=np.int64)
            max_total_candidates = 4_000_000
            n_rows = len(span)
            if int(cum[-1]) > max_total_candidates:
                order = np.argsort(row_z0)
                span_ord = span[order]
                cum_ord = np.cumsum(span_ord, dtype=np.int64)
                keep_r = max(1, int(np.searchsorted(cum_ord, max_total_candidates, side="right")))
                sel = order[:keep_r]
                r_tri = r_tri[sel]
                row_pix0 = row_pix0[sel]
                row_z0 = row_z0[sel]
                row_az = row_az[sel]
                span = span_ord[:keep_r]
                cum = cum_ord[:keep_r]
                n_rows = keep_r

            budget = 300_000
            s_r = 0
            while s_r < n_rows:
                base = int(cum[s_r - 1]) if s_r > 0 else 0
                e_r = int(np.searchsorted(cum, base + budget, side="right"))
                if e_r <= s_r:
                    e_r = s_r + 1
                b_span = span[s_r:e_r]
                b_total = int(cum[e_r - 1] - base)
                b_starts = np.cumsum(b_span, dtype=np.int32) - b_span
                p_loc_row = np.repeat(np.arange(e_r - s_r, dtype=np.int32), b_span)
                d_lx = np.arange(b_total, dtype=np.int32) - b_starts[p_loc_row]
                p_row = p_loc_row + s_r

                h_pix = row_pix0[p_row] + d_lx
                h_z = row_z0[p_row] + row_az[p_row] * d_lx.astype(fd)
                np.minimum.at(zbuf, h_pix, h_z)
                win = h_z == zbuf[h_pix]
                if np.any(win):
                    rgb_flat[h_pix[win]] = cols[r_tri[p_row[win]]]
                s_r = e_r
        finally:
            if need_writeback:
                rgb_view[:] = rgb_work

    def _render_to_image(self, w: int, h: int) -> QImage:
        self._render_count += 1
        snap_id = id(self._snapshot) if self._snapshot is not None else 0
        if self._cached_geo is None or self._cached_snap_id != snap_id:
            cache = self._rebuild_geometry_cache()
        else:
            cache = self._cached_geo

        pts_valid = cache["pts_valid"]
        cols_valid = cache["cols_valid"]
        poses_valid = cache["poses_valid"]
        has_geo = cache["has_geo"]
        has_mesh = cache["has_mesh"]

        center, radius, project = self._build_camera_basis(
            w,
            h,
            pts_valid,
            poses_valid,
            None,
            None,
            cached_bounds=(cache["center"], cache["radius"]),
        )

        img = QImage(w, h, QImage.Format.Format_RGB888)
        img.fill(QColor(*self._BG_RGB))

        # 1. 背景地板网格 + 坐标轴三向标（一次批量投影 + drawLines 减少开销）
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        grid_y = float(center[1] + radius * 0.85)
        grid_half = float(radius * 1.1)
        grid_vals = np.linspace(-grid_half, grid_half, 6, dtype=np.float64)
        grid_pts = np.empty((24, 3), dtype=np.float64)
        grid_pts[0:12:2, 0] = center[0] + grid_vals
        grid_pts[0:12:2, 1] = grid_y
        grid_pts[0:12:2, 2] = center[2] - grid_half
        grid_pts[1:12:2, 0] = center[0] + grid_vals
        grid_pts[1:12:2, 1] = grid_y
        grid_pts[1:12:2, 2] = center[2] + grid_half
        grid_pts[12:24:2, 0] = center[0] - grid_half
        grid_pts[12:24:2, 1] = grid_y
        grid_pts[12:24:2, 2] = center[2] + grid_vals
        grid_pts[13:24:2, 0] = center[0] + grid_half
        grid_pts[13:24:2, 1] = grid_y
        grid_pts[13:24:2, 2] = center[2] + grid_vals
        gsx, gsy, _, gok = project(grid_pts)
        grid_lines: List[QLineF] = []
        for k in range(0, 24, 2):
            if (
                gok[k]
                and gok[k + 1]
                and np.isfinite(gsx[k])
                and np.isfinite(gsy[k])
                and np.isfinite(gsx[k + 1])
                and np.isfinite(gsy[k + 1])
            ):
                grid_lines.append(
                    QLineF(float(gsx[k]), float(gsy[k]), float(gsx[k + 1]), float(gsy[k + 1]))
                )
        if grid_lines:
            p.setPen(QPen(QColor(30, 39, 51), 1))
            p.drawLines(grid_lines)

        if has_geo:
            axis_len = float(radius * 0.45)
            axes_pts = np.array(
                [
                    center,
                    center + np.array([axis_len, 0.0, 0.0], dtype=np.float64),
                    center + np.array([0.0, axis_len, 0.0], dtype=np.float64),
                    center + np.array([0.0, 0.0, axis_len], dtype=np.float64),
                ],
                dtype=np.float64,
            )
            asx, asy, _, aok = project(axes_pts)
            if aok[0]:
                origin = QPointF(float(asx[0]), float(asy[0]))
                for idx, col in ((1, (239, 83, 80)), (2, (102, 187, 106)), (3, (66, 165, 245))):
                    if aok[idx]:
                        p.setPen(QPen(QColor(*col), 2))
                        p.drawLine(origin, QPointF(float(asx[idx]), float(asy[idx])))
        p.end()

        # 2. 纯 NumPy 点云 Splat 或 Z-Buffer 着色网格光栅化
        bpl = img.bytesPerLine()
        buf = np.frombuffer(img.bits(), dtype=np.uint8).reshape((h, bpl))
        rgb_view = buf[:, : w * 3].reshape((h, w, 3))

        if not has_mesh and len(pts_valid) > 0:
            sx, sy, zc, valid = project(pts_valid)
            cand = (
                valid
                & np.isfinite(sx)
                & np.isfinite(sy)
                & (sx >= -1.0)
                & (sx <= float(w))
                & (sy >= -1.0)
                & (sy <= float(h))
            )
            if np.any(cand):
                ix_c = np.rint(sx[cand]).astype(np.int32)
                iy_c = np.rint(sy[cand]).astype(np.int32)
                in_view = (ix_c >= 0) & (ix_c < w) & (iy_c >= 0) & (iy_c < h)
                if np.any(in_view):
                    ix_v = ix_c[in_view]
                    iy_v = iy_c[in_view]
                    z_v = zc[cand][in_view]
                    c_v = cols_valid[cand][in_view]
                    order = np.argsort(-z_v)
                    ix_s = ix_v[order]
                    iy_s = iy_v[order]
                    c_s = c_v[order]

                    splat_offsets = (
                        ((0, 0), (1, 0), (0, 1), (1, 1), (-1, 0), (0, -1))
                        if len(ix_s) <= 1000
                        else ((0, 0), (1, 0), (0, 1), (1, 1))
                    )
                    for dx, dy in splat_offsets:
                        px = np.clip(ix_s + dx, 0, w - 1)
                        py = np.clip(iy_s + dy, 0, h - 1)
                        rgb_view[py, px] = c_s

        if has_mesh:
            mv_draw = cache["mv_draw"]
            faces_draw = cache["faces_draw"]
            lit_c_all = cache["lit_c_all"]
            if mv_draw is not None and faces_draw is not None and lit_c_all is not None and len(faces_draw) > 0:
                vsx, vsy, vzc, vok = project(mv_draw, fast_f32=bool(cache["mv_safe_f32"]))
                if np.all(vok):
                    faces_vis = faces_draw
                    lit_c = lit_c_all
                else:
                    f_ok = np.all(vok[faces_draw], axis=1)
                    faces_vis = faces_draw[f_ok]
                    lit_c = lit_c_all[f_ok]
                if len(faces_vis) > 0:
                    self._rasterize_mesh_numpy(
                        rgb_view,
                        w,
                        h,
                        vsx,
                        vsy,
                        vzc,
                        faces_vis,
                        lit_c,
                    )

        del rgb_view, buf

        # 3. 相机轨迹与视锥（批量 drawLines 减少 Qt void 调用）
        if len(poses_valid) > 0:
            p2 = QPainter(img)
            p2.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            cam_centers = poses_valid[:, :3, 3]
            csx, csy, _, cok = project(cam_centers)
            if len(poses_valid) >= 2:
                traj_lines = [
                    QLineF(float(csx[k]), float(csy[k]), float(csx[k + 1]), float(csy[k + 1]))
                    for k in range(len(poses_valid) - 1)
                    if cok[k] and cok[k + 1]
                ]
                if traj_lines:
                    p2.setPen(QPen(QColor(38, 198, 218), 2))
                    p2.drawLines(traj_lines)

            n_poses = len(poses_valid)
            step = max(1, n_poses // 14)
            sample_idxs = list(range(0, n_poses, step))
            if (n_poses - 1) not in sample_idxs:
                sample_idxs.append(n_poses - 1)

            f_scale = float(radius * 0.14)
            local_corners = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [-0.8 * f_scale, -0.6 * f_scale, 1.2 * f_scale],
                    [0.8 * f_scale, -0.6 * f_scale, 1.2 * f_scale],
                    [0.8 * f_scale, 0.6 * f_scale, 1.2 * f_scale],
                    [-0.8 * f_scale, 0.6 * f_scale, 1.2 * f_scale],
                ],
                dtype=np.float64,
            )
            hist_lines: List[QLineF] = []
            last_lines: List[QLineF] = []
            for idx in sample_idxs:
                T = poses_valid[idx].astype(np.float64, copy=False)
                world_c = (local_corners @ T[:3, :3].T) + T[:3, 3]
                fsx, fsy, _, fok = project(world_c)
                if not np.all(fok):
                    continue
                target_list = last_lines if idx == (n_poses - 1) else hist_lines
                c_pt = QPointF(float(fsx[0]), float(fsy[0]))
                corners_2d = [QPointF(float(fsx[j]), float(fsy[j])) for j in range(1, 5)]
                for j in range(4):
                    target_list.append(QLineF(c_pt, corners_2d[j]))
                    target_list.append(QLineF(corners_2d[j], corners_2d[(j + 1) % 4]))
            if hist_lines:
                p2.setPen(QPen(QColor(56, 189, 248, 200), 1))
                p2.drawLines(hist_lines)
            if last_lines:
                p2.setPen(QPen(QColor(255, 202, 40), 2))
                p2.drawLines(last_lines)
            p2.end()
        return img

    def paintEvent(self, event) -> None:
        pre_ref = sys.getrefcount(None) if _py_incref is not None else 0
        w = max(1, self.width())
        h = max(1, self.height())
        if self._dirty or self._cached_image is None or self._cached_size != (w, h):
            self._cached_image = self._render_to_image(w, h)
            self._cached_size = (w, h)
            self._dirty = False

        painter = QPainter(self)
        painter.drawImage(0, 0, self._cached_image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        snap = self._snapshot
        has_geo, has_mesh, v_count, f_count = self._cached_geo_stats

        if not has_geo:
            painter.setPen(QColor(123, 136, 153))
            font = QFont(painter.font())
            font.setPointSize(9)
            painter.setFont(font)
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "3D Reconstruction Preview\nStart Onboarding to inspect views & mesh",
            )

        if snap is not None:
            m_status = snap.get("motion_status", "")
            collected = _safe_int(snap.get("collected_count", 0), default=0)
            target = _safe_int(snap.get("target_count", 0), default=0)
            if has_mesh:
                badge_txt = f"Mesh Ready ({v_count}v, {f_count}f)"
                bg_col = QColor(25, 135, 84, 210)
            else:
                tgt_txt = f"/{target}" if target > 0 else ""
                status_txt = f" • {m_status}" if m_status else ""
                badge_txt = f"{collected}{tgt_txt} frames{status_txt}"
                if m_status == "stationary":
                    bg_col = QColor(180, 83, 9, 210)
                elif m_status == "reconstructed":
                    bg_col = QColor(25, 135, 84, 210)
                else:
                    bg_col = QColor(14, 116, 144, 210)

            font_b = QFont(painter.font())
            font_b.setPointSize(8)
            font_b.setBold(True)
            painter.setFont(font_b)
            fm = painter.fontMetrics()
            tw = fm.horizontalAdvance(badge_txt) + 14
            th = fm.height() + 6
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(bg_col)
            painter.drawRoundedRect(8, 8, tw, th, 4.0, 4.0)
            painter.setPen(QColor(248, 250, 252))
            painter.drawText(15, 8 + fm.ascent() + 3, badge_txt)

        painter.end()
        if _py_incref is not None:
            floor = max(50_000, pre_ref)
            _ensure_py_none_refcount_floor(floor=floor, target=floor)
