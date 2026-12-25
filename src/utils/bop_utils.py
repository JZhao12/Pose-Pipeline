"""BOP 格式数据集（如 datasets/ycbv）的读取、模型加载与位姿评测辅助。纯 CPU，不依赖 torch / FoundationPose。

BOP 约定（https://github.com/thodan/bop_toolkit/blob/master/docs/bop_datasets_format.md）：
- scene_camera.json：{im_id: {cam_K(9), depth_scale, ...}}，depth_scale 表示每个深度单位多少毫米（ycbv 为 0.1）。
- scene_gt.json：{im_id: [{cam_R_m2c(9), cam_t_m2c(3, 毫米), obj_id}, ...]}，列表下标即实例序号 inst_idx。
- mask_visib/<im_id:06d>_<inst_idx:06d>.png：该实例的可见部分掩码（0/255）。
- models/obj_<obj_id:06d>.ply：毫米单位、带贴图；models_info.json 给出直径与对称性。

本模块对外统一用米：深度用 depth_scale_m（= depth_scale * 1e-3）换算，模型顶点与真值平移都除以 1000。
"""
import csv
import json
import logging
import os
from dataclasses import dataclass

import cv2
import numpy as np
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from utils.pose_utils import read_mask, to_numpy_mat


@dataclass
class GtInstance:
    """scene_gt.json 里的一条真值：第 inst_idx 个实例是物体 obj_id，位姿 (R, t)，t 单位米。"""
    inst_idx: int
    obj_id: int
    R: np.ndarray
    t: np.ndarray

    def pose(self):
        mat = np.eye(4)
        mat[:3, :3] = self.R
        mat[:3, 3] = self.t
        return mat


class BopScene:
    """一个 BOP 测试场景目录（test/<scene_id>/）。帧号用 scene_camera.json 的整数 im_id。"""

    def __init__(self, scene_dir, load_gt: bool = True):
        self.scene_dir = os.path.abspath(scene_dir)
        if not os.path.isdir(self.scene_dir):
            raise FileNotFoundError(f"场景目录不存在：{self.scene_dir}")
        self.scene_id = int(os.path.basename(self.scene_dir))
        with open(os.path.join(self.scene_dir, "scene_camera.json"), "r") as f:
            self._camera = {int(k): v for k, v in json.load(f).items()}
        self._gt = {}
        self.gt_loaded = False
        if load_gt:
            self.load_gt_data()

        all_ids = sorted(self._camera.keys())
        self.frame_ids = [fid for fid in all_ids if os.path.exists(self.rgb_path(fid))]
        n_missing = len(all_ids) - len(self.frame_ids)
        if n_missing:
            logging.warning(f"{self.scene_dir}: scene_camera.json 有 {n_missing} 帧缺少 rgb 图像，已跳过")
        if not self.frame_ids:
            raise FileNotFoundError(f"{self.scene_dir}/rgb/ 下没有与 scene_camera.json 对应的图像")

    def load_gt_data(self) -> bool:
        gt_path = os.path.join(self.scene_dir, "scene_gt.json")
        if os.path.exists(gt_path):
            with open(gt_path, "r") as f:
                self._gt = {int(k): v for k, v in json.load(f).items()}
            self.gt_loaded = True
        else:
            logging.warning(f"{self.scene_dir} 没有 scene_gt.json，无法注册首帧也无法评测")
            self._gt = {}
            self.gt_loaded = False
        return self.gt_loaded

    # ---------- 路径 ----------
    def rgb_path(self, frame_id):
        return os.path.join(self.scene_dir, "rgb", f"{int(frame_id):06d}.png")

    def depth_path(self, frame_id):
        return os.path.join(self.scene_dir, "depth", f"{int(frame_id):06d}.png")

    def mask_visib_path(self, frame_id, inst_idx):
        return os.path.join(self.scene_dir, "mask_visib", f"{int(frame_id):06d}_{int(inst_idx):06d}.png")

    # ---------- 相机 ----------
    def cam_K(self, frame_id):
        return np.asarray(self._camera[int(frame_id)]["cam_K"], dtype=np.float64).reshape(3, 3)

    def depth_scale_mm(self, frame_id):
        """BOP 语义：每个深度单位多少毫米。"""
        return float(self._camera[int(frame_id)]["depth_scale"])

    def depth_scale_m(self, frame_id):
        """每个深度单位多少米，可直接传给 pose_utils.read_depth_m。"""
        return self.depth_scale_mm(frame_id) * 1e-3

    # ---------- 真值 ----------
    def gt(self, frame_id):
        out = []
        for k, g in enumerate(self._gt.get(int(frame_id), [])):
            out.append(GtInstance(
                inst_idx=k, obj_id=int(g["obj_id"]),
                R=np.asarray(g["cam_R_m2c"], dtype=np.float64).reshape(3, 3),
                t=np.asarray(g["cam_t_m2c"], dtype=np.float64).reshape(3) / 1000.0,
            ))
        return out

    def find_instance(self, frame_id, obj_id, inst_idx, ref_t=None, exclude_inst_idxs=None):
        """在某帧找物体 obj_id 的真值。

        - 若提供 ref_t（上一帧或预测的 3D 平移，单位米），优先在未排除的同 obj_id 候选中选距离最近的，
          避免同类多实例中某一实例消失后下标错位。
        - 否则优先取第 inst_idx 项（同一实例通常下标不变），再回退到首个同 obj_id 的项；没有返回 None。
        """
        insts = self.gt(frame_id)
        excluded = set(exclude_inst_idxs) if exclude_inst_idxs else set()
        candidates = [inst for inst in insts if inst.obj_id == obj_id and inst.inst_idx not in excluded]
        if not candidates:
            return None
        if ref_t is not None:
            ref_t = np.asarray(ref_t, dtype=np.float64).reshape(3)
            if np.all(np.isfinite(ref_t)):
                return min(candidates, key=lambda inst: float(np.linalg.norm(inst.t - ref_t)))
        for inst in candidates:
            if inst.inst_idx == inst_idx:
                return inst
        return candidates[0]


def build_label_mask(scene, frame_id, instances, shape=None):
    """把若干实例的 mask_visib 合并成标签图：第 k 个实例像素值 = k+1，0 为背景。

    instances 里为 None 的项（本帧没有真值）占位但不画。重叠时后者覆盖前者并打 warning。
    """
    label = None
    for k, inst in enumerate(instances):
        if inst is None:
            continue
        path = scene.mask_visib_path(frame_id, inst.inst_idx)
        try:
            m = read_mask(path)
        except FileNotFoundError:
            logging.warning(f"frame {frame_id}: 缺少 {path}，该实例本帧视为空 mask")
            continue
        if shape is not None and m.shape != tuple(shape):
            m = cv2.resize(m, (int(shape[1]), int(shape[0])), interpolation=cv2.INTER_NEAREST)
        if label is None:
            label = np.zeros(m.shape, dtype=np.uint8)
        overlap = int(np.count_nonzero(label[m > 0]))
        if overlap:
            logging.warning(f"frame {frame_id}: 实例 {k} 的 mask 与前面实例重叠 {overlap} 像素，后者覆盖前者")
        label[m > 0] = k + 1
    if label is None:
        if shape is None:
            raise ValueError("所有实例都没有 mask，且未给定 shape，无法构造标签图")
        label = np.zeros((int(shape[0]), int(shape[1])), dtype=np.uint8)
    return label


# ---------- 模型 ----------
def load_models_info(models_dir):
    with open(os.path.join(models_dir, "models_info.json"), "r") as f:
        return json.load(f)


def load_bop_mesh(models_dir, obj_id, max_tex_size=1024):
    """读 obj_<id>.ply，顶点毫米→米；贴图过大时缩到最长边 max_tex_size（FoundationPose 渲染分辨率很低，省显存）。"""
    path = os.path.join(models_dir, f"obj_{int(obj_id):06d}.ply")
    mesh = trimesh.load(path, force="mesh")
    mesh.vertices = np.asarray(mesh.vertices, dtype=np.float64) * 1e-3
    visual = getattr(mesh, "visual", None)
    if isinstance(visual, trimesh.visual.texture.TextureVisuals) and max_tex_size:
        material = getattr(visual, "material", None)
        img = getattr(material, "image", None)
        if img is not None and max(img.size) > max_tex_size:
            scale = max_tex_size / float(max(img.size))
            new_size = (max(1, int(round(img.size[0] * scale))), max(1, int(round(img.size[1] * scale))))
            material.image = img.resize(new_size)
    return mesh


def symmetry_tfs_from_info(info, rot_step_deg=5.0):
    """models_info.json 的对称性 → (N,4,4) 变换数组，第 0 个恒为单位阵。

    语义同 FoundationPose/Utils.symmetry_tfs_from_info：离散对称的平移 mm→m；
    连续对称绕每个 axis 每 rot_step_deg 采样 [0, 360)。
    """
    try:
        step = float(rot_step_deg)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"rot_step_deg 必须为有限正数，收到 {rot_step_deg!r}") from exc
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError(f"rot_step_deg 必须为有限正数，收到 {rot_step_deg!r}")

    tfs = [np.eye(4)]
    if info and info.get("symmetries_discrete"):
        disc = info["symmetries_discrete"]
        if not isinstance(disc, list):
            raise ValueError("symmetries_discrete 必须为列表")
        for item in disc:
            try:
                arr = np.asarray(item, dtype=np.float64)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"symmetries_discrete 项无法转换为浮点矩阵：{item!r}") from exc
            if arr.shape not in ((4, 4), (16,)) or not np.all(np.isfinite(arr)):
                raise ValueError(
                    f"symmetries_discrete 项必须为有限 4x4 或 16 元素矩阵，收到 shape={arr.shape}"
                )
            s = arr.reshape(4, 4).copy()
            s[:3, 3] *= 1e-3
            tfs.append(s)
    if info and info.get("symmetries_continuous"):
        cont = info["symmetries_continuous"]
        if not isinstance(cont, list):
            raise ValueError("symmetries_continuous 必须为列表")
        angles = np.arange(0.0, 360.0, step)
        for sym in cont:
            if not isinstance(sym, dict) or "axis" not in sym:
                raise ValueError(f"symmetries_continuous 项必须包含 axis：{sym!r}")
            axis = np.asarray(sym["axis"], dtype=np.float64).reshape(3)
            raw_offset = sym.get("offset", [0, 0, 0])
            if raw_offset is None:
                raw_offset = [0, 0, 0]
            offset = np.asarray(raw_offset, dtype=np.float64).reshape(3) * 1e-3
            if not np.all(np.isfinite(axis)) or np.linalg.norm(axis) < 1e-12:
                raise ValueError("symmetries_continuous 的 axis 为零向量或非有限值")
            if not np.all(np.isfinite(offset)):
                raise ValueError("symmetries_continuous 的 offset 包含非有限值")
            axis = axis / np.linalg.norm(axis)
            for ang in angles:   # 含 0°（与 FoundationPose 的实现一致，单位阵会重复一次）
                tf = np.eye(4)
                R_sym = Rotation.from_rotvec(axis * np.deg2rad(ang)).as_matrix()
                tf[:3, :3] = R_sym
                # 绕过点 offset 的轴旋转 R：x' = R (x - offset) + offset = R x + (I - R) offset
                tf[:3, 3] = (np.eye(3) - R_sym) @ offset
                tfs.append(tf)
    return np.asarray(tfs, dtype=np.float64).reshape(-1, 4, 4)


def continuous_axes_from_info(info: dict | None) -> np.ndarray:
    """从 BOP models_info 条目提取连续对称轴单位向量，返回 (K, 3) float64。"""
    if not info or not info.get("symmetries_continuous"):
        return np.zeros((0, 3), dtype=np.float64)
    cont = info["symmetries_continuous"]
    if not isinstance(cont, list):
        raise ValueError("symmetries_continuous 必须为列表")
    axes = []
    for sym in cont:
        if not isinstance(sym, dict) or "axis" not in sym:
            raise ValueError(f"symmetries_continuous 项必须包含 axis：{sym!r}")
        axis = np.asarray(sym["axis"], dtype=np.float64)
        if axis.shape != (3,) or not np.all(np.isfinite(axis)):
            raise ValueError(f"symmetries_continuous 的 axis 必须为有限 3D 向量，收到 {sym['axis']!r}")
        norm = float(np.linalg.norm(axis))
        if norm < 1e-12:
            raise ValueError("symmetries_continuous 的 axis 为零向量")
        axes.append(axis / norm)
    return np.asarray(axes, dtype=np.float64).reshape(-1, 3)


def is_symmetric(info):
    return bool(info) and (bool(info.get("symmetries_discrete")) or bool(info.get("symmetries_continuous")))


# ---------- 误差 ----------
def pose_errors(T_est, T_gt, sym_tfs=None):
    """对称感知的平移误差（米）与旋转误差（弧度）：在对称集上选取同一最优对称变换 S，返回其对应的 (t_err, r_err)。"""
    T_est = to_numpy_mat(T_est)
    T_gt = to_numpy_mat(T_gt)
    if sym_tfs is None:
        t_err = float(np.linalg.norm(T_est[:3, 3] - T_gt[:3, 3]))
        trace = float(np.sum(T_est[:3, :3] * T_gt[:3, :3]))
        r_err = float(np.arccos(np.clip((trace - 1.0) * 0.5, -1.0, 1.0)))
        return t_err, r_err
    sym_tfs = np.asarray(sym_tfs, dtype=np.float64).reshape(-1, 4, 4)
    if sym_tfs.shape[0] == 0:
        raise ValueError("sym_tfs 不能为空")
    R_gt = T_gt[:3, :3]
    t_gt = T_gt[:3, 3]
    R_sym = np.matmul(R_gt, sym_tfs[:, :3, :3])
    t_sym = np.einsum("ij,nj->ni", R_gt, sym_tfs[:, :3, 3]) + t_gt
    t_errs = np.linalg.norm(T_est[:3, 3] - t_sym, axis=1)
    traces = np.einsum("ij,nij->n", T_est[:3, :3], R_sym)
    r_errs = np.arccos(np.clip((traces - 1.0) * 0.5, -1.0, 1.0))
    # 选取最小化联合位姿误差的单一对称变换索引 k*，避免平移与旋转分别挑选互不兼容的对称变换
    joint_cost = (t_errs / 0.05) ** 2 + (r_errs / np.deg2rad(15.0)) ** 2
    best_idx = int(np.argmin(joint_cost))
    return float(t_errs[best_idx]), float(r_errs[best_idx])


def _transform(T, pts):
    T = to_numpy_mat(T)
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    return pts @ T[:3, :3].T + T[:3, 3]


def add_error(T_est, T_gt, pts):
    """ADD：同一模型点在两个位姿下的平均距离（米）。"""
    return float(np.mean(np.linalg.norm(_transform(T_est, pts) - _transform(T_gt, pts), axis=1)))


def adds_error(T_est, T_gt, pts, pts_tree=None):
    """ADD-S：估计位姿下每个点到真值点云最近点的平均距离（米），用于对称物体。
    若提供预构建的 pts_tree=cKDTree(pts)，则通过相对刚体变换 T_gt^-1 @ T_est 查询，免去每帧重建 KDTree。
    """
    if pts_tree is not None:
        T_est_m = to_numpy_mat(T_est)
        T_gt_m = to_numpy_mat(T_gt)
        R_gt_T = T_gt_m[:3, :3].T
        R_rel = R_gt_T @ T_est_m[:3, :3]
        t_rel = R_gt_T @ (T_est_m[:3, 3] - T_gt_m[:3, 3])
        pts_arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        pts_rel = pts_arr @ R_rel.T + t_rel
        d, _ = pts_tree.query(pts_rel, k=1)
        return float(np.mean(d))
    d, _ = cKDTree(_transform(T_gt, pts)).query(_transform(T_est, pts), k=1)
    return float(np.mean(d))


def sample_model_points(mesh_or_vertices, n=2000, seed=0):
    """从顶点里随机取 n 个点（不足 n 时原样返回），用于 ADD/ADD-S。"""
    pts = getattr(mesh_or_vertices, "vertices", mesh_or_vertices)
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    if len(pts) <= n:
        return pts
    idx = np.random.default_rng(seed).choice(len(pts), size=n, replace=False)
    return pts[idx]


def write_bop_csv(path, rows):
    """写 BOP 标准结果 csv：scene_id,im_id,obj_id,score,R,t,time；R 按行展开 9 个数、t 为毫米，空格分隔。"""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene_id", "im_id", "obj_id", "score", "R", "t", "time"])
        for r in rows:
            R = np.asarray(r["R"], dtype=np.float64).reshape(9)
            t_mm = np.asarray(r["t_m"], dtype=np.float64).reshape(3) * 1000.0
            writer.writerow([
                int(r["scene_id"]), int(r["im_id"]), int(r["obj_id"]), float(r.get("score", 1.0)),
                " ".join(f"{v:.6f}" for v in R),
                " ".join(f"{v:.6f}" for v in t_mm),
                float(r.get("time", -1)),
            ])
