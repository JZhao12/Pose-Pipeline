"""位姿与几何辅助函数。

约定：
- 4x4 位姿矩阵 ob_in_cam，平移单位米。
- 6 维位姿 pose6 = [tx, ty, tz, r1, r2, r3]，后三维是旋转向量（轴角，弧度）。
  它只是旋转矩阵的紧凑存储，不要对其做线性加减（KalmanFilter6D 内部用旋转合成处理）。
- 2D bbox 为 [x, y, w, h] 像素；跟丢哨兵为 LOST_BBOX。
"""
import glob
import json
import logging
import os
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

LOST_BBOX = [-1, -1, 0, 0]


def _cublas_deterministic_supported(torch_mod) -> bool:
    if not torch_mod.cuda.is_available() or not torch_mod.cuda.is_initialized():
        return True
    if not hasattr(torch_mod, "use_deterministic_algorithms"):
        return True
    prev_det = torch_mod.are_deterministic_algorithms_enabled()
    prev_warn = (
        torch_mod.is_deterministic_algorithms_warn_only_enabled()
        if hasattr(torch_mod, "is_deterministic_algorithms_warn_only_enabled")
        else False
    )
    try:
        try:
            torch_mod.use_deterministic_algorithms(True, warn_only=False)
        except TypeError:
            torch_mod.use_deterministic_algorithms(True)
        a = torch_mod.zeros((1, 3, 3), device="cuda", dtype=torch_mod.float32)
        b = torch_mod.zeros((1, 3, 3), device="cuda", dtype=torch_mod.float32)
        _ = torch_mod.bmm(a, b)
        m = torch_mod.zeros((4, 4), device="cuda", dtype=torch_mod.float32)
        _ = m @ m
        return True
    except RuntimeError:
        return False
    finally:
        try:
            torch_mod.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        except TypeError:
            torch_mod.use_deterministic_algorithms(prev_det)


def configure_determinism(seed: int = 0) -> int:
    """配置跨运行确定性（环境变量、Python/NumPy/PyTorch RNG 种子与确定性算子）。

    建议在任何 CUDA/cuBLAS 初始化前尽早调用；返回规范化后的整数 seed。
    """
    if isinstance(seed, bool):
        raise ValueError(f"seed 必须为 [0, 2**32 - 1] 内的整数，不能为 bool：{seed!r}")
    try:
        seed_int = int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"seed 必须为 [0, 2**32 - 1] 内的整数，收到 {seed!r}") from exc
    if isinstance(seed, float) and not seed.is_integer():
        raise ValueError(f"seed 必须为整数，收到 {seed!r}")
    if not (0 <= seed_int <= 2**32 - 1):
        raise ValueError(f"seed 必须在 [0, 2**32 - 1] 内，收到 {seed!r}")
    seed = seed_int

    torch_mod = sys.modules.get("torch")
    cuda_initialized = bool(
        torch_mod is not None
        and hasattr(torch_mod, "cuda")
        and torch_mod.cuda.is_available()
        and torch_mod.cuda.is_initialized()
    )
    if not cuda_initialized:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("PYTHONHASHSEED", str(seed))

    import random
    import torch

    if not cuda_initialized:
        cuda_initialized = bool(torch.cuda.is_available() and torch.cuda.is_initialized())
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch, "use_deterministic_algorithms"):
        if not cuda_initialized or _cublas_deterministic_supported(torch):
            torch.use_deterministic_algorithms(True, warn_only=False)
        else:
            logging.warning(
                "CUDA/cuBLAS was already initialized without CUBLAS_WORKSPACE_CONFIG; "
                "falling back to torch.use_deterministic_algorithms(True, warn_only=True)."
            )
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except TypeError:
                pass
    return seed


def configure_fast_inference(seed: int | None = None) -> None:
    """启用面向在线实时推理的高性能 PyTorch/CUDA 标志（TF32 + cuDNN benchmark，不锁死确定性算子）。"""
    import random
    import torch

    if seed is not None:
        seed_int = int(seed)
        random.seed(seed_int)
        np.random.seed(seed_int)
        torch.manual_seed(seed_int)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_int)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True
    if hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = True
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(False)


def to_numpy_mat(pose):
    """torch (1,4,4)/(4,4) 或 numpy → (4,4) float64。"""
    try:
        import torch
        if torch.is_tensor(pose):
            pose = pose.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(pose, dtype=np.float64).reshape(4, 4)


def mat_to_pose6(pose):
    mat = to_numpy_mat(pose)
    return np.r_[mat[:3, 3], Rotation.from_matrix(mat[:3, :3]).as_rotvec()]


def pose6_to_mat(pose6):
    pose6 = np.asarray(pose6, dtype=np.float64).reshape(6)
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_rotvec(pose6[3:]).as_matrix()
    mat[:3, 3] = pose6[:3]
    return mat


def is_valid_bbox(bbox):
    if bbox is None or len(bbox) != 4:
        return False
    x, y, w, h = bbox
    return x >= 0 and y >= 0 and w > 0 and h > 0


def bbox_center(bbox):
    x, y, w, h = bbox
    return x + w / 2.0, y + h / 2.0


def image_point_to_xy(K, u, v, depth):
    """像素点 (u, v) 在深度 depth（米）处反投影得到相机系 (tx, ty)。"""
    K = np.asarray(K, dtype=np.float64)
    if K.shape != (3, 3) or abs(K[0, 0]) < 1e-12 or abs(K[1, 1]) < 1e-12:
        raise ValueError(f"相机内参矩阵 K 无效或焦距为 0：{K}")
    depth = float(depth)
    if not np.isfinite(depth) or depth <= 0.0:
        raise ValueError(f"反投影深度必须为有限正数，收到 {depth}")
    return float((u - K[0, 2]) * depth / K[0, 0]), float((v - K[1, 2]) * depth / K[1, 1])


def project_point(K, ob_in_cam, point_3d):
    """物体系 3D 点 → 像素 (u, v)，float；点位于相机后方或深度接近 0 时返回 (nan, nan)。"""
    p = to_numpy_mat(ob_in_cam) @ np.r_[np.asarray(point_3d, dtype=np.float64).reshape(3), 1.0]
    if not np.isfinite(p[2]) or p[2] <= 1e-12:
        return float("nan"), float("nan")
    K = np.asarray(K, dtype=np.float64)
    return float(K[0, 0] * p[0] / p[2] + K[0, 2]), float(K[1, 1] * p[1] / p[2] + K[1, 2])


try:
    from config import MAX_DEPTH_M, MIN_DEPTH_M
except ImportError:
    from src.config import MAX_DEPTH_M, MIN_DEPTH_M


def is_plausible_pose(pose):
    """位姿是否物理合理：元素全部有限，且物体中心深度 tz 在 (MIN_DEPTH_M, MAX_DEPTH_M) 内。"""
    mat = to_numpy_mat(pose)
    return bool(np.all(np.isfinite(mat)) and MIN_DEPTH_M < mat[2, 3] < MAX_DEPTH_M)


def validate_tracking_params(est_refine_iter: int, track_refine_iter: int, kf_scale: float):
    """校验追踪入口通用超参，避免非法 0 次精修在深层抛 UnboundLocalError。"""
    if int(est_refine_iter) < 1:
        raise ValueError(f"est_refine_iter 必须 >= 1，收到 {est_refine_iter}")
    if int(track_refine_iter) < 1:
        raise ValueError(f"track_refine_iter 必须 >= 1，收到 {track_refine_iter}")
    kf_scale = float(kf_scale)
    if not np.isfinite(kf_scale) or kf_scale <= 0.0:
        raise ValueError(f"kf_scale 必须为有限正数，收到 {kf_scale}")


def read_depth_m(path, depth_scale):
    """读 16 位深度 PNG 并换算成米；无效像素（raw==0）保持 0。"""
    depth_scale = float(depth_scale)
    if not np.isfinite(depth_scale) or depth_scale <= 0.0:
        raise ValueError(f"depth_scale 必须为有限正数，收到 {depth_scale}")
    raw = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"深度图读取失败：{path}")
    if raw.ndim != 2:
        raise ValueError(f"深度图应为单通道 2D 数组，实际 shape={raw.shape}：{path}")
    return raw.astype(np.float32) * depth_scale


def read_mask(path):
    """读首帧 mask（灰度 0/255、0/1 或三通道都接受），返回 H×W uint8 的 0/1 图。"""
    m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if m is None:
        raise FileNotFoundError(f"mask 读取失败：{path}")
    if m.ndim == 3:
        m = m.max(axis=2)
    return (m > 0).astype(np.uint8)


def normalize_binary_mask(mask, target_shape) -> np.ndarray:
    """将掩码压缩多余单维并按 INTER_NEAREST 对齐到 target_shape=(H, W)，返回 H×W bool 数组。"""
    h, w = int(target_shape[0]), int(target_shape[1])
    m = np.asarray(mask)
    if m.ndim > 2:
        m = np.squeeze(m)
    if m.ndim == 3:
        m = np.any(m > 0, axis=-1) if m.shape[2] <= 4 else np.any(m > 0, axis=0)
    elif m.ndim != 2:
        raise ValueError(f"mask 必须可规范化为 2D，实际 shape={np.asarray(mask).shape}")
    m_bin = m > 0
    if m_bin.shape != (h, w):
        m_bin = cv2.resize(
            m_bin.astype(np.uint8),
            (w, h),
            interpolation=cv2.INTER_NEAREST,
        ) > 0
    return m_bin


def check_sequence_dir(
    video_dir,
    require_mesh: bool = True,
    require_mask: bool = True,
) -> int:
    """运行前检查 testcase 目录结构，缺什么就报什么，返回 rgb 文件数。"""
    if not os.path.isdir(video_dir):
        raise FileNotFoundError(f"testcase 目录不存在：{video_dir}")
    rgb_files = sorted(glob.glob(os.path.join(video_dir, "rgb", "*.png")))
    if not rgb_files:
        raise FileNotFoundError(f"{video_dir}/rgb/ 下没有 png 图像")
    depth_dir = os.path.join(video_dir, "depth")
    if not os.path.isdir(depth_dir):
        raise FileNotFoundError(f"缺少深度图目录：{depth_dir}")
    first_frame = os.path.basename(rgb_files[0])
    required = [
        "cam_K.txt",
        "depth_scale.txt",
        os.path.join("depth", first_frame),
    ]
    if require_mask:
        required.append(os.path.join("masks", first_frame))
    if require_mesh:
        required.append(os.path.join("mesh", "mesh.obj"))
    for name in required:
        if not os.path.exists(os.path.join(video_dir, name)):
            raise FileNotFoundError(f"缺少 {os.path.join(video_dir, name)}")
    return len(rgb_files)


def mask_to_bbox(mask):
    """二值/标签 mask（非零为前景）→ [x, y, w, h]（cv2.boundingRect 口径，不腐蚀）；全零返回 list(LOST_BBOX)。返回 python int。"""
    m = (np.asarray(mask) > 0).astype(np.uint8)
    if not m.any():
        return list(LOST_BBOX)
    x, y, w, h = cv2.boundingRect(m)
    if w <= 0 or h <= 0:
        return list(LOST_BBOX)
    return [int(x), int(y), int(w), int(h)]


def load_offline_symmetry(
    seq_dir: str,
    symmetry_file: str | None = None,
    rot_step_deg: float = 5.0,
) -> tuple[np.ndarray | None, np.ndarray]:
    """加载 offline/ 序列的对称性描述，返回 (symmetry_tfs, continuous_axes)。

    - 未提供 symmetry_file 且 seq_dir/symmetry.json 不存在时，返回 (None, zeros((0, 3)))。
    - 显式传入 symmetry_file 但文件不存在时，抛出 FileNotFoundError。
    - 单位默认为米（"unit": "m"），可选 "mm"（平移与 offset 乘以 1e-3），其他单位抛 ValueError。
    - symmetry_tfs 第 0 个元素恒为 4x4 单位阵；若离散与连续对称列表均为空，返回 (None, zeros((0, 3)))。
    """
    try:
        step = float(rot_step_deg)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"rot_step_deg 必须为有限正数，收到 {rot_step_deg!r}") from exc
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError(f"rot_step_deg 必须为有限正数，收到 {rot_step_deg!r}")

    if symmetry_file is not None:
        if not isinstance(symmetry_file, str) or not symmetry_file.strip():
            raise ValueError(f"symmetry_file 必须为非空字符串，收到 {symmetry_file!r}")
        path = symmetry_file
        if not os.path.isfile(path):
            raise FileNotFoundError(f"对称性配置文件不存在：{path}")
    else:
        path = os.path.join(seq_dir, "symmetry.json")
        if not os.path.isfile(path):
            return None, np.zeros((0, 3), dtype=np.float64)

    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"symmetry.json 顶层必须为 JSON 对象：{path}")

    unit = data.get("unit", "m")
    if unit not in ("m", "mm"):
        raise ValueError(f"不支持的对称单位 {unit!r}，仅支持 'm' 或 'mm'")
    scale = 1e-3 if unit == "mm" else 1.0

    disc_raw = data.get("symmetries_discrete", [])
    if disc_raw is None:
        disc_raw = []
    if not isinstance(disc_raw, list):
        raise ValueError("symmetries_discrete 必须为列表")

    tfs = [np.eye(4, dtype=np.float64)]
    for item in disc_raw:
        try:
            arr = np.asarray(item, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"symmetries_discrete 项无法转换为浮点矩阵：{item!r}") from exc
        if arr.shape not in ((4, 4), (16,)) or not np.all(np.isfinite(arr)):
            raise ValueError(f"symmetries_discrete 项必须为有限 4x4 或 16 元素矩阵，收到 shape={arr.shape}")
        mat = arr.reshape(4, 4).copy()
        mat[:3, 3] *= scale
        tfs.append(mat)

    cont_raw = data.get("symmetries_continuous", [])
    if cont_raw is None:
        cont_raw = []
    if not isinstance(cont_raw, list):
        raise ValueError("symmetries_continuous 必须为列表")

    continuous_axes = []
    angles = np.arange(0.0, 360.0, step, dtype=np.float64)
    for sym in cont_raw:
        if not isinstance(sym, dict) or "axis" not in sym:
            raise ValueError(f"symmetries_continuous 项必须为包含 'axis' 的字典：{sym!r}")
        try:
            axis = np.asarray(sym["axis"], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"symmetries_continuous 的 axis 无效：{sym['axis']!r}") from exc
        if axis.shape != (3,) or not np.all(np.isfinite(axis)):
            raise ValueError(f"symmetries_continuous 的 axis 必须为有限 3D 向量，收到 {sym['axis']!r}")
        norm = float(np.linalg.norm(axis))
        if norm < 1e-12:
            raise ValueError("symmetries_continuous 的 axis 为零向量")
        axis_unit = axis / norm
        continuous_axes.append(axis_unit)

        raw_offset = sym.get("offset", [0.0, 0.0, 0.0])
        if raw_offset is None:
            raw_offset = [0.0, 0.0, 0.0]
        try:
            offset = np.asarray(raw_offset, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"symmetries_continuous 的 offset 无效：{sym.get('offset')!r}") from exc
        if offset.shape != (3,) or not np.all(np.isfinite(offset)):
            raise ValueError(f"symmetries_continuous 的 offset 必须为有限 3D 向量，收到 {sym.get('offset')!r}")
        offset_m = offset * scale

        for ang in angles:
            R_sym = Rotation.from_rotvec(axis_unit * np.deg2rad(ang)).as_matrix()
            tf = np.eye(4, dtype=np.float64)
            tf[:3, :3] = R_sym
            tf[:3, 3] = (np.eye(3) - R_sym) @ offset_m
            tfs.append(tf)

    if len(disc_raw) == 0 and len(cont_raw) == 0:
        return None, np.zeros((0, 3), dtype=np.float64)

    axes_arr = (
        np.asarray(continuous_axes, dtype=np.float64).reshape(-1, 3)
        if continuous_axes
        else np.zeros((0, 3), dtype=np.float64)
    )
    return np.asarray(tfs, dtype=np.float64).reshape(-1, 4, 4), axes_arr
