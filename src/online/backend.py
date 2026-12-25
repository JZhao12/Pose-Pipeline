"""在线实时单物体 6-DoF 位姿估计与追踪后端。

核心架构：
- 双线程解耦：
  1. `_camera_loop` 专注从 `FrameSource`（RealSense 或离线回放源）拉取最新对齐 RGB-D 帧，
     写入单槽最新帧缓冲，保证任何 GPU 重活期间预览画面持续流畅且零帧积压。
  2. `_worker_loop` 串行执行所有 GPU/EGL 任务（CNOS 加载/模板渲染/分割、FoundationPose
     register/track、Cutie initialize/track），彻底杜绝 CUDA/Hydra/nvdiffrast 多线程竞态。
- 全局单例模型池 `TrackingModelPool`：
  `ScorePredictor`、`PoseRefinePredictor`、`RasterizeCudaContext`、`Cutie` 整个进程只加载一次，
  切物体只换 mesh 与模板特征，重追踪只需 `Cutie.reset()`。
- 直接复用 Pose-Pipeline 的 `ObjectTrack`（SO(3) KF + Joseph 更新 + 遮挡恢复）与 `Cutie`。
"""
import inspect
import logging
import os
import queue
import re
import shutil
import sys
import tempfile
import threading
import time
import traceback
import weakref
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .assets import (
    DEFAULT_CACHE_DIR,
    DEFAULT_OBJECTS_DIR,
    REPO_ROOT,
    ObjectAsset,
    discover_objects,
    find_symmetry_in_dir,
    load_mesh_as_trimesh,
    validate_object_name,
)
from .camera import FrameSource, OfflineReplaySource, RGBDFrame, depth_to_colormap_rgb
from .cnos_service import (
    CNOSService,
    SegmentResult,
    TemplateRenderConfig,
    _relaxed_determinism,
    render_mask_overlay,
)
try:
    from .pose_publisher import ZeroMQPosePublisher, load_hand_eye_matrix
except Exception:  # pragma: no cover - optional pyzmq fallback
    ZeroMQPosePublisher = None  # type: ignore[assignment]
    load_hand_eye_matrix = None  # type: ignore[assignment]
from utils.pose_utils import (
    LOST_BBOX,
    is_valid_bbox,
    load_offline_symmetry,
    mask_to_bbox,
    validate_tracking_params,
)

try:
    from config import (
        DEFAULT_CNOS_CONF_THRESHOLD,
        DEFAULT_CNOS_MIN_TEMPLATE_RADIUS_M,
        DEFAULT_CNOS_STABILITY_SCORE_THRESH,
        DEFAULT_EST_REFINE_ITER,
        DEFAULT_KF_SCALE,
        DEFAULT_MF_MAX_ONBOARDING_FRAMES,
        DEFAULT_MF_MESH_RESOLUTION,
        DEFAULT_MF_NOM_STEPS,
        DEFAULT_MF_NUM_KEYFRAMES,
        DEFAULT_TRACK_REFINE_ITER,
    )
    from vram_manager import (
        offload_components_for_reconstruction,
        restore_components_after_reconstruction,
    )
except ImportError:
    from src.config import (
        DEFAULT_CNOS_CONF_THRESHOLD,
        DEFAULT_CNOS_MIN_TEMPLATE_RADIUS_M,
        DEFAULT_CNOS_STABILITY_SCORE_THRESH,
        DEFAULT_EST_REFINE_ITER,
        DEFAULT_KF_SCALE,
        DEFAULT_MF_MAX_ONBOARDING_FRAMES,
        DEFAULT_MF_MESH_RESOLUTION,
        DEFAULT_MF_NOM_STEPS,
        DEFAULT_MF_NUM_KEYFRAMES,
        DEFAULT_TRACK_REFINE_ITER,
    )
    from src.vram_manager import (
        offload_components_for_reconstruction,
        restore_components_after_reconstruction,
    )


_SIG_CAPS_CACHE: "weakref.WeakKeyDictionary[Any, Tuple[bool, frozenset]]" = weakref.WeakKeyDictionary()
_SIG_CAPS_LOCK = threading.Lock()


def _get_callable_params(fn: Any) -> Tuple[bool, frozenset]:
    """按底层 callable 缓存 `(has_varkw, param_names)`，避免逐帧热循环反复调用 inspect.signature。"""
    key = getattr(fn, "__func__", fn)
    try:
        with _SIG_CAPS_LOCK:
            cached = _SIG_CAPS_CACHE.get(key)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    try:
        params = inspect.signature(fn).parameters
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        names = frozenset(params.keys())
    except (TypeError, ValueError):
        has_varkw, names = False, frozenset()
    res = (has_varkw, names)
    try:
        with _SIG_CAPS_LOCK:
            _SIG_CAPS_CACHE[key] = res
    except TypeError:
        pass
    return res


def _seed_online_rng(seed: int, *, deterministic: bool = False) -> None:
    """设置在线模式 RNG 种子；默认启用高速非确定性推理（cudnn.benchmark + TF32），确定性模式保持严格标志。"""
    import random

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            if not deterministic:
                torch.backends.cudnn.deterministic = False
                torch.backends.cudnn.benchmark = True
                if hasattr(torch.backends.cuda, "matmul"):
                    torch.backends.cuda.matmul.allow_tf32 = True
                if hasattr(torch.backends.cudnn, "allow_tf32"):
                    torch.backends.cudnn.allow_tf32 = True
                if hasattr(torch, "use_deterministic_algorithms"):
                    torch.use_deterministic_algorithms(False)
            else:
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
                if hasattr(torch.backends.cuda, "matmul"):
                    torch.backends.cuda.matmul.allow_tf32 = False
                if hasattr(torch.backends.cudnn, "allow_tf32"):
                    torch.backends.cudnn.allow_tf32 = False
                if hasattr(torch, "use_deterministic_algorithms"):
                    try:
                        torch.use_deterministic_algorithms(True, warn_only=True)
                    except TypeError:
                        torch.use_deterministic_algorithms(True)
    except ImportError:
        pass


class OnlineState(str, Enum):
    """在线后端状态机。"""
    STOPPED = "stopped"
    IDLE = "idle"
    LOADING_OBJECT = "loading_object"
    READY = "ready"
    SEGMENTING = "segmenting"
    SEGMENTED = "segmented"
    ONBOARDING = "onboarding"
    RECONSTRUCTING = "reconstructing"
    RECONSTRUCTED = "reconstructed"
    REGISTERING = "registering"
    TRACKING = "tracking"
    ERROR = "error"


@dataclass
class OnlineConfig:
    """在线模式运行超参。"""
    objects_dir: str = DEFAULT_OBJECTS_DIR
    cache_dir: str = DEFAULT_CACHE_DIR
    est_refine_iter: int = DEFAULT_EST_REFINE_ITER
    track_refine_iter: int = DEFAULT_TRACK_REFINE_ITER
    kf_scale: float = DEFAULT_KF_SCALE
    conf_threshold: float = DEFAULT_CNOS_CONF_THRESHOLD
    stability_score_thresh: float = DEFAULT_CNOS_STABILITY_SCORE_THRESH
    template_radius: float = DEFAULT_CNOS_MIN_TEMPLATE_RADIUS_M
    light_intensity: float = 1.0
    num_max_dets: int = 1
    cutie_seg_threshold: float = 0.10
    erosion_size: int = 5
    seed: int = 0
    auto_resume_replay_on_track: bool = True
    enable_kf_smoothing: bool = False
    enable_auto_redetect: bool = True
    # Model-free (SAM2 Prompt + Cutie + NOM) 超参
    mode: str = "model-based"
    onboarding_max_frames: int = DEFAULT_MF_MAX_ONBOARDING_FRAMES
    onboarding_sample_stride: int = 1
    onboarding_min_interval_s: float = 0.4
    onboarding_num_keyframes: int = DEFAULT_MF_NUM_KEYFRAMES
    onboarding_motion_gate: bool = True
    onboarding_rgb_changed_thresh: float = 0.035
    onboarding_rgb_mad_thresh: float = 2.8
    onboarding_depth_mad_thresh: float = 0.012
    onboarding_depth_changed_thresh: float = 0.05
    onboarding_silhouette_thresh: float = 0.06
    nom_steps: int = DEFAULT_MF_NOM_STEPS
    mesh_resolution: float = DEFAULT_MF_MESH_RESOLUTION
    enable_hand_occlusion_filter: bool = True
    save_reconstructed_mesh: bool = True
    enable_post_recon_cnos: bool = False
    recon_method: str = "auto"
    pose_method: str = "auto"
    save_onboarding_data: bool = True
    allow_single_view: bool = False
    deterministic: bool = False
    # Phase 3 机器人外设位姿实时广播（ZeroMQ PUB）与可选手眼标定矩阵
    pose_pub_endpoint: str = ""
    hand_eye_path: str = ""

    def validate(self) -> None:
        validate_tracking_params(self.est_refine_iter, self.track_refine_iter, self.kf_scale)
        if not (0.0 <= float(self.conf_threshold) <= 1.0):
            raise ValueError(f"conf_threshold 必须在 [0, 1] 内，收到 {self.conf_threshold}")
        if not (0.0 <= float(self.stability_score_thresh) <= 1.0):
            raise ValueError(
                f"stability_score_thresh 必须在 [0, 1] 内，收到 {self.stability_score_thresh}"
            )
        if not np.isfinite(self.template_radius) or float(self.template_radius) <= 0.0:
            raise ValueError(f"template_radius 必须为正数，收到 {self.template_radius}")
        if not np.isfinite(self.light_intensity) or float(self.light_intensity) <= 0.0:
            raise ValueError(f"light_intensity 必须为正数，收到 {self.light_intensity}")
        if int(self.num_max_dets) < 1:
            raise ValueError(f"num_max_dets 必须 >= 1，收到 {self.num_max_dets}")
        if str(self.mode) not in ("model-based", "model-free"):
            raise ValueError(f"mode 必须为 'model-based' 或 'model-free'，收到 {self.mode}")
        if not isinstance(self.recon_method, str) or self.recon_method not in (
            "auto", "2dgs", "tsdf_nvdiffrast", "sam3d", "sam3d_hybrid", "bundlesdf"
        ):
            raise ValueError(
                f"recon_method 必须为 'auto'/'2dgs'/'tsdf_nvdiffrast'/'sam3d'/'sam3d_hybrid'/'bundlesdf'，收到 {self.recon_method!r}"
            )
        if not isinstance(self.pose_method, str) or self.pose_method not in (
            "auto", "vggt", "loftr_icp", "icp_sift"
        ):
            raise ValueError(
                f"pose_method 必须为 'auto'/'vggt'/'loftr_icp'/'icp_sift'，收到 {self.pose_method!r}"
            )
        if not isinstance(self.save_onboarding_data, (bool, np.bool_)):
            raise ValueError(
                f"save_onboarding_data 必须为布尔值，收到 {self.save_onboarding_data!r}"
            )
        if not isinstance(self.allow_single_view, (bool, np.bool_)):
            raise ValueError(
                f"allow_single_view 必须为布尔值，收到 {self.allow_single_view!r}"
            )
        if not isinstance(self.deterministic, (bool, np.bool_)):
            raise ValueError(
                f"deterministic 必须为布尔值，收到 {self.deterministic!r}"
            )
        single_view_ok = (self.recon_method == "sam3d") or bool(self.allow_single_view)
        min_onb_frames = 1 if single_view_ok else 2
        if int(self.onboarding_max_frames) < min_onb_frames:
            raise ValueError(
                f"onboarding_max_frames 必须 >= {min_onb_frames}，收到 {self.onboarding_max_frames}"
            )
        if int(self.onboarding_sample_stride) < 1:
            raise ValueError(
                f"onboarding_sample_stride 必须 >= 1，收到 {self.onboarding_sample_stride}"
            )
        if (
            not np.isfinite(self.onboarding_min_interval_s)
            or float(self.onboarding_min_interval_s) < 0.0
        ):
            raise ValueError(
                f"onboarding_min_interval_s 必须为非负有限数值，收到 {self.onboarding_min_interval_s}"
            )
        min_kf = 1 if single_view_ok else 2
        if int(self.onboarding_num_keyframes) < min_kf:
            raise ValueError(
                f"onboarding_num_keyframes 必须 >= {min_kf}，收到 {self.onboarding_num_keyframes}"
            )
        for attr_name in (
            "onboarding_rgb_changed_thresh",
            "onboarding_rgb_mad_thresh",
            "onboarding_depth_mad_thresh",
            "onboarding_depth_changed_thresh",
            "onboarding_silhouette_thresh",
        ):
            val = float(getattr(self, attr_name))
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(
                    f"{attr_name} 必须为非负有限数值，收到 {getattr(self, attr_name)}"
                )
        if int(self.nom_steps) < 1:
            raise ValueError(f"nom_steps 必须 >= 1，收到 {self.nom_steps}")
        if not np.isfinite(self.mesh_resolution) or float(self.mesh_resolution) <= 0.0:
            raise ValueError(f"mesh_resolution 必须为正数，收到 {self.mesh_resolution}")
        if not isinstance(self.pose_pub_endpoint, str):
            raise ValueError(f"pose_pub_endpoint 必须为字符串，收到 {self.pose_pub_endpoint!r}")
        ep = self.pose_pub_endpoint.strip()
        if ep and not (ep.startswith("tcp://") or ep.startswith("ipc://") or ep.startswith("inproc://")):
            raise ValueError(
                f"pose_pub_endpoint 必须以 tcp://、ipc:// 或 inproc:// 开头，收到 {self.pose_pub_endpoint!r}"
            )
        if not isinstance(self.hand_eye_path, str):
            raise ValueError(f"hand_eye_path 必须为字符串，收到 {self.hand_eye_path!r}")
        he = self.hand_eye_path.strip()
        if he:
            if not os.path.isfile(he):
                raise ValueError(f"hand_eye_path 文件不存在：{he}")
            if callable(load_hand_eye_matrix):
                load_hand_eye_matrix(he)


@dataclass
class TrackingTelemetry:
    """推送给 UI / 监控方的实时状态与 6D 位姿遥测。"""
    state: OnlineState = OnlineState.STOPPED
    object_name: str = ""
    source_info: str = ""
    camera_fps: float = 0.0
    tracking_fps: float = 0.0
    frame_id: str = ""
    frame_index: int = 0
    total_frames: int = 0
    pose: Optional[np.ndarray] = None
    translation_m: Optional[Tuple[float, float, float]] = None
    euler_xyz_deg: Optional[Tuple[float, float, float]] = None
    bbox_2d: List[int] = field(default_factory=lambda: list(LOST_BBOX))
    track_latency_ms: float = 0.0
    fail_count: int = 0
    cnos_score: Optional[float] = None
    cnos_latency_ms: Optional[float] = None
    has_mask: bool = False
    is_tracking_lost: bool = False
    paused: bool = False
    mode: str = "model-based"
    onboarding_count: int = 0
    onboarding_target: int = 0
    onboarding_auto_collect: bool = False
    onboarding_full: bool = False
    has_onboarding_frames: bool = False
    has_reconstructed_mesh: bool = False
    cutie_live_active: bool = False
    onboarding_preview: Optional[Dict[str, Any]] = None
    # Phase 2 多物体在线追踪遥测扩展（全部带默认值，100% 兼容单物体调用方）
    active_objects: List[str] = field(default_factory=list)
    per_object_poses: Dict[str, Optional[np.ndarray]] = field(default_factory=dict)
    per_object_bboxes: Dict[str, List[int]] = field(default_factory=dict)
    per_object_fail_counts: Dict[str, int] = field(default_factory=dict)
    # Phase 3 360° 视角覆盖率与 torch.compile 预热状态
    onboarding_coverage_pct: float = 0.0
    onboarding_coverage_bins: int = 0
    onboarding_coverage_total_bins: int = 12
    compile_warmup_state: str = ""


class TrackingModelPool:
    """全局单例追踪模型池：Scorer / Refiner / RasterizeCudaContext / Cutie 只初始化一次。"""

    def __init__(self, cutie_seg_threshold: float = 0.1, erosion_size: int = 5):
        self.cutie_seg_threshold = float(cutie_seg_threshold)
        self.erosion_size = int(erosion_size)
        self.scorer = None
        self.refiner = None
        self.glctx = None
        self.tracker_2d = None
        self._object_track_cls = None
        self._offloaded = False

    @property
    def is_loaded(self) -> bool:
        return self.scorer is not None and self.tracker_2d is not None

    def offload_to_cpu(self) -> None:
        """将 FoundationPose (Scorer/Refiner) 与 Cutie 卸载至 CPU，为 SAM 3D / 多视角重建腾出显存。

        逐组件卸载而非被单一 `_offloaded` 标志短路，避免首轮仅加载 Cutie 后新加载的 Scorer/Refiner 漏卸载。
        """
        try:
            import torch

            if self.scorer is not None:
                clear_s = getattr(self.scorer, "clear_runtime_caches", None)
                if callable(clear_s):
                    clear_s()
                if getattr(self.scorer, "model", None) is not None:
                    self.scorer.model.to("cpu")
            if self.refiner is not None:
                clear_r = getattr(self.refiner, "clear_runtime_caches", None)
                if callable(clear_r):
                    clear_r()
                elif hasattr(self.refiner, "_b1_graph_cache") and isinstance(self.refiner._b1_graph_cache, dict):
                    self.refiner._b1_graph_cache.clear()
                if getattr(self.refiner, "model", None) is not None:
                    self.refiner.model.to("cpu")
            if self.tracker_2d is not None and callable(getattr(self.tracker_2d, "offload_to_cpu", None)):
                self.tracker_2d.offload_to_cpu()
            self._offloaded = True
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            logging.warning(f"TrackingModelPool 卸载至 CPU 失败：{exc}")

    def restore_to_gpu(self) -> None:
        """将已卸载的 FoundationPose 与 Cutie 恢复至 GPU。"""
        if not getattr(self, "_offloaded", False):
            return
        import torch
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.scorer is not None and getattr(self.scorer, "model", None) is not None:
            self.scorer.model.to(dev).eval()
        if self.refiner is not None and getattr(self.refiner, "model", None) is not None:
            self.refiner.model.to(dev).eval()
        if self.tracker_2d is not None and callable(getattr(self.tracker_2d, "restore_to_gpu", None)):
            self.tracker_2d.restore_to_gpu(dev)
        self._offloaded = False

    def ensure_tracker_2d(self, status_cb: Optional[Callable[[str], None]] = None):
        if self.tracker_2d is not None:
            if callable(getattr(self.tracker_2d, "restore_to_gpu", None)):
                self.tracker_2d.restore_to_gpu()
            if self.scorer is None and self.refiner is None:
                self._offloaded = False
            return self.tracker_2d

        fp_path = os.path.join(REPO_ROOT, "FoundationPose")
        if REPO_ROOT not in sys.path:
            sys.path.append(REPO_ROOT)
        if fp_path not in sys.path:
            sys.path.append(fp_path)

        if status_cb:
            status_cb("正在加载 Cutie 2D 掩码追踪器...")

        from VOT import Cutie

        cutie_kwargs: Dict[str, Any] = {
            "cutie_seg_threshold": self.cutie_seg_threshold,
            "erosion_size": self.erosion_size,
        }
        has_vk, cutie_params = _get_callable_params(Cutie)
        if has_vk or "use_amp" in cutie_params:
            cutie_kwargs["use_amp"] = True
        if has_vk or "max_internal_size" in cutie_params:
            cutie_kwargs["max_internal_size"] = 480
        self.tracker_2d = Cutie(**cutie_kwargs)
        if self.scorer is None and self.refiner is None:
            self._offloaded = False
        return self.tracker_2d

    def ensure_loaded(self, status_cb: Optional[Callable[[str], None]] = None) -> None:
        if self.is_loaded:
            if getattr(self, "_offloaded", False):
                self.restore_to_gpu()
            return

        fp_path = os.path.join(REPO_ROOT, "FoundationPose")
        if REPO_ROOT not in sys.path:
            sys.path.append(REPO_ROOT)
        if fp_path not in sys.path:
            sys.path.append(fp_path)

        if status_cb:
            status_cb("正在加载 FoundationPose (Scorer / Refiner) 与 Cutie 模型...")

        from FoundationPose.estimater import PoseRefinePredictor, ScorePredictor, dr
        from VOT import Cutie
        from multi_tracker import ObjectTrack

        self.scorer = ScorePredictor()
        self.refiner = PoseRefinePredictor()
        self.glctx = dr.RasterizeCudaContext()
        if self.tracker_2d is None:
            cutie_kwargs: Dict[str, Any] = {
                "cutie_seg_threshold": self.cutie_seg_threshold,
                "erosion_size": self.erosion_size,
            }
            has_vk, cutie_params = _get_callable_params(Cutie)
            if has_vk or "use_amp" in cutie_params:
                cutie_kwargs["use_amp"] = True
            if has_vk or "max_internal_size" in cutie_params:
                cutie_kwargs["max_internal_size"] = 480
            self.tracker_2d = Cutie(**cutie_kwargs)
        elif callable(getattr(self.tracker_2d, "restore_to_gpu", None)):
            self.tracker_2d.restore_to_gpu()
        self._offloaded = False
        self._object_track_cls = ObjectTrack
        if status_cb:
            try:
                from config import is_torch_compile_enabled
            except ImportError:
                from src.config import is_torch_compile_enabled
            if is_torch_compile_enabled(deterministic=False):
                status_cb("模型加载完成（首帧将自动执行 torch.compile 预热，随后达全速追踪）")
        logging.info("TrackingModelPool 初始化完成（全局共享单例）")

    def create_track(
        self,
        name: str,
        mesh,
        kf_scale: float,
        debug_dir: str,
        *,
        deterministic: bool = False,
        symmetry_tfs=None,
        continuous_axes=None,
        smooth_output: bool = False,
    ):
        self.ensure_loaded()
        os.makedirs(debug_dir, exist_ok=True)
        ot_kwargs: Dict[str, Any] = {
            "name": name,
            "mesh": mesh,
            "scorer": self.scorer,
            "refiner": self.refiner,
            "glctx": self.glctx,
            "kf_scale": kf_scale,
            "debug_dir": debug_dir,
            "symmetry_tfs": symmetry_tfs,
            "continuous_axes": continuous_axes,
        }
        has_vk, ot_params = _get_callable_params(self._object_track_cls)
        if has_vk or "smooth_output" in ot_params:
            ot_kwargs["smooth_output"] = bool(smooth_output)
        track = self._object_track_cls(**ot_kwargs)
        est = getattr(track, "est", None)
        if est is not None and hasattr(est, "deterministic"):
            est.deterministic = bool(deterministic)
        return track


def pose_to_translation_and_euler_deg(
    pose: np.ndarray,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """将 4×4 位姿矩阵拆解为平移 (m) 与 XYZ 欧拉角 (deg)；对非有限/奇异矩阵做数值兜底。"""
    mat = np.asarray(pose, dtype=np.float64).reshape(4, 4)
    if not np.all(np.isfinite(mat)):
        return (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    t = mat[:3, 3]
    try:
        euler = Rotation.from_matrix(mat[:3, :3]).as_euler("xyz", degrees=True)
    except ValueError:
        U, _, Vt = np.linalg.svd(mat[:3, :3])
        R = U @ Vt
        if np.linalg.det(R) < 0:
            U[:, -1] *= -1.0
            R = U @ Vt
        euler = Rotation.from_matrix(R).as_euler("xyz", degrees=True)
    return (float(t[0]), float(t[1]), float(t[2])), (float(euler[0]), float(euler[1]), float(euler[2]))


def draw_hud(
    rgb: np.ndarray,
    *,
    state: OnlineState,
    object_name: str,
    camera_fps: float,
    tracking_fps: float,
    latency_ms: float = 0.0,
    pose: Optional[np.ndarray] = None,
    pose_lost: bool = False,
    fail_count: int = 0,
    frame_label: str = "",
    in_place: bool = False,
) -> np.ndarray:
    """在 RGB 图像左上角绘制轻量半透明 HUD 信息条（仅混合顶部条带，零整帧临时拷贝）。"""
    if in_place and isinstance(rgb, np.ndarray) and rgb.dtype == np.uint8 and rgb.flags.c_contiguous:
        vis = rgb
    else:
        vis = np.array(rgb, dtype=np.uint8, copy=True, order="C")
    h, w = vis.shape[:2]
    bar_h = min(56, max(40, h // 10))
    bar = vis[:bar_h]
    bg_bar = np.empty_like(bar)
    bg_bar[:] = (18, 22, 28)
    cv2.addWeighted(bg_bar, 0.58, bar, 0.42, 0.0, dst=bar)

    if state == OnlineState.TRACKING and pose_lost:
        state_str = f"LOST ({fail_count})"
        state_color = (255, 80, 80)
    elif state == OnlineState.TRACKING:
        state_str = "TRACKING"
        state_color = (80, 255, 120)
    elif state in (
        OnlineState.LOADING_OBJECT,
        OnlineState.SEGMENTING,
        OnlineState.RECONSTRUCTING,
        OnlineState.REGISTERING,
    ):
        state_str = state.value.upper()
        state_color = (255, 200, 60)
    elif state == OnlineState.ONBOARDING:
        state_str = "ONBOARDING"
        state_color = (0, 210, 255)
    elif state == OnlineState.SEGMENTED:
        state_str = "SEGMENTED"
        state_color = (0, 230, 255)
    elif state == OnlineState.READY:
        state_str = "READY"
        state_color = (160, 230, 255)
    else:
        state_str = state.value.upper()
        state_color = (220, 220, 220)

    obj_str = object_name or "-"
    line1 = f"[{state_str}] obj={obj_str} | cam={camera_fps:.1f}fps"
    if state == OnlineState.TRACKING:
        line1 += f" | track={tracking_fps:.1f}fps ({latency_ms:.0f}ms)"
    if frame_label:
        line1 += f" | {frame_label}"

    cv2.putText(vis, line1, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.52, state_color, 1, cv2.LINE_AA)

    if pose is not None:
        t_m, euler_deg = pose_to_translation_and_euler_deg(pose)
        line2 = (
            f"t(mm): [{t_m[0]*1000:+.1f}, {t_m[1]*1000:+.1f}, {t_m[2]*1000:+.1f}]  "
            f"rot(deg): [{euler_deg[0]:+.1f}, {euler_deg[1]:+.1f}, {euler_deg[2]:+.1f}]"
        )
        cv2.putText(vis, line2, (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA)

    return vis


_validate_object_name = validate_object_name


def _compute_motion_signature(
    color_rgb: np.ndarray,
    depth_m: np.ndarray,
    max_depth_m: float = 1.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算轻量 96x72 RGB + 近景有效加权深度签名（~2ms CPU）。"""
    rgb_in = (
        np.repeat(color_rgb[..., None], 3, axis=2)
        if color_rgb.ndim == 2
        else color_rgb
    )
    rgb_s = cv2.resize(rgb_in, (96, 72), interpolation=cv2.INTER_AREA).astype(np.float32)

    valid = np.isfinite(depth_m) & (depth_m > 0.05) & (depth_m < float(max_depth_m))
    v_s = cv2.resize(valid.astype(np.float32), (96, 72), interpolation=cv2.INTER_AREA)
    d_s = cv2.resize(
        np.where(valid, depth_m, 0.0).astype(np.float32),
        (96, 72),
        interpolation=cv2.INTER_AREA,
    )
    ok = v_s > 0.6
    depth_s = np.zeros_like(d_s)
    depth_s[ok] = d_s[ok] / v_s[ok]
    return rgb_s, depth_s, ok


def _aligned_channel_diff(
    cur: np.ndarray,
    ref: np.ndarray,
    *,
    fallback_alpha: float = 1.0,
) -> Tuple[np.ndarray, float]:
    """前向稳健曝光增益/偏置对齐（兼容过曝截断与平滑低纹理桌面场景），返回归一化绝对差与增益系数。"""
    unsat = (ref > 4.0) & (ref < 246.0) & (cur > 4.0) & (cur < 246.0)
    used_unsat = int(unsat.sum()) >= max(500, ref.size // 2)
    if used_unsat:
        u0 = ref[unsat]
        u1 = cur[unsat]
    else:
        u0 = ref.ravel()
        u1 = cur.ravel()

    med0 = float(np.median(u0))
    med1 = float(np.median(u1))
    scale0 = float(np.median(np.abs(u0 - med0)))
    scale1 = float(np.median(np.abs(u1 - med1)))
    beta_mask = None if used_unsat else ((ref > 4.0) & (ref < 246.0) & (cur > 4.0) & (cur < 252.0))

    if scale0 > 6.0 and scale1 > 6.0:
        alpha = float(np.clip(scale1 / scale0, 0.4, 2.5))
    else:
        alpha = None
        # 当亮/暗背景占 >50% 且过曝/欠曝截断导致 med0/med1 偏置时，优先用未截断高纹理像素估计增益
        if (
            beta_mask is not None
            and (med0 <= 1.0 or med0 >= 254.0 or med1 <= 1.0 or med1 >= 254.0)
            and int(beta_mask.sum()) >= 32
        ):
            b0 = ref[beta_mask]
            b1 = cur[beta_mask]
            bs0 = float(np.median(np.abs(b0 - float(np.median(b0)))))
            bs1 = float(np.median(np.abs(b1 - float(np.median(b1)))))
            if bs0 > 4.0 and bs1 > 4.0:
                alpha = float(np.clip(bs1 / bs0, 0.4, 2.5))

        if alpha is None:
            # 平滑低纹理桌面（>50% 面积）下，基于偏离背景中位数的高对比度像素估计增益
            thresh0 = max(6.0, 4.0 * scale0)
            thresh1 = max(6.0, 4.0 * scale1)
            d0_hc = np.abs(u0 - med0)
            d1_hc = np.abs(u1 - med1)
            hc_both = (d0_hc > thresh0) & (d1_hc > thresh1)
            if int(hc_both.sum()) >= 32:
                hc_s0 = float(np.median(d0_hc[hc_both]))
                hc_s1 = float(np.median(d1_hc[hc_both]))
                if hc_s0 > 2.0 and hc_s1 > 2.0:
                    alpha = float(np.clip(hc_s1 / hc_s0, 0.4, 2.5))
                else:
                    alpha = float(fallback_alpha)
            elif scale0 > 2.0 and scale1 > 2.0:
                alpha = float(np.clip(scale1 / scale0, 0.4, 2.5))
            else:
                alpha = float(fallback_alpha)

    if used_unsat:
        beta = float(np.median(u1 - alpha * u0))
    elif beta_mask is not None and int(beta_mask.sum()) >= 32:
        beta = float(np.median(cur[beta_mask] - alpha * ref[beta_mask]))
    else:
        beta = float(np.median(u1 - alpha * u0))

    pred = np.clip(alpha * ref + beta, 0.0, 255.0)
    both_sat = ((ref >= 250.0) & (cur >= 250.0)) | ((ref <= 3.0) & (cur <= 3.0))
    dg = np.abs(cur - pred) / max(alpha, 0.6)
    dg[both_sat] = 0.0
    return dg, alpha


def _render_cutie_overlay(
    color_rgb: np.ndarray,
    mask_01: np.ndarray,
    bbox_2d: Optional[List[int]] = None,
) -> np.ndarray:
    """生成实时 Cutie 2D Mask 叠加预览图（掩码 + 绿色 2D 包围盒）。"""
    fg_u8 = (np.asarray(mask_01) > 0).astype(np.uint8)
    cutie_vis = render_mask_overlay(color_rgb, [fg_u8], scores=None)
    if bbox_2d is not None and is_valid_bbox(bbox_2d):
        x, y, w, h = (int(v) for v in bbox_2d)
        cv2.rectangle(cutie_vis, (x, y), (x + w, y + h), (80, 255, 120), 2)
    return cutie_vis


_MULTI_PALETTE = [
    (0, 255, 0), (255, 64, 64), (0, 160, 255), (255, 220, 0),
    (255, 64, 255), (0, 255, 220), (255, 140, 0), (160, 80, 255),
]


def _render_multi_cutie_overlay(
    color_rgb: np.ndarray,
    label_mask: np.ndarray,
    obj_names: List[str],
    obj_ids: Dict[str, int],
    bboxes_by_obj: Dict[str, List[int]],
) -> np.ndarray:
    """生成多物体彩色 Cutie 2D Mask 叠加预览图。"""
    vis = color_rgb.copy()
    lbl = np.asarray(label_mask)
    for i, name in enumerate(obj_names):
        oid = int(obj_ids.get(name, i + 1))
        col = _MULTI_PALETTE[i % len(_MULTI_PALETTE)]
        fg = (lbl == oid)
        if np.any(fg):
            vis[fg] = (0.55 * vis[fg].astype(np.float32) + 0.45 * np.array(col, dtype=np.float32)).astype(np.uint8)
        bb = bboxes_by_obj.get(name)
        if bb is not None and is_valid_bbox(bb):
            x, y, w, h = (int(v) for v in bb)
            cv2.rectangle(vis, (x, y), (x + w, y + h), col, 2)
            cv2.putText(vis, name, (x, max(16, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, col, 2)
    return vis


def _build_motion_roi_96x72(
    ref_mask: Optional[np.ndarray],
    cur_mask: Optional[np.ndarray],
) -> Optional[np.ndarray]:
    """基于上一采帧掩码与当前 Cutie 实时掩码构造 96x72 膨胀物体 ROI（屏蔽周边手部与远景背景）。"""
    parts: List[np.ndarray] = []
    for raw in (ref_mask, cur_mask):
        if raw is None:
            continue
        m = (np.asarray(raw) > 0).astype(np.uint8)
        if m.ndim == 3:
            m = m[..., 0]
        if m.ndim != 2 or not np.any(m):
            continue
        m_s = cv2.resize(m, (96, 72), interpolation=cv2.INTER_AREA) > 0
        if np.any(m_s):
            parts.append(m_s)
    if not parts:
        return None

    union = parts[0].copy()
    for p in parts[1:]:
        union |= p

    ys, xs = np.where(union)
    if len(ys) < 4:
        return None

    bw = int(xs.max() - xs.min() + 1)
    bh = int(ys.max() - ys.min() + 1)
    # 适度膨胀以覆盖 2–3cm 位移与物体轮廓，同时屏蔽远处入镜手部/手臂/背景变化
    pad = int(np.clip(round(0.30 * max(bw, bh)), 5, 14))
    ksize = 2 * pad + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    roi = cv2.dilate(union.astype(np.uint8), kernel, iterations=1) > 0
    return roi if int(roi.sum()) >= 16 else None


def _has_significant_motion(
    cur_sig: Tuple[np.ndarray, np.ndarray, np.ndarray],
    ref_sig: Tuple[np.ndarray, np.ndarray, np.ndarray],
    cfg: OnlineConfig,
    roi_mask: Optional[np.ndarray] = None,
) -> bool:
    """对比当前与上一采集帧签名，兼顾全局曝光/增益归一化与物体 ROI 内局部运动检测。"""
    c1, d1, ok1 = cur_sig
    c0, d0, ok0 = ref_sig

    if c1.ndim == 3 and c0.ndim == 3:
        g0 = 0.299 * c0[..., 0] + 0.587 * c0[..., 1] + 0.114 * c0[..., 2]
        g1 = 0.299 * c1[..., 0] + 0.587 * c1[..., 1] + 0.114 * c1[..., 2]
        dg_gray, alpha_g = _aligned_channel_diff(g1, g0)
        dg_max = dg_gray
        for ch in range(3):
            dch, _ = _aligned_channel_diff(c1[..., ch], c0[..., ch], fallback_alpha=alpha_g)
            dg_max = np.maximum(dg_max, dch)
    else:
        dg_gray, _ = _aligned_channel_diff(c1, c0)
        dg_max = dg_gray

    use_roi = (
        roi_mask is not None
        and roi_mask.shape == dg_gray.shape
        and int(np.asarray(roi_mask, dtype=bool).sum()) >= 16
    )
    roi = np.asarray(roi_mask, dtype=bool) if use_roi else None

    if roi is not None:
        rgb_mad = float(dg_gray[roi].mean())
        rgb_frac = float((dg_gray[roi] > 16.0).mean())
    else:
        rgb_mad = float(dg_gray.mean())
        rgb_frac = float((dg_gray > 16.0).mean())

    both = ok0 & ok1
    both_eval = (both & roi) if roi is not None else both
    if int(both_eval.sum()) >= 16:
        dz_vals = np.abs(d1[both_eval] - d0[both_eval])
        dz_mad = float(dz_vals.mean())
        dz_frac = float((dz_vals > 0.03).mean())
    else:
        dz_mad = 0.0
        dz_frac = 0.0

    # 在紧凑 ROI 内轮廓深度边缘抖动占比高于全图，因此 ROI 模式下放宽单像素轮廓抖动门槛
    if roi is not None:
        sil_xor = float(np.logical_xor(ok0, ok1)[roi].mean())
        sil_thresh = max(float(cfg.onboarding_silhouette_thresh), 0.12)
    else:
        sil_xor = float(np.logical_xor(ok0, ok1).mean())
        sil_thresh = float(cfg.onboarding_silhouette_thresh)

    # 9x9 空间局部滑窗（若提供 ROI，则严格限定在物体 ROI 内部，避免周边手部/背景误触发）
    ksize = 9
    if roi is not None:
        roi_f = roi.astype(np.float32)
        roi_mean = cv2.boxFilter(
            roi_f,
            -1,
            (ksize, ksize),
            normalize=True,
            borderType=cv2.BORDER_CONSTANT,
        )
        valid_rgb_patch = roi & (roi_mean >= 0.45)
        if np.any(valid_rgb_patch):
            hit_mean = cv2.boxFilter(
                (roi & (dg_max > 18.0)).astype(np.float32),
                -1,
                (ksize, ksize),
                normalize=True,
                borderType=cv2.BORDER_CONSTANT,
            )
            mad_mean = cv2.boxFilter(
                np.where(roi, dg_max, 0.0).astype(np.float32),
                -1,
                (ksize, ksize),
                normalize=True,
                borderType=cv2.BORDER_CONSTANT,
            )
            patch_rgb_frac = float((hit_mean[valid_rgb_patch] / roi_mean[valid_rgb_patch]).max())
            patch_rgb_mad = float((mad_mean[valid_rgb_patch] / roi_mean[valid_rgb_patch]).max())
        else:
            patch_rgb_frac = 0.0
            patch_rgb_mad = 0.0
    else:
        patch_rgb_frac = float(
            cv2.boxFilter(
                (dg_max > 18.0).astype(np.float32),
                -1,
                (ksize, ksize),
                normalize=True,
                borderType=cv2.BORDER_CONSTANT,
            ).max()
        )
        patch_rgb_mad = float(
            cv2.boxFilter(
                dg_max.astype(np.float32),
                -1,
                (ksize, ksize),
                normalize=True,
                borderType=cv2.BORDER_CONSTANT,
            ).max()
        )

    dz_map = np.where(both_eval, np.abs(d1 - d0), 0.0).astype(np.float32)
    both_mean = cv2.boxFilter(
        both_eval.astype(np.float32),
        -1,
        (ksize, ksize),
        normalize=True,
        borderType=cv2.BORDER_CONSTANT,
    )
    dz_hit_mean = cv2.boxFilter(
        (both_eval & (dz_map > 0.022)).astype(np.float32),
        -1,
        (ksize, ksize),
        normalize=True,
        borderType=cv2.BORDER_CONSTANT,
    )
    dz_sum_mean = cv2.boxFilter(
        dz_map,
        -1,
        (ksize, ksize),
        normalize=True,
        borderType=cv2.BORDER_CONSTANT,
    )
    valid_patch = both_mean >= 0.55
    if roi is not None:
        valid_patch = valid_patch & roi
    if np.any(valid_patch):
        patch_dz_frac = float((dz_hit_mean[valid_patch] / both_mean[valid_patch]).max())
        patch_dz_mad = float((dz_sum_mean[valid_patch] / both_mean[valid_patch]).max())
    else:
        patch_dz_frac = 0.0
        patch_dz_mad = 0.0

    return bool(
        rgb_frac >= float(cfg.onboarding_rgb_changed_thresh)
        or rgb_mad >= float(cfg.onboarding_rgb_mad_thresh)
        or dz_mad >= float(cfg.onboarding_depth_mad_thresh)
        or dz_frac >= float(cfg.onboarding_depth_changed_thresh)
        or sil_xor >= sil_thresh
        or (patch_rgb_frac >= 0.28 and patch_rgb_mad >= 16.0)
        or (patch_dz_frac >= 0.30 and patch_dz_mad >= 0.018)
    )


def _orthogonalize_se3(T: np.ndarray) -> np.ndarray:
    out = np.array(T, dtype=np.float64, copy=True)
    U, _, Vt = np.linalg.svd(out[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    out[:3, :3] = R
    out[3, :] = [0.0, 0.0, 0.0, 1.0]
    return out


def _fallback_foreground_mask(
    frame: RGBDFrame,
    prev_mask: Optional[np.ndarray],
    prev_z_med: Optional[float],
) -> np.ndarray:
    """无 Cutie 时的纯 NumPy/OpenCV 轻量深度带 ROI 前景掩码回退。"""
    h, w = frame.depth_m.shape[:2]
    if prev_mask is None or not np.any(prev_mask > 0):
        return np.zeros((h, w), dtype=np.uint8)

    prev_bin = (np.asarray(prev_mask) > 0).astype(np.uint8)
    if prev_bin.shape[:2] != (h, w):
        prev_bin = cv2.resize(prev_bin, (w, h), interpolation=cv2.INTER_NEAREST)

    ys, xs = np.where(prev_bin > 0)
    if len(ys) == 0:
        return np.zeros((h, w), dtype=np.uint8)

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    margin = max(24, int(0.25 * max(x1 - x0, y1 - y0)))
    rx0 = max(0, x0 - margin)
    rx1 = min(w, x1 + margin)
    ry0 = max(0, y0 - margin)
    ry1 = min(h, y1 + margin)

    d_roi = frame.depth_m[ry0:ry1, rx0:rx1]
    valid = np.isfinite(d_roi) & (d_roi > 0.05) & (d_roi < 5.0)
    if prev_z_med is not None and np.isfinite(prev_z_med):
        valid = valid & (np.abs(d_roi - float(prev_z_med)) <= 0.12)

    roi_u8 = valid.astype(np.uint8)
    if int(roi_u8.sum()) >= 20:
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(roi_u8, connectivity=8)
        if num_labels > 1:
            best_lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            out = np.zeros((h, w), dtype=np.uint8)
            out[ry0:ry1, rx0:rx1] = (labels == best_lbl).astype(np.uint8)
            return out
    return prev_bin


def _extract_preview_points(
    frame: RGBDFrame,
    mask_01: np.ndarray,
    max_points: int = 600,
) -> Tuple[np.ndarray, np.ndarray, Optional[float]]:
    """对前景掩码应用 MAD 深度带过滤并反投影至相机坐标（米）。"""
    h, w = frame.depth_m.shape[:2]
    m = (np.asarray(mask_01) > 0).astype(np.uint8)
    if m.shape[:2] != (h, w):
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)

    d = frame.depth_m
    valid = (m > 0) & np.isfinite(d) & (d > 0.05) & (d < 5.0)
    if int(valid.sum()) < 16:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8), None

    z_vals = d[valid]
    z_med = float(np.median(z_vals))
    mad = float(np.median(np.abs(z_vals - z_med)))
    band = float(np.clip(max(0.08, 4.5 * mad), 0.08, 0.22))
    valid = valid & (np.abs(d - z_med) <= band)

    ys, xs = np.where(valid)
    if len(ys) < 16:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8), z_med

    if len(ys) > max_points:
        sel = np.linspace(0, len(ys) - 1, max_points, dtype=int)
        ys = ys[sel]
        xs = xs[sel]

    K = np.asarray(frame.K, dtype=np.float64).reshape(3, 3)
    fx = max(float(K[0, 0]), 1e-6)
    fy = max(float(K[1, 1]), 1e-6)
    cx = float(K[0, 2])
    cy = float(K[1, 2])

    z = d[ys, xs].astype(np.float64)
    x = (xs.astype(np.float64) - cx) * z / fx
    y = (ys.astype(np.float64) - cy) * z / fy
    pts = np.stack([x, y, z], axis=1).astype(np.float32)
    cols = np.ascontiguousarray(frame.color_rgb[ys, xs], dtype=np.uint8)
    return pts, cols, z_med


def _estimate_preview_pose(
    pts_cam: np.ndarray,
    ref_points_ob: np.ndarray,
    prev_pose: Optional[np.ndarray],
    cols_cam: Optional[np.ndarray] = None,
    ref_colors: Optional[np.ndarray] = None,
) -> np.ndarray:
    """估计轻量增量预览相机位姿 T_cam_in_ob（质心对齐初值 + 法向 Point-to-Plane / Colored ICP）。"""
    if prev_pose is None:
        c0 = pts_cam.mean(axis=0).astype(np.float64)
        T0 = np.eye(4, dtype=np.float32)
        T0[:3, 3] = (-c0).astype(np.float32)
        return T0

    R_prev = np.asarray(prev_pose[:3, :3], dtype=np.float64)
    c_cur = pts_cam.mean(axis=0).astype(np.float64)
    c_ref = (
        ref_points_ob.mean(axis=0).astype(np.float64)
        if len(ref_points_ob) > 0
        else np.zeros(3, dtype=np.float64)
    )
    T_init = np.eye(4, dtype=np.float64)
    T_init[:3, :3] = R_prev
    T_init[:3, 3] = c_ref - R_prev @ c_cur

    if len(pts_cam) >= 30 and len(ref_points_ob) >= 30:
        try:
            import open3d as o3d

            src_pcd = o3d.geometry.PointCloud()
            src_pcd.points = o3d.utility.Vector3dVector(pts_cam.astype(np.float64))
            tgt_pcd = o3d.geometry.PointCloud()
            tgt_pcd.points = o3d.utility.Vector3dVector(ref_points_ob.astype(np.float64))

            has_color = (
                cols_cam is not None
                and ref_colors is not None
                and len(cols_cam) == len(pts_cam)
                and len(ref_colors) == len(ref_points_ob)
            )
            if has_color:
                src_pcd.colors = o3d.utility.Vector3dVector(
                    np.asarray(cols_cam, dtype=np.float64) / 255.0
                )
                tgt_pcd.colors = o3d.utility.Vector3dVector(
                    np.asarray(ref_colors, dtype=np.float64) / 255.0
                )

            normal_param = o3d.geometry.KDTreeSearchParamHybrid(radius=0.025, max_nn=20)
            src_pcd.estimate_normals(search_param=normal_param)
            src_pcd.orient_normals_towards_camera_location(np.zeros(3, dtype=np.float64))
            tgt_pcd.estimate_normals(search_param=normal_param)

            # Stage 1: 粗配准（Point-to-Plane，比纯 Point-to-Point 对旋转更敏感）
            try:
                loss = o3d.pipelines.registration.HuberLoss(k=0.015)
                est_p2l = o3d.pipelines.registration.TransformationEstimationPointToPlane(loss)
            except Exception:
                est_p2l = o3d.pipelines.registration.TransformationEstimationPointToPlane()

            reg = o3d.pipelines.registration.registration_icp(
                src_pcd,
                tgt_pcd,
                0.035,
                T_init,
                est_p2l,
                o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=25),
            )
            T_best = np.asarray(reg.transformation, dtype=np.float64)
            best_fitness = float(getattr(reg, "fitness", 0.0))

            # Stage 2: 若具备颜色信息，叠加一轮 Colored ICP 细配准以抑制对称/平面物体旋转滑动
            if has_color and np.all(np.isfinite(T_best)) and best_fitness >= 0.15:
                try:
                    reg_col = o3d.pipelines.registration.registration_colored_icp(
                        src_pcd,
                        tgt_pcd,
                        0.018,
                        _orthogonalize_se3(T_best),
                        o3d.pipelines.registration.TransformationEstimationForColoredICP(),
                        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=15),
                    )
                    T_col = np.asarray(reg_col.transformation, dtype=np.float64)
                    col_fit = float(getattr(reg_col, "fitness", 0.0))
                    if np.all(np.isfinite(T_col)) and col_fit >= max(0.15, 0.7 * best_fitness):
                        T_best = T_col
                        best_fitness = col_fit
                except Exception:
                    pass

            if np.all(np.isfinite(T_best)):
                T_icp = _orthogonalize_se3(T_best)
                if best_fitness >= 0.15:
                    R_rel = T_init[:3, :3].T @ T_icp[:3, :3]
                    cos_th = float(np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0))
                    rot_delta_deg = float(np.degrees(np.arccos(cos_th)))
                    trans_delta = float(np.linalg.norm(T_icp[:3, 3] - T_init[:3, 3]))
                    if trans_delta <= 0.15 and (rot_delta_deg <= 60.0 or best_fitness >= 0.45):
                        return T_icp.astype(np.float32)
        except Exception:
            pass

    return T_init.astype(np.float32)


def _downsample_preview_points(
    pts: np.ndarray,
    cols: np.ndarray,
    max_total: int = 4000,
) -> Tuple[np.ndarray, np.ndarray]:
    """纯 NumPy 体素去重 + 确定性步长下采样，严格保证点云 <= max_total。"""
    if len(pts) <= max_total:
        return (
            np.ascontiguousarray(pts, dtype=np.float32),
            np.ascontiguousarray(cols, dtype=np.uint8),
        )

    extent = float(np.max(pts.max(axis=0) - pts.min(axis=0))) if len(pts) > 0 else 0.1
    voxel = max(0.003, extent / 60.0)
    keys = np.floor(pts / voxel).astype(np.int64)
    _, keep_idx = np.unique(keys, axis=0, return_index=True)
    keep_idx.sort()
    pts = pts[keep_idx]
    cols = cols[keep_idx]

    if len(pts) > max_total:
        sel = np.linspace(0, len(pts) - 1, max_total, dtype=int)
        pts = pts[sel]
        cols = cols[sel]

    return (
        np.ascontiguousarray(pts, dtype=np.float32),
        np.ascontiguousarray(cols, dtype=np.uint8),
    )


def _extract_mesh_preview_data(
    mesh: Any,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """提取重建后网格的顶点、三角面与顶点颜色用于预览快照。"""
    verts = np.ascontiguousarray(mesh.vertices, dtype=np.float32)
    faces = np.ascontiguousarray(mesh.faces, dtype=np.int32)
    vcols: Optional[np.ndarray] = None
    try:
        visual = getattr(mesh, "visual", None)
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
    return verts, faces, vcols


def _format_recon_summary(recon: Any, requested_method: str) -> str:
    """将 ReconstructionResult 的实际重建引擎与拓扑健康指标格式化为中文状态摘要。"""
    metrics = getattr(recon, "metrics", None)
    m_dict = metrics if isinstance(metrics, dict) else {}
    kf_raw = getattr(recon, "keyframe_indices", None)
    kf_list = list(kf_raw) if isinstance(kf_raw, (list, tuple)) else []

    actual = str(m_dict.get("recon_method") or requested_method or "auto")
    engine_labels = {
        "sam3d": "sam3d (Meta SAM 3D Objects 1-View)",
        "sam3d_hybrid": "sam3d_hybrid (SAM 3D + Multi-View Refine & UV)",
        "single_view_depth_hull": "single_view_depth_hull (单帧深度拉伸回退)",
        "2dgs": "2dgs (gsplat + UV)",
        "tsdf_nvdiffrast": "tsdf_nvdiffrast (TSDF + nvdiffrast)",
        "bundlesdf": "bundlesdf (Legacy NOM)",
    }
    label = engine_labels.get(actual, actual)
    if actual in ("sam3d", "single_view_depth_hull") and len(kf_list) >= 1:
        try:
            k_idx = int(kf_list[0])
            label = f"{label[:-1]}, 选帧 #{k_idx})" if label.endswith(")") else f"{label} (选帧 #{k_idx})"
        except (TypeError, ValueError):
            pass
    elif actual in ("sam3d_hybrid", "2dgs", "tsdf_nvdiffrast", "bundlesdf") and len(kf_list) >= 1:
        label = f"{label[:-1]}, {len(kf_list)} 关键帧)" if label.endswith(")") else f"{label} ({len(kf_list)} 关键帧)"

    parts: List[str] = [f"引擎: {label}"]
    if "sam3d_used" in m_dict:
        parts.append(f"sam3d_used={bool(m_dict['sam3d_used'])}")
    if "is_watertight" in m_dict:
        parts.append(f"watertight={bool(m_dict['is_watertight'])}")
    if "n_components" in m_dict:
        try:
            parts.append(f"comps={int(m_dict['n_components'])}")
        except (TypeError, ValueError):
            pass
    return "，".join(parts)


class OnlinePoseBackend:
    """单物体在线 6-DoF 估计与追踪后端（兼容 RealSense 与离线回放源）。"""

    AUX_MODE_CNOS = "cnos"
    AUX_MODE_CUTIE = "cutie"
    AUX_MODE_DEPTH = "depth"

    def __init__(
        self,
        source: FrameSource,
        config: Optional[OnlineConfig] = None,
        *,
        cnos_service: Optional[CNOSService] = None,
        model_pool: Optional[TrackingModelPool] = None,
        on_main_rgb: Optional[Callable[[np.ndarray], None]] = None,
        on_aux_rgb: Optional[Callable[[Optional[np.ndarray]], None]] = None,
        on_telemetry: Optional[Callable[[TrackingTelemetry], None]] = None,
        on_status: Optional[Callable[[str], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ):
        self.source = source
        self.config = replace(config) if config is not None else OnlineConfig()
        self.config.validate()

        self._cnos = cnos_service if cnos_service is not None else CNOSService(
            cache_dir=self.config.cache_dir,
            default_stability_score_thresh=self.config.stability_score_thresh,
        )
        self._pool = model_pool if model_pool is not None else TrackingModelPool(
            cutie_seg_threshold=self.config.cutie_seg_threshold,
            erosion_size=self.config.erosion_size,
        )

        self._on_main_rgb = on_main_rgb
        self._on_aux_rgb = on_aux_rgb
        self._on_telemetry = on_telemetry
        self._on_status = on_status
        self._on_error = on_error

        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._recon_cancel_evt = threading.Event()
        self._frame_cond = threading.Condition(self._lock)
        self._cmd_queue: "queue.Queue[Tuple[str, Dict[str, Any]]]" = queue.Queue()

        self._camera_thread: Optional[threading.Thread] = None
        self._worker_thread: Optional[threading.Thread] = None
        # Phase 3 异步渲染解耦线程（单槽丢旧帧，绝不阻塞 GPU 追踪热路径）
        self._vis_lock = threading.Lock()
        self._vis_cond = threading.Condition(self._vis_lock)
        self._vis_pending: Optional[Dict[str, Any]] = None
        self._vis_stop: bool = False
        self._vis_thread: Optional[threading.Thread] = None
        # Phase 3 ZeroMQ 位姿发布器与预热状态
        self._pose_publisher: Optional[Any] = None
        self._compile_warmup_state: str = ""
        self._onboarding_coverage_bins: int = 0
        self._onboarding_coverage_pct: float = 0.0
        self._last_track_frame_ts: Optional[float] = None
        self._last_online_redetect_ts: float = 0.0

        # 运行态字段（受 _lock 保护）
        self._session_gen: int = 0
        self._pose_gen: int = 0
        self._state: OnlineState = OnlineState.STOPPED
        self._mode: str = str(self.config.mode)
        self._aux_mode: str = self.AUX_MODE_CNOS
        self._aux_mode_gen: int = 0
        self._object_name: str = ""
        self._object_asset: Optional[ObjectAsset] = None
        self._track = None
        # Phase 2 多物体状态（单物体时 len(_active_objects) <= 1，_track 始终与主目标同步）
        self._active_objects: List[str] = []
        self._tracks: Dict[str, Any] = {}
        self._object_ids: Dict[str, int] = {}
        self._captured_masks: Dict[str, np.ndarray] = {}
        self._last_poses: Dict[str, Optional[np.ndarray]] = {}
        self._last_bboxes: Dict[str, List[int]] = {}
        self._last_fail_counts: Dict[str, int] = {}
        self._last_redetect_ts_by_obj: Dict[str, float] = {}

        self._latest_frame: Optional[RGBDFrame] = None
        self._latest_frame_seq: int = 0
        self._last_tracked_seq: int = -1

        self._captured_frame: Optional[RGBDFrame] = None
        self._captured_frame_seq: int = -1
        self._captured_mask: Optional[np.ndarray] = None
        self._last_seg_overlay: Optional[np.ndarray] = None
        self._last_cnos_overlay: Optional[np.ndarray] = None
        self._last_cutie_overlay: Optional[np.ndarray] = None
        self._last_cutie_overlay_seq: int = -1
        self._last_cnos_score: Optional[float] = None
        self._last_cnos_ms: Optional[float] = None

        # 实时 Cutie 2D Mask 状态（受 _lock 保护；tracker_2d 调用仅在 _worker_loop 执行）
        self._live_cutie_gen: int = 0
        self._live_cutie_active: bool = False
        self._live_cutie_frame: Optional[RGBDFrame] = None
        self._live_cutie_frame_seq: int = -1
        self._live_cutie_mask: Optional[np.ndarray] = None
        self._live_cutie_has_valid_mask: bool = False
        self._live_cutie_bbox: List[int] = list(LOST_BBOX)

        # Model-free (SAM2 + Cutie + NOM) 运行态
        self._sam2_segmentor = None
        self._onboarding_frames: List[RGBDFrame] = []
        self._onboarding_masks: List[Optional[np.ndarray]] = []
        self._onboarding_frame_seqs: List[int] = []
        self._onboarding_init_mask: Optional[np.ndarray] = None
        self._onboarding_auto_collect: bool = False
        self._onboarding_last_seq: int = -1
        self._onboarding_last_capture_ts: float = 0.0
        self._onboarding_last_capture_idx: int = -1
        self._onboarding_sample_counter: int = 0
        self._onboarding_session_id: int = 0
        self._onboarding_last_sig: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        self._onboarding_max_depth_m: float = 1.5
        self._onboarding_motion_status: str = "stationary"
        self._onboarding_preview_version: int = 0
        self._onboarding_preview: Optional[Dict[str, Any]] = None
        self._reconstructed_mesh = None
        self._reconstructed_mesh_path: Optional[str] = None
        self._reconstructed_cam_poses: Optional[np.ndarray] = None
        self._recon_reg_frame: Optional[RGBDFrame] = None
        self._recon_reg_mask: Optional[np.ndarray] = None
        self._recon_cnos_ready_key: Optional[Tuple[str, int]] = None

        # 工作线程私有状态（仅 _worker_loop 读写）
        self._worker_cutie_gen: int = -1
        self._worker_cutie_initialized: bool = False
        self._worker_cutie_failed: bool = False
        self._worker_cutie_last_seq: int = -1
        self._preview_session_id: int = -1
        self._preview_processed_count: int = 0
        self._preview_points: np.ndarray = np.zeros((0, 3), dtype=np.float32)
        self._preview_colors: np.ndarray = np.zeros((0, 3), dtype=np.uint8)
        self._preview_cam_poses: List[np.ndarray] = []
        self._preview_last_pose: Optional[np.ndarray] = None
        self._preview_last_mask: Optional[np.ndarray] = None
        self._preview_last_z_med: Optional[float] = None
        self._preview_cutie_initialized: bool = False
        self._preview_cutie_failed: bool = False

        self._camera_fps: float = 0.0
        self._tracking_fps: float = 0.0
        self._last_pose: Optional[np.ndarray] = None
        self._last_bbox: List[int] = list(LOST_BBOX)
        self._last_latency_ms: float = 0.0
        self._last_fail_count: int = 0
        self._last_telemetry_ts: float = 0.0

    # =========================
    # 生命周期管理
    # =========================
    def _drain_cmd_queue(self) -> None:
        while True:
            try:
                self._cmd_queue.get_nowait()
            except queue.Empty:
                break

    def start(self) -> None:
        """打开帧源并启动相机采集与 GPU 工作线程。"""
        with self._lock:
            if self.is_running():
                return
            prev_threads = [
                t for t in (self._camera_thread, self._worker_thread, self._vis_thread)
                if t is not None and t.is_alive()
            ]
            if prev_threads:
                self._stop_evt.set()
                self._frame_cond.notify_all()
        if prev_threads:
            with self._vis_cond:
                self._vis_stop = True
                self._vis_cond.notify_all()
            deadline = time.monotonic() + 5.0
            for t in prev_threads:
                remain = deadline - time.monotonic()
                if remain > 0.0:
                    t.join(timeout=remain)
            still_alive = [t.name for t in prev_threads if t.is_alive()]
            if still_alive:
                raise RuntimeError(
                    f"上一轮在线后台线程尚未退出（{', '.join(still_alive)}），拒绝重复启动以避免双 GPU Worker 并发。"
                )

        with self._lock:
            if self.is_running():
                return
            self._stop_evt.clear()
            self._recon_cancel_evt.clear()
            self._drain_cmd_queue()
            self._reset_session_state_locked()
            self._latest_frame = None
            self._latest_frame_seq = 0
            self._last_tracked_seq = -1
            self._camera_fps = 0.0
            self._last_telemetry_ts = 0.0
            if self._worker_thread is None or not self._worker_thread.is_alive():
                self._worker_cutie_gen = -1
                self._worker_cutie_initialized = False
                self._worker_cutie_failed = False
                self._worker_cutie_last_seq = -1
                self._preview_session_id = -1
                self._preview_processed_count = 0
                self._preview_points = np.zeros((0, 3), dtype=np.float32)
                self._preview_colors = np.zeros((0, 3), dtype=np.uint8)
                self._preview_cam_poses = []
                self._preview_last_pose = None
                self._preview_last_mask = None
                self._preview_last_z_med = None
                self._preview_cutie_initialized = False
                self._preview_cutie_failed = False

        try:
            self.source.start()
        except Exception as e:
            self._set_state(OnlineState.ERROR)
            self._emit_error(f"启动帧源失败：{e}")
            raise

        pub_ep = str(getattr(self.config, "pose_pub_endpoint", "") or "").strip()
        if pub_ep:
            if ZeroMQPosePublisher is None:
                self._emit_error("未安装 pyzmq，无法启用 --pose-pub ZeroMQ 位姿发布。")
            else:
                try:
                    he_path = str(getattr(self.config, "hand_eye_path", "") or "").strip()
                    T_bc = load_hand_eye_matrix(he_path) if (he_path and callable(load_hand_eye_matrix)) else None
                    self._pose_publisher = ZeroMQPosePublisher(pub_ep, hand_eye_matrix=T_bc)
                    he_tag = f"（已加载手眼标定 {os.path.basename(he_path)}）" if T_bc is not None else ""
                    self._emit_status(f"ZeroMQ 位姿发布已绑定：{pub_ep}{he_tag}")
                except Exception as exc_pub:
                    self._pose_publisher = None
                    self._emit_error(f"初始化 ZeroMQ 位姿发布失败：{exc_pub}")

        with self._vis_cond:
            self._vis_stop = False
            self._vis_pending = None
        with self._lock:
            self._drain_cmd_queue()
            self._state = OnlineState.IDLE
            self._camera_thread = threading.Thread(
                target=self._camera_loop, name="OnlineCameraLoop", daemon=True
            )
            self._worker_thread = threading.Thread(
                target=self._worker_loop, name="OnlineGPUWorker", daemon=True
            )
            self._vis_thread = threading.Thread(
                target=self._vis_loop, name="OnlineVisWorker", daemon=True
            )
            self._camera_thread.start()
            self._worker_thread.start()
            self._vis_thread.start()

        self._emit_status(f"帧源已就绪：{self.source.source_info}")
        self._push_telemetry(force=True)

    def clear_callbacks(self) -> None:
        """清空外部回调引用，防止 UI 销毁后继续派发。"""
        with self._lock:
            self._on_main_rgb = None
            self._on_aux_rgb = None
            self._on_telemetry = None
            self._on_status = None
            self._on_error = None

    def stop(self, wait: bool = True, timeout: float = 15.0) -> None:
        """幂等停止所有线程并关闭帧源。"""
        with self._lock:
            prev_state = self._state
            worker = self._worker_thread
            cam = self._camera_thread
            vis_th = self._vis_thread
            worker_alive = worker is not None and worker.is_alive()

        self._stop_evt.set()
        self._recon_cancel_evt.set()
        with self._frame_cond:
            self._onboarding_auto_collect = False
            self._frame_cond.notify_all()
        self._drain_cmd_queue()
        if worker_alive:
            self._cmd_queue.put(("__stop__", {}))

        if wait:
            deadline = time.monotonic() + max(0.0, float(timeout))
            for th in (cam, worker):
                if th is not None and th.is_alive() and th is not threading.current_thread():
                    rem = max(0.05, deadline - time.monotonic())
                    th.join(timeout=rem)
                    if th.is_alive():
                        logging.warning(f"线程 {th.name} 未在 {timeout:.1f}s 内退出")

        with self._vis_cond:
            self._vis_stop = True
            self._vis_pending = None
            self._vis_cond.notify_all()
        if wait and vis_th is not None and vis_th.is_alive() and vis_th is not threading.current_thread():
            vis_th.join(timeout=1.5)
            if vis_th.is_alive():
                logging.warning(f"线程 {vis_th.name} 未在 1.5s 内退出")

        pub = self._pose_publisher
        self._pose_publisher = None
        if pub is not None:
            try:
                pub.close()
            except Exception as exc_pc:
                logging.debug(f"关闭 ZeroMQPosePublisher 异常：{exc_pc}")

        seg = None
        with self._lock:
            worker_still_alive = worker is not None and worker.is_alive()
            if not worker_still_alive:
                seg = self._sam2_segmentor
                self._sam2_segmentor = None
            self._session_gen += 1
            self._pose_gen += 1
            self._aux_mode_gen += 1
        if seg is not None and hasattr(seg, "cleanup"):
            try:
                seg.cleanup()
            except Exception as e:
                logging.warning(f"清理 Sam2PromptSegmentor 时出现异常：{e}")

        self.source.close()
        with self._lock:
            if cam is None or not cam.is_alive():
                self._camera_thread = None
            if worker is None or not worker.is_alive():
                self._worker_thread = None
            if vis_th is None or not vis_th.is_alive():
                self._vis_thread = None
            self._onboarding_coverage_bins = 0
            self._onboarding_coverage_pct = 0.0
            self._onboarding_session_id += 1
            self._onboarding_frames.clear()
            self._onboarding_masks.clear()
            self._onboarding_frame_seqs.clear()
            self._onboarding_init_mask = None
            self._onboarding_auto_collect = False
            self._onboarding_last_seq = -1
            self._onboarding_last_capture_ts = 0.0
            self._onboarding_last_capture_idx = -1
            self._onboarding_sample_counter = 0
            self._onboarding_last_sig = None
            self._onboarding_max_depth_m = 1.5
            self._onboarding_motion_status = "stationary"
            self._onboarding_preview = None
            self._live_cutie_gen += 1
            self._live_cutie_active = False
            self._live_cutie_frame = None
            self._live_cutie_frame_seq = -1
            self._live_cutie_mask = None
            self._live_cutie_has_valid_mask = False
            self._live_cutie_bbox = list(LOST_BBOX)
            self._last_cutie_overlay = None
            self._last_cutie_overlay_seq = -1
            if worker is None or not worker.is_alive():
                self._worker_cutie_gen = -1
                self._worker_cutie_initialized = False
                self._worker_cutie_failed = False
                self._worker_cutie_last_seq = -1
                self._preview_session_id = -1
                self._preview_processed_count = 0
                self._preview_points = np.zeros((0, 3), dtype=np.float32)
                self._preview_colors = np.zeros((0, 3), dtype=np.uint8)
                self._preview_cam_poses = []
                self._preview_last_pose = None
                self._preview_last_mask = None
                self._preview_last_z_med = None
                self._preview_cutie_initialized = False
                self._preview_cutie_failed = False
            self._state = OnlineState.STOPPED
            self._drain_cmd_queue()
        if prev_state != OnlineState.STOPPED:
            self._push_telemetry(force=True)

    def is_running(self) -> bool:
        with self._lock:
            return (
                not self._stop_evt.is_set()
                and self._camera_thread is not None
                and self._camera_thread.is_alive()
                and self._worker_thread is not None
                and self._worker_thread.is_alive()
            )

    @property
    def state(self) -> OnlineState:
        with self._lock:
            return self._state

    @property
    def mode(self) -> str:
        with self._lock:
            return self._mode

    def _clear_live_cutie_locked(self) -> None:
        self._live_cutie_gen += 1
        self._aux_mode_gen += 1
        self._live_cutie_active = False
        self._live_cutie_frame = None
        self._live_cutie_frame_seq = -1
        self._live_cutie_mask = None
        self._live_cutie_has_valid_mask = False
        self._live_cutie_bbox = list(LOST_BBOX)
        self._last_cutie_overlay = None
        self._last_cutie_overlay_seq = -1

    def _set_seg_overlay_locked(self, overlay: Optional[np.ndarray]) -> None:
        self._last_seg_overlay = overlay
        self._last_cnos_overlay = overlay

    def _reset_session_state_locked(self) -> None:
        self._session_gen += 1
        self._pose_gen += 1
        self._object_name = ""
        self._object_asset = None
        self._track = None
        self._active_objects = []
        self._tracks = {}
        self._object_ids = {}
        self._captured_masks = {}
        self._last_poses = {}
        self._last_bboxes = {}
        self._last_fail_counts = {}
        self._last_redetect_ts_by_obj = {}
        self._last_track_frame_ts = None
        self._last_online_redetect_ts = 0.0
        self._captured_frame = None
        self._captured_frame_seq = -1
        self._captured_mask = None
        self._set_seg_overlay_locked(None)
        self._clear_live_cutie_locked()
        self._last_cnos_score = None
        self._last_cnos_ms = None
        self._last_pose = None
        self._last_bbox = list(LOST_BBOX)
        self._last_latency_ms = 0.0
        self._last_fail_count = 0
        self._tracking_fps = 0.0
        self._onboarding_session_id += 1
        self._onboarding_frames.clear()
        self._onboarding_masks.clear()
        self._onboarding_frame_seqs.clear()
        self._onboarding_init_mask = None
        self._onboarding_auto_collect = False
        self._onboarding_last_seq = -1
        self._onboarding_last_capture_ts = 0.0
        self._onboarding_last_capture_idx = -1
        self._onboarding_sample_counter = 0
        self._onboarding_last_sig = None
        self._onboarding_max_depth_m = 1.5
        self._onboarding_motion_status = "stationary"
        self._onboarding_preview = None
        self._onboarding_coverage_bins = 0
        self._onboarding_coverage_pct = 0.0
        self._reconstructed_mesh = None
        self._reconstructed_mesh_path = None
        self._reconstructed_cam_poses = None
        self._recon_reg_frame = None
        self._recon_reg_mask = None
        self._recon_cnos_ready_key = None

    def _build_preview_snapshot_locked(
        self,
        *,
        points_xyz: np.ndarray,
        colors_rgb: np.ndarray,
        cam_poses: np.ndarray,
        mesh_vertices: Optional[np.ndarray] = None,
        mesh_faces: Optional[np.ndarray] = None,
        mesh_vertex_colors: Optional[np.ndarray] = None,
        collected_count: Optional[int] = None,
        target_count: Optional[int] = None,
        motion_status: Optional[str] = None,
    ) -> Dict[str, Any]:
        self._onboarding_preview_version += 1
        n_collected = len(self._onboarding_frames) if collected_count is None else int(collected_count)
        n_target = (
            int(self.config.onboarding_max_frames)
            if target_count is None
            else int(target_count)
        )
        m_status = self._onboarding_motion_status if motion_status is None else str(motion_status)

        pts_copy = np.array(points_xyz, dtype=np.float32, copy=True, order="C")
        pts_copy.setflags(write=False)
        cols_copy = np.array(colors_rgb, dtype=np.uint8, copy=True, order="C")
        cols_copy.setflags(write=False)
        poses_copy = np.array(
            np.asarray(cam_poses, dtype=np.float32).reshape(-1, 4, 4),
            dtype=np.float32,
            copy=True,
            order="C",
        )
        poses_copy.setflags(write=False)
        cov_bins, cov_pct = self._compute_azimuth_coverage(poses_copy, total_bins=12)
        self._onboarding_coverage_bins = cov_bins
        self._onboarding_coverage_pct = cov_pct

        mv_copy = None
        if mesh_vertices is not None:
            mv_copy = np.array(mesh_vertices, dtype=np.float32, copy=True, order="C")
            mv_copy.setflags(write=False)
        mf_copy = None
        if mesh_faces is not None:
            mf_copy = np.array(mesh_faces, dtype=np.int32, copy=True, order="C")
            mf_copy.setflags(write=False)
        mvc_copy = None
        if mesh_vertex_colors is not None:
            mvc_copy = np.array(mesh_vertex_colors, dtype=np.uint8, copy=True, order="C")
            mvc_copy.setflags(write=False)

        snap = {
            "version": int(self._onboarding_preview_version),
            "geom_version": int(self._onboarding_preview_version),
            "points_xyz": pts_copy,
            "colors_rgb": cols_copy,
            "cam_poses": poses_copy,
            "mesh_vertices": mv_copy,
            "mesh_faces": mf_copy,
            "mesh_vertex_colors": mvc_copy,
            "collected_count": n_collected,
            "target_count": n_target,
            "motion_status": m_status,
        }
        self._onboarding_preview = snap
        return snap

    @staticmethod
    def _compute_azimuth_coverage(cam_poses: np.ndarray, total_bins: int = 12) -> Tuple[int, float]:
        """根据预览相机位姿估计 360° 视角方位覆盖扇区数与百分比（兼容水平 XZ、垂直 YZ 及任意斜大圆绕拍，防正面浅锥虚报）。"""
        arr = np.asarray(cam_poses, dtype=np.float64)
        if arr.ndim != 3 or arr.shape[0] == 0 or arr.shape[1:] != (4, 4):
            return 0, 0.0
        # T_ob_from_cam 中 t = T[:3, 3] 为物体质心坐标系下的相机中心向量
        vecs = arr[:, :3, 3]
        norms = np.linalg.norm(vecs, axis=1)
        valid = np.isfinite(norms) & (norms > 1e-4)
        if not np.any(valid):
            return 0, 0.0
        v = vecs[valid]
        vn = norms[valid]
        u = v / vn[:, None]
        bins = max(4, int(total_bins))
        if len(u) == 1:
            return 1, round(100.0 / float(bins), 1)

        # 最大两两视角球面张角（度）与围绕平均视线的锥角检查，杜绝 22° 正面画圈浅锥虚报 100%
        cos_mat = np.clip(u @ u.T, -1.0, 1.0)
        max_span_deg = float(np.rad2deg(np.arccos(float(np.min(cos_mat)))))
        mean_vec = np.mean(u, axis=0)
        mean_norm = float(np.linalg.norm(mean_vec))
        narrow_cone_cap = bins
        if mean_norm > 1e-6:
            mean_dir = mean_vec / mean_norm
            min_cos_to_mean = float(np.min(np.clip(u @ mean_dir, -1.0, 1.0)))
            half_cone_deg = float(np.rad2deg(np.arccos(min_cos_to_mean)))
            if half_cone_deg < 35.0:
                narrow_cone_cap = max(1, int(np.ceil(max_span_deg / (360.0 / float(bins)))))

        def _plane_bins(e1: np.ndarray, e2: np.ndarray) -> int:
            p1 = u @ e1
            p2 = u @ e2
            r_proj = np.hypot(p1, p2)
            # 严格赤道带门控 >= 0.70（距大圆平面极角 <= 45°），22° 浅锥在 XY 平面 r_proj<=0.38 被完全滤除
            m = r_proj >= 0.70
            if not np.any(m):
                return 0
            ang = np.arctan2(p2[m], p1[m])
            b = np.unique(np.round((ang + np.pi) / (2.0 * np.pi) * bins).astype(int) % bins)
            return int(len(b))

        # 同时评估标准正交平面（XZ 水平转台、YZ 垂直翻转、XY 正面绕轴）与二阶矩主大圆平面
        plane_candidates: List[Tuple[np.ndarray, np.ndarray]] = [
            (np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0])),  # XZ
            (np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])),  # YZ
            (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),  # XY
        ]
        try:
            _, _, vt = np.linalg.svd(u, full_matrices=False)
            if vt.shape[0] >= 2:
                plane_candidates.append((vt[0], vt[1]))
        except np.linalg.LinAlgError:
            pass

        best_plane_bins = max((_plane_bins(e1, e2) for e1, e2 in plane_candidates), default=0)
        n_cov = int(min(bins, narrow_cone_cap, max(1, best_plane_bins)))
        return n_cov, round(100.0 * float(n_cov) / float(bins), 1)

    @staticmethod
    def _copy_preview_snapshot(snap: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        """返回与内部缓冲完全隔离的预览快照副本（各数组均为独立可写拷贝）。"""
        if snap is None:
            return None
        out = dict(snap)
        for key in (
            "points_xyz",
            "colors_rgb",
            "cam_poses",
            "mesh_vertices",
            "mesh_faces",
            "mesh_vertex_colors",
        ):
            arr = snap.get(key)
            if arr is not None:
                out[key] = np.array(arr, copy=True, order="C")
        return out

    def _update_preview_meta_locked(
        self,
        *,
        motion_status: Optional[str] = None,
        force_bump: bool = False,
    ) -> None:
        if motion_status is not None:
            self._onboarding_motion_status = str(motion_status)
        cur = self._onboarding_preview
        if cur is None:
            if not force_bump:
                return
            self._build_preview_snapshot_locked(
                points_xyz=np.zeros((0, 3), dtype=np.float32),
                colors_rgb=np.zeros((0, 3), dtype=np.uint8),
                cam_poses=np.zeros((0, 4, 4), dtype=np.float32),
                collected_count=len(self._onboarding_frames),
                target_count=int(self.config.onboarding_max_frames),
                motion_status=self._onboarding_motion_status,
            )
            return
        n_collected = len(self._onboarding_frames)
        n_target = int(self.config.onboarding_max_frames)
        m_status = self._onboarding_motion_status
        if (
            not force_bump
            and cur["collected_count"] == n_collected
            and cur["target_count"] == n_target
            and cur["motion_status"] == m_status
        ):
            return
        # 仅更新元数据（不重复拷贝只读几何数组，不递增 geom_version，避免触发 preview3d 全量重光栅化）
        self._onboarding_preview_version += 1
        snap = dict(cur)
        snap["version"] = int(self._onboarding_preview_version)
        snap["geom_version"] = int(cur.get("geom_version", cur.get("version", self._onboarding_preview_version)))
        snap["collected_count"] = n_collected
        snap["target_count"] = n_target
        snap["motion_status"] = m_status
        self._onboarding_preview = snap

    def set_mode(self, mode: str) -> None:
        """切换运行模式（`model-based` / `model-free`），并安全重置会话临时状态。"""
        mode_norm = str(mode or "").strip().lower()
        if mode_norm not in ("model-based", "model-free"):
            raise ValueError(f"不支持的运行模式：{mode}（仅支持 'model-based' 或 'model-free'）")

        seg_to_cleanup = None
        schedule_worker_sam2_cleanup = False
        with self._lock:
            if self._state in (
                OnlineState.LOADING_OBJECT,
                OnlineState.SEGMENTING,
                OnlineState.ONBOARDING,
                OnlineState.RECONSTRUCTING,
                OnlineState.REGISTERING,
                OnlineState.TRACKING,
            ):
                raise RuntimeError(
                    f"当前处于 {self._state.value} 状态，请先停止追踪/任务后再切换模式。"
                )
            self._mode = mode_norm
            self.config = replace(self.config, mode=mode_norm)
            self._reset_session_state_locked()
            self._aux_mode_gen += 1
            worker_alive = self._worker_thread is not None and self._worker_thread.is_alive()
            if mode_norm != "model-free" and self._sam2_segmentor is not None:
                if worker_alive:
                    # 串行交由工作线程清理，杜绝与残留 seg.segment() 的跨线程 CUDA 并发释放
                    schedule_worker_sam2_cleanup = True
                else:
                    seg_to_cleanup = self._sam2_segmentor
                    self._sam2_segmentor = None
            if self._state != OnlineState.STOPPED and (
                self._state != OnlineState.ERROR or self.is_running()
            ):
                self._state = OnlineState.IDLE
            aux_mode = self._aux_mode
            running = self.is_running()

        if seg_to_cleanup is not None and hasattr(seg_to_cleanup, "cleanup"):
            try:
                seg_to_cleanup.cleanup()
            except Exception as e:
                logging.warning(f"切换模式清理 Sam2PromptSegmentor 时出现异常：{e}")

        if running:
            if schedule_worker_sam2_cleanup:
                self._cmd_queue.put(("cleanup_sam2", {}))
            self._cmd_queue.put(("reset_cutie", {}))
        if aux_mode != self.AUX_MODE_DEPTH:
            self._emit_aux_rgb(None)
        self._emit_status(f"运行模式已切换为：{mode_norm}")
        self._push_telemetry(force=True)

    def list_objects(self) -> List[str]:
        return list(discover_objects(self.config.objects_dir).keys())

    # =========================
    # 外部控制指令（异步提交至 GPU 工作线程）
    # =========================
    def load_object(self, obj_name: str, *, force_rerender: bool = False) -> None:
        obj_name = (obj_name or "").strip()
        if not obj_name:
            self._emit_status("请先选择一个物体。")
            return
        status_msg: Optional[str] = None
        with self._lock:
            if not self.is_running() or self._state == OnlineState.STOPPED:
                status_msg = "在线后端尚未启动，请先调用 start()。"
            elif self._mode != "model-based":
                status_msg = "当前处于 model-free 模式，请先切回 model-based 再加载 CAD 物体。"
            elif self._state in (
                OnlineState.LOADING_OBJECT,
                OnlineState.SEGMENTING,
                OnlineState.ONBOARDING,
                OnlineState.RECONSTRUCTING,
                OnlineState.REGISTERING,
            ):
                status_msg = f"当前正在 {self._state.value}，请稍候再切换物体。"
            elif self._state == OnlineState.TRACKING:
                status_msg = "追踪运行中，请先点击 Stop Pose 再切换物体。"
            else:
                prev_state = self._state
                gen = self._session_gen
                self._state = OnlineState.LOADING_OBJECT
        if status_msg is not None:
            self._emit_status(status_msg)
            return
        self._push_telemetry(force=True)
        self._cmd_queue.put((
            "load_object",
            {
                "obj_name": obj_name,
                "force_rerender": force_rerender,
                "prev_state": prev_state,
                "expected_mode": "model-based",
                "gen": gen,
            },
        ))

    def load_objects(self, obj_names: List[str], *, force_rerender: bool = False) -> None:
        """Phase 2 在线多物体加载：支持同时初始化多个 CAD 物体进行多目标 CNOS 检测与批量追踪。"""
        cleaned: List[str] = []
        for raw in obj_names or []:
            s = str(raw or "").strip()
            if s and s not in cleaned:
                cleaned.append(s)
        if not cleaned:
            self._emit_status("请至少选择一个物体。")
            return
        if len(cleaned) == 1:
            self.load_object(cleaned[0], force_rerender=force_rerender)
            return
        status_msg: Optional[str] = None
        with self._lock:
            if not self.is_running() or self._state == OnlineState.STOPPED:
                status_msg = "在线后端尚未启动，请先调用 start()。"
            elif self._mode != "model-based":
                status_msg = "当前处于 model-free 模式，请先切回 model-based 再加载多物体 CAD。"
            elif self._state in (
                OnlineState.LOADING_OBJECT,
                OnlineState.SEGMENTING,
                OnlineState.ONBOARDING,
                OnlineState.RECONSTRUCTING,
                OnlineState.REGISTERING,
            ):
                status_msg = f"当前正在 {self._state.value}，请稍候再切换物体。"
            elif self._state == OnlineState.TRACKING:
                status_msg = "追踪运行中，请先点击 Stop Pose 再切换物体。"
            else:
                prev_state = self._state
                gen = self._session_gen
                self._state = OnlineState.LOADING_OBJECT
        if status_msg is not None:
            self._emit_status(status_msg)
            return
        self._push_telemetry(force=True)
        self._cmd_queue.put((
            "load_objects",
            {
                "obj_names": cleaned,
                "force_rerender": bool(force_rerender),
                "prev_state": prev_state,
                "expected_mode": "model-based",
                "gen": gen,
            },
        ))

    def request_segment(self, *, auto_track: bool = False) -> None:
        status_msg: Optional[str] = None
        with self._lock:
            if not self.is_running() or self._state == OnlineState.STOPPED:
                status_msg = "在线后端尚未启动，请先调用 start()。"
            elif self._mode != "model-based":
                status_msg = "当前为 model-free 模式，请使用交互提示分割 (Prompt Segment)。"
            elif self._state not in (OnlineState.READY, OnlineState.SEGMENTED):
                status_msg = "请先选择物体并点击 Initialise。"
            else:
                prev_state = self._state
                gen = self._session_gen
                self._state = OnlineState.SEGMENTING
        if status_msg is not None:
            self._emit_status(status_msg)
            return
        self._push_telemetry(force=True)
        self._cmd_queue.put((
            "segment",
            {
                "auto_track": bool(auto_track),
                "prev_state": prev_state,
                "expected_mode": "model-based",
                "gen": gen,
            },
        ))

    def use_offline_mask(self, *, auto_track: bool = False) -> None:
        """回放调试快捷方式：直接使用回放目录的 `masks/000000.png` 与第 0 帧跳过 CNOS。"""
        status_msg: Optional[str] = None
        with self._frame_cond:
            if not self.is_running() or self._state == OnlineState.STOPPED:
                status_msg = "在线后端尚未启动，请先调用 start()。"
            elif self._mode == "model-based" and self._state not in (OnlineState.READY, OnlineState.SEGMENTED):
                status_msg = "请先选择物体并点击 Initialise。"
            elif self._mode == "model-free" and self._state in (
                OnlineState.STOPPED,
                OnlineState.ERROR,
                OnlineState.LOADING_OBJECT,
                OnlineState.SEGMENTING,
                OnlineState.ONBOARDING,
                OnlineState.RECONSTRUCTING,
                OnlineState.REGISTERING,
                OnlineState.TRACKING,
            ):
                status_msg = "当前状态不可载入离线 mask。"
            else:
                self._onboarding_session_id += 1
                self._onboarding_auto_collect = False
                self._onboarding_frames.clear()
                self._onboarding_masks.clear()
                self._onboarding_frame_seqs.clear()
                self._onboarding_init_mask = None
                self._onboarding_last_sig = None
                if self._mode == "model-free":
                    self._onboarding_preview = None
                    self._reconstructed_mesh = None
                    self._reconstructed_mesh_path = None
                    self._reconstructed_cam_poses = None
                    self._recon_reg_frame = None
                    self._recon_reg_mask = None
                    self._recon_cnos_ready_key = None
                prev_state = self._state
                expected_mode = self._mode
                gen = self._session_gen
                self._state = OnlineState.SEGMENTING
        if status_msg is not None:
            self._emit_status(status_msg)
            return
        self._push_telemetry(force=True)
        self._cmd_queue.put((
            "use_offline_mask",
            {
                "auto_track": bool(auto_track),
                "prev_state": prev_state,
                "expected_mode": expected_mode,
                "gen": gen,
            },
        ))

    def start_pose(self) -> None:
        with self._lock:
            is_recon_start = (
                self.is_running()
                and self._mode == "model-free"
                and self._state == OnlineState.RECONSTRUCTED
            )
        if is_recon_start:
            self.start_tracking_reconstructed()
            return

        status_msg: Optional[str] = None
        with self._lock:
            if not self.is_running() or self._state == OnlineState.STOPPED:
                status_msg = "在线后端尚未启动，请先调用 start()。"
            elif self._state == OnlineState.TRACKING:
                status_msg = "位姿追踪已在运行中。"
            elif self._state != OnlineState.SEGMENTED or self._captured_mask is None:
                status_msg = "尚无有效分割掩码，请先执行分割。"
            elif self._track is None:
                status_msg = "尚未加载或重建物体 3D 模型，请先初始化或完成 Onboarding 重建。"
            else:
                prev_state = self._state
                gen = self._session_gen
                pose_gen = self._pose_gen
                self._state = OnlineState.REGISTERING
        if status_msg is not None:
            self._emit_status(status_msg)
            return
        self._push_telemetry(force=True)
        self._cmd_queue.put(("start_pose", {"prev_state": prev_state, "gen": gen, "pose_gen": pose_gen}))

    def stop_pose(self) -> None:
        with self._frame_cond:
            self._onboarding_auto_collect = False
            if self._state not in (OnlineState.TRACKING, OnlineState.REGISTERING):
                return
            self._pose_gen += 1
            self._frame_cond.notify_all()
        self._cmd_queue.put(("stop_pose", {}))

    # =========================
    # Model-Free 外部控制指令（SAM2 Prompt + Onboarding + NOM 重建）
    # =========================
    def segment_prompt(self, prompt: Any, *, auto_onboard: bool = False) -> None:
        """在 model-free 模式下使用交互式 PromptSpec 执行 SAM 2.1 首帧分割。"""
        if prompt is None:
            raise ValueError("prompt 不能为空")
        prompt_mode = getattr(prompt, "mode", None)
        if prompt_mode not in ("bbox", "points", "mask"):
            raise ValueError(f"不支持的 prompt.mode={prompt_mode!r}")

        with self._frame_cond:
            if not self.is_running() or self._state == OnlineState.STOPPED:
                raise RuntimeError("在线后端尚未启动，请先调用 start()。")
            if self._mode != "model-free":
                raise RuntimeError("当前处于 model-based 模式，请先调用 set_mode('model-free')。")
            if self._state in (
                OnlineState.LOADING_OBJECT,
                OnlineState.SEGMENTING,
                OnlineState.RECONSTRUCTING,
                OnlineState.REGISTERING,
                OnlineState.TRACKING,
            ):
                raise RuntimeError(f"当前处于 {self._state.value} 状态，无法执行 segment_prompt。")
            self._onboarding_auto_collect = False
            prev_state = self._state
            gen = self._session_gen
            self._state = OnlineState.SEGMENTING

        self._push_telemetry(force=True)
        self._cmd_queue.put((
            "segment_prompt",
            {
                "prompt": prompt,
                "auto_onboard": bool(auto_onboard),
                "prev_state": prev_state,
                "expected_mode": "model-free",
                "gen": gen,
            },
        ))

    def start_onboarding(self, *, auto_collect: bool = False) -> None:
        """进入 model-free 多视角 Onboarding 采样阶段（若有首帧分割或实时 Cutie 追踪则以其作为第 0 帧）。"""
        now = time.monotonic()
        with self._frame_cond:
            if not self.is_running() or self._state == OnlineState.STOPPED:
                raise RuntimeError("在线后端尚未启动，请先调用 start()。")
            if self._mode != "model-free":
                raise RuntimeError("当前处于 model-based 模式，请先调用 set_mode('model-free')。")
            if self._state in (
                OnlineState.LOADING_OBJECT,
                OnlineState.SEGMENTING,
                OnlineState.RECONSTRUCTING,
                OnlineState.REGISTERING,
                OnlineState.TRACKING,
            ):
                raise RuntimeError(f"当前处于 {self._state.value} 状态，无法开始 Onboarding。")

            self._onboarding_session_id += 1
            self._onboarding_frames.clear()
            self._onboarding_masks.clear()
            self._onboarding_frame_seqs.clear()
            self._onboarding_init_mask = None
            self._onboarding_sample_counter = 0
            self._onboarding_auto_collect = bool(auto_collect)
            self._onboarding_last_sig = None
            self._onboarding_preview = None
            self._reconstructed_mesh = None
            self._reconstructed_mesh_path = None
            self._reconstructed_cam_poses = None
            self._recon_reg_frame = None
            self._recon_reg_mask = None
            self._recon_cnos_ready_key = None

            # 若实时 Cutie 已在较新帧上跟踪到有效掩码，优先以当前实时帧+掩码为第 0 帧锚点
            anchor_frame: Optional[RGBDFrame] = None
            anchor_mask_01: Optional[np.ndarray] = None
            anchor_seq: int = self._latest_frame_seq
            reused_live_cutie = False
            if (
                self._live_cutie_active
                and self._live_cutie_has_valid_mask
                and self._live_cutie_frame is not None
                and self._live_cutie_mask is not None
                and self._live_cutie_frame_seq >= self._captured_frame_seq
            ):
                anchor_frame = self._live_cutie_frame
                anchor_mask_01 = (np.asarray(self._live_cutie_mask) > 0).astype(np.uint8)
                anchor_seq = (
                    self._live_cutie_frame_seq
                    if self._live_cutie_frame_seq > 0
                    else self._latest_frame_seq
                )
                reused_live_cutie = True
            elif self._captured_frame is not None and self._captured_mask is not None:
                anchor_frame = self._captured_frame
                anchor_mask_01 = (np.asarray(self._captured_mask) > 0).astype(np.uint8)
                anchor_seq = (
                    self._captured_frame_seq
                    if self._captured_frame_seq > 0
                    else self._latest_frame_seq
                )

            if anchor_frame is not None and anchor_mask_01 is not None and np.any(anchor_mask_01):
                mask_255 = anchor_mask_01 * 255
                self._onboarding_frames.append(anchor_frame)
                self._onboarding_masks.append(mask_255.copy())
                self._onboarding_frame_seqs.append(anchor_seq)
                self._onboarding_init_mask = mask_255
                self._onboarding_last_seq = anchor_seq
                self._onboarding_last_capture_ts = now
                self._onboarding_last_capture_idx = int(anchor_frame.index)
                d_fg = anchor_frame.depth_m[mask_255 > 0]
                d_fg = d_fg[np.isfinite(d_fg) & (d_fg > 0.05) & (d_fg < 3.5)]
                if len(d_fg) >= 16:
                    self._onboarding_max_depth_m = max(1.2, min(2.5, float(np.median(d_fg)) + 0.5))
                else:
                    self._onboarding_max_depth_m = 1.5
                self._onboarding_motion_status = "captured"
                if not reused_live_cutie:
                    self._clear_live_cutie_locked()
            else:
                self._onboarding_last_seq = self._latest_frame_seq
                self._onboarding_last_capture_ts = now
                self._onboarding_last_capture_idx = (
                    int(self._latest_frame.index) if self._latest_frame is not None else -1
                )
                self._onboarding_max_depth_m = 1.5
                self._onboarding_motion_status = "stationary"

            self._state = OnlineState.ONBOARDING
            n_cur = len(self._onboarding_frames)
            self._update_preview_meta_locked(
                motion_status=self._onboarding_motion_status,
                force_bump=True,
            )
            self._frame_cond.notify_all()

        self._emit_status(f"Onboarding 已启动（当前已采样 {n_cur} 帧）。")
        self._push_telemetry(force=True)

    def set_onboarding_auto_collect(self, enabled: bool) -> bool:
        """在 ONBOARDING 状态下暂停/恢复自动采集，返回生效后的自动采集开关状态。"""
        want = bool(enabled)
        status_msg: Optional[str] = None
        result = False
        with self._frame_cond:
            if not self.is_running() or self._state != OnlineState.ONBOARDING:
                return False
            max_f = int(self.config.onboarding_max_frames)
            n_cur = len(self._onboarding_frames)
            if want and n_cur >= max_f:
                self._onboarding_auto_collect = False
                result = False
                status_msg = (
                    f"已采满 {n_cur}/{max_f} 帧：请调大 Onb Frames 或点击 Add More Views 后再恢复自动采集。"
                )
            else:
                self._onboarding_auto_collect = want
                result = want
                if want:
                    # 允许恢复后立即对下一次显著运动采帧
                    self._onboarding_last_capture_ts = time.monotonic() - float(
                        self.config.onboarding_min_interval_s
                    )
                    status_msg = "已恢复 Onboarding 自动采集。"
                else:
                    status_msg = "已暂停 Onboarding 自动采集（可手动点击 Capture Frame 或按空格采帧）。"
            self._frame_cond.notify_all()
        if status_msg:
            self._emit_status(status_msg)
        self._push_telemetry(force=True)
        return result

    def collect_onboarding_frame(self, *, wait_new: bool = True, timeout_s: float = 0.2) -> int:
        """采集当前最新 RGB-D 帧到 Onboarding 缓冲区，返回累计帧数。"""
        status_msg: Optional[str] = None
        with self._frame_cond:
            if not self.is_running() or self._state == OnlineState.STOPPED:
                raise RuntimeError("在线后端尚未启动。")
            if self._mode != "model-free":
                raise RuntimeError("当前处于 model-based 模式。")
            if self._state != OnlineState.ONBOARDING:
                raise RuntimeError(
                    f"当前处于 {self._state.value} 状态，请先调用 start_onboarding() 进入 ONBOARDING 状态。"
                )

            deadline = time.monotonic() + max(0.0, float(timeout_s))
            if wait_new and self._latest_frame_seq <= self._onboarding_last_seq:
                while (
                    self._latest_frame_seq <= self._onboarding_last_seq
                    and not self._stop_evt.is_set()
                    and self._state == OnlineState.ONBOARDING
                ):
                    remain = deadline - time.monotonic()
                    if remain <= 0.0:
                        break
                    self._frame_cond.wait(timeout=min(0.05, remain))

            # 若 Live Cutie 正在追踪最新帧，在剩余超时窗口内短暂等待其完成当前帧掩码推理，避免异步竞态落空为 None
            if (
                wait_new
                and self._latest_frame_seq > self._onboarding_last_seq
                and self._live_cutie_active
                and self._live_cutie_frame_seq < self._latest_frame_seq
            ):
                while (
                    self._live_cutie_active
                    and self._live_cutie_frame_seq < self._latest_frame_seq
                    and not self._stop_evt.is_set()
                    and self._state == OnlineState.ONBOARDING
                ):
                    remain = deadline - time.monotonic()
                    if remain <= 0.0:
                        break
                    self._frame_cond.wait(timeout=min(0.02, remain))

            if self._stop_evt.is_set() or self._state == OnlineState.STOPPED:
                raise RuntimeError("在线后端已停止。")
            if self._state != OnlineState.ONBOARDING:
                raise RuntimeError(f"当前处于 {self._state.value} 状态，无法采集 Onboarding 帧。")
            if self._latest_frame is None:
                raise RuntimeError("尚未收到任何图像帧。")

            max_frames = int(self.config.onboarding_max_frames)
            if len(self._onboarding_frames) >= max_frames:
                self._onboarding_auto_collect = False
                status_msg = (
                    f"Onboarding 已采满 {len(self._onboarding_frames)}/{max_frames} 帧："
                    f"可点击 Finish & Reconstruct，或调大 Onb Frames / 点击 Add More Views 继续补采。"
                )
            elif self._latest_frame_seq > self._onboarding_last_seq:
                cur_seq = self._latest_frame_seq
                live_mask_255: Optional[np.ndarray] = None
                if (
                    self._live_cutie_active
                    and self._live_cutie_has_valid_mask
                    and self._live_cutie_mask is not None
                    and self._live_cutie_frame_seq == cur_seq
                ):
                    live_mask_255 = (np.asarray(self._live_cutie_mask) > 0).astype(np.uint8) * 255
                self._onboarding_frames.append(self._latest_frame)
                self._onboarding_masks.append(live_mask_255)
                self._onboarding_frame_seqs.append(cur_seq)
                self._onboarding_last_seq = cur_seq
                self._onboarding_last_capture_ts = time.monotonic()
                self._onboarding_last_capture_idx = int(self._latest_frame.index)
                self._onboarding_last_sig = None
                self._onboarding_motion_status = "manual"
                self._update_preview_meta_locked(motion_status="manual", force_bump=True)
                if len(self._onboarding_frames) >= max_frames:
                    self._onboarding_auto_collect = False
                    status_msg = (
                        f"已采满 {len(self._onboarding_frames)}/{max_frames} 帧："
                        f"可点击 Finish & Reconstruct，或调大 Onb Frames / 点击 Add More Views 继续补采。"
                    )

            count = len(self._onboarding_frames)

        if status_msg:
            self._emit_status(status_msg)
        self._push_telemetry(force=True)
        return count

    def cancel_onboarding(self) -> None:
        """退出 Onboarding 并恢复至 SEGMENTED 或 IDLE 状态。"""
        with self._frame_cond:
            self._onboarding_session_id += 1
            self._onboarding_auto_collect = False
            self._onboarding_frames.clear()
            self._onboarding_masks.clear()
            self._onboarding_frame_seqs.clear()
            self._onboarding_init_mask = None
            self._onboarding_last_sig = None
            self._onboarding_last_capture_ts = 0.0
            self._onboarding_last_capture_idx = -1
            if self._mode == "model-free":
                self._onboarding_preview = None
            self._onboarding_coverage_bins = 0
            self._onboarding_coverage_pct = 0.0
            if self._state == OnlineState.ONBOARDING:
                self._state = (
                    OnlineState.SEGMENTED if self._captured_mask is not None else OnlineState.IDLE
                )
            self._frame_cond.notify_all()
        self._emit_status("已取消 Onboarding。")
        self._push_telemetry(force=True)

    def finish_onboarding_and_reconstruct(
        self,
        *,
        prepare_cnos: Optional[bool] = None,
        object_name: Optional[str] = None,
        auto_track: bool = False,
    ) -> None:
        """结束 Onboarding 采集，异步执行掩码整理 -> NOM 3D 重建（默认停留在 RECONSTRUCTED 预览确认态）。"""
        validated_name: Optional[str] = None
        if object_name is not None:
            validated_name = _validate_object_name(object_name)

        with self._frame_cond:
            if not self.is_running() or self._state == OnlineState.STOPPED:
                raise RuntimeError("在线后端尚未启动。")
            if self._mode != "model-free":
                raise RuntimeError("当前处于 model-based 模式。")
            if self._state in (
                OnlineState.LOADING_OBJECT,
                OnlineState.SEGMENTING,
                OnlineState.RECONSTRUCTING,
                OnlineState.REGISTERING,
                OnlineState.TRACKING,
            ):
                raise RuntimeError(f"当前处于 {self._state.value} 状态，请勿重复触发重建。")
            single_view_ok = (
                self.config.recon_method == "sam3d" or bool(self.config.allow_single_view)
            )
            min_req = 1 if single_view_ok else 2
            # 单视角模式支持从 SEGMENTED 一键直接重建（自动以当前首帧分割锚点作为唯一视图）
            if (
                single_view_ok
                and self._state == OnlineState.SEGMENTED
                and len(self._onboarding_frames) == 0
                and self._captured_frame is not None
                and self._captured_mask is not None
            ):
                init_m255 = (np.asarray(self._captured_mask) > 0).astype(np.uint8) * 255
                if (
                    self._live_cutie_active
                    and self._live_cutie_has_valid_mask
                    and self._live_cutie_frame is not None
                    and self._live_cutie_mask is not None
                    and self._live_cutie_frame_seq >= self._captured_frame_seq
                ):
                    one_frame = self._live_cutie_frame
                    one_mask = (np.asarray(self._live_cutie_mask) > 0).astype(np.uint8) * 255
                    one_seq = self._live_cutie_frame_seq
                else:
                    one_frame = self._captured_frame
                    one_mask = init_m255
                    one_seq = self._captured_frame_seq
                self._onboarding_frames = [one_frame]
                self._onboarding_masks = [one_mask.copy()]
                self._onboarding_frame_seqs = [int(one_seq)]
                self._onboarding_init_mask = one_mask.copy()
            if self._onboarding_init_mask is None or len(self._onboarding_frames) < min_req:
                raise ValueError(
                    f"Onboarding 有效帧不足（已采集 {len(self._onboarding_frames)} 帧，"
                    f"需要首帧分割掩码且至少 {min_req} 帧）"
                )
            self._onboarding_auto_collect = False
            self._recon_cancel_evt.clear()
            self._state = OnlineState.RECONSTRUCTING
            gen = self._session_gen
            frames_snapshot = list(self._onboarding_frames)
            masks_snapshot = [
                None if m is None else m.copy() for m in self._onboarding_masks
            ]
            init_mask_snapshot = self._onboarding_init_mask.copy()

        self._push_telemetry(force=True)
        self._cmd_queue.put((
            "finish_onboarding",
            {
                "frames": frames_snapshot,
                "masks": masks_snapshot,
                "init_mask": init_mask_snapshot,
                "prepare_cnos": prepare_cnos,
                "object_name": validated_name,
                "auto_track": bool(auto_track),
                "expected_mode": "model-free",
                "gen": gen,
            },
        ))

    def cancel_reconstruction(self) -> None:
        """协作式取消正在进行的 NOM 3D 重建，保留已采 Onboarding 帧并退回 ONBOARDING。"""
        with self._lock:
            if self._state != OnlineState.RECONSTRUCTING:
                return
            self._recon_cancel_evt.set()
        self._emit_status("正在取消 3D 重建，完成后将保留已采帧并返回 Onboarding...")
        self._push_telemetry(force=True)

    def start_tracking_reconstructed(self) -> None:
        """在 RECONSTRUCTED 预览确认态启动基于重建网格的实时 6-DoF 位姿追踪。"""
        status_msg: Optional[str] = None
        with self._lock:
            if not self.is_running() or self._state == OnlineState.STOPPED:
                status_msg = "在线后端尚未启动，请先调用 start()。"
            elif self._mode != "model-free":
                status_msg = "当前处于 model-based 模式，请使用 Start Pose。"
            elif self._state == OnlineState.TRACKING:
                status_msg = "位姿追踪已在运行中。"
            elif self._state != OnlineState.RECONSTRUCTED:
                status_msg = f"当前处于 {self._state.value} 状态，请先完成 3D 重建后再启动追踪。"
            elif self._track is None or self._reconstructed_mesh is None:
                status_msg = "尚无可用的重建 3D 网格，无法启动追踪。"
            else:
                prev_state = self._state
                gen = self._session_gen
                pose_gen = self._pose_gen
                self._state = OnlineState.REGISTERING
        if status_msg is not None:
            self._emit_status(status_msg)
            return
        self._push_telemetry(force=True)
        self._cmd_queue.put((
            "start_tracking_reconstructed",
            {"prev_state": prev_state, "gen": gen, "pose_gen": pose_gen},
        ))

    def re_reconstruct(
        self,
        *,
        prepare_cnos: Optional[bool] = None,
        object_name: Optional[str] = None,
        auto_track: bool = False,
    ) -> None:
        """保留已采 Onboarding 帧与掩码，按当前 Live Parameters 重新执行 3D 重建。"""
        validated_name: Optional[str] = None
        if object_name is not None:
            validated_name = _validate_object_name(object_name)

        with self._frame_cond:
            if not self.is_running() or self._state == OnlineState.STOPPED:
                raise RuntimeError("在线后端尚未启动。")
            if self._mode != "model-free":
                raise RuntimeError("当前处于 model-based 模式。")
            if self._state in (
                OnlineState.LOADING_OBJECT,
                OnlineState.SEGMENTING,
                OnlineState.RECONSTRUCTING,
                OnlineState.REGISTERING,
            ):
                raise RuntimeError(f"当前处于 {self._state.value} 状态，请等待或取消后再重新重建。")
            min_req = (
                1
                if (self.config.recon_method == "sam3d" or bool(self.config.allow_single_view))
                else 2
            )
            if self._onboarding_init_mask is None or len(self._onboarding_frames) < min_req:
                raise ValueError(
                    f"缺少已采 Onboarding 帧（当前 {len(self._onboarding_frames)} 帧），无法重新重建。"
                )
            if self._state == OnlineState.TRACKING:
                self._pose_gen += 1
            self._onboarding_auto_collect = False
            self._recon_cancel_evt.clear()
            self._state = OnlineState.RECONSTRUCTING
            gen = self._session_gen
            frames_snapshot = list(self._onboarding_frames)
            masks_snapshot = [
                None if m is None else m.copy() for m in self._onboarding_masks
            ]
            init_mask_snapshot = self._onboarding_init_mask.copy()
            self._frame_cond.notify_all()

        self._emit_status(
            f"正在使用当前参数重新 3D 重建（{len(frames_snapshot)} 帧, "
            f"keyframes={self.config.onboarding_num_keyframes}, steps={self.config.nom_steps}）..."
        )
        self._push_telemetry(force=True)
        self._cmd_queue.put((
            "finish_onboarding",
            {
                "frames": frames_snapshot,
                "masks": masks_snapshot,
                "init_mask": init_mask_snapshot,
                "prepare_cnos": prepare_cnos,
                "object_name": validated_name,
                "auto_track": bool(auto_track),
                "expected_mode": "model-free",
                "gen": gen,
            },
        ))

    def resume_onboarding_add_views(
        self,
        *,
        extra_frames: int = 20,
        auto_collect: bool = False,
    ) -> None:
        """从 RECONSTRUCTED / TRACKING / ERROR / ONBOARDING 保留已有帧返回 ONBOARDING 继续补采视角。"""
        bump = max(1, int(extra_frames))
        now = time.monotonic()
        with self._frame_cond:
            if not self.is_running() or self._state == OnlineState.STOPPED:
                raise RuntimeError("在线后端尚未启动。")
            if self._mode != "model-free":
                raise RuntimeError("当前处于 model-based 模式。")
            if self._state in (
                OnlineState.LOADING_OBJECT,
                OnlineState.SEGMENTING,
                OnlineState.RECONSTRUCTING,
                OnlineState.REGISTERING,
            ):
                raise RuntimeError(f"当前处于 {self._state.value} 状态，无法补采视角。")
            if self._onboarding_init_mask is None or len(self._onboarding_frames) < 1:
                raise ValueError("尚无已采 Onboarding 帧，请先分割并点击 Start Onboarding。")

            if self._state == OnlineState.TRACKING:
                self._pose_gen += 1

            n_cur = len(self._onboarding_frames)
            if n_cur >= int(self.config.onboarding_max_frames):
                self.config = replace(self.config, onboarding_max_frames=n_cur + bump)

            self._onboarding_auto_collect = bool(auto_collect)
            self._onboarding_last_seq = self._latest_frame_seq
            self._onboarding_last_capture_ts = now
            self._onboarding_last_capture_idx = (
                int(self._latest_frame.index) if self._latest_frame is not None else -1
            )
            self._onboarding_last_sig = None
            self._onboarding_motion_status = "captured" if auto_collect else "manual"
            # 清除预览中的旧重建网格以便继续展示增量点云，但保留已有帧/点云
            cur_prev = self._onboarding_preview
            if cur_prev is not None:
                self._build_preview_snapshot_locked(
                    points_xyz=cur_prev["points_xyz"],
                    colors_rgb=cur_prev["colors_rgb"],
                    cam_poses=cur_prev["cam_poses"],
                    mesh_vertices=None,
                    mesh_faces=None,
                    mesh_vertex_colors=None,
                    collected_count=n_cur,
                    target_count=int(self.config.onboarding_max_frames),
                    motion_status=self._onboarding_motion_status,
                )
            else:
                self._update_preview_meta_locked(
                    motion_status=self._onboarding_motion_status,
                    force_bump=True,
                )
            # 确保实时 Cutie 在 ONBOARDING 恢复运行（若刚经历过 batch propagate 或重建 reset 则重新锚定）
            if not self._live_cutie_active:
                self._live_cutie_gen += 1
            self._state = OnlineState.ONBOARDING
            n_target = int(self.config.onboarding_max_frames)
            self._frame_cond.notify_all()

        self._emit_status(f"已进入补采模式（当前 {n_cur} / {n_target} 帧，可继续旋转采集新视角）。")
        self._push_telemetry(force=True)

    def reset_to_segment(self) -> None:
        """从任意运行态（含 ONBOARDING / RECONSTRUCTING / RECONSTRUCTED / TRACKING / ERROR）一键重置回初始分割流程。"""
        with self._frame_cond:
            if self._state == OnlineState.STOPPED:
                return
            self._recon_cancel_evt.set()
            aux_mode = self._aux_mode
            keep_mb_object = (
                self._mode == "model-based"
                and self._track is not None
                and self._object_asset is not None
            )
            if keep_mb_object:
                self._session_gen += 1
                self._pose_gen += 1
                self._captured_frame = None
                self._captured_frame_seq = -1
                self._captured_mask = None
                self._captured_masks = {}
                self._last_redetect_ts_by_obj = {}
                self._set_seg_overlay_locked(None)
                self._clear_live_cutie_locked()
                self._last_cnos_score = None
                self._last_cnos_ms = None
                self._last_pose = None
                self._last_bbox = list(LOST_BBOX)
                self._last_poses = {n: None for n in self._active_objects}
                self._last_bboxes = {n: list(LOST_BBOX) for n in self._active_objects}
                self._last_fail_counts = {n: 0 for n in self._active_objects}
                self._last_latency_ms = 0.0
                self._last_fail_count = 0
                self._tracking_fps = 0.0
                self._state = OnlineState.READY
            else:
                self._reset_session_state_locked()
                self._state = OnlineState.IDLE
            running = self.is_running()
            self._frame_cond.notify_all()

        if running:
            self._cmd_queue.put(("reset_cutie", {}))
        if aux_mode != self.AUX_MODE_DEPTH:
            self._emit_aux_rgb(None)
        self._emit_status("已重置会话状态，可重新执行分割。")
        self._push_telemetry(force=True)

    def save_reconstructed_object(self, name: str, overwrite: bool = False) -> str:
        """将最近一次重建完成的 3D 网格导出为 model-based 标准物体目录 `<objects_dir>/<name>/mesh/mesh.obj`。"""
        valid_name = _validate_object_name(name)
        with self._lock:
            mesh = self._reconstructed_mesh
            objects_dir = os.path.abspath(self.config.objects_dir)

        if mesh is None:
            raise ValueError("尚未完成 3D 重建，没有可保存的网格模型。")

        if isinstance(mesh, trimesh.Scene):
            mesh_to_export = trimesh.util.concatenate(mesh.dump())
        else:
            mesh_to_export = mesh.copy()

        if (
            not isinstance(mesh_to_export, trimesh.Trimesh)
            or len(mesh_to_export.vertices) == 0
            or len(mesh_to_export.faces) == 0
        ):
            raise ValueError("重建网格为空，无法保存。")

        obj_dir = os.path.abspath(os.path.join(objects_dir, valid_name))
        if (
            os.path.commonpath([os.path.realpath(objects_dir), os.path.realpath(obj_dir)])
            != os.path.realpath(objects_dir)
        ):
            raise ValueError(f"非法物体路径：{valid_name!r}")

        mesh_dir = os.path.join(obj_dir, "mesh")
        mesh_obj_path = os.path.join(mesh_dir, "mesh.obj")
        if not overwrite and (os.path.lexists(mesh_obj_path) or os.path.lexists(obj_dir)):
            raise FileExistsError(f"物体 '{valid_name}' 已存在：{obj_dir}")

        max_extent = float(np.max(mesh_to_export.extents)) if len(mesh_to_export.extents) > 0 else 0.0
        if max_extent > 5.0:
            logging.warning(
                f"save_reconstructed_object({valid_name}): mesh 最大边长 {max_extent:.2f} > 5.0，疑似非米制单位"
            )

        if overwrite and os.path.lexists(obj_dir) and (
            os.path.islink(obj_dir) or os.path.isfile(obj_dir) or not os.path.isdir(obj_dir)
        ):
            os.unlink(obj_dir)

        created_obj_dir = not os.path.isdir(obj_dir)
        os.makedirs(obj_dir, exist_ok=True)
        staging_dir = tempfile.mkdtemp(prefix=".mesh_tmp_", dir=obj_dir)
        succeeded = False
        try:
            staged_obj = os.path.join(staging_dir, "mesh.obj")
            mesh_to_export.export(staged_obj, mtl_name="mesh.mtl")
            if not os.path.isfile(staged_obj) or os.path.getsize(staged_obj) <= 0:
                raise RuntimeError(f"导出 mesh.obj 失败：{staged_obj}")
            if overwrite:
                if os.path.islink(mesh_dir) or os.path.isfile(mesh_dir):
                    os.unlink(mesh_dir)
                elif os.path.isdir(mesh_dir):
                    shutil.rmtree(mesh_dir)
                elif os.path.lexists(mesh_dir):
                    os.unlink(mesh_dir)
            elif os.path.lexists(mesh_dir):
                raise FileExistsError(f"目标目录已存在：{mesh_dir}")
            os.replace(staging_dir, mesh_dir)
            succeeded = True
        finally:
            if os.path.isdir(staging_dir):
                shutil.rmtree(staging_dir, ignore_errors=True)
            if not succeeded and created_obj_dir and os.path.isdir(obj_dir):
                try:
                    if not os.listdir(obj_dir):
                        os.rmdir(obj_dir)
                except OSError:
                    pass

        abs_obj_path = os.path.abspath(mesh_obj_path)
        with self._lock:
            if self._mode == "model-free" and self._reconstructed_mesh is not None:
                self._object_name = valid_name

        self._emit_status(f"已保存重建 CAD 模型 '{valid_name}' 至 {abs_obj_path}")
        self._push_telemetry(force=True)
        return abs_obj_path

    def save_reconstructed_and_add_to_multi(
        self,
        name: str,
        *,
        existing_objects: Optional[List[str]] = None,
        overwrite: bool = False,
        force_rerender: bool = True,
    ) -> Tuple[str, List[str]]:
        """Phase 3 一键保存重建 CAD 并切回 Model-Based 加入多物体追踪池（先校验状态再落盘，防止污染磁盘）。"""
        valid_name = _validate_object_name(name)
        with self._lock:
            running = self.is_running()
            cur_state = self._state
            if running and cur_state in (
                OnlineState.LOADING_OBJECT,
                OnlineState.SEGMENTING,
                OnlineState.ONBOARDING,
                OnlineState.RECONSTRUCTING,
                OnlineState.REGISTERING,
            ):
                raise RuntimeError(f"当前正处于 {cur_state.value} 状态，请等待完成或取消后再保存并切换。")
            active_snap = list(self._active_objects)

        merged: List[str] = []
        base_list = (
            list(existing_objects)
            if existing_objects is not None
            else [n for n in active_snap if n and n != "model_free_obj"]
        )
        for item in base_list:
            s = str(item or "").strip()
            if s and s not in merged:
                merged.append(s)
        if valid_name not in merged:
            merged.append(valid_name)

        # 若当前仍在追踪态，先安全停追再落盘与切模式，杜绝写盘后 set_mode 抛异常污染磁盘
        if running and cur_state == OnlineState.TRACKING:
            self.stop_pose()
            deadline = time.monotonic() + 2.0
            while self.state == OnlineState.TRACKING and time.monotonic() < deadline:
                time.sleep(0.02)
            if self.state == OnlineState.TRACKING:
                raise RuntimeError("等待停止当前追踪超时，未写入模型文件，请稍后重试保存并加入多物体。")

        out_path = self.save_reconstructed_object(valid_name, overwrite=overwrite)

        if self.is_running():
            if self.mode != "model-based":
                self.set_mode("model-based")
            if len(merged) > 1:
                self.load_objects(merged, force_rerender=force_rerender)
            else:
                self.load_object(merged[0], force_rerender=force_rerender)
        self._emit_status(
            f"已保存 '{valid_name}' 并加入 Model-Based 物体池：{', '.join(merged)}"
        )
        return out_path, merged

    def update_config(self, **kwargs) -> OnlineConfig:
        """线程安全地动态更新运行参数，并立即校验合法性。"""
        need_push_tel = False
        with self._lock:
            prev_max = int(self.config.onboarding_max_frames)
            candidate = replace(self.config, **kwargs)
            candidate.validate()
            self.config = candidate
            if self._track is not None and hasattr(self._track, "kf"):
                self._track.kf.measurement_noise_scale = float(candidate.kf_scale)
            for tr_m in self._tracks.values():
                if tr_m is not None and hasattr(tr_m, "kf"):
                    tr_m.kf.measurement_noise_scale = float(candidate.kf_scale)
            if int(candidate.onboarding_max_frames) != prev_max and self._mode == "model-free":
                if (
                    self._state == OnlineState.ONBOARDING
                    and len(self._onboarding_frames) >= int(candidate.onboarding_max_frames)
                ):
                    self._onboarding_auto_collect = False
                if self._onboarding_preview is not None:
                    self._update_preview_meta_locked(force_bump=False)
                need_push_tel = True
            res = replace(self.config)
        if need_push_tel:
            self._push_telemetry(force=True)
        return res

    def set_aux_mode(self, mode: str) -> None:
        if mode not in (self.AUX_MODE_CNOS, self.AUX_MODE_CUTIE, self.AUX_MODE_DEPTH):
            raise ValueError(f"不支持的辅视图模式：{mode}")
        with self._lock:
            self._aux_mode = mode
            self._aux_mode_gen += 1
            aux_gen = self._aux_mode_gen
            seg_overlay = None if self._last_seg_overlay is None else self._last_seg_overlay.copy()
            overlay_fresh = (
                self._last_cutie_overlay is not None
                and self._last_cutie_overlay_seq == self._live_cutie_frame_seq
            )
            cutie_overlay = None if not overlay_fresh else self._last_cutie_overlay.copy()
            live_frame = self._live_cutie_frame
            live_mask = self._live_cutie_mask
            live_bbox = list(self._live_cutie_bbox)
            live_seq = self._live_cutie_frame_seq
            live_gen = self._live_cutie_gen
            latest = self._latest_frame
        if mode == self.AUX_MODE_CNOS:
            self._emit_aux_rgb_checked(
                seg_overlay, expected_mode=self.AUX_MODE_CNOS, expected_aux_gen=aux_gen
            )
        elif mode == self.AUX_MODE_CUTIE:
            if cutie_overlay is None and live_frame is not None and live_mask is not None:
                cutie_overlay = _render_cutie_overlay(live_frame.color_rgb, live_mask, live_bbox)
                with self._lock:
                    if self._live_cutie_gen == live_gen and self._live_cutie_frame_seq == live_seq:
                        self._last_cutie_overlay = cutie_overlay
                        self._last_cutie_overlay_seq = live_seq
            self._emit_aux_rgb_checked(
                cutie_overlay,
                expected_mode=self.AUX_MODE_CUTIE,
                expected_cutie_gen=live_gen,
                expected_aux_gen=aux_gen,
            )
        elif mode == self.AUX_MODE_DEPTH:
            depth_vis = depth_to_colormap_rgb(latest.depth_m) if latest is not None else None
            self._emit_aux_rgb_checked(
                depth_vis, expected_mode=self.AUX_MODE_DEPTH, expected_aux_gen=aux_gen
            )

    # 回放控制转发（仅 OfflineReplaySource 有效）
    def set_replay_paused(self, paused: bool) -> None:
        if isinstance(self.source, OfflineReplaySource):
            self.source.set_paused(paused)
            self._push_telemetry(force=True)

    def step_replay(self) -> None:
        if isinstance(self.source, OfflineReplaySource):
            self.source.step_once()

    def restart_replay(self) -> None:
        if isinstance(self.source, OfflineReplaySource):
            self.source.seek(0)
            self._emit_status("回放已重置到第 0 帧。")
            self._push_telemetry(force=True)

    def get_telemetry(self) -> TrackingTelemetry:
        with self._lock:
            tel = self._get_telemetry_locked(copy_preview=False)
        # 在锁外深拷贝预览快照，既保证调用方写入隔离，又不阻塞相机/工作线程锁
        if tel.onboarding_preview is not None:
            tel.onboarding_preview = self._copy_preview_snapshot(tel.onboarding_preview)
        return tel

    def _get_telemetry_locked(self, *, copy_preview: bool = False) -> TrackingTelemetry:
        pose = None if self._last_pose is None else self._last_pose.copy()
        t_m, euler_deg = (None, None)
        if pose is not None:
            t_m, euler_deg = pose_to_translation_and_euler_deg(pose)
        frame_id = self._latest_frame.frame_id if self._latest_frame is not None else ""
        frame_index = self._latest_frame.index if self._latest_frame is not None else 0
        total_frames = (
            self.source.total_frames if isinstance(self.source, OfflineReplaySource) else 0
        )
        paused = self.source.is_paused if isinstance(self.source, OfflineReplaySource) else False
        preview_snap = (
            self._copy_preview_snapshot(self._onboarding_preview)
            if copy_preview
            else self._onboarding_preview
        )
        n_onb = len(self._onboarding_frames)
        target_onb = int(self.config.onboarding_max_frames) if self._mode == "model-free" else 0
        onboarding_full = (
            self._mode == "model-free" and target_onb > 0 and n_onb >= target_onb
        )
        min_req = (
            1
            if (self.config.recon_method == "sam3d" or bool(self.config.allow_single_view))
            else 2
        )
        has_onb_frames = bool(n_onb >= min_req and self._onboarding_init_mask is not None)
        active_objs = list(self._active_objects) if self._active_objects else ([self._object_name] if self._object_name else [])
        per_poses = {
            k: (None if v is None else v.copy())
            for k, v in self._last_poses.items()
        }
        per_bboxes = {k: list(v) for k, v in self._last_bboxes.items()}
        per_fails = {k: int(v) for k, v in self._last_fail_counts.items()}
        return TrackingTelemetry(
            state=self._state,
            object_name=self._object_name,
            source_info=self.source.source_info,
            camera_fps=self._camera_fps,
            tracking_fps=self._tracking_fps,
            frame_id=frame_id,
            frame_index=frame_index,
            total_frames=total_frames,
            pose=pose,
            translation_m=t_m,
            euler_xyz_deg=euler_deg,
            bbox_2d=list(self._last_bbox),
            track_latency_ms=self._last_latency_ms,
            fail_count=self._last_fail_count,
            cnos_score=self._last_cnos_score,
            cnos_latency_ms=self._last_cnos_ms,
            has_mask=(self._captured_mask is not None or bool(self._captured_masks)),
            is_tracking_lost=(self._state == OnlineState.TRACKING and self._last_fail_count > 0),
            paused=paused,
            mode=self._mode,
            onboarding_count=n_onb,
            onboarding_target=target_onb,
            onboarding_auto_collect=bool(
                self._onboarding_auto_collect and self._state == OnlineState.ONBOARDING
            ),
            onboarding_full=onboarding_full,
            has_onboarding_frames=has_onb_frames,
            has_reconstructed_mesh=self._reconstructed_mesh is not None,
            cutie_live_active=bool(self._live_cutie_active),
            onboarding_preview=preview_snap,
            active_objects=active_objs,
            per_object_poses=per_poses,
            per_object_bboxes=per_bboxes,
            per_object_fail_counts=per_fails,
            onboarding_coverage_pct=float(self._onboarding_coverage_pct),
            onboarding_coverage_bins=int(self._onboarding_coverage_bins),
            onboarding_coverage_total_bins=12,
            compile_warmup_state=str(self._compile_warmup_state),
        )

    # =========================
    # 内部线程循环
    # =========================
    def _camera_loop(self) -> None:
        last_ts = 0.0
        while not self._stop_evt.is_set():
            try:
                frame = self.source.read(timeout_s=0.2)
            except Exception as e:
                if not self._stop_evt.is_set():
                    self._emit_error(f"读取帧源异常：{e}")
                    time.sleep(0.1)
                continue

            if self._stop_evt.is_set():
                break

            if frame is None:
                self._stop_evt.wait(0.01)
                continue

            now = time.monotonic()
            if last_ts > 0.0:
                dt = max(now - last_ts, 1e-4)
                inst_fps = 1.0 / dt
                with self._lock:
                    self._camera_fps = (
                        inst_fps if self._camera_fps <= 0.0 else 0.85 * self._camera_fps + 0.15 * inst_fps
                    )
            last_ts = now

            check_motion = False
            check_seq = 0
            check_session_id = -1
            ref_sig = None
            ref_frame = None
            ref_mask = None
            cur_live_mask = None
            last_cap_ts = 0.0
            last_cap_idx = -1
            max_d = 1.5
            cfg_snap = None
            with self._frame_cond:
                is_first = self._latest_frame is None
                self._latest_frame = frame
                if is_first or (not frame.is_duplicate):
                    self._latest_frame_seq += 1
                    if (
                        self._state == OnlineState.ONBOARDING
                        and self._onboarding_auto_collect
                        and self._latest_frame_seq > self._onboarding_last_seq
                    ):
                        self._onboarding_sample_counter += 1
                        stride = max(1, int(self.config.onboarding_sample_stride))
                        max_f = int(self.config.onboarding_max_frames)
                        if (
                            self._onboarding_sample_counter % stride == 0
                            and len(self._onboarding_frames) < max_f
                        ):
                            check_motion = True
                            check_seq = self._latest_frame_seq
                            check_session_id = self._onboarding_session_id
                            ref_sig = self._onboarding_last_sig
                            ref_frame = (
                                self._onboarding_frames[-1]
                                if (ref_sig is None and self._onboarding_frames)
                                else None
                            )
                            for m_prev in reversed(self._onboarding_masks):
                                if m_prev is not None:
                                    ref_mask = m_prev
                                    break
                            if ref_mask is None and self._onboarding_init_mask is not None:
                                ref_mask = self._onboarding_init_mask
                            if (
                                self._live_cutie_active
                                and self._live_cutie_has_valid_mask
                                and self._live_cutie_mask is not None
                            ):
                                cur_live_mask = self._live_cutie_mask
                            last_cap_ts = self._onboarding_last_capture_ts
                            last_cap_idx = self._onboarding_last_capture_idx
                            max_d = self._onboarding_max_depth_m
                            cfg_snap = replace(self.config)
                state = self._state
                obj_name = self._object_name
                cam_fps = self._camera_fps
                aux_mode = self._aux_mode
                aux_gen = self._aux_mode_gen
                self._frame_cond.notify_all()

            onboard_updated = False
            onboard_tel: Optional[TrackingTelemetry] = None
            full_status_msg: Optional[str] = None
            if check_motion:
                if ref_sig is None and ref_frame is not None:
                    ref_sig = _compute_motion_signature(
                        ref_frame.color_rgb, ref_frame.depth_m, max_d
                    )
                cur_sig = _compute_motion_signature(frame.color_rgb, frame.depth_m, max_d)
                roi_96x72 = _build_motion_roi_96x72(ref_mask, cur_live_mask)
                if ref_sig is None or not cfg_snap.onboarding_motion_gate:
                    moved = True
                else:
                    motion_varkw, motion_params = _get_callable_params(_has_significant_motion)
                    accepts_roi = motion_varkw or ("roi_mask" in motion_params)
                    moved = (
                        _has_significant_motion(cur_sig, ref_sig, cfg_snap, roi_mask=roi_96x72)
                        if accepts_roi
                        else _has_significant_motion(cur_sig, ref_sig, cfg_snap)
                    )
                min_iv = float(cfg_snap.onboarding_min_interval_s)
                dt_wall = max(0.0, now - last_cap_ts)
                dt_eff = dt_wall
                if isinstance(self.source, OfflineReplaySource) and not getattr(
                    self.source, "realtime_pace", True
                ):
                    src_fps = max(float(getattr(self.source, "_fps", 30.0)), 1.0)
                    if last_cap_idx >= 0:
                        dt_eff = max(
                            dt_wall, abs(int(frame.index) - int(last_cap_idx)) / src_fps
                        )
                cooldown_ok = (min_iv <= 0.0) or (dt_eff >= min_iv)

                with self._frame_cond:
                    if (
                        not self._stop_evt.is_set()
                        and self._state == OnlineState.ONBOARDING
                        and self._onboarding_auto_collect
                        and check_session_id == self._onboarding_session_id
                        and check_seq > self._onboarding_last_seq
                        and len(self._onboarding_frames) < int(self.config.onboarding_max_frames)
                    ):
                        max_f = int(self.config.onboarding_max_frames)
                        if moved and cooldown_ok:
                            live_mask_255: Optional[np.ndarray] = None
                            if (
                                self._live_cutie_active
                                and self._live_cutie_has_valid_mask
                                and self._live_cutie_mask is not None
                                and self._live_cutie_frame_seq == check_seq
                            ):
                                live_mask_255 = (
                                    (np.asarray(self._live_cutie_mask) > 0).astype(np.uint8) * 255
                                )
                            self._onboarding_frames.append(frame)
                            self._onboarding_masks.append(live_mask_255)
                            self._onboarding_frame_seqs.append(check_seq)
                            self._onboarding_last_seq = check_seq
                            self._onboarding_last_capture_ts = now
                            self._onboarding_last_capture_idx = int(frame.index)
                            self._onboarding_last_sig = cur_sig
                            self._onboarding_motion_status = "captured"
                            self._update_preview_meta_locked(
                                motion_status="captured", force_bump=True
                            )
                            onboard_updated = True
                            if len(self._onboarding_frames) >= max_f:
                                self._onboarding_auto_collect = False
                                full_status_msg = (
                                    f"已采满 {len(self._onboarding_frames)}/{max_f} 帧："
                                    f"可点击 Finish & Reconstruct，或调大 Onb Frames / 点击 Add More Views 继续补采。"
                                )
                        elif not moved:
                            if self._onboarding_last_sig is None and ref_sig is not None:
                                self._onboarding_last_sig = ref_sig
                            if self._onboarding_motion_status != "stationary":
                                self._onboarding_motion_status = "stationary"
                                self._update_preview_meta_locked(
                                    motion_status="stationary", force_bump=True
                                )
                                onboard_updated = True
                        if onboard_updated:
                            onboard_tel = self._get_telemetry_locked()
                        self._frame_cond.notify_all()
                    state = self._state

            if self._stop_evt.is_set():
                break

            if full_status_msg is not None:
                self._emit_status(full_status_msg)
            if onboard_tel is not None:
                self._push_telemetry(force=True, telemetry=onboard_tel)

            # 非 TRACKING 状态下直接推送流畅预览，不等待任何 GPU 重活
            if state != OnlineState.TRACKING:
                frame_label = self._format_frame_label(frame)
                vis = draw_hud(
                    frame.color_rgb,
                    state=state,
                    object_name=obj_name,
                    camera_fps=cam_fps,
                    tracking_fps=0.0,
                    frame_label=frame_label,
                )
                self._emit_main_rgb(vis)
                if not onboard_updated:
                    self._push_telemetry(force=False)

            if aux_mode == self.AUX_MODE_DEPTH:
                depth_vis = depth_to_colormap_rgb(frame.depth_m)
                self._emit_aux_rgb_checked(
                    depth_vis,
                    expected_mode=self.AUX_MODE_DEPTH,
                    expected_aux_gen=aux_gen,
                )

    def _do_cleanup_sam2(self, *, only_if_not_model_free: bool = False) -> None:
        """仅在工作线程（或工作线程已退出时）安全释放 Sam2PromptSegmentor，防止跨线程 CUDA 竞态。"""
        seg = None
        with self._lock:
            if not only_if_not_model_free or self._mode != "model-free" or self._stop_evt.is_set():
                seg = self._sam2_segmentor
                self._sam2_segmentor = None
        if seg is not None and hasattr(seg, "cleanup"):
            try:
                seg.cleanup()
            except Exception as e:
                logging.warning(f"清理 Sam2PromptSegmentor 时出现异常：{e}")

    def _worker_loop(self) -> None:
        try:
            while not self._stop_evt.is_set():
                # 优先处理控制指令（保持对 Stop Pose / Reset / Cancel 等指令的高响应度）
                with self._lock:
                    cur_state = self._state
                    in_tracking = cur_state == OnlineState.TRACKING
                    in_onboarding = cur_state == OnlineState.ONBOARDING
                    in_segmented = cur_state == OnlineState.SEGMENTED
                    has_live_anchor = (
                        (in_onboarding and (self._onboarding_init_mask is not None or self._captured_mask is not None))
                        or (in_segmented and self._captured_mask is not None)
                    )
                    need_cutie_init = has_live_anchor and (
                        not self._worker_cutie_initialized
                        or self._worker_cutie_gen != self._live_cutie_gen
                    )
                    has_pending_onboard_mask = False
                    if (
                        in_onboarding
                        and self._worker_cutie_initialized
                        and self._worker_cutie_gen == self._live_cutie_gen
                    ):
                        n_onb = min(
                            len(self._onboarding_frames),
                            len(self._onboarding_masks),
                            len(self._onboarding_frame_seqs),
                        )
                        for idx_m in range(1, n_onb):
                            if (
                                self._onboarding_masks[idx_m] is None
                                and self._onboarding_frame_seqs[idx_m] > self._worker_cutie_last_seq
                            ):
                                has_pending_onboard_mask = True
                                break
                    has_new_live_frame = (
                        has_live_anchor
                        and self._worker_cutie_initialized
                        and self._worker_cutie_gen == self._live_cutie_gen
                        and self._latest_frame is not None
                        and self._latest_frame_seq != self._worker_cutie_last_seq
                    )
                    has_live_cutie_work = (
                        has_live_anchor
                        and not (self._worker_cutie_failed and self._worker_cutie_gen == self._live_cutie_gen)
                        and (need_cutie_init or has_pending_onboard_mask or has_new_live_frame)
                    )
                    has_preview_work = in_onboarding and (
                        self._onboarding_session_id != self._preview_session_id
                        or self._preview_processed_count < len(self._onboarding_frames)
                    )
                try:
                    if in_tracking or has_live_cutie_work:
                        # 追踪/实时 Cutie 热路径使用无阻塞排空，消除每帧 2ms 人为睡眠；无新帧时由 _do_track_step 条件变量阻塞
                        cmd, payload = self._cmd_queue.get_nowait()
                    else:
                        timeout = 0.005 if has_preview_work else 0.05
                        cmd, payload = self._cmd_queue.get(timeout=timeout)
                except queue.Empty:
                    if in_tracking:
                        self._do_track_step()
                    elif in_onboarding:
                        did_cutie = False
                        if has_live_cutie_work:
                            did_cutie = bool(self._do_live_cutie_step())
                        if has_preview_work:
                            self._do_onboarding_preview_step()
                        elif has_live_cutie_work and not did_cutie:
                            self._stop_evt.wait(0.005)
                    elif in_segmented:
                        if has_live_cutie_work:
                            if not self._do_live_cutie_step():
                                self._stop_evt.wait(0.005)
                    continue

                if cmd == "__stop__":
                    break
                elif cmd == "cleanup_sam2":
                    self._do_cleanup_sam2(only_if_not_model_free=True)
                elif cmd == "reset_cutie":
                    self._do_reset_cutie()
                elif cmd == "load_object":
                    self._do_load_object(
                        payload["obj_name"],
                        force_rerender=bool(payload.get("force_rerender", False)),
                        prev_state=payload.get("prev_state"),
                        expected_mode=payload.get("expected_mode"),
                        gen=payload.get("gen"),
                    )
                elif cmd == "load_objects":
                    self._do_load_objects(
                        payload["obj_names"],
                        force_rerender=bool(payload.get("force_rerender", False)),
                        prev_state=payload.get("prev_state"),
                        expected_mode=payload.get("expected_mode"),
                        gen=payload.get("gen"),
                    )
                elif cmd == "segment":
                    self._do_segment(
                        auto_track=bool(payload.get("auto_track", False)),
                        prev_state=payload.get("prev_state"),
                        expected_mode=payload.get("expected_mode"),
                        gen=payload.get("gen"),
                    )
                elif cmd == "segment_prompt":
                    self._do_segment_prompt(
                        payload["prompt"],
                        auto_onboard=bool(payload.get("auto_onboard", False)),
                        prev_state=payload.get("prev_state"),
                        expected_mode=payload.get("expected_mode"),
                        gen=payload.get("gen"),
                    )
                elif cmd == "finish_onboarding":
                    self._do_finish_onboarding(
                        payload["frames"],
                        payload["init_mask"],
                        prepare_cnos=payload.get("prepare_cnos"),
                        masks=payload.get("masks"),
                        object_name=payload.get("object_name"),
                        auto_track=bool(payload.get("auto_track", False)),
                        expected_mode=payload.get("expected_mode"),
                        gen=payload.get("gen"),
                    )
                elif cmd == "use_offline_mask":
                    self._do_use_offline_mask(
                        auto_track=bool(payload.get("auto_track", False)),
                        prev_state=payload.get("prev_state"),
                        expected_mode=payload.get("expected_mode"),
                        gen=payload.get("gen"),
                    )
                elif cmd == "start_pose":
                    self._do_start_pose(
                        prev_state=payload.get("prev_state"),
                        gen=payload.get("gen"),
                        pose_gen=payload.get("pose_gen"),
                    )
                elif cmd == "start_tracking_reconstructed":
                    self._do_start_tracking_reconstructed(
                        prev_state=payload.get("prev_state"),
                        gen=payload.get("gen"),
                        pose_gen=payload.get("pose_gen"),
                    )
                elif cmd == "stop_pose":
                    self._do_stop_pose()
        finally:
            self._do_cleanup_sam2(only_if_not_model_free=False)

    def _do_reset_cutie(self) -> None:
        """在 GPU 工作线程内安全重置 Cutie 追踪状态。"""
        if self._pool.tracker_2d is not None and hasattr(self._pool.tracker_2d, "reset"):
            try:
                self._pool.tracker_2d.reset()
            except Exception:
                pass
        self._worker_cutie_gen = -1
        self._worker_cutie_initialized = False
        self._worker_cutie_failed = False
        self._worker_cutie_last_seq = -1

    def _init_live_cutie_on_worker(
        self,
        frame: RGBDFrame,
        frame_seq: int,
        mask_01: np.ndarray,
        *,
        session_gen: Optional[int],
        expected_mode: Optional[str],
        live_gen: int,
    ) -> Optional[np.ndarray]:
        """在 _worker_loop 线程内初始化实时 Cutie，并发布首帧 Cutie 叠加预览。"""
        h, w = frame.color_rgb.shape[:2]
        m01 = (np.asarray(mask_01) > 0).astype(np.uint8)
        if m01.shape[:2] != (h, w):
            m01 = cv2.resize(m01, (w, h), interpolation=cv2.INTER_NEAREST)
        if not np.any(m01):
            return None

        if hasattr(self._pool, "ensure_tracker_2d"):
            try:
                self._pool.ensure_tracker_2d(status_cb=self._emit_status)
            except Exception as e:
                logging.warning(f"懒加载/恢复 Cutie 失败，实时 2D 掩码将暂不可用：{e}")
                self._worker_cutie_gen = live_gen
                self._worker_cutie_initialized = False
                self._worker_cutie_failed = True
                return None
        elif self._pool.tracker_2d is None:
            self._worker_cutie_gen = live_gen
            self._worker_cutie_initialized = False
            self._worker_cutie_failed = True
            return None
        elif callable(getattr(self._pool.tracker_2d, "restore_to_gpu", None)):
            try:
                self._pool.tracker_2d.restore_to_gpu()
            except Exception as e:
                logging.warning(f"恢复 Cutie 至 GPU 失败：{e}")

        try:
            bbox_2d = self._pool.tracker_2d.initialize(
                frame.color_rgb,
                init_info={"mask": m01},
            )
        except Exception as e:
            logging.warning(f"Cutie initialize 失败，实时 2D 掩码回退禁用：{e}")
            self._worker_cutie_gen = live_gen
            self._worker_cutie_initialized = False
            self._worker_cutie_failed = True
            return None

        cutie_vis = _render_cutie_overlay(frame.color_rgb, m01, bbox_2d)
        self._worker_cutie_gen = live_gen
        self._worker_cutie_initialized = True
        self._worker_cutie_failed = False
        self._worker_cutie_last_seq = int(frame_seq)

        with self._lock:
            if (
                (session_gen is not None and session_gen != self._session_gen)
                or (expected_mode is not None and self._mode != expected_mode)
                or live_gen != self._live_cutie_gen
                or self._stop_evt.is_set()
                or self._state == OnlineState.STOPPED
            ):
                return None
            self._last_cutie_overlay = cutie_vis
            self._last_cutie_overlay_seq = int(frame_seq)
            self._live_cutie_active = True
            self._live_cutie_frame = frame
            self._live_cutie_frame_seq = int(frame_seq)
            self._live_cutie_mask = m01
            self._live_cutie_has_valid_mask = int(np.count_nonzero(m01)) >= 20
            self._live_cutie_bbox = [int(v) for v in bbox_2d]
        return cutie_vis

    def _do_live_cutie_step(self) -> bool:
        """在 SEGMENTED / ONBOARDING 状态下逐相机帧运行 Cutie 实时 2D 掩码追踪并按需推送至 Aux View。"""
        with self._lock:
            if self._stop_evt.is_set() or self._state not in (
                OnlineState.SEGMENTED,
                OnlineState.ONBOARDING,
            ):
                return False
            state_now = self._state
            session_gen = self._session_gen
            expected_mode = self._mode
            live_gen = self._live_cutie_gen
            aux_mode_step = self._aux_mode
            need_init = (
                not self._worker_cutie_initialized
                or self._worker_cutie_gen != live_gen
            )
            if need_init:
                anchor_frame: Optional[RGBDFrame] = None
                anchor_mask: Optional[np.ndarray] = None
                anchor_seq: int = self._latest_frame_seq
                if state_now == OnlineState.ONBOARDING and self._onboarding_frames:
                    # 优先使用最近一帧有效掩码（适配 Add More Views 后重新锚定），否则用第 0 帧
                    for i in range(len(self._onboarding_frames) - 1, -1, -1):
                        m_i = self._onboarding_masks[i] if i < len(self._onboarding_masks) else None
                        if m_i is not None and np.any(m_i > 0):
                            anchor_frame = self._onboarding_frames[i]
                            anchor_mask = m_i.copy()
                            anchor_seq = (
                                self._onboarding_frame_seqs[i]
                                if i < len(self._onboarding_frame_seqs)
                                else self._latest_frame_seq
                            )
                            break
                    if anchor_frame is None and self._onboarding_init_mask is not None:
                        anchor_frame = self._onboarding_frames[0]
                        anchor_mask = self._onboarding_init_mask.copy()
                        anchor_seq = (
                            self._onboarding_frame_seqs[0]
                            if self._onboarding_frame_seqs
                            else self._latest_frame_seq
                        )
                if anchor_frame is None and self._captured_frame is not None and self._captured_mask is not None:
                    anchor_frame = self._captured_frame
                    anchor_mask = self._captured_mask.copy()
                    anchor_seq = (
                        self._captured_frame_seq
                        if self._captured_frame_seq > 0
                        else self._latest_frame_seq
                    )
                aux_mode_init = aux_mode_step
                aux_gen_init = self._aux_mode_gen
            else:
                frame = None
                seq = -1
                if state_now == OnlineState.ONBOARDING:
                    n_onb = min(
                        len(self._onboarding_frames),
                        len(self._onboarding_masks),
                        len(self._onboarding_frame_seqs),
                    )
                    for idx_m in range(1, n_onb):
                        if (
                            self._onboarding_masks[idx_m] is None
                            and self._onboarding_frame_seqs[idx_m] > self._worker_cutie_last_seq
                        ):
                            frame = self._onboarding_frames[idx_m]
                            seq = self._onboarding_frame_seqs[idx_m]
                            break
                if frame is None:
                    frame = self._latest_frame
                    seq = self._latest_frame_seq

        if need_init:
            if anchor_frame is None or anchor_mask is None:
                return False
            cutie_vis = self._init_live_cutie_on_worker(
                anchor_frame,
                anchor_seq,
                (np.asarray(anchor_mask) > 0).astype(np.uint8),
                session_gen=session_gen,
                expected_mode=expected_mode,
                live_gen=live_gen,
            )
            if cutie_vis is not None:
                if aux_mode_init == self.AUX_MODE_CUTIE:
                    self._emit_aux_rgb_checked(
                        cutie_vis,
                        expected_mode=self.AUX_MODE_CUTIE,
                        expected_cutie_gen=live_gen,
                        expected_aux_gen=aux_gen_init,
                        require_states=(OnlineState.SEGMENTED, OnlineState.ONBOARDING),
                    )
                self._push_telemetry(force=False)
                return True
            return False

        if frame is None or seq == self._worker_cutie_last_seq or self._pool.tracker_2d is None:
            return False

        h, w = frame.color_rgb.shape[:2]
        try:
            raw_m = self._pool.tracker_2d.track_mask(frame.color_rgb)
            bbox_2d = self._pool.tracker_2d._parse_output(raw_m)
        except Exception as e:
            logging.warning(f"实时 Cutie track_mask 失败，将暂停实时掩码：{e}")
            self._worker_cutie_gen = live_gen
            self._worker_cutie_initialized = False
            self._worker_cutie_failed = True
            with self._lock:
                if live_gen == self._live_cutie_gen:
                    self._live_cutie_active = False
            return False

        mask_01 = (np.asarray(raw_m) > 0).astype(np.uint8)
        if mask_01.shape[:2] != (h, w):
            mask_01 = cv2.resize(mask_01, (w, h), interpolation=cv2.INTER_NEAREST)
        valid_mask = int(np.count_nonzero(mask_01)) >= 20
        # 仅在当前辅视图为 CUTIE 模式时渲染叠加图；否则只缓存原始掩码供切换时按需即时渲染
        cutie_vis: Optional[np.ndarray] = (
            _render_cutie_overlay(frame.color_rgb, mask_01, bbox_2d)
            if aux_mode_step == self.AUX_MODE_CUTIE
            else None
        )
        self._worker_cutie_last_seq = int(seq)

        emit_now = False
        aux_gen_commit = 0
        with self._lock:
            if (
                self._stop_evt.is_set()
                or self._session_gen != session_gen
                or self._live_cutie_gen != live_gen
                or self._state not in (OnlineState.SEGMENTED, OnlineState.ONBOARDING)
            ):
                return True
            self._last_cutie_overlay = cutie_vis
            self._last_cutie_overlay_seq = int(seq) if cutie_vis is not None else -1
            self._live_cutie_active = True
            self._live_cutie_frame = frame
            self._live_cutie_frame_seq = int(seq)
            self._live_cutie_mask = mask_01
            self._live_cutie_has_valid_mask = valid_mask
            self._live_cutie_bbox = [int(v) for v in bbox_2d]
            # 若 Onboarding 刚采入同 seq 帧，将精确实时 Cutie 掩码回填到 _onboarding_masks
            if self._state == OnlineState.ONBOARDING and valid_mask:
                for i in range(len(self._onboarding_frame_seqs) - 1, -1, -1):
                    if self._onboarding_frame_seqs[i] == seq:
                        if i < len(self._onboarding_masks):
                            self._onboarding_masks[i] = mask_01 * 255
                        break
            self._frame_cond.notify_all()
            emit_now = self._aux_mode == self.AUX_MODE_CUTIE
            aux_gen_commit = self._aux_mode_gen

        if emit_now:
            if cutie_vis is None:
                cutie_vis = _render_cutie_overlay(frame.color_rgb, mask_01, bbox_2d)
                with self._lock:
                    if (
                        self._live_cutie_gen == live_gen
                        and self._live_cutie_frame_seq == int(seq)
                    ):
                        self._last_cutie_overlay = cutie_vis
                        self._last_cutie_overlay_seq = int(seq)
            self._emit_aux_rgb_checked(
                cutie_vis,
                expected_mode=self.AUX_MODE_CUTIE,
                expected_cutie_gen=live_gen,
                expected_aux_gen=aux_gen_commit,
                require_states=(OnlineState.SEGMENTED, OnlineState.ONBOARDING),
            )
        return True

    def _do_onboarding_preview_step(self) -> None:
        """在 _worker_loop 空闲分支单步增量构建 Onboarding 3D 预览快照（持锁 O(1) 仅拷贝当前帧掩码）。"""
        with self._lock:
            if self._stop_evt.is_set() or self._state != OnlineState.ONBOARDING:
                return
            session_id = self._onboarding_session_id
            target_idx = (
                0 if session_id != self._preview_session_id else self._preview_processed_count
            )
            n_frames = len(self._onboarding_frames)
            if target_idx >= n_frames:
                if session_id == self._preview_session_id:
                    return
                frame = None
                stored_mask = None
                init_mask = None
            else:
                frame = self._onboarding_frames[target_idx]
                raw_m = (
                    self._onboarding_masks[target_idx]
                    if target_idx < len(self._onboarding_masks)
                    else None
                )
                stored_mask = None if raw_m is None else raw_m.copy()
                init_mask = (
                    None
                    if (target_idx != 0 or self._onboarding_init_mask is None)
                    else self._onboarding_init_mask.copy()
                )

        if session_id != self._preview_session_id:
            self._preview_session_id = session_id
            self._preview_processed_count = 0
            self._preview_points = np.zeros((0, 3), dtype=np.float32)
            self._preview_colors = np.zeros((0, 3), dtype=np.uint8)
            self._preview_cam_poses = []
            self._preview_last_pose = None
            self._preview_last_mask = None
            self._preview_last_z_med = None
            self._preview_cutie_initialized = False
            self._preview_cutie_failed = False

        idx = self._preview_processed_count
        if frame is None:
            return

        h, w = frame.color_rgb.shape[:2]
        mask_01 = np.zeros((h, w), dtype=np.uint8)

        if idx == 0:
            src_m = stored_mask if (stored_mask is not None and np.any(stored_mask > 0)) else init_mask
            if src_m is not None and np.any(src_m > 0):
                mask_01 = (np.asarray(src_m) > 0).astype(np.uint8)
                if mask_01.shape[:2] != (h, w):
                    mask_01 = cv2.resize(mask_01, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            if stored_mask is not None and int((np.asarray(stored_mask) > 0).sum()) >= 20:
                mask_01 = (np.asarray(stored_mask) > 0).astype(np.uint8)
                if mask_01.shape[:2] != (h, w):
                    mask_01 = cv2.resize(mask_01, (w, h), interpolation=cv2.INTER_NEAREST)
            else:
                mask_01 = _fallback_foreground_mask(
                    frame, self._preview_last_mask, self._preview_last_z_med
                )

        pts_cam, cols_u8, z_med = _extract_preview_points(frame, mask_01, max_points=600)
        if len(pts_cam) >= 16:
            T_cur = _estimate_preview_pose(
                pts_cam,
                self._preview_points,
                self._preview_last_pose,
                cols_cam=cols_u8,
                ref_colors=self._preview_colors,
            )
            pts_ob = ((T_cur[:3, :3] @ pts_cam.T).T + T_cur[:3, 3]).astype(np.float32)
            if len(self._preview_points) > 0:
                merged_pts = np.concatenate([self._preview_points, pts_ob], axis=0)
                merged_cols = np.concatenate([self._preview_colors, cols_u8], axis=0)
            else:
                merged_pts = pts_ob
                merged_cols = cols_u8
            self._preview_points, self._preview_colors = _downsample_preview_points(
                merged_pts, merged_cols, max_total=4000
            )
            self._preview_last_pose = T_cur
            self._preview_cam_poses.append(T_cur)
        else:
            fallback_pose = (
                np.eye(4, dtype=np.float32)
                if self._preview_last_pose is None
                else self._preview_last_pose.copy()
            )
            self._preview_cam_poses.append(fallback_pose)

        if np.any(mask_01 > 0):
            self._preview_last_mask = mask_01
        if z_med is not None:
            self._preview_last_z_med = z_med

        self._preview_processed_count = idx + 1
        cam_poses_arr = (
            np.stack(self._preview_cam_poses, axis=0).astype(np.float32)
            if self._preview_cam_poses
            else np.zeros((0, 4, 4), dtype=np.float32)
        )

        committed = False
        with self._lock:
            if (
                not self._stop_evt.is_set()
                and self._state == OnlineState.ONBOARDING
                and self._onboarding_session_id == session_id
            ):
                self._build_preview_snapshot_locked(
                    points_xyz=self._preview_points,
                    colors_rgb=self._preview_colors,
                    cam_poses=cam_poses_arr,
                )
                committed = True
        if committed:
            self._push_telemetry(force=True)

    def _is_cmd_stale_locked(self, gen: Optional[int], expected_mode: Optional[str]) -> bool:
        if self._stop_evt.is_set() or self._state == OnlineState.STOPPED:
            return True
        if gen is not None and gen != self._session_gen:
            return True
        if expected_mode is not None and self._mode != expected_mode:
            return True
        return False

    def _is_cmd_stale(self, gen: Optional[int], expected_mode: Optional[str]) -> bool:
        with self._lock:
            return self._is_cmd_stale_locked(gen, expected_mode)

    def _enter_cmd_state(
        self,
        state: OnlineState,
        gen: Optional[int],
        expected_mode: Optional[str],
    ) -> bool:
        """原子校验指令未过期后切换状态，避免锁外 TOCTOU 覆盖新会话状态。"""
        with self._lock:
            if self._is_cmd_stale_locked(gen, expected_mode):
                return False
            self._state = state
        self._push_telemetry(force=True)
        return True

    def _emit_aux_rgb_checked(
        self,
        rgb: Optional[np.ndarray],
        *,
        expected_mode: str,
        expected_cutie_gen: Optional[int] = None,
        expected_aux_gen: Optional[int] = None,
        require_states: Optional[Tuple[OnlineState, ...]] = None,
    ) -> bool:
        """发回调前持锁复检当前辅视图模式与代际，防止过时帧覆写新视图或已清空画布。"""
        with self._lock:
            if self._stop_evt.is_set() or self._state == OnlineState.STOPPED:
                return False
            if self._aux_mode != expected_mode:
                return False
            if expected_aux_gen is not None and self._aux_mode_gen != expected_aux_gen:
                return False
            if expected_cutie_gen is not None and self._live_cutie_gen != expected_cutie_gen:
                return False
            if require_states is not None and self._state not in require_states:
                return False
        self._emit_aux_rgb(rgb)
        return True

    # =========================
    # GPU / 业务执行单元（全部运行在 _worker_loop 单线程中）
    # =========================
    def _wait_for_frame(self, timeout_s: float = 3.0) -> Optional[RGBDFrame]:
        deadline = time.monotonic() + timeout_s
        with self._frame_cond:
            while self._latest_frame is None and not self._stop_evt.is_set():
                remain = deadline - time.monotonic()
                if remain <= 0.0:
                    return None
                self._frame_cond.wait(timeout=min(0.1, remain))
            return self._latest_frame

    def _do_load_object(
        self,
        obj_name: str,
        force_rerender: bool = False,
        *,
        prev_state: Optional[OnlineState] = None,
        expected_mode: Optional[str] = "model-based",
        gen: Optional[int] = None,
    ) -> None:
        with self._lock:
            if self._is_cmd_stale_locked(gen, expected_mode):
                return
            base_prev = prev_state if prev_state is not None else self._state
            self._state = OnlineState.LOADING_OBJECT
        self._push_telemetry(force=True)
        self._emit_status(f"正在初始化物体：{obj_name} ...")

        try:
            assets = discover_objects(self.config.objects_dir)
            if obj_name not in assets:
                raise FileNotFoundError(
                    f"物体目录 {self.config.objects_dir} 中找不到 {obj_name}"
                )
            asset = assets[obj_name]

            # 尽量等待一帧以拿到真实相机内参和分辨率
            frame = self._wait_for_frame(timeout_s=3.0)
            with self._lock:
                if self._is_cmd_stale_locked(gen, expected_mode):
                    return
                cfg = replace(self.config)
            K = frame.K if frame is not None else self.source.intrinsics
            img_size = (
                (int(frame.color_rgb.shape[0]), int(frame.color_rgb.shape[1]))
                if frame is not None
                else (self.source.image_size or (480, 640))
            )

            _seed_online_rng(cfg.seed, deterministic=bool(cfg.deterministic))
            self._pool.ensure_loaded(status_cb=self._emit_status)
            mesh = load_mesh_as_trimesh(asset.mesh_path)
            sym_tfs = None
            cont_axes = None
            sym_path = find_symmetry_in_dir(asset.root_dir)
            if sym_path is not None:
                try:
                    sym_tfs, cont_axes = load_offline_symmetry(asset.root_dir, symmetry_file=sym_path)
                    logging.info(f"{obj_name}: 在线模式已加载对称性配置 {sym_path}")
                except Exception as exc:
                    logging.warning(f"{obj_name}: 加载对称性配置失败，忽略：{exc}")
            debug_dir = os.path.join(cfg.cache_dir, "_debug", obj_name)
            ct_kwargs: Dict[str, Any] = {
                "name": obj_name,
                "mesh": mesh,
                "kf_scale": cfg.kf_scale,
                "debug_dir": debug_dir,
            }
            ct_vk, ct_params = _get_callable_params(self._pool.create_track)
            if ct_vk or "deterministic" in ct_params:
                ct_kwargs["deterministic"] = bool(cfg.deterministic)
            if (ct_vk or "symmetry_tfs" in ct_params) and sym_tfs is not None:
                ct_kwargs["symmetry_tfs"] = sym_tfs
            if (ct_vk or "continuous_axes" in ct_params) and cont_axes is not None:
                ct_kwargs["continuous_axes"] = cont_axes
            if ct_vk or "smooth_output" in ct_params:
                ct_kwargs["smooth_output"] = bool(cfg.enable_kf_smoothing)
            track = self._pool.create_track(**ct_kwargs)

            render_cfg = TemplateRenderConfig(
                radius=cfg.template_radius,
                light_intensity=cfg.light_intensity,
                img_size=img_size,
            )
            prep_kwargs: Dict[str, Any] = {
                "obj_name": obj_name,
                "mesh_path": asset.mesh_path,
                "K": K,
                "render_cfg": render_cfg,
                "force_rerender": force_rerender,
                "status_cb": self._emit_status,
            }
            prep_vk, prep_params = _get_callable_params(self._cnos.prepare_object)
            if prep_vk or "preloaded_mesh" in prep_params:
                prep_kwargs["preloaded_mesh"] = mesh
            self._cnos.prepare_object(**prep_kwargs)

            with self._lock:
                if (
                    (gen is not None and gen != self._session_gen)
                    or (expected_mode is not None and self._mode != expected_mode)
                    or self._stop_evt.is_set()
                    or self._state == OnlineState.STOPPED
                ):
                    return
                self._object_name = obj_name
                self._object_asset = asset
                self._track = track
                self._active_objects = [obj_name]
                self._tracks = {obj_name: track}
                self._object_ids = {obj_name: 1}
                self._captured_masks = {}
                self._last_poses = {obj_name: None}
                self._last_bboxes = {obj_name: list(LOST_BBOX)}
                self._last_fail_counts = {obj_name: 0}
                self._last_redetect_ts_by_obj = {}
                self._captured_frame = None
                self._captured_frame_seq = -1
                self._captured_mask = None
                self._set_seg_overlay_locked(None)
                self._clear_live_cutie_locked()
                self._last_cnos_score = None
                self._last_cnos_ms = None
                self._last_pose = None
                self._last_bbox = list(LOST_BBOX)
                self._last_fail_count = 0
                self._tracking_fps = 0.0
                self._state = OnlineState.READY
                aux_mode = self._aux_mode

            self._do_reset_cutie()
            if aux_mode != self.AUX_MODE_DEPTH:
                self._emit_aux_rgb_checked(None, expected_mode=aux_mode)
            self._emit_status(f"物体就绪：{obj_name}（可点击 Segment 抓帧分割）")
            self._push_telemetry(force=True)
        except Exception as e:
            fallback = (
                base_prev
                if base_prev in (OnlineState.IDLE, OnlineState.READY, OnlineState.SEGMENTED)
                else OnlineState.IDLE
            )
            if self._enter_cmd_state(fallback, gen, expected_mode):
                self._emit_error(f"初始化物体失败：{e}\n{traceback.format_exc()}")

    def _do_load_objects(
        self,
        obj_names: List[str],
        force_rerender: bool = False,
        *,
        prev_state: Optional[OnlineState] = None,
        expected_mode: Optional[str] = "model-based",
        gen: Optional[int] = None,
    ) -> None:
        """多物体初始化：依次创建 ObjectTrack（含对称性配置）并准备所有物体的 CNOS 模板特征。"""
        with self._lock:
            if self._is_cmd_stale_locked(gen, expected_mode):
                return
            base_prev = prev_state if prev_state is not None else self._state
            self._state = OnlineState.LOADING_OBJECT
        self._push_telemetry(force=True)
        self._emit_status(f"正在初始化 {len(obj_names)} 个物体：{', '.join(obj_names)} ...")

        try:
            assets = discover_objects(self.config.objects_dir)
            missing = [n for n in obj_names if n not in assets]
            if missing:
                raise FileNotFoundError(
                    f"物体目录 {self.config.objects_dir} 中找不到：{', '.join(missing)}"
                )

            frame = self._wait_for_frame(timeout_s=3.0)
            with self._lock:
                if self._is_cmd_stale_locked(gen, expected_mode):
                    return
                cfg = replace(self.config)
            K = frame.K if frame is not None else self.source.intrinsics
            img_size = (
                (int(frame.color_rgb.shape[0]), int(frame.color_rgb.shape[1]))
                if frame is not None
                else (self.source.image_size or (480, 640))
            )

            _seed_online_rng(cfg.seed, deterministic=bool(cfg.deterministic))
            self._pool.ensure_loaded(status_cb=self._emit_status)
            render_cfg = TemplateRenderConfig(
                radius=cfg.template_radius,
                light_intensity=cfg.light_intensity,
                img_size=img_size,
            )
            tracks_map: Dict[str, Any] = {}
            obj_ids_map: Dict[str, int] = {}
            ct_vk, ct_params = _get_callable_params(self._pool.create_track)
            prep_vk, prep_params = _get_callable_params(self._cnos.prepare_object)

            for idx_o, name in enumerate(obj_names, start=1):
                if self._is_cmd_stale(gen, expected_mode):
                    return
                asset = assets[name]
                mesh = load_mesh_as_trimesh(asset.mesh_path)
                sym_tfs = None
                cont_axes = None
                sym_path = find_symmetry_in_dir(asset.root_dir)
                if sym_path is not None:
                    try:
                        sym_tfs, cont_axes = load_offline_symmetry(asset.root_dir, symmetry_file=sym_path)
                    except Exception as exc:
                        logging.warning(f"{name}: 加载对称性配置失败，忽略：{exc}")
                debug_dir = os.path.join(cfg.cache_dir, "_debug", name)
                ct_kwargs: Dict[str, Any] = {
                    "name": name,
                    "mesh": mesh,
                    "kf_scale": cfg.kf_scale,
                    "debug_dir": debug_dir,
                }
                if ct_vk or "deterministic" in ct_params:
                    ct_kwargs["deterministic"] = bool(cfg.deterministic)
                if (ct_vk or "symmetry_tfs" in ct_params) and sym_tfs is not None:
                    ct_kwargs["symmetry_tfs"] = sym_tfs
                if (ct_vk or "continuous_axes" in ct_params) and cont_axes is not None:
                    ct_kwargs["continuous_axes"] = cont_axes
                if ct_vk or "smooth_output" in ct_params:
                    ct_kwargs["smooth_output"] = bool(cfg.enable_kf_smoothing)
                tracks_map[name] = self._pool.create_track(**ct_kwargs)
                obj_ids_map[name] = idx_o

                prep_kwargs: Dict[str, Any] = {
                    "obj_name": name,
                    "mesh_path": asset.mesh_path,
                    "K": K,
                    "render_cfg": render_cfg,
                    "force_rerender": force_rerender,
                    "status_cb": self._emit_status,
                }
                if prep_vk or "preloaded_mesh" in prep_params:
                    prep_kwargs["preloaded_mesh"] = mesh
                self._cnos.prepare_object(**prep_kwargs)

            first_name = obj_names[0]
            with self._lock:
                if (
                    (gen is not None and gen != self._session_gen)
                    or (expected_mode is not None and self._mode != expected_mode)
                    or self._stop_evt.is_set()
                    or self._state == OnlineState.STOPPED
                ):
                    return
                self._active_objects = list(obj_names)
                self._tracks = tracks_map
                self._object_ids = obj_ids_map
                self._object_name = first_name
                self._object_asset = assets[first_name]
                self._track = tracks_map[first_name]
                self._captured_frame = None
                self._captured_frame_seq = -1
                self._captured_mask = None
                self._captured_masks = {}
                self._set_seg_overlay_locked(None)
                self._clear_live_cutie_locked()
                self._last_cnos_score = None
                self._last_cnos_ms = None
                self._last_pose = None
                self._last_bbox = list(LOST_BBOX)
                self._last_fail_count = 0
                self._last_poses = {n: None for n in obj_names}
                self._last_bboxes = {n: list(LOST_BBOX) for n in obj_names}
                self._last_fail_counts = {n: 0 for n in obj_names}
                self._last_redetect_ts_by_obj = {}
                self._tracking_fps = 0.0
                self._state = OnlineState.READY
                aux_mode = self._aux_mode

            self._do_reset_cutie()
            if aux_mode != self.AUX_MODE_DEPTH:
                self._emit_aux_rgb_checked(None, expected_mode=aux_mode)
            self._emit_status(
                f"多物体就绪（{len(obj_names)} 个：{', '.join(obj_names)}），点击 Segment 执行全景分割。"
            )
            self._push_telemetry(force=True)
        except Exception as e:
            fallback = (
                base_prev
                if base_prev in (OnlineState.IDLE, OnlineState.READY, OnlineState.SEGMENTED)
                else OnlineState.IDLE
            )
            if self._enter_cmd_state(fallback, gen, expected_mode):
                self._emit_error(f"多物体初始化失败：{e}\n{traceback.format_exc()}")

    def _do_segment(
        self,
        auto_track: bool = False,
        *,
        prev_state: Optional[OnlineState] = None,
        expected_mode: Optional[str] = "model-based",
        gen: Optional[int] = None,
    ) -> None:
        with self._lock:
            if self._is_cmd_stale_locked(gen, expected_mode):
                return
            base_prev = prev_state if prev_state is not None else self._state
        fallback = (
            base_prev
            if base_prev in (OnlineState.IDLE, OnlineState.READY, OnlineState.SEGMENTED)
            else OnlineState.READY
        )
        frame = self._wait_for_frame(timeout_s=2.0)
        if frame is None:
            if self._enter_cmd_state(fallback, gen, expected_mode):
                self._emit_error("未收到任何图像帧，无法执行分割。")
            return

        with self._lock:
            if self._is_cmd_stale_locked(gen, expected_mode):
                return
            frame_seq = self._latest_frame_seq
            obj_name = self._object_name
            active_objects = list(self._active_objects) if len(self._active_objects) > 1 else []
            obj_ids_snap = dict(self._object_ids)
            cfg = replace(self.config)
            self._state = OnlineState.SEGMENTING
        self._push_telemetry(force=True)
        label_str = ", ".join(active_objects) if active_objects else obj_name
        self._emit_status(f"正在对当前帧执行 CNOS 分割 ({label_str})...")

        try:
            if len(active_objects) > 1 and hasattr(self._cnos, "segment_multi"):
                sm_kwargs: Dict[str, Any] = {
                    "color_rgb": frame.color_rgb,
                    "obj_names": active_objects,
                    "conf_threshold": cfg.conf_threshold,
                    "stability_score_thresh": cfg.stability_score_thresh,
                    "catalog_obj_names": active_objects,
                }
                has_vk_sm, sm_params = _get_callable_params(self._cnos.segment_multi)
                if has_vk_sm or "depth_m" in sm_params:
                    sm_kwargs["depth_m"] = frame.depth_m
                results_map, combined_overlay, elapsed_ms = self._cnos.segment_multi(**sm_kwargs)
                if not results_map:
                    raise RuntimeError(
                        f"未在当前画面检测到任何置信度 > {cfg.conf_threshold:.2f} 的目标（{label_str}）"
                    )
                H_f, W_f = frame.color_rgb.shape[:2]
                merged_lbl = np.zeros((H_f, W_f), dtype=np.uint8)
                cap_masks: Dict[str, np.ndarray] = {}
                bboxes_map: Dict[str, List[int]] = {}
                for name_i in active_objects:
                    if name_i in results_map:
                        m_u8 = (np.asarray(results_map[name_i].mask) > 0).astype(np.uint8)
                        cap_masks[name_i] = m_u8
                        oid = int(obj_ids_snap.get(name_i, 1))
                        merged_lbl[m_u8 > 0] = oid
                        bboxes_map[name_i] = list(results_map[name_i].bbox_xywh)
                    else:
                        bboxes_map[name_i] = list(LOST_BBOX)
                primary_name = active_objects[0] if active_objects[0] in results_map else next(iter(results_map.keys()))
                primary_res = results_map[primary_name]
                best_sc = max(r.best_score for r in results_map.values())
                with self._lock:
                    if self._is_cmd_stale_locked(gen, expected_mode):
                        return
                    self._captured_frame = frame
                    self._captured_frame_seq = frame_seq
                    self._captured_mask = merged_lbl
                    self._captured_masks = cap_masks
                    self._set_seg_overlay_locked(combined_overlay)
                    self._clear_live_cutie_locked()
                    live_gen = self._live_cutie_gen
                    self._last_cnos_score = best_sc
                    self._last_cnos_ms = elapsed_ms
                    self._last_bbox = list(primary_res.bbox_xywh)
                    self._last_bboxes = bboxes_map
                    self._state = OnlineState.SEGMENTED
                    aux_mode = self._aux_mode
                    aux_gen = self._aux_mode_gen

                if aux_mode == self.AUX_MODE_CNOS:
                    self._emit_aux_rgb_checked(
                        combined_overlay, expected_mode=self.AUX_MODE_CNOS, expected_aux_gen=aux_gen
                    )
                self._emit_status(
                    f"多物体分割完成：命中 {len(results_map)}/{len(active_objects)} 个目标 "
                    f"({', '.join(results_map.keys())})，最高分 {best_sc:.3f}，耗时 {elapsed_ms:.0f} ms"
                )
                self._push_telemetry(force=True)
                if auto_track and not self._stop_evt.is_set() and not self._is_cmd_stale(gen, expected_mode):
                    self._do_start_pose(prev_state=OnlineState.SEGMENTED, gen=gen)
                return

            seg_kwargs: Dict[str, Any] = {
                "conf_threshold": cfg.conf_threshold,
                "stability_score_thresh": cfg.stability_score_thresh,
                "num_max_dets": cfg.num_max_dets,
            }
            has_vk_seg, seg_params = _get_callable_params(self._cnos.segment)
            if has_vk_seg or "depth_m" in seg_params:
                seg_kwargs["depth_m"] = frame.depth_m
            result: SegmentResult = self._cnos.segment(frame.color_rgb, obj_name, **seg_kwargs)
            with self._lock:
                if self._is_cmd_stale_locked(gen, expected_mode):
                    return
                self._captured_frame = frame
                self._captured_frame_seq = frame_seq
                self._captured_mask = result.mask
                self._set_seg_overlay_locked(result.overlay_rgb)
                self._clear_live_cutie_locked()
                live_gen = self._live_cutie_gen
                self._last_cnos_score = result.best_score
                self._last_cnos_ms = result.elapsed_ms
                self._last_bbox = list(result.bbox_xywh)

            cutie_vis: Optional[np.ndarray] = None
            if not auto_track:
                cutie_vis = self._init_live_cutie_on_worker(
                    frame,
                    frame_seq,
                    result.mask,
                    session_gen=gen,
                    expected_mode=expected_mode,
                    live_gen=live_gen,
                )

            with self._lock:
                if self._is_cmd_stale_locked(gen, expected_mode):
                    return
                self._state = OnlineState.SEGMENTED
                aux_mode = self._aux_mode
                aux_gen = self._aux_mode_gen

            if aux_mode == self.AUX_MODE_CNOS:
                self._emit_aux_rgb_checked(
                    result.overlay_rgb, expected_mode=self.AUX_MODE_CNOS, expected_aux_gen=aux_gen
                )
            elif aux_mode == self.AUX_MODE_CUTIE and not auto_track:
                self._emit_aux_rgb_checked(
                    cutie_vis,
                    expected_mode=self.AUX_MODE_CUTIE,
                    expected_cutie_gen=live_gen,
                    expected_aux_gen=aux_gen,
                )

            self._emit_status(
                f"分割完成：最高分 {result.best_score:.3f}，"
                f"提案 {result.num_proposals}，命中 {result.num_matched}，耗时 {result.elapsed_ms:.0f} ms"
            )
            self._push_telemetry(force=True)

            if auto_track and not self._stop_evt.is_set() and not self._is_cmd_stale(gen, expected_mode):
                self._do_start_pose(prev_state=OnlineState.SEGMENTED, gen=gen)
        except Exception as e:
            if self._enter_cmd_state(fallback, gen, expected_mode):
                self._emit_error(f"CNOS 分割失败：{e}")

    def _do_use_offline_mask(
        self,
        auto_track: bool = False,
        *,
        prev_state: Optional[OnlineState] = None,
        expected_mode: Optional[str] = None,
        gen: Optional[int] = None,
    ) -> None:
        if self._is_cmd_stale(gen, expected_mode):
            return
        base_prev = prev_state if prev_state is not None else self.state
        fallback = (
            base_prev
            if base_prev in (OnlineState.IDLE, OnlineState.READY, OnlineState.SEGMENTED)
            else OnlineState.IDLE
        )
        mask = self.source.get_first_frame_mask()
        if mask is None:
            if not self._is_cmd_stale(gen, expected_mode):
                self._set_state(fallback)
                self._emit_error("当前帧源不包含首帧离线 mask (masks/000000.png)。")
            return

        if isinstance(self.source, OfflineReplaySource):
            self.source.set_paused(True)
            self.source.seek(0)
            frame = self.source.read(timeout_s=1.0)
            # read() 在 paused=True 时不会前进 idx，因此 frame 即为第 0 帧
        else:
            frame = self._wait_for_frame(timeout_s=2.0)

        if frame is None:
            if not self._is_cmd_stale(gen, expected_mode):
                self._set_state(fallback)
                self._emit_error("读取首帧失败，无法使用离线 mask。")
            return

        mask_u8 = (np.asarray(mask) > 0).astype(np.uint8)
        if mask_u8.shape[:2] != frame.color_rgb.shape[:2]:
            mask_u8 = cv2.resize(
                mask_u8,
                (frame.color_rgb.shape[1], frame.color_rgb.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )

        overlay = render_mask_overlay(frame.color_rgb, [mask_u8], [1.0])
        bbox = mask_to_bbox(mask_u8)
        with self._lock:
            if (
                (gen is not None and gen != self._session_gen)
                or (expected_mode is not None and self._mode != expected_mode)
                or self._stop_evt.is_set()
                or self._state == OnlineState.STOPPED
            ):
                return
            if self._mode == "model-free":
                self._onboarding_session_id += 1
                self._onboarding_frames.clear()
                self._onboarding_masks.clear()
                self._onboarding_frame_seqs.clear()
                self._onboarding_init_mask = None
                self._onboarding_last_sig = None
                self._onboarding_preview = None
                self._track = None
                self._reconstructed_mesh = None
                self._reconstructed_mesh_path = None
                self._reconstructed_cam_poses = None
                self._recon_reg_frame = None
                self._recon_reg_mask = None
                self._last_pose = None
                self._last_fail_count = 0
                self._tracking_fps = 0.0
            frame_seq = self._latest_frame_seq
            self._captured_frame = frame
            self._captured_frame_seq = frame_seq
            self._captured_mask = mask_u8
            self._set_seg_overlay_locked(overlay)
            self._clear_live_cutie_locked()
            live_gen = self._live_cutie_gen
            self._last_cnos_score = 1.0
            self._last_cnos_ms = 0.0
            self._last_bbox = list(bbox)

        cutie_vis: Optional[np.ndarray] = None
        if not auto_track:
            cutie_vis = self._init_live_cutie_on_worker(
                frame,
                frame_seq,
                mask_u8,
                session_gen=gen,
                expected_mode=expected_mode,
                live_gen=live_gen,
            )

        with self._lock:
            if self._is_cmd_stale_locked(gen, expected_mode):
                return
            self._state = OnlineState.SEGMENTED
            aux_mode = self._aux_mode
            aux_gen = self._aux_mode_gen

        if aux_mode == self.AUX_MODE_CNOS:
            self._emit_aux_rgb_checked(
                overlay, expected_mode=self.AUX_MODE_CNOS, expected_aux_gen=aux_gen
            )
        elif aux_mode == self.AUX_MODE_CUTIE and not auto_track:
            self._emit_aux_rgb_checked(
                cutie_vis,
                expected_mode=self.AUX_MODE_CUTIE,
                expected_cutie_gen=live_gen,
                expected_aux_gen=aux_gen,
            )

        self._emit_status("已载入回放目录的首帧离线 mask（可直接点击 Start Pose）。")
        self._push_telemetry(force=True)

        if auto_track and not self._stop_evt.is_set() and not self._is_cmd_stale(gen, expected_mode):
            self._do_start_pose(prev_state=OnlineState.SEGMENTED, gen=gen)
        elif base_prev == OnlineState.ERROR and not self._is_cmd_stale(gen, expected_mode):
            self._set_state(OnlineState.SEGMENTED)

    def _do_segment_prompt(
        self,
        prompt: Any,
        auto_onboard: bool = False,
        *,
        prev_state: Optional[OnlineState] = None,
        expected_mode: Optional[str] = "model-free",
        gen: Optional[int] = None,
    ) -> None:
        with self._lock:
            if self._is_cmd_stale_locked(gen, expected_mode):
                return
            base_prev = prev_state if prev_state is not None else self._state
        fallback = (
            base_prev
            if base_prev in (OnlineState.IDLE, OnlineState.READY, OnlineState.SEGMENTED)
            else OnlineState.IDLE
        )
        frame = self._wait_for_frame(timeout_s=2.0)
        if frame is None:
            if self._enter_cmd_state(fallback, gen, expected_mode):
                self._emit_error("未收到任何图像帧，无法执行 SAM2 Prompt 分割。")
            return

        with self._lock:
            if self._is_cmd_stale_locked(gen, expected_mode):
                return
            frame_seq = self._latest_frame_seq
            obj_name = self._object_name or "model_free_obj"
            self._state = OnlineState.SEGMENTING
        self._push_telemetry(force=True)
        self._emit_status(f"正在执行 SAM2 Prompt ({getattr(prompt, 'mode', '?')}) 首帧分割...")

        try:
            src_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if src_root not in sys.path:
                sys.path.insert(0, src_root)
            import model_free.segmentor as mf_seg

            t0 = time.perf_counter()
            seg_cls = mf_seg.Sam2PromptSegmentor
            seg = None
            old_seg = None
            with self._lock:
                if (
                    (gen is not None and gen != self._session_gen)
                    or (expected_mode is not None and self._mode != expected_mode)
                    or self._stop_evt.is_set()
                    or self._state == OnlineState.STOPPED
                ):
                    return
                if self._sam2_segmentor is None or type(self._sam2_segmentor) is not seg_cls:
                    old_seg = self._sam2_segmentor
                    self._sam2_segmentor = None
                else:
                    seg = self._sam2_segmentor

            if old_seg is not None and hasattr(old_seg, "cleanup"):
                try:
                    old_seg.cleanup()
                except Exception as e:
                    logging.warning(f"清理旧 Sam2PromptSegmentor 时出现异常：{e}")

            if seg is None:
                with _relaxed_determinism():
                    seg = seg_cls()
                stale_new_seg = None
                old_seg2 = None
                with self._lock:
                    if (
                        (gen is not None and gen != self._session_gen)
                        or (expected_mode is not None and self._mode != expected_mode)
                        or self._stop_evt.is_set()
                        or self._state == OnlineState.STOPPED
                    ):
                        stale_new_seg = seg
                        if self._sam2_segmentor is not None and (
                            self._mode != "model-free"
                            or self._stop_evt.is_set()
                            or self._state == OnlineState.STOPPED
                        ):
                            old_seg2 = self._sam2_segmentor
                            self._sam2_segmentor = None
                    else:
                        self._sam2_segmentor = seg
                if old_seg2 is not None and hasattr(old_seg2, "cleanup"):
                    try:
                        old_seg2.cleanup()
                    except Exception:
                        pass
                if stale_new_seg is not None:
                    if hasattr(stale_new_seg, "cleanup"):
                        try:
                            stale_new_seg.cleanup()
                        except Exception:
                            pass
                    return

            with _relaxed_determinism():
                raw_mask = seg.segment(frame.color_rgb, prompt)

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            mask_u8 = (np.asarray(raw_mask) > 0).astype(np.uint8)
            if mask_u8.shape[:2] != frame.color_rgb.shape[:2]:
                mask_u8 = cv2.resize(
                    mask_u8,
                    (frame.color_rgb.shape[1], frame.color_rgb.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            if not np.any(mask_u8):
                raise RuntimeError("SAM 2.1 Prompt 分割结果为空掩码，请重新框选或点击目标。")

            bbox = mask_to_bbox(mask_u8)
            overlay = render_mask_overlay(frame.color_rgb, [mask_u8], scores=None)

            stale_seg = None
            with self._lock:
                if (
                    (gen is not None and gen != self._session_gen)
                    or (expected_mode is not None and self._mode != expected_mode)
                    or self._stop_evt.is_set()
                    or self._state == OnlineState.STOPPED
                ):
                    if self._sam2_segmentor is not None and (
                        self._mode != "model-free"
                        or self._stop_evt.is_set()
                        or self._state == OnlineState.STOPPED
                    ):
                        stale_seg = self._sam2_segmentor
                        self._sam2_segmentor = None
                    stale = True
                else:
                    stale = False
                    self._object_name = obj_name
                    self._track = None
                    self._reconstructed_mesh = None
                    self._reconstructed_mesh_path = None
                    self._reconstructed_cam_poses = None
                    self._recon_reg_frame = None
                    self._recon_reg_mask = None
                    self._last_pose = None
                    self._last_fail_count = 0
                    self._tracking_fps = 0.0
                    self._onboarding_session_id += 1
                    self._onboarding_frames.clear()
                    self._onboarding_masks.clear()
                    self._onboarding_frame_seqs.clear()
                    self._onboarding_init_mask = None
                    self._onboarding_last_sig = None
                    self._onboarding_preview = None
                    self._captured_frame = frame
                    self._captured_frame_seq = frame_seq
                    self._captured_mask = mask_u8
                    self._set_seg_overlay_locked(overlay)
                    self._clear_live_cutie_locked()
                    live_gen = self._live_cutie_gen
                    self._last_cnos_score = None
                    self._last_cnos_ms = elapsed_ms
                    self._last_bbox = list(bbox)
            if stale_seg is not None and hasattr(stale_seg, "cleanup"):
                try:
                    stale_seg.cleanup()
                except Exception:
                    pass
            if stale:
                return

            cutie_vis = self._init_live_cutie_on_worker(
                frame,
                frame_seq,
                mask_u8,
                session_gen=gen,
                expected_mode=expected_mode,
                live_gen=live_gen,
            )

            with self._lock:
                if self._is_cmd_stale_locked(gen, expected_mode):
                    return
                self._state = OnlineState.SEGMENTED
                aux_mode = self._aux_mode
                aux_gen = self._aux_mode_gen

            if aux_mode == self.AUX_MODE_CNOS:
                self._emit_aux_rgb_checked(
                    overlay, expected_mode=self.AUX_MODE_CNOS, expected_aux_gen=aux_gen
                )
            elif aux_mode == self.AUX_MODE_CUTIE:
                self._emit_aux_rgb_checked(
                    cutie_vis,
                    expected_mode=self.AUX_MODE_CUTIE,
                    expected_cutie_gen=live_gen,
                    expected_aux_gen=aux_gen,
                )

            self._emit_status(
                f"SAM2 Prompt 分割完成：像素数 {int(mask_u8.sum())}，耗时 {elapsed_ms:.0f} ms"
            )
            self._push_telemetry(force=True)

            if auto_onboard and not self._stop_evt.is_set() and not self._is_cmd_stale(gen, expected_mode):
                self.start_onboarding(auto_collect=True)
        except Exception as e:
            stale_seg = None
            with self._lock:
                is_stale = self._is_cmd_stale_locked(gen, expected_mode)
                if is_stale and self._sam2_segmentor is not None and (
                    self._mode != "model-free"
                    or self._stop_evt.is_set()
                    or self._state == OnlineState.STOPPED
                ):
                    stale_seg = self._sam2_segmentor
                    self._sam2_segmentor = None
                if not is_stale:
                    self._state = fallback
            if stale_seg is not None and hasattr(stale_seg, "cleanup"):
                try:
                    stale_seg.cleanup()
                except Exception:
                    pass
            if not is_stale:
                self._push_telemetry(force=True)
                self._emit_error(f"SAM2 Prompt 分割失败：{e}\n{traceback.format_exc()}")

    def _do_finish_onboarding(
        self,
        frames: List[RGBDFrame],
        init_mask: np.ndarray,
        prepare_cnos: Optional[bool] = None,
        *,
        masks: Optional[List[Optional[np.ndarray]]] = None,
        object_name: Optional[str] = None,
        auto_track: bool = False,
        expected_mode: Optional[str] = "model-free",
        gen: Optional[int] = None,
    ) -> None:
        if not self._enter_cmd_state(OnlineState.RECONSTRUCTING, gen, expected_mode):
            return
        with self._lock:
            req_method = str(self.config.recon_method)
        self._emit_status(
            f"正在执行掩码整理与 3D 重建 ({len(frames)} 帧，算法: {req_method})..."
        )

        src_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if src_root not in sys.path:
            sys.path.insert(0, src_root)

        class _FallbackReconCancelled(RuntimeError):
            pass

        mf_rec_ref: Any = None

        def _collect_cancel_exc_types() -> Tuple[type, ...]:
            cands: List[type] = [_FallbackReconCancelled]
            for mod_name in (
                "model_free.types",
                "model_free.reconstructor",
                "model_free",
                "src.model_free.types",
                "src.model_free.reconstructor",
                "src.model_free",
            ):
                mod = sys.modules.get(mod_name)
                cls = getattr(mod, "ReconstructionCancelledError", None) if mod is not None else None
                if isinstance(cls, type) and issubclass(cls, BaseException) and cls not in cands:
                    cands.append(cls)
            if mf_rec_ref is not None:
                cls = getattr(mf_rec_ref, "ReconstructionCancelledError", None)
                if isinstance(cls, type) and issubclass(cls, BaseException) and cls not in cands:
                    cands.append(cls)
            return tuple(cands)

        try:
            from model_free.types import ReconstructionCancelledError
        except ImportError:
            ReconstructionCancelledError = _FallbackReconCancelled  # type: ignore[assignment,misc]

        try:
            with self._lock:
                if (
                    (gen is not None and gen != self._session_gen)
                    or (expected_mode is not None and self._mode != expected_mode)
                    or self._stop_evt.is_set()
                    or self._state == OnlineState.STOPPED
                ):
                    return
                cfg = replace(self.config)
                obj_name = object_name or self._object_name or "model_free_obj"

            min_req = 1 if (cfg.recon_method == "sam3d" or bool(cfg.allow_single_view)) else 2
            if len(frames) < min_req or init_mask is None or not np.any(np.asarray(init_mask) > 0):
                raise ValueError("Onboarding 帧或首帧掩码无效，无法重建 3D 模型。")

            import model_free.reconstructor as mf_rec
            import model_free.segmentor as mf_seg
            from model_free.types import OnboardingConfig

            mf_rec_ref = mf_rec
            cancel_cls = getattr(mf_rec, "ReconstructionCancelledError", ReconstructionCancelledError)

            if self._recon_cancel_evt.is_set():
                raise cancel_cls("用户取消了 3D 重建。")

            _seed_online_rng(cfg.seed, deterministic=bool(cfg.deterministic))

            rgbs = [np.ascontiguousarray(f.color_rgb, dtype=np.uint8) for f in frames]
            depths = [np.ascontiguousarray(f.depth_m, dtype=np.float32) for f in frames]
            K = np.asarray(frames[0].K, dtype=np.float64).reshape(3, 3)
            init_mask_255 = ((np.asarray(init_mask) > 0).astype(np.uint8)) * 255

            # 1. 优先复用 Onboarding 逐帧实时 Cutie 掩码（避免跳帧批处理漂移）；缺失时按需加载 Cutie 并回退
            masks_255: Optional[List[np.ndarray]] = None
            if masks is not None and len(masks) == len(frames):
                candidate_masks: List[np.ndarray] = [init_mask_255]
                all_present = True
                non_empty_cnt = 1
                for idx_m in range(1, len(frames)):
                    m_i = masks[idx_m]
                    if m_i is None:
                        all_present = False
                        break
                    h_i, w_i = rgbs[idx_m].shape[:2]
                    m_arr = (np.asarray(m_i) > 0).astype(np.uint8) * 255
                    if m_arr.shape[:2] != (h_i, w_i):
                        m_arr = cv2.resize(m_arr, (w_i, h_i), interpolation=cv2.INTER_NEAREST)
                    if np.any(m_arr > 0):
                        non_empty_cnt += 1
                    candidate_masks.append(m_arr)
                if all_present and non_empty_cnt >= min_req:
                    masks_255 = candidate_masks
                    self._emit_status(f"复用 {len(masks_255)} 帧实时 Cutie 掩码进行 3D 重建...")

            if masks_255 is None:
                if hasattr(self._pool, "ensure_tracker_2d"):
                    self._pool.ensure_tracker_2d(status_cb=self._emit_status)
                else:
                    self._pool.ensure_loaded(status_cb=self._emit_status)
                prop_fn = mf_seg.propagate_masks_cutie
                prop_kwargs: Dict[str, Any] = {}
                prop_varkw, prop_params = _get_callable_params(prop_fn)
                if ("tracker" in prop_params or prop_varkw) and self._pool.tracker_2d is not None:
                    prop_kwargs["tracker"] = self._pool.tracker_2d
                if "empty_cuda_cache" in prop_params or prop_varkw:
                    prop_kwargs["empty_cuda_cache"] = False
                if "cutie_seg_threshold" in prop_params or prop_varkw:
                    prop_kwargs["cutie_seg_threshold"] = float(cfg.cutie_seg_threshold)
                if "erosion_size" in prop_params or prop_varkw:
                    prop_kwargs["erosion_size"] = int(cfg.erosion_size)
                masks_prop = prop_fn(rgbs, init_mask_255, **prop_kwargs)
                masks_255 = [
                    ((np.asarray(m) > 0).astype(np.uint8)) * 255 for m in masks_prop
                ]
                # propagate_masks_cutie 结束后会 reset tracker，标记工作线程需重新初始化实时 Cutie
                self._worker_cutie_initialized = False
                with self._lock:
                    self._live_cutie_active = False
                    self._live_cutie_gen += 1
                if len(masks_255) != len(rgbs):
                    raise RuntimeError(
                        f"Cutie 掩码数量 ({len(masks_255)}) 与 onboarding 帧数 ({len(rgbs)}) 不匹配"
                    )

            if self._recon_cancel_evt.is_set():
                raise cancel_cls("用户取消了 3D 重建。")

            # 1b. 原子持久化原始 Onboarding RGB-D 帧与掩码（先写同级 staging 目录并校验每次 cv2.imwrite，全部成功后再替换）
            if cfg.save_reconstructed_mesh and cfg.save_onboarding_data:
                recon_obj_root = os.path.join(cfg.cache_dir, "_reconstructed", obj_name)
                onb_data_dir = os.path.join(recon_obj_root, "onboarding_data")
                staging_dir: Optional[str] = None
                backup_dir: Optional[str] = None
                try:
                    os.makedirs(recon_obj_root, exist_ok=True)
                    staging_dir = tempfile.mkdtemp(
                        prefix=".onboarding_data_tmp_", dir=recon_obj_root
                    )
                    rgb_dir = os.path.join(staging_dir, "rgb")
                    dep_dir = os.path.join(staging_dir, "depth")
                    msk_dir = os.path.join(staging_dir, "masks")
                    os.makedirs(rgb_dir, exist_ok=True)
                    os.makedirs(dep_dir, exist_ok=True)
                    os.makedirs(msk_dir, exist_ok=True)
                    np.savetxt(os.path.join(staging_dir, "cam_K.txt"), K)
                    with open(os.path.join(staging_dir, "depth_scale.txt"), "w", encoding="utf-8") as f_ds:
                        f_ds.write("0.001\n")
                    for idx_f, (rgb_f, dep_f, msk_f) in enumerate(zip(rgbs, depths, masks_255)):
                        fname = f"{idx_f:06d}.png"
                        rgb_p = os.path.join(rgb_dir, fname)
                        if not cv2.imwrite(rgb_p, cv2.cvtColor(rgb_f, cv2.COLOR_RGB2BGR)):
                            raise OSError(f"cv2.imwrite 写入 RGB 失败：{rgb_p}")
                        dep_mm = np.where(
                            np.isfinite(dep_f) & (dep_f > 0.0),
                            np.clip(np.round(dep_f * 1000.0), 0.0, 65535.0),
                            0.0,
                        ).astype(np.uint16)
                        dep_p = os.path.join(dep_dir, fname)
                        if not cv2.imwrite(dep_p, dep_mm):
                            raise OSError(f"cv2.imwrite 写入 Depth 失败：{dep_p}")
                        msk_u8 = ((np.asarray(msk_f) > 0).astype(np.uint8)) * 255
                        msk_p = os.path.join(msk_dir, fname)
                        if not cv2.imwrite(msk_p, msk_u8):
                            raise OSError(f"cv2.imwrite 写入 Mask 失败：{msk_p}")
                    if os.path.exists(onb_data_dir):
                        backup_dir = os.path.join(
                            recon_obj_root,
                            f".onboarding_data_bak_{os.getpid()}_{time.monotonic_ns()}",
                        )
                        os.replace(onb_data_dir, backup_dir)
                    try:
                        os.replace(staging_dir, onb_data_dir)
                        staging_dir = None
                    except Exception:
                        if (
                            backup_dir is not None
                            and os.path.exists(backup_dir)
                            and not os.path.exists(onb_data_dir)
                        ):
                            os.replace(backup_dir, onb_data_dir)
                            backup_dir = None
                        raise
                    if backup_dir is not None and os.path.exists(backup_dir):
                        shutil.rmtree(backup_dir, ignore_errors=True)
                        backup_dir = None
                except Exception as exc:
                    if staging_dir is not None and os.path.exists(staging_dir):
                        shutil.rmtree(staging_dir, ignore_errors=True)
                    logging.warning(f"保存 onboarding_data 至 {onb_data_dir} 失败（已保留旧数据）：{exc}")

            # 2. Neural Object Modeling 3D 重建
            save_dir = (
                os.path.join(cfg.cache_dir, "_reconstructed", obj_name)
                if cfg.save_reconstructed_mesh
                else None
            )
            onb_cfg_kwargs: Dict[str, Any] = {
                "max_onboarding_frames": max(2, int(cfg.onboarding_max_frames)),
                "sample_stride": int(cfg.onboarding_sample_stride),
                "num_keyframes": int(cfg.onboarding_num_keyframes),
                "n_step": int(cfg.nom_steps),
                "mesh_resolution": float(cfg.mesh_resolution),
                "save_dir": save_dir,
            }
            cfg_varkw, cfg_params = _get_callable_params(OnboardingConfig)
            if "enable_hand_occlusion_filter" in cfg_params or cfg_varkw:
                onb_cfg_kwargs["enable_hand_occlusion_filter"] = bool(
                    cfg.enable_hand_occlusion_filter
                )
            if "recon_method" in cfg_params or cfg_varkw:
                onb_cfg_kwargs["recon_method"] = str(cfg.recon_method)
            if "pose_method" in cfg_params or cfg_varkw:
                onb_cfg_kwargs["pose_method"] = str(cfg.pose_method)
            onb_cfg = OnboardingConfig(**onb_cfg_kwargs)

            recon_fn = mf_rec.reconstruct_object_mesh
            recon_kwargs: Dict[str, Any] = {}
            rec_varkw, rec_params = _get_callable_params(recon_fn)
            if "cfg" in rec_params or rec_varkw:
                recon_kwargs["cfg"] = onb_cfg
            if "cancel_event" in rec_params or rec_varkw:
                recon_kwargs["cancel_event"] = self._recon_cancel_evt

            # 2b. 重建前卸载空闲 GPU 模型（SAM2 / CNOS / FoundationPose / Cutie）至 CPU，
            # 让 SAM 3D 在 24 GB 显卡上全 GPU 高速运行，并同步重置 Cutie 内存态标记（卸载会清空 cutie_processor）
            offload_components_for_reconstruction(
                model_pool=self._pool,
                cnos_service=self._cnos,
                sam2_segmentor=self._sam2_segmentor,
            )
            self._worker_cutie_initialized = False
            self._worker_cutie_failed = False
            self._worker_cutie_last_seq = -1
            with self._lock:
                self._live_cutie_active = False
                self._live_cutie_gen += 1

            t0 = time.perf_counter()
            try:
                recon = recon_fn(rgbs, depths, masks_255, K, **recon_kwargs)
            finally:
                if not self._stop_evt.is_set() and self._state != OnlineState.STOPPED:
                    restore_components_after_reconstruction(
                        model_pool=self._pool,
                        cnos_service=self._cnos,
                        sam2_segmentor=self._sam2_segmentor,
                    )
            recon_ms = (time.perf_counter() - t0) * 1000.0
            if self._recon_cancel_evt.is_set():
                raise cancel_cls("用户取消了 3D 重建。")
            if recon is None or getattr(recon, "mesh", None) is None or len(recon.mesh.vertices) == 0:
                raise RuntimeError("Neural Object Modeling 重建返回空网格。")

            mesh_verts, mesh_faces, mesh_vcols = _extract_mesh_preview_data(recon.mesh)
            recon_poses = getattr(recon, "cam_in_obs", None)
            recon_poses_arr: Optional[np.ndarray] = None
            if recon_poses is not None:
                rp = np.asarray(recon_poses, dtype=np.float32)
                if rp.ndim == 3 and rp.shape[1:] == (4, 4) and len(rp) > 0:
                    recon_poses_arr = rp

            # 3. 恢复追踪模型并创建 ObjectTrack（重建耗时与下游追踪/CNOS准备耗时分开计量）
            t_prep0 = time.perf_counter()
            self._pool.ensure_loaded(status_cb=self._emit_status)
            debug_dir = os.path.join(cfg.cache_dir, "_debug", obj_name)
            ct_kwargs_mf: Dict[str, Any] = {
                "name": obj_name,
                "mesh": recon.mesh,
                "kf_scale": cfg.kf_scale,
                "debug_dir": debug_dir,
            }
            ct_vk_mf, ct_params_mf = _get_callable_params(self._pool.create_track)
            if ct_vk_mf or "deterministic" in ct_params_mf:
                ct_kwargs_mf["deterministic"] = bool(cfg.deterministic)
            if ct_vk_mf or "smooth_output" in ct_params_mf:
                ct_kwargs_mf["smooth_output"] = bool(cfg.enable_kf_smoothing)
            track = self._pool.create_track(**ct_kwargs_mf)

            do_cnos = cfg.enable_post_recon_cnos if prepare_cnos is None else bool(prepare_cnos)
            cnos_prepared_here = False
            if do_cnos and hasattr(self._cnos, "prepare_object_from_mesh"):
                img_size = (int(rgbs[0].shape[0]), int(rgbs[0].shape[1]))
                render_cfg = TemplateRenderConfig(
                    radius=cfg.template_radius,
                    light_intensity=cfg.light_intensity,
                    img_size=img_size,
                )
                self._cnos.prepare_object_from_mesh(
                    obj_name=obj_name,
                    mesh=recon.mesh,
                    K=K,
                    render_cfg=render_cfg,
                    force_rerender=True,
                    status_cb=self._emit_status,
                )
                cnos_prepared_here = True
            prep_ms = (time.perf_counter() - t_prep0) * 1000.0
            logging.info(f"3D 重建纯耗时 {recon_ms:.0f} ms，下游追踪/模板准备耗时 {prep_ms:.0f} ms")

            # 确定重建后默认回退注册帧（最后一张含有效掩码的 onboarding 帧）
            reg_idx = 0
            for idx in range(len(frames) - 1, -1, -1):
                if np.any(masks_255[idx] > 0):
                    reg_idx = idx
                    break
            reg_frame = frames[reg_idx]
            reg_mask_01 = (masks_255[reg_idx] > 0).astype(np.uint8)
            if not np.any(reg_mask_01):
                reg_frame = frames[0]
                reg_mask_01 = (init_mask_255 > 0).astype(np.uint8)
            with self._lock:
                if (
                    (gen is not None and gen != self._session_gen)
                    or (expected_mode is not None and self._mode != expected_mode)
                    or self._stop_evt.is_set()
                    or self._state == OnlineState.STOPPED
                ):
                    return
                if object_name is not None:
                    self._object_name = obj_name
                self._track = track
                self._reconstructed_mesh = recon.mesh
                self._reconstructed_mesh_path = (
                    str(recon.mesh_path) if getattr(recon, "mesh_path", None) else None
                )
                self._reconstructed_cam_poses = recon_poses_arr
                self._recon_reg_frame = reg_frame
                self._recon_reg_mask = reg_mask_01.copy()
                self._recon_cnos_ready_key = (obj_name, id(recon.mesh)) if cnos_prepared_here else None
                cur_prev = self._onboarding_preview
                if cur_prev is not None:
                    prev_pts = cur_prev["points_xyz"]
                    prev_cols = cur_prev["colors_rgb"]
                    prev_poses = (
                        recon_poses_arr
                        if recon_poses_arr is not None
                        else cur_prev["cam_poses"]
                    )
                else:
                    prev_pts = np.zeros((0, 3), dtype=np.float32)
                    prev_cols = np.zeros((0, 3), dtype=np.uint8)
                    prev_poses = (
                        recon_poses_arr
                        if recon_poses_arr is not None
                        else np.zeros((0, 4, 4), dtype=np.float32)
                    )
                self._onboarding_motion_status = "reconstructed"
                self._build_preview_snapshot_locked(
                    points_xyz=prev_pts,
                    colors_rgb=prev_cols,
                    cam_poses=prev_poses,
                    mesh_vertices=mesh_verts,
                    mesh_faces=mesh_faces,
                    mesh_vertex_colors=mesh_vcols,
                    collected_count=len(frames),
                    target_count=int(cfg.onboarding_max_frames),
                    motion_status="reconstructed",
                )
                if not auto_track:
                    self._state = OnlineState.RECONSTRUCTED
                    recon_tel = self._get_telemetry_locked()
                else:
                    self._state = OnlineState.REGISTERING
                    pose_gen = self._pose_gen
                    recon_tel = self._get_telemetry_locked()

            self._push_telemetry(force=True, telemetry=recon_tel)

            recon_summary = _format_recon_summary(recon, str(cfg.recon_method))
            if not auto_track:
                self._emit_status(
                    f"3D 网格重建完成（耗时 {recon_ms:.0f} ms，{len(mesh_verts)} 顶点 / {len(mesh_faces)} 面，{recon_summary}）。"
                    f"请在 3D 预览中检查效果，可选择 Start Tracking、Re-Reconstruct、Add More Views、Save CAD 或 Reset to Segment。"
                )
                return
            self._emit_status(
                f"3D 网格重建完成（耗时 {recon_ms:.0f} ms，{len(mesh_verts)} 顶点 / {len(mesh_faces)} 面，{recon_summary}），开始首帧位姿注册..."
            )

            # 4. auto_track=True（无头 CLI 等）直接执行注册并进入 TRACKING
            if hasattr(track, "kf"):
                track.kf.measurement_noise_scale = float(cfg.kf_scale)

            pose = track.register(
                color=reg_frame.color_rgb,
                depth=reg_frame.depth_m,
                K=reg_frame.K,
                mask=reg_mask_01,
                iteration=int(cfg.est_refine_iter),
            )
            with self._lock:
                if (
                    (gen is not None and gen != self._session_gen)
                    or (expected_mode is not None and self._mode != expected_mode)
                    or self._stop_evt.is_set()
                    or self._state == OnlineState.STOPPED
                ):
                    return
                if pose_gen != self._pose_gen:
                    self._captured_frame = reg_frame
                    self._captured_mask = reg_mask_01
                    self._last_bbox = list(mask_to_bbox(reg_mask_01))
                    self._post_register_cancel_state_locked()
                    cancelled_after_reg = True
                else:
                    cancelled_after_reg = False
            if cancelled_after_reg:
                self._emit_status("已取消首帧位姿注册。")
                self._push_telemetry(force=True)
                return

            bbox_2d = self._pool.tracker_2d.initialize(
                reg_frame.color_rgb,
                init_info={"mask": reg_mask_01},
            )
            cutie_vis = _render_cutie_overlay(reg_frame.color_rgb, reg_mask_01, bbox_2d)
            total_ms = (time.perf_counter() - t0) * 1000.0
            vis_rgb = track.draw(reg_frame.K, reg_frame.color_rgb.copy(), pose)

            with self._lock:
                if (
                    (gen is not None and gen != self._session_gen)
                    or (expected_mode is not None and self._mode != expected_mode)
                    or self._stop_evt.is_set()
                    or self._state == OnlineState.STOPPED
                ):
                    return
                self._captured_frame = reg_frame
                self._captured_mask = reg_mask_01
                if pose_gen != self._pose_gen:
                    self._last_bbox = list(mask_to_bbox(reg_mask_01))
                    self._post_register_cancel_state_locked()
                    cancelled_commit = True
                else:
                    cancelled_commit = False
                    self._last_pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
                    self._last_bbox = [int(v) for v in bbox_2d]
                    self._last_latency_ms = total_ms
                    self._last_fail_count = 0
                    self._tracking_fps = 0.0
                    self._last_tracked_seq = self._latest_frame_seq
                    self._last_cutie_overlay = cutie_vis
                    self._last_cutie_overlay_seq = self._latest_frame_seq
                    self._live_cutie_active = True
                    self._live_cutie_frame = reg_frame
                    self._live_cutie_frame_seq = self._latest_frame_seq
                    self._live_cutie_mask = reg_mask_01.copy()
                    self._live_cutie_has_valid_mask = int(np.count_nonzero(reg_mask_01)) >= 20
                    self._live_cutie_bbox = [int(v) for v in bbox_2d]
                    self._worker_cutie_gen = self._live_cutie_gen
                    self._worker_cutie_initialized = True
                    self._worker_cutie_failed = False
                    self._worker_cutie_last_seq = self._latest_frame_seq
                    self._state = OnlineState.TRACKING
                    cam_fps = self._camera_fps
                    aux_mode = self._aux_mode
                    aux_gen = self._aux_mode_gen
                    live_gen_commit = self._live_cutie_gen
                    committed_pose = self._last_pose.copy()
                    tracking_tel = self._get_telemetry_locked()
            if cancelled_commit:
                self._emit_status("已取消首帧位姿注册。")
                self._push_telemetry(force=True)
                return

            self._push_telemetry(force=True, telemetry=tracking_tel)
            vis_hud = draw_hud(
                vis_rgb,
                state=OnlineState.TRACKING,
                object_name=obj_name,
                camera_fps=cam_fps,
                tracking_fps=0.0,
                latency_ms=total_ms,
                pose=committed_pose,
                frame_label=self._format_frame_label(reg_frame),
                in_place=True,
            )
            self._emit_main_rgb(vis_hud)
            if aux_mode == self.AUX_MODE_CUTIE:
                self._emit_aux_rgb_checked(
                    cutie_vis,
                    expected_mode=self.AUX_MODE_CUTIE,
                    expected_cutie_gen=live_gen_commit,
                    expected_aux_gen=aux_gen,
                    require_states=(OnlineState.TRACKING,),
                )
            self._emit_status(
                f"Model-free 重建与注册完成（耗时 {total_ms:.0f} ms），已进入实时 6-DoF 追踪。"
            )

            if (
                cfg.auto_resume_replay_on_track
                and isinstance(self.source, OfflineReplaySource)
                and self.source.is_paused
            ):
                with self._lock:
                    should_resume = (
                        pose_gen == self._pose_gen
                        and self._state == OnlineState.TRACKING
                        and not self._stop_evt.is_set()
                        and (gen is None or gen == self._session_gen)
                        and (expected_mode is None or self._mode == expected_mode)
                    )
                if should_resume:
                    self.source.set_paused(False)
        except Exception as e:
            if isinstance(e, _collect_cancel_exc_types()):
                recovered_cancel = False
                with self._frame_cond:
                    if not self._is_cmd_stale_locked(gen, expected_mode):
                        self._recon_cancel_evt.clear()
                        self._onboarding_auto_collect = False
                        self._state = OnlineState.ONBOARDING
                        self._onboarding_motion_status = "paused"
                        self._update_preview_meta_locked(motion_status="paused", force_bump=True)
                        self._frame_cond.notify_all()
                        recovered_cancel = True
                if recovered_cancel:
                    self._emit_status("已取消重建，已保留已采帧。")
                    self._push_telemetry(force=True)
            else:
                if self._enter_cmd_state(OnlineState.ERROR, gen, expected_mode):
                    self._emit_error(f"Onboarding 重建失败：{e}\n{traceback.format_exc()}")

    def _post_register_cancel_state_locked(self) -> OnlineState:
        has_mask = self._captured_mask is not None
        has_obj = self._track is not None
        if self._mode == "model-free" and self._reconstructed_mesh is not None and has_obj:
            next_state = OnlineState.RECONSTRUCTED
        elif has_mask:
            next_state = OnlineState.SEGMENTED
        elif has_obj:
            next_state = OnlineState.READY
        else:
            next_state = OnlineState.IDLE
        self._last_pose = None
        self._last_fail_count = 0
        self._tracking_fps = 0.0
        self._state = next_state
        return next_state

    def _do_start_tracking_reconstructed(
        self,
        *,
        prev_state: Optional[OnlineState] = None,
        gen: Optional[int] = None,
        pose_gen: Optional[int] = None,
    ) -> None:
        """在 model-free RECONSTRUCTED 状态下注册位姿并启动实时追踪。"""
        self._do_start_pose(
            prev_state=prev_state or OnlineState.RECONSTRUCTED,
            gen=gen,
            pose_gen=pose_gen,
            from_reconstructed=True,
        )

    def _do_start_pose(
        self,
        *,
        prev_state: Optional[OnlineState] = None,
        gen: Optional[int] = None,
        pose_gen: Optional[int] = None,
        from_reconstructed: bool = False,
    ) -> None:
        if self._is_cmd_stale(gen, None):
            return
        with self._lock:
            is_multi = (not from_reconstructed) and len(self._active_objects) > 1 and len(self._tracks) > 1
        if is_multi:
            self._do_start_pose_multi(prev_state=prev_state, gen=gen, pose_gen=pose_gen)
            return
        cancelled_early = False
        frame: Optional[RGBDFrame] = None
        mask: Optional[np.ndarray] = None
        frame_seq: int = -1
        used_live_frame = False
        cur_live_gen = 0
        need_live_cnos_relocate = False
        live_reloc_frame: Optional[RGBDFrame] = None
        live_reloc_seq: int = -1
        recon_mesh_for_cnos = None
        recon_cnos_key_now: Optional[Tuple[str, int]] = None
        force_fresh_cutie = False
        with self._lock:
            if (
                (gen is not None and gen != self._session_gen)
                or self._stop_evt.is_set()
                or self._state == OnlineState.STOPPED
            ):
                return
            if pose_gen is not None and pose_gen != self._pose_gen:
                if self._state == OnlineState.REGISTERING:
                    self._post_register_cancel_state_locked()
                cancelled_early = True
            else:
                track = self._track
                obj_name = self._object_name
                cfg = replace(self.config)
                cur_live_gen = self._live_cutie_gen
                latest_f = self._latest_frame
                latest_s = self._latest_frame_seq
                if from_reconstructed:
                    live_cutie_is_current = (
                        self._live_cutie_active
                        and self._live_cutie_has_valid_mask
                        and self._live_cutie_frame is not None
                        and self._live_cutie_mask is not None
                        and self._live_cutie_frame_seq == latest_s
                    )
                    recon_frame_is_stale = (
                        (not live_cutie_is_current)
                        and (latest_f is not None)
                        and (
                            self._recon_reg_frame is None
                            or latest_f.index != self._recon_reg_frame.index
                            or abs(float(latest_f.timestamp) - float(self._recon_reg_frame.timestamp)) > 0.5
                        )
                    )
                    can_live_cnos = (
                        recon_frame_is_stale
                        and (self._reconstructed_mesh is not None)
                        and hasattr(self._cnos, "prepare_object_from_mesh")
                        and hasattr(self._cnos, "segment")
                    )
                    if can_live_cnos and track is not None:
                        need_live_cnos_relocate = True
                        live_reloc_frame = latest_f
                        live_reloc_seq = latest_s
                        recon_mesh_for_cnos = self._reconstructed_mesh
                        recon_cnos_key_now = self._recon_cnos_ready_key
                        self._state = OnlineState.REGISTERING
                        pose_gen_at_start = self._pose_gen if pose_gen is None else pose_gen
                    elif (
                        self._live_cutie_active
                        and self._live_cutie_has_valid_mask
                        and self._live_cutie_frame is not None
                        and self._live_cutie_mask is not None
                    ):
                        frame = self._live_cutie_frame
                        mask = self._live_cutie_mask.copy()
                        frame_seq = self._live_cutie_frame_seq
                        used_live_frame = True
                    elif self._recon_reg_frame is not None and self._recon_reg_mask is not None:
                        frame = self._recon_reg_frame
                        mask = self._recon_reg_mask.copy()
                        frame_seq = self._latest_frame_seq
                    else:
                        frame = self._captured_frame
                        mask = self._captured_mask
                        frame_seq = self._captured_frame_seq
                else:
                    if (
                        self._live_cutie_active
                        and self._live_cutie_has_valid_mask
                        and self._live_cutie_frame is not None
                        and self._live_cutie_mask is not None
                        and self._live_cutie_frame_seq > self._captured_frame_seq
                    ):
                        frame = self._live_cutie_frame
                        mask = self._live_cutie_mask.copy()
                        frame_seq = self._live_cutie_frame_seq
                        used_live_frame = True
                    else:
                        frame = self._captured_frame
                        mask = self._captured_mask
                        frame_seq = (
                            self._captured_frame_seq
                            if self._captured_frame_seq > 0
                            else self._latest_frame_seq
                        )
                if (not need_live_cnos_relocate) and frame is not None and mask is not None and track is not None:
                    self._state = OnlineState.REGISTERING
                    pose_gen_at_start = self._pose_gen if pose_gen is None else pose_gen
        if cancelled_early:
            self._emit_status("已取消首帧位姿注册。")
            self._push_telemetry(force=True)
            return

        # 实时流在 3D 重建与预览确认期间已前进时，绝不复用数十秒前的旧帧注册：
        # 先使用重建网格通过 CNOS 在当前实时画面中快速重定位目标，再初始化 Cutie 与 FoundationPose。
        if need_live_cnos_relocate and live_reloc_frame is not None and recon_mesh_for_cnos is not None:
            self._push_telemetry(force=True)
            self._emit_status(f"正在使用重建 3D 网格在当前实时画面中定位 {obj_name} (CNOS)...")
            try:
                want_key = (obj_name, id(recon_mesh_for_cnos))
                if recon_cnos_key_now != want_key:
                    img_size_live = (
                        int(live_reloc_frame.color_rgb.shape[0]),
                        int(live_reloc_frame.color_rgb.shape[1]),
                    )
                    render_cfg_live = TemplateRenderConfig(
                        radius=cfg.template_radius,
                        light_intensity=cfg.light_intensity,
                        img_size=img_size_live,
                    )
                    prep_kwargs: Dict[str, Any] = {
                        "obj_name": obj_name,
                        "mesh": recon_mesh_for_cnos,
                        "K": live_reloc_frame.K,
                        "render_cfg": render_cfg_live,
                        "status_cb": self._emit_status,
                    }
                    has_vk_pm, pm_params = _get_callable_params(self._cnos.prepare_object_from_mesh)
                    if has_vk_pm or "force_rerender" in pm_params:
                        prep_kwargs["force_rerender"] = True
                    self._cnos.prepare_object_from_mesh(**prep_kwargs)
                    with self._lock:
                        if self._reconstructed_mesh is recon_mesh_for_cnos:
                            self._recon_cnos_ready_key = want_key

                # 模板渲染完成后再取最新一帧，最大程度消除实时画面滞后
                with self._lock:
                    if (
                        (gen is not None and gen != self._session_gen)
                        or self._stop_evt.is_set()
                        or self._state == OnlineState.STOPPED
                    ):
                        return
                    if pose_gen_at_start != self._pose_gen:
                        self._post_register_cancel_state_locked()
                        cancelled_reloc = True
                    else:
                        cancelled_reloc = False
                        f_now = self._latest_frame if self._latest_frame is not None else live_reloc_frame
                        s_now = self._latest_frame_seq if self._latest_frame is not None else live_reloc_seq
                if cancelled_reloc:
                    self._emit_status("已取消首帧位姿注册。")
                    self._push_telemetry(force=True)
                    return

                reloc_seg_kwargs: Dict[str, Any] = {
                    "conf_threshold": float(cfg.conf_threshold),
                    "stability_score_thresh": float(cfg.stability_score_thresh),
                    "num_max_dets": 1,
                }
                has_vk_rl, rl_params = _get_callable_params(self._cnos.segment)
                if has_vk_rl or "depth_m" in rl_params:
                    reloc_seg_kwargs["depth_m"] = f_now.depth_m
                det_live = self._cnos.segment(f_now.color_rgb, obj_name, **reloc_seg_kwargs)
            except Exception as exc:
                logging.warning(f"重建后实时 CNOS 重定位异常：{exc}")
                det_live = None

            with self._lock:
                if (
                    (gen is not None and gen != self._session_gen)
                    or self._stop_evt.is_set()
                    or self._state == OnlineState.STOPPED
                ):
                    return
                if pose_gen_at_start != self._pose_gen:
                    self._post_register_cancel_state_locked()
                    cancelled_reloc_after = True
                else:
                    cancelled_reloc_after = False
            if cancelled_reloc_after:
                self._emit_status("已取消首帧位姿注册。")
                self._push_telemetry(force=True)
                return

            if (
                det_live is not None
                and getattr(det_live, "mask", None) is not None
                and int(np.count_nonzero(det_live.mask)) >= 50
            ):
                frame = f_now
                mask = (np.asarray(det_live.mask) > 0).astype(np.uint8)
                frame_seq = s_now
                used_live_frame = True
                force_fresh_cutie = True
                self._emit_status(
                    f"当前画面 CNOS 重定位成功（置信度 {float(getattr(det_live, 'best_score', getattr(det_live, 'score', 0.0))):.2f}），开始注册实时 6-DoF 位姿..."
                )
            else:
                self._set_state(OnlineState.RECONSTRUCTED)
                self._emit_status(
                    "当前实时画面中未能通过 CNOS 定位重建物体（可能移出视野或严重遮挡）。"
                    "请将物体放回镜头前重试 Start Tracking，或点击 Reset to Segment 重新点选目标。"
                )
                return

        if frame is None or mask is None or track is None:
            if not self._is_cmd_stale(gen, None):
                fallback = (
                    prev_state
                    if prev_state in (
                        OnlineState.IDLE,
                        OnlineState.READY,
                        OnlineState.SEGMENTED,
                        OnlineState.RECONSTRUCTED,
                    )
                    else OnlineState.IDLE
                )
                self._set_state(fallback)
                self._emit_status("缺少物体或首帧分割掩码，无法启动追踪。")
            return

        mask_01 = (np.asarray(mask) > 0).astype(np.uint8)
        self._push_telemetry(force=True)
        self._emit_status(f"正在注册首帧 6-DoF 位姿 ({obj_name}, iter={cfg.est_refine_iter})...")

        try:
            if hasattr(track, "kf"):
                track.kf.measurement_noise_scale = float(cfg.kf_scale)

            t0 = time.perf_counter()
            pose = track.register(
                color=frame.color_rgb,
                depth=frame.depth_m,
                K=frame.K,
                mask=mask_01,
                iteration=int(cfg.est_refine_iter),
            )
            with self._lock:
                if (
                    (gen is not None and gen != self._session_gen)
                    or self._stop_evt.is_set()
                    or self._state == OnlineState.STOPPED
                ):
                    return
                if pose_gen_at_start != self._pose_gen:
                    self._post_register_cancel_state_locked()
                    cancelled_after_reg = True
                else:
                    cancelled_after_reg = False
            if cancelled_after_reg:
                self._emit_status("已取消首帧位姿注册。")
                self._push_telemetry(force=True)
                return

            # 若实时 Cutie 已同步在同一帧上（且未强制用实时重定位重置），直接复用其记忆，避免重复 initialize
            reuse_live_cutie = False
            if not force_fresh_cutie:
                with self._lock:
                    if (
                        self._worker_cutie_initialized
                        and self._worker_cutie_gen == self._live_cutie_gen
                        and self._live_cutie_active
                        and self._live_cutie_frame is frame
                        and self._pool.tracker_2d is not None
                    ):
                        reuse_live_cutie = True
                        bbox_2d = list(self._live_cutie_bbox)
            if not reuse_live_cutie:
                bbox_2d = self._pool.tracker_2d.initialize(
                    frame.color_rgb,
                    init_info={"mask": mask_01},
                )
            cutie_vis = _render_cutie_overlay(frame.color_rgb, mask_01, bbox_2d)
            reg_ms = (time.perf_counter() - t0) * 1000.0

            vis_rgb = track.draw(frame.K, frame.color_rgb.copy(), pose)
            with self._lock:
                if (
                    (gen is not None and gen != self._session_gen)
                    or self._stop_evt.is_set()
                    or self._state == OnlineState.STOPPED
                ):
                    return
                if pose_gen_at_start != self._pose_gen:
                    self._post_register_cancel_state_locked()
                    cancelled_commit = True
                else:
                    cancelled_commit = False
                    self._last_pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
                    self._last_bbox = [int(v) for v in bbox_2d]
                    self._last_latency_ms = reg_ms
                    self._last_fail_count = 0
                    self._tracking_fps = 0.0
                    self._last_tracked_seq = self._latest_frame_seq
                    self._last_cutie_overlay = cutie_vis
                    self._last_cutie_overlay_seq = self._latest_frame_seq
                    self._live_cutie_active = True
                    self._live_cutie_frame = frame
                    self._live_cutie_frame_seq = self._latest_frame_seq
                    self._live_cutie_mask = mask_01.copy()
                    self._live_cutie_has_valid_mask = int(np.count_nonzero(mask_01)) >= 20
                    self._live_cutie_bbox = [int(v) for v in bbox_2d]
                    self._worker_cutie_gen = self._live_cutie_gen
                    self._worker_cutie_initialized = True
                    self._worker_cutie_failed = False
                    self._worker_cutie_last_seq = self._latest_frame_seq
                    self._state = OnlineState.TRACKING
                    cam_fps = self._camera_fps
                    aux_mode = self._aux_mode
                    aux_gen = self._aux_mode_gen
                    live_gen_commit = self._live_cutie_gen
                    committed_pose = self._last_pose.copy()
                    tracking_tel = self._get_telemetry_locked()
            if cancelled_commit:
                self._emit_status("已取消首帧位姿注册。")
                self._push_telemetry(force=True)
                return

            self._push_telemetry(force=True, telemetry=tracking_tel)
            vis_hud = draw_hud(
                vis_rgb,
                state=OnlineState.TRACKING,
                object_name=obj_name,
                camera_fps=cam_fps,
                tracking_fps=0.0,
                latency_ms=reg_ms,
                pose=committed_pose,
                frame_label=self._format_frame_label(frame),
                in_place=True,
            )
            self._emit_main_rgb(vis_hud)
            if aux_mode == self.AUX_MODE_CUTIE:
                self._emit_aux_rgb_checked(
                    cutie_vis,
                    expected_mode=self.AUX_MODE_CUTIE,
                    expected_cutie_gen=live_gen_commit,
                    expected_aux_gen=aux_gen,
                    require_states=(OnlineState.TRACKING,),
                )
            self._emit_status(f"首帧注册成功（耗时 {reg_ms:.0f} ms），实时追踪已启动。")

            # 回放调试友好：如果当时停在第 0 帧，注册成功后自动恢复播放后续帧
            if (
                cfg.auto_resume_replay_on_track
                and isinstance(self.source, OfflineReplaySource)
                and self.source.is_paused
            ):
                with self._lock:
                    should_resume = (
                        pose_gen_at_start == self._pose_gen
                        and self._state == OnlineState.TRACKING
                        and not self._stop_evt.is_set()
                        and (gen is None or gen == self._session_gen)
                    )
                if should_resume:
                    self.source.set_paused(False)
        except Exception as e:
            if not self._is_cmd_stale(gen, None):
                fallback_err = (
                    OnlineState.RECONSTRUCTED
                    if (from_reconstructed and self._reconstructed_mesh is not None)
                    else OnlineState.SEGMENTED
                )
                self._set_state(fallback_err)
                self._emit_error(f"首帧注册失败：{e}\n{traceback.format_exc()}")

    def _do_stop_pose(self) -> None:
        with self._lock:
            if self._stop_evt.is_set() or self._state not in (
                OnlineState.TRACKING,
                OnlineState.REGISTERING,
            ):
                return
            has_mask = self._captured_mask is not None
            has_obj = self._track is not None
            if self._mode == "model-free" and self._reconstructed_mesh is not None and has_obj:
                next_state = OnlineState.RECONSTRUCTED
            elif has_mask:
                next_state = OnlineState.SEGMENTED
            elif has_obj:
                next_state = OnlineState.READY
            else:
                next_state = OnlineState.IDLE
            self._state = next_state
            self._tracking_fps = 0.0
        self._emit_status("已停止实时位姿追踪。")
        self._push_telemetry(force=True)

    def _do_start_pose_multi(
        self,
        *,
        prev_state: Optional[OnlineState] = None,
        gen: Optional[int] = None,
        pose_gen: Optional[int] = None,
    ) -> None:
        """Phase 2 在线多物体首帧注册与多 ID Cutie 初始化。"""
        with self._lock:
            if (
                (gen is not None and gen != self._session_gen)
                or self._stop_evt.is_set()
                or self._state == OnlineState.STOPPED
            ):
                return
            if pose_gen is not None and pose_gen != self._pose_gen:
                if self._state == OnlineState.REGISTERING:
                    self._post_register_cancel_state_locked()
                self._push_telemetry(force=True)
                return
            active_objects = list(self._active_objects)
            tracks_map = dict(self._tracks)
            obj_ids_map = dict(self._object_ids)
            cap_masks = {k: v.copy() for k, v in self._captured_masks.items()}
            frame = self._captured_frame
            cfg = replace(self.config)
            pose_gen_at_start = self._pose_gen if pose_gen is None else pose_gen
            if frame is None or not cap_masks:
                fallback = prev_state if prev_state in (OnlineState.READY, OnlineState.SEGMENTED) else OnlineState.READY
                self._state = fallback
                missing_mask = True
            else:
                missing_mask = False
                self._state = OnlineState.REGISTERING
        if missing_mask:
            self._emit_status("多物体首帧掩码缺失，请先点击 Segment。")
            self._push_telemetry(force=True)
            return

        self._push_telemetry(force=True)
        self._emit_status(f"正在注册 {len(cap_masks)}/{len(active_objects)} 个物体的首帧 6-DoF 位姿...")
        try:
            t0 = time.perf_counter()
            H_f, W_f = frame.color_rgb.shape[:2]
            merged_lbl = np.zeros((H_f, W_f), dtype=np.uint8)
            poses_map: Dict[str, Optional[np.ndarray]] = {n: None for n in active_objects}
            bboxes_map: Dict[str, List[int]] = {n: list(LOST_BBOX) for n in active_objects}
            fails_map: Dict[str, int] = {n: 0 for n in active_objects}
            reg_ok_names: List[str] = []

            for name in active_objects:
                tr = tracks_map.get(name)
                m_u8 = cap_masks.get(name)
                if tr is None or m_u8 is None or not np.any(m_u8 > 0):
                    fails_map[name] = 3
                    if tr is not None:
                        tr.fail_count = max(int(getattr(tr, "fail_count", 0)), 3)
                    continue
                if hasattr(tr, "kf"):
                    tr.kf.measurement_noise_scale = float(cfg.kf_scale)
                try:
                    pose_i = tr.register(
                        color=frame.color_rgb,
                        depth=frame.depth_m,
                        K=frame.K,
                        mask=(m_u8 > 0).astype(np.uint8),
                        iteration=int(cfg.est_refine_iter),
                    )
                    poses_map[name] = np.asarray(pose_i, dtype=np.float64).reshape(4, 4)
                    bboxes_map[name] = mask_to_bbox(m_u8)
                    oid = int(obj_ids_map.get(name, 1))
                    merged_lbl[m_u8 > 0] = oid
                    reg_ok_names.append(name)
                except Exception as exc_obj:
                    logging.warning(f"多物体注册 {name} 失败，将交由 Tier-3 自动重检：{exc_obj}")
                    fails_map[name] = 3
                    tr.fail_count = max(int(getattr(tr, "fail_count", 0)), 3)

            if not reg_ok_names:
                raise RuntimeError("所有目标首帧位姿注册均失败，请调整目标位置与深度后重试。")

            self._pool.tracker_2d.initialize(frame.color_rgb, init_info={"mask": merged_lbl})
            cutie_vis = _render_multi_cutie_overlay(
                frame.color_rgb, merged_lbl, active_objects, obj_ids_map, bboxes_map
            )
            reg_ms = (time.perf_counter() - t0) * 1000.0

            vis_rgb = frame.color_rgb.copy()
            for i_o, name in enumerate(active_objects):
                p_i = poses_map.get(name)
                tr = tracks_map.get(name)
                if p_i is not None and tr is not None:
                    vis_rgb = tr.draw(
                        frame.K, vis_rgb, p_i,
                        color=_MULTI_PALETTE[i_o % len(_MULTI_PALETTE)],
                        label=name,
                    )

            primary_name = active_objects[0]
            with self._lock:
                if (
                    (gen is not None and gen != self._session_gen)
                    or self._stop_evt.is_set()
                    or self._state == OnlineState.STOPPED
                ):
                    return
                if pose_gen_at_start != self._pose_gen:
                    self._post_register_cancel_state_locked()
                    cancelled_multi = True
                else:
                    cancelled_multi = False
                    self._last_poses = poses_map
                    self._last_bboxes = bboxes_map
                    self._last_fail_counts = fails_map
                    self._last_pose = poses_map.get(primary_name)
                    self._last_bbox = list(bboxes_map.get(primary_name, LOST_BBOX))
                    self._last_fail_count = int(fails_map.get(primary_name, 0))
                    self._last_latency_ms = reg_ms
                    self._tracking_fps = 0.0
                    self._last_track_frame_ts = float(getattr(frame, "timestamp", 0.0) or 0.0) or None
                    self._last_tracked_seq = self._latest_frame_seq
                    self._last_cutie_overlay = cutie_vis
                    self._last_cutie_overlay_seq = self._latest_frame_seq
                    self._live_cutie_frame_seq = self._latest_frame_seq
                    self._state = OnlineState.TRACKING
                    cam_fps = self._camera_fps
                    aux_mode = self._aux_mode
                    aux_gen = self._aux_mode_gen
                    live_gen_commit = self._live_cutie_gen
                    tel_snap = self._get_telemetry_locked()
            if cancelled_multi:
                self._push_telemetry(force=True)
                return

            self._publish_poses_nonblocking(
                frame,
                poses_map,
                active_objects=active_objects,
                bboxes_map=bboxes_map,
                fails_map=fails_map,
                fps=0.0,
            )
            if (
                cfg.auto_resume_replay_on_track
                and isinstance(self.source, OfflineReplaySource)
                and self.source.is_paused
            ):
                self.source.set_paused(False)
            self._push_telemetry(force=True, telemetry=tel_snap)
            vis_hud = draw_hud(
                vis_rgb,
                state=OnlineState.TRACKING,
                object_name=f"{len(reg_ok_names)}/{len(active_objects)} objs",
                camera_fps=cam_fps,
                tracking_fps=0.0,
                latency_ms=reg_ms,
                pose=poses_map.get(primary_name),
                frame_label=self._format_frame_label(frame),
                in_place=True,
            )
            self._emit_main_rgb(vis_hud)
            if aux_mode == self.AUX_MODE_CUTIE:
                self._emit_aux_rgb_checked(
                    cutie_vis,
                    expected_mode=self.AUX_MODE_CUTIE,
                    expected_cutie_gen=live_gen_commit,
                    expected_aux_gen=aux_gen,
                    require_states=(OnlineState.TRACKING,),
                )
            self._emit_status(
                f"多物体首帧注册成功（{len(reg_ok_names)}/{len(active_objects)}，耗时 {reg_ms:.0f} ms），实时批量追踪已启动。"
            )
        except Exception as e:
            if not self._is_cmd_stale(gen, None):
                self._set_state(OnlineState.SEGMENTED)
                self._emit_error(f"多物体首帧注册失败：{e}\n{traceback.format_exc()}")

    def _do_track_step_multi(
        self,
        frame: RGBDFrame,
        seq: int,
        active_objects: List[str],
        tracks_map: Dict[str, Any],
        obj_ids_map: Dict[str, int],
        pose_gen_at_start: int,
        session_gen_at_start: int,
        cfg: OnlineConfig,
        aux_mode: str,
        cam_fps: float,
    ) -> None:
        """Phase 2 在线多物体单帧批量追踪：单次多 ID Cutie + 单次批量 RefineNet + 独立 Tier-3 互斥重检。"""
        from multi_tracker import track_objects_batch

        t0 = time.perf_counter()
        try:
            H_f, W_f = frame.color_rgb.shape[:2]
            lbl_mask = self._pool.tracker_2d.track_mask(frame.color_rgb)

            prev_ts = getattr(self, "_last_track_frame_ts", None)
            cur_ts = float(getattr(frame, "timestamp", 0.0) or 0.0)
            dt_s = (cur_ts - prev_ts) if (prev_ts is not None and cur_ts > prev_ts) else None
            self._last_track_frame_ts = cur_ts if cur_ts > 0.0 else None

            # 整帧深度预处理共享一次
            first_tr = next(iter(tracks_map.values()))
            precomp_depth_xyz = None
            est_obj = getattr(first_tr, "est", None)
            prep_fn = getattr(est_obj, "preprocess_depth_for_tracking", None)
            if callable(prep_fn):
                try:
                    precomp_depth_xyz = prep_fn(frame.depth_m, frame.K, device=getattr(est_obj, "device", "cuda"))
                except Exception:
                    precomp_depth_xyz = None

            reg_names: List[str] = []
            reg_tracks: List[Any] = []
            reg_bboxes: List[List[int]] = []
            reg_masks: List[np.ndarray] = []
            poses_map: Dict[str, Optional[np.ndarray]] = {n: None for n in active_objects}
            bboxes_map: Dict[str, List[int]] = {n: list(LOST_BBOX) for n in active_objects}
            fails_map: Dict[str, int] = {}

            for name in active_objects:
                tr = tracks_map[name]
                if hasattr(tr, "kf"):
                    tr.kf.measurement_noise_scale = float(cfg.kf_scale)
                oid = int(obj_ids_map.get(name, 1))
                m_i = (lbl_mask == oid).astype(np.uint8)
                bb_i = self._pool.tracker_2d._parse_output(m_i)
                bboxes_map[name] = bb_i
                if getattr(tr, "kf_state", None) is not None:
                    reg_names.append(name)
                    reg_tracks.append(tr)
                    reg_bboxes.append(bb_i)
                    reg_masks.append(m_i)
                else:
                    prev_fc = max(
                        int(getattr(tr, "fail_count", 0)),
                        int(self._last_fail_counts.get(name, 0)),
                    )
                    new_fc = prev_fc + 1
                    tr.fail_count = new_fc
                    fails_map[name] = new_fc

            if reg_tracks:
                batch_poses = track_objects_batch(
                    reg_tracks,
                    frame.color_rgb,
                    frame.depth_m,
                    frame.K,
                    reg_bboxes,
                    reg_masks,
                    int(cfg.track_refine_iter),
                    frame.frame_id,
                    est_refine_iter=int(cfg.est_refine_iter),
                    precomputed_depth_xyz=precomp_depth_xyz,
                    dt_s=dt_s,
                )
                corr_reinit: Dict[int, np.ndarray] = {}
                for name_r, tr_r, p_r, m_r in zip(reg_names, reg_tracks, batch_poses, reg_masks):
                    pose_r = (
                        np.asarray(p_r, dtype=np.float64).reshape(4, 4) if p_r is not None else None
                    )
                    poses_map[name_r] = pose_r
                    fails_map[name_r] = int(getattr(tr_r, "fail_count", 0))
                    # Phase 3 3D→2D Cutie 抗漂移反馈：仅当 3D 位姿可信且 Cutie 严重溢出背景/邻居时纠偏
                    if pose_r is not None:
                        corr_fn = getattr(tr_r, "build_3d_corrected_mask", None)
                        if callable(corr_fn):
                            try:
                                corr_m = corr_fn(pose_r, frame.K, frame.depth_m, m_r)
                                if corr_m is not None:
                                    oid_c = int(obj_ids_map.get(name_r, 1))
                                    corr_reinit[oid_c] = corr_m
                                    lbl_mask[lbl_mask == oid_c] = 0
                                    lbl_mask[corr_m > 0] = oid_c
                            except Exception:
                                pass
                if corr_reinit and hasattr(self._pool.tracker_2d, "reinitialize_objects"):
                    try:
                        self._pool.tracker_2d.reinitialize_objects(frame.color_rgb, corr_reinit)
                    except Exception:
                        pass

            # 独立 Tier-3 在线多物体自动重检（带 3D 投影框裁切的活跃物体排斥掩码，防止丢目标抢兄弟物体）
            now_mono = time.monotonic()
            lost_names = [
                n for n in active_objects
                if poses_map.get(n) is None
                and fails_map.get(n, 0) >= 3
                and n in getattr(self._cnos, "_ref_feats_cache", {})
                and (now_mono - float(self._last_redetect_ts_by_obj.get(n, 0.0))) >= 2.0
            ]
            if lost_names and bool(cfg.enable_auto_redetect) and hasattr(self._cnos, "segment_multi"):
                for ln in lost_names:
                    self._last_redetect_ts_by_obj[ln] = now_mono
                exclude_mask = np.zeros((H_f, W_f), dtype=bool)
                for an in active_objects:
                    p_act = poses_map.get(an)
                    if p_act is None:
                        continue
                    tr_act = tracks_map[an]
                    oid_act = int(obj_ids_map.get(an, 1))
                    m_act = (lbl_mask == oid_act)
                    proj_fn = getattr(tr_act, "_project_points_bbox", None)
                    pb = proj_fn(p_act, frame.K, H_f, W_f) if callable(proj_fn) else None
                    if pb is not None:
                        x1 = max(0, int(np.floor(pb[0])) - 2)
                        y1 = max(0, int(np.floor(pb[1])) - 2)
                        x2 = min(W_f, int(np.ceil(pb[0] + pb[2])) + 2)
                        y2 = min(H_f, int(np.ceil(pb[1] + pb[3])) + 2)
                        clipped = np.zeros((H_f, W_f), dtype=bool)
                        clipped[y1:y2, x1:x2] = m_act[y1:y2, x1:x2]
                        exclude_mask |= clipped
                    else:
                        exclude_mask |= m_act
                try:
                    rec_sm_kwargs: Dict[str, Any] = {
                        "color_rgb": frame.color_rgb,
                        "obj_names": lost_names,
                        "conf_threshold": float(cfg.conf_threshold),
                        "stability_score_thresh": float(cfg.stability_score_thresh),
                        "exclude_mask": exclude_mask if np.any(exclude_mask) else None,
                        "catalog_obj_names": active_objects,
                    }
                    has_vk_rsm, rsm_params = _get_callable_params(self._cnos.segment_multi)
                    if has_vk_rsm or "depth_m" in rsm_params:
                        rec_sm_kwargs["depth_m"] = frame.depth_m
                    rec_map, _, _ = self._cnos.segment_multi(**rec_sm_kwargs)
                    reinit_dict: Dict[int, np.ndarray] = {}
                    for ln, seg_r in rec_map.items():
                        rec_m = (np.asarray(seg_r.mask) > 0).astype(np.uint8)
                        if not np.any(rec_m):
                            continue
                        tr_l = tracks_map[ln]
                        rereg_fn = getattr(tr_l, "reregister", None)
                        p_rec = (
                            rereg_fn(frame.color_rgb, frame.depth_m, frame.K, rec_m, est_refine_iter=int(cfg.est_refine_iter))
                            if callable(rereg_fn) and getattr(tr_l, "kf_state", None) is not None
                            else tr_l.register(frame.color_rgb, frame.depth_m, frame.K, rec_m, int(cfg.est_refine_iter))
                        )
                        if p_rec is not None:
                            poses_map[ln] = np.asarray(p_rec, dtype=np.float64).reshape(4, 4)
                            bboxes_map[ln] = list(seg_r.bbox_xywh)
                            fails_map[ln] = 0
                            oid_l = int(obj_ids_map.get(ln, 1))
                            reinit_dict[oid_l] = rec_m
                            lbl_mask[rec_m > 0] = oid_l
                    if reinit_dict and hasattr(self._pool.tracker_2d, "reinitialize_objects"):
                        self._pool.tracker_2d.reinitialize_objects(frame.color_rgb, reinit_dict)
                except Exception as exc_rec:
                    logging.debug(f"在线多物体 Tier-3 重检跳过：{exc_rec}")

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            inst_fps = 1000.0 / max(elapsed_ms, 1e-3)
            primary_name = active_objects[0]
            n_ok = sum(1 for n in active_objects if poses_map.get(n) is not None)

            # ZeroMQ 实时位姿广播在渲染前立即发出，确保下游机器人控制零可视化延迟
            self._publish_poses_nonblocking(
                frame,
                poses_map,
                active_objects=active_objects,
                bboxes_map=bboxes_map,
                fails_map=fails_map,
                fps=inst_fps,
            )

            with self._lock:
                if (
                    self._stop_evt.is_set()
                    or self._state != OnlineState.TRACKING
                    or self._pose_gen != pose_gen_at_start
                    or self._session_gen != session_gen_at_start
                ):
                    return
                self._compile_warmup_state = "ready"
                self._last_poses = poses_map
                self._last_bboxes = bboxes_map
                self._last_fail_counts = fails_map
                self._last_pose = poses_map.get(primary_name)
                self._last_bbox = list(bboxes_map.get(primary_name, LOST_BBOX))
                self._last_fail_count = int(fails_map.get(primary_name, 0))
                self._last_latency_ms = elapsed_ms
                self._tracking_fps = (
                    inst_fps if self._tracking_fps <= 0.0 else 0.80 * self._tracking_fps + 0.20 * inst_fps
                )
                track_fps = self._tracking_fps
                aux_mode_now = self._aux_mode
                aux_gen_commit = self._aux_mode_gen
                live_gen_commit = self._live_cutie_gen
                tel_snap = self._get_telemetry_locked()

            self._push_telemetry(force=True, telemetry=tel_snap)
            self._submit_vis_job({
                "kind": "multi",
                "frame": frame,
                "seq": int(seq),
                "active_objects": list(active_objects),
                "tracks_map": dict(tracks_map),
                "obj_ids_map": dict(obj_ids_map),
                "poses_map": {k: (None if v is None else v.copy()) for k, v in poses_map.items()},
                "bboxes_map": {k: list(v) for k, v in bboxes_map.items()},
                "fails_map": dict(fails_map),
                "lbl_mask": lbl_mask if aux_mode_now == self.AUX_MODE_CUTIE else None,
                "primary_name": primary_name,
                "n_ok": n_ok,
                "cam_fps": cam_fps,
                "track_fps": track_fps,
                "elapsed_ms": elapsed_ms,
                "aux_mode": aux_mode_now,
                "aux_gen": aux_gen_commit,
                "live_gen": live_gen_commit,
                "pose_gen": pose_gen_at_start,
                "session_gen": session_gen_at_start,
            })
        except Exception as e:
            if not self._stop_evt.is_set():
                with self._lock:
                    stale_m = (
                        self._stop_evt.is_set()
                        or self._state != OnlineState.TRACKING
                        or self._pose_gen != pose_gen_at_start
                        or self._session_gen != session_gen_at_start
                    )
                if not stale_m:
                    self._set_state(OnlineState.SEGMENTED)
                    self._emit_error(f"多物体追踪步骤异常：{e}\n{traceback.format_exc()}")

    def _do_track_step(self) -> None:
        # 仅在新帧到达时执行追踪，避免暂停回放或低帧率相机时对同一帧重复推演 KF
        with self._frame_cond:
            if self._state != OnlineState.TRACKING or self._stop_evt.is_set():
                return
            if self._latest_frame is None or self._latest_frame_seq == self._last_tracked_seq:
                self._frame_cond.wait(timeout=0.02)
            if (
                self._state != OnlineState.TRACKING
                or self._stop_evt.is_set()
                or self._latest_frame is None
                or self._latest_frame_seq == self._last_tracked_seq
            ):
                return
            frame = self._latest_frame
            seq = self._latest_frame_seq
            track = self._track
            active_objects = list(self._active_objects) if len(self._active_objects) > 1 else []
            tracks_map = dict(self._tracks) if active_objects else {}
            obj_ids_map = dict(self._object_ids) if active_objects else {}
            pose_gen_at_start = self._pose_gen
            session_gen_at_start = self._session_gen
            obj_name = self._object_name
            cfg = replace(self.config)
            aux_mode = self._aux_mode
            cam_fps = self._camera_fps

        self._last_tracked_seq = seq
        if len(active_objects) > 1 and len(tracks_map) > 1:
            self._do_track_step_multi(
                frame=frame,
                seq=seq,
                active_objects=active_objects,
                tracks_map=tracks_map,
                obj_ids_map=obj_ids_map,
                pose_gen_at_start=pose_gen_at_start,
                session_gen_at_start=session_gen_at_start,
                cfg=cfg,
                aux_mode=aux_mode,
                cam_fps=cam_fps,
            )
            return
        t0 = time.perf_counter()
        try:
            if hasattr(track, "kf"):
                track.kf.measurement_noise_scale = float(cfg.kf_scale)

            # 一次 Cutie 推理同时产出实时 2D mask 与带腐蚀保护的 bbox_2d（与 run_offline.py 同口径）
            mask_np = self._pool.tracker_2d.track_mask(frame.color_rgb)
            bbox_2d = self._pool.tracker_2d._parse_output(mask_np)
            mask_01 = (np.asarray(mask_np) > 0).astype(np.uint8)
            track_kwargs: Dict[str, Any] = {
                "color": frame.color_rgb,
                "depth": frame.depth_m,
                "K": frame.K,
                "bbox_2d": bbox_2d,
                "iteration": int(cfg.track_refine_iter),
                "frame_id": frame.frame_id,
            }
            has_varkw, track_params = _get_callable_params(track.track)
            if has_varkw or "obj_mask" in track_params:
                track_kwargs["obj_mask"] = mask_01
            if has_varkw or "est_refine_iter" in track_params:
                track_kwargs["est_refine_iter"] = int(cfg.est_refine_iter)
            if has_varkw or "dt_s" in track_params:
                prev_ts = getattr(self, "_last_track_frame_ts", None)
                cur_ts = float(getattr(frame, "timestamp", 0.0) or 0.0)
                if prev_ts is not None and cur_ts > prev_ts:
                    track_kwargs["dt_s"] = cur_ts - prev_ts
                self._last_track_frame_ts = cur_ts if cur_ts > 0.0 else None
            if (has_varkw or "precomputed_depth_xyz" in track_params) and getattr(
                track, "_est_track_accepts_precomputed", False
            ):
                est_obj = getattr(track, "est", None)
                prep_fn = getattr(est_obj, "preprocess_depth_for_tracking", None)
                if callable(prep_fn):
                    try:
                        est_dev = getattr(est_obj, "device", "cuda")
                        track_kwargs["precomputed_depth_xyz"] = prep_fn(
                            frame.depth_m, frame.K, device=est_dev
                        )
                    except Exception:
                        pass
            pose = track.track(**track_kwargs)
            pose_mat: Optional[np.ndarray] = None
            if pose is not None:
                pose_mat = np.asarray(pose, dtype=np.float64).reshape(4, 4)
                # Phase 3 3D→2D Cutie 抗漂移反馈
                corr_fn = getattr(track, "build_3d_corrected_mask", None)
                if callable(corr_fn):
                    try:
                        corr_m = corr_fn(pose_mat, frame.K, frame.depth_m, mask_01)
                        if corr_m is not None:
                            reinit_fn = getattr(self._pool.tracker_2d, "reinitialize_object", None)
                            if callable(reinit_fn):
                                reinit_fn(frame.color_rgb, obj_id=1, mask=corr_m)
                            mask_01 = corr_m
                            bbox_2d = self._pool.tracker_2d._parse_output(corr_m)
                    except Exception:
                        pass

            fail_count = int(getattr(track, "fail_count", 0))

            # Tier-3 在线自动重检测：持续丢失（fail_count >= 3）且 CNOS 已具备该物体参考特征时，
            # 带 >=2.0s 冷却自动调用 CNOS 找回物体并重锚 Cutie 与 FoundationPose
            if (
                pose_mat is None
                and bool(cfg.enable_auto_redetect)
                and fail_count >= 3
                and obj_name
                and hasattr(self._cnos, "_ref_feats_cache")
                and obj_name in getattr(self._cnos, "_ref_feats_cache", {})
                and (time.monotonic() - float(getattr(self, "_last_online_redetect_ts", 0.0))) >= 2.0
            ):
                self._last_online_redetect_ts = time.monotonic()
                try:
                    rec_seg_kwargs: Dict[str, Any] = {
                        "conf_threshold": float(cfg.conf_threshold),
                        "stability_score_thresh": float(cfg.stability_score_thresh),
                        "num_max_dets": 1,
                    }
                    has_vk_rs, rs_params = _get_callable_params(self._cnos.segment)
                    if has_vk_rs or "depth_m" in rs_params:
                        rec_seg_kwargs["depth_m"] = frame.depth_m
                    seg_rec = self._cnos.segment(frame.color_rgb, obj_name, **rec_seg_kwargs)
                    rec_mask_01 = (np.asarray(seg_rec.mask) > 0).astype(np.uint8)
                    if np.any(rec_mask_01):
                        rereg_fn = getattr(track, "reregister", None)
                        if callable(rereg_fn):
                            pose_rec = rereg_fn(
                                frame.color_rgb, frame.depth_m, frame.K, rec_mask_01,
                                est_refine_iter=int(cfg.est_refine_iter),
                            )
                        else:
                            pose_rec = track.register(
                                frame.color_rgb, frame.depth_m, frame.K, rec_mask_01,
                                int(cfg.est_refine_iter),
                            )
                        if pose_rec is not None:
                            pose_mat = np.asarray(pose_rec, dtype=np.float64).reshape(4, 4)
                            reinit_fn = getattr(self._pool.tracker_2d, "reinitialize_object", None)
                            if callable(reinit_fn):
                                reinit_fn(frame.color_rgb, obj_id=1, mask=rec_mask_01)
                            else:
                                self._pool.tracker_2d.initialize(
                                    frame.color_rgb, init_info={"mask": rec_mask_01}
                                )
                            mask_01 = rec_mask_01
                            bbox_2d = list(seg_rec.bbox_xywh)
                            fail_count = 0
                            self._last_track_frame_ts = float(getattr(frame, "timestamp", 0.0) or 0.0) or None
                            self._emit_status(
                                f"Tier-3 CNOS 自动重检测恢复成功（score={seg_rec.best_score:.3f}），已重锚 Cutie 与位姿。"
                            )
                except Exception as exc:
                    logging.debug(f"在线 Tier-3 CNOS 自动重检测未命中：{exc}")

            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            inst_fps = 1000.0 / max(elapsed_ms, 1e-3)
            valid_mask_flag = int(np.count_nonzero(mask_01)) >= 20

            # ZeroMQ 实时位姿广播在渲染前立即发出，确保下游机器人控制零可视化延迟
            pub_obj_key = obj_name or "model_free_obj"
            self._publish_poses_nonblocking(
                frame,
                {pub_obj_key: pose_mat},
                active_objects=[pub_obj_key],
                bboxes_map={pub_obj_key: [int(v) for v in bbox_2d]},
                fails_map={pub_obj_key: int(fail_count)},
                fps=inst_fps,
            )

            with self._lock:
                if (
                    self._stop_evt.is_set()
                    or self._state != OnlineState.TRACKING
                    or self._pose_gen != pose_gen_at_start
                    or self._session_gen != session_gen_at_start
                ):
                    return
                self._compile_warmup_state = "ready"
                self._last_pose = pose_mat
                self._last_bbox = [int(v) for v in bbox_2d]
                self._last_latency_ms = elapsed_ms
                self._last_fail_count = fail_count
                self._live_cutie_active = True
                self._live_cutie_frame = frame
                self._live_cutie_frame_seq = int(seq)
                self._live_cutie_mask = mask_01
                self._live_cutie_has_valid_mask = valid_mask_flag
                self._live_cutie_bbox = [int(v) for v in bbox_2d]
                live_gen_commit = self._live_cutie_gen
                self._worker_cutie_gen = live_gen_commit
                self._worker_cutie_initialized = True
                self._worker_cutie_last_seq = int(seq)
                self._tracking_fps = (
                    inst_fps
                    if self._tracking_fps <= 0.0
                    else 0.80 * self._tracking_fps + 0.20 * inst_fps
                )
                track_fps = self._tracking_fps
                aux_mode = self._aux_mode
                aux_gen_commit = self._aux_mode_gen
                tel_snap = self._get_telemetry_locked()

            self._push_telemetry(force=True, telemetry=tel_snap)
            self._submit_vis_job({
                "kind": "single",
                "frame": frame,
                "seq": int(seq),
                "track": track,
                "obj_name": obj_name,
                "pose_mat": None if pose_mat is None else pose_mat.copy(),
                "mask_01": mask_01 if aux_mode == self.AUX_MODE_CUTIE else None,
                "bbox_2d": [int(v) for v in bbox_2d],
                "fail_count": fail_count,
                "cam_fps": cam_fps,
                "track_fps": track_fps,
                "elapsed_ms": elapsed_ms,
                "aux_mode": aux_mode,
                "aux_gen": aux_gen_commit,
                "live_gen": live_gen_commit,
                "pose_gen": pose_gen_at_start,
                "session_gen": session_gen_at_start,
            })
        except Exception as e:
            if not self._stop_evt.is_set():
                with self._lock:
                    stale = (
                        self._stop_evt.is_set()
                        or self._state != OnlineState.TRACKING
                        or self._pose_gen != pose_gen_at_start
                        or self._session_gen != session_gen_at_start
                    )
                    fallback_err = (
                        OnlineState.RECONSTRUCTED
                        if (self._mode == "model-free" and self._reconstructed_mesh is not None)
                        else OnlineState.SEGMENTED
                    )
                if not stale:
                    self._set_state(fallback_err)
                    self._emit_error(f"追踪步骤发生未预期异常，已安全停止：{e}\n{traceback.format_exc()}")

    # =========================
    # 辅助方法（异步渲染与 ZeroMQ 发布）
    # =========================
    def _publish_poses_nonblocking(
        self,
        frame: RGBDFrame,
        poses_map: Dict[str, Optional[np.ndarray]],
        *,
        active_objects: Optional[List[str]] = None,
        bboxes_map: Optional[Dict[str, Optional[List[int]]]] = None,
        fails_map: Optional[Dict[str, int]] = None,
        fps: float = 0.0,
    ) -> None:
        pub = self._pose_publisher
        if pub is None:
            return
        try:
            pub.publish(
                frame_id=str(getattr(frame, "frame_id", "")),
                timestamp=float(getattr(frame, "timestamp", 0.0) or time.time()),
                mode=str(self._mode),
                fps=float(fps),
                active_objects=list(active_objects) if active_objects is not None else list(poses_map.keys()),
                per_object_poses=poses_map,
                per_object_bboxes=bboxes_map,
                per_object_fail_counts=fails_map,
            )
        except Exception as exc_pub:
            logging.debug(f"ZeroMQ 位姿发布跳过：{exc_pub}")

    def _submit_vis_job(self, job: Dict[str, Any]) -> None:
        """提交最新追踪可视化任务至独立渲染线程（单槽丢旧帧）；未启动渲染线程时同步回退。"""
        vis_th = self._vis_thread
        if vis_th is not None and vis_th.is_alive():
            with self._vis_cond:
                self._vis_pending = job
                self._vis_cond.notify()
            return
        self._render_and_emit_vis_job(job)

    def _vis_loop(self) -> None:
        while True:
            with self._vis_cond:
                while self._vis_pending is None and not self._vis_stop:
                    self._vis_cond.wait(timeout=0.05)
                if self._vis_stop:
                    return
                job = self._vis_pending
                self._vis_pending = None
            if job is not None:
                try:
                    self._render_and_emit_vis_job(job)
                except Exception as exc_vis:
                    logging.debug(f"异步追踪可视化渲染跳过：{exc_vis}")

    def _render_and_emit_vis_job(self, job: Dict[str, Any]) -> None:
        if self._stop_evt.is_set():
            return
        with self._lock:
            if (
                self._stop_evt.is_set()
                or self._state != OnlineState.TRACKING
                or self._pose_gen != job["pose_gen"]
                or self._session_gen != job["session_gen"]
            ):
                return
        frame: RGBDFrame = job["frame"]
        kind = job["kind"]
        if kind == "multi":
            active_objects = job["active_objects"]
            tracks_map = job["tracks_map"]
            poses_map = job["poses_map"]
            bboxes_map = job["bboxes_map"]
            fails_map = job["fails_map"]
            primary_name = job["primary_name"]
            n_ok = job["n_ok"]
            vis_rgb = frame.color_rgb.copy()
            for i_o, name in enumerate(active_objects):
                p_i = poses_map.get(name)
                if p_i is not None and name in tracks_map:
                    vis_rgb = tracks_map[name].draw(
                        frame.K, vis_rgb, p_i,
                        color=_MULTI_PALETTE[i_o % len(_MULTI_PALETTE)],
                        label=name,
                    )
            vis_hud = draw_hud(
                vis_rgb,
                state=OnlineState.TRACKING,
                object_name=f"{n_ok}/{len(active_objects)} objs",
                camera_fps=job["cam_fps"],
                tracking_fps=job["track_fps"],
                latency_ms=job["elapsed_ms"],
                pose=poses_map.get(primary_name),
                pose_lost=(n_ok == 0),
                fail_count=int(fails_map.get(primary_name, 0)),
                frame_label=self._format_frame_label(frame),
                in_place=True,
            )
            with self._lock:
                if (
                    self._stop_evt.is_set()
                    or self._state != OnlineState.TRACKING
                    or self._pose_gen != job["pose_gen"]
                    or self._session_gen != job["session_gen"]
                ):
                    return
            self._emit_main_rgb(vis_hud)
            if job["aux_mode"] == self.AUX_MODE_CUTIE and job["lbl_mask"] is not None:
                cutie_vis = _render_multi_cutie_overlay(
                    frame.color_rgb, job["lbl_mask"], active_objects, job["obj_ids_map"], bboxes_map
                )
                with self._lock:
                    if self._pose_gen == job["pose_gen"] and self._session_gen == job["session_gen"]:
                        self._last_cutie_overlay = cutie_vis
                        self._last_cutie_overlay_seq = int(job["seq"])
                self._emit_aux_rgb_checked(
                    cutie_vis,
                    expected_mode=self.AUX_MODE_CUTIE,
                    expected_cutie_gen=job["live_gen"],
                    expected_aux_gen=job["aux_gen"],
                    require_states=(OnlineState.TRACKING,),
                )
            return

        # Single-object visualization
        track = job["track"]
        pose_mat = job["pose_mat"]
        vis_rgb = frame.color_rgb.copy()
        if pose_mat is not None:
            vis_rgb = track.draw(frame.K, vis_rgb, pose_mat)
        vis_hud = draw_hud(
            vis_rgb,
            state=OnlineState.TRACKING,
            object_name=job["obj_name"],
            camera_fps=job["cam_fps"],
            tracking_fps=job["track_fps"],
            latency_ms=job["elapsed_ms"],
            pose=pose_mat,
            pose_lost=(pose_mat is None),
            fail_count=job["fail_count"],
            frame_label=self._format_frame_label(frame),
            in_place=True,
        )
        with self._lock:
            if (
                self._stop_evt.is_set()
                or self._state != OnlineState.TRACKING
                or self._pose_gen != job["pose_gen"]
                or self._session_gen != job["session_gen"]
            ):
                return
        self._emit_main_rgb(vis_hud)
        if job["aux_mode"] == self.AUX_MODE_CUTIE and job["mask_01"] is not None:
            cutie_vis = _render_cutie_overlay(frame.color_rgb, job["mask_01"], job["bbox_2d"])
            with self._lock:
                if (
                    self._live_cutie_gen == job["live_gen"]
                    and self._live_cutie_frame_seq == int(job["seq"])
                ):
                    self._last_cutie_overlay = cutie_vis
                    self._last_cutie_overlay_seq = int(job["seq"])
            self._emit_aux_rgb_checked(
                cutie_vis,
                expected_mode=self.AUX_MODE_CUTIE,
                expected_cutie_gen=job["live_gen"],
                expected_aux_gen=job["aux_gen"],
                require_states=(OnlineState.TRACKING,),
            )

    def _format_frame_label(self, frame: RGBDFrame) -> str:
        if isinstance(self.source, OfflineReplaySource):
            return f"f={frame.index}/{max(self.source.total_frames - 1, 0)}"
        return f"f={frame.frame_id}"

    def _set_state(self, state: OnlineState) -> None:
        with self._lock:
            if state != OnlineState.STOPPED and self._stop_evt.is_set():
                return
            self._state = state
        self._push_telemetry(force=True)

    def _push_telemetry(
        self,
        force: bool = False,
        telemetry: Optional[TrackingTelemetry] = None,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            cb = self._on_telemetry
            if cb is None:
                return
            if not force and telemetry is None and (now - self._last_telemetry_ts) < 0.05:
                return
            self._last_telemetry_ts = now
            if telemetry is None:
                telemetry = self._get_telemetry_locked(copy_preview=False)
        # 在锁外按需隔离预览快照副本，零锁竞争
        if telemetry.onboarding_preview is not None:
            telemetry.onboarding_preview = self._copy_preview_snapshot(telemetry.onboarding_preview)
        try:
            cb(telemetry)
        except Exception:
            pass

    def _emit_main_rgb(self, rgb: np.ndarray) -> None:
        with self._lock:
            cb = self._on_main_rgb
        if cb is not None:
            try:
                cb(rgb)
            except Exception:
                pass

    def _emit_aux_rgb(self, rgb: Optional[np.ndarray]) -> None:
        with self._lock:
            cb = self._on_aux_rgb
        if cb is not None:
            try:
                cb(rgb)
            except Exception:
                pass

    def _emit_status(self, msg: str) -> None:
        logging.info(msg)
        with self._lock:
            cb = self._on_status
        if cb is not None:
            try:
                cb(msg)
            except Exception:
                pass

    def _emit_error(self, msg: str) -> None:
        logging.error(msg)
        with self._lock:
            cb = self._on_error
        if cb is not None:
            try:
                cb(msg)
            except Exception:
                pass
