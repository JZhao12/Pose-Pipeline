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
import logging
import os
import queue
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .assets import (
    DEFAULT_CACHE_DIR,
    DEFAULT_OBJECTS_DIR,
    REPO_ROOT,
    ObjectAsset,
    discover_objects,
    load_mesh_as_trimesh,
)
from .camera import FrameSource, OfflineReplaySource, RGBDFrame, depth_to_colormap_rgb
from .cnos_service import CNOSService, SegmentResult, TemplateRenderConfig, render_mask_overlay
from utils.pose_utils import LOST_BBOX, is_valid_bbox, validate_tracking_params


def _seed_online_rng(seed: int) -> None:
    """设置在线模式 RNG 种子（不强制开启 warn_only=False 确定性算子，避免 SAM 2.1 / DINOv3 同进程报错）。"""
    import random

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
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
    REGISTERING = "registering"
    TRACKING = "tracking"
    ERROR = "error"


@dataclass
class OnlineConfig:
    """在线模式运行超参。"""
    objects_dir: str = DEFAULT_OBJECTS_DIR
    cache_dir: str = DEFAULT_CACHE_DIR
    est_refine_iter: int = 10
    track_refine_iter: int = 3
    kf_scale: float = 0.05
    conf_threshold: float = 0.50
    stability_score_thresh: float = 0.80
    template_radius: float = 0.40
    light_intensity: float = 1.0
    num_max_dets: int = 1
    cutie_seg_threshold: float = 0.10
    erosion_size: int = 5
    seed: int = 0
    auto_resume_replay_on_track: bool = True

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

    @property
    def is_loaded(self) -> bool:
        return self.scorer is not None and self.tracker_2d is not None

    def ensure_loaded(self, status_cb: Optional[Callable[[str], None]] = None) -> None:
        if self.is_loaded:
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
        self.tracker_2d = Cutie(
            cutie_seg_threshold=self.cutie_seg_threshold,
            erosion_size=self.erosion_size,
        )
        self._object_track_cls = ObjectTrack
        logging.info("TrackingModelPool 初始化完成（全局共享单例）")

    def create_track(self, name: str, mesh, kf_scale: float, debug_dir: str):
        self.ensure_loaded()
        os.makedirs(debug_dir, exist_ok=True)
        return self._object_track_cls(
            name=name,
            mesh=mesh,
            scorer=self.scorer,
            refiner=self.refiner,
            glctx=self.glctx,
            kf_scale=kf_scale,
            debug_dir=debug_dir,
        )


def pose_to_translation_and_euler_deg(
    pose: np.ndarray,
) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """将 4×4 位姿矩阵拆解为平移 (m) 与 XYZ 欧拉角 (deg)。"""
    mat = np.asarray(pose, dtype=np.float64).reshape(4, 4)
    t = mat[:3, 3]
    euler = Rotation.from_matrix(mat[:3, :3]).as_euler("xyz", degrees=True)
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
) -> np.ndarray:
    """在 RGB 图像左上角绘制轻量半透明 HUD 信息条。"""
    vis = np.ascontiguousarray(rgb.copy())
    h, w = vis.shape[:2]
    bar_h = min(56, max(40, h // 10))
    overlay = vis.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.58, vis, 0.42, 0.0, vis)

    if state == OnlineState.TRACKING and pose_lost:
        state_str = f"LOST ({fail_count})"
        state_color = (255, 80, 80)
    elif state == OnlineState.TRACKING:
        state_str = "TRACKING"
        state_color = (80, 255, 120)
    elif state in (OnlineState.LOADING_OBJECT, OnlineState.SEGMENTING, OnlineState.REGISTERING):
        state_str = state.value.upper()
        state_color = (255, 200, 60)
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
        on_aux_rgb: Optional[Callable[[np.ndarray], None]] = None,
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
        self._frame_cond = threading.Condition(self._lock)
        self._cmd_queue: "queue.Queue[Tuple[str, Dict[str, Any]]]" = queue.Queue()

        self._camera_thread: Optional[threading.Thread] = None
        self._worker_thread: Optional[threading.Thread] = None

        # 运行态字段（受 _lock 保护）
        self._state: OnlineState = OnlineState.STOPPED
        self._aux_mode: str = self.AUX_MODE_CNOS
        self._object_name: str = ""
        self._object_asset: Optional[ObjectAsset] = None
        self._track = None

        self._latest_frame: Optional[RGBDFrame] = None
        self._latest_frame_seq: int = 0
        self._last_tracked_seq: int = -1

        self._captured_frame: Optional[RGBDFrame] = None
        self._captured_mask: Optional[np.ndarray] = None
        self._last_cnos_overlay: Optional[np.ndarray] = None
        self._last_cnos_score: Optional[float] = None
        self._last_cnos_ms: Optional[float] = None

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
    def start(self) -> None:
        """打开帧源并启动相机采集与 GPU 工作线程。"""
        with self._lock:
            if self.is_running():
                return
            self._stop_evt.clear()

        try:
            self.source.start()
        except Exception as e:
            self._set_state(OnlineState.ERROR)
            self._emit_error(f"启动帧源失败：{e}")
            raise

        self._set_state(OnlineState.IDLE)
        self._emit_status(f"帧源已就绪：{self.source.source_info}")

        self._camera_thread = threading.Thread(
            target=self._camera_loop, name="OnlineCameraLoop", daemon=True
        )
        self._worker_thread = threading.Thread(
            target=self._worker_loop, name="OnlineGPUWorker", daemon=True
        )
        self._camera_thread.start()
        self._worker_thread.start()

    def stop(self, wait: bool = True, timeout: float = 5.0) -> None:
        """幂等停止所有线程并关闭帧源。"""
        self._stop_evt.set()
        with self._frame_cond:
            self._frame_cond.notify_all()
        self._cmd_queue.put(("__stop__", {}))

        if wait:
            for th in (self._worker_thread, self._camera_thread):
                if th is not None and th.is_alive() and th is not threading.current_thread():
                    th.join(timeout=timeout)

        self.source.close()
        with self._lock:
            self._camera_thread = None
            self._worker_thread = None
            self._state = OnlineState.STOPPED
        self._push_telemetry(force=True)

    def is_running(self) -> bool:
        return (
            not self._stop_evt.is_set()
            and self._camera_thread is not None
            and self._camera_thread.is_alive()
        )

    @property
    def state(self) -> OnlineState:
        with self._lock:
            return self._state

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
        with self._lock:
            if self._state in (
                OnlineState.LOADING_OBJECT,
                OnlineState.SEGMENTING,
                OnlineState.REGISTERING,
            ):
                self._emit_status(f"当前正在 {self._state.value}，请稍候再切换物体。")
                return
            if self._state == OnlineState.TRACKING:
                self._emit_status("追踪运行中，请先点击 Stop Pose 再切换物体。")
                return
        self._cmd_queue.put(("load_object", {"obj_name": obj_name, "force_rerender": force_rerender}))

    def request_segment(self, *, auto_track: bool = False) -> None:
        with self._lock:
            if self._state not in (OnlineState.READY, OnlineState.SEGMENTED):
                self._emit_status("请先选择物体并点击 Initialise。")
                return
        self._cmd_queue.put(("segment", {"auto_track": bool(auto_track)}))

    def use_offline_mask(self, *, auto_track: bool = False) -> None:
        """回放调试快捷方式：直接使用回放目录的 `masks/000000.png` 与第 0 帧跳过 CNOS。"""
        with self._lock:
            if self._state not in (OnlineState.READY, OnlineState.SEGMENTED):
                self._emit_status("请先选择物体并点击 Initialise。")
                return
        self._cmd_queue.put(("use_offline_mask", {"auto_track": bool(auto_track)}))

    def start_pose(self) -> None:
        with self._lock:
            if self._state == OnlineState.TRACKING:
                self._emit_status("位姿追踪已在运行中。")
                return
            if self._state != OnlineState.SEGMENTED or self._captured_mask is None:
                self._emit_status("尚无有效分割掩码，请先点击 Segment。")
                return
        self._cmd_queue.put(("start_pose", {}))

    def stop_pose(self) -> None:
        with self._frame_cond:
            if self._state not in (OnlineState.TRACKING, OnlineState.REGISTERING):
                return
            self._frame_cond.notify_all()
        self._cmd_queue.put(("stop_pose", {}))

    def update_config(self, **kwargs) -> OnlineConfig:
        """线程安全地动态更新运行参数，并立即校验合法性。"""
        with self._lock:
            candidate = replace(self.config, **kwargs)
            candidate.validate()
            self.config = candidate
            if self._track is not None and hasattr(self._track, "kf"):
                self._track.kf.measurement_noise_scale = float(candidate.kf_scale)
            return replace(self.config)

    def set_aux_mode(self, mode: str) -> None:
        if mode not in (self.AUX_MODE_CNOS, self.AUX_MODE_CUTIE, self.AUX_MODE_DEPTH):
            raise ValueError(f"不支持的辅视图模式：{mode}")
        with self._lock:
            self._aux_mode = mode
            cnos_overlay = None if self._last_cnos_overlay is None else self._last_cnos_overlay.copy()
            latest = self._latest_frame
        if mode == self.AUX_MODE_CNOS and cnos_overlay is not None:
            self._emit_aux_rgb(cnos_overlay)
        elif mode == self.AUX_MODE_DEPTH and latest is not None:
            self._emit_aux_rgb(depth_to_colormap_rgb(latest.depth_m))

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
                has_mask=self._captured_mask is not None,
                is_tracking_lost=(self._state == OnlineState.TRACKING and self._last_fail_count > 0),
                paused=paused,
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

            if frame is None:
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

            with self._frame_cond:
                is_first = self._latest_frame is None
                self._latest_frame = frame
                if is_first or (not frame.is_duplicate):
                    self._latest_frame_seq += 1
                state = self._state
                obj_name = self._object_name
                cam_fps = self._camera_fps
                aux_mode = self._aux_mode
                self._frame_cond.notify_all()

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
                self._push_telemetry(force=False)

            if aux_mode == self.AUX_MODE_DEPTH:
                self._emit_aux_rgb(depth_to_colormap_rgb(frame.depth_m))

    def _worker_loop(self) -> None:
        while not self._stop_evt.is_set():
            # 优先处理控制指令（保持对 Stop Pose 等指令的高响应度）
            in_tracking = self.state == OnlineState.TRACKING
            timeout = 0.002 if in_tracking else 0.05
            try:
                cmd, payload = self._cmd_queue.get(timeout=timeout)
            except queue.Empty:
                if in_tracking:
                    self._do_track_step()
                continue

            if cmd == "__stop__":
                break
            elif cmd == "load_object":
                self._do_load_object(
                    payload["obj_name"], force_rerender=bool(payload.get("force_rerender", False))
                )
            elif cmd == "segment":
                self._do_segment(auto_track=bool(payload.get("auto_track", False)))
            elif cmd == "use_offline_mask":
                self._do_use_offline_mask(auto_track=bool(payload.get("auto_track", False)))
            elif cmd == "start_pose":
                self._do_start_pose()
            elif cmd == "stop_pose":
                self._do_stop_pose()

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

    def _do_load_object(self, obj_name: str, force_rerender: bool = False) -> None:
        prev_state = self.state
        self._set_state(OnlineState.LOADING_OBJECT)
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
            K = frame.K if frame is not None else self.source.intrinsics
            img_size = (
                (int(frame.color_rgb.shape[0]), int(frame.color_rgb.shape[1]))
                if frame is not None
                else (self.source.image_size or (480, 640))
            )

            with self._lock:
                cfg = replace(self.config)

            _seed_online_rng(cfg.seed)
            self._pool.ensure_loaded(status_cb=self._emit_status)
            mesh = load_mesh_as_trimesh(asset.mesh_path)
            debug_dir = os.path.join(cfg.cache_dir, "_debug", obj_name)
            track = self._pool.create_track(
                name=obj_name,
                mesh=mesh,
                kf_scale=cfg.kf_scale,
                debug_dir=debug_dir,
            )

            render_cfg = TemplateRenderConfig(
                radius=cfg.template_radius,
                light_intensity=cfg.light_intensity,
                img_size=img_size,
            )
            self._cnos.prepare_object(
                obj_name=obj_name,
                mesh_path=asset.mesh_path,
                K=K,
                render_cfg=render_cfg,
                force_rerender=force_rerender,
                status_cb=self._emit_status,
            )

            with self._lock:
                self._object_name = obj_name
                self._object_asset = asset
                self._track = track
                self._captured_frame = None
                self._captured_mask = None
                self._last_cnos_overlay = None
                self._last_cnos_score = None
                self._last_cnos_ms = None
                self._last_pose = None
                self._last_bbox = list(LOST_BBOX)
                self._last_fail_count = 0
                self._tracking_fps = 0.0
                self._state = OnlineState.READY

            self._emit_status(f"物体就绪：{obj_name}（可点击 Segment 抓帧分割）")
            self._push_telemetry(force=True)
        except Exception as e:
            fallback = (
                prev_state
                if prev_state in (OnlineState.IDLE, OnlineState.READY, OnlineState.SEGMENTED)
                else OnlineState.IDLE
            )
            self._set_state(fallback)
            self._emit_error(f"初始化物体失败：{e}\n{traceback.format_exc()}")

    def _do_segment(self, auto_track: bool = False) -> None:
        prev_state = self.state
        frame = self._wait_for_frame(timeout_s=2.0)
        if frame is None:
            self._emit_error("未收到任何图像帧，无法执行分割。")
            return

        with self._lock:
            obj_name = self._object_name
            cfg = replace(self.config)

        self._set_state(OnlineState.SEGMENTING)
        self._emit_status(f"正在对当前帧执行 CNOS 分割 ({obj_name})...")

        try:
            result: SegmentResult = self._cnos.segment(
                color_rgb=frame.color_rgb,
                obj_name=obj_name,
                conf_threshold=cfg.conf_threshold,
                stability_score_thresh=cfg.stability_score_thresh,
                num_max_dets=cfg.num_max_dets,
            )
            with self._lock:
                self._captured_frame = frame
                self._captured_mask = result.mask
                self._last_cnos_overlay = result.overlay_rgb
                self._last_cnos_score = result.best_score
                self._last_cnos_ms = result.elapsed_ms
                self._last_bbox = list(result.bbox_xywh)
                self._state = OnlineState.SEGMENTED
                aux_mode = self._aux_mode

            if aux_mode in (self.AUX_MODE_CNOS, self.AUX_MODE_CUTIE):
                self._emit_aux_rgb(result.overlay_rgb)

            self._emit_status(
                f"分割完成：最高分 {result.best_score:.3f}，"
                f"提案 {result.num_proposals}，命中 {result.num_matched}，耗时 {result.elapsed_ms:.0f} ms"
            )
            self._push_telemetry(force=True)

            if auto_track and not self._stop_evt.is_set():
                self._do_start_pose()
        except Exception as e:
            self._set_state(prev_state)
            self._emit_error(f"CNOS 分割失败：{e}")

    def _do_use_offline_mask(self, auto_track: bool = False) -> None:
        prev_state = self.state
        mask = self.source.get_first_frame_mask()
        if mask is None:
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
        with self._lock:
            self._captured_frame = frame
            self._captured_mask = mask_u8
            self._last_cnos_overlay = overlay
            self._last_cnos_score = 1.0
            self._last_cnos_ms = 0.0
            self._state = OnlineState.SEGMENTED
            aux_mode = self._aux_mode

        if aux_mode in (self.AUX_MODE_CNOS, self.AUX_MODE_CUTIE):
            self._emit_aux_rgb(overlay)

        self._emit_status("已载入回放目录的首帧离线 mask（可直接点击 Start Pose）。")
        self._push_telemetry(force=True)

        if auto_track and not self._stop_evt.is_set():
            self._do_start_pose()
        elif prev_state == OnlineState.ERROR:
            self._set_state(OnlineState.SEGMENTED)

    def _do_start_pose(self) -> None:
        with self._lock:
            frame = self._captured_frame
            mask = self._captured_mask
            track = self._track
            obj_name = self._object_name
            cfg = replace(self.config)

        if frame is None or mask is None or track is None:
            self._emit_status("缺少物体或首帧分割掩码，无法启动追踪。")
            return

        self._set_state(OnlineState.REGISTERING)
        self._emit_status(f"正在注册首帧 6-DoF 位姿 ({obj_name}, iter={cfg.est_refine_iter})...")

        try:
            if hasattr(track, "kf"):
                track.kf.measurement_noise_scale = float(cfg.kf_scale)

            t0 = time.perf_counter()
            pose = track.register(
                color=frame.color_rgb,
                depth=frame.depth_m,
                K=frame.K,
                mask=mask,
                iteration=int(cfg.est_refine_iter),
            )
            bbox_2d = self._pool.tracker_2d.initialize(
                frame.color_rgb,
                init_info={"mask": mask},
            )
            reg_ms = (time.perf_counter() - t0) * 1000.0

            vis_rgb = track.draw(frame.K, frame.color_rgb.copy(), pose)
            with self._lock:
                self._last_pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
                self._last_bbox = [int(v) for v in bbox_2d]
                self._last_latency_ms = reg_ms
                self._last_fail_count = 0
                self._tracking_fps = 0.0
                self._last_tracked_seq = self._latest_frame_seq
                self._state = OnlineState.TRACKING
                cam_fps = self._camera_fps

            vis_hud = draw_hud(
                vis_rgb,
                state=OnlineState.TRACKING,
                object_name=obj_name,
                camera_fps=cam_fps,
                tracking_fps=0.0,
                latency_ms=reg_ms,
                pose=self._last_pose,
                frame_label=self._format_frame_label(frame),
            )
            self._emit_main_rgb(vis_hud)
            self._emit_status(f"首帧注册成功（耗时 {reg_ms:.0f} ms），实时追踪已启动。")
            self._push_telemetry(force=True)

            # 回放调试友好：如果当时停在第 0 帧，注册成功后自动恢复播放后续帧
            if (
                cfg.auto_resume_replay_on_track
                and isinstance(self.source, OfflineReplaySource)
                and self.source.is_paused
            ):
                self.source.set_paused(False)
        except Exception as e:
            self._set_state(OnlineState.SEGMENTED)
            self._emit_error(f"首帧注册失败：{e}\n{traceback.format_exc()}")

    def _do_stop_pose(self) -> None:
        with self._lock:
            has_mask = self._captured_mask is not None
            has_obj = self._track is not None
            next_state = (
                OnlineState.SEGMENTED
                if has_mask
                else (OnlineState.READY if has_obj else OnlineState.IDLE)
            )
            self._state = next_state
            self._tracking_fps = 0.0
        self._emit_status("已停止实时位姿追踪。")
        self._push_telemetry(force=True)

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
            obj_name = self._object_name
            cfg = replace(self.config)
            aux_mode = self._aux_mode
            cam_fps = self._camera_fps

        self._last_tracked_seq = seq
        t0 = time.perf_counter()
        try:
            if hasattr(track, "kf"):
                track.kf.measurement_noise_scale = float(cfg.kf_scale)

            # 一次 Cutie 推理同时产出实时 2D mask 与带腐蚀保护的 bbox_2d（与 run_offline.py 同口径）
            mask_np = self._pool.tracker_2d.track_mask(frame.color_rgb)
            bbox_2d = self._pool.tracker_2d._parse_output(mask_np)
            pose = track.track(
                color=frame.color_rgb,
                depth=frame.depth_m,
                K=frame.K,
                bbox_2d=bbox_2d,
                iteration=int(cfg.track_refine_iter),
                frame_id=frame.frame_id,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            inst_fps = 1000.0 / max(elapsed_ms, 1e-3)

            vis_rgb = frame.color_rgb.copy()
            pose_mat: Optional[np.ndarray] = None
            if pose is not None:
                pose_mat = np.asarray(pose, dtype=np.float64).reshape(4, 4)
                vis_rgb = track.draw(frame.K, vis_rgb, pose_mat)

            fail_count = int(getattr(track, "fail_count", 0))
            with self._lock:
                self._last_pose = pose_mat
                self._last_bbox = [int(v) for v in bbox_2d]
                self._last_latency_ms = elapsed_ms
                self._last_fail_count = fail_count
                self._tracking_fps = (
                    inst_fps
                    if self._tracking_fps <= 0.0
                    else 0.80 * self._tracking_fps + 0.20 * inst_fps
                )
                track_fps = self._tracking_fps

            vis_hud = draw_hud(
                vis_rgb,
                state=OnlineState.TRACKING,
                object_name=obj_name,
                camera_fps=cam_fps,
                tracking_fps=track_fps,
                latency_ms=elapsed_ms,
                pose=pose_mat,
                pose_lost=(pose_mat is None),
                fail_count=fail_count,
                frame_label=self._format_frame_label(frame),
            )
            self._emit_main_rgb(vis_hud)

            if aux_mode == self.AUX_MODE_CUTIE:
                cutie_vis = render_mask_overlay(
                    frame.color_rgb,
                    [(mask_np > 0).astype(np.uint8)],
                    scores=None,
                )
                if is_valid_bbox(bbox_2d):
                    x, y, w, h = bbox_2d
                    cv2.rectangle(cutie_vis, (x, y), (x + w, y + h), (80, 255, 120), 2)
                self._emit_aux_rgb(cutie_vis)

            self._push_telemetry(force=True)
        except Exception as e:
            self._set_state(OnlineState.SEGMENTED)
            self._emit_error(f"追踪步骤发生未预期异常，已安全停止：{e}\n{traceback.format_exc()}")

    # =========================
    # 辅助方法
    # =========================
    def _format_frame_label(self, frame: RGBDFrame) -> str:
        if isinstance(self.source, OfflineReplaySource):
            return f"f={frame.index}/{max(self.source.total_frames - 1, 0)}"
        return f"f={frame.frame_id}"

    def _set_state(self, state: OnlineState) -> None:
        with self._lock:
            self._state = state
        self._push_telemetry(force=True)

    def _push_telemetry(self, force: bool = False) -> None:
        if self._on_telemetry is None:
            return
        now = time.monotonic()
        with self._lock:
            if not force and (now - self._last_telemetry_ts) < 0.05:
                return
            self._last_telemetry_ts = now
        try:
            self._on_telemetry(self.get_telemetry())
        except Exception:
            pass

    def _emit_main_rgb(self, rgb: np.ndarray) -> None:
        if self._on_main_rgb is not None:
            try:
                self._on_main_rgb(rgb)
            except Exception:
                pass

    def _emit_aux_rgb(self, rgb: np.ndarray) -> None:
        if self._on_aux_rgb is not None:
            try:
                self._on_aux_rgb(rgb)
            except Exception:
                pass

    def _emit_status(self, msg: str) -> None:
        logging.info(msg)
        if self._on_status is not None:
            try:
                self._on_status(msg)
            except Exception:
                pass

    def _emit_error(self, msg: str) -> None:
        logging.error(msg)
        if self._on_error is not None:
            try:
                self._on_error(msg)
            except Exception:
                pass
