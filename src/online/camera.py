"""在线模式 RGB-D 帧源抽象：RealSense 实时相机流 + 离线录像回放源。

所有帧源统一输出：
  - color_rgb : H×W×3 uint8 (RGB)
  - depth_m   : H×W float32 (单位：米；无效像素为 0.0)
  - K         : 3×3 float64 彩色相机内参矩阵
"""
import abc
import glob
import logging
import os
import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from utils.pose_utils import read_depth_m, read_mask


@dataclass(frozen=True)
class RGBDFrame:
    """对齐后的单帧 RGB-D 数据包。"""
    color_rgb: np.ndarray              # H×W×3 uint8 RGB
    depth_m: np.ndarray                # H×W float32 米制深度（无效为 0.0）
    K: np.ndarray                      # 3×3 float64 相机内参
    frame_id: str                      # 帧标识（如 "000000"）
    timestamp: float                   # monotonic 秒级时间戳
    index: int = 0                     # 帧序号
    depth_raw: Optional[np.ndarray] = None  # 可选 16-bit 原始深度图
    depth_scale: float = 0.001         # 米/原始单位
    is_duplicate: bool = False         # 回放暂停态重复推送的同一帧标记


class FrameSource(abc.ABC):
    """RGB-D 帧源统一接口。"""

    @abc.abstractmethod
    def start(self) -> None:
        """打开数据源并完成预热/元数据读取。"""

    @abc.abstractmethod
    def read(self, timeout_s: float = 1.0) -> Optional[RGBDFrame]:
        """读取下一帧；超时或暂时无帧时返回 None。"""

    @abc.abstractmethod
    def close(self) -> None:
        """幂等释放底层资源。"""

    @property
    @abc.abstractmethod
    def is_open(self) -> bool:
        """数据源是否处于打开状态。"""

    @property
    @abc.abstractmethod
    def intrinsics(self) -> Optional[np.ndarray]:
        """3×3 float64 内参矩阵。"""

    @property
    @abc.abstractmethod
    def image_size(self) -> Optional[Tuple[int, int]]:
        """图像尺寸 (height, width)。"""

    @property
    @abc.abstractmethod
    def source_info(self) -> str:
        """用于 UI 显示的简短来源描述。"""

    @property
    def supports_playback_control(self) -> bool:
        return False

    def get_first_frame_mask(self) -> Optional[np.ndarray]:
        """若帧源自带首帧离线 mask（如回放调试目录），返回 H×W uint8 0/1，否则返回 None。"""
        return None


class RealSenseSource(FrameSource):
    """Intel RealSense 对齐 RGB-D 实时取流源（米制深度）。"""

    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        *,
        hardware_reset: bool = False,
        warmup_frames: int = 10,
        timeout_ms: int = 1000,
    ):
        if width <= 0 or height <= 0 or fps <= 0:
            raise ValueError(f"分辨率与帧率必须为正数，收到 {width}x{height}@{fps}")
        if warmup_frames < 0:
            raise ValueError(f"warmup_frames 不能为负，收到 {warmup_frames}")
        if timeout_ms <= 0:
            raise ValueError(f"timeout_ms 必须为正数，收到 {timeout_ms}")

        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.hardware_reset = bool(hardware_reset)
        self.warmup_frames = int(warmup_frames)
        self.timeout_ms = int(timeout_ms)

        self._lock = threading.Lock()
        self._pipeline = None
        self._align = None
        self._depth_scale: float = 0.001
        self._K: Optional[np.ndarray] = None
        self._img_size: Optional[Tuple[int, int]] = None
        self._device_name: str = "Intel RealSense"
        self._frame_idx: int = 0
        self._open: bool = False

    def start(self) -> None:
        with self._lock:
            if self._open:
                return

        try:
            import pyrealsense2 as rs
        except ImportError as e:
            raise RuntimeError("缺少 pyrealsense2：请先安装 pyrealsense2==2.53.1.4623") from e

        ctx = rs.context()
        devices = ctx.query_devices()
        if len(devices) == 0:
            raise RuntimeError("未检测到已连接的 Intel RealSense 设备")

        if self.hardware_reset:
            logging.info("执行 RealSense 硬件重置...")
            for dev in devices:
                dev.hardware_reset()
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                time.sleep(0.5)
                if len(rs.context().query_devices()) > 0:
                    break
            else:
                raise RuntimeError("RealSense 硬件重置后未能在 10 秒内重新枚举设备")

        pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)

        started = False
        try:
            profile = pipeline.start(config)
            started = True

            device = profile.get_device()
            try:
                dev_name = device.get_info(rs.camera_info.name)
            except Exception:
                dev_name = "Intel RealSense"

            # 正确读取深度比例（单位：米 / raw unit，例如 D435 为 0.001，L515 为 0.00025）
            depth_sensor = device.first_depth_sensor()
            depth_scale = float(depth_sensor.get_depth_scale())
            if not np.isfinite(depth_scale) or depth_scale <= 0.0:
                raise RuntimeError(f"RealSense depth_scale 非法：{depth_scale}")

            color_profile = rs.video_stream_profile(profile.get_stream(rs.stream.color))
            intr = color_profile.get_intrinsics()
            K = np.array(
                [
                    [intr.fx, 0.0, intr.ppx],
                    [0.0, intr.fy, intr.ppy],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            align = rs.align(rs.stream.color)

            # 预热若干帧以稳定自动曝光并确认数据流通畅
            valid_seen = 0
            target_warmup = max(1, self.warmup_frames)
            for _ in range(target_warmup + 20):
                try:
                    frames = pipeline.wait_for_frames(self.timeout_ms)
                except RuntimeError:
                    continue
                aligned = align.process(frames)
                if aligned.get_color_frame() and aligned.get_depth_frame():
                    valid_seen += 1
                    if valid_seen >= target_warmup:
                        break
            if valid_seen == 0:
                raise RuntimeError("RealSense 启动后未收到有效的 RGB-D 帧")

            with self._lock:
                self._pipeline = pipeline
                self._align = align
                self._depth_scale = depth_scale
                self._K = K
                self._img_size = (int(intr.height), int(intr.width))
                self._device_name = dev_name
                self._frame_idx = 0
                self._open = True

            logging.info(
                f"RealSense 已就绪: {dev_name} ({intr.width}x{intr.height}@{self.fps}fps, "
                f"depth_scale={depth_scale})"
            )
        except Exception:
            if started:
                try:
                    pipeline.stop()
                except Exception:
                    pass
            raise

    def read(self, timeout_s: float = 1.0) -> Optional[RGBDFrame]:
        with self._lock:
            if not self._open or self._pipeline is None or self._align is None:
                return None
            pipeline = self._pipeline
            align = self._align
            depth_scale = self._depth_scale
            K = self._K.copy()

        timeout_ms = max(50, int(timeout_s * 1000))
        try:
            frames = pipeline.wait_for_frames(timeout_ms)
        except RuntimeError:
            return None

        aligned = align.process(frames)
        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            return None

        color_bgr = np.asanyarray(color_frame.get_data())
        color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        depth_raw = np.asanyarray(depth_frame.get_data()).copy()
        depth_m = depth_raw.astype(np.float32) * depth_scale
        depth_m[~np.isfinite(depth_m) | (depth_m < 0.0)] = 0.0

        with self._lock:
            idx = self._frame_idx
            self._frame_idx += 1

        return RGBDFrame(
            color_rgb=color_rgb,
            depth_m=depth_m,
            K=K,
            frame_id=f"{idx:06d}",
            timestamp=time.monotonic(),
            index=idx,
            depth_raw=depth_raw,
            depth_scale=depth_scale,
        )

    def close(self) -> None:
        with self._lock:
            pipeline = self._pipeline
            self._pipeline = None
            self._align = None
            self._open = False
        if pipeline is not None:
            try:
                pipeline.stop()
            except Exception:
                pass

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._open

    @property
    def intrinsics(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._K is None else self._K.copy()

    @property
    def image_size(self) -> Optional[Tuple[int, int]]:
        with self._lock:
            return self._img_size

    @property
    def source_info(self) -> str:
        return f"{self._device_name} ({self.width}x{self.height}@{self.fps}fps)"


class OfflineReplaySource(FrameSource):
    """离线 RGB-D 序列回放源（用于无相机调试与自动化端到端测试）。

    只需目录包含 `rgb/*.png`、`depth/*.png`、`cam_K.txt`、`depth_scale.txt`。
    若同时包含 `masks/<first_frame>.png`，可通过 `get_first_frame_mask()` 读取。
    """

    def __init__(
        self,
        sequence_dir: str,
        *,
        fps: float = 15.0,
        loop: bool = True,
        realtime_pace: bool = True,
        start_paused: bool = False,
    ):
        if fps <= 0.0:
            raise ValueError(f"回放帧率必须为正数，收到 {fps}")
        self.sequence_dir = os.path.abspath(sequence_dir)
        self._fps = float(fps)
        self.loop = bool(loop)
        self.realtime_pace = bool(realtime_pace)

        self._lock = threading.Lock()
        self._rgb_files = []
        self._depth_files = []
        self._frame_ids = []
        self._K: Optional[np.ndarray] = None
        self._depth_scale: float = 0.001
        self._img_size: Optional[Tuple[int, int]] = None
        self._first_mask_path: Optional[str] = None
        self._idx: int = 0
        self._paused: bool = bool(start_paused)
        self._pending_steps: int = 0
        self._last_emitted_index: int = -1
        self._last_emit_ts: float = 0.0
        self._cached_index: int = -1
        self._cached_rgb: Optional[np.ndarray] = None
        self._cached_depth_m: Optional[np.ndarray] = None
        self._cached_depth_raw: Optional[np.ndarray] = None
        self._open: bool = False

    def start(self) -> None:
        with self._lock:
            if self._open:
                return

        if not os.path.isdir(self.sequence_dir):
            raise FileNotFoundError(f"回放目录不存在：{self.sequence_dir}")

        rgb_files = sorted(glob.glob(os.path.join(self.sequence_dir, "rgb", "*.png")))
        if not rgb_files:
            raise FileNotFoundError(f"回放目录缺少 rgb/*.png：{self.sequence_dir}")

        cam_k_path = os.path.join(self.sequence_dir, "cam_K.txt")
        depth_scale_path = os.path.join(self.sequence_dir, "depth_scale.txt")
        if not os.path.isfile(cam_k_path):
            raise FileNotFoundError(f"回放目录缺少 cam_K.txt：{cam_k_path}")
        if not os.path.isfile(depth_scale_path):
            raise FileNotFoundError(f"回放目录缺少 depth_scale.txt：{depth_scale_path}")

        K = np.loadtxt(cam_k_path, dtype=np.float64).reshape(3, 3)
        depth_scale = float(np.loadtxt(depth_scale_path))
        if not np.isfinite(depth_scale) or depth_scale <= 0.0:
            raise ValueError(f"depth_scale.txt 数值非法：{depth_scale}")

        depth_files = []
        frame_ids = []
        for rf in rgb_files:
            fn = os.path.basename(rf)
            df = os.path.join(self.sequence_dir, "depth", fn)
            if not os.path.isfile(df):
                raise FileNotFoundError(f"回放目录缺少对应深度图：{df}")
            depth_files.append(df)
            frame_ids.append(os.path.splitext(fn)[0])

        sample = cv2.imread(rgb_files[0], cv2.IMREAD_COLOR)
        if sample is None:
            raise RuntimeError(f"无法读取首帧 RGB：{rgb_files[0]}")
        h, w = sample.shape[:2]

        first_mask_candidate = os.path.join(self.sequence_dir, "masks", os.path.basename(rgb_files[0]))
        first_mask_path = first_mask_candidate if os.path.isfile(first_mask_candidate) else None

        with self._lock:
            self._rgb_files = rgb_files
            self._depth_files = depth_files
            self._frame_ids = frame_ids
            self._K = K
            self._depth_scale = depth_scale
            self._img_size = (int(h), int(w))
            self._first_mask_path = first_mask_path
            self._idx = 0
            self._pending_steps = 0
            self._last_emitted_index = -1
            self._cached_index = -1
            self._last_emit_ts = 0.0
            self._open = True

        logging.info(
            f"回放源已就绪: {self.sequence_dir} ({len(rgb_files)} 帧, {w}x{h}, "
            f"depth_scale={depth_scale})"
        )

    def _load_frame_data(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._cached_index == idx and self._cached_rgb is not None:
            return self._cached_rgb, self._cached_depth_m, self._cached_depth_raw

        bgr = cv2.imread(self._rgb_files[idx], cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"读取 RGB 失败：{self._rgb_files[idx]}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        depth_raw = cv2.imread(self._depth_files[idx], cv2.IMREAD_UNCHANGED)
        depth_m = read_depth_m(self._depth_files[idx], self._depth_scale)

        self._cached_index = idx
        self._cached_rgb = rgb
        self._cached_depth_m = depth_m
        self._cached_depth_raw = depth_raw
        return rgb, depth_m, depth_raw

    def read(self, timeout_s: float = 1.0) -> Optional[RGBDFrame]:
        with self._lock:
            if not self._open or not self._rgb_files:
                return None
            fps = self._fps
            paused = self._paused
            n_frames = len(self._rgb_files)
            step_now = False

            if self._pending_steps > 0:
                self._pending_steps -= 1
                step_now = True
                if self._last_emitted_index == self._idx:
                    next_idx = self._idx + 1
                    if next_idx >= n_frames:
                        if self.loop:
                            next_idx = 0
                        else:
                            return None
                    self._idx = next_idx
            elif not paused:
                if self._last_emitted_index == self._idx:
                    next_idx = self._idx + 1
                    if next_idx >= n_frames:
                        if self.loop:
                            next_idx = 0
                        else:
                            return None
                    self._idx = next_idx

            cur_idx = self._idx
            rgb, depth_m, depth_raw = self._load_frame_data(cur_idx)
            frame_id = self._frame_ids[cur_idx]
            K = self._K.copy()
            depth_scale = self._depth_scale
            is_duplicate = bool(paused and (not step_now) and (self._last_emitted_index == cur_idx))
            self._last_emitted_index = cur_idx
            last_ts = self._last_emit_ts

        if self.realtime_pace and not step_now:
            interval = 1.0 / max(fps, 1e-3)
            now = time.monotonic()
            if last_ts > 0.0:
                remain = interval - (now - last_ts)
                if remain > 0.0:
                    time.sleep(min(remain, max(0.01, timeout_s)))

        now = time.monotonic()
        with self._lock:
            self._last_emit_ts = now

        return RGBDFrame(
            color_rgb=rgb.copy(),
            depth_m=depth_m.copy(),
            K=K,
            frame_id=frame_id,
            timestamp=now,
            index=cur_idx,
            depth_raw=None if depth_raw is None else depth_raw.copy(),
            depth_scale=depth_scale,
            is_duplicate=is_duplicate,
        )

    def close(self) -> None:
        with self._lock:
            self._open = False
            self._cached_index = -1
            self._cached_rgb = None
            self._cached_depth_m = None
            self._cached_depth_raw = None

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = bool(paused)

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def step_once(self) -> None:
        with self._lock:
            self._paused = True
            self._pending_steps += 1

    def seek(self, index: int) -> None:
        with self._lock:
            if not self._rgb_files:
                return
            clamped = max(0, min(int(index), len(self._rgb_files) - 1))
            self._idx = clamped
            self._pending_steps = 0
            self._last_emitted_index = -1

    def set_fps(self, fps: float) -> None:
        if fps <= 0.0:
            raise ValueError(f"回放帧率必须为正数，收到 {fps}")
        with self._lock:
            self._fps = float(fps)

    def get_first_frame_mask(self) -> Optional[np.ndarray]:
        with self._lock:
            path = self._first_mask_path
        if path is None or not os.path.isfile(path):
            return None
        return read_mask(path)

    @property
    def total_frames(self) -> int:
        with self._lock:
            return len(self._rgb_files)

    @property
    def current_index(self) -> int:
        with self._lock:
            return self._idx

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._open

    @property
    def intrinsics(self) -> Optional[np.ndarray]:
        with self._lock:
            return None if self._K is None else self._K.copy()

    @property
    def image_size(self) -> Optional[Tuple[int, int]]:
        with self._lock:
            return self._img_size

    @property
    def source_info(self) -> str:
        name = os.path.basename(os.path.normpath(self.sequence_dir))
        return f"Replay: {name} ({self.total_frames} frames)"

    @property
    def supports_playback_control(self) -> bool:
        return True


def depth_to_colormap_rgb(depth_m: np.ndarray, max_depth_m: float = 2.0) -> np.ndarray:
    """将米制深度图渲染为伪彩 RGB 图，无效深度（<= 0 或非有限）保持黑色。"""
    depth = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(depth) & (depth > 0.0)
    scale = 255.0 / max(float(max_depth_m), 1e-3)
    norm = np.zeros(depth.shape, dtype=np.uint8)
    if valid.any():
        norm[valid] = np.clip(depth[valid] * scale, 0.0, 255.0).astype(np.uint8)
    color_bgr = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
    color_bgr[~valid] = 0
    return cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
