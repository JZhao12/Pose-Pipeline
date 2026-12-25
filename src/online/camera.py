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
from typing import Any, Optional, Tuple

import cv2
import numpy as np

from utils.pose_utils import read_depth_m, read_mask

try:
    from config import (
        DEFAULT_RS_ENABLE_HOLE_FILLING,
        DEFAULT_RS_ENABLE_SPATIAL_FILTER,
        DEFAULT_RS_ENABLE_TEMPORAL_FILTER,
        DEFAULT_RS_FRAMES_QUEUE_SIZE,
        DEFAULT_RS_SPATIAL_ALPHA,
        DEFAULT_RS_SPATIAL_DELTA,
        DEFAULT_RS_SPATIAL_MAGNITUDE,
        DEFAULT_RS_WARMUP_FRAMES,
    )
except ImportError:
    from src.config import (
        DEFAULT_RS_ENABLE_HOLE_FILLING,
        DEFAULT_RS_ENABLE_SPATIAL_FILTER,
        DEFAULT_RS_ENABLE_TEMPORAL_FILTER,
        DEFAULT_RS_FRAMES_QUEUE_SIZE,
        DEFAULT_RS_SPATIAL_ALPHA,
        DEFAULT_RS_SPATIAL_DELTA,
        DEFAULT_RS_SPATIAL_MAGNITUDE,
        DEFAULT_RS_WARMUP_FRAMES,
    )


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
    hw_color_ts_ms: Optional[float] = None  # 硬件彩色帧时间戳（ms）
    hw_depth_ts_ms: Optional[float] = None  # 硬件深度帧时间戳（ms）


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
        warmup_frames: int = DEFAULT_RS_WARMUP_FRAMES,
        timeout_ms: int = 1000,
        enable_depth_filters: bool = DEFAULT_RS_ENABLE_SPATIAL_FILTER,
        enable_temporal_filter: bool = DEFAULT_RS_ENABLE_TEMPORAL_FILTER,
        enable_hole_filling: bool = DEFAULT_RS_ENABLE_HOLE_FILLING,
        frames_queue_size: int = DEFAULT_RS_FRAMES_QUEUE_SIZE,
        undistort_color: bool = False,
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
        self.enable_depth_filters = bool(enable_depth_filters)
        self.enable_temporal_filter = bool(enable_temporal_filter)
        self.enable_hole_filling = bool(enable_hole_filling)
        self.frames_queue_size = max(1, int(frames_queue_size))
        self.undistort_color = bool(undistort_color)

        self._lock = threading.Lock()
        self._io_lock = threading.RLock()
        self._filter_lock = threading.Lock()
        self._pipeline = None
        self._align = None
        self._depth_filters: list = []
        self._depth_scale: float = 0.001
        self._K: Optional[np.ndarray] = None
        self._dist_coeffs: Optional[np.ndarray] = None
        self._img_size: Optional[Tuple[int, int]] = None
        self._device_name: str = "Intel RealSense"
        self._frame_idx: int = 0
        self._color_is_rgb: bool = False
        self._open_gen: int = 0
        self._open: bool = False
        self._skew_warn_count: int = 0

    @staticmethod
    def _build_depth_filters(
        rs: Any,
        *,
        enable_spatial: bool = True,
        enable_temporal: bool = False,
        enable_hole_filling: bool = False,
    ) -> list:
        """构建 Intel 官方推荐的视差域前置滤波链（在 rs.align 之前执行）。

        顺序：disparity_transform(True) -> 轻度 spatial_filter -> [可选 temporal_filter]
             -> disparity_transform(False) -> [可选 hole_filling(0: fill_from_left)]。
        默认关闭 temporal_filter（防动态物体拖影/RGB-Depth 滞后）与 hole_filling（防背景深度污染前景）。
        """
        filters: list = []
        use_disp = (enable_spatial or enable_temporal) and hasattr(rs, "disparity_transform")
        if use_disp:
            try:
                filters.append(rs.disparity_transform(True))
            except Exception as exc:
                logging.warning(f"RealSense disparity_transform(True) 初始化失败，回退深度域：{exc}")
                use_disp = False

        if enable_spatial:
            try:
                spatial = rs.spatial_filter()
                if hasattr(rs, "option"):
                    try:
                        spatial.set_option(rs.option.filter_magnitude, DEFAULT_RS_SPATIAL_MAGNITUDE)
                        spatial.set_option(rs.option.filter_smooth_alpha, DEFAULT_RS_SPATIAL_ALPHA)
                        spatial.set_option(rs.option.filter_smooth_delta, DEFAULT_RS_SPATIAL_DELTA)
                    except Exception:
                        pass
                filters.append(spatial)
            except Exception as exc:
                logging.warning(f"RealSense spatial_filter 初始化失败，将跳过：{exc}")

        if enable_temporal:
            try:
                temporal = rs.temporal_filter()
                if hasattr(rs, "option"):
                    try:
                        temporal.set_option(rs.option.filter_smooth_alpha, 0.4)
                        temporal.set_option(rs.option.filter_smooth_delta, 20)
                    except Exception:
                        pass
                filters.append(temporal)
            except Exception as exc:
                logging.warning(f"RealSense temporal_filter 初始化失败，将跳过：{exc}")

        if use_disp:
            try:
                filters.append(rs.disparity_transform(False))
            except Exception as exc:
                logging.warning(f"RealSense disparity_transform(False) 初始化失败，清空滤波链避免视差泄漏：{exc}")
                return []

        if enable_hole_filling:
            try:
                # 严禁 mode=1 (farest_from_around，会用背景最远深度污染前景边缘)；仅在显式开启时用 mode=0
                try:
                    hole = rs.hole_filling_filter(0)
                except Exception:
                    hole = rs.hole_filling_filter()
                filters.append(hole)
            except Exception as exc:
                logging.warning(f"RealSense hole_filling_filter 初始化失败，将跳过：{exc}")

        return filters

    def _apply_depth_filters_frameset(self, frameset: Any, filters: list) -> Tuple[Any, bool]:
        """在 rs.align 之前对复合 frameset 运行视差域滤波。返回 (frameset, applied_pre_align)。"""
        if not filters:
            return frameset, False
        is_fs_fn = getattr(frameset, "is_frameset", None)
        if not callable(is_fs_fn):
            return frameset, False
        try:
            if not is_fs_fn():
                return frameset, False
        except Exception:
            return frameset, False

        cur = frameset
        with self._filter_lock:
            for flt in filters:
                try:
                    nxt = flt.process(cur)
                    if nxt is None:
                        return frameset, False
                    if callable(getattr(nxt, "is_frameset", None)) and nxt.is_frameset():
                        nxt = nxt.as_frameset()
                    else:
                        return frameset, False
                    cur = nxt
                except Exception as exc:
                    logging.warning(f"RealSense 前置视差滤波失败，回退未滤波帧集：{exc}")
                    return frameset, False
        return cur, True

    def _apply_depth_filters(self, depth_frame: Any, filters: list) -> Any:
        if not filters:
            return depth_frame
        cur = depth_frame
        with self._filter_lock:
            for flt in filters:
                try:
                    nxt = flt.process(cur)
                    if nxt is None:
                        return depth_frame
                    if hasattr(nxt, "as_depth_frame"):
                        nxt = nxt.as_depth_frame()
                    if not nxt:
                        return depth_frame
                    cur = nxt
                except Exception as exc:
                    logging.warning(f"RealSense 深度后处理滤波执行失败，回退原始深度帧：{exc}")
                    return depth_frame
        return cur

    def start(self) -> None:
        with self._lock:
            if self._open:
                return
            start_gen = self._open_gen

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
        color_fmt_rgb = getattr(rs.format, "rgb8", None)
        use_rgb = color_fmt_rgb is not None
        config = rs.config()
        config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        config.enable_stream(
            rs.stream.color,
            self.width,
            self.height,
            color_fmt_rgb if use_rgb else rs.format.bgr8,
            self.fps,
        )

        started = False
        try:
            try:
                profile = pipeline.start(config)
            except RuntimeError as exc:
                if not use_rgb:
                    raise
                logging.warning(
                    f"RealSense rgb8 流配置失败，自动回退 bgr8：{exc}"
                )
                use_rgb = False
                config = rs.config()
                config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
                config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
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

            # 规范化硬件传感器参数（稳帧率、低队列延迟、确定性深度发射器/预设）
            if hasattr(rs, "option"):
                try:
                    if depth_sensor.supports(rs.option.frames_queue_size):
                        depth_sensor.set_option(rs.option.frames_queue_size, float(self.frames_queue_size))
                except Exception:
                    pass
                try:
                    if depth_sensor.supports(rs.option.emitter_enabled):
                        depth_sensor.set_option(rs.option.emitter_enabled, 1.0)
                except Exception:
                    pass
                try:
                    if depth_sensor.supports(rs.option.visual_preset):
                        # D400 系列 3 = High Accuracy（显著减少边界飞点），其他型号忽略
                        if "D4" in str(dev_name):
                            depth_sensor.set_option(rs.option.visual_preset, 3.0)
                except Exception:
                    pass
                try:
                    color_sensor = device.first_color_sensor() if hasattr(device, "first_color_sensor") else None
                    if color_sensor is not None:
                        if color_sensor.supports(rs.option.auto_exposure_priority):
                            color_sensor.set_option(rs.option.auto_exposure_priority, 0.0)
                        if color_sensor.supports(rs.option.frames_queue_size):
                            color_sensor.set_option(rs.option.frames_queue_size, float(self.frames_queue_size))
                except Exception:
                    pass

            color_profile = rs.video_stream_profile(profile.get_stream(rs.stream.color))
            try:
                actual_fmt = color_profile.format()
                if color_fmt_rgb is not None and actual_fmt == color_fmt_rgb:
                    use_rgb = True
                elif actual_fmt == rs.format.bgr8:
                    use_rgb = False
            except Exception:
                pass
            intr = color_profile.get_intrinsics()
            K = np.array(
                [
                    [intr.fx, 0.0, intr.ppx],
                    [0.0, intr.fy, intr.ppy],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float64,
            )
            dist_coeffs = None
            try:
                raw_coeffs = getattr(intr, "coeffs", None)
                if raw_coeffs is not None:
                    c_arr = np.asarray(list(raw_coeffs), dtype=np.float64)
                    if c_arr.size >= 4 and np.any(np.abs(c_arr) > 1e-6):
                        dist_coeffs = c_arr
                        logging.warning(
                            f"RealSense 彩色相机检测到非零畸变系数 {np.round(c_arr, 5).tolist()} "
                            f"(undistort_color={self.undistort_color})"
                        )
            except Exception:
                pass

            align = rs.align(rs.stream.color)
            depth_filters = (
                self._build_depth_filters(
                    rs,
                    enable_spatial=True,
                    enable_temporal=self.enable_temporal_filter,
                    enable_hole_filling=self.enable_hole_filling,
                )
                if self.enable_depth_filters
                else []
            )

            # 预热若干帧以稳定自动曝光并让滤波器热身（期间复检 _open_gen 防止与 close() 并发泄漏管线）
            valid_seen = 0
            target_warmup = max(1, self.warmup_frames)
            for _ in range(target_warmup + 20):
                with self._lock:
                    if self._open_gen != start_gen:
                        break
                try:
                    frames = pipeline.wait_for_frames(self.timeout_ms)
                except RuntimeError:
                    continue
                if depth_filters:
                    frames, _ = self._apply_depth_filters_frameset(frames, depth_filters)
                aligned = align.process(frames)
                if aligned.get_color_frame() and aligned.get_depth_frame():
                    valid_seen += 1
                    if valid_seen >= target_warmup:
                        break

            aborted = False
            with self._lock:
                if self._open_gen != start_gen:
                    aborted = True
            if aborted:
                try:
                    pipeline.stop()
                except Exception:
                    pass
                logging.info("RealSense 启动预热期间收到 close()，已安全中止并释放管线。")
                return

            if valid_seen == 0:
                raise RuntimeError("RealSense 启动后未收到有效的 RGB-D 帧")

            with self._lock:
                if self._open_gen != start_gen:
                    aborted = True
                else:
                    self._pipeline = pipeline
                    self._align = align
                    self._depth_filters = depth_filters
                    self._depth_scale = depth_scale
                    self._K = K
                    self._dist_coeffs = dist_coeffs
                    self._img_size = (int(intr.height), int(intr.width))
                    self._device_name = dev_name
                    self._frame_idx = 0
                    self._color_is_rgb = bool(use_rgb)
                    self._skew_warn_count = 0
                    self._open = True
            if aborted:
                try:
                    pipeline.stop()
                except Exception:
                    pass
                logging.info("RealSense 启动提交前收到 close()，已安全中止并释放管线。")
                return

            logging.info(
                f"RealSense 已就绪: {dev_name} ({intr.width}x{intr.height}@{self.fps}fps, "
                f"color_fmt={'rgb8' if use_rgb else 'bgr8'}, "
                f"depth_scale={depth_scale}, depth_filters={len(depth_filters)} "
                f"[spatial={self.enable_depth_filters}, temporal={self.enable_temporal_filter}, "
                f"hole={self.enable_hole_filling}], queue={self.frames_queue_size})"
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
            depth_filters = list(self._depth_filters) if self.enable_depth_filters else []
            depth_scale = self._depth_scale
            color_is_rgb = self._color_is_rgb
            K = self._K.copy()
            dist_coeffs = self._dist_coeffs.copy() if self._dist_coeffs is not None else None
            undistort_color = self.undistort_color

        deadline = time.monotonic() + max(0.05, float(timeout_s))
        frames = None
        while True:
            rem_ms = max(20, min(200, int((deadline - time.monotonic()) * 1000)))
            with self._io_lock:
                with self._lock:
                    if not self._open or self._pipeline is not pipeline:
                        return None
                try:
                    t_wf = time.monotonic()
                    frames = pipeline.wait_for_frames(rem_ms)
                    # 排空队列中滞后帧，始终取最新帧（单独捕获异常防止丢弃已拿到的有效帧）
                    poll_fn = getattr(pipeline, "poll_for_frames", None)
                    if callable(poll_fn):
                        for _ in range(3):
                            try:
                                newer = poll_fn()
                            except RuntimeError:
                                break
                            if newer:
                                frames = newer
                            else:
                                break
                    break
                except RuntimeError as exc_rs:
                    elapsed_wf = time.monotonic() - t_wf
                    if time.monotonic() >= deadline:
                        return None
                    # 设备拔出等即时错误时短暂退避，防止 100% CPU 忙等空转
                    if elapsed_wf < 0.01:
                        logging.debug(f"RealSense wait_for_frames 快速异常退避：{exc_rs}")
                        time.sleep(min(0.02, max(0.001, deadline - time.monotonic())))

        if frames is None:
            return None

        # Intel 规范：先在视差域做深度滤波，再执行 rs.align 对齐至彩色坐标系
        pre_filtered = False
        if depth_filters:
            frames, pre_filtered = self._apply_depth_filters_frameset(frames, depth_filters)

        try:
            aligned = align.process(frames)
        except RuntimeError:
            return None

        color_frame = aligned.get_color_frame()
        depth_frame = aligned.get_depth_frame()
        if not color_frame or not depth_frame:
            return None

        # 兼容仅支持单帧过滤的简化 mock（真实 RealSense 已在 align 前完成视差滤波）
        if depth_filters and not pre_filtered:
            depth_frame = self._apply_depth_filters(depth_frame, depth_filters)

        hw_color_ts = None
        hw_depth_ts = None
        try:
            if callable(getattr(color_frame, "get_timestamp", None)):
                hw_color_ts = float(color_frame.get_timestamp())
            if callable(getattr(depth_frame, "get_timestamp", None)):
                hw_depth_ts = float(depth_frame.get_timestamp())
            if (
                hw_color_ts is not None
                and hw_depth_ts is not None
                and abs(hw_color_ts - hw_depth_ts) > 25.0
                and self._skew_warn_count < 5
            ):
                self._skew_warn_count += 1
                logging.warning(
                    f"RealSense RGB-Depth 硬件时间戳偏移 {abs(hw_color_ts - hw_depth_ts):.1f} ms"
                )
        except Exception:
            pass

        color_raw = np.asanyarray(color_frame.get_data())
        if color_is_rgb:
            color_rgb = np.array(color_raw, dtype=np.uint8, copy=True, order="C")
        else:
            color_rgb = cv2.cvtColor(color_raw, cv2.COLOR_BGR2RGB)
        depth_raw = np.asanyarray(depth_frame.get_data()).copy()
        depth_m = depth_raw.astype(np.float32)
        depth_m *= np.float32(depth_scale)
        if depth_raw.dtype != np.uint16 or not (np.isfinite(depth_scale) and depth_scale > 0.0):
            depth_m[~np.isfinite(depth_m) | (depth_m < 0.0)] = 0.0

        if undistort_color and dist_coeffs is not None:
            h_u, w_u = color_rgb.shape[:2]
            map_key = (w_u, h_u, K.tobytes(), dist_coeffs.tobytes())
            cached_maps = getattr(self, "_undistort_maps_cache", None)
            if cached_maps is None or cached_maps[0] != map_key:
                m1, m2 = cv2.initUndistortRectifyMap(
                    K, dist_coeffs, None, K, (w_u, h_u), cv2.CV_16SC2
                )
                self._undistort_maps_cache = (map_key, m1, m2)
            else:
                _, m1, m2 = cached_maps
            color_rgb = cv2.remap(color_rgb, m1, m2, interpolation=cv2.INTER_LINEAR)
            # 深度图严禁双线性插值（会在边缘与 0 值交界处制造虚假中间深度飞点），必须用最近邻并同步去畸变 depth_raw
            depth_m = cv2.remap(
                depth_m, m1, m2, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0
            )
            depth_raw = cv2.remap(
                depth_raw, m1, m2, interpolation=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0
            )

        with self._lock:
            if not self._open:
                return None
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
            hw_color_ts_ms=hw_color_ts,
            hw_depth_ts_ms=hw_depth_ts,
        )

    def close(self) -> None:
        with self._lock:
            self._open_gen += 1
            pipeline = self._pipeline
            self._pipeline = None
            self._align = None
            self._depth_filters = []
            self._dist_coeffs = None
            self._color_is_rgb = False
            self._open = False
        if pipeline is not None:
            with self._io_lock:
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
        if not np.isfinite(fps) or fps <= 0.0:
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
        self._cached_first_mask: Optional[np.ndarray] = None
        self._first_mask_loaded: bool = False
        self._idx: int = 0
        self._paused: bool = bool(start_paused)
        self._pending_steps: int = 0
        self._last_emitted_index: int = -1
        self._failed_paused_index: int = -1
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
        if not np.all(np.isfinite(K)) or K[0, 0] <= 0.0 or K[1, 1] <= 0.0:
            raise ValueError(f"cam_K.txt 内参非法（需有限且 fx, fy > 0）：\n{K}")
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
            self._cached_first_mask = None
            self._first_mask_loaded = False
            self._idx = 0
            self._pending_steps = 0
            self._last_emitted_index = -1
            self._failed_paused_index = -1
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
        if depth_raw is None:
            raise FileNotFoundError(f"深度图读取失败：{self._depth_files[idx]}")
        if depth_raw.ndim != 2:
            raise ValueError(f"深度图应为单通道 2D 数组，实际 shape={depth_raw.shape}：{self._depth_files[idx]}")
        if depth_raw.shape[:2] != rgb.shape[:2]:
            raise ValueError(
                f"RGB 与深度图分辨率不一致：rgb={rgb.shape[:2]}, depth={depth_raw.shape[:2]} "
                f"({self._depth_files[idx]})"
            )
        depth_m = depth_raw.astype(np.float32) * np.float32(self._depth_scale)

        self._cached_index = idx
        self._cached_rgb = rgb
        self._cached_depth_m = depth_m
        self._cached_depth_raw = depth_raw
        return rgb, depth_m, depth_raw

    def read(self, timeout_s: float = 1.0) -> Optional[RGBDFrame]:
        # 1. 在推进 _idx / 读盘 / 修改 _last_emitted_index 之前先执行 realtime_pace 节流，
        #    避免低帧率（fps < 5）未到下一帧时刻提前返回时污染内部状态导致死锁或环绕丢失第 0 帧。
        if self.realtime_pace:
            with self._lock:
                if not self._open or not self._rgb_files:
                    time.sleep(min(0.02, max(0.001, float(timeout_s))))
                    return None
                pre_fps = self._fps
                pre_paused = self._paused
                pre_pending = self._pending_steps
                pre_last_ts = self._last_emit_ts
                pre_already_emitted = (self._last_emitted_index == self._idx)
            if (not pre_paused) and (pre_pending <= 0) and pre_already_emitted and pre_last_ts > 0.0:
                interval = 1.0 / max(pre_fps, 1e-3)
                remain = interval - (time.monotonic() - pre_last_ts)
                if remain > 0.0:
                    wait_cap = max(0.005, float(timeout_s))
                    if remain > wait_cap:
                        time.sleep(wait_cap)
                        return None
                    time.sleep(remain)

        eof_or_closed = False
        suppressed_paused_failure = False
        with self._lock:
            if not self._open or not self._rgb_files:
                eof_or_closed = True
            else:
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
                                eof_or_closed = True
                        if not eof_or_closed:
                            self._idx = next_idx
                elif not paused:
                    if self._last_emitted_index == self._idx:
                        next_idx = self._idx + 1
                        if next_idx >= n_frames:
                            if self.loop:
                                next_idx = 0
                            else:
                                eof_or_closed = True
                        if not eof_or_closed:
                            self._idx = next_idx

                if not eof_or_closed:
                    cur_idx = self._idx
                    if paused and (not step_now) and cur_idx == self._failed_paused_index:
                        suppressed_paused_failure = True
                    else:
                        try:
                            rgb, depth_m, depth_raw = self._load_frame_data(cur_idx)
                        except Exception:
                            self._last_emitted_index = cur_idx
                            if paused:
                                self._failed_paused_index = cur_idx
                            raise
                        if self._failed_paused_index == cur_idx:
                            self._failed_paused_index = -1
                        frame_id = self._frame_ids[cur_idx]
                        K = self._K.copy()
                        depth_scale = self._depth_scale
                        is_duplicate = bool(paused and (not step_now) and (self._last_emitted_index == cur_idx))
                        self._last_emitted_index = cur_idx
                        last_ts = self._last_emit_ts

        if eof_or_closed:
            time.sleep(min(0.02, max(0.001, float(timeout_s))))
            return None

        if suppressed_paused_failure:
            time.sleep(min(0.03, max(0.001, float(timeout_s))))
            return None

        if is_duplicate and not step_now:
            sleep_s = min(0.02, max(0.001, timeout_s))
            if self.realtime_pace and last_ts > 0.0:
                remain = (1.0 / max(fps, 1e-3)) - (time.monotonic() - last_ts)
                if remain > sleep_s:
                    sleep_s = min(remain, max(0.01, timeout_s))
            time.sleep(sleep_s)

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
            self._failed_paused_index = -1
            self._cached_index = -1
            self._cached_rgb = None
            self._cached_depth_m = None
            self._cached_depth_raw = None
            self._first_mask_path = None
            self._cached_first_mask = None
            self._first_mask_loaded = False

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = bool(paused)
            if not self._paused:
                self._failed_paused_index = -1

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def step_once(self) -> None:
        with self._lock:
            self._paused = True
            self._pending_steps += 1
            self._failed_paused_index = -1

    def seek(self, index: int) -> None:
        with self._lock:
            if not self._rgb_files:
                return
            clamped = max(0, min(int(index), len(self._rgb_files) - 1))
            self._idx = clamped
            self._pending_steps = 0
            self._last_emitted_index = -1
            self._failed_paused_index = -1

    def set_fps(self, fps: float) -> None:
        if not np.isfinite(fps) or fps <= 0.0:
            raise ValueError(f"回放帧率必须为正数，收到 {fps}")
        with self._lock:
            self._fps = float(fps)

    def get_first_frame_mask(self) -> Optional[np.ndarray]:
        with self._lock:
            if self._first_mask_loaded:
                return None if self._cached_first_mask is None else self._cached_first_mask.copy()
            path = self._first_mask_path

        loaded: Optional[np.ndarray] = None
        if path is not None and os.path.isfile(path):
            loaded = read_mask(path)

        with self._lock:
            if self._first_mask_path == path and self._open:
                self._cached_first_mask = None if loaded is None else np.array(loaded, copy=True)
                self._first_mask_loaded = True
            return None if loaded is None else loaded.copy()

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
