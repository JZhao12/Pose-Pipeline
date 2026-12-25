"""离线与 BOP 流水线共享的异步写盘、Cutie 临时卸载及多物体深度共享辅助。"""
from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import inspect
import threading
from typing import Any

import cv2
import numpy as np
import torch


def write_rgb_png(path: str, rgb: np.ndarray) -> None:
    """将 RGB/RGBA/灰度图通过 OpenCV 无损写为 PNG，失败时抛 RuntimeError。"""
    arr = np.asarray(rgb)
    if arr.ndim == 3 and arr.shape[2] == 3:
        out = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        out = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    else:
        out = arr
    if not cv2.imwrite(path, out):
        raise RuntimeError(f"保存图像失败：{path}")


class AsyncWriter:
    """有界后台线程池写盘器：限制并发与排队上限，退出前保证全部落盘并传播异常。"""

    def __init__(self, max_workers: int = 3, max_pending: int = 16):
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self._sem = threading.BoundedSemaphore(max_pending)
        self._futures: list[Future] = []
        self._closed = False

    def submit(self, fn, *args, **kwargs) -> None:
        if self._closed:
            raise RuntimeError("AsyncWriter already closed")
        self._sem.acquire()

        def _wrapped():
            try:
                return fn(*args, **kwargs)
            finally:
                self._sem.release()

        try:
            fut = self._pool.submit(_wrapped)
        except BaseException:
            self._sem.release()
            raise
        self._futures.append(fut)
        if len(self._futures) >= 32:
            still_pending: list[Future] = []
            for f in self._futures:
                if f.done():
                    f.result()
                else:
                    still_pending.append(f)
            self._futures = still_pending

    def close(self, raise_on_error: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        first_exc: BaseException | None = None
        try:
            for f in self._futures:
                try:
                    f.result()
                except BaseException as exc:
                    if first_exc is None:
                        first_exc = exc
            self._futures.clear()
        finally:
            self._pool.shutdown(wait=True)
        if raise_on_error and first_exc is not None:
            raise first_exc


def offload_cutie_to_cpu(tracker_obj: Any) -> torch.device | None:
    """在 3D 重建期间将 Cutie 权重临时移至 CPU，零显存占用且免去二次加载。"""
    model = getattr(tracker_obj, "cutie", None)
    dev: torch.device | None = None
    if isinstance(model, torch.nn.Module):
        try:
            dev = next(model.parameters()).device
        except StopIteration:
            dev = None
    if dev is None:
        raw_dev = getattr(tracker_obj, "_device", None)
        if raw_dev is not None:
            try:
                dev = torch.device(raw_dev)
            except (TypeError, ValueError):
                dev = None
    if dev is None or dev.type != "cuda":
        return None
    offload_fn = getattr(tracker_obj, "offload_to_cpu", None)
    if callable(offload_fn):
        offload_fn()
        return dev
    if isinstance(model, torch.nn.Module):
        if hasattr(tracker_obj, "cutie_processor"):
            tracker_obj.cutie_processor = None
        model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return dev
    return None


def restore_cutie_device(tracker_obj: Any, device: torch.device | None) -> None:
    """将临时移至 CPU 的 Cutie 权重恢复至原设备并重置推理记忆。"""
    if device is None:
        return
    restore_fn = getattr(tracker_obj, "restore_to_gpu", None)
    if callable(restore_fn):
        try:
            restore_fn(device)
        except TypeError:
            restore_fn()
        reset_fn = getattr(tracker_obj, "reset", None)
        if callable(reset_fn):
            reset_fn()
        return
    model = getattr(tracker_obj, "cutie", None)
    if isinstance(model, torch.nn.Module):
        model.to(device).eval()
        reset_fn = getattr(tracker_obj, "reset", None)
        if callable(reset_fn):
            reset_fn()


def detect_shared_depth_helper(tracks_list: list[Any]):
    """检测多物体是否均可共享 FoundationPose 预计算深度图（兼容 mock 对象）。"""
    if len(tracks_list) <= 1:
        return None, None
    for tr in tracks_list:
        try:
            sig = inspect.signature(tr.track)
            if "precomputed_depth_xyz" not in sig.parameters and not any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            ):
                return None, None
        except (TypeError, ValueError):
            return None, None
    est0 = getattr(tracks_list[0], "est", None)
    prep_fn = getattr(est0, "preprocess_depth_for_tracking", None)
    if not callable(prep_fn):
        return None, None
    dev = getattr(est0, "device", "cuda" if torch.cuda.is_available() else "cpu")
    return prep_fn, dev
