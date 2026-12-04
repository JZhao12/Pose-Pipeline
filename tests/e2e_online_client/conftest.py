"""Shared fixtures, synthetic frame sources, Qt helpers, and opaque-box locators
for the Pose-Pipeline Online 6-DoF Client E2E test suite.

Design invariants:
- No heavy GPU or new M1/M2 modules imported at module top level so
  ``pytest --collect-only`` stays fast and error-free.
- ``QT_QPA_PLATFORM=offscreen`` (when no ``DISPLAY``) and
  ``PYOPENGL_PLATFORM=egl`` are set before any PySide6 import.
- All runtime artifacts (objects_dir, cache_dir, CAD exports, screenshots)
  write strictly to ``tmp_path`` (or ``E2E_SCREENSHOT_DIR`` if set).
- Never mutate ``src/``, ``assets/objects/``, ``offline/``, or existing tests.
"""
from __future__ import annotations

import os
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pytest
import trimesh

# Set headless Qt/OpenGL environment before any Qt/pyrender import
if "DISPLAY" not in os.environ:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.abspath(os.path.join(THIS_DIR, ".."))
ROOT_DIR = os.path.abspath(os.path.join(TESTS_DIR, ".."))
SRC_DIR = os.path.join(ROOT_DIR, "src")

for _p in (SRC_DIR, TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from online.camera import FrameSource, RGBDFrame  # noqa: E402
from utils.pose_utils import LOST_BBOX  # noqa: E402

OFFLINE_DIR = os.path.join(ROOT_DIR, "offline")
ASSETS_OBJECTS_DIR = os.path.join(ROOT_DIR, "assets", "objects")

# Verified frame-0 coordinates for offline sequences (measured from ground-truth-free masks)
OFFLINE_PROMPTS: Dict[str, Dict[str, Any]] = {
    "medbox_D435": {
        "bbox_xyxy": (134.0, 266.0, 211.0, 406.0),
        "fg_point": (172.0, 334.0),
        "bg_points": [(114.0, 246.0), (230.0, 425.0)],
        "width": 640,
        "height": 480,
        "frames": 404,
        "stationary_range": (0, 13),
        "moving_range": (15, 80),
    },
    "teabox_D435": {
        "bbox_xyxy": (180.0, 267.0, 300.0, 452.0),
        "fg_point": (240.0, 359.0),
        "bg_points": [(160.0, 247.0), (319.0, 471.0)],
        "width": 640,
        "height": 480,
        "frames": 455,
    },
    "ball_D435": {
        "bbox_xyxy": (33.0, 289.0, 185.0, 371.0),
        "fg_point": (108.0, 328.0),
        "bg_points": [(13.0, 269.0), (204.0, 390.0)],
        "width": 640,
        "height": 480,
        "frames": 469,
    },
}


def pytest_configure(config: pytest.Config) -> None:
    """Register all E2E markers locally so pytest runs with zero warnings."""
    markers = [
        "contract: Existing stable public API / replay / asset / CLI contracts",
        "r1: R1 idle stability, Py_None refcount guard, thread safety, cached mask",
        "r2: R2 Model-Free default prompt FG/BG Points & BBox switching",
        "r3: R3 Model-Free 3D onboarding preview, motion-gated frames, CAD naming & export",
        "r4: R4 Live Parameters hover-wheel protection",
        "r5: R5 UI layout, 4:3 compact views, Log direct visibility, unified QSS",
        "realsense: Requires physical Intel RealSense D435 camera hardware",
        "gpu: Requires CUDA GPU models",
        "tier1: Tier 1 per-feature coverage",
        "tier2: Tier 2 boundary and error-path coverage",
        "tier3: Tier 3 pairwise feature combination coverage",
        "tier4: Tier 4 real-world end-to-end workflows",
    ]
    for m in markers:
        config.addinivalue_line("markers", m)


def has_realsense() -> bool:
    try:
        import pyrealsense2 as rs

        return len(rs.context().query_devices()) > 0
    except Exception:
        return False


def wait_until(predicate: Callable[[], Any], timeout_s: float = 5.0, interval_s: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval_s)
    return bool(predicate())


def make_box_obj(path: str | Path, extents: Tuple[float, float, float] = (0.10, 0.08, 0.06)) -> None:
    p = str(path)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    mesh = trimesh.creation.box(extents=extents)
    mesh.export(p)


def make_synthetic_replay(
    seq_dir: Path,
    num_frames: int = 8,
    with_mask: bool = True,
    depth_scale: float = 0.001,
    stationary: bool = False,
    size: Tuple[int, int] = (480, 640),
) -> Path:
    """Create a synthetic RGB-D replay directory under ``seq_dir``."""
    seq_dir = Path(seq_dir)
    rgb_dir = seq_dir / "rgb"
    depth_dir = seq_dir / "depth"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    depth_dir.mkdir(parents=True, exist_ok=True)

    h, w = int(size[0]), int(size[1])
    K = np.array(
        [[605.0, 0.0, w * 0.5], [0.0, 605.0, h * 0.5], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    np.savetxt(str(seq_dir / "cam_K.txt"), K)
    (seq_dir / "depth_scale.txt").write_text(str(depth_scale))

    cx0 = int(w * 0.35)
    cy0 = int(h * 0.50)
    rw = max(20, int(w * 0.12))
    rh = max(20, int(h * 0.15))

    for i in range(num_frames):
        shift = 0 if stationary else i * 18
        cx = min(w - rw - 5, cx0 + shift)
        cy = cy0 if stationary else min(h - rh - 5, cy0 + (i % 3) * 10)
        depth_m = 0.60 if stationary else max(0.35, 0.60 - 0.025 * i)

        img = np.full((h, w, 3), 24, dtype=np.uint8)
        color = (60, 180, 110) if stationary else (min(255, 50 + i * 22), 160, max(40, 220 - i * 20))
        cv2.rectangle(img, (cx - rw, cy - rh), (cx + rw, cy + rh), color, -1)
        cv2.circle(img, (cx, cy), max(6, rw // 3), (230, 210, 60), -1)
        cv2.imwrite(str(rgb_dir / f"{i:06d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

        depth_raw = np.zeros((h, w), dtype=np.uint16)
        depth_raw[max(0, cy - rh) : min(h, cy + rh), max(0, cx - rw) : min(w, cx + rw)] = int(
            round(depth_m / depth_scale)
        )
        cv2.imwrite(str(depth_dir / f"{i:06d}.png"), depth_raw)

    if with_mask:
        mask_dir = seq_dir / "masks"
        mask_dir.mkdir(exist_ok=True)
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[max(0, cy0 - rh) : min(h, cy0 + rh), max(0, cx0 - rw) : min(w, cx0 + rw)] = 255
        cv2.imwrite(str(mask_dir / "000000.png"), mask)

    return seq_dir


class SyntheticFrameSource(FrameSource):
    """Thread-safe synthetic live FrameSource supporting stationary, noisy, moving, and zero-depth streams."""

    def __init__(
        self,
        *,
        size: Tuple[int, int] = (480, 640),
        fps: float = 30.0,
        mode: str = "stationary",  # "stationary" | "moving" | "zero_depth" | "error"
        noise_rgb_std: float = 0.0,
        noise_depth_std_m: float = 0.0,
    ):
        self._h, self._w = int(size[0]), int(size[1])
        self._fps = float(fps)
        self._mode = str(mode)
        self._noise_rgb_std = float(noise_rgb_std)
        self._noise_depth_std_m = float(noise_depth_std_m)
        self._open = False
        self._idx = 0
        self._lock = threading.Lock()
        self._rng = np.random.default_rng(12345)
        self._K = np.array(
            [[605.0, 0.0, self._w * 0.5], [0.0, 605.0, self._h * 0.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self._base_rgb, self._base_depth = self._render_scene(0, moving=False)

    def _render_scene(self, step: int, moving: bool) -> Tuple[np.ndarray, np.ndarray]:
        h, w = self._h, self._w
        img = np.full((h, w, 3), 28, dtype=np.uint8)
        cx = int(w * 0.35) + (int((step * 22) % max(40, int(w * 0.40))) if moving else 0)
        cy = int(h * 0.50) + (int(((step * 11) % 60) - 30) if moving else 0)
        rw, rh = max(24, int(w * 0.12)), max(24, int(h * 0.15))
        x1, y1 = max(2, cx - rw), max(2, cy - rh)
        x2, y2 = min(w - 2, cx + rw), min(h - 2, cy + rh)
        col = (70, 190, 120) if not moving else (int(50 + (step * 37) % 180), 170, int(220 - (step * 23) % 160))
        cv2.rectangle(img, (x1, y1), (x2, y2), col, -1)
        cv2.circle(img, ((x1 + x2) // 2, (y1 + y2) // 2), max(6, rw // 3), (240, 200, 50), -1)

        depth = np.zeros((h, w), dtype=np.float32)
        if self._mode != "zero_depth":
            z = 0.65 if not moving else float(0.45 + 0.03 * (step % 10))
            depth[y1:y2, x1:x2] = z
        return img, depth

    def set_stream_mode(self, mode: str, noise_rgb_std: float = 0.0, noise_depth_std_m: float = 0.0) -> None:
        with self._lock:
            self._mode = str(mode)
            self._noise_rgb_std = float(noise_rgb_std)
            self._noise_depth_std_m = float(noise_depth_std_m)

    def start(self) -> None:
        with self._lock:
            self._open = True
            self._idx = 0

    def read(self, timeout_s: float = 1.0) -> Optional[RGBDFrame]:
        time.sleep(1.0 / max(1.0, self._fps))
        with self._lock:
            if not self._open:
                return None
            if self._mode == "error":
                raise RuntimeError("Simulated camera read failure")
            cur = self._idx
            self._idx += 1
            mode = self._mode
            rgb_std = self._noise_rgb_std
            depth_std = self._noise_depth_std_m
            if mode == "moving":
                rgb, depth = self._render_scene(cur, moving=True)
            elif mode == "zero_depth":
                rgb, depth = self._render_scene(0, moving=False)
                depth.fill(0.0)
            else:
                rgb = self._base_rgb.copy()
                depth = self._base_depth.copy()

            if rgb_std > 0.0:
                noise = self._rng.normal(0.0, rgb_std, size=rgb.shape)
                rgb = np.clip(rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)
            if depth_std > 0.0 and mode != "zero_depth":
                mask = depth > 0.0
                dnoise = self._rng.normal(0.0, depth_std, size=depth.shape).astype(np.float32)
                depth[mask] = np.clip(depth[mask] + dnoise[mask], 0.05, 5.0)

            return RGBDFrame(
                color_rgb=rgb,
                depth_m=depth,
                K=self._K.copy(),
                frame_id=f"{cur:06d}",
                timestamp=time.monotonic(),
                index=cur,
                depth_raw=None,
                depth_scale=0.001,
                is_duplicate=False,
            )

    def close(self) -> None:
        with self._lock:
            self._open = False

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._open

    @property
    def intrinsics(self) -> Optional[np.ndarray]:
        return self._K.copy()

    @property
    def image_size(self) -> Optional[Tuple[int, int]]:
        return (self._h, self._w)

    @property
    def source_info(self) -> str:
        return f"SyntheticLive ({self._w}x{self._h}@{self._fps:.0f}fps, {self._mode})"


# =========================
# CPU Fakes for Backend / GUI Tests
# =========================


class FakeTracker2D:
    def __init__(self) -> None:
        self.init_calls = 0
        self.track_calls = 0

    def initialize(self, init_frame, init_info, **kwargs):
        self.init_calls += 1
        return [120, 140, 100, 100]

    def track_mask(self, frame):
        self.track_calls += 1
        h, w = frame.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[int(h * 0.35) : int(h * 0.65), int(w * 0.25) : int(w * 0.50)] = 1
        return mask

    def _parse_output(self, mask_np):
        ys, xs = np.where(np.asarray(mask_np) > 0)
        if xs.size == 0:
            return list(LOST_BBOX)
        x1, x2 = int(xs.min()), int(xs.max())
        y1, y2 = int(ys.min()), int(ys.max())
        return [x1, y1, max(1, x2 - x1), max(1, y2 - y1)]


class FakeObjectTrack:
    def __init__(self, name, mesh, kf_scale, fail_on_calls=None) -> None:
        self.name = name
        self.mesh = mesh
        self.kf = SimpleNamespace(measurement_noise_scale=float(kf_scale))
        self.fail_on_calls = set(fail_on_calls or [])
        self.register_calls = 0
        self.track_calls = 0
        self.fail_count = 0
        self.seen_obj_masks: List[Any] = []
        self.seen_est_iters: List[Any] = []

    def register(self, color, depth, K, mask, iteration):
        self.register_calls += 1
        pose = np.eye(4, dtype=np.float64)
        pose[:3, 3] = [0.04, -0.02, 0.58]
        return pose

    def track(self, color, depth, K, bbox_2d, iteration, frame_id, obj_mask=None, est_refine_iter=None):
        self.track_calls += 1
        self.seen_obj_masks.append(obj_mask)
        self.seen_est_iters.append(est_refine_iter)
        if self.track_calls in self.fail_on_calls:
            self.fail_count += 1
            return None
        self.fail_count = 0
        pose = np.eye(4, dtype=np.float64)
        pose[:3, 3] = [0.04 + 0.004 * self.track_calls, -0.02, 0.58]
        return pose

    def draw(self, K, img, pose, color=(0, 255, 0), label=None):
        out = img.copy()
        h, w = out.shape[:2]
        cv2.rectangle(out, (int(w * 0.25), int(h * 0.35)), (int(w * 0.50), int(h * 0.65)), color, 2)
        return out


class FakeModelPool:
    def __init__(self, fail_on_calls=None) -> None:
        self.ensure_calls = 0
        self.load_calls = 0
        self.is_loaded = False
        self.tracker_2d = FakeTracker2D()
        self.created_tracks: List[FakeObjectTrack] = []
        self._fail_on_calls = fail_on_calls

    def ensure_loaded(self, status_cb=None) -> None:
        self.ensure_calls += 1
        if self.is_loaded:
            return
        self.is_loaded = True
        self.load_calls += 1

    def create_track(self, name, mesh, kf_scale, debug_dir):
        self.ensure_loaded()
        tr = FakeObjectTrack(name, mesh, kf_scale, fail_on_calls=self._fail_on_calls)
        self.created_tracks.append(tr)
        return tr


class FakeCNOSService:
    def __init__(self, fail_segment: bool = False) -> None:
        self.prepare_calls: List[Tuple[str, Any, bool]] = []
        self.segment_calls: List[Tuple[str, float, Any]] = []
        self.fail_segment = fail_segment

    def prepare_object(self, obj_name, mesh_path, K=None, render_cfg=None, force_rerender=False, status_cb=None):
        self.prepare_calls.append((obj_name, mesh_path, force_rerender))
        return np.zeros((42, 16), dtype=np.float32)

    def prepare_object_from_mesh(self, obj_name, mesh, K=None, render_cfg=None, status_cb=None):
        self.prepare_calls.append((obj_name, "<in-memory>", False))
        return np.zeros((42, 16), dtype=np.float32)

    def segment(self, color_rgb, obj_name, conf_threshold=0.5, stability_score_thresh=None, num_max_dets=1):
        from online.cnos_service import SegmentResult, render_mask_overlay

        self.segment_calls.append((obj_name, conf_threshold, stability_score_thresh))
        if self.fail_segment:
            raise RuntimeError("Simulated CNOS segment failure")
        h, w = color_rgb.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        x1, y1, x2, y2 = int(w * 0.25), int(h * 0.35), int(w * 0.50), int(h * 0.65)
        mask[y1:y2, x1:x2] = 1
        return SegmentResult(
            mask=mask,
            overlay_rgb=render_mask_overlay(color_rgb, [mask], [0.89]),
            best_score=0.89,
            bbox_xywh=[x1, y1, x2 - x1, y2 - y1],
            num_proposals=10,
            num_matched=1,
            elapsed_ms=18.0,
        )


def patch_model_free_cpu(monkeypatch: pytest.MonkeyPatch, mesh_extents=(0.11, 0.08, 0.06)) -> SimpleNamespace:
    """Patch SAM2 prompt segmentor, Cutie propagator, and NOM reconstructor with deterministic CPU fakes."""
    from model_free import reconstructor as mf_rec
    from model_free import segmentor as mf_seg
    from model_free.types import ReconstructionResult

    tracker = SimpleNamespace(
        seen_prompts=[],
        propagate_calls=[],
        recon_calls=[],
        cleanup_calls=0,
    )

    class _FakePromptSeg:
        def __init__(self, *a, **kw) -> None:
            pass

        def segment(self, rgb, prompt):
            tracker.seen_prompts.append(prompt)
            h, w = rgb.shape[:2]
            m = np.zeros((h, w), dtype=np.uint8)
            m[int(h * 0.35) : int(h * 0.65), int(w * 0.25) : int(w * 0.50)] = 255
            return m

        def cleanup(self) -> None:
            tracker.cleanup_calls += 1

    def _fake_prop(rgbs, init_mask, tracker_obj=None, empty_cuda_cache=True, **kw):
        tracker.propagate_calls.append(len(rgbs))
        m = (np.asarray(init_mask) > 0).astype(np.uint8) * 255
        return [m.copy() for _ in rgbs]

    def _fake_recon(rgbs, depths, masks, K, cam_in_obs=None, cfg=None):
        tracker.recon_calls.append(len(rgbs))
        mesh = trimesh.creation.box(extents=mesh_extents)
        mesh.visual.vertex_colors = np.tile(np.array([[180, 140, 90, 255]], dtype=np.uint8), (len(mesh.vertices), 1))
        mesh_path = None
        save_dir = getattr(cfg, "save_dir", None) if cfg is not None else None
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            mesh_path = os.path.join(save_dir, "model.obj")
            mesh.export(mesh_path)
        poses = np.tile(np.eye(4, dtype=np.float64), (len(rgbs), 1, 1))
        for k in range(len(rgbs)):
            poses[k, 0, 3] = 0.02 * k
            poses[k, 2, 3] = -0.55
        return ReconstructionResult(
            mesh=mesh,
            mesh_path=mesh_path,
            cam_in_obs=poses,
            keyframe_indices=list(range(len(rgbs))),
            metrics={"n_verts": len(mesh.vertices), "n_faces": len(mesh.faces)},
        )

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _FakePromptSeg)
    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", _fake_prop)
    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _fake_recon)
    return tracker


# =========================
# PySide6 GUI Helpers & Opaque-Box Widget Locators
# =========================


@pytest.fixture
def qt_app():
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def pump_events(app, cond: Callable[[], Any], timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    app.processEvents()
    return bool(cond())


def launch_window(
    qt_app,
    source: FrameSource,
    config,
    *,
    initial_object: str = "",
    auto_init: bool = False,
    initial_mode: Optional[str] = None,
    initial_prompt: Optional[Any] = None,
    cnos_service=None,
    model_pool=None,
):
    from online.backend import OnlinePoseBackend
    from online.gui import OnlineMainWindow

    pool = model_pool if model_pool is not None else FakeModelPool()
    cnos = cnos_service if cnos_service is not None else FakeCNOSService()
    backend = OnlinePoseBackend(source=source, config=config, cnos_service=cnos, model_pool=pool)
    win = OnlineMainWindow(
        backend=backend,
        initial_object=initial_object,
        auto_init=auto_init,
        initial_mode=initial_mode,
        initial_prompt=initial_prompt,
    )
    win.show()
    qt_app.processEvents()
    return win, backend, pool, cnos


def close_window_safely(qt_app, win, backend=None) -> None:
    try:
        if win is not None:
            win.close()
            qt_app.processEvents()
    finally:
        if backend is not None:
            backend.stop(wait=True)
        qt_app.processEvents()


def send_wheel(app, widget, delta_y: int = 120, pos=None, *, propagate: bool = True) -> None:
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent

    if pos is None:
        local = QPointF(max(1.0, widget.width() * 0.5), max(1.0, widget.height() * 0.5))
    else:
        local = QPointF(pos)
    global_pt = QPointF(widget.mapToGlobal(local.toPoint()))

    cur = widget
    while cur is not None:
        cur_local = QPointF(cur.mapFromGlobal(global_pt.toPoint()))
        ev = QWheelEvent(
            cur_local,
            global_pt,
            QPoint(0, 0),
            QPoint(0, int(delta_y)),
            Qt.NoButton,
            Qt.NoModifier,
            Qt.NoScrollPhase,
            False,
        )
        app.sendEvent(cur, ev)
        if not propagate or ev.isAccepted():
            break
        cur = cur.parentWidget()
    app.processEvents()


def send_mouse_click_on_image(app, video_label, ix: float, iy: float, *, right_button: bool = False) -> None:
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    wx, wy = video_label.image_to_widget_xy(ix, iy)
    pt = QPointF(wx, wy)
    gpt = QPointF(video_label.mapToGlobal(pt.toPoint()))
    btn = Qt.RightButton if right_button else Qt.LeftButton
    press = QMouseEvent(QMouseEvent.Type.MouseButtonPress, pt, gpt, btn, btn, Qt.NoModifier)
    release = QMouseEvent(QMouseEvent.Type.MouseButtonRelease, pt, gpt, btn, Qt.NoButton, Qt.NoModifier)
    app.sendEvent(video_label, press)
    app.sendEvent(video_label, release)
    app.processEvents()


def send_mouse_drag_on_image(
    app,
    video_label,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> None:
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QMouseEvent

    wx1, wy1 = video_label.image_to_widget_xy(x1, y1)
    wx2, wy2 = video_label.image_to_widget_xy(x2, y2)
    p1 = QPointF(wx1, wy1)
    p2 = QPointF(wx2, wy2)
    gp1 = QPointF(video_label.mapToGlobal(p1.toPoint()))
    gp2 = QPointF(video_label.mapToGlobal(p2.toPoint()))
    app.sendEvent(
        video_label,
        QMouseEvent(QMouseEvent.Type.MouseButtonPress, p1, gp1, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier),
    )
    app.sendEvent(
        video_label,
        QMouseEvent(QMouseEvent.Type.MouseMove, p2, gp2, Qt.NoButton, Qt.LeftButton, Qt.NoModifier),
    )
    app.sendEvent(
        video_label,
        QMouseEvent(QMouseEvent.Type.MouseButtonRelease, p2, gp2, Qt.LeftButton, Qt.NoButton, Qt.NoModifier),
    )
    app.processEvents()


def get_all_live_param_spinboxes(win) -> List[Tuple[str, Any]]:
    names = [
        "spn_est_iter",
        "spn_track_iter",
        "spn_kf_scale",
        "spn_conf_thresh",
        "spn_stab_thresh",
        "spn_tpl_radius",
        "spn_onboard_frames",
        "spn_nom_steps",
    ]
    out = []
    for n in names:
        assert hasattr(win, n), f"Missing preserved spinbox attribute {n!r} on OnlineMainWindow"
        out.append((n, getattr(win, n)))
    return out


def find_3d_preview_widget(win):
    """Locate the R3.1 embedded 3D onboarding preview widget via opaque-box Qt inspection."""
    from PySide6.QtWidgets import (
        QAbstractButton,
        QComboBox,
        QFrame,
        QGroupBox,
        QLabel,
        QLineEdit,
        QScrollArea,
        QSplitter,
        QTextEdit,
        QWidget,
    )

    keywords = ("3d", "preview", "onboard", "mesh", "reconstruct", "预览", "重建")

    def _matches_preview_meta(w) -> bool:
        meta = " ".join(
            [
                w.objectName() or "",
                w.toolTip() or "",
                w.accessibleName() or "",
                type(w).__name__,
            ]
        ).lower()
        return any(k in meta for k in keywords)

    def _has_matching_child_canvas(w) -> bool:
        if type(w) not in (QWidget, QFrame):
            return False
        for c in w.findChildren(QWidget):
            if c is w or isinstance(c, (QLabel, QAbstractButton)):
                continue
            if _matches_preview_meta(c) or type(c) not in (QWidget, QFrame):
                return True
        return False

    def _depth(w) -> int:
        d = 0
        p = w.parentWidget()
        while p is not None:
            d += 1
            p = p.parentWidget()
        return d

    candidate_attrs = (
        "preview_3d",
        "preview3d",
        "preview_widget",
        "onboarding_preview",
        "onboarding_3d_widget",
        "onboarding_3d_view",
        "mesh_preview",
        "view_3d",
        "preview_3d_widget",
    )
    for attr in candidate_attrs:
        w = getattr(win, attr, None)
        if isinstance(w, QWidget):
            if _has_matching_child_canvas(w):
                inner = [
                    c
                    for c in w.findChildren(QWidget)
                    if c is not w
                    and not isinstance(c, (QLabel, QAbstractButton, QComboBox, QLineEdit, QTextEdit, QGroupBox))
                    and (_matches_preview_meta(c) or type(c) not in (QWidget, QFrame))
                ]
                if inner:
                    inner.sort(key=lambda c: (type(c) not in (QWidget, QFrame), _depth(c)), reverse=True)
                    return inner[0]
            return w

    anchor_widgets = [
        w
        for w in (getattr(win, a, None) for a in ("video_label", "aux_label", "log_text"))
        if isinstance(w, QWidget)
    ]
    excluded = {
        getattr(win, a, None)
        for a in ("video_label", "aux_label", "log_text", "replay_widget", "mf_group", "mb_controls_widget")
    }

    matches = []
    for w in win.findChildren(QWidget):
        if w in excluded:
            continue
        if any(w.isAncestorOf(anc) for anc in anchor_widgets):
            continue
        if isinstance(w, (QAbstractButton, QComboBox, QLineEdit, QTextEdit, QGroupBox, QScrollArea, QSplitter)):
            continue
        if isinstance(w, QLabel) and not any(k in (w.objectName() or "").lower() for k in ("3d", "preview")):
            continue
        if _matches_preview_meta(w) and (w.minimumWidth() >= 80 or w.width() >= 80):
            matches.append(w)

    leaf_matches = [
        w
        for w in matches
        if not any(c is not w and w.isAncestorOf(c) for c in matches) and not _has_matching_child_canvas(w)
    ]
    pool = leaf_matches if leaf_matches else matches
    if pool:
        pool.sort(key=lambda c: (type(c) not in (QWidget, QFrame, QLabel), _depth(c)), reverse=True)
        return pool[0]

    raise AssertionError(
        "R3.1 failed: Embedded 3D onboarding preview widget not found in OnlineMainWindow "
        "(checked common preview attributes and Qt child widgets matching 3D/preview/onboarding metadata)."
    )


def find_cad_name_and_save_widgets(win):
    """Locate R3.3 CAD name QLineEdit and Save CAD QPushButton via opaque-box Qt traversal."""
    from PySide6.QtWidgets import QAbstractSpinBox, QComboBox, QLineEdit, QPushButton

    name_edit = None
    for attr in (
        "txt_cad_name",
        "edit_cad_name",
        "edt_cad_name",
        "cad_name_edit",
        "cad_name_input",
        "inp_cad_name",
        "le_cad_name",
        "cad_name",
        "txt_save_name",
        "edit_save_name",
    ):
        cand = getattr(win, attr, None)
        if isinstance(cand, QLineEdit):
            name_edit = cand
            break

    save_btn = None
    for attr in (
        "btn_save_cad",
        "btn_mf_save_cad",
        "btn_export_cad",
        "btn_save_mesh",
        "btn_save_object",
        "btn_mf_save_obj",
        "btn_cad_save",
    ):
        cand = getattr(win, attr, None)
        if isinstance(cand, QPushButton):
            save_btn = cand
            break

    # Fallback: opaque-box Qt child search inside mf_group then whole window
    mf_group = getattr(win, "mf_group", None)
    containers = [mf_group, win] if mf_group is not None else [win]
    if name_edit is None:
        # First pass: prefer explicit CAD/name/object/mesh metadata, skipping spinbox/combo internal QLineEdits
        for root in containers:
            for le in root.findChildren(QLineEdit):
                if isinstance(le.parentWidget(), (QAbstractSpinBox, QComboBox)):
                    continue
                meta = " ".join(
                    [
                        le.objectName() or "",
                        le.placeholderText() or "",
                        le.toolTip() or "",
                        le.accessibleName() or "",
                    ]
                ).lower()
                if any(k in meta for k in ("cad", "name", "object", "mesh", "名称", "命名", "物体")):
                    name_edit = le
                    break
            if name_edit is not None:
                break

        # Second pass: bare mf_group fallback (still skipping spinbox/combo internal QLineEdits)
        if name_edit is None and mf_group is not None:
            for le in mf_group.findChildren(QLineEdit):
                if isinstance(le.parentWidget(), (QAbstractSpinBox, QComboBox)):
                    continue
                name_edit = le
                break

    if save_btn is None:
        for root in containers:
            for btn in root.findChildren(QPushButton):
                meta = " ".join(
                    [
                        btn.objectName() or "",
                        btn.text() or "",
                        btn.toolTip() or "",
                        btn.accessibleName() or "",
                    ]
                ).lower()
                if any(k in meta for k in ("save", "export", "保存", "导出")) and not any(
                    bad in meta for bad in ("clear", "reset", "load", "refresh", "清空", "重置", "加载", "刷新")
                ):
                    save_btn = btn
                    break
            if save_btn is not None:
                break

    assert name_edit is not None, (
        "R3.3 failed: CAD name input (QLineEdit) not found in OnlineMainWindow / mf_group."
    )
    assert save_btn is not None, (
        "R3.3 failed: Save CAD button (QPushButton) not found in OnlineMainWindow / mf_group."
    )
    return name_edit, save_btn


def pixmap_active_area_ratio(label) -> float:
    pix = label.pixmap()
    if pix is None or pix.isNull():
        return 0.0
    if label.hasScaledContents():
        return 0.0
    lw, lh = label.width(), label.height()
    pw, ph = pix.width(), pix.height()
    if lw <= 0 or lh <= 0 or pw <= 0 or ph <= 0:
        return 0.0
    scale = min(1.0, float(lw) / float(pw), float(lh) / float(ph))
    drawn_w = float(pw) * scale
    drawn_h = float(ph) * scale
    return (drawn_w * drawn_h) / float(lw * lh)


def is_widget_visible_in_window_viewport(win, widget, *, min_visible_height: int = 60) -> bool:
    from PySide6.QtCore import QPoint, QRect
    from PySide6.QtWidgets import QScrollArea

    if not widget.isVisibleTo(win):
        return False
    if widget.width() <= 0 or widget.height() <= 0:
        return False

    top_left_in_win = widget.mapTo(win, QPoint(0, 0))
    rect_in_win = QRect(top_left_in_win, widget.size())
    vis_rect = rect_in_win.intersected(win.rect())
    if vis_rect.height() < min_visible_height or vis_rect.width() <= 40:
        return False

    # Also verify not clipped out by any ancestor QScrollArea viewport
    p = widget.parentWidget()
    while p is not None and p is not win:
        if isinstance(p, QScrollArea):
            vp = p.viewport()
            tl_vp = widget.mapTo(vp, QPoint(0, 0))
            rect_vp = QRect(tl_vp, widget.size())
            vis_vp = rect_vp.intersected(vp.rect())
            if vis_vp.height() < min_visible_height or vis_vp.width() <= 40:
                return False
        p = p.parentWidget()
    return True
