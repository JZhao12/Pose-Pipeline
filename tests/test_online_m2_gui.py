"""Milestone M2 GUI 确定性离屏单元测试（覆盖 F2/F3/F5/F8/F9/F10）。"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(ROOT_DIR, "src")
TESTS_DIR = os.path.dirname(os.path.abspath(__file__))

for p in (SRC_DIR, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QPointF, QRect, Qt
from PySide6.QtGui import QMouseEvent, QWheelEvent
from PySide6.QtWidgets import QApplication, QGroupBox, QScrollArea

from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
from online.camera import OfflineReplaySource
from online.gui import OnlineMainWindow
from online.preview3d import OnboardingPreview3DWidget
from online.theme import (
    DARK_ENGINEERING_QSS,
    GuardedComboBox,
    GuardedDoubleSpinBox,
    GuardedSpinBox,
    install_wheel_guard,
)


@pytest.fixture(scope="module")
def qt_app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_replay(seq_dir: Path, num_frames: int = 5, with_mask: bool = True, size=(480, 640)) -> Path:
    h, w = size
    (seq_dir / "rgb").mkdir(parents=True, exist_ok=True)
    (seq_dir / "depth").mkdir(parents=True, exist_ok=True)
    if with_mask:
        (seq_dir / "masks").mkdir(parents=True, exist_ok=True)
    K = np.array([[500.0, 0.0, w * 0.5], [0.0, 500.0, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    np.savetxt(seq_dir / "cam_K.txt", K)
    (seq_dir / "depth_scale.txt").write_text("0.001\n", encoding="utf-8")
    for i in range(num_frames):
        rgb = np.full((h, w, 3), (35 + i * 10, 80, 120), dtype=np.uint8)
        cv2.rectangle(rgb, (w // 4, h // 4), (3 * w // 4, 3 * h // 4), (210, 140, 60), -1)
        cv2.imwrite(str(seq_dir / "rgb" / f"{i:06d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        depth_mm = np.full((h, w), 650, dtype=np.uint16)
        cv2.imwrite(str(seq_dir / "depth" / f"{i:06d}.png"), depth_mm)
        if with_mask:
            mask = np.zeros((h, w), dtype=np.uint8)
            mask[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 255
            cv2.imwrite(str(seq_dir / "masks" / f"{i:06d}.png"), mask)
    return seq_dir


def _pump(app, cond, timeout_s: float = 5.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.015)
    return bool(cond())


def _pixmap_active_area_ratio(label) -> float:
    pix = label.pixmap()
    if pix is None or pix.isNull() or label.hasScaledContents():
        return 0.0
    lw, lh = label.width(), label.height()
    pw, ph = pix.width(), pix.height()
    if lw <= 0 or lh <= 0 or pw <= 0 or ph <= 0:
        return 0.0
    scale = min(1.0, float(lw) / float(pw), float(lh) / float(ph))
    return (float(pw) * scale * float(ph) * scale) / float(lw * lh)


def _send_wheel(app, widget, delta_y: int) -> None:
    local = QPointF(max(1.0, widget.width() * 0.5), max(1.0, widget.height() * 0.5))
    gpt = QPointF(widget.mapToGlobal(local.toPoint()))
    cur = widget
    while cur is not None:
        cur_local = QPointF(cur.mapFromGlobal(gpt.toPoint()))
        ev = QWheelEvent(
            cur_local,
            gpt,
            QPoint(0, 0),
            QPoint(0, int(delta_y)),
            Qt.NoButton,
            Qt.NoModifier,
            Qt.NoScrollPhase,
            False,
        )
        app.sendEvent(cur, ev)
        if ev.isAccepted():
            break
        cur = cur.parentWidget()
    app.processEvents()


class _FakeCNOS:
    def prepare_object(self, *a, **kw):
        return None

    def segment(self, rgb, *a, **kw):
        h, w = rgb.shape[:2]
        m = np.zeros((h, w), dtype=bool)
        m[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = True
        return SimpleNamespace(mask=m, best_score=0.9)


class _FakeTracker2D:
    def initialize(self, *a, **kw):
        return [160, 160, 320, 320]

    def track(self, rgb, *a, **kw):
        h, w = rgb.shape[:2]
        m = np.zeros((h, w), dtype=bool)
        m[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = True
        return m, [160, 160, 320, 320]

    def track_mask(self, rgb, *a, **kw):
        h, w = rgb.shape[:2]
        m = np.zeros((h, w), dtype=np.uint8)
        m[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = 1
        return m

    def _parse_output(self, mask):
        ys, xs = np.where(np.asarray(mask) > 0)
        if len(xs) == 0:
            return [-1, -1, 0, 0]
        return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min()), int(ys.max() - ys.min())]

    def reset(self):
        return None


class _FakePool:
    def __init__(self):
        self.scorer = object()
        self.refiner = object()
        self.glctx = object()
        self.tracker_2d = _FakeTracker2D()
        self.is_loaded = True

    def ensure_loaded(self, *a, **kw):
        return None

    def ensure_tracker_2d(self, *a, **kw):
        return self.tracker_2d

    def create_track(self, *a, **kw):
        class _Tr:
            def register(self, *ia, **ikw):
                return np.eye(4, dtype=np.float64)

            def init(self, *ia, **ikw):
                return np.eye(4, dtype=np.float64)

            def track(self, *ta, **tkw):
                return np.eye(4, dtype=np.float64)

            def draw(self, K, rgb, pose, *a, **kw):
                return rgb

            def reset(self):
                return None

        return _Tr()


# -----------------------------------------------------------------------------
# F5: OnboardingPreview3DWidget
# -----------------------------------------------------------------------------


def test_preview3d_empty_version_dedup_points_mesh_and_interaction(qt_app):
    w = OnboardingPreview3DWidget()
    w.resize(360, 260)
    w.show()
    qt_app.processEvents()

    # Empty state & idempotent clear
    img_empty = w.grab().toImage()
    assert not img_empty.isNull()
    renders0 = w._render_count
    w.clear()
    qt_app.processEvents()
    assert w._render_count == renders0

    # Zero / non-finite points should not crash
    bad_snap = {
        "version": 1,
        "points_xyz": np.array([[np.nan, 0.0, 0.0], [np.inf, 1.0, 2.0]], dtype=np.float32),
        "colors_rgb": np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8),
        "cam_poses": np.zeros((0, 4, 4), dtype=np.float32),
        "collected_count": 1,
        "target_count": 10,
        "motion_status": "stationary",
    }
    w.set_preview_snapshot(bad_snap)
    qt_app.processEvents()
    assert not w.grab().toImage().isNull()

    # Point cloud + cam_poses + duplicate version dedup
    pts = np.random.RandomState(0).uniform(-0.08, 0.08, size=(200, 3)).astype(np.float32)
    cols = np.full((200, 3), (80, 200, 240), dtype=np.uint8)
    poses = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))
    poses[1, :3, 3] = [0.05, 0.0, -0.35]
    poses[2, :3, 3] = [0.10, -0.04, -0.35]
    snap_pts = {
        "version": 2,
        "points_xyz": pts,
        "colors_rgb": cols,
        "cam_poses": poses,
        "collected_count": 3,
        "target_count": 10,
        "motion_status": "captured",
    }
    w.set_preview_snapshot(snap_pts)
    qt_app.processEvents()
    img_pts = w.grab().toImage()
    assert img_pts != img_empty
    renders_after_v2 = w._render_count

    # Duplicate version short-circuits with zero re-render
    w.set_preview_snapshot(snap_pts)
    qt_app.processEvents()
    assert w._render_count == renders_after_v2

    # Post-NOM mesh without vertex colors, then with vertex colors
    verts = np.array(
        [
            [-0.05, -0.05, -0.05],
            [0.05, -0.05, -0.05],
            [0.05, 0.05, -0.05],
            [-0.05, 0.05, -0.05],
            [0.0, 0.0, 0.08],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], dtype=np.int32)
    w.set_preview_snapshot(
        {
            "version": 3,
            "points_xyz": pts,
            "colors_rgb": cols,
            "cam_poses": poses,
            "mesh_vertices": verts,
            "mesh_faces": faces,
            "mesh_vertex_colors": None,
            "collected_count": 3,
            "target_count": 10,
            "motion_status": "reconstructed",
        }
    )
    qt_app.processEvents()
    img_mesh = w.grab().toImage()
    assert img_mesh != img_pts

    vcols = np.full((5, 3), (230, 140, 70), dtype=np.uint8)
    w.set_preview_snapshot(
        {
            "version": 4,
            "points_xyz": pts,
            "colors_rgb": cols,
            "cam_poses": poses,
            "mesh_vertices": verts,
            "mesh_faces": faces,
            "mesh_vertex_colors": vcols,
            "collected_count": 3,
            "target_count": 10,
            "motion_status": "reconstructed",
        }
    )
    qt_app.processEvents()
    img_mesh_col = w.grab().toImage()
    assert img_mesh_col != img_mesh

    # Orbit drag + zoom wheel + reset_view
    p1 = QPointF(w.width() * 0.3, w.height() * 0.5)
    p2 = QPointF(w.width() * 0.7, w.height() * 0.25)
    gp1 = QPointF(w.mapToGlobal(p1.toPoint()))
    gp2 = QPointF(w.mapToGlobal(p2.toPoint()))
    qt_app.sendEvent(w, QMouseEvent(QMouseEvent.Type.MouseButtonPress, p1, gp1, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
    qt_app.sendEvent(w, QMouseEvent(QMouseEvent.Type.MouseMove, p2, gp2, Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
    qt_app.sendEvent(w, QMouseEvent(QMouseEvent.Type.MouseButtonRelease, p2, gp2, Qt.LeftButton, Qt.NoButton, Qt.NoModifier))
    _send_wheel(qt_app, w, 240)
    assert w.grab().toImage() != img_mesh_col
    assert 0.2 <= w._zoom <= 8.0

    for _ in range(25):
        _send_wheel(qt_app, w, -240)
    assert w._zoom >= 0.2
    w.reset_view()
    qt_app.processEvents()
    assert abs(w._zoom - 1.0) < 1e-6
    assert abs(w._yaw_deg - 35.0) < 1e-6
    w.close()


# -----------------------------------------------------------------------------
# F9 & F10: Theme QSS + Wheel Guard
# -----------------------------------------------------------------------------


def test_theme_qss_and_wheel_guard_unit(qt_app):
    assert len(DARK_ENGINEERING_QSS.strip()) > 500
    assert "QPushButton" in DARK_ENGINEERING_QSS and "QGroupBox" in DARK_ENGINEERING_QSS

    spn = GuardedSpinBox()
    dspn = GuardedDoubleSpinBox()
    cmb = GuardedComboBox()
    spn.setRange(1, 50)
    spn.setValue(10)
    dspn.setRange(0.0, 10.0)
    dspn.setSingleStep(0.5)
    dspn.setValue(2.0)
    cmb.addItems(["A", "B", "C"])
    install_wheel_guard(spn)
    install_wheel_guard(dspn)
    install_wheel_guard(cmb)

    for w in (spn, dspn, cmb):
        assert w.focusPolicy() == Qt.StrongFocus
        w.show()
        w.clearFocus()
    qt_app.processEvents()

    # Unfocused wheel on spinbox, lineEdit, and combo must not mutate
    _send_wheel(qt_app, spn, 120)
    _send_wheel(qt_app, spn.lineEdit(), -240)
    _send_wheel(qt_app, dspn, 120)
    _send_wheel(qt_app, dspn.lineEdit(), 120)
    _send_wheel(qt_app, cmb, 120)
    assert spn.value() == 10
    assert abs(dspn.value() - 2.0) < 1e-6
    assert cmb.currentIndex() == 0

    # Explicit focus + stepUp/stepDown still works
    spn.setFocus()
    qt_app.processEvents()
    spn.stepUp()
    assert spn.value() == 11
    spn.stepDown()
    assert spn.value() == 10
    spn.close()
    dspn.close()
    cmb.close()


# -----------------------------------------------------------------------------
# F3, F8, F10: Layout 4:3 Fit, Log Viewport Visibility, Prompt Default, CAD UI
# -----------------------------------------------------------------------------


def test_layout_4_3_fit_log_visibility_prompt_default_and_cad_ui(tmp_path, qt_app, monkeypatch):
    import model_free.reconstructor as mf_rec
    import model_free.segmentor as mf_seg
    import trimesh
    from model_free.types import PromptSpec, ReconstructionResult

    class _FakeSeg:
        def __init__(self, *a, **kw):
            pass

        def segment(self, rgb, prompt):
            h, w = rgb.shape[:2]
            m = np.zeros((h, w), dtype=bool)
            m[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = True
            return m

        def cleanup(self):
            pass

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _FakeSeg)
    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", lambda rgb, mask, **kw: [mask.copy() for _ in rgb])
    monkeypatch.setattr(
        mf_rec,
        "reconstruct_object_mesh",
        lambda rgbs, depths, masks, K, **kw: ReconstructionResult(
            mesh=trimesh.creation.box(extents=[0.1, 0.08, 0.06]),
            mesh_path=None,
            cam_in_obs=np.tile(np.eye(4), (len(rgbs), 1, 1)),
            keyframe_indices=list(range(len(rgbs))),
            metrics={},
        ),
    )

    seq_dir = _make_replay(tmp_path / "seq", num_frames=5, with_mask=True, size=(480, 640))
    obj_dir = tmp_path / "objects"
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache"), auto_resume_replay_on_track=False)
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOS(), model_pool=_FakePool())
    win = OnlineMainWindow(backend=backend, initial_mode="model-free")
    win.show()
    try:
        assert _pump(qt_app, lambda: backend.state == OnlineState.IDLE)
        assert win.prompt_mode_combo.currentData() == "points"
        assert win.video_label._prompt_mode == "points"
        assert win.prompt_mode_combo.findData("bbox") >= 0

        # Switch aux to depth so aux_label receives a pixmap too
        win.aux_mode_combo.setCurrentIndex(win.aux_mode_combo.findData("depth"))
        assert _pump(
            qt_app,
            lambda: win.video_label.pixmap() is not None
            and not win.video_label.pixmap().isNull()
            and win.aux_label.pixmap() is not None
            and not win.aux_label.pixmap().isNull(),
        )

        # Verify 4:3 view compactness at default (1380x860) and smaller (1180x720)
        for sz in ((1380, 860), (1180, 720)):
            win.resize(*sz)
            qt_app.processEvents()
            assert _pixmap_active_area_ratio(win.video_label) >= 0.85
            assert _pixmap_active_area_ratio(win.aux_label) >= 0.85

            # log_text is NOT inside a QScrollArea and is directly visible in viewport
            p = win.log_text.parentWidget()
            while p is not None and p is not win:
                assert not isinstance(p, QScrollArea)
                p = p.parentWidget()
            tl = win.log_text.mapTo(win, QPoint(0, 0))
            vis = QRect(tl, win.log_text.size()).intersected(win.rect())
            assert vis.height() >= 100

        # Direct video_label.resize(...) must not be overwritten by processEvents()
        win.video_label.resize(1200, 300)
        qt_app.processEvents()
        assert win.video_label.width() == 1200 and win.video_label.height() == 300

        # Reconstruct & test CAD UI (invalid name logs error, valid name exports + refreshes obj_combo)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 480.0, 360.0)))
        assert _pump(qt_app, lambda: backend.state == OnlineState.SEGMENTED)
        win.on_mf_start_onboarding()
        for _ in range(2):
            backend.step_replay()
            time.sleep(0.03)
            win.on_mf_collect_frame()
        win.on_mf_finish_reconstruct()
        assert _pump(
            qt_app,
            lambda: backend.state == OnlineState.RECONSTRUCTED and win.btn_save_cad.isEnabled(),
            timeout_s=8.0,
        )

        win.edt_cad_name.setText("../invalid_escape")
        win.btn_save_cad.click()
        qt_app.processEvents()
        assert "[ERROR]" in win.log_text.toPlainText()

        win.edt_cad_name.setText("m2_unit_part")
        win.btn_save_cad.click()
        assert _pump(qt_app, lambda: (obj_dir / "m2_unit_part" / "mesh" / "mesh.obj").is_file())
        items = [win.obj_combo.itemText(i) for i in range(win.obj_combo.count())]
        assert "m2_unit_part" in items

        # Start Tracking from RECONSTRUCTED keeps Save CAD enabled too
        win.btn_mf_start_track.click()
        assert _pump(
            qt_app,
            lambda: backend.state == OnlineState.TRACKING and win.btn_save_cad.isEnabled(),
            timeout_s=8.0,
        )
    finally:
        win.close()
        qt_app.processEvents()


# -----------------------------------------------------------------------------
# F2: Py_None Refcount Guard & Cross-Thread Queue Drain
# -----------------------------------------------------------------------------


def test_py_none_refcount_guard_and_queue_drain_unit(tmp_path):
    seq_dir = _make_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    script = f"""
import os, sys, threading, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["PYOPENGL_PLATFORM"] = "egl"
sys.path.insert(0, {SRC_DIR!r})

from PySide6.QtWidgets import QApplication
from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState, TrackingTelemetry
from online.camera import OfflineReplaySource
from online.gui import OnlineMainWindow

class _CNOS:
    pass
class _Pool:
    pass

app = QApplication([])
src = OfflineReplaySource({str(seq_dir)!r}, fps=30.0, loop=True, realtime_pace=False, start_paused=True)
cfg = OnlineConfig(objects_dir={str(tmp_path / "objs")!r}, cache_dir={str(tmp_path / "cache")!r})
backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=_CNOS(), model_pool=_Pool())
win = OnlineMainWindow(backend=backend, initial_mode="model-free")
win.show()

t0 = time.monotonic()
while backend.state != OnlineState.IDLE and time.monotonic() - t0 < 5.0:
    app.processEvents()
    time.sleep(0.015)
assert backend.state == OnlineState.IDLE

ref_before = sys.getrefcount(None)

def worker_burst():
    for i in range(500):
        backend._on_telemetry(TrackingTelemetry(state=OnlineState.IDLE, mode="model-free", frame_index=i % 4, total_frames=4))
        if i % 50 == 0:
            backend._on_status(f"worker_status_{{i}}")

th = threading.Thread(target=worker_burst, daemon=True)
th.start()
th.join(timeout=5.0)

for i in range(2000):
    if backend._on_telemetry:
        backend._on_telemetry(TrackingTelemetry(state=OnlineState.IDLE, mode="model-free", frame_index=i % 4, total_frames=4))
    if i % 25 == 0:
        app.processEvents()
        time.sleep(0.002)
app.processEvents()

ref_after = sys.getrefcount(None)
drop = ref_before - ref_after
assert drop < 100, f"Py_None refcount dropped too much: {{ref_before}} -> {{ref_after}}"
assert "worker_status_" in win.log_text.toPlainText()

win.close()
app.processEvents()
assert backend.state == OnlineState.STOPPED
assert not src.is_open
print("M2_PY_NONE_AND_QUEUE_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT_DIR,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert proc.returncode == 0 and "M2_PY_NONE_AND_QUEUE_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "none_dealloc" not in proc.stderr


# -----------------------------------------------------------------------------
# M2 Iteration 2 Regressions (SignalEmit 5k+ GC, 10k-Mesh Drag, OOB/Malformed, Layout)
# -----------------------------------------------------------------------------


def test_long_telemetry_and_bounded_status_drain_subprocess(tmp_path):
    """5,500+ telemetry ticks + gc.collect() + >128 status bursts + _signals.error hook must exit 0."""
    seq_dir = _make_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    script = f"""
import gc, os, sys, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["PYOPENGL_PLATFORM"] = "egl"
sys.path.insert(0, {SRC_DIR!r})

from PySide6.QtWidgets import QApplication
from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState, TrackingTelemetry
from online.camera import OfflineReplaySource
from online.gui import OnlineMainWindow

class _CNOS:
    pass
class _Pool:
    pass

app = QApplication([])
src = OfflineReplaySource({str(seq_dir)!r}, fps=30.0, loop=True, realtime_pace=False, start_paused=True)
cfg = OnlineConfig(objects_dir={str(tmp_path / "objs")!r}, cache_dir={str(tmp_path / "cache")!r})
backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=_CNOS(), model_pool=_Pool())
win = OnlineMainWindow(backend=backend, initial_mode="model-free")
win.show()

t0 = time.monotonic()
while backend.state != OnlineState.IDLE and time.monotonic() - t0 < 5.0:
    app.processEvents()
    time.sleep(0.015)
assert backend.state == OnlineState.IDLE

# Verify test_online_gpu.py signal disconnect/connect contract on pure-Python _UISignals
seen_errs = []
orig_err = win._append_error
def capture_err(msg):
    seen_errs.append(msg)
    orig_err(msg)
win._signals.error.disconnect()
win._signals.error.connect(capture_err)

# Verify bounded per-tick status drain (300 queued -> first tick drains <= 128)
for i in range(300):
    win._enqueue_status(f"burst_{{i}}")
win._drain_frames()
assert win._status_q.qsize() >= 172, f"expected bounded drain, remaining={{win._status_q.qsize()}}"
for _ in range(3):
    win._drain_frames()
assert win._status_q.qsize() == 0

win._enqueue_error("hook_err_probe")
win._drain_frames()
assert seen_errs == ["hook_err_probe"]

ref_before = sys.getrefcount(None)
for i in range(5500):
    win._enqueue_telemetry(
        TrackingTelemetry(
            state=OnlineState.IDLE,
            mode="model-free",
            frame_index=i % 4,
            total_frames=4,
            camera_fps=30.0,
        )
    )
    win._enqueue_status(f"tick_{{i}}")
    win._drain_frames()
    if i % 1000 == 0:
        gc.collect()

ref_after = sys.getrefcount(None)
assert (ref_before - ref_after) < 100, f"Py_None refcount dropped: {{ref_before}} -> {{ref_after}}"

win.close()
app.processEvents()
gc.collect()
assert backend.state == OnlineState.STOPPED
print("M2_ITER2_5K_TELEMETRY_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT_DIR,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0 and "M2_ITER2_5K_TELEMETRY_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "free(): invalid pointer" not in proc.stderr
    assert "none_dealloc" not in proc.stderr


def test_preview3d_10k_mesh_20_drag_grab_no_py_none_crash_subprocess(tmp_path):
    """20 consecutive drag+grab repaints of a 10k-triangle mesh inside OnlineMainWindow must not drop Py_None or crash."""
    seq_dir = _make_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    script = f"""
import os, sys, time
import numpy as np
import trimesh
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["PYOPENGL_PLATFORM"] = "egl"
sys.path.insert(0, {SRC_DIR!r})

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication
from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
from online.camera import OfflineReplaySource
from online.gui import OnlineMainWindow

class _CNOS:
    pass
class _Pool:
    pass

app = QApplication([])
src = OfflineReplaySource({str(seq_dir)!r}, fps=30.0, loop=True, realtime_pace=False, start_paused=True)
cfg = OnlineConfig(objects_dir={str(tmp_path / "objs")!r}, cache_dir={str(tmp_path / "cache")!r})
backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=_CNOS(), model_pool=_Pool())
win = OnlineMainWindow(backend=backend, initial_mode="model-free")
win.show()

t0 = time.monotonic()
while backend.state != OnlineState.IDLE and time.monotonic() - t0 < 5.0:
    app.processEvents()
    time.sleep(0.015)

# Build ~20k-face icosphere -> capped to 5,000 faces in preview3d
sphere = trimesh.creation.icosphere(subdivisions=5, radius=0.09)
verts = np.asarray(sphere.vertices, dtype=np.float32)
faces = np.asarray(sphere.faces, dtype=np.int32)[:10000]
vcols = np.full((len(verts), 3), (90, 185, 235), dtype=np.uint8)
assert len(faces) == 10000

win.preview_3d.set_preview_snapshot({{
    "version": 1,
    "mesh_vertices": verts,
    "mesh_faces": faces,
    "mesh_vertex_colors": vcols,
    "collected_count": 5,
    "target_count": 20,
    "motion_status": "reconstructed",
}})
img0 = win.preview_3d.grab().toImage()
assert not img0.isNull()

ref_before = sys.getrefcount(None)
w = win.preview_3d
p_start = QPointF(w.width() * 0.4, w.height() * 0.5)
app.sendEvent(w, QMouseEvent(QMouseEvent.Type.MouseButtonPress, p_start, QPointF(w.mapToGlobal(p_start.toPoint())), Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
for k in range(20):
    pk = QPointF(w.width() * 0.4 + (k + 1) * 4.0, w.height() * 0.5 - (k % 5) * 3.0)
    app.sendEvent(w, QMouseEvent(QMouseEvent.Type.MouseMove, pk, QPointF(w.mapToGlobal(pk.toPoint())), Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
    im = w.grab().toImage()
    assert not im.isNull()
p_end = QPointF(w.width() * 0.6, w.height() * 0.4)
app.sendEvent(w, QMouseEvent(QMouseEvent.Type.MouseButtonRelease, p_end, QPointF(w.mapToGlobal(p_end.toPoint())), Qt.LeftButton, Qt.NoButton, Qt.NoModifier))

ref_after = sys.getrefcount(None)
drop = ref_before - ref_after
assert drop < 100 and ref_after >= 50_000, (
    f"Py_None refcount dropped too much across 20 10k-mesh drag+grab frames: {{ref_before}} -> {{ref_after}}"
)

win.close()
app.processEvents()
print("M2_ITER2_10K_MESH_DRAG_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT_DIR,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0 and "M2_ITER2_10K_MESH_DRAG_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "none_dealloc" not in proc.stderr


def test_preview3d_oob_faces_malformed_inputs_and_odd_stride(qt_app):
    """All-OOB mesh_faces, version=None, malformed colors_rgb=(2,4), and odd scanline widths must be safe."""
    w = OnboardingPreview3DWidget()
    w.resize(141, 121)  # odd width -> bytesPerLine > w * 3
    w.show()
    qt_app.processEvents()
    img_empty = w.grab().toImage()

    # 1. All-OOB mesh_faces must NOT show green Mesh Ready badge or hide placeholder
    verts3 = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]], dtype=np.float32)
    oob_faces = np.array([[0, 1, 99], [-1, 0, 2]], dtype=np.int32)
    w.set_preview_snapshot(
        {
            "version": 1,
            "mesh_vertices": verts3,
            "mesh_faces": oob_faces,
            "collected_count": 0,
            "target_count": 10,
            "motion_status": "",
        }
    )
    qt_app.processEvents()
    img_oob = w.grab().toImage()
    has_geo, has_mesh, v_cnt, f_cnt = w._cached_geo_stats
    assert not has_mesh and not has_geo and v_cnt == 0 and f_cnt == 0
    badge_col = img_oob.pixelColor(20, 15).getRgb()[:3]
    # Must NOT be the green Mesh Ready badge (25, 135, 84)
    assert badge_col[1] <= 125 and badge_col[2] >= 120, f"unexpected badge color for all-OOB faces: {badge_col}"

    # 2. version=None and malformed shapes must never raise
    w.set_preview_snapshot(
        {
            "version": None,
            "points_xyz": np.array([[0.0, 0.0, 0.0], [0.05, 0.05, 0.05]], dtype=np.float32),
            "colors_rgb": np.zeros((2, 4), dtype=np.uint8),
            "cam_poses": np.zeros((3, 3), dtype=np.float32),
            "mesh_vertices": verts3,
            "mesh_faces": np.array([[0, 1, 2]], dtype=np.int32),
            "mesh_vertex_colors": np.zeros((2, 4), dtype=np.uint8),
            "collected_count": None,
            "target_count": "bad",
            "motion_status": None,
        }
    )
    qt_app.processEvents()
    img_odd_mesh = w.grab().toImage()
    assert not img_odd_mesh.isNull()
    assert img_odd_mesh != img_empty
    assert w._last_version == -1
    assert w._cached_geo_stats[1] is True
    w.close()


def test_default_layout_1380x860_no_clipping_in_both_modes_and_escaped_titles(tmp_path, qt_app):
    """At 1380x860, all status telemetry labels and log_text (>=140px) must fit unclipped in both modes."""
    seq_dir = _make_replay(tmp_path / "seq", num_frames=5, with_mask=True, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOS(), model_pool=_FakePool())
    win = OnlineMainWindow(backend=backend, initial_mode="model-based")
    win.resize(1380, 860)
    win.show()
    try:
        assert _pump(qt_app, lambda: backend.state == OnlineState.IDLE)

        # Verify all QGroupBox titles escape '&' as '&&' (no single '&' mnemonic underscore)
        for gb in win.findChildren(QGroupBox):
            title = gb.title()
            stripped = title.replace("&&", "")
            assert "&" not in stripped, f"Unescaped '&' mnemonic in QGroupBox title: {title!r}"

        scroll = win.findChild(QScrollArea)
        assert scroll is not None
        vp = scroll.viewport()

        status_widgets = (
            win.lbl_state,
            win.lbl_lost,
            win.lbl_fps,
            win.lbl_frame,
            win.lbl_cnos,
            win.lbl_trans,
            win.lbl_rot,
            win.lbl_bbox,
        )

        for mode in ("model-based", "model-free"):
            idx = win.mode_combo.findData(mode)
            assert idx >= 0
            win.mode_combo.setCurrentIndex(idx)
            win.resize(1380, 860)
            qt_app.processEvents()

            vp_rect = vp.rect()
            win_rect = win.rect()
            for lbl in status_widgets:
                tl_vp = lbl.mapTo(vp, QPoint(0, 0))
                r_vp = QRect(tl_vp, lbl.size())
                assert vp_rect.contains(r_vp), (
                    f"[{mode}] Status widget {lbl.objectName() or lbl.text()!r} clipped in scroll viewport: "
                    f"widget={r_vp}, viewport={vp_rect}"
                )
                tl_win = lbl.mapTo(win, QPoint(0, 0))
                assert win_rect.contains(QRect(tl_win, lbl.size()))

            log_tl = win.log_text.mapTo(win, QPoint(0, 0))
            log_vis = QRect(log_tl, win.log_text.size()).intersected(win_rect)
            assert log_vis.height() >= 140, f"[{mode}] log_text visible height {log_vis.height()} < 140"

        # Verify scrollability at 1180x720 while log_text remains >= 140px
        win.resize(1180, 720)
        qt_app.processEvents()
        log_tl_small = win.log_text.mapTo(win, QPoint(0, 0))
        log_vis_small = QRect(log_tl_small, win.log_text.size()).intersected(win.rect())
        assert log_vis_small.height() >= 140
        assert scroll.verticalScrollBar().maximum() > 0
    finally:
        win.close()
        qt_app.processEvents()


# -----------------------------------------------------------------------------
# M2 Iteration 3 Regressions (Theme Py_None Guard, _safe_int inf, int32 Clamp)
# -----------------------------------------------------------------------------


def test_guarded_theme_widgets_3000_standalone_repaints_subprocess():
    """3,000 standalone repaints of GuardedComboBox/SpinBox/DoubleSpinBox must exit 0 with Py_None >= 50,000."""
    script = f"""
import os, sys
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["PYOPENGL_PLATFORM"] = "egl"
sys.path.insert(0, {SRC_DIR!r})

from PySide6.QtWidgets import QApplication
from online.theme import GuardedComboBox, GuardedDoubleSpinBox, GuardedSpinBox

app = QApplication([])
cb = GuardedComboBox()
cb.addItems(["A", "B"])
cb.resize(160, 28)
cb.show()

sp = GuardedSpinBox()
sp.resize(160, 28)
sp.show()

dsp = GuardedDoubleSpinBox()
dsp.resize(160, 28)
dsp.show()

app.processEvents()

for _ in range(3000):
    cb.repaint()
    sp.repaint()
    dsp.repaint()

ref_after = sys.getrefcount(None)
assert ref_after >= 50_000, f"Py_None refcount dropped below floor: {{ref_after}}"
assert ref_after <= 50_200, f"Py_None refcount grew unboundedly: {{ref_after}}"
print(f"M2_ITER3_GUARDED_3K_OK:{{ref_after}}")
"""
    proc = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", script],
        cwd=ROOT_DIR,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0 and "M2_ITER3_GUARDED_3K_OK:" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    assert "none_dealloc" not in proc.stderr


def test_preview3d_safe_int_inf_and_rasterizer_int32_overflow(qt_app):
    """set_preview_snapshot(inf) must not raise OverflowError; huge/near-plane triangles must rasterize with 0 warnings."""
    import warnings

    w = OnboardingPreview3DWidget()
    w.resize(200, 200)
    w.show()
    qt_app.processEvents()

    # 1. float('inf') / float('-inf') in snapshot integer fields must not raise OverflowError
    w.set_preview_snapshot(
        {
            "version": float("inf"),
            "collected_count": float("inf"),
            "target_count": float("-inf"),
            "motion_status": "stationary",
        }
    )
    qt_app.processEvents()
    img_inf = w.grab().toImage()
    assert not img_inf.isNull()
    assert w._last_version == -1
    assert w._snapshot["collected_count"] == 0
    assert w._snapshot["target_count"] == 0

    # 2. Direct _rasterize_mesh_numpy with +/-1e12 huge triangle + NaN triangle + offscreen triangle -> 0 RuntimeWarnings
    rgb = np.zeros((200, 200, 3), dtype=np.uint8)
    vsx = np.array([-1e12, 1e12, 0.0, np.nan, 0.0, 1.0, -100.0, -50.0, -10.0], dtype=np.float32)
    vsy = np.array([-1e12, -1e12, 1e12, 0.0, np.inf, 1.0, -100.0, -50.0, -10.0], dtype=np.float32)
    vzc = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
    faces = np.array([[0, 1, 2], [3, 4, 5], [6, 7, 8]], dtype=np.int32)
    cols = np.array([[255, 0, 0], [0, 255, 0], [0, 0, 255]], dtype=np.uint8)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        OnboardingPreview3DWidget._rasterize_mesh_numpy(rgb, 200, 200, vsx, vsy, vzc, faces, cols)
    rt_warnings = [x for x in caught if issubclass(x.category, RuntimeWarning)]
    assert not rt_warnings, f"Unexpected RuntimeWarnings: {[str(x.message) for x in rt_warnings]}"
    assert tuple(int(c) for c in rgb[100, 100]) == (255, 0, 0)
    assert tuple(int(c) for c in rgb[0, 0]) == (255, 0, 0)

    # 3. End-to-end widget render with near-plane zc=0.021 huge triangle (X/Y = +/-1e6 -> sx/sy ~ +/-9e9)
    w._yaw_deg = 0.0
    w._pitch_deg = 0.0
    w._zoom = 1.0
    base_r = float(np.sqrt(3.0) * 0.5)  # radius of (+/-0.5, +/-0.5, +/-0.5)
    cam_dist = base_r * 2.6
    near_z = -cam_dist + 0.021
    # 120 vertices at (+/-0.5)^3 keep 95th-percentile radius == base_r, while +abs(near_z) keeps center == (0,0,0)
    ref_verts = np.tile(
        np.array([[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5], [-0.5, 0.5, -0.5]], dtype=np.float32),
        (40, 1),
    )
    bal_verts = np.array([[0.0, 0.0, abs(near_z)], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]], dtype=np.float32)
    near_verts = np.array(
        [[-1e6, -1e6, near_z], [1e6, -1e6, near_z], [0.0, 1e6, near_z]],
        dtype=np.float32,
    )
    verts = np.concatenate([ref_verts, bal_verts, near_verts], axis=0)
    near_idx0 = len(ref_verts) + len(bal_verts)
    bal_idx0 = len(ref_verts)
    ref_faces = [[3 * k, 3 * k + 1, 3 * k + 2] for k in range(40)]
    near_faces = np.array(
        ref_faces + [[bal_idx0, bal_idx0 + 1, bal_idx0 + 2], [near_idx0, near_idx0 + 1, near_idx0 + 2]],
        dtype=np.int32,
    )
    near_vcols = np.full((len(verts), 3), (0, 0, 255), dtype=np.uint8)
    near_vcols[near_idx0 : near_idx0 + 3] = (255, 0, 0)

    with warnings.catch_warnings(record=True) as caught_w:
        warnings.simplefilter("always", RuntimeWarning)
        w.set_preview_snapshot(
            {
                "version": 2,
                "mesh_vertices": verts,
                "mesh_faces": near_faces,
                "mesh_vertex_colors": near_vcols,
                "collected_count": 1,
                "target_count": 5,
                "motion_status": "reconstructed",
            }
        )
        qt_app.processEvents()
        img_near = w.grab().toImage()
    rt_warnings_w = [x for x in caught_w if issubclass(x.category, RuntimeWarning)]
    assert not rt_warnings_w, f"Unexpected widget RuntimeWarnings: {[str(x.message) for x in rt_warnings_w]}"

    # Confirm near-plane zc ~ 0.021 was actually exercised and projected > int32_max
    _, _, proj_fn = w._build_camera_basis(200, 200, np.zeros((0, 3), np.float32), np.zeros((0, 4, 4), np.float32), verts, near_faces)
    nsx, nsy, nzc, nok = proj_fn(near_verts)
    assert np.all(nok) and np.allclose(nzc, 0.021, atol=1e-3)
    assert np.max(np.abs(nsx)) > 1e8 and np.max(np.abs(nsy)) > 1e8

    center_px = img_near.pixelColor(100, 100).getRgb()[:3]
    # Red triangle facing camera at zc=0.021 must dominate center pixel (R > G and R > B)
    assert center_px[0] > center_px[1] and center_px[0] > center_px[2], (
        f"Expected red near-plane triangle at center, got {center_px}"
    )
    w.close()


# -----------------------------------------------------------------------------
# Issue 1 & Issue 2: Aux View Separation, HQ Params, Rollback/Redo/Reset & Space
# -----------------------------------------------------------------------------


def test_aux_view_mode_labels_none_clear_and_placeholders(tmp_path, qt_app):
    """Dynamic aux_mode_combo index-0 label, aux_rgb=None clearing, and mode/reset/object cleanup."""
    seq_dir = _make_replay(tmp_path / "seq", num_frames=4, with_mask=True, size=(480, 640))
    obj_dir = tmp_path / "objects"
    (obj_dir / "demo_box" / "mesh").mkdir(parents=True, exist_ok=True)
    import trimesh

    trimesh.creation.box(extents=[0.1, 0.08, 0.06]).export(str(obj_dir / "demo_box" / "mesh" / "mesh.obj"))

    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache"))
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOS(), model_pool=_FakePool())
    win = OnlineMainWindow(backend=backend, initial_mode="model-free")
    win.show()
    try:
        assert _pump(qt_app, lambda: backend.state == OnlineState.IDLE)

        # Index-0 label dynamically reflects model-free vs model-based
        assert win.aux_mode_combo.itemText(0) == "Initial Segmentation (SAM2)"
        assert win.aux_mode_combo.itemText(1) == "Live Cutie 2D Mask"
        assert win.aux_mode_combo.itemText(2) == "Depth Colormap (m)"
        assert "Initial Segmentation" in win.aux_label.text()

        # Render depth frame, then switch to Live Cutie before Cutie starts -> must clear stale frame!
        win.aux_mode_combo.setCurrentIndex(win.aux_mode_combo.findData(OnlinePoseBackend.AUX_MODE_DEPTH))
        assert _pump(qt_app, lambda: win.aux_label.pixmap() is not None and not win.aux_label.pixmap().isNull())
        assert win._last_aux_qimage is not None

        win.aux_mode_combo.setCurrentIndex(win.aux_mode_combo.findData(OnlinePoseBackend.AUX_MODE_CUTIE))
        qt_app.processEvents()
        assert win._last_aux_qimage is None
        assert win.aux_label.pixmap() is None or win.aux_label.pixmap().isNull()
        assert "Waiting for Live Cutie 2D Mask" in win.aux_label.text()

        # Push an aux image, then send None via _enqueue_aux_rgb(None) -> clears cached QImage & shows placeholder
        dummy_rgb = np.full((240, 320, 3), (40, 180, 90), dtype=np.uint8)
        win._enqueue_aux_rgb(dummy_rgb)
        win._drain_frames()
        assert win._last_aux_qimage is not None
        assert win.aux_label.pixmap() is not None and not win.aux_label.pixmap().isNull()

        win._enqueue_aux_rgb(None)
        win._drain_frames()
        assert win._last_aux_qimage is None
        assert win.aux_label.pixmap() is None or win.aux_label.pixmap().isNull()
        assert "Waiting for Live Cutie 2D Mask" in win.aux_label.text()

        # Populate aux + preview3d, then switch to model-based -> clears both and updates index-0 label
        win._enqueue_aux_rgb(dummy_rgb)
        win._drain_frames()
        win.preview_3d.set_preview_snapshot(
            {
                "version": 1,
                "points_xyz": np.array([[0.0, 0.0, 0.0], [0.05, 0.02, 0.01]], dtype=np.float32),
                "colors_rgb": np.full((2, 3), 200, dtype=np.uint8),
                "collected_count": 2,
                "target_count": 60,
            }
        )
        assert win._last_aux_qimage is not None

        win.mode_combo.setCurrentIndex(win.mode_combo.findData("model-based"))
        assert _pump(qt_app, lambda: backend.mode == "model-based")
        assert win.aux_mode_combo.itemText(0) == "CNOS Segmentation"
        assert win._last_aux_qimage is None
        assert win.preview_3d._snapshot is None

        # Switching to CNOS mode and loading an object also clears stale aux_label
        win.aux_mode_combo.setCurrentIndex(win.aux_mode_combo.findData(OnlinePoseBackend.AUX_MODE_CNOS))
        qt_app.processEvents()
        win._enqueue_aux_rgb(dummy_rgb)
        win._drain_frames()
        assert win._last_aux_qimage is not None

        win.obj_combo.setCurrentText("demo_box")
        win.on_initialise()
        assert _pump(qt_app, lambda: backend.state == OnlineState.READY)
        assert win._last_aux_qimage is None
        assert "Waiting for Initial Segmentation" in win.aux_label.text()
    finally:
        win.close()
        qt_app.processEvents()


def test_live_parameters_high_quality_defaults_ranges_and_wheel_guard(tmp_path, qt_app):
    """High-quality model-free parameters (Onb Frames, NOM Keyframes, NOM Steps, Mesh Res) are exposed & wheel-guarded."""
    seq_dir = _make_replay(tmp_path / "seq", num_frames=4, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOS(), model_pool=_FakePool())
    win = OnlineMainWindow(backend=backend, initial_mode="model-free")
    win.show()
    try:
        assert _pump(qt_app, lambda: backend.state == OnlineState.IDLE)

        assert (win.spn_onboard_frames.minimum(), win.spn_onboard_frames.maximum()) == (2, 300)
        assert win.spn_onboard_frames.value() == 60

        assert (win.spn_nom_keyframes.minimum(), win.spn_nom_keyframes.maximum()) == (8, 80)
        assert win.spn_nom_keyframes.value() == 36

        assert (win.spn_nom_steps.minimum(), win.spn_nom_steps.maximum()) == (50, 2000)
        assert win.spn_nom_steps.value() == 800

        assert (win.spn_mesh_res.minimum(), win.spn_mesh_res.maximum()) == (1.0, 15.0)
        assert abs(win.spn_mesh_res.value() - 3.0) < 1e-6

        # All four spinboxes must enforce StrongFocus + ignore unfocused wheel events
        for spn in (win.spn_onboard_frames, win.spn_nom_keyframes, win.spn_nom_steps, win.spn_mesh_res):
            assert spn.focusPolicy() == Qt.StrongFocus
            spn.clearFocus()
            v0 = spn.value()
            _send_wheel(qt_app, spn, 120)
            _send_wheel(qt_app, spn.lineEdit(), -120)
            assert spn.value() == v0

        # Explicit edits sync back to backend.config cleanly
        win.spn_onboard_frames.setValue(90)
        win.spn_nom_keyframes.setValue(48)
        win.spn_nom_steps.setValue(650)
        win.spn_mesh_res.setValue(4.5)
        qt_app.processEvents()

        assert backend.config.onboarding_max_frames == 90
        assert backend.config.onboarding_num_keyframes == 48
        assert backend.config.nom_steps == 650
        assert abs(backend.config.mesh_resolution - 0.0045) < 1e-6
    finally:
        win.close()
        qt_app.processEvents()


def test_model_free_onboarding_reconstructed_rollback_redo_reset_and_space_shortcut(tmp_path, qt_app, monkeypatch):
    """Full UI state machine: Pause/Resume, Space capture, Cancel Onboarding, Cancel Recon, RECONSTRUCTED, Re-Reconstruct, Add Views, Stop Pose, ERROR recovery & Reset."""
    import threading
    import model_free.reconstructor as mf_rec
    import model_free.segmentor as mf_seg
    import trimesh
    from PySide6.QtGui import QKeyEvent
    from model_free.types import PromptSpec, ReconstructionCancelledError, ReconstructionResult
    from online.backend import TrackingTelemetry

    recon_started = threading.Event()
    allow_recon_finish = threading.Event()
    recon_call_steps: list[int] = []

    class _FakeSeg:
        def __init__(self, *a, **kw):
            pass

        def segment(self, rgb, prompt):
            h, w = rgb.shape[:2]
            m = np.zeros((h, w), dtype=bool)
            m[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = True
            return m

        def cleanup(self):
            pass

    def _fake_recon(rgbs, depths, masks, K, **kw):
        cfg_arg = kw.get("cfg")
        if cfg_arg is not None and hasattr(cfg_arg, "n_step"):
            recon_call_steps.append(int(cfg_arg.n_step))
        cancel_evt = kw.get("cancel_event")
        recon_started.set()
        t0 = time.monotonic()
        while not allow_recon_finish.is_set() and (time.monotonic() - t0) < 5.0:
            if cancel_evt is not None and cancel_evt.is_set():
                raise ReconstructionCancelledError("cancelled by test")
            time.sleep(0.015)
        if cancel_evt is not None and cancel_evt.is_set():
            raise ReconstructionCancelledError("cancelled by test")
        return ReconstructionResult(
            mesh=trimesh.creation.box(extents=[0.1, 0.08, 0.06]),
            mesh_path=None,
            cam_in_obs=np.tile(np.eye(4), (len(rgbs), 1, 1)),
            keyframe_indices=list(range(len(rgbs))),
            metrics={},
        )

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _FakeSeg)
    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", lambda rgb, mask, **kw: [mask.copy() for _ in rgb])
    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _fake_recon)

    seq_dir = _make_replay(tmp_path / "seq", num_frames=8, with_mask=True, size=(480, 640))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        auto_resume_replay_on_track=False,
    )
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOS(), model_pool=_FakePool())
    win = OnlineMainWindow(backend=backend, initial_mode="model-free")
    win.show()
    try:
        assert _pump(qt_app, lambda: backend.state == OnlineState.IDLE)

        # 1. Segment -> SEGMENTED
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 160.0, 480.0, 360.0)))
        assert _pump(qt_app, lambda: backend.state == OnlineState.SEGMENTED and win.btn_mf_start_onboard.isEnabled())
        assert win.btn_mf_reset_segment.isEnabled()

        # 2. Start Onboarding -> ONBOARDING (Pause/Resume toggle + Space shortcut + Full->Add More Views + Cancel Onboarding)
        win.btn_mf_start_onboard.click()
        assert _pump(
            qt_app,
            lambda: backend.state == OnlineState.ONBOARDING
            and win.btn_mf_pause_auto.isEnabled()
            and win.btn_mf_cancel_onboard.isEnabled()
            and win.btn_mf_reset_segment.text() == "Reset All",
        )
        assert not win.btn_mf_add_views.isEnabled()

        # When ONBOARDING hits max frames (onboarding_full=True), Add More Views becomes enabled & bumps target
        win.spn_onboard_frames.setValue(2)
        qt_app.processEvents()
        backend.step_replay()
        time.sleep(0.03)
        win.btn_mf_collect_frame.click()
        assert _pump(
            qt_app,
            lambda: backend.get_telemetry().onboarding_full is True
            and win.btn_mf_add_views.isEnabled()
            and "(Full)" in win.lbl_onboarding.text(),
        )
        win.btn_mf_add_views.click()
        assert _pump(
            qt_app,
            lambda: backend.state == OnlineState.ONBOARDING
            and backend.get_telemetry().onboarding_full is False
            and win.spn_onboard_frames.value() >= 22
            and not win.btn_mf_add_views.isEnabled(),
        )
        win.spn_onboard_frames.setValue(60)
        qt_app.processEvents()

        # Toggle auto-collect off -> on -> off
        win.btn_mf_pause_auto.click()
        assert _pump(
            qt_app,
            lambda: win.btn_mf_pause_auto.text() == "Pause Auto" and "Auto ON" in win.lbl_onboarding.text(),
        )
        win.btn_mf_pause_auto.click()
        assert _pump(
            qt_app,
            lambda: win.btn_mf_pause_auto.text() == "Resume Auto" and "Paused" in win.lbl_onboarding.text(),
        )

        # Space shortcut captures frame when not focused in text input, ignored inside edt_cad_name
        count_before = backend.get_telemetry().onboarding_count
        win.edt_cad_name.setFocus()
        qt_app.processEvents()
        qt_app.sendEvent(win, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.NoModifier))
        qt_app.processEvents()
        time.sleep(0.05)
        assert backend.get_telemetry().onboarding_count == count_before

        win.btn_mf_collect_frame.setFocus()
        qt_app.processEvents()
        backend.step_replay()
        time.sleep(0.03)
        qt_app.sendEvent(win, QKeyEvent(QKeyEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.NoModifier))
        assert _pump(qt_app, lambda: backend.get_telemetry().onboarding_count == count_before + 1)

        # Cancel Onboarding -> returns to SEGMENTED
        win.btn_mf_cancel_onboard.click()
        assert _pump(
            qt_app,
            lambda: backend.state == OnlineState.SEGMENTED and win.btn_mf_start_onboard.isEnabled(),
        )

        # 3. Re-enter ONBOARDING, collect frames, test Cancel Reconstruction
        win.btn_mf_start_onboard.click()
        assert _pump(
            qt_app,
            lambda: backend.state == OnlineState.ONBOARDING and win.btn_mf_collect_frame.isEnabled(),
        )
        for _ in range(2):
            backend.step_replay()
            time.sleep(0.03)
            win.btn_mf_collect_frame.click()
        assert _pump(qt_app, lambda: backend.get_telemetry().onboarding_count >= 3)
        kept_count = backend.get_telemetry().onboarding_count

        recon_started.clear()
        allow_recon_finish.clear()
        win.btn_mf_finish_recon.click()
        assert _pump(
            qt_app,
            lambda: backend.state == OnlineState.RECONSTRUCTING
            and recon_started.is_set()
            and win.btn_mf_cancel_recon.isEnabled(),
            timeout_s=5.0,
        )
        win.btn_mf_cancel_recon.click()
        assert _pump(
            qt_app,
            lambda: backend.state == OnlineState.ONBOARDING
            and backend.get_telemetry().onboarding_count == kept_count
            and not win.btn_mf_cancel_recon.isEnabled(),
            timeout_s=5.0,
        )

        # 4. Finish & Reconstruct -> stops in RECONSTRUCTED confirmation state
        allow_recon_finish.set()
        win.btn_mf_finish_recon.click()
        assert _pump(
            qt_app,
            lambda: backend.state == OnlineState.RECONSTRUCTED
            and win.lbl_state.text() == "RECONSTRUCTED"
            and win.btn_mf_start_track.isEnabled()
            and win.btn_mf_re_reconstruct.isEnabled()
            and win.btn_mf_add_views.isEnabled()
            and win.btn_save_cad.isEnabled()
            and win.btn_mf_reset_segment.isEnabled(),
            timeout_s=8.0,
        )
        assert "Mesh Ready" in win.lbl_onboarding.text()

        # 5. Re-Reconstruct with updated NOM Steps parameter keeps frames and returns to RECONSTRUCTED
        win.spn_nom_steps.setValue(600)
        qt_app.processEvents()
        prev_calls = len(recon_call_steps)
        win.btn_mf_re_reconstruct.click()
        assert _pump(
            qt_app,
            lambda: len(recon_call_steps) > prev_calls
            and backend.state == OnlineState.RECONSTRUCTED
            and win.btn_mf_add_views.isEnabled(),
            timeout_s=8.0,
        )
        assert recon_call_steps[-1] == 600

        # 6. Add More Views keeps existing frames and returns to ONBOARDING
        win.btn_mf_add_views.click()
        assert _pump(
            qt_app,
            lambda: backend.state == OnlineState.ONBOARDING
            and backend.get_telemetry().onboarding_count == kept_count
            and win.btn_mf_finish_recon.isEnabled(),
            timeout_s=5.0,
        )
        win.btn_mf_finish_recon.click()
        assert _pump(
            qt_app,
            lambda: backend.state == OnlineState.RECONSTRUCTED and win.btn_mf_start_track.isEnabled(),
            timeout_s=8.0,
        )

        # 7. Start Tracking -> TRACKING, then Stop Pose -> returns to RECONSTRUCTED
        win.btn_mf_start_track.click()
        assert _pump(
            qt_app,
            lambda: backend.state == OnlineState.TRACKING
            and win.btn_stop_pose.isEnabled()
            and win.btn_mf_re_reconstruct.isEnabled()
            and win.btn_mf_add_views.isEnabled()
            and win.btn_save_cad.isEnabled()
            and win.btn_mf_reset_segment.isEnabled(),
            timeout_s=8.0,
        )
        win.btn_stop_pose.click()
        assert _pump(qt_app, lambda: backend.state == OnlineState.RECONSTRUCTED, timeout_s=5.0)

        # 8. ERROR state must never deadlock: Reset always enabled; Re-Reconstruct/Add Views enabled when frames kept
        win._on_telemetry_ui(
            TrackingTelemetry(
                state=OnlineState.ERROR,
                mode="model-free",
                onboarding_count=kept_count,
                onboarding_target=60,
                has_onboarding_frames=True,
            )
        )
        assert win.btn_mf_reset_segment.isEnabled()
        assert win.btn_mf_re_reconstruct.isEnabled()
        assert win.btn_mf_add_views.isEnabled()

        win._on_telemetry_ui(
            TrackingTelemetry(
                state=OnlineState.ERROR,
                mode="model-free",
                onboarding_count=0,
                onboarding_target=60,
                has_onboarding_frames=False,
            )
        )
        assert win.btn_mf_reset_segment.isEnabled()
        assert not win.btn_mf_re_reconstruct.isEnabled()
        assert not win.btn_mf_add_views.isEnabled()

        # 9. Reset to Segment returns cleanly to IDLE and clears aux/preview
        win.btn_mf_reset_segment.click()
        assert _pump(qt_app, lambda: backend.state == OnlineState.IDLE, timeout_s=5.0)
        assert win.preview_3d._snapshot is None
        assert win._last_aux_qimage is None
    finally:
        allow_recon_finish.set()
        win.close()
        qt_app.processEvents()


def test_review71_p1_8_and_10_pending_onboard_cancel_and_sam3d_min_frames(tmp_path, qt_app):
    """P1 #8 & #10: Reset/mode switch cancels queued _retry_pending_onboard; sam3d allows spn_onboard_frames == 1."""
    seq_dir = _make_replay(tmp_path / "seq", num_frames=5, with_mask=False, size=(240, 320))
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        mode="model-free",
        recon_method="sam3d",
        onboarding_max_frames=1,
    )
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOS(), model_pool=_FakePool())
    win = OnlineMainWindow(backend=backend, initial_mode="model-free")
    win.show()
    try:
        assert _pump(qt_app, lambda: backend.state == OnlineState.IDLE)

        # P1 #10: sam3d init with onboarding_max_frames=1 must preserve 1 (not clamp to 2)
        assert win.spn_onboard_frames.minimum() == 1
        assert win.spn_onboard_frames.value() == 1
        assert backend.config.onboarding_max_frames == 1

        # Changing another live parameter must NOT overwrite onboarding_max_frames to 2
        win.spn_track_iter.setValue(4)
        qt_app.processEvents()
        assert backend.config.onboarding_max_frames == 1

        # Switching away from sam3d to 2dgs must raise minimum back to 2 and bump value safely without error
        idx_2dgs = win.recon_method_combo.findData("2dgs")
        assert idx_2dgs >= 0
        win.recon_method_combo.setCurrentIndex(idx_2dgs)
        qt_app.processEvents()
        assert win.spn_onboard_frames.minimum() == 2
        assert win.spn_onboard_frames.value() == 2
        assert backend.config.onboarding_max_frames == 2

        # Switching back to sam3d lowers minimum to 1 again
        idx_sam3d = win.recon_method_combo.findData("sam3d")
        assert idx_sam3d >= 0
        win.recon_method_combo.setCurrentIndex(idx_sam3d)
        qt_app.processEvents()
        assert win.spn_onboard_frames.minimum() == 1
        win.spn_onboard_frames.setValue(1)
        qt_app.processEvents()
        assert backend.config.onboarding_max_frames == 1

        # P1 #8: Queue pending onboard during SEGMENTING, then Reset -> _retry_pending_onboard must NOT enter ONBOARDING
        with backend._lock:
            backend._state = OnlineState.SEGMENTING
        win.on_mf_start_onboarding()
        assert win._pending_onboard_deadline is not None
        assert win._pending_onboard_timer_active is True

        win.on_mf_reset_to_segment()
        assert win._pending_onboard_deadline is None
        assert backend.state == OnlineState.IDLE
        # Fire timer callback directly (and pump Qt events) -> must stay IDLE
        win._retry_pending_onboard()
        qt_app.processEvents()
        assert backend.state == OnlineState.IDLE
    finally:
        win.close()
        qt_app.processEvents()


def test_preview3d_non_multiple_of_4_stride_renders_mesh_all_paths_and_reset_view(qt_app):
    """Regression: QImage.Format_RGB888 4-byte row padding (w % 4 != 0, e.g. 414x260) must render full mesh pixels."""
    import trimesh
    from PIL import Image

    # 1. Direct _rasterize_mesh_numpy with non-contiguous stride-padded buffer on pure 1x1 micro-triangle
    #    (triggers early return after 1x1 fast path -> must still write back into non-contiguous rgb_view)
    w_odd, h_odd = 17, 15
    bpl_odd = ((w_odd * 3 + 3) // 4) * 4  # 52 != 51
    raw_buf = np.zeros((h_odd, bpl_odd), dtype=np.uint8)
    rgb_nc = raw_buf[:, : w_odd * 3].reshape((h_odd, w_odd, 3))
    assert not rgb_nc.flags.c_contiguous
    vsx = np.array([8.05, 8.95, 8.50], dtype=np.float32)
    vsy = np.array([7.05, 7.05, 7.95], dtype=np.float32)
    vzc = np.array([1.0, 1.0, 1.0], dtype=np.float32)
    faces1 = np.array([[0, 1, 2]], dtype=np.int32)
    cols1 = np.array([[220, 40, 210]], dtype=np.uint8)
    OnboardingPreview3DWidget._rasterize_mesh_numpy(rgb_nc, w_odd, h_odd, vsx, vsy, vzc, faces1, cols1)
    assert np.array_equal(rgb_nc[7, 8], np.array([220, 40, 210], dtype=np.uint8)), (
        f"1x1 micro-triangle failed to write back into non-contiguous view: got {rgb_nc[7, 8]}"
    )

    # 2. Full OnboardingPreview3DWidget across all 4 scanline alignments (w % 4 == 0, 1, 2, 3)
    #    including default OnlineMainWindow preview width (414x260) with a bright textured mesh + cam_poses
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.08)
    tex_img = Image.new("RGB", (64, 64), (210, 45, 195))
    uv = np.zeros((len(sphere.vertices), 2), dtype=np.float32)
    uv[:, 0] = 0.5
    uv[:, 1] = 0.5
    sphere.visual = trimesh.visual.texture.TextureVisuals(
        uv=uv,
        image=tex_img,
        material=trimesh.visual.material.SimpleMaterial(image=tex_img),
    )
    cam_pose = np.eye(4, dtype=np.float32)
    cam_pose[:3, 3] = [0.02, -0.02, -0.45]

    w = OnboardingPreview3DWidget()
    w.set_mesh(sphere, cam_poses=cam_pose[None])

    def _count_magenta_mesh_pixels(qimg) -> int:
        bpl = qimg.bytesPerLine()
        buf = np.frombuffer(qimg.bits(), dtype=np.uint8).reshape((qimg.height(), bpl))
        rgb = buf[:, : qimg.width() * 3].reshape((qimg.height(), qimg.width(), 3))
        # Shaded (210, 45, 195) has high R & B and low G — distinct from bg, grid, axes, and frustum
        mask = (rgb[:, :, 0] > 60) & (rgb[:, :, 2] > 55) & (rgb[:, :, 1] < 60)
        return int(np.sum(mask))

    counts = {}
    for width in (412, 413, 414, 415):
        img = w._render_to_image(width, 260)
        counts[width] = _count_magenta_mesh_pixels(img)

    assert counts[412] >= 3000, f"Expected substantial mesh coverage at w=412, got {counts[412]}"
    for width in (413, 414, 415):
        assert counts[width] >= int(counts[412] * 0.90), (
            f"Non-multiple-of-4 width w={width} lost mesh pixels: {counts}"
        )

    # 3. Verify widget paintEvent + mouse drag + Reset View at w=414 (w % 4 == 2)
    w.resize(414, 260)
    w.show()
    qt_app.processEvents()
    c_init = _count_magenta_mesh_pixels(w._cached_image)
    assert c_init >= 3000

    p0 = QPointF(160.0, 130.0)
    p1 = QPointF(240.0, 110.0)
    qt_app.sendEvent(
        w,
        QMouseEvent(
            QMouseEvent.Type.MouseButtonPress,
            p0,
            QPointF(w.mapToGlobal(p0.toPoint())),
            Qt.LeftButton,
            Qt.LeftButton,
            Qt.NoModifier,
        ),
    )
    qt_app.sendEvent(
        w,
        QMouseEvent(
            QMouseEvent.Type.MouseMove,
            p1,
            QPointF(w.mapToGlobal(p1.toPoint())),
            Qt.NoButton,
            Qt.LeftButton,
            Qt.NoModifier,
        ),
    )
    qt_app.sendEvent(
        w,
        QMouseEvent(
            QMouseEvent.Type.MouseButtonRelease,
            p1,
            QPointF(w.mapToGlobal(p1.toPoint())),
            Qt.LeftButton,
            Qt.NoButton,
            Qt.NoModifier,
        ),
    )
    w.repaint()
    qt_app.processEvents()
    assert _count_magenta_mesh_pixels(w._cached_image) >= 3000

    w.reset_view()
    w.repaint()
    qt_app.processEvents()
    assert _count_magenta_mesh_pixels(w._cached_image) == c_init
    w.close()

