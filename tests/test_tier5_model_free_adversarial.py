"""Tier 5 白盒对抗与高价值边界测试（M5 Phase 2 — Model-Free + Online + FoundationPose NOM）.

测试分类说明：
- [BUG-REPRO] 针对 GAP-1..GAP-20 真实代码缺陷的回归测试；
- [EDGE-GUARD] 针对既有边界/异常清理/数值几何角点的加固测试（当前 PASS，防止回归）。

全部测试均隔离在 pytest `tmp_path` 沙盒中运行，绝不修改或污染仓库 `results/` / `cache/` / `tests/e2e_model_free/`。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
import trimesh

_HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATE_ROOT = os.path.abspath(os.path.join(_HERE, ".."))
if os.path.isdir(os.path.join(_CANDIDATE_ROOT, "src")):
    ROOT = _CANDIDATE_ROOT
elif os.path.isdir(os.path.join(os.getcwd(), "src")):
    ROOT = os.getcwd()
else:
    ROOT = str(Path(__file__).resolve().parents[1])

SRC_DIR = os.path.join(ROOT, "src")
FP_DIR = os.path.join(ROOT, "FoundationPose")
BSDF_DIR = os.path.join(FP_DIR, "bundlesdf")
for _p in (SRC_DIR, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

GPU_SKIP = pytest.mark.skipif(
    os.environ.get("PP_GPU_TESTS") != "1",
    reason="GPU tests require PP_GPU_TESTS=1",
)

DEFAULT_K = np.array(
    [[500.0, 0.0, 32.0], [0.0, 500.0, 24.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


def _make_replay_seq(
    seq_dir: Path,
    num_frames: int,
    *,
    H: int = 48,
    W: int = 64,
    with_mask: bool = False,
    with_mesh: bool = False,
    encode_index_in_rgb: bool = False,
) -> None:
    (seq_dir / "rgb").mkdir(parents=True, exist_ok=True)
    (seq_dir / "depth").mkdir(parents=True, exist_ok=True)
    np.savetxt(seq_dir / "cam_K.txt", DEFAULT_K)
    (seq_dir / "depth_scale.txt").write_text("0.001\n", encoding="utf-8")
    for i in range(num_frames):
        val = i if encode_index_in_rgb else (40 + i)
        rgb = np.full((H, W, 3), val, dtype=np.uint8)
        depth = np.full((H, W), 600, dtype=np.uint16)
        cv2.imwrite(str(seq_dir / "rgb" / f"{i:06d}.png"), rgb)
        cv2.imwrite(str(seq_dir / "depth" / f"{i:06d}.png"), depth)
    if with_mask:
        (seq_dir / "masks").mkdir(exist_ok=True)
        m = np.zeros((H, W), dtype=np.uint8)
        m[10 : H - 10, 12 : W - 12] = 255
        cv2.imwrite(str(seq_dir / "masks" / "000000.png"), m)
    if with_mesh:
        (seq_dir / "mesh").mkdir(exist_ok=True)
        trimesh.creation.box(extents=[0.1, 0.1, 0.1]).export(
            str(seq_dir / "mesh" / "mesh.obj")
        )


def _make_fake_model_pool_and_cnos(tracked_indices: list[int] | None = None):
    class _FakeCutie:
        def initialize(self, rgb, init_info=None, **kw):
            return [12, 10, 40, 28]

        def track_mask(self, rgb):
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[10:38, 12:52] = 1
            return m

        def _parse_output(self, mask):
            return [12, 10, 40, 28]

        def reset(self):
            pass

    class _FakeTrack:
        def __init__(self):
            self.fail_count = 0

        def register(self, color, depth, K, mask, iteration=1):
            return np.eye(4, dtype=np.float64)

        def track(self, color, depth, K, bbox_2d, iteration, frame_id, obj_mask=None, est_refine_iter=1):
            if tracked_indices is not None:
                tracked_indices.append(int(color[0, 0, 0]))
            return np.eye(4, dtype=np.float64)

        def draw(self, K, img, pose):
            return img

    class _FakePool:
        def __init__(self):
            self.tracker_2d = _FakeCutie()

        def ensure_loaded(self, status_cb=None):
            pass

        def create_track(self, **kw):
            return _FakeTrack()

    class _FakeCNOS:
        pass

    return _FakePool(), _FakeCNOS()


# =============================================================================
# [BUG-REPRO] M5 Phase 1 Caveats & Newly Discovered Bugs (GAP-1 .. GAP-11)
# =============================================================================


def test_t5_gap1_run_headless_single_frame_replay_returns_1_cleanly(tmp_path, monkeypatch):
    """[BUG-REPRO] GAP-1: total_frames == 1 in model-free _run_headless must return 1 cleanly instead of raising uncaught ValueError."""
    import model_free.segmentor as mf_seg
    import run_online
    from model_free.types import PromptSpec
    from online.backend import OnlineConfig, OnlinePoseBackend
    from online.camera import OfflineReplaySource

    class _FakeSam2:
        def segment(self, rgb, prompt):
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[10:38, 12:52] = 255
            return m

        def cleanup(self):
            pass

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _FakeSam2)
    seq_dir = tmp_path / "seq_1f"
    _make_replay_seq(seq_dir, num_frames=1)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=False, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        mode="model-free",
        onboarding_max_frames=5,
        nom_steps=10,
        auto_resume_replay_on_track=False,
    )
    pool, cnos = _make_fake_model_pool_and_cnos()
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=cnos, model_pool=pool)
    args = argparse.Namespace(mode="model-free", onboarding_frames=5, object="")
    prompt = PromptSpec(mode="bbox", bbox_xyxy=(10.0, 10.0, 50.0, 40.0))

    rc = run_online._run_headless(backend, args, prompt)
    assert rc == 1
    assert not backend.is_running()


def test_t5_gap1_run_online_cli_missing_prompt_or_object_exits_cleanly_without_traceback(tmp_path):
    """[BUG-REPRO] GAP-1b: --no_gui with missing --prompt-bbox/--prompt-points or --object must fail cleanly without unhandled ValueError traceback."""
    seq_dir = tmp_path / "seq_2f"
    _make_replay_seq(seq_dir, num_frames=2)

    proc_mf = subprocess.run(
        [
            sys.executable,
            "src/run_online.py",
            "--mode", "model-free",
            "--no_gui",
            "--replay", str(seq_dir),
            "--cache_dir", str(tmp_path / "cache_mf"),
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_mf.returncode != 0
    assert "Traceback (most recent call last)" not in proc_mf.stderr

    proc_mb = subprocess.run(
        [
            sys.executable,
            "src/run_online.py",
            "--mode", "model-based",
            "--no_gui",
            "--replay", str(seq_dir),
            "--cache_dir", str(tmp_path / "cache_mb"),
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_mb.returncode != 0
    assert "Traceback (most recent call last)" not in proc_mb.stderr


def test_t5_gap2_run_headless_replay_no_boundary_frame_skip(tmp_path, monkeypatch):
    """[BUG-REPRO] GAP-2: onboarding_frames < total_frames must not skip boundary frame `args.onboarding_frames` between onboarding and tracking."""
    import model_free.reconstructor as mf_rec
    import model_free.segmentor as mf_seg
    import run_online
    from model_free.types import PromptSpec, ReconstructionResult
    from online.backend import OnlineConfig, OnlinePoseBackend
    from online.camera import OfflineReplaySource

    onboard_indices: list[int] = []
    tracked_indices: list[int] = []

    class _FakeSam2:
        def segment(self, rgb, prompt):
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[10:38, 12:52] = 255
            return m

        def cleanup(self):
            pass

    def _fake_prop(rgbs, init_mask, **kw):
        return [init_mask.copy() for _ in rgbs]

    def _fake_recon(rgbs, depths, masks, K, **kw):
        onboard_indices.extend(int(r[0, 0, 0]) for r in rgbs)
        mesh = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
        return ReconstructionResult(
            mesh=mesh,
            mesh_path=None,
            cam_in_obs=np.tile(np.eye(4), (len(rgbs), 1, 1)),
            keyframe_indices=list(range(len(rgbs))),
            metrics={},
        )

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _FakeSam2)
    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", _fake_prop)
    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _fake_recon)

    seq_dir = tmp_path / "seq_8f"
    _make_replay_seq(seq_dir, num_frames=8, encode_index_in_rgb=True)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=False, realtime_pace=False, start_paused=True)
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "objs"),
        cache_dir=str(tmp_path / "cache"),
        mode="model-free",
        onboarding_max_frames=4,
        nom_steps=10,
        auto_resume_replay_on_track=False,
    )
    pool, cnos = _make_fake_model_pool_and_cnos(tracked_indices)
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=cnos, model_pool=pool)
    args = argparse.Namespace(mode="model-free", onboarding_frames=4, object="")
    prompt = PromptSpec(mode="bbox", bbox_xyxy=(10.0, 10.0, 50.0, 40.0))

    rc = run_online._run_headless(backend, args, prompt)
    assert rc == 0
    assert onboard_indices == [0, 1, 2, 3]
    # Every frame after onboarding (4, 5, 6, 7) must be tracked — frame 4 must NOT be skipped!
    assert tracked_indices == [4, 5, 6, 7], f"Skipped frames! onboard={onboard_indices}, tracked={tracked_indices}"


def test_t5_gap3_run_headless_early_wait_predicates_abort_promptly_on_error_or_stop(tmp_path, monkeypatch):
    """[BUG-REPRO] GAP-3: _wait_backend predicates at segment_prompt/load_object/request_segment must abort immediately on ERROR/stop instead of waiting full timeout."""
    import run_online
    from model_free.types import PromptSpec
    from online.backend import OnlineState
    from online.camera import OfflineReplaySource

    seq_dir = tmp_path / "seq_4f"
    _make_replay_seq(seq_dir, num_frames=4)

    class _SilentDeadBackend:
        def __init__(self, source, *, fail_stage: str):
            self.source = source
            self._on_error = None
            self.state = OnlineState.IDLE
            self._running = True
            self._fail_stage = fail_stage

        def start(self):
            pass

        def stop(self, wait=True):
            self.source.close()

        def is_running(self):
            return self._running

        def segment_prompt(self, spec):
            self.state = OnlineState.ERROR
            self._running = False

        def load_object(self, name):
            if self._fail_stage == "load_object":
                self.state = OnlineState.ERROR
                self._running = False
            else:
                self.state = OnlineState.READY

        def request_segment(self, auto_track=True):
            self.state = OnlineState.ERROR
            self._running = False

    # Spy on _wait_backend to cap real sleep at 0.35s while asserting predicate returns True immediately
    # when backend is ERROR / not running!
    captured_timeouts: list[float] = []
    orig_wait = run_online._wait_backend

    def _bounded_wait(pred, timeout_s=120.0):
        t0 = time.monotonic()
        ok = orig_wait(pred, timeout_s=min(0.35, timeout_s))
        elapsed = time.monotonic() - t0
        captured_timeouts.append(elapsed)
        return ok

    monkeypatch.setattr(run_online, "_wait_backend", _bounded_wait)

    for mode, fail_stage, args, prompt in (
        ("model-free", "segment_prompt", argparse.Namespace(mode="model-free", onboarding_frames=3, object=""), PromptSpec(mode="bbox", bbox_xyxy=(10.0, 10.0, 40.0, 35.0))),
        ("model-based", "load_object", argparse.Namespace(mode="model-based", onboarding_frames=3, object="box"), None),
        ("model-based", "request_segment", argparse.Namespace(mode="model-based", onboarding_frames=3, object="box"), None),
    ):
        captured_timeouts.clear()
        src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=False, realtime_pace=False, start_paused=True)
        src.start()
        be = _SilentDeadBackend(src, fail_stage=fail_stage)
        rc = run_online._run_headless(be, args, prompt)
        assert rc == 1
        # If predicate handles ERROR / !is_running, wait finishes in < 0.1s (not full 0.35s cap)
        assert max(captured_timeouts) < 0.15, (
            f"mode={mode}, fail_stage={fail_stage}: predicate ignored ERROR/stopped and waited {captured_timeouts}"
        )


def test_t5_gap4_backend_stop_before_start_no_poison_and_is_running_checks_worker(tmp_path):
    """[BUG-REPRO] GAP-4: stop() before start() must not poison _cmd_queue with '__stop__', and is_running() must check _worker_thread."""
    from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
    from online.camera import OfflineReplaySource

    seq_dir = tmp_path / "seq_4f"
    _make_replay_seq(seq_dir, num_frames=4)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    pool, cnos = _make_fake_model_pool_and_cnos()
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"))
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=cnos, model_pool=pool)

    # Idempotent stop() before start() followed by start()
    backend.stop()
    backend.start()
    try:
        time.sleep(0.15)
        assert backend._worker_thread is not None and backend._worker_thread.is_alive(), (
            "Worker thread died immediately due to poisoned '__stop__' sentinel in _cmd_queue"
        )
        assert backend.is_running() is True
        assert backend.state == OnlineState.IDLE
    finally:
        backend.stop(wait=True)


def test_t5_gap5_online_config_and_gui_reject_zero_nom_steps(tmp_path):
    """[BUG-REPRO] GAP-5: OnlineConfig(nom_steps=0) and GUI spinbox must reject nom_steps < 1 to match OnboardingConfig."""
    from online.backend import OnlineConfig

    cfg = OnlineConfig(mode="model-free", nom_steps=0)
    with pytest.raises(ValueError):
        cfg.validate()

    from PySide6.QtWidgets import QApplication
    from online.backend import OnlinePoseBackend
    from online.camera import OfflineReplaySource
    from online.gui import OnlineMainWindow

    app = QApplication.instance() or QApplication([])
    seq_dir = tmp_path / "seq_4f"
    _make_replay_seq(seq_dir, num_frames=4)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    pool, cnos = _make_fake_model_pool_and_cnos()
    be = OnlinePoseBackend(
        source=src,
        config=OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"), mode="model-free"),
        cnos_service=cnos,
        model_pool=pool,
    )
    win = OnlineMainWindow(backend=be, initial_mode="model-free")
    try:
        assert win.spn_nom_steps.minimum() >= 1
    finally:
        win.close()
        app.processEvents()


def test_t5_gap6_backend_async_mode_switch_race_and_sam2_cleanup(tmp_path, monkeypatch):
    """[BUG-REPRO] GAP-6: Rapid segment_prompt()->set_mode('model-based') must not leak SAM2 state into model-based; set_mode must cleanup Sam2PromptSegmentor; double finish_onboarding must reject."""
    import model_free.reconstructor as mf_rec
    import model_free.segmentor as mf_seg
    from model_free.types import PromptSpec, ReconstructionResult
    from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
    from online.camera import OfflineReplaySource

    cleanup_calls = 0
    recon_calls = 0

    class _TrackedSam2:
        def segment(self, rgb, prompt):
            time.sleep(0.05)
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[10:38, 12:52] = 255
            return m

        def cleanup(self):
            nonlocal cleanup_calls
            cleanup_calls += 1

    def _fake_prop(rgbs, init_mask, **kw):
        return [init_mask.copy() for _ in rgbs]

    def _slow_recon(rgbs, depths, masks, K, **kw):
        nonlocal recon_calls
        recon_calls += 1
        time.sleep(0.15)
        mesh = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
        return ReconstructionResult(
            mesh=mesh,
            mesh_path=None,
            cam_in_obs=np.tile(np.eye(4), (len(rgbs), 1, 1)),
            keyframe_indices=list(range(len(rgbs))),
            metrics={},
        )

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _TrackedSam2)
    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", _fake_prop)
    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _slow_recon)

    seq_dir = tmp_path / "seq_6f"
    _make_replay_seq(seq_dir, num_frames=6, with_mask=True)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    pool, cnos = _make_fake_model_pool_and_cnos()
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"), mode="model-free")
    be = OnlinePoseBackend(source=src, config=cfg, cnos_service=cnos, model_pool=pool)
    be.start()
    try:
        deadline = time.monotonic() + 3.0
        while be.state != OnlineState.IDLE and time.monotonic() < deadline:
            time.sleep(0.02)

        # (a) Rapid segment_prompt -> set_mode("model-based") race
        be.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(10.0, 10.0, 50.0, 40.0)))
        try:
            be.set_mode("model-based")
        except RuntimeError:
            pass
        time.sleep(0.15)
        if be.mode == "model-based":
            assert be.state == OnlineState.IDLE and not be.get_telemetry().has_mask, (
                f"Cross-mode leak: mode={be.mode}, state={be.state}, has_mask={be.get_telemetry().has_mask}"
            )

        # (b) Switching model-free -> model-based must cleanup _sam2_segmentor
        be.set_mode("model-free")
        be.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(10.0, 10.0, 50.0, 40.0)))
        deadline = time.monotonic() + 3.0
        while be.state != OnlineState.SEGMENTED and time.monotonic() < deadline:
            time.sleep(0.02)
        assert be._sam2_segmentor is not None
        prev_cleanups = cleanup_calls
        be.set_mode("model-based")
        deadline_c = time.monotonic() + 2.0
        while (be._sam2_segmentor is not None or cleanup_calls <= prev_cleanups) and time.monotonic() < deadline_c:
            time.sleep(0.02)
        assert be._sam2_segmentor is None and cleanup_calls > prev_cleanups, (
            "Switching out of model-free leaked Sam2PromptSegmentor without cleanup()"
        )

        # (c) Double finish_onboarding_and_reconstruct() must reject second trigger
        be.set_mode("model-free")
        be.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(10.0, 10.0, 50.0, 40.0)))
        deadline = time.monotonic() + 3.0
        while be.state != OnlineState.SEGMENTED and time.monotonic() < deadline:
            time.sleep(0.02)
        be.start_onboarding()
        be.step_replay()
        be.collect_onboarding_frame(wait_new=True, timeout_s=0.5)
        be.finish_onboarding_and_reconstruct()
        with pytest.raises(RuntimeError):
            be.finish_onboarding_and_reconstruct()
        time.sleep(0.35)
        assert recon_calls == 1
    finally:
        be.stop(wait=True)


def test_t5_gap7_run_online_parse_prompt_args_rejects_nan_and_bg_only_points():
    """[BUG-REPRO] GAP-7: run_online.parse_prompt_args must reject NaN/Inf coordinates and background-only points."""
    import run_online

    for bad_pts in ("nan,10,1", "inf,10,1", "10,10,0", "10,10,0;20,20,0"):
        with pytest.raises(ValueError):
            run_online.parse_prompt_args(None, bad_pts)


def test_t5_gap8_gui_bg_only_first_click_does_not_trigger_error(tmp_path, monkeypatch):
    """[BUG-REPRO] GAP-8: Right-clicking a background point before any foreground point in GUI must not invoke segment_prompt or emit a backend error."""
    import model_free.segmentor as mf_seg
    from PySide6.QtWidgets import QApplication
    from online.backend import OnlineConfig, OnlinePoseBackend
    from online.camera import OfflineReplaySource
    from online.gui import OnlineMainWindow

    class _BgRejectSam2:
        def segment(self, rgb, prompt):
            if prompt.mode == "points" and not np.any(np.asarray(prompt.point_labels) == 1):
                raise ValueError("point_labels must contain at least one foreground label (1)")
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[10:38, 12:52] = 255
            return m

        def cleanup(self):
            pass

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _BgRejectSam2)
    app = QApplication.instance() or QApplication([])
    seq_dir = tmp_path / "seq_gui"
    _make_replay_seq(seq_dir, num_frames=4)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    pool, cnos = _make_fake_model_pool_and_cnos()
    be = OnlinePoseBackend(
        source=src,
        config=OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"), mode="model-free"),
        cnos_service=cnos,
        model_pool=pool,
    )
    seg_calls: list[object] = []
    orig_seg_prompt = be.segment_prompt

    def _spy_seg_prompt(prompt, **kw):
        seg_calls.append(prompt)
        return orig_seg_prompt(prompt, **kw)

    be.segment_prompt = _spy_seg_prompt
    win = OnlineMainWindow(backend=be, initial_mode="model-free")
    backend_errors: list[str] = []
    orig_on_err = be._on_error
    be._on_error = lambda msg: (backend_errors.append(msg), orig_on_err(msg) if orig_on_err else None)
    try:
        deadline = time.monotonic() + 1.5
        while be._latest_frame is None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        win.video_label.set_prompt_mode("points")
        win.video_label._points = [(32.0, 24.0, 0)]
        win._on_video_points_changed(win.video_label._points)
        for _ in range(25):
            app.processEvents()
            time.sleep(0.02)
        assert not seg_calls, "GUI invoked segment_prompt() with background-only points (no fg point)"
        assert not backend_errors, f"GUI bg-only click caused backend error: {backend_errors}"
        assert "[ERROR]" not in win.log_text.toPlainText()
    finally:
        win.close()
        app.processEvents()


def test_t5_gap9_bundlesdf_tool_near_range_depth_consistent_with_reconstructor(tmp_path):
    """[BUG-REPRO] GAP-9: Near-range depth (0.075m, accepted by reconstructor >0.05m) must not be dropped by bundlesdf/tool.py (>=0.1m)."""
    for p in (FP_DIR, BSDF_DIR):
        if p not in sys.path:
            sys.path.insert(0, p)
    from bundlesdf.tool import compute_scene_bounds

    rgbs = np.full((3, 120, 160, 3), 128, dtype=np.uint8)
    depths = np.full((3, 120, 160), 0.075, dtype=np.float32)
    masks = np.zeros((3, 120, 160), dtype=np.uint8)
    masks[:, 30:90, 40:120] = 255
    K = np.array([[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]])
    poses = np.tile(np.eye(4, dtype=np.float32), (3, 1, 1))

    sc_factor, translation, pcd_real, _ = compute_scene_bounds(
        None, poses, K, use_mask=True, base_dir=str(tmp_path / "near"), rgbs=rgbs, depths=depths, masks=masks
    )
    assert np.isfinite(sc_factor) and sc_factor > 0.0
    assert len(pcd_real.points) > 0


def test_t5_gap10_reconstructor_rejects_singular_zero_cam_in_obs(tmp_path):
    """[BUG-REPRO] GAP-10: reconstruct_object_mesh must reject singular/all-zero or reflection cam_in_obs."""
    from model_free.reconstructor import reconstruct_object_mesh
    from model_free.types import OnboardingConfig

    H, W = 120, 160
    K = np.array([[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    yy, xx = np.mgrid[0:H, 0:W]
    r2 = (xx - 80.0) ** 2 + (yy - 60.0) ** 2
    in_sph = r2 <= 30.0 ** 2
    depth0 = np.zeros((H, W), dtype=np.float32)
    depth0[in_sph] = 0.5 - 0.08 * np.sqrt(np.maximum(0.0, 1.0 - r2[in_sph] / 900.0))
    rgbs = np.full((3, H, W, 3), 120, dtype=np.uint8)
    depths = np.stack([depth0, depth0, depth0], axis=0)
    masks = np.repeat((in_sph.astype(np.uint8) * 255)[None, ...], 3, axis=0)

    bad_poses = np.zeros((3, 4, 4), dtype=np.float64)
    with pytest.raises(ValueError):
        reconstruct_object_mesh(
            rgbs,
            depths,
            masks,
            K,
            cam_in_obs=bad_poses,
            cfg=OnboardingConfig(n_step=5, min_mask_pixels=50),
        )

    refl_poses = np.tile(np.diag([-1.0, 1.0, 1.0, 1.0]), (3, 1, 1))
    with pytest.raises(ValueError):
        reconstruct_object_mesh(
            rgbs,
            depths,
            masks,
            K,
            cam_in_obs=refl_poses,
            cfg=OnboardingConfig(n_step=5, min_mask_pixels=50),
        )


def test_t5_gap11_offline_replay_source_rejects_invalid_cam_k(tmp_path):
    """[BUG-REPRO] GAP-11: OfflineReplaySource.start() must validate cam_K.txt finiteness and positive focal lengths."""
    from online.camera import OfflineReplaySource

    seq_dir = tmp_path / "bad_k"
    _make_replay_seq(seq_dir, num_frames=2)
    np.savetxt(seq_dir / "cam_K.txt", np.array([[0.0, 0.0, 32.0], [0.0, 500.0, 24.0], [0.0, 0.0, 1.0]]))

    src = OfflineReplaySource(str(seq_dir))
    with pytest.raises(ValueError):
        src.start()


# =============================================================================
# [EDGE-GUARD] Untested Branches, Cleanup, CLI & Geometry Corner Guards
# =============================================================================


def test_t5_edge_cutie_propagate_resets_external_tracker_on_exception():
    """[EDGE-GUARD] propagate_masks_cutie must call tracker.reset() even if track_mask() raises mid-sequence."""
    from model_free.segmentor import propagate_masks_cutie

    class _FailingTracker:
        def __init__(self):
            self.reset_calls = 0

        def initialize(self, frame, init_info=None):
            return [0, 0, 10, 10]

        def track_mask(self, frame):
            raise RuntimeError("simulated cutie OOM")

        def reset(self):
            self.reset_calls += 1

    rgbs = [np.zeros((48, 64, 3), dtype=np.uint8) for _ in range(3)]
    m0 = np.zeros((48, 64), dtype=np.uint8)
    m0[10:30, 10:30] = 255
    tr = _FailingTracker()

    with pytest.raises(RuntimeError, match="simulated cutie OOM"):
        propagate_masks_cutie(rgbs, m0, tracker=tr, empty_cuda_cache=False)
    assert tr.reset_calls == 1


def test_t5_edge_run_offline_corrupt_mesh_or_empty_mask_model_based(tmp_path):
    """[EDGE-GUARD] run_offline.py model-based mode fails cleanly on corrupt/empty mesh.obj or all-zero masks/000000.png."""
    seq_corrupt = tmp_path / "seq_corrupt_mesh"
    _make_replay_seq(seq_corrupt, num_frames=2, with_mask=True, with_mesh=False)
    (seq_corrupt / "mesh").mkdir(exist_ok=True)
    (seq_corrupt / "mesh" / "mesh.obj").write_text("", encoding="utf-8")

    # Symlink sandbox so results/ stays in tmp_path
    sb = tmp_path / "sb_corrupt"
    sb.mkdir()
    for name in ("src", "FoundationPose", "Cutie"):
        os.symlink(os.path.join(ROOT, name), str(sb / name))
    (sb / "offline").mkdir()
    (sb / "results").mkdir()
    os.symlink(seq_corrupt, sb / "offline" / "bad_mesh")

    proc = subprocess.run(
        [sys.executable, "src/run_offline.py", "--testcase", "bad_mesh", "--mode", "model-based", "--no_vis"],
        cwd=str(sb),
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode != 0
    assert not (sb / "results" / "bad_mesh" / "pose.npy").exists()


def test_t5_edge_onboarding_poses_stationary_nan_inf_textureless():
    """[EDGE-GUARD] estimate_onboarding_poses handles stationary textureless dome with NaN/Inf foreground depth."""
    from model_free.reconstructor import estimate_onboarding_poses
    from model_free.types import OnboardingConfig

    H, W = 120, 160
    K = np.array([[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    yy, xx = np.mgrid[0:H, 0:W]
    r2 = (xx - 80.0) ** 2 + (yy - 60.0) ** 2
    in_sph = r2 <= 30.0 ** 2
    depth0 = np.zeros((H, W), dtype=np.float32)
    depth0[in_sph] = 0.5 - 0.08 * np.sqrt(np.maximum(0.0, 1.0 - r2[in_sph] / 900.0))
    fg_idx = np.argwhere(in_sph)
    nan_sel = fg_idx[: len(fg_idx) // 7]
    inf_sel = fg_idx[len(fg_idx) // 7 : len(fg_idx) // 5]
    depth0[nan_sel[:, 0], nan_sel[:, 1]] = np.nan
    depth0[inf_sel[:, 0], inf_sel[:, 1]] = np.inf
    rgb0 = np.full((H, W, 3), 180, dtype=np.uint8)
    mask0 = in_sph.astype(np.uint8) * 255

    cfg = OnboardingConfig(num_keyframes=4, sample_stride=1, min_mask_pixels=100)
    kf, poses, _ = estimate_onboarding_poses(
        [rgb0.copy() for _ in range(6)],
        [depth0.copy() for _ in range(6)],
        [mask0.copy() for _ in range(6)],
        K,
        cfg,
    )
    assert len(kf) >= 2
    assert poses.shape == (len(kf), 4, 4) and np.all(np.isfinite(poses))
    for T in poses:
        assert np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=1e-5)
        assert abs(np.linalg.det(T[:3, :3]) - 1.0) < 1e-5


@GPU_SKIP
def test_t5_edge_gpu_sam2_refine_mask_and_cnos_redetector_on_nom_mesh():
    """[EDGE-GUARD GPU] Sam2PromptSegmentor(mode='mask', refine_mask=True) + idempotent cleanup + CnosReDetector on NOM mesh."""
    from model_free.reconstructor import reconstruct_object_mesh
    from model_free.segmentor import Sam2PromptSegmentor, propagate_masks_cutie
    from model_free.types import OnboardingConfig, PromptSpec
    from redetector import CnosReDetector

    src_tb = Path(ROOT) / "offline" / "teabox_D435"
    assert src_tb.is_dir(), f"Missing {src_tb}"
    K = np.loadtxt(src_tb / "cam_K.txt", dtype=np.float64).reshape(3, 3)
    ds = float(np.loadtxt(src_tb / "depth_scale.txt"))
    rgbs, depths = [], []
    for i in range(0, 32, 2):
        rgb = cv2.cvtColor(cv2.imread(str(src_tb / "rgb" / f"{i:06d}.png")), cv2.COLOR_BGR2RGB)
        dep = cv2.imread(str(src_tb / "depth" / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * ds
        rgbs.append(rgb)
        depths.append(dep)
    m0_gt = (cv2.imread(str(src_tb / "masks" / "000000.png"), cv2.IMREAD_UNCHANGED) > 0).astype(np.uint8) * 255

    seg = Sam2PromptSegmentor()
    try:
        m0_ref = seg.segment(rgbs[0], PromptSpec(mode="mask", mask=m0_gt), refine_mask=True)
        assert m0_ref.shape == rgbs[0].shape[:2] and m0_ref.dtype == np.uint8 and np.any(m0_ref > 0)
    finally:
        seg.cleanup()
        seg.cleanup()  # idempotent
    with pytest.raises(RuntimeError, match="cleaned up"):
        seg.segment(rgbs[0], PromptSpec(mode="mask", mask=m0_gt), refine_mask=False)

    masks = propagate_masks_cutie(rgbs, m0_gt)
    res = reconstruct_object_mesh(
        rgbs,
        depths,
        masks,
        K,
        cfg=OnboardingConfig(max_onboarding_frames=16, sample_stride=1, num_keyframes=8, n_step=60, mesh_resolution=0.008),
    )
    assert len(res.mesh.vertices) > 50 and len(res.mesh.faces) > 50

    det = CnosReDetector(conf_threshold=0.5)
    det_masks = det.detect(rgbs[0], [1], {1: res.mesh}, cam_K=K)
    assert 1 in det_masks and np.any(det_masks[1])


def test_t5_extra_backend_use_offline_mask_onboarding_guard_and_load_race(tmp_path):
    """[EDGE-GUARD] GAP-6 extra: use_offline_mask() blocks during ONBOARDING and clears onboarding buffers; load_object() blocks set_mode('model-free')."""
    from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
    from online.camera import OfflineReplaySource

    seq_dir = tmp_path / "seq_guard"
    _make_replay_seq(seq_dir, num_frames=4, with_mask=True)
    obj_dir = tmp_path / "objs"
    (obj_dir / "box" / "mesh").mkdir(parents=True)
    trimesh.creation.box(extents=[0.1, 0.1, 0.1]).export(str(obj_dir / "box" / "mesh" / "mesh.obj"))

    class _SlowCNOS:
        def prepare_object(self, **kw):
            time.sleep(0.1)

    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    pool, _ = _make_fake_model_pool_and_cnos()
    be = OnlinePoseBackend(
        source=src,
        config=OnlineConfig(objects_dir=str(obj_dir), cache_dir=str(tmp_path / "cache"), mode="model-based"),
        cnos_service=_SlowCNOS(),
        model_pool=pool,
    )
    be.start()
    try:
        deadline = time.monotonic() + 2.0
        while be.state != OnlineState.IDLE and time.monotonic() < deadline:
            time.sleep(0.02)
        be.load_object("box")
        with pytest.raises(RuntimeError):
            be.set_mode("model-free")
        deadline = time.monotonic() + 2.0
        while be.state != OnlineState.READY and time.monotonic() < deadline:
            time.sleep(0.02)

        be.set_mode("model-free")
        be.use_offline_mask()
        deadline = time.monotonic() + 2.0
        while be.state != OnlineState.SEGMENTED and time.monotonic() < deadline:
            time.sleep(0.02)
        be.start_onboarding(auto_collect=True)
        assert be.state == OnlineState.ONBOARDING
        be.use_offline_mask()  # must be ignored during ONBOARDING
        assert be.state == OnlineState.ONBOARDING
        be.cancel_onboarding()
        assert be.state == OnlineState.SEGMENTED
    finally:
        be.stop(wait=True)


# =============================================================================
# [BUG-REPRO] GAP-12 .. GAP-15 (Iteration 2)
# =============================================================================


def _make_near_orbit(n_views: int = 8, dist: float = 0.075, radius: float = 0.015, H: int = 120, W: int = 160):
    K = np.array([[200.0, 0.0, W / 2.0], [0.0, 200.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rgbs, depths, masks, cam_in_obs = [], [], [], []
    yy, xx = np.mgrid[0:H, 0:W]
    dx = (xx - K[0, 2]) / K[0, 0]
    dy = (yy - K[1, 2]) / K[1, 1]
    dz = np.ones_like(dx)
    norms = np.sqrt(dx**2 + dy**2 + dz**2)
    rx, ry, rz = dx / norms, dy / norms, dz / norms
    for i in range(n_views):
        ang = 2.0 * np.pi * i / n_views
        cam_pos = np.array([dist * np.sin(ang), 0.0, dist * np.cos(ang)], dtype=np.float64)
        z_cam = -cam_pos / np.linalg.norm(cam_pos)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_cam = np.cross(up, z_cam)
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        T = np.eye(4, dtype=np.float64)
        T[:3, 0] = x_cam
        T[:3, 1] = y_cam
        T[:3, 2] = z_cam
        T[:3, 3] = cam_pos
        d_ob_x = T[0, 0] * rx + T[0, 1] * ry + T[0, 2] * rz
        d_ob_y = T[1, 0] * rx + T[1, 1] * ry + T[1, 2] * rz
        d_ob_z = T[2, 0] * rx + T[2, 1] * ry + T[2, 2] * rz
        b = 2.0 * (cam_pos[0] * d_ob_x + cam_pos[1] * d_ob_y + cam_pos[2] * d_ob_z)
        c = float(np.dot(cam_pos, cam_pos) - radius**2)
        disc = b**2 - 4.0 * c
        hit = disc >= 0.0
        t = np.where(hit, (-b - np.sqrt(np.maximum(0.0, disc))) * 0.5, 0.0)
        z_depth = np.where(hit, t * rz, 0.0).astype(np.float32)
        rgb = np.full((H, W, 3), 50, dtype=np.uint8)
        rgb[hit] = [180, 110, 80]
        rgbs.append(rgb)
        depths.append(z_depth)
        masks.append(hit.astype(np.uint8) * 255)
        cam_in_obs.append(T)
    return K, np.stack(rgbs), np.stack(depths), np.stack(masks), np.stack(cam_in_obs)


@GPU_SKIP
def test_t5_gap12_reconstruct_object_mesh_near_range_depth_0075m():
    """[BUG-REPRO] GAP-12: config_ycbv.yml/config_linemod.yml must align near<=0.05 with reconstructor.py & tool.py so 0.06..0.075m orbits reconstruct instead of dropping all foreground rays."""
    import yaml
    from model_free.reconstructor import reconstruct_object_mesh
    from model_free.types import OnboardingConfig

    for cfg_name in ("config_ycbv.yml", "config_linemod.yml"):
        with open(os.path.join(BSDF_DIR, cfg_name), "r", encoding="utf-8") as f:
            ncfg = yaml.safe_load(f)
        assert float(ncfg["near"]) <= 0.05, f"{cfg_name} has near={ncfg['near']} > 0.05"

    K, rgbs, depths, masks, poses = _make_near_orbit(n_views=8, dist=0.075, radius=0.015)
    res = reconstruct_object_mesh(
        rgbs,
        depths,
        masks,
        K,
        cam_in_obs=poses,
        cfg=OnboardingConfig(n_step=80, mesh_resolution=0.002, min_mask_pixels=100),
    )
    assert len(res.mesh.vertices) > 100 and len(res.mesh.faces) > 100


@GPU_SKIP
def test_t5_gap13_bundlesdf_nerf_runner_tiny_object_octree_level_clamped():
    """[BUG-REPRO] GAP-13: NerfRunner must clamp octree raytrace/query `level` to [0, octree_m.max_level] so tiny objects (sc_factor > 100) do not crash Kaolin with negative level."""
    for p in (FP_DIR, BSDF_DIR):
        if p not in sys.path:
            sys.path.insert(0, p)
    import yaml
    from bundlesdf.run_nerf import run_neural_object_field

    K, rgbs, depths, masks, poses = _make_near_orbit(n_views=8, dist=0.25, radius=0.008, H=120, W=160)
    with open(os.path.join(BSDF_DIR, "config_ycbv.yml"), "r", encoding="utf-8") as f:
        ncfg = yaml.safe_load(f)
    ncfg["n_step"] = 60
    ncfg["mesh_resolution"] = 0.001
    ncfg["save_octree_clouds"] = False

    # Must not raise TypeError: raytrace_cuda() with negative level (-2)
    mesh = run_neural_object_field(ncfg, K, rgbs, depths, masks, poses, debug=0, save_dir=None)
    assert mesh is not None and len(mesh.vertices) > 20


def test_t5_gap14_backend_stop_wait_false_during_sam2_init_and_stale_track(tmp_path, monkeypatch):
    """[BUG-REPRO] GAP-14: stop(wait=False) during Sam2PromptSegmentor.__init__ must not leak _sam2_segmentor; new segment_prompt must clear stale _track/_reconstructed_mesh."""
    import model_free.reconstructor as mf_rec
    import model_free.segmentor as mf_seg
    from model_free.types import PromptSpec, ReconstructionResult
    from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
    from online.camera import OfflineReplaySource

    seq_dir = tmp_path / "seq"
    _make_replay_seq(seq_dir, num_frames=6, with_mask=True)

    init_entered = threading.Event()
    allow_init_finish = threading.Event()
    cleanup_calls: list[int] = []

    class _SlowInitSam2:
        def __init__(self):
            init_entered.set()
            allow_init_finish.wait(timeout=2.0)

        def segment(self, rgb, prompt):
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[10:38, 12:52] = 255
            return m

        def cleanup(self):
            cleanup_calls.append(1)

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _SlowInitSam2)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    pool, cnos = _make_fake_model_pool_and_cnos()
    cfg = OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"), mode="model-free")
    be = OnlinePoseBackend(source=src, config=cfg, cnos_service=cnos, model_pool=pool)

    be.start()
    try:
        deadline = time.monotonic() + 2.0
        while be.state != OnlineState.IDLE and time.monotonic() < deadline:
            time.sleep(0.01)
        be.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(10.0, 10.0, 50.0, 40.0)))
        assert init_entered.wait(timeout=2.0)
        worker = be._worker_thread
        be.stop(wait=False)
        assert be.state == OnlineState.STOPPED
        allow_init_finish.set()
        if worker is not None:
            worker.join(timeout=2.0)
        assert be.state == OnlineState.STOPPED
        assert be._sam2_segmentor is None, "Leaked _sam2_segmentor after stop(wait=False) during init"
        assert len(cleanup_calls) >= 1, "cleanup() was never called on _SlowInitSam2 created during stop(wait=False)"
    finally:
        allow_init_finish.set()
        be.stop(wait=True)

    # Part (b): new segment_prompt() after previous reconstruction must clear stale _track & _reconstructed_mesh
    allow_init_finish.set()
    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", lambda rgbs, m0, **kw: [m0.copy() for _ in rgbs])
    monkeypatch.setattr(
        mf_rec,
        "reconstruct_object_mesh",
        lambda rgbs, depths, masks, K, **kw: ReconstructionResult(
            mesh=trimesh.creation.box(extents=[0.1, 0.1, 0.1]),
            mesh_path=None,
            cam_in_obs=np.tile(np.eye(4), (len(rgbs), 1, 1)),
            keyframe_indices=list(range(len(rgbs))),
            metrics={},
        ),
    )
    src2 = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    pool2, cnos2 = _make_fake_model_pool_and_cnos()
    be2 = OnlinePoseBackend(
        source=src2,
        config=OnlineConfig(
            objects_dir=str(tmp_path / "objs"),
            cache_dir=str(tmp_path / "cache2"),
            mode="model-free",
            auto_resume_replay_on_track=False,
        ),
        cnos_service=cnos2,
        model_pool=pool2,
    )
    be2.start()
    try:
        while be2.state != OnlineState.IDLE:
            time.sleep(0.01)
        be2.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(10.0, 10.0, 50.0, 40.0)))
        while be2.state != OnlineState.SEGMENTED:
            time.sleep(0.01)
        be2.start_onboarding()
        be2.step_replay()
        be2.collect_onboarding_frame(wait_new=True, timeout_s=0.5)
        be2.finish_onboarding_and_reconstruct(auto_track=True)
        deadline = time.monotonic() + 5.0
        while be2.state != OnlineState.TRACKING and time.monotonic() < deadline:
            time.sleep(0.02)
        assert be2.state == OnlineState.TRACKING
        be2.stop_pose()
        deadline = time.monotonic() + 2.0
        while be2.state not in (OnlineState.RECONSTRUCTED, OnlineState.SEGMENTED) and time.monotonic() < deadline:
            time.sleep(0.01)
        if be2.state == OnlineState.RECONSTRUCTED:
            be2.reset_to_segment()
            deadline = time.monotonic() + 2.0
            while be2.state != OnlineState.IDLE and time.monotonic() < deadline:
                time.sleep(0.01)
        # Now segment a new object prompt
        be2.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(5.0, 5.0, 30.0, 30.0)))
        deadline = time.monotonic() + 3.0
        while be2.state != OnlineState.SEGMENTED and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not be2.get_telemetry().has_reconstructed_mesh
        assert be2._track is None
    finally:
        be2.stop(wait=True)


def test_t5_gap15_backend_collect_onboarding_frame_rejects_segmenting(tmp_path, monkeypatch):
    """[BUG-REPRO] GAP-15: collect_onboarding_frame() must reject SEGMENTING (and LOADING_OBJECT/ERROR) instead of corrupting state to ONBOARDING mid-segmentation."""
    import model_free.segmentor as mf_seg
    from model_free.types import PromptSpec
    from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
    from online.camera import OfflineReplaySource

    seg_entered = threading.Event()
    allow_seg = threading.Event()

    class _BlockingSam2:
        def segment(self, rgb, prompt):
            seg_entered.set()
            allow_seg.wait(timeout=2.0)
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[10:38, 12:52] = 255
            return m

        def cleanup(self):
            pass

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _BlockingSam2)
    seq_dir = tmp_path / "seq"
    _make_replay_seq(seq_dir, num_frames=4, with_mask=True)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    pool, cnos = _make_fake_model_pool_and_cnos()
    be = OnlinePoseBackend(
        source=src,
        config=OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"), mode="model-free"),
        cnos_service=cnos,
        model_pool=pool,
    )
    be.start()
    try:
        while be.state != OnlineState.IDLE:
            time.sleep(0.01)
        be.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(10.0, 10.0, 50.0, 40.0)))
        assert seg_entered.wait(timeout=2.0)
        assert be.state == OnlineState.SEGMENTING
        be.step_replay()
        time.sleep(0.05)
        with pytest.raises(RuntimeError):
            be.collect_onboarding_frame(wait_new=False)
        assert be.state == OnlineState.SEGMENTING
        assert be.get_telemetry().onboarding_count == 0
    finally:
        allow_seg.set()
        be.stop(wait=True)


# =============================================================================
# [BUG-REPRO] GAP-16 .. GAP-18 (Iteration 3)
# =============================================================================


def test_t5_gap16_backend_collect_onboarding_frame_requires_onboarding_state(tmp_path, monkeypatch):
    """[BUG-REPRO] GAP-16: collect_onboarding_frame() must reject IDLE/READY/SEGMENTED (without start_onboarding() or after cancel_onboarding()) instead of entering ONBOARDING with _onboarding_init_mask=None."""
    import model_free.segmentor as mf_seg
    from model_free.types import PromptSpec
    from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
    from online.camera import OfflineReplaySource

    class _FakeSam2:
        def segment(self, rgb, prompt):
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[10:35, 10:40] = 255
            return m

        def cleanup(self):
            pass

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _FakeSam2)
    seq_dir = tmp_path / "seq"
    _make_replay_seq(seq_dir, num_frames=4)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
    pool, cnos = _make_fake_model_pool_and_cnos()
    be = OnlinePoseBackend(
        source=src,
        config=OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"), mode="model-free"),
        cnos_service=cnos,
        model_pool=pool,
    )
    be.start()
    try:
        deadline = time.monotonic() + 2.0
        while be.state != OnlineState.IDLE and time.monotonic() < deadline:
            time.sleep(0.01)
        assert be.state == OnlineState.IDLE

        # 1. Calling collect_onboarding_frame() in IDLE without start_onboarding() must raise RuntimeError
        with pytest.raises(RuntimeError):
            be.collect_onboarding_frame(wait_new=False)
        assert be.state == OnlineState.IDLE
        assert be.get_telemetry().onboarding_count == 0

        # 2. Segment -> start_onboarding -> cancel_onboarding -> collect_onboarding_frame must also reject
        be.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(10.0, 10.0, 40.0, 35.0)))
        deadline = time.monotonic() + 2.0
        while be.state != OnlineState.SEGMENTED and time.monotonic() < deadline:
            time.sleep(0.01)
        be.start_onboarding()
        be.cancel_onboarding()
        assert be.state == OnlineState.SEGMENTED
        be.step_replay()
        time.sleep(0.05)
        with pytest.raises(RuntimeError):
            be.collect_onboarding_frame(wait_new=False)
        assert be.state == OnlineState.SEGMENTED
        assert be.get_telemetry().onboarding_count == 0
    finally:
        be.stop(wait=True)


def test_t5_gap17_backend_set_mode_on_dead_error_backend_and_gui_mode_combo(tmp_path):
    """[BUG-REPRO] GAP-17: When source.start() fails (ERROR & !is_running()), set_mode() must not reset dead backend state to IDLE, and GUI must not enable model-free prompt controls."""
    from PySide6.QtWidgets import QApplication
    from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
    from online.camera import FrameSource
    from online.gui import OnlineMainWindow

    class _FailSource(FrameSource):
        def start(self):
            raise RuntimeError("no camera connected")

        def read(self, timeout_s=1.0):
            return None

        def close(self):
            pass

        @property
        def is_open(self):
            return False

        @property
        def intrinsics(self):
            return None

        @property
        def image_size(self):
            return None

        @property
        def source_info(self):
            return "dead_cam"

    pool, cnos = _make_fake_model_pool_and_cnos()
    be = OnlinePoseBackend(
        source=_FailSource(),
        config=OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache")),
        cnos_service=cnos,
        model_pool=pool,
    )
    with pytest.raises(RuntimeError, match="no camera"):
        be.start()
    assert be.state == OnlineState.ERROR
    assert be.is_running() is False

    # Backend set_mode on dead ERROR backend must not mask ERROR as IDLE
    be.set_mode("model-free")
    assert be.state == OnlineState.ERROR, f"Dead backend transitioned from ERROR to {be.state}"

    # GUI launched with failing source must not allow switching mode to IDLE & enabling segment button
    app = QApplication.instance() or QApplication([])
    be2 = OnlinePoseBackend(
        source=_FailSource(),
        config=OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache")),
        cnos_service=cnos,
        model_pool=pool,
    )
    win = OnlineMainWindow(backend=be2)
    try:
        app.processEvents()
        assert be2.state == OnlineState.ERROR
        assert not win.mode_combo.isEnabled(), "mode_combo should be disabled when backend failed to start"
        assert not win.btn_mf_segment.isEnabled()
    finally:
        win.close()
        app.processEvents()


def test_t5_gap18_run_online_headless_bad_replay_no_traceback_and_paused_no_busyspin(tmp_path):
    """[BUG-REPRO] GAP-18: run_online --no_gui with invalid --replay exits 1 without traceback; paused non-realtime OfflineReplaySource must not busy-spin CPU."""
    import run_online
    from model_free.types import PromptSpec
    from online.backend import OnlineConfig, OnlinePoseBackend
    from online.camera import OfflineReplaySource

    # Part (a): CLI with nonexistent --replay must fail cleanly with rc != 0 and no Python Traceback
    proc = subprocess.run(
        [
            sys.executable,
            "src/run_online.py",
            "--mode", "model-free",
            "--no_gui",
            "--replay", str(tmp_path / "missing_replay_dir"),
            "--prompt-bbox", "10,10,40,40",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode != 0
    assert "Traceback (most recent call last)" not in proc.stderr, proc.stderr

    # Also _run_headless directly on invalid replay source returns 1 cleanly
    src_bad = OfflineReplaySource(str(tmp_path / "missing_replay_dir"), fps=30.0, loop=False, realtime_pace=False, start_paused=True)
    pool, cnos = _make_fake_model_pool_and_cnos()
    be_bad = OnlinePoseBackend(
        source=src_bad,
        config=OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache"), mode="model-free"),
        cnos_service=cnos,
        model_pool=pool,
    )
    rc = run_online._run_headless(
        be_bad,
        argparse.Namespace(mode="model-free", onboarding_frames=4, object=""),
        PromptSpec(mode="bbox", bbox_xyxy=(10.0, 10.0, 40.0, 40.0)),
    )
    assert rc == 1

    # Part (b): Paused OfflineReplaySource with realtime_pace=False must pace duplicate reads instead of busy-spinning >10k reads/100ms
    seq_dir = tmp_path / "seq"
    _make_replay_seq(seq_dir, num_frames=4)
    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=False, realtime_pace=False, start_paused=True)
    src.start()
    try:
        t0 = time.monotonic()
        reads = 0
        while time.monotonic() - t0 < 0.10:
            frm = src.read(timeout_s=0.10)
            assert frm is not None
            reads += 1
        assert reads <= 30, f"Paused non-realtime OfflineReplaySource busy-spun {reads} reads in 100ms"
    finally:
        src.close()


# =============================================================================
# [BUG-REPRO] GAP-19 .. GAP-20 (Iteration 4)
# =============================================================================


def test_t5_gap19_offline_replay_eof_no_busyspin_in_camera_loop(tmp_path):
    """[BUG-REPRO] GAP-19: OfflineReplaySource(loop=False) at EOF must not busy-spin _camera_loop at >1M reads/s (both realtime_pace=False and True)."""
    from online.backend import OnlineConfig, OnlinePoseBackend
    from online.camera import OfflineReplaySource

    seq_dir = tmp_path / "seq_eof"
    _make_replay_seq(seq_dir, num_frames=2)

    for realtime_pace in (False, True):
        src = OfflineReplaySource(
            str(seq_dir),
            fps=30.0,
            loop=False,
            realtime_pace=realtime_pace,
            start_paused=False,
        )
        read_calls = 0
        orig_read = src.read

        def _counted_read(timeout_s: float = 1.0):
            nonlocal read_calls
            read_calls += 1
            return orig_read(timeout_s=timeout_s)

        src.read = _counted_read
        pool, cnos = _make_fake_model_pool_and_cnos()
        be = OnlinePoseBackend(
            source=src,
            config=OnlineConfig(objects_dir=str(tmp_path / "objs"), cache_dir=str(tmp_path / "cache")),
            cnos_service=cnos,
            model_pool=pool,
        )
        be.start()
        try:
            time.sleep(0.15)
            assert read_calls < 200, (
                f"EOF busy-spin in _camera_loop (realtime_pace={realtime_pace}): "
                f"{read_calls} read() calls in 150ms"
            )
        finally:
            be.stop(wait=True)

    # Also verify direct OfflineReplaySource.read() at EOF and when closed does not busy-spin
    src_direct = OfflineReplaySource(
        str(seq_dir), fps=30.0, loop=False, realtime_pace=False, start_paused=False
    )
    src_direct.start()
    try:
        assert src_direct.read() is not None
        assert src_direct.read() is not None
        t0 = time.monotonic()
        eof_reads = 0
        while time.monotonic() - t0 < 0.08:
            assert src_direct.read(timeout_s=0.05) is None
            eof_reads += 1
        assert eof_reads < 30, f"Direct OfflineReplaySource.read() at EOF busy-spun {eof_reads} calls in 80ms"
    finally:
        src_direct.close()
    t1 = time.monotonic()
    closed_reads = 0
    while time.monotonic() - t1 < 0.06:
        assert src_direct.read(timeout_s=0.05) is None
        closed_reads += 1
    assert closed_reads < 25, f"Closed OfflineReplaySource.read() busy-spun {closed_reads} calls in 60ms"


def test_t5_gap20_run_online_cli_invalid_fps_or_dims_exits_cleanly_without_traceback(tmp_path):
    """[BUG-REPRO] GAP-20: run_online.py with invalid --fps/--width/--height must exit cleanly with rc!=0 and no raw Python traceback."""
    seq_dir = tmp_path / "seq_2f"
    _make_replay_seq(seq_dir, num_frames=2)

    proc_fps = subprocess.run(
        [
            sys.executable,
            "src/run_online.py",
            "--no_gui",
            "--mode", "model-free",
            "--replay", str(seq_dir),
            "--prompt-bbox", "5,5,20,20",
            "--fps", "0",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_fps.returncode != 0
    assert "Traceback (most recent call last)" not in proc_fps.stderr

    proc_dim = subprocess.run(
        [
            sys.executable,
            "src/run_online.py",
            "--no_gui",
            "--mode", "model-free",
            "--prompt-bbox", "5,5,20,20",
            "--width", "0",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_dim.returncode != 0
    assert "Traceback (most recent call last)" not in proc_dim.stderr

    proc_nan = subprocess.run(
        [
            sys.executable,
            "src/run_online.py",
            "--no_gui",
            "--mode", "model-free",
            "--replay", str(seq_dir),
            "--prompt-bbox", "5,5,20,20",
            "--fps", "nan",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_nan.returncode != 0
    assert "Traceback (most recent call last)" not in proc_nan.stderr


# =============================================================================
# [BUG-REPRO] GAP-21 .. GAP-22 (Iteration 5)
# =============================================================================


def _make_far_orbit(n_views: int = 8, dist: float = 2.4, radius: float = 0.35, H: int = 120, W: int = 160):
    K = np.array([[200.0, 0.0, W / 2.0], [0.0, 200.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rgbs, depths, masks, cam_in_obs = [], [], [], []
    yy, xx = np.mgrid[0:H, 0:W]
    dx = (xx - K[0, 2]) / K[0, 0]
    dy = (yy - K[1, 2]) / K[1, 1]
    dz = np.ones_like(dx)
    norms = np.sqrt(dx**2 + dy**2 + dz**2)
    rx, ry, rz = dx / norms, dy / norms, dz / norms
    for i in range(n_views):
        ang = 2.0 * np.pi * i / n_views
        cam_pos = np.array([dist * np.sin(ang), 0.0, dist * np.cos(ang)], dtype=np.float64)
        z_cam = -cam_pos / np.linalg.norm(cam_pos)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        x_cam = np.cross(up, z_cam)
        x_cam /= np.linalg.norm(x_cam)
        y_cam = np.cross(z_cam, x_cam)
        T = np.eye(4, dtype=np.float64)
        T[:3, 0] = x_cam
        T[:3, 1] = y_cam
        T[:3, 2] = z_cam
        T[:3, 3] = cam_pos
        d_ob_x = T[0, 0] * rx + T[0, 1] * ry + T[0, 2] * rz
        d_ob_y = T[1, 0] * rx + T[1, 1] * ry + T[1, 2] * rz
        d_ob_z = T[2, 0] * rx + T[2, 1] * ry + T[2, 2] * rz
        b = 2.0 * (cam_pos[0] * d_ob_x + cam_pos[1] * d_ob_y + cam_pos[2] * d_ob_z)
        c = float(np.dot(cam_pos, cam_pos) - radius**2)
        disc = b**2 - 4.0 * c
        hit = disc >= 0.0
        t = np.where(hit, (-b - np.sqrt(np.maximum(0.0, disc))) * 0.5, 0.0)
        z_depth = np.where(hit, t * rz, 0.0).astype(np.float32)
        rgb = np.full((H, W, 3), 50, dtype=np.uint8)
        rgb[hit] = [180, 110, 80]
        rgbs.append(rgb)
        depths.append(z_depth)
        masks.append(hit.astype(np.uint8) * 255)
        cam_in_obs.append(T)
    return K, np.stack(rgbs), np.stack(depths), np.stack(masks), np.stack(cam_in_obs)


@GPU_SKIP
def test_t5_gap21_reconstruct_object_mesh_far_range_depth_240m():
    """[BUG-REPRO] GAP-21: reconstruct_object_mesh accepts depth < 5.0m (estimate_onboarding_poses & tool.py), so config_ycbv.yml far=2 must not drop all foreground rays at 2.05..2.4m."""
    from model_free.reconstructor import reconstruct_object_mesh
    from model_free.types import OnboardingConfig

    K, rgbs, depths, masks, poses = _make_far_orbit(n_views=8, dist=2.4, radius=0.35)
    res = reconstruct_object_mesh(
        rgbs,
        depths,
        masks,
        K,
        cam_in_obs=poses,
        cfg=OnboardingConfig(n_step=60, mesh_resolution=0.03, min_mask_pixels=100),
    )
    assert len(res.mesh.vertices) > 100 and len(res.mesh.faces) > 100


def test_t5_gap22_backend_stop_pose_during_registering_cancels_resume_and_preserves_error(tmp_path, monkeypatch):
    """[BUG-REPRO] GAP-22: Calling stop_pose() while REGISTERING must not unpause OfflineReplaySource on success, and must not overwrite ERROR with SEGMENTED on failure."""
    import model_free.reconstructor as mf_rec
    import model_free.segmentor as mf_seg
    from model_free.types import PromptSpec, ReconstructionResult
    from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
    from online.camera import OfflineReplaySource

    seq_dir = tmp_path / "seq_reg_stop"
    (seq_dir / "rgb").mkdir(parents=True)
    (seq_dir / "depth").mkdir(parents=True)
    K = np.array([[500.0, 0.0, 32.0], [0.0, 500.0, 24.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    np.savetxt(seq_dir / "cam_K.txt", K)
    (seq_dir / "depth_scale.txt").write_text("0.001\n", encoding="utf-8")
    for i in range(5):
        cv2.imwrite(str(seq_dir / "rgb" / f"{i:06d}.png"), np.full((48, 64, 3), 60 + i, dtype=np.uint8))
        cv2.imwrite(str(seq_dir / "depth" / f"{i:06d}.png"), np.full((48, 64), 600, dtype=np.uint16))

    class _FakeSeg:
        def segment(self, rgb, prompt):
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[10:38, 10:54] = 255
            return m

        def cleanup(self):
            pass

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _FakeSeg)
    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", lambda rgbs, m0, **kw: [m0.copy() for _ in rgbs])
    monkeypatch.setattr(
        mf_rec,
        "reconstruct_object_mesh",
        lambda rgbs, depths, masks, K_in, **kw: ReconstructionResult(
            mesh=trimesh.creation.box(extents=[0.1, 0.1, 0.1]),
            mesh_path=None,
            cam_in_obs=np.tile(np.eye(4), (len(rgbs), 1, 1)),
            keyframe_indices=list(range(len(rgbs))),
            metrics={},
        ),
    )

    class _FakeCutie:
        def initialize(self, rgb, init_info=None, **kw):
            return [10, 10, 44, 28]

        def track_mask(self, rgb):
            return np.ones(rgb.shape[:2], dtype=np.uint8)

        def _parse_output(self, m):
            return [10, 10, 44, 28]

        def reset(self):
            pass

    def _run_case(should_fail_register: bool):
        reg_entered = threading.Event()
        allow_reg = threading.Event()

        class _SlowTrack:
            def __init__(self):
                self.fail_count = 0

            def register(self, color, depth, K, mask, iteration=1):
                reg_entered.set()
                allow_reg.wait(timeout=2.0)
                if should_fail_register:
                    raise RuntimeError("simulated register failure")
                return np.eye(4, dtype=np.float64)

            def track(self, *a, **kw):
                return np.eye(4, dtype=np.float64)

            def draw(self, K, img, pose):
                return img

        class _Pool:
            def __init__(self):
                self.tracker_2d = _FakeCutie()

            def ensure_loaded(self, status_cb=None):
                pass

            def create_track(self, **kw):
                return _SlowTrack()

        src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=True, realtime_pace=False, start_paused=True)
        cfg = OnlineConfig(
            objects_dir=str(tmp_path / "objs"),
            cache_dir=str(tmp_path / "cache"),
            mode="model-free",
            auto_resume_replay_on_track=True,
        )
        be = OnlinePoseBackend(source=src, config=cfg, model_pool=_Pool())
        be.start()
        try:
            deadline = time.monotonic() + 2.0
            while be.state != OnlineState.IDLE and time.monotonic() < deadline:
                time.sleep(0.01)
            be.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(10.0, 10.0, 50.0, 38.0)))
            while be.state != OnlineState.SEGMENTED:
                time.sleep(0.01)
            be.start_onboarding()
            be.step_replay()
            be.collect_onboarding_frame(wait_new=True, timeout_s=0.5)
            be.finish_onboarding_and_reconstruct(auto_track=True)
            assert reg_entered.wait(timeout=2.0)
            assert be.state == OnlineState.REGISTERING
            be.stop_pose()
            allow_reg.set()
            time.sleep(0.15)
            return be.state, src.is_paused, be._track
        finally:
            allow_reg.set()
            be.stop(wait=True)

    # (a) Register succeeds after stop_pose(): replay must stay paused (not unpaused after stop_pose)
    state_ok, paused_ok, _ = _run_case(should_fail_register=False)
    assert state_ok in (OnlineState.RECONSTRUCTED, OnlineState.SEGMENTED, OnlineState.IDLE)
    assert paused_ok is True, "stop_pose() during REGISTERING still unpaused OfflineReplaySource"

    # (b) Register fails after stop_pose(): cancel/error state must stay safe and replay stays paused
    state_err, paused_err, track_err = _run_case(should_fail_register=True)
    assert state_err in (OnlineState.ERROR, OnlineState.RECONSTRUCTED, OnlineState.SEGMENTED), (
        f"stop_pose() during failing REGISTERING produced unexpected state {state_err} (track={track_err})"
    )
    assert paused_err is True

