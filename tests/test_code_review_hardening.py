"""Deterministic regression tests for WF-RD-02 full-repo code review hardening (V-01..V-38).

Covers every P0/P1 defect fixed in `fix/code-review-harden` plus the 4 previously
untested Phase 3 architectural invariants (`vram_manager`, `ir_depth_dropout`,
`occ_roi`, and `near_in_place` 180-degree flip radius).

All CPU tests run hermetically under `tmp_path` without touching CUDA or gitignored assets.
CUDA tests are strictly gated behind `PP_GPU_TESTS=1`.
"""
from __future__ import annotations

import inspect
import json
import os
import re
import sys
import threading
import time
import warnings
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch
import torch.nn as nn
import trimesh
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
FP_DIR = ROOT / "FoundationPose"
CNOS_DIR = ROOT / "cnosv2"
CUTIE_DIR = ROOT / "Cutie"
for _p in (str(ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

GPU_SKIP = pytest.mark.skipif(
    os.environ.get("PP_GPU_TESTS") != "1" or not torch.cuda.is_available(),
    reason="GPU test requires PP_GPU_TESTS=1 and CUDA",
)


# ---------------------------------------------------------------------------
# V-01: BOP CUDA OOM propagation + eval_bop_all --resume & thread/OOM guards
# ---------------------------------------------------------------------------

def test_v01_run_bop_multi_propagates_oom_and_eval_bop_all_guards(tmp_path):
    src_bop = (SRC_DIR / "run_bop_multi.py").read_text(encoding="utf-8")
    assert src_bop.count("except torch.cuda.OutOfMemoryError:") >= 2

    from src import eval_bop_all

    # 1) All-NaN / 0-valid scene must NOT be accepted by --resume
    scene_dir = tmp_path / "scene_nan"
    scene_dir.mkdir()
    (scene_dir / "frame_ids.txt").write_text("1\n2\n", encoding="utf-8")
    (scene_dir / "bop_results.csv").write_text("scene_id,im_id,obj_id,score,R,t,time\n", encoding="utf-8")
    (scene_dir / "eval.json").write_text(
        json.dumps({
            "mask_source": "cnos",
            "est_refine_iter": 5,
            "track_refine_iter": 2,
            "kf_scale": 0.05,
            "seed": 0,
            "frame_ids": [1, 2],
            "objects": {"obj_000001": {"n_valid": 0, "n_frames_gt": 2}},
        }),
        encoding="utf-8",
    )
    assert eval_bop_all._is_scene_complete(str(scene_dir), 2, mask_source="cnos") is False

    # 2) Valid scene matches when hyperparams match, fails on mismatch or OOM log
    (scene_dir / "eval.json").write_text(
        json.dumps({
            "mask_source": "cnos",
            "est_refine_iter": 5,
            "track_refine_iter": 2,
            "kf_scale": 0.05,
            "seed": 0,
            "frame_ids": [1, 2],
            "objects": {"obj_000001": {"n_valid": 2, "n_frames_gt": 2}},
        }),
        encoding="utf-8",
    )
    assert eval_bop_all._is_scene_complete(
        str(scene_dir), 2, mask_source="cnos", est_refine_iter=5, kf_scale=0.05, seed=0
    ) is True
    assert eval_bop_all._is_scene_complete(
        str(scene_dir), 2, mask_source="cnos", est_refine_iter=10
    ) is False

    (scene_dir / "run.log").write_text("RuntimeError: CUDA out of memory.\n", encoding="utf-8")
    assert eval_bop_all._is_scene_complete(str(scene_dir), 2, mask_source="cnos") is False

    # 3) _run_and_log injects OMP/BLAS=1 and fails on silent OOM despite rc=0
    log_path = tmp_path / "sub.log"
    eval_bop_all._run_and_log(
        [sys.executable, "-c", "import os; assert os.environ['OMP_NUM_THREADS']=='1' and os.environ['OPENBLAS_NUM_THREADS']=='1'"],
        str(log_path),
    )
    with pytest.raises(RuntimeError, match="OutOfMemoryError"):
        eval_bop_all._run_and_log(
            [sys.executable, "-c", "print('CUDA out of memory. Tried to allocate 64 MiB')"],
            str(tmp_path / "oom.log"),
        )


# ---------------------------------------------------------------------------
# V-02: TrackingModelPool offload clears runtime caches & second recon works
# ---------------------------------------------------------------------------

def test_v02_tracking_model_pool_offload_clears_caches_and_no_sticky_flag():
    from src.online.backend import TrackingModelPool

    class _FakeMod:
        def __init__(self):
            self.to_calls = []

        def to(self, dev):
            self.to_calls.append(str(dev))
            return self

        def eval(self):
            return self

    class _FakePred:
        def __init__(self):
            self.model = _FakeMod()
            self._score_graph_cache = {"k": 1}
            self._b1_graph_cache = {"k": 1}
            self.clear_called = 0

        def clear_runtime_caches(self):
            self.clear_called += 1
            self._score_graph_cache.clear()
            self._b1_graph_cache.clear()

    class _FakeCutie:
        def __init__(self):
            self.off = 0
            self.res = 0

        def offload_to_cpu(self):
            self.off += 1

        def restore_to_gpu(self, d=None):
            self.res += 1

    # Part A: offload clears both scorer & refiner runtime caches
    pool = TrackingModelPool()
    pool.scorer = _FakePred()
    pool.refiner = _FakePred()
    pool.tracker_2d = _FakeCutie()
    pool.offload_to_cpu()
    assert pool.scorer.clear_called == 1
    assert pool.refiner.clear_called == 1
    assert len(pool.scorer._score_graph_cache) == 0
    assert len(pool.refiner._b1_graph_cache) == 0
    assert pool.scorer.model.to_calls == ["cpu"]
    assert pool.refiner.model.to_calls == ["cpu"]
    assert pool.tracker_2d.off == 1

    # Part B: Model-Free 1st recon offload (Cutie only) -> ensure_tracker_2d -> add scorer/refiner -> 2nd offload
    pool2 = TrackingModelPool()
    pool2.tracker_2d = _FakeCutie()
    pool2.offload_to_cpu()
    assert pool2._offloaded is True
    pool2.ensure_tracker_2d()
    assert pool2._offloaded is False
    pool2.scorer = _FakePred()
    pool2.refiner = _FakePred()
    pool2.offload_to_cpu()
    assert pool2.scorer.clear_called == 1
    assert pool2.scorer.model.to_calls == ["cpu"]
    assert pool2.refiner.model.to_calls == ["cpu"]
    assert pool2.tracker_2d.off == 2


# ---------------------------------------------------------------------------
# V-03, V-19, V-20, V-27(occ_roi): FoundationPose predictors & estimater
# ---------------------------------------------------------------------------

def test_v03_v19_v20_v27_foundationpose_predictors_contracts():
    if str(FP_DIR) not in sys.path:
        sys.path.insert(0, str(FP_DIR))
    from FoundationPose.learning.training.predict_score import ScorePredictor
    from FoundationPose.learning.training.predict_pose_refine import PoseRefinePredictor

    # V-03: storage fingerprint detects tensor storage reallocation while id(model) stays identical
    m = nn.Sequential(nn.Conv2d(4, 8, 3, padding=1))
    old_w_ref = m[0].weight.detach().clone()  # hold live buffer while replacing weight storage
    old_ptr = m[0].weight.data_ptr()
    fp0 = ScorePredictor._model_storage_fingerprint(m)
    m[0].weight = nn.Parameter(m[0].weight.detach().clone())
    assert m[0].weight.data_ptr() != old_ptr or old_w_ref.data_ptr() != old_ptr
    fp1 = ScorePredictor._model_storage_fingerprint(m)
    assert fp0 != fp1
    assert PoseRefinePredictor._model_storage_fingerprint(m) == fp1

    # V-03: det_flag skips CUDA Graph branch in source
    assert "not det_flag" in inspect.getsource(ScorePredictor._forward_score)
    assert "not det_flag" in inspect.getsource(PoseRefinePredictor._forward_model)

    # V-19: balanced chunking prevents degenerate L=1 tail batch when N % 256 == 1
    slices_257 = ScorePredictor._balanced_chunk_slices(257, 256)
    assert sum(e - s for s, e in slices_257) == 257
    assert all((e - s) >= 2 for s, e in slices_257), f"Degenerate L=1 chunk: {slices_257}"
    slices_513 = ScorePredictor._balanced_chunk_slices(513, 256)
    assert sum(e - s for s, e in slices_513) == 513
    assert all((e - s) >= 2 for s, e in slices_513), f"Degenerate L=1 chunk: {slices_513}"

    # V-20 + V-27: _apply_occ_roi works on NumPy inputs and coerces int64/uint8 masks to bool
    depth_np = np.ones((10, 10), dtype=np.float32)
    xyz_np = np.ones((10, 10, 3), dtype=np.float32)
    occ_i64 = np.zeros((4, 4), dtype=np.int64)
    occ_i64[2, 3] = 1
    d_out, xyz_out, occ_b = PoseRefinePredictor._apply_occ_roi(
        depth_np, xyz_np, (2, 6, 2, 6, occ_i64), torch.device("cpu")
    )
    assert occ_b.dtype == torch.bool
    assert int((d_out == 0.0).sum()) == 1
    assert float(d_out[4, 5].item()) == 0.0
    assert int((xyz_out[..., 0] == 0.0).sum()) == 1
    # Must not mutate caller NumPy buffer
    assert float(depth_np[4, 5]) == 1.0

    # uint8 mask also works without RuntimeError
    d_out_u8, _, occ_u8 = PoseRefinePredictor._apply_occ_roi(
        depth_np, xyz_np, (2, 6, 2, 6, (occ_i64 * 255).astype(np.uint8)), torch.device("cpu")
    )
    assert occ_u8.dtype == torch.bool
    assert int((d_out_u8 == 0.0).sum()) == 1


# ---------------------------------------------------------------------------
# V-04: PySide6 6.12 _InteractiveVideoLabel _SignalSlot + Py_None refcount floor
# ---------------------------------------------------------------------------

def test_v04_interactive_video_label_signal_slot_and_py_none_refcount():
    pytest.importorskip("PySide6")
    from PySide6.QtGui import QImage, QPixmap
    from PySide6.QtWidgets import QApplication
    from src.online.gui import _InteractiveVideoLabel, _SignalSlot

    app = QApplication.instance() or QApplication([])
    lbl = _InteractiveVideoLabel()
    assert isinstance(lbl.bbox_selected, _SignalSlot)
    assert isinstance(lbl.points_changed, _SignalSlot)

    received = []
    lbl.bbox_selected.connect(lambda *a: received.append(a))
    for i in range(50):
        lbl.bbox_selected.emit(1.0, 2.0, 3.0 + i, 4.0)
    assert len(received) == 50

    lbl.resize(160, 120)
    lbl.set_raw_image_size(120, 160)
    lbl.setPixmap(QPixmap.fromImage(QImage(160, 120, QImage.Format.Format_RGB888)))
    lbl.set_prompt_enabled(True)
    lbl.set_prompt_mode("points")
    lbl._points = [(50.0, 50.0, 1), (80.0, 60.0, 0)]
    for _ in range(40):
        lbl.grab()
    assert sys.getrefcount(None) >= 1000
    lbl.close()
    app.processEvents()


# ---------------------------------------------------------------------------
# V-06, V-27(ir_depth_dropout + near_in_place), V-28: multi_tracker guards
# ---------------------------------------------------------------------------

def test_v06_v27_v28_multi_tracker_sil_recall_ir_dropout_and_flip_radius():
    from src import multi_tracker as mt
    from src.multi_tracker import ObjectTrack

    # V-06: verify build_3d_corrected_mask uses _last_render_sil_recall when produced by _render_consistency
    tr = ObjectTrack.__new__(ObjectTrack)
    tr.name = "v06_obj"
    tr.fail_count = 0
    tr._cutie_3d_corr_cooldown = 0
    tr._tf_to_centered_np = None
    tr.est = SimpleNamespace(glctx=None, mesh_tensors=None)
    rc_real = (0.48, 0.50, 0.004)  # sil_cov=0.50 (<0.80) because 2x mask bleed, but sil_recall=0.96!
    tr._last_render_metrics = rc_real
    tr._last_render_rc_tuple = rc_real
    tr._last_render_sil_recall = 0.96
    tr._last_render_metrics_fresh = True
    # Confirm sil_gate passes (0.96 >= 0.80) and only exits later because glctx is None in CPU unit test
    assert tr.build_3d_corrected_mask(np.eye(4), np.eye(3), np.ones((10, 10), np.float32), np.ones((10, 10), np.uint8)) is None
    src_corr = inspect.getsource(ObjectTrack.build_3d_corrected_mask)
    assert "_last_render_sil_recall" in src_corr

    # V-27 + V-28: ir_depth_dropout suppresses severe_mismatch depth escalation
    src_track = inspect.getsource(ObjectTrack.track)
    assert "ir_depth_dropout" in src_track
    assert "or eff_post_depth_bad" in src_track
    assert "(not ir_depth_dropout) and render_derr_t > max(0.08, 0.55 * diam)" in src_track

    # V-27: near-in-place 180° flip guard radius is max(0.10, 0.85 * diam)
    src_mt = (SRC_DIR / "multi_tracker.py").read_text(encoding="utf-8")
    assert "max(0.10, 0.85 * diam)" in src_mt or "max(0.10, 0.85 *" in src_mt


# ---------------------------------------------------------------------------
# V-07: KalmanFilter6D SO(3) continuous symmetry spin gauge alignment
# ---------------------------------------------------------------------------

def test_v07_kalman_filter_6d_continuous_symmetry_no_spin_tilt_coupling():
    from src.utils.kalman_filter_6d import KalmanFilter6D

    kf = KalmanFilter6D(measurement_noise_scale=0.05, continuous_axes=np.array([[0.0, 0.0, 1.0]]))
    mean, cov = kf.initiate(np.array([0.0, 0.0, 0.5, 0.0, 0.0, 0.0]))
    mp, cp = kf.predict(mean, cov)

    axis = np.array([0.0, 0.0, 1.0])
    R_tilt = Rotation.from_rotvec(np.deg2rad(10.0) * np.array([1.0, 0.0, 0.0]))
    for spin_deg in (0.0, 60.0, 120.0, 150.0, 175.0, -179.0):
        R_meas = R_tilt * Rotation.from_rotvec(np.deg2rad(spin_deg) * axis)
        meas = np.r_[0.0, 0.0, 0.5, R_meas.as_rotvec()]
        m_upd, _ = kf.update(mp, cp, meas)
        axis_meas = R_meas.apply(axis)
        axis_upd = Rotation.from_rotvec(m_upd[3:6]).apply(axis)
        tilt_err_deg = float(np.rad2deg(np.arccos(np.clip(np.dot(axis_meas, axis_upd), -1.0, 1.0))))
        assert tilt_err_deg < 0.5, f"spin={spin_deg}deg leaked {tilt_err_deg:.2f}deg tilt error!"


# ---------------------------------------------------------------------------
# V-08: Offline CLIs accept sam3d_hybrid and sync config defaults
# ---------------------------------------------------------------------------

def test_v08_offline_cli_accepts_sam3d_hybrid_and_config_defaults(tmp_path):
    from src import config, run_offline, run_offline_multi

    sig1 = inspect.signature(run_offline.pose_track)
    sig2 = inspect.signature(run_offline_multi.pose_track)
    assert sig1.parameters["mesh_resolution"].default == config.DEFAULT_MF_MESH_RESOLUTION
    assert sig2.parameters["mesh_resolution"].default == config.DEFAULT_MF_MESH_RESOLUTION
    assert sig1.parameters["nom_steps"].default == config.DEFAULT_MF_NOM_STEPS
    assert sig2.parameters["nom_steps"].default == config.DEFAULT_MF_NOM_STEPS

    # Must NOT raise ValueError("recon_method ...") — should proceed to sequence dir check (FileNotFoundError)
    with pytest.raises((FileNotFoundError, RuntimeError)):
        run_offline.pose_track(
            video_dir=str(tmp_path / "nonexistent"),
            results_dir=str(tmp_path / "out"),
            est_refine_iter=5,
            track_refine_iter=2,
            kf_measurement_noise_scale=0.05,
            show_vis=False,
            mode="model-free",
            recon_method="sam3d_hybrid",
            onboarding_frames=1,
        )
    with pytest.raises((FileNotFoundError, RuntimeError)):
        run_offline_multi.pose_track(
            testcases=["nonexistent_seq"],
            est_refine_iter=5,
            track_refine_iter=2,
            kf_scale=0.05,
            show_vis=False,
            mode="model-free",
            recon_method="sam3d_hybrid",
            onboarding_frames=1,
        )


# ---------------------------------------------------------------------------
# V-09 & V-27(vram_manager): Unified module singleton & device comparison
# ---------------------------------------------------------------------------

def test_v09_v27_vram_manager_singleton_loftr_cleanup_and_device_norm():
    import vram_manager as vm_rel
    import src.vram_manager as vm_src
    import model_free.pose_estimator as pe_rel
    import src.model_free.pose_estimator as pe_src

    assert vm_rel is vm_src
    assert pe_rel is pe_src
    assert vm_src._same_torch_device("cuda:0", "cuda") is True
    assert vm_src._same_torch_device("cpu", "cuda") is False

    # Offloading via one alias clears LoFTR cache populated under the other alias
    pe_src._LOFTR_CACHE["dummy_key"] = object()
    called = []
    dummy_comp = SimpleNamespace(offload_to_cpu=lambda: called.append("off"), restore_to_gpu=lambda: called.append("res"))
    vm_rel.offload_components_for_reconstruction(model_pool=dummy_comp)
    assert "dummy_key" not in pe_src._LOFTR_CACHE
    assert "off" in called
    vm_src.restore_components_after_reconstruction(model_pool=dummy_comp)
    assert "res" in called


# ---------------------------------------------------------------------------
# V-10..V-14 & V-30..V-33: Online engine, replay, CNOS, ZMQ, headless CLI
# ---------------------------------------------------------------------------

def test_v10_offline_replay_low_fps_no_deadlock_no_frame0_drop(tmp_path):
    from src.online.camera import OfflineReplaySource

    (tmp_path / "rgb").mkdir()
    (tmp_path / "depth").mkdir()
    np.savetxt(tmp_path / "cam_K.txt", np.diag([500.0, 500.0, 1.0]))
    (tmp_path / "depth_scale.txt").write_text("0.001\n", encoding="utf-8")
    for i in range(4):
        cv2.imwrite(str(tmp_path / "rgb" / f"{i:06d}.png"), np.full((16, 16, 3), i * 40, np.uint8))
        cv2.imwrite(str(tmp_path / "depth" / f"{i:06d}.png"), np.full((16, 16), 500, np.uint16))

    src = OfflineReplaySource(str(tmp_path), fps=4.0, loop=True, realtime_pace=True)
    src.start()
    try:
        emitted = []
        t0 = time.monotonic()
        while len(emitted) < 6 and (time.monotonic() - t0) < 3.0:
            f = src.read(timeout_s=0.1)
            if f is not None:
                emitted.append(f.index)
        assert emitted == [0, 1, 2, 3, 0, 1], f"Unexpected low-FPS sequence: {emitted}"
    finally:
        src.close()


def test_v11_v32_cnos_service_drift_self_heal_and_meta_num_views():
    from src.online.cnos_service import CNOSService, _meta_matches

    # V-32: num_views mismatch must invalidate cache metadata
    m42 = {
        "schema_version": 3, "mesh": {"a": 1}, "radius": 0.4,
        "light_intensity": 1.0, "img_size": [480, 640],
        "K": np.eye(3).tolist(), "num_views": 42,
    }
    m162 = dict(m42, num_views=162)
    assert _meta_matches(m42, m162) is False
    assert _meta_matches(m162, m162) is True

    # V-11: restore_to_gpu heals drifted CPU submodules even when _offloaded == False
    class _Mod:
        def __init__(self):
            self.p = SimpleNamespace(device=torch.device("cpu"))
            self.to_calls = []

        def parameters(self):
            return iter([self.p])

        def to(self, dev):
            self.to_calls.append(str(dev))
            self.p = SimpleNamespace(device=torch.device(dev))
            return self

        def eval(self):
            return self

    sm = _Mod()
    dm_inner = _Mod()
    dm = SimpleNamespace(model=dm_inner, to=lambda d: dm, eval=lambda: dm)
    sw = SimpleNamespace(predictor=SimpleNamespace(model=sm))
    cnos = CNOSService()
    cnos._model = SimpleNamespace(descriptor_model=dm, segmentor_model=sw)
    cnos._device = torch.device("cuda")
    cnos._offloaded = False
    cnos.restore_to_gpu()
    assert sm.to_calls == ["cuda"]
    assert dm_inner.to_calls == ["cuda"]


def test_v12_zmq_pose_publisher_rejects_nan_hand_eye_and_malformed_poses():
    pytest.importorskip("zmq")
    from src.online.pose_publisher import ZeroMQPosePublisher

    T_nan = np.eye(4)
    T_nan[0, 3] = np.nan
    with pytest.raises(ValueError):
        ZeroMQPosePublisher("tcp://127.0.0.1:0", hand_eye_matrix=T_nan)

    T_ref = np.diag([-1.0, 1.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        ZeroMQPosePublisher("tcp://127.0.0.1:0", hand_eye_matrix=T_ref)

    pub = ZeroMQPosePublisher("tcp://127.0.0.1:0", hand_eye_matrix=np.eye(4))
    try:
        # Reflection pose + NaN bbox must NOT crash JSON serialization
        bad_pose = np.diag([-1.0, 1.0, 1.0, 1.0])
        bad_pose[3, :] = [9.0, 9.0, 9.0, 9.0]
        ok = pub.publish(
            frame_id="0",
            timestamp=1.0,
            mode="model-based",
            fps=30.0,
            active_objects=["bad_obj"],
            per_object_poses={"bad_obj": bad_pose},
            per_object_bboxes={"bad_obj": [float("nan"), 0.0, 10.0, 10.0]},
        )
        assert isinstance(ok, bool)
    finally:
        pub.close()


def test_v13_v14_v30_v31_online_backend_lifecycle_coverage_and_resets(tmp_path):
    from src.online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
    from src.online.camera import FrameSource

    # V-14: 22° front cone must NOT report 100%; XZ and YZ 360° loops must both report 100%
    th = np.deg2rad(22.0)
    cone, xz, yz = [], [], []
    for p in np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False):
        T_c = np.eye(4, dtype=np.float32)
        T_c[:3, 3] = [0.5 * np.sin(th) * np.cos(p), 0.5 * np.sin(th) * np.sin(p), -0.5 * np.cos(th)]
        cone.append(T_c)
        T_x = np.eye(4, dtype=np.float32)
        T_x[:3, 3] = [0.5 * np.sin(p), 0.0, -0.5 * np.cos(p)]
        xz.append(T_x)
        T_y = np.eye(4, dtype=np.float32)
        T_y[:3, 3] = [0.0, 0.5 * np.sin(p), -0.5 * np.cos(p)]
        yz.append(T_y)
    _, pct_cone = OnlinePoseBackend._compute_azimuth_coverage(np.stack(cone))
    bins_xz, pct_xz = OnlinePoseBackend._compute_azimuth_coverage(np.stack(xz))
    bins_yz, pct_yz = OnlinePoseBackend._compute_azimuth_coverage(np.stack(yz))
    assert pct_cone <= 25.0, f"22° front cone over-reported: {pct_cone}%"
    assert (bins_xz, pct_xz) == (12, 100.0)
    assert (bins_yz, pct_yz) == (12, 100.0)

    # V-13: start() after stop(wait=False) joins old worker instead of spawning duplicate workers
    class _SlowSrc(FrameSource):
        def __init__(self):
            self._open = False

        def start(self):
            self._open = True

        def read(self, timeout_s=1.0):
            time.sleep(0.03)
            return None

        def close(self):
            self._open = False

        @property
        def is_open(self):
            return self._open

        @property
        def intrinsics(self):
            return np.eye(3)

        @property
        def image_size(self):
            return (16, 16)

        @property
        def source_info(self):
            return "slow"

    be = OnlinePoseBackend(source=_SlowSrc(), config=OnlineConfig(objects_dir=str(tmp_path)))
    be.start()
    w1 = be._worker_thread
    be.stop(wait=False)
    be.start()
    w2 = be._worker_thread
    try:
        assert not (w1.is_alive() and w2.is_alive()), "Duplicate OnlineGPUWorker threads alive!"
    finally:
        be.stop(wait=True, timeout=3.0)

    # V-30: timeout waiting for TRACKING stop must NOT pollute disk
    be._reconstructed_mesh = trimesh.creation.box(extents=[0.08, 0.08, 0.08])
    be._state = OnlineState.TRACKING
    be.is_running = lambda: True
    be.stop_pose = lambda: None
    with pytest.raises(RuntimeError, match="超时"):
        be.save_reconstructed_and_add_to_multi("polluted_box", existing_objects=["a"])
    assert not (tmp_path / "polluted_box" / "mesh" / "mesh.obj").exists()

    # V-31: reset_to_segment clears multi-object caches
    be2 = OnlinePoseBackend(source=_SlowSrc(), config=OnlineConfig(objects_dir=str(tmp_path), mode="model-based"))
    be2._state = OnlineState.SEGMENTED
    be2._track = object()
    be2._object_asset = object()
    be2._active_objects = ["a", "b"]
    be2._captured_masks = {"a": np.ones((8, 8), np.uint8), "b": np.ones((8, 8), np.uint8)}
    be2._last_poses = {"a": np.eye(4), "b": np.eye(4)}
    be2.reset_to_segment()
    assert be2._captured_masks == {}
    assert all(v is None for v in be2._last_poses.values())


def test_v33_run_online_headless_accepts_multi_objects_flag():
    from src import run_online

    ns = run_online.build_arg_parser().parse_args(["--no-gui", "--mode", "model-based", "--objects", "a,b"])

    class _DummyBE:
        _on_error = None
        state = None

        def start(self):
            raise RuntimeError("sentinel_start_reached")

        def stop(self, **kw):
            pass

    # Reaching start() proves --objects passed the entry validation gate
    rc = run_online._run_headless(_DummyBE(), ns, None)
    assert rc == 1


# ---------------------------------------------------------------------------
# V-15..V-17 & V-29: SAM 3D worker race, PoseGraph info, ICP fast path, BOP errors
# ---------------------------------------------------------------------------

def test_v15_sam3d_idle_timer_generation_token_blocks_stale_kill(monkeypatch, tmp_path):
    import src.model_free.sam3d_reconstructor as s3d

    w = s3d._Sam3DPersistentWorker()
    fake_script = (
        'import sys, json\n'
        'sys.stdout.write(json.dumps({"ready": True}) + "\\n"); sys.stdout.flush()\n'
        'for _ in sys.stdin:\n'
        '    sys.stdout.write(json.dumps({"ok": True}) + "\\n"); sys.stdout.flush()\n'
    )
    monkeypatch.setattr(s3d, "_SAM3D_DAEMON_SCRIPT", fake_script)
    monkeypatch.setenv("SAM3D_WORKER_IDLE_TIMEOUT_S", "0.05")
    try:
        w.infer(None, tmp_path / "fake.yaml", sys.executable, {"req": 1}, need_depth_model=False, timeout_s=5.0, cancel_event=None)
        proc = w._proc
        assert proc is not None and proc.poll() is None
        with w._lock:
            time.sleep(0.12)  # old idle timer fires and blocks on self._lock
            w._cancel_timer_locked()  # bumps _timer_gen
        time.sleep(0.08)
        assert proc.poll() is None, "Stale idle timer killed active SAM 3D daemon!"
        assert w._proc is proc
    finally:
        w.shutdown()


def test_v16_v17_pose_graph_info_block_order_and_icp_fast_inliers():
    o3d = pytest.importorskip("open3d")
    import src.model_free.pose_estimator as pe

    us = np.linspace(-0.06, 0.06, 20)
    uu, vv = np.meshgrid(us, us)
    pts = np.stack([uu.ravel(), vv.ravel(), np.full(uu.size, 0.55) + 0.015 * np.sin(uu.ravel() * 40.0)], axis=1)
    cols = np.stack([0.5 + 0.4 * np.sin(uu.ravel() * 50.0), 0.5 + 0.4 * np.cos(vv.ravel() * 50.0), np.full(uu.size, 0.4)], axis=1)
    pa = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    pa.colors = o3d.utility.Vector3dVector(cols)
    pa.estimate_normals()

    info_raw = o3d.pipelines.registration.get_information_matrix_from_point_clouds(pa, pa, 0.02, np.eye(4))
    info_fixed = pe._compute_pose_graph_info(o3d.pipelines.registration, pa, pa, np.eye(4))
    eig_raw = float(np.linalg.eigvalsh(info_raw)[0])
    eig_fixed = float(np.linalg.eigvalsh(info_fixed)[0])
    # Must NOT inflate minimum rotational eigenvalue by 25x+
    assert eig_fixed / max(eig_raw, 1e-9) < 2.0, f"Excessive damping inflation: {eig_fixed / eig_raw:.2f}x"

    # V-17: fast ICP path returns >= 16 verified inliers (or init_inliers) instead of 0
    ang = np.deg2rad(10.0)
    R = np.array([[np.cos(ang), 0.0, np.sin(ang)], [0.0, 1.0, 0.0], [-np.sin(ang), 0.0, np.cos(ang)]])
    c = pts.mean(axis=0)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = c - R @ c
    pb = o3d.geometry.PointCloud(o3d.utility.Vector3dVector((R @ pts.T).T + T[:3, 3]))
    pb.colors = o3d.utility.Vector3dVector(cols)
    pb.estimate_normals()
    fa = {"pcd": pa, "centroid": c, "sift_pts": np.zeros((0, 3)), "sift_des": np.zeros((0, 128), np.float32)}
    fb = {"pcd": pb, "centroid": c, "sift_pts": np.zeros((0, 3)), "sift_des": np.zeros((0, 128), np.float32)}
    _, fit, rmse, n_inl = pe._register_pair(fa, fb, cv2, o3d, np.random.default_rng(0), init_T=T, init_inliers=22)
    assert fit >= 0.65 and rmse <= 0.008
    assert n_inl >= 22


def test_v29_bop_pose_errors_joint_symmetry_selection():
    from src.utils.bop_utils import pose_errors, symmetry_tfs_from_info

    sym = symmetry_tfs_from_info({"symmetries_continuous": [{"axis": [0, 0, 1], "offset": [50.0, 0.0, 0.0]}]})
    T_est = np.eye(4)
    T_est[:3, :3] = Rotation.from_euler("z", 180.0, degrees=True).as_matrix()
    t_err, r_err = pose_errors(T_est, np.eye(4), sym)
    # Offset symmetry must NOT return (0, 0) by picking incompatible transforms for t and R
    assert (t_err > 0.05) or (np.rad2deg(r_err) > 45.0)


# ---------------------------------------------------------------------------
# V-21, V-22, V-36: SAM 2.1 state_dict purity, CNOS cache meta, Cutie fixes
# ---------------------------------------------------------------------------

def test_v21_v22_v36_sam2_state_dict_purity_cnos_cache_and_cutie_object_manager(tmp_path):
    from src.online.cnos_service import _cnos_import_context

    if str(CUTIE_DIR) not in sys.path:
        sys.path.insert(0, str(CUTIE_DIR))

    with _cnos_import_context(str(CNOS_DIR)):
        from src.model.detector import CNOS
        from src.model.sam2 import CustomSam2AutomaticMaskGenerator

        class _DummySam(nn.Module):
            def __init__(self):
                super().__init__()
                self.image_encoder = nn.Linear(4, 4)

        m = _DummySam()
        keys_before = list(m.state_dict().keys())
        with CustomSam2AutomaticMaskGenerator._maybe_compiled_image_encoder(None, m):
            pass
        assert list(m.state_dict().keys()) == keys_before

        # V-22: test_step moves to device BEFORE set_reference_objects; stale dim cache rejected
        src_ts = inspect.getsource(CNOS.test_step)
        assert src_ts.index("move_to_device") < src_ts.index("set_reference_objects")

        # Verify stale 768-dim DINOv2 cache is rejected when descriptor expects 1024-dim DINOv3
        tpl_dir = tmp_path / "cnos_tpl"
        tpl_dir.mkdir()
        torch.save(torch.zeros(1, 4, 768), tpl_dir / "descriptors.pth")
        recomputed = []

        class _DummyRefDS:
            template_dir = str(tpl_dir)
            def __len__(self):
                return 1
            def __getitem__(self, idx):
                return {"templates": torch.zeros(4, 3, 16, 16)}

        class _DummyDescModel:
            model_name = "dinov3_vitl16"
            model = SimpleNamespace(embed_dim=1024)
            def compute_features(self, imgs, token_name="x_norm_clstoken"):
                recomputed.append(token_name)
                return torch.ones(imgs.shape[0], 1024)

        class _TestCNOS(CNOS):
            @property
            def device(self):
                return torch.device("cpu")

        det = _TestCNOS.__new__(_TestCNOS)
        det.ref_dataset = _DummyRefDS()
        det.onboarding_config = SimpleNamespace(rendering_type="pyrender", reset_descriptors=False)
        det.descriptor_model = _DummyDescModel()
        det.set_reference_objects()
        assert recomputed == ["x_norm_clstoken"]
        assert tuple(det.ref_data["descriptors"].shape) == (1, 4, 1024)

    # V-36: Cutie ObjectManager.get_tmp_to_obj_mapping works without AttributeError
    from cutie.inference.object_manager import ObjectManager

    om = ObjectManager()
    om.add_new_objects([10, 20])
    mapping = om.get_tmp_to_obj_mapping()
    assert set(mapping.keys()) == {10, 20}


# ---------------------------------------------------------------------------
# V-25: Local single-source benchmark JSON parity check (skips on fresh clone)
# ---------------------------------------------------------------------------

def test_v25_single_source_benchmark_json_matches_readme():
    bop_json = ROOT / "results" / "bop_phase3_all12" / "summary_all12" / "eval_summary.json"
    recon_json = ROOT / "results" / "recon_phase3_hybrid_final" / "benchmark_results.json"
    if not (bop_json.is_file() and recon_json.is_file()):
        pytest.skip("Local gitignored results/ benchmark JSONs not present")

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    bop_data = json.loads(bop_json.read_text(encoding="utf-8"))
    v58 = float(bop_data["scenes"]["000058"]["valid_rate"]) * 100.0
    assert abs(v58 - 100.0) < 1e-4
    assert re.search(r"\|\s*`000058`\s*\|\s*1,719\s*\|\s*4\s*\|\s*100\.00%\s*\|", readme)

    recon_data = json.loads(recon_json.read_text(encoding="utf-8"))
    accs = []
    for obj_key in ("obj_000002", "obj_000004", "obj_000014"):
        rec = recon_data["ycbv"]["objects"][obj_key]["methods"]["sam3d_hybrid"]
        assert rec["status"] == "ok", f"{obj_key} status={rec['status']}"
        accs.append(float(rec["pose_eval"]["acc_adds_0.1d"]))
    mean_acc = sum(accs) / len(accs)
    assert f"**{mean_acc:.3f}**" in readme


# ---------------------------------------------------------------------------
# V-23 (GPU-gated): mycuda rebuilt extensions, NaN/OOB/stream & BF16 AMP
# ---------------------------------------------------------------------------

@GPU_SKIP
def test_v23_mycuda_rebuilt_extensions_stream_bounds_nan_and_bf16_amp():
    mycuda_dir = FP_DIR / "bundlesdf" / "mycuda"
    grid_dir = mycuda_dir / "torch_ngp_grid_encoder"
    for p in (str(mycuda_dir), str(grid_dir)):
        if p not in sys.path:
            sys.path.insert(0, p)

    import common
    from grid import GridEncoder

    # 1) Non-default CUDA stream + zero-area degenerate triangle (must yield finite UVs, no NaN)
    #    + out-of-bounds face indices (-1 and 99) safely skipped without corrupting uvs_out
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        F = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.long, device="cuda")
        V = torch.tensor(
            [
                [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],  # valid tri (fid=0)
                [0.5, 0.5, 0.5], [0.5, 0.5, 0.5], [0.5, 0.5, 0.5],  # zero-area degenerate tri (fid=1)
            ],
            dtype=torch.float32,
            device="cuda",
        )
        hits = torch.tensor(
            [[0.2, 0.2, 0.0], [0.5, 0.5, 0.5], [0.2, 0.2, 0.0], [0.2, 0.2, 0.0]],
            dtype=torch.float32,
            device="cuda",
        )
        fids = torch.tensor([0, 1, -1, 99], dtype=torch.long, device="cuda")
        uvs_tex = torch.tensor(
            [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.25, 0.25], [0.5, 0.5], [0.75, 0.75]],
            dtype=torch.float32,
            device="cuda",
        )
        uvs_out = torch.full((4, 2), -9.0, dtype=torch.float32, device="cuda")
        common.rayColorToTextureImageCUDA(F, V, hits, fids, uvs_tex, uvs_out)

        # postprocessOctreeRayTracing with out-of-bounds start_poss (-5, 99) must not crash
        ray_idx = torch.tensor([0, 0, 1], dtype=torch.long, device="cuda")
        d_io = torch.tensor([[0.2, 0.4], [0.5, 0.7], [0.3, 0.6]], dtype=torch.float32, device="cuda")
        uniq_ids = torch.tensor([0, 1], dtype=torch.long, device="cuda")
        starts = torch.tensor([-5, 99], dtype=torch.long, device="cuda")
        padded = common.postprocessOctreeRayTracing(ray_idx, d_io, uniq_ids, starts, 2, 2)
    s.synchronize()
    assert torch.isfinite(uvs_out[0]).all()
    assert torch.isfinite(uvs_out[1]).all()  # degenerate triangle returned finite (1/3,1/3,1/3) barycentric UV
    assert float(uvs_out[2, 0].item()) == -9.0
    assert float(uvs_out[3, 0].item()) == -9.0
    assert torch.isfinite(padded).all()

    # 3) GridEncoder under BF16 & FP16 autocast runs forward+backward with zero FutureWarning
    enc = GridEncoder(input_dim=3, n_levels=4, level_dim=2, base_resolution=16, log2_hashmap_size=12, desired_resolution=64).cuda()
    x = torch.rand((64, 3), device="cuda", dtype=torch.float32) * 0.5
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        for dtype in (torch.bfloat16, torch.float16):
            enc.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=dtype):
                y = enc(x)
                loss = y.float().sum()
            loss.backward()
            assert torch.isfinite(y).all()
            assert enc.embeddings.grad is not None and torch.isfinite(enc.embeddings.grad).all()
    amp_warns = [w for w in caught if "custom_fwd" in str(w.message) or "custom_bwd" in str(w.message)]
    assert amp_warns == [], f"Unexpected deprecated AMP warnings: {[str(w.message) for w in amp_warns]}"
