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

def test_v06_v27_v28_multi_tracker_sil_recall_ir_dropout_and_flip_radius(monkeypatch):
    from src import multi_tracker as mt
    from src.multi_tracker import ObjectTrack
    from src.utils.kalman_filter_6d import KalmanFilter6D
    from src.utils.pose_utils import mat_to_pose6

    # 1) V-06 + R2 N-13 + N-28: Behavioral execution of build_3d_corrected_mask on CPU
    H, W = 64, 64
    K = np.array([[50.0, 0.0, 32.0], [0.0, 50.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    ren_depth_fake = torch.zeros((1, H, W), dtype=torch.float32)
    ren_depth_fake[0, 12:32, 12:32] = 0.50  # 20x20 = 400 px 3D silhouette

    monkeypatch.setattr(mt.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        mt,
        "_nvdiffrast_render",
        lambda **kw: (None, ren_depth_fake, None),
    )

    tr = ObjectTrack.__new__(ObjectTrack)
    tr.name = "v06_obj"
    tr.fail_count = 0
    tr._cutie_3d_corr_cooldown = 0
    tr._tf_to_centered_np = np.eye(4, dtype=np.float64)
    tr._mesh_diameter = 0.15
    tr.est = SimpleNamespace(glctx=object(), mesh_tensors={"pos": torch.zeros((1, 3), dtype=torch.float32)})

    # Overflowing 2D Cutie mask (20x40 = 800 px = 2x silhouette area): sil_cov=0.50 (<0.80), sil_recall=1.00 (>=0.80)
    mask_overflow = np.zeros((H, W), dtype=np.uint8)
    mask_overflow[12:32, 12:52] = 1
    depth_arr = np.full((H, W), 0.50, dtype=np.float32)

    rc_main = tr._render_consistency(np.eye(4), K, depth_arr, mask_overflow > 0, 0.50, update_support=True)
    assert rc_main[1] < 0.80 and tr._last_render_sil_recall >= 0.99
    tr._last_render_metrics = rc_main
    tr._last_render_metrics_fresh = True

    # R2 N-13: auxiliary update_support=False probe must NOT clobber _last_render_sil_recall / _last_render_rc_tuple
    mask_aux = np.zeros((H, W), dtype=np.uint8)
    mask_aux[0:6, 0:6] = 1
    _ = tr._render_consistency(np.eye(4), K, depth_arr, mask_aux > 0, 0.50, update_support=False)
    assert tr._last_render_rc_tuple == rc_main
    assert tr._last_render_sil_recall >= 0.99

    corr = tr.build_3d_corrected_mask(np.eye(4), K, depth_arr, mask_overflow)
    assert corr is not None and int(np.count_nonzero(corr)) == 400

    # Low sil_recall (<0.80) must be rejected and return None
    tr._cutie_3d_corr_cooldown = 0
    tr._last_render_sil_recall = 0.50
    assert tr.build_3d_corrected_mask(np.eye(4), K, depth_arr, mask_overflow) is None

    # 2) V-27 + V-28 + N-28: Behavioral ObjectTrack.track() test for ir_depth_dropout & near-in-place 180° flip radius
    diam = 0.25  # 0.85 * diam = 0.2125 m (> 0.10 m old cap)
    base_pose = np.eye(4, dtype=np.float64)
    base_pose[:3, 3] = [0.0, 0.0, 0.50]

    def _make_behavioral_track(rereg_pose_fn):
        t = ObjectTrack.__new__(ObjectTrack)
        t.name = "beh_obj"
        t._mesh_diameter = diam
        t._tf_to_centered_np = np.eye(4, dtype=np.float64)
        t._pose_to_orig = lambda m: np.asarray(m, dtype=np.float64).reshape(4, 4)
        t._pose_to_centered = lambda m: np.asarray(m, dtype=np.float64).reshape(4, 4)
        t._mask_erode_kernel = None
        t._erode_mask = lambda m: m
        t._project_points_bbox = lambda pose, K_, H_, W_: [12, 12, 20, 20]
        t._bbox_iou = lambda b1, b2: 1.0
        t._smooth_output = False
        t.kf = KalmanFilter6D(measurement_noise_scale=0.05)
        t.kf_state = t.kf.initiate(mat_to_pose6(base_pose))
        t.pose_last_valid = torch.as_tensor(base_pose, dtype=torch.float32)
        t.fail_count = 0
        t._suspect_streak = 0
        t._bad_track_streak = 0
        t._steady_frame_count = 0
        t._last_render_metrics = None
        t._last_render_metrics_fresh = False
        t._last_render_sil_recall = None
        t._last_render_rc_tuple = None
        t._flip_check_countdown = 100
        t._frames_since_register = 10
        t._flip_vote_axis = -1
        t._flip_vote_count = 0
        t._rereg_cooldown_left = 0
        t._last_rereg_ts = 0.0
        t._rereg_fail_streak = 0
        t._prev_mask_bbox = [12, 12, 20, 20]
        t._last_render_support = (0.9, 0.0)
        t._rereg_calls = 0

        def _fake_track_one(rgb, depth, K, iteration, precomputed_depth_xyz=None):
            t.est.pose_last = torch.as_tensor(base_pose, dtype=torch.float32)
            return base_pose.copy()

        t.est = SimpleNamespace(
            pose_last=torch.as_tensor(base_pose, dtype=torch.float32),
            diameter=diam,
            glctx=object(),
            mesh_tensors={"pos": torch.zeros((1, 3), dtype=torch.float32)},
            track_one=_fake_track_one,
            preprocess_depth_for_tracking=lambda d, K_, device=None: (None, None),
        )

        def _fake_reregister(color, depth, K_, mask, iteration=5, _internal_call=True):
            t._rereg_calls += 1
            p = rereg_pose_fn()
            t.est.pose_last = torch.as_tensor(p, dtype=torch.float32)
            return p.copy()

        t.reregister = _fake_reregister
        t._try_local_recovery = lambda *a, **kw: None
        t._score_candidates = lambda *a, **kw: (0.80, 1.00)
        t._is_pseudo_sym_flip_jump = lambda p1, p2: float(np.trace(p1[:3, :3].T @ p2[:3, :3])) < -0.5
        t._appearance_similarity_batch = lambda *a, **kw: [0.60, 0.61]  # insufficient photo margin
        t._maybe_check_pseudo_sym_flip = lambda *a, **kw: None
        return t

    # Case 2A: IR depth dropout (<15% valid depth inside mask, huge background leak depth 1.50m)
    # 2D/3D align well (sil_cov=1.0, sil_iou=1.0), so ir_depth_dropout suppresses reregister & severe_mismatch
    rgb_zeros = np.zeros((H, W, 3), dtype=np.uint8)
    mask_20 = np.zeros((H, W), dtype=np.uint8)
    mask_20[12:32, 12:32] = 1  # 400 px
    depth_ir_drop = np.zeros((H, W), dtype=np.float32)
    depth_ir_drop[12:14, 12:28] = 1.50  # only 32/400 = 8% valid (<15%), huge background leak
    t_ir = _make_behavioral_track(lambda: base_pose)
    out_ir = t_ir.track(rgb_zeros, depth_ir_drop, K, [12, 12, 20, 20], 2, "0", obj_mask=mask_20)
    assert out_ir is not None
    assert t_ir._rereg_calls == 0, "ir_depth_dropout must suppress background-leakage reregister!"
    assert t_ir._bad_track_streak == 0, "ir_depth_dropout must suppress severe_mismatch streak!"

    # Case 2B: Near-in-place 180° flip guard at 0.15 m jump (0.10 < 0.15 < 0.85 * 0.25 = 0.2125 m)
    flipped_pose = base_pose.copy()
    flipped_pose[:3, :3] = Rotation.from_euler("y", 180.0, degrees=True).as_matrix()
    flipped_pose[:3, 3] = [0.15, 0.0, 0.50]  # 0.15m jump inside 0.85 * diam
    depth_bad_full = np.full((H, W), 0.72, dtype=np.float32)  # 100% valid depth, 0.22m mismatch -> triggers reregister
    t_flip = _make_behavioral_track(lambda: flipped_pose)
    t_flip._suspect_streak = 2  # past debounce
    t_flip._last_render_support = (0.0, 0.0)
    out_flip = t_flip.track(rgb_zeros, depth_bad_full, K, [12, 12, 20, 20], 2, "1", obj_mask=mask_20)
    assert t_flip._rereg_calls == 1
    assert out_flip is not None
    # Guard rejected the 180° flipped candidate and kept the unflipped orientation (det/trace near +3)
    assert float(np.trace(out_flip[:3, :3].T @ base_pose[:3, :3])) > 2.5, (
        "Near-in-place 180° flip inside 0.85 * diam must be rejected when photo margin is insufficient!"
    )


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
# Round-2 Hardening Regressions (N-01..N-22): 100% pure CPU deterministic
# (V-23 + N-11/N-12 mycuda GPU test lives in tests/test_gpu_smoke.py to ensure
# strict zero-overlap partitions and prevent PySide6 6.12 + CUDA co-exit abort.)
# ---------------------------------------------------------------------------

def test_r2_n01_cnos_import_context_unloaded_src_no_sys_modules_poison():
    import subprocess

    for mod_expr in (
        "from redetector import _cnos_import_context",
        "from online.cnos_service import _cnos_import_context",
    ):
        code = "\n".join([
            "import sys",
            f"sys.path.insert(0, {str(SRC_DIR)!r})",
            f"sys.path.append({str(ROOT)!r})",
            mod_expr,
            "assert 'src' not in sys.modules",
            f"with _cnos_import_context({str(CNOS_DIR)!r}):",
            "    from src.utils.bbox_utils import CropResizePad",
            "assert 'src' not in sys.modules",
            "from src.utils.pose_utils import LOST_BBOX",
            "assert len(LOST_BBOX) == 4",
        ])
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert proc.returncode == 0, f"{mod_expr} poisoned sys.modules['src']: {proc.stderr}"


def test_r2_n02_n14_offline_model_free_offloads_shared_sam2_and_syncs_cutie_flags():
    from src.utils.offline_io import offload_cutie_to_cpu, restore_cutie_device

    # N-02: both offline model-free CLIs call offload_components_for_reconstruction before reconstruction
    for fname in ("run_offline.py", "run_offline_multi.py"):
        txt = (SRC_DIR / fname).read_text(encoding="utf-8")
        assert "offload_components_for_reconstruction" in txt, f"{fname} missing shared SAM2 VRAM offload"

    # N-14: offline_io delegates to Cutie.offload_to_cpu / restore_to_gpu keeping _offloaded/_device synced
    class _FakeCutie:
        def __init__(self):
            self._device = torch.device("cuda:0")
            self._offloaded = False
            self.off_calls = 0
            self.res_calls = []
            self.reset_calls = 0

        def offload_to_cpu(self):
            self.off_calls += 1
            self._offloaded = True
            self._device = torch.device("cpu")

        def restore_to_gpu(self, device=None):
            self.res_calls.append(str(device))
            self._offloaded = False
            self._device = torch.device(device or "cuda:0")

        def reset(self):
            self.reset_calls += 1

    c = _FakeCutie()
    saved_dev = offload_cutie_to_cpu(c)
    assert saved_dev == torch.device("cuda:0")
    assert c.off_calls == 1 and c._offloaded is True
    restore_cutie_device(c, saved_dev)
    assert c.res_calls == ["cuda:0"] and c._offloaded is False and c.reset_calls == 1


def test_r2_n03_n15_eval_bop_resume_rejects_partial_obj_ids_and_config_defaults(tmp_path):
    from src import config, eval_bop_all, run_bop_multi

    # N-03: --resume with obj_ids=None (full scene) MUST reject subset eval.json with obj_ids=[2]
    td = tmp_path / "partial_scene"
    td.mkdir()
    (td / "bop_results.csv").write_text("scene_id,im_id,obj_id,score,R,t,time\n", encoding="utf-8")
    (td / "frame_ids.txt").write_text("1\n2\n", encoding="utf-8")
    (td / "eval.json").write_text(
        json.dumps({
            "mask_source": "cnos",
            "est_refine_iter": 5,
            "track_refine_iter": 2,
            "kf_scale": 0.05,
            "seed": 0,
            "obj_ids": [2],
            "frame_ids": [1, 2],
            "objects": {"obj_000002": {"n_frames_gt": 2, "n_valid": 2}},
        }),
        encoding="utf-8",
    )
    assert eval_bop_all._is_scene_complete(
        str(td), 2, mask_source="cnos", est_refine_iter=5, track_refine_iter=2, kf_scale=0.05, seed=0, obj_ids=None
    ) is False
    assert eval_bop_all._is_scene_complete(
        str(td), 2, mask_source="cnos", est_refine_iter=5, track_refine_iter=2, kf_scale=0.05, seed=0, obj_ids=[2]
    ) is True

    # N-15: programmatic run_bop_multi.pose_track defaults match config.py single source
    sig = inspect.signature(run_bop_multi.pose_track)
    assert sig.parameters["est_refine_iter"].default == config.DEFAULT_EST_REFINE_ITER
    assert sig.parameters["track_refine_iter"].default == config.DEFAULT_TRACK_REFINE_ITER
    assert sig.parameters["kf_scale"].default == config.DEFAULT_KF_SCALE


def test_r2_n04_n05_n06_online_vram_restore_multi_tier3_and_cnos_descriptor_drift(monkeypatch):
    from src.online import backend as be_mod
    from src.online.backend import OnlineConfig, OnlinePoseBackend, OnlineState, TrackingModelPool
    from src.online.camera import FrameSource, RGBDFrame
    from src.online.cnos_service import CNOSService

    # N-04A: _init_live_cutie_on_worker restores CPU-offloaded Cutie via ensure_tracker_2d instead of failing
    class _FakeCutie:
        def __init__(self):
            self.dev = "cuda"

        def offload_to_cpu(self):
            self.dev = "cpu"

        def restore_to_gpu(self, d=None):
            self.dev = "cuda"

        def initialize(self, rgb, init_info):
            if self.dev != "cuda":
                raise RuntimeError("CUTIE_STILL_ON_CPU")
            return [0, 0, 8, 8]

    class _DummySrc(FrameSource):
        def start(self):
            pass

        def read(self, timeout_s=1.0):
            return None

        def close(self):
            pass

        @property
        def is_open(self):
            return True

        @property
        def intrinsics(self):
            return np.eye(3)

        @property
        def image_size(self):
            return (16, 16)

        @property
        def source_info(self):
            return "dummy"

    pool = TrackingModelPool()
    pool.tracker_2d = _FakeCutie()
    pool.offload_to_cpu()
    be = OnlinePoseBackend(_DummySrc(), OnlineConfig(), model_pool=pool)
    be._state = OnlineState.ONBOARDING
    fr = RGBDFrame(np.zeros((16, 16, 3), np.uint8), np.ones((16, 16), np.float32), np.eye(3), "0", 0.0)
    vis = be._init_live_cutie_on_worker(
        fr, 1, np.ones((16, 16), np.uint8), session_gen=0, expected_mode="model-based", live_gen=0
    )
    assert vis is not None and be._worker_cutie_failed is False and pool.tracker_2d.dev == "cuda"

    # N-04B: _do_finish_onboarding invokes restore_components_after_reconstruction in finally on cancel/error
    src_onb = inspect.getsource(OnlinePoseBackend._do_finish_onboarding)
    assert "restore_components_after_reconstruction(" in src_onb

    # N-05: Multi-object unregistered track persists fail_count >= 3 and increments on track steps
    tr_ok = SimpleNamespace(
        kf_state=None,
        fail_count=0,
        register=lambda **kw: np.eye(4, dtype=np.float64),
        draw=lambda K_, rgb, pose, **kw: rgb,
    )
    tr_miss = SimpleNamespace(
        kf_state=None,
        fail_count=0,
        register=lambda **kw: (_ for _ in ()).throw(RuntimeError("reg_failed")),
        draw=lambda K_, rgb, pose, **kw: rgb,
    )
    be._active_objects = ["a", "b"]
    be._tracks = {"a": tr_ok, "b": tr_miss}
    be._object_ids = {"a": 1, "b": 2}
    be._captured_masks = {"a": np.ones((16, 16), np.uint8), "b": np.ones((16, 16), np.uint8)}
    be._captured_frame = fr
    be._latest_frame = fr
    be._latest_frame_seq = 1
    be._state = OnlineState.SEGMENTED
    be._do_start_pose_multi(gen=be._session_gen, pose_gen=be._pose_gen)
    assert tr_miss.fail_count >= 3
    assert be._last_fail_counts["b"] >= 3

    # N-06: CNOSService.segment() & segment_multi() heal when ONLY descriptor_model drifted to CPU
    class _Sub:
        def __init__(self, d):
            self.p = SimpleNamespace(device=torch.device(d))
            self.calls = []

        def parameters(self):
            return iter([self.p])

        def to(self, d):
            self.calls.append(str(d))
            self.p = SimpleNamespace(device=torch.device(d))
            return self

        def eval(self):
            return self

    class _Dets:
        def __init__(self, d):
            self.masks, self.boxes = d["masks"], d["boxes"]

        def __len__(self):
            return len(self.masks)

        def filter(self, idx):
            self.masks, self.boxes = self.masks[idx], self.boxes[idx]

        def add_attribute(self, k, v):
            setattr(self, k, v)

        def to_numpy(self):
            self.masks = self.masks.numpy()
            self.scores = self.scores.numpy()

    class _FakeRefTensor:
        def __init__(self, shape=(4, 4), dev="cpu"):
            self.shape = shape
            self.device = torch.device(dev)

        def to(self, d):
            self.device = torch.device(d)
            return self

        def float(self):
            return torch.ones(self.shape, dtype=torch.float32)

    for multi in (False, True):
        seg_m, desc_m = _Sub("cuda"), _Sub("cpu")
        dw = SimpleNamespace(
            model=desc_m,
            to=lambda d, _m=desc_m: (_m.to(d), dw)[1],
            eval=lambda: dw,
            forward=lambda rgb, dets, _m=desc_m: (
                (_ for _ in ()).throw(RuntimeError("CPU_WEIGHT_MISMATCH"))
                if _m.p.device.type != "cuda"
                else torch.ones((len(dets), 4))
            ),
        )
        sw = SimpleNamespace(
            predictor=SimpleNamespace(model=seg_m),
            generate_masks=lambda rgb: {"masks": torch.ones((1, 8, 8), dtype=torch.bool), "boxes": torch.tensor([[0, 0, 8, 8]])},
        )
        svc = CNOSService()
        svc._model = SimpleNamespace(descriptor_model=dw, segmentor_model=sw)
        svc._device = torch.device("cuda")
        svc._offloaded = False
        svc._detections_cls = _Dets
        svc._metric = lambda a, b: torch.ones((a.shape[0], b.shape[1]))
        svc._ref_feats_cache["a"] = ({}, _FakeRefTensor())
        svc._ref_feats_cache["b"] = ({}, _FakeRefTensor())
        if multi:
            res_map, _, _ = svc.segment_multi(np.zeros((8, 8, 3), np.uint8), ["a", "b"], conf_threshold=0.1)
            assert len(res_map) >= 1
        else:
            res = svc.segment(np.zeros((8, 8, 3), np.uint8), "a", conf_threshold=0.1)
            assert res.best_score > 0.5
        assert desc_m.p.device.type == "cuda" and len(desc_m.calls) >= 1


def test_r2_n07_n08_n09_n18_n19_model_free_pose_graph_order_cpu_tri_iou_and_sam3d_singleton(monkeypatch):
    o3d = pytest.importorskip("open3d")
    import src.model_free.pose_estimator as pe
    from src.model_free.tsdf_reconstructor import compute_reproj_mask_iou
    from src.eval_model_free_recon import _assert_output_dir_not_protected, REPO_ROOT

    # N-07: Open3D 6x6 block order is [rx, ry, rz, tx, ty, tz] (diag[3:] == N); weak_info matches [0.05*3, 5.0*3]
    us = np.linspace(-0.06, 0.06, 16)
    uu, vv = np.meshgrid(us, us)
    pts = np.stack([uu.ravel(), vv.ravel(), np.full(uu.size, 0.5) + 0.01 * np.sin(uu.ravel() * 40.0)], axis=1)
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
    info_raw = o3d.pipelines.registration.get_information_matrix_from_point_clouds(pcd, pcd, 0.02, np.eye(4))
    assert np.allclose(np.diag(info_raw[3:, 3:]), float(len(pts)), atol=1e-3)
    # Degenerate empty cloud falls back to weak_info = diag([0.05, 0.05, 0.05, 5.0, 5.0, 5.0])
    empty_pcd = o3d.geometry.PointCloud()
    weak = pe._compute_pose_graph_info(o3d.pipelines.registration, empty_pcd, empty_pcd, np.eye(4))
    assert np.allclose(np.diag(weak), [0.05, 0.05, 0.05, 5.0, 5.0, 5.0], atol=1e-6)

    # N-08: CPU triangle rasterization yields high IoU even for coarse 8-vertex box mesh
    monkeypatch.setenv("PP_FORCE_CPU_REPROJ", "1")
    box = trimesh.creation.box(extents=[0.10, 0.10, 0.10])
    H, W = 120, 160
    K = np.array([[160.0, 0.0, 80.0], [0.0, 160.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ob_in_cam = np.eye(4, dtype=np.float64)
    ob_in_cam[:3, 3] = [0.0, 0.0, 0.40]
    cam_in_ob = np.linalg.inv(ob_in_cam)[None]
    # Front face at z=0.35m spans x,y in [-0.05, 0.05] -> u in [57, 103], v in [37, 83]
    gt_mask = np.zeros((1, H, W), dtype=bool)
    gt_mask[0, 37:84, 57:104] = True
    iou_cpu = compute_reproj_mask_iou(box, gt_mask, K, cam_in_ob)
    assert iou_cpu > 0.85, f"CPU triangle rasterization failed on coarse box mesh: IoU={iou_cpu:.3f}"

    # N-09: dual-import unification for sam3d_reconstructor._SAM3D_PERSISTENT_WORKER
    import model_free.sam3d_reconstructor as s3d_rel
    import src.model_free.sam3d_reconstructor as s3d_src
    assert s3d_rel is s3d_src
    assert s3d_rel._SAM3D_PERSISTENT_WORKER is s3d_src._SAM3D_PERSISTENT_WORKER

    # N-18: _bake_sam3d_uv_texture has no spurious +0.5 offset in gx_r/gy_r
    s3d_txt = (SRC_DIR / "model_free" / "sam3d_reconstructor.py").read_text(encoding="utf-8")
    assert "(2.0 * (u_uv + 0.5)" not in s3d_txt and "(2.0 * (v_uv + 0.5)" not in s3d_txt

    # N-19: eval_model_free_recon protects assets/objects/tissue in addition to hand_cream
    with pytest.raises(RuntimeError):
        _assert_output_dir_not_protected(REPO_ROOT / "assets" / "objects" / "tissue")


def test_r2_n10_n16_n17_n20_n21_cutie_partial_mask_replay_shape_preview3d_and_h5(tmp_path):
    # N-10: Cutie InferenceCore.step() partial-object mask update triggers need_segment=True
    if str(CUTIE_DIR) not in sys.path:
        sys.path.insert(0, str(CUTIE_DIR))
    from cutie.inference.inference_core import InferenceCore
    from cutie.inference.object_manager import ObjectManager

    src_step = inspect.getsource(InferenceCore.step)
    assert "issubset" in src_step
    om = ObjectManager()
    om.add_new_objects([1, 2])
    assert not set(om.all_obj_ids).issubset({1})
    assert set(om.all_obj_ids).issubset({1, 2, 3})

    # N-16: OfflineReplaySource rejects RGB/Depth resolution mismatch
    from src.online.camera import OfflineReplaySource

    (tmp_path / "rgb").mkdir()
    (tmp_path / "depth").mkdir()
    np.savetxt(str(tmp_path / "cam_K.txt"), np.diag([500.0, 500.0, 1.0]))
    (tmp_path / "depth_scale.txt").write_text("0.001\n", encoding="utf-8")
    cv2.imwrite(str(tmp_path / "rgb" / "000000.png"), np.zeros((32, 48, 3), np.uint8))
    cv2.imwrite(str(tmp_path / "depth" / "000000.png"), np.full((16, 24), 500, np.uint16))
    rs = OfflineReplaySource(str(tmp_path), fps=10.0, loop=False, realtime_pace=False)
    rs.start()
    try:
        with pytest.raises(ValueError, match="分辨率不一致"):
            rs.read(timeout_s=0.5)
    finally:
        rs.close()

    # N-17: OnboardingPreview3DWidget caps scanline expansion at high zoom without hanging
    from PySide6.QtWidgets import QApplication
    from src.online.preview3d import OnboardingPreview3DWidget

    app = QApplication.instance() or QApplication([])
    w3 = OnboardingPreview3DWidget()
    w3.resize(320, 240)
    rng = np.random.default_rng(0)
    v = rng.uniform(-0.1, 0.1, size=(2000, 3)).astype(np.float32)
    f = rng.integers(0, 2000, size=(12000, 3), dtype=np.int32)
    w3._zoom = 6.0
    w3.set_preview_snapshot({"version": 1, "mesh_vertices": v, "mesh_faces": f})
    t0 = time.perf_counter()
    img = w3._render_to_image(320, 240)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    w3.close()
    app.processEvents()
    assert img is not None and dt_ms < 250.0, f"preview3d high-zoom render too slow: {dt_ms:.1f} ms"

    # N-20: Cutie results_utils.py fixed (tmp_id, obj) unpack & queue.task_done() finally guard
    ru_txt = (CUTIE_DIR / "cutie" / "inference" / "utils" / "results_utils.py").read_text(encoding="utf-8")
    assert "for tmp_id, obj in tmp_id_to_obj.items()" in ru_txt
    assert "for obj, tmp_id in tmp_id_to_obj.items()" not in ru_txt

    # N-21: FoundationPose PairH5Dataset.transform_batch preserves CPU device instead of forcing .cuda()
    if str(FP_DIR) not in sys.path:
        sys.path.insert(0, str(FP_DIR))
    from learning.datasets.h5_dataset import PairH5Dataset
    from learning.datasets.pose_dataset import BatchPoseData

    ds = PairH5Dataset({"normalize_xyz": True}, "", mode="test")
    b = BatchPoseData(
        rgbAs=torch.zeros(1, 3, 4, 4),
        rgbBs=torch.zeros(1, 3, 4, 4),
        poseA=torch.eye(4)[None],
        Ks=torch.eye(3)[None],
        xyz_mapAs=torch.zeros(1, 3, 4, 4),
        xyz_mapBs=torch.zeros(1, 3, 4, 4),
        mesh_diameters=torch.ones(1),
    )
    out_b = ds.transform_batch(b, 4, 4)
    assert out_b.rgbAs.device.type == "cpu"
