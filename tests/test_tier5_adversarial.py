"""Tier 5 白盒对抗与高价值回归测试（M5 Phase 2）。

覆盖 G1–G6 定点修复与 G7 高价值边界场景：
- 8 个纯 CPU 测试（默认运行，全部写入 pytest tmp_path，绝不触碰仓库 results/）；
- 3 个 PP_GPU_TESTS=1 门控 GPU 端到端/真模型测试（同样隔离在 tmp_path 沙盒中）。
"""
import json
import os
import re
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial.transform import Rotation

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GPU_SKIP = pytest.mark.skipif(
    os.environ.get("PP_GPU_TESTS") != "1",
    reason="GPU tests require PP_GPU_TESTS=1",
)

DEFAULT_K = np.array(
    [[500.0, 0.0, 32.0], [0.0, 500.0, 24.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


def _make_pose(t=(0.0, 0.0, 0.6), rot_deg=0.0, axis=(0.0, 1.0, 0.0)):
    mat = np.eye(4, dtype=np.float64)
    if rot_deg != 0.0:
        ax = np.asarray(axis, dtype=np.float64)
        ax = ax / np.linalg.norm(ax)
        mat[:3, :3] = Rotation.from_rotvec(ax * np.deg2rad(rot_deg)).as_matrix()
    mat[:3, 3] = np.asarray(t, dtype=np.float64)
    return mat


class _StubScorer:
    def __init__(self, scores_fn=None):
        self.scores_fn = scores_fn

    def predict(self, ob_in_cams=None, **kwargs):
        n = 1 if ob_in_cams is None else len(ob_in_cams)
        if self.scores_fn is not None:
            return self.scores_fn(ob_in_cams), None
        return torch.full((n,), 0.9, dtype=torch.float32), None


class _StubFP:
    def __init__(self, model_pts, model_normals, mesh, symmetry_tfs=None, scorer=None, **kwargs):
        self.mesh = mesh.copy()
        self.diameter = float(np.linalg.norm(mesh.extents))
        self.scorer = scorer if scorer is not None else _StubScorer()
        self.pose_last = None
        self.register_calls = 0
        self.track_one_calls = 0
        self.next_reg_pose = _make_pose((0.0, 0.0, 0.6))
        self.next_track_pose = _make_pose((0.0, 0.0, 0.6))
        self.fail_reg = False

    def get_tf_to_centered_mesh(self):
        return torch.eye(4, dtype=torch.float32)

    def register(self, K, rgb, depth, ob_mask, iteration=5, **kwargs):
        self.register_calls += 1
        if self.fail_reg:
            raise RuntimeError("stub register failure")
        pose = np.asarray(self.next_reg_pose, dtype=np.float64).reshape(4, 4)
        self.pose_last = torch.as_tensor(pose, dtype=torch.float32).reshape(1, 4, 4)
        return pose.copy()

    def track_one(self, rgb, depth, K, iteration, **kwargs):
        self.track_one_calls += 1
        pose = np.asarray(self.next_track_pose, dtype=np.float64).reshape(4, 4)
        self.pose_last = torch.as_tensor(pose, dtype=torch.float32).reshape(1, 4, 4)
        return pose.copy()


def _patch_runner_fp_and_cutie(monkeypatch, module, fake_cutie):
    import multi_tracker
    import VOT
    import FoundationPose.estimater as fp_est

    class _DummyPred:
        def __init__(self, *a, **kw):
            pass

    class _DummyDr:
        @staticmethod
        def RasterizeCudaContext(*a, **kw):
            return object()

    monkeypatch.setattr(multi_tracker, "FoundationPose", _StubFP)
    monkeypatch.setattr(fp_est, "ScorePredictor", _DummyPred)
    monkeypatch.setattr(fp_est, "PoseRefinePredictor", _DummyPred)
    monkeypatch.setattr(fp_est, "dr", _DummyDr)
    if hasattr(module, "ScorePredictor"):
        monkeypatch.setattr(module, "ScorePredictor", _DummyPred)
    if hasattr(module, "PoseRefinePredictor"):
        monkeypatch.setattr(module, "PoseRefinePredictor", _DummyPred)
    if hasattr(module, "dr"):
        monkeypatch.setattr(module, "dr", _DummyDr)
    monkeypatch.setattr(VOT, "Cutie", lambda *a, **kw: fake_cutie)
    if hasattr(module, "Cutie"):
        monkeypatch.setattr(module, "Cutie", lambda *a, **kw: fake_cutie)


def _create_offline_seq(seq_dir, H=48, W=64, num_frames=2, init_mask=None):
    for sub in ("rgb", "depth", "masks", "mesh"):
        (seq_dir / sub).mkdir(parents=True, exist_ok=True)
    np.savetxt(seq_dir / "cam_K.txt", DEFAULT_K)
    (seq_dir / "depth_scale.txt").write_text("0.001\n")
    trimesh.creation.box(extents=[0.1, 0.1, 0.1]).export(str(seq_dir / "mesh" / "mesh.obj"))
    for i in range(num_frames):
        cv2.imwrite(str(seq_dir / "rgb" / f"{i:06d}.png"), np.full((H, W, 3), 20 + i, dtype=np.uint8))
        cv2.imwrite(str(seq_dir / "depth" / f"{i:06d}.png"), np.full((H, W), 600, dtype=np.uint16))
    if init_mask is None:
        init_mask = np.zeros((H, W), dtype=np.uint8)
        init_mask[12:36, 16:48] = 255
    cv2.imwrite(str(seq_dir / "masks" / "000000.png"), init_mask)


# ---------------------------------------------------------------------------
# CPU Adversarial & Regression Tests (8 tests)
# ---------------------------------------------------------------------------


def test_t5_configure_determinism_invalid_seed_no_env_leak(monkeypatch):
    """G1: Invalid seeds must raise ValueError BEFORE polluting PYTHONHASHSEED."""
    from utils.pose_utils import configure_determinism

    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    for bad_seed in (-1, 2**32, True, False, 1.5, "abc", None):
        with pytest.raises(ValueError):
            configure_determinism(bad_seed)
        assert "PYTHONHASHSEED" not in os.environ, f"env leaked for seed={bad_seed!r}"

    # Verify a child Python interpreter still launches cleanly after rejected seeds
    proc = subprocess.run(
        [sys.executable, "-c", "print('OK')"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"


def test_t5_runners_non_native_redetector_mask_resize(tmp_path, monkeypatch):
    """G2: Half-res masks from BaseReDetector (and init_mask in run_offline) resize cleanly via INTER_NEAREST."""
    import run_offline
    import run_offline_multi
    import run_bop_multi
    from redetector import BaseReDetector

    H, W = 48, 64

    class _HalfResRedetector(BaseReDetector):
        def __init__(self, target_ids_to_emit):
            self.target_ids_to_emit = set(target_ids_to_emit)
            self.calls = []

        def detect(self, rgb, target_ids, meshes, cam_K=None):
            self.calls.append(list(target_ids))
            h2, w2 = rgb.shape[0] // 2, rgb.shape[1] // 2
            out = {}
            for oid in target_ids:
                if oid in self.target_ids_to_emit:
                    m = np.zeros((1, h2, w2), dtype=bool)
                    m[0, 4:20, 6:26] = True
                    out[oid] = m
            return out

    # 1. run_offline.py: half-res init_mask (i==0) + half-res redetector (i==1)
    off_seq = tmp_path / "offline_single"
    half_init = np.zeros((H // 2, W // 2), dtype=np.uint8)
    half_init[4:20, 6:26] = 255
    _create_offline_seq(off_seq, H=H, W=W, num_frames=2, init_mask=half_init)
    res_single = tmp_path / "res_single"

    class _CutieSingleLost:
        def __init__(self):
            self.reinit_shapes = []

        def initialize(self, frame, init_info, **kw):
            assert init_info["mask"].shape == (H, W)
            return [12, 8, 40, 32]

        def track_with_mask(self, frame, **kw):
            return [-1, -1, 0, 0], np.zeros((H, W), dtype=np.uint8)

        def reinitialize_object(self, frame, obj_id, mask):
            self.reinit_shapes.append(mask.shape)
            assert mask.shape == (H, W)

    cutie_s = _CutieSingleLost()
    _patch_runner_fp_and_cutie(monkeypatch, run_offline, cutie_s)
    redet_s = _HalfResRedetector([1])
    run_offline.pose_track(
        video_dir=str(off_seq),
        results_dir=str(res_single),
        est_refine_iter=1,
        track_refine_iter=1,
        kf_measurement_noise_scale=0.05,
        show_vis=False,
        redetector=redet_s,
    )
    poses_s = np.load(res_single / "pose.npy")
    bboxes_s = np.loadtxt(res_single / "bbox_2d.txt", dtype=np.int64).reshape(-1, 4)
    assert poses_s.shape == (2, 4, 4) and np.all(np.isfinite(poses_s))
    assert cutie_s.reinit_shapes == [(H, W)]
    assert tuple(bboxes_s[1]) == (12, 8, 40, 32)

    # 2. run_offline_multi.py: i > 0 half-res recovery (redirect src_path to tmp_path)
    multi_root = tmp_path / "multi_sandbox"
    mask_a = np.zeros((H, W), dtype=np.uint8)
    mask_a[8:24, 8:28] = 255
    mask_b = np.zeros((H, W), dtype=np.uint8)
    mask_b[24:44, 32:56] = 255
    _create_offline_seq(multi_root / "offline" / "obj_a", H=H, W=W, num_frames=2, init_mask=mask_a)
    _create_offline_seq(multi_root / "offline" / "obj_b", H=H, W=W, num_frames=2, init_mask=mask_b)
    monkeypatch.setattr(run_offline_multi, "src_path", str(multi_root))

    class _CutieMultiLost:
        def __init__(self):
            self.reinit_shapes = []

        def initialize(self, frame, init_info, **kw):
            self.masks = {oid: (init_info["mask"] == oid) for oid in (1, 2)}
            return [0, 0, 10, 10]

        def track_mask(self, frame):
            # obj 1 lost on frame 1, obj 2 stays tracked
            out = np.zeros((H, W), dtype=np.uint8)
            out[self.masks[2]] = 2
            return out

        def reinitialize_object(self, frame, obj_id, mask):
            self.reinit_shapes.append((obj_id, mask.shape))
            assert mask.shape == (H, W)

    cutie_m = _CutieMultiLost()
    _patch_runner_fp_and_cutie(monkeypatch, run_offline_multi, cutie_m)
    redet_m = _HalfResRedetector([1])
    run_offline_multi.pose_track(
        testcases=["obj_a", "obj_b"],
        est_refine_iter=1,
        track_refine_iter=1,
        kf_scale=0.05,
        show_vis=False,
        redetector=redet_m,
    )
    poses_ma = np.load(multi_root / "results" / "obj_a" / "pose.npy")
    bboxes_ma = np.loadtxt(multi_root / "results" / "obj_a" / "bbox_2d.txt", dtype=np.int64).reshape(-1, 4)
    assert poses_ma.shape == (2, 4, 4) and np.all(np.isfinite(poses_ma))
    assert cutie_m.reinit_shapes == [(1, (H, W))]
    assert tuple(bboxes_ma[1]) == (12, 8, 40, 32)

    # 3. run_bop_multi.py: both cutie (i>0) and cnos (i==0 and i>0) half-res recovery
    bop_root = tmp_path / "bop_half"
    scene_dir = bop_root / "test" / "000048"
    for sub in ("rgb", "depth", "mask_visib"):
        (scene_dir / sub).mkdir(parents=True, exist_ok=True)
    models_dir = bop_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    trimesh.creation.box(extents=[100.0, 100.0, 100.0]).export(str(models_dir / "obj_000001.ply"))
    (models_dir / "models_info.json").write_text(json.dumps({"1": {"diameter": 173.2}}))
    K_list = DEFAULT_K.reshape(9).tolist()
    (scene_dir / "scene_camera.json").write_text(
        json.dumps({str(fid): {"cam_K": K_list, "depth_scale": 0.1} for fid in (1, 2)})
    )
    gt_entry = [{"cam_R_m2c": np.eye(3).reshape(9).tolist(), "cam_t_m2c": [0.0, 0.0, 600.0], "obj_id": 1}]
    (scene_dir / "scene_gt.json").write_text(json.dumps({"1": gt_entry, "2": gt_entry}))
    m_full = np.zeros((H, W), dtype=np.uint8)
    m_full[8:40, 12:52] = 255
    for fid in (1, 2):
        cv2.imwrite(str(scene_dir / "rgb" / f"{fid:06d}.png"), np.full((H, W, 3), 10 + fid, dtype=np.uint8))
        cv2.imwrite(str(scene_dir / "depth" / f"{fid:06d}.png"), np.full((H, W), 6000, dtype=np.uint16))
        cv2.imwrite(str(scene_dir / "mask_visib" / f"{fid:06d}_000000.png"), m_full)

    for mode in ("cutie", "cnos"):
        class _CutieBopLost:
            def __init__(self):
                self.reinit_shapes = []

            def initialize(self, frame, init_info, **kw):
                assert init_info["mask"].shape == (H, W)
                return [0, 0, 10, 10]

            def track_mask(self, frame):
                return np.zeros((H, W), dtype=np.uint8)

            def reinitialize_object(self, frame, obj_id, mask):
                self.reinit_shapes.append(mask.shape)
                assert mask.shape == (H, W)

        cutie_b = _CutieBopLost()
        _patch_runner_fp_and_cutie(monkeypatch, run_bop_multi, cutie_b)
        res_bop = tmp_path / f"res_bop_{mode}"
        run_bop_multi.pose_track(
            dataset_root=str(bop_root),
            scene_name="000048",
            results_dir=str(res_bop),
            obj_ids=[1],
            mask_source=mode,
            est_refine_iter=1,
            track_refine_iter=1,
            show_vis=False,
            redetector=_HalfResRedetector([1]),
        )
        poses_b = np.load(res_bop / "obj_000001" / "pose.npy")
        bboxes_b = np.loadtxt(res_bop / "obj_000001" / "bbox_2d.txt", dtype=np.int64).reshape(-1, 4)
        assert poses_b.shape == (2, 4, 4) and np.all(np.isfinite(poses_b))
        assert cutie_b.reinit_shapes == [(H, W)]
        assert tuple(bboxes_b[1]) == (12, 8, 40, 32)


def test_t5_object_track_rollback_prev_mask_bbox_and_single_render_check(monkeypatch, tmp_path):
    """G3: Rejected jump-gating restores _prev_mask_bbox; fail_count>0 recovery checks render consistency once."""
    import multi_tracker

    monkeypatch.setattr(multi_tracker, "FoundationPose", _StubFP)
    mesh = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    K = np.array([[500.0, 0.0, 160.0], [0.0, 500.0, 120.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    H, W = 240, 320
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    depth = np.full((H, W), 0.6, dtype=np.float32)

    m_orig = np.zeros((H, W), dtype=np.uint8)
    m_orig[95:145, 135:185] = 1
    m_jump = np.zeros((H, W), dtype=np.uint8)
    m_jump[10:60, 10:60] = 1

    # (a-1) Scorer rejects reregister (s_track > s_reg) + severe track_one mismatch -> rollback _prev_mask_bbox
    scorer_reject = _StubScorer(scores_fn=lambda obs: torch.tensor([0.9, 0.1], dtype=torch.float32))
    tr = multi_tracker.ObjectTrack("rollback_rej", mesh, scorer_reject, None, None, 0.05, str(tmp_path / "a1"))
    tr.register(rgb, depth, K, m_orig, iteration=1)
    assert tr._prev_mask_bbox == [135, 95, 50, 50]

    def _bad_render(pose_cent, K_arg, depth_arr, bin_mask, d_med):
        return 0.05, 0.05, 0.25

    monkeypatch.setattr(tr, "_render_consistency", _bad_render)
    out = tr.track(rgb, depth, K, [10, 10, 50, 50], 1, "000001", obj_mask=m_jump)
    assert out is None
    assert tr.fail_count == 1
    assert tr._prev_mask_bbox == [135, 95, 50, 50]

    # (a-2) Scorer accepts reregister (s_reg > s_track), but jump-gate render check rejects -> rollback _prev_mask_bbox
    scorer_accept = _StubScorer(scores_fn=lambda obs: torch.tensor([0.1, 0.9], dtype=torch.float32))
    tr2 = multi_tracker.ObjectTrack("rollback_acc", mesh, scorer_accept, None, None, 0.05, str(tmp_path / "a2"))
    tr2.register(rgb, depth, K, m_orig, iteration=1)
    assert tr2._prev_mask_bbox == [135, 95, 50, 50]

    render_seq = iter([
        (0.05, 0.05, 0.25),   # track_one check
        (0.85, 0.90, 0.005),  # reregister internal check passes
        (0.05, 0.05, 0.25),   # jump-gate post-reregister check rejects
    ])
    monkeypatch.setattr(tr2, "_render_consistency", lambda *a, **kw: next(render_seq))
    out2 = tr2.track(rgb, depth, K, [10, 10, 50, 50], 1, "000001", obj_mask=m_jump)
    assert out2 is None
    assert tr2.fail_count == 1
    assert tr2._prev_mask_bbox == [135, 95, 50, 50]

    # (b) fail_count > 0 recovery branch invokes _render_consistency exactly ONCE (no duplicate call)
    tr3 = multi_tracker.ObjectTrack("single_render", mesh, _StubScorer(), None, None, 0.05, str(tmp_path / "b"))
    tr3.register(rgb, depth, K, m_orig, iteration=1)
    assert tr3.track(rgb, depth, K, [-1, -1, 0, 0], 1, "000001", obj_mask=np.zeros((H, W), dtype=np.uint8)) is None
    assert tr3.fail_count == 1

    render_calls = []

    def _counting_render(*a, **kw):
        render_calls.append(1)
        return 0.90, 0.95, 0.005

    monkeypatch.setattr(tr3, "_render_consistency", _counting_render)
    rec = tr3.track(rgb, depth, K, [135, 95, 50, 50], 1, "000002", obj_mask=m_orig)
    assert rec is not None
    assert tr3.fail_count == 0
    assert len(render_calls) == 1


def test_t5_eval_bop_all_resume_mask_source_and_duplicate_scenes(tmp_path):
    """G4: _is_scene_complete validates mask_source when specified; discover_scenes deduplicates preserving order."""
    import eval_bop_all

    res_dir = tmp_path / "res_000048"
    res_dir.mkdir()
    (res_dir / "frame_ids.txt").write_text("1\n2\n3\n")
    (res_dir / "bop_results.csv").write_text("scene_id,im_id,obj_id,score,R,t,time\n")
    (res_dir / "eval.json").write_text(json.dumps({"mask_source": "cnos", "frame_ids": [1, 2, 3], "objects": {}}))

    assert eval_bop_all._is_scene_complete(str(res_dir), 3, mask_source="cutie") is False
    assert eval_bop_all._is_scene_complete(str(res_dir), 3, mask_source="gt") is False
    assert eval_bop_all._is_scene_complete(str(res_dir), 3, mask_source="cnos") is True
    assert eval_bop_all._is_scene_complete(str(res_dir), 3) is True

    split_dir = tmp_path / "test_all"
    for sid in ("000048", "000049"):
        d = split_dir / sid
        d.mkdir(parents=True)
        (d / "scene_camera.json").write_text("{}")

    assert eval_bop_all.discover_scenes(str(split_dir), ["000048", "000048", " 000048 "]) == ["000048"]
    assert eval_bop_all.discover_scenes(str(split_dir), ["000049", "000048", "000049"]) == ["000049", "000048"]


def test_t5_symmetry_null_offset_and_malformed_bop_discrete(tmp_path):
    """G6: load_offline_symmetry treats offset=null as [0,0,0]; bop_utils validates discrete matrix shapes."""
    from utils.pose_utils import load_offline_symmetry
    from utils.bop_utils import symmetry_tfs_from_info

    seq_a = tmp_path / "seq_null"
    seq_b = tmp_path / "seq_zero"
    seq_a.mkdir()
    seq_b.mkdir()
    (seq_a / "symmetry.json").write_text(
        json.dumps({"unit": "m", "symmetries_continuous": [{"axis": [0, 1, 0], "offset": None}]})
    )
    (seq_b / "symmetry.json").write_text(
        json.dumps({"unit": "m", "symmetries_continuous": [{"axis": [0, 1, 0], "offset": [0.0, 0.0, 0.0]}]})
    )

    tfs_a, axes_a = load_offline_symmetry(str(seq_a))
    tfs_b, axes_b = load_offline_symmetry(str(seq_b))
    assert np.allclose(tfs_a, tfs_b, atol=1e-12)
    assert np.allclose(axes_a, axes_b, atol=1e-12)

    with pytest.raises(ValueError, match="4x4"):
        symmetry_tfs_from_info({"symmetries_discrete": [np.eye(3).tolist()]})

    bad_nan = np.eye(4)
    bad_nan[0, 3] = float("nan")
    with pytest.raises(ValueError, match="4x4"):
        symmetry_tfs_from_info({"symmetries_discrete": [bad_nan.tolist()]})


def test_t5_cnos_discover_instances_fallback_and_missing_ply(tmp_path):
    """G7: _discover_cnos_instances falls back to models/obj_*.ply without targets JSON and filters missing PLYs."""
    import run_bop_multi

    bop_root = tmp_path / "bop_disc"
    models_dir = bop_root / "models"
    models_dir.mkdir(parents=True)
    trimesh.creation.box(extents=[10.0, 10.0, 10.0]).export(str(models_dir / "obj_000005.ply"))
    trimesh.creation.box(extents=[10.0, 10.0, 10.0]).export(str(models_dir / "obj_000002.ply"))
    (models_dir / "obj_invalid.ply").write_text("ignore")

    # No test_targets_bop19.json -> scans models/obj_*.ply in sorted order
    insts_all = run_bop_multi._discover_cnos_instances(str(bop_root), str(models_dir), scene_id=48, obj_ids=None)
    assert [inst.obj_id for inst in insts_all] == [2, 5]

    # Explicit obj_ids with missing PLY (999) and duplicate (5) -> filters missing, deduplicates preserving order
    insts_sel = run_bop_multi._discover_cnos_instances(str(bop_root), str(models_dir), scene_id=48, obj_ids=[5, 999, 2, 5])
    assert [inst.obj_id for inst in insts_sel] == [5, 2]

    # With test_targets_bop19.json containing a missing model ID (999) alongside existing (2)
    (bop_root / "test_targets_bop19.json").write_text(json.dumps([
        {"scene_id": 48, "im_id": 1, "obj_id": 999, "inst_count": 1},
        {"scene_id": 48, "im_id": 1, "obj_id": 2, "inst_count": 1},
    ]))
    insts_tgt = run_bop_multi._discover_cnos_instances(str(bop_root), str(models_dir), scene_id=48, obj_ids=None)
    assert [inst.obj_id for inst in insts_tgt] == [2]


def test_t5_readme_cnos_and_eval_bop_all_synced():
    """G5: README.md documents cutie/gt/cnos --mask_source modes, zero-GT cnos mode, and eval_bop_all.py in layout."""
    with open(os.path.join(ROOT, "README.md"), "r", encoding="utf-8") as f:
        readme = f.read()

    assert "--mask_source cnos" in readme
    assert "--mask_source cutie" in readme
    assert "--mask_source gt" in readme
    assert "`--mask_source cnos`" in readme
    assert "eval_bop_all.py" in readme

    m = re.search(r"^\|\s*`src/`\s*\|(.+)\|$", readme, flags=re.MULTILINE)
    assert m is not None, "Repository Layout missing src/ row"
    assert "eval_bop_all.py" in m.group(1)


def test_t5_pure_inplane_rotation_boundary_cpu(monkeypatch, tmp_path):
    """G7: Pure in-plane 180-deg rotation of a circular-silhouette object with unchanged mask/depth does not trigger reregister."""
    import multi_tracker

    monkeypatch.setattr(multi_tracker, "FoundationPose", _StubFP)
    # Circular disk/cylinder silhouette centered at origin
    mesh = trimesh.creation.cylinder(radius=0.05, height=0.04, sections=32)
    tr = multi_tracker.ObjectTrack("inplane_boundary", mesh, _StubScorer(), None, None, 0.05, str(tmp_path))

    H, W = 120, 160
    K = np.array([[500.0, 0.0, 80.0], [0.0, 500.0, 60.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    depth = np.full((H, W), 0.6, dtype=np.float32)

    yy, xx = np.ogrid[:H, :W]
    mask_disk = (((xx - 80) ** 2 + (yy - 60) ** 2) <= 42**2).astype(np.uint8)
    ys, xs = np.where(mask_disk > 0)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]

    tr.register(rgb, depth, K, mask_disk, iteration=1)
    assert tr.est.register_calls == 1

    # Pure 180-deg in-plane rotation around camera Z axis with identical 2D mask and depth
    tr.est.next_track_pose = _make_pose((0.0, 0.0, 0.6), rot_deg=180.0, axis=(0.0, 0.0, 1.0))
    out = tr.track(rgb, depth, K, bbox, 1, "000001", obj_mask=mask_disk)
    assert out is not None
    assert tr.est.register_calls == 1


# ---------------------------------------------------------------------------
# GPU Adversarial & Regression Tests (3 tests, gated by PP_GPU_TESTS=1)
# ---------------------------------------------------------------------------


@GPU_SKIP
def test_t5_gpu_cutie_simultaneous_dual_reinit_after_long_run():
    """G7 GPU: Dual-object Cutie memory >=15 frames followed by simultaneous same-frame dual reinitialize_object."""
    code = """
import sys, numpy as np
sys.path.insert(0, "src")
from VOT import Cutie

H, W = 240, 320
tracker = Cutie()

def make_frame(b1, b2):
    fr = np.full((H, W, 3), 30, dtype=np.uint8)
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    fr[y1:y1 + h1, x1:x1 + w1] = [220, 40, 40]
    fr[y2:y2 + h2, x2:x2 + w2] = [40, 220, 40]
    m1 = np.zeros((H, W), dtype=bool)
    m1[y1:y1 + h1, x1:x1 + w1] = True
    m2 = np.zeros((H, W), dtype=bool)
    m2[y2:y2 + h2, x2:x2 + w2] = True
    return fr, m1, m2

f0, m1_0, m2_0 = make_frame((25, 40, 60, 70), (210, 110, 65, 70))
lbl0 = np.zeros((H, W), dtype=np.uint8)
lbl0[m1_0] = 1
lbl0[m2_0] = 2
tracker.initialize(f0, {"mask": lbl0})

for t in range(1, 16):
    dx = (t % 3) - 1
    ft, _, _ = make_frame((25 + dx, 40, 60, 70), (210 - dx, 110, 65, 70))
    out = tracker.track_mask(ft)
    assert np.count_nonzero(out == 1) > 100 and np.count_nonzero(out == 2) > 100, f"lost early at t={t}"

# Same-frame simultaneous reinitialization of both objects at swapped/shifted locations
f16, m1_new, m2_new = make_frame((190, 30, 60, 70), (40, 130, 65, 70))
tracker.reinitialize_object(f16, 1, m1_new)
tracker.reinitialize_object(f16, 2, m2_new)

for k in range(5):
    fk, _, _ = make_frame((190, 30, 60, 70), (40, 130, 65, 70))
    out_k = tracker.track_mask(fk)
    c1 = int(np.count_nonzero(out_k == 1))
    c2 = int(np.count_nonzero(out_k == 2))
    iou1 = float(np.count_nonzero((out_k == 1) & m1_new)) / float(np.count_nonzero((out_k == 1) | m1_new))
    iou2 = float(np.count_nonzero((out_k == 2) & m2_new)) / float(np.count_nonzero((out_k == 2) | m2_new))
    assert c1 > 100 and c2 > 100, f"empty object after dual reinit step {k}: c1={c1}, c2={c2}"
    assert iou1 > 0.6 and iou2 > 0.6, f"low IoU after dual reinit step {k}: iou1={iou1:.3f}, iou2={iou2:.3f}"
print("DUAL_REINIT_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "DUAL_REINIT_OK" in proc.stdout


@GPU_SKIP
def test_t5_gpu_offline_multi_mixed_symmetry_files_fallback(tmp_path):
    """G7 GPU: run_offline_multi.py --symmetry_files '<sym_a.json>,' falls back to offline/medbox_D435/symmetry.json."""
    testcases = ["teabox_D435", "medbox_D435"]
    num_frames = 6
    sym_a = tmp_path / "sym_teabox.json"
    sym_a.write_text(json.dumps({
        "unit": "m",
        "symmetries_discrete": [np.diag([-1, 1, -1, 1]).tolist()],
    }))

    def _build_sb(sb_dir):
        sb_dir.mkdir(parents=True, exist_ok=True)
        for name in ("src", "FoundationPose", "Cutie"):
            os.symlink(os.path.join(ROOT, name), str(sb_dir / name))
        (sb_dir / "results").mkdir()
        for tc in testcases:
            src_dir = os.path.join(ROOT, "offline", tc)
            assert os.path.isdir(src_dir), f"Missing dataset: {src_dir}"
            dst_dir = sb_dir / "offline" / tc
            for sub in ("rgb", "depth"):
                (dst_dir / sub).mkdir(parents=True)
                for fn in sorted(os.listdir(os.path.join(src_dir, sub)))[:num_frames]:
                    os.symlink(os.path.join(src_dir, sub, fn), str(dst_dir / sub / fn))
            (dst_dir / "masks").mkdir()
            os.symlink(os.path.join(src_dir, "masks", "000000.png"), str(dst_dir / "masks" / "000000.png"))
            os.symlink(os.path.join(src_dir, "mesh"), str(dst_dir / "mesh"))
            for fn in ("cam_K.txt", "depth_scale.txt"):
                shutil.copy(os.path.join(src_dir, fn), str(dst_dir / fn))
        # Second testcase uses default offline/medbox_D435/symmetry.json fallback
        (sb_dir / "offline" / "medbox_D435" / "symmetry.json").write_text(json.dumps({
            "unit": "m",
            "symmetries_continuous": [{"axis": [0.0, 1.0, 0.0], "offset": [0.0, 0.0, 0.0]}],
        }))

    sb_1 = tmp_path / "sb_1"
    sb_2 = tmp_path / "sb_2"
    _build_sb(sb_1)
    _build_sb(sb_2)

    for sb in (sb_1, sb_2):
        proc = subprocess.run(
            [
                sys.executable,
                "src/run_offline_multi.py",
                "--testcases", "teabox_D435,medbox_D435",
                "--symmetry_files", f"{sym_a},",
                "--est_refine_iter", "3",
                "--track_refine_iter", "2",
                "--seed", "0",
                "--no_vis",
            ],
            cwd=str(sb),
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True,
            text=True,
            timeout=600,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr[-3000:]}\nstdout:\n{proc.stdout[-1500:]}"

    for tc in testcases:
        p1 = np.load(sb_1 / "results" / tc / "pose.npy")
        p2 = np.load(sb_2 / "results" / tc / "pose.npy")
        assert p1.shape == (num_frames, 4, 4) and np.all(np.isfinite(p1))
        assert np.array_equal(p1, p2), f"{tc} poses differed across deterministic runs"


@GPU_SKIP
def test_t5_gpu_bop_cnos_000048_sparse_keyframes(tmp_path):
    """G7 GPU: run_bop_multi.py --mask_source cnos on ycbv 000048 sparse keyframes without mask_visib/."""
    scene_dir = os.path.join(ROOT, "datasets", "ycbv", "test", "000048")
    assert os.path.isdir(scene_dir), f"Missing dataset: {scene_dir}"

    bop_root = tmp_path / "ycbv_cnos_sub"
    bop_root.mkdir()
    os.symlink(os.path.join(ROOT, "datasets", "ycbv", "models"), bop_root / "models")
    eval_src = os.path.join(ROOT, "datasets", "ycbv", "models_eval")
    if os.path.isdir(eval_src):
        os.symlink(eval_src, bop_root / "models_eval")

    sub_scene = bop_root / "test" / "000048"
    for sub in ("rgb", "depth"):
        (sub_scene / sub).mkdir(parents=True, exist_ok=True)
    # Intentionally omit mask_visib/ completely to verify zero-GT CNOS inference
    assert not (sub_scene / "mask_visib").exists()

    with open(os.path.join(scene_dir, "scene_camera.json"), "r") as f:
        cam_all = json.load(f)
    with open(os.path.join(scene_dir, "scene_gt.json"), "r") as f:
        gt_all = json.load(f)
    keep_ids = [83, 112, 1024, 1027, 1059]
    (sub_scene / "scene_camera.json").write_text(json.dumps({str(fid): cam_all[str(fid)] for fid in keep_ids}))
    (sub_scene / "scene_gt.json").write_text(json.dumps({str(fid): gt_all[str(fid)] for fid in keep_ids}))
    for fid in keep_ids:
        os.symlink(os.path.join(scene_dir, "rgb", f"{fid:06d}.png"), sub_scene / "rgb" / f"{fid:06d}.png")
        os.symlink(os.path.join(scene_dir, "depth", f"{fid:06d}.png"), sub_scene / "depth" / f"{fid:06d}.png")

    res_dir = tmp_path / "res_cnos_000048"
    proc = subprocess.run(
        [
            sys.executable,
            "src/run_bop_multi.py",
            "--dataset_root", str(bop_root),
            "--scene", "000048",
            "--results_dir", str(res_dir),
            "--obj_ids", "1,6",
            "--mask_source", "cnos",
            "--est_refine_iter", "5",
            "--track_refine_iter", "2",
            "--seed", "0",
            "--no_vis",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr[-3000:]}\nstdout:\n{proc.stdout[-1500:]}"

    ev = json.loads((res_dir / "eval.json").read_text())
    assert ev["mask_source"] == "cnos"
    for name in ("obj_000001", "obj_000006"):
        obj = ev["objects"][name]
        assert obj["n_valid"] == 5, f"{name}: {obj}"
        assert obj["n_frames_gt"] == 5
        assert obj["summary"]["acc_add_s_0.1d"] >= 0.8, f"{name}: {obj['summary']}"
        assert obj["summary"]["add_s_mean_mm"] < 20.0, f"{name}: {obj['summary']}"
