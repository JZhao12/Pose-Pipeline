"""Unit and GPU tests for M3 redetection, 2D-3D jump gating, and recovery (F4–F6)."""

import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest
import torch
import trimesh

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
GPU_SKIP = pytest.mark.skipif(
    os.environ.get("PP_GPU_TESTS") != "1",
    reason="GPU tests require PP_GPU_TESTS=1",
)

DEFAULT_K = np.array(
    [[500.0, 0.0, 160.0], [0.0, 500.0, 120.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


def _make_pose(t=(0.0, 0.0, 0.6), rot_deg=0.0, axis=(0.0, 1.0, 0.0)):
    from scipy.spatial.transform import Rotation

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


def test_object_track_new_compat_and_residual_mask_over_zero_depth(monkeypatch, tmp_path):
    """Residual mask with <4 valid depth pixels must fast-exit without calling track_one."""
    import multi_tracker
    from utils.kalman_filter_6d import KalmanFilter6D

    class _MinEst:
        def __init__(self):
            self.pose_last = None
            self.track_one_calls = 0
            self.register_calls = 0
            self.next_reg = _make_pose((0.0, 0.0, 0.6))

        def register(self, **kwargs):
            self.register_calls += 1
            self.pose_last = torch.as_tensor(self.next_reg, dtype=torch.float32).reshape(1, 4, 4)
            return self.next_reg.copy()

        def track_one(self, **kwargs):
            self.track_one_calls += 1
            return self.next_reg.copy()

    tr = multi_tracker.ObjectTrack.__new__(multi_tracker.ObjectTrack)
    tr.name = "new_compat"
    tr.est = _MinEst()
    tr.kf = KalmanFilter6D(0.05)
    tr.kf_state = None
    tr.pose_last_valid = None
    tr.fail_count = 0

    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    depth = np.full((48, 64), 0.6, dtype=np.float32)
    mask = np.zeros((48, 64), dtype=np.uint8)
    mask[10:30, 15:35] = 1
    K = np.array([[500.0, 0.0, 32.0], [0.0, 500.0, 24.0], [0.0, 0.0, 1.0]])

    tr.register(rgb, depth, K, mask, iteration=2)
    # Zeroed ROI depth with only 3 valid pixels inside residual mask -> immediate NaN
    sparse_depth = np.zeros((48, 64), dtype=np.float32)
    sparse_depth[12, 16:19] = 0.6
    out = tr.track(rgb, sparse_depth, K, [15, 10, 20, 20], 1, "000001", obj_mask=mask)
    assert out is None
    assert tr.est.track_one_calls == 0
    assert tr.fail_count == 1

    # reregister supports est_refine_iter keyword, positional 5th arg, and default fallback
    p_kw = tr.reregister(rgb, depth, K, mask, est_refine_iter=3)
    p_pos = tr.reregister(rgb, depth, K, mask, 2)
    p_def = tr.reregister(rgb, depth, K, mask)
    assert p_kw is not None and p_pos is not None and p_def is not None
    assert tr.est.register_calls == 4
    with pytest.raises(ValueError):
        tr.reregister(rgb, depth, K, mask, est_refine_iter=0)


def test_depth_only_jump_tied_scorer_and_partial_occlusion_no_false_trigger(monkeypatch, tmp_path):
    """Overlapping 2D bbox + depth jump triggers reregister (even on tied scores); partial occlusion does not."""
    import multi_tracker

    monkeypatch.setattr(multi_tracker, "FoundationPose", _StubFP)
    mesh = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    tr = multi_tracker.ObjectTrack("depth_jump", mesh, _StubScorer(), None, None, 0.05, str(tmp_path))

    H, W = 240, 320
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    d0 = np.full((H, W), 0.6, dtype=np.float32)
    m_full = np.zeros((H, W), dtype=np.uint8)
    m_full[95:145, 135:185] = 1
    tr.register(rgb, d0, DEFAULT_K, m_full, iteration=1)

    # 1. Partial occlusion: half of mask occluded (mask_cover=1.0 >= 0.55), depth consistent -> NO reregister
    m_part = np.zeros((H, W), dtype=np.uint8)
    m_part[95:145, 135:155] = 1
    p_part = tr.track(rgb, d0, DEFAULT_K, [135, 95, 20, 50], 1, "000001", obj_mask=m_part)
    assert p_part is not None
    assert tr.est.register_calls == 1

    # 2. Depth-only jump: overlapping bbox [135, 95, 50, 50], depth +12 cm, tied MockScorer -> accept reregister
    d_jump = np.full((H, W), 0.72, dtype=np.float32)
    tr.est.next_reg_pose = _make_pose((0.0, 0.0, 0.72), rot_deg=40.0)
    tr.est.next_track_pose = _make_pose((0.0, 0.0, 0.60))
    p_jump = tr.track(rgb, d_jump, DEFAULT_K, [135, 95, 50, 50], 1, "000002", obj_mask=m_full)
    assert p_jump is not None
    assert tr.est.register_calls == 2
    assert abs(p_jump[2, 3] - 0.72) < 1e-4

    # 3. If reregister fails during a suspect jump while track_one returned a plausible pose, keep track_one
    tr.est.fail_reg = True
    d_jump2 = np.full((H, W), 0.85, dtype=np.float32)
    tr.est.next_track_pose = _make_pose((0.0, 0.0, 0.72))
    p_fallback = tr.track(rgb, d_jump2, DEFAULT_K, [135, 95, 50, 50], 1, "000003", obj_mask=m_full)
    assert p_fallback is not None
    assert abs(p_fallback[2, 3] - 0.72) < 0.02
    assert tr.fail_count == 0


def test_reregister_catches_runtime_error_and_propagates_oom(monkeypatch, tmp_path):
    import multi_tracker

    monkeypatch.setattr(multi_tracker, "FoundationPose", _StubFP)
    mesh = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    tr = multi_tracker.ObjectTrack("oom_test", mesh, _StubScorer(), None, None, 0.05, str(tmp_path))

    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    depth = np.full((48, 64), 0.6, dtype=np.float32)
    mask = np.ones((48, 64), dtype=np.uint8)
    tr.register(rgb, depth, DEFAULT_K, mask, iteration=1)
    saved_valid = tr.pose_last_valid.clone()

    tr.est.fail_reg = True
    assert tr.reregister(rgb, depth, DEFAULT_K, mask, iteration=1) is None
    assert tr.fail_count == 1
    assert torch.allclose(tr.pose_last_valid, saved_valid)

    def _raise_oom(**kwargs):
        raise torch.cuda.OutOfMemoryError("simulated OOM")

    tr.est.register = _raise_oom
    with pytest.raises(torch.cuda.OutOfMemoryError):
        tr.reregister(rgb, depth, DEFAULT_K, mask, iteration=1)


def test_cnos_redetector_lazy_missing_weights_and_mesh_signature(tmp_path):
    from redetector import CnosReDetector

    missing_dir = str(tmp_path / "missing_cnos")
    code = f"""
import sys
sys.path.insert(0, {os.path.join(ROOT, "src")!r})
from redetector import CnosReDetector
det = CnosReDetector(cnos_dir={missing_dir!r})
assert det.is_loaded is False
for mod in ("cnosv2", "sam2", "dinov3"):
    assert mod not in sys.modules, f"{{mod}} eagerly imported"
print("LAZY_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0 and "LAZY_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )

    det = CnosReDetector(cnos_dir=missing_dir)
    assert det.is_loaded is False

    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    assert det.detect(rgb, [], {}) == {}
    assert det.is_loaded is False

    mesh_a = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    mesh_b = trimesh.creation.box(extents=[0.2, 0.1, 0.1])
    assert det.detect(rgb, [1], {1: mesh_a}) == {}
    assert det.is_loaded is False
    assert CnosReDetector._mesh_signature(mesh_a) != CnosReDetector._mesh_signature(mesh_b)


def test_cnos_redetector_greedy_1to1_matching_with_mocked_backend():
    from redetector import CnosReDetector

    det = CnosReDetector(conf_threshold=0.5)
    det._loaded = True
    det._device = torch.device("cpu")

    m0 = torch.zeros((48, 64), dtype=torch.bool); m0[4:20, 4:20] = True
    m1 = torch.zeros((48, 64), dtype=torch.bool); m1[20:36, 36:52] = True
    m2 = torch.zeros((48, 64), dtype=torch.bool); m2[0:2, 0:2] = True  # filtered tiny mask (< 16 px)

    class _FakeDetections:
        def __init__(self, raw):
            self.masks = raw["masks"]

        def __len__(self):
            return int(self.masks.shape[0])

        def filter(self, idx):
            self.masks = self.masks[idx]

    class _FakeSeg:
        stability_score_thresh = 0.8

        def generate_masks(self, rgb):
            return {"masks": torch.stack([m0, m1, m2], dim=0)}

    class _FakeDesc:
        def forward(self, rgb, detections):
            # 2 remaining proposals after area filtering: prop0=[1,0], prop1=[0,1]
            return torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)

    class _FakeModel:
        segmentor_model = _FakeSeg()
        descriptor_model = _FakeDesc()

    det._model = _FakeModel()
    det._detections_cls = _FakeDetections
    det._metric = lambda q, r: torch.nn.functional.cosine_similarity(q, r, dim=-1).clamp(0.0, 1.0)

    mesh_a = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    mesh_b = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    sig = det._mesh_signature(mesh_a)
    # Target 1 prefers prop 0 (score 1.0) and prop 1 (0.0); target 2 slightly prefers prop 0 (0.9) and prop 1 (0.7)
    # Greedy 1-to-1 must give prop 0 to target 1 (1.0) and prop 1 to target 2 (0.7), NOT collide on prop 0!
    det._ref_feats_cache[1] = (sig, torch.tensor([[1.0, 0.0]], dtype=torch.float32))
    det._ref_feats_cache[2] = (sig, torch.tensor([[0.9, 0.7]], dtype=torch.float32))

    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    out = det.detect(rgb, [1, 2], {1: mesh_a, 2: mesh_b})
    assert set(out.keys()) == {1, 2}
    assert np.array_equal(out[1], m0.numpy())
    assert np.array_equal(out[2], m1.numpy())

    # Sub-threshold scores return {}
    det.conf_threshold = 1.05
    assert det.detect(rgb, [1, 2], {1: mesh_a, 2: mesh_b}) == {}


def test_bop_multi_cutie_late_appearance_and_recovery(tmp_path, monkeypatch):
    import run_bop_multi
    import multi_tracker
    import VOT
    import redetector
    import FoundationPose.estimater as fp_est

    H, W = 48, 64
    K_list = [500.0, 0.0, 32.0, 0.0, 500.0, 24.0, 0.0, 0.0, 1.0]
    root = tmp_path / "bop_cutie"
    scene_dir = root / "test" / "000011"
    for sub in ("rgb", "depth", "mask_visib"):
        (scene_dir / sub).mkdir(parents=True, exist_ok=True)
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    trimesh.creation.box(extents=[100.0, 80.0, 60.0]).export(str(models_dir / "obj_000002.ply"))
    trimesh.creation.box(extents=[80.0, 80.0, 80.0]).export(str(models_dir / "obj_000003.ply"))
    (models_dir / "models_info.json").write_text(json.dumps({"2": {"diameter": 141.4}, "3": {"diameter": 138.6}}))
    (scene_dir / "scene_camera.json").write_text(
        json.dumps({str(fid): {"cam_K": K_list, "depth_scale": 0.1} for fid in (1, 2, 3)})
    )
    gt1 = [{"cam_R_m2c": np.eye(3).reshape(9).tolist(), "cam_t_m2c": [0.0, 0.0, 600.0], "obj_id": 2}]
    gt23 = [
        {"cam_R_m2c": np.eye(3).reshape(9).tolist(), "cam_t_m2c": [0.0, 0.0, 600.0], "obj_id": 2},
        {"cam_R_m2c": np.eye(3).reshape(9).tolist(), "cam_t_m2c": [120.0, 0.0, 600.0], "obj_id": 3},
    ]
    (scene_dir / "scene_gt.json").write_text(json.dumps({"1": gt1, "2": gt23, "3": gt23}))

    for idx, fid in enumerate((1, 2, 3)):
        cv2.imwrite(str(scene_dir / "rgb" / f"{fid:06d}.png"), np.full((H, W, 3), idx, dtype=np.uint8))
        cv2.imwrite(str(scene_dir / "depth" / f"{fid:06d}.png"), np.full((H, W), 6000, dtype=np.uint16))

    m2 = np.zeros((H, W), dtype=np.uint8); m2[10:26, 8:24] = 255
    m3 = np.zeros((H, W), dtype=np.uint8); m3[16:32, 40:56] = 255
    cv2.imwrite(str(scene_dir / "mask_visib" / "000001_000000.png"), m2)
    for fid in (2, 3):
        cv2.imwrite(str(scene_dir / "mask_visib" / f"{fid:06d}_000000.png"), m2)
        cv2.imwrite(str(scene_dir / "mask_visib" / f"{fid:06d}_000001.png"), m3)

    class _DummyPred:
        def __init__(self, *a, **kw):
            pass

    class _DummyDr:
        @staticmethod
        def RasterizeCudaContext(*a, **kw):
            return object()

    class _FakeCutie:
        def __init__(self):
            self.masks = {}
            self.step = 0
            self.reinits = []

        def initialize(self, frame, init_info, **kw):
            raw = np.asarray(init_info["mask"])
            self.masks = {int(oid): (raw == oid) for oid in np.unique(raw) if oid > 0}

        def track_mask(self, frame):
            self.step += 1
            if self.step == 1:
                # Frame index 1: obj_id=1 (obj 2) lost, obj_id=2 (obj 3) not yet initialized
                self.masks.pop(1, None)
                return np.zeros((H, W), dtype=np.uint8)
            out = np.zeros((H, W), dtype=np.uint8)
            for oid, m in self.masks.items():
                out[m] = oid
            return out

        def reinitialize_object(self, frame, obj_id, mask):
            self.reinits.append(int(obj_id))
            self.masks[int(obj_id)] = np.asarray(mask) > 0

    class _FakeRedet:
        def __init__(self):
            self.calls = []

        def detect(self, rgb, target_ids, meshes, cam_K=None):
            self.calls.append(list(target_ids))
            out = {}
            if 1 in target_ids:
                out[1] = m2 > 0
            if 2 in target_ids:
                out[2] = m3 > 0
            return out

    fake_cutie = _FakeCutie()
    fake_redet = _FakeRedet()
    monkeypatch.setattr(multi_tracker, "FoundationPose", _StubFP)
    monkeypatch.setattr(fp_est, "ScorePredictor", _DummyPred)
    monkeypatch.setattr(fp_est, "PoseRefinePredictor", _DummyPred)
    monkeypatch.setattr(fp_est, "dr", _DummyDr)
    monkeypatch.setattr(run_bop_multi, "ScorePredictor", _DummyPred)
    monkeypatch.setattr(run_bop_multi, "PoseRefinePredictor", _DummyPred)
    monkeypatch.setattr(run_bop_multi, "dr", _DummyDr)
    monkeypatch.setattr(VOT, "Cutie", lambda *a, **kw: fake_cutie)
    monkeypatch.setattr(redetector, "CnosReDetector", lambda *a, **kw: fake_redet)

    res_dir = tmp_path / "res_bop_cutie"
    run_bop_multi.pose_track(
        dataset_root=str(root),
        scene_name="000011",
        results_dir=str(res_dir),
        obj_ids=[2, 3],
        mask_source="cutie",
        est_refine_iter=1,
        track_refine_iter=1,
        show_vis=False,
    )

    ev = json.loads((res_dir / "eval.json").read_text())
    assert ev["objects"]["obj_000002"]["n_valid"] == 3
    assert ev["objects"]["obj_000003"]["n_valid"] == 2
    assert set(fake_cutie.reinits) == {1, 2}
    assert any(set(c) == {1, 2} for c in fake_redet.calls)


@GPU_SKIP
def test_gpu_cnos_redetector_teabox_d435_in_memory_and_blank_frame():
    teabox_dir = os.path.join(ROOT, "offline", "teabox_D435")
    if not os.path.isdir(teabox_dir):
        pytest.skip(f"Missing dataset: {teabox_dir}")

    cache_dir = os.path.join(ROOT, "cache")
    cache_before = sorted(os.listdir(cache_dir)) if os.path.isdir(cache_dir) else None

    code = f"""
import sys, cv2, numpy as np, trimesh
sys.path.insert(0, "src")
from utils.pose_utils import configure_determinism, read_mask
from redetector import CnosReDetector

configure_determinism(0)
det = CnosReDetector()
assert det.is_loaded is False

rgb0 = cv2.cvtColor(cv2.imread({os.path.join(teabox_dir, "rgb", "000000.png")!r}), cv2.COLOR_BGR2RGB)
gt0 = read_mask({os.path.join(teabox_dir, "masks", "000000.png")!r}) > 0
mesh = trimesh.load({os.path.join(teabox_dir, "mesh", "mesh.obj")!r}, force="mesh")
cam_K = np.loadtxt({os.path.join(teabox_dir, "cam_K.txt")!r}).reshape(3, 3)

res = det.detect(rgb0, [1], {{1: mesh}}, cam_K=cam_K)
assert det.is_loaded is True
assert 1 in res and res[1].dtype == bool and res[1].shape == rgb0.shape[:2]
inter = int(np.logical_and(res[1], gt0).sum())
union = int(np.logical_or(res[1], gt0).sum())
iou = inter / float(union) if union else 0.0
assert iou > 0.5, f"Expected IoU > 0.5 on teabox frame 0, got {{iou:.3f}}"

blank = np.zeros_like(rgb0)
assert det.detect(blank, [1], {{1: mesh}}, cam_K=cam_K) == {{}}
print(f"CNOS_GPU_OK iou={{iou:.3f}}")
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
    assert "CNOS_GPU_OK" in proc.stdout

    cache_after = sorted(os.listdir(cache_dir)) if os.path.isdir(cache_dir) else None
    assert cache_after == cache_before, "CnosReDetector must render templates strictly in memory without writing cache/"


@GPU_SKIP
def test_gpu_bop_000048_cutie_912_frame_jump_recovery(tmp_path):
    scene_dir = os.path.join(ROOT, "datasets", "ycbv", "test", "000048")
    if not os.path.isdir(scene_dir):
        pytest.skip(f"Missing dataset: {scene_dir}")

    # Build isolated 5-frame subset sandbox matching [83, 112, 1024, 1027, 1059]
    bop_root = tmp_path / "ycbv_sub"
    bop_root.mkdir()
    os.symlink(os.path.join(ROOT, "datasets", "ycbv", "models"), bop_root / "models")
    eval_src = os.path.join(ROOT, "datasets", "ycbv", "models_eval")
    if os.path.isdir(eval_src):
        os.symlink(eval_src, bop_root / "models_eval")

    sub_scene = bop_root / "test" / "000048"
    for sub in ("rgb", "depth", "mask_visib"):
        (sub_scene / sub).mkdir(parents=True, exist_ok=True)
    cam_all = json.loads(open(os.path.join(scene_dir, "scene_camera.json")).read())
    gt_all = json.loads(open(os.path.join(scene_dir, "scene_gt.json")).read())
    keep_ids = [83, 112, 1024, 1027, 1059]
    (sub_scene / "scene_camera.json").write_text(json.dumps({str(f): cam_all[str(f)] for f in keep_ids}))
    (sub_scene / "scene_gt.json").write_text(json.dumps({str(f): gt_all[str(f)] for f in keep_ids}))
    for f in keep_ids:
        os.symlink(os.path.join(scene_dir, "rgb", f"{f:06d}.png"), sub_scene / "rgb" / f"{f:06d}.png")
        os.symlink(os.path.join(scene_dir, "depth", f"{f:06d}.png"), sub_scene / "depth" / f"{f:06d}.png")
        for idx in range(len(gt_all[str(f)])):
            src_m = os.path.join(scene_dir, "mask_visib", f"{f:06d}_{idx:06d}.png")
            if os.path.isfile(src_m):
                os.symlink(src_m, sub_scene / "mask_visib" / f"{f:06d}_{idx:06d}.png")

    res_dir = tmp_path / "res_000048"
    proc = subprocess.run(
        [
            sys.executable,
            "src/run_bop_multi.py",
            "--dataset_root", str(bop_root),
            "--scene", "000048",
            "--results_dir", str(res_dir),
            "--obj_ids", "1,6",
            "--mask_source", "cutie",
            "--est_refine_iter", "5",
            "--track_refine_iter", "2",
            "--no_vis",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr[-3000:]}\nstdout:\n{proc.stdout[-1500:]}"

    ev = json.loads((res_dir / "eval.json").read_text())
    obj1 = ev["objects"]["obj_000001"]
    obj6 = ev["objects"]["obj_000006"]
    assert obj1["n_valid"] == 5 and obj6["n_valid"] == 5
    assert obj1["adds_mm"][2] < 20.0
    assert obj6["t_err_mm"][2] < 50.0
    assert obj6["rot_err_deg"][2] < 25.0
    assert obj6["add_mm"][2] < 30.0
