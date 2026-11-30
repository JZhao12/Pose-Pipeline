"""CPU 单元测试：--mask_source cnos 零 GT 推理、延迟评测以及 eval_bop_all 聚合汇总。"""
import json
import os

import cv2
import numpy as np
import pytest
import torch
import trimesh

from utils.bop_utils import BopScene


def _make_pose(t=(0.0, 0.0, 0.6)):
    mat = np.eye(4, dtype=np.float64)
    mat[:3, 3] = np.asarray(t, dtype=np.float64)
    return mat


class _StubScorer:
    def predict(self, ob_in_cams=None, **kwargs):
        n = 1 if ob_in_cams is None else len(ob_in_cams)
        return torch.full((n,), 0.9, dtype=torch.float32), None


class _StubFP:
    def __init__(self, model_pts, model_normals, mesh, symmetry_tfs=None, scorer=None, **kwargs):
        self.mesh = mesh.copy()
        self.diameter = float(np.linalg.norm(mesh.extents))
        self.scorer = scorer if scorer is not None else _StubScorer()
        self.pose_last = None
        self.next_pose = _make_pose((0.0, 0.0, 0.6))

    def get_tf_to_centered_mesh(self):
        return torch.eye(4, dtype=torch.float32)

    def register(self, K, rgb, depth, ob_mask, iteration=5, **kwargs):
        pose = self.next_pose.copy()
        self.pose_last = torch.as_tensor(pose, dtype=torch.float32).reshape(1, 4, 4)
        return pose

    def track_one(self, rgb, depth, K, iteration, **kwargs):
        pose = self.next_pose.copy()
        self.pose_last = torch.as_tensor(pose, dtype=torch.float32).reshape(1, 4, 4)
        return pose


def _build_synthetic_bop_root(tmp_path, with_gt=False, with_targets=True):
    H, W = 48, 64
    K_list = [500.0, 0.0, 32.0, 0.0, 500.0, 24.0, 0.0, 0.0, 1.0]
    root = tmp_path / "bop_cnos"
    scene_dir = root / "test_all" / "000048"
    for sub in ("rgb", "depth"):
        (scene_dir / sub).mkdir(parents=True, exist_ok=True)
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    trimesh.creation.box(extents=[100.0, 80.0, 60.0]).export(str(models_dir / "obj_000002.ply"))
    trimesh.creation.box(extents=[80.0, 80.0, 80.0]).export(str(models_dir / "obj_000003.ply"))
    (models_dir / "models_info.json").write_text(json.dumps({"2": {"diameter": 141.4}, "3": {"diameter": 138.6}}))
    (scene_dir / "scene_camera.json").write_text(
        json.dumps({str(fid): {"cam_K": K_list, "depth_scale": 0.1} for fid in (1, 2, 3)})
    )
    if with_targets:
        (root / "test_targets_bop19.json").write_text(json.dumps([
            {"scene_id": 48, "im_id": 1, "obj_id": 2, "inst_count": 1},
            {"scene_id": 48, "im_id": 1, "obj_id": 3, "inst_count": 1},
        ]))
    if with_gt:
        gt_frame = [
            {"cam_R_m2c": np.eye(3).reshape(9).tolist(), "cam_t_m2c": [0.0, 0.0, 600.0], "obj_id": 2},
            {"cam_R_m2c": np.eye(3).reshape(9).tolist(), "cam_t_m2c": [0.0, 0.0, 600.0], "obj_id": 3},
        ]
        (scene_dir / "scene_gt.json").write_text(json.dumps({"1": gt_frame, "2": gt_frame, "3": gt_frame}))

    for idx, fid in enumerate((1, 2, 3)):
        cv2.imwrite(str(scene_dir / "rgb" / f"{fid:06d}.png"), np.full((H, W, 3), idx, dtype=np.uint8))
        cv2.imwrite(str(scene_dir / "depth" / f"{fid:06d}.png"), np.full((H, W), 6000, dtype=np.uint16))
    return root, scene_dir, H, W


def _patch_cnos_mocks(monkeypatch, fake_cutie, fake_redet):
    import run_bop_multi
    import multi_tracker
    import VOT
    import redetector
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
    monkeypatch.setattr(run_bop_multi, "ScorePredictor", _DummyPred)
    monkeypatch.setattr(run_bop_multi, "PoseRefinePredictor", _DummyPred)
    monkeypatch.setattr(run_bop_multi, "dr", _DummyDr)
    monkeypatch.setattr(VOT, "Cutie", lambda *a, **kw: fake_cutie)
    monkeypatch.setattr(redetector, "CnosReDetector", lambda *a, **kw: fake_redet)


def test_bop_scene_load_gt_false_and_deferred_load(tmp_path):
    root, scene_dir, _, _ = _build_synthetic_bop_root(tmp_path, with_gt=False)
    # 故意写入损坏的 scene_gt.json，验证 load_gt=False 不会读取它
    (scene_dir / "scene_gt.json").write_text("{corrupt json")
    scene = BopScene(str(scene_dir), load_gt=False)
    assert scene.gt_loaded is False
    assert scene.gt(1) == []
    assert scene.find_instance(1, 2, 0) is None

    # 写回合法 scene_gt.json 后可按需延迟加载
    gt_frame = [{"cam_R_m2c": np.eye(3).reshape(9).tolist(), "cam_t_m2c": [0.0, 0.0, 600.0], "obj_id": 2}]
    (scene_dir / "scene_gt.json").write_text(json.dumps({"1": gt_frame}))
    assert scene.load_gt_data() is True
    assert scene.gt_loaded is True
    assert len(scene.gt(1)) == 1


@pytest.mark.parametrize("empty_frame0", [False, True])
def test_cnos_bop_zero_gt_inference_without_scene_gt_or_masks(tmp_path, monkeypatch, empty_frame0):
    import run_bop_multi

    root, scene_dir, H, W = _build_synthetic_bop_root(tmp_path, with_gt=False, with_targets=True)
    assert not (scene_dir / "scene_gt.json").exists()
    assert not (scene_dir / "mask_visib").exists()

    m2 = np.zeros((H, W), dtype=bool)
    m2[8:24, 6:22] = True
    m3 = np.zeros((H, W), dtype=bool)
    m3[16:32, 36:52] = True

    class _FakeCutie:
        def __init__(self):
            self.masks = {}
            self.init_calls = 0
            self.reinit_calls = []

        def initialize(self, frame, init_info, **kw):
            self.init_calls += 1
            raw = np.asarray(init_info["mask"])
            self.masks = {int(oid): (raw == oid) for oid in np.unique(raw) if oid > 0}

        def track_mask(self, frame):
            out = np.zeros((H, W), dtype=np.uint8)
            for oid, m in self.masks.items():
                out[m] = oid
            return out

        def reinitialize_object(self, frame, obj_id, mask):
            self.reinit_calls.append(int(obj_id))
            self.masks[int(obj_id)] = np.asarray(mask) > 0

    class _FakeRedet:
        def __init__(self):
            self.calls = []

        def detect(self, rgb, target_ids, meshes, cam_K=None):
            call_idx = len(self.calls)
            self.calls.append(list(target_ids))
            if empty_frame0 and call_idx == 0:
                return {}
            out = {}
            if 1 in target_ids:
                out[1] = m2
            if 2 in target_ids and (call_idx >= 1 or not empty_frame0):
                out[2] = m3
            return out

    fake_cutie = _FakeCutie()
    fake_redet = _FakeRedet()
    _patch_cnos_mocks(monkeypatch, fake_cutie, fake_redet)

    res_dir = tmp_path / "res_cnos_zero_gt"
    run_bop_multi.pose_track(
        dataset_root=str(root),
        scene_name="000048",
        results_dir=str(res_dir),
        obj_ids=None,
        mask_source="cnos",
        est_refine_iter=1,
        track_refine_iter=1,
        show_vis=False,
        split="test_all",
    )

    assert fake_cutie.init_calls == 1
    assert len(fake_redet.calls) >= 1
    ev = json.loads((res_dir / "eval.json").read_text())
    assert ev["mask_source"] == "cnos"
    assert ev["frame_ids"] == [1, 2, 3]
    for name in ("obj_000002", "obj_000003"):
        poses = np.load(res_dir / name / "pose.npy")
        assert poses.shape == (3, 4, 4)
        obj_ev = ev["objects"][name]
        assert obj_ev["n_frames_gt"] == 0
        assert obj_ev["summary"]["t_err_mm_mean"] is None
        assert obj_ev["n_valid"] == (2 if empty_frame0 else 3)
    assert len(list((res_dir / "pose_visualization").glob("*.png"))) == 3
    assert (res_dir / "bop_results.csv").is_file()
    assert (res_dir / "frame_ids.txt").is_file()


def test_cnos_bop_post_inference_gt_scoring_only_after_inference(tmp_path, monkeypatch):
    import run_bop_multi

    root, scene_dir, H, W = _build_synthetic_bop_root(tmp_path, with_gt=True, with_targets=True)
    assert not (scene_dir / "mask_visib").exists()

    m2 = np.zeros((H, W), dtype=bool)
    m2[8:24, 6:22] = True
    m3 = np.zeros((H, W), dtype=bool)
    m3[16:32, 36:52] = True

    class _FakeCutie:
        def __init__(self):
            self.masks = {}

        def initialize(self, frame, init_info, **kw):
            raw = np.asarray(init_info["mask"])
            self.masks = {int(oid): (raw == oid) for oid in np.unique(raw) if oid > 0}

        def track_mask(self, frame):
            out = np.zeros((H, W), dtype=np.uint8)
            for oid, m in self.masks.items():
                out[m] = oid
            return out

        def reinitialize_object(self, frame, obj_id, mask):
            self.masks[int(obj_id)] = np.asarray(mask) > 0

    class _FakeRedet:
        def detect(self, rgb, target_ids, meshes, cam_K=None):
            out = {}
            if 1 in target_ids:
                out[1] = m2
            if 2 in target_ids:
                out[2] = m3
            return out

    _patch_cnos_mocks(monkeypatch, _FakeCutie(), _FakeRedet())

    res_dir = tmp_path / "res_cnos_post_gt"
    load_gt_vis_counts = []
    orig_load_gt = BopScene.load_gt_data

    def _spy_load_gt(self):
        vis_dir = res_dir / "pose_visualization"
        n_vis = len(list(vis_dir.glob("*.png"))) if vis_dir.is_dir() else 0
        load_gt_vis_counts.append(n_vis)
        return orig_load_gt(self)

    monkeypatch.setattr(BopScene, "load_gt_data", _spy_load_gt)

    run_bop_multi.pose_track(
        dataset_root=str(root),
        scene_name="000048",
        results_dir=str(res_dir),
        obj_ids=None,
        mask_source="cnos",
        est_refine_iter=1,
        track_refine_iter=1,
        show_vis=False,
        split="test_all",
    )

    # load_gt_data 只能在全部 3 帧推理和可视化完成后才被调用一次
    assert load_gt_vis_counts == [3]
    ev = json.loads((res_dir / "eval.json").read_text())
    for name in ("obj_000002", "obj_000003"):
        obj_ev = ev["objects"][name]
        assert obj_ev["n_frames_gt"] == 3
        assert obj_ev["n_valid"] == 3
        assert obj_ev["summary"]["t_err_mm_mean"] == pytest.approx(0.0, abs=1e-6)
        assert obj_ev["summary"]["acc_add_s_0.1d"] == pytest.approx(1.0, abs=1e-6)


def test_eval_bop_all_aggregate_results(tmp_path):
    import eval_bop_all

    s1 = tmp_path / "ycbv_test_all_000048"
    s2 = tmp_path / "ycbv_test_all_000049"
    s1.mkdir()
    s2.mkdir()

    (s1 / "eval.json").write_text(json.dumps({
        "dataset_root": "datasets/ycbv",
        "scene": "000048",
        "mask_source": "cnos",
        "frame_ids": [1, 2],
        "objects": {
            "obj_000001": {
                "obj_id": 1, "inst_idx": 0, "symmetric": False, "diameter_m": 0.1,
                "n_frames_gt": 2, "n_valid": 2,
                "t_err_mm": [2.0, 4.0], "rot_err_deg": [1.0, 3.0],
                "add_mm": [5.0, 15.0], "adds_mm": [2.0, 4.0],
                "summary": {"t_err_mm_mean": 3.0, "rot_err_deg_mean": 2.0, "add_s_mean_mm": 10.0, "acc_add_s_0.1d": 0.5},
            }
        },
    }))
    (s1 / "bop_results.csv").write_text(
        "scene_id,im_id,obj_id,score,R,t,time\n"
        "48,1,1,1.0,1 0 0 0 1 0 0 0 1,0 0 600,-1.0\n"
    )

    (s2 / "eval.json").write_text(json.dumps({
        "dataset_root": "datasets/ycbv",
        "scene": "000049",
        "mask_source": "cnos",
        "frame_ids": [1, 2, 3],
        "objects": {
            "obj_000001": {
                "obj_id": 1, "inst_idx": 0, "symmetric": True, "diameter_m": 0.2,
                "n_frames_gt": 2, "n_valid": 2,
                "t_err_mm": [6.0, None, 8.0], "rot_err_deg": [5.0, None, 7.0],
                "add_mm": [50.0, None, 60.0], "adds_mm": [8.0, None, 12.0],
                "summary": {"t_err_mm_mean": 7.0, "rot_err_deg_mean": 6.0, "add_s_mean_mm": 10.0, "acc_add_s_0.1d": 1.0},
            }
        },
    }))
    (s2 / "bop_results.csv").write_text(
        "scene_id,im_id,obj_id,score,R,t,time\n"
        "49,1,1,1.0,1 0 0 0 1 0 0 0 1,0 0 700,-1.0\n"
        "49,3,1,1.0,1 0 0 0 1 0 0 0 1,0 0 710,-1.0\n"
    )

    summary_dir = tmp_path / "summary"
    summary = eval_bop_all.aggregate_results(
        [("000048", str(s1)), ("000049", str(s2))],
        summary_dir=str(summary_dir),
        dataset_root="datasets/ycbv",
        split="test_all",
        mask_source="cnos",
    )
    ov = summary["overall"]
    assert ov["n_scenes"] == 2
    assert ov["total_frames"] == 5
    assert ov["total_object_frames"] == 5
    assert ov["total_valid"] == 4
    assert ov["total_gt_evals"] == 4
    assert ov["valid_rate"] == pytest.approx(0.8)
    assert ov["t_err_mm_mean"] == pytest.approx(5.0)
    assert ov["rot_err_deg_mean"] == pytest.approx(4.0)
    assert ov["add_s_mean_mm"] == pytest.approx(10.0)
    assert ov["acc_add_s_0.1d"] == pytest.approx(0.75)
    assert ov["bop_csv_rows"] == 3
    assert (summary_dir / "eval_summary.json").is_file()
    assert len((summary_dir / "bop_results.csv").read_text().strip().splitlines()) == 4
