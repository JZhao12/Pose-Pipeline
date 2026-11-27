"""utils.bop_utils 与 pose_utils.mask_to_bbox 的单元测试（纯 CPU，用 tmp_path 构造一个合成 BOP 场景）。"""
import json
import os

import cv2
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from utils.pose_utils import LOST_BBOX, mask_to_bbox
from utils.bop_utils import (
    BopScene, build_label_mask, load_models_info, load_bop_mesh, symmetry_tfs_from_info,
    is_symmetric, pose_errors, add_error, adds_error, sample_model_points, write_bop_csv,
)

H, W = 24, 32
K_LIST = [500.0, 0.0, 16.0, 0.0, 500.0, 12.0, 0.0, 0.0, 1.0]


def _rot(axis, deg):
    return Rotation.from_rotvec(np.asarray(axis, dtype=np.float64) * np.deg2rad(deg)).as_matrix()


def _gt_entry(obj_id, R, t_mm):
    return {"cam_R_m2c": np.asarray(R).reshape(9).tolist(), "cam_t_m2c": list(t_mm), "obj_id": obj_id}


def _write_png(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    assert cv2.imwrite(path, arr)


@pytest.fixture
def synthetic_scene(tmp_path):
    """合成场景 000007：帧 1 与 5 有图，帧 9 只在 scene_camera.json 里；两个实例（obj 2、obj 3），第二帧顺序对调。"""
    root = tmp_path / "bop"
    scene_dir = root / "test" / "000007"
    scene_dir.mkdir(parents=True)

    cam = {str(fid): {"cam_K": K_LIST, "depth_scale": 0.1} for fid in (1, 5, 9)}
    (scene_dir / "scene_camera.json").write_text(json.dumps(cam))

    R2, R3 = _rot([0, 0, 1], 30), _rot([1, 0, 0], 10)
    gt = {
        "1": [_gt_entry(2, R2, [10.0, 20.0, 500.0]), _gt_entry(3, R3, [-5.0, 0.0, 600.0])],
        "5": [_gt_entry(3, R3, [-6.0, 1.0, 601.0]), _gt_entry(2, R2, [11.0, 21.0, 501.0])],
        "9": [_gt_entry(2, R2, [0.0, 0.0, 500.0])],
    }
    (scene_dir / "scene_gt.json").write_text(json.dumps(gt))

    blank = np.zeros((H, W, 3), dtype=np.uint8)
    depth = np.full((H, W), 5000, dtype=np.uint16)
    for fid in (1, 5):
        _write_png(str(scene_dir / "rgb" / f"{fid:06d}.png"), blank)
        _write_png(str(scene_dir / "depth" / f"{fid:06d}.png"), depth)

    # 帧 1：实例 0 占 [2:10, 4:12]，实例 1 占 [8:16, 10:20]（与实例 0 重叠 2×2=4 像素）
    m0 = np.zeros((H, W), dtype=np.uint8); m0[2:10, 4:12] = 255
    m1 = np.zeros((H, W), dtype=np.uint8); m1[8:16, 10:20] = 255
    _write_png(str(scene_dir / "mask_visib" / "000001_000000.png"), m0)
    _write_png(str(scene_dir / "mask_visib" / "000001_000001.png"), m1)
    # 帧 5：实例 0 是 obj 3、实例 1 是 obj 2，mask 不重叠
    m5_0 = np.zeros((H, W), dtype=np.uint8); m5_0[0:4, 0:4] = 255
    m5_1 = np.zeros((H, W), dtype=np.uint8); m5_1[20:24, 28:32] = 255
    _write_png(str(scene_dir / "mask_visib" / "000005_000000.png"), m5_0)
    _write_png(str(scene_dir / "mask_visib" / "000005_000001.png"), m5_1)

    models_dir = root / "models"
    models_dir.mkdir()
    trimesh.creation.box(extents=[100.0, 50.0, 20.0]).export(str(models_dir / "obj_000002.ply"))
    trimesh.creation.box(extents=[40.0, 40.0, 40.0]).export(str(models_dir / "obj_000003.ply"))
    (models_dir / "models_info.json").write_text(json.dumps({
        "2": {"diameter": 113.6},
        "3": {"diameter": 69.3, "symmetries_continuous": [{"axis": [0, 0, 1], "offset": [0, 0, 0]}]},
    }))
    return root


# ---------- BopScene ----------
def test_scene_frames_camera_and_depth_scale(synthetic_scene):
    scene = BopScene(str(synthetic_scene / "test" / "000007"))
    assert scene.scene_id == 7
    assert scene.frame_ids == [1, 5]          # 帧 9 没有 rgb，被跳过
    K = scene.cam_K(1)
    assert K.shape == (3, 3) and K[0, 0] == 500.0 and K[0, 2] == 16.0 and K[1, 2] == 12.0
    assert scene.depth_scale_mm(5) == pytest.approx(0.1)
    assert scene.depth_scale_m(5) == pytest.approx(1e-4)
    assert scene.rgb_path(5).endswith(os.path.join("rgb", "000005.png"))
    assert scene.mask_visib_path(1, 1).endswith(os.path.join("mask_visib", "000001_000001.png"))


def test_scene_gt_in_meters(synthetic_scene):
    scene = BopScene(str(synthetic_scene / "test" / "000007"))
    insts = scene.gt(1)
    assert [i.obj_id for i in insts] == [2, 3]
    assert [i.inst_idx for i in insts] == [0, 1]
    assert np.allclose(insts[0].t, [0.010, 0.020, 0.500])
    assert np.allclose(insts[0].R, _rot([0, 0, 1], 30))
    assert np.allclose(insts[0].pose()[:3, 3], insts[0].t)


def test_find_instance_matches_by_obj_id_when_order_swapped(synthetic_scene):
    scene = BopScene(str(synthetic_scene / "test" / "000007"))
    first = scene.gt(1)
    obj2 = scene.find_instance(5, first[0].obj_id, first[0].inst_idx)
    assert obj2 is not None and obj2.obj_id == 2 and obj2.inst_idx == 1
    assert np.allclose(obj2.t, [0.011, 0.021, 0.501])
    obj3 = scene.find_instance(5, 3, 1)
    assert obj3 is not None and obj3.obj_id == 3 and obj3.inst_idx == 0
    assert scene.find_instance(5, 4, 0) is None
    assert scene.find_instance(1234, 2, 0) is None


def test_scene_without_gt_and_without_images(tmp_path):
    d = tmp_path / "test" / "000001"
    d.mkdir(parents=True)
    (d / "scene_camera.json").write_text(json.dumps({"1": {"cam_K": K_LIST, "depth_scale": 1.0}}))
    with pytest.raises(FileNotFoundError):
        BopScene(str(d))
    _write_png(str(d / "rgb" / "000001.png"), np.zeros((H, W, 3), dtype=np.uint8))
    scene = BopScene(str(d))
    assert scene.gt(1) == [] and scene.find_instance(1, 1, 0) is None


# ---------- build_label_mask ----------
def test_build_label_mask_values_and_overlap(synthetic_scene, caplog):
    scene = BopScene(str(synthetic_scene / "test" / "000007"))
    insts = scene.gt(1)
    with caplog.at_level("WARNING"):
        label = build_label_mask(scene, 1, insts, shape=(H, W))
    assert label.shape == (H, W) and label.dtype == np.uint8
    assert label[3, 5] == 1
    assert label[12, 15] == 2
    assert label[9, 11] == 2            # 重叠区域后者覆盖前者
    assert label[0, 0] == 0
    assert set(np.unique(label).tolist()) == {0, 1, 2}
    assert any("重叠 4 像素" in r.getMessage() for r in caplog.records)


def test_build_label_mask_none_and_missing_mask(synthetic_scene, caplog):
    scene = BopScene(str(synthetic_scene / "test" / "000007"))
    insts = scene.gt(5)
    # 第一个实例本帧无真值（None），第二个实例的 mask 文件缺失（inst_idx=5 不存在）
    from utils.bop_utils import GtInstance
    fake = GtInstance(inst_idx=5, obj_id=2, R=np.eye(3), t=np.zeros(3))
    with caplog.at_level("WARNING"):
        label = build_label_mask(scene, 5, [None, fake, insts[1]], shape=(H, W))
    assert label.shape == (H, W)
    assert not (label == 1).any() and not (label == 2).any()
    assert label[21, 29] == 3           # 第三个实例像素值 = 3
    assert any("缺少" in r.getMessage() for r in caplog.records)


def test_build_label_mask_resizes_to_shape(synthetic_scene):
    scene = BopScene(str(synthetic_scene / "test" / "000007"))
    label = build_label_mask(scene, 1, scene.gt(1), shape=(2 * H, 2 * W))
    assert label.shape == (2 * H, 2 * W)
    assert label[6, 10] == 1 and label[24, 30] == 2


# ---------- 模型 ----------
def test_load_bop_mesh_is_in_meters(synthetic_scene):
    mesh = load_bop_mesh(str(synthetic_scene / "models"), 2)
    assert isinstance(mesh, trimesh.Trimesh)
    assert np.allclose(mesh.extents, [0.1, 0.05, 0.02], atol=1e-9)


def test_load_models_info_and_is_symmetric(synthetic_scene):
    info = load_models_info(str(synthetic_scene / "models"))
    assert set(info) == {"2", "3"}
    assert not is_symmetric(info["2"]) and is_symmetric(info["3"])
    assert not is_symmetric({}) and not is_symmetric(None)


def test_symmetry_tfs_from_info():
    tfs = symmetry_tfs_from_info({})
    assert tfs.shape == (1, 4, 4) and np.allclose(tfs[0], np.eye(4))
    assert np.allclose(symmetry_tfs_from_info(None)[0], np.eye(4))

    disc = np.eye(4); disc[:3, :3] = _rot([0, 0, 1], 180); disc[:3, 3] = [18.91, 2.92, -1.67]
    tfs = symmetry_tfs_from_info({"symmetries_discrete": [disc.reshape(16).tolist()]})
    assert tfs.shape == (2, 4, 4)
    assert np.allclose(tfs[0], np.eye(4))
    assert np.allclose(tfs[1][:3, 3], [0.01891, 0.00292, -0.00167])      # mm → m
    assert np.allclose(tfs[1][:3, :3], disc[:3, :3])

    tfs = symmetry_tfs_from_info({"symmetries_continuous": [{"axis": [0, 0, 1], "offset": [0, 0, 0]}]}, rot_step_deg=90)
    assert tfs.shape == (5, 4, 4)                 # 单位阵 + 0/90/180/270°
    assert np.allclose(tfs[0], np.eye(4))
    assert np.allclose(tfs[1][:3, :3], np.eye(3))
    assert np.allclose(tfs[2][:3, :3], _rot([0, 0, 1], 90))
    assert np.allclose(tfs[3][:3, :3], _rot([0, 0, 1], 180))
    assert np.allclose(tfs[4][:3, :3], _rot([0, 0, 1], 270))
    assert np.allclose(tfs[:, :3, 3], 0)

    tfs = symmetry_tfs_from_info({"symmetries_continuous": [{"axis": [0, 1, 0], "offset": [1000, 0, 0]}]}, rot_step_deg=120)
    assert tfs.shape == (4, 4, 4)
    # ang=0° 为单位阵；绕过点 offset=(1,0,0) 的 Y 轴旋转 R 时，平移应为 (I - R) @ offset
    assert np.allclose(tfs[1], np.eye(4), atol=1e-9)
    R120 = _rot([0, 1, 0], 120)
    assert np.allclose(tfs[2][:3, :3], R120)
    assert np.allclose(tfs[2][:3, 3], (np.eye(3) - R120) @ np.array([1.0, 0.0, 0.0]), atol=1e-9)
    # 旋转轴上的点 offset 在所有连续对称变换下应为不动点
    offset_m = np.array([1.0, 0.0, 0.0])
    for tf in tfs[1:]:
        assert np.allclose(tf[:3, :3] @ offset_m + tf[:3, 3], offset_m, atol=1e-9)


def test_find_instance_disambiguates_same_obj_id_by_ref_t(tmp_path):
    """同类多实例中某一实例消失或换序时，通过 ref_t + exclude_inst_idxs 仍能正确匹配。"""
    scene_dir = tmp_path / "test" / "000008"
    scene_dir.mkdir(parents=True)
    (scene_dir / "scene_camera.json").write_text(json.dumps({"1": {"cam_K": K_LIST, "depth_scale": 0.1}}))
    gt = {
        "1": [
            _gt_entry(5, np.eye(3), [100.0, 0.0, 500.0]),
            _gt_entry(5, np.eye(3), [-200.0, 50.0, 700.0]),
        ]
    }
    (scene_dir / "scene_gt.json").write_text(json.dumps(gt))
    _write_png(str(scene_dir / "rgb" / "000001.png"), np.zeros((H, W, 3), dtype=np.uint8))

    scene = BopScene(str(scene_dir))
    m_near_second = scene.find_instance(1, 5, 0, ref_t=np.array([-0.19, 0.05, 0.70]))
    assert m_near_second is not None and m_near_second.inst_idx == 1
    m_other = scene.find_instance(1, 5, 1, ref_t=np.array([-0.19, 0.05, 0.70]), exclude_inst_idxs={1})
    assert m_other is not None and m_other.inst_idx == 0


# ---------- 误差 ----------
def test_pose_errors_symmetry_aware():
    T_gt = np.eye(4); T_gt[:3, 3] = [0.1, 0.0, 0.8]
    T_est = T_gt.copy(); T_est[:3, :3] = _rot([0, 0, 1], 90)
    t_e, r_e = pose_errors(T_est, T_gt, None)
    assert t_e == pytest.approx(0.0, abs=1e-12)
    assert np.rad2deg(r_e) == pytest.approx(90.0, abs=1e-6)
    sym = symmetry_tfs_from_info({"symmetries_continuous": [{"axis": [0, 0, 1], "offset": [0, 0, 0]}]}, rot_step_deg=5)
    t_e, r_e = pose_errors(T_est, T_gt, sym)
    assert t_e == pytest.approx(0.0, abs=1e-12)
    assert r_e == pytest.approx(0.0, abs=1e-6)
    # 平移误差与旋转误差各自独立取最小
    T_est2 = T_est.copy(); T_est2[:3, 3] += [0.0, 0.003, 0.004]
    t_e, r_e = pose_errors(T_est2, T_gt, sym)
    assert t_e == pytest.approx(0.005, abs=1e-9) and r_e == pytest.approx(0.0, abs=1e-6)


def test_add_vs_adds_on_square():
    pts = np.array([[1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0]], dtype=np.float64) * 0.05
    T_gt = np.eye(4); T_gt[:3, 3] = [0, 0, 1]
    T_est = T_gt.copy(); T_est[:3, :3] = _rot([0, 0, 1], 90)
    assert adds_error(T_est, T_gt, pts) == pytest.approx(0.0, abs=1e-9)
    assert add_error(T_est, T_gt, pts) > 0.05
    assert add_error(T_gt, T_gt, pts) == pytest.approx(0.0, abs=1e-12)
    T_shift = T_gt.copy(); T_shift[:3, 3] += [0.003, 0, 0]
    assert add_error(T_shift, T_gt, pts) == pytest.approx(0.003, abs=1e-9)


def test_sample_model_points():
    pts = np.random.default_rng(1).normal(size=(50, 3))
    assert sample_model_points(pts, n=100) is not None and sample_model_points(pts, n=100).shape == (50, 3)
    sub = sample_model_points(pts, n=10, seed=3)
    assert sub.shape == (10, 3)
    assert np.allclose(sub, sample_model_points(pts, n=10, seed=3))
    mesh = trimesh.creation.box(extents=[1, 1, 1])
    assert sample_model_points(mesh, n=4).shape == (4, 3)


# ---------- BOP csv ----------
def test_write_bop_csv_format(tmp_path):
    path = tmp_path / "res.csv"
    R = _rot([0, 0, 1], 90)
    write_bop_csv(str(path), [{"scene_id": 48, "im_id": 36, "obj_id": 6, "score": 1.0,
                               "R": R, "t_m": [0.01, -0.02, 0.8], "time": -1}])
    lines = path.read_text().strip().splitlines()
    assert lines[0] == "scene_id,im_id,obj_id,score,R,t,time"
    assert len(lines) == 2
    cols = lines[1].split(",")
    assert cols[:4] == ["48", "36", "6", "1.0"]
    R_vals = np.array([float(v) for v in cols[4].split(" ")])
    assert R_vals.shape == (9,) and np.allclose(R_vals.reshape(3, 3), R, atol=1e-6)
    t_vals = np.array([float(v) for v in cols[5].split(" ")])
    assert np.allclose(t_vals, [10.0, -20.0, 800.0], atol=1e-6)      # 米 → 毫米
    assert float(cols[6]) == -1.0


# ---------- mask_to_bbox ----------
def test_mask_to_bbox():
    assert mask_to_bbox(np.zeros((10, 10), dtype=np.uint8)) == LOST_BBOX
    m = np.zeros((20, 30), dtype=np.uint8)
    m[5:9, 7:19] = 1
    bbox = mask_to_bbox(m)
    assert bbox == [7, 5, 12, 4]
    assert all(type(v) is int for v in bbox)
    # 标签图 / bool 输入都按非零算前景
    assert mask_to_bbox(m.astype(bool)) == [7, 5, 12, 4]
    assert mask_to_bbox(m * 3) == [7, 5, 12, 4]
