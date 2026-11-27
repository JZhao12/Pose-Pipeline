"""M2 offline/ 对称性解析与旋转抖动抑制的 CPU 单元测试与 GPU 集成测试。"""
import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial.transform import Rotation

import multi_tracker
import run_bop_multi
import run_offline
import run_offline_multi
from utils.bop_utils import continuous_axes_from_info, symmetry_tfs_from_info
from utils.pose_utils import load_offline_symmetry, to_numpy_mat

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OFFLINE_DIR = os.path.join(ROOT, "offline")
YCBV_DIR = os.path.join(ROOT, "datasets", "ycbv")
GPU_SKIP = pytest.mark.skipif(
    os.environ.get("PP_GPU_TESTS") != "1",
    reason="设置 PP_GPU_TESTS=1 才运行 GPU 集成测试",
)


def _make_seq(seq_dir, n_frames=2, symmetry=None, mask_box=(10, 16, 38, 48)):
    seq_dir.mkdir(parents=True, exist_ok=True)
    (seq_dir / "rgb").mkdir(exist_ok=True)
    (seq_dir / "depth").mkdir(exist_ok=True)
    (seq_dir / "masks").mkdir(exist_ok=True)
    (seq_dir / "mesh").mkdir(exist_ok=True)

    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    depth = np.full((48, 64), 600, dtype=np.uint16)
    mask = np.zeros((48, 64), dtype=np.uint8)
    y0, x0, y1, x1 = mask_box
    mask[y0:y1, x0:x1] = 255
    for i in range(n_frames):
        fn = f"{i:06d}.png"
        cv2.imwrite(str(seq_dir / "rgb" / fn), rgb)
        cv2.imwrite(str(seq_dir / "depth" / fn), depth)
    cv2.imwrite(str(seq_dir / "masks" / "000000.png"), mask)
    np.savetxt(str(seq_dir / "cam_K.txt"), np.array([[500.0, 0.0, 32.0], [0.0, 500.0, 24.0], [0.0, 0.0, 1.0]]))
    (seq_dir / "depth_scale.txt").write_text("0.001\n")
    trimesh.creation.box(extents=[0.06, 0.06, 0.06]).export(str(seq_dir / "mesh" / "mesh.obj"))
    if symmetry is not None:
        (seq_dir / "symmetry.json").write_text(json.dumps(symmetry), encoding="utf-8")
    return seq_dir


def _spin_rms_deg(poses, axis):
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    angles = []
    for i in range(1, len(poses)):
        if np.isnan(poses[i - 1]).any() or np.isnan(poses[i]).any():
            continue
        R_rel = poses[i - 1, :3, :3].T @ poses[i, :3, :3]
        rv = Rotation.from_matrix(R_rel).as_rotvec()
        angles.append(float(np.rad2deg(abs(np.dot(rv, ax)))))
    return float(np.sqrt(np.mean(np.square(angles))))


# ---------------------------------------------------------------------------
# 1. CPU: load_offline_symmetry & bop_utils
# ---------------------------------------------------------------------------


def test_load_offline_symmetry_missing_and_explicit_override(tmp_path):
    seq = _make_seq(tmp_path / "no_sym")
    tfs, axes = load_offline_symmetry(str(seq))
    assert tfs is None
    assert axes.shape == (0, 3) and axes.dtype == np.float64

    with pytest.raises(FileNotFoundError):
        load_offline_symmetry(str(seq), symmetry_file=str(tmp_path / "missing.json"))
    with pytest.raises(ValueError):
        load_offline_symmetry(str(seq), symmetry_file="")

    # symmetry_file 应覆盖 seq_dir/symmetry.json
    (seq / "symmetry.json").write_text(json.dumps({"symmetries_continuous": [{"axis": [1, 0, 0]}]}))
    override = tmp_path / "override.json"
    override.write_text(json.dumps({"symmetries_continuous": [{"axis": [0, 0, 2]}]}))
    tfs_ov, axes_ov = load_offline_symmetry(str(seq), symmetry_file=str(override))
    assert tfs_ov.shape == (73, 4, 4)
    assert axes_ov.shape == (1, 3)
    assert np.allclose(axes_ov[0], [0.0, 0.0, 1.0])


def test_load_offline_symmetry_units_discrete_continuous_and_empty_lists(tmp_path):
    # 默认 m vs 显式 mm（验证固定点与平移缩放）
    disc = np.eye(4)
    disc[:3, :3] = Rotation.from_euler("z", 180, degrees=True).as_matrix()
    disc[:3, 3] = [100.0, -50.0, 20.0]

    seq_mm = _make_seq(
        tmp_path / "mm",
        symmetry={
            "unit": "mm",
            "symmetries_discrete": [disc.reshape(16).tolist()],
            "symmetries_continuous": [{"axis": [0.0, 3.0, 0.0], "offset": [1000.0, 0.0, 0.0]}],
        },
    )
    tfs_mm, axes_mm = load_offline_symmetry(str(seq_mm), rot_step_deg=90.0)
    assert tfs_mm.shape == (6, 4, 4)  # I + 1 discrete + 4 continuous (0,90,180,270)
    assert np.allclose(tfs_mm[0], np.eye(4))
    assert np.allclose(tfs_mm[1][:3, 3], [0.1, -0.05, 0.02])
    assert axes_mm.shape == (1, 3) and np.allclose(axes_mm[0], [0.0, 1.0, 0.0])
    offset_m = np.array([1.0, 0.0, 0.0])
    for tf in tfs_mm[2:]:
        assert np.allclose(tf[:3, :3] @ offset_m + tf[:3, 3], offset_m, atol=1e-9)

    seq_m = _make_seq(
        tmp_path / "m",
        symmetry={"symmetries_continuous": [{"axis": [0.0, 1.0, 0.0], "offset": [1.0, 0.0, 0.0]}]},
    )
    tfs_m, _ = load_offline_symmetry(str(seq_m), rot_step_deg=180.0)
    assert np.allclose(tfs_m[-1][:3, 3], [2.0, 0.0, 0.0], atol=1e-9)

    # 空离散/连续列表返回 None 与 (0, 3)
    seq_empty = _make_seq(tmp_path / "empty", symmetry={"symmetries_discrete": [], "symmetries_continuous": []})
    tfs_emp, axes_emp = load_offline_symmetry(str(seq_empty))
    assert tfs_emp is None and axes_emp.shape == (0, 3)

    # 仅含单位阵离散项时返回 (2, 4, 4) 与 (0, 3)
    seq_id = _make_seq(tmp_path / "id_only", symmetry={"symmetries_discrete": [np.eye(4).tolist()]})
    tfs_id, axes_id = load_offline_symmetry(str(seq_id))
    assert tfs_id.shape == (2, 4, 4) and axes_id.shape == (0, 3)

    # 多连续对称轴
    seq_multi = _make_seq(
        tmp_path / "multi",
        symmetry={
            "symmetries_continuous": [
                {"axis": [0.0, 5.0, 0.0]},
                {"axis": [0.0, 0.0, -4.0], "offset": [0.0, 0.0, 0.0]},
            ]
        },
    )
    tfs_mu, axes_mu = load_offline_symmetry(str(seq_multi), rot_step_deg=90.0)
    assert tfs_mu.shape == (9, 4, 4)
    assert axes_mu.shape == (2, 3)
    assert np.allclose(axes_mu, [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])


def test_load_offline_symmetry_rejects_malformed_inputs(tmp_path):
    seq = _make_seq(tmp_path / "bad")
    (seq / "symmetry.json").write_text("{bad json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_offline_symmetry(str(seq))

    bad_payloads = [
        [],
        {"unit": "cm", "symmetries_continuous": [{"axis": [0, 1, 0]}]},
        {"symmetries_discrete": [np.eye(3).tolist()]},
        {"symmetries_discrete": [[1.0] * 15 + [float("nan")]]},
        {"symmetries_continuous": [{"axis": [0, 0, 0]}]},
        {"symmetries_continuous": [{"axis": [1, 0]}]},
        {"symmetries_continuous": [{"axis": [0, 1, 0], "offset": [1, 2]}]},
    ]
    for payload in bad_payloads:
        (seq / "symmetry.json").write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError):
            load_offline_symmetry(str(seq))

    (seq / "symmetry.json").write_text(json.dumps({"symmetries_continuous": [{"axis": [0, 1, 0]}]}))
    for bad_step in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            load_offline_symmetry(str(seq), rot_step_deg=bad_step)


def test_bop_continuous_axes_and_hardened_symmetry_tfs():
    assert continuous_axes_from_info(None).shape == (0, 3)
    assert continuous_axes_from_info({}).shape == (0, 3)
    assert continuous_axes_from_info({"symmetries_continuous": []}).shape == (0, 3)
    assert continuous_axes_from_info({"symmetries_discrete": [np.eye(4).tolist()]}).shape == (0, 3)

    multi_info = {
        "symmetries_continuous": [
            {"axis": [0, 0, 4], "offset": [0, 0, 0]},
            {"axis": [0, -2, 0], "offset": [0, 0, 0]},
        ]
    }
    axes = continuous_axes_from_info(multi_info)
    assert axes.shape == (2, 3) and axes.dtype == np.float64
    assert np.allclose(axes, [[0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])

    # 空 symmetries_continuous 不应再抛 IndexError
    tfs_empty_cont = symmetry_tfs_from_info({"symmetries_continuous": []})
    assert tfs_empty_cont.shape == (1, 4, 4)
    # 多轴连续对称也应展开
    tfs_multi = symmetry_tfs_from_info(multi_info, rot_step_deg=90.0)
    assert tfs_multi.shape == (9, 4, 4)

    with pytest.raises(ValueError):
        continuous_axes_from_info({"symmetries_continuous": [{"axis": [0, 0, 0]}]})
    with pytest.raises(ValueError):
        symmetry_tfs_from_info(multi_info, rot_step_deg=0.0)


# ---------------------------------------------------------------------------
# 2. CPU: ObjectTrack 滤波位姿同步 & Runners 接线（Mock）
# ---------------------------------------------------------------------------


def test_object_track_returns_filtered_pose_only_with_continuous_axes(monkeypatch, tmp_path):
    class _FakeFP:
        def __init__(self, model_pts, model_normals, mesh, symmetry_tfs, scorer, refiner, glctx, debug_dir):
            self.pose_last = None
            self.symmetry_tfs = symmetry_tfs
            self._center = np.array([0.0, 0.025, 0.0], dtype=np.float64)
            self._next_pose_orig = np.eye(4, dtype=np.float64)

        def get_tf_to_centered_mesh(self):
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = -self._center
            return torch.as_tensor(T, dtype=torch.float32)

        def register(self, K, rgb, depth, ob_mask, iteration):
            T_cent = self._next_pose_orig @ np.linalg.inv(to_numpy_mat(self.get_tf_to_centered_mesh()))
            self.pose_last = torch.as_tensor(T_cent, dtype=torch.float32).reshape(1, 4, 4)
            return self._next_pose_orig.copy()

        def track_one(self, rgb, depth, K, iteration):
            T_cent = self._next_pose_orig @ np.linalg.inv(to_numpy_mat(self.get_tf_to_centered_mesh()))
            self.pose_last = torch.as_tensor(T_cent, dtype=torch.float32).reshape(1, 4, 4)
            return self._next_pose_orig.copy()

    monkeypatch.setattr(multi_tracker, "FoundationPose", _FakeFP)
    mesh = trimesh.creation.box(extents=[0.06, 0.05, 0.06])
    K = np.array([[500.0, 0.0, 32.0], [0.0, 500.0, 24.0], [0.0, 0.0, 1.0]])
    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    depth = np.full((48, 64), 0.6, dtype=np.float32)
    mask = np.ones((48, 64), dtype=np.uint8)

    tr_base = multi_tracker.ObjectTrack("base", mesh, None, None, None, 0.05, str(tmp_path / "b"))
    tr_sym = multi_tracker.ObjectTrack(
        "sym", mesh, None, None, None, 0.05, str(tmp_path / "s"),
        symmetry_tfs=np.eye(4)[None],
        continuous_axes=np.array([[0.0, 1.0, 0.0]]),
    )

    T0 = np.eye(4); T0[:3, 3] = [0.0, 0.0, 0.6]
    tr_base.est._next_pose_orig = T0
    tr_sym.est._next_pose_orig = T0
    tr_base.register(rgb, depth, K, mask, iteration=1)
    tr_sym.register(rgb, depth, K, mask, iteration=1)

    rng = np.random.default_rng(7)
    poses_base, poses_sym = [T0], [T0]
    for f in range(1, 30):
        T_m = np.eye(4)
        T_m[:3, :3] = Rotation.from_euler("y", float(rng.normal(0.0, 4.0)), degrees=True).as_matrix()
        T_m[:3, 3] = [0.0, 0.0, 0.6]
        tr_base.est._next_pose_orig = T_m
        tr_sym.est._next_pose_orig = T_m

        out_b = tr_base.track(rgb, depth, K, [0, 0, 64, 48], 1, f"{f:06d}")
        out_s = tr_sym.track(rgb, depth, K, [0, 0, 64, 48], 1, f"{f:06d}")
        # 无 continuous_axes 时保持精确返回原始 track_one 输出
        assert np.allclose(out_b, T_m, atol=1e-6)
        # 启用 continuous_axes 时 est.pose_last 与返回位姿应通过 centered mesh 变换保持一致
        tf_c = to_numpy_mat(tr_sym.est.get_tf_to_centered_mesh())
        assert np.allclose(to_numpy_mat(tr_sym.est.pose_last) @ tf_c, out_s, atol=1e-5)
        poses_base.append(out_b)
        poses_sym.append(out_s)

    assert _spin_rms_deg(np.asarray(poses_sym), [0, 1, 0]) <= 0.3 * _spin_rms_deg(np.asarray(poses_base), [0, 1, 0])


def test_runners_symmetry_cli_and_forwarding_cpu(monkeypatch, tmp_path):
    # 1. --help 检查
    for script, flag in (
        ("src/run_offline.py", "--symmetry_file"),
        ("src/run_offline_multi.py", "--symmetry_files"),
    ):
        proc = subprocess.run([sys.executable, script, "--help"], cwd=ROOT, capture_output=True, text=True, check=True)
        assert flag in proc.stdout

    # 2. run_offline & run_offline_multi 早期校验：失败时不得创建 results/ 目录
    seq_a = _make_seq(tmp_path / "offline" / "obj_a", n_frames=2, mask_box=(4, 4, 20, 24))
    seq_b = _make_seq(tmp_path / "offline" / "obj_b", n_frames=2, mask_box=(24, 30, 42, 54))
    sym_a = tmp_path / "sym_a.json"
    sym_a.write_text(json.dumps({"symmetries_continuous": [{"axis": [0, 1, 0]}]}))

    res_missing = tmp_path / "res_missing"
    with pytest.raises(FileNotFoundError):
        run_offline.pose_track(
            str(seq_a), str(res_missing), 1, 1, 0.05, show_vis=False,
            symmetry_file=str(tmp_path / "no_such_sym.json"),
        )
    assert not res_missing.exists()

    monkeypatch.setattr(run_offline_multi, "src_path", str(tmp_path))
    with pytest.raises(ValueError):
        run_offline_multi.pose_track(["obj_a", "obj_b"], 1, 1, 0.05, show_vis=False, symmetry_files=[str(sym_a)])
    assert not (tmp_path / "results").exists()

    # 3. 验证 run_offline_multi 传逗号字符串时保留空位（"sym_a.json," -> [sym_a, None]）并透传 ObjectTrack
    recorded = []

    class _SpyTrack:
        def __init__(self, name, mesh, scorer, refiner, glctx, kf_scale, debug_dir, symmetry_tfs=None, continuous_axes=None):
            recorded.append((name, symmetry_tfs, continuous_axes))

        def register(self, *a, **kw):
            T = np.eye(4); T[:3, 3] = [0.0, 0.0, 0.6]
            return T

        def track(self, *a, **kw):
            T = np.eye(4); T[:3, 3] = [0.0, 0.0, 0.6]
            return T

        def draw(self, K, img, pose, **kw):
            return img

    class _DummyReader:
        def __init__(self, video_dir, shorter_side=None, zfar=np.inf):
            self.K = np.loadtxt(os.path.join(video_dir, "cam_K.txt")).reshape(3, 3)
            self.id_strs = ["000000", "000001"]

        def __len__(self):
            return 2

        def get_color(self, i):
            return np.zeros((48, 64, 3), dtype=np.uint8)

    class _DummyCutie:
        def initialize(self, *a, **kw):
            return [10, 10, 20, 20]

        def track(self, *a, **kw):
            return [10, 10, 20, 20]

        def track_mask(self, *a, **kw):
            m = np.zeros((48, 64), dtype=np.uint8)
            m[10:30, 10:30] = 1
            m[30:45, 30:50] = 2
            return m

    import FoundationPose.datareader as fp_dr
    import FoundationPose.estimater as fp_est

    monkeypatch.setattr(fp_dr, "YcbineoatReader", _DummyReader)
    monkeypatch.setattr(fp_est, "ScorePredictor", lambda *a, **kw: object())
    monkeypatch.setattr(fp_est, "PoseRefinePredictor", lambda *a, **kw: object())
    monkeypatch.setattr(fp_est, "dr", type("_Dr", (), {"RasterizeCudaContext": staticmethod(lambda: object())}))
    monkeypatch.setattr(run_offline_multi, "ScorePredictor", fp_est.ScorePredictor)
    monkeypatch.setattr(run_offline_multi, "PoseRefinePredictor", fp_est.PoseRefinePredictor)
    monkeypatch.setattr(run_offline_multi, "dr", fp_est.dr)
    monkeypatch.setattr(run_offline_multi, "Cutie", _DummyCutie)
    monkeypatch.setattr(run_offline_multi, "ObjectTrack", _SpyTrack)

    run_offline_multi.pose_track(
        ["obj_a", "obj_b"], 1, 1, 0.05, show_vis=False, symmetry_files=f"{sym_a},",
    )
    assert len(recorded) == 2
    assert recorded[0][0] == "obj_a" and recorded[0][1].shape == (73, 4, 4)
    assert np.allclose(recorded[0][2], [[0.0, 1.0, 0.0]])
    assert recorded[1][0] == "obj_b" and recorded[1][1] is None and recorded[1][2].shape == (0, 3)


def test_run_bop_multi_forwards_continuous_axes(monkeypatch, tmp_path):
    root = tmp_path / "bop"
    scene_dir = root / "test" / "000001"
    for sub in ("rgb", "depth", "mask_visib"):
        (scene_dir / sub).mkdir(parents=True)
    (root / "models").mkdir(parents=True)
    trimesh.creation.box(extents=[50.0, 50.0, 50.0]).export(str(root / "models" / "obj_000013.ply"))
    (root / "models" / "models_info.json").write_text(json.dumps({
        "13": {"diameter": 100.0, "symmetries_continuous": [{"axis": [0, 0, 1], "offset": [0, 0, 0]}]},
    }))
    K_list = [500.0, 0.0, 32.0, 0.0, 500.0, 24.0, 0.0, 0.0, 1.0]
    (scene_dir / "scene_camera.json").write_text(json.dumps({"1": {"cam_K": K_list, "depth_scale": 0.1}}))
    (scene_dir / "scene_gt.json").write_text(json.dumps({
        "1": [{"obj_id": 13, "cam_R_m2c": np.eye(3).reshape(-1).tolist(), "cam_t_m2c": [0.0, 0.0, 600.0]}],
    }))
    cv2.imwrite(str(scene_dir / "rgb" / "000001.png"), np.zeros((48, 64, 3), dtype=np.uint8))
    cv2.imwrite(str(scene_dir / "depth" / "000001.png"), np.full((48, 64), 6000, dtype=np.uint16))
    m = np.zeros((48, 64), dtype=np.uint8)
    m[10:38, 16:48] = 255
    cv2.imwrite(str(scene_dir / "mask_visib" / "000001_000000.png"), m)

    recorded = []

    class _SpyTrack:
        def __init__(self, name, mesh, scorer, refiner, glctx, kf_scale, debug_dir, symmetry_tfs=None, continuous_axes=None):
            recorded.append((name, symmetry_tfs, continuous_axes))

        def register(self, *a, **kw):
            T = np.eye(4); T[:3, 3] = [0.0, 0.0, 0.6]
            return T

        def draw(self, K, img, pose, **kw):
            return img

    monkeypatch.setattr(run_bop_multi, "ScorePredictor", lambda *a, **kw: object())
    monkeypatch.setattr(run_bop_multi, "PoseRefinePredictor", lambda *a, **kw: object())
    monkeypatch.setattr(run_bop_multi, "dr", type("_Dr", (), {"RasterizeCudaContext": staticmethod(lambda: object())}))
    monkeypatch.setattr(run_bop_multi, "ObjectTrack", _SpyTrack)

    run_bop_multi.pose_track(
        dataset_root=str(root),
        scene_name="000001",
        results_dir=str(tmp_path / "res"),
        mask_source="gt",
        est_refine_iter=1,
        track_refine_iter=1,
        show_vis=False,
    )
    assert len(recorded) == 1
    assert recorded[0][0] == "obj_000013"
    assert recorded[0][1].shape == (73, 4, 4)
    assert np.allclose(recorded[0][2], [[0.0, 0.0, 1.0]])


# ---------------------------------------------------------------------------
# 3. GPU Integration Tests (PP_GPU_TESTS=1, tmp_path sandboxes only)
# ---------------------------------------------------------------------------


def _make_offline_sandbox(sandbox_root, testcase, num_frames, symmetry=None):
    src_dir = os.path.join(OFFLINE_DIR, testcase)
    if not os.path.isdir(src_dir):
        pytest.skip(f"缺少数据集 {src_dir}")
    sandbox_root.mkdir(parents=True, exist_ok=True)
    for name in ("src", "FoundationPose", "Cutie"):
        os.symlink(os.path.join(ROOT, name), str(sandbox_root / name))
    (sandbox_root / "results").mkdir(parents=True)
    dst_dir = sandbox_root / "offline" / testcase
    for sub in ("rgb", "depth"):
        (dst_dir / sub).mkdir(parents=True)
        for fn in sorted(os.listdir(os.path.join(src_dir, sub)))[:num_frames]:
            os.symlink(os.path.join(src_dir, sub, fn), str(dst_dir / sub / fn))
    (dst_dir / "masks").mkdir()
    os.symlink(os.path.join(src_dir, "masks", "000000.png"), str(dst_dir / "masks" / "000000.png"))
    os.symlink(os.path.join(src_dir, "mesh"), str(dst_dir / "mesh"))
    for fn in ("cam_K.txt", "depth_scale.txt"):
        shutil.copy(os.path.join(src_dir, fn), str(dst_dir / fn))
    if symmetry is not None:
        (dst_dir / "symmetry.json").write_text(json.dumps(symmetry, indent=2), encoding="utf-8")
    return sandbox_root


@GPU_SKIP
def test_ball_d435_symmetry_reduces_spin_jitter_gpu(tmp_path):
    sb_no = _make_offline_sandbox(tmp_path / "no_sym", "ball_D435", 25, symmetry=None)
    sb_sy = _make_offline_sandbox(
        tmp_path / "with_sym",
        "ball_D435",
        25,
        symmetry={"unit": "m", "symmetries_continuous": [{"axis": [0.0, 1.0, 0.0], "offset": [0.0, 0.0, 0.0]}]},
    )
    cmd = ["src/run_offline.py", "--testcase", "ball_D435", "--no_vis", "--est_refine_iter", "5", "--track_refine_iter", "2"]
    for sb in (sb_no, sb_sy):
        proc = subprocess.run([sys.executable] + cmd, cwd=str(sb), capture_output=True, text=True, timeout=600)
        assert proc.returncode == 0, proc.stderr[-3000:]

    poses_no = np.load(sb_no / "results" / "ball_D435" / "pose.npy")
    poses_sy = np.load(sb_sy / "results" / "ball_D435" / "pose.npy")
    assert poses_no.shape == (25, 4, 4) and not np.isnan(poses_no).any()
    assert poses_sy.shape == (25, 4, 4) and not np.isnan(poses_sy).any()

    rms_no = _spin_rms_deg(poses_no, [0.0, 1.0, 0.0])
    rms_sy = _spin_rms_deg(poses_sy, [0.0, 1.0, 0.0])
    assert rms_sy <= 0.6 * rms_no, f"spin RMS not reduced >= 40%: no_sym={rms_no:.3f} vs sym={rms_sy:.3f}"


@GPU_SKIP
def test_teabox_d435_no_symmetry_backward_compat_gpu(tmp_path):
    sb = _make_offline_sandbox(tmp_path / "teabox", "teabox_D435", 10, symmetry=None)
    proc = subprocess.run(
        [sys.executable, "src/run_offline.py", "--testcase", "teabox_D435", "--no_vis", "--est_refine_iter", "5", "--track_refine_iter", "2"],
        cwd=str(sb), capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    poses = np.load(sb / "results" / "teabox_D435" / "pose.npy")
    assert poses.shape == (10, 4, 4) and not np.isnan(poses).any()


@GPU_SKIP
@pytest.mark.parametrize("scene,obj_id", [("000049", 13), ("000057", 18)])
def test_bop_continuous_symmetry_accuracy_gpu(tmp_path, scene, obj_id):
    scene_dir = os.path.join(YCBV_DIR, "test", scene)
    if not os.path.isdir(scene_dir):
        pytest.skip(f"缺少数据集 {scene_dir}")
    res = tmp_path / f"res_{scene}"
    proc = subprocess.run(
        [
            sys.executable, "src/run_bop_multi.py",
            "--dataset_root", YCBV_DIR, "--scene", scene, "--results_dir", str(res),
            "--obj_ids", str(obj_id), "--max_frames", "10", "--mask_source", "cutie",
            "--est_refine_iter", "5", "--track_refine_iter", "2", "--no_vis",
        ],
        cwd=ROOT, capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    ev = json.loads((res / "eval.json").read_text())
    summary = ev["objects"][f"obj_{obj_id:06d}"]["summary"]
    assert ev["objects"][f"obj_{obj_id:06d}"]["n_valid"] == 10
    assert summary["acc_add_s_0.1d"] > 0.5
    assert summary["t_err_mm_mean"] < 40.0
