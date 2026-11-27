"""针对代码审查 P0/P1 修复项的 CPU 回归测试（不污染仓库现有目录）。"""
import os
import subprocess
import sys
import types

import cv2
import numpy as np
import pytest
import torch
import trimesh

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FP_DIR = os.path.join(ROOT, "FoundationPose")
CNOS_DIR = os.path.join(ROOT, "cnosv2")


def _run_py(code: str, cwd: str = ROOT, extra_env=None):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


# ---------- 1. run_offline_video ----------
def test_run_offline_video_guards_and_creation(tmp_path):
    from run_offline_video import images_to_video

    img_dir = tmp_path / "imgs"
    out_mp4 = tmp_path / "out.mp4"

    with pytest.raises(ValueError):
        images_to_video(str(img_dir), str(out_mp4), fps=0)
    with pytest.raises(FileNotFoundError):
        images_to_video(str(img_dir), str(out_mp4), fps=30)

    img_dir.mkdir()
    with pytest.raises(FileNotFoundError):
        images_to_video(str(img_dir), str(out_mp4), fps=30)

    for idx in range(5):
        frame = np.full((32, 48, 3), idx * 40, dtype=np.uint8)
        assert cv2.imwrite(str(img_dir / f"{idx:06d}.png"), frame)

    saved = images_to_video(str(img_dir), str(out_mp4), fps=15)
    assert os.path.isfile(saved) and os.path.getsize(saved) > 0
    cap = cv2.VideoCapture(saved)
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 5
    cap.release()


# ---------- 2. run_offline_multi 前置校验 ----------
def _make_seq(base_dir, n_frames=3, K=None, depth_scale=0.001):
    for sub in ("rgb", "depth", "masks", "mesh"):
        (base_dir / sub).mkdir(parents=True, exist_ok=True)
    for i in range(n_frames):
        cv2.imwrite(str(base_dir / "rgb" / f"{i:06d}.png"), np.zeros((16, 20, 3), dtype=np.uint8))
        cv2.imwrite(str(base_dir / "depth" / f"{i:06d}.png"), np.full((16, 20), 500, dtype=np.uint16))
    cv2.imwrite(str(base_dir / "masks" / "000000.png"), np.ones((16, 20), dtype=np.uint8) * 255)
    if K is None:
        K = np.array([[500.0, 0.0, 10.0], [0.0, 500.0, 8.0], [0.0, 0.0, 1.0]])
    np.savetxt(str(base_dir / "cam_K.txt"), K)
    np.savetxt(str(base_dir / "depth_scale.txt"), [depth_scale])
    (base_dir / "mesh" / "mesh.obj").write_text("v 0 0 0\nv 0.1 0 0\nv 0 0.1 0\nf 1 2 3\n")


def test_run_offline_multi_prevalidation_rejects_bad_inputs(tmp_path):
    from run_offline_multi import _validate_testcases

    _make_seq(tmp_path / "a", n_frames=3)
    _make_seq(tmp_path / "b", n_frames=4)
    _make_seq(tmp_path / "c", n_frames=3, K=np.array([[600.0, 0.0, 10.0], [0.0, 600.0, 8.0], [0.0, 0.0, 1.0]]))
    _make_seq(tmp_path / "d", n_frames=3, depth_scale=0.00025)
    _make_seq(tmp_path / "ok", n_frames=3)

    with pytest.raises(ValueError, match="不能为空"):
        _validate_testcases([" ", ""], str(tmp_path))
    with pytest.raises(ValueError, match="重复"):
        _validate_testcases(["a", "a"], str(tmp_path))
    with pytest.raises(ValueError, match="同一段录像"):
        _validate_testcases(["a", "b"], str(tmp_path))
    with pytest.raises(ValueError, match="同一相机"):
        _validate_testcases(["a", "c"], str(tmp_path))
    with pytest.raises(ValueError, match="depth_scale"):
        _validate_testcases(["a", "d"], str(tmp_path))

    cleaned, _, ds, n = _validate_testcases([" a ", "ok"], str(tmp_path))
    assert cleaned == ["a", "ok"] and ds == pytest.approx(0.001) and n == 3


# ---------- 3. ObjectTrack 异常分支防御 ----------
def test_object_track_guards_implausible_register_and_track_recovery():
    from multi_tracker import ObjectTrack
    from utils.kalman_filter_6d import KalmanFilter6D

    K = np.array([[500.0, 0.0, 32.0], [0.0, 500.0, 24.0], [0.0, 0.0, 1.0]])
    img = np.zeros((48, 64, 3), dtype=np.uint8)
    depth = np.full((48, 64), 0.6, dtype=np.float32)
    mask = np.ones((48, 64), dtype=np.uint8)

    class _FaultyEst:
        def __init__(self):
            self.pose_last = None
            self.next_reg_pose = None
            self.next_track_pose = None
            self.fail_track = False

        def register(self, **kwargs):
            return self.next_reg_pose

        def track_one(self, **kwargs):
            if self.fail_track:
                raise RuntimeError("singular matrix")
            self.pose_last = torch.as_tensor(self.next_track_pose, dtype=torch.float32).reshape(1, 4, 4)
            return self.next_track_pose

    tr = ObjectTrack.__new__(ObjectTrack)
    tr.name = "test_obj"
    tr.est = _FaultyEst()
    tr.kf = KalmanFilter6D(0.05)
    tr.kf_state = None
    tr.pose_last_valid = None
    tr.fail_count = 0

    # iteration=0 必须报 ValueError
    with pytest.raises(ValueError):
        tr.register(img, depth, K, mask, iteration=0)

    # 首帧返回不合理深度（tz=0）必须拒绝并清空 pose_last
    bad_pose = np.eye(4)
    tr.est.pose_last = torch.as_tensor(bad_pose, dtype=torch.float32).reshape(1, 4, 4)
    tr.est.next_reg_pose = bad_pose
    with pytest.raises(RuntimeError):
        tr.register(img, depth, K, mask, iteration=1)
    assert tr.est.pose_last is None

    # 合法首帧注册成功
    good_pose = np.eye(4)
    good_pose[:3, 3] = [0.0, 0.0, 0.6]
    tr.est.pose_last = torch.as_tensor(good_pose, dtype=torch.float32).reshape(1, 4, 4)
    tr.est.next_reg_pose = good_pose
    out = tr.register(img, depth, K, mask, iteration=1)
    assert np.allclose(out, good_pose)
    saved_valid = tr.pose_last_valid.clone()

    # 跟踪 iteration=0 必须报 ValueError
    with pytest.raises(ValueError):
        tr.track(img, depth, K, [10, 10, 20, 20], iteration=0, frame_id="000001")

    # 精修返回不合理位姿时应返回 None、恢复合法 pose_last，且适当膨胀协方差而非死锁
    tr.est.next_track_pose = np.eye(4)  # tz=0 不合理
    prev_cov_diag = np.diag(tr.kf_state[1]).copy()
    assert tr.track(img, depth, K, [10, 10, 20, 20], iteration=1, frame_id="000001") is None
    assert torch.allclose(tr.est.pose_last, saved_valid)
    assert np.all(np.diag(tr.kf_state[1])[:3] > prev_cov_diag[:3])
    assert tr.fail_count == 1

    # 预测深度被污染为负数时不应在 image_point_to_xy 崩溃，而是优雅返回 None
    mean, cov = tr.kf_state
    mean_neg = mean.copy()
    mean_neg[2] = -0.5
    tr.kf_state = (mean_neg, cov)
    assert tr.track(img, depth, K, [10, 10, 20, 20], iteration=1, frame_id="000002") is None
    assert tr.fail_count == 2


# ---------- 4. FoundationPose Python & mycpp 修复 ----------
def test_foundationpose_no_global_logging_or_cuda_tensor_pollution():
    code = """
import logging, sys, torch, numpy as np, trimesh
logging.getLogger().setLevel(logging.WARNING)
sys.path.insert(0, 'FoundationPose')
import Utils
assert logging.getLogger().level == logging.WARNING, f"logging clobbered: {logging.getLogger().level}"

# compute_crop_window_tf_batch 不得修改全局默认张量类型，且应容忍退化深度与 0 宽度
poses = torch.eye(4, dtype=torch.float32).unsqueeze(0)
poses[0, 2, 3] = 0.0
K = np.array([[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
tfs = Utils.compute_crop_window_tf_batch(
    H=480, W=640, poses=poses, K=K, crop_ratio=1.2, out_size=(160, 160), method='box_3d', mesh_diameter=0.1
)
assert torch.isfinite(tfs).all()
assert torch.empty(1).device.type == 'cpu', f"default tensor type polluted: {torch.empty(1).device}"

# symmetry_tfs_from_info 连续对称应使用 (I-R)@offset 且 mm->m 且支持负轴
info = {"symmetries_continuous": [{"axis": [0, -1, 0], "offset": [1000, 0, 0]}]}
sym = Utils.symmetry_tfs_from_info(info, rot_angle_discrete=90)
assert np.allclose(sym[1], np.eye(4), atol=1e-9)
off = np.array([1.0, 0.0, 0.0])
for tf in sym[1:]:
    assert np.allclose(tf[:3, :3] @ off + tf[:3, 3], off, atol=1e-9)

# compute_mesh_diameter(mesh=...) 应返回正确对角线长度
box = trimesh.creation.box(extents=[0.3, 0.4, 0.0])
d = Utils.compute_mesh_diameter(mesh=box)
assert abs(d - 0.5) < 1e-6, f"unexpected diameter: {d}"

# TrainingConfig 应可正常实例化
from learning.training.training_config import TrainingConfig
cfg = TrainingConfig()
assert cfg.batch_size == 64

# mycpp 空输入不应段错误
import mycpp.build.mycpp as mycpp
out = mycpp.cluster_poses(30.0, 99999.0, [], [])
assert list(out) == []
print("FP_OK")
"""
    proc = _run_py(code)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "FP_OK" in proc.stdout


@pytest.mark.parametrize("rel_script", [
    "FoundationPose/learning/datasets/h5_dataset.py",
    "FoundationPose/learning/datasets/pose_dataset.py",
    "FoundationPose/learning/models/network_modules.py",
    "FoundationPose/learning/models/refine_network.py",
    "FoundationPose/learning/models/score_network.py",
    "FoundationPose/learning/training/predict_score.py",
    "FoundationPose/bundlesdf/tool.py",
])
def test_foundationpose_learning_and_bundlesdf_standalone_imports(rel_script):
    """HIGH-09: 修复 sys.path 层级后各模块应可独立导入，不再报 No module named 'Utils'/'learning'。"""
    proc = _run_py(
        f"import runpy; runpy.run_path({os.path.join(ROOT, rel_script)!r}, run_name='__test__')"
    )
    assert proc.returncode == 0, f"{rel_script} failed:\n{proc.stderr}"


def test_foundationpose_datareader_fixes(tmp_path):
    """HIGH-07: YcbineoatReader 路径/depth_scale/get_occ_mask 与 BopBaseReader.get_K 拷贝修复。"""
    # 路径刻意包含 rgb 子串
    seq = tmp_path / "rgb_seq_case"
    _make_seq(seq, n_frames=2, depth_scale=0.00025)
    bop = tmp_path / "bop_case"
    (bop / "rgb").mkdir(parents=True)
    (bop / "depth").mkdir(parents=True)
    cv2.imwrite(str(bop / "rgb" / "000001.png"), np.zeros((16, 20, 3), dtype=np.uint8))
    cv2.imwrite(str(bop / "depth" / "000001.png"), np.full((16, 20), 5000, dtype=np.uint16))
    (bop / "scene_camera.json").write_text(
        '{"1": {"cam_K": [500, 0, 10, 0, 500, 8, 0, 0, 1], "depth_scale": 0.1}}'
    )

    code = f"""
import sys, numpy as np
sys.path.insert(0, 'FoundationPose')
from datareader import YcbineoatReader, BopBaseReader, LinemodReader

r = YcbineoatReader({str(seq)!r})
d = r.get_depth(0)
assert abs(d[0, 0] - 500 * 0.00025) < 1e-6, d[0, 0]
occ = r.get_occ_mask(0)
assert occ.shape == (16, 20) and occ.dtype == np.uint8

b = BopBaseReader({str(bop)!r}, resize=0.5)
k1 = b.get_K(0)
k2 = b.get_K(0)
k3 = b.get_K(0)
assert np.allclose(k1, k2) and np.allclose(k2, k3) and abs(k1[0, 0] - 250.0) < 1e-6

lr = LinemodReader.__new__(LinemodReader)
lr.base_dir = {str(bop)!r}
try:
    lr.get_gt_mesh_file(1)
    raise AssertionError("expected FileNotFoundError")
except FileNotFoundError:
    pass
print("DR_OK")
"""
    proc = _run_py(code)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}"
    assert "DR_OK" in proc.stdout


# ---------- 5. cnosv2 CPU 回归 ----------
def test_cnosv2_cpu_fixes(tmp_path):
    mesh_path = tmp_path / "unit_box.ply"
    trimesh.creation.box(extents=[0.3, 0.4, 0.0]).export(str(mesh_path))
    npz_path = tmp_path / "det"

    code = f"""
import os, sys, torch, numpy as np
from src.utils.trimesh_utils import get_obj_diameter
from src.utils.bbox_utils import CropResizePad, xyxy_to_xywh, xywh_to_xyxy
from src.model.utils import Detections
from src.model.loss import PairwiseSimilarity
from src.model.dinov3 import CustomDINOv3

# CRIT-04: get_obj_diameter 不再翻倍
diam = get_obj_diameter({str(mesh_path)!r})
assert abs(diam - 0.5) < 1e-6, diam

# MED-23: 1D/2D xyxy<->xywh 一致性 & Detections.load_from_file 返回 dict 且含 boxes
b1 = np.array([10, 20, 40, 60])
b2 = np.array([[10, 20, 40, 60], [5, 6, 15, 26]])
assert xyxy_to_xywh(b1) == xyxy_to_xywh(b2)[0].tolist()
assert xywh_to_xyxy(np.array(xyxy_to_xywh(b1))) == b1.tolist()
assert np.array_equal(xywh_to_xyxy(xyxy_to_xywh(b2)), b2)

det = Detections({{
    "boxes": torch.tensor([[10, 20, 40, 60]], dtype=torch.long),
    "masks": torch.ones((1, 64, 64), dtype=torch.bool),
    "scores": torch.tensor([0.9]),
    "object_ids": torch.tensor([0]),
}})
det.to_numpy()
det.save_to_file(0, 0, 0.1, {str(npz_path)!r}, "custom")
loaded = Detections({str(npz_path)!r} + ".npz")
assert len(loaded) == 1 and loaded.boxes.shape == (1, 4)

# HIGH-16: 0 提案 & 退化框短路不崩溃
crp = CropResizePad(224)
empty_out = crp(torch.zeros((0, 3, 64, 64)), torch.zeros((0, 4), dtype=torch.long))
assert empty_out.shape == (0, 3, 224, 224)
deg_out = crp(torch.zeros((1, 3, 64, 64)), torch.tensor([[10, 10, 10, 10]], dtype=torch.long))
assert deg_out.shape == (1, 3, 224, 224)

empty_det = Detections({{
    "boxes": torch.zeros((0, 4), dtype=torch.long),
    "masks": torch.zeros((0, 64, 64), dtype=torch.bool),
    "scores": torch.zeros((0,)),
    "object_ids": torch.zeros((0,), dtype=torch.long),
}})
empty_det.apply_nms_per_object_id(0.5)
empty_det.apply_nms(0.5)

# HIGH-16: PairwiseSimilarity 分块 einsum 与 0 查询
ps = PairwiseSimilarity(chunk_size=2)
q = torch.randn(5, 16)
r = torch.randn(3, 7, 16)
s = ps(q, r)
assert s.shape == (5, 3, 7) and torch.isfinite(s).all()
expected = torch.nn.functional.cosine_similarity(q[:, None, None, :], r[None, :, :, :], dim=-1).clamp(0.0, 1.0)
assert torch.allclose(s, expected, atol=1e-5)
assert ps(torch.zeros((0, 16)), r).shape == (0, 3, 7)

# MED-25 & HIGH-16: CustomDINOv3 默认 patch_size=16、eval 模式与 0 提案短路
class _DummyBackbone(torch.nn.Module):
    embed_dim = 16
    def forward(self, x):
        return {{"x_norm_clstoken": torch.zeros((x.shape[0], 16), device=x.device)}}

dv3 = CustomDINOv3("dummy", _DummyBackbone(), "x_norm_clstoken", 224, 16, 224)
assert dv3.patch_size == 16 and not dv3.model.training
feats_empty = dv3.forward(np.zeros((64, 64, 3), dtype=np.uint8), empty_det)
assert feats_empty.shape == (0, 16)

# HIGH-18: 删除冗余 cnosv2/sam2 后在 cnosv2 目录下可直接导入 Python 3.10 编译版 sam2._C
assert not os.path.exists("sam2")
import sam2, sam2._C
assert "sam2_repo" in sam2.__file__, sam2.__file__
print("CNOS_CPU_OK")
"""
    proc = _run_py(code, cwd=CNOS_DIR)
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "CNOS_CPU_OK" in proc.stdout
