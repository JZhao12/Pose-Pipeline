"""GPU 冒烟测试：在 tmp 沙盒里用软链接复用源码/权重/数据，只跑前几帧，结果写到沙盒的 results/，不污染仓库。

默认跳过；设置 PP_GPU_TESTS=1 才运行。
"""
import json
import os
import sys
import shutil
import subprocess
import pytest
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
pytestmark = pytest.mark.skipif(os.environ.get("PP_GPU_TESTS") != "1", reason="设置 PP_GPU_TESTS=1 才运行 GPU 冒烟测试")

TESTCASES = ["teabox_D435", "medbox_D435"]
NUM_FRAMES = 6


@pytest.fixture
def sandbox(tmp_path):
    """迷你项目根：src/FoundationPose/Cutie 软链到真实目录，offline 只含前 NUM_FRAMES 帧。

    脚本用 os.path.abspath(__file__/..) 推项目根，abspath 不解析软链接，
    所以 src_path 就是这个沙盒目录，results/ 会写到沙盒里。
    """
    for name in ("src", "FoundationPose", "Cutie"):
        os.symlink(os.path.join(ROOT, name), str(tmp_path / name))
    (tmp_path / "results").mkdir()

    for tc in TESTCASES:
        src_dir = os.path.join(ROOT, "offline", tc)
        if not os.path.isdir(src_dir):
            pytest.skip(f"缺少数据集 {src_dir}")
        dst_dir = tmp_path / "offline" / tc
        for sub in ("rgb", "depth"):
            (dst_dir / sub).mkdir(parents=True)
            for fn in sorted(os.listdir(os.path.join(src_dir, sub)))[:NUM_FRAMES]:
                os.symlink(os.path.join(src_dir, sub, fn), str(dst_dir / sub / fn))
        (dst_dir / "masks").mkdir()
        os.symlink(os.path.join(src_dir, "masks", "000000.png"), str(dst_dir / "masks" / "000000.png"))
        os.symlink(os.path.join(src_dir, "mesh"), str(dst_dir / "mesh"))
        for fn in ("cam_K.txt", "depth_scale.txt"):
            shutil.copy(os.path.join(src_dir, fn), str(dst_dir / fn))
    return tmp_path


def _run(sandbox, cmd, cwd=None):
    proc = subprocess.run(
        [sys.executable] + cmd,
        cwd=str(cwd if cwd is not None else sandbox),
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, (
        f"returncode={proc.returncode}\n--- stdout (tail) ---\n{proc.stdout[-2000:]}"
        f"\n--- stderr (tail) ---\n{proc.stderr[-4000:]}"
    )


def _count(path, suffix):
    return len([f for f in os.listdir(path) if f.endswith(suffix)])


def _check_outputs(res_dir):
    poses = np.load(res_dir / "pose.npy")
    assert poses.shape == (NUM_FRAMES, 4, 4)
    assert not np.isnan(poses).any()
    bboxes = np.loadtxt(res_dir / "bbox_2d.txt", dtype=np.int64).reshape(-1, 4)
    assert bboxes.shape[0] == NUM_FRAMES


def test_single_object_runs(sandbox):
    _run(sandbox, [
        "src/run_offline.py", "--testcase", "teabox_D435", "--no_vis",
        "--est_refine_iter", "3", "--track_refine_iter", "2",
    ])
    res = sandbox / "results" / "teabox_D435"
    _check_outputs(res)
    assert _count(res / "ob_in_cam", ".txt") == NUM_FRAMES
    for sub in ("mask_visualization", "bbox_visualization", "pose_visualization"):
        assert _count(res / sub, ".png") == NUM_FRAMES, sub


def test_multi_object_runs(sandbox):
    _run(sandbox, [
        "src/run_offline_multi.py", "--testcases", "teabox_D435,medbox_D435", "--no_vis",
        "--est_refine_iter", "3", "--track_refine_iter", "2",
    ])
    for tc in TESTCASES:
        _check_outputs(sandbox / "results" / tc)
    assert _count(sandbox / "results" / "teabox_D435" / "pose_visualization", ".png") == NUM_FRAMES


BOP_ROOT = os.path.join(ROOT, "datasets", "ycbv")
BOP_SCENE = "000048"
BOP_FRAMES = 4


@pytest.mark.parametrize("mask_source", ["cutie", "gt"])
def test_bop_multi_runs(tmp_path, mask_source):
    """BOP/YCB-V 场景 000048 的前 4 个关键帧，追踪 obj 1 与 6；结果写到 tmp，不碰仓库 results/。"""
    if not os.path.isdir(os.path.join(BOP_ROOT, "test", BOP_SCENE)):
        pytest.skip(f"缺少数据集 {BOP_ROOT}/test/{BOP_SCENE}")
    res = tmp_path / "res"
    _run(tmp_path, [
        "src/run_bop_multi.py", "--dataset_root", BOP_ROOT, "--scene", BOP_SCENE,
        "--results_dir", str(res), "--obj_ids", "1,6", "--max_frames", str(BOP_FRAMES),
        "--mask_source", mask_source, "--no_vis",
        "--est_refine_iter", "3", "--track_refine_iter", "2",
    ], cwd=ROOT)
    for name in ("obj_000001", "obj_000006"):
        poses = np.load(res / name / "pose.npy")
        assert poses.shape == (BOP_FRAMES, 4, 4)
        assert not np.isnan(poses).any()
        bboxes = np.loadtxt(res / name / "bbox_2d.txt", dtype=np.int64).reshape(-1, 4)
        assert bboxes.shape[0] == BOP_FRAMES
        assert _count(res / name / "ob_in_cam", ".txt") == BOP_FRAMES
    assert _count(res / "pose_visualization", ".png") == BOP_FRAMES
    assert len((res / "frame_ids.txt").read_text().split()) == BOP_FRAMES
    assert len((res / "bop_results.csv").read_text().strip().splitlines()) == 1 + 2 * BOP_FRAMES
    ev = json.loads((res / "eval.json").read_text())
    assert ev["mask_source"] == mask_source and len(ev["frame_ids"]) == BOP_FRAMES
    for name in ("obj_000001", "obj_000006"):
        obj = ev["objects"][name]
        assert obj["n_valid"] == BOP_FRAMES
        for key in ("t_err_mm_mean", "t_err_mm_median", "rot_err_deg_mean", "rot_err_deg_median", "add_s_mean_mm", "acc_add_s_0.1d"):
            assert obj["summary"][key] is not None and np.isfinite(obj["summary"][key]), key


def test_cutie_zero_mask_and_reset_isolation_gpu(tmp_path):
    """HIGH-02 & HIGH-03: 全零首帧 mask 拦截、InferenceCore 空 mask unpad、跨序列实例复用不泄漏 ID。"""
    code = """
import sys, torch, numpy as np
sys.path.insert(0, 'src')
from VOT import Cutie

tracker = Cutie()
frame_non16 = np.zeros((375, 500, 3), dtype=np.uint8)

# 1. VOT.Cutie 拦截全零首帧 mask
try:
    tracker.initialize(frame_non16, {"mask": np.zeros((375, 500), dtype=np.uint8)})
    raise AssertionError("expected ValueError on all-zero mask")
except ValueError:
    pass

# 2. InferenceCore 空 mask 早退也必须 unpad 到原图尺寸 (1, 375, 500)
from torchvision.transforms.functional import to_tensor
prob = tracker.cutie_processor.step(
    to_tensor(frame_non16).cuda().float(),
    torch.zeros((375, 500), dtype=torch.uint8, device="cuda"),
    objects=[],
)
assert tuple(prob.shape) == (1, 375, 500), f"unpad failed: {prob.shape}"

# 3. 复用同一 Cutie 实例：先追踪 obj 1，再追踪 obj 2，输出不应泄漏 obj 1
frame = np.zeros((128, 128, 3), dtype=np.uint8)
frame[20:60, 20:60] = [255, 0, 0]
frame[70:110, 70:110] = [0, 255, 0]
m1 = np.zeros((128, 128), dtype=np.uint8); m1[20:60, 20:60] = 1
m2 = np.zeros((128, 128), dtype=np.uint8); m2[70:110, 70:110] = 2
tracker.initialize(frame, {"mask": m1})
tracker.initialize(frame, {"mask": m2})
out = tracker.track_mask(frame)
assert 1 not in np.unique(out).tolist(), f"object 1 leaked: {np.unique(out)}"
print("CUTIE_GPU_OK")
"""
    _run(tmp_path, ["-c", code], cwd=ROOT)


def test_foundationpose_cuda_extensions_fixes_gpu(tmp_path):
    """CRIT-02, HIGH-08, MED-16: common 无死锁/空张量/RPATH 直接导入；gridencoder C=1 fp16 梯度非零。"""
    # 1. 不提前 import torch 直接导入 common 与 gridencoder（验证 RPATH）
    code_rpath = """
import sys
sys.path.insert(0, 'FoundationPose/bundlesdf/mycuda')
import common, gridencoder
print("RPATH_OK")
"""
    _run(tmp_path, ["-c", code_rpath], cwd=ROOT)

    # 2. 触发原 common.cu 越界与 while(1){} 死锁分支（z_remain 远超体素区间总长）应立即安全钳位返回
    code_cuda = """
import sys, torch
sys.path.insert(0, 'FoundationPose/bundlesdf/mycuda')
import common, gridencoder

z_in_out = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], dtype=torch.float32, device="cuda")
z_sampled = torch.tensor([[0.5, 1.5, 99.0]], dtype=torch.float32, device="cuda")
z_vals = torch.zeros_like(z_sampled)
common.sampleRaysUniformOccupiedVoxels(z_in_out, z_sampled, z_vals)
torch.cuda.synchronize()
assert torch.allclose(z_vals.cpu(), torch.tensor([[1.5, 3.5, 4.0]]), atol=1e-4), z_vals

# 空张量不应触发 0-grid launch 错误
empty_z = torch.zeros((0, 4), dtype=torch.float32, device="cuda")
empty_io = torch.zeros((0, 2, 2), dtype=torch.float32, device="cuda")
common.sampleRaysUniformOccupiedVoxels(empty_io, empty_z, empty_z.clone())

# gridencoder C=1 fp16 backward 梯度非零
B, D, C, L, H = 8, 3, 1, 2, 16
offsets = torch.tensor([0, 64, 128], dtype=torch.int32, device="cuda")
inputs = torch.rand((B, D), dtype=torch.float32, device="cuda")
emb = torch.ones((128, C), dtype=torch.float16, device="cuda")
grad = torch.ones((L, B, C), dtype=torch.float16, device="cuda")
grad_emb = torch.zeros_like(emb)
dy_dx = torch.zeros((B, L * D * C), dtype=torch.float16, device="cuda")
grad_in = torch.zeros((B, D), dtype=torch.float16, device="cuda")
gridencoder.grid_encode_backward(grad, inputs, emb, offsets, grad_emb, B, D, C, L, 0.5, H, False, dy_dx, grad_in, 0, False)
torch.cuda.synchronize()
assert float(grad_emb.abs().sum().item()) > 0.0, "fp16 C=1 gradient was dropped!"
print("CUDA_EXT_OK")
"""
    _run(tmp_path, ["-c", code_cuda], cwd=ROOT)


def test_cnosv2_shifted_pyrender_and_multidet_inference_gpu(tmp_path):
    """CRIT-03, CRIT-04, HIGH-15: 偏移 mm 模型渲染 42/42 非空；多检测过滤后 npz 字段长度严格一致。"""
    ycbv_obj1 = os.path.join(BOP_ROOT, "models", "obj_000001.ply")
    ycbv_rgb = os.path.join(BOP_ROOT, "test", "000048", "rgb", "000001.png")
    if not (os.path.isfile(ycbv_obj1) and os.path.isfile(ycbv_rgb)):
        pytest.skip("缺少 datasets/ycbv 测试数据")

    import trimesh
    from PIL import Image

    # 1. 制造 +50mm 非居中偏移模型复现 CRIT-04：修复后 42 张模板必须全部非空
    shifted_ply = tmp_path / "obj_000001_shifted.ply"
    m = trimesh.load(ycbv_obj1, force="mesh")
    m.apply_translation([50.0, 0.0, 0.0])
    m.export(str(shifted_ply))

    tpl_shifted = tmp_path / "tpl_shifted"
    cnos_dir = os.path.join(ROOT, "cnosv2")
    _run(
        tmp_path,
        [
            "-m", "src.poses.pyrender",
            str(shifted_ply),
            "./src/poses/predefined_poses/obj_poses_level0.npy",
            str(tpl_shifted),
            "0", "False", "1.0", "0.4",
        ],
        cwd=cnos_dir,
    )
    pngs_shifted = sorted(tpl_shifted.glob("*.png"))
    assert len(pngs_shifted) == 42
    non_empty_shifted = sum(1 for p in pngs_shifted if Image.open(p).getbbox() is not None)
    assert non_empty_shifted == 42, f"shifted mesh only rendered {non_empty_shifted}/42 non-empty templates"

    # 2. 用带真实贴图的 BOP 模型 obj_000001.ply 渲染并测试多检测推理（num_max_dets=5）
    tpl_dir = tmp_path / "tpl_real"
    _run(
        tmp_path,
        [
            "-m", "src.poses.pyrender",
            ycbv_obj1,
            "./src/poses/predefined_poses/obj_poses_level0.npy",
            str(tpl_dir),
            "0", "False", "1.0", "0.4",
        ],
        cwd=cnos_dir,
    )
    pngs = sorted(tpl_dir.glob("*.png"))
    assert len(pngs) == 42
    assert sum(1 for p in pngs if Image.open(p).getbbox() is not None) == 42

    # 多检测阈值过滤（num_max_dets=5）后 bbox/segmentation/score/category_id 长度必须一致，且 top1 分数 > 0.80
    mask_out = tmp_path / "best_mask.png"
    _run(
        tmp_path,
        [
            "-m", "src.scripts.inference_custom",
            "--template_dir", str(tpl_dir),
            "--rgb_path", ycbv_rgb,
            "--mask_path", str(mask_out),
            "--num_max_dets", "5",
            "--conf_threshold", "0.5",
            "--stability_score_thresh", "0.8",
        ],
        cwd=cnos_dir,
    )
    assert mask_out.is_file()
    with np.load(str(tpl_dir / "cnos_results" / "detection.npz")) as det:
        n = len(det["bbox"])
        assert n >= 1
        assert len(det["score"]) == n
        assert len(det["category_id"]) == n
        assert len(det["segmentation"]) == n
        assert float(det["score"].max()) > 0.80, f"unexpected low top1 score: {det['score']}"

    # 3. 验证在已有 GlobalHydra 上下文中 load_sam2 不再报 MissingConfigException
    code_gh = """
from hydra import initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from src.model.sam2 import load_sam2
import os
GlobalHydra.instance().clear()
with initialize_config_dir(version_base=None, config_dir=os.path.abspath("configs")):
    m = load_sam2("configs/sam2.1/sam2.1_hiera_l.yaml", "./sam2_repo/checkpoints/sam2.1_hiera_large.pt", device="cuda")
    assert m is not None
print("SAM2_GH_OK")
"""
    _run(tmp_path, ["-c", code_gh], cwd=cnos_dir)
