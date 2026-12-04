"""跨运行确定性测试（M1 / R3 / F1）。

包含：
1. CPU 单元测试（始终运行）：
   - `FoundationPose/Utils.py` 中 `compute_mesh_diameter` 在 >10k 顶点上的确定性、全局 RNG 隔离、边界与向后兼容性；
   - `utils.pose_utils.configure_determinism` 与 `Utils.set_seed`（在子进程中运行或恢复 torch 标志，不污染主进程）；
   - `run_offline` / `run_offline_multi` / `run_bop_multi` 的 `pose_track` 签名向后兼容、clean-env 导入 `CUBLAS_WORKSPACE_CONFIG` 设置、CLI `--help` 包含 `--seed`。
2. GPU 端到端确定性测试（设置 `PP_GPU_TESTS=1` 时运行，均使用独立子进程与 `tmp_path` 沙盒，不污染仓库 `results/`）：
   - `offline/ball_D435`（10 帧，CLI vs 打乱 RNG 后的编程式 `pose_track()`）；
   - `run_offline_multi.py`（`teabox_D435,medbox_D435`）；
   - `run_bop_multi.py`（`datasets/ycbv/test/000048` `obj_ids=1,20`）；
   - `run_bop_multi.py`（`datasets/ycbv/test/000049` `obj_ids=13` 连续对称 `024_bowl`）。
"""
import inspect
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FP_DIR = os.path.join(ROOT, "FoundationPose")
BOP_ROOT = os.path.join(ROOT, "datasets", "ycbv")

gpu_only = pytest.mark.skipif(
    os.environ.get("PP_GPU_TESTS") != "1",
    reason="设置 PP_GPU_TESTS=1 才运行 GPU 确定性测试",
)


def _import_fp_utils():
    if FP_DIR not in sys.path:
        sys.path.insert(0, FP_DIR)
    import Utils
    return Utils


def _run_py_subprocess(code: str, cwd: str = ROOT, env_overrides=None, strip_env=()):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for key in strip_env:
        env.pop(key, None)
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )


def _run_cli_subprocess(cmd: list, cwd: str, strip_env=("CUBLAS_WORKSPACE_CONFIG", "PYTHONHASHSEED")):
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for key in strip_env:
        env.pop(key, None)
    proc = subprocess.run(
        [sys.executable] + cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, (
        f"returncode={proc.returncode}\n--- stdout (tail) ---\n{proc.stdout[-2000:]}"
        f"\n--- stderr (tail) ---\n{proc.stderr[-4000:]}"
    )
    return proc


def _make_offline_sandbox(sandbox_dir, testcases: list, num_frames: int):
    sandbox_dir.mkdir(parents=True, exist_ok=True)
    for name in ("src", "FoundationPose", "Cutie"):
        os.symlink(os.path.join(ROOT, name), str(sandbox_dir / name))
    (sandbox_dir / "results").mkdir()

    for tc in testcases:
        src_dir = os.path.join(ROOT, "offline", tc)
        if not os.path.isdir(src_dir):
            pytest.skip(f"缺少数据集 {src_dir}")
        dst_dir = sandbox_dir / "offline" / tc
        for sub in ("rgb", "depth"):
            (dst_dir / sub).mkdir(parents=True)
            files = sorted(os.listdir(os.path.join(src_dir, sub)))
            if len(files) < num_frames:
                pytest.skip(f"{src_dir}/{sub} 帧数不足 {num_frames}")
            for fn in files[:num_frames]:
                os.symlink(os.path.join(src_dir, sub, fn), str(dst_dir / sub / fn))
        (dst_dir / "masks").mkdir()
        os.symlink(os.path.join(src_dir, "masks", "000000.png"), str(dst_dir / "masks" / "000000.png"))
        os.symlink(os.path.join(src_dir, "mesh"), str(dst_dir / "mesh"))
        for fn in ("cam_K.txt", "depth_scale.txt"):
            shutil.copy(os.path.join(src_dir, fn), str(dst_dir / fn))
    return sandbox_dir


def _geodesic_steps_deg(poses: np.ndarray) -> np.ndarray:
    steps = []
    for i in range(len(poses) - 1):
        rel = poses[i, :3, :3].T @ poses[i + 1, :3, :3]
        cos_theta = np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0)
        steps.append(float(np.rad2deg(np.arccos(cos_theta))))
    return np.asarray(steps, dtype=np.float64)


def _eulers_deg(poses: np.ndarray) -> np.ndarray:
    return Rotation.from_matrix(poses[:, :3, :3]).as_euler("xyz", degrees=True)


# ---------------------------------------------------------------------------
# Part 1: CPU 单元测试（始终运行）
# ---------------------------------------------------------------------------

def test_compute_mesh_diameter_deterministic_over_10k_synthetic():
    Utils = _import_fp_utils()
    rng = np.random.default_rng(7)
    pts = rng.normal(size=(15000, 3))
    # 制造明显各向异性，使不同子采样种子产生不同近似直径
    pts[:, 0] *= 3.5

    np.random.seed(1)
    d1 = Utils.compute_mesh_diameter(model_pts=pts, n_sample=10000)
    np.random.seed(9999)
    d2 = Utils.compute_mesh_diameter(model_pts=pts, n_sample=10000)

    assert type(d1) is float
    assert type(d2) is float
    assert d1 == d2

    # 全局 np.random 状态必须完全不被消费或改写
    np.random.seed(42)
    expected_state = np.random.get_state()
    expected_rand = np.random.rand()

    np.random.seed(42)
    _ = Utils.compute_mesh_diameter(model_pts=pts, n_sample=10000)
    actual_state = np.random.get_state()
    actual_rand = np.random.rand()

    assert actual_state[0] == expected_state[0]
    assert np.array_equal(actual_state[1], expected_state[1])
    assert actual_state[2:] == expected_state[2:]
    assert actual_rand == expected_rand

    # 显式传入不同 seed 保持各自确定性，且 ConvexHull 精确算法始终返回一致精确直径
    d_seed0_a = Utils.compute_mesh_diameter(model_pts=pts, n_sample=200, seed=0)
    d_seed0_b = Utils.compute_mesh_diameter(model_pts=pts, n_sample=200, seed=0)
    d_seed1 = Utils.compute_mesh_diameter(model_pts=pts, n_sample=200, seed=1)
    assert d_seed0_a == d_seed0_b
    assert np.isfinite(d_seed1) and d_seed1 > 0.0
    assert d_seed0_a == pytest.approx(d1, rel=1e-6)


def test_compute_mesh_diameter_deterministic_ball_d435():
    mesh_path = os.path.join(ROOT, "offline", "ball_D435", "mesh", "mesh.obj")
    if not os.path.isfile(mesh_path):
        pytest.skip(f"缺少网格文件 {mesh_path}")

    Utils = _import_fp_utils()
    mesh = trimesh.load(mesh_path, force="mesh")
    assert len(mesh.vertices) > 10000

    np.random.seed(11)
    d1 = Utils.compute_mesh_diameter(model_pts=mesh.vertices, n_sample=10000)
    np.random.seed(2222)
    d2 = Utils.compute_mesh_diameter(model_pts=mesh.vertices, n_sample=10000)
    assert type(d1) is float
    assert d1 == d2


def test_compute_mesh_diameter_edge_cases_and_backward_compat():
    Utils = _import_fp_utils()

    # mesh=... 关键字调用向后兼容
    box = trimesh.creation.box(extents=[0.3, 0.4, 0.0])
    d_box = Utils.compute_mesh_diameter(mesh=box)
    assert type(d_box) is float
    assert abs(d_box - 0.5) < 1e-6

    # n_sample=None 与 n_sample >= len(pts) 返回一致精确直径且不受 seed 影响
    pts_list = [[0.0, 0.0, 0.0], [0.3, 0.4, 0.0], [0.0, 0.4, 0.0], [0.3, 0.0, 0.0]]
    d_none = Utils.compute_mesh_diameter(model_pts=pts_list, n_sample=None, seed=0)
    d_ge = Utils.compute_mesh_diameter(model_pts=pts_list, n_sample=1000, seed=99)
    assert type(d_none) is float
    assert d_none == pytest.approx(0.5)
    assert d_none == d_ge

    # 异常输入校验
    with pytest.raises(ValueError):
        Utils.compute_mesh_diameter()
    with pytest.raises(ValueError):
        Utils.compute_mesh_diameter(model_pts=np.empty((0, 3)))
    with pytest.raises(ValueError):
        Utils.compute_mesh_diameter(model_pts=pts_list, n_sample=0)
    with pytest.raises(ValueError):
        Utils.compute_mesh_diameter(model_pts=pts_list, n_sample=-5)


def test_configure_determinism_and_set_seed_isolated_subprocesses():
    # 1. 默认环境 + 两次独立子进程随机序列一致 + 不提前初始化 CUDA
    code_default = """
import os, random, sys
import numpy as np
sys.path.insert(0, "src")
from utils.pose_utils import configure_determinism

ret = configure_determinism(7)
assert ret == 7 and type(ret) is int
assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
assert os.environ["PYTHONHASHSEED"] == "7"

import torch
assert torch.backends.cudnn.deterministic is True
assert torch.backends.cudnn.benchmark is False
assert torch.are_deterministic_algorithms_enabled() is True
assert torch.is_deterministic_algorithms_warn_only_enabled() is False
assert torch.cuda.is_initialized() is False

print(f"{random.random():.17g},{np.random.rand():.17g},{torch.rand(4).tolist()}")
"""
    p1 = _run_py_subprocess(code_default, strip_env=("CUBLAS_WORKSPACE_CONFIG", "PYTHONHASHSEED"))
    p2 = _run_py_subprocess(code_default, strip_env=("CUBLAS_WORKSPACE_CONFIG", "PYTHONHASHSEED"))
    assert p1.returncode == 0, p1.stderr
    assert p2.returncode == 0, p2.stderr
    assert p1.stdout.strip().splitlines()[-1] == p2.stdout.strip().splitlines()[-1]

    # 2. setdefault 必须保留用户显式传入的环境变量，且兼容 CUDA_VISIBLE_DEVICES=""
    code_cpu_only = """
import os, sys
sys.path.insert(0, "src")
from utils.pose_utils import configure_determinism
import torch

ret = configure_determinism(0)
assert ret == 0
assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"
assert os.environ["PYTHONHASHSEED"] == "42"
assert torch.are_deterministic_algorithms_enabled() is True
x = torch.randn(8, 8) @ torch.randn(8, 8)
assert x.shape == (8, 8)
print("CPU_ONLY_OK")
"""
    p_cpu = _run_py_subprocess(
        code_cpu_only,
        env_overrides={
            "CUDA_VISIBLE_DEVICES": "",
            "CUBLAS_WORKSPACE_CONFIG": ":16:8",
            "PYTHONHASHSEED": "42",
        },
    )
    assert p_cpu.returncode == 0, p_cpu.stderr
    assert "CPU_ONLY_OK" in p_cpu.stdout

    # 3. Utils.set_seed 也必须设置 CUBLAS_WORKSPACE_CONFIG 与 use_deterministic_algorithms(True)
    code_fp_seed = """
import os, sys
sys.path.insert(0, "FoundationPose")
import torch
import Utils

Utils.set_seed(0)
assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
assert torch.backends.cudnn.deterministic is True
assert torch.backends.cudnn.benchmark is False
assert torch.are_deterministic_algorithms_enabled() is True
print("SET_SEED_OK")
"""
    p_fp = _run_py_subprocess(code_fp_seed, strip_env=("CUBLAS_WORKSPACE_CONFIG",))
    assert p_fp.returncode == 0, p_fp.stderr
    assert "SET_SEED_OK" in p_fp.stdout

    # 4. configure_fast_inference / set_seed(deterministic=False) 开启 TF32 后，
    #    configure_determinism / set_seed(deterministic=True) 必须将 TF32 复位为 False
    code_tf32_reset = """
import sys
sys.path.insert(0, "src")
sys.path.insert(0, "FoundationPose")
import torch
from utils.pose_utils import configure_determinism, configure_fast_inference
import Utils

configure_fast_inference(0)
if hasattr(torch.backends.cuda, "matmul"):
    assert torch.backends.cuda.matmul.allow_tf32 is True
if hasattr(torch.backends.cudnn, "allow_tf32"):
    assert torch.backends.cudnn.allow_tf32 is True

configure_determinism(0)
if hasattr(torch.backends.cuda, "matmul"):
    assert torch.backends.cuda.matmul.allow_tf32 is False
if hasattr(torch.backends.cudnn, "allow_tf32"):
    assert torch.backends.cudnn.allow_tf32 is False
assert torch.backends.cudnn.deterministic is True
assert torch.backends.cudnn.benchmark is False

Utils.set_seed(0, deterministic=False)
if hasattr(torch.backends.cuda, "matmul"):
    assert torch.backends.cuda.matmul.allow_tf32 is True
if hasattr(torch.backends.cudnn, "allow_tf32"):
    assert torch.backends.cudnn.allow_tf32 is True

Utils.set_seed(0, deterministic=True)
if hasattr(torch.backends.cuda, "matmul"):
    assert torch.backends.cuda.matmul.allow_tf32 is False
if hasattr(torch.backends.cudnn, "allow_tf32"):
    assert torch.backends.cudnn.allow_tf32 is False
assert torch.backends.cudnn.deterministic is True
assert torch.backends.cudnn.benchmark is False
print("TF32_RESET_OK")
"""
    p_tf32 = _run_py_subprocess(code_tf32_reset, strip_env=("CUBLAS_WORKSPACE_CONFIG",))
    assert p_tf32.returncode == 0, p_tf32.stderr
    assert "TF32_RESET_OK" in p_tf32.stdout


def test_depth2xyzmap_batch_broadcast_and_nonfinite_mask():
    import torch

    Utils = _import_fp_utils()
    H, W = 4, 5
    depths = torch.full((3, H, W), 1.5, dtype=torch.float32)
    depths[0, 0, 0] = 0.0
    depths[0, 1, 2] = float("nan")
    depths[1, 2, 3] = float("inf")
    depths[2, 3, 4] = float("-inf")
    depths[2, 0, 1] = 2.5

    K_single = torch.tensor(
        [[[500.0, 0.0, 2.0], [0.0, 400.0, 1.0], [0.0, 0.0, 1.0]]],
        dtype=torch.float32,
    )
    K_batch = K_single.expand(3, 3, 3).contiguous()

    xyz_inf = Utils.depth2xyzmap_batch(depths, K_single, zfar=np.inf)
    xyz_ref = Utils.depth2xyzmap_batch(depths, K_batch, zfar=np.inf)
    assert xyz_inf.shape == (3, H, W, 3)
    assert torch.isfinite(xyz_inf).all()
    assert torch.equal(xyz_inf, xyz_ref)
    assert torch.equal(xyz_inf[0, 0, 0], torch.zeros(3))
    assert torch.equal(xyz_inf[0, 1, 2], torch.zeros(3))
    assert torch.equal(xyz_inf[1, 2, 3], torch.zeros(3))
    assert torch.equal(xyz_inf[2, 3, 4], torch.zeros(3))
    # 有效像素 (v=2, u=4), z=1.5 -> x=(4-2)*1.5/500=0.006, y=(2-1)*1.5/400=0.00375
    assert torch.allclose(xyz_inf[0, 2, 4], torch.tensor([0.006, 0.00375, 1.5]), atol=1e-6)
    assert torch.allclose(xyz_inf[2, 0, 1, 2], torch.tensor(2.5))

    xyz_far = Utils.depth2xyzmap_batch(depths, K_single, zfar=2.0)
    assert torch.isfinite(xyz_far).all()
    assert torch.equal(xyz_far[2, 0, 1], torch.zeros(3))
    assert torch.equal(xyz_far[0, 1, 2], torch.zeros(3))


def test_refine_forward_model_cuda_graph_key_and_thread_safety():
    code = """
import sys, threading
sys.path.insert(0, "FoundationPose")
import torch
from learning.training.predict_pose_refine import PoseRefinePredictor

class _TinyModel(torch.nn.Module):
    def forward(self, A, B):
        return {"trans": (A * 2.0 + B).mean(dim=(2, 3))[:, :3], "rot": (A - B).mean(dim=(2, 3))[:, :3]}

pred = PoseRefinePredictor.__new__(PoseRefinePredictor)
pred.amp = False
pred.model = _TinyModel().eval()
pred._b1_graph_cache = {}
pred._b1_graph_lock = threading.Lock()

if not torch.cuda.is_available():
    A = torch.ones((1, 6, 8, 8))
    B = torch.full((1, 6, 8, 8), 3.0)
    out = pred._forward_model(A, B)
    assert torch.allclose(out["trans"], torch.full((1, 3), 5.0))
    print("REFINE_GRAPH_CPU_OK")
    sys.exit(0)

pred.model.cuda()
A = torch.ones((1, 6, 8, 8), device="cuda")
B = torch.full((1, 6, 8, 8), 3.0, device="cuda")

torch.backends.cuda.matmul.allow_tf32 = False
out1 = pred._forward_model(A, B)
assert torch.allclose(out1["trans"], torch.full((1, 3), 5.0, device="cuda"))
assert len(pred._b1_graph_cache) == 1

torch.backends.cuda.matmul.allow_tf32 = True
out2 = pred._forward_model(A, B)
assert torch.allclose(out2["trans"], torch.full((1, 3), 5.0, device="cuda"))
assert len(pred._b1_graph_cache) == 2

pred.model.train()
out3 = pred._forward_model(A, B)
assert torch.allclose(out3["trans"], torch.full((1, 3), 5.0, device="cuda"))
assert len(pred._b1_graph_cache) == 3

pred.model.eval()
errors = []
def _worker(tid):
    try:
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            for step in range(20):
                a_val = float(tid * 100 + step)
                b_val = float(tid + 1)
                a_t = torch.full((1, 6, 8, 8), a_val, device="cuda")
                b_t = torch.full((1, 6, 8, 8), b_val, device="cuda")
                o = pred._forward_model(a_t, b_t)
                exp = torch.full((1, 3), 2.0 * a_val + b_val, device="cuda")
                if not torch.allclose(o["trans"], exp, atol=1e-4):
                    errors.append((tid, step, o["trans"].tolist(), exp.tolist()))
        s.synchronize()
    except Exception as exc:
        errors.append(exc)

threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
for t in threads:
    t.start()
for t in threads:
    t.join()
assert not errors, f"Concurrent CUDA Graph replay errors: {errors[:3]}"
print("REFINE_GRAPH_GPU_OK")
"""
    p = _run_py_subprocess(code)
    assert p.returncode == 0, p.stderr
    assert ("REFINE_GRAPH_GPU_OK" in p.stdout) or ("REFINE_GRAPH_CPU_OK" in p.stdout)


def test_runner_entrypoints_backward_compat_and_env_setup():
    import run_offline
    import run_offline_multi
    import run_bop_multi

    sig_off = inspect.signature(run_offline.pose_track)
    off_params = list(sig_off.parameters.keys())
    expected_off = [
        "video_dir", "results_dir", "est_refine_iter",
        "track_refine_iter", "kf_measurement_noise_scale", "show_vis", "seed",
    ]
    assert off_params[:len(expected_off)] == expected_off
    for extra_name in off_params[len(expected_off):]:
        assert sig_off.parameters[extra_name].default is not inspect.Parameter.empty
    assert sig_off.parameters["show_vis"].default is True
    assert sig_off.parameters["seed"].default == 0

    sig_multi = inspect.signature(run_offline_multi.pose_track)
    multi_params = list(sig_multi.parameters.keys())
    expected_multi = [
        "testcases", "est_refine_iter", "track_refine_iter",
        "kf_scale", "show_vis", "seed",
    ]
    assert multi_params[:len(expected_multi)] == expected_multi
    for extra_name in multi_params[len(expected_multi):]:
        assert sig_multi.parameters[extra_name].default is not inspect.Parameter.empty
    assert sig_multi.parameters["show_vis"].default is True
    assert sig_multi.parameters["seed"].default == 0

    sig_bop = inspect.signature(run_bop_multi.pose_track)
    bop_params = list(sig_bop.parameters.keys())
    expected_bop = [
        "dataset_root", "scene_name", "results_dir", "obj_ids", "max_frames",
        "mask_source", "est_refine_iter", "track_refine_iter",
        "kf_scale", "show_vis", "split", "seed",
    ]
    assert bop_params[:len(expected_bop)] == expected_bop
    for extra_name in bop_params[len(expected_bop):]:
        assert sig_bop.parameters[extra_name].default is not inspect.Parameter.empty
    assert sig_bop.parameters["split"].default == "test"
    assert sig_bop.parameters["seed"].default == 0

    # clean-env 导入时应设置 CUBLAS_WORKSPACE_CONFIG，但不篡改进程全局 torch 确定性标志
    for mod in ("run_offline", "run_offline_multi", "run_bop_multi"):
        code_imp = f"""
import os, sys
sys.path.insert(0, "src")
import {mod}
import torch
assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
assert torch.are_deterministic_algorithms_enabled() is False
print("IMPORT_OK")
"""
        proc = _run_py_subprocess(code_imp, strip_env=("CUBLAS_WORKSPACE_CONFIG",))
        assert proc.returncode == 0, f"{mod}: {proc.stderr}"
        assert "IMPORT_OK" in proc.stdout

        help_proc = _run_cli_subprocess([f"src/{mod}.py", "--help"], cwd=ROOT)
        assert "--seed" in help_proc.stdout


# ---------------------------------------------------------------------------
# Part 2: GPU 确定性端到端测试（仅 PP_GPU_TESTS=1 运行）
# ---------------------------------------------------------------------------

@gpu_only
def test_ball_d435_first_frame_and_rotation_stats_deterministic_gpu(tmp_path):
    num_frames = 10
    sandbox_a = _make_offline_sandbox(tmp_path / "run_a", ["ball_D435"], num_frames)
    sandbox_b = _make_offline_sandbox(tmp_path / "run_b", ["ball_D435"], num_frames)

    # 子进程 A: CLI 调用
    _run_cli_subprocess(
        [
            "src/run_offline.py", "--testcase", "ball_D435",
            "--no_vis", "--est_refine_iter", "3", "--track_refine_iter", "2", "--seed", "0",
        ],
        cwd=str(sandbox_a),
    )

    # 子进程 B: 在调用前故意污染所有 RNG 后再编程式调用 pose_track()
    prog_code = f"""
import os, random, sys
import numpy as np
import torch

sys.path.insert(0, {str(sandbox_b / 'src')!r})
import run_offline

random.seed(9999)
np.random.seed(9999)
torch.manual_seed(9999)
_ = [random.random(), np.random.rand(), torch.rand(8)]

run_offline.pose_track(
    video_dir={str(sandbox_b / 'offline' / 'ball_D435')!r},
    results_dir={str(sandbox_b / 'results' / 'ball_D435')!r},
    est_refine_iter=3,
    track_refine_iter=2,
    kf_measurement_noise_scale=0.05,
    show_vis=False,
)
"""
    _run_cli_subprocess(["-c", prog_code], cwd=str(sandbox_b))

    poses_a = np.load(sandbox_a / "results" / "ball_D435" / "pose.npy")
    poses_b = np.load(sandbox_b / "results" / "ball_D435" / "pose.npy")

    assert poses_a.shape == (num_frames, 4, 4)
    assert poses_b.shape == (num_frames, 4, 4)
    assert np.isfinite(poses_a).all()
    assert np.isfinite(poses_b).all()
    assert np.array_equal(poses_a[0], poses_b[0])
    assert np.array_equal(poses_a, poses_b)

    steps_a = _geodesic_steps_deg(poses_a)
    steps_b = _geodesic_steps_deg(poses_b)
    eulers_a = _eulers_deg(poses_a)
    eulers_b = _eulers_deg(poses_b)
    assert np.array_equal(steps_a, steps_b)
    assert np.array_equal(eulers_a, eulers_b)


@gpu_only
def test_offline_multi_deterministic_gpu(tmp_path):
    num_frames = 4
    tcs = ["teabox_D435", "medbox_D435"]
    sandbox_a = _make_offline_sandbox(tmp_path / "run_a", tcs, num_frames)
    sandbox_b = _make_offline_sandbox(tmp_path / "run_b", tcs, num_frames)

    cmd = [
        "src/run_offline_multi.py", "--testcases", "teabox_D435,medbox_D435",
        "--no_vis", "--est_refine_iter", "3", "--track_refine_iter", "2", "--seed", "0",
    ]
    _run_cli_subprocess(cmd, cwd=str(sandbox_a))
    _run_cli_subprocess(cmd, cwd=str(sandbox_b))

    for tc in tcs:
        poses_a = np.load(sandbox_a / "results" / tc / "pose.npy")
        poses_b = np.load(sandbox_b / "results" / tc / "pose.npy")
        assert poses_a.shape == (num_frames, 4, 4)
        assert np.isfinite(poses_a).all()
        assert np.isfinite(poses_b).all()
        assert np.array_equal(poses_a[0], poses_b[0])
        assert np.array_equal(poses_a, poses_b)


@gpu_only
def test_bop_multi_000048_deterministic_gpu(tmp_path):
    scene_dir = os.path.join(BOP_ROOT, "test", "000048")
    if not os.path.isdir(scene_dir):
        pytest.skip(f"缺少数据集 {scene_dir}")

    res_a = tmp_path / "res_a"
    res_b = tmp_path / "res_b"
    for res_dir in (res_a, res_b):
        _run_cli_subprocess(
            [
                "src/run_bop_multi.py", "--dataset_root", BOP_ROOT, "--scene", "000048",
                "--results_dir", str(res_dir), "--obj_ids", "1,20", "--max_frames", "4",
                "--mask_source", "cutie", "--no_vis",
                "--est_refine_iter", "3", "--track_refine_iter", "2", "--seed", "0",
            ],
            cwd=ROOT,
        )

    for obj_name in ("obj_000001", "obj_000020"):
        poses_a = np.load(res_a / obj_name / "pose.npy")
        poses_b = np.load(res_b / obj_name / "pose.npy")
        assert poses_a.shape == (4, 4, 4)
        assert np.isfinite(poses_a).all()
        assert np.isfinite(poses_b).all()
        assert np.array_equal(poses_a[0], poses_b[0])
        assert np.array_equal(poses_a, poses_b)

    eval_a = json.loads((res_a / "eval.json").read_text())
    eval_b = json.loads((res_b / "eval.json").read_text())
    assert eval_a["objects"] == eval_b["objects"]


@gpu_only
def test_bop_symmetric_continuous_000049_deterministic_gpu(tmp_path):
    scene_dir = os.path.join(BOP_ROOT, "test", "000049")
    if not os.path.isdir(scene_dir):
        pytest.skip(f"缺少数据集 {scene_dir}")

    res_a = tmp_path / "res_a"
    res_b = tmp_path / "res_b"
    for res_dir in (res_a, res_b):
        _run_cli_subprocess(
            [
                "src/run_bop_multi.py", "--dataset_root", BOP_ROOT, "--scene", "000049",
                "--results_dir", str(res_dir), "--obj_ids", "13", "--max_frames", "4",
                "--mask_source", "cutie", "--no_vis",
                "--est_refine_iter", "3", "--track_refine_iter", "2", "--seed", "0",
            ],
            cwd=ROOT,
        )

    poses_a = np.load(res_a / "obj_000013" / "pose.npy")
    poses_b = np.load(res_b / "obj_000013" / "pose.npy")
    assert poses_a.shape == (4, 4, 4)
    assert np.isfinite(poses_a).all()
    assert np.isfinite(poses_b).all()
    assert np.array_equal(poses_a[0], poses_b[0])
    assert np.array_equal(poses_a, poses_b)

    assert np.array_equal(_geodesic_steps_deg(poses_a), _geodesic_steps_deg(poses_b))
    eval_a = json.loads((res_a / "eval.json").read_text())
    eval_b = json.loads((res_b / "eval.json").read_text())
    assert eval_a["objects"]["obj_000013"]["rot_err_deg"] == eval_b["objects"]["obj_000013"]["rot_err_deg"]
