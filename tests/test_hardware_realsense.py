"""Intel RealSense D435F 硬件回归测试：未连接 RealSense 时自动跳过，连接时实测无头采集与下游读取。"""
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _has_realsense():
    try:
        import pyrealsense2 as rs
        return len(rs.context().query_devices()) > 0
    except Exception:
        return False


def test_capture_realsense_param_guards(tmp_path):
    pytest.importorskip("pyrealsense2")
    from run_realsense import capture_realsense

    out_dir = tmp_path / "bad_params"
    with pytest.raises(ValueError):
        capture_realsense(str(out_dir), width=0, height=480, fps=30, show_vis=False, max_frames=1)
    with pytest.raises(ValueError):
        capture_realsense(str(out_dir), width=640, height=480, fps=0, show_vis=False, max_frames=1)
    with pytest.raises(ValueError):
        capture_realsense(str(out_dir), width=640, height=480, fps=30, show_vis=False, max_frames=-1)
    # 校验失败不应提前建出空目录
    assert not out_dir.exists()


@pytest.mark.realsense
@pytest.mark.skipif(not _has_realsense(), reason="未检测到已连接的 Intel RealSense 设备")
def test_realsense_d435f_headless_capture_and_reader_roundtrip(tmp_path):
    """在真实连接的 D435F 上无头采集 5 帧，校验 RGB/Depth/cam_K/depth_scale 及下游读取兼容性。"""
    cap_dir = tmp_path / "d435f_capture"
    proc = subprocess.run(
        [
            sys.executable,
            os.path.join(ROOT, "src", "run_realsense.py"),
            "--output_dir", str(cap_dir),
            "--no_vis",
            "--max_frames", "5",
            "--warmup_frames", "10",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    # 1. 校验产物目录与文件数量
    assert (cap_dir / "masks").is_dir()
    rgb_files = sorted((cap_dir / "rgb").glob("*.png"))
    depth_files = sorted((cap_dir / "depth").glob("*.png"))
    assert len(rgb_files) == 5 and len(depth_files) == 5

    # 2. 校验内参矩阵与 depth_scale
    K = np.loadtxt(str(cap_dir / "cam_K.txt")).reshape(3, 3)
    assert np.all(np.isfinite(K)) and K[0, 0] > 100.0 and K[1, 1] > 100.0
    assert abs(K[2, 2] - 1.0) < 1e-6
    depth_scale = float(np.loadtxt(str(cap_dir / "depth_scale.txt")))
    assert np.isfinite(depth_scale) and 0.0 < depth_scale < 0.1

    # 3. 校验真实 RGB/Depth 图像属性与 read_depth_m 读取
    from utils.pose_utils import read_depth_m
    rgb0 = cv2.imread(str(rgb_files[0]))
    assert rgb0 is not None and rgb0.shape == (480, 640, 3) and rgb0.dtype == np.uint8
    depth_m = read_depth_m(str(depth_files[0]), depth_scale)
    assert depth_m.shape == (480, 640) and depth_m.dtype == np.float32
    assert np.all(np.isfinite(depth_m)) and (depth_m >= 0.0).all()

    # 4. 重复写入非空目录应安全拒绝（防覆盖旧帧）
    proc_dup = subprocess.run(
        [
            sys.executable,
            os.path.join(ROOT, "src", "run_realsense.py"),
            "--output_dir", str(cap_dir),
            "--no_vis",
            "--max_frames", "1",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_dup.returncode != 0

    # 5. 验证与 FoundationPose YcbineoatReader 端到端兼容（使用刚采到的真实深度比例）
    probe = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, numpy as np; sys.path.insert(0, 'FoundationPose'); "
                "from datareader import YcbineoatReader; "
                f"r = YcbineoatReader({str(cap_dir)!r}); "
                "assert len(r) == 5; "
                "c = r.get_color(0); d = r.get_depth(0); occ = r.get_occ_mask(0); "
                "assert c.shape == (480, 640, 3) and d.shape == (480, 640) and occ.shape == (480, 640); "
                "print('RS_READER_OK')"
            ),
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert probe.returncode == 0 and "RS_READER_OK" in probe.stdout, probe.stderr
