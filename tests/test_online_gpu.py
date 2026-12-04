"""在线模块 GPU 端到端回归测试 + RealSense 实时取流校验。

默认跳过；设置 PP_GPU_TESTS=1 才运行：
  PP_GPU_TESTS=1 python -m pytest -q -p no:cacheprovider tests/test_online_gpu.py
"""
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
pytestmark = pytest.mark.skipif(
    os.environ.get("PP_GPU_TESTS") != "1",
    reason="设置 PP_GPU_TESTS=1 才运行在线模块 GPU 端到端测试",
)


def _has_realsense() -> bool:
    try:
        import pyrealsense2 as rs
        return len(rs.context().query_devices()) > 0
    except Exception:
        return False


def _run_py(code: str, timeout: int = 300):
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    assert proc.returncode == 0, (
        f"returncode={proc.returncode}\n--- stdout (tail) ---\n{proc.stdout[-3000:]}"
        f"\n--- stderr (tail) ---\n{proc.stderr[-4000:]}"
    )
    for line in proc.stdout.splitlines():
        if any(k in line for k in ("CNOS_ONLINE_OK", "ONLINE_GPU_E2E_OK", "REALSENSE_ONLINE_OK")):
            print(line, flush=True)
    return proc.stdout


def test_cnos_online_render_cache_and_segment_gpu(tmp_path):
    """验证 CNOSService 真实 42 视角渲染、指纹缓存复用及纯内存 SAM2.1+DINOv3 分割精度。"""
    mesh_path = os.path.join(ROOT, "assets", "objects", "medbox", "mesh", "mesh.obj")
    rgb_path = os.path.join(ROOT, "offline", "medbox_D435", "rgb", "000000.png")
    gt_mask_path = os.path.join(ROOT, "offline", "medbox_D435", "masks", "000000.png")
    cam_k_path = os.path.join(ROOT, "offline", "medbox_D435", "cam_K.txt")
    for p in (mesh_path, rgb_path, gt_mask_path, cam_k_path):
        if not os.path.isfile(p):
            pytest.skip(f"缺少测试资产：{p}")

    cache_dir = str(tmp_path / "tpl_cache")
    code = f"""
import os, sys, glob
import cv2, numpy as np
from PIL import Image
sys.path.insert(0, "src")

from online.cnos_service import CNOSService, TemplateRenderConfig
from utils.pose_utils import read_mask

K = np.loadtxt({cam_k_path!r}, dtype=np.float64).reshape(3, 3)
rgb = cv2.cvtColor(cv2.imread({rgb_path!r}), cv2.COLOR_BGR2RGB)
gt_mask = read_mask({gt_mask_path!r}) > 0

svc = CNOSService(cache_dir={cache_dir!r})
cfg = TemplateRenderConfig(radius=0.4, light_intensity=1.0, img_size=(rgb.shape[0], rgb.shape[1]))

# 1. 首次渲染并提取特征（默认 level1 = 162 视角）
feats1 = svc.prepare_object("medbox", {mesh_path!r}, K=K, render_cfg=cfg)
tpl_dir = os.path.join({cache_dir!r}, "medbox")
pngs = sorted(glob.glob(os.path.join(tpl_dir, "*.png")))
assert len(pngs) == 162, f"expected 162 templates, got {{len(pngs)}}"
non_empty = sum(1 for p in pngs if Image.open(p).getbbox() is not None)
assert non_empty == 162, f"only {{non_empty}}/162 templates non-empty"
assert os.path.isfile(os.path.join(tpl_dir, "ref_feats.pt"))

# 2. 第二次 prepare_object 应直接命中内存缓存
msgs = []
feats2 = svc.prepare_object("medbox", {mesh_path!r}, K=K, render_cfg=cfg, status_cb=msgs.append)
assert feats1.shape == feats2.shape
assert any("复用" in m for m in msgs), f"cache miss: {{msgs}}"

# 3. 纯内存实时分割，检查得分与参考 mask 的 IoU
res = svc.segment(rgb, "medbox", conf_threshold=0.5, stability_score_thresh=0.8)
assert res.best_score > 0.70, f"unexpectedly low score: {{res.best_score}}"
pred_mask = res.mask > 0
inter = int(np.logical_and(pred_mask, gt_mask).sum())
union = int(np.logical_or(pred_mask, gt_mask).sum())
iou = inter / max(union, 1)
print(f"CNOS_ONLINE_OK score={{res.best_score:.3f}} iou={{iou:.3f}} ms={{res.elapsed_ms:.1f}}")
assert iou > 0.75, f"low mask IoU vs offline reference: {{iou:.3f}}"
"""
    out = _run_py(code)
    assert "CNOS_ONLINE_OK" in out


def test_online_backend_full_gpu_pipeline_and_object_switch(tmp_path):
    """同进程全栈端到端：CNOS + FoundationPose + Cutie + KF + 离线回放 + 热切物体单例复用。"""
    medbox_seq = os.path.join(ROOT, "offline", "medbox_D435")
    objects_dir = os.path.join(ROOT, "assets", "objects")
    if not (
        os.path.isdir(medbox_seq)
        and os.path.isfile(os.path.join(objects_dir, "medbox", "mesh", "mesh.obj"))
        and os.path.isfile(os.path.join(objects_dir, "teabox", "mesh", "mesh.obj"))
    ):
        pytest.skip("缺少 medbox/teabox 资产或 offline/medbox_D435 回放数据")

    cache_dir = str(tmp_path / "cache")
    code = f"""
import os, sys, time
import numpy as np
sys.path.insert(0, "src")

from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
from online.camera import OfflineReplaySource
from utils.pose_utils import is_plausible_pose

def wait_until(pred, timeout=180.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if pred():
            return True
        time.sleep(0.05)
    return bool(pred())

src = OfflineReplaySource({medbox_seq!r}, fps=30.0, loop=False, realtime_pace=False, start_paused=True)
cfg = OnlineConfig(
    objects_dir={objects_dir!r},
    cache_dir={cache_dir!r},
    est_refine_iter=5,
    track_refine_iter=2,
    kf_scale=0.05,
    conf_threshold=0.5,
    stability_score_thresh=0.8,
    auto_resume_replay_on_track=False,
)

errors = []
poses_seen = []
def on_tel(tel):
    if tel.state == OnlineState.TRACKING and tel.pose is not None:
        poses_seen.append((tel.frame_index, tel.pose.copy(), tel.track_latency_ms))

backend = OnlinePoseBackend(source=src, config=cfg, on_telemetry=on_tel, on_error=errors.append)
try:
    backend.start()
    assert wait_until(lambda: backend.state == OnlineState.IDLE, timeout=10.0)

    # 1. 加载 medbox（渲染模板 + 提取特征 + 单例加载模型池）
    backend.load_object("medbox")
    assert wait_until(lambda: backend.state == OnlineState.READY or bool(errors), timeout=180.0), f"errors={{errors}}"
    assert not errors, f"load errors: {{errors}}"
    assert backend.state == OnlineState.READY

    scorer_id = id(backend._pool.scorer)
    refiner_id = id(backend._pool.refiner)
    cutie_id = id(backend._pool.tracker_2d)
    cnos_model_id = id(backend._cnos._model)

    # 2. 在线抓帧分割 + 一键注册并启动追踪
    backend.request_segment(auto_track=True)
    assert wait_until(lambda: (backend.state == OnlineState.TRACKING and len(poses_seen) >= 1) or bool(errors), timeout=120.0), f"errors={{errors}}"
    assert not errors, f"segment/register errors: {{errors}}"
    assert backend.state == OnlineState.TRACKING
    assert len(poses_seen) >= 1
    assert is_plausible_pose(poses_seen[0][1])

    # 3. 单步前进并追踪连续 5 帧
    for step_idx in range(1, 6):
        prev_cnt = len(poses_seen)
        backend.step_replay()
        assert wait_until(lambda: len(poses_seen) > prev_cnt or bool(errors), timeout=30.0), f"step {{step_idx}} stalled; errors={{errors}}"
        assert not errors, f"track step {{step_idx}} errors: {{errors}}"
        _, p, lat = poses_seen[-1]
        assert is_plausible_pose(p), f"implausible pose at step {{step_idx}}: tz={{p[2,3]}}"

    # 4. 停止追踪并切换到 teabox，验证全局单例池未被重新加载
    backend.stop_pose()
    assert wait_until(lambda: backend.state == OnlineState.SEGMENTED, timeout=10.0)
    backend.load_object("teabox")
    assert wait_until(
        lambda: (backend.state == OnlineState.READY and backend.get_telemetry().object_name == "teabox") or bool(errors),
        timeout=120.0,
    ), f"errors={{errors}}"
    assert not errors, f"switch object errors: {{errors}}"

    assert id(backend._pool.scorer) == scorer_id
    assert id(backend._pool.refiner) == refiner_id
    assert id(backend._pool.tracker_2d) == cutie_id
    assert id(backend._cnos._model) == cnos_model_id

    # 5. 验证在 FoundationPose.register() 启用确定性模式后，再次调用 CNOS 分割新物体（teabox）依然正常
    teabox_rgb_path = os.path.join({ROOT!r}, "offline", "teabox_D435", "rgb", "000000.png")
    if os.path.isfile(teabox_rgb_path):
        import cv2
        tea_rgb = cv2.cvtColor(cv2.imread(teabox_rgb_path), cv2.COLOR_BGR2RGB)
        tea_res = backend._cnos.segment(tea_rgb, "teabox", conf_threshold=0.5, stability_score_thresh=0.8)
        assert tea_res.best_score > 0.65, f"low teabox score after register: {{tea_res.best_score}}"

    assert not errors, f"unexpected errors: {{errors}}"

    avg_ms = float(np.mean([x[2] for x in poses_seen[1:]]))
    tzs = [round(float(x[1][2, 3]), 3) for x in poses_seen]
    print(f"ONLINE_GPU_E2E_OK frames={{len(poses_seen)}} avg_track_ms={{avg_ms:.1f}} tzs={{tzs}}")
finally:
    backend.stop(wait=True)
"""
    out = _run_py(code, timeout=360)
    assert "ONLINE_GPU_E2E_OK" in out


@pytest.mark.realsense
@pytest.mark.skipif(not _has_realsense(), reason="未检测到已连接的 Intel RealSense 设备")
def test_realsense_source_live_metric_depth():
    """在真实连接的 RealSense 上实测 RealSenseSource 取流，校验米制深度量纲正确（彻底杜绝毫米误用）。"""
    code = """
import sys, numpy as np
sys.path.insert(0, "src")
from online.camera import RealSenseSource

src = RealSenseSource(width=640, height=480, fps=30, hardware_reset=False, warmup_frames=8)
src.start()
try:
    assert src.is_open
    assert src.image_size == (480, 640)
    K = src.intrinsics
    assert K is not None and K.shape == (3, 3) and K[0, 0] > 100.0 and K[1, 1] > 100.0

    got = 0
    for _ in range(15):
        f = src.read(timeout_s=1.0)
        if f is None:
            continue
        assert f.color_rgb.shape == (480, 640, 3) and f.color_rgb.dtype == np.uint8
        assert f.depth_m.shape == (480, 640) and f.depth_m.dtype == np.float32
        assert np.all(np.isfinite(f.depth_m)) and (f.depth_m >= 0.0).all()
        valid = f.depth_m[f.depth_m > 0.0]
        if valid.size > 0:
            # 真实室内场景米制深度中位数应远小于 20m（若误用毫米会高达 500~5000）
            med = float(np.median(valid))
            assert 0.05 < med < 20.0, f"深度疑似非米制单位：median={med}"
        got += 1
        if got >= 5:
            break
    assert got == 5, f"expected 5 frames, got {got}"
    print(f"REALSENSE_ONLINE_OK source={src.source_info} depth_scale={f.depth_scale}")
finally:
    src.close()
    src.close()
    assert not src.is_open
"""
    out = _run_py(code, timeout=60)
    assert "REALSENSE_ONLINE_OK" in out


def test_pyside6_gui_with_real_gpu_models_offscreen(tmp_path):
    """验证 PySide6 GUI + pyrender(EGL) + nvdiffrast + SAM2/DINOv3/Cutie/FoundationPose 同进程共存无冲突。"""
    pytest.importorskip("PySide6")
    medbox_seq = os.path.join(ROOT, "offline", "medbox_D435")
    objects_dir = os.path.join(ROOT, "assets", "objects")
    if not (
        os.path.isdir(medbox_seq)
        and os.path.isfile(os.path.join(objects_dir, "medbox", "mesh", "mesh.obj"))
    ):
        pytest.skip("缺少 medbox 资产或 offline/medbox_D435 数据")

    cache_dir = str(tmp_path / "gui_gpu_cache")
    code = f"""
import os, sys, time
os.environ["QT_QPA_PLATFORM"] = "offscreen"
sys.path.insert(0, "src")

from PySide6.QtWidgets import QApplication
from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
from online.camera import OfflineReplaySource
from online.gui import OnlineMainWindow

app = QApplication([])
src = OfflineReplaySource({medbox_seq!r}, fps=30.0, loop=False, realtime_pace=False, start_paused=True)
cfg = OnlineConfig(
    objects_dir={objects_dir!r},
    cache_dir={cache_dir!r},
    est_refine_iter=3,
    track_refine_iter=2,
    auto_resume_replay_on_track=False,
)
errors = []
backend = OnlinePoseBackend(source=src, config=cfg)
win = OnlineMainWindow(backend=backend, initial_object="medbox", auto_init=False)
orig_err = win._append_error
def capture_err(msg):
    errors.append(msg)
    orig_err(msg)
win._signals.error.disconnect()
win._signals.error.connect(capture_err)
win.show()

def pump(pred, timeout=180.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if pred() or errors:
            return bool(pred())
        time.sleep(0.03)
    return bool(pred())

assert pump(lambda: backend.state == OnlineState.IDLE, timeout=10.0)
win.on_initialise()
assert pump(lambda: backend.state == OnlineState.READY, timeout=180.0), f"errors={{errors}}"
assert not errors, f"init errors: {{errors}}"

win.on_segment_and_track()
assert pump(lambda: backend.state == OnlineState.TRACKING, timeout=120.0), f"errors={{errors}}"
assert not errors, f"seg/reg errors: {{errors}}"

# 单步 2 帧并确认主视图与位姿文本均已渲染
backend.step_replay()
assert pump(lambda: not win.video_label.pixmap().isNull() and "Z:" in win.lbl_trans.text() and "-" not in win.lbl_trans.text().split("Z:")[-1], timeout=30.0)
backend.step_replay()
assert pump(lambda: backend.get_telemetry().frame_index >= 2, timeout=30.0)

win.close()
app.processEvents()
assert backend.state == OnlineState.STOPPED
assert not errors, f"errors={{errors}}"
print("GUI_GPU_COEXIST_OK trans=" + win.lbl_trans.text())
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "QT_QPA_PLATFORM": "offscreen"},
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert proc.returncode == 0 and "GUI_GPU_COEXIST_OK" in proc.stdout, (
        f"rc={proc.returncode}\n--- stdout (tail) ---\n{proc.stdout[-3000:]}"
        f"\n--- stderr (tail) ---\n{proc.stderr[-4000:]}"
    )
    for line in proc.stdout.splitlines():
        if "GUI_GPU_COEXIST_OK" in line:
            print(line, flush=True)

