"""M4 在线 / 实时管线 Model-Free 模式单元测试、离屏 Qt GUI 测试与 GPU / RealSense 集成测试。"""
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from model_free import reconstructor as mf_rec
from model_free import segmentor as mf_seg
from model_free.types import PromptSpec, ReconstructionResult
from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
from online.camera import OfflineReplaySource
from online.cnos_service import CNOSService, TemplateRenderConfig
from run_online import build_arg_parser, parse_prompt_args
from test_online_cpu import (
    _FakeCNOSService,
    _FakeModelPool,
    _FakeObjectTrack,
    _make_box_obj,
    _make_synthetic_replay,
    _wait_until,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _has_realsense() -> bool:
    try:
        import pyrealsense2 as rs

        return len(rs.context().query_devices()) > 0
    except Exception:
        return False


# =============================================================================
# 1. CLI & Config 校验测试 (CPU)
# =============================================================================


def test_run_online_cli_model_free_flags_and_prompt_parsing():
    parser = build_arg_parser()
    args_default = parser.parse_args([])
    assert args_default.mode == "model-based"
    assert args_default.no_gui is False
    assert args_default.onboarding_frames == 60
    assert args_default.onboarding_keyframes == 36
    assert args_default.nom_steps == 800
    assert abs(args_default.mesh_resolution - 0.003) < 1e-9
    assert args_default.recon_method == "auto"
    assert args_default.pose_method == "auto"
    assert args_default.allow_single_view is False
    assert args_default.save_onboarding_data is True

    args_bbox = parser.parse_args([
        "--mode", "model-free",
        "--prompt-bbox", "10,20,110,120",
        "--onboarding-frames", "12",
        "--onboarding-keyframes", "24",
        "--nom-steps", "80",
        "--mesh-resolution", "0.008",
        "--recon-method", "tsdf_nvdiffrast",
        "--pose-method", "loftr_icp",
        "--allow-single-view",
        "--no-save-onboarding-data",
        "--no-gui",
    ])
    assert args_bbox.mode == "model-free"
    assert args_bbox.onboarding_frames == 12
    assert args_bbox.onboarding_keyframes == 24
    assert args_bbox.nom_steps == 80
    assert abs(args_bbox.mesh_resolution - 0.008) < 1e-9
    assert args_bbox.recon_method == "tsdf_nvdiffrast"
    assert args_bbox.pose_method == "loftr_icp"
    assert args_bbox.allow_single_view is True
    assert args_bbox.save_onboarding_data is False
    assert args_bbox.no_gui is True

    spec_bbox = parse_prompt_args(args_bbox.prompt_bbox, args_bbox.prompt_points)
    assert spec_bbox is not None and spec_bbox.mode == "bbox"
    assert spec_bbox.bbox_xyxy == (10.0, 20.0, 110.0, 120.0)

    args_pts = parser.parse_args(["--mode", "model-free", "--prompt_points", "50,60,1;10,15,0"])
    spec_pts = parse_prompt_args(args_pts.prompt_bbox, args_pts.prompt_points)
    assert spec_pts is not None and spec_pts.mode == "points"
    assert spec_pts.points_xy.shape == (2, 2)
    assert spec_pts.point_labels.tolist() == [1, 0]

    with pytest.raises(ValueError):
        parse_prompt_args("10,20,100,100", "10,10,1")
    with pytest.raises(ValueError):
        parse_prompt_args("100,20,10,100", None)
    with pytest.raises(ValueError):
        parse_prompt_args(None, "10,20,2")


def test_online_config_model_free_validation():
    cfg = OnlineConfig(
        mode="model-free",
        onboarding_max_frames=16,
        nom_steps=100,
        mesh_resolution=0.006,
        recon_method="tsdf_nvdiffrast",
        pose_method="loftr_icp",
        save_onboarding_data=True,
        allow_single_view=False,
    )
    cfg.validate()

    for rm in ("auto", "2dgs", "tsdf_nvdiffrast", "sam3d", "bundlesdf"):
        OnlineConfig(recon_method=rm).validate()
    for pm in ("auto", "vggt", "loftr_icp", "icp_sift"):
        OnlineConfig(pose_method=pm).validate()
    OnlineConfig(save_onboarding_data=np.bool_(False), allow_single_view=np.bool_(True)).validate()

    for bad_kw in (
        {"mode": "invalid"},
        {"onboarding_max_frames": 1},
        {"onboarding_sample_stride": 0},
        {"onboarding_num_keyframes": 1},
        {"nom_steps": -1},
        {"mesh_resolution": 0.0},
        {"recon_method": "bad_method"},
        {"recon_method": 123},
        {"pose_method": "bad_pose"},
        {"pose_method": None},
        {"save_onboarding_data": 1},
        {"save_onboarding_data": "true"},
        {"allow_single_view": 0},
        {"allow_single_view": "false"},
    ):
        with pytest.raises(ValueError):
            OnlineConfig(**bad_kw).validate()


# =============================================================================
# 2. Backend 状态机、obj_mask 签名守卫与资源清理 (CPU)
# =============================================================================


def test_backend_set_mode_guards_and_obj_mask_forwarding(tmp_path, monkeypatch):
    seq_dir = tmp_path / "replay"
    _make_synthetic_replay(seq_dir, num_frames=8, with_mask=False)
    src = OfflineReplaySource(str(seq_dir), fps=60.0, loop=True, realtime_pace=False, start_paused=True)

    cleanup_calls = []

    class _FakeSeg:
        def __init__(self, *a, **kw):
            pass

        def segment(self, rgb, prompt):
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[40:80, 30:70] = 255
            return m

        def cleanup(self):
            cleanup_calls.append(1)

    class _ObjMaskAwareTrack(_FakeObjectTrack):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.seen_obj_masks = []
            self.seen_est_iters = []

        def track(self, color, depth, K, bbox_2d, iteration, frame_id, obj_mask=None, est_refine_iter=None):
            self.seen_obj_masks.append(obj_mask)
            self.seen_est_iters.append(est_refine_iter)
            return super().track(color, depth, K, bbox_2d, iteration, frame_id)

    class _AwarePool(_FakeModelPool):
        def create_track(self, name, mesh, kf_scale, debug_dir):
            self.ensure_loaded()
            tr = _ObjMaskAwareTrack(name, mesh, kf_scale)
            self.created_tracks.append(tr)
            return tr

    def _fake_prop(rgbs, init_mask, tracker=None, empty_cuda_cache=True, **kw):
        assert tracker is not None
        return [((np.asarray(init_mask) > 0).astype(np.uint8) * 255) for _ in rgbs]

    def _fake_recon(rgbs, depths, masks, K, cfg=None):
        mesh = trimesh.creation.box(extents=[0.1, 0.08, 0.06])
        return ReconstructionResult(
            mesh=mesh,
            mesh_path=None,
            cam_in_obs=np.tile(np.eye(4), (len(rgbs), 1, 1)),
            keyframe_indices=list(range(len(rgbs))),
            metrics={"n_verts": len(mesh.vertices)},
        )

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _FakeSeg)
    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", _fake_prop)
    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _fake_recon)

    pool = _AwarePool()
    cfg = OnlineConfig(
        objects_dir=str(tmp_path / "missing_objs"),
        cache_dir=str(tmp_path / "cache"),
        auto_resume_replay_on_track=False,
        est_refine_iter=4,
    )
    backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=pool)

    # STOP 前切换合法模式正常，非法模式抛 ValueError
    backend.set_mode("model-free")
    assert backend.mode == "model-free"
    with pytest.raises(ValueError):
        backend.set_mode("bad-mode")

    backend.start()
    try:
        assert _wait_until(lambda: backend.state == OnlineState.IDLE)
        backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(30.0, 40.0, 70.0, 80.0)))
        assert _wait_until(lambda: backend.state == OnlineState.SEGMENTED)

        backend.start_onboarding()
        assert backend.state == OnlineState.ONBOARDING
        # 采集 3 帧（含第 0 帧共 4 帧）
        for _ in range(3):
            backend.step_replay()
            time.sleep(0.03)
            cnt = backend.collect_onboarding_frame()
        assert cnt == 4
        # 暂停状态下再次 collect_onboarding_frame 不应重复入队同一帧
        assert backend.collect_onboarding_frame(wait_new=False) == 4

        backend.finish_onboarding_and_reconstruct()
        assert _wait_until(lambda: backend.state == OnlineState.RECONSTRUCTED, timeout_s=10.0)
        backend.start_tracking_reconstructed()
        assert _wait_until(lambda: backend.state == OnlineState.TRACKING, timeout_s=10.0)

        # TRACKING 中禁止直接切模式
        with pytest.raises(RuntimeError):
            backend.set_mode("model-based")

        # 步进一帧，确认 obj_mask 与 est_refine_iter 均被透传给真实签名兼容的 track.track
        backend.step_replay()
        assert _wait_until(lambda: len(pool.created_tracks[0].seen_obj_masks) == 1)
        passed_mask = pool.created_tracks[0].seen_obj_masks[0]
        assert passed_mask is not None and passed_mask.dtype == np.uint8 and np.any(passed_mask > 0)
        assert pool.created_tracks[0].seen_est_iters[0] == 4

        backend.stop_pose()
        assert _wait_until(lambda: backend.state == OnlineState.RECONSTRUCTED)
        backend.set_mode("model-based")
        assert backend.mode == "model-based"
        assert backend.get_telemetry().has_reconstructed_mesh is False
    finally:
        backend.stop(wait=True)

    assert len(cleanup_calls) >= 1
    assert backend.state == OnlineState.STOPPED


# =============================================================================
# 3. PySide6 离屏 GUI：无 CAD 资产启动、模式切换与交互画框坐标反映射 (CPU)
# =============================================================================


def test_gui_offscreen_model_free_interactive_prompt_and_onboarding(tmp_path):
    pytest.importorskip("PySide6")
    seq_dir = tmp_path / "replay"
    _make_synthetic_replay(seq_dir, num_frames=8, with_mask=False)
    obj_dir = tmp_path / "empty_objects"  # 故意不创建 CAD 资产目录

    script = f"""
import os, sys, time
import numpy as np
import trimesh
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["PYOPENGL_PLATFORM"] = "egl"
sys.path.insert(0, {os.path.join(ROOT, "src")!r})
sys.path.insert(0, {os.path.join(ROOT, "tests")!r})

from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication
from model_free import reconstructor as mf_rec
from model_free import segmentor as mf_seg
from model_free.types import ReconstructionResult
from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
from online.camera import OfflineReplaySource
from online.gui import OnlineMainWindow
from test_online_cpu import _FakeCNOSService, _FakeModelPool

seen_prompts = []
class _FakeSeg:
    def __init__(self, *a, **kw): pass
    def segment(self, rgb, prompt):
        seen_prompts.append(prompt)
        m = np.zeros(rgb.shape[:2], dtype=np.uint8)
        m[30:90, 40:120] = 255
        return m
    def cleanup(self): pass

def _fake_prop(rgbs, init_mask, *a, **kw):
    return [np.asarray(init_mask).copy() for _ in rgbs]

def _fake_recon(rgbs, depths, masks, K, cam_in_obs=None, cfg=None):
    mesh = trimesh.creation.box(extents=[0.1, 0.08, 0.06])
    return ReconstructionResult(
        mesh=mesh, mesh_path=None,
        cam_in_obs=np.tile(np.eye(4), (len(rgbs), 1, 1)),
        keyframe_indices=list(range(len(rgbs))), metrics={{"n_verts": len(mesh.vertices)}},
    )

mf_seg.Sam2PromptSegmentor = _FakeSeg
mf_seg.propagate_masks_cutie = _fake_prop
mf_rec.reconstruct_object_mesh = _fake_recon

app = QApplication([])
src = OfflineReplaySource({str(seq_dir)!r}, fps=60.0, loop=True, realtime_pace=False, start_paused=True)
cfg = OnlineConfig(objects_dir={str(obj_dir)!r}, cache_dir={str(tmp_path / "cache")!r}, auto_resume_replay_on_track=False)
backend = OnlinePoseBackend(source=src, config=cfg, cnos_service=_FakeCNOSService(), model_pool=_FakeModelPool())
win = OnlineMainWindow(backend=backend, initial_mode="model-free")
win.show()

def pump(cond, timeout=6.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return bool(cond())

# 无 assets/objects 时不崩溃且模式选择器正确同步；Model-Free 默认 Prompt 为 FG/BG Points
assert win.obj_combo.count() == 1 and win.obj_combo.currentText() == ""
assert win.aux_mode_combo.itemText(2) == "Depth Colormap (m)"
assert win.mode_combo.currentData() == "model-free"
assert win.prompt_mode_combo.currentData() == "points"
assert win.video_label._prompt_mode == "points"
assert pump(lambda: backend.state == OnlineState.IDLE and not win.video_label.pixmap().isNull())

# 显式切换至 2D BBox 模式，验证 KeepAspectRatio 坐标反映射与拖拽画框触发 segment_prompt
win.prompt_mode_combo.setCurrentIndex(win.prompt_mode_combo.findData("bbox"))
app.processEvents()
lbl = win.video_label
assert lbl._prompt_mode == "bbox"
lbl.resize(800, 400)
app.processEvents()
pix = lbl.pixmap()
assert pix is not None and not pix.isNull()
off_x = (lbl.width() - pix.width()) * 0.5
off_y = (lbl.height() - pix.height()) * 0.5
p1 = QPointF(off_x + pix.width() * 0.25, off_y + pix.height() * 0.25)
p2 = QPointF(off_x + pix.width() * 0.75, off_y + pix.height() * 0.75)

img_p1 = lbl.widget_to_image_xy(p1.x(), p1.y())
img_p2 = lbl.widget_to_image_xy(p2.x(), p2.y())
assert img_p1 is not None and img_p2 is not None
assert abs(img_p1[0] - 40.0) < 2.0 and abs(img_p1[1] - 30.0) < 2.0
assert abs(img_p2[0] - 120.0) < 2.0 and abs(img_p2[1] - 90.0) < 2.0

lbl.mousePressEvent(QMouseEvent(QMouseEvent.Type.MouseButtonPress, p1, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
lbl.mouseMoveEvent(QMouseEvent(QMouseEvent.Type.MouseMove, p2, Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
lbl.mouseReleaseEvent(QMouseEvent(QMouseEvent.Type.MouseButtonRelease, p2, Qt.LeftButton, Qt.NoButton, Qt.NoModifier))

assert pump(lambda: backend.state == OnlineState.SEGMENTED and len(seen_prompts) == 1)
assert seen_prompts[0].mode == "bbox"

# Onboarding 按钮联动
win.on_mf_start_onboarding()
assert pump(lambda: backend.state == OnlineState.ONBOARDING)
for _ in range(3):
    backend.step_replay()
    time.sleep(0.03)
    win.on_mf_collect_frame()
win.on_mf_finish_reconstruct()
assert pump(lambda: backend.state == OnlineState.RECONSTRUCTED, timeout=8.0)
backend.start_tracking_reconstructed()
assert pump(lambda: backend.state == OnlineState.TRACKING, timeout=8.0)

# 点提示模式切换验证（stop_pose 后回 RECONSTRUCTED，仍可继续切点提示重新分割）
win.on_stop_pose()
assert pump(lambda: backend.state == OnlineState.RECONSTRUCTED)
backend.reset_to_segment()
assert pump(lambda: backend.state == OnlineState.IDLE)
win.prompt_mode_combo.setCurrentIndex(win.prompt_mode_combo.findData("points"))
app.processEvents()
assert lbl._prompt_mode == "points"
lbl.mousePressEvent(QMouseEvent(QMouseEvent.Type.MouseButtonPress, p1, Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
assert pump(lambda: backend.state == OnlineState.SEGMENTED and len(seen_prompts) == 2 and seen_prompts[1].mode == "points")

# 双向模式切换同步
backend.set_mode("model-based")
assert pump(lambda: win.mode_combo.currentData() == "model-based")

win.close()
app.processEvents()
assert backend.state == OnlineState.STOPPED
print("GUI_MODEL_FREE_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env={
            **os.environ,
            "PYTHONDONTWRITEBYTECODE": "1",
            "QT_QPA_PLATFORM": "offscreen",
            "PYOPENGL_PLATFORM": "egl",
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0 and "GUI_MODEL_FREE_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


# =============================================================================
# 4. GPU 集成测试：prepare_object_from_mesh & run_online --no-gui
# =============================================================================


@pytest.mark.skipif(os.environ.get("PP_GPU_TESTS") != "1", reason="需要 PP_GPU_TESTS=1")
def test_cnos_prepare_object_from_mesh_in_memory_gpu(tmp_path):
    """验证 CNOSService.prepare_object_from_mesh 无需 assets/objects/ 即可从内存 mesh 渲染并分割。"""
    mesh_path = os.path.join(ROOT, "assets", "objects", "teabox", "mesh", "mesh.obj")
    rgb_path = os.path.join(ROOT, "offline", "teabox_D435", "rgb", "000000.png")
    cam_k_path = os.path.join(ROOT, "offline", "teabox_D435", "cam_K.txt")
    if not all(os.path.isfile(p) for p in (mesh_path, rgb_path, cam_k_path)):
        pytest.skip("缺少 teabox 资产或 offline/teabox_D435")

    cache_dir = str(tmp_path / "mem_cnos_cache")
    code = f"""
import os, sys
import cv2, numpy as np, trimesh
sys.path.insert(0, "src")
from online.cnos_service import CNOSService, TemplateRenderConfig

mesh = trimesh.load({mesh_path!r}, force="mesh")
K = np.loadtxt({cam_k_path!r}, dtype=np.float64).reshape(3, 3)
rgb = cv2.cvtColor(cv2.imread({rgb_path!r}), cv2.COLOR_BGR2RGB)

svc = CNOSService(cache_dir={cache_dir!r})
cfg = TemplateRenderConfig(radius=0.4, light_intensity=1.0, img_size=(rgb.shape[0], rgb.shape[1]))
feats = svc.prepare_object_from_mesh("teabox_mem", mesh, K=K, render_cfg=cfg)
assert feats is not None and feats.shape[0] > 0

res = svc.segment(rgb, "teabox_mem", conf_threshold=0.45, stability_score_thresh=0.8)
assert res.mask.sum() > 500 and res.best_score > 0.45
print(f"MEM_CNOS_OK score={{res.best_score:.3f}} pixels={{int(res.mask.sum())}}")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYOPENGL_PLATFORM": "egl"},
        capture_output=True,
        text=True,
        timeout=240,
    )
    assert proc.returncode == 0 and "MEM_CNOS_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


@pytest.mark.skipif(os.environ.get("PP_GPU_TESTS") != "1", reason="需要 PP_GPU_TESTS=1")
def test_run_online_headless_model_free_replay_gpu(tmp_path):
    """验证 `src/run_online.py --mode model-free --no-gui` 在 teabox_D435 回放上端到端退出码为 0。"""
    seq_dir = os.path.join(ROOT, "offline", "teabox_D435")
    if not os.path.isdir(seq_dir):
        pytest.skip("缺少 offline/teabox_D435")

    proc = subprocess.run(
        [
            sys.executable,
            os.path.join(ROOT, "src", "run_online.py"),
            "--mode", "model-free",
            "--replay", seq_dir,
            "--objects_dir", str(tmp_path / "no_objs"),
            "--cache_dir", str(tmp_path / "mf_cache"),
            "--prompt-bbox", "225,210,335,385",
            "--onboarding-frames", "12",
            "--nom-steps", "50",
            "--est_refine_iter", "3",
            "--track_refine_iter", "2",
            "--no-gui",
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYOPENGL_PLATFORM": "egl"},
        capture_output=True,
        text=True,
        timeout=360,
    )
    assert proc.returncode == 0, f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    reconstructed_obj = tmp_path / "mf_cache" / "_reconstructed" / "model_free_obj" / "model.obj"
    assert reconstructed_obj.is_file()


@pytest.mark.realsense
@pytest.mark.skipif(
    os.environ.get("PP_GPU_TESTS") != "1" or not _has_realsense(),
    reason="需要 PP_GPU_TESTS=1 且连接物理 Intel RealSense 设备",
)
def test_realsense_live_model_free_backend_smoke(tmp_path):
    """在真实 RealSense 相机上运行 RealSenseSource + OnlinePoseBackend model-free 采集与 SAM2 分割并验证干净退出。"""
    code = f"""
import os, sys, time
import numpy as np
sys.path.insert(0, "src")

from model_free.types import PromptSpec
from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
from online.camera import RealSenseSource

src = RealSenseSource(width=640, height=480, fps=30, hardware_reset=False, warmup_frames=8)
cfg = OnlineConfig(
    objects_dir={str(tmp_path / "no_objs")!r},
    cache_dir={str(tmp_path / "rs_cache")!r},
    mode="model-free",
)
errors = []
backend = OnlinePoseBackend(source=src, config=cfg, on_error=errors.append)
backend.start()
try:
    t0 = time.monotonic()
    while time.monotonic() - t0 < 10.0 and backend.state != OnlineState.IDLE:
        time.sleep(0.05)
    assert backend.state == OnlineState.IDLE
    # 等待至少收到 1 帧真实 RGB-D
    t0 = time.monotonic()
    while time.monotonic() - t0 < 5.0 and backend.get_telemetry().frame_index == 0 and backend._latest_frame is None:
        time.sleep(0.05)
    assert backend._latest_frame is not None
    backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(160.0, 120.0, 480.0, 360.0)))
    t0 = time.monotonic()
    while time.monotonic() - t0 < 30.0 and backend.state != OnlineState.SEGMENTED and not errors:
        time.sleep(0.05)
    assert backend.state == OnlineState.SEGMENTED, f"state={{backend.state}}, errors={{errors}}"
    backend.start_onboarding(auto_collect=True)
    time.sleep(0.4)
    cnt = backend.collect_onboarding_frame(wait_new=True, timeout_s=1.0)
    assert cnt >= 2, f"expected >=2 live frames, got {{cnt}}"
    print(f"RS_LIVE_MF_SMOKE_OK frames={{cnt}}")
finally:
    backend.stop(wait=True)
    assert backend.state == OnlineState.STOPPED
    assert not src.is_open
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYOPENGL_PLATFORM": "egl"},
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0 and "RS_LIVE_MF_SMOKE_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


def test_run_headless_loop_guards_cpu(tmp_path):
    """验证 _run_headless 在实机断流/错误或回放 ERROR 时能及时退出而非死循环。"""
    import argparse
    from run_online import _run_headless

    class _FakeLiveBackend:
        def __init__(self):
            self.source = object()
            self._on_error = None
            self.state = OnlineState.IDLE
            self._running = True
            self.collect_calls = 0
            self.stopped = False

        def start(self):
            pass

        def stop(self, wait=True):
            self.stopped = True

        def is_running(self):
            return self._running

        def segment_prompt(self, spec):
            self.state = OnlineState.SEGMENTED

        def start_onboarding(self):
            self.state = OnlineState.ONBOARDING

        def collect_onboarding_frame(self, wait_new=True, timeout_s=1.0):
            self.collect_calls += 1
            # 模拟相机线程异常停止
            self._running = False
            return 1

        def get_telemetry(self):
            return SimpleNamespace(onboarding_count=1, frame_index=0)

    args_live = argparse.Namespace(mode="model-free", onboarding_frames=10, object="")
    prompt = PromptSpec(mode="bbox", bbox_xyxy=(10.0, 10.0, 50.0, 50.0))
    fb_live = _FakeLiveBackend()
    rc_live = _run_headless(fb_live, args_live, prompt)
    assert rc_live == 1
    assert fb_live.collect_calls == 1
    assert fb_live.stopped is True

    seq_dir = tmp_path / "replay_err"
    _make_synthetic_replay(seq_dir, num_frames=10, with_mask=False)
    replay_src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=False, realtime_pace=False, start_paused=True)
    replay_src.start()

    class _FakeReplayErrorBackend:
        def __init__(self, source):
            self.source = source
            self._on_error = None
            self.state = OnlineState.IDLE
            self._frame_idx = 0
            self.step_calls = 0
            self.stopped = False

        def start(self):
            pass

        def stop(self, wait=True):
            self.stopped = True
            self.source.close()

        def is_running(self):
            return True

        def load_object(self, name):
            self.state = OnlineState.READY

        def request_segment(self, auto_track=True):
            self.state = OnlineState.TRACKING

        def step_replay(self):
            self.step_calls += 1
            self._frame_idx += 1
            self.state = OnlineState.ERROR

        def get_telemetry(self):
            return SimpleNamespace(onboarding_count=0, frame_index=self._frame_idx)

    args_replay = argparse.Namespace(mode="model-based", onboarding_frames=10, object="box")
    fb_replay = _FakeReplayErrorBackend(replay_src)
    rc_replay = _run_headless(fb_replay, args_replay, None)
    assert rc_replay == 1
    assert fb_replay.step_calls == 1
    assert fb_replay.stopped is True


def test_run_headless_replay_exit_codes_cpu(tmp_path, monkeypatch):
    """回归：_run_headless 在回放追踪中止/超时返回 1，正常完成返回 0，且 model-free 重建断流返回 1。"""
    import argparse
    import run_online

    class _ReplayTrackingBackend:
        def __init__(self, source, *, stop_on_step=None, advance_frame=True):
            self.source = source
            self._on_error = None
            self.state = OnlineState.IDLE
            self._frame_idx = 0
            self._running = True
            self._stop_on_step = stop_on_step
            self._advance_frame = advance_frame
            self.step_calls = 0
            self.stopped = False

        def start(self):
            pass

        def stop(self, wait=True):
            self.stopped = True
            self.source.close()

        def is_running(self):
            return self._running

        def load_object(self, name):
            self.state = OnlineState.READY

        def request_segment(self, auto_track=True):
            self.state = OnlineState.TRACKING

        def step_replay(self):
            self.step_calls += 1
            if self._advance_frame:
                self._frame_idx += 1
            if self._stop_on_step is not None and self.step_calls >= self._stop_on_step:
                self._running = False

        def get_telemetry(self):
            return SimpleNamespace(onboarding_count=0, frame_index=self._frame_idx)

    args_mb = argparse.Namespace(mode="model-based", onboarding_frames=5, object="box")

    def _make_src(name):
        seq = tmp_path / name
        _make_synthetic_replay(seq, num_frames=5, with_mask=False)
        src = OfflineReplaySource(
            str(seq),
            fps=30.0, loop=False, realtime_pace=False, start_paused=True,
        )
        src.start()
        return src

    # (a) 回放追踪途中 !backend.is_running() -> rc == 1
    src_a = _make_src("seq_a")
    be_a = _ReplayTrackingBackend(src_a, stop_on_step=1)
    assert run_online._run_headless(be_a, args_mb, None) == 1
    assert be_a.step_calls == 1 and be_a.stopped is True

    # (b) 回放追踪 _wait_backend 超时 -> rc == 1
    src_b = _make_src("seq_b")
    be_b = _ReplayTrackingBackend(src_b, advance_frame=False)
    orig_wait = run_online._wait_backend

    def _timeout_on_step_wait(pred, timeout_s=120.0):
        if timeout_s == 10.0:
            return False
        return orig_wait(pred, timeout_s=timeout_s)

    with monkeypatch.context() as mp:
        mp.setattr(run_online, "_wait_backend", _timeout_on_step_wait)
        rc_b = run_online._run_headless(be_b, args_mb, None)
    assert rc_b == 1
    assert be_b.step_calls == 1 and be_b.stopped is True

    # (c) 回放追踪 track_deadline 超时 -> rc == 1
    src_c = _make_src("seq_c")
    be_c = _ReplayTrackingBackend(src_c)
    mono_calls = {"n": 0}

    def _fake_monotonic():
        mono_calls["n"] += 1
        # 前几次用于 _wait_backend 与 track_deadline 初始化，之后直接越过 deadline
        return 0.0 if mono_calls["n"] <= 8 else 1e9

    with monkeypatch.context() as mp:
        mp.setattr(
            run_online,
            "time",
            SimpleNamespace(monotonic=_fake_monotonic, sleep=lambda _s: None),
        )
        rc_c = run_online._run_headless(be_c, args_mb, None)
    assert rc_c == 1
    assert be_c.stopped is True

    # (d) 正常回放完成 -> rc == 0
    src_d = _make_src("seq_d")
    be_d = _ReplayTrackingBackend(src_d)
    assert run_online._run_headless(be_d, args_mb, None) == 0
    assert be_d.step_calls == 4 and be_d.stopped is True

    # (e) model-free 重建等待期间 !backend.is_running() -> rc == 1
    class _ReconAbortBackend:
        def __init__(self, source):
            self.source = source
            self._on_error = None
            self.state = OnlineState.IDLE
            self._running = True
            self.stopped = False

        def start(self):
            pass

        def stop(self, wait=True):
            self.stopped = True
            self.source.close()

        def is_running(self):
            return self._running

        def segment_prompt(self, spec):
            self.state = OnlineState.SEGMENTED

        def start_onboarding(self):
            self.state = OnlineState.ONBOARDING

        def step_replay(self):
            pass

        def collect_onboarding_frame(self):
            return 1

        def finish_onboarding_and_reconstruct(self):
            self.state = OnlineState.RECONSTRUCTING
            self._running = False

    src_e = _make_src("seq_e")
    be_e = _ReconAbortBackend(src_e)
    args_mf = argparse.Namespace(mode="model-free", onboarding_frames=2, object="")
    prompt = PromptSpec(mode="bbox", bbox_xyxy=(10.0, 10.0, 50.0, 50.0))
    assert run_online._run_headless(be_e, args_mf, prompt) == 1
    assert be_e.stopped is True


def test_online_onboarding_data_persistence_and_single_view_headless_cpu(tmp_path, monkeypatch):
    """验证 onboarding_data 持久化落盘与 _run_headless 默认 N==1 守卫及单视角放行路径。"""
    import argparse
    import run_online

    class _FakeSeg:
        def __init__(self, *a, **kw):
            pass

        def segment(self, rgb, prompt):
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[20:60, 20:60] = 255
            return m

        def cleanup(self):
            pass

    def _fake_prop(rgbs, init_mask, tracker=None, empty_cuda_cache=True, **kw):
        return [((np.asarray(init_mask) > 0).astype(np.uint8) * 255) for _ in rgbs]

    recon_calls = []

    def _fake_recon(rgbs, depths, masks, K, cfg=None, cancel_event=None):
        recon_calls.append({"n_frames": len(rgbs), "cfg": cfg})
        mesh = trimesh.creation.box(extents=[0.08, 0.10, 0.06])
        mesh_path = None
        if cfg is not None and cfg.save_dir is not None:
            out_dir = Path(cfg.save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            mesh_path = out_dir / "model.obj"
            mesh.export(str(mesh_path))
        return ReconstructionResult(
            mesh=mesh,
            mesh_path=mesh_path,
            cam_in_obs=np.tile(np.eye(4, dtype=np.float64), (len(rgbs), 1, 1)),
            keyframe_indices=list(range(len(rgbs))),
            metrics={"n_verts": len(mesh.vertices)},
        )

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _FakeSeg)
    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", _fake_prop)
    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _fake_recon)

    # 1. save_onboarding_data=True saves rgb/depth/masks/cam_K.txt/depth_scale.txt
    seq_2f = tmp_path / "replay_2f"
    _make_synthetic_replay(seq_2f, num_frames=4, with_mask=False)
    cache_save = tmp_path / "cache_save"
    src_1 = OfflineReplaySource(str(seq_2f), fps=60.0, loop=True, realtime_pace=False, start_paused=True)
    cfg_1 = OnlineConfig(
        objects_dir=str(tmp_path / "objs_1"),
        cache_dir=str(cache_save),
        mode="model-free",
        save_reconstructed_mesh=True,
        save_onboarding_data=True,
        recon_method="tsdf_nvdiffrast",
        pose_method="loftr_icp",
        auto_resume_replay_on_track=False,
    )
    be_1 = OnlinePoseBackend(
        source=src_1,
        config=cfg_1,
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
    )
    be_1.start()
    try:
        assert _wait_until(lambda: be_1.state == OnlineState.IDLE)
        be_1.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(20.0, 20.0, 60.0, 60.0)))
        assert _wait_until(lambda: be_1.state == OnlineState.SEGMENTED)
        be_1.start_onboarding()
        be_1.step_replay()
        time.sleep(0.03)
        assert be_1.collect_onboarding_frame() == 2
        be_1.finish_onboarding_and_reconstruct(object_name="test_tube", auto_track=True)
        assert _wait_until(lambda: be_1.state == OnlineState.TRACKING, timeout_s=10.0)
    finally:
        be_1.stop(wait=True)

    assert len(recon_calls) == 1
    assert recon_calls[0]["cfg"].recon_method == "tsdf_nvdiffrast"
    assert recon_calls[0]["cfg"].pose_method == "loftr_icp"

    onb_dir = cache_save / "_reconstructed" / "test_tube" / "onboarding_data"
    assert (onb_dir / "cam_K.txt").is_file()
    assert np.loadtxt(onb_dir / "cam_K.txt").shape == (3, 3)
    assert (onb_dir / "depth_scale.txt").read_text(encoding="utf-8").strip() == "0.001"
    for sub in ("rgb", "depth", "masks"):
        assert (onb_dir / sub / "000000.png").is_file()
        assert (onb_dir / sub / "000001.png").is_file()

    # 2. save_onboarding_data=False skips onboarding_data/ persistence
    src_2 = OfflineReplaySource(str(seq_2f), fps=60.0, loop=True, realtime_pace=False, start_paused=True)
    cache_nosave = tmp_path / "cache_nosave"
    cfg_2 = OnlineConfig(
        objects_dir=str(tmp_path / "objs_2"),
        cache_dir=str(cache_nosave),
        mode="model-free",
        save_reconstructed_mesh=True,
        save_onboarding_data=False,
        auto_resume_replay_on_track=False,
    )
    be_2 = OnlinePoseBackend(
        source=src_2,
        config=cfg_2,
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
    )
    be_2.start()
    try:
        assert _wait_until(lambda: be_2.state == OnlineState.IDLE)
        be_2.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(20.0, 20.0, 60.0, 60.0)))
        assert _wait_until(lambda: be_2.state == OnlineState.SEGMENTED)
        be_2.start_onboarding()
        be_2.step_replay()
        time.sleep(0.03)
        be_2.collect_onboarding_frame()
        be_2.finish_onboarding_and_reconstruct(object_name="no_save_tube", auto_track=True)
        assert _wait_until(lambda: be_2.state == OnlineState.TRACKING, timeout_s=10.0)
    finally:
        be_2.stop(wait=True)
    assert not (cache_nosave / "_reconstructed" / "no_save_tube" / "onboarding_data").exists()

    # 3. _run_headless with 1-frame OfflineReplaySource:
    # (a) Default recon_method="auto", allow_single_view=False -> exit code 1
    seq_1f = tmp_path / "replay_1f"
    _make_synthetic_replay(seq_1f, num_frames=1, with_mask=False)
    prompt = PromptSpec(mode="bbox", bbox_xyxy=(20.0, 20.0, 60.0, 60.0))

    src_def = OfflineReplaySource(str(seq_1f), fps=30.0, loop=False, realtime_pace=False, start_paused=True)
    be_def = OnlinePoseBackend(
        source=src_def,
        config=OnlineConfig(
            objects_dir=str(tmp_path / "objs_def"),
            cache_dir=str(tmp_path / "cache_def"),
            mode="model-free",
            auto_resume_replay_on_track=False,
        ),
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
    )
    args_def = argparse.Namespace(
        mode="model-free",
        onboarding_frames=1,
        object="",
        recon_method="auto",
        allow_single_view=False,
    )
    assert run_online._run_headless(be_def, args_def, prompt) == 1
    assert not be_def.is_running()

    # (b) --allow_single_view on 1-frame replay -> single-view reconstruction & exit code 0
    recon_calls.clear()
    src_sv = OfflineReplaySource(str(seq_1f), fps=30.0, loop=False, realtime_pace=False, start_paused=True)
    be_sv = OnlinePoseBackend(
        source=src_sv,
        config=OnlineConfig(
            objects_dir=str(tmp_path / "objs_sv"),
            cache_dir=str(tmp_path / "cache_sv"),
            mode="model-free",
            allow_single_view=True,
            auto_resume_replay_on_track=False,
        ),
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
    )
    args_sv = argparse.Namespace(
        mode="model-free",
        onboarding_frames=1,
        object="",
        recon_method="auto",
        allow_single_view=True,
    )
    assert run_online._run_headless(be_sv, args_sv, prompt) == 0
    assert len(recon_calls) == 1 and recon_calls[0]["n_frames"] == 1
    assert not be_sv.is_running()

    # (c) --recon_method sam3d (without allow_single_view) on 1-frame replay -> exit code 0
    recon_calls.clear()
    src_s3d = OfflineReplaySource(str(seq_1f), fps=30.0, loop=False, realtime_pace=False, start_paused=True)
    be_s3d = OnlinePoseBackend(
        source=src_s3d,
        config=OnlineConfig(
            objects_dir=str(tmp_path / "objs_s3d"),
            cache_dir=str(tmp_path / "cache_s3d"),
            mode="model-free",
            recon_method="sam3d",
            allow_single_view=False,
            auto_resume_replay_on_track=False,
        ),
        cnos_service=_FakeCNOSService(),
        model_pool=_FakeModelPool(),
    )
    args_s3d = argparse.Namespace(
        mode="model-free",
        onboarding_frames=1,
        object="",
        recon_method="sam3d",
        allow_single_view=False,
    )
    assert run_online._run_headless(be_s3d, args_s3d, prompt) == 0
    assert len(recon_calls) == 1
    assert recon_calls[0]["n_frames"] == 1
    assert recon_calls[0]["cfg"].recon_method == "sam3d"


@pytest.mark.skipif(os.environ.get("PP_GPU_TESTS") != "1", reason="需要 PP_GPU_TESTS=1")
def test_foundationpose_set_seed_after_prior_cuda_init_without_cublas_env_gpu(tmp_path):
    """回归：子进程先无 CUBLAS_WORKSPACE_CONFIG 初始化 CUDA/cuBLAS 后，Utils.set_seed(0) 与 FoundationPose.register() 必须通过 warn_only=True 降级且不崩。"""
    mesh_path = os.path.join(ROOT, "assets", "objects", "teabox", "mesh", "mesh.obj")
    rgb_path = os.path.join(ROOT, "offline", "teabox_D435", "rgb", "000000.png")
    depth_path = os.path.join(ROOT, "offline", "teabox_D435", "depth", "000000.png")
    mask_path = os.path.join(ROOT, "offline", "teabox_D435", "masks", "000000.png")
    cam_k_path = os.path.join(ROOT, "offline", "teabox_D435", "cam_K.txt")
    ds_path = os.path.join(ROOT, "offline", "teabox_D435", "depth_scale.txt")
    has_teabox = all(os.path.isfile(p) for p in (mesh_path, rgb_path, depth_path, mask_path, cam_k_path, ds_path))

    code = f"""
import logging, os, sys
import cv2, numpy as np, torch, trimesh

# 1. 先在无 CUBLAS_WORKSPACE_CONFIG 下初始化 CUDA 与 cuBLAS 句柄
assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ
a = torch.randn(16, 16, device="cuda")
_ = a @ a
torch.cuda.synchronize()
assert torch.cuda.is_initialized()

# 2. 导入 model_free 与 online 及 CLI 入口不得在 CUDA 已初始化后污染 CUBLAS_WORKSPACE_CONFIG
sys.path.insert(0, "src")
sys.path.insert(0, "FoundationPose")
import model_free  # noqa: F401
assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ
import online  # noqa: F401
assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ
import run_online  # noqa: F401
import run_offline  # noqa: F401
import run_offline_multi  # noqa: F401
import run_bop_multi  # noqa: F401
assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ

# 3. 调用 FoundationPose.Utils.set_seed(0) 必须记录警告并降级为 warn_only=True
import Utils
records = []
class _ListHandler(logging.Handler):
    def emit(self, record):
        records.append((record.levelno, record.getMessage()))
root_logger = logging.getLogger()
h = _ListHandler()
root_logger.addHandler(h)
try:
    Utils.set_seed(0)
finally:
    root_logger.removeHandler(h)

assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ
assert torch.are_deterministic_algorithms_enabled() is True
assert torch.is_deterministic_algorithms_warn_only_enabled() is True
assert any(lvl >= logging.WARNING and "CUBLAS_WORKSPACE_CONFIG" in msg for lvl, msg in records), records

# 3b. 调用 utils.pose_utils.configure_determinism(0) 同样不得污染 os.environ 且降级 warn_only=True
from utils.pose_utils import configure_determinism
configure_determinism(0)
assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ
assert torch.are_deterministic_algorithms_enabled() is True
assert torch.is_deterministic_algorithms_warn_only_enabled() is True

# 4. 直接验证 bmm / @ / compute_crop_window_tf_batch 不抛 RuntimeError
b1 = torch.randn(2, 4, 4, device="cuda")
b2 = torch.randn(2, 4, 4, device="cuda")
_ = torch.bmm(b1, b2)
K = torch.eye(3, device="cuda")
poses = torch.eye(4, device="cuda").unsqueeze(0)
poses[0, 2, 3] = 0.6
tfs = Utils.compute_crop_window_tf_batch(pts=None, H=480, W=640, poses=poses, K=K, crop_ratio=1.2, out_size=(160, 160), mesh_diameter=0.2, method='box_3d')
assert tfs.shape == (1, 3, 3)

# 5. 若 teabox 资产存在，端到端验证 FoundationPose.register() 不崩溃
if {has_teabox!r}:
    from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor
    mesh = trimesh.load({mesh_path!r}, force="mesh")
    K_np = np.loadtxt({cam_k_path!r}, dtype=np.float64).reshape(3, 3)
    rgb = cv2.cvtColor(cv2.imread({rgb_path!r}), cv2.COLOR_BGR2RGB)
    depth_scale = float(np.loadtxt({ds_path!r}))
    depth = cv2.imread({depth_path!r}, cv2.IMREAD_UNCHANGED).astype(np.float32) * depth_scale
    mask = cv2.imread({mask_path!r}, cv2.IMREAD_UNCHANGED) > 0
    est = FoundationPose(
        model_pts=mesh.vertices,
        model_normals=mesh.vertex_normals,
        mesh=mesh,
        scorer=ScorePredictor(),
        refiner=PoseRefinePredictor(),
        debug_dir={str(tmp_path / "fp_dbg")!r},
        debug=0,
        glctx=Utils.dr.RasterizeCudaContext(),
    )
    pose = est.register(K=K_np, rgb=rgb, depth=depth, ob_mask=mask, iteration=2)
    assert pose.shape == (4, 4) and np.isfinite(pose).all()

print("CUBLAS_FALLBACK_REGRESSION_OK")
"""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYOPENGL_PLATFORM": "egl"}
    env.pop("CUBLAS_WORKSPACE_CONFIG", None)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0 and "CUBLAS_FALLBACK_REGRESSION_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
