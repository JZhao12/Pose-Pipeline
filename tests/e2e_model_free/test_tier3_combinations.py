"""Tier 3 Cross-Feature Pairwise Combination tests (>= 6 integration tests).

Pairs exercised:
1. F3 + F2 + F1 + F6: Sam2PromptSegmentor (bbox) -> Cutie -> reconstruct_object_mesh -> ObjectTrack
2. F3 + F2 + F6: Sam2PromptSegmentor (fg+bg points) -> Cutie -> reconstruct -> CnosReDetector recovery
3. F5 + F3/F4: OfflineReplaySource -> OnlinePoseBackend mode switch <-> offscreen Qt OnlineMainWindow
4. F4 + F3 + F1 + F6: run_offline.py --mode model-free (--prompt_bbox vs --mask_path) -> geometry verifier
5. F5 + F3: run_realsense.py output layout -> check_sequence_dir -> OfflineReplaySource -> Sam2PromptSegmentor
6. F2 + F5 + F6: Reconstructed model.obj -> CNOSService template rendering -> ObjectTrack obj_mask gating
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from e2e_model_free.conftest import (
    GPU_SKIP,
    OFFLINE_DIR,
    OFFLINE_PROMPTS,
    ROOT,
    SAM2_CFG,
    SAM2_CKPT,
    choose_cli_flag,
    compute_mask_iou,
    get_cli_help,
    load_sequence_frames,
    make_model_free_sandbox,
    make_synthetic_rgbd_orbit,
    observe_masks_with_sam2,
    run_cli,
    verify_model_free_geometry,
)


@GPU_SKIP
def test_t3_pair1_sam2_bbox_cutie_reconstruct_object_track(tmp_path):
    """F3 -> F2 -> F1 -> F6: bbox SAM2 -> Cutie -> NOM -> ObjectTrack registration & tracking."""
    fp_dir = os.path.join(ROOT, "FoundationPose")
    if fp_dir not in sys.path:
        sys.path.insert(0, fp_dir)

    from FoundationPose.estimater import PoseRefinePredictor, ScorePredictor, dr
    from VOT import Cutie
    from model_free.reconstructor import reconstruct_object_mesh
    from model_free.segmentor import Sam2PromptSegmentor, propagate_masks_cutie
    from model_free.types import OnboardingConfig, PromptSpec
    from multi_tracker import ObjectTrack
    from utils.pose_utils import mask_to_bbox

    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=20, include_masks=False)
    seq_dir = sb / "offline" / "teabox_D435"
    assert not (seq_dir / "mesh").exists() and not (seq_dir / "masks").exists()

    rgbs, depths_m, K, _, _ = load_sequence_frames(seq_dir)
    prompt = PromptSpec(mode="bbox", bbox_xyxy=OFFLINE_PROMPTS["teabox_D435"]["bbox_xyxy"])
    seg = Sam2PromptSegmentor(checkpoint_path=SAM2_CKPT, config_name=SAM2_CFG)
    try:
        mask0 = seg.segment(rgbs[0], prompt)
    finally:
        seg.cleanup()

    masks = propagate_masks_cutie(rgbs, mask0)
    recon = reconstruct_object_mesh(
        rgbs,
        depths_m,
        masks,
        K,
        cfg=OnboardingConfig(
            max_onboarding_frames=20,
            sample_stride=2,
            num_keyframes=10,
            n_step=80,
            mesh_resolution=0.005,
            save_dir=str(tmp_path / "pair1_recon"),
        ),
    )

    track = ObjectTrack(
        name="teabox_mf",
        mesh=recon.mesh,
        scorer=ScorePredictor(),
        refiner=PoseRefinePredictor(),
        glctx=dr.RasterizeCudaContext(),
        kf_scale=0.05,
        debug_dir=str(tmp_path / "pair1_debug"),
    )
    tracker2d = Cutie()
    poses = np.full((len(rgbs), 4, 4), np.nan, dtype=np.float64)
    bboxes = np.zeros((len(rgbs), 4), dtype=np.int64)

    init_bin = (mask0 > 0).astype(np.uint8)
    poses[0] = track.register(rgbs[0], depths_m[0], K, init_bin, iteration=3)
    bboxes[0] = tracker2d.initialize(rgbs[0], init_info={"mask": init_bin})
    for i in range(1, len(rgbs)):
        bb, om = tracker2d.track_with_mask(rgbs[i])
        p = track.track(rgbs[i], depths_m[i], K, bb, iteration=2, frame_id=f"{i:06d}", obj_mask=om)
        if p is not None:
            poses[i] = p
        bboxes[i] = bb if bb[2] > 0 else mask_to_bbox(om)

    obs_masks = {i: (masks[i] > 0) for i in (0, 5, 10, 15, 19)}
    verify_model_free_geometry(
        recon.mesh,
        poses,
        K,
        depths_m,
        obs_masks=obs_masks,
        bboxes_xywh=bboxes,
        eval_indices=[0, 5, 10, 15, 19],
        use_gpu_render=True,
    )


@GPU_SKIP
def test_t3_pair2_sam2_points_reconstruct_cnos_redetector_recovery(tmp_path):
    """F3 -> F2 -> CnosReDetector: fg+bg points -> Cutie -> NOM -> CnosReDetector recovery."""
    from model_free.reconstructor import reconstruct_object_mesh
    from model_free.segmentor import Sam2PromptSegmentor, propagate_masks_cutie
    from model_free.types import OnboardingConfig, PromptSpec
    from redetector import CnosReDetector

    sb = make_model_free_sandbox(tmp_path, ["medbox_D435"], num_frames=18, include_masks=False)
    rgbs, depths_m, K, _, _ = load_sequence_frames(sb / "offline" / "medbox_D435")

    meta = OFFLINE_PROMPTS["medbox_D435"]
    pts = np.array([meta["fg_point"], meta["bg_points"][0]], dtype=np.float32)
    lbls = np.array([1, 0], dtype=np.int32)
    seg = Sam2PromptSegmentor(checkpoint_path=SAM2_CKPT, config_name=SAM2_CFG)
    try:
        mask0 = seg.segment(rgbs[0], PromptSpec(mode="points", points_xy=pts, point_labels=lbls))
    finally:
        seg.cleanup()

    masks = propagate_masks_cutie(rgbs, mask0)
    recon = reconstruct_object_mesh(
        rgbs,
        depths_m,
        masks,
        K,
        cfg=OnboardingConfig(
            max_onboarding_frames=18,
            sample_stride=2,
            num_keyframes=10,
            n_step=80,
            mesh_resolution=0.005,
            save_dir=str(tmp_path / "pair2_recon"),
        ),
    )

    redetector = CnosReDetector()
    # Simulate occlusion on frame 10 -> reappearance on frame 14 using reconstructed mesh
    det_occ = redetector.detect(np.zeros_like(rgbs[10]), [1], {1: recon.mesh}, cam_K=K)
    assert det_occ.get(1) is None or not np.any(det_occ[1])

    det_reappear = redetector.detect(rgbs[14], [1], {1: recon.mesh}, cam_K=K)
    rec_mask = det_reappear.get(1)
    assert rec_mask is not None and np.any(rec_mask), "CnosReDetector failed to recover on reconstructed mesh"
    assert compute_mask_iou(rec_mask > 0, masks[14] > 0) >= 0.35


def test_t3_pair3_replay_backend_mode_switch_and_qt_gui_offscreen(tmp_path):
    """F5 + F3/F4 compat: OfflineReplaySource -> OnlinePoseBackend mode switch <-> offscreen Qt GUI."""
    pytest.importorskip("PySide6")
    from test_online_cpu import _make_box_obj, _make_synthetic_replay

    obj_dir = tmp_path / "objects"
    _make_box_obj(str(obj_dir / "teabox" / "mesh" / "mesh.obj"))
    seq_dir = tmp_path / "replay"
    _make_synthetic_replay(seq_dir, num_frames=8, with_mask=True)

    script = f"""
import os, sys, time
import numpy as np
import trimesh
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["PYOPENGL_PLATFORM"] = "egl"
sys.path.insert(0, {os.path.join(ROOT, "src")!r})
sys.path.insert(0, {os.path.join(ROOT, "tests")!r})

from PySide6.QtWidgets import QApplication
from model_free import reconstructor as mf_rec
from model_free import segmentor as mf_seg
from model_free.types import PromptSpec, ReconstructionResult
from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState
from online.camera import OfflineReplaySource
from online.gui import OnlineMainWindow
from test_online_cpu import _FakeCNOSService, _FakeModelPool

class _FakeSeg:
    def __init__(self, *a, **kw): pass
    def segment(self, rgb, prompt):
        m = np.zeros(rgb.shape[:2], dtype=np.uint8)
        m[45:75, 35:65] = 255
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
win = OnlineMainWindow(backend=backend, initial_object="teabox", auto_init=False)
win.show()

def pump(cond, timeout=6.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        app.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return bool(cond())

assert pump(lambda: backend.state == OnlineState.IDLE)

# Switch to model-free -> prompt -> onboard -> track
backend.set_mode("model-free")
backend.segment_prompt(PromptSpec(mode="bbox", bbox_xyxy=(35.0, 45.0, 65.0, 75.0)))
assert pump(lambda: backend.state in (OnlineState.SEGMENTED, OnlineState.READY))
backend.start_onboarding()
for _ in range(4):
    backend.step_replay()
    time.sleep(0.03)
    backend.collect_onboarding_frame()
backend.finish_onboarding_and_reconstruct(auto_track=True)
assert pump(lambda: backend.state == OnlineState.TRACKING, timeout=10.0)

# Switch back to model-based cleanly
backend.stop_pose()
assert pump(lambda: backend.state in (OnlineState.IDLE, OnlineState.READY, OnlineState.SEGMENTED, OnlineState.RECONSTRUCTED))
backend.set_mode("model-based")
backend.load_object("teabox")
assert pump(lambda: backend.state == OnlineState.READY)

win.close()
app.processEvents()
assert backend.state == OnlineState.STOPPED
print("PAIR3_GUI_MODE_SWITCH_OK")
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
    assert proc.returncode == 0 and "PAIR3_GUI_MODE_SWITCH_OK" in proc.stdout, (
        f"rc={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )


@GPU_SKIP
def test_t3_pair4_run_offline_bbox_vs_mask_path_geometry_consistency(tmp_path):
    """F4 + F3 + F1 + F6: compare --prompt_bbox vs --mask_path outputs via geometric verifier."""
    help_txt = get_cli_help("src/run_offline.py")
    bbox_flag = choose_cli_flag(help_txt, "--prompt_bbox", "--prompt-bbox")
    mask_flag = choose_cli_flag(help_txt, "--mask_path", "--mask-path")
    onb_flag = choose_cli_flag(help_txt, "--onboarding_frames", "--onboarding-frames")
    step_flag = choose_cli_flag(help_txt, "--nom_steps", "--nom-steps")

    sb_bbox = make_model_free_sandbox(tmp_path / "sb_bbox", ["teabox_D435"], num_frames=20, include_masks=False)
    x1, y1, x2, y2 = OFFLINE_PROMPTS["teabox_D435"]["bbox_xyxy"]
    proc1 = run_cli(
        [
            str(sb_bbox / "src" / "run_offline.py"),
            "--testcase", "teabox_D435",
            "--mode", "model-free",
            bbox_flag, f"{x1},{y1},{x2},{y2}",
            onb_flag, "20",
            step_flag, "80",
            "--est_refine_iter", "3",
            "--track_refine_iter", "2",
            "--no_vis",
        ],
        cwd=sb_bbox,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=600,
    )
    assert proc1.returncode == 0, f"bbox run failed:\n{proc1.stderr}"

    sb_mask = make_model_free_sandbox(tmp_path / "sb_mask", ["teabox_D435"], num_frames=20, include_masks=False)
    ext_mask = tmp_path / "mask0.png"
    m0 = cv2.imread(os.path.join(OFFLINE_DIR, "teabox_D435", "masks", "000000.png"), cv2.IMREAD_UNCHANGED)
    cv2.imwrite(str(ext_mask), m0)
    proc2 = run_cli(
        [
            str(sb_mask / "src" / "run_offline.py"),
            "--testcase", "teabox_D435",
            "--mode", "model-free",
            mask_flag, str(ext_mask),
            onb_flag, "20",
            step_flag, "80",
            "--est_refine_iter", "3",
            "--track_refine_iter", "2",
            "--no_vis",
        ],
        cwd=sb_mask,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=600,
    )
    assert proc2.returncode == 0, f"mask_path run failed:\n{proc2.stderr}"

    rgbs, depths_m, K, _, _ = load_sequence_frames(sb_bbox / "offline" / "teabox_D435")
    for sb in (sb_bbox, sb_mask):
        res_dir = sb / "results" / "teabox_D435"
        poses = np.load(res_dir / "pose.npy")
        bboxes = np.loadtxt(res_dir / "bbox_2d.txt", dtype=int)
        eval_ids = [0, 5, 10, 15, 19]
        obs_masks = observe_masks_with_sam2(rgbs, bboxes, eval_ids, frame0_mask=m0)
        verify_model_free_geometry(
            res_dir / "reconstructed_model" / "model.obj",
            poses,
            K,
            depths_m,
            obs_masks=obs_masks,
            bboxes_xywh=bboxes,
            eval_indices=eval_ids,
            use_gpu_render=True,
        )


@GPU_SKIP
def test_t3_pair5_realsense_layout_check_sequence_replay_sam2(tmp_path):
    """F5 + F3: RealSense-style layout (empty masks/, no mesh/) -> check_sequence_dir -> Replay -> SAM2."""
    from model_free.segmentor import Sam2PromptSegmentor
    from model_free.types import PromptSpec
    from online.camera import OfflineReplaySource
    from utils.pose_utils import check_sequence_dir

    sb = make_model_free_sandbox(tmp_path, ["teabox_D435"], num_frames=5, include_masks=False)
    seq_dir = sb / "offline" / "teabox_D435"
    (seq_dir / "masks").mkdir(exist_ok=True)  # Empty masks/ matching run_realsense.py output
    assert not (seq_dir / "mesh").exists()

    assert check_sequence_dir(str(seq_dir), require_mesh=False, require_mask=False) == 5

    src = OfflineReplaySource(str(seq_dir), fps=30.0, loop=False, realtime_pace=False, start_paused=False)
    src.start()
    try:
        frame0 = src.read()
        assert frame0 is not None
    finally:
        src.close()

    seg = Sam2PromptSegmentor(checkpoint_path=SAM2_CKPT, config_name=SAM2_CFG)
    try:
        mask = seg.segment(
            frame0.color_rgb,
            PromptSpec(mode="bbox", bbox_xyxy=OFFLINE_PROMPTS["teabox_D435"]["bbox_xyxy"]),
        )
    finally:
        seg.cleanup()
    assert mask.shape == (480, 640) and int((mask > 0).sum()) >= 1000


@GPU_SKIP
def test_t3_pair6_reconstructed_mesh_cnos_service_and_obj_mask_gating(tmp_path):
    """F2 + F5 + F6: Reconstructed model.obj -> CNOSService template rendering & segment -> ObjectTrack."""
    fp_dir = os.path.join(ROOT, "FoundationPose")
    if fp_dir not in sys.path:
        sys.path.insert(0, fp_dir)

    from FoundationPose.estimater import PoseRefinePredictor, ScorePredictor, dr
    from model_free.reconstructor import reconstruct_object_mesh
    from model_free.types import OnboardingConfig
    from multi_tracker import ObjectTrack
    from online.cnos_service import CNOSService
    from utils.pose_utils import mask_to_bbox

    synth = make_synthetic_rgbd_orbit(tmp_path, n_frames=14, H=120, W=160)
    recon_dir = tmp_path / "pair6_recon"
    recon = reconstruct_object_mesh(
        synth["rgbs"],
        synth["depths_m"],
        synth["masks"],
        synth["K"],
        cam_in_obs=synth["gt_cam_in_obs"],
        cfg=OnboardingConfig(n_step=50, mesh_resolution=0.006, save_dir=str(recon_dir)),
    )
    assert recon.mesh_path is not None and Path(recon.mesh_path).is_file()

    cnos = CNOSService(cache_dir=str(tmp_path / "cnos_cache"))
    feats = cnos.prepare_object(
        "synth_mf", str(recon.mesh_path), K=synth["K"], force_rerender=True
    )
    assert feats is not None and feats.shape[0] > 0

    track = ObjectTrack(
        name="synth_mf",
        mesh=recon.mesh,
        scorer=ScorePredictor(),
        refiner=PoseRefinePredictor(),
        glctx=dr.RasterizeCudaContext(),
        kf_scale=0.05,
        debug_dir=str(tmp_path / "pair6_debug"),
    )
    pose0 = track.register(
        synth["rgbs"][0], synth["depths_m"][0], synth["K"], (synth["masks"][0] > 0).astype(np.uint8), 3
    )
    assert pose0 is not None and np.all(np.isfinite(pose0))
    # Empty obj_mask on frame 1 should trigger ObjectTrack consistency gating cleanly
    empty_mask = np.zeros_like(synth["masks"][1])
    bb = mask_to_bbox(synth["masks"][1])
    pose_gated = track.track(
        synth["rgbs"][1], synth["depths_m"][1], synth["K"], bb, 2, "000001", obj_mask=empty_mask
    )
    # Normal mask should track cleanly
    pose_ok = track.track(
        synth["rgbs"][1],
        synth["depths_m"][1],
        synth["K"],
        bb,
        2,
        "000001",
        obj_mask=(synth["masks"][1] > 0).astype(np.uint8),
    )
    assert pose_gated is None, "Empty obj_mask must gate ObjectTrack.track() to None"
    assert pose_ok is not None and pose_ok.shape == (4, 4) and np.all(np.isfinite(pose_ok))
    assert 0.99 <= float(np.linalg.det(pose_ok[:3, :3])) <= 1.01
    assert 0.05 < float(pose_ok[2, 3]) < 10.0
