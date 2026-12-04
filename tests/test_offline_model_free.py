"""Tests for M3 offline model-free integration (src/run_offline.py & src/run_offline_multi.py)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import trimesh

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
OFFLINE_DIR = ROOT / "offline"
YCBV_000048_DIR = ROOT / "datasets" / "ycbv" / "test" / "000048"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import run_offline
import run_offline_multi
from model_free.types import PromptSpec, ReconstructionResult

GPU_SKIP = pytest.mark.skipif(
    os.environ.get("PP_GPU_TESTS") != "1",
    reason="Set PP_GPU_TESTS=1 to run GPU offline model-free smoke tests",
)


def _make_seq_dir(
    seq_dir: Path,
    *,
    num_frames: int = 4,
    include_mesh: bool = False,
    include_masks: bool = False,
    mask_box: tuple[int, int, int, int] = (10, 12, 34, 38),
    h: int = 48,
    w: int = 64,
) -> Path:
    (seq_dir / "rgb").mkdir(parents=True, exist_ok=True)
    (seq_dir / "depth").mkdir(parents=True, exist_ok=True)
    for k in range(num_frames):
        rgb = np.full((h, w, 3), 40 + k * 10, dtype=np.uint8)
        x1, y1, x2, y2 = mask_box
        rgb[y1:y2, x1:x2] = (180, 90, 60)
        cv2.imwrite(str(seq_dir / "rgb" / f"{k:06d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        depth = np.full((h, w), 600, dtype=np.uint16)  # 0.6 m with scale 0.001
        cv2.imwrite(str(seq_dir / "depth" / f"{k:06d}.png"), depth)

    K = np.array([[600.0, 0.0, w / 2.0], [0.0, 600.0, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    np.savetxt(str(seq_dir / "cam_K.txt"), K)
    np.savetxt(str(seq_dir / "depth_scale.txt"), [0.001])

    if include_masks:
        (seq_dir / "masks").mkdir(parents=True, exist_ok=True)
        m = np.zeros((h, w), dtype=np.uint8)
        x1, y1, x2, y2 = mask_box
        m[y1:y2, x1:x2] = 255
        cv2.imwrite(str(seq_dir / "masks" / "000000.png"), m)

    if include_mesh:
        (seq_dir / "mesh").mkdir(parents=True, exist_ok=True)
        trimesh.creation.box(extents=[0.08, 0.12, 0.06]).export(str(seq_dir / "mesh" / "mesh.obj"))

    return seq_dir


class _DummyReader:
    def __init__(self, video_dir, shorter_side=None, zfar=np.inf):
        self.video_dir = video_dir
        self.K = np.loadtxt(os.path.join(video_dir, "cam_K.txt")).reshape(3, 3)
        self.color_files = sorted(
            os.path.join(video_dir, "rgb", f)
            for f in os.listdir(os.path.join(video_dir, "rgb"))
            if f.endswith(".png")
        )
        self.id_strs = [Path(p).stem for p in self.color_files]

    def __len__(self):
        return len(self.color_files)

    def get_color(self, i):
        return cv2.cvtColor(cv2.imread(self.color_files[i]), cv2.COLOR_BGR2RGB)


class _DummyCutie:
    def __init__(self):
        self.reinit_calls = []

    def initialize(self, color, init_info=None, mask_visualization_path=None, bbox_visualization_path=None):
        mask = init_info["mask"]
        if mask_visualization_path:
            cv2.imwrite(mask_visualization_path, (mask > 0).astype(np.uint8) * 255)
        if bbox_visualization_path:
            cv2.imwrite(bbox_visualization_path, color)
        ys, xs = np.where(mask > 0)
        return [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]

    def track_with_mask(self, color, mask_visualization_path=None, bbox_visualization_path=None):
        h, w = color.shape[:2]
        m = np.zeros((h, w), dtype=np.uint8)
        m[12:36, 10:34] = 1
        if mask_visualization_path:
            cv2.imwrite(mask_visualization_path, m * 255)
        if bbox_visualization_path:
            cv2.imwrite(bbox_visualization_path, color)
        return [10, 12, 24, 24], m

    def track_mask(self, color):
        h, w = color.shape[:2]
        m = np.zeros((h, w), dtype=np.uint8)
        m[12:36, 10:34] = 1
        m[14:38, 36:56] = 2
        return m

    def reinitialize_object(self, color, obj_id, mask):
        self.reinit_calls.append((obj_id, int(np.count_nonzero(mask))))


def _run_py(code: str, strip_env: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    for k in strip_env:
        env.pop(k, None)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


# -----------------------------------------------------------------------------
# 1. CLI --help & Import / Env Ordering Tests
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("script", "expected_tokens"),
    [
        (
            "src/run_offline.py",
            [
                "--mode",
                "model-based",
                "model-free",
                "--prompt_bbox",
                "--prompt-bbox",
                "--prompt_points",
                "--prompt-points",
                "--mask_path",
                "--mask-path",
                "--onboarding_frames",
                "--onboarding-frames",
                "--nom_steps",
                "--nom-steps",
                "--mesh_resolution",
                "--mesh-resolution",
                "--save_reconstructed_mesh",
                "--save-reconstructed-mesh",
                "--recon_method",
                "--recon-method",
                "--pose_method",
                "--pose-method",
                "--onboarding_keyframes",
                "--onboarding-keyframes",
                "--allow_single_view",
                "--allow-single-view",
            ],
        ),
        (
            "src/run_offline_multi.py",
            [
                "--mode",
                "model-based",
                "model-free",
                "--testcases",
                "--prompt_bboxes",
                "--prompt-bboxes",
                "--prompt_points_list",
                "--prompt-points-list",
                "--mask_paths",
                "--mask-paths",
                "--onboarding_frames",
                "--onboarding-frames",
                "--nom_steps",
                "--nom-steps",
                "--mesh_resolution",
                "--mesh-resolution",
                "--save_reconstructed_mesh",
                "--save-reconstructed-mesh",
                "--recon_method",
                "--recon-method",
                "--pose_method",
                "--pose-method",
                "--onboarding_keyframes",
                "--onboarding-keyframes",
                "--allow_single_view",
                "--allow-single-view",
            ],
        ),
    ],
)
def test_cli_help_exposes_model_free_flags_without_cuda(script, expected_tokens):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYOPENGL_PLATFORM"] = "egl"
    proc = subprocess.run(
        [sys.executable, script, "--help"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"{script} --help failed:\n{proc.stderr}"
    out = proc.stdout + "\n" + proc.stderr
    for tok in expected_tokens:
        assert tok in out, f"Missing {tok!r} in {script} --help"


def test_import_sets_env_lazily_without_model_free_or_determinism():
    code = """
import os, sys
sys.path.insert(0, "src")
import run_offline
import run_offline_multi
import torch
assert os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
assert os.environ.get("PYOPENGL_PLATFORM") == "egl"
assert torch.are_deterministic_algorithms_enabled() is False
for forbidden in ("model_free", "sam2", "cnosv2", "dinov3"):
    assert forbidden not in sys.modules, f"{forbidden} imported eagerly"
print("OK")
"""
    proc = _run_py(code, strip_env=("CUBLAS_WORKSPACE_CONFIG", "PYOPENGL_PLATFORM", "DISPLAY"))
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout


# -----------------------------------------------------------------------------
# 2. Prompt Parsing & Early Validation Tests
# -----------------------------------------------------------------------------


def test_parse_prompt_bbox_valid_and_invalid():
    spec = run_offline._parse_prompt_bbox("10, 20.5, 100, 200.5")
    assert spec.mode == "bbox"
    assert spec.bbox_xyxy == (10.0, 20.5, 100.0, 200.5)

    spec_seq = run_offline._parse_prompt_bbox([1, 2, 11, 22])
    assert spec_seq.bbox_xyxy == (1.0, 2.0, 11.0, 22.0)

    for bad in (
        None,
        True,
        "",
        "10,20,30",
        "10,20,30,40,50",
        "10,20,abc,40",
        "10,20,10,40",
        "10,20,30,20",
        "-20,-20,-1,-1",
        "-10,-10,50,50",
        "-10,10,50,50",
        "10,-10,50,50",
        [-1, 0, 10, 10],
        "nan,0,10,10",
        [True, 0, 10, 10],
    ):
        with pytest.raises(ValueError):
            run_offline._parse_prompt_bbox(bad)


def test_parse_prompt_points_valid_and_invalid():
    spec = run_offline._parse_prompt_points("100,150,1; 20,30,0")
    assert spec.mode == "points"
    assert spec.points_xy.shape == (2, 2)
    assert spec.points_xy.dtype == np.float32
    assert np.array_equal(spec.point_labels, np.array([1, 0], dtype=np.int32))

    for bad in (
        "",
        "   ",
        "not_a_point",
        "10,20",
        "10,20,1;",
        "10,20,2",
        "10,20,0",
        "10,20,1.5",
        "-1,10,1",
        "10,-0.5,1;20,20,0",
        "nan,20,1",
    ):
        with pytest.raises(ValueError):
            run_offline._parse_prompt_points(bad)


def test_resolve_model_free_prompt_conflicts_fallbacks_and_bounds(tmp_path):
    seq = _make_seq_dir(tmp_path / "offline" / "obj_a", num_frames=3, include_masks=False)

    # Missing prompt and missing masks/000000.png
    with pytest.raises(ValueError):
        run_offline._resolve_model_free_prompt(str(seq), "000000.png")

    # Multiple prompt sources rejected
    with pytest.raises(ValueError):
        run_offline._resolve_model_free_prompt(
            str(seq),
            "000000.png",
            prompt_bbox="1,1,20,20",
            prompt_points="10,10,1",
        )

    # Nonexistent mask_path
    with pytest.raises(FileNotFoundError):
        run_offline._resolve_model_free_prompt(
            str(seq),
            "000000.png",
            mask_path=str(tmp_path / "nope.png"),
        )

    # Empty mask_path
    empty_mask = tmp_path / "empty.png"
    cv2.imwrite(str(empty_mask), np.zeros((48, 64), dtype=np.uint8))
    with pytest.raises(ValueError):
        run_offline._resolve_model_free_prompt(
            str(seq),
            "000000.png",
            mask_path=str(empty_mask),
        )

    # Out-of-bounds / partially-OOB bbox (while preserving valid tight edge x2==w, y2==h)
    spec_tight, _ = run_offline._resolve_model_free_prompt(
        str(seq),
        "000000.png",
        prompt_bbox="0,0,64,48",
        image_shape=(48, 64),
    )
    assert spec_tight.bbox_xyxy == (0.0, 0.0, 64.0, 48.0)
    spec_tight_obj, _ = run_offline._resolve_model_free_prompt(
        str(seq),
        "000000.png",
        prompt=PromptSpec(mode="bbox", bbox_xyxy=(0.0, 0.0, 64.0, 48.0)),
        image_shape=(48, 64),
    )
    assert spec_tight_obj.bbox_xyxy == (0.0, 0.0, 64.0, 48.0)

    for bad_bbox in ("100,100,200,200", "-10,-10,50,50", "10,10,70,40", "10,10,64,49"):
        with pytest.raises(ValueError):
            run_offline._resolve_model_free_prompt(
                str(seq),
                "000000.png",
                prompt_bbox=bad_bbox,
                image_shape=(48, 64),
            )
    for bad_xyxy in ((10, 10, 70, 40), (-1, 10, 40, 40), (10, 10, 64, 49)):
        with pytest.raises(ValueError):
            run_offline._resolve_model_free_prompt(
                str(seq),
                "000000.png",
                prompt=PromptSpec(mode="bbox", bbox_xyxy=bad_xyxy),
                image_shape=(48, 64),
            )

    # Valid and OOB/negative points (CLI string & PromptSpec)
    spec_pts, _ = run_offline._resolve_model_free_prompt(
        str(seq),
        "000000.png",
        prompt_points="63.5,47.5,1;0,0,0",
        image_shape=(48, 64),
    )
    assert spec_pts.mode == "points"

    for bad_pts in ("64,10,1", "10,48,1", "9999,9999,1", "-1,10,1", "63.9999999,10,1"):
        with pytest.raises(ValueError):
            run_offline._resolve_model_free_prompt(
                str(seq),
                "000000.png",
                prompt_points=bad_pts,
                image_shape=(48, 64),
            )
    for bad_arr in (
        np.array([[64.0, 10.0]], dtype=np.float32),
        np.array([[10.0, 48.0]], dtype=np.float32),
        np.array([[-1.0, 10.0]], dtype=np.float32),
        np.array([[63.9999999, 10.0]], dtype=np.float64),
    ):
        with pytest.raises(ValueError):
            run_offline._resolve_model_free_prompt(
                str(seq),
                "000000.png",
                prompt=PromptSpec(
                    mode="points",
                    points_xy=bad_arr,
                    point_labels=np.array([1], dtype=np.int32),
                ),
                image_shape=(48, 64),
            )

    # Fallback to masks/000000.png when present
    seq_with_mask = _make_seq_dir(tmp_path / "offline" / "obj_b", num_frames=3, include_masks=True)
    rp, rmp = run_offline._resolve_model_free_prompt(str(seq_with_mask), "000000.png")
    assert rp is None and rmp == str(seq_with_mask / "masks" / "000000.png")


def test_early_validation_never_creates_results_dir(tmp_path, monkeypatch):
    seq_mf = _make_seq_dir(tmp_path / "offline" / "mf_no_mask", num_frames=3, include_masks=False)
    res_dir = tmp_path / "results_should_not_exist"

    # Invalid mode
    with pytest.raises(ValueError):
        run_offline.pose_track(str(seq_mf), str(res_dir), 1, 1, 0.05, show_vis=False, mode="invalid")
    assert not res_dir.exists()

    # Invalid onboarding_frames / nom_steps / mesh_resolution (including float truncation & None)
    for kw in (
        {"onboarding_frames": 1},
        {"onboarding_frames": 2.5},
        {"nom_steps": 0},
        {"nom_steps": 10.5},
        {"mesh_resolution": 0.0},
        {"mesh_resolution": None},
    ):
        with pytest.raises(ValueError):
            run_offline.pose_track(
                str(seq_mf), str(res_dir), 1, 1, 0.05, show_vis=False,
                mode="model-free", prompt_bbox="5,5,20,20", **kw,
            )
        assert not res_dir.exists()

    # OOB / negative prompt_points, PromptSpec(points), and prompt_bbox never create results_dir
    for bad_kw in (
        {"prompt_points": "9999,9999,1"},
        {"prompt_points": "64,48,1"},
        {"prompt": PromptSpec(mode="points", points_xy=np.array([[9999.0, 10.0]], dtype=np.float32), point_labels=np.array([1], dtype=np.int32))},
        {"prompt_bbox": "-10,-10,50,50"},
        {"prompt_bbox": "10,10,999,999"},
    ):
        with pytest.raises(ValueError):
            run_offline.pose_track(
                str(seq_mf), str(res_dir), 1, 1, 0.05, show_vis=False,
                mode="model-free", **bad_kw,
            )
        assert not res_dir.exists()

    # Too few frames for model-free
    seq_1f = _make_seq_dir(tmp_path / "offline" / "mf_1f", num_frames=1, include_masks=True)
    with pytest.raises(ValueError):
        run_offline.pose_track(str(seq_1f), str(res_dir), 1, 1, 0.05, show_vis=False, mode="model-free")
    assert not res_dir.exists()

    # Missing prompt and missing mask
    with pytest.raises(ValueError):
        run_offline.pose_track(str(seq_mf), str(res_dir), 1, 1, 0.05, show_vis=False, mode="model-free")
    assert not res_dir.exists()

    # Missing mesh in model-based mode
    with pytest.raises(FileNotFoundError):
        run_offline.pose_track(str(seq_mf), str(res_dir), 1, 1, 0.05, show_vis=False, mode="model-based")
    assert not res_dir.exists()

    # Multi-object early validation
    _make_seq_dir(tmp_path / "offline" / "obj_a", num_frames=3, include_masks=False)
    _make_seq_dir(tmp_path / "offline" / "obj_b", num_frames=3, include_masks=False)
    monkeypatch.setattr(run_offline_multi, "src_path", str(tmp_path))

    with pytest.raises(ValueError):
        run_offline_multi.pose_track(["obj_a", "obj_b"], 1, 1, 0.05, show_vis=False, mode="bad")
    assert not (tmp_path / "results").exists()

    for bad_multi_kw in (
        {"prompt_bboxes": "5,5,20,20"},
        {"prompt_bboxes": "-10,-10,50,50;5,5,20,20"},
        {"prompt_points_list": "9999,9999,1|10,10,1"},
        {"prompts": [
            PromptSpec(mode="points", points_xy=np.array([[9999.0, 10.0]], dtype=np.float32), point_labels=np.array([1], dtype=np.int32)),
            PromptSpec(mode="bbox", bbox_xyxy=(5, 5, 20, 20)),
        ]},
        {"prompt_bboxes": "5,5,20,20;25,5,40,20", "onboarding_frames": 2.5},
        {"prompt_bboxes": "5,5,20,20;25,5,40,20", "nom_steps": 10.5},
        {"prompt_bboxes": "5,5,20,20;25,5,40,20", "mesh_resolution": None},
    ):
        with pytest.raises(ValueError):
            run_offline_multi.pose_track(
                ["obj_a", "obj_b"], 1, 1, 0.05, show_vis=False,
                mode="model-free", **bad_multi_kw,
            )
        assert not (tmp_path / "results").exists()

    with pytest.raises(FileNotFoundError):
        run_offline_multi.pose_track(["obj_a", "obj_b"], 1, 1, 0.05, show_vis=False, mode="model-based")
    assert not (tmp_path / "results").exists()


# -----------------------------------------------------------------------------
# 3. CPU Mocked End-to-End Integration Tests
# -----------------------------------------------------------------------------


def _install_offline_mocks(monkeypatch, *, lose_on_frame: int | None = None):
    import FoundationPose.datareader as fp_dr
    import FoundationPose.estimater as fp_est
    import multi_tracker

    events: list[str] = []
    captured: dict = {"redetect_calls": [], "recon_calls": [], "seg_prompts": []}

    class _FakeSeg:
        def __init__(self, *a, **kw):
            events.append("seg_init")

        def segment(self, rgb, prompt):
            events.append("seg_segment")
            captured["seg_prompts"].append(prompt)
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[12:36, 10:34] = 255
            return m

        def cleanup(self):
            events.append("seg_cleanup")

    def _fake_prop(rgbs, init_mask, **kw):
        events.append("propagate_masks_cutie")
        assert init_mask.dtype == np.uint8
        assert set(np.unique(init_mask).tolist()).issubset({0, 255})
        return [init_mask.copy() for _ in rgbs]

    def _fake_recon(rgbs, depths, masks, K, cam_in_obs=None, cfg=None):
        events.append("reconstruct_object_mesh")
        assert all(d.dtype == np.float32 for d in depths)
        assert float(np.median(depths[0])) == pytest.approx(0.6, abs=0.05)
        mesh = trimesh.creation.box(extents=[0.08, 0.12, 0.06])
        mesh_path = None
        if cfg is not None and cfg.save_dir is not None:
            Path(cfg.save_dir).mkdir(parents=True, exist_ok=True)
            mesh_path = Path(cfg.save_dir) / "model.obj"
            mesh.export(str(mesh_path))
        captured["recon_calls"].append({"n_frames": len(rgbs), "cfg": cfg, "mesh": mesh})
        n = len(rgbs)
        return ReconstructionResult(
            mesh=mesh,
            mesh_path=mesh_path,
            cam_in_obs=np.tile(np.eye(4), (n, 1, 1)),
            keyframe_indices=list(range(n)),
            metrics={"n_verts": len(mesh.vertices)},
        )

    class _FakeObjectTrack:
        def __init__(self, name, mesh, scorer, refiner, glctx, kf_scale, debug_dir, symmetry_tfs=None, continuous_axes=None):
            events.append(f"object_track_init:{name}")
            captured.setdefault("track_inits", []).append({
                "name": name,
                "symmetry_tfs": symmetry_tfs,
                "continuous_axes": continuous_axes,
            })
            self.name = name
            self.mesh = mesh
            self.fail_count = 0

        def register(self, color, depth, cam_K, mask, est_refine_iter):
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = [0.0, 0.0, 0.6]
            return T

        def track(self, color, depth, cam_K, bbox_2d, track_refine_iter, frame_id, obj_mask=None, est_refine_iter=10):
            if lose_on_frame is not None and int(frame_id) == lose_on_frame:
                self.fail_count = 2
                return None
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = [0.0, 0.0, 0.6]
            return T

        def reregister(self, color, depth, cam_K, mask, est_refine_iter):
            self.fail_count = 0
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = [0.0, 0.0, 0.61]
            return T

        def draw(self, K, img, pose):
            return img

    class _FakeReDetector:
        def detect(self, color, target_ids, meshes_by_id, cam_K=None):
            captured["redetect_calls"].append((list(target_ids), dict(meshes_by_id)))
            h, w = color.shape[:2]
            out = {}
            for tid in target_ids:
                m = np.zeros((h, w), dtype=bool)
                m[12:36, 10:34] = True
                out[tid] = m
            return out

    import model_free.reconstructor as mf_rec
    import model_free.segmentor as mf_seg

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _FakeSeg)
    monkeypatch.setattr(mf_seg, "propagate_masks_cutie", _fake_prop)
    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _fake_recon)
    monkeypatch.setattr(fp_dr, "YcbineoatReader", _DummyReader)
    monkeypatch.setattr(fp_est, "ScorePredictor", lambda *a, **kw: object())
    monkeypatch.setattr(fp_est, "PoseRefinePredictor", lambda *a, **kw: object())
    monkeypatch.setattr(fp_est, "dr", SimpleNamespace(RasterizeCudaContext=lambda: object()))
    monkeypatch.setattr(run_offline, "Cutie", _DummyCutie)
    monkeypatch.setattr(run_offline, "ObjectTrack", _FakeObjectTrack)
    monkeypatch.setattr(run_offline_multi, "ScorePredictor", fp_est.ScorePredictor)
    monkeypatch.setattr(run_offline_multi, "PoseRefinePredictor", fp_est.PoseRefinePredictor)
    monkeypatch.setattr(run_offline_multi, "dr", fp_est.dr)
    monkeypatch.setattr(run_offline_multi, "Cutie", _DummyCutie)
    monkeypatch.setattr(run_offline_multi, "ObjectTrack", _FakeObjectTrack)
    monkeypatch.setattr(multi_tracker, "FoundationPose", object)

    return events, captured, _FakeReDetector()


def test_run_offline_cpu_mocked_bbox_points_and_redetection(tmp_path, monkeypatch):
    seq = _make_seq_dir(tmp_path / "offline" / "obj_a", num_frames=5, include_mesh=False, include_masks=False)
    res_bbox = tmp_path / "results" / "obj_a_bbox"
    events, captured, redet = _install_offline_mocks(monkeypatch, lose_on_frame=2)

    run_offline.pose_track(
        video_dir=str(seq),
        results_dir=str(res_bbox),
        est_refine_iter=1,
        track_refine_iter=1,
        kf_measurement_noise_scale=0.05,
        show_vis=False,
        redetector=redet,
        mode="model-free",
        prompt_bbox="10,12,34,36",
        onboarding_frames=3,
        nom_steps=40,
        mesh_resolution=0.008,
    )

    # Verify sequential VRAM isolation order: SAM2 cleanup BEFORE Cutie propagation & NOM & ObjectTrack
    assert events.index("seg_cleanup") < events.index("propagate_masks_cutie")
    assert events.index("propagate_masks_cutie") < events.index("reconstruct_object_mesh")
    assert events.index("reconstruct_object_mesh") < events.index("object_track_init:obj_a")

    assert captured["recon_calls"][0]["n_frames"] == 3
    cfg = captured["recon_calls"][0]["cfg"]
    assert cfg.max_onboarding_frames == 3 and cfg.n_step == 40 and cfg.mesh_resolution == pytest.approx(0.008)

    # Redetector received the reconstructed mesh on frame 2 recovery
    assert len(captured["redetect_calls"]) == 1
    assert captured["redetect_calls"][0][0] == [1]
    assert captured["redetect_calls"][0][1][1] is captured["recon_calls"][0]["mesh"]

    assert (res_bbox / "reconstructed_model" / "model.obj").is_file()
    poses = np.load(res_bbox / "pose.npy")
    assert poses.shape == (5, 4, 4) and not np.isnan(poses).any()
    assert len(list((res_bbox / "ob_in_cam").glob("*.txt"))) == 5
    assert len(list((res_bbox / "pose_visualization").glob("*.png"))) == 5

    # Also verify points prompt
    res_pts = tmp_path / "results" / "obj_a_pts"
    events2, captured2, _ = _install_offline_mocks(monkeypatch)
    run_offline.pose_track(
        video_dir=str(seq),
        results_dir=str(res_pts),
        est_refine_iter=1,
        track_refine_iter=1,
        kf_measurement_noise_scale=0.05,
        show_vis=False,
        mode="model-free",
        prompt_points="20,24,1;4,4,0",
        onboarding_frames=4,
    )
    assert captured2["seg_prompts"][0].mode == "points"
    assert (res_pts / "reconstructed_model" / "model.obj").is_file()


def test_run_offline_cpu_mocked_mask_fallback_and_no_save_mesh(tmp_path, monkeypatch):
    seq = _make_seq_dir(tmp_path / "offline" / "obj_mask", num_frames=4, include_mesh=False, include_masks=True)
    res_dir = tmp_path / "results" / "obj_mask"
    events, captured, _ = _install_offline_mocks(monkeypatch)

    run_offline.pose_track(
        video_dir=str(seq),
        results_dir=str(res_dir),
        est_refine_iter=1,
        track_refine_iter=1,
        kf_measurement_noise_scale=0.05,
        show_vis=False,
        mode="model-free",
        save_reconstructed_mesh=False,
    )
    assert "seg_init" not in events  # Mask fallback skips loading SAM2 weights
    assert "propagate_masks_cutie" in events and "reconstruct_object_mesh" in events
    assert captured["recon_calls"][0]["cfg"].save_dir is None
    assert not (res_dir / "reconstructed_model").exists()
    assert np.load(res_dir / "pose.npy").shape == (4, 4, 4)


def test_run_offline_model_based_never_invokes_model_free(tmp_path, monkeypatch):
    seq = _make_seq_dir(tmp_path / "offline" / "obj_mb", num_frames=4, include_mesh=True, include_masks=True)
    res_dir = tmp_path / "results" / "obj_mb"
    events, captured, _ = _install_offline_mocks(monkeypatch)

    run_offline.pose_track(
        video_dir=str(seq),
        results_dir=str(res_dir),
        est_refine_iter=1,
        track_refine_iter=1,
        kf_measurement_noise_scale=0.05,
        show_vis=False,
        mode="model-based",
    )
    assert "seg_init" not in events
    assert "propagate_masks_cutie" not in events
    assert "reconstruct_object_mesh" not in events
    assert not (res_dir / "reconstructed_model").exists()
    assert np.load(res_dir / "pose.npy").shape == (4, 4, 4)


def test_run_offline_multi_cpu_mocked_model_free_and_model_based(tmp_path, monkeypatch):
    _make_seq_dir(
        tmp_path / "offline" / "obj_1", num_frames=4, include_mesh=False, include_masks=False, mask_box=(10, 12, 34, 36)
    )
    _make_seq_dir(
        tmp_path / "offline" / "obj_2", num_frames=4, include_mesh=False, include_masks=True, mask_box=(36, 14, 56, 38)
    )
    monkeypatch.setattr(run_offline_multi, "src_path", str(tmp_path))
    events, captured, redet = _install_offline_mocks(monkeypatch, lose_on_frame=2)

    run_offline_multi.pose_track(
        ["obj_1", "obj_2"],
        est_refine_iter=1,
        track_refine_iter=1,
        kf_scale=0.05,
        show_vis=False,
        redetector=redet,
        mode="model-free",
        prompt_bboxes="10,12,34,36;",  # obj_1 via bbox, obj_2 via masks/000000.png fallback
        onboarding_frames=3,
        nom_steps=30,
    )

    assert len(captured["recon_calls"]) == 2
    assert events.count("seg_init") == 1 and events.count("seg_cleanup") == 1
    assert len(captured["redetect_calls"]) == 1
    lost_ids, meshes_by_id = captured["redetect_calls"][0]
    assert lost_ids == [1, 2]
    assert meshes_by_id[1] is captured["recon_calls"][0]["mesh"]
    assert meshes_by_id[2] is captured["recon_calls"][1]["mesh"]

    for tc in ("obj_1", "obj_2"):
        res_dir = tmp_path / "results" / tc
        assert (res_dir / "reconstructed_model" / "model.obj").is_file()
        poses = np.load(res_dir / "pose.npy")
        assert poses.shape == (4, 4, 4) and not np.isnan(poses).any()
        assert len(list((res_dir / "ob_in_cam").glob("*.txt"))) == 4

    # Also verify model-based mode does not invoke model_free
    shutil.rmtree(tmp_path / "results")
    _make_seq_dir(
        tmp_path / "offline" / "obj_1", num_frames=4, include_mesh=True, include_masks=True, mask_box=(10, 12, 34, 36)
    )
    _make_seq_dir(
        tmp_path / "offline" / "obj_2", num_frames=4, include_mesh=True, include_masks=True, mask_box=(36, 14, 56, 38)
    )
    events_mb, captured_mb, _ = _install_offline_mocks(monkeypatch)
    run_offline_multi.pose_track(
        ["obj_1", "obj_2"],
        est_refine_iter=1,
        track_refine_iter=1,
        kf_scale=0.05,
        show_vis=False,
        mode="model-based",
    )
    assert "seg_init" not in events_mb
    assert len(captured_mb["recon_calls"]) == 0
    for tc in ("obj_1", "obj_2"):
        res_dir = tmp_path / "results" / tc
        assert not (res_dir / "reconstructed_model").exists()
        assert np.load(res_dir / "pose.npy").shape == (4, 4, 4)


def test_sam2_or_nom_failure_leaves_no_results_dir(tmp_path, monkeypatch):
    import model_free.reconstructor as mf_rec
    import model_free.segmentor as mf_seg

    real_reconstruct_object_mesh = mf_rec.reconstruct_object_mesh
    seq = _make_seq_dir(tmp_path / "offline" / "fail_obj", num_frames=4, include_mesh=False, include_masks=False)
    res_dir = tmp_path / "results" / "fail_obj"

    # 1. SAM2 returns all-zero mask -> RuntimeError & zero results dir
    _install_offline_mocks(monkeypatch)

    class _ZeroSeg:
        def __init__(self, *a, **kw):
            pass

        def segment(self, rgb, prompt):
            return np.zeros(rgb.shape[:2], dtype=np.uint8)

        def cleanup(self):
            pass

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _ZeroSeg)
    with pytest.raises(RuntimeError, match="分割掩码为空"):
        run_offline.pose_track(
            str(seq), str(res_dir), 1, 1, 0.05, show_vis=False,
            mode="model-free", prompt_bbox="10,12,34,36", onboarding_frames=3,
        )
    assert not res_dir.exists()
    assert not (tmp_path / "results").exists()

    # 2. Mocked reconstruct_object_mesh creates save_dir before raising -> cleaned up
    _install_offline_mocks(monkeypatch)

    def _fail_recon_after_mkdir(rgbs, depths, masks, K, cam_in_obs=None, cfg=None):
        if cfg is not None and cfg.save_dir is not None:
            Path(cfg.save_dir).mkdir(parents=True, exist_ok=True)
        raise RuntimeError("nom failed")

    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _fail_recon_after_mkdir)
    with pytest.raises(RuntimeError, match="nom failed"):
        run_offline.pose_track(
            str(seq), str(res_dir), 1, 1, 0.05, show_vis=False,
            mode="model-free", prompt_bbox="10,12,34,36", onboarding_frames=3,
        )
    assert not res_dir.exists()
    assert not (tmp_path / "results").exists()

    # 3. Real reconstruct_object_mesh with mocked bundlesdf.run_nerf raising -> cleaned up
    import bundlesdf.run_nerf as bundlesdf_run_nerf

    _install_offline_mocks(monkeypatch)
    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", real_reconstruct_object_mesh)
    monkeypatch.setattr(
        mf_rec,
        "estimate_onboarding_poses",
        lambda rgbs, depths, masks, K, cfg=None, cancel_event=None: (
            list(range(len(rgbs))),
            np.tile(np.eye(4, dtype=np.float64), (len(rgbs), 1, 1)),
            {},
        ),
    )
    monkeypatch.setattr(
        bundlesdf_run_nerf,
        "run_neural_object_field",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("nom nerf failed")),
    )
    with pytest.raises(RuntimeError, match="nom nerf failed"):
        run_offline.pose_track(
            str(seq), str(res_dir), 1, 1, 0.05, show_vis=False,
            mode="model-free", prompt_bbox="10,12,34,36", onboarding_frames=3, nom_steps=10,
            recon_method="bundlesdf",
        )
    assert not res_dir.exists()
    assert not (tmp_path / "results").exists()

    # 4. Multi-object: object 1 succeeds then object 2 NOM fails -> all newly created dirs cleaned up
    _make_seq_dir(
        tmp_path / "offline" / "m_obj_1", num_frames=4, include_mesh=False, include_masks=False, mask_box=(10, 12, 34, 36)
    )
    _make_seq_dir(
        tmp_path / "offline" / "m_obj_2", num_frames=4, include_mesh=False, include_masks=False, mask_box=(36, 14, 56, 38)
    )
    monkeypatch.setattr(run_offline_multi, "src_path", str(tmp_path))
    _install_offline_mocks(monkeypatch)

    class _BBoxAwareSeg:
        def __init__(self, *a, **kw):
            pass

        def segment(self, rgb, prompt):
            x1, y1, x2, y2 = [int(round(v)) for v in prompt.bbox_xyxy]
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[y1:y2, x1:x2] = 255
            return m

        def cleanup(self):
            pass

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _BBoxAwareSeg)
    call_idx = {"n": 0}

    def _fail_second_recon(rgbs, depths, masks, K, cam_in_obs=None, cfg=None):
        call_idx["n"] += 1
        if cfg is not None and cfg.save_dir is not None:
            Path(cfg.save_dir).mkdir(parents=True, exist_ok=True)
        if call_idx["n"] == 2:
            raise RuntimeError("nom failed on obj 2")
        mesh = trimesh.creation.box(extents=[0.08, 0.12, 0.06])
        mesh_path = Path(cfg.save_dir) / "model.obj"
        mesh.export(str(mesh_path))
        return ReconstructionResult(
            mesh=mesh,
            mesh_path=mesh_path,
            cam_in_obs=np.tile(np.eye(4), (len(rgbs), 1, 1)),
            keyframe_indices=list(range(len(rgbs))),
            metrics={"n_verts": len(mesh.vertices)},
        )

    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _fail_second_recon)
    with pytest.raises(RuntimeError, match="nom failed on obj 2"):
        run_offline_multi.pose_track(
            ["m_obj_1", "m_obj_2"], 1, 1, 0.05, show_vis=False,
            mode="model-free", prompt_bboxes="10,12,34,36;36,14,56,38", onboarding_frames=3,
        )
    assert not (tmp_path / "results" / "m_obj_1").exists()
    assert not (tmp_path / "results" / "m_obj_2").exists()
    assert not (tmp_path / "results").exists()


def test_run_offline_multi_prompt_resolver_import_fallback(tmp_path, monkeypatch):
    import builtins

    _make_seq_dir(tmp_path / "offline" / "fb_a", num_frames=3, include_masks=False)
    _make_seq_dir(tmp_path / "offline" / "fb_b", num_frames=3, include_masks=False)
    monkeypatch.setattr(run_offline_multi, "src_path", str(tmp_path))

    real_import = builtins.__import__

    def _block_bare_run_offline(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "run_offline":
            exc = ModuleNotFoundError("No module named 'run_offline'")
            exc.name = "run_offline"
            raise exc
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _block_bare_run_offline)
    with pytest.raises(ValueError, match="超出图像边界"):
        run_offline_multi.pose_track(
            ["fb_a", "fb_b"], 1, 1, 0.05, show_vis=False,
            mode="model-free", prompt_points_list="9999,9999,1|10,10,1",
        )
    assert not (tmp_path / "results").exists()


def test_run_offline_model_free_symmetry_forwarding_and_warning(tmp_path, monkeypatch, caplog):
    seq = _make_seq_dir(tmp_path / "offline" / "sym_obj", num_frames=4, include_mesh=False, include_masks=False)
    sym_file = tmp_path / "sym.json"
    sym_file.write_text(json.dumps({"symmetries_continuous": [{"axis": [0, 1, 0], "offset": [0, 0, 0]}]}))
    res_dir = tmp_path / "results" / "sym_obj"

    _, captured, _ = _install_offline_mocks(monkeypatch)
    with caplog.at_level("WARNING"):
        run_offline.pose_track(
            video_dir=str(seq),
            results_dir=str(res_dir),
            est_refine_iter=1,
            track_refine_iter=1,
            kf_measurement_noise_scale=0.05,
            show_vis=False,
            symmetry_file=str(sym_file),
            mode="model-free",
            prompt_bbox="10,12,34,36",
            onboarding_frames=3,
            nom_steps=20,
        )

    assert len(captured["track_inits"]) == 1
    ti = captured["track_inits"][0]
    assert ti["symmetry_tfs"] is not None and ti["symmetry_tfs"].shape == (73, 4, 4)
    assert np.allclose(ti["continuous_axes"], [[0.0, 1.0, 0.0]])
    assert any("NOM 重建模型的局部坐标系" in rec.message for rec in caplog.records)


def test_run_offline_model_free_video_export_compatibility(tmp_path, monkeypatch):
    import run_offline_video

    seq = _make_seq_dir(tmp_path / "offline" / "vid_obj", num_frames=4, include_mesh=False, include_masks=False)
    res_dir = tmp_path / "results" / "vid_obj"
    _install_offline_mocks(monkeypatch)

    run_offline.pose_track(
        video_dir=str(seq),
        results_dir=str(res_dir),
        est_refine_iter=1,
        track_refine_iter=1,
        kf_measurement_noise_scale=0.05,
        show_vis=False,
        mode="model-free",
        prompt_bbox="10,12,34,36",
        onboarding_frames=3,
        nom_steps=20,
    )

    out_mp4 = res_dir / "pose_vis.mp4"
    saved = run_offline_video.images_to_video(str(res_dir / "pose_visualization"), str(out_mp4), fps=10)
    assert saved == str(out_mp4)
    assert out_mp4.is_file() and out_mp4.stat().st_size > 0
    cap = cv2.VideoCapture(str(out_mp4))
    assert cap.isOpened()
    frames = []
    while True:
        ok, frm = cap.read()
        if not ok:
            break
        frames.append(frm)
    cap.release()
    assert len(frames) == 4
    assert frames[0].shape == (48, 64, 3)


@pytest.mark.parametrize(
    "import_stmt",
    [
        "from src.run_offline import pose_track",
        "from src.run_offline_multi import pose_track",
    ],
)
def test_package_import_without_src_on_sys_path_and_lazy_imports(import_stmt):
    code = f"""
import os, sys
src_dir = os.path.abspath("src")
sys.path = [p for p in sys.path if os.path.abspath(p or ".") != src_dir]
assert all(os.path.abspath(p or ".") != src_dir for p in sys.path)
{import_stmt}
assert callable(pose_track)
for forbidden in ("model_free", "sam2", "cnosv2", "dinov3"):
    assert forbidden not in sys.modules, f"{{forbidden}} imported eagerly"
print("SUBPROCESS_IMPORT_OK")
"""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYOPENGL_PLATFORM"] = "egl"
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "SUBPROCESS_IMPORT_OK" in proc.stdout


def test_dual_import_src_model_free_prompt_spec_accepted(tmp_path, monkeypatch):
    from src.model_free.types import PromptSpec as SrcPromptSpec

    assert SrcPromptSpec is not PromptSpec

    seq = _make_seq_dir(tmp_path / "offline" / "dual_a", num_frames=4, include_mesh=False, include_masks=False)
    mask_2d = np.zeros((48, 64), dtype=np.uint8)
    mask_2d[12:36, 10:34] = 255

    # 1. _resolve_model_free_prompt accepts src.model_free.types.PromptSpec for bbox, points, mask
    # and normalizes to canonical model_free.types.PromptSpec.
    rp_bbox, _ = run_offline._resolve_model_free_prompt(
        str(seq),
        "000000.png",
        prompt=SrcPromptSpec(mode="bbox", bbox_xyxy=(10, 12, 34, 36)),
        image_shape=(48, 64),
    )
    assert isinstance(rp_bbox, PromptSpec)
    assert rp_bbox.bbox_xyxy == (10.0, 12.0, 34.0, 36.0)

    rp_pts, _ = run_offline._resolve_model_free_prompt(
        str(seq),
        "000000.png",
        prompt=SrcPromptSpec(
            mode="points",
            points_xy=np.array([[20.0, 24.0], [4.0, 4.0]], dtype=np.float32),
            point_labels=np.array([1, 0], dtype=np.int32),
        ),
        image_shape=(48, 64),
    )
    assert isinstance(rp_pts, PromptSpec)
    assert rp_pts.mode == "points"

    rp_mask, _ = run_offline._resolve_model_free_prompt(
        str(seq),
        "000000.png",
        prompt=SrcPromptSpec(mode="mask", mask=mask_2d),
        image_shape=(48, 64),
    )
    assert isinstance(rp_mask, PromptSpec)
    assert rp_mask.mode == "mask"

    # 2. run_offline.pose_track & run_offline_multi.pose_track accept SrcPromptSpec end-to-end
    # and pass canonical PromptSpec to Sam2PromptSegmentor.segment().
    _install_offline_mocks(monkeypatch)
    import model_free.segmentor as mf_seg

    orig_seg_cls = mf_seg.Sam2PromptSegmentor

    class _CheckingSeg(orig_seg_cls):
        def segment(self, rgb, prompt):
            assert isinstance(prompt, PromptSpec)
            return super().segment(rgb, prompt)

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _CheckingSeg)

    res_single = tmp_path / "results" / "dual_single"
    run_offline.pose_track(
        video_dir=str(seq),
        results_dir=str(res_single),
        est_refine_iter=1,
        track_refine_iter=1,
        kf_measurement_noise_scale=0.05,
        show_vis=False,
        mode="model-free",
        prompt=SrcPromptSpec(
            mode="points",
            points_xy=np.array([[20.0, 24.0]], dtype=np.float32),
            point_labels=np.array([1], dtype=np.int32),
        ),
        onboarding_frames=3,
    )
    assert (res_single / "pose.npy").is_file()

    _make_seq_dir(
        tmp_path / "offline" / "dual_m1", num_frames=4, include_mesh=False, include_masks=False, mask_box=(10, 12, 34, 36)
    )
    _make_seq_dir(
        tmp_path / "offline" / "dual_m2", num_frames=4, include_mesh=False, include_masks=False, mask_box=(36, 14, 56, 38)
    )
    monkeypatch.setattr(run_offline_multi, "src_path", str(tmp_path))
    _install_offline_mocks(monkeypatch)
    orig_seg_cls2 = mf_seg.Sam2PromptSegmentor

    class _BBoxCheckingSeg(orig_seg_cls2):
        def segment(self, rgb, prompt):
            assert isinstance(prompt, PromptSpec)
            x1, y1, x2, y2 = [int(round(v)) for v in prompt.bbox_xyxy]
            m = np.zeros(rgb.shape[:2], dtype=np.uint8)
            m[y1:y2, x1:x2] = 255
            return m

    monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _BBoxCheckingSeg)
    run_offline_multi.pose_track(
        ["dual_m1", "dual_m2"],
        est_refine_iter=1,
        track_refine_iter=1,
        kf_scale=0.05,
        show_vis=False,
        mode="model-free",
        prompts=[
            SrcPromptSpec(mode="bbox", bbox_xyxy=(10, 12, 34, 36)),
            SrcPromptSpec(mode="bbox", bbox_xyxy=(36, 14, 56, 38)),
        ],
        onboarding_frames=3,
    )
    assert (tmp_path / "results" / "dual_m1" / "pose.npy").is_file()
    assert (tmp_path / "results" / "dual_m2" / "pose.npy").is_file()


def test_nested_testcase_cleanup_on_nom_failure(tmp_path, monkeypatch):
    import model_free.reconstructor as mf_rec
    import model_free.segmentor as mf_seg

    # 1. Single-object nested results_dir without pre-existing results/
    seq = _make_seq_dir(tmp_path / "offline" / "nested" / "tc", num_frames=4, include_mesh=False, include_masks=False)
    res_dir = tmp_path / "results" / "nested" / "deep" / "tc"
    _install_offline_mocks(monkeypatch)

    def _fail_recon_mkdir(rgbs, depths, masks, K, cam_in_obs=None, cfg=None):
        if cfg is not None and cfg.save_dir is not None:
            Path(cfg.save_dir).mkdir(parents=True, exist_ok=True)
        raise RuntimeError("nested nom failed")

    monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _fail_recon_mkdir)
    with pytest.raises(RuntimeError, match="nested nom failed"):
        run_offline.pose_track(
            str(seq), str(res_dir), 1, 1, 0.05, show_vis=False,
            mode="model-free", prompt_bbox="10,12,34,36", onboarding_frames=3,
        )
    assert not (tmp_path / "results").exists()

    # 2. Single-object nested results_dir WITH pre-existing results/existing_other/
    existing_other = tmp_path / "results" / "existing_other"
    existing_other.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="nested nom failed"):
        run_offline.pose_track(
            str(seq), str(res_dir), 1, 1, 0.05, show_vis=False,
            mode="model-free", prompt_bbox="10,12,34,36", onboarding_frames=3,
        )
    assert not (tmp_path / "results" / "nested").exists()
    assert existing_other.is_dir()
    shutil.rmtree(tmp_path / "results")

    # 3. Multi-object nested testcases (with and without pre-existing results/)
    _make_seq_dir(
        tmp_path / "offline" / "nested" / "tc1", num_frames=4, include_mesh=False, include_masks=False, mask_box=(10, 12, 34, 36)
    )
    _make_seq_dir(
        tmp_path / "offline" / "nested" / "tc2", num_frames=4, include_mesh=False, include_masks=False, mask_box=(36, 14, 56, 38)
    )
    monkeypatch.setattr(run_offline_multi, "src_path", str(tmp_path))

    for precreate in (False, True):
        if precreate:
            (tmp_path / "results" / "existing_other").mkdir(parents=True, exist_ok=True)
        _install_offline_mocks(monkeypatch)

        class _BBoxSeg:
            def __init__(self, *a, **kw):
                pass

            def segment(self, rgb, prompt):
                x1, y1, x2, y2 = [int(round(v)) for v in prompt.bbox_xyxy]
                m = np.zeros(rgb.shape[:2], dtype=np.uint8)
                m[y1:y2, x1:x2] = 255
                return m

            def cleanup(self):
                pass

        monkeypatch.setattr(mf_seg, "Sam2PromptSegmentor", _BBoxSeg)
        calls = {"n": 0}

        def _fail_second(rgbs, depths, masks, K, cam_in_obs=None, cfg=None):
            calls["n"] += 1
            if cfg is not None and cfg.save_dir is not None:
                Path(cfg.save_dir).mkdir(parents=True, exist_ok=True)
            if calls["n"] == 2:
                raise RuntimeError("multi nested nom failed")
            mesh = trimesh.creation.box(extents=[0.08, 0.12, 0.06])
            mp = Path(cfg.save_dir) / "model.obj"
            mesh.export(str(mp))
            return ReconstructionResult(
                mesh=mesh,
                mesh_path=mp,
                cam_in_obs=np.tile(np.eye(4), (len(rgbs), 1, 1)),
                keyframe_indices=list(range(len(rgbs))),
                metrics={"n_verts": len(mesh.vertices)},
            )

        monkeypatch.setattr(mf_rec, "reconstruct_object_mesh", _fail_second)
        with pytest.raises(RuntimeError, match="multi nested nom failed"):
            run_offline_multi.pose_track(
                ["nested/tc1", "nested/tc2"], 1, 1, 0.05, show_vis=False,
                mode="model-free", prompt_bboxes="10,12,34,36;36,14,56,38", onboarding_frames=3,
            )
        assert not (tmp_path / "results" / "nested").exists()
        if precreate:
            assert (tmp_path / "results" / "existing_other").is_dir()
            shutil.rmtree(tmp_path / "results")
        else:
            assert not (tmp_path / "results").exists()


def test_resolve_prompt_rejects_complex_points_without_warning_and_invalid_mask_ndim(tmp_path):
    import warnings

    seq = _make_seq_dir(tmp_path / "offline" / "edge_p", num_frames=3, include_masks=False)

    # Complex / bool / object points_xy rejected without ComplexWarning
    for bad_pts in (
        np.array([[10 + 2j, 10 + 0j]], dtype=np.complex128),
        np.array([[True, False]], dtype=np.bool_),
        np.array([["10", "10"]], dtype=object),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with pytest.raises(ValueError):
                run_offline._resolve_model_free_prompt(
                    str(seq),
                    "000000.png",
                    prompt=PromptSpec(
                        mode="points",
                        points_xy=bad_pts,
                        point_labels=np.array([1], dtype=np.int32),
                    ),
                    image_shape=(48, 64),
                )
        assert not any("ComplexWarning" in w.category.__name__ for w in caught)

    # Invalid mask ndim / channel counts rejected upfront
    for bad_mask in (
        np.ones((100,), dtype=np.uint8),
        np.ones((2, 48, 64), dtype=np.uint8),
        np.ones((48, 64, 2), dtype=np.uint8),
        np.ones((2, 2, 48, 64), dtype=np.uint8),
    ):
        with pytest.raises(ValueError):
            run_offline._resolve_model_free_prompt(
                str(seq),
                "000000.png",
                prompt=PromptSpec(mode="mask", mask=bad_mask),
                image_shape=(48, 64),
            )

    # Valid 2D and 3D (H, W, 1/3/4) masks accepted
    for shape in ((48, 64), (48, 64, 1), (48, 64, 3), (48, 64, 4)):
        valid_mask = np.ones(shape, dtype=np.uint8)
        rp, rmp = run_offline._resolve_model_free_prompt(
            str(seq),
            "000000.png",
            prompt=PromptSpec(mode="mask", mask=valid_mask),
            image_shape=(48, 64),
        )
        assert rp is not None and rp.mode == "mask" and rmp is None


def test_offline_recon_pose_flags_and_single_view_guard_cpu(tmp_path, monkeypatch):
    # 1. Early validation of new params + default N=1 guard (single & multi)
    seq_3f = _make_seq_dir(tmp_path / "offline" / "flags_3f", num_frames=3, include_masks=False)
    seq_1f = _make_seq_dir(tmp_path / "offline" / "flags_1f", num_frames=1, include_masks=True)
    res_bad = tmp_path / "results" / "should_not_create"

    for bad_kw in (
        {"recon_method": "bad_method"},
        {"pose_method": "bad_pose"},
        {"onboarding_keyframes": 1},
        {"onboarding_keyframes": True},
        {"onboarding_keyframes": 2.5},
        {"allow_single_view": "yes"},
    ):
        with pytest.raises(ValueError):
            run_offline.pose_track(
                str(seq_3f), str(res_bad), 1, 1, 0.05, show_vis=False,
                mode="model-free", prompt_bbox="10,12,34,36", **bad_kw,
            )
        assert not res_bad.exists()

    # Default N==1 guard (recon_method="auto", allow_single_view=False) -> ValueError
    with pytest.raises(ValueError):
        run_offline.pose_track(
            str(seq_1f), str(res_bad), 1, 1, 0.05, show_vis=False,
            mode="model-free",
        )
    assert not res_bad.exists()

    # 2. Multi-object early validation & N==1 guard
    _make_seq_dir(tmp_path / "offline" / "m_1f_a", num_frames=1, include_masks=True, mask_box=(8, 10, 28, 30))
    _make_seq_dir(tmp_path / "offline" / "m_1f_b", num_frames=1, include_masks=True, mask_box=(34, 12, 54, 34))
    monkeypatch.setattr(run_offline_multi, "src_path", str(tmp_path))

    for bad_multi_kw in (
        {"recon_method": "bad_method"},
        {"pose_method": "bad_pose"},
        {"onboarding_keyframes": 1},
        {"allow_single_view": 1},
    ):
        with pytest.raises(ValueError):
            run_offline_multi.pose_track(
                ["m_1f_a", "m_1f_b"], 1, 1, 0.05, show_vis=False,
                mode="model-free", **bad_multi_kw,
            )
        assert not (tmp_path / "results").exists()

    with pytest.raises(ValueError):
        run_offline_multi.pose_track(
            ["m_1f_a", "m_1f_b"], 1, 1, 0.05, show_vis=False, mode="model-free"
        )
    assert not (tmp_path / "results").exists()

    # 3. Forwarding recon_method / pose_method / onboarding_keyframes on N>=2
    _, captured_mv, _ = _install_offline_mocks(monkeypatch)
    res_mv = tmp_path / "results" / "flags_3f_ok"
    run_offline.pose_track(
        str(seq_3f), str(res_mv), 1, 1, 0.05, show_vis=False,
        mode="model-free", prompt_bbox="10,12,34,36", onboarding_frames=3,
        recon_method="tsdf_nvdiffrast", pose_method="loftr_icp", onboarding_keyframes=24,
    )
    assert len(captured_mv["recon_calls"]) == 1
    cfg_mv = captured_mv["recon_calls"][0]["cfg"]
    assert cfg_mv.recon_method == "tsdf_nvdiffrast"
    assert cfg_mv.pose_method == "loftr_icp"
    assert cfg_mv.num_keyframes == 24

    # 4. Single-view overrides: allow_single_view=True and recon_method="sam3d"
    _, captured_sv1, _ = _install_offline_mocks(monkeypatch)
    res_sv1 = tmp_path / "results" / "sv_allow"
    run_offline.pose_track(
        str(seq_1f), str(res_sv1), 1, 1, 0.05, show_vis=False,
        mode="model-free", allow_single_view=True, recon_method="auto",
    )
    assert len(captured_sv1["recon_calls"]) == 1
    assert captured_sv1["recon_calls"][0]["n_frames"] == 1
    assert captured_sv1["recon_calls"][0]["cfg"].recon_method == "auto"
    assert np.load(res_sv1 / "pose.npy").shape == (1, 4, 4)

    _, captured_sv2, _ = _install_offline_mocks(monkeypatch)
    res_sv2 = tmp_path / "results" / "sv_sam3d"
    run_offline.pose_track(
        str(seq_1f), str(res_sv2), 1, 1, 0.05, show_vis=False,
        mode="model-free", recon_method="sam3d",
    )
    assert len(captured_sv2["recon_calls"]) == 1
    assert captured_sv2["recon_calls"][0]["n_frames"] == 1
    assert captured_sv2["recon_calls"][0]["cfg"].recon_method == "sam3d"
    assert np.load(res_sv2 / "pose.npy").shape == (1, 4, 4)

    # 5. Multi-object single-view override + flag forwarding
    _, captured_msv, _ = _install_offline_mocks(monkeypatch)
    monkeypatch.setattr(run_offline_multi, "src_path", str(tmp_path))
    run_offline_multi.pose_track(
        ["m_1f_a", "m_1f_b"], 1, 1, 0.05, show_vis=False,
        mode="model-free", allow_single_view=True,
        recon_method="auto", pose_method="icp_sift", onboarding_keyframes=18,
    )
    assert len(captured_msv["recon_calls"]) == 2
    for call in captured_msv["recon_calls"]:
        assert call["n_frames"] == 1
        assert call["cfg"].pose_method == "icp_sift"
        assert call["cfg"].num_keyframes == 18
    assert np.load(tmp_path / "results" / "m_1f_a" / "pose.npy").shape == (1, 4, 4)
    assert np.load(tmp_path / "results" / "m_1f_b" / "pose.npy").shape == (1, 4, 4)


# -----------------------------------------------------------------------------
# 4. GPU Smoke Tests (PP_GPU_TESTS=1)
# -----------------------------------------------------------------------------


def _stage_sandbox(tmp_path: Path) -> Path:
    for name in ("src", "FoundationPose", "Cutie", "cnosv2"):
        p = ROOT / name
        if p.exists():
            os.symlink(str(p), str(tmp_path / name))
    (tmp_path / "results").mkdir(exist_ok=True)
    return tmp_path


@GPU_SKIP
def test_gpu_run_offline_model_free_smoke(tmp_path):
    src_tc = OFFLINE_DIR / "teabox_D435"
    if not src_tc.is_dir():
        pytest.skip("offline/teabox_D435 missing")

    sb = _stage_sandbox(tmp_path)
    dst = sb / "offline" / "teabox_D435"
    num_frames = 16
    for sub in ("rgb", "depth"):
        (dst / sub).mkdir(parents=True)
        for fn in sorted(os.listdir(src_tc / sub))[:num_frames]:
            os.symlink(str(src_tc / sub / fn), str(dst / sub / fn))
    shutil.copy(str(src_tc / "cam_K.txt"), str(dst / "cam_K.txt"))
    shutil.copy(str(src_tc / "depth_scale.txt"), str(dst / "depth_scale.txt"))

    proc = subprocess.run(
        [
            sys.executable,
            str(sb / "src" / "run_offline.py"),
            "--testcase", "teabox_D435",
            "--mode", "model-free",
            "--prompt_bbox", "180,267,299,451",
            "--onboarding_frames", "16",
            "--nom_steps", "80",
            "--est_refine_iter", "3",
            "--track_refine_iter", "2",
            "--no_vis",
        ],
        cwd=str(sb),
        env={**os.environ, "PYOPENGL_PLATFORM": "egl"},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-3000:]}"
    res_dir = sb / "results" / "teabox_D435"
    obj_path = res_dir / "reconstructed_model" / "model.obj"
    assert obj_path.is_file() and obj_path.stat().st_size > 0
    poses = np.load(res_dir / "pose.npy")
    assert poses.shape == (num_frames, 4, 4)
    assert int(np.isfinite(poses).all(axis=(1, 2)).sum()) >= 12


@GPU_SKIP
def test_gpu_run_offline_multi_model_free_smoke(tmp_path):
    if not YCBV_000048_DIR.is_dir():
        pytest.skip("datasets/ycbv/test/000048 missing")

    sb = _stage_sandbox(tmp_path)
    num_frames = 16
    rgb_files = sorted((YCBV_000048_DIR / "rgb").glob("*.png"))[:num_frames]
    depth_files = sorted((YCBV_000048_DIR / "depth").glob("*.png"))[:num_frames]
    scene_cam = json.loads((YCBV_000048_DIR / "scene_camera.json").read_text())
    first_id = str(int(rgb_files[0].stem))
    K = np.asarray(scene_cam[first_id]["cam_K"], dtype=np.float64).reshape(3, 3)
    depth_scale = float(scene_cam[first_id]["depth_scale"]) * 1e-3

    for tc in ("ycbv48_obj1", "ycbv48_obj6"):
        dst = sb / "offline" / tc
        (dst / "rgb").mkdir(parents=True)
        (dst / "depth").mkdir(parents=True)
        for k, (rf, df) in enumerate(zip(rgb_files, depth_files)):
            os.symlink(str(rf), str(dst / "rgb" / f"{k:06d}.png"))
            os.symlink(str(df), str(dst / "depth" / f"{k:06d}.png"))
        np.savetxt(str(dst / "cam_K.txt"), K)
        np.savetxt(str(dst / "depth_scale.txt"), [depth_scale])

    proc = subprocess.run(
        [
            sys.executable,
            str(sb / "src" / "run_offline_multi.py"),
            "--testcases", "ycbv48_obj1,ycbv48_obj6",
            "--mode", "model-free",
            "--prompt_bboxes", "206,126,338,320;282,280,394,353",
            "--onboarding_frames", "16",
            "--nom_steps", "60",
            "--est_refine_iter", "3",
            "--track_refine_iter", "2",
            "--no_vis",
        ],
        cwd=str(sb),
        env={**os.environ, "PYOPENGL_PLATFORM": "egl"},
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-3000:]}"
    for tc in ("ycbv48_obj1", "ycbv48_obj6"):
        res_dir = sb / "results" / tc
        obj_path = res_dir / "reconstructed_model" / "model.obj"
        assert obj_path.is_file() and obj_path.stat().st_size > 0
        poses = np.load(res_dir / "pose.npy")
        assert poses.shape == (num_frames, 4, 4)
        assert int(np.isfinite(poses).all(axis=(1, 2)).sum()) >= 12
