"""Unit and GPU tests for src/model_free (types, Sam2PromptSegmentor, propagate_masks_cutie) and check_sequence_dir."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import types as pytypes
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _compute_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = np.asarray(mask_a) > 0
    b = np.asarray(mask_b) > 0
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 1.0
    inter = int(np.logical_and(a, b).sum())
    return inter / float(union)


# =============================================================================
# 1. Types, Exports & Lazy Import Boundary (CPU)
# =============================================================================


def test_model_free_exports_and_defaults():
    import model_free
    from model_free import (
        OnboardingConfig,
        PromptSpec,
        ReconstructionResult,
        Sam2PromptSegmentor,
        propagate_masks_cutie,
    )

    cfg = OnboardingConfig()
    assert cfg.max_onboarding_frames == 60
    assert cfg.sample_stride == 1
    assert cfg.num_keyframes == 36
    assert cfg.min_rot_deg == 5.0
    assert cfg.min_trans_m == 0.02
    assert cfg.min_mask_pixels == 400
    assert cfg.n_step == 800
    assert cfg.mesh_resolution == pytest.approx(0.003)
    assert cfg.save_dir is None

    prompt = PromptSpec(mode="bbox", bbox_xyxy=(1.0, 2.0, 10.0, 20.0))
    assert prompt.mode == "bbox"
    assert hasattr(ReconstructionResult, "__dataclass_fields__")
    assert Sam2PromptSegmentor is model_free.Sam2PromptSegmentor
    assert propagate_masks_cutie is model_free.propagate_masks_cutie


def test_model_free_supports_src_prefix_and_lazy_imports():
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from src.model_free import PromptSpec, OnboardingConfig, ReconstructionResult, "
        "Sam2PromptSegmentor, propagate_masks_cutie\n"
        "assert 'sam2' not in sys.modules\n"
        "assert 'hydra' not in sys.modules\n"
        "assert 'VOT' not in sys.modules\n"
        "assert 'torch' not in sys.modules\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


# =============================================================================
# 2. check_sequence_dir Compatibility & Optional Mesh/Mask Matrix (CPU)
# =============================================================================


def _make_seq_dir(base: Path, *, with_mask: bool = True, with_mesh: bool = True, n_frames: int = 2) -> Path:
    (base / "rgb").mkdir(parents=True, exist_ok=True)
    (base / "depth").mkdir(parents=True, exist_ok=True)
    for i in range(n_frames):
        name = f"{i:06d}.png"
        cv2.imwrite(str(base / "rgb" / name), np.zeros((8, 10, 3), dtype=np.uint8))
        cv2.imwrite(str(base / "depth" / name), np.full((8, 10), 1000, dtype=np.uint16))
    np.savetxt(str(base / "cam_K.txt"), np.eye(3))
    np.savetxt(str(base / "depth_scale.txt"), [0.001])
    if with_mask:
        (base / "masks").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(base / "masks" / "000000.png"), np.full((8, 10), 255, dtype=np.uint8))
    if with_mesh:
        (base / "mesh").mkdir(parents=True, exist_ok=True)
        (base / "mesh" / "mesh.obj").write_text("v 0 0 0\n", encoding="utf-8")
    return base


def test_check_sequence_dir_matrix(tmp_path: Path):
    from utils.pose_utils import check_sequence_dir

    full_seq = _make_seq_dir(tmp_path / "full", with_mask=True, with_mesh=True, n_frames=3)
    no_mesh = _make_seq_dir(tmp_path / "no_mesh", with_mask=True, with_mesh=False, n_frames=2)
    no_mask = _make_seq_dir(tmp_path / "no_mask", with_mask=False, with_mesh=True, n_frames=2)
    empty_mask_dir = _make_seq_dir(tmp_path / "empty_mask_dir", with_mask=False, with_mesh=True, n_frames=2)
    (empty_mask_dir / "masks").mkdir(parents=True, exist_ok=True)
    neither = _make_seq_dir(tmp_path / "neither", with_mask=False, with_mesh=False, n_frames=4)

    # Default require_mesh=True, require_mask=True
    ret = check_sequence_dir(str(full_seq))
    assert type(ret) is int and ret == 3
    with pytest.raises(FileNotFoundError):
        check_sequence_dir(str(no_mesh))
    with pytest.raises(FileNotFoundError):
        check_sequence_dir(str(no_mask))
    with pytest.raises(FileNotFoundError):
        check_sequence_dir(str(empty_mask_dir))
    with pytest.raises(FileNotFoundError):
        check_sequence_dir(str(neither))

    # require_mesh=False, require_mask=True
    assert check_sequence_dir(str(no_mesh), require_mesh=False, require_mask=True) == 2
    with pytest.raises(FileNotFoundError):
        check_sequence_dir(str(no_mask), require_mesh=False, require_mask=True)

    # require_mesh=True, require_mask=False
    assert check_sequence_dir(str(no_mask), require_mesh=True, require_mask=False) == 2
    assert check_sequence_dir(str(empty_mask_dir), require_mesh=True, require_mask=False) == 2
    with pytest.raises(FileNotFoundError):
        check_sequence_dir(str(no_mesh), require_mesh=True, require_mask=False)

    # require_mesh=False, require_mask=False
    assert check_sequence_dir(neither, require_mesh=False, require_mask=False) == 4

    # Core requirements (cam_K / depth_scale / depth / rgb) still enforced even when both flags False
    for missing_item in ("cam_K.txt", "depth_scale.txt", os.path.join("depth", "000000.png")):
        broken = _make_seq_dir(tmp_path / f"broken_{Path(missing_item).stem}", with_mask=False, with_mesh=False)
        (broken / missing_item).unlink()
        with pytest.raises(FileNotFoundError):
            check_sequence_dir(str(broken), require_mesh=False, require_mask=False)


# =============================================================================
# 3. Sam2PromptSegmentor Unit Tests (CPU with Mock Predictor)
# =============================================================================


class _FakeSam2Predictor:
    def __init__(self, model):
        self.model = model
        self.last_image = None
        self.predict_calls: list[dict] = []
        self.reset_calls = 0

    def set_image(self, image: np.ndarray) -> None:
        self.last_image = image.copy()

    def predict(self, **kwargs):
        self.predict_calls.append(kwargs)
        h, w = self.last_image.shape[:2]
        if kwargs.get("multimask_output"):
            masks = np.zeros((3, h, w), dtype=np.float32)
            masks[0, 0:2, 0:2] = 1.0
            masks[1, 1:5, 2:7] = 1.0  # Highest score candidate
            masks[2, :, :] = 1.0
            scores = np.array([0.2, 0.95, 0.5], dtype=np.float32)
        else:
            masks = np.zeros((1, h, w), dtype=np.float32)
            masks[0, 2:6, 3:8] = 1.0
            scores = np.array([0.9], dtype=np.float32)
        low_res = np.zeros((len(scores), 256, 256), dtype=np.float32)
        return masks, scores, low_res

    def reset_predictor(self) -> None:
        self.reset_calls += 1


def _install_fake_sam2(monkeypatch, calls_log: list | None = None):
    fake_sam2 = pytypes.ModuleType("sam2")
    fake_build = pytypes.ModuleType("sam2.build_sam")
    fake_pred_mod = pytypes.ModuleType("sam2.sam2_image_predictor")

    def fake_build_sam2(config_name, ckpt_path, device="cuda", apply_postprocessing=False):
        if calls_log is not None:
            calls_log.append((config_name, ckpt_path, device, apply_postprocessing))
        return {"device": device, "config": config_name}

    fake_build.build_sam2 = fake_build_sam2
    fake_pred_mod.SAM2ImagePredictor = _FakeSam2Predictor
    fake_sam2.build_sam = fake_build
    fake_sam2.sam2_image_predictor = fake_pred_mod

    monkeypatch.setitem(sys.modules, "sam2", fake_sam2)
    monkeypatch.setitem(sys.modules, "sam2.build_sam", fake_build)
    monkeypatch.setitem(sys.modules, "sam2.sam2_image_predictor", fake_pred_mod)


def test_sam2_segmentor_missing_checkpoint_and_cuda_fallback(tmp_path: Path, monkeypatch, caplog):
    from model_free.segmentor import Sam2PromptSegmentor

    with pytest.raises(FileNotFoundError):
        Sam2PromptSegmentor(checkpoint_path=tmp_path / "does_not_exist.pt")

    ckpt = tmp_path / "dummy.pt"
    ckpt.write_bytes(b"stub")
    build_calls: list = []
    _install_fake_sam2(monkeypatch, build_calls)

    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with caplog.at_level(logging.WARNING):
        seg = Sam2PromptSegmentor(checkpoint_path=ckpt, device="cuda")

    assert build_calls[0][2] == "cpu"
    assert seg._device == "cpu"
    assert "falling back" in caplog.text.lower()
    seg.cleanup()


def test_sam2_segmentor_validation_prompts_hydra_and_cleanup(tmp_path: Path, monkeypatch):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.version import VersionBase
    from model_free import PromptSpec, Sam2PromptSegmentor

    ckpt = tmp_path / "dummy.pt"
    ckpt.write_bytes(b"stub")
    _install_fake_sam2(monkeypatch)

    # Set up caller Hydra state before constructing Sam2PromptSegmentor
    cfg_dir = tmp_path / "caller_cfg"
    cfg_dir.mkdir()
    (cfg_dir / "app.yaml").write_text("caller_key: 42\n", encoding="utf-8")

    gh = GlobalHydra.instance()
    prev_hydra = gh.hydra if gh.is_initialized() else None
    prev_vb = VersionBase.instance().getbase()
    gh.clear()
    try:
        with initialize_config_dir(version_base="1.3", config_dir=str(cfg_dir), job_name="caller_test"):
            expected_vb = VersionBase.instance().getbase()
            seg = Sam2PromptSegmentor(checkpoint_path=ckpt, device="cpu")
            # Caller Hydra must remain intact & usable after Sam2PromptSegmentor.__init__
            assert GlobalHydra.instance().is_initialized()
            assert compose(config_name="app").caller_key == 42
            assert VersionBase.instance().getbase() == expected_vb

            rgb = np.zeros((10, 12, 3), dtype=np.uint8)

            # Image validation errors
            for bad_img in (
                np.zeros((10, 12), dtype=np.uint8),
                np.zeros((10, 12, 4), dtype=np.uint8),
                np.zeros((10, 12, 3), dtype=np.float32),
                "not_an_array",
            ):
                with pytest.raises(ValueError):
                    seg.segment(bad_img, PromptSpec(mode="bbox", bbox_xyxy=(1, 1, 5, 5)))

            # Bbox validation & clamping
            with pytest.raises(ValueError):
                seg.segment(rgb, PromptSpec(mode="bbox", bbox_xyxy=None))
            with pytest.raises(ValueError):
                seg.segment(rgb, PromptSpec(mode="bbox", bbox_xyxy=(1.0, 2.0, np.nan, 5.0)))
            with pytest.raises(ValueError):
                seg.segment(rgb, PromptSpec(mode="bbox", bbox_xyxy=(20.0, 1.0, 30.0, 5.0)))

            out_bbox = seg.segment(rgb, PromptSpec(mode="bbox", bbox_xyxy=(-5.0, 1.0, 15.0, 8.0)))
            assert out_bbox.shape == (10, 12) and out_bbox.dtype == np.uint8
            assert set(np.unique(out_bbox)).issubset({0, 255})
            assert np.allclose(seg._predictor.predict_calls[-1]["box"], [0.0, 1.0, 12.0, 8.0])
            assert seg._predictor.predict_calls[-1]["multimask_output"] is False

            # Points validation & argmax score selection
            with pytest.raises(ValueError):
                seg.segment(rgb, PromptSpec(mode="points", points_xy=np.zeros((0, 2)), point_labels=np.zeros((0,), np.int32)))
            with pytest.raises(ValueError):
                seg.segment(
                    rgb,
                    PromptSpec(
                        mode="points",
                        points_xy=np.array([[2.0, 3.0]], dtype=np.float32),
                        point_labels=np.array([0], dtype=np.int32),  # no fg point
                    ),
                )
            with pytest.raises(ValueError):
                seg.segment(
                    rgb,
                    PromptSpec(
                        mode="points",
                        points_xy=np.array([[2.0, 3.0]], dtype=np.float32),
                        point_labels=np.array([2], dtype=np.int32),
                    ),
                )

            out_pts = seg.segment(
                rgb,
                PromptSpec(
                    mode="points",
                    points_xy=np.array([[3.0, 4.0], [1.0, 1.0]], dtype=np.float32),
                    point_labels=np.array([1, 0], dtype=np.int32),
                ),
            )
            assert out_pts.shape == (10, 12) and out_pts.dtype == np.uint8
            assert out_pts[1:5, 2:7].all() and out_pts[0, 0] == 0  # index 1 (score 0.95) chosen

            # Mask validation & direct vs refined mask paths
            with pytest.raises(ValueError):
                seg.segment(rgb, PromptSpec(mode="mask", mask=np.zeros((10, 12), dtype=np.uint8)))
            with pytest.raises(ValueError):
                seg.segment(rgb, PromptSpec(mode="mask", mask=np.ones((5, 5), dtype=np.uint8)))

            in_mask = np.zeros((10, 12, 1), dtype=bool)
            in_mask[2:4, 4:7, 0] = True
            calls_before = len(seg._predictor.predict_calls)
            out_mask_direct = seg.segment(rgb, PromptSpec(mode="mask", mask=in_mask), refine_mask=False)
            assert len(seg._predictor.predict_calls) == calls_before  # No SAM2 call when refine_mask=False
            assert out_mask_direct.dtype == np.uint8
            assert np.array_equal(out_mask_direct, in_mask[:, :, 0].astype(np.uint8) * 255)

            out_mask_ref = seg.segment(rgb, PromptSpec(mode="mask", mask=in_mask), refine_mask=True)
            assert len(seg._predictor.predict_calls) == calls_before + 1
            mask_in_arg = seg._predictor.predict_calls[-1]["mask_input"]
            assert mask_in_arg.shape == (1, 256, 256) and mask_in_arg.dtype == np.float32
            assert set(np.unique(mask_in_arg)).issubset({-10.0, 10.0})
            assert out_mask_ref.shape == (10, 12) and out_mask_ref.dtype == np.uint8

            with pytest.raises(ValueError):
                seg.segment(rgb, PromptSpec(mode="invalid"))  # type: ignore[arg-type]

            # Idempotent cleanup & post-cleanup RuntimeError
            pred = seg._predictor
            seg.cleanup()
            seg.cleanup()
            assert pred.reset_calls == 1
            assert seg._predictor is None and seg._model is None
            with pytest.raises(RuntimeError):
                seg.segment(rgb, PromptSpec(mode="bbox", bbox_xyxy=(1, 1, 5, 5)))
    finally:
        cur_gh = GlobalHydra.instance()
        cur_gh.clear()
        if prev_hydra is not None:
            cur_gh.initialize(prev_hydra)
        VersionBase.instance().version_base = prev_vb


# =============================================================================
# 4. propagate_masks_cutie Unit Tests (CPU with Fake Tracker)
# =============================================================================


class _FakeCutieTracker:
    def __init__(self, *, lose_on_call: int | None = None, raise_on_call: int | None = None):
        self.init_masks: list[np.ndarray] = []
        self.track_calls = 0
        self.reset_calls = 0
        self.lose_on_call = lose_on_call
        self.raise_on_call = raise_on_call
        self.cutie_processor = object()
        self.cutie = object()

    def initialize(self, frame: np.ndarray, init_info: dict):
        self.init_masks.append(init_info["mask"].copy())

    def track_mask(self, frame: np.ndarray) -> np.ndarray:
        self.track_calls += 1
        if self.raise_on_call is not None and self.track_calls == self.raise_on_call:
            raise RuntimeError("simulated track failure")
        h, w = frame.shape[:2]
        out = np.zeros((h, w), dtype=np.uint8)
        if self.lose_on_call is not None and self.track_calls == self.lose_on_call:
            return out
        out[1:4, 2:6] = 1
        return out

    def reset(self):
        self.reset_calls += 1


def test_propagate_masks_cutie_validation_and_single_frame(monkeypatch, caplog):
    from model_free import propagate_masks_cutie

    # If Cutie were imported for invalid inputs or 1-frame fast path, fail immediately
    monkeypatch.setitem(sys.modules, "VOT", None)

    with pytest.raises(ValueError):
        propagate_masks_cutie([], np.ones((8, 10), dtype=np.uint8))

    f0 = np.zeros((8, 10, 3), dtype=np.uint8)
    f_bad_dtype = np.zeros((8, 10, 3), dtype=np.float32)
    f_bad_shape = np.zeros((8, 12, 3), dtype=np.uint8)
    m_ok = np.zeros((8, 10), dtype=np.uint8)
    m_ok[2:5, 3:6] = 255

    with pytest.raises(ValueError):
        propagate_masks_cutie([f_bad_dtype], m_ok)
    with pytest.raises(ValueError):
        propagate_masks_cutie([f0, f_bad_shape], m_ok)
    with pytest.raises(ValueError):
        propagate_masks_cutie([f0], np.zeros((8, 10), dtype=np.uint8))
    with pytest.raises(ValueError):
        propagate_masks_cutie([f0], np.ones((8, 10, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        propagate_masks_cutie([f0], np.ones((4, 5), dtype=np.uint8))

    # Single-frame fast path returns normalized {0, 255} without Cutie
    single_out = propagate_masks_cutie([f0], (m_ok > 0))
    assert len(single_out) == 1
    assert single_out[0].dtype == np.uint8 and set(np.unique(single_out[0])) == {0, 255}
    assert np.array_equal(single_out[0], m_ok)

    # 100% foreground logs warning and succeeds on single frame
    with caplog.at_level(logging.WARNING):
        full_out = propagate_masks_cutie([f0], np.full((8, 10), 255, dtype=np.uint8))
    assert "100%" in caplog.text
    assert np.all(full_out[0] == 255)


def test_propagate_masks_cutie_normalization_lost_frame_and_cleanup(caplog):
    from model_free import propagate_masks_cutie

    frames = [np.zeros((8, 10, 3), dtype=np.uint8) for _ in range(4)]

    # Test various mask encodings: bool, {0,1}, {0,255}, (H,W,1)
    base_bool = np.zeros((8, 10), dtype=bool)
    base_bool[2:5, 3:7] = True
    variants = [
        base_bool,
        base_bool.astype(np.uint8),
        base_bool.astype(np.uint8) * 255,
        (base_bool.astype(np.uint8) * 255)[:, :, None],
    ]
    for mask_in in variants:
        tracker = _FakeCutieTracker(lose_on_call=2)
        with caplog.at_level(logging.WARNING):
            out = propagate_masks_cutie(frames, mask_in, tracker=tracker, empty_cuda_cache=False)
        assert len(out) == 4
        assert tracker.reset_calls == 1
        # init_info["mask"] passed to Cutie must be strictly 2D {0, 1} uint8
        init_m = tracker.init_masks[0]
        assert init_m.shape == (8, 10) and init_m.dtype == np.uint8
        assert set(np.unique(init_m)) == {0, 1}
        # Frame 0 normalized to {0, 255}
        assert np.array_equal(out[0], base_bool.astype(np.uint8) * 255)
        # Frame 1 non-empty, frame 2 lost (all zero), frame 3 recovered
        assert np.any(out[1] == 255)
        assert np.all(out[2] == 0)
        assert np.any(out[3] == 255)
        for m in out:
            assert m.shape == (8, 10) and m.dtype == np.uint8
            assert set(np.unique(m)).issubset({0, 255})

    # Exception during track_mask must still call tracker.reset()
    failing_tracker = _FakeCutieTracker(raise_on_call=2)
    with pytest.raises(RuntimeError, match="simulated track failure"):
        propagate_masks_cutie(frames, base_bool, tracker=failing_tracker, empty_cuda_cache=False)
    assert failing_tracker.reset_calls == 1


def test_propagate_masks_cutie_hydra_isolation_with_owned_tracker(tmp_path: Path, monkeypatch):
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.version import VersionBase
    from model_free import propagate_masks_cutie

    created_trackers: list[_FakeCutieTracker] = []

    class _HydraClearingFakeCutie(_FakeCutieTracker):
        def __init__(self, cutie_seg_threshold=0.1, erosion_size=5):
            super().__init__()
            # Mimic real VOT.Cutie.__init__ clearing GlobalHydra + changing VersionBase
            GlobalHydra.instance().clear()
            cutie_cfg_dir = tmp_path / "cutie_cfg"
            cutie_cfg_dir.mkdir(exist_ok=True)
            (cutie_cfg_dir / "eval_config.yaml").write_text("cutie: true\n", encoding="utf-8")
            with initialize_config_dir(version_base="1.3.2", config_dir=str(cutie_cfg_dir), job_name="eval_config"):
                _ = compose(config_name="eval_config")
            created_trackers.append(self)

    fake_vot = pytypes.ModuleType("VOT")
    fake_vot.Cutie = _HydraClearingFakeCutie
    monkeypatch.setitem(sys.modules, "VOT", fake_vot)

    caller_cfg_dir = tmp_path / "caller_cfg"
    caller_cfg_dir.mkdir()
    (caller_cfg_dir / "caller.yaml").write_text("caller: 99\n", encoding="utf-8")

    gh = GlobalHydra.instance()
    prev_hydra = gh.hydra if gh.is_initialized() else None
    prev_vb = VersionBase.instance().getbase()
    gh.clear()
    try:
        with initialize_config_dir(version_base="1.3", config_dir=str(caller_cfg_dir), job_name="caller"):
            expected_vb = VersionBase.instance().getbase()
            frames = [np.zeros((8, 10, 3), dtype=np.uint8) for _ in range(3)]
            init_m = np.zeros((8, 10), dtype=np.uint8)
            init_m[1:4, 2:5] = 255

            out = propagate_masks_cutie(frames, init_m, empty_cuda_cache=False)
            assert len(out) == 3
            assert len(created_trackers) == 1
            assert created_trackers[0].reset_calls == 1
            assert created_trackers[0].cutie_processor is None
            assert created_trackers[0].cutie is None

            # Caller Hydra must still be intact
            assert GlobalHydra.instance().is_initialized()
            assert compose(config_name="caller").caller == 99
            assert VersionBase.instance().getbase() == expected_vb
    finally:
        cur_gh = GlobalHydra.instance()
        cur_gh.clear()
        if prev_hydra is not None:
            cur_gh.initialize(prev_hydra)
        VersionBase.instance().version_base = prev_vb


# =============================================================================
# 5. Real-Data GPU Tests (teabox_D435, gated by PP_GPU_TESTS=1)
# =============================================================================


@pytest.mark.skipif(os.environ.get("PP_GPU_TESTS") != "1", reason="Requires GPU + PP_GPU_TESTS=1")
def test_gpu_sam2_and_cutie_on_teabox_d435():
    import torch
    from hydra import compose, initialize_config_dir
    from hydra.core.global_hydra import GlobalHydra
    from hydra.version import VersionBase
    from model_free import PromptSpec, Sam2PromptSegmentor, propagate_masks_cutie

    teabox_dir = ROOT / "offline" / "teabox_D435"
    rgb0_bgr = cv2.imread(str(teabox_dir / "rgb" / "000000.png"), cv2.IMREAD_COLOR)
    assert rgb0_bgr is not None
    rgb0 = cv2.cvtColor(rgb0_bgr, cv2.COLOR_BGR2RGB)
    gt_mask = cv2.imread(str(teabox_dir / "masks" / "000000.png"), cv2.IMREAD_GRAYSCALE)
    assert gt_mask is not None

    # Set up caller Hydra state (using Cutie's config dir as a realistic caller Hydra context)
    cutie_cfg_dir = ROOT / "Cutie" / "cutie" / "config"
    gh = GlobalHydra.instance()
    prev_hydra = gh.hydra if gh.is_initialized() else None
    prev_vb = VersionBase.instance().getbase()
    gh.clear()

    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_warn = torch.is_deterministic_algorithms_warn_only_enabled()

    seg = None
    try:
        with initialize_config_dir(version_base="1.3.2", config_dir=str(cutie_cfg_dir), job_name="caller_eval"):
            expected_vb = VersionBase.instance().getbase()
            seg = Sam2PromptSegmentor()
            # Hydra isolation check: caller compose must still work after Sam2PromptSegmentor init
            assert GlobalHydra.instance().is_initialized()
            _ = compose(config_name="eval_config")
            assert VersionBase.instance().getbase() == expected_vb

            # 1) bbox prompt
            out_bbox = seg.segment(rgb0, PromptSpec(mode="bbox", bbox_xyxy=(180.0, 267.0, 299.0, 451.0)))
            assert out_bbox.shape == gt_mask.shape and out_bbox.dtype == np.uint8
            assert set(np.unique(out_bbox)).issubset({0, 255})
            assert _compute_iou(out_bbox, gt_mask) >= 0.90

            # 2) points prompt
            out_pts = seg.segment(
                rgb0,
                PromptSpec(
                    mode="points",
                    points_xy=np.array([[240.0, 320.0], [240.0, 400.0]], dtype=np.float32),
                    point_labels=np.array([1, 1], dtype=np.int32),
                ),
            )
            assert out_pts.shape == gt_mask.shape and out_pts.dtype == np.uint8
            assert set(np.unique(out_pts)).issubset({0, 255})
            assert _compute_iou(out_pts, gt_mask) >= 0.90

            # 3) mask prompt (default direct normalize -> IoU == 1.0; refine_mask=True -> IoU >= 0.90)
            out_mask = seg.segment(rgb0, PromptSpec(mode="mask", mask=gt_mask))
            assert out_mask.shape == gt_mask.shape and out_mask.dtype == np.uint8
            assert set(np.unique(out_mask)).issubset({0, 255})
            assert _compute_iou(out_mask, gt_mask) == pytest.approx(1.0)

            out_mask_refined = seg.segment(rgb0, PromptSpec(mode="mask", mask=gt_mask), refine_mask=True)
            assert out_mask_refined.shape == gt_mask.shape and out_mask_refined.dtype == np.uint8
            assert set(np.unique(out_mask_refined)).issubset({0, 255})
            assert _compute_iou(out_mask_refined, gt_mask) >= 0.90

            # 4) Determinism compatibility (strict deterministic mode active)
            torch.use_deterministic_algorithms(True, warn_only=False)
            out_det = seg.segment(rgb0, PromptSpec(mode="bbox", bbox_xyxy=(180.0, 267.0, 299.0, 451.0)))
            assert _compute_iou(out_det, gt_mask) >= 0.90
            assert torch.are_deterministic_algorithms_enabled()
            assert not torch.is_deterministic_algorithms_warn_only_enabled()

            # 5) Cleanup idempotency & post-cleanup error
            seg.cleanup()
            seg.cleanup()
            with pytest.raises(RuntimeError):
                seg.segment(rgb0, PromptSpec(mode="bbox", bbox_xyxy=(180.0, 267.0, 299.0, 451.0)))
            seg = None

            # 6) Cutie propagation across 11 frames (000000..000010) + Hydra isolation
            rgbs = []
            for idx in range(11):
                bgr = cv2.imread(str(teabox_dir / "rgb" / f"{idx:06d}.png"), cv2.IMREAD_COLOR)
                assert bgr is not None
                rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

            propagated = propagate_masks_cutie(rgbs, out_bbox)
            assert len(propagated) == 11
            assert np.array_equal(propagated[0], out_bbox)
            for idx, m in enumerate(propagated):
                assert m.shape == gt_mask.shape and m.dtype == np.uint8
                assert set(np.unique(m)).issubset({0, 255})
                assert int((m > 0).sum()) > 1000, f"Frame {idx} mask unexpectedly small/empty"

            # Caller Hydra must still survive propagate_masks_cutie
            assert GlobalHydra.instance().is_initialized()
            _ = compose(config_name="eval_config")
            assert VersionBase.instance().getbase() == expected_vb
    finally:
        if seg is not None:
            seg.cleanup()
        torch.use_deterministic_algorithms(prev_det, warn_only=prev_warn)
        cur_gh = GlobalHydra.instance()
        cur_gh.clear()
        if prev_hydra is not None:
            cur_gh.initialize(prev_hydra)
        VersionBase.instance().version_base = prev_vb
