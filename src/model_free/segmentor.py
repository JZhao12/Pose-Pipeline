"""Model-free segmentation frontend using SAM 2.1 (prompted frame-0) and Cutie (onboarding propagation)."""
from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib.util
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

from .types import PromptSpec

logger = logging.getLogger(__name__)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SAM2_REPO_DIR = _REPO_ROOT / "cnosv2" / "sam2_repo"
_SRC_DIR = _REPO_ROOT / "src"

DEFAULT_SAM2_CHECKPOINT = _SAM2_REPO_DIR / "checkpoints" / "sam2.1_hiera_large.pt"
DEFAULT_SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"


def _ensure_sam2_on_sys_path() -> None:
    if "sam2" in sys.modules:
        return
    try:
        if importlib.util.find_spec("sam2") is not None:
            return
    except ValueError:
        return
    sam2_repo = str(_SAM2_REPO_DIR)
    if _SAM2_REPO_DIR.is_dir() and sam2_repo not in sys.path:
        sys.path.insert(0, sam2_repo)


@contextlib.contextmanager
def _relaxed_determinism():
    """Temporarily relax strict deterministic mode for SAM 2.1 inference."""
    import torch

    if not hasattr(torch, "are_deterministic_algorithms_enabled"):
        yield
        return
    was_enabled = bool(torch.are_deterministic_algorithms_enabled())
    was_warn_only = bool(
        torch.is_deterministic_algorithms_warn_only_enabled()
        if hasattr(torch, "is_deterministic_algorithms_warn_only_enabled")
        else False
    )
    if was_enabled and not was_warn_only:
        torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        yield
    finally:
        if was_enabled and not was_warn_only:
            torch.use_deterministic_algorithms(True, warn_only=False)


class Sam2PromptSegmentor:
    """CAD-free SAM 2.1 image prompt segmentor supporting bbox, points, and mask prompts."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        config_name: str | None = None,
        device: str = "cuda",
        apply_postprocessing: bool = False,
    ) -> None:
        if checkpoint_path is None:
            try:
                try:
                    from config import resolve_sam2_variant
                except ImportError:
                    from src.config import resolve_sam2_variant
                res_cfg, res_ckpt = resolve_sam2_variant(
                    checkpoints_dir=str(_SAM2_REPO_DIR / "checkpoints")
                )
                ckpt = Path(res_ckpt)
                if config_name is None:
                    config_name = res_cfg
            except Exception:
                ckpt = DEFAULT_SAM2_CHECKPOINT
                if config_name is None:
                    config_name = DEFAULT_SAM2_CONFIG
        else:
            ckpt = Path(checkpoint_path)
            if config_name is None:
                config_name = DEFAULT_SAM2_CONFIG
        if not ckpt.is_file():
            raise FileNotFoundError(f"SAM 2.1 checkpoint not found: {ckpt}")

        import torch
        from hydra import initialize_config_module
        from hydra.core.global_hydra import GlobalHydra
        from hydra.version import VersionBase

        resolved_device = str(device)
        if resolved_device.startswith("cuda") and not torch.cuda.is_available():
            logger.warning(
                "CUDA is unavailable; falling back Sam2PromptSegmentor device from %s to cpu",
                resolved_device,
            )
            resolved_device = "cpu"

        def _build_local(model_cfg, checkpoint_path, device, apply_postprocessing):
            prev_gh = GlobalHydra.instance()
            prev_hydra = prev_gh.hydra if prev_gh.is_initialized() else None
            prev_ver_base = VersionBase.instance().getbase()
            try:
                _ensure_sam2_on_sys_path()
                from sam2.build_sam import build_sam2

                cur_gh = GlobalHydra.instance()
                if cur_gh.is_initialized():
                    cur_gh.clear()

                with initialize_config_module("sam2", version_base="1.2"):
                    return build_sam2(
                        model_cfg,
                        str(checkpoint_path),
                        device=device,
                        apply_postprocessing=apply_postprocessing,
                    )
            finally:
                restore_gh = GlobalHydra.instance()
                restore_gh.clear()
                if prev_hydra is not None:
                    restore_gh.initialize(prev_hydra)
                VersionBase.instance().version_base = prev_ver_base

        _ensure_sam2_on_sys_path()
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        try:
            try:
                from vram_manager import get_shared_sam2_model
            except ImportError:
                from src.vram_manager import get_shared_sam2_model
            model = get_shared_sam2_model(
                model_cfg=config_name,
                checkpoint_path=str(ckpt),
                device=resolved_device,
                apply_postprocessing=apply_postprocessing,
                loader_fn=_build_local,
            )
        except Exception:
            model = _build_local(
                config_name, str(ckpt), resolved_device, apply_postprocessing
            )

        self._model = model
        self._predictor = SAM2ImagePredictor(model)
        self._device = resolved_device
        self._preferred_device = resolved_device
        self._offloaded = False
        self._cached_image_key: tuple[tuple[int, ...], bytes] | None = None
        self._cached_predictor_ref: Any = None

    def offload_to_cpu(self) -> None:
        """临时卸载 SAM 2.1 至 CPU，腾出显存供 3D 重建使用。"""
        if getattr(self, "_offloaded", False):
            return
        predictor = getattr(self, "_predictor", None)
        if predictor is not None:
            reset_fn = getattr(predictor, "reset_predictor", None)
            if callable(reset_fn):
                reset_fn()
        model = getattr(self, "_model", None)
        if model is not None:
            try:
                model.to("cpu")
            except Exception:
                pass
        self._cached_image_key = None
        self._cached_predictor_ref = None
        self._device = "cpu"
        self._offloaded = True

    def restore_to_gpu(self, device: str | None = None) -> None:
        """将已卸载的 SAM 2.1 恢复至 GPU。"""
        import torch
        target = str(device or getattr(self, "_preferred_device", "cuda"))
        if target.startswith("cuda") and not torch.cuda.is_available():
            target = "cpu"
        model = getattr(self, "_model", None)
        if model is not None:
            try:
                model.to(target).eval()
            except Exception:
                pass
        self._device = target
        self._offloaded = False

    def _autocast_ctx(self):
        import torch

        dev = str(getattr(self, "_device", "cpu"))
        if dev.startswith("cuda") and torch.cuda.is_available():
            if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
                return torch.amp.autocast("cuda", dtype=torch.bfloat16)
            return torch.amp.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    def _ensure_image_embedded(self, rgb_uint8: np.ndarray) -> None:
        need_restore = bool(getattr(self, "_offloaded", False))
        if not need_restore and getattr(self, "_model", None) is not None and str(getattr(self, "_device", "")).startswith("cuda"):
            try:
                p_dev = next(self._model.parameters()).device
                if p_dev.type != "cuda":
                    need_restore = True
            except StopIteration:
                pass
        if need_restore:
            self.restore_to_gpu()
        rgb_c = np.ascontiguousarray(rgb_uint8)
        key = (rgb_c.shape, hashlib.blake2b(memoryview(rgb_c), digest_size=16).digest())
        predictor = self._predictor
        is_set = getattr(predictor, "_is_image_set", True)
        if (
            getattr(self, "_cached_predictor_ref", None) is predictor
            and getattr(self, "_cached_image_key", None) == key
            and bool(is_set)
        ):
            return
        predictor.set_image(rgb_c)
        self._cached_predictor_ref = predictor
        self._cached_image_key = key

    def segment(
        self,
        rgb_uint8: np.ndarray,
        prompt: PromptSpec,
        *,
        refine_mask: bool = False,
    ) -> np.ndarray:
        """Segment target object in an RGB uint8 image and return {0, 255} uint8 mask (H, W)."""
        if not isinstance(rgb_uint8, np.ndarray):
            raise ValueError(f"rgb_uint8 must be numpy.ndarray, got {type(rgb_uint8).__name__}")
        if rgb_uint8.ndim != 3 or rgb_uint8.shape[2] != 3:
            raise ValueError(f"rgb_uint8 must have shape (H, W, 3), got {rgb_uint8.shape}")
        if rgb_uint8.dtype != np.uint8:
            raise ValueError(f"rgb_uint8 must have dtype uint8, got {rgb_uint8.dtype}")
        height, width = rgb_uint8.shape[:2]
        if height <= 0 or width <= 0:
            raise ValueError(f"rgb_uint8 must be non-empty, got shape {rgb_uint8.shape}")

        if not isinstance(prompt, PromptSpec):
            raise ValueError(f"prompt must be PromptSpec, got {type(prompt).__name__}")

        if prompt.mode == "bbox":
            if prompt.bbox_xyxy is None:
                raise ValueError("bbox_xyxy is required when prompt.mode == 'bbox'")
            if isinstance(prompt.bbox_xyxy, (str, bytes)) or len(prompt.bbox_xyxy) != 4:
                raise ValueError(f"bbox_xyxy must have 4 numbers, got {prompt.bbox_xyxy!r}")
            raw_vals: list[float] = []
            for v in prompt.bbox_xyxy:
                if isinstance(v, (bool, np.bool_)):
                    raise ValueError(f"bbox_xyxy values must be numeric, got {prompt.bbox_xyxy!r}")
                fv = float(v)
                if not np.isfinite(fv):
                    raise ValueError(f"bbox_xyxy must contain finite numbers, got {prompt.bbox_xyxy!r}")
                raw_vals.append(fv)
            x1 = float(np.clip(raw_vals[0], 0.0, float(width)))
            y1 = float(np.clip(raw_vals[1], 0.0, float(height)))
            x2 = float(np.clip(raw_vals[2], 0.0, float(width)))
            y2 = float(np.clip(raw_vals[3], 0.0, float(height)))
            if x2 <= x1 or y2 <= y1:
                raise ValueError(
                    f"bbox_xyxy must satisfy x2 > x1 and y2 > y1 after clamping to ({width}, {height}), "
                    f"got ({x1}, {y1}, {x2}, {y2})"
                )
            if getattr(self, "_predictor", None) is None:
                raise RuntimeError("Sam2PromptSegmentor has been cleaned up")
            box_arr = np.array([x1, y1, x2, y2], dtype=np.float32)

            import torch

            with _relaxed_determinism(), torch.inference_mode(), self._autocast_ctx():
                self._ensure_image_embedded(rgb_uint8)
                masks, scores, _ = self._predictor.predict(
                    box=box_arr,
                    multimask_output=False,
                )
            best_idx = int(np.argmax(scores)) if len(scores) > 1 else 0
            return (np.asarray(masks[best_idx]) > 0).astype(np.uint8) * 255

        if prompt.mode == "points":
            if prompt.points_xy is None or prompt.point_labels is None:
                raise ValueError("points_xy and point_labels are required when prompt.mode == 'points'")
            pts = np.asarray(prompt.points_xy)
            if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 1:
                raise ValueError(f"points_xy must have shape (N, 2) with N >= 1, got {pts.shape}")
            if pts.dtype == np.bool_ or not np.issubdtype(pts.dtype, np.number):
                raise ValueError(f"points_xy must be numeric, got dtype {pts.dtype}")
            pts_f32 = pts.astype(np.float32)
            if not np.all(np.isfinite(pts_f32)):
                raise ValueError("points_xy must contain only finite coordinates")

            lbls = np.asarray(prompt.point_labels)
            if lbls.ndim != 1 or lbls.shape[0] != pts_f32.shape[0]:
                raise ValueError(
                    f"point_labels must have shape ({pts_f32.shape[0]},), got {lbls.shape}"
                )
            if lbls.dtype == np.bool_ or not np.issubdtype(lbls.dtype, np.integer):
                raise ValueError(f"point_labels must be integer array, got dtype {lbls.dtype}")
            if not np.all((lbls == 0) | (lbls == 1)):
                raise ValueError("point_labels must contain only values in {0, 1}")
            lbls_i32 = lbls.astype(np.int32)
            if not np.any(lbls_i32 == 1):
                raise ValueError("point_labels must contain at least one foreground label (1)")
            if getattr(self, "_predictor", None) is None:
                raise RuntimeError("Sam2PromptSegmentor has been cleaned up")

            import torch

            with _relaxed_determinism(), torch.inference_mode(), self._autocast_ctx():
                self._ensure_image_embedded(rgb_uint8)
                masks, scores, _ = self._predictor.predict(
                    point_coords=pts_f32,
                    point_labels=lbls_i32,
                    multimask_output=True,
                )
            best_idx = int(np.argmax(scores))
            return (np.asarray(masks[best_idx]) > 0).astype(np.uint8) * 255

        if prompt.mode == "mask":
            if prompt.mask is None:
                raise ValueError("mask is required when prompt.mode == 'mask'")
            arr = np.asarray(prompt.mask)
            if arr.ndim == 3 and arr.shape[2] == 1:
                arr = arr[:, :, 0]
            if arr.ndim != 2 or arr.shape != (height, width):
                raise ValueError(
                    f"prompt.mask must have shape ({height}, {width}), got {np.asarray(prompt.mask).shape}"
                )
            mask_bool = arr > 0
            if not np.any(mask_bool):
                raise ValueError("prompt.mask must not be empty")
            if getattr(self, "_predictor", None) is None:
                raise RuntimeError("Sam2PromptSegmentor has been cleaned up")

            if not refine_mask:
                return mask_bool.astype(np.uint8) * 255

            m_256 = cv2.resize(
                mask_bool.astype(np.float32),
                (256, 256),
                interpolation=cv2.INTER_LINEAR,
            )
            logits = np.where(m_256 > 0.5, 10.0, -10.0).astype(np.float32)[None, :, :]

            import torch

            with _relaxed_determinism(), torch.inference_mode(), self._autocast_ctx():
                self._ensure_image_embedded(rgb_uint8)
                masks, scores, _ = self._predictor.predict(
                    mask_input=logits,
                    multimask_output=False,
                )
            best_idx = int(np.argmax(scores)) if len(scores) > 1 else 0
            return (np.asarray(masks[best_idx]) > 0).astype(np.uint8) * 255

        raise ValueError(f"Unsupported prompt.mode: {prompt.mode!r}")

    def cleanup(self) -> None:
        """Idempotently release predictor/model references and free CUDA cache."""
        predictor = getattr(self, "_predictor", None)
        if predictor is not None:
            reset_fn = getattr(predictor, "reset_predictor", None)
            if callable(reset_fn):
                reset_fn()
        # 注意：共享 SAM 2.1 模型可能同时被 CNOSService 使用，此处不无条件将共享池移至 CPU
        # （显存统一由 vram_manager.offload_components_for_reconstruction 在重建阶段调度）。
        self._predictor = None
        self._model = None
        self._cached_image_key = None
        self._cached_predictor_ref = None
        self._offloaded = True
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


def propagate_masks_cutie(
    rgbs_uint8: Sequence[np.ndarray],
    initial_mask_uint8: np.ndarray,
    *,
    cutie_seg_threshold: float = 0.1,
    erosion_size: int = 5,
    tracker: Any | None = None,
    empty_cuda_cache: bool = True,
) -> list[np.ndarray]:
    """Propagate a frame-0 foreground mask across onboarding RGB frames using Cutie."""
    frames = list(rgbs_uint8)
    if not frames:
        raise ValueError("rgbs_uint8 must not be empty")

    ref_hw: tuple[int, int] | None = None
    for idx, frame in enumerate(frames):
        if (
            not isinstance(frame, np.ndarray)
            or frame.ndim != 3
            or frame.shape[2] != 3
            or frame.dtype != np.uint8
        ):
            raise ValueError(
                f"rgbs_uint8[{idx}] must be HxWx3 uint8 RGB ndarray, "
                f"got type={type(frame).__name__}, shape={getattr(frame, 'shape', None)}, "
                f"dtype={getattr(frame, 'dtype', None)}"
            )
        hw = (int(frame.shape[0]), int(frame.shape[1]))
        if hw[0] <= 0 or hw[1] <= 0:
            raise ValueError(f"rgbs_uint8[{idx}] must be non-empty, got shape {frame.shape}")
        if ref_hw is None:
            ref_hw = hw
        elif hw != ref_hw:
            raise ValueError(
                f"rgbs_uint8[{idx}] shape {hw} does not match frame 0 shape {ref_hw}"
            )

    assert ref_hw is not None
    arr = np.asarray(initial_mask_uint8)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
    if arr.ndim != 2 or arr.shape != ref_hw:
        raise ValueError(
            f"initial_mask_uint8 must be 2D with shape {ref_hw}, "
            f"got shape {np.asarray(initial_mask_uint8).shape}"
        )
    mask_bool = arr > 0
    if not np.any(mask_bool):
        raise ValueError("initial_mask_uint8 must not be empty")
    if bool(np.all(mask_bool)):
        logger.warning("initial_mask_uint8 covers 100%% of frame 0 (%s)", ref_hw)

    frame0_mask_255 = mask_bool.astype(np.uint8) * 255
    init_mask_01 = mask_bool.astype(np.uint8)

    if len(frames) == 1:
        return [frame0_mask_255]

    owns_tracker = tracker is None
    if owns_tracker:
        from hydra.core.global_hydra import GlobalHydra
        from hydra.version import VersionBase

        src_dir_str = str(_SRC_DIR)
        if src_dir_str not in sys.path:
            sys.path.insert(0, src_dir_str)

        prev_gh = GlobalHydra.instance()
        prev_hydra = prev_gh.hydra if prev_gh.is_initialized() else None
        prev_ver_base = VersionBase.instance().getbase()
        try:
            from VOT import Cutie

            tracker = Cutie(
                cutie_seg_threshold=cutie_seg_threshold,
                erosion_size=erosion_size,
            )
        finally:
            restore_gh = GlobalHydra.instance()
            restore_gh.clear()
            if prev_hydra is not None:
                restore_gh.initialize(prev_hydra)
            VersionBase.instance().version_base = prev_ver_base

    try:
        with _relaxed_determinism():
            tracker.initialize(np.ascontiguousarray(frames[0]), init_info={"mask": init_mask_01})
            masks_out: list[np.ndarray] = [frame0_mask_255]
            empty_frames = 0
            for frame in frames[1:]:
                label_mask = tracker.track_mask(np.ascontiguousarray(frame))
                fg_255 = (np.asarray(label_mask) > 0).astype(np.uint8) * 255
                if fg_255.shape != ref_hw:
                    raise ValueError(
                        f"Tracker returned mask with shape {fg_255.shape}, expected {ref_hw}"
                    )
                if not np.any(fg_255):
                    empty_frames += 1
                masks_out.append(fg_255)
        if empty_frames > 0:
            logger.warning(
                "Cutie propagation produced empty mask on %d/%d frames",
                empty_frames,
                len(frames) - 1,
            )
        return masks_out
    finally:
        if tracker is not None:
            reset_fn = getattr(tracker, "reset", None)
            if callable(reset_fn):
                reset_fn()
            if owns_tracker:
                if hasattr(tracker, "cutie_processor"):
                    tracker.cutie_processor = None
                if hasattr(tracker, "cutie"):
                    tracker.cutie = None
                del tracker
                gc.collect()
        if empty_cuda_cache:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
