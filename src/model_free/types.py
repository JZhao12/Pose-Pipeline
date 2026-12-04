"""Shared data contracts for the model-free onboarding & reconstruction pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
import trimesh


@dataclass
class PromptSpec:
    mode: Literal["bbox", "points", "mask"]
    bbox_xyxy: Optional[tuple[float, float, float, float]] = None
    points_xy: Optional[np.ndarray] = None      # shape (N, 2), float32, pixel coords
    point_labels: Optional[np.ndarray] = None   # shape (N,), int32, 1=fg, 0=bg
    mask: Optional[np.ndarray] = None           # shape (H, W), bool or uint8


class ReconstructionCancelledError(RuntimeError):
    """Raised when an onboarding pose-estimation or NOM reconstruction job is cancelled."""


try:
    from config import (
        DEFAULT_MF_MAX_FACES,
        DEFAULT_MF_MAX_ONBOARDING_FRAMES,
        DEFAULT_MF_MESH_RESOLUTION,
        DEFAULT_MF_NOM_STEPS,
        DEFAULT_MF_NUM_KEYFRAMES,
        DEFAULT_MF_TEX_RES,
    )
except ImportError:
    from src.config import (
        DEFAULT_MF_MAX_FACES,
        DEFAULT_MF_MAX_ONBOARDING_FRAMES,
        DEFAULT_MF_MESH_RESOLUTION,
        DEFAULT_MF_NOM_STEPS,
        DEFAULT_MF_NUM_KEYFRAMES,
        DEFAULT_MF_TEX_RES,
    )


@dataclass
class OnboardingConfig:
    max_onboarding_frames: int = DEFAULT_MF_MAX_ONBOARDING_FRAMES
    sample_stride: int = 1
    num_keyframes: int = DEFAULT_MF_NUM_KEYFRAMES
    min_rot_deg: float = 5.0
    min_trans_m: float = 0.02
    min_mask_pixels: int = 400
    n_step: int = DEFAULT_MF_NOM_STEPS
    mesh_resolution: float = DEFAULT_MF_MESH_RESOLUTION
    save_dir: Optional[str] = None
    enable_hand_occlusion_filter: bool = True
    # Backward-compatible reconstruction & pose extensions
    recon_method: Literal["auto", "2dgs", "tsdf_nvdiffrast", "sam3d", "sam3d_hybrid", "bundlesdf"] = "auto"
    pose_method: Literal["auto", "vggt", "loftr_icp", "icp_sift"] = "auto"
    tex_res: int = DEFAULT_MF_TEX_RES
    max_faces: int = DEFAULT_MF_MAX_FACES
    refine_poses_render: bool = True


@dataclass
class ReconstructionResult:
    mesh: trimesh.Trimesh
    mesh_path: Optional[Path]
    cam_in_obs: np.ndarray           # (M, 4, 4) float64/float32 OpenCV cam_in_ob poses
    keyframe_indices: list[int]
    metrics: dict[str, Any]          # e.g. n_verts, n_faces, diameter, bounds, pose_inliers
