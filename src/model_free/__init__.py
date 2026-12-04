"""Model-free onboarding segmentation and neural object modeling package."""
from __future__ import annotations

import os
import sys

if "torch" not in sys.modules or not (
    hasattr(sys.modules["torch"], "cuda") and sys.modules["torch"].cuda.is_initialized()
):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from .segmentor import Sam2PromptSegmentor, propagate_masks_cutie
from .types import (
    OnboardingConfig,
    PromptSpec,
    ReconstructionCancelledError,
    ReconstructionResult,
)

__all__ = [
    "PromptSpec",
    "OnboardingConfig",
    "ReconstructionCancelledError",
    "ReconstructionResult",
    "Sam2PromptSegmentor",
    "propagate_masks_cutie",
]

try:
    from .reconstructor import estimate_onboarding_poses, reconstruct_object_mesh

    __all__.extend(["estimate_onboarding_poses", "reconstruct_object_mesh"])
except ImportError:
    pass

_LAZY_SUBMODULES = {
    "bake_uv_texture": ("texture_baker", "bake_uv_texture"),
    "save_textured_mesh": ("texture_baker", "save_textured_mesh"),
    "reconstruct_mesh_tsdf": ("tsdf_reconstructor", "reconstruct_mesh_tsdf"),
    "reconstruct_mesh_2dgs": ("gs_reconstructor", "reconstruct_mesh_2dgs"),
    "reconstruct_single_view": ("sam3d_reconstructor", "reconstruct_single_view"),
}


def __getattr__(name: str):
    if name in _LAZY_SUBMODULES:
        import importlib

        mod_name, attr_name = _LAZY_SUBMODULES[name]
        mod = importlib.import_module(f".{mod_name}", __name__)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
