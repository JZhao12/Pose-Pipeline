"""Pose-Pipeline 在线实时 6-DoF 物体位姿估计与追踪子包。"""
import os
import sys

# 必须在任何 torch/cuBLAS 与 pyrender 初始化前配置：
# 1. FoundationPose.register() 内部会启用 deterministic algorithms，需提前配置 cuBLAS 工作区；
#    若 torch.cuda 已初始化则不再补写环境变量，避免掩盖无工作区初始化状态。
# 2. pyrender 离屏模板渲染统一使用无头 EGL，不与 PySide6 窗口平台冲突。
if "torch" not in sys.modules or not (
    hasattr(sys.modules["torch"], "cuda") and sys.modules["torch"].cuda.is_initialized()
):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from .assets import (
    DEFAULT_CACHE_DIR,
    DEFAULT_OBJECTS_DIR,
    REPO_ROOT,
    ObjectAsset,
    discover_objects,
    find_mesh_in_dir,
    load_mesh_as_trimesh,
    mesh_fingerprint,
)
from .backend import (
    OnlineConfig,
    OnlinePoseBackend,
    OnlineState,
    TrackingModelPool,
    TrackingTelemetry,
    draw_hud,
    pose_to_translation_and_euler_deg,
)
from .camera import (
    FrameSource,
    OfflineReplaySource,
    RGBDFrame,
    RealSenseSource,
    depth_to_colormap_rgb,
)
from .cnos_service import (
    CNOSService,
    SegmentResult,
    TemplateRenderConfig,
    render_mask_overlay,
)

__all__ = [
    "REPO_ROOT",
    "DEFAULT_OBJECTS_DIR",
    "DEFAULT_CACHE_DIR",
    "ObjectAsset",
    "discover_objects",
    "find_mesh_in_dir",
    "load_mesh_as_trimesh",
    "mesh_fingerprint",
    "RGBDFrame",
    "FrameSource",
    "RealSenseSource",
    "OfflineReplaySource",
    "depth_to_colormap_rgb",
    "TemplateRenderConfig",
    "SegmentResult",
    "render_mask_overlay",
    "CNOSService",
    "OnlineState",
    "OnlineConfig",
    "TrackingTelemetry",
    "TrackingModelPool",
    "OnlinePoseBackend",
    "draw_hud",
    "pose_to_translation_and_euler_deg",
]
