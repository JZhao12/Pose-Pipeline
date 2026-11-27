# Copyright (c) 2026 Eddie Zhao
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# External components lazily used by CnosReDetector:
# - cnosv2 (MIT License, Copyright (c) 2023 Van Nguyen Nguyen)
# - SAM 2.1 (cnosv2/sam2_repo, Apache License 2.0)
# - DINOv3 (cnosv2/dinov3_repo, DINOv3 License — Meta Platforms)
"""按需懒加载的 2D 重检测模块，用于在目标跟丢或出视野重入时恢复分割掩码。"""

from abc import ABC, abstractmethod
import contextlib
import importlib
import logging
import os
import sys
from typing import Any

import numpy as np


_DEFAULT_RENDER_K = np.array(
    [
        [572.4114, 0.0, 325.2611],
        [0.0, 573.57043, 242.04899],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


@contextlib.contextmanager
def _cnos_import_context(cnos_dir: str):
    """临时将 cnosv2 置于 sys.path 首位并隔离主仓库 src.*，避免 PEP 420 命名空间冲突。"""
    abs_cnos = os.path.abspath(cnos_dir)
    if not os.path.isdir(abs_cnos):
        raise FileNotFoundError(f"找不到 cnosv2 目录：{abs_cnos}")

    saved_path = list(sys.path)
    saved_src_modules: dict[str, object] = {}

    repo_roots = {
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..")),
        os.path.abspath(os.path.join(os.path.dirname(os.path.realpath(__file__)), "..")),
    }
    existing_src = sys.modules.get("src")
    need_swap = False
    if existing_src is not None:
        src_file = getattr(existing_src, "__file__", "") or ""
        src_paths = [os.path.abspath(p) for p in (getattr(existing_src, "__path__", []) or [])]
        belongs_only_to_cnos = (
            os.path.abspath(src_file).startswith(abs_cnos)
            if src_file
            else (len(src_paths) > 0 and all(p.startswith(abs_cnos) for p in src_paths))
        )
        if not belongs_only_to_cnos:
            need_swap = True
            for k in list(sys.modules.keys()):
                if k == "src" or k.startswith("src."):
                    saved_src_modules[k] = sys.modules.pop(k)

    filtered_path = []
    for p in sys.path:
        ap = os.path.abspath(p or ".")
        if ap == abs_cnos or ap in repo_roots or os.path.isdir(os.path.join(ap, "src", "utils")):
            if ap != abs_cnos:
                continue
        if ap == abs_cnos:
            continue
        filtered_path.append(p)
    sys.path = [abs_cnos] + filtered_path
    importlib.invalidate_caches()
    try:
        yield
    finally:
        sys.path = saved_path
        importlib.invalidate_caches()
        if need_swap:
            for k in list(sys.modules.keys()):
                if k == "src" or k.startswith("src."):
                    sys.modules.pop(k, None)
            sys.modules.update(saved_src_modules)


class BaseReDetector(ABC):
    """2D 目标重检测接口：给定当前 RGB 帧、待找目标 ID 列表与 CAD 模型，返回恢复的二值掩码字典。"""

    @abstractmethod
    def detect(
        self,
        rgb: np.ndarray,
        target_ids: list[int],
        meshes: dict[int, Any],
        cam_K: np.ndarray | None = None,
    ) -> dict[int, np.ndarray]:
        ...


class CnosReDetector(BaseReDetector):
    """基于 cnosv2 (SAM 2.1 + DINOv3) 的严格懒加载 2D 重检测器，纯内存模板渲染零磁盘写入。"""

    def __init__(
        self,
        cnos_dir: str | None = None,
        conf_threshold: float = 0.55,
        stability_score_thresh: float = 0.8,
        device: str | None = None,
        num_max_dets: int = 10,
    ):
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self._cnos_dir = os.path.abspath(cnos_dir) if cnos_dir is not None else os.path.join(repo_root, "cnosv2")
        self.conf_threshold = float(conf_threshold)
        self.stability_score_thresh = float(stability_score_thresh)
        self._preferred_device = device
        self.num_max_dets = int(num_max_dets)

        self._loaded = False
        self._unavailable_warned = False
        self._model = None
        self._metric = None
        self._device = None
        self._detections_cls = None
        self._crop_resize_pad_cls = None
        self._predefined_poses: np.ndarray | None = None
        self._ref_feats_cache: dict[int, tuple[tuple, Any]] = {}

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def clear_cache(self, target_id: int | None = None) -> None:
        if target_id is None:
            self._ref_feats_cache.clear()
        else:
            self._ref_feats_cache.pop(int(target_id), None)

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return True

        sam2_repo = os.path.join(self._cnos_dir, "sam2_repo")
        dinov3_repo = os.path.join(self._cnos_dir, "dinov3_repo")
        config_dir = os.path.join(self._cnos_dir, "configs")
        sam2_ckpt = os.path.join(sam2_repo, "checkpoints", "sam2.1_hiera_large.pt")
        dinov3_ckpt = os.path.join(dinov3_repo, "weights", "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth")
        poses_path = os.path.join(self._cnos_dir, "src", "poses", "predefined_poses", "obj_poses_level0.npy")

        missing = [
            p for p in (self._cnos_dir, sam2_repo, dinov3_repo, config_dir, sam2_ckpt, dinov3_ckpt, poses_path)
            if not os.path.exists(p)
        ]
        if missing:
            if not self._unavailable_warned:
                logging.warning(f"CnosReDetector 依赖文件缺失，跳过重检测：{missing[0]}")
                self._unavailable_warned = True
            return False

        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        import torch
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from hydra.utils import instantiate

        with _cnos_import_context(self._cnos_dir):
            from src.model.loss import Similarity
            from src.model.utils import Detections
            from src.utils.bbox_utils import CropResizePad

            gh = GlobalHydra.instance()
            prev_hydra = gh.hydra if gh.is_initialized() else None
            if prev_hydra is not None:
                gh.clear()
            try:
                with initialize_config_dir(
                    version_base=None,
                    config_dir=config_dir,
                    job_name="cnos_redetector",
                ):
                    cfg = compose(
                        config_name="run_inference.yaml",
                        overrides=[
                            f"user.sam2_repo={sam2_repo}",
                            f"user.dinov3_repo={dinov3_repo}",
                        ],
                    )
                if "fast_sam" not in str(cfg.model.segmentor_model._target_):
                    cfg.model.segmentor_model.stability_score_thresh = self.stability_score_thresh
                model = instantiate(cfg.model)
            finally:
                gh.clear()
                if prev_hydra is not None:
                    gh.initialize(prev_hydra)

        if self._preferred_device is not None:
            device = torch.device(self._preferred_device)
        else:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model.descriptor_model = model.descriptor_model.to(device).eval()
        model.descriptor_model.model = model.descriptor_model.model.to(device).eval()
        model.descriptor_model.model.device = device
        if hasattr(model.segmentor_model, "predictor"):
            model.segmentor_model.predictor.model = (
                model.segmentor_model.predictor.model.to(device).eval()
            )
        else:
            model.segmentor_model.model.setup_model(device=device, verbose=False)

        self._model = model
        self._metric = Similarity()
        self._device = device
        self._detections_cls = Detections
        self._crop_resize_pad_cls = CropResizePad
        self._predefined_poses = np.load(poses_path)
        self._loaded = True
        logging.info(f"CnosReDetector (SAM 2.1 + DINOv3) 已懒加载到 {device}")
        return True

    @staticmethod
    def _mesh_signature(mesh: Any) -> tuple:
        verts = np.asarray(mesh.vertices)
        faces = np.asarray(mesh.faces)
        bounds = tuple(np.round(np.asarray(mesh.bounds, dtype=np.float64).ravel(), 6).tolist())
        return (len(verts), len(faces), bounds)

    @staticmethod
    def _run_with_det_fallback(fn):
        import torch

        try:
            return fn()
        except RuntimeError as exc:
            if "deterministic" not in str(exc).lower():
                raise
            was_enabled = hasattr(torch, "are_deterministic_algorithms_enabled") and bool(
                torch.are_deterministic_algorithms_enabled()
            )
            was_warn_only = hasattr(torch, "is_deterministic_algorithms_warn_only_enabled") and bool(
                torch.is_deterministic_algorithms_warn_only_enabled()
            )
            if not was_enabled or was_warn_only:
                raise
            torch.use_deterministic_algorithms(True, warn_only=True)
            try:
                return fn()
            finally:
                torch.use_deterministic_algorithms(True, warn_only=False)

    def _prepare_target_feats(self, tid: int, mesh: Any):
        import pyrender
        import torch
        import torchvision.transforms as T
        import trimesh
        from PIL import Image

        sig = self._mesh_signature(mesh)
        cached = self._ref_feats_cache.get(tid)
        if cached is not None and cached[0] == sig:
            return cached[1]

        mesh_copy = mesh.copy()
        if isinstance(mesh_copy, trimesh.Scene):
            geoms = list(mesh_copy.geometry.values())
            if not geoms:
                raise ValueError(f"target_id={tid} 的 mesh 为空 Scene")
            mesh_copy = trimesh.util.concatenate(geoms)

        extents = np.asarray(mesh_copy.extents, dtype=np.float64)
        diameter = float(np.linalg.norm(extents))
        if diameter > 10.0:
            mesh_copy.apply_scale(0.001)
            diameter *= 0.001

        re_center = np.eye(4, dtype=np.float64)
        re_center[:3, 3] = -np.asarray(mesh_copy.bounding_box.centroid, dtype=np.float64)

        radius = max(0.4, 2.0 * diameter)
        poses = self._predefined_poses.copy()
        poses[:, :3, 3] = (poses[:, :3, 3] / 1000.0) * radius

        cam_pose = np.eye(4, dtype=np.float64)
        cam_pose[1, 1] = -1.0
        cam_pose[2, 2] = -1.0

        scene = pyrender.Scene(
            bg_color=np.array([0.0, 0.0, 0.0, 0.0]),
            ambient_light=np.array([1.0, 1.0, 1.0, 1.0]),
        )
        light = pyrender.SpotLight(
            color=np.ones(3),
            intensity=1.0,
            innerConeAngle=np.pi / 16.0,
            outerConeAngle=np.pi / 6.0,
        )
        scene.add(light, pose=cam_pose)
        fx, fy = _DEFAULT_RENDER_K[0, 0], _DEFAULT_RENDER_K[1, 1]
        cx, cy = _DEFAULT_RENDER_K[0, 2], _DEFAULT_RENDER_K[1, 2]
        camera = pyrender.IntrinsicsCamera(fx=fx, fy=fy, cx=cx, cy=cy, znear=0.05, zfar=100000.0)
        scene.add(camera, pose=cam_pose)

        pymesh = pyrender.Mesh.from_trimesh(mesh_copy)
        cad_node = scene.add(pymesh, pose=np.eye(4), name="cad")

        boxes, templates = [], []
        renderer = pyrender.OffscreenRenderer(640, 480)
        try:
            for idx_frame in range(poses.shape[0]):
                scene.set_pose(cad_node, poses[idx_frame] @ re_center)
                rgba, _ = renderer.render(scene, pyrender.constants.RenderFlags.RGBA)
                rgba_u8 = np.asarray(rgba, dtype=np.uint8)
                bbox = Image.fromarray(rgba_u8).getbbox()
                if bbox is None:
                    continue
                boxes.append(bbox)
                rgba_f = rgba_u8.astype(np.float32)
                alpha_ch = rgba_f[..., 3:4] / 255.0
                rgb_np = (rgba_f[..., :3] * alpha_ch) / 255.0
                templates.append(torch.from_numpy(rgb_np).float())
        finally:
            renderer.delete()

        if not templates:
            raise RuntimeError(f"target_id={tid} 的纯内存模板渲染全部为空")

        templates_t = torch.stack(templates).permute(0, 3, 1, 2)
        boxes_t = torch.tensor(np.asarray(boxes))
        proposal_processor = self._crop_resize_pad_cls(224)
        templates_cropped = proposal_processor(images=templates_t, boxes=boxes_t).to(self._device)
        imagenet_norm = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        templates_norm = imagenet_norm(templates_cropped)

        with torch.no_grad():
            ref_feats = self._run_with_det_fallback(
                lambda: self._model.descriptor_model.compute_features(
                    templates_norm, token_name="x_norm_clstoken"
                )
            )
        self._ref_feats_cache[tid] = (sig, ref_feats)
        return ref_feats

    def detect(
        self,
        rgb: np.ndarray,
        target_ids: list[int],
        meshes: dict[int, Any],
        cam_K: np.ndarray | None = None,
    ) -> dict[int, np.ndarray]:
        if not target_ids:
            return {}
        rgb_u8 = np.asarray(rgb, dtype=np.uint8)
        if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
            raise ValueError(f"CnosReDetector.detect 期望 H×W×3 uint8 RGB 图像，收到 shape={rgb_u8.shape}")
        if not self._ensure_loaded():
            return {}

        import torch

        ordered_ids = [int(tid) for tid in dict.fromkeys(int(x) for x in target_ids)]
        ref_feats_by_id: dict[int, Any] = {}
        for tid in ordered_ids:
            mesh = meshes.get(tid)
            if mesh is None or len(getattr(mesh, "vertices", [])) == 0:
                logging.warning(f"CnosReDetector: 缺少 target_id={tid} 的有效 mesh，跳过")
                continue
            ref_feats_by_id[tid] = self._prepare_target_feats(tid, mesh)
        if not ref_feats_by_id:
            return {}

        if hasattr(self._model.segmentor_model, "stability_score_thresh"):
            self._model.segmentor_model.stability_score_thresh = self.stability_score_thresh

        def _forward_proposals():
            with torch.no_grad():
                raw_proposals = self._model.segmentor_model.generate_masks(rgb_u8)
                detections = self._detections_cls(raw_proposals)
                if len(detections) == 0:
                    return None, None
                H, W = rgb_u8.shape[:2]
                min_area = max(16, int(1e-4 * H * W))
                areas = detections.masks.reshape(len(detections), -1).sum(dim=-1)
                valid_idx = torch.nonzero(areas >= min_area, as_tuple=False).reshape(-1)
                if len(valid_idx) == 0:
                    return None, None
                detections.filter(valid_idx)
                descriptors = self._model.descriptor_model.forward(rgb_u8, detections)
                return detections, descriptors

        detections, descriptors = self._run_with_det_fallback(_forward_proposals)
        if detections is None or len(detections) == 0 or descriptors is None:
            return {}

        candidates: list[tuple[float, int, int]] = []
        with torch.no_grad():
            for tid, ref_feats in ref_feats_by_id.items():
                scores = self._metric(descriptors[:, None, :], ref_feats[None, :, :])
                k_tpl = min(5, int(ref_feats.shape[0]))
                score_per_det = torch.topk(scores, k=k_tpl, dim=-1)[0].mean(dim=-1)
                for prop_idx in range(int(score_per_det.shape[0])):
                    val = float(score_per_det[prop_idx].item())
                    if val > self.conf_threshold:
                        candidates.append((val, -tid, -prop_idx))

        if not candidates:
            return {}

        candidates.sort(reverse=True)
        masks_np = detections.masks.detach().cpu().numpy()
        results: dict[int, np.ndarray] = {}
        used_props: set[int] = set()
        for _, neg_tid, neg_prop in candidates:
            tid = -neg_tid
            prop_idx = -neg_prop
            if tid in results or prop_idx in used_props:
                continue
            mask_bool = (np.asarray(masks_np[prop_idx]) > 0).astype(bool)
            if np.any(mask_bool):
                results[tid] = mask_bool
                used_props.add(prop_idx)
                if len(results) == len(ref_feats_by_id):
                    break
        return results
