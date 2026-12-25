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
import inspect
import logging
import os
import sys
from typing import Any

import cv2
import numpy as np

from utils.cnos_utils import (
    compute_patch_match_score,
    get_predefined_poses_path,
    mesh_visual_digest,
    preprocess_rgba_templates_to_norm_tensors,
)

try:
    from config import (
        DEFAULT_CNOS_AMBIENT_LIGHT,
        DEFAULT_CNOS_CONF_THRESHOLD,
        DEFAULT_CNOS_CROSS_OBJ_IOU_THRESH,
        DEFAULT_CNOS_MIN_MASK_REGION_AREA,
        DEFAULT_CNOS_NMS_IOU_THRESH,
        DEFAULT_CNOS_PATCH_RERANK_TOP_K,
        DEFAULT_CNOS_PATCH_RERANK_WEIGHT,
        DEFAULT_CNOS_STABILITY_SCORE_THRESH,
        DEFAULT_CNOS_TEMPLATE_LEVEL,
        DEFAULT_CNOS_TOP_K_AGG,
        adaptive_template_radius,
    )
except ImportError:
    from src.config import (
        DEFAULT_CNOS_AMBIENT_LIGHT,
        DEFAULT_CNOS_CONF_THRESHOLD,
        DEFAULT_CNOS_CROSS_OBJ_IOU_THRESH,
        DEFAULT_CNOS_MIN_MASK_REGION_AREA,
        DEFAULT_CNOS_NMS_IOU_THRESH,
        DEFAULT_CNOS_PATCH_RERANK_TOP_K,
        DEFAULT_CNOS_PATCH_RERANK_WEIGHT,
        DEFAULT_CNOS_STABILITY_SCORE_THRESH,
        DEFAULT_CNOS_TEMPLATE_LEVEL,
        DEFAULT_CNOS_TOP_K_AGG,
        adaptive_template_radius,
    )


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
    had_prior_cnos_only_src = False
    prior_cnos_modules: dict[str, object] = {}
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
        else:
            had_prior_cnos_only_src = True
            for k, v in list(sys.modules.items()):
                if k == "src" or k.startswith("src."):
                    prior_cnos_modules[k] = v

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
        for k in list(sys.modules.keys()):
            if k == "src" or k.startswith("src."):
                sys.modules.pop(k, None)
        if need_swap:
            sys.modules.update(saved_src_modules)
        elif had_prior_cnos_only_src:
            sys.modules.update(prior_cnos_modules)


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
        conf_threshold: float = DEFAULT_CNOS_CONF_THRESHOLD,
        stability_score_thresh: float = DEFAULT_CNOS_STABILITY_SCORE_THRESH,
        device: str | None = None,
        num_max_dets: int = 10,
        template_level: int = DEFAULT_CNOS_TEMPLATE_LEVEL,
    ):
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self._cnos_dir = os.path.abspath(cnos_dir) if cnos_dir is not None else os.path.join(repo_root, "cnosv2")
        self.conf_threshold = float(conf_threshold)
        self.stability_score_thresh = float(stability_score_thresh)
        self._preferred_device = device
        self.num_max_dets = int(num_max_dets)
        self.template_level = int(template_level)

        self._loaded = False
        self._offloaded = False
        self._unavailable_warned = False
        self._model = None
        self._metric = None
        self._device = None
        self._detections_cls = None
        self._crop_resize_pad_cls = None
        self._predefined_poses: np.ndarray | None = None
        self._ref_feats_cache: dict[int, tuple[tuple, Any]] = {}
        self._ref_patch_cache: dict[int, tuple[tuple, Any, Any]] = {}

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def clear_cache(self, target_id: int | None = None) -> None:
        if target_id is None:
            self._ref_feats_cache.clear()
            self._ref_patch_cache.clear()
        else:
            self._ref_feats_cache.pop(int(target_id), None)
            self._ref_patch_cache.pop(int(target_id), None)

    def offload_to_cpu(self) -> None:
        if not self._loaded or self._model is None or getattr(self, "_offloaded", False):
            return
        import torch
        try:
            self._model.descriptor_model = self._model.descriptor_model.to("cpu")
            self._model.descriptor_model.model = self._model.descriptor_model.model.to("cpu")
            self._model.descriptor_model.model.device = torch.device("cpu")
            if hasattr(self._model.segmentor_model, "predictor"):
                self._model.segmentor_model.predictor.model = (
                    self._model.segmentor_model.predictor.model.to("cpu")
                )
            for k, (sig, feats) in list(self._ref_feats_cache.items()):
                if torch.is_tensor(feats):
                    self._ref_feats_cache[k] = (sig, feats.detach().cpu())
            for k, (sig, pf, fg) in list(self._ref_patch_cache.items()):
                self._ref_patch_cache[k] = (
                    sig,
                    pf.detach().cpu() if torch.is_tensor(pf) else pf,
                    fg.detach().cpu() if torch.is_tensor(fg) else fg,
                )
            self._offloaded = True
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            logging.warning(f"CnosReDetector 卸载至 CPU 失败：{exc}")

    def restore_to_gpu(self) -> None:
        if not self._loaded or self._model is None or not getattr(self, "_offloaded", False):
            return
        import torch
        dev = self._device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.descriptor_model = self._model.descriptor_model.to(dev).eval()
        self._model.descriptor_model.model = self._model.descriptor_model.model.to(dev).eval()
        self._model.descriptor_model.model.device = dev
        if hasattr(self._model.segmentor_model, "predictor"):
            self._model.segmentor_model.predictor.model = (
                self._model.segmentor_model.predictor.model.to(dev).eval()
            )
        for k, (sig, feats) in list(self._ref_feats_cache.items()):
            if torch.is_tensor(feats):
                self._ref_feats_cache[k] = (sig, feats.to(dev))
        for k, (sig, pf, fg) in list(self._ref_patch_cache.items()):
            self._ref_patch_cache[k] = (
                sig,
                pf.to(dev) if torch.is_tensor(pf) else pf,
                fg.to(dev) if torch.is_tensor(fg) else fg,
            )
        self._offloaded = False

    def _ensure_loaded(self) -> bool:
        if self._loaded:
            return True

        sam2_repo = os.path.join(self._cnos_dir, "sam2_repo")
        dinov3_repo = os.path.join(self._cnos_dir, "dinov3_repo")
        config_dir = os.path.join(self._cnos_dir, "configs")
        try:
            from config import resolve_sam2_variant
        except ImportError:
            from src.config import resolve_sam2_variant
        sam2_cfg, sam2_ckpt = resolve_sam2_variant(
            checkpoints_dir=os.path.join(sam2_repo, "checkpoints")
        )
        dinov3_ckpt = os.path.join(dinov3_repo, "weights", "dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth")
        poses_path = get_predefined_poses_path(self._cnos_dir, getattr(self, "template_level", DEFAULT_CNOS_TEMPLATE_LEVEL))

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
                            f"model.segmentor_model.sam.model_cfg={sam2_cfg}",
                            f"model.segmentor_model.sam.checkpoint_path={sam2_ckpt}",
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
    def _as_trimesh(mesh: Any):
        """兼容 Trimesh 与 trimesh.Scene：将非空 Scene 合并为单个 Trimesh，空对象返回 None。"""
        if mesh is None:
            return None
        if (
            hasattr(mesh, "dump")
            and isinstance(getattr(mesh, "geometry", None), dict)
            and not hasattr(mesh, "vertices")
        ):
            if not mesh.geometry:
                return None
            dumped = mesh.dump(concatenate=True)
            if dumped is None or len(getattr(dumped, "vertices", [])) == 0:
                return None
            return dumped
        if len(getattr(mesh, "vertices", [])) == 0:
            return None
        return mesh

    @staticmethod
    def _mesh_signature(mesh: Any) -> tuple:
        unwrapped = CnosReDetector._as_trimesh(mesh)
        if unwrapped is None:
            return (0, 0, ())
        verts = np.asarray(unwrapped.vertices)
        faces = np.asarray(unwrapped.faces)
        bounds = tuple(np.round(np.asarray(unwrapped.bounds, dtype=np.float64).ravel(), 6).tolist())
        return (len(verts), len(faces), bounds, mesh_visual_digest(unwrapped))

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

    def _amp_context(self):
        import torch

        if (
            self._device is not None
            and self._device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
        ):
            return torch.amp.autocast("cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _prepare_target_feats(self, tid: int, mesh: Any, cam_K: np.ndarray | None = None):
        import torch

        unwrapped = self._as_trimesh(mesh)
        if unwrapped is None:
            raise ValueError(f"target_id={tid} 的 mesh 为空或无效")
        sig = self._mesh_signature(unwrapped)
        K_use = (
            np.asarray(cam_K, dtype=np.float64).reshape(3, 3)
            if cam_K is not None
            else _DEFAULT_RENDER_K
        )
        cached = self._ref_feats_cache.get(tid)
        if cached is not None and (
            cached[0] == sig
            or (isinstance(cached[0], tuple) and len(cached[0]) == 3 and cached[0] == sig[:3])
        ):
            return cached[1]

        mesh_copy = unwrapped.copy()

        extents = np.asarray(mesh_copy.extents, dtype=np.float64)
        diameter = float(np.linalg.norm(extents))
        if diameter > 10.0:
            mesh_copy.apply_scale(0.001)
            diameter *= 0.001

        re_center = np.eye(4, dtype=np.float64)
        re_center[:3, 3] = -np.asarray(mesh_copy.bounding_box.centroid, dtype=np.float64)

        radius = adaptive_template_radius(diameter)
        poses = self._predefined_poses.copy()
        poses[:, :3, 3] = (poses[:, :3, 3] / 1000.0) * radius

        fx, fy = float(K_use[0, 0]), float(K_use[1, 1])
        cx, cy = float(K_use[0, 2]), float(K_use[1, 2])
        img_w = max(320, int(round(cx * 2.0))) if cam_K is not None and 200.0 <= cx <= 1000.0 else 640
        img_h = max(240, int(round(cy * 2.0))) if cam_K is not None and 150.0 <= cy <= 800.0 else 480

        proposal_processor = self._crop_resize_pad_cls(224)
        rendered_rgba = None
        try:
            try:
                from online.cnos_service import _render_templates_nvdiffrast
            except ImportError:
                from src.online.cnos_service import _render_templates_nvdiffrast
            img_w_g = (img_w // 8) * 8
            img_h_g = (img_h // 8) * 8
            rendered_rgba = _render_templates_nvdiffrast(
                mesh=mesh_copy,
                obj_poses=poses,
                img_size=[img_h_g, img_w_g],
                intrinsic=K_use,
                light_intensity=1.0,
                re_center_transform=re_center,
            )
        except torch.cuda.OutOfMemoryError:
            raise
        except Exception as exc_nv:
            logging.debug(f"CnosReDetector nvdiffrast 模板渲染回退 pyrender：{exc_nv}")
            rendered_rgba = None

        if rendered_rgba is None or len(rendered_rgba) != poses.shape[0]:
            import pyrender

            cam_pose = np.eye(4, dtype=np.float64)
            cam_pose[1, 1] = -1.0
            cam_pose[2, 2] = -1.0

            amb = float(DEFAULT_CNOS_AMBIENT_LIGHT)
            scene = pyrender.Scene(
                bg_color=np.array([0.0, 0.0, 0.0, 0.0]),
                ambient_light=np.array([amb, amb, amb, 1.0]),
            )
            light = pyrender.SpotLight(
                color=np.ones(3),
                intensity=1.2,
                innerConeAngle=np.pi / 8.0,
                outerConeAngle=np.pi / 3.0,
            )
            scene.add(light, pose=cam_pose)
            fill_pose = cam_pose.copy()
            ang = np.deg2rad(35.0)
            rot_fill = np.array([
                [np.cos(ang), 0.0, np.sin(ang)],
                [0.0, 1.0, 0.0],
                [-np.sin(ang), 0.0, np.cos(ang)],
            ], dtype=np.float64)
            fill_pose[:3, :3] = fill_pose[:3, :3] @ rot_fill
            scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=0.8), pose=fill_pose)

            camera = pyrender.IntrinsicsCamera(fx=fx, fy=fy, cx=cx, cy=cy, znear=0.05, zfar=100000.0)
            scene.add(camera, pose=cam_pose)

            pymesh = pyrender.Mesh.from_trimesh(mesh_copy)
            cad_node = scene.add(pymesh, pose=np.eye(4), name="cad")

            rendered_rgba = []
            renderer = pyrender.OffscreenRenderer(img_w, img_h)
            try:
                for idx_frame in range(poses.shape[0]):
                    scene.set_pose(cad_node, poses[idx_frame] @ re_center)
                    rgba, _ = renderer.render(scene, pyrender.constants.RenderFlags.RGBA)
                    rendered_rgba.append(np.ascontiguousarray(rgba, dtype=np.uint8))
            finally:
                renderer.delete()

        # 与查询分支严格一致的归一化预处理（先 ImageNet 归一化再按 alpha 置 0.0 背景并补边）
        templates_norm = preprocess_rgba_templates_to_norm_tensors(
            rendered_rgba, proposal_processor, self._device
        )
        if templates_norm is None or templates_norm.shape[0] == 0:
            raise RuntimeError(f"target_id={tid} 的纯内存模板渲染全部为空")

        patch_feats = None
        patch_fg = None
        with torch.inference_mode(), self._amp_context():
            if callable(getattr(self._model.descriptor_model, "compute_cls_and_patch_features", None)):
                ref_feats, pf_raw, fg_raw = self._run_with_det_fallback(
                    lambda: self._model.descriptor_model.compute_cls_and_patch_features(templates_norm)
                )
                if pf_raw is not None:
                    patch_feats = pf_raw.detach().clone()
                    patch_fg = fg_raw.detach().clone()
            else:
                ref_feats = self._run_with_det_fallback(
                    lambda: self._model.descriptor_model.compute_features(
                        templates_norm, token_name="x_norm_clstoken"
                    )
                )
            if ref_feats.is_floating_point() and ref_feats.dtype != torch.float32:
                ref_feats = ref_feats.float()
        self._ref_feats_cache[tid] = (sig, ref_feats)
        if patch_feats is not None and patch_fg is not None:
            self._ref_patch_cache[tid] = (sig, patch_feats, patch_fg)
        else:
            self._ref_patch_cache.pop(tid, None)
        return ref_feats

    @staticmethod
    def _mask_iou_bool(m1: np.ndarray, m2: np.ndarray) -> float:
        inter = int(np.count_nonzero(m1 & m2))
        if inter == 0:
            return 0.0
        union = int(np.count_nonzero(m1 | m2))
        return float(inter / union) if union > 0 else 0.0

    def detect(
        self,
        rgb: np.ndarray,
        target_ids: list[int],
        meshes: dict[int, Any],
        cam_K: np.ndarray | None = None,
        *,
        exclude_mask: np.ndarray | None = None,
        all_obj_ids: list[int] | None = None,
    ) -> dict[int, np.ndarray]:
        if not target_ids:
            return {}
        rgb_u8 = np.asarray(rgb, dtype=np.uint8)
        if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
            raise ValueError(f"CnosReDetector.detect 期望 H×W×3 uint8 RGB 图像，收到 shape={rgb_u8.shape}")
        if not self._ensure_loaded():
            return {}
        if getattr(self, "_offloaded", False):
            self.restore_to_gpu()

        import torch

        ordered_ids = [int(tid) for tid in dict.fromkeys(int(x) for x in target_ids)]
        target_set = set(ordered_ids)
        # 全类别竞争集合：包含丢失目标与场景其余物体，防止丢失目标误匹配到仍在追踪或外观相近的物体上
        catalog_ids = list(ordered_ids)
        if all_obj_ids is not None:
            for cid in all_obj_ids:
                cid_i = int(cid)
                if cid_i not in target_set and meshes.get(cid_i) is not None:
                    catalog_ids.append(cid_i)
        else:
            for cid in sorted(meshes.keys()):
                cid_i = int(cid)
                if cid_i not in target_set and meshes.get(cid_i) is not None:
                    catalog_ids.append(cid_i)

        ref_feats_by_id: dict[int, Any] = {}
        for tid in catalog_ids:
            mesh = self._as_trimesh(meshes.get(tid))
            if mesh is None:
                if tid in target_set:
                    logging.warning(f"CnosReDetector: 缺少 target_id={tid} 的有效 mesh，跳过")
                continue
            ref_feats_by_id[tid] = self._prepare_target_feats(tid, mesh, cam_K=cam_K)
        active_target_ids = [tid for tid in ordered_ids if tid in ref_feats_by_id]
        if not active_target_ids:
            return {}

        has_stab = hasattr(self._model.segmentor_model, "stability_score_thresh")
        prev_stab = getattr(self._model.segmentor_model, "stability_score_thresh", None) if has_stab else None
        if has_stab:
            self._model.segmentor_model.stability_score_thresh = self.stability_score_thresh

        try:
            H_in, W_in = rgb_u8.shape[:2]
            vpm_redet = None
            if exclude_mask is not None:
                ex = np.asarray(exclude_mask) > 0
                if ex.shape[:2] == (H_in, W_in) and np.any(ex):
                    k11 = np.ones((11, 11), dtype=np.uint8)
                    ex_in = cv2.erode(ex.astype(np.uint8), k11, iterations=1) > 0
                    if np.any(ex_in) and float(np.count_nonzero(~ex_in)) >= 0.04 * float(H_in * W_in):
                        vpm_redet = ~ex_in

            def _forward_proposals():
                with torch.inference_mode(), self._amp_context():
                    if vpm_redet is not None:
                        try:
                            sig = inspect.signature(self._model.segmentor_model.generate_masks)
                            if "valid_prompt_mask" in sig.parameters:
                                raw_proposals = self._model.segmentor_model.generate_masks(
                                    rgb_u8, valid_prompt_mask=vpm_redet
                                )
                            else:
                                raw_proposals = self._model.segmentor_model.generate_masks(rgb_u8)
                        except (TypeError, ValueError):
                            raw_proposals = self._model.segmentor_model.generate_masks(rgb_u8)
                    else:
                        raw_proposals = self._model.segmentor_model.generate_masks(rgb_u8)
                    detections = self._detections_cls(raw_proposals)
                    if len(detections) == 0:
                        return None, None
                    H, W = rgb_u8.shape[:2]
                    min_area = max(16, int(1e-4 * H * W))
                    if H * W >= 100_000:
                        min_area = max(min_area, DEFAULT_CNOS_MIN_MASK_REGION_AREA)
                    areas = detections.masks.reshape(len(detections), -1).sum(dim=-1)
                    valid_idx = torch.nonzero(areas >= min_area, as_tuple=False).reshape(-1)
                    if len(valid_idx) == 0:
                        return None, None
                    detections.filter(valid_idx)
                    descriptors = self._model.descriptor_model.forward(rgb_u8, detections)
                    return detections, descriptors

            detections, descriptors = self._run_with_det_fallback(_forward_proposals)
        finally:
            if has_stab and prev_stab is not None:
                self._model.segmentor_model.stability_score_thresh = prev_stab

        if detections is None or len(detections) == 0 or descriptors is None:
            return {}

        # 若传入正常活跃追踪物体的掩码并集，先屏蔽与活跃物体高度重叠的候选提案
        n_props = len(detections)
        prop_masks_np = (detections.masks.detach().cpu().numpy() > 0)
        excluded_props: set[int] = set()
        if exclude_mask is not None:
            excl_bool = np.asarray(exclude_mask) > 0
            if excl_bool.shape == prop_masks_np.shape[1:] and np.any(excl_bool):
                for p_i in range(n_props):
                    pm = prop_masks_np[p_i]
                    p_area = int(np.count_nonzero(pm))
                    if p_area == 0:
                        excluded_props.add(p_i)
                        continue
                    ov = int(np.count_nonzero(pm & excl_bool))
                    # 仅排除与活跃物体高度重合（>65%）的提案，避免紧邻遮挡物体因边缘贴合被误排除
                    if (ov / float(p_area)) > 0.65:
                        excluded_props.add(p_i)

        # 计算全类别得分矩阵 [n_catalog, n_props] 用于全类别 argmax 竞争 + Top-K Patch 精排
        scores_by_id: dict[int, Any] = {}
        topk_tpl_by_id: dict[int, Any] = {}
        with torch.inference_mode():
            desc_f = (
                descriptors.float()
                if descriptors.is_floating_point() and descriptors.dtype != torch.float32
                else descriptors
            )
            for tid, ref_feats in ref_feats_by_id.items():
                ref_f = (
                    ref_feats.float()
                    if ref_feats.is_floating_point() and ref_feats.dtype != torch.float32
                    else ref_feats
                )
                scores = self._metric(desc_f[:, None, :], ref_f[None, :, :])
                k_tpl = min(DEFAULT_CNOS_TOP_K_AGG, int(ref_f.shape[0]))
                topk_vals, topk_idx = torch.topk(scores, k=k_tpl, dim=-1)
                scores_by_id[tid] = topk_vals.mean(dim=-1)
                topk_tpl_by_id[tid] = topk_idx

            # 对候选提案中进入任意目标 Top-K 的提案执行一次批量 DINOv3 Patch 局部精排
            patch_cache = getattr(self, "_ref_patch_cache", {})
            can_patch = (
                bool(patch_cache)
                and callable(getattr(self._model.descriptor_model, "process_rgb_proposals", None))
                and callable(getattr(self._model.descriptor_model, "compute_cls_and_patch_features", None))
            )
            if can_patch:
                rerank_set: set[int] = set()
                for tid in active_target_ids:
                    if tid in patch_cache:
                        k_rr = min(DEFAULT_CNOS_PATCH_RERANK_TOP_K, n_props)
                        _, rr_idx = torch.topk(scores_by_id[tid], k=k_rr, dim=-1)
                        for pi in rr_idx.tolist():
                            if pi not in excluded_props:
                                rerank_set.add(int(pi))
                if rerank_set:
                    rr_list = sorted(rerank_set)
                    rr_t = torch.tensor(rr_list, dtype=torch.long, device=detections.masks.device)
                    try:
                        with self._amp_context():
                            sub_crops = self._run_with_det_fallback(
                                lambda: self._model.descriptor_model.process_rgb_proposals(
                                    rgb_u8, detections.masks[rr_t], detections.boxes[rr_t]
                                )
                            )
                            _, q_patches, q_fg = self._run_with_det_fallback(
                                lambda: self._model.descriptor_model.compute_cls_and_patch_features(sub_crops)
                            )
                        if q_patches is not None:
                            w_p = float(DEFAULT_CNOS_PATCH_RERANK_WEIGHT)
                            for tid, p_entry in patch_cache.items():
                                if tid not in scores_by_id:
                                    continue
                                ref_entry = self._ref_feats_cache.get(tid)
                                p_sig, ref_p, ref_fg = p_entry
                                if ref_entry is not None and ref_entry[0] != p_sig:
                                    continue
                                updated = scores_by_id[tid].clone()
                                for local_i, prop_i in enumerate(rr_list):
                                    ps = compute_patch_match_score(
                                        q_patches[local_i], q_fg[local_i],
                                        ref_p, ref_fg, topk_tpl_by_id[tid][prop_i],
                                    )
                                    updated[prop_i] = (1.0 - w_p) * updated[prop_i] + w_p * ps
                                scores_by_id[tid] = updated
                    except torch.cuda.OutOfMemoryError:
                        raise
                    except Exception as exc:
                        logging.debug(f"CnosReDetector patch 精排跳过：{exc}")

            # 全类别最佳归属检查：若其他目录物体在该提案上得分明显更高（>+0.03），禁止丢失物体抢占
            all_tids = list(scores_by_id.keys())
            score_mat = torch.stack([scores_by_id[t] for t in all_tids], dim=0).detach().cpu().numpy()  # [C, P]
            tid_to_row = {t: r for r, t in enumerate(all_tids)}

        # 每类先做掩码 NMS（消除 SAM2 同物体多层重叠提案），再汇总全局贪心分配
        candidates: list[tuple[float, int, int]] = []
        non_target_rows = [r for t_c, r in tid_to_row.items() if t_c not in target_set]
        for tid in active_target_ids:
            row = tid_to_row[tid]
            col_scores = score_mat[row]
            # 按分数降序遍历，筛去被活跃物体屏蔽、或被其他类别明显胜出、或低于阈值的提案
            order = np.argsort(-col_scores)
            kept_for_tid: list[tuple[float, int]] = []
            for prop_idx in order.tolist():
                if prop_idx in excluded_props:
                    continue
                val = float(col_scores[prop_idx])
                if val <= self.conf_threshold:
                    break
                # 活跃目录竞争：若该提案对当前不在 lost target 集合中的其他场景物体得分显著更高，禁止丢失物体抢占
                if non_target_rows:
                    best_non_target = float(np.max(score_mat[non_target_rows, prop_idx]))
                    if best_non_target > val + 0.03:
                        continue
                # 类别内掩码 NMS (0.25)
                pm = prop_masks_np[prop_idx]
                if any(self._mask_iou_bool(pm, prop_masks_np[k_idx]) > DEFAULT_CNOS_NMS_IOU_THRESH for _, k_idx in kept_for_tid):
                    continue
                kept_for_tid.append((val, prop_idx))
                if self.num_max_dets > 0 and len(kept_for_tid) >= self.num_max_dets:
                    break
            for val, prop_idx in kept_for_tid:
                candidates.append((val, -tid, -prop_idx))

        if not candidates:
            return {}

        # 全局贪心分配 + 跨物体掩码重叠抑制（彻底杜绝相似物体各自拿走同一物理物体的重叠子掩码）
        candidates.sort(reverse=True)
        results: dict[int, np.ndarray] = {}
        used_props: set[int] = set()
        used_masks: list[np.ndarray] = []
        for _, neg_tid, neg_prop in candidates:
            tid = -neg_tid
            prop_idx = -neg_prop
            if tid in results or prop_idx in used_props:
                continue
            mask_bool = prop_masks_np[prop_idx].astype(bool, copy=True)
            if not np.any(mask_bool):
                continue
            # 跨物体 IoU 重叠抑制（0.50）
            if any(self._mask_iou_bool(mask_bool, um) > DEFAULT_CNOS_CROSS_OBJ_IOU_THRESH for um in used_masks):
                continue
            results[tid] = mask_bool
            used_props.add(prop_idx)
            used_masks.append(mask_bool)
            if len(results) == len(active_target_ids):
                break
        return results
