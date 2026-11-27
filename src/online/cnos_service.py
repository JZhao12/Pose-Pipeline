"""内存态 CNOS (SAM 2.1 + DINOv3) 在线分割与模板渲染服务。

相比早期 myenv2.0 的关键改进：
1. 全局单次加载 SAM 2.1 + DINOv3 模型并常驻显存，切换物体只加载/计算模板特征。
2. 全程使用 Pose-Pipeline 修复后的 cnosv2 逻辑：
   - 模板渲染在 mm->m 自动缩放后计算居中变换；
   - 模板特征计算施加 RGBA alpha 预乘与 ImageNet 归一化（与查询分支严格一致）；
   - 先挂载 scores 再按 conf_threshold 过滤，杜绝长度错位；
   - 0-proposal 与 0-detection 显式报错并提示最高得分；
   - 通过 Hydra `initialize_config_dir` + overrides 传绝对路径，无需 `os.chdir` 或软链接 hack。
3. 零磁盘中转实时分割：直接输入内存 RGB 数组，返回内存 mask 与可视化叠加图。
4. 模板图片与参考特征按物体名缓存到 `cache/templates/<obj>/` 并带指纹校验，避免重复渲染。
"""
import contextlib
import glob
import json
import logging
import os
import shutil
import sys
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from .assets import DEFAULT_CACHE_DIR, REPO_ROOT, mesh_fingerprint
from utils.pose_utils import LOST_BBOX, mask_to_bbox

# 确保 pyrender 默认走无头 EGL，不影响 Qt GUI 平台插件
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

CNOS_DIR = os.path.join(REPO_ROOT, "cnosv2")
PREDEFINED_POSES_PATH = os.path.join(
    CNOS_DIR, "src", "poses", "predefined_poses", "obj_poses_level0.npy"
)
# 当模型或预处理版本升级时递增，自动使旧特征缓存失效
FEATURE_CACHE_SCHEMA_VERSION = 2

DEFAULT_RENDER_K = np.array(
    [
        [572.4114, 0.0, 325.2611],
        [0.0, 573.57043, 242.04899],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


@dataclass(frozen=True)
class TemplateRenderConfig:
    """模板渲染参数。"""
    radius: float = 0.4
    light_intensity: float = 1.0
    img_size: Tuple[int, int] = (480, 640)  # (H, W)


@dataclass
class SegmentResult:
    """单次在线 CNOS 分割的内存返回结果。"""
    mask: np.ndarray                # H×W uint8 (0/1 二值掩码)
    overlay_rgb: np.ndarray         # H×W×3 uint8 RGB 分割叠加图
    best_score: float               # 最高分检测的余弦相似度
    bbox_xywh: List[int]            # [x, y, w, h]
    num_proposals: int              # SAM 2.1 产生的总提案数
    num_matched: int                # 超过 conf_threshold 的检测数
    elapsed_ms: float               # 本次分割耗时 (ms)


@contextlib.contextmanager
def _cnos_import_context(cnos_dir: str = CNOS_DIR):
    """临时将 `cnosv2` 置于导入搜索首位，并剔除主仓库根路径，彻底避免 PEP 420 `src.utils` 命名空间冲突。

    说明：主仓库 `src/utils/` 含 `__init__.py`（regular package），而 `cnosv2/src/utils/` 无 `__init__.py`
    （namespace package）。按 PEP 420 规则，只要 `REPO_ROOT`（或指向它的 `""`/`.`）还在 `sys.path` 中，
    `import src.utils.inout` 就会错误命中主仓库的 `src/utils`；在导入阶段临时剔除主仓库根路径即可根治。
    """
    import importlib

    abs_cnos = os.path.abspath(cnos_dir)
    abs_repo = os.path.abspath(REPO_ROOT)
    if not os.path.isdir(abs_cnos):
        raise FileNotFoundError(f"找不到 cnosv2 目录：{abs_cnos}")

    saved_path = list(sys.path)
    saved_src_modules: Dict[str, object] = {}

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

    # 剔除指向主仓库根的条目（含 "" 和 "."）与重复的 abs_cnos，防止 PEP 420 合并到主仓库 src/
    filtered_path = []
    for p in sys.path:
        ap = os.path.abspath(p or ".")
        if ap in (abs_repo, abs_cnos):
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


def render_mask_overlay(
    rgb: np.ndarray,
    masks: List[np.ndarray],
    scores: Optional[List[float]] = None,
    alpha: float = 0.45,
) -> np.ndarray:
    """纯内存生成高对比度分割叠加预览图（灰度底图 + 彩色掩码 + 白色轮廓 + 分数标注）。"""
    rgb_u8 = np.asarray(rgb, dtype=np.uint8)
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32)

    palette = [
        (0, 230, 255),
        (50, 255, 100),
        (255, 180, 0),
        (255, 80, 180),
        (140, 140, 255),
    ]

    for idx, raw_mask in enumerate(masks):
        m = np.asarray(raw_mask) > 0
        if not m.any():
            continue
        color = np.array(palette[idx % len(palette)], dtype=np.float32)
        canvas[m] = alpha * color + (1.0 - alpha) * canvas[m]

        # 用形态学梯度提取 2px 轮廓，比 skimage.canny 快得多且无额外依赖开销
        m_u8 = m.astype(np.uint8) * 255
        kernel = np.ones((3, 3), np.uint8)
        edge = cv2.morphologyEx(m_u8, cv2.MORPH_GRADIENT, kernel) > 0
        canvas[edge] = 255.0

    out = np.clip(canvas, 0, 255).astype(np.uint8)
    if masks and scores:
        bbox = mask_to_bbox(masks[0])
        if bbox != list(LOST_BBOX):
            x, y, w, h = bbox
            cv2.rectangle(out, (x, y), (x + w, y + h), (0, 255, 255), 2)
            label = f"score={scores[0]:.3f}"
            ty = max(20, y - 6)
            cv2.putText(
                out,
                label,
                (x, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                out,
                label,
                (x, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return out


@contextlib.contextmanager
def _relaxed_determinism():
    """在 SAM 2.1 / DINOv3 推理期间放宽严格确定性告警。

    原因：FoundationPose.register() 内部会调用 set_seed(0) 开启全局
    `torch.use_deterministic_algorithms(True, warn_only=False)`；若用户之后再次点击
    Segment，SAM 2.1 某些非确定性算子可能触发 RuntimeError。
    """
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


def _meta_matches(existing: Dict, expected: Dict) -> bool:
    if not isinstance(existing, dict):
        return False
    if existing.get("schema_version") != expected.get("schema_version"):
        return False
    if existing.get("mesh") != expected.get("mesh"):
        return False
    if abs(float(existing.get("radius", -1.0)) - float(expected["radius"])) > 1e-6:
        return False
    if abs(float(existing.get("light_intensity", -1.0)) - float(expected["light_intensity"])) > 1e-6:
        return False
    if list(existing.get("img_size", [])) != list(expected["img_size"]):
        return False
    old_K = existing.get("K")
    new_K = expected.get("K")
    if old_K is None or new_K is None:
        return False
    return bool(np.allclose(np.asarray(old_K, dtype=np.float64), np.asarray(new_K, dtype=np.float64), atol=1e-2))


class CNOSService:
    """常驻内存的 CNOS (SAM 2.1 + DINOv3) 模板管理与实时分割服务。"""

    def __init__(
        self,
        *,
        cnos_dir: str = CNOS_DIR,
        cache_dir: str = DEFAULT_CACHE_DIR,
        default_stability_score_thresh: float = 0.8,
        device: Optional[str] = None,
    ):
        self.cnos_dir = os.path.abspath(cnos_dir)
        self.cache_dir = os.path.abspath(cache_dir)
        self.default_stability_score_thresh = float(default_stability_score_thresh)
        self._preferred_device = device

        self._model = None
        self._metric = None
        self._device = None
        self._detections_cls = None
        self._crop_resize_pad_cls = None
        self._ref_feats_cache: Dict[str, Tuple[Dict, object]] = {}

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def ensure_loaded(self, status_cb: Optional[Callable[[str], None]] = None) -> None:
        """懒加载 SAM 2.1 + DINOv3 模型（整个进程只执行一次）。"""
        if self._model is not None:
            return

        if status_cb:
            status_cb("正在加载 CNOS 模型 (SAM 2.1 + DINOv3)...")

        import torch
        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from hydra.utils import instantiate

        sam2_repo = os.path.join(self.cnos_dir, "sam2_repo")
        dinov3_repo = os.path.join(self.cnos_dir, "dinov3_repo")
        config_dir = os.path.join(self.cnos_dir, "configs")
        if not os.path.isdir(sam2_repo):
            raise FileNotFoundError(f"缺少 SAM2 仓库：{sam2_repo}")
        if not os.path.isdir(dinov3_repo):
            raise FileNotFoundError(f"缺少 DINOv3 仓库：{dinov3_repo}")

        with _cnos_import_context(self.cnos_dir):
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
                    job_name="cnos_online",
                ):
                    cfg = compose(
                        config_name="run_inference.yaml",
                        overrides=[
                            f"user.sam2_repo={sam2_repo}",
                            f"user.dinov3_repo={dinov3_repo}",
                        ],
                    )
                if "fast_sam" not in str(cfg.model.segmentor_model._target_):
                    cfg.model.segmentor_model.stability_score_thresh = self.default_stability_score_thresh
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
            model.segmentor_model.model.setup_model(device=device, verbose=True)

        self._model = model
        self._metric = Similarity()
        self._device = device
        self._detections_cls = Detections
        self._crop_resize_pad_cls = CropResizePad
        logging.info(f"CNOS 模型已加载到 {device}")

    def render_templates(
        self,
        obj_name: str,
        mesh_path: str,
        *,
        K: Optional[np.ndarray] = None,
        render_cfg: Optional[TemplateRenderConfig] = None,
        force: bool = False,
        status_cb: Optional[Callable[[str], None]] = None,
    ) -> Tuple[str, Dict]:
        """按需渲染 42 视角模板到 `cache/templates/<obj_name>/`，命中缓存则跳过。"""
        cfg = render_cfg or TemplateRenderConfig()
        intrinsic = DEFAULT_RENDER_K.copy() if K is None else np.asarray(K, dtype=np.float64).reshape(3, 3)

        template_dir = os.path.join(self.cache_dir, obj_name)
        meta_path = os.path.join(template_dir, "meta.json")
        poses_path = os.path.join(
            self.cnos_dir, "src", "poses", "predefined_poses", "obj_poses_level0.npy"
        )
        poses = np.load(poses_path)
        n_views = int(poses.shape[0])

        expected_meta = {
            "schema_version": FEATURE_CACHE_SCHEMA_VERSION,
            "mesh": mesh_fingerprint(mesh_path),
            "radius": float(cfg.radius),
            "light_intensity": float(cfg.light_intensity),
            "img_size": [int(cfg.img_size[0]), int(cfg.img_size[1])],
            "K": intrinsic.tolist(),
            "num_views": n_views,
        }

        if not force and os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    existing_meta = json.load(f)
                pngs = sorted(glob.glob(os.path.join(template_dir, "*.png")))
                if len(pngs) == n_views and _meta_matches(existing_meta, expected_meta):
                    if status_cb:
                        status_cb(f"复用模板缓存 ({n_views} 视角): {obj_name}")
                    return template_dir, expected_meta
            except Exception as e:
                logging.warning(f"读取模板缓存元信息失败，将重新渲染：{e}")

        if status_cb:
            status_cb(f"正在渲染 {obj_name} 的 {n_views} 个视角模板...")

        # 安全清理旧缓存目录（绝不使用 os.system rm -rf）
        if os.path.isdir(template_dir):
            shutil.rmtree(template_dir)
        os.makedirs(template_dir, exist_ok=True)

        import pyrender
        import trimesh

        with _cnos_import_context(self.cnos_dir):
            from src.poses.pyrender import render as pyrender_render
            from src.utils.trimesh_utils import as_mesh, get_obj_diameter

        poses = poses.copy()
        poses[:, :3, 3] = poses[:, :3, 3] / 1000.0
        if cfg.radius != 1.0:
            poses[:, :3, 3] = poses[:, :3, 3] * float(cfg.radius)

        mesh = trimesh.load_mesh(mesh_path)
        diameter = get_obj_diameter(mesh_path)
        if diameter > 10.0:
            logging.info(f"{obj_name}: 网格直径 {diameter:.1f} > 10，模板渲染自动按 mm->m (×0.001) 缩放")
            mesh.apply_scale(0.001)

        re_center_transform = np.eye(4, dtype=np.float64)
        re_center_transform[:3, 3] = -mesh.bounding_box.centroid
        pymesh = pyrender.Mesh.from_trimesh(as_mesh(mesh))

        pyrender_render(
            mesh=pymesh,
            output_dir=template_dir,
            obj_poses=poses,
            img_size=[int(cfg.img_size[0]), int(cfg.img_size[1])],
            intrinsic=intrinsic,
            light_itensity=float(cfg.light_intensity),
            re_center_transform=re_center_transform,
        )

        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(expected_meta, f, indent=2)

        if status_cb:
            status_cb(f"模板渲染完成 ({n_views} 视角): {obj_name}")
        return template_dir, expected_meta

    def prepare_object(
        self,
        obj_name: str,
        mesh_path: str,
        *,
        K: Optional[np.ndarray] = None,
        render_cfg: Optional[TemplateRenderConfig] = None,
        force_rerender: bool = False,
        status_cb: Optional[Callable[[str], None]] = None,
    ):
        """确保物体模板已渲染且 DINOv3 参考特征已在显存就绪。"""
        self.ensure_loaded(status_cb=status_cb)
        template_dir, expected_meta = self.render_templates(
            obj_name=obj_name,
            mesh_path=mesh_path,
            K=K,
            render_cfg=render_cfg,
            force=force_rerender,
            status_cb=status_cb,
        )

        # 1. 命中进程内显存缓存
        cached = self._ref_feats_cache.get(obj_name)
        if not force_rerender and cached is not None:
            cached_meta, cached_feats = cached
            if _meta_matches(cached_meta, expected_meta):
                if status_cb:
                    status_cb(f"复用内存模板特征: {obj_name} {tuple(cached_feats.shape)}")
                return cached_feats

        import torch
        import torchvision.transforms as T

        # 2. 命中磁盘特征缓存
        feats_path = os.path.join(template_dir, "ref_feats.pt")
        if not force_rerender and os.path.isfile(feats_path):
            try:
                payload = torch.load(feats_path, map_location=self._device, weights_only=False)
                if (
                    isinstance(payload, dict)
                    and _meta_matches(payload.get("meta", {}), expected_meta)
                    and torch.is_tensor(payload.get("feats"))
                ):
                    ref_feats = payload["feats"].to(self._device)
                    self._ref_feats_cache[obj_name] = (expected_meta, ref_feats)
                    if status_cb:
                        status_cb(f"复用磁盘模板特征缓存: {obj_name} {tuple(ref_feats.shape)}")
                    return ref_feats
            except Exception as e:
                logging.warning(f"读取特征缓存失败，将重新提取：{e}")

        # 3. 提取 DINOv3 参考特征（与 inference_custom.py 保持严格一致：RGBA 预乘 + ImageNet 归一化）
        if status_cb:
            status_cb(f"正在提取 {obj_name} 的 DINOv3 模板特征...")

        template_paths = sorted(glob.glob(os.path.join(template_dir, "*.png")))
        if not template_paths:
            raise FileNotFoundError(f"模板目录为空：{template_dir}")

        boxes, templates = [], []
        for path in template_paths:
            with Image.open(path) as image:
                bbox = image.getbbox()
                if bbox is None:
                    logging.warning(f"跳过空模板：{path}")
                    continue
                boxes.append(bbox)
                if image.mode in ("RGBA", "LA"):
                    rgba = np.array(image.convert("RGBA"), dtype=np.float32)
                    alpha_ch = rgba[..., 3:4] / 255.0
                    rgb_np = (rgba[..., :3] * alpha_ch) / 255.0
                else:
                    rgb_np = np.array(image.convert("RGB"), dtype=np.float32) / 255.0
                templates.append(torch.from_numpy(rgb_np).float())

        if not templates:
            raise RuntimeError(f"{template_dir} 中所有渲染模板均为空，请检查 CAD mesh 与渲染半径")

        templates_t = torch.stack(templates).permute(0, 3, 1, 2)
        boxes_t = torch.tensor(np.array(boxes))
        proposal_processor = self._crop_resize_pad_cls(224)
        templates_cropped = proposal_processor(images=templates_t, boxes=boxes_t).to(self._device)

        imagenet_norm = T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
        templates_norm = imagenet_norm(templates_cropped)

        with torch.no_grad(), _relaxed_determinism():
            ref_feats = self._model.descriptor_model.compute_features(
                templates_norm, token_name="x_norm_clstoken"
            )

        self._ref_feats_cache[obj_name] = (expected_meta, ref_feats)
        try:
            torch.save({"meta": expected_meta, "feats": ref_feats.detach().cpu()}, feats_path)
        except Exception as e:
            logging.warning(f"保存特征缓存失败（不影响运行）：{e}")

        if status_cb:
            status_cb(f"模板特征就绪: {obj_name} {tuple(ref_feats.shape)}")
        return ref_feats

    def segment(
        self,
        color_rgb: np.ndarray,
        obj_name: str,
        *,
        conf_threshold: float = 0.5,
        stability_score_thresh: Optional[float] = None,
        num_max_dets: int = 1,
    ) -> SegmentResult:
        """纯内存实时分割当前帧 RGB 图像，返回最高分物体的 0/1 mask 与叠加图。"""
        if self._model is None:
            raise RuntimeError("CNOS 模型尚未加载，请先调用 prepare_object()")
        if obj_name not in self._ref_feats_cache:
            raise RuntimeError(f"物体 {obj_name} 尚未准备模板特征，请先点击 Initialise")
        if int(num_max_dets) < 1:
            raise ValueError(f"num_max_dets 必须 >= 1，收到 {num_max_dets}")

        rgb = np.asarray(color_rgb, dtype=np.uint8)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f"期望 H×W×3 uint8 RGB 图像，收到 shape={rgb.shape}")

        import torch

        t0 = time.perf_counter()
        _, ref_feats = self._ref_feats_cache[obj_name]

        # 动态更新 SAM2 stability_score_thresh，无需重载模型
        if stability_score_thresh is not None and hasattr(self._model.segmentor_model, "stability_score_thresh"):
            self._model.segmentor_model.stability_score_thresh = float(stability_score_thresh)

        with torch.no_grad(), _relaxed_determinism():
            raw_proposals = self._model.segmentor_model.generate_masks(rgb)
            detections = self._detections_cls(raw_proposals)
            num_proposals = len(detections)
            if num_proposals == 0:
                raise RuntimeError(
                    "SAM 2.1 未生成任何有效候选掩码；请尝试降低 stability_score_thresh 或改善光照"
                )

            descriptors = self._model.descriptor_model.forward(rgb, detections)
            scores = self._metric(descriptors[:, None, :], ref_feats[None, :, :])
            k_tpl = min(5, int(ref_feats.shape[0]))
            score_per_det = torch.topk(scores, k=k_tpl, dim=-1)[0].mean(dim=-1)

            max_score_overall = float(score_per_det.max().item())
            k_det = min(int(num_max_dets), len(score_per_det))
            top_scores, top_indices = torch.topk(score_per_det, k=k_det, dim=-1)

            # 正确顺序：先选 top-k 并挂载 scores，再按阈值过滤，避免字段长度错位
            detections.filter(top_indices)
            detections.add_attribute("scores", top_scores)
            detections.add_attribute("object_ids", torch.zeros_like(top_scores, dtype=torch.long))
            detections.filter(top_scores > float(conf_threshold))

            if len(detections) == 0:
                raise RuntimeError(
                    f"未检测到置信度 > {conf_threshold:.2f} 的目标（当前最高分 {max_score_overall:.3f}，共 {num_proposals} 个提案）；"
                    f"请调整物体姿态或适当降低 conf_threshold"
                )

            detections.to_numpy()

        # 按得分降序排列
        order = np.argsort(-detections.scores)
        masks_sorted = [
            (np.asarray(detections.masks[i]) > 0).astype(np.uint8)
            for i in order
        ]
        scores_sorted = [float(detections.scores[i]) for i in order]

        best_mask = masks_sorted[0]
        best_score = scores_sorted[0]
        bbox_xywh = mask_to_bbox(best_mask)
        overlay_rgb = render_mask_overlay(rgb, masks_sorted, scores_sorted)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return SegmentResult(
            mask=best_mask,
            overlay_rgb=overlay_rgb,
            best_score=best_score,
            bbox_xywh=bbox_xywh,
            num_proposals=num_proposals,
            num_matched=len(masks_sorted),
            elapsed_ms=elapsed_ms,
        )

    def clear_object_cache(self, obj_name: Optional[str] = None) -> None:
        if obj_name is None:
            self._ref_feats_cache.clear()
        else:
            self._ref_feats_cache.pop(obj_name, None)
