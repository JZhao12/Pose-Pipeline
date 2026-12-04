import logging
import os
import sys
import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
import cv2

from utils import visualize_mask, visualize_bbox
from utils.pose_utils import LOST_BBOX

try:
    from config import (
        DEFAULT_CUTIE_MAX_INTERNAL_SIZE,
        DEFAULT_CUTIE_MAX_MEM_FRAMES,
        DEFAULT_CUTIE_MEM_EVERY,
        DEFAULT_CUTIE_SEG_THRESHOLD,
        DEFAULT_CUTIE_USE_LONG_TERM,
        ensure_writable_compile_cache,
        is_torch_compile_enabled,
    )
except ImportError:
    from src.config import (
        DEFAULT_CUTIE_MAX_INTERNAL_SIZE,
        DEFAULT_CUTIE_MAX_MEM_FRAMES,
        DEFAULT_CUTIE_MEM_EVERY,
        DEFAULT_CUTIE_SEG_THRESHOLD,
        DEFAULT_CUTIE_USE_LONG_TERM,
        ensure_writable_compile_cache,
        is_torch_compile_enabled,
    )

proj_path = os.path.join(os.path.dirname(__file__), '..')
cutie_path = os.path.abspath(os.path.join(proj_path, "Cutie"))
if cutie_path not in sys.path:
    sys.path.append(cutie_path)


class Tracker_2D:
    def __init__(self):
        pass

    def initialize(
            self, 
            frame: np.ndarray,
            init_info: Dict[str, np.ndarray], # mask, bbox, etc.  
            mask_visualization_path: str = None,
            bbox_visualization_path: str = None,
    ):
        return list(LOST_BBOX)

    def track(
            self, 
            frame: np.ndarray,
            mask_visualization_path: str = None,
            bbox_visualization_path: str = None,
    ):
        return list(LOST_BBOX)


class Cutie(Tracker_2D):
    def __init__(
            self,
            cutie_seg_threshold: float = DEFAULT_CUTIE_SEG_THRESHOLD,
            erosion_size: int = 5,
            use_amp: bool = True,
            max_internal_size: int = DEFAULT_CUTIE_MAX_INTERNAL_SIZE,
            use_long_term: bool = DEFAULT_CUTIE_USE_LONG_TERM,
            mem_every: int = DEFAULT_CUTIE_MEM_EVERY,
            compile_model: Optional[bool] = None,
    ):
        super().__init__()
        self.cutie_seg_threshold = cutie_seg_threshold
        self.erosion_size = erosion_size
        self.use_amp = bool(use_amp)
        self.max_internal_size = int(max_internal_size)
        self.use_long_term = bool(use_long_term)
        self.mem_every = max(1, int(mem_every))
        self._erosion_kernel = (
            np.ones((self.erosion_size, self.erosion_size), np.uint8)
            if self.erosion_size > 1
            else None
        )

        from hydra import compose, initialize_config_dir
        from hydra.core.global_hydra import GlobalHydra
        from omegaconf import open_dict
        from cutie.model.cutie import CUTIE
        from cutie.inference.utils.args_utils import get_dataset_cfg
        from cutie.inference.inference_core import InferenceCore

        weights = os.path.join(cutie_path, "weights", "cutie-base-mega.pth")
        if not os.path.isfile(weights):
            raise FileNotFoundError(
                f"Cutie 权重缺失：{weights}；运行 `python Cutie/cutie/utils/download_models.py` 下载")
        # 保存并恢复已有 GlobalHydra 上下文，避免破坏外部调用方（如 SAM2/Hydra）
        gh = GlobalHydra.instance()
        prev_hydra = gh.hydra if gh.is_initialized() else None
        try:
            gh.clear()
            with initialize_config_dir(version_base="1.3.2",
                                       config_dir=os.path.join(cutie_path, "cutie", "config"),
                                       job_name="eval_config"):
                cfg = compose(config_name="eval_config")
        finally:
            gh.clear()
            if prev_hydra is not None:
                gh.initialize(prev_hydra)

        with open_dict(cfg):
            cfg["weights"] = weights
        get_dataset_cfg(cfg)
        # get_dataset_cfg 会按 d17-val 覆盖为 use_long_term=False（仅 0.67s 记忆）；此处显式覆盖启用长期记忆
        with open_dict(cfg):
            cfg["use_long_term"] = bool(self.use_long_term)
            cfg["mem_every"] = int(self.mem_every)
            if not self.use_long_term:
                cfg["max_mem_frames"] = int(DEFAULT_CUTIE_MAX_MEM_FRAMES)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.cutie = CUTIE(cfg).to(device).eval()
        self.cutie.load_weights(torch.load(weights, map_location=device))
        self._device = device
        self._preferred_device = device
        self._offloaded = False
        self._compiled = False
        self._compile_requested = compile_model
        self._inference_core_cls = InferenceCore
        self.cutie_processor = None
        self._ema_mask_areas: Dict[int, float] = {}
        self._maybe_compile_model()
        self.reset()

    def _maybe_compile_model(self) -> None:
        """在非确定性 CUDA 环境下对 Cutie 热路径子模块启用 torch.compile（失败自动安全回退）。"""
        if getattr(self, "_compiled", False):
            return
        dev = self._get_device()
        if dev.type != "cuda" or not torch.cuda.is_available():
            return
        det_on = bool(
            hasattr(torch, "are_deterministic_algorithms_enabled")
            and torch.are_deterministic_algorithms_enabled()
        )
        req = getattr(self, "_compile_requested", None)
        should_compile = (bool(req) and not det_on) if req is not None else is_torch_compile_enabled(deterministic=det_on)
        if not should_compile or not hasattr(torch, "compile"):
            return
        try:
            ensure_writable_compile_cache()
            # 仅在 mode="default" 下编译四个热路径模块，规避 CUDAGraph buffer 覆写且零精度损失
            self.cutie.pixel_encoder = torch.compile(self.cutie.pixel_encoder, mode="default")
            self.cutie.mask_decoder = torch.compile(self.cutie.mask_decoder, mode="default")
            self.cutie.object_transformer = torch.compile(self.cutie.object_transformer, mode="default")
            self.cutie.pixel_fuser = torch.compile(self.cutie.pixel_fuser, mode="default")
            self._compiled = True
            logging.info("Cutie 热路径子模块已启用 torch.compile(mode='default')")
        except Exception as exc:
            logging.warning(f"Cutie torch.compile 启用失败，回退 eager 执行：{exc}")

    def reset(self):
        """重置 Cutie 记忆与物体注册表，避免复用同一实例跨序列追踪时残留旧物体 ID。"""
        self.cutie_processor = self._inference_core_cls(self.cutie, cfg=self.cutie.cfg)
        self.cutie_processor.max_internal_size = getattr(self, "max_internal_size", 480)
        self._ema_mask_areas = {}

    def offload_to_cpu(self) -> None:
        """将 Cutie 权重与处理器记忆临时卸载至 CPU，释放显存供 3D 重建使用。"""
        if getattr(self, "_offloaded", False):
            return
        try:
            if hasattr(self, "cutie") and self.cutie is not None:
                self.cutie.to("cpu")
            # 重置 processor 避免悬空 GPU 记忆张量占显存
            self.cutie_processor = None
            self._device = torch.device("cpu")
            self._offloaded = True
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            logging.warning(f"Cutie 卸载至 CPU 失败：{exc}")

    def restore_to_gpu(self, device: Optional[torch.device] = None) -> None:
        """恢复 Cutie 至 GPU（若之前已卸载）。"""
        target = device or getattr(self, "_preferred_device", None) or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        if not getattr(self, "_offloaded", False) and self._get_device() == target:
            if self.cutie_processor is None and hasattr(self, "_inference_core_cls"):
                self.reset()
            return
        if hasattr(self, "cutie") and self.cutie is not None:
            self.cutie.to(target).eval()
        self._device = target
        self._offloaded = False
        if hasattr(self, "_inference_core_cls"):
            self.reset()

    def _sanitize_obj_v(self) -> None:
        """保持 Cutie obj_v 累加状态为 FP32 且有界指数衰减，防止半精度饱和与永久漂移污染。"""
        proc = getattr(self, "cutie_processor", None)
        mem = getattr(proc, "memory", None)
        obj_v = getattr(mem, "obj_v", None)
        if not isinstance(obj_v, dict):
            return
        for k, v in list(obj_v.items()):
            if not torch.is_tensor(v):
                continue
            if v.dtype != torch.float32:
                v = v.float()
                obj_v[k] = v
            if v.ndim >= 3 and v.shape[-1] > 1:
                acc_max = float(v[:, :, -1].max().item())
                if not np.isfinite(acc_max) or not bool(torch.isfinite(v).all().item()):
                    # 原地有限化并重置异常槽位（严禁 pop(k)，否则 Cutie MemoryManager 下一帧 KeyError/None 崩溃）
                    torch.nan_to_num_(v, nan=0.0, posinf=0.0, neginf=0.0)
                    v[:, :, -1].clamp_(min=1e-6, max=40.0)
                elif acc_max > 40.0:
                    # 分子与分母同比例缩放，保持均值不变且赋予后续观测合理权重
                    v.mul_(0.75)

    @staticmethod
    def _validate_frame(frame: np.ndarray):
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError(
                f"Cutie 期望 H×W×3 uint8 RGB 图像，收到 type={type(frame).__name__}, "
                f"shape={getattr(frame, 'shape', None)}, dtype={getattr(frame, 'dtype', None)}"
            )

    def _get_device(self) -> torch.device:
        cached = getattr(self, "_device", None)
        if cached is not None:
            return cached
        try:
            dev = next(self.cutie.parameters()).device
            self._device = dev
            return dev
        except (AttributeError, StopIteration):
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def _frame_to_tensor(frame: np.ndarray, device: torch.device) -> torch.Tensor:
        """uint8 HWC 直接传至目标设备再在设备上归一化为 float32 CHW（省 3× PCIe 带宽与 CPU 转换）。"""
        arr = np.ascontiguousarray(frame)
        t = torch.from_numpy(arr)
        if device.type == "cuda":
            t = t.to(device=device, non_blocking=True)
        else:
            t = t.to(device=device)
        return t.permute(2, 0, 1).float().mul_(1.0 / 255.0)

    def _amp_context(self, device: torch.device, frame_hw: Tuple[int, int] | None = None):
        # 实测 480p (307k px) 下 Cutie 频繁切换内部 autocast(False) guard 使 FP16 反而慢 ~2ms，
        # 而高分辨率 (>400k px, 如 720p/1080p) 下 FP16 稳定提速 ~2-11ms。
        enabled = bool(getattr(self, "use_amp", True)) and device.type == "cuda"
        if enabled and frame_hw is not None:
            h, w = int(frame_hw[0]), int(frame_hw[1])
            if h * w <= 400_000:
                enabled = False
        return torch.amp.autocast("cuda", dtype=torch.float16, enabled=enabled)

    def initialize(
            self, 
            init_frame: np.ndarray,
            init_info: Dict[str, np.ndarray], # mask, bbox, etc.  
            mask_visualization_path: str = None,
            bbox_visualization_path: str = None,
    )->List[int]:
        self._validate_frame(init_frame)
        raw_mask = np.asarray(init_info['mask'])
        if raw_mask.shape[:2] != init_frame.shape[:2]:
            raise ValueError(
                f"Cutie.initialize 首帧 mask 尺寸 {raw_mask.shape[:2]} 与图像尺寸 {init_frame.shape[:2]} 不一致"
            )
        objects = np.unique(raw_mask)
        # background "0" does not count as an object
        objects = objects[objects != 0].astype(int).tolist()
        if not objects:
            raise ValueError("Cutie.initialize 收到全零首帧 mask，缺少有效前景目标")

        if getattr(self, "_offloaded", False):
            self.restore_to_gpu()
        self.reset()
        device = self._get_device()

        with torch.inference_mode(), self._amp_context(device, init_frame.shape[:2]):
            init_frame_tensor = self._frame_to_tensor(init_frame, device)
            init_mask_tensor = torch.from_numpy(np.ascontiguousarray(raw_mask, dtype=np.uint8)).to(
                device=device, non_blocking=(device.type == "cuda")
            )

            output_prob = self.cutie_processor.step(init_frame_tensor, init_mask_tensor, objects=objects)
            self._sanitize_obj_v()

            # convert output probabilities to an object mask
            mask = self.cutie_processor.output_prob_to_mask(self._threshold_prob(output_prob, self.cutie_seg_threshold))

            mask_np = mask.to(torch.uint8).cpu().numpy()

        ema = getattr(self, "_ema_mask_areas", None)
        if isinstance(ema, dict):
            for oid in objects:
                area = float(np.count_nonzero(mask_np == oid))
                if area > 0.0:
                    ema[int(oid)] = area

        bbox_xywh = self._parse_output(mask_np)

        if mask_visualization_path is not None or bbox_visualization_path is not None:
            init_frame_vis = init_frame.copy()
            if mask_visualization_path is not None:
                visualize_mask(init_frame_vis, (mask_np > 0).astype(np.uint8), mask_visualization_path)
            if bbox_visualization_path is not None:
                visualize_bbox(init_frame_vis, bbox_xywh, bbox_visualization_path)

        return bbox_xywh

    def track_mask(self, frame: np.ndarray, *, update_memory: bool = True) -> np.ndarray:
        """跑一帧 Cutie，返回 H×W uint8 标签图（像素值 = 物体 id，0 为背景）。"""
        self._validate_frame(frame)
        if getattr(self, "_offloaded", False):
            self.restore_to_gpu()
        device = self._get_device()
        with torch.inference_mode(), self._amp_context(device, frame.shape[:2]):
            frame_tensor = self._frame_to_tensor(frame, device)
            prev_mem_ti = getattr(self.cutie_processor, "last_mem_ti", None)
            if update_memory:
                output_prob = self.cutie_processor.step(frame_tensor)
            else:
                # end=True 跳过本帧记忆写入（用于已知损坏/严重遮挡帧防污染记忆库）
                try:
                    output_prob = self.cutie_processor.step(frame_tensor, end=True)
                except TypeError:
                    output_prob = self.cutie_processor.step(frame_tensor)
            # 仅在实际写入记忆帧时清理 obj_v，避免非记忆帧的每帧 GPU->CPU .item() 同步
            if update_memory and getattr(self.cutie_processor, "last_mem_ti", None) != prev_mem_ti:
                self._sanitize_obj_v()
            mask = self.cutie_processor.output_prob_to_mask(self._threshold_prob(output_prob, self.cutie_seg_threshold))
            mask_np = mask.to(torch.uint8).cpu().numpy()
        return mask_np

    def track_with_mask(
            self,
            frame: np.ndarray,
            mask_visualization_path: str = None,
            bbox_visualization_path: str = None,
    ) -> Tuple[List[int], np.ndarray]:
        """跑一帧 Cutie，返回 (bbox_xywh, fg_mask_u8) 且保留与 track() 完全一致的可视化逻辑。"""
        mask_np = self.track_mask(frame)
        bbox_xywh = self._parse_output(mask_np)
        fg_mask = (mask_np > 0).astype(np.uint8)

        if mask_visualization_path is not None or bbox_visualization_path is not None:
            frame_vis = frame.copy()
            if mask_visualization_path is not None:
                visualize_mask(frame_vis, fg_mask, mask_visualization_path)
            if bbox_visualization_path is not None:
                visualize_bbox(frame_vis, bbox_xywh, bbox_visualization_path)

        return bbox_xywh, fg_mask

    def track(
            self, 
            frame: np.ndarray, 
            mask_visualization_path: str = None,
            bbox_visualization_path: str = None,
    ) -> List[int]:
        bbox_xywh, _ = self.track_with_mask(
            frame,
            mask_visualization_path=mask_visualization_path,
            bbox_visualization_path=bbox_visualization_path,
        )
        return bbox_xywh

    def reinitialize_objects(
            self,
            frame: np.ndarray,
            obj_masks: Dict[int, np.ndarray],
            *,
            same_frame_as_last_step: bool = True,
    ) -> None:
        """单次 step 批量重置并重新锚定多个 obj_id 的 Cutie 记忆，避免重复步进与桶膨胀。"""
        self._validate_frame(frame)
        if not obj_masks:
            return
        if getattr(self, "_offloaded", False):
            self.restore_to_gpu()
        H, W = frame.shape[:2]
        cleaned: Dict[int, np.ndarray] = {}
        for raw_oid, mask in obj_masks.items():
            if isinstance(raw_oid, bool) or int(raw_oid) < 1 or float(raw_oid) != int(raw_oid):
                raise ValueError(f"obj_id 必须为 >= 1 的整数，收到 {raw_oid!r}")
            oid = int(raw_oid)
            arr = np.asarray(mask)
            if arr.ndim == 3 and arr.shape[2] == 1:
                arr = arr[:, :, 0]
            if arr.ndim != 2 or arr.shape[:2] != (H, W):
                raise ValueError(
                    f"reinitialize_object mask 尺寸 {arr.shape} 与图像尺寸 {(H, W)} 不一致"
                )
            bin_mask = arr > 0
            if not np.any(bin_mask):
                raise ValueError(f"reinitialize_object 收到全零 mask（obj_id={oid}）")
            cleaned[oid] = bin_mask

        if self.cutie_processor is None:
            self.reset()
        proc = self.cutie_processor
        oids = sorted(cleaned.keys())

        to_delete = [oid for oid in oids if oid in proc.object_manager.obj_id_to_obj]
        if to_delete:
            delete_set = set(to_delete)
            if proc.last_mask is not None:
                keep_channels = [
                    tmp_id - 1
                    for tmp_id, obj in sorted(proc.object_manager.tmp_id_to_obj.items())
                    if obj.id not in delete_set
                ]
                proc.last_mask = proc.last_mask[:, keep_channels] if keep_channels else None
            proc.delete_objects(to_delete)

        if hasattr(proc, "memory") and hasattr(proc.memory, "obj_v") and isinstance(proc.memory.obj_v, dict):
            for oid in oids:
                proc.memory.obj_v.pop(oid, None)

        # 避免对同一帧重复递增 curr_ti（导致兄弟物体记忆帧计数错乱）
        if same_frame_as_last_step and getattr(proc, "curr_ti", -1) >= 0:
            proc.curr_ti = max(-1, int(proc.curr_ti) - 1)

        # 按像素面积降序绘制，确保小物体掩码不被大物体完全覆盖；若覆盖后全零则剔除该 oid
        oids_by_area = sorted(oids, key=lambda i: int(np.count_nonzero(cleaned[i])), reverse=True)
        merged_idx = np.zeros((H, W), dtype=np.int64)
        for oid in oids_by_area:
            merged_idx[cleaned[oid]] = oid
        valid_oids = [oid for oid in oids if bool(np.any(merged_idx == oid))]
        if not valid_oids:
            return

        device = self._get_device()
        with torch.inference_mode(), self._amp_context(device, frame.shape[:2]):
            frame_tensor = self._frame_to_tensor(frame, device)
            mask_tensor = torch.from_numpy(merged_idx).to(
                device=device, non_blocking=(device.type == "cuda")
            )
            proc.step(frame_tensor, mask_tensor, objects=valid_oids)
            self._sanitize_obj_v()

        ema = getattr(self, "_ema_mask_areas", None)
        if isinstance(ema, dict):
            for oid in valid_oids:
                ema[oid] = float(np.count_nonzero(merged_idx == oid))

    def reinitialize_object(
            self,
            frame: np.ndarray,
            obj_id: int,
            mask: np.ndarray,
    ) -> None:
        """仅重置并重新锚定单个 obj_id 的 Cutie 记忆，不扰动其余兄弟物体。"""
        self.reinitialize_objects(frame, {obj_id: mask}, same_frame_as_last_step=True)

    @staticmethod
    def _threshold_prob(output_prob: torch.Tensor, threshold: float) -> torch.Tensor:
        """返回提升了背景通道的副本：等价于给所有物体通道减去 threshold，使分割更保守。
        必须返回副本——Cutie 的 last_mask 是 output_prob 的视图，原地修改会污染下一帧的记忆读取。"""
        prob = output_prob.clone()
        prob[0] += threshold
        return prob

    def _parse_output(
            self, 
            mask_np: np.ndarray,
    ) -> List[int]:
        raw_u8 = (np.asarray(mask_np) > 0).astype(np.uint8)
        if not raw_u8.any():
            return list(LOST_BBOX)

        # Perform erosion on the mask; 若小目标被核完全吞没则回退原前景避免误判跟丢
        if self.erosion_size > 1:
            kernel = getattr(self, "_erosion_kernel", None)
            if kernel is None or kernel.shape != (self.erosion_size, self.erosion_size):
                kernel = np.ones((self.erosion_size, self.erosion_size), np.uint8)
                self._erosion_kernel = kernel
            eroded = cv2.erode(raw_u8, kernel, iterations=1)
            mask_u8 = eroded if eroded.any() else raw_u8
        else:
            mask_u8 = raw_u8

        x, y, w, h = cv2.boundingRect(mask_u8)
        if w > 0 and h > 0:
            bbox = [int(x), int(y), int(w), int(h)]
        else:
            bbox = list(LOST_BBOX)

        return bbox
