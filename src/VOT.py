import os
import sys
import torch
import numpy as np
from typing import List, Dict, Tuple
import cv2
from torchvision.transforms.functional import to_tensor

from utils import visualize_mask, visualize_bbox
from utils.pose_utils import LOST_BBOX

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
            cutie_seg_threshold: float = 0.1,
            erosion_size: int = 5,
    ):
        super().__init__()
        self.cutie_seg_threshold = cutie_seg_threshold
        self.erosion_size = erosion_size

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
        # 直接按 Cutie/cutie/config/eval_config.yaml 构建模型，不走 get_default_model()：
        # 后者每次都对权重算 md5、缺少 GUI 用的第二个权重时会联网下载，且 hydra.initialize 不可重入。
        GlobalHydra.instance().clear()
        with initialize_config_dir(version_base="1.3.2",
                                   config_dir=os.path.join(cutie_path, "cutie", "config"),
                                   job_name="eval_config"):
            cfg = compose(config_name="eval_config")
        with open_dict(cfg):
            cfg["weights"] = weights
        get_dataset_cfg(cfg)
        self.cutie = CUTIE(cfg).cuda().eval()
        self.cutie.load_weights(torch.load(weights, map_location="cuda"))
        self._inference_core_cls = InferenceCore
        self.cutie_processor = None
        self.reset()

    def reset(self):
        """重置 Cutie 记忆与物体注册表，避免复用同一实例跨序列追踪时残留旧物体 ID。"""
        self.cutie_processor = self._inference_core_cls(self.cutie, cfg=self.cutie.cfg)
        self.cutie_processor.max_internal_size = -1

    @staticmethod
    def _validate_frame(frame: np.ndarray):
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
            raise ValueError(
                f"Cutie 期望 H×W×3 uint8 RGB 图像，收到 type={type(frame).__name__}, "
                f"shape={getattr(frame, 'shape', None)}, dtype={getattr(frame, 'dtype', None)}"
            )

    def _get_device(self) -> torch.device:
        try:
            return next(self.cutie.parameters()).device
        except (AttributeError, StopIteration):
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

        self.reset()
        device = self._get_device()

        with torch.no_grad():
            init_frame_tensor = to_tensor(init_frame).to(device=device).float()
            init_mask_tensor = torch.from_numpy(raw_mask.astype(np.uint8)).to(device=device)

            output_prob = self.cutie_processor.step(init_frame_tensor, init_mask_tensor, objects=objects)

            # convert output probabilities to an object mask
            mask = self.cutie_processor.output_prob_to_mask(self._threshold_prob(output_prob, self.cutie_seg_threshold))

            mask_np = mask.cpu().numpy()

        bbox_xywh = self._parse_output(mask_np)

        init_frame = init_frame.copy()

        if mask_visualization_path is not None:
            visualize_mask(init_frame, (mask_np > 0).astype(np.uint8), mask_visualization_path)
        if bbox_visualization_path is not None:
            visualize_bbox(init_frame, bbox_xywh, bbox_visualization_path)

        return bbox_xywh

    def track_mask(self, frame: np.ndarray) -> np.ndarray:
        """跑一帧 Cutie，返回 H×W uint8 标签图（像素值 = 物体 id，0 为背景）。"""
        self._validate_frame(frame)
        device = self._get_device()
        with torch.no_grad():
            frame_tensor = to_tensor(frame).to(device=device).float()
            output_prob = self.cutie_processor.step(frame_tensor)
            mask = self.cutie_processor.output_prob_to_mask(self._threshold_prob(output_prob, self.cutie_seg_threshold))
            mask_np = mask.cpu().numpy().astype(np.uint8)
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

    def reinitialize_object(
            self,
            frame: np.ndarray,
            obj_id: int,
            mask: np.ndarray,
    ) -> None:
        """仅重置并重新锚定单个 obj_id 的 Cutie 记忆，不扰动其余兄弟物体。"""
        self._validate_frame(frame)
        if isinstance(obj_id, bool) or int(obj_id) < 1 or float(obj_id) != int(obj_id):
            raise ValueError(f"obj_id 必须为 >= 1 的整数，收到 {obj_id!r}")
        obj_id = int(obj_id)

        arr = np.asarray(mask)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        if arr.ndim != 2 or arr.shape[:2] != frame.shape[:2]:
            raise ValueError(
                f"reinitialize_object mask 尺寸 {arr.shape} 与图像尺寸 {frame.shape[:2]} 不一致"
            )
        bin_mask = arr > 0
        if not np.any(bin_mask):
            raise ValueError(f"reinitialize_object 收到全零 mask（obj_id={obj_id}）")

        if self.cutie_processor is None:
            self.reset()
        proc = self.cutie_processor

        if obj_id in proc.object_manager.obj_id_to_obj:
            if proc.last_mask is not None:
                keep_channels = [
                    tmp_id - 1
                    for tmp_id, obj in sorted(proc.object_manager.tmp_id_to_obj.items())
                    if obj.id != obj_id
                ]
                proc.last_mask = proc.last_mask[:, keep_channels] if keep_channels else None
            proc.delete_objects([obj_id])

        if hasattr(proc, "memory") and hasattr(proc.memory, "obj_v") and isinstance(proc.memory.obj_v, dict):
            proc.memory.obj_v.pop(obj_id, None)

        device = self._get_device()
        with torch.no_grad():
            frame_tensor = to_tensor(frame).to(device=device).float()
            mask_tensor = torch.from_numpy(bin_mask.astype(np.int64) * obj_id).to(device=device)
            proc.step(frame_tensor, mask_tensor, objects=[obj_id])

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
            kernel = np.ones((self.erosion_size, self.erosion_size), np.uint8)
            eroded = cv2.erode(raw_u8, kernel, iterations=1)
            mask_u8 = eroded if eroded.any() else raw_u8
        else:
            mask_u8 = raw_u8

        rows = np.any(mask_u8, axis=1)
        cols = np.any(mask_u8, axis=0)
        if np.any(rows) and np.any(cols):
            y_min, y_max = np.where(rows)[0][[0, -1]]
            x_min, x_max = np.where(cols)[0][[0, -1]]
            # 宽高含端点（像素索引 x_min..x_max 共 x_max - x_min + 1 个像素）
            w = x_max - x_min + 1
            h = y_max - y_min + 1
            bbox = [int(x_min), int(y_min), int(w), int(h)]
        else:
            bbox = list(LOST_BBOX)

        return bbox
