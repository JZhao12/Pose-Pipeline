import cv2
import numpy as np
from typing import List

from utils.pose_utils import is_valid_bbox


_MASK_LUT_CACHE = {}


def _get_mask_lut(alpha: float) -> np.ndarray:
    key = float(alpha)
    lut = _MASK_LUT_CACHE.get(key)
    if lut is None:
        vals = np.arange(256, dtype=np.float32) * (1.0 - key) + 255.0 * key
        lut = vals.astype(np.uint8)
        if len(_MASK_LUT_CACHE) > 16:
            _MASK_LUT_CACHE.clear()
        _MASK_LUT_CACHE[key] = lut
    return lut


def visualize_mask(image: np.ndarray, mask: np.ndarray, save_path: str, alpha: float = 128 / 255):
    """在 RGB 图上把 mask>0 的区域叠加半透明白色后保存（uint8 LUT 原地实现，与旧版 float32 逐像素等价）。"""
    if image is None:
        raise ValueError("visualize_mask 收到空的 image")
    img_u8 = np.ascontiguousarray(image, dtype=np.uint8)
    m = np.asarray(mask) > 0
    if m.shape != img_u8.shape[:2]:
        raise ValueError(f"mask 尺寸 {m.shape} 与 image 尺寸 {img_u8.shape[:2]} 不一致")
    out = img_u8.copy()
    if m.any():
        lut = _get_mask_lut(alpha)
        out[m] = lut[out[m]]
    if not cv2.imwrite(save_path, cv2.cvtColor(out, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"保存 mask 可视化失败：{save_path}")


def visualize_bbox(image: np.ndarray, bbox: List[int], save_path: str):
    """在 RGB 图上画 [x, y, w, h] 框后保存；bbox 无效（跟丢）时保存原图以保持帧序列完整。"""
    if image is None:
        return
    canvas = np.ascontiguousarray(image).copy()
    if is_valid_bbox(bbox):
        x, y, w, h = bbox
        cv2.rectangle(canvas, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2)
    if not cv2.imwrite(save_path, cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"保存 bbox 可视化失败：{save_path}")
