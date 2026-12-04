import numpy as np
import torch
import torch.nn.functional as F
import logging
from segment_anything.utils.transforms import ResizeLongestSide
from torchvision.transforms.functional import resize, to_pil_image  # type: ignore
from copy import deepcopy
from typing import Tuple


class CustomResizeLongestSide(ResizeLongestSide):
    def __init__(self, target_length: int, dividable_size: int) -> None:
        ResizeLongestSide.__init__(
            self,
            target_length=target_length,
        )
        self.dividable_size = dividable_size

    @staticmethod
    def get_preprocess_shape(
        oldh: int, oldw: int, long_side_length: int, dividable_size: int
    ) -> Tuple[int, int]:
        """
        Compute the output size given input size and target long side length.
        """
        scale = long_side_length * 1.0 / max(oldh, oldw)
        newh, neww = oldh * scale, oldw * scale
        (newh, neww) = make_bbox_dividable((newh, neww), dividable_size)
        neww = int(neww + 0.5)
        newh = int(newh + 0.5)
        return (newh, neww)

    def apply_image(self, image: np.ndarray) -> np.ndarray:
        """
        Expects a numpy array with shape HxWxC in uint8 format.
        """
        target_size = self.get_preprocess_shape(
            image.shape[0],
            image.shape[1],
            self.target_length,
            dividable_size=self.dividable_size,
        )
        return np.array(resize(to_pil_image(image), target_size))

    def apply_image_torch(self, image: torch.Tensor) -> torch.Tensor:
        """
        Expects batched images with shape BxCxHxW and float format. This
        transformation may not exactly match apply_image. apply_image is
        the transformation expected by the model.
        """
        # Expects an image in BCHW format. May not exactly match apply_image.
        target_size = self.get_preprocess_shape(
            image.shape[2],
            image.shape[3],
            self.target_length,
            dividable_size=self.dividable_size,
        )
        return F.interpolate(
            image, target_size, mode="bilinear", align_corners=False, antialias=True
        )

    def apply_coords_torch(
        self, coords: torch.Tensor, original_size: Tuple[int, ...]
    ) -> torch.Tensor:
        """
        Expects a torch tensor with length 2 in the last dimension. Requires the
        original image size in (H, W) format.
        """
        old_h, old_w = original_size
        new_h, new_w = self.get_preprocess_shape(
            original_size[0], original_size[1], self.target_length, self.dividable_size
        )
        coords = deepcopy(coords).to(torch.float)
        coords[..., 0] = coords[..., 0] * (new_w / old_w)
        coords[..., 1] = coords[..., 1] * (new_h / old_h)
        return coords

    def apply_boxes_torch(
        self, boxes: torch.Tensor, original_size: Tuple[int, ...]
    ) -> torch.Tensor:
        """
        Expects a torch tensor with shape Bx4. Requires the original image
        size in (H, W) format.
        """
        boxes = self.apply_coords_torch(boxes.reshape(-1, 2, 2), original_size)
        return boxes.reshape(-1, 4)


class CropResizePad:
    def __init__(self, target_size, pad_value=0.0):
        if isinstance(target_size, int):
            target_size = (target_size, target_size)
        self.target_size = target_size
        self.target_ratio = self.target_size[1] / self.target_size[0]
        self.target_h, self.target_w = target_size
        self.target_max = max(self.target_h, self.target_w)
        self.pad_value = pad_value

    def __call__(self, images, boxes, masks=None):
        num_boxes = len(boxes)
        is_single_image = images.ndim == 3
        c = images.shape[0] if is_single_image else (images.shape[1] if images.ndim == 4 else 3)
        if num_boxes == 0:
            return torch.zeros(
                (0, c, self.target_h, self.target_w),
                dtype=images.dtype,
                device=images.device,
            )
        boxes_cpu = boxes.detach().to(device="cpu")
        box_sizes = (boxes_cpu[:, 2:] - boxes_cpu[:, :2]).clamp(min=1)
        scale_factors = (self.target_max / torch.max(box_sizes, dim=-1)[0].float()).tolist()
        boxes_list = boxes_cpu.tolist()

        if masks is not None and masks.device != images.device:
            masks = masks.to(device=images.device)

        img_h, img_w = (
            (images.shape[1], images.shape[2])
            if is_single_image
            else (images.shape[2], images.shape[3])
        )
        out = torch.full(
            (num_boxes, c, self.target_h, self.target_w),
            self.pad_value,
            dtype=images.dtype,
            device=images.device,
        )
        for idx, (box, scale) in enumerate(zip(boxes_list, scale_factors)):
            x1 = max(0, min(int(box[0]), img_w))
            y1 = max(0, min(int(box[1]), img_h))
            x2 = max(x1, min(int(box[2]), img_w))
            y2 = max(y1, min(int(box[3]), img_h))
            if x2 <= x1 or y2 <= y1:
                continue
            # crop ROI (and apply per-proposal mask only inside ROI to avoid N x full-image VRAM blowup)
            crop = images[:, y1:y2, x1:x2] if is_single_image else images[idx, :, y1:y2, x1:x2]
            if masks is not None:
                mask_roi = (
                    masks[idx, :, y1:y2, x1:x2]
                    if masks.ndim == 4
                    else masks[idx, y1:y2, x1:x2].unsqueeze(0)
                )
                crop = crop * mask_roi
            # 使用双线性抗锯齿缩放替代 PyTorch 默认 nearest，避免锯齿混叠损伤 DINOv3 特征
            new_h = max(1, min(self.target_h, int(round(crop.shape[1] * scale))))
            new_w = max(1, min(self.target_w, int(round(crop.shape[2] * scale))))
            if new_h != crop.shape[1] or new_w != crop.shape[2]:
                try:
                    crop = F.interpolate(
                        crop.unsqueeze(0),
                        size=(new_h, new_w),
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    )[0]
                except TypeError:
                    crop = F.interpolate(
                        crop.unsqueeze(0),
                        size=(new_h, new_w),
                        mode="bilinear",
                        align_corners=False,
                    )[0]
            # pad and resize
            original_h, original_w = crop.shape[1], crop.shape[2]
            original_ratio = original_w / max(original_h, 1)

            # check if the original and final aspect ratios are the same within a margin
            if self.target_ratio != original_ratio:
                if original_h <= self.target_h and original_w <= self.target_w:
                    padding_top = (self.target_h - original_h) // 2
                    padding_left = (self.target_w - original_w) // 2
                    out[
                        idx,
                        :,
                        padding_top : padding_top + original_h,
                        padding_left : padding_left + original_w,
                    ] = crop
                    continue
                padding_top = max((self.target_h - original_h) // 2, 0)
                padding_bottom = max(self.target_h - original_h - padding_top, 0)
                padding_left = max((self.target_w - original_w) // 2, 0)
                padding_right = max(self.target_w - original_w - padding_left, 0)
                crop = F.pad(
                    crop,
                    (padding_left, padding_right, padding_top, padding_bottom),
                    value=self.pad_value,
                )
            if crop.shape[1] != self.target_h or crop.shape[2] != self.target_w:
                crop = F.interpolate(
                    crop.unsqueeze(0),
                    size=(self.target_h, self.target_w),
                    mode="bilinear",
                    align_corners=False,
                )[0]
            out[idx] = crop
        return out


def xyxy_to_xywh(bbox):
    bbox = np.asarray(bbox)
    if len(bbox.shape) == 1:
        """Convert [x1, y1, x2, y2] box format to [x, y, w, h] format."""
        x1, y1, x2, y2 = bbox
        return [x1, y1, x2 - x1, y2 - y1]
    elif len(bbox.shape) == 2:
        if len(bbox) == 0:
            return np.zeros((0, 4), dtype=bbox.dtype)
        x1, y1, x2, y2 = bbox[:, 0], bbox[:, 1], bbox[:, 2], bbox[:, 3]
        return np.stack([x1, y1, x2 - x1, y2 - y1], axis=1)
    else:
        raise ValueError("bbox must be a numpy array of shape (4,) or (N, 4)")


def xywh_to_xyxy(bbox):
    """Convert [x, y, w, h] box format to [x1, y1, x2, y2] format."""
    bbox = np.asarray(bbox)
    if len(bbox.shape) == 1:
        x, y, w, h = bbox
        return [x, y, x + w, y + h]
    elif len(bbox.shape) == 2:
        if len(bbox) == 0:
            return np.zeros((0, 4), dtype=bbox.dtype)
        x, y, w, h = bbox[:, 0], bbox[:, 1], bbox[:, 2], bbox[:, 3]
        return np.stack([x, y, x + w, y + h], axis=1)
    else:
        raise ValueError("bbox must be a numpy array of shape (4,) or (N, 4)")


def get_bbox_size(bbox):
    return [bbox[2] - bbox[0], bbox[3] - bbox[1]]


def make_bbox_dividable(bbox_size, dividable_size, ceil=True):
    if ceil:
        new_size = np.ceil(np.array(bbox_size) / dividable_size) * dividable_size
    else:
        new_size = np.floor(np.array(bbox_size) / dividable_size) * dividable_size
    return new_size


def make_bbox_square(old_bbox):
    size_to_fit = np.max([old_bbox[2] - old_bbox[0], old_bbox[3] - old_bbox[1]])
    new_bbox = np.array(old_bbox)
    old_bbox_size = [old_bbox[2] - old_bbox[0], old_bbox[3] - old_bbox[1]]
    # Add padding into y axis
    displacement = int((size_to_fit - old_bbox_size[1]) / 2)
    new_bbox[1] = old_bbox[1] - displacement
    new_bbox[3] = old_bbox[3] + displacement
    # Add padding into x axis
    displacement = int((size_to_fit - old_bbox_size[0]) / 2)
    new_bbox[0] = old_bbox[0] - displacement
    new_bbox[2] = old_bbox[2] + displacement
    return new_bbox


def crop_image(image, bbox, format="xyxy"):
    if format == "xyxy":
        image_cropped = image[bbox[1] : bbox[3], bbox[0] : bbox[2], :]
    elif format == "xywh":
        image_cropped = image[
            bbox[1] : bbox[1] + bbox[3], bbox[0] : bbox[0] + bbox[2], :
        ]
    return image_cropped


def force_binary_mask(mask, threshold=0.):
    mask = np.where(mask > threshold, 1, 0)
    return mask
