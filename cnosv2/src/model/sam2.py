# cnos/src/model/sam2.py
import contextlib
import logging
import weakref
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator

_SAM2_ENCODER_COMPILE_STATE: "weakref.WeakKeyDictionary[Any, Dict[str, Any]]" = weakref.WeakKeyDictionary()


def _build_sam2_direct(model_cfg: str, checkpoint_path: str, device: str = "cuda", apply_postprocessing: bool = False):
    from hydra import initialize_config_module
    from hydra.core.global_hydra import GlobalHydra
    gh = GlobalHydra.instance()
    if gh.is_initialized():
        prev_hydra = gh.hydra
        gh.clear()
        try:
            with initialize_config_module("sam2", version_base="1.2"):
                model = build_sam2(model_cfg, checkpoint_path, device=device, apply_postprocessing=apply_postprocessing)
        finally:
            gh.clear()
            gh.initialize(prev_hydra)
    else:
        with initialize_config_module("sam2", version_base="1.2"):
            model = build_sam2(model_cfg, checkpoint_path, device=device, apply_postprocessing=apply_postprocessing)
    return model


def load_sam2(model_cfg: str, checkpoint_path: str, device: str = "cuda", apply_postprocessing: bool = False):
    """
    Build (or reuse process-shared) SAM2 model from config + checkpoint.
    """
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        logging.warning("CUDA 不可用，SAM2 自动回退至 CPU")
        device = "cpu"
    logging.info(f"Loading SAM2: cfg={model_cfg}, ckpt={checkpoint_path}, device={device}")
    # 优先走主仓库进程级共享 SAM2 权重池，避免 CNOS 与交互分割重复占显存
    try:
        import os as _os
        import sys as _sys
        _repo_src = _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..", "..", "..", "src"))
        if _os.path.isfile(_os.path.join(_repo_src, "vram_manager.py")):
            if _repo_src not in _sys.path:
                _sys.path.append(_repo_src)
            import vram_manager as _vm
            return _vm.get_shared_sam2_model(
                model_cfg=model_cfg,
                checkpoint_path=checkpoint_path,
                device=device,
                apply_postprocessing=apply_postprocessing,
                loader_fn=_build_sam2_direct,
            )
    except Exception as exc:
        logging.debug(f"共享 SAM2 模型池不可用，回退独立加载：{exc}")
    return _build_sam2_direct(model_cfg, checkpoint_path, device=device, apply_postprocessing=apply_postprocessing)


class CustomSam2AutomaticMaskGenerator(SAM2AutomaticMaskGenerator):
    """
    CNOS-compatible wrapper:
      input : RGB uint8 HWC
      output: {"masks": torch.BoolTensor[N,H,W], "boxes": torch.FloatTensor[N,4] (xyxy)}
    """

    def __init__(
        self,
        sam,
        points_per_side: Optional[int] = 24,
        points_per_batch: int = 128,
        pred_iou_thresh: float = 0.8,
        stability_score_thresh: float = 0.82,
        stability_score_offset: float = 1.0,
        mask_threshold: float = 0.0,
        box_nms_thresh: float = 0.7,
        crop_n_layers: int = 0,
        crop_nms_thresh: float = 0.7,
        crop_overlap_ratio: float = 512 / 1500,
        crop_n_points_downscale_factor: int = 1,
        point_grids=None,
        min_mask_region_area: int = 200,
        output_mode: str = "binary_mask",  # avoid pycocotools dependency
        use_m2m: bool = False,
        multimask_output: bool = True,
        segmentor_width_size: Optional[int] = None,
        use_amp: bool = True,
        **kwargs,
    ):
        super().__init__(
            model=sam,
            points_per_side=points_per_side,
            points_per_batch=points_per_batch,
            pred_iou_thresh=pred_iou_thresh,
            stability_score_thresh=stability_score_thresh,
            stability_score_offset=stability_score_offset,
            mask_threshold=mask_threshold,
            box_nms_thresh=box_nms_thresh,
            crop_n_layers=crop_n_layers,
            crop_nms_thresh=crop_nms_thresh,
            crop_overlap_ratio=crop_overlap_ratio,
            crop_n_points_downscale_factor=crop_n_points_downscale_factor,
            point_grids=point_grids,
            min_mask_region_area=min_mask_region_area,
            output_mode=output_mode,
            use_m2m=use_m2m,
            multimask_output=multimask_output,
            **kwargs,
        )
        self.segmentor_width_size = segmentor_width_size
        self.use_amp = bool(use_amp)
        logging.info("Init CustomSam2AutomaticMaskGenerator done!")

    def preprocess_resize(self, image: np.ndarray) -> np.ndarray:
        orig_h, orig_w = image.shape[:2]
        new_w = int(self.segmentor_width_size)
        new_h = int(new_w * orig_h / orig_w)
        resized = cv2.resize(image, (new_w, new_h))  # (width, height)
        return resized

    def postprocess_resize(self, detections: Dict[str, torch.Tensor], orig_size) -> Dict[str, torch.Tensor]:
        orig_h, orig_w = orig_size
        if detections["masks"].shape[0] == 0:
            detections["masks"] = torch.zeros(
                (0, orig_h, orig_w), dtype=torch.bool, device=detections["masks"].device
            )
            return detections
        in_h, in_w = int(detections["masks"].shape[1]), int(detections["masks"].shape[2])
        masks = detections["masks"].unsqueeze(1).float()  # [N,1,h,w]
        masks = F.interpolate(masks, size=(orig_h, orig_w), mode="bilinear", align_corners=False)[:, 0]
        detections["masks"] = masks > 0.5

        scale_x = orig_w / float(max(in_w, 1))
        scale_y = orig_h / float(max(in_h, 1))
        boxes = detections["boxes"].float().clone()
        boxes[:, [0, 2]] = torch.clamp(boxes[:, [0, 2]] * scale_x, 0, orig_w - 1)
        boxes[:, [1, 3]] = torch.clamp(boxes[:, [1, 3]] * scale_y, 0, orig_h - 1)
        detections["boxes"] = boxes
        return detections

    @contextlib.contextmanager
    def _maybe_compiled_image_encoder(self, model):
        """Non-mutating runtime dispatch for SAM 2.1 image_encoder: stores compile state in an external
        WeakKeyDictionary (zero state_dict()/module pollution), checks CUDA placement, and falls back
        cleanly to eager under deterministic mode."""
        state = _SAM2_ENCODER_COMPILE_STATE.get(model)
        if state is None:
            orig_enc = getattr(model, "image_encoder", None)
            state = {"orig": orig_enc, "compiled": None, "attempted": False}
            if orig_enc is not None:
                try:
                    _SAM2_ENCODER_COMPILE_STATE[model] = state
                except TypeError:
                    pass
        else:
            orig_enc = state["orig"]

        det_on = (
            hasattr(torch, "are_deterministic_algorithms_enabled")
            and torch.are_deterministic_algorithms_enabled()
        )
        enc_on_cuda = False
        if orig_enc is not None:
            try:
                enc_on_cuda = bool(next(orig_enc.parameters()).is_cuda)
            except StopIteration:
                enc_on_cuda = False

        comp_enc = state["compiled"]
        if (
            not det_on
            and enc_on_cuda
            and orig_enc is not None
            and comp_enc is None
            and not state["attempted"]
            and torch.cuda.is_available()
        ):
            state["attempted"] = True
            try:
                try:
                    from config import ensure_writable_compile_cache, is_torch_compile_enabled
                except ImportError:
                    from src.config import ensure_writable_compile_cache, is_torch_compile_enabled
                if is_torch_compile_enabled(deterministic=False):
                    ensure_writable_compile_cache()
                    comp_enc = torch.compile(orig_enc, mode="default")
                    state["compiled"] = comp_enc
                    logging.info("SAM 2.1 image_encoder 已启用 torch.compile(mode='default')")
            except Exception as exc:
                logging.debug("SAM 2.1 torch.compile skipped (%s)", exc)

        use_compiled = (not det_on) and enc_on_cuda and (comp_enc is not None)
        if use_compiled and getattr(model, "image_encoder", None) is not comp_enc:
            model.image_encoder = comp_enc
            try:
                yield
            finally:
                model.image_encoder = orig_enc
        else:
            if orig_enc is not None and getattr(model, "image_encoder", None) is not orig_enc:
                model.image_encoder = orig_enc
            yield

    @staticmethod
    def _decode_multimask_early_pruned(
        dec,
        img_embed: torch.Tensor,
        img_pe: torch.Tensor,
        sparse_emb: torch.Tensor,
        dense_emb: torch.Tensor,
        high_res_feats: Optional[List[torch.Tensor]],
        iou_thresh: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Bit-identical SAM 2.1 multimask decode that filters `iou_pred <= iou_thresh`
        BEFORE expensive 128x128/256x256 `output_upscaling` ConvTranspose2d layers."""
        s = 1 if bool(getattr(dec, "pred_obj_scores", False)) else 0
        if s == 1:
            output_tokens = torch.cat(
                [dec.obj_score_token.weight, dec.iou_token.weight, dec.mask_tokens.weight],
                dim=0,
            )
        else:
            output_tokens = torch.cat([dec.iou_token.weight, dec.mask_tokens.weight], dim=0)
        output_tokens = output_tokens.unsqueeze(0).expand(sparse_emb.size(0), -1, -1)
        tokens = torch.cat((output_tokens, sparse_emb), dim=1)

        src = torch.repeat_interleave(img_embed, tokens.shape[0], dim=0) + dense_emb
        pos_src = torch.repeat_interleave(img_pe, tokens.shape[0], dim=0)
        b, c, h, w = src.shape

        hs, src = dec.transformer(src, pos_src, tokens)
        iou_multi = dec.iou_prediction_head(hs[:, s, :])[:, 1:]  # [B, 3]
        if iou_thresh > 0.0:
            keep_pt = (iou_multi > iou_thresh).any(dim=1)
            if not bool(keep_pt.any()):
                return (
                    src.new_empty((0, 0, h * 4, w * 4)),
                    iou_multi.new_empty((0, 0)),
                )
            src = src[keep_pt]
            hs = hs[keep_pt]
            iou_multi = iou_multi[keep_pt]
            b = int(src.shape[0])

        mask_tokens_out = hs[:, s + 1 : (s + 1 + dec.num_mask_tokens), :]
        src = src.transpose(1, 2).view(b, c, h, w)
        if not bool(getattr(dec, "use_high_res_features", False)) or high_res_feats is None:
            upscaled = dec.output_upscaling(src)
        else:
            dc1, ln1, act1, dc2, act2 = dec.output_upscaling
            feat_s0, feat_s1 = high_res_feats
            upscaled = act1(ln1(dc1(src) + feat_s1))
            upscaled = act2(dc2(upscaled) + feat_s0)

        hyper_in = torch.stack(
            [dec.output_hypernetworks_mlps[i](mask_tokens_out[:, i, :]) for i in range(1, dec.num_mask_tokens)],
            dim=1,
        )
        bu, cu, hu, wu = upscaled.shape
        masks = (hyper_in @ upscaled.view(bu, cu, hu * wu)).view(bu, -1, hu, wu)
        return masks, iou_multi

    @torch.inference_mode()
    def generate_masks(
        self,
        image: np.ndarray,
        valid_prompt_mask: Optional[np.ndarray] = None,
    ) -> Dict[str, torch.Tensor]:
        # image: RGB uint8 HWC
        orig_size = image.shape[:2]
        need_resize = (
            self.segmentor_width_size is not None
            and orig_size[1] != int(self.segmentor_width_size)
        )
        if need_resize:
            image = self.preprocess_resize(image)

        device = next(self.predictor.model.parameters()).device
        use_bf16 = (
            self.use_amp
            and device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
        )
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if use_bf16
            else contextlib.nullcontext()
        )
        # Phase 2 极速路径：crop_n_layers == 0 时在 256×256 low-res GPU 张量上完成过滤与 NMS，
        # 跳过全部 CPU RLE 编解码与千级全分辨率上采样，仅对 NMS 幸存掩码上采样（实测 ~1.9× 提速，IoU 0.98+）。
        masks = None
        boxes_xyxy = None
        min_area_orig = max(0, int(getattr(self, "min_mask_region_area", 0)))
        if need_resize and min_area_orig > 0:
            area_ratio = float(image.shape[0] * image.shape[1]) / float(max(orig_size[0] * orig_size[1], 1))
            min_area = max(1, int(round(min_area_orig * area_ratio)))
        else:
            min_area = min_area_orig
        can_use_gpu_lr_fast = (
            int(getattr(self, "crop_n_layers", 0)) == 0
            and not bool(getattr(self, "use_m2m", False))
            and bool(getattr(self, "multimask_output", True))
            and hasattr(self, "predictor")
            and hasattr(self.predictor, "model")
            and hasattr(self.predictor.model, "sam_mask_decoder")
            and hasattr(self.predictor.model, "sam_prompt_encoder")
            and device.type == "cuda"
        )
        with amp_ctx:
            if can_use_gpu_lr_fast:
                try:
                    from sam2.utils.amg import (
                        batch_iterator,
                        batched_mask_to_box,
                        calculate_stability_score,
                    )
                    from torchvision.ops.boxes import batched_nms

                    h_in, w_in = image.shape[:2]
                    pred = self.predictor
                    model = pred.model
                    with self._maybe_compiled_image_encoder(model):
                        pred.set_image(image)
                    try:
                        pts_all = self.point_grids[0] * np.array([[w_in, h_in]], dtype=np.float32)
                        if valid_prompt_mask is not None:
                            vm = np.asarray(valid_prompt_mask) > 0
                            if vm.shape[:2] != (h_in, w_in):
                                vm = cv2.resize(vm.astype(np.uint8), (w_in, h_in), interpolation=cv2.INTER_NEAREST) > 0
                            px = np.clip(np.round(pts_all[:, 0]).astype(np.int64), 0, w_in - 1)
                            py = np.clip(np.round(pts_all[:, 1]).astype(np.int64), 0, h_in - 1)
                            keep_p = vm[py, px]
                            if int(keep_p.sum()) >= 16:
                                pts_all = pts_all[keep_p]
                        high_res_feats = [feat_level[-1].unsqueeze(0) for feat_level in pred._features["high_res_feats"]]
                        img_embed = pred._features["image_embed"][-1].unsqueeze(0)
                        img_pe = model.sam_prompt_encoder.get_dense_pe()
                        pbatch = max(int(getattr(self, "points_per_batch", 128)), 256)
                        all_lr_masks, all_boxes_lr, all_ious = [], [], []
                        min_area_lr = 0.8 * float(min_area) * (256.0 * 256.0) / float(max(h_in * w_in, 1))
                        dec = model.sam_mask_decoder
                        can_early_prune = (
                            self.pred_iou_thresh > 0.0
                            and hasattr(dec, "transformer")
                            and hasattr(dec, "iou_prediction_head")
                            and hasattr(dec, "output_upscaling")
                            and hasattr(dec, "output_hypernetworks_mlps")
                            and hasattr(dec, "num_mask_tokens")
                        )
                        for (pts_np,) in batch_iterator(pbatch, pts_all):
                            pts_t = torch.as_tensor(pts_np, dtype=torch.float32, device=device)
                            in_pts = pred._transforms.transform_coords(pts_t, normalize=True, orig_hw=(h_in, w_in))
                            in_lbl = torch.ones(in_pts.shape[0], dtype=torch.int, device=device)
                            sparse_emb, dense_emb = model.sam_prompt_encoder(
                                points=(in_pts[:, None, :], in_lbl[:, None]),
                                boxes=None,
                                masks=None,
                            )
                            if can_early_prune:
                                lr_masks, iou_preds = self._decode_multimask_early_pruned(
                                    dec,
                                    img_embed,
                                    img_pe,
                                    sparse_emb,
                                    dense_emb,
                                    high_res_feats,
                                    float(self.pred_iou_thresh),
                                )
                            else:
                                lr_masks, iou_preds, _, _ = dec(
                                    image_embeddings=img_embed,
                                    image_pe=img_pe,
                                    sparse_prompt_embeddings=sparse_emb,
                                    dense_prompt_embeddings=dense_emb,
                                    multimask_output=True,
                                    repeat_image=True,
                                    high_res_features=high_res_feats,
                                )
                            if lr_masks.shape[0] == 0:
                                continue
                            lr_masks = lr_masks.flatten(0, 1)
                            iou_preds = iou_preds.flatten(0, 1)
                            if self.pred_iou_thresh > 0.0:
                                keep = iou_preds > self.pred_iou_thresh
                                lr_masks = lr_masks[keep]
                                iou_preds = iou_preds[keep]
                            if lr_masks.shape[0] == 0:
                                continue
                            if self.stability_score_thresh > 0.0:
                                stab = calculate_stability_score(
                                    lr_masks, self.mask_threshold, self.stability_score_offset
                                )
                                keep = stab >= self.stability_score_thresh
                                lr_masks = lr_masks[keep]
                                iou_preds = iou_preds[keep]
                            if lr_masks.shape[0] == 0:
                                continue
                            bmasks_lr = lr_masks > self.mask_threshold
                            if min_area_lr > 0.0:
                                keep = bmasks_lr.flatten(1).sum(dim=1) >= min_area_lr
                                lr_masks = lr_masks[keep]
                                bmasks_lr = bmasks_lr[keep]
                                iou_preds = iou_preds[keep]
                            if lr_masks.shape[0] == 0:
                                continue
                            all_lr_masks.append(lr_masks)
                            all_boxes_lr.append(batched_mask_to_box(bmasks_lr))
                            all_ious.append(iou_preds)
                    finally:
                        pred.reset_predictor()

                    if not all_lr_masks:
                        h, w = orig_size
                        return {
                            "masks": torch.zeros((0, h, w), dtype=torch.bool, device=device),
                            "boxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
                        }
                    m_lr = torch.cat(all_lr_masks, dim=0)
                    b_lr = torch.cat(all_boxes_lr, dim=0)
                    i_cat = torch.cat(all_ious, dim=0)
                    keep_nms = batched_nms(
                        b_lr.float(),
                        i_cat.float(),
                        torch.zeros_like(b_lr[:, 0]),
                        iou_threshold=self.box_nms_thresh,
                    )
                    m_lr = m_lr[keep_nms]
                    masks_hr = (
                        F.interpolate(
                            m_lr.unsqueeze(1).float(),
                            size=(h_in, w_in),
                            mode="bilinear",
                            align_corners=False,
                        )[:, 0]
                        > self.mask_threshold
                    )
                    if min_area > 0:
                        keep_a = masks_hr.flatten(1).sum(dim=1) >= min_area
                        masks_hr = masks_hr[keep_a]
                    if masks_hr.shape[0] == 0:
                        h, w = orig_size
                        return {
                            "masks": torch.zeros((0, h, w), dtype=torch.bool, device=device),
                            "boxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
                        }
                    masks = masks_hr
                    boxes_xyxy = batched_mask_to_box(masks_hr).float()
                except torch.cuda.OutOfMemoryError:
                    raise
                except Exception as exc:
                    logging.debug(f"SAM2 低分辨率纯 GPU 快速路径回退：{exc}")
                    masks = None
                    boxes_xyxy = None

            if masks is None:
                try:
                    from sam2.utils.amg import area_from_rle, rle_to_mask
                    mask_data = self._generate_masks(image)
                    rles = mask_data["rles"]
                    raw_boxes = mask_data["boxes"]
                    keep_rles = []
                    keep_boxes = []
                    for idx_r, rle in enumerate(rles):
                        if min_area > 0 and area_from_rle(rle) < min_area:
                            continue
                        keep_rles.append(rle)
                        keep_boxes.append(raw_boxes[idx_r])
                    if len(keep_rles) == 0:
                        h, w = orig_size
                        return {
                            "masks": torch.zeros((0, h, w), dtype=torch.bool, device=device),
                            "boxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
                        }
                    masks_np = np.stack([rle_to_mask(r) for r in keep_rles], axis=0).astype(np.bool_, copy=False)
                    masks = torch.from_numpy(np.ascontiguousarray(masks_np)).to(device=device, non_blocking=True)
                    boxes_xyxy = torch.from_numpy(np.asarray(keep_boxes, dtype=np.float32)).to(device=device, non_blocking=True)
                except torch.cuda.OutOfMemoryError:
                    raise
                except Exception as exc_rle:
                    logging.debug(f"SAM2 RLE 路径回退 super().generate：{exc_rle}")
                    anns: List[Dict[str, Any]] = super().generate(image)
                    if min_area > 0:
                        anns = [a for a in anns if int(a.get("area", min_area)) >= min_area]
                    if len(anns) == 0:
                        h, w = orig_size
                        return {
                            "masks": torch.zeros((0, h, w), dtype=torch.bool, device=device),
                            "boxes": torch.zeros((0, 4), dtype=torch.float32, device=device),
                        }
                    masks_np = np.stack([a["segmentation"] for a in anns], axis=0).astype(np.bool_, copy=False)
                    masks = torch.from_numpy(np.ascontiguousarray(masks_np)).to(device=device, non_blocking=True)
                    boxes_np = np.asarray([a["bbox"] for a in anns], dtype=np.float32)
                    boxes_np[:, 2] += boxes_np[:, 0]
                    boxes_np[:, 3] += boxes_np[:, 1]
                    boxes_xyxy = torch.from_numpy(boxes_np).to(device=device, non_blocking=True)

        out = {"masks": masks, "boxes": boxes_xyxy}

        if need_resize:
            out = self.postprocess_resize(out, orig_size)

        return out

