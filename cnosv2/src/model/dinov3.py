import contextlib
import torch
import torchvision.transforms as T
import pytorch_lightning as pl
import logging
import numpy as np
from src.utils.bbox_utils import CropResizePad, CustomResizeLongestSide


class CustomDINOv3(pl.LightningModule):
    def __init__(
        self,
        model_name,
        model,
        token_name,
        image_size,
        chunk_size,
        descriptor_width_size,
        patch_size=16,
        use_amp=True,
    ):
        super().__init__()
        self.model_name = model_name
        self.model = model
        self.model.eval()
        self.token_name = token_name
        self.chunk_size = chunk_size
        self.patch_size = patch_size
        self.proposal_size = image_size
        self.descriptor_width_size = descriptor_width_size
        self.use_amp = bool(use_amp)
        self._norm_cache = {}
        self._compile_attempted = False
        self._compiled_model = None
        self._compiled_forward_features = None
        logging.info(f"Init CustomDINOv3 done!")
        self.rgb_normalize = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ]
        )
        # use for global feature
        self.rgb_proposal_processor = CropResizePad(self.proposal_size)
        self.rgb_resize = CustomResizeLongestSide(
            descriptor_width_size, dividable_size=self.patch_size
        )
        logging.info(
            f"Init CustomDINOv3 with full size={descriptor_width_size} and proposal size={self.proposal_size} done!"
        )

    def _get_norm_stats(self, device):
        stats = self._norm_cache.get(device)
        if stats is None:
            mean = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32, device=device).view(3, 1, 1)
            std = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32, device=device).view(3, 1, 1)
            stats = (mean, std)
            self._norm_cache[device] = stats
        return stats

    def process_rgb_proposals(self, image_np, masks, boxes):
        """
        1. Normalize image with DINOv3 transform
        2. Mask and crop each proposals (ROI-only, avoiding N x full-image allocation)
        3. Resize each proposals to predefined longest image size
        """
        num_proposals = len(masks)
        if num_proposals == 0:
            return torch.zeros(
                (0, 3, self.proposal_size, self.proposal_size),
                dtype=torch.float32,
                device=masks.device,
            )
        device = masks.device
        if (
            isinstance(image_np, np.ndarray)
            and image_np.ndim == 3
            and image_np.shape[2] == 3
            and image_np.dtype == np.uint8
        ):
            rgb = (
                torch.from_numpy(np.ascontiguousarray(image_np))
                .to(device=device)
                .permute(2, 0, 1)
                .float()
                .div_(255.0)
            )
            mean, std = self._get_norm_stats(device)
            rgb = (rgb - mean) / std
        else:
            rgb = self.rgb_normalize(image_np).to(device).float()
        processed_masked_rgbs = self.rgb_proposal_processor(
            rgb, boxes, masks=masks
        )  # [N, 3, target_size, target_size]
        return processed_masked_rgbs

    def _ensure_compiled(self, device) -> None:
        # DINOv3 proposals batch size varies on every frame (10..80), and PyTorch 2.8 BF16
        # FlashAttention/cuBLAS already runs near peak throughput; dynamic torch.compile adds
        # >60s startup compilation overhead, so only enable when explicitly requested via env.
        if self._compile_attempted or device.type != "cuda" or not torch.cuda.is_available():
            return
        self._compile_attempted = True
        import os as _os
        if str(_os.environ.get("PP_COMPILE_DINOV3", "0")).strip().lower() not in ("1", "true", "yes"):
            return
        try:
            if hasattr(torch, "are_deterministic_algorithms_enabled") and torch.are_deterministic_algorithms_enabled():
                return
            try:
                from config import ensure_writable_compile_cache, is_torch_compile_enabled
            except ImportError:
                from src.config import ensure_writable_compile_cache, is_torch_compile_enabled
            if not is_torch_compile_enabled(deterministic=False):
                return
            ensure_writable_compile_cache()
            self._compiled_model = torch.compile(self.model, mode="default", dynamic=True)
            if callable(getattr(self.model, "forward_features", None)):
                self._compiled_forward_features = torch.compile(
                    self.model.forward_features, mode="default", dynamic=True
                )
            logging.info("DINOv3 主干已启用 torch.compile(mode='default', dynamic=True)")
        except Exception as exc:
            logging.debug("DINOv3 torch.compile skipped (%s)", exc)

    @torch.inference_mode()
    def compute_cls_and_patch_features(self, images):
        """单次前向同时提取 L2 归一化前的 CLS 特征 [B, D] (fp32) 与 L2 归一化局部 patch 特征 [B, P, D] (fp16) 及前景 patch 掩码 [B, P] (bool)。"""
        n = images.shape[0]
        embed_dim = getattr(self.model, "embed_dim", getattr(self.model, "num_features", 1024))
        grid = max(1, int(self.proposal_size) // max(1, int(self.patch_size)))
        num_patches = grid * grid
        if n == 0:
            return (
                torch.zeros((0, embed_dim), dtype=torch.float32, device=images.device),
                torch.zeros((0, num_patches, embed_dim), dtype=torch.float16, device=images.device),
                torch.zeros((0, num_patches), dtype=torch.bool, device=images.device),
            )

        # 前景 patch 掩码：归一化后背景严格为 0.0，任意 patch 块内存在显著非零像素即视作前景
        ps = max(1, int(self.patch_size))
        h_p, w_p = images.shape[-2], images.shape[-1]
        gh, gw = h_p // ps, w_p // ps
        energy = images[:, :, : gh * ps, : gw * ps].abs().amax(dim=1)  # [N, gh*ps, gw*ps]
        fg_patch_mask = (
            energy.reshape(n, gh, ps, gw, ps).amax(dim=(2, 4)).reshape(n, gh * gw) > 1e-3
        )

        use_bf16 = (
            self.use_amp
            and images.device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
        )
        cls_chunks, patch_chunks = [], []
        det_on = (
            hasattr(torch, "are_deterministic_algorithms_enabled")
            and torch.are_deterministic_algorithms_enabled()
        )
        if not det_on:
            self._ensure_compiled(images.device)
        has_forward_features = callable(getattr(self.model, "forward_features", None))
        ff_fn = (
            self._compiled_forward_features
            if (not det_on and self._compiled_forward_features is not None)
            else getattr(self.model, "forward_features", None)
        )
        for start in range(0, n, self.chunk_size):
            batch = images[start : start + self.chunk_size]
            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if use_bf16
                else contextlib.nullcontext()
            )
            with amp_ctx:
                if has_forward_features and ff_fn is not None:
                    out = ff_fn(batch)
                else:
                    out = self.model(batch)
            if isinstance(out, dict):
                cls_t = out.get("x_norm_clstoken")
                patch_t = out.get("x_norm_patchtokens")
            else:
                cls_t = out
                patch_t = None
            if cls_t is None:
                cls_t = self.compute_features(batch, token_name="x_norm_clstoken")
            cls_chunks.append(cls_t.float())
            if patch_t is not None and patch_chunks is not None:
                p_norm = torch.nn.functional.normalize(patch_t.float(), dim=-1).to(torch.float16)
                patch_chunks.append(p_norm)
            else:
                patch_chunks = None

        cls_all = torch.cat(cls_chunks, dim=0)
        if patch_chunks is not None and len(patch_chunks) == len(cls_chunks):
            patch_all = torch.cat(patch_chunks, dim=0)
        else:
            patch_all = None
        return cls_all, patch_all, fg_patch_mask

    @torch.inference_mode()
    def compute_features(self, images, token_name):
        """Compute CLS or patch token features (supports both dict and Tensor model outputs)."""
        if token_name not in ("x_norm_clstoken", "x_norm_patchtokens"):
            raise NotImplementedError(f"Unsupported token_name: {token_name}")

        if token_name == "x_norm_patchtokens":
            _, patch_all, _ = self.compute_cls_and_patch_features(images)
            if patch_all is None:
                raise RuntimeError("Underlying DINOv3 model did not return x_norm_patchtokens")
            return patch_all

        if images.shape[0] == 0:
            embed_dim = getattr(self.model, "embed_dim", getattr(self.model, "num_features", 1024))
            return torch.zeros((0, embed_dim), dtype=torch.float32, device=images.device)

        if images.shape[0] > self.chunk_size:
            return self.forward_by_chunk(images)

        use_bf16 = (
            self.use_amp
            and images.device.type == "cuda"
            and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
        )
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if use_bf16
            else contextlib.nullcontext()
        )
        det_on = (
            hasattr(torch, "are_deterministic_algorithms_enabled")
            and torch.are_deterministic_algorithms_enabled()
        )
        if not det_on:
            self._ensure_compiled(images.device)
        m_fn = self._compiled_model if (not det_on and self._compiled_model is not None) else self.model
        with amp_ctx:
            out = m_fn(images)

        if isinstance(out, dict):
            if token_name not in out:
                raise KeyError(f"Token '{token_name}' not found in model output keys: {list(out.keys())}")
            out = out[token_name]

        if out.is_floating_point() and out.dtype != torch.float32:
            out = out.float()
        return out

    @torch.inference_mode()
    def forward_by_chunk(self, processed_rgbs):
        n = processed_rgbs.shape[0]
        if n == 0:
            embed_dim = getattr(self.model, "embed_dim", getattr(self.model, "num_features", 1024))
            return torch.zeros((0, embed_dim), dtype=torch.float32, device=processed_rgbs.device)
        if n <= self.chunk_size:
            return self.compute_features(processed_rgbs, token_name="x_norm_clstoken")
        chunks = []
        for start in range(0, n, self.chunk_size):
            feats = self.compute_features(
                processed_rgbs[start : start + self.chunk_size],
                token_name="x_norm_clstoken",
            )
            chunks.append(feats)
        return torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]

    @torch.inference_mode()
    def forward_cls_token(self, image_np, proposals):
        processed_rgbs = self.process_rgb_proposals(
            image_np, proposals.masks, proposals.boxes
        )
        return self.forward_by_chunk(processed_rgbs)

    @torch.inference_mode()
    def forward(self, image_np, proposals):
        return self.forward_cls_token(image_np, proposals)

