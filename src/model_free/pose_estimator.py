"""Multi-modal unposed RGB-D onboarding pose estimator (masked LoFTR/SIFT, ICP, PoseGraph, nvdiffrast)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gc
import logging
import os
import sys
import threading
import time
from typing import Any, Optional, Sequence

import numpy as np

from .types import OnboardingConfig, ReconstructionCancelledError

logger = logging.getLogger(__name__)

_DEPTH_MIN_M = 0.03
_DEPTH_MAX_M = 5.0
_CROP_SIZE = 320

_LOFTR_LOCK = threading.Lock()
_LOFTR_GPU_LOCK = threading.Lock()
_O3D_RANSAC_LOCK = threading.Lock()
_LOFTR_CACHE: dict[str, Any] = {}


def _check_cancel(cancel_event: Optional[threading.Event]) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise ReconstructionCancelledError("Onboarding pose estimation cancelled")


def _orthogonalize_se3(T: np.ndarray) -> np.ndarray:
    out = np.array(T, dtype=np.float64, copy=True)
    U, _, Vt = np.linalg.svd(out[:3, :3])
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    out[:3, :3] = R
    out[3, :] = [0.0, 0.0, 0.0, 1.0]
    return out


def _pose_delta(T_a: np.ndarray, T_b: np.ndarray) -> tuple[float, float]:
    """Return (rot_deg, trans_m) between two SE(3) transforms."""
    T_rel = np.linalg.inv(T_a) @ T_b
    tr = float(np.trace(T_rel[:3, :3]))
    cos_theta = float(np.clip((tr - 1.0) * 0.5, -1.0, 1.0))
    rot_deg = float(np.degrees(np.arccos(cos_theta)))
    trans_m = float(np.linalg.norm(T_rel[:3, 3]))
    return rot_deg, trans_m


def _solve_kabsch(pts_src: np.ndarray, pts_tgt: np.ndarray) -> np.ndarray:
    c_src = pts_src.mean(axis=0)
    c_tgt = pts_tgt.mean(axis=0)
    P = pts_src - c_src
    Q = pts_tgt - c_tgt
    H = P.T @ Q
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R
    T[:3, 3] = c_tgt - R @ c_src
    return T


def _sample_candidate_indices(N: int, cfg: OnboardingConfig) -> list[int]:
    """Sample candidate indices evenly across the full [0, N-1] onboarding span."""
    stride = 1 if N <= int(cfg.num_keyframes) else max(1, int(cfg.sample_stride))
    pool = np.arange(0, N, stride, dtype=int)
    max_cand = int(cfg.max_onboarding_frames)
    if len(pool) > max_cand:
        pick_pos = np.unique(np.round(np.linspace(0, len(pool) - 1, max_cand)).astype(int))
        cand_indices = pool[pick_pos].tolist()
    else:
        cand_indices = pool.tolist()
    if len(cand_indices) < 2 and N >= 2:
        if 0 not in cand_indices:
            cand_indices.insert(0, 0)
        if (N - 1) not in cand_indices and len(cand_indices) < 2:
            cand_indices.append(N - 1)
        cand_indices = sorted(set(cand_indices))
    return cand_indices


def _build_masked_crop(
    rgb: np.ndarray,
    fg_mask: np.ndarray,
    K: np.ndarray,
    cv2_mod: Any,
    crop_size: int = _CROP_SIZE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int, float]]:
    """Crop square region around fg_mask, resize to 320x320 with neutral gray bg, and return K'."""
    H, W = rgb.shape[:2]
    ys, xs = np.where(fg_mask)
    if len(xs) == 0:
        x1, y1, x2, y2 = 0, 0, W, H
    else:
        x1, y1 = int(xs.min()), int(ys.min())
        x2, y2 = int(xs.max() + 1), int(ys.max() + 1)

    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    side = max(32, int(np.ceil(max(bw, bh) * 1.25)))
    cx_box = 0.5 * (x1 + x2)
    cy_box = 0.5 * (y1 + y2)
    x0 = int(round(cx_box - 0.5 * side))
    y0 = int(round(cy_box - 0.5 * side))

    # Extract square crop with neutral gray (128, 128, 128) padding where out of frame
    crop_sq_rgb = np.full((side, side, 3), 128, dtype=np.uint8)
    crop_sq_fg = np.zeros((side, side), dtype=bool)

    sx1 = max(0, x0)
    sy1 = max(0, y0)
    sx2 = min(W, x0 + side)
    sy2 = min(H, y0 + side)
    if sx2 > sx1 and sy2 > sy1:
        dx1 = sx1 - x0
        dy1 = sy1 - y0
        dx2 = dx1 + (sx2 - sx1)
        dy2 = dy1 + (sy2 - sy1)
        crop_sq_rgb[dy1:dy2, dx1:dx2] = rgb[sy1:sy2, sx1:sx2]
        crop_sq_fg[dy1:dy2, dx1:dx2] = fg_mask[sy1:sy2, sx1:sx2]

    # Mask background BEFORE resizing so INTER_AREA/INTER_LINEAR cannot bleed bg colors into fg border
    crop_sq_rgb[~crop_sq_fg] = 128

    interp = cv2_mod.INTER_AREA if side > crop_size else cv2_mod.INTER_LINEAR
    crop_rgb = cv2_mod.resize(crop_sq_rgb, (crop_size, crop_size), interpolation=interp)
    crop_fg = (
        cv2_mod.resize(
            crop_sq_fg.astype(np.uint8), (crop_size, crop_size), interpolation=cv2_mod.INTER_NEAREST
        )
        > 0
    )
    crop_rgb[~crop_fg] = 128
    crop_gray = cv2_mod.cvtColor(crop_rgb, cv2_mod.COLOR_RGB2GRAY)

    scale = float(crop_size) / float(side)
    K_crop = np.array(
        [
            [K[0, 0] * scale, K[0, 1] * scale, (K[0, 2] - x0 + 0.5) * scale - 0.5],
            [0.0, K[1, 1] * scale, (K[1, 2] - y0 + 0.5) * scale - 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return crop_gray, crop_fg, K_crop, (x0, y0, scale)


def _get_loftr_matcher(device_str: str = "cuda") -> Optional[Any]:
    """Lazily initialize and cache kornia.feature.LoFTR(pretrained='outdoor').

    Only caches ``None`` on permanent ``ImportError`` (missing ``kornia``/``torch``);
    transient runtime/CUDA OOM errors are not cached so subsequent calls can retry.
    """
    with _LOFTR_LOCK:
        if device_str in _LOFTR_CACHE:
            return _LOFTR_CACHE[device_str]
        try:
            import kornia
            import torch
        except ImportError as exc:
            logger.debug("LoFTR matcher unavailable (%s); using SIFT+ICP fallback", exc)
            _LOFTR_CACHE[device_str] = None
            return None

        try:
            if device_str == "cuda" and not torch.cuda.is_available():
                return None
            matcher = kornia.feature.LoFTR(pretrained="outdoor").eval().to(device_str)
            _LOFTR_CACHE[device_str] = matcher
            return matcher
        except Exception as exc:
            logger.debug("LoFTR initialization failed transiently (%s); using SIFT+ICP fallback", exc)
            return None


def clear_loftr_cache() -> None:
    """Release cached LoFTR matcher(s) and reclaim CUDA memory."""
    with _LOFTR_LOCK:
        had_models = any(v is not None for v in _LOFTR_CACHE.values())
        _LOFTR_CACHE.clear()
    if had_models:
        gc.collect()
        if "torch" in sys.modules:
            try:
                import torch

                if torch.cuda.is_available() and torch.cuda.is_initialized():
                    torch.cuda.empty_cache()
            except Exception:
                pass


def _collect_futures(
    futs: Sequence[Any],
    cancel_event: Optional[threading.Event] = None,
) -> list[Any]:
    """Resolve futures in order, cancelling all remaining queued futures on any exception."""
    results: list[Any] = []
    try:
        for fut in futs:
            _check_cancel(cancel_event)
            results.append(fut.result())
        return results
    except BaseException:
        for fut in futs:
            fut.cancel()
        raise


def _lookup_valid_3d(
    uv: np.ndarray,
    depth: np.ndarray,
    valid_mask: np.ndarray,
    K: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 2D->3D back-projection using valid foreground depth (3x3 fallback)."""
    H, W = depth.shape
    N = len(uv)
    if N == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros(0, dtype=bool)

    u_f = uv[:, 0].astype(np.float64)
    v_f = uv[:, 1].astype(np.float64)
    ui = np.rint(u_f).astype(np.int64)
    vi = np.rint(v_f).astype(np.int64)
    in_b = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    ui_c = np.clip(ui, 0, W - 1)
    vi_c = np.clip(vi, 0, H - 1)

    z_val = np.where(in_b & valid_mask[vi_c, ui_c], depth[vi_c, ui_c], np.float32(0.0)).astype(np.float64)

    # Vectorized 3x3 neighbor fallback for boundary subpixel hits
    need_fb = in_b & (z_val <= 0.0)
    if np.any(need_fb):
        fb_idx = np.nonzero(need_fb)[0]
        u_fb = ui[fb_idx]
        v_fb = vi[fb_idx]
        z_acc = np.zeros(len(fb_idx), dtype=np.float64)
        c_acc = np.zeros(len(fb_idx), dtype=np.float64)
        for dv in (-1, 0, 1):
            vv = v_fb + dv
            ok_v = (vv >= 0) & (vv < H)
            vv_c = np.clip(vv, 0, H - 1)
            for du in (-1, 0, 1):
                if dv == 0 and du == 0:
                    continue
                uu = u_fb + du
                ok_uv = ok_v & (uu >= 0) & (uu < W)
                uu_c = np.clip(uu, 0, W - 1)
                hit = ok_uv & valid_mask[vv_c, uu_c]
                z_acc[hit] += depth[vv_c[hit], uu_c[hit]].astype(np.float64)
                c_acc[hit] += 1.0
        has_fb = c_acc > 0.0
        z_val[fb_idx[has_fb]] = z_acc[has_fb] / c_acc[has_fb]

    has_3d = in_b & np.isfinite(z_val) & (z_val >= _DEPTH_MIN_M) & (z_val <= _DEPTH_MAX_M)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    pts3d = np.zeros((N, 3), dtype=np.float64)
    if np.any(has_3d):
        pts3d[has_3d, 0] = (u_f[has_3d] - cx) * z_val[has_3d] / fx
        pts3d[has_3d, 1] = (v_f[has_3d] - cy) * z_val[has_3d] / fy
        pts3d[has_3d, 2] = z_val[has_3d]
    return pts3d, has_3d


def _ransac_kabsch_3d(
    p_src: np.ndarray,
    p_tgt: np.ndarray,
    rng: np.random.Generator,
    inlier_thresh: float = 0.018,
    n_iters: int = 300,
) -> tuple[Optional[np.ndarray], int]:
    p_src = np.asarray(p_src, dtype=np.float64)
    p_tgt = np.asarray(p_tgt, dtype=np.float64)
    n_m = len(p_src)
    if n_m < 4:
        return None, 0

    K = max(1, int(n_iters))
    # Uniformly sample K triples of distinct indices without replacement (fully vectorized)
    i0 = rng.integers(0, n_m, size=K)
    i1 = rng.integers(0, n_m - 1, size=K)
    i1 = np.where(i1 >= i0, i1 + 1, i1)
    i2 = rng.integers(0, n_m - 2, size=K)
    lo = np.minimum(i0, i1)
    hi = np.maximum(i0, i1)
    i2 = np.where(i2 >= lo, i2 + 1, i2)
    i2 = np.where(i2 >= hi, i2 + 1, i2)
    idx = np.stack([i0, i1, i2], axis=1)  # (K, 3)

    src_s = p_src[idx]  # (K, 3, 3)
    tgt_s = p_tgt[idx]  # (K, 3, 3)
    c_src = src_s.mean(axis=1)  # (K, 3)
    c_tgt = tgt_s.mean(axis=1)  # (K, 3)
    P = src_s - c_src[:, None, :]
    Q = tgt_s - c_tgt[:, None, :]

    # Batched (K, 3, 3) Kabsch SVD
    H = np.matmul(P.swapaxes(-1, -2), Q)
    U, _, Vt = np.linalg.svd(H)
    R = np.matmul(Vt.swapaxes(-1, -2), U.swapaxes(-1, -2))
    neg = np.linalg.det(R) < 0.0
    if np.any(neg):
        Vt_fix = Vt[neg].copy()
        Vt_fix[:, -1, :] *= -1.0
        R[neg] = np.matmul(Vt_fix.swapaxes(-1, -2), U[neg].swapaxes(-1, -2))
    t = c_tgt - np.einsum("kij,kj->ki", R, c_src)  # (K, 3)

    # Batched inlier evaluation using squared Euclidean distance
    transformed = np.matmul(p_src[None, :, :], R.swapaxes(-1, -2)) + t[:, None, :]
    diff = transformed - p_tgt[None, :, :]
    err_sq = np.einsum("kni,kni->kn", diff, diff)
    thresh_sq = float(inlier_thresh) * float(inlier_thresh)
    inlier_mask = err_sq < thresh_sq
    counts = inlier_mask.sum(axis=1)
    best_k = int(np.argmax(counts))
    best_count = int(counts[best_k])

    if best_count < 4:
        return None, 0

    best_inliers = inlier_mask[best_k]
    T_ref = _solve_kabsch(p_src[best_inliers], p_tgt[best_inliers])
    trans_ref = (T_ref[:3, :3] @ p_src.T).T + T_ref[:3, 3]
    final_inl = np.sum((trans_ref - p_tgt) ** 2, axis=1) < thresh_sq
    final_cnt = int(final_inl.sum())
    if final_cnt >= 4:
        T_ref = _solve_kabsch(p_src[final_inl], p_tgt[final_inl])
    return _orthogonalize_se3(T_ref), final_cnt


def _get_crop_gray_gpu(feat: dict[str, Any], torch_mod: Any) -> Any:
    """Lazily cache (1, 1, H, W) float32 GPU tensor for LoFTR grayscale crop."""
    t_gpu = feat.get("_crop_gray_gpu")
    if t_gpu is None:
        t_gpu = (
            torch_mod.from_numpy(np.ascontiguousarray(feat["crop_gray"]))
            .to(device="cuda", dtype=torch_mod.float32)
            .mul_(1.0 / 255.0)
            .unsqueeze(0)
            .unsqueeze(0)
        )
        feat["_crop_gray_gpu"] = t_gpu
    return t_gpu


def _solve_loftr_pair_from_matches(
    kp0: np.ndarray,
    kp1: np.ndarray,
    conf: np.ndarray,
    feat_a: dict[str, Any],
    feat_b: dict[str, Any],
    K_arr: np.ndarray,
    cv2_mod: Any,
    rng: np.random.Generator,
    inlier_thresh: float = 0.016,
) -> tuple[Optional[np.ndarray], int]:
    """Filter raw LoFTR correspondences to foreground and solve hybrid 3D Kabsch / EPnP RANSAC."""
    keep = conf >= 0.35
    if int(keep.sum()) < 6:
        return None, 0

    kp0 = kp0[keep]
    kp1 = kp1[keep]
    conf_k = conf[keep]

    # Filter matches to interior foreground regions (eroded by 2px to reject mask-boundary edge matches)
    fg0 = feat_a["crop_fg"]
    fg1 = feat_b["crop_fg"]
    k5 = np.ones((5, 5), dtype=np.uint8)
    fg0_e = cv2_mod.erode(fg0.astype(np.uint8), k5, iterations=1) > 0
    fg1_e = cv2_mod.erode(fg1.astype(np.uint8), k5, iterations=1) > 0
    fg0_use = fg0_e if int(fg0_e.sum()) >= 64 else fg0
    fg1_use = fg1_e if int(fg1_e.sum()) >= 64 else fg1
    cH, cW = fg0_use.shape
    u0c = np.clip(np.rint(kp0[:, 0]).astype(np.int64), 0, cW - 1)
    v0c = np.clip(np.rint(kp0[:, 1]).astype(np.int64), 0, cH - 1)
    u1c = np.clip(np.rint(kp1[:, 0]).astype(np.int64), 0, cW - 1)
    v1c = np.clip(np.rint(kp1[:, 1]).astype(np.int64), 0, cH - 1)
    in_fg = fg0_use[v0c, u0c] & fg1_use[v1c, u1c]

    if int(in_fg.sum()) < 6:
        return None, 0

    kp0 = kp0[in_fg]
    kp1 = kp1[in_fg]
    conf_k = conf_k[in_fg]

    # Keep highest-confidence correspondences for RANSAC (avoid uniform subsampling diluting high-conf matches)
    if len(kp0) > 400:
        sel = np.argsort(-conf_k)[:400]
        kp0 = kp0[sel]
        kp1 = kp1[sel]

    x0_a, y0_a, s_a = feat_a["crop_meta"]
    x0_b, y0_b, s_b = feat_b["crop_meta"]
    uv_a = np.stack([x0_a + (kp0[:, 0] + 0.5) / s_a - 0.5, y0_a + (kp0[:, 1] + 0.5) / s_a - 0.5], axis=-1)
    uv_b = np.stack([x0_b + (kp1[:, 0] + 0.5) / s_b - 0.5, y0_b + (kp1[:, 1] + 0.5) / s_b - 0.5], axis=-1)

    pts_a, has_a = _lookup_valid_3d(uv_a, feat_a["depth"], feat_a["valid_mask"], K_arr)
    pts_b, has_b = _lookup_valid_3d(uv_b, feat_b["depth"], feat_b["valid_mask"], K_arr)

    both = has_a & has_b
    T_res: Optional[np.ndarray] = None
    cnt_res = 0

    # 1) Hybrid 3D-3D Kabsch RANSAC
    if int(both.sum()) >= 6:
        T_res, cnt_res = _ransac_kabsch_3d(
            pts_a[both], pts_b[both], rng=rng, inlier_thresh=inlier_thresh, n_iters=320
        )

    # 2) EPnP RANSAC fallback when one view has sparse depth
    if (T_res is None or cnt_res < 6) and int(has_a.sum()) >= 6:
        try:
            ok, rvec, tvec, inl = cv2_mod.solvePnPRansac(
                pts_a[has_a].astype(np.float64),
                uv_b[has_a].astype(np.float64),
                K_arr.astype(np.float64),
                None,
                iterationsCount=300,
                reprojectionError=4.5,
                confidence=0.99,
                flags=cv2_mod.SOLVEPNP_EPNP,
            )
            if ok and inl is not None and len(inl) >= 6:
                R_mat, _ = cv2_mod.Rodrigues(rvec)
                T_pnp = np.eye(4, dtype=np.float64)
                T_pnp[:3, :3] = R_mat
                T_pnp[:3, 3] = tvec.reshape(3)
                T_res = _orthogonalize_se3(T_pnp)
                cnt_res = int(len(inl))
        except Exception:
            pass
    elif (T_res is None or cnt_res < 6) and int(has_b.sum()) >= 6:
        try:
            ok, rvec, tvec, inl = cv2_mod.solvePnPRansac(
                pts_b[has_b].astype(np.float64),
                uv_a[has_b].astype(np.float64),
                K_arr.astype(np.float64),
                None,
                iterationsCount=300,
                reprojectionError=4.5,
                confidence=0.99,
                flags=cv2_mod.SOLVEPNP_EPNP,
            )
            if ok and inl is not None and len(inl) >= 6:
                R_mat, _ = cv2_mod.Rodrigues(rvec)
                T_ba = np.eye(4, dtype=np.float64)
                T_ba[:3, :3] = R_mat
                T_ba[:3, 3] = tvec.reshape(3)
                T_res = _orthogonalize_se3(np.linalg.inv(T_ba))
                cnt_res = int(len(inl))
        except Exception:
            pass

    return T_res, cnt_res


def _prefetch_loftr_batch(
    pairs: list[tuple[int, int, float]],
    valid_frames: list[tuple[int, dict[str, Any]]],
    K_arr: np.ndarray,
    cv2_mod: Any,
    pair_cache: dict[tuple[int, int], tuple[Optional[np.ndarray], int]],
    *,
    cache_lock: Optional[threading.Lock] = None,
    batch_size: int = 8,
    cancel_event: Optional[threading.Event] = None,
) -> None:
    """Batch-run LoFTR FP16 inference on GPU for multiple PoseGraph edge pairs and populate pair_cache."""
    if not pairs:
        return
    matcher = _get_loftr_matcher("cuda")
    if matcher is None:
        return

    # Deduplicate pairs not yet present in cache
    pending: list[tuple[int, int, float]] = []
    seen: set[tuple[int, int]] = set()
    for idx_a, idx_b, thresh in pairs:
        if idx_a < 0 or idx_b < 0:
            continue
        if (idx_a, idx_b) in seen or (idx_b, idx_a) in seen:
            continue
        if (idx_a, idx_b) in pair_cache or (idx_b, idx_a) in pair_cache:
            continue
        seen.add((idx_a, idx_b))
        pending.append((idx_a, idx_b, thresh))

    if not pending:
        return

    try:
        import torch
    except Exception:
        return

    for start in range(0, len(pending), max(1, int(batch_size))):
        _check_cancel(cancel_event)
        chunk = pending[start : start + max(1, int(batch_size))]
        try:
            with _LOFTR_GPU_LOCK:
                imgs0 = [_get_crop_gray_gpu(valid_frames[a][1], torch) for a, _, _ in chunk]
                imgs1 = [_get_crop_gray_gpu(valid_frames[b][1], torch) for _, b, _ in chunk]
                b0 = torch.cat(imgs0, dim=0)
                b1 = torch.cat(imgs1, dim=0)
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                    out = matcher({"image0": b0, "image1": b1})
                kp0_all = out["keypoints0"].detach().float().cpu().numpy()
                kp1_all = out["keypoints1"].detach().float().cpu().numpy()
                conf_all = out["confidence"].detach().float().cpu().numpy()
                bidx_all = out["batch_indexes"].detach().cpu().numpy()
        except Exception as exc:
            logger.debug("Batched LoFTR forward failed (%s); falling back to per-pair", exc)
            return

        for bi, (idx_a, idx_b, thresh) in enumerate(chunk):
            sel = bidx_all == bi
            if int(sel.sum()) < 6:
                res = (None, 0)
            else:
                pair_rng = np.random.default_rng(idx_a * 10007 + idx_b * 31 + 7)
                res = _solve_loftr_pair_from_matches(
                    kp0_all[sel],
                    kp1_all[sel],
                    conf_all[sel],
                    valid_frames[idx_a][1],
                    valid_frames[idx_b][1],
                    K_arr,
                    cv2_mod=cv2_mod,
                    rng=pair_rng,
                    inlier_thresh=thresh,
                )
            if cache_lock is not None:
                with cache_lock:
                    pair_cache[(idx_a, idx_b)] = res
            else:
                pair_cache[(idx_a, idx_b)] = res


def _loftr_correspondences(
    feat_a: dict[str, Any],
    feat_b: dict[str, Any],
    K_arr: np.ndarray,
    cv2_mod: Any,
    rng: np.random.Generator,
    pair_cache: Optional[dict[tuple[int, int], tuple[Optional[np.ndarray], int]]] = None,
    idx_a: int = -1,
    idx_b: int = -1,
    inlier_thresh: float = 0.016,
    cache_lock: Optional[threading.Lock] = None,
) -> tuple[Optional[np.ndarray], int]:
    """Match masked crops via LoFTR (FP16 + cached GPU tensors) and solve hybrid 3D Kabsch / EPnP RANSAC."""
    if pair_cache is not None and idx_a >= 0 and idx_b >= 0:
        if cache_lock is not None:
            with cache_lock:
                hit_ab = pair_cache.get((idx_a, idx_b))
                hit_ba = pair_cache.get((idx_b, idx_a)) if hit_ab is None else None
        else:
            hit_ab = pair_cache.get((idx_a, idx_b))
            hit_ba = pair_cache.get((idx_b, idx_a)) if hit_ab is None else None
        if hit_ab is not None:
            return hit_ab
        if hit_ba is not None:
            T_ba, cnt_ba = hit_ba
            if T_ba is not None:
                return _orthogonalize_se3(np.linalg.inv(T_ba)), cnt_ba
            return None, 0

    matcher = _get_loftr_matcher("cuda")
    if matcher is None:
        return None, 0

    try:
        import torch

        with _LOFTR_GPU_LOCK:
            img0 = _get_crop_gray_gpu(feat_a, torch)
            img1 = _get_crop_gray_gpu(feat_b, torch)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
                out = matcher({"image0": img0, "image1": img1})
            kp0 = out["keypoints0"].detach().float().cpu().numpy()
            kp1 = out["keypoints1"].detach().float().cpu().numpy()
            conf = out["confidence"].detach().float().cpu().numpy()
    except Exception as exc:
        logger.debug("LoFTR forward failed (%s)", exc)
        return None, 0

    T_res, cnt_res = _solve_loftr_pair_from_matches(
        kp0,
        kp1,
        conf,
        feat_a,
        feat_b,
        K_arr,
        cv2_mod=cv2_mod,
        rng=rng,
        inlier_thresh=inlier_thresh,
    )

    if pair_cache is not None and idx_a >= 0 and idx_b >= 0:
        if cache_lock is not None:
            with cache_lock:
                pair_cache[(idx_a, idx_b)] = (T_res, cnt_res)
        else:
            pair_cache[(idx_a, idx_b)] = (T_res, cnt_res)
    return T_res, cnt_res


def _try_vggt_init(
    valid_frames: list[tuple[int, dict[str, Any]]],
    K_arr: np.ndarray,
    pose_method: str,
    anchor: int = 0,
) -> Optional[list[np.ndarray]]:
    """Optional VGGT initializer on masked crops; raises if explicitly requested and missing."""
    try:
        import vggt  # noqa: F401
    except ImportError as exc:
        if pose_method == "vggt":
            raise RuntimeError(
                "pose_method='vggt' requested, but 'vggt' is not installed in the active environment. "
                "Install vggt optionally or use pose_method='auto' / 'loftr_icp'."
            ) from exc
        return None

    try:
        import cv2
        import torch
        from vggt.models.vggt import VGGT
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri

        if not torch.cuda.is_available():
            if pose_method == "vggt":
                raise RuntimeError("pose_method='vggt' requires CUDA, but CUDA is unavailable")
            return None

        device = torch.device("cuda")
        model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
        # Resize 320x320 gray crops symmetrically to 308x308 (22*14) without shifting principal point
        imgs = []
        for _, f in valid_frames:
            g = cv2.resize(f["crop_gray"], (308, 308), interpolation=cv2.INTER_AREA)
            rgb3 = np.stack([g, g, g], axis=0).astype(np.float32) / 255.0
            imgs.append(rgb3)
        img_t = torch.from_numpy(np.stack(imgs, axis=0)).unsqueeze(0).to(device)
        with torch.inference_mode():
            preds = model(img_t)
            extri, _ = pose_encoding_to_extri_intri(preds["pose_enc"], img_t.shape[-2:])
        extri_np = extri[0].detach().cpu().numpy().astype(np.float64)  # (M, 3, 4) world-to-cam
        cam_in_world = []
        for i in range(len(extri_np)):
            w2c = np.eye(4, dtype=np.float64)
            w2c[:3, :4] = extri_np[i]
            cam_in_world.append(_orthogonalize_se3(np.linalg.inv(w2c)))

        # Fit metric Sim(3) scale between VGGT camera-center baseline and RGB-D centroids
        vggt_c = np.array([T[:3, 3] for T in cam_in_world], dtype=np.float64)
        obs_c = np.array([f["centroid"] for _, f in valid_frames], dtype=np.float64)
        obs_dist = float(np.mean(np.linalg.norm(obs_c, axis=-1)))
        vggt_span = max(float(np.linalg.norm(vggt_c.max(axis=0) - vggt_c.min(axis=0))), 1e-6)
        scale = float(np.clip(obs_dist / vggt_span, 0.05, 20.0))
        anc = int(np.clip(anchor, 0, len(cam_in_world) - 1))
        T_anc_inv = np.linalg.inv(cam_in_world[anc])
        aligned = []
        for T in cam_in_world:
            Tr = T_anc_inv @ T
            Tr[:3, 3] *= scale
            aligned.append(_orthogonalize_se3(Tr))
        return aligned
    except Exception as exc:
        if pose_method == "vggt":
            raise RuntimeError(f"VGGT pose initialization failed: {exc}") from exc
        logger.warning("Optional VGGT initialization skipped (%s)", exc)
        return None


def _extract_foreground_frame(
    rgb: np.ndarray,
    depth: np.ndarray,
    mask: np.ndarray,
    K: np.ndarray,
    min_mask_pixels: int,
    cv2_mod: Any,
    o3d_mod: Any,
    sift: Any,
    occ_mask: Optional[np.ndarray] = None,
) -> Optional[dict[str, Any]]:
    fg_raw = mask & (~occ_mask) if occ_mask is not None else mask
    n_mask = int(fg_raw.sum())
    if n_mask < min_mask_pixels:
        return None

    mask_u8 = fg_raw.astype(np.uint8)
    eroded = fg_raw
    if n_mask >= 1200:
        k5 = np.ones((5, 5), dtype=np.uint8)
        e5 = cv2_mod.erode(mask_u8, k5, iterations=1) > 0
        if int(e5.sum()) >= 300:
            eroded = e5
        else:
            k3 = np.ones((3, 3), dtype=np.uint8)
            e3 = cv2_mod.erode(mask_u8, k3, iterations=1) > 0
            if int(e3.sum()) >= 300:
                eroded = e3
    elif n_mask >= 500:
        k3 = np.ones((3, 3), dtype=np.uint8)
        e3 = cv2_mod.erode(mask_u8, k3, iterations=1) > 0
        if int(e3.sum()) >= 150:
            eroded = e3

    min_valid_depth_px = max(40, min(150, min_mask_pixels // 4))
    fin_pos = np.isfinite(depth) & (depth >= _DEPTH_MIN_M) & (depth <= _DEPTH_MAX_M)
    k3 = np.ones((3, 3), dtype=np.uint8)
    d_pos = np.where(fin_pos, depth, 0.0).astype(np.float32)
    d_sen = np.where(fin_pos, depth, 99.0).astype(np.float32)
    smooth_d = fin_pos & ((cv2_mod.dilate(d_pos, k3) - cv2_mod.erode(d_sen, k3)) <= 0.030)

    valid = eroded & smooth_d
    if int(valid.sum()) < min_valid_depth_px:
        valid = fg_raw & smooth_d
    if int(valid.sum()) < min_valid_depth_px:
        valid = eroded & fin_pos
    if int(valid.sum()) < min_valid_depth_px:
        # Fallback without erosion/gradient filter for sparse depth sensors (e.g. L515 near range)
        valid = fg_raw & fin_pos
    if int(valid.sum()) < min_valid_depth_px:
        return None

    z_vals = depth[valid].astype(np.float64)
    p10, p25, p90 = np.percentile(z_vals, [10.0, 25.0, 90.0])
    if p90 - p10 > 0.25:
        fg_cluster = z_vals[np.abs(z_vals - p25) <= 0.15]
        if len(fg_cluster) >= 40:
            z_vals = fg_cluster
    z_med = float(np.median(z_vals))
    mad = float(np.median(np.abs(z_vals - z_med)))
    band = float(np.clip(max(0.08, 4.5 * mad), 0.08, 0.22))
    valid = valid & (np.abs(depth - z_med) <= band)
    if int(valid.sum()) < 40:
        return None

    vs, us = np.where(valid)
    z = depth[vs, us].astype(np.float64)
    x = (us.astype(np.float64) - K[0, 2]) * z / K[0, 0]
    y = (vs.astype(np.float64) - K[1, 2]) * z / K[1, 1]
    pts = np.stack([x, y, z], axis=1)
    cols = rgb[vs, us].astype(np.float64) / 255.0

    pcd = o3d_mod.geometry.PointCloud()
    pcd.points = o3d_mod.utility.Vector3dVector(pts)
    pcd.colors = o3d_mod.utility.Vector3dVector(cols)

    extent = float(np.ptp(pts, axis=0).max()) if len(pts) > 0 else 0.0
    voxel = float(np.clip(extent * 0.025, 0.002, 0.005))
    if len(pts) < 120:
        voxel = min(voxel, 0.0025)
    pcd = pcd.voxel_down_sample(voxel)
    if len(pcd.points) >= 40:
        pcd_clean, _ = pcd.remove_statistical_outlier(nb_neighbors=16, std_ratio=1.6)
        if len(pcd_clean.points) >= 30:
            pcd = pcd_clean
    if len(pcd.points) < 30:
        return None

    pcd.estimate_normals(
        o3d_mod.geometry.KDTreeSearchParamHybrid(
            radius=max(0.015, voxel * 4.0), max_nn=30
        )
    )
    pcd.orient_normals_towards_camera_location(np.array([0.0, 0.0, 0.0]))

    # Build foreground-masked 320x320 crop for LoFTR and high-res SIFT
    crop_gray, crop_fg, K_crop, crop_meta = _build_masked_crop(rgb, fg_raw, K, cv2_mod)
    x0_c, y0_c, scale_c = crop_meta

    sift_mask_crop = crop_fg.astype(np.uint8) * 255
    kps, des = sift.detectAndCompute(crop_gray, sift_mask_crop)
    H, W = depth.shape
    if kps and des is not None and len(des) > 0:
        pts2d = np.array([kp.pt for kp in kps], dtype=np.float64)
        u_full = x0_c + (pts2d[:, 0] + 0.5) / scale_c - 0.5
        v_full = y0_c + (pts2d[:, 1] + 0.5) / scale_c - 0.5
        u_i = np.rint(u_full).astype(np.int64)
        v_i = np.rint(v_full).astype(np.int64)
        in_b = (u_i >= 0) & (u_i < W) & (v_i >= 0) & (v_i < H)
        ok = np.zeros(len(kps), dtype=bool)
        ok[in_b] = valid[v_i[in_b], u_i[in_b]]
        if int(ok.sum()) >= 3:
            zi = depth[v_i[ok], u_i[ok]].astype(np.float64)
            xi = (u_full[ok] - K[0, 2]) * zi / K[0, 0]
            yi = (v_full[ok] - K[1, 2]) * zi / K[1, 1]
            sift_pts = np.stack([xi, yi, zi], axis=1)
            sift_des = np.asarray(des[ok], dtype=np.float32)
        else:
            sift_pts = np.zeros((0, 3), dtype=np.float64)
            sift_des = np.zeros((0, 128), dtype=np.float32)
    else:
        sift_pts = np.zeros((0, 3), dtype=np.float64)
        sift_des = np.zeros((0, 128), dtype=np.float32)

    ys_m, xs_m = np.where(fg_raw)
    mask_bbox = (
        float(xs_m.min()),
        float(ys_m.min()),
        float(xs_m.max() + 1),
        float(ys_m.max() + 1),
    )
    mask_dil = cv2_mod.dilate(mask_u8, np.ones((7, 7), dtype=np.uint8)) > 0
    pcd_pts = np.asarray(pcd.points)

    return {
        "pcd": pcd,
        "voxel": voxel,
        "sift_pts": sift_pts,
        "sift_des": sift_des,
        "centroid": pcd_pts.mean(axis=0),
        "ext": float(np.ptp(pcd_pts, axis=0).max()),
        "mask_dil": mask_dil,
        "mask_clean": fg_raw.copy(),
        "occ_mask": occ_mask.copy() if occ_mask is not None else np.zeros((H, W), dtype=bool),
        "valid_mask": valid.copy(),
        "mask_bbox": mask_bbox,
        "depth": depth,
        "rgb": rgb,
        "crop_gray": crop_gray,
        "crop_fg": crop_fg,
        "K_crop": K_crop,
        "crop_meta": crop_meta,
    }


def _sift_ransac_3d(
    src_pts: np.ndarray,
    src_des: np.ndarray,
    tgt_pts: np.ndarray,
    tgt_des: np.ndarray,
    cv2_mod: Any,
    rng: np.random.Generator,
    inlier_thresh: float = 0.018,
    n_iters: int = 300,
) -> tuple[Optional[np.ndarray], int]:
    if len(src_pts) < 6 or len(tgt_pts) < 6:
        return None, 0

    matcher = cv2_mod.BFMatcher(cv2_mod.NORM_L2)
    raw_matches = matcher.knnMatch(src_des, tgt_des, k=2)
    q_idx: list[int] = []
    t_idx: list[int] = []
    for pair in raw_matches:
        if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance:
            q_idx.append(pair[0].queryIdx)
            t_idx.append(pair[0].trainIdx)
    if len(q_idx) < 6:
        return None, 0

    p_src = np.asarray(src_pts[q_idx], dtype=np.float64)
    p_tgt = np.asarray(tgt_pts[t_idx], dtype=np.float64)
    return _ransac_kabsch_3d(
        p_src, p_tgt, rng=rng, inlier_thresh=inlier_thresh, n_iters=n_iters
    )


def _sift_ransac_3d_cached(
    feat_a: dict[str, Any],
    feat_b: dict[str, Any],
    cv2_mod: Any,
    rng: np.random.Generator,
    sift_cache: Optional[dict[tuple[int, int], tuple[Optional[np.ndarray], int]]] = None,
    cache_lock: Optional[threading.Lock] = None,
    idx_a: int = -1,
    idx_b: int = -1,
    inlier_thresh: float = 0.018,
    n_iters: int = 300,
) -> tuple[Optional[np.ndarray], int]:
    """Cached symmetric lookup wrapper around _sift_ransac_3d."""
    if sift_cache is not None and idx_a >= 0 and idx_b >= 0:
        if cache_lock is not None:
            with cache_lock:
                hit_ab = sift_cache.get((idx_a, idx_b))
                hit_ba = sift_cache.get((idx_b, idx_a)) if hit_ab is None else None
        else:
            hit_ab = sift_cache.get((idx_a, idx_b))
            hit_ba = sift_cache.get((idx_b, idx_a)) if hit_ab is None else None
        if hit_ab is not None:
            return hit_ab
        if hit_ba is not None:
            T_ba, cnt_ba = hit_ba
            if T_ba is not None:
                return _orthogonalize_se3(np.linalg.inv(T_ba)), cnt_ba
            return None, 0

    res = _sift_ransac_3d(
        feat_a["sift_pts"],
        feat_a["sift_des"],
        feat_b["sift_pts"],
        feat_b["sift_des"],
        cv2_mod=cv2_mod,
        rng=rng,
        inlier_thresh=inlier_thresh,
        n_iters=n_iters,
    )
    if sift_cache is not None and idx_a >= 0 and idx_b >= 0:
        if cache_lock is not None:
            with cache_lock:
                sift_cache[(idx_a, idx_b)] = res
        else:
            sift_cache[(idx_a, idx_b)] = res
    return res


def _eval_reprojection(
    pts_ob: np.ndarray,
    T_cam_in_ob: np.ndarray,
    K: np.ndarray,
    feat: dict[str, Any],
) -> tuple[float, float, float]:
    """Return (in_mask_ratio, bbox_iou, free_space_violation) for canonical pts projected to frame."""
    if len(pts_ob) == 0:
        return 0.0, 0.0, 1.0
    mask_dil = feat["mask_dil"]
    H, W = mask_dil.shape
    T_ob_in_cam = np.linalg.inv(T_cam_in_ob)
    pts_sub = pts_ob[:: max(1, len(pts_ob) // 600)] if len(pts_ob) > 600 else pts_ob
    pts_cam = (T_ob_in_cam[:3, :3] @ pts_sub.T).T + T_ob_in_cam[:3, 3]
    z = pts_cam[:, 2]
    vz = z >= _DEPTH_MIN_M
    if int(vz.sum()) == 0:
        return 0.0, 0.0, 1.0
    u = K[0, 0] * pts_cam[vz, 0] / z[vz] + K[0, 2]
    v = K[1, 1] * pts_cam[vz, 1] / z[vz] + K[1, 2]
    zp = z[vz]
    ui = np.round(u).astype(int)
    vi = np.round(v).astype(int)
    in_img = (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
    if int(in_img.sum()) == 0:
        return 0.0, 0.0, 1.0

    in_msk = np.zeros(len(ui), dtype=bool)
    in_msk[in_img] = mask_dil[vi[in_img], ui[in_img]]
    in_mask_ratio = float(in_msk.mean())

    bx1, by1, bx2, by2 = feat["mask_bbox"]
    px1, py1, px2, py2 = float(u.min()), float(v.min()), float(u.max() + 1.0), float(v.max() + 1.0)
    ix1, iy1 = max(bx1, px1), max(by1, py1)
    ix2, iy2 = min(bx2, px2), min(by2, py2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (bx2 - bx1) * (by2 - by1) + (px2 - px1) * (py2 - py1) - inter
    bbox_iou = float(inter / union) if union > 0.0 else 0.0

    dep = feat["depth"]
    obs_d = np.zeros(len(ui), dtype=np.float32)
    obs_d[in_img] = dep[vi[in_img], ui[in_img]]
    has_d = in_img & in_msk & np.isfinite(obs_d) & (obs_d >= _DEPTH_MIN_M) & (obs_d <= _DEPTH_MAX_M)
    fsv = float((zp[has_d] < obs_d[has_d] - 0.035).mean()) if int(has_d.sum()) > 10 else 0.0
    return in_mask_ratio, bbox_iou, fsv


def _pcd_color_error(
    src_pcd: Any,
    tgt_pcd: Any,
    T_mat: np.ndarray,
    o3d_mod: Any,
    max_dist: float = 0.016,
) -> tuple[float, float]:
    """Return (mean L1 RGB error over nearest correspondences, src color std) for symmetry slip checks."""
    try:
        if not (src_pcd.has_colors() and tgt_pcd.has_colors()):
            return 0.0, 0.0
        src_col = np.asarray(src_pcd.colors, dtype=np.float64)
        tgt_col = np.asarray(tgt_pcd.colors, dtype=np.float64)
        if len(src_col) < 15 or len(tgt_col) < 15:
            return 0.0, 0.0
        col_std = float(np.std(src_col))
        ev = o3d_mod.pipelines.registration.evaluate_registration(src_pcd, tgt_pcd, max_dist, T_mat)
        corr = np.asarray(ev.correspondence_set, dtype=np.int64)
        if len(corr) < 15:
            return 0.25, col_std
        err = float(np.mean(np.abs(src_col[corr[:, 0]] - tgt_col[corr[:, 1]])))
        return err, col_std
    except Exception:
        return 0.0, 0.0


def _refine_icp(
    src_pcd: Any,
    tgt_pcd: Any,
    init_T: np.ndarray,
    o3d_mod: Any,
    max_cent_shift: Optional[float] = None,
    max_rot_deg: Optional[float] = 35.0,
    tight_rgb_only: bool = False,
) -> tuple[np.ndarray, float, float]:
    reg = o3d_mod.pipelines.registration
    src_pts = np.asarray(src_pcd.points)
    tgt_pts = np.asarray(tgt_pcd.points)
    has_colors = bool(src_pcd.has_colors() and tgt_pcd.has_colors())
    src_col = np.asarray(src_pcd.colors, dtype=np.float64) if has_colors else None
    tgt_col = np.asarray(tgt_pcd.colors, dtype=np.float64) if has_colors else None
    src_c = src_pts.mean(axis=0) if len(src_pts) > 0 else np.zeros(3)
    tgt_c = tgt_pts.mean(axis=0) if len(tgt_pts) > 0 else np.zeros(3)
    if max_cent_shift is None:
        ext = float(np.ptp(tgt_pts, axis=0).max()) if len(tgt_pts) > 0 else 0.2
        max_cent_shift = max(0.10, 0.9 * ext)

    T_init = _orthogonalize_se3(init_T)
    init_mapped_c = T_init[:3, :3] @ src_c + T_init[:3, 3]

    def _eval(T_mat: np.ndarray) -> tuple[float, float, float, bool]:
        mapped_c = T_mat[:3, :3] @ src_c + T_mat[:3, 3]
        if not np.all(np.isfinite(mapped_c)) or float(np.linalg.norm(mapped_c - tgt_c)) > max_cent_shift:
            return 0.0, 1.0, 0.0, False
        if tight_rgb_only and float(np.linalg.norm(mapped_c - init_mapped_c)) > 0.015:
            return 0.0, 1.0, 0.0, False
        if max_rot_deg is not None and _pose_delta(T_init, T_mat)[0] > max_rot_deg:
            return 0.0, 1.0, 0.0, False
        try:
            ev = reg.evaluate_registration(src_pcd, tgt_pcd, 0.016, T_mat)
            fit = float(ev.fitness)
            rmse = float(ev.inlier_rmse) if fit > 0.0 else 1.0
            cerr = 0.0
            if has_colors and src_col is not None and tgt_col is not None:
                corr = np.asarray(ev.correspondence_set, dtype=np.int64)
                if len(corr) >= 15:
                    cerr = float(np.mean(np.abs(src_col[corr[:, 0]] - tgt_col[corr[:, 1]])))
            return fit, rmse, cerr, True
        except Exception:
            return 0.0, 1.0, 0.0, False

    T_best = T_init
    best_fit, best_rmse, best_cerr, best_ok = _eval(T_best)
    best_score = (best_fit - 3.5 * best_rmse - 0.45 * best_cerr) if best_ok else -1e9

    def _try_accept(T_cand_raw: np.ndarray) -> bool:
        nonlocal T_best, best_fit, best_rmse, best_cerr, best_score, best_ok
        if not np.all(np.isfinite(T_cand_raw)):
            return False
        if best_ok and np.allclose(T_cand_raw, T_best, atol=1e-4, rtol=0.0):
            return True
        T_cand = _orthogonalize_se3(T_cand_raw)
        fit_c, rmse_c, cerr_c, ok_c = _eval(T_cand)
        if not ok_c or fit_c <= 0.0:
            return False
        score_c = fit_c - 3.5 * rmse_c - 0.45 * cerr_c
        if not best_ok or score_c >= best_score - 0.002:
            T_best, best_fit, best_rmse, best_cerr, best_score, best_ok = (
                T_cand,
                fit_c,
                rmse_c,
                cerr_c,
                score_c,
                True,
            )
            return True
        return False

    if tight_rgb_only:
        for radius in (0.014, 0.008):
            try:
                res = reg.registration_colored_icp(
                    src_pcd,
                    tgt_pcd,
                    radius,
                    T_best,
                    reg.TransformationEstimationForColoredICP(lambda_geometric=0.65),
                    reg.ICPConvergenceCriteria(max_iteration=20),
                )
                _try_accept(res.transformation)
            except Exception:
                pass
        return T_best, best_fit, best_rmse

    # Multi-scale Point-to-Plane ICP (coarse-to-medium)
    for radius in (0.026, 0.015):
        try:
            res = reg.registration_icp(
                src_pcd,
                tgt_pcd,
                radius,
                T_best,
                reg.TransformationEstimationPointToPlane(),
                reg.ICPConvergenceCriteria(max_iteration=20),
            )
            _try_accept(res.transformation)
        except Exception:
            pass

    # Multi-scale Colored-ICP with Point-to-Plane / Point-to-Point fallbacks
    for radius in (0.014, 0.008):
        refined = False
        try:
            res = reg.registration_colored_icp(
                src_pcd,
                tgt_pcd,
                radius,
                T_best,
                reg.TransformationEstimationForColoredICP(lambda_geometric=0.72),
                reg.ICPConvergenceCriteria(max_iteration=20),
            )
            refined = _try_accept(res.transformation)
        except Exception:
            pass

        if not refined:
            try:
                res = reg.registration_icp(
                    src_pcd,
                    tgt_pcd,
                    radius,
                    T_best,
                    reg.TransformationEstimationPointToPlane(),
                    reg.ICPConvergenceCriteria(max_iteration=20),
                )
                refined = _try_accept(res.transformation)
            except Exception:
                pass

        if not refined and not (best_ok and best_fit >= 0.65 and best_rmse <= 0.009):
            try:
                res = reg.registration_icp(
                    src_pcd,
                    tgt_pcd,
                    radius * 1.5,
                    T_best,
                    reg.TransformationEstimationPointToPoint(),
                    reg.ICPConvergenceCriteria(max_iteration=20),
                )
                _try_accept(res.transformation)
            except Exception:
                pass

    return T_best, best_fit, best_rmse


def _fpfh_ransac_3d(
    src_pcd: Any,
    tgt_pcd: Any,
    o3d_mod: Any,
    voxel_size: float = 0.008,
    seed: int = 0,
) -> Optional[np.ndarray]:
    reg = o3d_mod.pipelines.registration
    try:
        src_pts = np.asarray(src_pcd.points)
        tgt_pts = np.asarray(tgt_pcd.points)
        ext = float(max(np.ptp(src_pts, axis=0).max(), np.ptp(tgt_pts, axis=0).max()))
        v = float(min(voxel_size, max(0.003, ext * 0.05)))
        if min(len(src_pts), len(tgt_pts)) < 50:
            v = min(v, 0.004)
        src_down = src_pcd.voxel_down_sample(v)
        tgt_down = tgt_pcd.voxel_down_sample(v)
        if len(src_down.points) < 10 or len(tgt_down.points) < 10:
            src_down = src_pcd
            tgt_down = tgt_pcd
        radius_norm = v * 2.5
        radius_feat = v * 5.0
        if not src_down.has_normals():
            src_down.estimate_normals(
                o3d_mod.geometry.KDTreeSearchParamHybrid(radius=radius_norm, max_nn=30)
            )
        if not tgt_down.has_normals():
            tgt_down.estimate_normals(
                o3d_mod.geometry.KDTreeSearchParamHybrid(radius=radius_norm, max_nn=30)
            )
        src_fpfh = reg.compute_fpfh_feature(
            src_down,
            o3d_mod.geometry.KDTreeSearchParamHybrid(radius=radius_feat, max_nn=100),
        )
        tgt_fpfh = reg.compute_fpfh_feature(
            tgt_down,
            o3d_mod.geometry.KDTreeSearchParamHybrid(radius=radius_feat, max_nn=100),
        )
        # Open3D RANSAC uses a process-global RNG; lock + seed deterministically across threads
        with _O3D_RANSAC_LOCK:
            if (
                hasattr(o3d_mod, "utility")
                and hasattr(o3d_mod.utility, "random")
                and hasattr(o3d_mod.utility.random, "seed")
            ):
                o3d_mod.utility.random.seed(int(seed))
            res = reg.registration_ransac_based_on_feature_matching(
                src_down,
                tgt_down,
                src_fpfh,
                tgt_fpfh,
                True,
                v * 2.5,
                reg.TransformationEstimationPointToPoint(False),
                3,
                [
                    reg.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                    reg.CorrespondenceCheckerBasedOnDistance(v * 2.5),
                ],
                reg.RANSACConvergenceCriteria(4000, 0.99),
            )
        if np.all(np.isfinite(res.transformation)):
            return _orthogonalize_se3(res.transformation)
    except Exception:
        return None
    return None


def _register_pair(
    src_feat: dict[str, Any],
    tgt_feat: dict[str, Any],
    cv2_mod: Any,
    o3d_mod: Any,
    rng: np.random.Generator,
    init_T: Optional[np.ndarray] = None,
    *,
    init_inliers: int = 0,
    K_arr: Optional[np.ndarray] = None,
    use_loftr: bool = False,
    loftr_cache: Optional[dict[tuple[int, int], tuple[Optional[np.ndarray], int]]] = None,
    loftr_cache_lock: Optional[threading.Lock] = None,
    sift_cache: Optional[dict[tuple[int, int], tuple[Optional[np.ndarray], int]]] = None,
    sift_cache_lock: Optional[threading.Lock] = None,
    src_id: int = -1,
    tgt_id: int = -1,
) -> tuple[np.ndarray, float, float, int]:
    src_pcd = src_feat["pcd"]
    tgt_pcd = tgt_feat["pcd"]
    src_c = np.asarray(src_feat["centroid"], dtype=np.float64)
    tgt_c = np.asarray(tgt_feat["centroid"], dtype=np.float64)
    tgt_pts = np.asarray(tgt_pcd.points)
    max_ext = float(np.ptp(tgt_pts, axis=0).max()) if len(tgt_pts) > 0 else 0.2
    max_cent_shift = max(0.15, 1.5 * max_ext)

    def _plausible(T_mat: np.ndarray) -> bool:
        c_mapped = T_mat[:3, :3] @ src_c + T_mat[:3, 3]
        return float(np.linalg.norm(c_mapped - tgt_c)) <= max_cent_shift

    candidates: list[tuple[str, np.ndarray, float, float]] = []
    best_feat_inl = 0
    T_feat_anchor: Optional[np.ndarray] = None
    fit_feat_anchor = 0.0
    rmse_feat_anchor = 1.0

    # Fast path when a reliable relative pose prior is already supplied (e.g. PoseGraph edge)
    T_cent_ref: Optional[np.ndarray] = None
    fit_cent_ref = 0.0
    rmse_cent_ref = 1.0
    if init_T is not None:
        T_cent_init = _orthogonalize_se3(init_T)
        T_cent_ref, fit_cent_ref, rmse_cent_ref = _refine_icp(
            src_pcd, tgt_pcd, T_cent_init, o3d_mod
        )
        if _plausible(T_cent_ref):
            # Guard against symmetric cylinder/box rotational slip: only short-circuit before SIFT/LoFTR
            # if photometric color error is also tight (or object is textureless).
            cerr_cent, cstd_cent = _pcd_color_error(src_pcd, tgt_pcd, T_cent_ref, o3d_mod)
            color_ok = (cstd_cent < 0.05) or (cerr_cent <= 0.11)
            if fit_cent_ref >= 0.65 and rmse_cent_ref <= 0.008 and color_ok:
                return T_cent_ref, fit_cent_ref, rmse_cent_ref, max(int(init_inliers), 16)
            candidates.append(("cent", T_cent_ref, fit_cent_ref, rmse_cent_ref))

    # 1) SIFT 3D-3D Kabsch RANSAC on masked crop (cached symmetrically per pair)
    T_sift, n_sift_inl = _sift_ransac_3d_cached(
        src_feat,
        tgt_feat,
        cv2_mod=cv2_mod,
        rng=rng,
        sift_cache=sift_cache,
        cache_lock=sift_cache_lock,
        idx_a=src_id,
        idx_b=tgt_id,
    )
    fit_sift_ref = 0.0
    if T_sift is not None:
        T_sift_ref, fit_sift_ref, rmse_sift_ref = _refine_icp(
            src_pcd, tgt_pcd, T_sift, o3d_mod
        )
        if _plausible(T_sift_ref):
            candidates.append(("sift", T_sift_ref, fit_sift_ref, rmse_sift_ref))
            best_feat_inl = n_sift_inl
            T_feat_anchor = T_sift_ref
            fit_feat_anchor = fit_sift_ref
            rmse_feat_anchor = rmse_sift_ref

    # 2) LoFTR dense/semi-dense correspondence matching (prioritized when SIFT is weak/sparse)
    if use_loftr and K_arr is not None and (n_sift_inl < 10 or fit_sift_ref < 0.55):
        T_loftr, n_loftr_inl = _loftr_correspondences(
            src_feat,
            tgt_feat,
            K_arr,
            cv2_mod=cv2_mod,
            rng=rng,
            pair_cache=loftr_cache,
            idx_a=src_id,
            idx_b=tgt_id,
            inlier_thresh=float(np.clip(0.08 * max_ext, 0.008, 0.025)),
            cache_lock=loftr_cache_lock,
        )
        if T_loftr is not None and _plausible(T_loftr):
            T_l_ref, fit_l, rmse_l = _refine_icp(src_pcd, tgt_pcd, T_loftr, o3d_mod)
            if _plausible(T_l_ref):
                candidates.append(("loftr", T_l_ref, fit_l, rmse_l))
                if n_loftr_inl > best_feat_inl:
                    best_feat_inl = n_loftr_inl
                    T_feat_anchor = T_l_ref
                    fit_feat_anchor = fit_l
                    rmse_feat_anchor = rmse_l

    # 3) Centroid alignment when init_T was not provided — short-circuit on high-consensus matches
    high_consensus_feat = (
        T_feat_anchor is not None
        and best_feat_inl >= 12
        and fit_feat_anchor >= 0.68
        and rmse_feat_anchor <= 0.009
    )
    if init_T is None and not high_consensus_feat:
        T_cent_init = np.eye(4, dtype=np.float64)
        T_cent_init[:3, 3] = tgt_c - src_c
        T_cent_ref, fit_cent_ref, rmse_cent_ref = _refine_icp(
            src_pcd, tgt_pcd, T_cent_init, o3d_mod
        )
        if _plausible(T_cent_ref):
            candidates.append(("cent", T_cent_ref, fit_cent_ref, rmse_cent_ref))

    # 4) FPFH + RANSAC fallback if low feature support & low fitness
    best_fit_so_far = max((c[2] for c in candidates), default=0.0)
    if best_feat_inl < 6 and best_fit_so_far < 0.55:
        T_fpfh = _fpfh_ransac_3d(src_pcd, tgt_pcd, o3d_mod, seed=max(0, src_id * 1009 + tgt_id * 17 + 13))
        if T_fpfh is not None and _plausible(T_fpfh):
            T_fpfh_ref, fit_fpfh, rmse_fpfh = _refine_icp(
                src_pcd, tgt_pcd, T_fpfh, o3d_mod
            )
            if _plausible(T_fpfh_ref):
                candidates.append(("fpfh", T_fpfh_ref, fit_fpfh, rmse_fpfh))

    if not candidates:
        T_fallback = np.eye(4, dtype=np.float64)
        T_fallback[:3, 3] = tgt_c - src_c
        return T_fallback, 0.0, 1.0, best_feat_inl

    # Planar/cylindrical texture slip guard: anchor to strong LoFTR/SIFT support
    if T_feat_anchor is not None and best_feat_inl >= 8 and fit_feat_anchor >= 0.35 and _plausible(T_feat_anchor):
        filtered: list[tuple[str, np.ndarray, float, float]] = []
        for tag, T_c, fit_c, rmse_c in candidates:
            if tag not in ("loftr", "sift"):
                rot_d, trans_d = _pose_delta(T_feat_anchor, T_c)
                if rot_d > 15.0 or trans_d > 0.04:
                    continue
            filtered.append((tag, T_c, fit_c, rmse_c))
        if filtered:
            candidates = filtered

    best = max(candidates, key=lambda item: item[2] - 4.0 * item[3])
    return best[1], best[2], best[3], best_feat_inl


def _select_diverse_keyframes(
    good_cands: list[int],
    cand_poses: list[np.ndarray],
    *,
    num_keyframes: int,
    min_rot_deg: float,
    min_trans_m: float,
    anchor_idx: Optional[int] = None,
) -> list[int]:
    """Deduplicate near-stationary frames, then select up to `num_keyframes` via SE(3) Farthest-Pose Sampling."""
    if not good_cands:
        return []
    budget = max(2, int(num_keyframes))

    # Step 1: sequential deduplication of stationary / duplicate frames
    unique: list[int] = [good_cands[0]]
    for k in good_cands[1:]:
        rot_d, trans_d = _pose_delta(cand_poses[unique[-1]], cand_poses[k])
        if rot_d >= float(min_rot_deg) or trans_d >= float(min_trans_m):
            unique.append(k)

    # Static-short-clip fallback when diversity yields < 2 keyframes
    if len(unique) < 2:
        target_k = min(len(good_cands), max(2, min(4, budget)))
        picks = np.linspace(0, len(good_cands) - 1, target_k, dtype=int)
        unique = sorted(set(good_cands[p] for p in picks))
        if len(unique) < 2:
            unique = good_cands[:2]

    if len(unique) <= budget:
        return unique

    # Step 2: greedy SE(3) Farthest-Pose Sampling across viewing sphere
    n_u = len(unique)
    dist_mat = np.zeros((n_u, n_u), dtype=np.float64)
    for i in range(n_u):
        Ti = cand_poses[unique[i]]
        for j in range(i + 1, n_u):
            rd, td = _pose_delta(Ti, cand_poses[unique[j]])
            d = rd / 15.0 + td / 0.05
            dist_mat[i, j] = d
            dist_mat[j, i] = d

    start_pos = 0
    if anchor_idx is not None and anchor_idx in unique:
        start_pos = unique.index(anchor_idx)

    chosen_pos: list[int] = [start_pos]
    chosen_mask = np.zeros(n_u, dtype=bool)
    chosen_mask[start_pos] = True
    min_dists = dist_mat[:, start_pos].copy()

    while len(chosen_pos) < budget:
        cand_dists = np.where(chosen_mask, -1.0, min_dists)
        best_pos = int(np.argmax(cand_dists))
        if cand_dists[best_pos] < 0.0:
            break
        chosen_pos.append(best_pos)
        chosen_mask[best_pos] = True
        min_dists = np.minimum(min_dists, dist_mat[:, best_pos])

    # Sort back into chronological order for sequential PoseGraph adjacency
    chosen_pos.sort()
    return [unique[p] for p in chosen_pos]


def _build_fused_points_for_poses(
    selected: list[int],
    valid_frames: list[tuple[int, dict[str, Any]]],
    poses_arr: np.ndarray,
    max_pts: int = 3000,
) -> np.ndarray:
    chunks: list[np.ndarray] = []
    for i, sel_idx in enumerate(selected):
        pts_i = np.asarray(valid_frames[sel_idx][1]["pcd"].points, dtype=np.float64)
        if len(pts_i) == 0:
            continue
        T = poses_arr[i]
        chunks.append((T[:3, :3] @ pts_i.T).T + T[:3, 3])
    if not chunks:
        return np.zeros((0, 3), dtype=np.float64)
    merged = np.vstack(chunks)
    if len(merged) > max_pts:
        stride = max(1, len(merged) // max_pts)
        merged = merged[::stride][:max_pts]
    return merged


def _validate_pose_graph_solution(
    opt_poses: np.ndarray,
    stage1_poses: np.ndarray,
    selected: list[int],
    valid_frames: list[tuple[int, dict[str, Any]]],
    K_arr: np.ndarray,
    *,
    ref_ext: float,
    stage1_ext: float,
    n_loop_edges: int = 0,
) -> bool:
    """Validate PoseGraph-optimized poses against THEIR OWN fused cloud (never drifted Stage-1 cloud)."""
    if opt_poses.shape != stage1_poses.shape or not np.all(np.isfinite(opt_poses)):
        return False
    max_center_drift = max(0.25, 1.8 * max(ref_ext, stage1_ext))
    max_allowed_ext = max(1.45 * stage1_ext, 2.2 * ref_ext)

    opt_pts = _build_fused_points_for_poses(selected, valid_frames, opt_poses, max_pts=3000)
    if len(opt_pts) == 0:
        return False
    opt_ext = float(np.ptp(opt_pts, axis=0).max())
    if not np.isfinite(opt_ext) or opt_ext <= 1e-4 or opt_ext > max_allowed_ext:
        return False

    opt_imrs: list[float] = []
    opt_fsvs: list[float] = []
    for i, sel_idx in enumerate(selected):
        feat_i = valid_frames[sel_idx][1]
        ci = feat_i["centroid"]
        mapped_c = opt_poses[i, :3, :3] @ ci + opt_poses[i, :3, 3]
        if not np.all(np.isfinite(mapped_c)) or float(np.linalg.norm(mapped_c)) > max_center_drift:
            return False
        imr_i, _, fsv_i = _eval_reprojection(opt_pts, opt_poses[i], K_arr, feat_i)
        if fsv_i > 0.35:
            return False
        opt_imrs.append(imr_i)
        opt_fsvs.append(fsv_i)

    mean_opt_imr = float(np.mean(opt_imrs))
    min_opt_imr = float(np.min(opt_imrs))
    mean_opt_fsv = float(np.mean(opt_fsvs))
    p95_opt_fsv = float(np.percentile(opt_fsvs, 95.0)) if opt_fsvs else 0.0
    if mean_opt_imr < 0.65 or min_opt_imr < 0.42 or mean_opt_fsv > 0.14 or p95_opt_fsv > 0.24:
        return False

    # Compare apples-to-apples against Stage-1 poses evaluated on Stage-1's own fused cloud
    s1_pts = _build_fused_points_for_poses(selected, valid_frames, stage1_poses, max_pts=3000)
    if len(s1_pts) == 0:
        return True
    s1_imrs: list[float] = []
    s1_fsvs: list[float] = []
    for i, sel_idx in enumerate(selected):
        imr_s, _, fsv_s = _eval_reprojection(s1_pts, stage1_poses[i], K_arr, valid_frames[sel_idx][1])
        s1_imrs.append(imr_s)
        s1_fsvs.append(fsv_s)

    opt_score = mean_opt_imr - 2.0 * mean_opt_fsv
    s1_score = float(np.mean(s1_imrs)) - 2.0 * float(np.mean(s1_fsvs))
    margin = 0.06 if n_loop_edges > 0 else 0.03
    return opt_score >= (s1_score - margin)


def _filter_masks_and_build_occluders(
    rgbs_kf: np.ndarray,
    depths_kf: np.ndarray,
    masks_kf: np.ndarray,
    cv2_mod: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Prune background depth bleed & detect hand/foreground occluders."""
    M, H, W = masks_kf.shape[:3]
    clean_masks_255 = np.zeros((M, H, W), dtype=np.uint8)
    occ_masks_01 = np.zeros((M, H, W), dtype=np.uint8)

    k3 = np.ones((3, 3), dtype=np.uint8)
    k5 = np.ones((5, 5), dtype=np.uint8)
    k_ring = np.ones((61, 61), dtype=np.uint8)

    for i in range(M):
        raw_m = np.asarray(masks_kf[i]) > 0
        n_raw = int(raw_m.sum())
        if n_raw == 0:
            continue

        raw_u8 = raw_m.astype(np.uint8)
        clean_m = raw_m.copy()
        if n_raw >= 800:
            e3 = cv2_mod.erode(raw_u8, k3, iterations=1) > 0
            if int(e3.sum()) >= max(40, int(0.5 * n_raw)):
                clean_m = e3

        d = depths_kf[i]
        fin = np.isfinite(d) & (d >= _DEPTH_MIN_M) & (d <= _DEPTH_MAX_M)
        occ_m = np.zeros((H, W), dtype=bool)

        valid_fg = clean_m & fin
        if int(valid_fg.sum()) >= 30:
            z_vals = d[valid_fg].astype(np.float64)
            p10, p25, p90 = np.percentile(z_vals, [10.0, 25.0, 90.0])
            if p90 - p10 > 0.25:
                fg_cluster = z_vals[np.abs(z_vals - p25) <= 0.15]
                if len(fg_cluster) >= 30:
                    z_vals = fg_cluster
            z_med = float(np.median(z_vals))
            mad = float(np.median(np.abs(z_vals - z_med)))
            z_p05 = float(np.percentile(z_vals, 5.0))
            band = float(np.clip(max(0.075, 4.2 * mad), 0.075, 0.20))

            # Remove background depth bleed from object mask
            bg_leak = clean_m & fin & (d > z_med + band)
            # Detect foreground occluders (e.g., fingers closer than object surface) inside raw mask
            front_thresh = min(z_med - band, z_p05 - 0.025)
            fg_occ_in = raw_m & fin & (d < front_thresh)

            cand_clean = clean_m & (~bg_leak) & (~fg_occ_in)
            min_keep = max(40, int(0.35 * n_raw))
            if int(cand_clean.sum()) >= min_keep:
                clean_m = cand_clean
            elif int((raw_m & (~bg_leak)).sum()) >= min_keep:
                clean_m = raw_m & (~bg_leak)
            else:
                clean_m = raw_m.copy()

            # Detect hand/foreground occluders in 60px ring outside clean_m
            ring = (cv2_mod.dilate(raw_u8, k_ring, iterations=1) > 0) & (~clean_m)
            n_ring = int(ring.sum())
            if n_ring > 0:
                ycrcb = cv2_mod.cvtColor(rgbs_kf[i], cv2_mod.COLOR_RGB2YCrCb)
                Y_ch = ycrcb[:, :, 0]
                Cr_ch = ycrcb[:, :, 1]
                Cb_ch = ycrcb[:, :, 2]
                skin = (
                    (Y_ch >= 45)
                    & (Cr_ch >= 133)
                    & (Cr_ch <= 173)
                    & (Cb_ch >= 77)
                    & (Cb_ch <= 127)
                )
                near_obj_d = fin & (d <= z_med + 0.10)
                closer_d = fin & (d < z_p05 - 0.020)
                ring_occ = ring & ((skin & near_obj_d) | closer_d)
                if int(ring_occ.sum()) > 0:
                    ring_occ_u8 = cv2_mod.morphologyEx(
                        ring_occ.astype(np.uint8), cv2_mod.MORPH_OPEN, k3
                    )
                    ring_occ_u8 = cv2_mod.dilate(ring_occ_u8, k5, iterations=1)
                    ring_occ_clean = (ring_occ_u8 > 0) & ring
                    if int(ring_occ_clean.sum()) <= int(0.75 * n_ring):
                        occ_m = fg_occ_in | ring_occ_clean
                    else:
                        occ_m = fg_occ_in
                else:
                    occ_m = fg_occ_in
            else:
                occ_m = fg_occ_in

            occ_m = occ_m & (~clean_m)

        clean_masks_255[i] = clean_m.astype(np.uint8) * 255
        occ_masks_01[i] = occ_m.astype(np.uint8)

    return clean_masks_255, occ_masks_01


def _refine_poses_nvdiffrast(
    poses_init: np.ndarray,
    selected: list[int],
    valid_frames: list[tuple[int, dict[str, Any]]],
    K_arr: np.ndarray,
    ref_kf_i: int,
    ref_ext: float,
    o3d_mod: Any,
    cancel_event: Optional[threading.Event] = None,
    n_steps: int = 45,
) -> tuple[np.ndarray, bool]:
    """Refine SE(3) poses jointly on GPU under soft silhouette IoU + masked depth L1."""
    try:
        import nvdiffrast.torch as dr
        import torch
        from .gs_reconstructor import _axis_angle_to_se3
        from .texture_baker import _GLCAM_IN_CVCAM, _get_glctx, _projection_matrix_from_intrinsics_ydown

        if not torch.cuda.is_available():
            return poses_init, False
    except Exception:
        return poses_init, False

    _check_cancel(cancel_event)
    M_kf = len(selected)
    if M_kf < 2:
        return poses_init, False

    # Build fast coarse TSDF proxy mesh from PoseGraph-aligned keyframes
    first_feat = valid_frames[selected[0]][1]
    H, W = first_feat["depth"].shape[:2]
    ob_in_cams_init_np = np.linalg.inv(poses_init)
    voxel_proxy = float(np.clip(ref_ext / 42.0, 0.003, 0.015))
    volume = o3d_mod.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_proxy,
        sdf_trunc=4.0 * voxel_proxy,
        color_type=o3d_mod.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    intrinsics = o3d_mod.camera.PinholeCameraIntrinsic(
        W, H, float(K_arr[0, 0]), float(K_arr[1, 1]), float(K_arr[0, 2]), float(K_arr[1, 2])
    )
    for i, sel_idx in enumerate(selected):
        _check_cancel(cancel_event)
        feat = valid_frames[sel_idx][1]
        d_clean = np.where(feat["valid_mask"], feat["depth"], np.float32(0.0)).astype(np.float32)
        if int((d_clean > 0).sum()) < 25:
            continue
        rgbd = o3d_mod.geometry.RGBDImage.create_from_color_and_depth(
            o3d_mod.geometry.Image(np.ascontiguousarray(feat["rgb"])),
            o3d_mod.geometry.Image(np.ascontiguousarray(d_clean)),
            depth_scale=1.0,
            depth_trunc=_DEPTH_MAX_M,
            convert_rgb_to_intensity=False,
        )
        volume.integrate(rgbd, intrinsics, ob_in_cams_init_np[i])

    proxy_o3d = volume.extract_triangle_mesh()
    verts = np.asarray(proxy_o3d.vertices, dtype=np.float32)
    faces = np.asarray(proxy_o3d.triangles, dtype=np.int32)
    if len(verts) < 30 or len(faces) < 30:
        return poses_init, False

    # Keep only largest connected component to suppress floaters
    import trimesh

    proxy_tm = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    comps = proxy_tm.split(only_watertight=False)
    if comps:
        proxy_tm = max(comps, key=lambda c: len(c.faces))
    if len(proxy_tm.vertices) < 30 or len(proxy_tm.faces) < 30:
        return poses_init, False

    device = torch.device("cuda")
    glctx = _get_glctx(device)

    pos_t = torch.as_tensor(np.asarray(proxy_tm.vertices, dtype=np.float32), device=device)
    faces_t = torch.as_tensor(np.asarray(proxy_tm.faces, dtype=np.int32), device=device).contiguous()
    glcam = torch.as_tensor(_GLCAM_IN_CVCAM, device=device)
    proj = torch.as_tensor(
        _projection_matrix_from_intrinsics_ydown(
            K_arr.astype(np.float32), H, W, znear=0.005, zfar=10.0
        ),
        device=device,
    )
    proj_gl = proj @ glcam

    ob_in_cams_base = torch.as_tensor(ob_in_cams_init_np.astype(np.float32), device=device)
    masks_t = torch.as_tensor(
        np.stack([valid_frames[s][1]["mask_clean"].astype(np.float32) for s in selected], axis=0),
        device=device,
    )
    occ_t = torch.as_tensor(
        np.stack([valid_frames[s][1]["occ_mask"] for s in selected], axis=0),
        device=device,
    )
    depths_t = torch.as_tensor(
        np.stack([valid_frames[s][1]["depth"].astype(np.float32) for s in selected], axis=0),
        device=device,
    )
    valid_m_t = torch.as_tensor(
        np.stack([valid_frames[s][1]["valid_mask"] for s in selected], axis=0),
        device=device,
    )
    d_fin_all = torch.isfinite(depths_t) & (depths_t >= _DEPTH_MIN_M) & (depths_t <= _DEPTH_MAX_M)
    valid_d_t = d_fin_all & valid_m_t & (~occ_t)
    # Zero out invalid/NaN depth values once so branchless weighted averages stay NaN-free
    depths_safe_t = torch.where(valid_d_t, depths_t, torch.zeros_like(depths_t))
    d_bg_fin_all = d_fin_all & (masks_t < 0.5)

    d_rot = torch.nn.Parameter(torch.zeros((M_kf, 3), device=device, dtype=torch.float32))
    d_trans = torch.nn.Parameter(torch.zeros((M_kf, 3), device=device, dtype=torch.float32))
    max_t_delta = float(np.clip(0.25 * ref_ext, 0.015, 0.04))
    max_r_delta = 0.14  # ~8 deg

    # Hoist fixed anchor mask outside the optimization loop
    anchor_mask = torch.ones((M_kf, 1), device=device, dtype=torch.float32)
    anchor_mask[ref_kf_i] = 0.0

    opt = torch.optim.Adam(
        [
            {"params": [d_rot], "lr": 3.0e-3},
            {"params": [d_trans], "lr": 1.5e-3},
        ]
    )

    ones_v = torch.ones((pos_t.shape[0], 1), device=device, dtype=torch.float32)
    best_loss_val = float("inf")
    init_loss_val = float("inf")
    prev_check_loss = float("inf")
    stale_checks = 0
    best_rot = d_rot.detach().clone()
    best_trans = d_trans.detach().clone()
    chunk = min(12, M_kf)
    total_steps = int(n_steps)

    for step in range(total_steps):
        if step % 10 == 0:
            _check_cancel(cancel_event)
        opt.zero_grad(set_to_none=True)

        dr_c = d_rot.clamp(-max_r_delta, max_r_delta)
        dt_c = d_trans.clamp(-max_t_delta, max_t_delta)
        delta_T_all = _axis_angle_to_se3(dr_c * anchor_mask, dt_c * anchor_mask)
        ob_in_cams = delta_T_all @ ob_in_cams_base

        total_loss = torch.tensor(0.0, device=device)
        for s0 in range(0, M_kf, chunk):
            s1 = min(M_kf, s0 + chunk)
            ob_c = ob_in_cams[s0:s1]
            pts_cam = (
                torch.einsum("bij,vj->bvi", ob_c[:, :3, :3], pos_t) + ob_c[:, None, :3, 3]
            ).contiguous()
            pts_homo = torch.cat([pts_cam, ones_v[None].expand(s1 - s0, -1, -1)], dim=-1)
            pos_clip = torch.einsum("ij,bvj->bvi", proj_gl, pts_homo).contiguous()

            rast_out, _ = dr.rasterize(glctx, pos_clip, faces_t, resolution=[H, W])
            alpha_raw = (rast_out[..., -1:] > 0).float().contiguous()
            alpha_aa = dr.antialias(alpha_raw, rast_out, pos_clip, faces_t)
            alpha_img = torch.flip(alpha_aa[..., 0], dims=[1])

            z_map, _ = dr.interpolate(pts_cam[..., 2:3].contiguous(), rast_out, faces_t)
            z_img = torch.flip(z_map[..., 0], dims=[1])
            hit_img = torch.flip(rast_out[..., -1] > 0, dims=[1])

            m_b = masks_t[s0:s1]
            occ_b = occ_t[s0:s1]
            d_b = depths_t[s0:s1]
            d_safe_b = depths_safe_t[s0:s1]
            vd_b = valid_d_t[s0:s1]

            # Exclude hand occluders & closer rigid foreground occluders from silhouette carving
            rigid_occ = d_bg_fin_all[s0:s1] & (d_b < (z_img.detach() - 0.015))
            w_eval = (~(occ_b | rigid_occ)).float()
            # Normalize L1 silhouette error by foreground+predicted union area rather than full image
            fg_union_sum = (((alpha_img.detach() > 0.05) | (m_b > 0.5)).float() * w_eval).sum(
                dim=(1, 2)
            ).clamp(min=1.0)

            l_sil_l1 = (torch.abs(alpha_img - m_b) * w_eval).sum(dim=(1, 2)) / fg_union_sum
            inter = (alpha_img * m_b * w_eval).sum(dim=(1, 2))
            denom = ((alpha_img + m_b) * w_eval).sum(dim=(1, 2)).clamp(min=1e-4)
            l_dice = 1.0 - (2.0 * inter + 1e-4) / denom
            l_sil = torch.mean(l_sil_l1 + 0.5 * l_dice)

            # Branchless weighted average eliminates GPU->CPU syncs per chunk per step
            d_mask_f = (vd_b & hit_img).float()
            l_depth = (torch.abs(z_img - d_safe_b) * d_mask_f).sum() / d_mask_f.sum().clamp(min=1.0)

            w_chunk = float(s1 - s0) / float(M_kf)
            total_loss = total_loss + w_chunk * (1.0 * l_sil + 2.5 * l_depth)

        reg_loss = 1e-3 * (torch.mean(dr_c**2) + torch.mean(dt_c**2))
        loss_step = total_loss + reg_loss

        # Check convergence every 10 steps (plus step 0) to avoid per-step GPU syncs
        is_check = (step == 0) or (step % 10 == 0)
        if is_check:
            val = float(total_loss.detach().item())
            if step == 0:
                init_loss_val = val
            if np.isfinite(val) and val < best_loss_val:
                best_loss_val = val
                best_rot = (dr_c * anchor_mask).detach().clone()
                best_trans = (dt_c * anchor_mask).detach().clone()
            if step >= 20 and np.isfinite(val) and np.isfinite(prev_check_loss):
                if (prev_check_loss - val) < 1e-4 * max(1.0, abs(prev_check_loss)):
                    stale_checks += 1
                    if stale_checks >= 2:
                        break
                else:
                    stale_checks = 0
            prev_check_loss = val

        loss_step.backward()
        opt.step()

    # Evaluate final optimized parameters after the last opt.step() so final progress is never discarded
    with torch.no_grad():
        dr_f = d_rot.clamp(-max_r_delta, max_r_delta) * anchor_mask
        dt_f = d_trans.clamp(-max_t_delta, max_t_delta) * anchor_mask
        delta_T_f = _axis_angle_to_se3(dr_f, dt_f)
        ob_in_cams_f = delta_T_f @ ob_in_cams_base
        final_loss = torch.tensor(0.0, device=device)
        for s0 in range(0, M_kf, chunk):
            s1 = min(M_kf, s0 + chunk)
            ob_c = ob_in_cams_f[s0:s1]
            pts_cam = (
                torch.einsum("bij,vj->bvi", ob_c[:, :3, :3], pos_t) + ob_c[:, None, :3, 3]
            ).contiguous()
            pts_homo = torch.cat([pts_cam, ones_v[None].expand(s1 - s0, -1, -1)], dim=-1)
            pos_clip = torch.einsum("ij,bvj->bvi", proj_gl, pts_homo).contiguous()
            rast_out, _ = dr.rasterize(glctx, pos_clip, faces_t, resolution=[H, W])
            alpha_raw_f = (rast_out[..., -1:] > 0).float().contiguous()
            try:
                alpha_aa_f = dr.antialias(alpha_raw_f, rast_out, pos_clip, faces_t)
                alpha_img = torch.flip(alpha_aa_f[..., 0], dims=[1])
            except Exception:
                alpha_img = torch.flip(alpha_raw_f[..., 0], dims=[1])
            z_map, _ = dr.interpolate(pts_cam[..., 2:3].contiguous(), rast_out, faces_t)
            z_img = torch.flip(z_map[..., 0], dims=[1])
            hit_img = torch.flip(rast_out[..., -1] > 0, dims=[1])
            m_b = masks_t[s0:s1]
            occ_b = occ_t[s0:s1]
            d_b = depths_t[s0:s1]
            d_safe_b = depths_safe_t[s0:s1]
            vd_b = valid_d_t[s0:s1]
            rigid_occ = d_bg_fin_all[s0:s1] & (d_b < (z_img - 0.015))
            w_eval = (~(occ_b | rigid_occ)).float()
            fg_union_sum = (((alpha_img > 0.05) | (m_b > 0.5)).float() * w_eval).sum(
                dim=(1, 2)
            ).clamp(min=1.0)
            l_sil_l1 = (torch.abs(alpha_img - m_b) * w_eval).sum(dim=(1, 2)) / fg_union_sum
            inter = (alpha_img * m_b * w_eval).sum(dim=(1, 2))
            denom = ((alpha_img + m_b) * w_eval).sum(dim=(1, 2)).clamp(min=1e-4)
            l_dice = 1.0 - (2.0 * inter + 1e-4) / denom
            l_sil = torch.mean(l_sil_l1 + 0.5 * l_dice)
            d_mask_f = (vd_b & hit_img).float()
            l_depth = (torch.abs(z_img - d_safe_b) * d_mask_f).sum() / d_mask_f.sum().clamp(min=1.0)
            final_loss = final_loss + (float(s1 - s0) / float(M_kf)) * (1.0 * l_sil + 2.5 * l_depth)
        final_val = float(final_loss.item())
        if np.isfinite(final_val) and final_val < best_loss_val:
            best_loss_val = final_val
            best_rot = dr_f.detach().clone()
            best_trans = dt_f.detach().clone()

    if not np.isfinite(best_loss_val) or best_loss_val >= init_loss_val - 1e-4:
        return poses_init, False

    with torch.no_grad():
        delta_best = _axis_angle_to_se3(best_rot, best_trans)
        ob_in_cams_opt = (delta_best @ ob_in_cams_base).cpu().numpy().astype(np.float64)
        cam_in_obs_opt = np.stack(
            [_orthogonalize_se3(np.linalg.inv(T)) for T in ob_in_cams_opt], axis=0
        )

    if not np.all(np.isfinite(cam_in_obs_opt)):
        return poses_init, False
    return cam_in_obs_opt, True


def estimate_onboarding_poses(
    rgbs: Sequence[np.ndarray] | np.ndarray,
    depths: Sequence[np.ndarray] | np.ndarray,
    masks: Sequence[np.ndarray] | np.ndarray,
    K: np.ndarray,
    cfg: OnboardingConfig,
    *,
    occ_masks: Optional[Sequence[np.ndarray] | np.ndarray] = None,
    cancel_event: Optional[threading.Event] = None,
) -> tuple[list[int], np.ndarray, dict[str, Any]]:
    """Select diverse onboarding keyframes and estimate consistent OpenCV cam_in_obs poses."""
    import cv2
    import open3d as o3d

    _check_cancel(cancel_event)
    t0 = time.perf_counter()
    if hasattr(o3d, "utility") and hasattr(o3d.utility, "random") and hasattr(o3d.utility.random, "seed"):
        o3d.utility.random.seed(0)

    rgb_list = [np.asarray(r) for r in rgbs]
    dep_list = [np.asarray(d, dtype=np.float32) for d in depths]
    msk_list = [np.asarray(m) > 0 for m in masks]
    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    N = len(rgb_list)
    if N < 2:
        raise ValueError(f"At least 2 frames are required for onboarding, got {N}")

    pose_method = str(getattr(cfg, "pose_method", "auto"))
    use_loftr = pose_method in ("auto", "vggt", "loftr_icp")
    if pose_method == "loftr_icp":
        try:
            import kornia  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "pose_method='loftr_icp' requested, but 'kornia' is not installed."
            ) from exc

    cand_indices = _sample_candidate_indices(N, cfg)
    n_workers = min(8, max(2, os.cpu_count() or 4))

    sift_cache: dict[tuple[int, int], tuple[Optional[np.ndarray], int]] = {}
    sift_cache_lock = threading.Lock()
    loftr_cache: dict[tuple[int, int], tuple[Optional[np.ndarray], int]] = {}
    loftr_cache_lock = threading.Lock()

    with ThreadPoolExecutor(max_workers=n_workers) as executor:
        tls = threading.local()

        def _extract_one(idx: int) -> tuple[int, Optional[dict[str, Any]]]:
            _check_cancel(cancel_event)
            sift_local = getattr(tls, "sift", None)
            if sift_local is None:
                sift_local = cv2.SIFT_create(nfeatures=800, contrastThreshold=0.015, edgeThreshold=15)
                tls.sift = sift_local
            occ_i = (np.asarray(occ_masks[idx]) > 0) if occ_masks is not None else None
            feat = _extract_foreground_frame(
                rgb_list[idx],
                dep_list[idx],
                msk_list[idx],
                K_arr,
                min_mask_pixels=int(cfg.min_mask_pixels),
                cv2_mod=cv2,
                o3d_mod=o3d,
                sift=sift_local,
                occ_mask=occ_i,
            )
            return idx, feat

        valid_frames: list[tuple[int, dict[str, Any]]] = []
        if len(cand_indices) <= 2:
            for idx in cand_indices:
                r_idx, feat = _extract_one(idx)
                if feat is not None:
                    valid_frames.append((r_idx, feat))
        else:
            extract_futs = [executor.submit(_extract_one, idx) for idx in cand_indices]
            try:
                for fut in extract_futs:
                    _check_cancel(cancel_event)
                    r_idx, feat = fut.result()
                    if feat is not None:
                        valid_frames.append((r_idx, feat))
            except BaseException:
                for fut in extract_futs:
                    fut.cancel()
                raise

        if len(valid_frames) < 2:
            raise ValueError(
                f"Insufficient valid foreground RGB-D frames (< 2) out of {len(cand_indices)} candidates; "
                "check masks and depth coverage."
            )

        M_cand = len(valid_frames)
        npts_arr = np.array([len(f["pcd"].points) for _, f in valid_frames], dtype=np.float64)
        nsift_arr = np.array([len(f["sift_pts"]) for _, f in valid_frames], dtype=np.float64)
        med_pts = float(np.median(npts_arr))
        rich_exts = [f["ext"] for _, f in valid_frames if len(f["pcd"].points) >= 0.30 * float(npts_arr.max())]
        ref_ext = float(np.median(rich_exts)) if rich_exts else float(np.median([f["ext"] for _, f in valid_frames]))

        if npts_arr[0] >= max(250.0, 0.35 * float(npts_arr.max())) and nsift_arr[0] >= 20.0:
            anchor = 0
        else:
            anchor_scores = np.minimum(npts_arr, 1200.0) + 15.0 * np.minimum(nsift_arr, 80.0)
            anchor = int(np.argmax(anchor_scores))

        c_anchor = valid_frames[anchor][1]["centroid"]
        T_anchor = np.eye(4, dtype=np.float64)
        T_anchor[:3, 3] = -c_anchor

        # Optional VGGT global initializer (strictly optional unless pose_method == "vggt")
        vggt_poses = (
            _try_vggt_init(valid_frames, K_arr, pose_method, anchor=anchor)
            if pose_method in ("auto", "vggt")
            else None
        )

        cand_poses: list[np.ndarray] = [np.eye(4, dtype=np.float64) for _ in range(M_cand)]
        cand_fitness: list[float] = [0.0 for _ in range(M_cand)]
        cand_pair_fitness: list[float] = [0.0 for _ in range(M_cand)]
        cand_rmse: list[float] = [1.0 for _ in range(M_cand)]
        cand_sift_inl: list[int] = [0 for _ in range(M_cand)]
        cand_reproj: list[float] = [0.0 for _ in range(M_cand)]
        cand_fsv: list[float] = [0.0 for _ in range(M_cand)]

        cand_poses[anchor] = T_anchor
        cand_fitness[anchor] = 1.0
        cand_pair_fitness[anchor] = 1.0
        cand_rmse[anchor] = 0.0
        cand_reproj[anchor] = 1.0
        cand_fsv[anchor] = 0.0

        model_pcd = o3d.geometry.PointCloud(valid_frames[anchor][1]["pcd"])
        model_pcd.transform(T_anchor)
        if len(valid_frames[anchor][1]["sift_pts"]) > 0:
            sp0 = valid_frames[anchor][1]["sift_pts"]
            sd0 = valid_frames[anchor][1]["sift_des"]
            if len(sp0) > 200:
                sel0 = np.linspace(0, len(sp0) - 1, 200, dtype=int)
                sp0, sd0 = sp0[sel0], sd0[sel0]
            model_sift_pts = (T_anchor[:3, :3] @ sp0.T).T + T_anchor[:3, 3]
            model_sift_des = sd0.copy()
        else:
            model_sift_pts = np.zeros((0, 3), dtype=np.float64)
            model_sift_des = np.zeros((0, 128), dtype=np.float32)
        sift_bank_poses: list[np.ndarray] = [T_anchor.copy()]

        def _track_sequence(seq_ks: list[int]) -> None:
            nonlocal model_pcd, model_sift_pts, model_sift_des
            last_good_k = anchor
            for k in seq_ks:
                _check_cancel(cancel_event)
                feat_k = valid_frames[k][1]
                feat_ref = valid_frames[last_good_k][1]
                T_ref = cand_poses[last_good_k]
                mpts = np.asarray(model_pcd.points)
                mcent = mpts.mean(axis=0)
                cur_ext = float(np.ptp(mpts, axis=0).max()) if len(mpts) > 0 else ref_ext
                max_cshift = max(0.12, 0.90 * max(ref_ext, cur_ext))

                step_prev = k - 1 if k > anchor else k + 1
                feat_step = valid_frames[step_prev][1]
                T_step_base = cand_poses[step_prev]

                # Phase 1: run independent per-frame hypotheses concurrently (Open3D ICP & OpenCV SIFT release GIL)
                fut_mod_prev = executor.submit(
                    _refine_icp,
                    feat_k["pcd"],
                    model_pcd,
                    T_ref,
                    o3d,
                    max_cent_shift=max_cshift,
                    max_rot_deg=35.0,
                )
                fut_step_pair = executor.submit(
                    _register_pair,
                    feat_k,
                    feat_step,
                    cv2,
                    o3d,
                    np.random.default_rng(k * 97 + 1),
                    None,
                    K_arr=K_arr,
                    use_loftr=use_loftr,
                    loftr_cache=loftr_cache,
                    loftr_cache_lock=loftr_cache_lock,
                    sift_cache=sift_cache,
                    sift_cache_lock=sift_cache_lock,
                    src_id=k,
                    tgt_id=step_prev,
                )
                fut_vggt = None
                if vggt_poses is not None:
                    T_vggt = _orthogonalize_se3(T_anchor @ vggt_poses[k])
                    fut_vggt = executor.submit(
                        _refine_icp,
                        feat_k["pcd"],
                        model_pcd,
                        T_vggt,
                        o3d,
                        max_cent_shift=max_cshift,
                        max_rot_deg=35.0,
                    )
                fut_mod_step = None
                if step_prev != last_good_k and max(cand_fitness[step_prev], cand_pair_fitness[step_prev]) >= 0.30:
                    fut_mod_step = executor.submit(
                        _refine_icp,
                        feat_k["pcd"],
                        model_pcd,
                        T_step_base,
                        o3d,
                        max_cent_shift=max_cshift,
                        max_rot_deg=30.0,
                    )
                # Only run separate SIFT RANSAC against last_good_k if it differs from step_prev
                fut_sift_prev = None
                if last_good_k != step_prev:
                    fut_sift_prev = executor.submit(
                        _sift_ransac_3d_cached,
                        feat_k,
                        feat_ref,
                        cv2,
                        np.random.default_rng(k * 97 + 2),
                        sift_cache,
                        sift_cache_lock,
                        k,
                        last_good_k,
                    )
                fut_sift_mod = None
                if len(model_sift_pts) >= 6:
                    fut_sift_mod = executor.submit(
                        _sift_ransac_3d,
                        feat_k["sift_pts"],
                        feat_k["sift_des"],
                        model_sift_pts,
                        model_sift_des,
                        cv2,
                        np.random.default_rng(k * 97 + 3),
                    )

                hyps: list[tuple[str, np.ndarray, float, float, int]] = []
                phase1_futs = [
                    f
                    for f in (
                        fut_mod_prev,
                        fut_step_pair,
                        fut_vggt,
                        fut_mod_step,
                        fut_sift_prev,
                        fut_sift_mod,
                    )
                    if f is not None
                ]
                try:
                    Tm1, fm1, rm1 = fut_mod_prev.result()
                    hyps.append(("mod_prev", Tm1, fm1, rm1, 0))

                    if fut_vggt is not None:
                        Tv1, fv1, rv1 = fut_vggt.result()
                        hyps.append(("vggt", Tv1, fv1, rv1, 0))
                    if fut_mod_step is not None:
                        Tm_s, fm_s, rm_s = fut_mod_step.result()
                        hyps.append(("mod_step", Tm_s, fm_s, rm_s, 0))

                    T_rel_step, p_fit, p_rmse, p_inl = fut_step_pair.result()
                    pair_fit_k = p_fit
                    pair_rmse_k = p_rmse

                    # Reuse cached SIFT result when last_good_k == step_prev (eliminates duplicate SIFT RANSAC)
                    if fut_sift_prev is not None:
                        T_s_pair, n_inl_pair = fut_sift_prev.result()
                    else:
                        T_s_pair, n_inl_pair = _sift_ransac_3d_cached(
                            feat_k,
                            feat_ref,
                            cv2_mod=cv2,
                            rng=np.random.default_rng(k * 97 + 2),
                            sift_cache=sift_cache,
                            cache_lock=sift_cache_lock,
                            idx_a=k,
                            idx_b=last_good_k,
                        )

                    T_s_mod, n_inl_mod = fut_sift_mod.result() if fut_sift_mod is not None else (None, 0)
                except BaseException:
                    for fut in phase1_futs:
                        fut.cancel()
                    raise

                # Helper to short-circuit duplicate model_pcd ICP ONLY when poses are virtually identical
                def _match_converged_hyp(T_cand: np.ndarray) -> Optional[tuple[np.ndarray, float, float]]:
                    for _tag, T_h, f_h, r_h, _inl_h in hyps:
                        if f_h >= 0.72 and r_h <= 0.008:
                            rd_h, td_h = _pose_delta(T_cand, T_h)
                            if rd_h <= 0.4 and td_h <= 0.001:
                                return T_h, f_h, r_h
                    return None

                # Phase 2: collect distinct follow-up model_pcd ICP refinements and run them in parallel
                phase2_jobs: list[tuple[str, Any, int]] = []

                if p_fit >= 0.35:
                    T_step_chain = _orthogonalize_se3(T_step_base @ T_rel_step)
                    rot_step_delta, _ = _pose_delta(T_step_base, T_step_chain)
                    if rot_step_delta <= 45.0 or p_inl >= 6:
                        ev_chain = o3d.pipelines.registration.evaluate_registration(
                            feat_k["pcd"], model_pcd, 0.016, T_step_chain
                        )
                        hyps.append(
                            (
                                "step_pair_raw",
                                T_step_chain,
                                max(float(ev_chain.fitness), 0.75 * p_fit),
                                float(ev_chain.inlier_rmse) if ev_chain.fitness > 0 else p_rmse,
                                p_inl,
                            )
                        )
                        matched_sp = _match_converged_hyp(T_step_chain)
                        if matched_sp is not None:
                            hyps.append(("step_pair_mod", matched_sp[0], matched_sp[1], matched_sp[2], p_inl))
                        else:
                            phase2_jobs.append(
                                (
                                    "step_pair_mod",
                                    executor.submit(
                                        _refine_icp,
                                        feat_k["pcd"],
                                        model_pcd,
                                        T_step_chain,
                                        o3d,
                                        max_cent_shift=max_cshift,
                                        max_rot_deg=15.0,
                                    ),
                                    p_inl,
                                )
                            )

                if use_loftr and last_good_k != step_prev and (p_fit < 0.55 or p_inl < 8):
                    T_l_pair, n_l_pair = _loftr_correspondences(
                        feat_k,
                        feat_ref,
                        K_arr,
                        cv2_mod=cv2,
                        rng=np.random.default_rng(k * 97 + 4),
                        pair_cache=loftr_cache,
                        idx_a=k,
                        idx_b=last_good_k,
                        inlier_thresh=float(np.clip(0.08 * ref_ext, 0.008, 0.025)),
                        cache_lock=loftr_cache_lock,
                    )
                    if T_l_pair is not None:
                        T_init_lp = _orthogonalize_se3(T_ref @ T_l_pair)
                        matched_lp = _match_converged_hyp(T_init_lp)
                        if matched_lp is not None:
                            hyps.append(("loftr_prev", matched_lp[0], matched_lp[1], matched_lp[2], n_l_pair))
                        else:
                            phase2_jobs.append(
                                (
                                    "loftr_prev",
                                    executor.submit(
                                        _refine_icp,
                                        feat_k["pcd"],
                                        model_pcd,
                                        T_init_lp,
                                        o3d,
                                        max_cent_shift=max_cshift,
                                        max_rot_deg=12.0 if n_l_pair >= 8 else 25.0,
                                        tight_rgb_only=(n_l_pair >= 10),
                                    ),
                                    n_l_pair,
                                )
                            )

                if T_s_pair is not None:
                    T_init_sp = _orthogonalize_se3(T_ref @ T_s_pair)
                    matched_s = _match_converged_hyp(T_init_sp)
                    if matched_s is not None:
                        hyps.append(("sift_prev", matched_s[0], matched_s[1], matched_s[2], n_inl_pair))
                    else:
                        phase2_jobs.append(
                            (
                                "sift_prev",
                                executor.submit(
                                    _refine_icp,
                                    feat_k["pcd"],
                                    model_pcd,
                                    T_init_sp,
                                    o3d,
                                    max_cent_shift=max_cshift,
                                    max_rot_deg=10.0 if n_inl_pair >= 8 else 25.0,
                                    tight_rgb_only=(n_inl_pair >= 8),
                                ),
                                n_inl_pair,
                            )
                        )

                if T_s_mod is not None:
                    matched_m = _match_converged_hyp(T_s_mod)
                    if matched_m is not None:
                        hyps.append(("sift_mod", matched_m[0], matched_m[1], matched_m[2], n_inl_mod))
                    else:
                        phase2_jobs.append(
                            (
                                "sift_mod",
                                executor.submit(
                                    _refine_icp,
                                    feat_k["pcd"],
                                    model_pcd,
                                    T_s_mod,
                                    o3d,
                                    max_cent_shift=max_cshift,
                                    max_rot_deg=10.0 if n_inl_mod >= 8 else 25.0,
                                    tight_rgb_only=(n_inl_mod >= 8),
                                ),
                                n_inl_mod,
                            )
                        )

                try:
                    for tag_j, fut_j, inl_j in phase2_jobs:
                        _check_cancel(cancel_event)
                        Tj, fj, rj = fut_j.result()
                        hyps.append((tag_j, Tj, fj, rj, inl_j))
                except BaseException:
                    for _, fut_j, _ in phase2_jobs:
                        fut_j.cancel()
                    raise

                scored: list[tuple[float, str, np.ndarray, float, float, float, float, int]] = []
                for tag, Tc, fc, rc, inl_c in hyps:
                    imr, biou, fsv = _eval_reprojection(mpts, Tc, K_arr, feat_k)
                    cerr_m, _ = _pcd_color_error(feat_k["pcd"], model_pcd, Tc, o3d)
                    rot_d, _ = _pose_delta(T_step_base, Tc)
                    rot_pen = 0.25 if (rot_d > 40.0 and inl_c < 8) else 0.0
                    feat_bonus = 0.12 * min(float(inl_c) / 15.0, 1.0)
                    sc = fc - 3.5 * rc - 0.35 * cerr_m + 0.65 * imr + 0.20 * biou - 0.80 * fsv + feat_bonus - rot_pen
                    scored.append((sc, tag, Tc, fc, rc, imr, fsv, inl_c))

                best = max(scored, key=lambda item: item[0])

                # 5) FPFH-RANSAC global recovery if fitness or 2D reprojection is weak
                if best[3] < 0.45 or best[5] < 0.68:
                    T_fpfh = _fpfh_ransac_3d(feat_k["pcd"], model_pcd, o3d, seed=k * 131 + 7)
                    if T_fpfh is not None:
                        Tmf, fmf, rmf = _refine_icp(
                            feat_k["pcd"], model_pcd, T_fpfh, o3d, max_cent_shift=max_cshift, max_rot_deg=25.0
                        )
                        imrf, biouf, fsvf = _eval_reprojection(mpts, Tmf, K_arr, feat_k)
                        scf = fmf - 3.5 * rmf + 0.65 * imrf + 0.20 * biouf - 0.80 * fsvf
                        if scf > best[0]:
                            best = (scf, "fpfh", Tmf, fmf, rmf, imrf, fsvf, 0)

                _, _, T_cur, fit_cur, rmse_cur, imr_cur, fsv_cur, inl_cur = best
                cand_poses[k] = T_cur
                cand_fitness[k] = fit_cur
                cand_pair_fitness[k] = pair_fit_k
                cand_rmse[k] = rmse_cur
                cand_sift_inl[k] = inl_cur
                cand_reproj[k] = imr_cur
                cand_fsv[k] = fsv_cur

                is_dense = len(feat_k["pcd"].points) >= max(50, int(0.22 * med_pts))
                if (
                    ((fit_cur >= 0.40 and imr_cur >= 0.68) or (pair_fit_k >= 0.48 and imr_cur >= 0.65))
                    and fsv_cur <= 0.14
                    and is_dense
                ):
                    last_good_k = k

                rot_from_step, _ = _pose_delta(T_step_base, T_cur)
                can_fuse = (
                    (
                        (fit_cur >= 0.45 and rmse_cur <= 0.011)
                        or (pair_fit_k >= 0.52 and pair_rmse_k <= 0.011 and rot_from_step <= 35.0)
                    )
                    and imr_cur >= 0.68
                    and fsv_cur <= 0.12
                    and len(feat_k["pcd"].points) >= max(60, int(0.22 * med_pts))
                )
                if can_fuse:
                    pcd_add = o3d.geometry.PointCloud(feat_k["pcd"])
                    pcd_add.transform(T_cur)
                    add_pts = np.asarray(pcd_add.points)
                    cent_dist = float(np.linalg.norm(add_pts.mean(axis=0) - mcent))
                    if cent_dist <= max(0.10, 0.70 * max(ref_ext, cur_ext)):
                        merged = model_pcd + pcd_add
                        merged_pts = np.asarray(merged.points)
                        merged_ext = float(np.ptp(merged_pts, axis=0).max()) if len(merged_pts) > 0 else ref_ext
                        if merged_ext <= max(ref_ext * 2.2, cur_ext * 1.35):
                            vox = max(0.004, merged_ext / 300.0)
                            model_pcd = merged.voxel_down_sample(vox)
                            if len(model_pcd.points) > 14000:
                                stride_pts = max(2, len(model_pcd.points) // 14000)
                                model_pcd = model_pcd.uniform_down_sample(stride_pts)
                            if not model_pcd.has_normals():
                                model_pcd.estimate_normals(
                                    o3d.geometry.KDTreeSearchParamHybrid(radius=max(0.016, vox * 4.0), max_nn=30)
                                )
                            if len(feat_k["sift_pts"]) > 0 and len(model_sift_pts) < 5000:
                                min_ang = min(_pose_delta(T_cur, T_b)[0] for T_b in sift_bank_poses)
                                if min_ang >= 8.0 or len(model_sift_pts) < 300:
                                    sp_raw = feat_k["sift_pts"]
                                    sd_raw = feat_k["sift_des"]
                                    if len(sp_raw) > 160:
                                        sel_s = np.linspace(0, len(sp_raw) - 1, 160, dtype=int)
                                        sp_raw, sd_raw = sp_raw[sel_s], sd_raw[sel_s]
                                    sp_t = (T_cur[:3, :3] @ sp_raw.T).T + T_cur[:3, 3]
                                    model_sift_pts = np.vstack([model_sift_pts, sp_t]) if len(model_sift_pts) > 0 else sp_t
                                    model_sift_des = (
                                        np.vstack([model_sift_des, sd_raw])
                                        if len(model_sift_des) > 0
                                        else sd_raw.copy()
                                    )
                                    sift_bank_poses.append(T_cur.copy())

        if anchor + 1 < M_cand:
            _track_sequence(list(range(anchor + 1, M_cand)))
        if anchor - 1 >= 0:
            _track_sequence(list(range(anchor - 1, -1, -1)))

        _check_cancel(cancel_event)

        # Stage 2: Viewpoint-diverse keyframe selection
        cand_quality = [max(cand_fitness[k], cand_pair_fitness[k]) for k in range(M_cand)]
        good_cands = [
            k
            for k in range(M_cand)
            if cand_quality[k] >= 0.35 and cand_reproj[k] >= 0.62 and cand_fsv[k] <= 0.15
        ]
        if len(good_cands) < 2:
            good_cands = [
                k for k in range(M_cand) if cand_quality[k] >= 0.28 and cand_reproj[k] >= 0.50
            ]
        if len(good_cands) < 2:
            good_cands = list(range(M_cand))

        selected = _select_diverse_keyframes(
            good_cands,
            cand_poses,
            num_keyframes=int(cfg.num_keyframes),
            min_rot_deg=float(cfg.min_rot_deg),
            min_trans_m=float(cfg.min_trans_m),
            anchor_idx=anchor,
        )

        # Global PoseGraph optimization across selected keyframes with parallel edge registration + batched GPU LoFTR
        M_kf = len(selected)
        reg = o3d.pipelines.registration
        pg = reg.PoseGraph()
        for a in selected:
            pg.nodes.append(reg.PoseGraphNode(cand_poses[a].copy()))

        n_loop_edges = 0
        edge_fits: list[float] = []
        edge_rmses: list[float] = []

        # --- Adjacent PoseGraph edges (2-phase: fast CPU ICP/SIFT -> batched GPU LoFTR -> parallel finish) ---
        adj_specs: list[tuple[int, int, int, np.ndarray]] = []
        for a in range(1, M_kf):
            idx_a = selected[a]
            idx_b = selected[a - 1]
            init_rel = np.linalg.inv(cand_poses[idx_b]) @ cand_poses[idx_a]
            adj_specs.append((a, idx_a, idx_b, init_rel))

        def _adj_phase1(spec: tuple[int, int, int, np.ndarray]) -> tuple[bool, Any]:
            _check_cancel(cancel_event)
            a, idx_a, idx_b, init_rel = spec
            feat_a = valid_frames[idx_a][1]
            feat_b = valid_frames[idx_b][1]
            T_ab_fast, fit_ab, rmse_ab = _refine_icp(
                feat_a["pcd"], feat_b["pcd"], _orthogonalize_se3(init_rel), o3d
            )
            src_c = np.asarray(feat_a["centroid"], dtype=np.float64)
            tgt_c = np.asarray(feat_b["centroid"], dtype=np.float64)
            max_ext_b = max(float(feat_b["ext"]), 0.05)
            plausible_fast = float(np.linalg.norm(T_ab_fast[:3, :3] @ src_c + T_ab_fast[:3, 3] - tgt_c)) <= max(0.15, 1.5 * max_ext_b)
            cerr_adj, cstd_adj = _pcd_color_error(feat_a["pcd"], feat_b["pcd"], T_ab_fast, o3d)
            color_ok_adj = (cstd_adj < 0.05) or (cerr_adj <= 0.11)
            if plausible_fast and fit_ab >= 0.65 and rmse_ab <= 0.008 and color_ok_adj:
                adj_dr_f, adj_dt_f = _pose_delta(init_rel, T_ab_fast)
                low_conf_adj = (
                    adj_dr_f > 35.0
                    or adj_dt_f > max(0.08, 0.85 * max_ext_b)
                )
                T_final = _orthogonalize_se3(init_rel) if low_conf_adj else T_ab_fast
                info = _compute_pose_graph_info(
                    reg, feat_a["pcd"], feat_b["pcd"], T_final, low_conf=low_conf_adj
                )
                return True, (a, T_final, info, fit_ab, rmse_ab)
            # Needs full _register_pair; check SIFT first so we only queue LoFTR if SIFT is weak
            T_s, n_s = _sift_ransac_3d_cached(
                feat_a,
                feat_b,
                cv2_mod=cv2,
                rng=np.random.default_rng(idx_a * 1009 + idx_b * 17 + 1),
                sift_cache=sift_cache,
                cache_lock=sift_cache_lock,
                idx_a=idx_a,
                idx_b=idx_b,
            )
            need_loftr = bool(use_loftr and (T_s is None or n_s < 10))
            thresh_l = float(np.clip(0.08 * max_ext_b, 0.008, 0.025))
            return False, (spec, need_loftr, thresh_l)

        adj_p1_futs = [executor.submit(_adj_phase1, sp) for sp in adj_specs]
        adj_p1_res = _collect_futures(adj_p1_futs, cancel_event=cancel_event)

        if use_loftr:
            adj_loftr_pairs = [
                (payload[0][1], payload[0][2], payload[2])
                for done, payload in adj_p1_res
                if (not done) and payload[1]
            ]
            _prefetch_loftr_batch(
                adj_loftr_pairs,
                valid_frames,
                K_arr,
                cv2,
                loftr_cache,
                cache_lock=loftr_cache_lock,
                batch_size=8,
                cancel_event=cancel_event,
            )

        def _adj_phase2(spec: tuple[int, int, int, np.ndarray]) -> tuple[int, np.ndarray, np.ndarray, float, float]:
            _check_cancel(cancel_event)
            a, idx_a, idx_b, init_rel = spec
            feat_a = valid_frames[idx_a][1]
            feat_b = valid_frames[idx_b][1]
            T_ab, fit_ab, rmse_ab, n_inl_adj = _register_pair(
                feat_a,
                feat_b,
                cv2_mod=cv2,
                o3d_mod=o3d,
                rng=np.random.default_rng(idx_a * 1009 + idx_b * 17 + 2),
                init_T=init_rel,
                K_arr=K_arr,
                use_loftr=use_loftr,
                loftr_cache=loftr_cache,
                loftr_cache_lock=loftr_cache_lock,
                sift_cache=sift_cache,
                sift_cache_lock=sift_cache_lock,
                src_id=idx_a,
                tgt_id=idx_b,
            )
            adj_dr, adj_dt = _pose_delta(init_rel, T_ab)
            max_ext_b = max(float(feat_b["ext"]), 0.05)
            low_conf_adj = (
                fit_ab < 0.35
                or adj_dr > 45.0
                or adj_dt > max(0.08, 0.85 * max_ext_b)
                or (adj_dr > 25.0 and n_inl_adj < 8)
            )
            if low_conf_adj:
                T_ab = _orthogonalize_se3(init_rel)
            info = _compute_pose_graph_info(
                reg, feat_a["pcd"], feat_b["pcd"], T_ab, low_conf=low_conf_adj
            )
            return a, T_ab, info, fit_ab, rmse_ab

        adj_final_futs: list[tuple[bool, Any]] = []
        for done, payload in adj_p1_res:
            if done:
                adj_final_futs.append((True, payload))
            else:
                adj_final_futs.append((False, executor.submit(_adj_phase2, payload[0])))

        try:
            for done, item in adj_final_futs:
                _check_cancel(cancel_event)
                a, T_ab, info, fit_ab, rmse_ab = item if done else item.result()
                pg.edges.append(reg.PoseGraphEdge(a, a - 1, T_ab, info, uncertain=False))
                edge_fits.append(fit_ab)
                edge_rmses.append(rmse_ab)
        except BaseException:
            for done, item in adj_final_futs:
                if not done:
                    item.cancel()
            raise

        # --- Loop-closure PoseGraph edges (2-phase parallel CPU + batched GPU LoFTR) ---
        loop_specs: list[tuple[int, int, float, bool]] = []
        for a in range(2, M_kf):
            idx_a = selected[a]
            cand_bs: list[tuple[float, int, bool]] = []
            for b in range(0, a - 1):
                idx_b = selected[b]
                rot_d, _ = _pose_delta(cand_poses[idx_b], cand_poses[idx_a])
                is_wrap = (b <= 3) and (a >= M_kf - 4)
                if rot_d < 50.0 or is_wrap:
                    cand_bs.append((rot_d, b, is_wrap))
            cand_bs.sort(key=lambda item: (0 if item[2] else 1, item[0]))
            for rot_d, b, is_wraparound in cand_bs[:5]:
                loop_specs.append((a, b, rot_d, is_wraparound))

        def _loop_phase1(spec: tuple[int, int, float, bool]) -> tuple[str, Any]:
            _check_cancel(cancel_event)
            a, b, rot_d, is_wraparound = spec
            idx_a = selected[a]
            idx_b = selected[b]
            feat_a = valid_frames[idx_a][1]
            feat_b = valid_frames[idx_b][1]
            max_ext_b = max(float(feat_b["ext"]), 0.05)

            if rot_d >= 50.0:
                T_s, n_s = _sift_ransac_3d_cached(
                    feat_a,
                    feat_b,
                    cv2_mod=cv2,
                    rng=np.random.default_rng(idx_a * 2027 + idx_b * 29 + 1),
                    sift_cache=sift_cache,
                    cache_lock=sift_cache_lock,
                    idx_a=idx_a,
                    idx_b=idx_b,
                )
                if T_s is not None and n_s >= 6:
                    need_loftr = bool(use_loftr and rot_d < 70.0 and n_s < 10)
                    return "pending", (spec, T_s, need_loftr, float(np.clip(0.08 * max_ext_b, 0.008, 0.025)), int(n_s))
                if use_loftr and (is_wraparound or rot_d <= 85.0):
                    return "pending", (spec, None, True, 0.016, 0)
                if is_wraparound:
                    T_fp = _fpfh_ransac_3d(feat_a["pcd"], feat_b["pcd"], o3d, seed=idx_a * 2027 + idx_b * 29 + 5)
                    if T_fp is not None:
                        return "pending", (spec, T_fp, False, 0.016, 0)
                return "skip", None

            # rot_d < 50.0: try fast init_rel ICP first
            init_rel = np.linalg.inv(cand_poses[idx_b]) @ cand_poses[idx_a]
            T_fast, fit_f, rmse_f = _refine_icp(
                feat_a["pcd"], feat_b["pcd"], _orthogonalize_se3(init_rel), o3d
            )
            src_c = np.asarray(feat_a["centroid"], dtype=np.float64)
            tgt_c = np.asarray(feat_b["centroid"], dtype=np.float64)
            plausible_f = float(np.linalg.norm(T_fast[:3, :3] @ src_c + T_fast[:3, 3] - tgt_c)) <= max(0.15, 1.5 * max_ext_b)
            cerr_lp, cstd_lp = _pcd_color_error(feat_a["pcd"], feat_b["pcd"], T_fast, o3d)
            color_ok_lp = (cstd_lp < 0.05) or (cerr_lp <= 0.11)
            if plausible_f and fit_f >= 0.65 and rmse_f <= 0.008 and color_ok_lp:
                return "fast_ready", (spec, T_fast, fit_f, rmse_f, 16)
            T_s, n_s = _sift_ransac_3d_cached(
                feat_a,
                feat_b,
                cv2_mod=cv2,
                rng=np.random.default_rng(idx_a * 2027 + idx_b * 29 + 1),
                sift_cache=sift_cache,
                cache_lock=sift_cache_lock,
                idx_a=idx_a,
                idx_b=idx_b,
            )
            need_loftr = bool(use_loftr and (T_s is None or n_s < 10))
            return "pending", (spec, init_rel, need_loftr, float(np.clip(0.08 * max_ext_b, 0.008, 0.025)), int(n_s) if T_s is not None else 0)

        loop_p1_futs = [executor.submit(_loop_phase1, sp) for sp in loop_specs]
        loop_p1_res = _collect_futures(loop_p1_futs, cancel_event=cancel_event)

        if use_loftr:
            loop_loftr_pairs = [
                (selected[payload[0][0]], selected[payload[0][1]], payload[3])
                for status, payload in loop_p1_res
                if status == "pending" and payload[2]
            ]
            _prefetch_loftr_batch(
                loop_loftr_pairs,
                valid_frames,
                K_arr,
                cv2,
                loftr_cache,
                cache_lock=loftr_cache_lock,
                batch_size=8,
                cancel_event=cancel_event,
            )

        def _loop_phase2(status: str, payload: Any) -> Optional[tuple[int, int, np.ndarray, np.ndarray, float, float]]:
            _check_cancel(cancel_event)
            if status == "skip":
                return None
            if status == "fast_ready":
                spec, T_ab, fit_ab, rmse_ab, n_inl_ab = payload
                a, b, rot_d, is_wraparound = spec
                idx_a, idx_b = selected[a], selected[b]
                feat_a, feat_b = valid_frames[idx_a][1], valid_frames[idx_b][1]
            else:
                spec, init_rel, _need_l, _thresh, init_inl = payload
                a, b, rot_d, is_wraparound = spec
                idx_a, idx_b = selected[a], selected[b]
                feat_a, feat_b = valid_frames[idx_a][1], valid_frames[idx_b][1]
                if init_rel is None:
                    # rot_d >= 50.0 and SIFT failed: read pre-batched LoFTR cache
                    if use_loftr and (is_wraparound or rot_d <= 85.0):
                        T_l, n_l = _loftr_correspondences(
                            feat_a,
                            feat_b,
                            K_arr,
                            cv2_mod=cv2,
                            rng=np.random.default_rng(idx_a * 2027 + idx_b * 29 + 2),
                            pair_cache=loftr_cache,
                            idx_a=idx_a,
                            idx_b=idx_b,
                            cache_lock=loftr_cache_lock,
                        )
                        if T_l is not None and n_l >= 6:
                            init_rel = T_l
                            init_inl = max(int(init_inl), int(n_l))
                    if init_rel is None and is_wraparound:
                        T_fp = _fpfh_ransac_3d(feat_a["pcd"], feat_b["pcd"], o3d, seed=idx_a * 2027 + idx_b * 29 + 5)
                        if T_fp is not None:
                            init_rel = T_fp
                    if init_rel is None:
                        return None

                T_ab, fit_ab, rmse_ab, n_inl_ab = _register_pair(
                    feat_a,
                    feat_b,
                    cv2_mod=cv2,
                    o3d_mod=o3d,
                    rng=np.random.default_rng(idx_a * 2027 + idx_b * 29 + 3),
                    init_T=init_rel,
                    init_inliers=int(init_inl),
                    K_arr=K_arr,
                    use_loftr=(use_loftr and rot_d < 70.0),
                    loftr_cache=loftr_cache,
                    loftr_cache_lock=loftr_cache_lock,
                    sift_cache=sift_cache,
                    sift_cache_lock=sift_cache_lock,
                    src_id=idx_a,
                    tgt_id=idx_b,
                )

            if fit_ab < 0.48 or rmse_ab > 0.011:
                return None

            try:
                T_ab_inv = np.linalg.inv(T_ab)
            except np.linalg.LinAlgError:
                return None
            pts_a = np.asarray(feat_a["pcd"].points, dtype=np.float64)
            pts_b = np.asarray(feat_b["pcd"].points, dtype=np.float64)
            imr_ab, _, fsv_ab = _eval_reprojection(pts_a, T_ab_inv, K_arr, feat_b)
            imr_ba, _, fsv_ba = _eval_reprojection(pts_b, T_ab, K_arr, feat_a)
            min_pair_imr = min(imr_ab, imr_ba)
            max_pair_fsv = max(fsv_ab, fsv_ba)
            # Reject gross outlier loop-closure edges (e.g., opposite face of a symmetric box) before LM
            init_rel_chk = np.linalg.inv(cand_poses[idx_b]) @ cand_poses[idx_a]
            d_rot_lp, d_trans_lp = _pose_delta(init_rel_chk, T_ab)
            max_ext_b = max(float(feat_b["ext"]), 0.05)
            max_loop_rot = 55.0 if is_wraparound else 35.0
            max_loop_trans = max(0.10, 0.90 * max_ext_b) if is_wraparound else max(0.06, 0.55 * max_ext_b)
            if d_rot_lp > max_loop_rot or d_trans_lp > max_loop_trans:
                return None
            cerr_lp2, cstd_lp2 = _pcd_color_error(feat_a["pcd"], feat_b["pcd"], T_ab, o3d)
            if cstd_lp2 >= 0.05 and cerr_lp2 > 0.12:
                return None

            if (
                min_pair_imr >= 0.68
                and max_pair_fsv <= 0.14
                and (rot_d < 45.0 or n_inl_ab >= 6 or min_pair_imr >= 0.80)
            ):
                info = _compute_pose_graph_info(
                    reg, feat_a["pcd"], feat_b["pcd"], T_ab, low_conf=False
                )
                return a, b, T_ab, info, fit_ab, rmse_ab
            return None

        loop_p2_futs = [
            executor.submit(_loop_phase2, status, payload)
            for status, payload in loop_p1_res
            if status != "skip"
        ]
        for res_loop in _collect_futures(loop_p2_futs, cancel_event=cancel_event):
            if res_loop is not None:
                a, b, T_ab, info, fit_ab, rmse_ab = res_loop
                pg.edges.append(reg.PoseGraphEdge(a, b, T_ab, info, uncertain=True))
                n_loop_edges += 1
                edge_fits.append(fit_ab)
                edge_rmses.append(rmse_ab)

    # Release cached GPU LoFTR crop tensors immediately after pose graph construction
    for _, feat in valid_frames:
        feat.pop("_crop_gray_gpu", None)

    m_final_pts = np.asarray(model_pcd.points)
    stage1_ext = float(np.ptp(m_final_pts, axis=0).max()) if len(m_final_pts) > 0 else ref_ext
    ref_kf_i = min(range(M_kf), key=lambda i: abs(selected[i] - anchor))
    stage1_poses = np.stack([_orthogonalize_se3(cand_poses[k]) for k in selected], axis=0)
    pose_graph_accepted = False

    _check_cancel(cancel_event)
    try:
        opt = reg.GlobalOptimizationOption(
            max_correspondence_distance=0.020,
            edge_prune_threshold=0.15,
            preference_loop_closure=0.25,
            reference_node=ref_kf_i,
        )
        reg.global_optimization(
            pg,
            reg.GlobalOptimizationLevenbergMarquardt(),
            reg.GlobalOptimizationConvergenceCriteria(),
            opt,
        )
        opt_poses = np.stack(
            [_orthogonalize_se3(pg.nodes[i].pose) for i in range(M_kf)], axis=0
        )
        T_reanchor = cand_poses[selected[ref_kf_i]] @ np.linalg.inv(opt_poses[ref_kf_i])
        opt_poses = np.stack(
            [_orthogonalize_se3(T_reanchor @ opt_poses[i]) for i in range(M_kf)], axis=0
        )
        if _validate_pose_graph_solution(
            opt_poses,
            stage1_poses,
            selected,
            valid_frames,
            K_arr,
            ref_ext=ref_ext,
            stage1_ext=stage1_ext,
            n_loop_edges=n_loop_edges,
        ):
            final_poses = opt_poses
            pose_graph_accepted = True
        else:
            logger.warning("PoseGraph poses failed consistency validation; falling back to Stage 1 poses")
            final_poses = stage1_poses
    except Exception as exc:
        logger.warning("PoseGraph global_optimization fallback to Stage 1 poses: %s", exc)
        final_poses = stage1_poses

    # Joint GPU Silhouette + Depth Refinement (nvdiffrast) when enabled
    render_refined = False
    if bool(getattr(cfg, "refine_poses_render", True)):
        _check_cancel(cancel_event)
        final_poses, render_refined = _refine_poses_nvdiffrast(
            final_poses,
            selected,
            valid_frames,
            K_arr,
            ref_kf_i=ref_kf_i,
            ref_ext=ref_ext,
            o3d_mod=o3d,
            cancel_event=cancel_event,
        )

    keyframe_indices = [valid_frames[k][0] for k in selected]
    elapsed_s = float(time.perf_counter() - t0)
    metrics: dict[str, Any] = {
        "pose_method": pose_method,
        "n_candidates": len(cand_indices),
        "n_valid_frames": M_cand,
        "n_keyframes": M_kf,
        "pose_inliers": int(sum(1 for q in cand_quality if q >= 0.45)),
        "mean_fitness": float(np.mean(edge_fits)) if edge_fits else 1.0,
        "mean_rmse": float(np.mean(edge_rmses)) if edge_rmses else 0.0,
        "n_loop_edges": int(n_loop_edges),
        "pose_graph_accepted": bool(pose_graph_accepted),
        "render_refined": bool(render_refined),
        "pose_elapsed_s": elapsed_s,
        "elapsed_s": elapsed_s,
    }
    return keyframe_indices, final_poses, metrics


def _compute_pose_graph_info(
    reg_mod: Any,
    pcd_a: Any,
    pcd_b: Any,
    T_edge: np.ndarray,
    *,
    low_conf: bool = False,
) -> np.ndarray:
    """构建 Open3D PoseGraph 6x6 信息矩阵，遵循 Open3D [rx, ry, rz, tx, ty, tz] 块序与极小相对正则下界。

    Open3D `get_information_matrix_from_point_clouds` 对点残差 `r = -[p]_x w + I t` 产出：
    `diag[:3]` 为旋转力矩 `Σ(y²+z²), Σ(x²+z²), Σ(x²+y²)`，`diag[3:]` 为平移点数 `[N, N, N]`。
    采用 `1e-4` 相对下界避免 5% 迹对角阻尼破坏 Schur 补杠杆臂抵消导致小旋转特征值虚增 25x+ 误剪有效闭环边。
    """
    weak_info = np.diag([0.05, 0.05, 0.05, 5.0, 5.0, 5.0])
    try:
        info = reg_mod.get_information_matrix_from_point_clouds(
            pcd_a, pcd_b, 0.020, T_edge
        )
        if not np.all(np.isfinite(info)) or float(np.trace(info)) < 1.0:
            info = weak_info.copy()
        else:
            rot_d = max(1e-4, 1e-4 * float(np.trace(info[:3, :3])) / 3.0)
            tr_d = max(1e-3, 1e-4 * float(np.trace(info[3:, 3:])) / 3.0)
            info = 0.5 * (info + info.T) + np.diag([rot_d, rot_d, rot_d, tr_d, tr_d, tr_d])
        if low_conf:
            info = info * 0.1
    except Exception:
        info = weak_info * (0.2 if low_conf else 1.0)
    return info


# 将 'model_free.pose_estimator' 与 'src.model_free.pose_estimator' 延迟收敛为同一模块对象，
# 绝不在父包未加载时预填带点子模块路径，防止 PEP 420 命名空间 'cannot import name model_free from src'。
_PE_SELF_MOD = sys.modules.get(__name__)
if _PE_SELF_MOD is not None:
    _pe_other = (
        "model_free.pose_estimator"
        if __name__ == "src.model_free.pose_estimator"
        else ("src.model_free.pose_estimator" if __name__ == "model_free.pose_estimator" else None)
    )
    _pe_existing = sys.modules.get(_pe_other) if _pe_other else None
    if _pe_existing is not None and _pe_existing is not _PE_SELF_MOD:
        _LOFTR_CACHE = getattr(_pe_existing, "_LOFTR_CACHE", _LOFTR_CACHE)
        _LOFTR_LOCK = getattr(_pe_existing, "_LOFTR_LOCK", _LOFTR_LOCK)
        sys.modules[__name__] = _pe_existing
