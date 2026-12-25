#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 23 11:25:27 2026
@author: Jianyu Zhao
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import contextlib
import gc
import glob
import inspect
import logging
import os
import shutil
import sys
if "torch" not in sys.modules or not (
    hasattr(sys.modules["torch"], "cuda") and sys.modules["torch"].cuda.is_initialized()
):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
if sys.platform.startswith("linux") and not os.environ.get("PYOPENGL_PLATFORM") and not os.environ.get("DISPLAY"):
    os.environ["PYOPENGL_PLATFORM"] = "egl"
from typing import Any

# 路径配置
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_src_dir = os.path.dirname(os.path.abspath(__file__))
foundationpose_path = os.path.join(src_path, "FoundationPose")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)
if src_path not in sys.path:
    sys.path.append(src_path)
if foundationpose_path not in sys.path:
    sys.path.append(foundationpose_path)

import cv2
import numpy as np
import torch
import trimesh

from VOT import Cutie
from utils.offline_io import (
    AsyncWriter as _AsyncWriter,
    detect_shared_depth_helper as _detect_shared_depth_helper,
    offload_cutie_to_cpu as _offload_cutie_to_cpu,
    restore_cutie_device as _restore_cutie_device,
    write_rgb_png as _write_rgb_png,
)
from utils.pose_utils import (
    LOST_BBOX, is_valid_bbox, mask_to_bbox,
    read_depth_m, read_mask, normalize_binary_mask, check_sequence_dir, validate_tracking_params,
    configure_determinism, load_offline_symmetry,
)
from FoundationPose.estimater import ScorePredictor, PoseRefinePredictor, dr
from config import (
    DEFAULT_EST_REFINE_ITER,
    DEFAULT_KF_SCALE,
    DEFAULT_MF_MAX_ONBOARDING_FRAMES,
    DEFAULT_MF_MESH_RESOLUTION,
    DEFAULT_MF_NOM_STEPS,
    DEFAULT_MF_NUM_KEYFRAMES,
    DEFAULT_TRACK_REFINE_ITER,
)
from multi_tracker import OBJECT_COLORS, ObjectTrack, track_objects_batch


def _call_redetector_detect(redet, color, lost_ids, meshes_by_id, cam_K, exclude_mask=None, all_obj_ids=None):
    kw = {"cam_K": cam_K}
    try:
        sig = inspect.signature(redet.detect)
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if exclude_mask is not None and ("exclude_mask" in sig.parameters or has_varkw):
            kw["exclude_mask"] = exclude_mask
        if all_obj_ids is not None and ("all_obj_ids" in sig.parameters or has_varkw):
            kw["all_obj_ids"] = all_obj_ids
    except (TypeError, ValueError):
        pass
    return redet.detect(color, lost_ids, meshes_by_id, **kw)


def _validate_testcases(
        testcases: list,
        offline_root: str,
        require_mesh: bool = True,
        require_mask: bool = True,
):
    cleaned = [name.strip() for name in testcases if name and name.strip()]
    if not cleaned:
        raise ValueError("testcases 不能为空")
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(f"testcases 包含重复项：{cleaned}")

    base_dir = os.path.join(offline_root, cleaned[0])
    total_frames = check_sequence_dir(
        base_dir,
        require_mesh=require_mesh,
        require_mask=require_mask,
    )
    base_K = np.loadtxt(os.path.join(base_dir, "cam_K.txt")).reshape(3, 3)
    base_depth_scale = float(np.loadtxt(os.path.join(base_dir, "depth_scale.txt")))

    for tc in cleaned[1:]:
        d = os.path.join(offline_root, tc)
        n = check_sequence_dir(
            d,
            require_mesh=require_mesh,
            require_mask=require_mask,
        )
        if not np.allclose(np.loadtxt(os.path.join(d, "cam_K.txt")).reshape(3, 3), base_K, atol=1e-3):
            raise ValueError(f"{tc} 的 cam_K.txt 与 {cleaned[0]} 不一致，多物体模式要求同一相机")
        if abs(float(np.loadtxt(os.path.join(d, "depth_scale.txt"))) - base_depth_scale) > 1e-9:
            raise ValueError(f"{tc} 的 depth_scale.txt 与 {cleaned[0]} 不一致")
        if n != total_frames:
            raise ValueError(f"{tc} 有 {n} 帧，{cleaned[0]} 有 {total_frames} 帧，多物体模式要求同一段录像")
    return cleaned, base_K, base_depth_scale, total_frames


def _split_per_object_arg(raw_arg, num_objects: int, delimiter: str | None, arg_name: str) -> list[Any]:
    if raw_arg is None:
        return [None] * num_objects
    if isinstance(raw_arg, str):
        if delimiter is None:
            raise ValueError(f"{arg_name} 不支持字符串形式: {raw_arg!r}")
        if not raw_arg.strip():
            raise ValueError(f"{arg_name} 不能为空字符串")
        raw_list = [s.strip() or None for s in raw_arg.split(delimiter)]
    elif isinstance(raw_arg, (list, tuple)):
        raw_list = [
            (s.strip() or None) if isinstance(s, str) else s
            for s in raw_arg
        ]
    else:
        raise ValueError(f"{arg_name} 类型无效: {type(raw_arg).__name__}")
    if len(raw_list) != num_objects:
        raise ValueError(
            f"{arg_name} 数量 ({len(raw_list)}) 必须与 testcases 数量 ({num_objects}) 一致"
        )
    return raw_list


def _snapshot_missing_dirs(target_dir: str, stop_at: str | None = None) -> list[str]:
    cur = os.path.abspath(os.path.normpath(target_dir))
    stop = os.path.abspath(os.path.normpath(stop_at)) if stop_at else None
    missing: list[str] = []
    while True:
        if os.path.exists(cur):
            break
        missing.append(cur)
        if stop is not None and cur == stop:
            break
        parent = os.path.dirname(cur)
        if parent == cur:
            break
        cur = parent
    return missing


# --- 核心推理函数 ---

def pose_track(
        testcases: list,
        est_refine_iter: int,
        track_refine_iter: int,
        kf_scale: float,
        show_vis: bool = True,
        seed: int = 0,
        symmetry_files: list[str | None] | None = None,
        redetector: Any | None = None,
        mode: str = "model-based",
        prompts: list[Any | None] | None = None,
        prompt_bboxes: str | list[Any | None] | None = None,
        prompt_points_list: str | list[str | None] | None = None,
        mask_paths: str | list[str | None] | None = None,
        onboarding_frames: int = DEFAULT_MF_MAX_ONBOARDING_FRAMES,
        nom_steps: int = DEFAULT_MF_NOM_STEPS,
        mesh_resolution: float = DEFAULT_MF_MESH_RESOLUTION,
        save_reconstructed_mesh: bool = True,
        recon_method: str = "auto",
        pose_method: str = "auto",
        onboarding_keyframes: int = DEFAULT_MF_NUM_KEYFRAMES,
        allow_single_view: bool = False,
):
    if mode not in ("model-based", "model-free"):
        raise ValueError(f"mode 必须为 'model-based' 或 'model-free'，收到 {mode!r}")
    validate_tracking_params(est_refine_iter, track_refine_iter, kf_scale)
    if show_vis and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        logging.warning("未检测到 DISPLAY，自动关闭 cv2 窗口（等价于 --no_vis）")
        show_vis = False

    min_req_frames = 2
    if mode == "model-free":
        if not isinstance(recon_method, str) or recon_method not in (
            "auto", "2dgs", "tsdf_nvdiffrast", "sam3d", "sam3d_hybrid", "bundlesdf"
        ):
            raise ValueError(
                f"recon_method 必须为 'auto'/'2dgs'/'tsdf_nvdiffrast'/'sam3d'/'sam3d_hybrid'/'bundlesdf'，收到 {recon_method!r}"
            )
        if not isinstance(pose_method, str) or pose_method not in (
            "auto", "vggt", "loftr_icp", "icp_sift"
        ):
            raise ValueError(
                f"pose_method 必须为 'auto'/'vggt'/'loftr_icp'/'icp_sift'，收到 {pose_method!r}"
            )
        if not isinstance(allow_single_view, (bool, np.bool_)):
            raise ValueError(f"allow_single_view 必须为布尔值，收到 {allow_single_view!r}")
        if (
            isinstance(onboarding_keyframes, (bool, np.bool_))
            or not isinstance(onboarding_keyframes, (int, np.integer))
            or int(onboarding_keyframes) < 2
        ):
            raise ValueError(f"onboarding_keyframes 必须为 >= 2 的整数，收到 {onboarding_keyframes!r}")

        single_view_allowed = (recon_method in ("sam3d", "sam3d_hybrid")) or bool(allow_single_view)
        min_req_frames = 1 if single_view_allowed else 2

        if (
            isinstance(onboarding_frames, (bool, np.bool_))
            or not isinstance(onboarding_frames, (int, np.integer))
            or int(onboarding_frames) < min_req_frames
        ):
            raise ValueError(
                f"onboarding_frames 必须为 >= {min_req_frames} 的整数，收到 {onboarding_frames!r}"
            )
        if (
            isinstance(nom_steps, (bool, np.bool_))
            or not isinstance(nom_steps, (int, np.integer))
            or int(nom_steps) < 1
        ):
            raise ValueError(f"nom_steps 必须 >= 1 的整数，收到 {nom_steps!r}")
        if (
            isinstance(mesh_resolution, (bool, np.bool_))
            or not isinstance(mesh_resolution, (int, float, np.number))
            or not np.isfinite(float(mesh_resolution))
            or float(mesh_resolution) <= 0.0
        ):
            raise ValueError(f"mesh_resolution 必须为有限正数，收到 {mesh_resolution!r}")

    # 0. 在加载任何 GPU 模型与创建输出目录前先完成全量输入校验
    offline_root = os.path.join(src_path, "offline")
    testcases, _, depth_scale, n_frames_checked = _validate_testcases(
        testcases,
        offline_root,
        require_mesh=(mode == "model-based"),
        require_mask=(mode == "model-based"),
    )
    if mode == "model-free" and n_frames_checked < min_req_frames:
        raise ValueError(
            f"model-free 模式至少需要 {min_req_frames} 帧进行重建，当前仅 {n_frames_checked} 帧"
        )

    if symmetry_files is None:
        resolved_sym_files = [None] * len(testcases)
    else:
        if isinstance(symmetry_files, str):
            raw_list = [s.strip() or None for s in symmetry_files.split(",")]
        else:
            raw_list = [
                (s.strip() or None) if isinstance(s, str) else s
                for s in symmetry_files
            ]
        if len(raw_list) != len(testcases):
            raise ValueError(
                f"symmetry_files 数量 ({len(raw_list)}) 必须与 testcases 数量 ({len(testcases)}) 一致"
            )
        resolved_sym_files = raw_list
    sym_configs = [
        load_offline_symmetry(os.path.join(offline_root, tc), symmetry_file=sf)
        for tc, sf in zip(testcases, resolved_sym_files)
    ]
    if mode == "model-free":
        for tc, (sym_tfs, _) in zip(testcases, sym_configs):
            if sym_tfs is not None:
                logging.warning(
                    f"[{tc}] model-free 模式下 symmetry_tfs/continuous_axes 将直接应用于 NOM 重建模型的局部坐标系"
                    "（即首帧锚点 OpenCV 相机坐标轴方向，而非 CAD 规范坐标轴）"
                )
    configure_determinism(seed)

    from FoundationPose.datareader import YcbineoatReader

    # 以第一个 testcase 为准读取相机内参和图像流
    base_video_dir = os.path.join(offline_root, testcases[0])
    reader = YcbineoatReader(video_dir=base_video_dir, shorter_side=None, zfar=np.inf)
    cam_K = reader.K
    total_frames = len(reader)

    resolved_prompts_per_obj = []
    if mode == "model-free":
        if total_frames < min_req_frames:
            raise ValueError(
                f"model-free 模式至少需要 {min_req_frames} 帧进行重建，当前仅 {total_frames} 帧"
            )
        prompts_list = _split_per_object_arg(prompts, len(testcases), None, "prompts")
        bboxes_list = _split_per_object_arg(prompt_bboxes, len(testcases), ";", "prompt_bboxes")
        points_list = _split_per_object_arg(prompt_points_list, len(testcases), "|", "prompt_points_list")
        masks_list = _split_per_object_arg(mask_paths, len(testcases), ",", "mask_paths")

        try:
            from run_offline import _resolve_model_free_prompt
        except ModuleNotFoundError as exc:
            if exc.name != "run_offline":
                raise
            from src.run_offline import _resolve_model_free_prompt

        frame0_rgb = reader.get_color(0)
        frame0_shape = frame0_rgb.shape[:2]
        del frame0_rgb

        for idx, tc in enumerate(testcases):
            tc_video_dir = os.path.join(offline_root, tc)
            tc_rgb_files = sorted(glob.glob(os.path.join(tc_video_dir, "rgb", "*.png")))
            tc_first_frame = os.path.basename(tc_rgb_files[0])
            resolved_prompts_per_obj.append(
                _resolve_model_free_prompt(
                    tc_video_dir,
                    tc_first_frame,
                    prompt=prompts_list[idx],
                    prompt_bbox=bboxes_list[idx],
                    prompt_points=points_list[idx],
                    mask_path=masks_list[idx],
                    search_root=src_path,
                    image_shape=frame0_shape,
                )
            )

    init_masks_255 = []
    recon_meshes = []
    tracker_2D = None
    cutie_saved_dev = None
    if mode == "model-free":
        import model_free.reconstructor as mf_rec
        import model_free.segmentor as mf_seg
        from model_free.types import OnboardingConfig

        n_onb = min(total_frames, int(onboarding_frames))
        if n_onb >= 4:
            def _load_onb_pair(k: int):
                c = reader.get_color(k)
                d = read_depth_m(
                    os.path.join(offline_root, testcases[0], "depth", f"{reader.id_strs[k]}.png"),
                    depth_scale,
                )
                return c, d

            with ThreadPoolExecutor(max_workers=4) as io_pool:
                onb_pairs = list(io_pool.map(_load_onb_pair, range(n_onb)))
            onb_rgbs = [p[0] for p in onb_pairs]
            onb_depths = [p[1] for p in onb_pairs]
            del onb_pairs
        else:
            onb_rgbs = [reader.get_color(k) for k in range(n_onb)]
            onb_depths = [
                read_depth_m(os.path.join(offline_root, testcases[0], "depth", f"{reader.id_strs[k]}.png"), depth_scale)
                for k in range(n_onb)
            ]
        f0_shape = onb_rgbs[0].shape[:2]

        needs_sam2 = any(
            rp is not None and rp.mode in ("bbox", "points")
            for rp, _ in resolved_prompts_per_obj
        )
        seg = mf_seg.Sam2PromptSegmentor() if needs_sam2 else None
        try:
            for idx, (rp, rmp) in enumerate(resolved_prompts_per_obj):
                if rp is not None and rp.mode in ("bbox", "points"):
                    raw_m0 = seg.segment(onb_rgbs[0], rp)
                elif rp is not None and rp.mode == "mask":
                    raw_m0 = rp.mask
                else:
                    raw_m0 = read_mask(rmp)
                m0_255 = normalize_binary_mask(raw_m0, f0_shape).astype(np.uint8) * 255
                if not np.any(m0_255):
                    raise RuntimeError(f"{testcases[idx]} 的 model-free 首帧掩码为空")
                init_masks_255.append(m0_255)
        finally:
            if seg is not None:
                seg.cleanup()
                del seg
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        combined_onb_mask = np.zeros(f0_shape, dtype=np.uint8)
        for idx, tc in enumerate(testcases):
            m_bool = init_masks_255[idx] > 0
            overlap = int(np.count_nonzero(combined_onb_mask[m_bool]))
            if overlap:
                logging.warning(f"{tc} 的首帧 mask 与前面物体重叠 {overlap} 像素，后者覆盖前者")
            combined_onb_mask[m_bool] = idx + 1
        for idx, tc in enumerate(testcases):
            if not np.any(combined_onb_mask == (idx + 1)):
                raise RuntimeError(f"{tc} 的首帧 mask 为空或已被后续物体完全遮挡，无法初始化多物体追踪")

        results_root = os.path.join(src_path, "results")
        missing_result_ancestors: set[str] = set()
        cleanup_entries = []
        for tc in testcases:
            tc_results_dir = os.path.join(results_root, tc)
            missing_result_ancestors.update(
                _snapshot_missing_dirs(tc_results_dir, stop_at=results_root)
            )
            tc_recon_dir = (
                os.path.join(tc_results_dir, "reconstructed_model")
                if save_reconstructed_mesh
                else None
            )
            cleanup_entries.append((
                tc_recon_dir,
                os.path.exists(tc_recon_dir) if tc_recon_dir is not None else False,
            ))

        try:
            # 复用单个 Cutie 实例并将多物体 onboarding 合并为单次多目标传播
            if n_onb <= 1:
                onb_masks_per_obj = [
                    [(combined_onb_mask == (idx + 1)).astype(np.uint8) * 255]
                    for idx in range(len(testcases))
                ]
            elif len(testcases) == 1:
                tracker_2D = Cutie()
                onb_masks_per_obj = [
                    mf_seg.propagate_masks_cutie(
                        onb_rgbs,
                        init_masks_255[0],
                        tracker=tracker_2D,
                        empty_cuda_cache=False,
                    )
                ]
                cutie_saved_dev = _offload_cutie_to_cpu(tracker_2D)
            else:
                tracker_2D = Cutie()
                relax_ctx = getattr(mf_seg, "_relaxed_determinism", contextlib.nullcontext)
                onb_masks_per_obj = [
                    [(combined_onb_mask == (idx + 1)).astype(np.uint8) * 255]
                    for idx in range(len(testcases))
                ]
                try:
                    with relax_ctx():
                        tracker_2D.initialize(
                            np.ascontiguousarray(onb_rgbs[0]),
                            init_info={"mask": combined_onb_mask},
                        )
                        for frame in onb_rgbs[1:]:
                            label_mask = np.asarray(tracker_2D.track_mask(np.ascontiguousarray(frame)))
                            for idx in range(len(testcases)):
                                onb_masks_per_obj[idx].append(
                                    (label_mask == (idx + 1)).astype(np.uint8) * 255
                                )
                finally:
                    reset_fn = getattr(tracker_2D, "reset", None)
                    if callable(reset_fn):
                        reset_fn()
                cutie_saved_dev = _offload_cutie_to_cpu(tracker_2D)
            del combined_onb_mask

            cfg_params = None
            cfg_varkw = False
            try:
                cfg_sig = inspect.signature(OnboardingConfig)
                cfg_params = cfg_sig.parameters
                cfg_varkw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in cfg_params.values()
                )
            except (TypeError, ValueError):
                pass

            # 多物体 3D 重建前统一卸载共享 SAM 2.1 与 LoFTR 缓存，避免 24 GB 显卡 OOM
            try:
                try:
                    from src.vram_manager import offload_components_for_reconstruction
                except ImportError:
                    from vram_manager import offload_components_for_reconstruction
                offload_components_for_reconstruction()
            except Exception as _vram_exc:
                logging.debug(f"离线多物体 model-free 重建前 VRAM 卸载跳过：{_vram_exc}")

            for idx, tc in enumerate(testcases):
                onb_masks_i = onb_masks_per_obj[idx]
                onb_masks_per_obj[idx] = None
                recon_dir_i = cleanup_entries[idx][0]
                onb_cfg_kwargs_i: dict[str, Any] = {
                    "max_onboarding_frames": max(2, n_onb),
                    "n_step": int(nom_steps),
                    "mesh_resolution": float(mesh_resolution),
                    "save_dir": recon_dir_i,
                }
                if cfg_params is not None:
                    if "num_keyframes" in cfg_params or cfg_varkw:
                        onb_cfg_kwargs_i["num_keyframes"] = int(onboarding_keyframes)
                    if "recon_method" in cfg_params or cfg_varkw:
                        onb_cfg_kwargs_i["recon_method"] = str(recon_method)
                    if "pose_method" in cfg_params or cfg_varkw:
                        onb_cfg_kwargs_i["pose_method"] = str(pose_method)
                onb_cfg_i = OnboardingConfig(**onb_cfg_kwargs_i)
                recon_res_i = mf_rec.reconstruct_object_mesh(
                    onb_rgbs,
                    onb_depths,
                    onb_masks_i,
                    cam_K,
                    cfg=onb_cfg_i,
                )
                recon_meshes.append(recon_res_i.mesh)
                del onb_masks_i
            del onb_masks_per_obj
        except Exception:
            tracker_2D = None
            cutie_saved_dev = None
            for tc_recon_dir, tc_recon_existed in cleanup_entries:
                if tc_recon_dir is not None and not tc_recon_existed and os.path.exists(tc_recon_dir):
                    shutil.rmtree(tc_recon_dir, ignore_errors=True)
            for d in sorted(
                missing_result_ancestors,
                key=lambda p: len(os.path.normpath(p).split(os.sep)),
                reverse=True,
            ):
                if os.path.isdir(d):
                    try:
                        os.rmdir(d)
                    except OSError:
                        pass
            raise
        del onb_rgbs, onb_depths
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        configure_determinism(seed)

    # 1. 初始化基础组件 (Scorer/Refiner 全局共用，Cutie 复用 onboarding 实例)
    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    if tracker_2D is None:
        tracker_2D = Cutie()
    else:
        _restore_cutie_device(tracker_2D, cutie_saved_dev)

    # 2. 为每个物体准备独立的 ObjectTrack（Estimator + KF）和结果存储
    tracks, pose_seqs, bbox_seqs, res_dirs = [], [], [], []
    meshes_by_id = {}

    for idx, tc in enumerate(testcases):
        tc_video_dir = os.path.join(offline_root, tc)
        tc_results_dir = os.path.join(src_path, "results", tc)
        os.makedirs(os.path.join(tc_results_dir, "ob_in_cam"), exist_ok=True)
        os.makedirs(os.path.join(tc_results_dir, "pose_visualization"), exist_ok=True)

        if mode == "model-free":
            mesh = recon_meshes[idx]
        else:
            # 加载模型（单位米；ObjectTrack 内部会对疑似毫米的 mesh 打 warning）
            mesh = trimesh.load(os.path.join(tc_video_dir, "mesh", "mesh.obj"), force="mesh")
        meshes_by_id[idx + 1] = mesh
        sym_tfs, cont_axes = sym_configs[idx]
        tracks.append(ObjectTrack(
            tc, mesh, scorer=scorer, refiner=refiner, glctx=glctx,
            kf_scale=kf_scale, debug_dir=tc_results_dir,
            symmetry_tfs=sym_tfs, continuous_axes=cont_axes,
        ))
        pose_seqs.append(np.full((total_frames, 4, 4), np.nan))
        bbox_seqs.append(np.tile(np.array(LOST_BBOX, dtype=np.int64), (total_frames, 1)))
        res_dirs.append(tc_results_dir)

    prep_depth_fn, prep_depth_dev = _detect_shared_depth_helper(tracks)

    redetector_inst = redetector
    miss_streaks = [0] * len(tracks)

    def _get_redetector():
        nonlocal redetector_inst
        if redetector_inst is None:
            import redetector as _redetector
            redetector_inst = _redetector.CnosReDetector()
        return redetector_inst

    def _load_frame(idx: int):
        fid = reader.id_strs[idx]
        c = reader.get_color(idx)
        d = read_depth_m(os.path.join(offline_root, testcases[0], "depth", f"{fid}.png"), depth_scale)   # 米
        return fid, c, d

    # 3. 逐帧追踪（1 帧后台预读 + 多物体共享预处理深度 + 有界异步写盘）
    async_writer = _AsyncWriter(max_workers=3, max_pending=16)
    prefetch_pool: ThreadPoolExecutor | None = None
    loop_failed = False
    try:
        prefetch_pool = ThreadPoolExecutor(max_workers=1)
        next_frame_fut = prefetch_pool.submit(_load_frame, 0) if total_frames > 0 else None
        for i in range(total_frames):
            frame_id, color, depth = next_frame_fut.result()
            if i + 1 < total_frames:
                next_frame_fut = prefetch_pool.submit(_load_frame, i + 1)
            else:
                next_frame_fut = None

            vis_color = color.copy()

            # --- 2D 追踪阶段 ---
            if i == 0:
                h, w = color.shape[:2]
                combined_mask = np.zeros((h, w), dtype=np.uint8)
                for idx, tc in enumerate(testcases):
                    if mode == "model-free":
                        m = (init_masks_255[idx] > 0).astype(np.uint8)
                    else:
                        m = read_mask(os.path.join(offline_root, tc, "masks", f"{frame_id}.png"))   # 缺失会直接抛 FileNotFoundError
                    if m.shape != (h, w):
                        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                    overlap = int(np.count_nonzero(combined_mask[m > 0]))
                    if overlap:
                        logging.warning(f"{tc} 的首帧 mask 与前面物体重叠 {overlap} 像素，后者覆盖前者")
                    combined_mask[m > 0] = idx + 1
                for idx, tc in enumerate(testcases):
                    if not np.any(combined_mask == (idx + 1)):
                        raise RuntimeError(f"{tc} 的首帧 mask 为空或已被后续物体完全遮挡，无法初始化多物体追踪")
                tracker_2D.initialize(color, init_info={"mask": combined_mask})
                all_masks = combined_mask
            else:
                # H×W uint8 标签图，像素值 = 物体编号，0 为背景
                all_masks = tracker_2D.track_mask(color)

            # --- 3D 估计与 KF 更新阶段 ---
            shared_depth_xyz = None
            if i > 0 and prep_depth_fn is not None:
                shared_depth_xyz = prep_depth_fn(depth, cam_K, device=prep_depth_dev)

            poses_frame = [None] * len(tracks)
            bboxes_frame = [list(LOST_BBOX) for _ in range(len(tracks))]
            obj_masks_frame = []
            lost_ids = []
            for idx, tr in enumerate(tracks):
                obj_id = idx + 1   # 对应 mask 中的像素值
                obj_mask = all_masks == obj_id
                obj_masks_frame.append(obj_mask)
                bbox_2d = mask_to_bbox(obj_mask)
                bboxes_frame[idx] = bbox_2d

            if i == 0:
                for idx, tr in enumerate(tracks):
                    poses_frame[idx] = tr.register(color, depth, cam_K, obj_masks_frame[idx], est_refine_iter)
            else:
                prev_fails = [int(getattr(tr, "fail_count", 0)) for tr in tracks]
                poses_frame = track_objects_batch(
                    tracks, color, depth, cam_K, bboxes_frame, obj_masks_frame,
                    track_refine_iter, frame_id,
                    est_refine_iter=est_refine_iter,
                    precomputed_depth_xyz=shared_depth_xyz,
                )
                corr_cutie_masks = {}
                for idx, tr in enumerate(tracks):
                    obj_id = idx + 1
                    pose = poses_frame[idx]
                    if pose is not None:
                        miss_streaks[idx] = 0
                        if hasattr(tr, "build_3d_corrected_mask"):
                            corr_m = tr.build_3d_corrected_mask(pose, cam_K, depth, obj_masks_frame[idx])
                            if corr_m is not None:
                                corr_cutie_masks[obj_id] = corr_m
                                obj_masks_frame[idx] = corr_m > 0
                                bboxes_frame[idx] = mask_to_bbox(obj_masks_frame[idx])
                    elif not is_valid_bbox(bboxes_frame[idx]) or not np.any(obj_masks_frame[idx]) or tr.fail_count >= 2:
                        should_detect = (miss_streaks[idx] < 5) or (miss_streaks[idx] % 5 == 0)
                        miss_streaks[idx] += 1
                        if should_detect and not (prev_fails[idx] == 1 and tr.fail_count == 2 and np.any(obj_masks_frame[idx])):
                            lost_ids.append(obj_id)
                if corr_cutie_masks:
                    try:
                        if callable(getattr(tracker_2D, "reinitialize_objects", None)):
                            tracker_2D.reinitialize_objects(color, corr_cutie_masks)
                        elif callable(getattr(tracker_2D, "reinitialize_object", None)):
                            for oid_c, cm in corr_cutie_masks.items():
                                tracker_2D.reinitialize_object(color, obj_id=oid_c, mask=cm)
                    except torch.cuda.OutOfMemoryError:
                        raise
                    except Exception as exc_c:
                        logging.debug(f"frame {frame_id}: 3D->2D Cutie 校正跳过：{exc_c}")

            # --- 选择性单帧批量重检测（仅屏蔽活跃物体 3D 投影框内区域，防 Cutie 外泄永久屏蔽邻物） ---
            if i > 0 and lost_ids:
                H_img, W_img = color.shape[:2]
                active_union = np.zeros((H_img, W_img), dtype=bool)
                for idx, pose in enumerate(poses_frame):
                    if pose is not None and np.any(obj_masks_frame[idx]):
                        pb = tracks[idx]._project_points_bbox(pose, cam_K, H_img, W_img)
                        if pb is not None:
                            px1 = max(0, int(np.floor(pb[0])) - 2)
                            py1 = max(0, int(np.floor(pb[1])) - 2)
                            px2 = min(W_img, int(np.ceil(pb[0] + pb[2])) + 2)
                            py2 = min(H_img, int(np.ceil(pb[1] + pb[3])) + 2)
                            if px2 > px1 and py2 > py1:
                                active_union[py1:py2, px1:px2] |= obj_masks_frame[idx][py1:py2, px1:px2]
                        else:
                            active_union |= obj_masks_frame[idx]
                det_masks = _call_redetector_detect(
                    _get_redetector(), color, lost_ids, meshes_by_id, cam_K,
                    exclude_mask=active_union if np.any(active_union) else None,
                    all_obj_ids=list(range(1, len(tracks) + 1)),
                )
                rec_cutie_masks = {}
                for obj_id in lost_ids:
                    det_mask = det_masks.get(obj_id)
                    if det_mask is not None and np.any(det_mask):
                        det_bin = normalize_binary_mask(det_mask, color.shape[:2])
                        if np.any(det_bin):
                            idx = obj_id - 1
                            pose_rec = tracks[idx].reregister(color, depth, cam_K, det_bin, est_refine_iter)
                            if pose_rec is not None:
                                rec_cutie_masks[obj_id] = det_bin
                                poses_frame[idx] = pose_rec
                                bboxes_frame[idx] = mask_to_bbox(det_bin)
                                miss_streaks[idx] = 0
                if rec_cutie_masks:
                    if callable(getattr(tracker_2D, "reinitialize_objects", None)):
                        tracker_2D.reinitialize_objects(color, rec_cutie_masks)
                    else:
                        for oid, db in rec_cutie_masks.items():
                            tracker_2D.reinitialize_object(color, obj_id=oid, mask=db)

            # --- 保存与可视化 ---
            for idx, tr in enumerate(tracks):
                bbox_seqs[idx][i] = bboxes_frame[idx]
                pose = poses_frame[idx]
                if pose is None:
                    continue   # 本物体本帧保持 NaN，不写 txt、不画框，继续处理下一个物体
                pose_arr = np.asarray(pose, dtype=np.float64).reshape(4, 4)
                pose_seqs[idx][i] = pose_arr
                async_writer.submit(
                    np.savetxt,
                    os.path.join(res_dirs[idx], "ob_in_cam", f"{frame_id}.txt"),
                    pose_arr,
                )

                # 在同一张图上以区分颜色与标签绘制所有物体（兼容无 color/label 参数的精简 mock）
                try:
                    vis_color = tr.draw(
                        cam_K, vis_color, pose_arr,
                        color=OBJECT_COLORS[idx % len(OBJECT_COLORS)],
                        label=getattr(tr, "name", f"obj_{idx + 1}"),
                    )
                except TypeError:
                    vis_color = tr.draw(cam_K, vis_color, pose_arr)

            # 统一异步保存可视化结果（先提交再检查 q，退出前 flush 确保当前帧落盘）
            async_writer.submit(
                _write_rgb_png,
                os.path.join(res_dirs[0], "pose_visualization", f"{frame_id}.png"),
                vis_color,
            )

            if show_vis:
                cv2.imshow('Multi-Object Pose Tracking', vis_color[..., ::-1])
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    logging.warning("用户按 q 中断，剩余帧将记为 NaN")
                    break
    except BaseException:
        loop_failed = True
        raise
    finally:
        cleanup_failed = loop_failed
        try:
            try:
                if prefetch_pool is not None:
                    prefetch_pool.shutdown(wait=True)
            except BaseException:
                cleanup_failed = True
                raise
            finally:
                if show_vis:
                    try:
                        cv2.destroyAllWindows()
                    except BaseException:
                        cleanup_failed = True
                        raise
        finally:
            async_writer.close(raise_on_error=not cleanup_failed)

    # 循环结束后保存所有 npy 与 2D bbox
    for idx, tc in enumerate(testcases):
        n_nan = int(np.isnan(pose_seqs[idx]).any(axis=(1, 2)).sum())
        logging.info(f"{tc}: {total_frames} 帧，其中 {n_nan} 帧无有效位姿")
        np.save(os.path.join(res_dirs[idx], "pose.npy"), pose_seqs[idx])
        np.savetxt(os.path.join(res_dirs[idx], "bbox_2d.txt"), bbox_seqs[idx], fmt="%d")

    torch.cuda.empty_cache()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 支持传入多个 testcase，用逗号分隔，例如 --testcases "teabox,medbox"
    parser.add_argument("--testcases", type=str, required=True, help="comma separated testcase names")
    parser.add_argument("--est_refine_iter", type=int, default=DEFAULT_EST_REFINE_ITER)
    parser.add_argument("--track_refine_iter", type=int, default=DEFAULT_TRACK_REFINE_ITER)
    parser.add_argument("--kf_scale", type=float, default=DEFAULT_KF_SCALE)
    parser.add_argument("--no_vis", action="store_true", help="不弹出 cv2 窗口")
    parser.add_argument("--seed", type=int, default=0, help="random seed for deterministic registration and tracking")
    parser.add_argument(
        "--symmetry_files",
        type=str,
        default=None,
        help="comma separated symmetry JSON paths matching --testcases order (empty entry uses default)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="model-based",
        choices=["model-based", "model-free"],
        help="inference mode: 'model-based' (requires mesh/mesh.obj) or 'model-free' (SAM2 + NOM reconstruction)",
    )
    parser.add_argument(
        "--prompt_bboxes", "--prompt-bboxes",
        dest="prompt_bboxes",
        type=str,
        default=None,
        help="semicolon-separated frame-0 bbox prompts matching --testcases order (e.g. 'x1,y1,x2,y2;x1,y1,x2,y2')",
    )
    parser.add_argument(
        "--prompt_points_list", "--prompt-points-list",
        dest="prompt_points_list",
        type=str,
        default=None,
        help="pipe-separated frame-0 points prompts matching --testcases order (e.g. 'x1,y1,1;x2,y2,0|x3,y3,1')",
    )
    parser.add_argument(
        "--mask_paths", "--mask-paths",
        dest="mask_paths",
        type=str,
        default=None,
        help="comma-separated frame-0 mask image paths matching --testcases order",
    )
    parser.add_argument(
        "--onboarding_frames", "--onboarding-frames",
        dest="onboarding_frames",
        type=int,
        default=DEFAULT_MF_MAX_ONBOARDING_FRAMES,
        help="maximum number of frames used for model-free onboarding & NOM reconstruction",
    )
    parser.add_argument(
        "--nom_steps", "--nom-steps",
        dest="nom_steps",
        type=int,
        default=DEFAULT_MF_NOM_STEPS,
        help="Neural Object Modeling optimization steps",
    )
    parser.add_argument(
        "--mesh_resolution", "--mesh-resolution",
        dest="mesh_resolution",
        type=float,
        default=DEFAULT_MF_MESH_RESOLUTION,
        help="marching cubes voxel resolution in meters for model-free mesh extraction",
    )
    parser.add_argument(
        "--save_reconstructed_mesh", "--save-reconstructed-mesh",
        dest="save_reconstructed_mesh",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="save per-object reconstructed mesh to results/<testcase>/reconstructed_model/model.obj",
    )
    parser.add_argument(
        "--recon_method", "--recon-method",
        dest="recon_method",
        type=str,
        default="auto",
        choices=["auto", "2dgs", "tsdf_nvdiffrast", "sam3d", "sam3d_hybrid", "bundlesdf"],
        help="model-free 3D reconstruction method (default: auto)",
    )
    parser.add_argument(
        "--pose_method", "--pose-method",
        dest="pose_method",
        type=str,
        default="auto",
        choices=["auto", "vggt", "loftr_icp", "icp_sift"],
        help="model-free onboarding pose estimation method (default: auto)",
    )
    parser.add_argument(
        "--onboarding_keyframes", "--onboarding-keyframes",
        dest="onboarding_keyframes",
        type=int,
        default=DEFAULT_MF_NUM_KEYFRAMES,
        help="maximum number of keyframes selected for model-free reconstruction",
    )
    parser.add_argument(
        "--allow_single_view", "--allow-single-view",
        dest="allow_single_view",
        action="store_true",
        default=False,
        help="allow single-frame (N == 1) model-free reconstruction",
    )
    args = parser.parse_args()
    configure_determinism(args.seed)

    tc_list = [name.strip() for name in args.testcases.split(',') if name.strip()]
    if args.symmetry_files is not None:
        sym_files = []
        for s in args.symmetry_files.split(","):
            s_clean = s.strip()
            if not s_clean:
                sym_files.append(None)
            else:
                if not os.path.isabs(s_clean) and not os.path.exists(s_clean):
                    cand = os.path.join(src_path, s_clean)
                    if os.path.exists(cand):
                        s_clean = cand
                sym_files.append(s_clean)
    else:
        sym_files = None
    pose_track(
        tc_list,
        args.est_refine_iter,
        args.track_refine_iter,
        args.kf_scale,
        show_vis=not args.no_vis,
        seed=args.seed,
        symmetry_files=sym_files,
        mode=args.mode,
        prompt_bboxes=args.prompt_bboxes,
        prompt_points_list=args.prompt_points_list,
        mask_paths=args.mask_paths,
        onboarding_frames=args.onboarding_frames,
        nom_steps=args.nom_steps,
        mesh_resolution=args.mesh_resolution,
        save_reconstructed_mesh=args.save_reconstructed_mesh,
        recon_method=args.recon_method,
        pose_method=args.pose_method,
        onboarding_keyframes=args.onboarding_keyframes,
        allow_single_view=args.allow_single_view,
    )
