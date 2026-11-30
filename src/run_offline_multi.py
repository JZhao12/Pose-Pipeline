#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 23 11:25:27 2026
@author: Jianyu Zhao
"""

import argparse
import glob
import logging
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys
from typing import Any

# 路径配置
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
foundationpose_path = os.path.join(src_path, "FoundationPose")
if src_path not in sys.path:
    sys.path.append(src_path)
if foundationpose_path not in sys.path:
    sys.path.append(foundationpose_path)

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
import trimesh

from VOT import Cutie
from utils.pose_utils import (
    LOST_BBOX, is_valid_bbox, mask_to_bbox,
    read_depth_m, read_mask, normalize_binary_mask, check_sequence_dir, validate_tracking_params,
    configure_determinism, load_offline_symmetry,
)
from FoundationPose.estimater import ScorePredictor, PoseRefinePredictor, dr
from multi_tracker import ObjectTrack


def _validate_testcases(testcases: list, offline_root: str):
    cleaned = [name.strip() for name in testcases if name and name.strip()]
    if not cleaned:
        raise ValueError("testcases 不能为空")
    if len(set(cleaned)) != len(cleaned):
        raise ValueError(f"testcases 包含重复项：{cleaned}")

    base_dir = os.path.join(offline_root, cleaned[0])
    total_frames = check_sequence_dir(base_dir)
    base_K = np.loadtxt(os.path.join(base_dir, "cam_K.txt")).reshape(3, 3)
    base_depth_scale = float(np.loadtxt(os.path.join(base_dir, "depth_scale.txt")))

    for tc in cleaned[1:]:
        d = os.path.join(offline_root, tc)
        n = check_sequence_dir(d)
        if not np.allclose(np.loadtxt(os.path.join(d, "cam_K.txt")).reshape(3, 3), base_K, atol=1e-3):
            raise ValueError(f"{tc} 的 cam_K.txt 与 {cleaned[0]} 不一致，多物体模式要求同一相机")
        if abs(float(np.loadtxt(os.path.join(d, "depth_scale.txt"))) - base_depth_scale) > 1e-9:
            raise ValueError(f"{tc} 的 depth_scale.txt 与 {cleaned[0]} 不一致")
        if n != total_frames:
            raise ValueError(f"{tc} 有 {n} 帧，{cleaned[0]} 有 {total_frames} 帧，多物体模式要求同一段录像")
    return cleaned, base_K, base_depth_scale, total_frames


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
):
    validate_tracking_params(est_refine_iter, track_refine_iter, kf_scale)
    if show_vis and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        logging.warning("未检测到 DISPLAY，自动关闭 cv2 窗口（等价于 --no_vis）")
        show_vis = False

    # 0. 在加载任何 GPU 模型与创建输出目录前先完成全量输入校验
    offline_root = os.path.join(src_path, "offline")
    testcases, _, depth_scale, _ = _validate_testcases(testcases, offline_root)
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
    configure_determinism(seed)

    from FoundationPose.datareader import YcbineoatReader

    # 1. 初始化基础组件 (Scorer/Refiner 全局共用)
    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    tracker_2D = Cutie()

    # 以第一个 testcase 为准读取相机内参和图像流
    base_video_dir = os.path.join(offline_root, testcases[0])
    reader = YcbineoatReader(video_dir=base_video_dir, shorter_side=None, zfar=np.inf)
    cam_K = reader.K
    total_frames = len(reader)

    # 2. 为每个物体准备独立的 ObjectTrack（Estimator + KF）和结果存储
    tracks, pose_seqs, bbox_seqs, res_dirs = [], [], [], []
    meshes_by_id = {}

    for idx, tc in enumerate(testcases):
        tc_video_dir = os.path.join(offline_root, tc)
        tc_results_dir = os.path.join(src_path, "results", tc)
        os.makedirs(os.path.join(tc_results_dir, "ob_in_cam"), exist_ok=True)
        os.makedirs(os.path.join(tc_results_dir, "pose_visualization"), exist_ok=True)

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

    redetector_inst = redetector
    miss_streaks = [0] * len(tracks)

    def _get_redetector():
        nonlocal redetector_inst
        if redetector_inst is None:
            import redetector as _redetector
            redetector_inst = _redetector.CnosReDetector()
        return redetector_inst

    # 3. 逐帧追踪
    try:
        for i in range(total_frames):
            frame_id = reader.id_strs[i]
            color = reader.get_color(i)
            depth = read_depth_m(os.path.join(offline_root, testcases[0], "depth", f"{frame_id}.png"), depth_scale)   # 米

            vis_color = color.copy()

            # --- 2D 追踪阶段 ---
            if i == 0:
                h, w = color.shape[:2]
                combined_mask = np.zeros((h, w), dtype=np.uint8)
                for idx, tc in enumerate(testcases):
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
            poses_frame = [None] * len(tracks)
            bboxes_frame = [list(LOST_BBOX)] * len(tracks)
            lost_ids = []
            for idx, tr in enumerate(tracks):
                obj_id = idx + 1   # 对应 mask 中的像素值
                obj_mask = all_masks == obj_id
                # 提取当前物体的 BBox；mask 为空（跟丢）时记为哨兵值
                bbox_2d = mask_to_bbox(obj_mask)
                bboxes_frame[idx] = bbox_2d

                if i == 0:
                    # 第一帧：注册位姿（register 失败会抛 RuntimeError）
                    pose = tr.register(color, depth, cam_K, obj_mask, est_refine_iter)
                else:
                    pose = tr.track(
                        color, depth, cam_K, bbox_2d, track_refine_iter, frame_id,
                        obj_mask=obj_mask, est_refine_iter=est_refine_iter,
                    )
                    if pose is not None:
                        miss_streaks[idx] = 0
                    elif not is_valid_bbox(bbox_2d) or not np.any(obj_mask) or tr.fail_count >= 2:
                        should_detect = (miss_streaks[idx] < 10) or (miss_streaks[idx] % 5 == 0)
                        miss_streaks[idx] += 1
                        if should_detect:
                            lost_ids.append(obj_id)

                poses_frame[idx] = pose

            # --- 选择性单帧批量重检测（仅针对丢失目标，不扰动其余正常目标） ---
            if i > 0 and lost_ids:
                det_masks = _get_redetector().detect(color, lost_ids, meshes_by_id, cam_K=cam_K)
                for obj_id in lost_ids:
                    det_mask = det_masks.get(obj_id)
                    if det_mask is not None and np.any(det_mask):
                        det_bin = normalize_binary_mask(det_mask, color.shape[:2])
                        if np.any(det_bin):
                            idx = obj_id - 1
                            pose_rec = tracks[idx].reregister(color, depth, cam_K, det_bin, est_refine_iter)
                            if pose_rec is not None:
                                tracker_2D.reinitialize_object(color, obj_id=obj_id, mask=det_bin)
                                poses_frame[idx] = pose_rec
                                bboxes_frame[idx] = mask_to_bbox(det_bin)
                                miss_streaks[idx] = 0

            # --- 保存与可视化 ---
            for idx, tr in enumerate(tracks):
                bbox_seqs[idx][i] = bboxes_frame[idx]
                pose = poses_frame[idx]
                if pose is None:
                    continue   # 本物体本帧保持 NaN，不写 txt、不画框，继续处理下一个物体
                pose_seqs[idx][i] = pose
                np.savetxt(os.path.join(res_dirs[idx], "ob_in_cam", f"{frame_id}.txt"), pose)

                # 在同一张图上绘制所有物体
                vis_color = tr.draw(cam_K, vis_color, pose)

            # 统一保存可视化结果（先写盘再检查 q，避免中断时漏掉当前帧）
            imageio.imwrite(os.path.join(res_dirs[0], "pose_visualization", f"{frame_id}.png"), vis_color)

            if show_vis:
                cv2.imshow('Multi-Object Pose Tracking', vis_color[..., ::-1])
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    logging.warning("用户按 q 中断，剩余帧将记为 NaN")
                    break
    finally:
        if show_vis:
            cv2.destroyAllWindows()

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
    parser.add_argument("--est_refine_iter", type=int, default=10)
    parser.add_argument("--track_refine_iter", type=int, default=3)
    parser.add_argument("--kf_scale", type=float, default=0.05)
    parser.add_argument("--no_vis", action="store_true", help="不弹出 cv2 窗口")
    parser.add_argument("--seed", type=int, default=0, help="random seed for deterministic registration and tracking")
    parser.add_argument(
        "--symmetry_files",
        type=str,
        default=None,
        help="comma separated symmetry JSON paths matching --testcases order (empty entry uses default)",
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
    )
