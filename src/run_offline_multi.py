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
import torch
import sys
import cv2
import numpy as np
import imageio.v2 as imageio
import trimesh
from VOT import Cutie
from utils.pose_utils import (
    LOST_BBOX, mask_to_bbox,
    read_depth_m, read_mask, check_sequence_dir,
)

# 路径配置
src_path = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
foundationpose_path = os.path.join(src_path, "FoundationPose")
if src_path not in sys.path:
    sys.path.append(src_path)
if foundationpose_path not in sys.path:
    sys.path.append(foundationpose_path)

from FoundationPose.estimater import ScorePredictor, PoseRefinePredictor, dr
from multi_tracker import ObjectTrack

# --- 核心推理函数 ---

def pose_track(
        testcases: list,
        est_refine_iter: int,
        track_refine_iter: int,
        kf_scale: float,
        show_vis: bool = True,
):
    if show_vis and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        logging.warning("未检测到 DISPLAY，自动关闭 cv2 窗口（等价于 --no_vis）")
        show_vis = False
    from FoundationPose.datareader import YcbineoatReader

    # 1. 初始化基础组件 (Scorer/Refiner 全局共用)
    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    tracker_2D = Cutie()

    # 以第一个 testcase 为准读取相机内参和深度缩放
    base_video_dir = os.path.join(src_path, "offline", testcases[0])
    reader = YcbineoatReader(video_dir=base_video_dir, shorter_side=None, zfar=np.inf)
    cam_K = reader.K
    depth_scale = np.loadtxt(f'{base_video_dir}/depth_scale.txt')
    total_frames = len(reader)

    # 2. 为每个物体准备独立的 ObjectTrack（Estimator + KF）和结果存储
    tracks, pose_seqs, bbox_seqs, res_dirs = [], [], [], []

    for tc in testcases:
        tc_video_dir = os.path.join(src_path, "offline", tc)
        check_sequence_dir(tc_video_dir)
        tc_results_dir = os.path.join(src_path, "results", tc)
        os.makedirs(os.path.join(tc_results_dir, "ob_in_cam"), exist_ok=True)
        os.makedirs(os.path.join(tc_results_dir, "pose_visualization"), exist_ok=True)

        # 加载模型（单位米；ObjectTrack 内部会对疑似毫米的 mesh 打 warning）
        mesh = trimesh.load(os.path.join(tc_video_dir, "mesh", "mesh.obj"), force="mesh")
        tracks.append(ObjectTrack(
            tc, mesh, scorer=scorer, refiner=refiner, glctx=glctx,
            kf_scale=kf_scale, debug_dir=tc_results_dir,
        ))
        pose_seqs.append(np.full((total_frames, 4, 4), np.nan))
        bbox_seqs.append(np.tile(np.array(LOST_BBOX, dtype=np.int64), (total_frames, 1)))
        res_dirs.append(tc_results_dir)

    # 多物体共享第一个 testcase 的 RGB-D 流：其余 testcase 的内参、深度比例、帧数必须一致
    for tc in testcases[1:]:
        d = os.path.join(src_path, "offline", tc)
        if not np.allclose(np.loadtxt(os.path.join(d, "cam_K.txt")).reshape(3, 3), cam_K, atol=1e-3):
            raise ValueError(f"{tc} 的 cam_K.txt 与 {testcases[0]} 不一致，多物体模式要求同一相机")
        if abs(float(np.loadtxt(os.path.join(d, "depth_scale.txt"))) - float(depth_scale)) > 1e-9:
            raise ValueError(f"{tc} 的 depth_scale.txt 与 {testcases[0]} 不一致")
        n = len(glob.glob(os.path.join(d, "rgb", "*.png")))
        if n != total_frames:
            raise ValueError(f"{tc} 有 {n} 帧，{testcases[0]} 有 {total_frames} 帧，多物体模式要求同一段录像")

    # 3. 逐帧追踪
    for i in range(total_frames):
        frame_id = reader.id_strs[i]
        color = reader.get_color(i)
        depth = read_depth_m(os.path.join(src_path, "offline", testcases[0], "depth", f"{frame_id}.png"), depth_scale)   # 米

        vis_color = color.copy()

        # --- 2D 追踪阶段 ---
        if i == 0:
            h, w = color.shape[:2]
            combined_mask = np.zeros((h, w), dtype=np.uint8)
            for idx, tc in enumerate(testcases):
                m = read_mask(os.path.join(src_path, "offline", tc, "masks", f"{frame_id}.png"))   # 缺失会直接抛 FileNotFoundError
                if m.shape != (h, w):
                    m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
                overlap = int(np.count_nonzero(combined_mask[m > 0]))
                if overlap:
                    logging.warning(f"{tc} 的首帧 mask 与前面物体重叠 {overlap} 像素，后者覆盖前者")
                combined_mask[m > 0] = idx + 1
            tracker_2D.initialize(color, init_info={"mask": combined_mask})
            all_masks = combined_mask
        else:
            # H×W uint8 标签图，像素值 = 物体编号，0 为背景
            all_masks = tracker_2D.track_mask(color)

        # --- 3D 估计与 KF 更新阶段 ---
        for idx, tr in enumerate(tracks):
            obj_id = idx + 1   # 对应 mask 中的像素值
            obj_mask = all_masks == obj_id
            # 提取当前物体的 BBox；mask 为空（跟丢）时记为哨兵值
            bbox_2d = mask_to_bbox(obj_mask)

            if i == 0:
                # 第一帧：注册位姿（register 失败会抛 RuntimeError）
                pose = tr.register(color, depth, cam_K, obj_mask, est_refine_iter)
            else:
                pose = tr.track(color, depth, cam_K, bbox_2d, track_refine_iter, frame_id)

            # --- 保存与可视化 ---
            bbox_seqs[idx][i] = bbox_2d
            if pose is None:
                continue   # 本物体本帧保持 NaN，不写 txt、不画框，继续处理下一个物体
            pose_seqs[idx][i] = pose
            np.savetxt(os.path.join(res_dirs[idx], "ob_in_cam", f"{frame_id}.txt"), pose)

            # 在同一张图上绘制所有物体
            vis_color = tr.draw(cam_K, vis_color, pose)

        if show_vis:
            cv2.imshow('Multi-Object Pose Tracking', vis_color[...,::-1])
            if cv2.waitKey(1) & 0xFF == ord('q'):
                logging.warning("用户按 q 中断，剩余帧将记为 NaN")
                break

        # 统一保存可视化结果（可以存到第一个物体的目录或新建）
        imageio.imwrite(os.path.join(res_dirs[0], "pose_visualization", f"{frame_id}.png"), vis_color)

    # 循环结束后保存所有 npy 与 2D bbox
    for idx, tc in enumerate(testcases):
        n_nan = int(np.isnan(pose_seqs[idx]).any(axis=(1, 2)).sum())
        logging.info(f"{tc}: {total_frames} 帧，其中 {n_nan} 帧无有效位姿")
        np.save(os.path.join(res_dirs[idx], "pose.npy"), pose_seqs[idx])
        np.savetxt(os.path.join(res_dirs[idx], "bbox_2d.txt"), bbox_seqs[idx], fmt="%d")

    if show_vis:
        cv2.destroyAllWindows()
    torch.cuda.empty_cache()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 支持传入多个 testcase，用逗号分隔，例如 --testcases "teabox,medbox"
    parser.add_argument("--testcases", type=str, required=True, help="comma separated testcase names")
    parser.add_argument("--est_refine_iter", type=int, default=10)
    parser.add_argument("--track_refine_iter", type=int, default=3)
    parser.add_argument("--kf_scale", type=float, default=0.05)
    parser.add_argument("--no_vis", action="store_true", help="不弹出 cv2 窗口")
    args = parser.parse_args()

    tc_list = [name.strip() for name in args.testcases.split(',')]
    pose_track(tc_list, args.est_refine_iter, args.track_refine_iter, args.kf_scale, show_vis=not args.no_vis)
