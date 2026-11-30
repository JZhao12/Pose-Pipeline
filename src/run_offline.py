#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Mar 23 11:25:27 2026

@author: Jianyu Zhao
"""

import argparse
import logging
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys
from typing import Any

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
from multi_tracker import ObjectTrack
from utils.pose_utils import (
    LOST_BBOX, is_valid_bbox, mask_to_bbox,
    read_depth_m, read_mask, normalize_binary_mask, check_sequence_dir, validate_tracking_params,
    configure_determinism, load_offline_symmetry,
)


def pose_track(
        video_dir: str,
        results_dir: str,
        est_refine_iter: int,
        track_refine_iter: int,
        kf_measurement_noise_scale: float,
        show_vis: bool = True,
        seed: int = 0,
        symmetry_file: str | None = None,
        redetector: Any | None = None,
):
    validate_tracking_params(est_refine_iter, track_refine_iter, kf_measurement_noise_scale)
    if show_vis and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        logging.warning("未检测到 DISPLAY，自动关闭 cv2 窗口（等价于 --no_vis）")
        show_vis = False
    check_sequence_dir(video_dir)
    configure_determinism(seed)
    symmetry_tfs, continuous_axes = load_offline_symmetry(video_dir, symmetry_file=symmetry_file)
    from FoundationPose.datareader import YcbineoatReader
    reader = YcbineoatReader(video_dir=video_dir, shorter_side=None, zfar=np.inf)
    cam_K = reader.K
    depth_scale = float(np.loadtxt(os.path.join(video_dir, "depth_scale.txt")))
    total_frames = len(reader)

    pose_output_path = os.path.join(results_dir, "pose.npy")
    mask_visualization_path = os.path.join(results_dir, "mask_visualization")
    bbox_visualization_path = os.path.join(results_dir, "bbox_visualization")
    pose_visualization_path = os.path.join(results_dir, "pose_visualization")

    os.makedirs(mask_visualization_path, exist_ok=True)
    os.makedirs(bbox_visualization_path, exist_ok=True)
    os.makedirs(pose_visualization_path, exist_ok=True)
    os.makedirs(os.path.join(results_dir, "ob_in_cam"), exist_ok=True)

    mesh_file = os.path.join(video_dir, "mesh", "mesh.obj")
    mesh = trimesh.load(mesh_file, force="mesh")

    from FoundationPose.estimater import ScorePredictor, PoseRefinePredictor, dr

    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    track = ObjectTrack(
        name=os.path.basename(os.path.normpath(video_dir)),
        mesh=mesh,
        scorer=scorer,
        refiner=refiner,
        glctx=glctx,
        kf_scale=kf_measurement_noise_scale,
        debug_dir=results_dir,
        symmetry_tfs=symmetry_tfs,
        continuous_axes=continuous_axes,
    )
    logging.info("Estimator initialization done")

    tracker_2D = Cutie()
    meshes_by_id = {1: mesh}
    redetector_inst = redetector
    miss_streak = 0

    def _get_redetector():
        nonlocal redetector_inst
        if redetector_inst is None:
            import redetector as _redetector
            redetector_inst = _redetector.CnosReDetector()
        return redetector_inst

    pose_seq = np.full((total_frames, 4, 4), np.nan, dtype=np.float64)
    bbox_seq = np.tile(np.array(LOST_BBOX, dtype=np.int64), (total_frames, 1))

    try:
        for i in range(total_frames):
            frame_id = reader.id_strs[i]
            frame_filename = f"{frame_id}.png"
            color = reader.get_color(i)
            depth = read_depth_m(os.path.join(video_dir, "depth", frame_filename), depth_scale)   # 米

            mask_vis_file = os.path.join(mask_visualization_path, frame_filename)
            bbox_vis_file = os.path.join(bbox_visualization_path, frame_filename)

            if i == 0:
                init_mask = read_mask(os.path.join(video_dir, "masks", frame_filename))   # 0/1 标签图
                init_mask = normalize_binary_mask(init_mask, color.shape[:2]).astype(np.uint8)
                pose = track.register(color, depth, cam_K, init_mask, est_refine_iter)
                bbox_2d = tracker_2D.initialize(
                    color, init_info={"mask": init_mask},
                    mask_visualization_path=mask_vis_file, bbox_visualization_path=bbox_vis_file,
                )
            else:
                bbox_2d, obj_mask = tracker_2D.track_with_mask(
                    color, mask_visualization_path=mask_vis_file, bbox_visualization_path=bbox_vis_file,
                )
                pose = track.track(
                    color, depth, cam_K, bbox_2d, track_refine_iter, frame_id,
                    obj_mask=obj_mask, est_refine_iter=est_refine_iter,
                )
                if pose is not None:
                    miss_streak = 0
                elif not is_valid_bbox(bbox_2d) or not np.any(obj_mask) or track.fail_count >= 2:
                    should_detect = (miss_streak < 10) or (miss_streak % 5 == 0)
                    miss_streak += 1
                    if should_detect:
                        det_masks = _get_redetector().detect(color, [1], meshes_by_id, cam_K=cam_K)
                        det_mask = det_masks.get(1)
                        if det_mask is not None and np.any(det_mask):
                            det_bin = normalize_binary_mask(det_mask, color.shape[:2])
                            if np.any(det_bin):
                                pose = track.reregister(color, depth, cam_K, det_bin, est_refine_iter)
                                if pose is not None:
                                    tracker_2D.reinitialize_object(color, obj_id=1, mask=det_bin)
                                    bbox_2d = mask_to_bbox(det_bin)
                                    miss_streak = 0

            bbox_seq[i] = np.asarray(bbox_2d, dtype=np.int64)
            vis_color = color
            if pose is not None:
                pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
                pose_seq[i] = pose
                np.savetxt(os.path.join(results_dir, "ob_in_cam", f"{frame_id}.txt"), pose)
                vis_color = track.draw(cam_K, color.copy(), pose)
            imageio.imwrite(os.path.join(pose_visualization_path, frame_filename), vis_color)
            if show_vis:
                cv2.imshow('pose visualisation', vis_color[..., ::-1])
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    logging.warning("用户按 q 中断，剩余帧将记为 NaN")
                    break
    finally:
        if show_vis:
            cv2.destroyAllWindows()

    n_nan = int(np.isnan(pose_seq).any(axis=(1, 2)).sum())
    logging.info(f"{video_dir}: {total_frames} 帧，其中 {n_nan} 帧无有效位姿")
    np.save(pose_output_path, pose_seq)
    np.savetxt(os.path.join(results_dir, "bbox_2d.txt"), bbox_seq, fmt="%d")
    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FoundationPose with Cutie and KF")

    parser.add_argument("--testcase", type=str, required=True, help="path to the testcase relative to project root")
    
    parser.add_argument("--est_refine_iter", type=int, default=10, help="initial refine iterations")
    parser.add_argument("--track_refine_iter", type=int, default=3, help="tracking refine iterations")
    parser.add_argument("--kf_scale", type=float, default=0.05, help="kalman filter noise scale")
    parser.add_argument("--no_vis", action="store_true", help="不弹出 cv2 窗口")
    parser.add_argument("--seed", type=int, default=0, help="random seed for deterministic registration and tracking")
    parser.add_argument(
        "--symmetry_file",
        type=str,
        default=None,
        help="optional symmetry JSON path (defaults to offline/<testcase>/symmetry.json)",
    )

    args = parser.parse_args()
    configure_determinism(args.seed)

    video_dir = os.path.join(src_path, "offline", args.testcase)
    results_dir = os.path.join(src_path, "results", args.testcase)
    sym_file = args.symmetry_file
    if sym_file is not None and sym_file.strip():
        if not os.path.isabs(sym_file) and not os.path.exists(sym_file):
            cand = os.path.join(src_path, sym_file)
            if os.path.exists(cand):
                sym_file = cand

    pose_track(
        video_dir=video_dir,
        results_dir=results_dir,
        est_refine_iter=args.est_refine_iter,
        track_refine_iter=args.track_refine_iter,
        kf_measurement_noise_scale=args.kf_scale,
        show_vis=not args.no_vis,
        seed=args.seed,
        symmetry_file=sym_file,
    )

    torch.cuda.empty_cache()
