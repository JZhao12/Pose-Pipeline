#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""BOP 格式场景（如 datasets/ycbv/test/000048）上的多物体位姿估计 + 追踪 + 评测。

首帧：用真值 mask_visib 为每个实例做 FoundationPose register，并用同一张标签图初始化 Cutie。
后续帧：Cutie（或 --mask_source gt 时直接用真值 mask）给 2D 框 → KalmanFilter6D 初值 → FoundationPose 精修。
每帧按 scene_gt.json 计算对称感知的平移/旋转误差和 ADD / ADD-S，写到 results/<dataset>_<scene>/eval.json。

BOP 测试集的帧是非连续关键帧（im_id 有跳变），这里把相邻两个关键帧当作滤波的一步（dt = 1）。
"""
import argparse
import json
import logging
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import sys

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

from utils.pose_utils import LOST_BBOX, mask_to_bbox, read_depth_m, validate_tracking_params, configure_determinism
from utils.bop_utils import (
    BopScene, build_label_mask, load_models_info, load_bop_mesh, symmetry_tfs_from_info,
    is_symmetric, pose_errors, add_error, adds_error, sample_model_points, write_bop_csv,
)
from FoundationPose.estimater import ScorePredictor, PoseRefinePredictor, dr   # noqa: E402
from multi_tracker import ObjectTrack, OBJECT_COLORS                              # noqa: E402


def _read_rgb(path):
    """读 RGB 图并兼容灰度图（H×W → H×W×3）与 RGBA（丢弃 Alpha）。"""
    img = imageio.imread(path)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    return np.ascontiguousarray(img[..., :3])


def _resolve(path):
    """相对路径相对项目根解析。"""
    return path if os.path.isabs(path) else os.path.join(src_path, path)


def _stats(values):
    """列表里的 None 跳过；没有有效值返回 (None, None)。"""
    v = [float(x) for x in values if x is not None]
    if not v:
        return None, None
    return float(np.mean(v)), float(np.median(v))


def _to_py(x):
    if x is None:
        return None
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def pose_track(
        dataset_root: str,
        scene_name: str,
        results_dir: str,
        obj_ids=None,
        max_frames: int = 0,
        mask_source: str = "cutie",
        est_refine_iter: int = 10,
        track_refine_iter: int = 3,
        kf_scale: float = 0.05,
        show_vis: bool = True,
        split: str = "test",
        seed: int = 0,
):
    validate_tracking_params(est_refine_iter, track_refine_iter, kf_scale)
    if show_vis and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        logging.warning("未检测到 DISPLAY，自动关闭 cv2 窗口（等价于 --no_vis）")
        show_vis = False
    if mask_source not in ("cutie", "gt"):
        raise ValueError(f"mask_source 必须是 cutie 或 gt，收到 {mask_source}")
    configure_determinism(seed)

    # 1. 场景、模型、评测点云
    scene = BopScene(os.path.join(dataset_root, split, scene_name))
    frame_ids = list(scene.frame_ids)
    if max_frames and max_frames > 0:
        frame_ids = frame_ids[:max_frames]
    total_frames = len(frame_ids)

    models_dir = os.path.join(dataset_root, "models")
    eval_models_dir = os.path.join(dataset_root, "models_eval")
    if not os.path.isdir(eval_models_dir):
        eval_models_dir = models_dir
    try:
        models_info = load_models_info(models_dir)
    except FileNotFoundError:
        logging.warning(f"{models_dir}/models_info.json 缺失：按无对称处理，且不计算 ADD(-S) 精度阈值")
        models_info = {}

    # 2. 首帧真值实例 → 要追踪的物体
    first_id = frame_ids[0]
    instances = scene.gt(first_id)
    if obj_ids:
        wanted = {int(o) for o in obj_ids}
        instances = [inst for inst in instances if inst.obj_id in wanted]
        missing = wanted - {inst.obj_id for inst in instances}
        if missing:
            logging.warning(f"首帧 {first_id} 没有这些物体的真值，将被忽略：{sorted(missing)}")
    if not instances:
        raise RuntimeError(f"场景 {scene_name} 首帧 {first_id} 没有可追踪的实例（检查 scene_gt.json 与 --obj_ids）")

    obj_count = {}
    for inst in instances:
        obj_count[inst.obj_id] = obj_count.get(inst.obj_id, 0) + 1
    names = []
    for inst in instances:
        name = f"obj_{inst.obj_id:06d}"
        if obj_count[inst.obj_id] > 1:
            name += f"_{inst.inst_idx}"
        names.append(name)

    # 3. 共享的网络与光栅化上下文；每个实例一个 ObjectTrack
    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    tracker_2D = None
    if mask_source == "cutie":
        from VOT import Cutie
        tracker_2D = Cutie()

    os.makedirs(os.path.join(results_dir, "pose_visualization"), exist_ok=True)
    tracks, sym_tfs_list, eval_pts, diameters, symmetric_flags = [], [], [], [], []
    for inst, name in zip(instances, names):
        info = models_info.get(str(inst.obj_id), {})
        mesh = load_bop_mesh(models_dir, inst.obj_id)
        sym_tfs = symmetry_tfs_from_info(info)
        obj_res_dir = os.path.join(results_dir, name)
        os.makedirs(os.path.join(obj_res_dir, "ob_in_cam"), exist_ok=True)
        tracks.append(ObjectTrack(
            name, mesh, scorer=scorer, refiner=refiner, glctx=glctx,
            kf_scale=kf_scale, debug_dir=obj_res_dir,
            symmetry_tfs=sym_tfs if len(sym_tfs) > 1 else None,
        ))
        sym_tfs_list.append(sym_tfs)
        eval_mesh = load_bop_mesh(eval_models_dir, inst.obj_id, max_tex_size=None)
        eval_pts.append(sample_model_points(eval_mesh))
        diameters.append(float(info["diameter"]) * 1e-3 if "diameter" in info else None)
        symmetric_flags.append(is_symmetric(info))
        logging.info(f"{name}: 顶点 {len(mesh.vertices)}，对称变换 {len(sym_tfs)} 个，直径 {diameters[-1]} m")

    n_obj = len(tracks)
    pose_seqs = [np.full((total_frames, 4, 4), np.nan) for _ in range(n_obj)]
    bbox_seqs = [np.tile(np.array(LOST_BBOX, dtype=np.int64), (total_frames, 1)) for _ in range(n_obj)]
    t_errs = [[None] * total_frames for _ in range(n_obj)]
    r_errs = [[None] * total_frames for _ in range(n_obj)]
    add_errs = [[None] * total_frames for _ in range(n_obj)]
    adds_errs = [[None] * total_frames for _ in range(n_obj)]
    n_frames_gt = [0] * n_obj
    bop_rows = []
    active = [True] * n_obj
    last_gt_t = [inst.t.copy() for inst in instances]
    processed_frames = 0

    # 4. 逐帧
    try:
        for i, fid in enumerate(frame_ids):
            frame_str = f"{fid:06d}"
            K = scene.cam_K(fid)
            color = _read_rgb(scene.rgb_path(fid))
            depth = read_depth_m(scene.depth_path(fid), scene.depth_scale_m(fid))   # 米
            vis_color = color.copy()

            # 本帧每个实例的真值（按 obj_id + 最近邻匹配且去重，避免同类多实例错配）
            matched = []
            used_inst_idxs = set()
            for k, inst in enumerate(instances):
                g = scene.find_instance(
                    fid, inst.obj_id, inst.inst_idx,
                    ref_t=last_gt_t[k], exclude_inst_idxs=used_inst_idxs,
                )
                if g is not None:
                    used_inst_idxs.add(g.inst_idx)
                    last_gt_t[k] = g.t.copy()
                matched.append(g)

            # --- 2D mask ---
            if i == 0 or mask_source == "gt":
                label = build_label_mask(scene, fid, matched, shape=color.shape[:2])
                if i == 0:
                    for k in range(n_obj):
                        if not np.any(label == (k + 1)):
                            active[k] = False
                            logging.warning(f"首帧 {frame_str} 缺少 {names[k]} 的可见 mask，将跳过该实例")
                    if not any(active):
                        raise RuntimeError(
                            f"场景 {scene_name} 首帧 {frame_str} 没有任何实例具有有效 mask_visib，无法启动追踪"
                        )
                    if tracker_2D is not None:
                        tracker_2D.initialize(color, init_info={"mask": label})
            else:
                label = tracker_2D.track_mask(color)

            # --- 3D 估计 ---
            for k, tr in enumerate(tracks):
                gt_inst = matched[k]
                if gt_inst is not None:
                    n_frames_gt[k] += 1
                if not active[k]:
                    continue

                obj_mask = label == (k + 1)
                bbox_2d = mask_to_bbox(obj_mask)
                bbox_seqs[k][i] = bbox_2d
                if i == 0:
                    try:
                        pose = tr.register(color, depth, K, obj_mask, est_refine_iter)
                    except RuntimeError as e:
                        if sum(active) == 1:
                            raise
                        logging.warning(f"首帧 {frame_str} {names[k]} register 失败，降级跳过该实例：{e}")
                        active[k] = False
                        continue
                else:
                    pose = tr.track(color, depth, K, bbox_2d, track_refine_iter, frame_str)

                if pose is None:
                    continue
                pose_seqs[k][i] = pose
                np.savetxt(os.path.join(results_dir, names[k], "ob_in_cam", f"{frame_str}.txt"), pose)
                bop_rows.append({
                    "scene_id": scene.scene_id, "im_id": fid, "obj_id": instances[k].obj_id,
                    "score": 1.0, "R": pose[:3, :3], "t_m": pose[:3, 3], "time": -1,
                })
                vis_color = tr.draw(K, vis_color, pose, color=OBJECT_COLORS[k % len(OBJECT_COLORS)], label=names[k])

                if gt_inst is not None:
                    T_gt = gt_inst.pose()
                    t_e, r_e = pose_errors(pose, T_gt, sym_tfs_list[k])
                    t_errs[k][i] = t_e * 1000.0
                    r_errs[k][i] = float(np.rad2deg(r_e))
                    add_errs[k][i] = add_error(pose, T_gt, eval_pts[k]) * 1000.0
                    adds_errs[k][i] = adds_error(pose, T_gt, eval_pts[k]) * 1000.0

            imageio.imwrite(os.path.join(results_dir, "pose_visualization", f"{frame_str}.png"), vis_color)
            processed_frames = i + 1

            if show_vis:
                cv2.imshow('BOP Multi-Object Pose Tracking', vis_color[..., ::-1])
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    logging.warning("用户按 q 中断，已按实际处理帧数截断输出")
                    break
    finally:
        if show_vis:
            cv2.destroyAllWindows()

    # 若提前中断，同步截断输出长度使 frame_ids.txt / eval.json / pose.npy 一致
    if processed_frames < total_frames:
        frame_ids = frame_ids[:processed_frames]
        total_frames = processed_frames
        pose_seqs = [p[:total_frames] for p in pose_seqs]
        bbox_seqs = [b[:total_frames] for b in bbox_seqs]
        t_errs = [e[:total_frames] for e in t_errs]
        r_errs = [e[:total_frames] for e in r_errs]
        add_errs = [e[:total_frames] for e in add_errs]
        adds_errs = [e[:total_frames] for e in adds_errs]

    # 5. 保存结果与评测
    objects_eval = {}
    for k, name in enumerate(names):
        obj_res_dir = os.path.join(results_dir, name)
        n_nan = int(np.isnan(pose_seqs[k]).any(axis=(1, 2)).sum())
        n_valid = total_frames - n_nan
        np.save(os.path.join(obj_res_dir, "pose.npy"), pose_seqs[k])
        np.savetxt(os.path.join(obj_res_dir, "bbox_2d.txt"), bbox_seqs[k], fmt="%d")

        add_s = adds_errs[k] if symmetric_flags[k] else add_errs[k]
        t_mean, t_med = _stats(t_errs[k])
        r_mean, r_med = _stats(r_errs[k])
        add_s_mean, _ = _stats(add_s)
        acc = None
        if diameters[k] is not None and n_frames_gt[k] > 0:
            thr = 0.1 * diameters[k] * 1000.0
            acc = float(sum(1 for v in add_s if v is not None and v < thr) / n_frames_gt[k])
        summary = {
            "t_err_mm_mean": t_mean, "t_err_mm_median": t_med,
            "rot_err_deg_mean": r_mean, "rot_err_deg_median": r_med,
            "add_s_mean_mm": add_s_mean, "acc_add_s_0.1d": acc,
        }
        objects_eval[name] = {
            "obj_id": instances[k].obj_id, "inst_idx": instances[k].inst_idx,
            "symmetric": bool(symmetric_flags[k]), "diameter_m": diameters[k],
            "n_frames_gt": n_frames_gt[k], "n_valid": n_valid,
            "t_err_mm": [_to_py(v) for v in t_errs[k]],
            "rot_err_deg": [_to_py(v) for v in r_errs[k]],
            "add_mm": [_to_py(v) for v in add_errs[k]],
            "adds_mm": [_to_py(v) for v in adds_errs[k]],
            "summary": {kk: _to_py(vv) for kk, vv in summary.items()},
        }

        def _f(v, fmt):
            return "n/a" if v is None else format(v, fmt)
        logging.info(
            f"{name}: {total_frames} 帧，其中 {n_nan} 帧无有效位姿；有效/有真值 {n_valid}/{n_frames_gt[k]}，"
            f"t 误差 均值 {_f(t_mean, '.1f')} / 中位数 {_f(t_med, '.1f')} mm，"
            f"rot 误差 均值 {_f(r_mean, '.1f')} / 中位数 {_f(r_med, '.1f')} deg，"
            f"{'ADD-S' if symmetric_flags[k] else 'ADD'} 均值 {_f(add_s_mean, '.1f')} mm，"
            f"acc@0.1d {_f(acc, '.3f')}")

    np.savetxt(os.path.join(results_dir, "frame_ids.txt"), np.asarray(frame_ids, dtype=np.int64), fmt="%d")
    write_bop_csv(os.path.join(results_dir, "bop_results.csv"), bop_rows)
    with open(os.path.join(results_dir, "eval.json"), "w") as f:
        json.dump({
            "dataset_root": dataset_root, "scene": scene_name, "mask_source": mask_source,
            "frame_ids": [int(v) for v in frame_ids], "objects": objects_eval,
        }, f, indent=2, ensure_ascii=False)

    torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BOP 场景多物体位姿估计（FoundationPose + Cutie + KF）")
    parser.add_argument("--dataset_root", type=str, default=os.path.join("datasets", "ycbv"),
                        help="BOP 数据集根目录（含 models/ 与 split 目录），相对路径相对项目根")
    parser.add_argument("--split", type=str, default="test", help="BOP 数据集子目录名（如 test / val / train_real）")
    parser.add_argument("--scene", type=str, required=True, help="split 下的场景目录名，如 000048")
    parser.add_argument("--results_dir", type=str, default=None,
                        help="结果目录，默认 results/<dataset>_<scene>")
    parser.add_argument("--obj_ids", type=str, default="", help="只追踪这些 obj_id，逗号分隔；默认首帧全部实例")
    parser.add_argument("--max_frames", type=int, default=0, help="只处理前 N 帧，0 为全部")
    parser.add_argument("--mask_source", type=str, default="cutie", choices=["cutie", "gt"],
                        help="后续帧的 2D mask 来源：cutie 追踪，或 gt 直接用真值 mask_visib")
    parser.add_argument("--est_refine_iter", type=int, default=10)
    parser.add_argument("--track_refine_iter", type=int, default=3)
    parser.add_argument("--kf_scale", type=float, default=0.05)
    parser.add_argument("--no_vis", action="store_true", help="不弹出 cv2 窗口")
    parser.add_argument("--seed", type=int, default=0, help="固定随机种子以保证首帧配准和跟踪可复现")
    args = parser.parse_args()
    configure_determinism(args.seed)

    dataset_root = os.path.abspath(_resolve(args.dataset_root))
    results_dir = args.results_dir
    if results_dir is None:
        results_dir = os.path.join(src_path, "results", f"{os.path.basename(dataset_root)}_{args.scene}")
    results_dir = os.path.abspath(_resolve(results_dir))
    obj_ids = [int(v) for v in args.obj_ids.split(",") if v.strip()] if args.obj_ids else None

    pose_track(
        dataset_root=dataset_root,
        scene_name=args.scene,
        results_dir=results_dir,
        obj_ids=obj_ids,
        max_frames=args.max_frames,
        mask_source=args.mask_source,
        est_refine_iter=args.est_refine_iter,
        track_refine_iter=args.track_refine_iter,
        kf_scale=args.kf_scale,
        show_vis=not args.no_vis,
        split=args.split,
        seed=args.seed,
    )
