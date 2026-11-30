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

from utils.pose_utils import (
    LOST_BBOX, is_valid_bbox, mask_to_bbox, read_depth_m, normalize_binary_mask, validate_tracking_params, configure_determinism,
)
from utils.bop_utils import (
    BopScene, GtInstance, build_label_mask, load_models_info, load_bop_mesh, symmetry_tfs_from_info,
    continuous_axes_from_info, is_symmetric, pose_errors, add_error, adds_error,
    sample_model_points, write_bop_csv,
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


def _discover_cnos_instances(dataset_root: str, models_dir: str, scene_id: int, obj_ids=None):
    """在零 GT 模式下解析目标物体列表（不使用 scene_gt.json / mask_visib/）。"""
    instances = []
    if obj_ids:
        wanted = list(dict.fromkeys(int(o) for o in obj_ids))
        for oid in wanted:
            mesh_path = os.path.join(models_dir, f"obj_{oid:06d}.ply")
            if os.path.isfile(mesh_path):
                instances.append(GtInstance(inst_idx=0, obj_id=oid, R=np.eye(3), t=np.full(3, np.nan)))
            else:
                logging.warning(f"obj_id={oid} 缺少模型 {mesh_path}，将被忽略")
        return instances

    targets_path = os.path.join(dataset_root, "test_targets_bop19.json")
    if os.path.isfile(targets_path):
        with open(targets_path, "r") as f:
            targets = json.load(f)
        counts = {}
        for row in targets:
            if int(row.get("scene_id", -1)) == int(scene_id):
                oid = int(row["obj_id"])
                cnt = max(1, int(row.get("inst_count", 1)))
                counts[oid] = max(counts.get(oid, 0), cnt)
        for oid in sorted(counts):
            mesh_path = os.path.join(models_dir, f"obj_{oid:06d}.ply")
            if os.path.isfile(mesh_path):
                for inst_idx in range(counts[oid]):
                    instances.append(GtInstance(inst_idx=inst_idx, obj_id=oid, R=np.eye(3), t=np.full(3, np.nan)))
            else:
                logging.warning(f"test_targets_bop19 中的 obj_id={oid} 缺少模型 {mesh_path}，将被忽略")
        if instances:
            return instances

    if os.path.isdir(models_dir):
        for fn in sorted(os.listdir(models_dir)):
            if fn.startswith("obj_") and fn.endswith(".ply"):
                stem = fn[4:-4]
                if stem.isdigit():
                    oid = int(stem)
                    instances.append(GtInstance(inst_idx=0, obj_id=oid, R=np.eye(3), t=np.full(3, np.nan)))
    return instances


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
        redetector: Any | None = None,
):
    validate_tracking_params(est_refine_iter, track_refine_iter, kf_scale)
    if show_vis and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        logging.warning("未检测到 DISPLAY，自动关闭 cv2 窗口（等价于 --no_vis）")
        show_vis = False
    if mask_source not in ("cutie", "gt", "cnos"):
        raise ValueError(f"mask_source 必须是 cutie、gt 或 cnos，收到 {mask_source}")
    configure_determinism(seed)

    # 1. 场景、模型、评测点云
    scene = BopScene(os.path.join(dataset_root, split, scene_name), load_gt=(mask_source != "cnos"))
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

    # 2. 目标物体列表（cnos 模式严禁读取 scene_gt.json）
    if mask_source == "cnos":
        instances = _discover_cnos_instances(dataset_root, models_dir, scene.scene_id, obj_ids=obj_ids)
        if not instances:
            raise RuntimeError(f"场景 {scene_name} 在 cnos 模式下没有可追踪的物体（检查 --obj_ids、test_targets_bop19.json 与 models/）")
    else:
        first_id = frame_ids[0]
        instances = scene.gt(first_id)
        if obj_ids:
            wanted = list(dict.fromkeys(int(o) for o in obj_ids))
            wanted_set = set(wanted)
            instances = [inst for inst in instances if inst.obj_id in wanted_set]
            present_ids = {inst.obj_id for inst in instances}
            for oid in wanted:
                if oid not in present_ids:
                    mesh_path = os.path.join(models_dir, f"obj_{oid:06d}.ply")
                    if os.path.isfile(mesh_path):
                        logging.info(f"首帧 {first_id} 没有物体 {oid}，将在其后续出现时动态注册")
                        instances.append(GtInstance(inst_idx=0, obj_id=oid, R=np.eye(3), t=np.full(3, np.nan)))
                    else:
                        logging.warning(f"首帧 {first_id} 没有物体 {oid} 且缺少模型 {mesh_path}，将被忽略")
        else:
            present_ids = {inst.obj_id for inst in instances}
            for late_fid in frame_ids[1:]:
                for inst in scene.gt(late_fid):
                    if inst.obj_id not in present_ids:
                        mesh_path = os.path.join(models_dir, f"obj_{inst.obj_id:06d}.ply")
                        if os.path.isfile(mesh_path):
                            present_ids.add(inst.obj_id)
                            logging.info(f"首帧 {first_id} 缺少物体 {inst.obj_id}（见于帧 {late_fid}），将保留占位并动态注册")
                            instances.append(GtInstance(inst_idx=0, obj_id=inst.obj_id, R=np.eye(3), t=np.full(3, np.nan)))
        if not instances:
            raise RuntimeError(f"场景 {scene_name} 没有可追踪的实例（检查 scene_gt.json 与 --obj_ids）")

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
    if mask_source in ("cutie", "cnos"):
        from VOT import Cutie
        tracker_2D = Cutie()

    os.makedirs(os.path.join(results_dir, "pose_visualization"), exist_ok=True)
    tracks, sym_tfs_list, eval_pts, diameters, symmetric_flags = [], [], [], [], []
    meshes_by_id = {}
    for k, (inst, name) in enumerate(zip(instances, names)):
        info = models_info.get(str(inst.obj_id), {})
        mesh = load_bop_mesh(models_dir, inst.obj_id)
        meshes_by_id[k + 1] = mesh
        sym_tfs = symmetry_tfs_from_info(info)
        cont_axes = continuous_axes_from_info(info)
        obj_res_dir = os.path.join(results_dir, name)
        os.makedirs(os.path.join(obj_res_dir, "ob_in_cam"), exist_ok=True)
        tracks.append(ObjectTrack(
            name, mesh, scorer=scorer, refiner=refiner, glctx=glctx,
            kf_scale=kf_scale, debug_dir=obj_res_dir,
            symmetry_tfs=sym_tfs if len(sym_tfs) > 1 else None,
            continuous_axes=cont_axes if len(cont_axes) > 0 else None,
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
    registered = [False] * n_obj
    tracker_2D_initialized = False
    redetector_inst = redetector
    miss_streaks = [0] * n_obj
    last_gt_t = [inst.t.copy() for inst in instances]
    processed_frames = 0

    def _get_redetector():
        nonlocal redetector_inst
        if redetector_inst is None:
            import redetector as _redetector
            redetector_inst = _redetector.CnosReDetector()
        return redetector_inst

    # 4. 逐帧
    try:
        for i, fid in enumerate(frame_ids):
            frame_str = f"{fid:06d}"
            K = scene.cam_K(fid)
            color = _read_rgb(scene.rgb_path(fid))
            depth = read_depth_m(scene.depth_path(fid), scene.depth_scale_m(fid))   # 米
            vis_color = color.copy()

            # 本帧每个实例的真值（cnos 推理阶段严禁读取 scene_gt.json，仅在推理后评测）
            if mask_source != "cnos":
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
            else:
                matched = [None] * n_obj

            # --- 2D mask ---
            if mask_source == "cnos" and i == 0:
                label = np.zeros(color.shape[:2], dtype=np.uint8)
                det_masks = _get_redetector().detect(color, list(range(1, n_obj + 1)), meshes_by_id, cam_K=K)
                for obj_id in range(1, n_obj + 1):
                    det_mask = det_masks.get(obj_id)
                    if det_mask is not None and np.any(det_mask):
                        m = normalize_binary_mask(det_mask, color.shape[:2])
                        if np.any(m):
                            label[m] = obj_id
                if tracker_2D is not None and np.any(label > 0):
                    tracker_2D.initialize(color, init_info={"mask": label})
                    tracker_2D_initialized = True
            elif i == 0 or mask_source == "gt":
                label = build_label_mask(scene, fid, matched, shape=color.shape[:2])
                if i == 0 and tracker_2D is not None and np.any(label > 0):
                    tracker_2D.initialize(color, init_info={"mask": label})
                    tracker_2D_initialized = True
            else:
                label = (
                    tracker_2D.track_mask(color)
                    if tracker_2D_initialized
                    else np.zeros(color.shape[:2], dtype=np.uint8)
                )

            # --- 3D 估计 ---
            poses_frame = [None] * n_obj
            bboxes_frame = [list(LOST_BBOX)] * n_obj
            lost_ids = []
            for k, tr in enumerate(tracks):
                gt_inst = matched[k]
                if gt_inst is not None:
                    n_frames_gt[k] += 1

                obj_id = k + 1
                obj_mask = label == obj_id
                bbox_2d = mask_to_bbox(obj_mask)
                bboxes_frame[k] = bbox_2d

                pose = None
                if i == 0 or mask_source == "gt":
                    if not registered[k]:
                        if np.any(obj_mask):
                            try:
                                pose = tr.register(color, depth, K, obj_mask, est_refine_iter)
                                registered[k] = True
                            except RuntimeError as e:
                                logging.warning(f"frame {frame_str} {names[k]} register 失败，保持未注册：{e}")
                                pose = None
                    else:
                        pose = tr.track(
                            color, depth, K, bbox_2d, track_refine_iter, frame_str,
                            obj_mask=obj_mask, est_refine_iter=est_refine_iter,
                        )
                else:
                    if registered[k]:
                        pose = tr.track(
                            color, depth, K, bbox_2d, track_refine_iter, frame_str,
                            obj_mask=obj_mask, est_refine_iter=est_refine_iter,
                        )
                    if pose is not None:
                        miss_streaks[k] = 0
                    elif (not registered[k]) or (not is_valid_bbox(bbox_2d)) or (not np.any(obj_mask)) or tr.fail_count >= 2:
                        should_detect = (miss_streaks[k] < 10) or (miss_streaks[k] % 5 == 0)
                        miss_streaks[k] += 1
                        if should_detect:
                            lost_ids.append(obj_id)

                poses_frame[k] = pose

            # --- Cutie / CNOS 模式下选择性批量重检测 / 首现注册 ---
            if i > 0 and mask_source in ("cutie", "cnos") and lost_ids:
                det_masks = _get_redetector().detect(color, lost_ids, meshes_by_id, cam_K=K)
                for obj_id in lost_ids:
                    det_mask = det_masks.get(obj_id)
                    if det_mask is not None and np.any(det_mask):
                        det_bin = normalize_binary_mask(det_mask, color.shape[:2])
                        if not np.any(det_bin):
                            continue
                        k = obj_id - 1
                        if not registered[k]:
                            try:
                                pose_rec = tracks[k].register(color, depth, K, det_bin, est_refine_iter)
                                registered[k] = True
                            except RuntimeError as e:
                                logging.warning(f"frame {frame_str} {names[k]} 动态 register 失败：{e}")
                                pose_rec = None
                        else:
                            pose_rec = tracks[k].reregister(color, depth, K, det_bin, est_refine_iter)
                        if pose_rec is not None:
                            if not tracker_2D_initialized:
                                tracker_2D.initialize(color, init_info={"mask": det_bin.astype(np.uint8) * obj_id})
                                tracker_2D_initialized = True
                            else:
                                tracker_2D.reinitialize_object(color, obj_id=obj_id, mask=det_bin)
                            poses_frame[k] = pose_rec
                            bboxes_frame[k] = mask_to_bbox(det_bin)
                            miss_streaks[k] = 0

            # --- 保存与评测 ---
            for k, tr in enumerate(tracks):
                bbox_seqs[k][i] = bboxes_frame[k]
                pose = poses_frame[k]
                if pose is None:
                    continue
                pose_seqs[k][i] = pose
                np.savetxt(os.path.join(results_dir, names[k], "ob_in_cam", f"{frame_str}.txt"), pose)
                bop_rows.append({
                    "scene_id": scene.scene_id, "im_id": fid, "obj_id": instances[k].obj_id,
                    "score": 1.0, "R": pose[:3, :3], "t_m": pose[:3, 3], "time": -1,
                })
                vis_color = tr.draw(K, vis_color, pose, color=OBJECT_COLORS[k % len(OBJECT_COLORS)], label=names[k])

                gt_inst = matched[k]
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

    # 4b. CNOS 模式严格在推理全部完成后再读取 GT 进行评测（存在 scene_gt.json 时）
    if mask_source == "cnos" and scene.load_gt_data():
        last_gt_t_eval = [np.full(3, np.nan) for _ in range(n_obj)]
        for i, fid in enumerate(frame_ids):
            used_inst_idxs = set()
            frame_matched = [None] * n_obj
            valid_indices = [k for k in range(n_obj) if np.all(np.isfinite(pose_seqs[k][i]))]
            invalid_indices = [k for k in range(n_obj) if not np.all(np.isfinite(pose_seqs[k][i]))]
            for k in valid_indices + invalid_indices:
                inst = instances[k]
                pose = pose_seqs[k][i]
                ref_t = pose[:3, 3] if np.all(np.isfinite(pose)) else last_gt_t_eval[k]
                g = scene.find_instance(
                    fid, inst.obj_id, inst.inst_idx,
                    ref_t=ref_t, exclude_inst_idxs=used_inst_idxs,
                )
                if g is not None:
                    used_inst_idxs.add(g.inst_idx)
                    last_gt_t_eval[k] = g.t.copy()
                frame_matched[k] = g

            for k in range(n_obj):
                gt_inst = frame_matched[k]
                if gt_inst is not None:
                    n_frames_gt[k] += 1
                    pose = pose_seqs[k][i]
                    if np.all(np.isfinite(pose)):
                        T_gt = gt_inst.pose()
                        t_e, r_e = pose_errors(pose, T_gt, sym_tfs_list[k])
                        t_errs[k][i] = t_e * 1000.0
                        r_errs[k][i] = float(np.rad2deg(r_e))
                        add_errs[k][i] = add_error(pose, T_gt, eval_pts[k]) * 1000.0
                        adds_errs[k][i] = adds_error(pose, T_gt, eval_pts[k]) * 1000.0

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
    parser.add_argument("--mask_source", type=str, default="cutie", choices=["cutie", "gt", "cnos"],
                        help="2D mask 来源：cutie（首帧 GT 初始化后 Cutie 追踪），gt（逐帧真值），cnos（全序列零 GT，CNOS 首帧初始化与重检测）")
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
