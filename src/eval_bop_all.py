#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""多场景 BOP / YCB-V 批量运行与汇总评估脚本。

逐场景在独立子进程中运行 `src/run_bop_multi.py`（确保 CUDA/Cutie 显存在场景间完全释放），
可选调用 `src/run_offline_video.py` 导出演示视频 `pose_vis.mp4`，
并将全部场景的 `eval.json` 与 `bop_results.csv` 聚合输出至 `eval_summary.json` 与 `bop_results.csv`。
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

src_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(src_dir, ".."))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from config import DEFAULT_EST_REFINE_ITER, DEFAULT_KF_SCALE, DEFAULT_TRACK_REFINE_ITER
from run_offline_video import images_to_video
from utils.bop_utils import BopScene


def _resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(project_root, path)


def _mean_median(values: List[float]) -> Tuple[Optional[float], Optional[float]]:
    if not values:
        return None, None
    arr = np.asarray(values, dtype=np.float64)
    return float(np.mean(arr)), float(np.median(arr))


def discover_scenes(split_dir: str, scenes_filter: Optional[List[str]] = None) -> List[str]:
    if not os.path.isdir(split_dir):
        raise FileNotFoundError(f"split 目录不存在：{split_dir}")
    all_scenes = sorted(
        d for d in os.listdir(split_dir)
        if os.path.isdir(os.path.join(split_dir, d))
        and os.path.isfile(os.path.join(split_dir, d, "scene_camera.json"))
    )
    if not scenes_filter:
        return all_scenes
    wanted = list(dict.fromkeys(s.strip() for s in scenes_filter if s.strip()))
    missing = [s for s in wanted if s not in all_scenes]
    if missing:
        raise FileNotFoundError(f"在 {split_dir} 中找不到指定场景：{missing}")
    return wanted


_OOM_LOG_MARKERS = ("CUDA out of memory", "OutOfMemoryError")


def _log_has_oom(log_path: str) -> bool:
    if not os.path.isfile(log_path):
        return False
    try:
        with open(log_path, "r", errors="ignore") as f:
            txt = f.read()
        return any(marker in txt for marker in _OOM_LOG_MARKERS)
    except OSError:
        return False


def _is_scene_complete(
    results_dir: str,
    expected_frames: int,
    mask_source: Optional[str] = None,
    *,
    est_refine_iter: Optional[int] = None,
    track_refine_iter: Optional[int] = None,
    kf_scale: Optional[float] = None,
    seed: Optional[int] = None,
    obj_ids: Optional[List[int]] = None,
) -> bool:
    eval_path = os.path.join(results_dir, "eval.json")
    csv_path = os.path.join(results_dir, "bop_results.csv")
    fids_path = os.path.join(results_dir, "frame_ids.txt")
    if not (os.path.isfile(eval_path) and os.path.isfile(csv_path) and os.path.isfile(fids_path)):
        return False
    if _log_has_oom(os.path.join(results_dir, "run.log")):
        return False
    try:
        with open(fids_path, "r") as f:
            n_fids = len([ln for ln in f.read().splitlines() if ln.strip()])
        if n_fids != expected_frames:
            return False
        with open(eval_path, "r") as f:
            ev = json.load(f)
        if len(ev.get("frame_ids", [])) != expected_frames:
            return False
        if mask_source is not None and ev.get("mask_source") != mask_source:
            return False
        if est_refine_iter is not None and "est_refine_iter" in ev:
            if int(ev["est_refine_iter"]) != int(est_refine_iter):
                return False
        if track_refine_iter is not None and "track_refine_iter" in ev:
            if int(ev["track_refine_iter"]) != int(track_refine_iter):
                return False
        if kf_scale is not None and "kf_scale" in ev:
            if abs(float(ev["kf_scale"]) - float(kf_scale)) > 1e-9:
                return False
        if seed is not None and "seed" in ev:
            if int(ev["seed"]) != int(seed):
                return False
        if "obj_ids" in ev:
            ev_oids = ev["obj_ids"]
            if obj_ids is None:
                if ev_oids is not None:
                    return False
            else:
                if ev_oids is None or [int(x) for x in ev_oids] != [int(x) for x in obj_ids]:
                    return False
        objects = ev.get("objects", {})
        if isinstance(objects, dict) and objects:
            total_gt = sum(int(o.get("n_frames_gt", 0) or 0) for o in objects.values() if isinstance(o, dict))
            total_valid = sum(int(o.get("n_valid", 0) or 0) for o in objects.values() if isinstance(o, dict))
            if (total_gt > 0 or expected_frames > 0) and total_valid <= 0:
                return False
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False
    return True


def _run_and_log(cmd: List[str], log_path: str, append: bool = False) -> None:
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    mode = "a" if append else "w"
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("OMP_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("NUMEXPR_NUM_THREADS", "1")
    oom_detected = False
    with open(log_path, mode) as log_f:
        log_f.write(f"$ {' '.join(cmd)}\n")
        log_f.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=project_root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log_f.write(line)
            if not oom_detected and any(marker in line for marker in _OOM_LOG_MARKERS):
                oom_detected = True
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"命令退出码 {ret}：{' '.join(cmd)}（详见 {log_path}）")
        if oom_detected:
            raise RuntimeError(f"子进程日志检测到 CUDA OutOfMemoryError（退出码 0 疑似静默失败）：{' '.join(cmd)}（详见 {log_path}）")


def aggregate_results(
    scene_dirs: List[Tuple[str, str]],
    summary_dir: str,
    dataset_root: str = "",
    split: str = "",
    mask_source: str = "",
) -> Dict:
    os.makedirs(summary_dir, exist_ok=True)

    per_scene = {}
    per_obj_acc: Dict[int, Dict] = {}

    total_frames = 0
    total_object_frames = 0
    total_valid = 0
    total_gt_evals = 0
    total_passed_01d = 0
    total_gt_with_diam = 0

    all_t_errs: List[float] = []
    all_r_errs: List[float] = []
    all_add_s_errs: List[float] = []

    combined_csv_path = os.path.join(summary_dir, "bop_results.csv")
    csv_header = ["scene_id", "im_id", "obj_id", "score", "R", "t", "time"]
    csv_rows_written = 0

    with open(combined_csv_path, "w", newline="") as out_csv:
        writer = csv.writer(out_csv)
        writer.writerow(csv_header)

        for scene_name, res_dir in scene_dirs:
            eval_path = os.path.join(res_dir, "eval.json")
            if not os.path.isfile(eval_path):
                raise FileNotFoundError(f"缺少场景评测文件：{eval_path}")
            with open(eval_path, "r") as f:
                ev = json.load(f)

            scene_frames = len(ev.get("frame_ids", []))
            total_frames += scene_frames

            sc_obj_frames = 0
            sc_valid = 0
            sc_gt_evals = 0
            sc_passed_01d = 0
            sc_gt_with_diam = 0
            sc_t_errs: List[float] = []
            sc_r_errs: List[float] = []
            sc_add_s_errs: List[float] = []
            sc_objects_summary = {}

            for obj_name, obj_data in ev.get("objects", {}).items():
                oid = int(obj_data["obj_id"])
                sym = bool(obj_data.get("symmetric", False))
                diam_m = obj_data.get("diameter_m")
                n_gt = int(obj_data.get("n_frames_gt", 0))
                n_val = int(obj_data.get("n_valid", 0))

                t_list = [float(v) for v in obj_data.get("t_err_mm", []) if v is not None]
                r_list = [float(v) for v in obj_data.get("rot_err_deg", []) if v is not None]
                add_s_raw = obj_data.get("adds_mm" if sym else "add_mm", [])
                add_s_list = [float(v) for v in add_s_raw if v is not None]

                sc_obj_frames += scene_frames
                sc_valid += n_val
                sc_gt_evals += n_gt
                sc_t_errs.extend(t_list)
                sc_r_errs.extend(r_list)
                sc_add_s_errs.extend(add_s_list)

                passed = 0
                if diam_m is not None and n_gt > 0:
                    thr_mm = 0.1 * float(diam_m) * 1000.0
                    passed = sum(1 for v in add_s_list if v < thr_mm)
                    sc_passed_01d += passed
                    sc_gt_with_diam += n_gt

                sc_objects_summary[obj_name] = {
                    "obj_id": oid,
                    "symmetric": sym,
                    "diameter_m": diam_m,
                    "n_frames_gt": n_gt,
                    "n_valid": n_val,
                    "valid_rate": float(n_val / scene_frames) if scene_frames > 0 else None,
                    **obj_data.get("summary", {}),
                }

                acc = per_obj_acc.setdefault(oid, {
                    "obj_id": oid,
                    "symmetric": sym,
                    "diameter_m": diam_m,
                    "scenes": [],
                    "total_object_frames": 0,
                    "n_frames_gt": 0,
                    "n_valid": 0,
                    "passed_01d": 0,
                    "gt_with_diam": 0,
                    "t_errs": [],
                    "r_errs": [],
                    "add_s_errs": [],
                })
                if scene_name not in acc["scenes"]:
                    acc["scenes"].append(scene_name)
                acc["total_object_frames"] += scene_frames
                acc["n_frames_gt"] += n_gt
                acc["n_valid"] += n_val
                acc["passed_01d"] += passed
                if diam_m is not None and n_gt > 0:
                    acc["gt_with_diam"] += n_gt
                acc["t_errs"].extend(t_list)
                acc["r_errs"].extend(r_list)
                acc["add_s_errs"].extend(add_s_list)

            total_object_frames += sc_obj_frames
            total_valid += sc_valid
            total_gt_evals += sc_gt_evals
            total_passed_01d += sc_passed_01d
            total_gt_with_diam += sc_gt_with_diam
            all_t_errs.extend(sc_t_errs)
            all_r_errs.extend(sc_r_errs)
            all_add_s_errs.extend(sc_add_s_errs)

            sc_t_mean, sc_t_med = _mean_median(sc_t_errs)
            sc_r_mean, sc_r_med = _mean_median(sc_r_errs)
            sc_adds_mean, sc_adds_med = _mean_median(sc_add_s_errs)
            per_scene[scene_name] = {
                "results_dir": res_dir,
                "n_frames": scene_frames,
                "total_object_frames": sc_obj_frames,
                "total_valid": sc_valid,
                "total_gt_evals": sc_gt_evals,
                "total_evaluated": len(sc_add_s_errs),
                "valid_rate": float(sc_valid / sc_obj_frames) if sc_obj_frames > 0 else None,
                "t_err_mm_mean": sc_t_mean,
                "t_err_mm_median": sc_t_med,
                "rot_err_deg_mean": sc_r_mean,
                "rot_err_deg_median": sc_r_med,
                "add_s_mean_mm": sc_adds_mean,
                "add_s_median_mm": sc_adds_med,
                "acc_add_s_0.1d": float(sc_passed_01d / sc_gt_with_diam) if sc_gt_with_diam > 0 else None,
                "objects": sc_objects_summary,
            }

            scene_csv_path = os.path.join(res_dir, "bop_results.csv")
            if os.path.isfile(scene_csv_path):
                with open(scene_csv_path, "r", newline="") as in_csv:
                    reader = csv.reader(in_csv)
                    header = next(reader, None)
                    for row in reader:
                        if row:
                            writer.writerow(row)
                            csv_rows_written += 1

    per_object_out = {}
    for oid in sorted(per_obj_acc):
        acc = per_obj_acc[oid]
        t_mean, t_med = _mean_median(acc["t_errs"])
        r_mean, r_med = _mean_median(acc["r_errs"])
        adds_mean, adds_med = _mean_median(acc["add_s_errs"])
        per_object_out[f"obj_{oid:06d}"] = {
            "obj_id": oid,
            "symmetric": acc["symmetric"],
            "diameter_m": acc["diameter_m"],
            "scenes": acc["scenes"],
            "total_object_frames": acc["total_object_frames"],
            "n_frames_gt": acc["n_frames_gt"],
            "n_valid": acc["n_valid"],
            "total_evaluated": len(acc["add_s_errs"]),
            "valid_rate": float(acc["n_valid"] / acc["total_object_frames"]) if acc["total_object_frames"] > 0 else None,
            "t_err_mm_mean": t_mean,
            "t_err_mm_median": t_med,
            "rot_err_deg_mean": r_mean,
            "rot_err_deg_median": r_med,
            "add_s_mean_mm": adds_mean,
            "add_s_median_mm": adds_med,
            "acc_add_s_0.1d": float(acc["passed_01d"] / acc["gt_with_diam"]) if acc["gt_with_diam"] > 0 else None,
        }

    ov_t_mean, ov_t_med = _mean_median(all_t_errs)
    ov_r_mean, ov_r_med = _mean_median(all_r_errs)
    ov_adds_mean, ov_adds_med = _mean_median(all_add_s_errs)
    summary = {
        "dataset_root": dataset_root,
        "split": split,
        "mask_source": mask_source,
        "overall": {
            "n_scenes": len(scene_dirs),
            "total_frames": total_frames,
            "total_object_frames": total_object_frames,
            "total_valid": total_valid,
            "total_gt_evals": total_gt_evals,
            "total_evaluated": len(all_add_s_errs),
            "valid_rate": float(total_valid / total_object_frames) if total_object_frames > 0 else None,
            "t_err_mm_mean": ov_t_mean,
            "t_err_mm_median": ov_t_med,
            "rot_err_deg_mean": ov_r_mean,
            "rot_err_deg_median": ov_r_med,
            "add_s_mean_mm": ov_adds_mean,
            "add_s_median_mm": ov_adds_med,
            "acc_add_s_0.1d": float(total_passed_01d / total_gt_with_diam) if total_gt_with_diam > 0 else None,
            "bop_csv_rows": csv_rows_written,
        },
        "scenes": per_scene,
        "per_object": per_object_out,
    }

    summary_path = os.path.join(summary_dir, "eval_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main():
    parser = argparse.ArgumentParser(description="批量运行 BOP 多场景位姿评估并汇总结果")
    parser.add_argument("--dataset_root", type=str, default=os.path.join("datasets", "ycbv"))
    parser.add_argument("--split", type=str, default="test_all")
    parser.add_argument("--scenes", type=str, default="", help="可选逗号分隔场景名，默认 split 下全部场景")
    parser.add_argument("--mask_source", type=str, default="cnos", choices=["cutie", "gt", "cnos"])
    parser.add_argument("--results_root", type=str, default="results")
    parser.add_argument("--prefix", type=str, default="ycbv_test_all_")
    parser.add_argument("--summary_dir", type=str, default=None)
    parser.add_argument("--est_refine_iter", type=int, default=DEFAULT_EST_REFINE_ITER)
    parser.add_argument("--track_refine_iter", type=int, default=DEFAULT_TRACK_REFINE_ITER)
    parser.add_argument("--kf_scale", type=float, default=DEFAULT_KF_SCALE)
    parser.add_argument("--max_frames", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--render_video", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    dataset_root = os.path.abspath(_resolve(args.dataset_root))
    results_root = os.path.abspath(_resolve(args.results_root))
    summary_dir = os.path.abspath(_resolve(args.summary_dir)) if args.summary_dir else os.path.join(
        results_root, f"{args.prefix}summary"
    )
    split_dir = os.path.join(dataset_root, args.split)
    scenes_filter = [s.strip() for s in args.scenes.split(",") if s.strip()] if args.scenes else None
    scenes = discover_scenes(split_dir, scenes_filter)

    default_results_root = os.path.abspath(os.path.join(project_root, "results"))
    scene_dirs: List[Tuple[str, str]] = []

    for idx, scene_name in enumerate(scenes, start=1):
        scene_path = os.path.join(split_dir, scene_name)
        scene_meta = BopScene(scene_path, load_gt=False)
        n_scene_frames = len(scene_meta.frame_ids)
        expected_frames = min(n_scene_frames, args.max_frames) if args.max_frames and args.max_frames > 0 else n_scene_frames

        testcase = f"{args.prefix}{scene_name}"
        res_dir = os.path.join(results_root, testcase)
        log_path = os.path.join(res_dir, "run.log")
        scene_dirs.append((scene_name, res_dir))

        t0 = time.time()
        complete_kwargs = dict(
            mask_source=args.mask_source,
            est_refine_iter=args.est_refine_iter,
            track_refine_iter=args.track_refine_iter,
            kf_scale=args.kf_scale,
            seed=args.seed,
        )
        if args.resume and _is_scene_complete(res_dir, expected_frames, **complete_kwargs):
            print(f"[{idx}/{len(scenes)}] 跳过已完成场景 {scene_name} ({expected_frames} 帧)", flush=True)
        else:
            print(f"[{idx}/{len(scenes)}] 开始评估场景 {scene_name} ({expected_frames} 帧, mask_source={args.mask_source})...", flush=True)
            cmd = [
                sys.executable, os.path.join(src_dir, "run_bop_multi.py"),
                "--dataset_root", dataset_root,
                "--split", args.split,
                "--scene", scene_name,
                "--results_dir", res_dir,
                "--mask_source", args.mask_source,
                "--est_refine_iter", str(args.est_refine_iter),
                "--track_refine_iter", str(args.track_refine_iter),
                "--kf_scale", str(args.kf_scale),
                "--max_frames", str(args.max_frames),
                "--seed", str(args.seed),
                "--no_vis",
            ]
            _run_and_log(cmd, log_path, append=False)
            if not _is_scene_complete(res_dir, expected_frames, **complete_kwargs):
                raise RuntimeError(f"场景 {scene_name} 输出不完整，预期 {expected_frames} 帧")
            print(f"[{idx}/{len(scenes)}] 完成场景 {scene_name}，耗时 {time.time() - t0:.1f}s", flush=True)

        if args.render_video:
            video_path = os.path.join(res_dir, "pose_vis.mp4")
            if args.resume and os.path.isfile(video_path) and os.path.getsize(video_path) > 0:
                print(f"[{idx}/{len(scenes)}] 视频已存在：{video_path}", flush=True)
            else:
                if results_root == default_results_root:
                    vcmd = [
                        sys.executable, os.path.join(src_dir, "run_offline_video.py"),
                        "--testcase", testcase,
                        "--fps", str(args.fps),
                    ]
                    _run_and_log(vcmd, log_path, append=True)
                else:
                    images_to_video(os.path.join(res_dir, "pose_visualization"), video_path, fps=args.fps)
                print(f"[{idx}/{len(scenes)}] 已导出视频：{video_path}", flush=True)

    summary = aggregate_results(
        scene_dirs,
        summary_dir=summary_dir,
        dataset_root=dataset_root,
        split=args.split,
        mask_source=args.mask_source,
    )
    ov = summary["overall"]
    print(
        f"全部 {ov['n_scenes']} 个场景评估汇总完成：总帧数 {ov['total_frames']}，"
        f"valid_rate={ov['valid_rate']}，t_err_mm_mean={ov['t_err_mm_mean']}，"
        f"rot_err_deg_mean={ov['rot_err_deg_mean']}，add_s_mean_mm={ov['add_s_mean_mm']}，"
        f"acc_add_s_0.1d={ov['acc_add_s_0.1d']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
