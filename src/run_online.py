#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Pose-Pipeline 单物体在线 6-DoF 位姿估计与追踪启动入口。

用法示例：
  # 1. 连接 Intel RealSense 实时追踪（默认读取 assets/objects/ 下的物体）
  python src/run_online.py

  # 2. 使用离线录像进行无相机回放调试
  python src/run_online.py --replay offline/medbox_D435 --object medbox --fps 15
"""
import argparse
import inspect
import logging
import os
import sys
import time
from typing import Optional

if "torch" not in sys.modules or not (
    hasattr(sys.modules["torch"], "cuda") and sys.modules["torch"].cuda.is_initialized()
):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import numpy as np  # noqa: E402
from config import (  # noqa: E402
    DEFAULT_CNOS_CONF_THRESHOLD,
    DEFAULT_CNOS_LIGHT_INTENSITY,
    DEFAULT_CNOS_MIN_TEMPLATE_RADIUS_M,
    DEFAULT_CNOS_STABILITY_SCORE_THRESH,
    DEFAULT_EST_REFINE_ITER,
    DEFAULT_KF_SCALE,
    DEFAULT_MF_MAX_ONBOARDING_FRAMES,
    DEFAULT_MF_MESH_RESOLUTION,
    DEFAULT_MF_NOM_STEPS,
    DEFAULT_MF_NUM_KEYFRAMES,
    DEFAULT_RS_ENABLE_SPATIAL_FILTER,
    DEFAULT_TRACK_REFINE_ITER,
)
from model_free.types import PromptSpec  # noqa: E402
from online.assets import DEFAULT_CACHE_DIR, DEFAULT_OBJECTS_DIR  # noqa: E402
from online.backend import OnlineConfig, OnlinePoseBackend, OnlineState  # noqa: E402
from online.camera import OfflineReplaySource, RealSenseSource  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pose-Pipeline 单物体在线 6-DoF 位姿估计与追踪 (PySide6 GUI)"
    )
    # 模式选择
    parser.add_argument(
        "--mode",
        type=str,
        choices=["model-based", "model-free"],
        default="model-based",
        help="运行模式：model-based（默认，使用预置 CAD 模型）或 model-free（SAM2 Prompt + NOM 重建）",
    )

    # 数据源选择
    parser.add_argument(
        "--replay",
        type=str,
        default=None,
        help="离线回放目录（例如 offline/medbox_D435）；设置后使用回放源替代 RealSense",
    )
    parser.add_argument("--width", type=int, default=640, help="RealSense 图像宽度")
    parser.add_argument("--height", type=int, default=480, help="RealSense 图像高度")
    parser.add_argument("--fps", type=float, default=30.0, help="RealSense 帧率或回放帧率")
    parser.add_argument(
        "--hardware_reset",
        action="store_true",
        help="启动 RealSense 前执行硬件重置（默认关闭以加快启动）",
    )
    parser.add_argument(
        "--start_paused",
        action="store_true",
        help="回放模式下启动即暂停在第 0 帧（方便首帧分割调试）",
    )

    # 资产与缓存目录
    parser.add_argument(
        "--objects_dir",
        type=str,
        default=DEFAULT_OBJECTS_DIR,
        help="独立物体资产目录（默认 assets/objects/）",
    )
    parser.add_argument(
        "--cache_dir",
        type=str,
        default=DEFAULT_CACHE_DIR,
        help="模板与特征缓存目录（默认 cache/templates/）",
    )
    parser.add_argument("--object", type=str, default="", help="启动时预选单个物体名")
    parser.add_argument(
        "--objects",
        type=str,
        default="",
        help="启动时预选多个物体名（逗号分隔，例如 'tissue,hand_cream'，开启在线多物体追踪）",
    )
    parser.add_argument(
        "--sam2_variant",
        "--sam2-variant",
        dest="sam2_variant",
        type=str,
        choices=["large", "base_plus", "small"],
        default="",
        help="SAM 2.1 权重预设（large / base_plus / small，留空沿用默认 large）",
    )
    parser.add_argument(
        "--no_compile",
        "--no-compile",
        dest="no_compile",
        action="store_true",
        help="禁用 PyTorch 2.x torch.compile 加速",
    )
    parser.add_argument(
        "--auto_init",
        action="store_true",
        help="配合 --object 使用：启动 GUI 后自动执行 Initialise",
    )

    # Model-free 交互提示与 Onboarding 参数
    parser.add_argument(
        "--prompt_bbox",
        "--prompt-bbox",
        dest="prompt_bbox",
        type=str,
        default=None,
        help="model-free 初始 2D 框提示，格式 'x1,y1,x2,y2'",
    )
    parser.add_argument(
        "--prompt_points",
        "--prompt-points",
        dest="prompt_points",
        type=str,
        default=None,
        help="model-free 初始点提示，格式 'x1,y1,1;x2,y2,0'（1=前景, 0=背景）",
    )
    parser.add_argument(
        "--onboarding_frames",
        "--onboarding-frames",
        dest="onboarding_frames",
        type=int,
        default=DEFAULT_MF_MAX_ONBOARDING_FRAMES,
        help=f"model-free Onboarding 采集帧数上限（默认 {DEFAULT_MF_MAX_ONBOARDING_FRAMES}）",
    )
    parser.add_argument(
        "--onboarding_keyframes",
        "--onboarding-keyframes",
        dest="onboarding_keyframes",
        type=int,
        default=DEFAULT_MF_NUM_KEYFRAMES,
        help=f"model-free NOM 重建关键帧上限（默认 {DEFAULT_MF_NUM_KEYFRAMES}）",
    )
    parser.add_argument(
        "--nom_steps",
        "--nom-steps",
        dest="nom_steps",
        type=int,
        default=DEFAULT_MF_NOM_STEPS,
        help=f"model-free Neural Object Modeling 训练步数（默认 {DEFAULT_MF_NOM_STEPS}）",
    )
    parser.add_argument(
        "--mesh_resolution",
        "--mesh-resolution",
        dest="mesh_resolution",
        type=float,
        default=DEFAULT_MF_MESH_RESOLUTION,
        help=f"model-free 重建网格体素分辨率（米，默认 {DEFAULT_MF_MESH_RESOLUTION}）",
    )
    parser.add_argument(
        "--recon_method",
        "--recon-method",
        dest="recon_method",
        type=str,
        choices=["auto", "2dgs", "tsdf_nvdiffrast", "sam3d", "sam3d_hybrid", "bundlesdf"],
        default="auto",
        help="model-free 3D 重建方法（默认 auto）",
    )
    parser.add_argument(
        "--pose_method",
        "--pose-method",
        dest="pose_method",
        type=str,
        choices=["auto", "vggt", "loftr_icp", "icp_sift"],
        default="auto",
        help="model-free Onboarding 位姿估计方法（默认 auto）",
    )
    parser.add_argument(
        "--allow_single_view",
        "--allow-single-view",
        dest="allow_single_view",
        action="store_true",
        default=False,
        help="允许单帧 (N == 1) model-free 重建",
    )
    save_onb_group = parser.add_mutually_exclusive_group()
    save_onb_group.add_argument(
        "--save_onboarding_data",
        "--save-onboarding-data",
        dest="save_onboarding_data",
        action="store_true",
        default=True,
        help="model-free 重建时持久化原始 onboarding RGB-D 帧与掩码（默认开启）",
    )
    save_onb_group.add_argument(
        "--no_save_onboarding_data",
        "--no-save-onboarding-data",
        dest="save_onboarding_data",
        action="store_false",
        help="model-free 重建时不保存原始 onboarding RGB-D 帧",
    )
    parser.add_argument(
        "--no_gui",
        "--no-gui",
        dest="no_gui",
        action="store_true",
        help="无头模式运行（不启动 PySide6 GUI，适合自动化回放/测试）",
    )

    # 算法超参
    parser.add_argument(
        "--est_refine_iter",
        type=int,
        default=DEFAULT_EST_REFINE_ITER,
        help=f"首帧注册精修迭代次数（默认 {DEFAULT_EST_REFINE_ITER}）",
    )
    parser.add_argument(
        "--track_refine_iter",
        type=int,
        default=DEFAULT_TRACK_REFINE_ITER,
        help=f"逐帧追踪精修迭代次数（默认 {DEFAULT_TRACK_REFINE_ITER}）",
    )
    parser.add_argument("--kf_scale", type=float, default=DEFAULT_KF_SCALE, help="6D 卡尔曼滤波观测噪声尺度")
    parser.add_argument(
        "--conf_threshold",
        type=float,
        default=DEFAULT_CNOS_CONF_THRESHOLD,
        help=f"CNOS 匹配置信度阈值（默认 {DEFAULT_CNOS_CONF_THRESHOLD}）",
    )
    parser.add_argument(
        "--stability_score_thresh",
        type=float,
        default=DEFAULT_CNOS_STABILITY_SCORE_THRESH,
        help=f"SAM 2.1 自动掩码稳定性阈值（默认 {DEFAULT_CNOS_STABILITY_SCORE_THRESH}）",
    )
    parser.add_argument(
        "--template_radius",
        type=float,
        default=DEFAULT_CNOS_MIN_TEMPLATE_RADIUS_M,
        help="CNOS 模板渲染相机半径（米）",
    )
    parser.add_argument(
        "--light_intensity",
        type=float,
        default=DEFAULT_CNOS_LIGHT_INTENSITY,
        help="CNOS 模板渲染光照强度",
    )
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    depth_filter_group = parser.add_mutually_exclusive_group()
    depth_filter_group.add_argument(
        "--enable_depth_filters",
        "--enable-depth-filters",
        dest="enable_depth_filters",
        action="store_true",
        default=DEFAULT_RS_ENABLE_SPATIAL_FILTER,
        help="开启 RealSense 对齐前视差域温和空间滤波（默认开启）",
    )
    depth_filter_group.add_argument(
        "--no_depth_filters",
        "--no-depth-filters",
        dest="enable_depth_filters",
        action="store_false",
        help="关闭 RealSense 深度滤波，使用原始对齐深度",
    )
    parser.add_argument(
        "--enable_kf_smoothing",
        "--enable-kf-smoothing",
        dest="enable_kf_smoothing",
        action="store_true",
        default=False,
        help="开启在线输出位姿的卡尔曼轻度平滑（默认关闭，输出原始观测位姿）",
    )
    parser.add_argument(
        "--no_auto_redetect",
        "--no-auto-redetect",
        dest="enable_auto_redetect",
        action="store_false",
        default=True,
        help="关闭在线连续丢帧时的 Tier-3 CNOS 自动重检恢复",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        default=False,
        help="开启严格确定性模式（关闭 cuDNN benchmark 并固定随机种子）",
    )
    parser.add_argument(
        "--pose_pub",
        "--pose-pub",
        dest="pose_pub",
        type=str,
        default="",
        help="ZeroMQ PUB 6-DoF 实时位姿广播端点，例如 tcp://*:5555（留空不启用）",
    )
    parser.add_argument(
        "--hand_eye",
        "--hand-eye",
        dest="hand_eye",
        type=str,
        default="",
        help="手眼标定 4x4 T_base_cam 矩阵文件路径（.npy/.json/.txt），配合 --pose-pub 同时输出机器人基坐标系位姿",
    )
    return parser


def _resolve_path(path_str: str) -> str:
    if os.path.isabs(path_str):
        return path_str
    return os.path.abspath(os.path.join(REPO_ROOT, path_str))


def parse_prompt_args(
    prompt_bbox: Optional[str],
    prompt_points: Optional[str],
) -> Optional[PromptSpec]:
    """解析 CLI 传入的 `--prompt-bbox` 或 `--prompt-points` 为 `PromptSpec`。"""
    if prompt_bbox and prompt_points:
        raise ValueError("不能同时指定 --prompt-bbox 与 --prompt-points，请只选其一。")

    if prompt_bbox:
        parts = [p.strip() for p in str(prompt_bbox).split(",") if p.strip()]
        if len(parts) != 4:
            raise ValueError(f"--prompt-bbox 格式错误（期望 x1,y1,x2,y2）：{prompt_bbox!r}")
        x1, y1, x2, y2 = (float(v) for v in parts)
        if not (np.isfinite([x1, y1, x2, y2]).all() and x1 < x2 and y1 < y2):
            raise ValueError(f"--prompt-bbox 坐标无效（需满足 x1<x2 且 y1<y2）：{prompt_bbox!r}")
        return PromptSpec(mode="bbox", bbox_xyxy=(x1, y1, x2, y2))

    if prompt_points:
        items = [seg.strip() for seg in str(prompt_points).split(";") if seg.strip()]
        if not items:
            raise ValueError(f"--prompt-points 不能为空：{prompt_points!r}")
        coords = []
        labels = []
        for item in items:
            cols = [c.strip() for c in item.split(",")]
            if len(cols) != 3:
                raise ValueError(
                    f"--prompt-points 项格式错误（期望 x,y,label）：{item!r}"
                )
            x, y = float(cols[0]), float(cols[1])
            if not (np.isfinite(x) and np.isfinite(y)):
                raise ValueError(f"--prompt-points 坐标必须为有限数值：{item!r}")
            lbl = int(cols[2])
            if lbl not in (0, 1):
                raise ValueError(f"--prompt-points label 必须为 0 或 1，收到 {lbl}")
            coords.append([x, y])
            labels.append(lbl)
        if not any(lbl == 1 for lbl in labels):
            raise ValueError("--prompt-points 必须包含至少一个前景点 (label=1)")
        return PromptSpec(
            mode="points",
            points_xy=np.asarray(coords, dtype=np.float32),
            point_labels=np.asarray(labels, dtype=np.int32),
        )

    return None


def _wait_backend(pred, timeout_s: float = 120.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.03)
    return bool(pred())


def _run_headless(
    backend: OnlinePoseBackend,
    args: argparse.Namespace,
    prompt_spec: Optional[PromptSpec],
) -> int:
    if args.mode == "model-free" and prompt_spec is None:
        logging.error("无头 model-free 模式必须提供 --prompt-bbox 或 --prompt-points")
        return 1
    if args.mode != "model-free":
        has_single = bool((getattr(args, "object", "") or "").strip())
        has_multi = bool((getattr(args, "objects", "") or "").strip())
        if not has_single and not has_multi:
            logging.error("无头 model-based 模式必须提供 --object 或 --objects")
            return 1

    errors = []
    orig_err = backend._on_error

    def _on_err(msg: str) -> None:
        errors.append(msg)
        if orig_err:
            orig_err(msg)

    backend._on_error = _on_err
    try:
        try:
            backend.start()
        except Exception as exc:
            logging.error(f"启动在线后端失败：{exc}")
            return 1
        if not _wait_backend(
            lambda: (
                backend.state == OnlineState.IDLE
                or backend.state == OnlineState.ERROR
                or not backend.is_running()
                or bool(errors)
            ),
            timeout_s=15.0,
        ) or backend.state != OnlineState.IDLE or not backend.is_running() or bool(errors):
            logging.error(
                f"后端未能进入 IDLE 状态：running={backend.is_running()}, "
                f"state={backend.state}, errors={errors}"
            )
            return 1

        if args.mode == "model-free":
            backend.segment_prompt(prompt_spec)
            if not _wait_backend(
                lambda: (
                    backend.state == OnlineState.SEGMENTED
                    or backend.state == OnlineState.ERROR
                    or not backend.is_running()
                    or bool(errors)
                ),
                timeout_s=60.0,
            ) or backend.state != OnlineState.SEGMENTED or not backend.is_running() or bool(errors):
                logging.error(
                    f"SAM2 Prompt 分割失败：running={backend.is_running()}, "
                    f"state={backend.state}, errors={errors}"
                )
                return 1

            cfg_obj = getattr(backend, "config", None)
            recon_method = getattr(
                args,
                "recon_method",
                getattr(cfg_obj, "recon_method", "auto"),
            )
            allow_single_view = bool(
                getattr(args, "allow_single_view", False)
                or getattr(cfg_obj, "allow_single_view", False)
            )
            single_view_ok = (recon_method == "sam3d") or allow_single_view
            min_req_frames = 1 if single_view_ok else 2

            if isinstance(backend.source, OfflineReplaySource) and backend.source.total_frames < min_req_frames:
                logging.error(
                    f"无头 model-free 模式至少需要 {min_req_frames} 帧进行 Onboarding，当前回放源仅有 "
                    f"{backend.source.total_frames} 帧"
                )
                return 1

            backend.start_onboarding()
            if isinstance(backend.source, OfflineReplaySource):
                if single_view_ok and (
                    backend.source.total_frames == 1 or int(args.onboarding_frames) == 1
                ):
                    n_collect = 0
                else:
                    n_collect = min(
                        max(2, int(args.onboarding_frames)),
                        backend.source.total_frames,
                    ) - 1
                for _ in range(n_collect):
                    if (
                        not backend.is_running()
                        or backend.state == OnlineState.ERROR
                        or errors
                    ):
                        logging.error(
                            f"无头 Onboarding 采样提前终止：running={backend.is_running()}, "
                            f"state={backend.state}, errors={errors}"
                        )
                        return 1
                    backend.step_replay()
                    time.sleep(0.03)
                    backend.collect_onboarding_frame()
            else:
                target = (
                    1
                    if single_view_ok and int(args.onboarding_frames) == 1
                    else max(2, int(args.onboarding_frames))
                )
                onboard_deadline = time.monotonic() + max(30.0, float(target) * 2.0)
                while backend.get_telemetry().onboarding_count < target:
                    if (
                        not backend.is_running()
                        or backend.state == OnlineState.ERROR
                        or errors
                        or time.monotonic() >= onboard_deadline
                    ):
                        logging.error(
                            f"无头 Onboarding 采样中断或超时：count={backend.get_telemetry().onboarding_count}/{target}, "
                            f"running={backend.is_running()}, state={backend.state}, errors={errors}"
                        )
                        return 1
                    backend.collect_onboarding_frame(wait_new=True, timeout_s=1.0)

            try:
                fin_fn = backend.finish_onboarding_and_reconstruct
                fin_kwargs = {}
                try:
                    sig = inspect.signature(fin_fn)
                    if "auto_track" in sig.parameters or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                    ):
                        fin_kwargs["auto_track"] = True
                except (TypeError, ValueError):
                    pass
                fin_fn(**fin_kwargs)
            except (ValueError, RuntimeError) as e:
                logging.error(f"触发 Onboarding 重建失败：{e}")
                return 1
            if not _wait_backend(
                lambda: (
                    backend.state == OnlineState.TRACKING
                    or backend.state == OnlineState.ERROR
                    or not backend.is_running()
                    or bool(errors)
                ),
                timeout_s=300.0,
            ) or backend.state != OnlineState.TRACKING or not backend.is_running() or bool(errors):
                logging.error(
                    f"Onboarding 重建/注册失败：running={backend.is_running()}, "
                    f"state={backend.state}, errors={errors}"
                )
                return 1
        else:
            multi_list = [x.strip() for x in (getattr(args, "objects", "") or "").split(",") if x.strip()]
            if len(multi_list) > 1 and hasattr(backend, "load_objects"):
                backend.load_objects(multi_list)
            else:
                target_single = multi_list[0] if multi_list else args.object
                backend.load_object(target_single)
            if not _wait_backend(
                lambda: (
                    backend.state == OnlineState.READY
                    or backend.state == OnlineState.ERROR
                    or not backend.is_running()
                    or bool(errors)
                ),
                timeout_s=180.0,
            ) or backend.state != OnlineState.READY or not backend.is_running() or bool(errors):
                logging.error(
                    f"加载物体失败：running={backend.is_running()}, "
                    f"state={backend.state}, errors={errors}"
                )
                return 1
            backend.request_segment(auto_track=True)
            if not _wait_backend(
                lambda: (
                    backend.state == OnlineState.TRACKING
                    or backend.state == OnlineState.ERROR
                    or not backend.is_running()
                    or bool(errors)
                ),
                timeout_s=120.0,
            ) or backend.state != OnlineState.TRACKING or not backend.is_running() or bool(errors):
                logging.error(
                    f"分割/注册失败：running={backend.is_running()}, "
                    f"state={backend.state}, errors={errors}"
                )
                return 1

        # 追踪剩余帧
        replay_aborted = False
        if isinstance(backend.source, OfflineReplaySource):
            cur_idx = backend.get_telemetry().frame_index
            remain = max(0, backend.source.total_frames - 1 - cur_idx)
            track_deadline = time.monotonic() + max(60.0, float(remain) * 5.0)
            while backend.get_telemetry().frame_index < backend.source.total_frames - 1:
                if (
                    not backend.is_running()
                    or backend.state == OnlineState.ERROR
                    or errors
                    or time.monotonic() >= track_deadline
                ):
                    logging.error(
                        f"无头回放追踪提前终止：running={backend.is_running()}, "
                        f"state={backend.state}, errors={errors}"
                    )
                    replay_aborted = True
                    break
                prev_idx = backend.get_telemetry().frame_index
                backend.step_replay()
                if not _wait_backend(
                    lambda: (
                        backend.get_telemetry().frame_index != prev_idx
                        or not backend.is_running()
                        or backend.state == OnlineState.ERROR
                        or bool(errors)
                    ),
                    timeout_s=10.0,
                ):
                    logging.error("无头回放等待下一帧超时，提前结束追踪")
                    replay_aborted = True
                    break
                if (
                    not backend.is_running()
                    or backend.state == OnlineState.ERROR
                    or errors
                ):
                    logging.error(
                        f"无头回放追踪提前终止：running={backend.is_running()}, "
                        f"state={backend.state}, errors={errors}"
                    )
                    replay_aborted = True
                    break
                time.sleep(0.05)
        else:
            time.sleep(1.0)
        return (
            0
            if (
                not replay_aborted
                and not errors
                and backend.state != OnlineState.ERROR
                and backend.is_running()
            )
            else 1
        )
    finally:
        backend.stop(wait=True)


def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    if getattr(args, "sam2_variant", ""):
        os.environ["PP_SAM2_VARIANT"] = str(args.sam2_variant).strip()
    if getattr(args, "no_compile", False):
        os.environ["PP_TORCH_COMPILE"] = "0"
    multi_objects_cli = [x.strip() for x in (getattr(args, "objects", "") or "").split(",") if x.strip()]
    if not (args.object or "").strip() and multi_objects_cli:
        args.object = multi_objects_cli[0]
    try:
        prompt_spec = parse_prompt_args(args.prompt_bbox, args.prompt_points)
    except ValueError as e:
        logging.error(f"Prompt 参数无效：{e}")
        return 1

    if args.no_gui:
        if args.mode == "model-free" and prompt_spec is None:
            logging.error("无头 model-free 模式必须提供 --prompt-bbox 或 --prompt-points")
            return 1
        if args.mode != "model-free" and not (args.object or "").strip() and not multi_objects_cli:
            logging.error("无头 model-based 模式必须提供 --object 或 --objects")
            return 1

    config = OnlineConfig(
        objects_dir=_resolve_path(args.objects_dir),
        cache_dir=_resolve_path(args.cache_dir),
        est_refine_iter=args.est_refine_iter,
        track_refine_iter=args.track_refine_iter,
        kf_scale=args.kf_scale,
        conf_threshold=args.conf_threshold,
        stability_score_thresh=args.stability_score_thresh,
        template_radius=args.template_radius,
        light_intensity=args.light_intensity,
        seed=args.seed,
        auto_resume_replay_on_track=not args.no_gui,
        enable_kf_smoothing=args.enable_kf_smoothing,
        enable_auto_redetect=args.enable_auto_redetect,
        mode=args.mode,
        onboarding_max_frames=args.onboarding_frames,
        onboarding_num_keyframes=args.onboarding_keyframes,
        nom_steps=args.nom_steps,
        mesh_resolution=args.mesh_resolution,
        recon_method=args.recon_method,
        pose_method=args.pose_method,
        save_onboarding_data=args.save_onboarding_data,
        allow_single_view=args.allow_single_view,
        deterministic=args.deterministic,
        pose_pub_endpoint=(getattr(args, "pose_pub", "") or "").strip(),
        hand_eye_path=(
            _resolve_path(args.hand_eye)
            if (getattr(args, "hand_eye", "") or "").strip()
            else ""
        ),
    )
    try:
        config.validate()
    except ValueError as e:
        logging.error(f"运行参数校验失败：{e}")
        return 1

    try:
        if args.replay:
            replay_dir = _resolve_path(args.replay)
            start_paused = bool(args.start_paused or args.no_gui)
            source = OfflineReplaySource(
                sequence_dir=replay_dir,
                fps=args.fps,
                loop=not args.no_gui,
                realtime_pace=not args.no_gui,
                start_paused=start_paused,
            )
        else:
            source = RealSenseSource(
                width=args.width,
                height=args.height,
                fps=int(round(args.fps)),
                hardware_reset=args.hardware_reset,
                enable_depth_filters=args.enable_depth_filters,
            )
    except (ValueError, OverflowError, RuntimeError) as exc:
        logging.error(f"初始化帧源失败：{exc}")
        return 1

    backend = OnlinePoseBackend(source=source, config=config)

    if args.no_gui:
        return _run_headless(backend, args, prompt_spec)

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    try:
        import numpy as _np  # noqa: F401
        import cv2 as _cv2  # noqa: F401
    except Exception:
        pass

    try:
        import PySide6
        from PySide6.QtWidgets import QApplication
    except ImportError as e:
        raise SystemExit("缺少 PySide6：pip install PySide6==6.11.3") from e

    if str(getattr(PySide6, "__version__", "")).startswith("6.12.") and sys.version_info < (3, 12):
        logging.warning(
            "检测到 PySide6 %s 在 Python <3.12 下存在已知 Qt Py_None 引用计数与原生 Signal 退化"
            "（已启用运行时防护），建议生产环境锁定 PySide6==6.11.3。",
            PySide6.__version__,
        )

    from online.gui import OnlineMainWindow

    app = QApplication.instance() or QApplication(sys.argv)
    win = OnlineMainWindow(
        backend=backend,
        initial_object=args.object,
        initial_objects=multi_objects_cli,
        auto_init=args.auto_init,
        initial_mode=args.mode,
        initial_prompt=prompt_spec,
    )
    try:
        win.show()
        return int(app.exec())
    finally:
        backend.stop(wait=True)


if __name__ == "__main__":
    raise SystemExit(main())
