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
import logging
import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from online.assets import DEFAULT_CACHE_DIR, DEFAULT_OBJECTS_DIR  # noqa: E402
from online.backend import OnlineConfig, OnlinePoseBackend  # noqa: E402
from online.camera import OfflineReplaySource, RealSenseSource  # noqa: E402


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pose-Pipeline 单物体在线 6-DoF 位姿估计与追踪 (PySide6 GUI)"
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
    parser.add_argument("--object", type=str, default="", help="启动时预选物体名")
    parser.add_argument(
        "--auto_init",
        action="store_true",
        help="配合 --object 使用：启动 GUI 后自动执行 Initialise",
    )

    # 算法超参
    parser.add_argument("--est_refine_iter", type=int, default=10, help="首帧注册精修迭代次数")
    parser.add_argument("--track_refine_iter", type=int, default=3, help="逐帧追踪精修迭代次数")
    parser.add_argument("--kf_scale", type=float, default=0.05, help="6D 卡尔曼滤波观测噪声尺度")
    parser.add_argument("--conf_threshold", type=float, default=0.50, help="CNOS 匹配置信度阈值")
    parser.add_argument(
        "--stability_score_thresh",
        type=float,
        default=0.80,
        help="SAM 2.1 自动掩码稳定性阈值",
    )
    parser.add_argument("--template_radius", type=float, default=0.40, help="CNOS 模板渲染相机半径（米）")
    parser.add_argument("--light_intensity", type=float, default=1.0, help="CNOS 模板渲染光照强度")
    parser.add_argument("--seed", type=int, default=0, help="随机种子")
    return parser


def _resolve_path(path_str: str) -> str:
    if os.path.isabs(path_str):
        return path_str
    return os.path.abspath(os.path.join(REPO_ROOT, path_str))


def main(argv=None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    args = build_arg_parser().parse_args(argv)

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
    )
    config.validate()

    if args.replay:
        replay_dir = _resolve_path(args.replay)
        source = OfflineReplaySource(
            sequence_dir=replay_dir,
            fps=args.fps,
            loop=True,
            realtime_pace=True,
            start_paused=args.start_paused,
        )
    else:
        source = RealSenseSource(
            width=args.width,
            height=args.height,
            fps=int(round(args.fps)),
            hardware_reset=args.hardware_reset,
        )

    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as e:
        raise SystemExit("缺少 PySide6：pip install PySide6") from e

    from online.gui import OnlineMainWindow

    app = QApplication(sys.argv)
    backend = OnlinePoseBackend(source=source, config=config)
    win = OnlineMainWindow(
        backend=backend,
        initial_object=args.object,
        auto_init=args.auto_init,
    )
    win.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
