import argparse
import logging
import os
import sys
import time

try:
    import pyrealsense2 as rs
except ImportError as e:
    raise SystemExit("缺少 pyrealsense2：pip install pyrealsense2==2.53.1.4623") from e
import cv2
import numpy as np


def capture_realsense(
        output_root: str,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        show_vis: bool = True,
        max_frames: int = 0,
        warmup_frames: int = 15,
) -> int:
    """采集对齐的 RealSense RGB-D 帧并保存 cam_K.txt 与 depth_scale.txt，返回保存帧数。"""
    if width <= 0 or height <= 0 or fps <= 0:
        raise ValueError(f"分辨率与帧率必须为正数，收到 {width}x{height}@{fps}")
    if max_frames < 0 or warmup_frames < 0:
        raise ValueError(f"max_frames({max_frames}) 与 warmup_frames({warmup_frames}) 不能为负")

    if show_vis and sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        logging.warning("未检测到 DISPLAY，自动关闭 cv2 窗口（等价于 --no_vis）")
        show_vis = False

    rgb_dir = os.path.join(output_root, "rgb")
    depth_dir = os.path.join(output_root, "depth")
    mask_dir = os.path.join(output_root, "masks")
    cam_k_file = os.path.join(output_root, "cam_K.txt")
    depth_scale_file = os.path.join(output_root, "depth_scale.txt")

    if os.path.isdir(rgb_dir) and os.listdir(rgb_dir):
        raise SystemExit(f"{rgb_dir} 已有 {len(os.listdir(rgb_dir))} 帧；换一个 --obj_path/--output_dir 或先清空，避免新旧帧混在一起")

    # 先检查已连接的 RealSense 设备，避免无相机时提前建出空目录
    ctx = rs.context()
    devices = ctx.query_devices()
    if len(devices) == 0:
        raise RuntimeError("未检测到已连接的 Intel RealSense 设备")

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)

    started = False
    frame_count = 0
    try:
        profile = pipeline.start(config)
        started = True

        os.makedirs(rgb_dir, exist_ok=True)
        os.makedirs(depth_dir, exist_ok=True)
        os.makedirs(mask_dir, exist_ok=True)

        # depth scale
        depth_sensor = profile.get_device().first_depth_sensor()
        depth_scale = depth_sensor.get_depth_scale()

        with open(depth_scale_file, 'w') as f:
            f.write(str(depth_scale))
        print(f"Depth scale ({depth_scale}) saved to: {depth_scale_file}")

        # colour intrinsics
        color_profile = rs.video_stream_profile(profile.get_stream(rs.stream.color))
        color_intrinsics = color_profile.get_intrinsics()

        K_matrix = np.array([
            [color_intrinsics.fx, 0, color_intrinsics.ppx],
            [0, color_intrinsics.fy, color_intrinsics.ppy],
            [0, 0, 1]
        ], dtype=np.float64)

        # save intrinsic matrix
        with open(cam_k_file, 'w') as f:
            f.write(f"{K_matrix[0,0]:.8f} {K_matrix[0,1]:.8f} {K_matrix[0,2]:.8f}\n")
            f.write(f"{K_matrix[1,0]:.8f} {K_matrix[1,1]:.8f} {K_matrix[1,2]:.8f}\n")
            f.write(f"{K_matrix[2,0]:.8f} {K_matrix[2,1]:.8f} {K_matrix[2,2]:.8f}")
        print(f"Camera K matrix saved to: {cam_k_file}")

        # align depth to colour
        align = rs.align(rs.stream.color)

        # 无头模式跳过交互按键：先丢弃若干预热帧让自动曝光稳定，随后自动开始录制
        recording = not show_vis
        warmed = 0

        while True:
            frames = pipeline.wait_for_frames()
            aligned_frames = align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()

            if not depth_frame or not color_frame:
                continue

            if not show_vis and warmed < warmup_frames:
                warmed += 1
                continue

            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())

            if show_vis:
                depth_colormap = cv2.applyColorMap(
                    cv2.convertScaleAbs(depth_image, alpha=0.03),
                    cv2.COLORMAP_JET,
                )
                display_color = color_image.copy()
                status_text = "Recording" if recording else "Not Recording"
                status_color = (0, 0, 255) if recording else (0, 255, 0)
                cv2.putText(display_color, f"Status: {status_text}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
                cv2.putText(display_color, f"Frame: {frame_count}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

                cv2.imshow('RGB Image (Press SPACE to record, Q to quit)', display_color)
                cv2.imshow('Depth Image', depth_colormap)

                key = cv2.waitKey(1) & 0xFF
                if key == ord(' '):
                    recording = not recording
                    print(f"Recording {'started' if recording else 'stopped'}")
                    time.sleep(0.3)
                elif key == ord('q'):
                    break

            if recording:
                rgb_filename = os.path.join(rgb_dir, f"{frame_count:06d}.png")
                depth_filename = os.path.join(depth_dir, f"{frame_count:06d}.png")

                if not cv2.imwrite(rgb_filename, color_image):
                    raise RuntimeError(f"保存 RGB 图像失败：{rgb_filename}")
                if not cv2.imwrite(depth_filename, depth_image):
                    raise RuntimeError(f"保存深度图像失败：{depth_filename}")

                print(f"Saved frame {frame_count}")
                frame_count += 1
                if max_frames > 0 and frame_count >= max_frames:
                    break
    except KeyboardInterrupt:
        print("Capture interrupted by user")
    finally:
        if started:
            pipeline.stop()
        if show_vis:
            cv2.destroyAllWindows()
        print("Program ended")

    return frame_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Intel RealSense RGB-D 采集工具")
    parser.add_argument("--obj_path", type=str, default=None, help="offline/ 下的物体目录名")
    parser.add_argument("--output_dir", type=str, default=None, help="自定义输出目录（覆盖 offline/<obj_path>）")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--no_vis", action="store_true", help="无头模式（不弹窗，自动预热后录制）")
    parser.add_argument("--max_frames", type=int, default=0, help="最多采集帧数，0 表示不限")
    parser.add_argument("--warmup_frames", type=int, default=15, help="无头模式自动曝光预热帧数")
    args = parser.parse_args()

    if not args.output_dir and not args.obj_path:
        parser.error("必须提供 --obj_path 或 --output_dir")

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    output_root = os.path.abspath(args.output_dir) if args.output_dir else os.path.join(project_root, "offline", args.obj_path)

    capture_realsense(
        output_root=output_root,
        width=args.width,
        height=args.height,
        fps=args.fps,
        show_vis=not args.no_vis,
        max_frames=args.max_frames,
        warmup_frames=args.warmup_frames,
    )
