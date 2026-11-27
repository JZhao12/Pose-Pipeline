import argparse
import os

import cv2


def images_to_video(image_folder: str, output_video_path: str, fps: int = 30) -> str:
    """将 image_folder 下排序后的 PNG 序列合成为 MP4 视频。"""
    if fps <= 0:
        raise ValueError(f"fps 必须 > 0，收到 {fps}")
    if not os.path.isdir(image_folder):
        raise FileNotFoundError(f"图片目录不存在：{image_folder}")

    images = sorted(f for f in os.listdir(image_folder) if f.lower().endswith(".png"))
    if not images:
        raise FileNotFoundError(f"目录下没有 PNG 图片：{image_folder}")

    first_path = os.path.join(image_folder, images[0])
    first_frame = cv2.imread(first_path)
    if first_frame is None:
        raise RuntimeError(f"首帧读取失败：{first_path}")
    height, width = first_frame.shape[:2]

    os.makedirs(os.path.dirname(os.path.abspath(output_video_path)), exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    if not video.isOpened():
        video.release()
        raise RuntimeError(f"无法创建视频 {output_video_path}（缺少 mp4v 编码器或参数无效）")

    try:
        for image in images:
            frame_path = os.path.join(image_folder, image)
            frame = cv2.imread(frame_path)
            if frame is None:
                raise RuntimeError(f"读取失败：{frame_path}")
            if frame.shape[:2] != (height, width):
                raise RuntimeError(f"{image} 尺寸 {frame.shape[1]}x{frame.shape[0]} 与首帧 {width}x{height} 不一致")
            video.write(frame)
    finally:
        video.release()

    return output_video_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--testcase", type=str, required=True, help="path to object")
    parser.add_argument("--fps", type=int, default=30, help="output video frame rate")
    args = parser.parse_args()

    # 设置图片文件夹路径（相对项目根目录，不依赖当前工作目录）
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    image_folder = os.path.join(project_root, "results", args.testcase, "pose_visualization")
    output_video_path = os.path.join(project_root, "results", args.testcase, "pose_vis.mp4")

    saved_path = images_to_video(image_folder, output_video_path, fps=args.fps)
    print("视频保存成功：", saved_path)
