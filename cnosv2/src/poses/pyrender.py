import os
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import pyrender
import trimesh
from PIL import Image
import os.path as osp
from tqdm import tqdm
import argparse
from src.utils.trimesh_utils import as_mesh
from src.utils.trimesh_utils import get_obj_diameter


def _write_rgba_png(path: str, rgba_u8: np.ndarray) -> None:
    if rgba_u8.ndim == 3 and rgba_u8.shape[2] == 4:
        ok = cv2.imwrite(path, cv2.cvtColor(rgba_u8, cv2.COLOR_RGBA2BGRA))
    elif rgba_u8.ndim == 3 and rgba_u8.shape[2] == 3:
        ok = cv2.imwrite(path, cv2.cvtColor(rgba_u8, cv2.COLOR_RGB2BGR))
    else:
        ok = cv2.imwrite(path, rgba_u8)
    if not ok:
        Image.fromarray(rgba_u8).save(path)


def render(
    mesh,
    output_dir,
    obj_poses,
    img_size,
    intrinsic,
    light_itensity=0.6,
    is_tless=False,
    re_center_transform=np.eye(4),
    return_images=False,
    save_to_disk=True,
):
    # camera pose is fixed as np.eye(4)
    cam_pose = np.eye(4)
    # convert openCV camera
    cam_pose[1, 1] = -1
    cam_pose[2, 2] = -1
    # create scene config — 消除原 light_itensity!=0.6 时环境光从 0.02 跳变至 1.0 的 50× 悬崖，
    # 采用均衡的环境光 + 同轴主聚光 + 偏轴柔光补灯，兼顾无纹理/高光/重建模型的明暗立体感
    ambient_val = float(np.clip(0.35 * max(float(light_itensity), 0.2), 0.20, 0.45))
    ambient_light = np.array([ambient_val, ambient_val, ambient_val, 1.0])
    scene = pyrender.Scene(
        bg_color=np.array([0.0, 0.0, 0.0, 0.0]), ambient_light=ambient_light
    )
    light = pyrender.SpotLight(
        color=np.ones(3),
        intensity=float(light_itensity) * 1.2,
        innerConeAngle=np.pi / 8.0,
        outerConeAngle=np.pi / 3.0,
    )
    scene.add(light, pose=cam_pose)
    # 添加柔和偏轴方向补光，避免同轴高光过曝或背面纯黑
    fill_pose = cam_pose.copy()
    ang = np.deg2rad(35.0)
    rot_fill = np.array([
        [np.cos(ang), 0.0, np.sin(ang)],
        [0.0, 1.0, 0.0],
        [-np.sin(ang), 0.0, np.cos(ang)],
    ], dtype=np.float64)
    fill_pose[:3, :3] = fill_pose[:3, :3] @ rot_fill
    fill_light = pyrender.DirectionalLight(color=np.ones(3), intensity=float(light_itensity) * 0.8)
    scene.add(fill_light, pose=fill_pose)

    # create camera and render engine
    fx, fy, cx, cy = intrinsic[0][0], intrinsic[1][1], intrinsic[0][2], intrinsic[1][2]
    camera = pyrender.IntrinsicsCamera(
        fx=fx, fy=fy, cx=cx, cy=cy, znear=0.05, zfar=100000
    )
    scene.add(camera, pose=cam_pose)
    do_save = bool(save_to_disk) and output_dir is not None
    if do_save:
        os.makedirs(output_dir, exist_ok=True)
    rendered_images = [] if return_images else None
    render_engine = pyrender.OffscreenRenderer(img_size[1], img_size[0])
    writer_pool = None
    write_futures = []
    render_failed = False
    try:
        if do_save:
            writer_pool = ThreadPoolExecutor(max_workers=4)
        cad_node = scene.add(mesh, pose=np.eye(4), name="cad")
        for idx_frame in range(obj_poses.shape[0]):
            scene.set_pose(cad_node, obj_poses[idx_frame] @ re_center_transform)
            rgb, depth = render_engine.render(scene, pyrender.constants.RenderFlags.RGBA)
            rgba_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
            if rendered_images is not None:
                rendered_images.append(rgba_u8)
            if writer_pool is not None:
                out_path = osp.join(output_dir, f"{idx_frame:06d}.png")
                write_futures.append(writer_pool.submit(_write_rgba_png, out_path, rgba_u8))
    except BaseException:
        render_failed = True
        raise
    finally:
        delete_failed = False
        try:
            render_engine.delete()
        except BaseException:
            delete_failed = True
            raise
        finally:
            if writer_pool is not None:
                first_write_exc = None
                try:
                    for fut in write_futures:
                        try:
                            fut.result()
                        except BaseException as exc:
                            if first_write_exc is None:
                                first_write_exc = exc
                finally:
                    writer_pool.shutdown(wait=True)
                if not render_failed and not delete_failed and first_write_exc is not None:
                    raise first_write_exc
    if return_images:
        return rendered_images


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cad_path", nargs="?", help="Path to the model file")
    parser.add_argument("obj_pose", nargs="?", help="Path to the model file")
    parser.add_argument(
        "output_dir", nargs="?", help="Path to where the final files will be saved"
    )
    parser.add_argument("gpus_devices", nargs="?", help="GPU devices")
    parser.add_argument("disable_output", nargs="?", help="Disable output of blender")
    parser.add_argument("light_itensity", nargs="?", type=float, default=0.6, help="Light itensity")
    parser.add_argument("radius", nargs="?", type=float, default=1, help="Distance from camera to object")
    args = parser.parse_args()
    print(args)
    is_hot3d = "hot3d" in args.output_dir
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus_devices
    poses = np.load(args.obj_pose)
    # we can increase high energy for lightning but it's simpler to change just scale of the object to meter
    # poses[:, :3, :3] = poses[:, :3, :3] / 1000.0
    poses[:, :3, 3] = poses[:, :3, 3] / 1000.0
    if args.radius != 1:
        poses[:, :3, 3] = poses[:, :3, 3] * args.radius
    if "tless" in args.output_dir:
        intrinsic = np.asarray(
            [1075.65091572, 0.0, 360, 0.0, 1073.90347929, 270, 0.0, 0.0, 1.0]
        ).reshape(3, 3)
        img_size = [540, 720]
        is_tless = True
    else:
        intrinsic = np.array(
            [[572.4114, 0.0, 325.2611], [0.0, 573.57043, 242.04899], [0.0, 0.0, 1.0]]
        )
        img_size = [480, 640]
        is_tless = False

    # load mesh and convert mm -> m BEFORE computing re-center transform
    mesh = trimesh.load_mesh(args.cad_path)

    diameter = get_obj_diameter(args.cad_path)
    if not is_hot3d and diameter > 10.0:  # object is in mm
        mesh.apply_scale(0.001)

    # re-center objects at the origin (in meter units after scaling)
    re_center_transform = np.eye(4)
    re_center_transform[:3, 3] = -mesh.bounding_box.centroid
    print(f"Object center at {mesh.bounding_box.centroid}")

    if is_tless:
        # setting uniform colors for mesh
        color = 0.4
        mesh.visual.face_colors = np.ones((len(mesh.faces), 3)) * color
        mesh.visual.vertex_colors = np.ones((len(mesh.vertices), 3)) * color
        mesh = pyrender.Mesh.from_trimesh(mesh, smooth=False)
    elif is_hot3d:
        mesh = pyrender.Mesh.from_trimesh(list(mesh.geometry.values())[0])
        if "obj_000023" not in args.cad_path:
            ## Rescale mesh vertices to be as same unit as the other dataset values
            ## obj_000023 is skipped as its already in meters.
            geometry = mesh.primitives[0].positions
            mesh.primitives[0].positions = geometry * 0.001
            re_center_transform[:3, 3] *= 0.001
    else:
        mesh = pyrender.Mesh.from_trimesh(as_mesh(mesh))
    os.makedirs(args.output_dir, exist_ok=True)
    render(
        output_dir=args.output_dir,
        mesh=mesh,
        obj_poses=poses,
        intrinsic=intrinsic,
        img_size=img_size,
        light_itensity=args.light_itensity,
        re_center_transform=re_center_transform,
    )
