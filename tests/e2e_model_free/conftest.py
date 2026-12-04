"""Shared fixtures, sandboxes, and opaque-box geometric verifier for Model-Free E2E tests.

Design invariants:
- Never import M1-M4 newly added modules (e.g. ``model_free``) at module top level so
  ``pytest --collect-only`` always succeeds cleanly while milestones run in parallel.
- Never stage CAD GT (``mesh/mesh.obj``, ``datasets/ycbv/models/``) into model-free
  test sandboxes or pass CAD GT to ``verify_model_free_geometry``.
- Never mutate ``results/``, ``offline/``, ``datasets/``, or ``cache/`` in the repo.
- Never register or use unknown ``@pytest.mark.*`` markers (zero warnings).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

TESTS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
ROOT = os.path.abspath(os.path.join(TESTS_DIR, ".."))
SRC_DIR = os.path.join(ROOT, "src")
for _p in (SRC_DIR, TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from e2e_helpers import (  # noqa: E402
    DEFAULT_K,
    GPU_SKIP,
    OFFLINE_DIR,
    YCBV_DIR,
    make_pose,
    pose_diff,
    run_cli,
    run_python_code,
)

ASSETS_DIR = os.path.join(ROOT, "assets")
SAM2_CKPT = os.path.join(
    ROOT, "cnosv2", "sam2_repo", "checkpoints", "sam2.1_hiera_large.pt"
)
SAM2_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"


def has_realsense() -> bool:
    try:
        import pyrealsense2 as rs

        return len(rs.context().query_devices()) > 0
    except Exception:
        return False


REALSENSE_SKIP = pytest.mark.skipif(
    not has_realsense(),
    reason="No connected Intel RealSense device",
)

# Ground-truth-free 2D prompts & camera metadata measured on frame 0 of each sequence.
OFFLINE_PROMPTS: dict[str, dict[str, Any]] = {
    "teabox_D435": {
        "bbox_xyxy": (180, 267, 299, 451),
        "fg_point": (240, 359),
        "bg_points": [(160, 247), (319, 471)],
        "depth_scale": 0.0010000000474974513,
        "height": 480,
        "width": 640,
    },
    "medbox_D435": {
        "bbox_xyxy": (134, 266, 210, 405),
        "fg_point": (172, 334),
        "bg_points": [(114, 246), (230, 425)],
        "depth_scale": 0.0010000000474974513,
        "height": 480,
        "width": 640,
    },
    "ball_D435": {
        "bbox_xyxy": (33, 289, 184, 370),
        "fg_point": (108, 328),
        "bg_points": [(13, 269), (204, 390)],
        "depth_scale": 0.0010000000474974513,
        "height": 480,
        "width": 640,
    },
    "teabox_L515": {
        "bbox_xyxy": (89, 156, 188, 369),
        "fg_point": (137, 294),
        "bg_points": [(69, 136), (208, 389)],
        "depth_scale": 0.0002500000118743628,
        "height": 480,
        "width": 640,
    },
    "medbox_L515": {
        "bbox_xyxy": (26, 363, 183, 428),
        "fg_point": (106, 394),
        "bg_points": [(6, 343), (203, 448)],
        "depth_scale": 0.0002500000118743628,
        "height": 480,
        "width": 640,
    },
    "ball_L515": {
        "bbox_xyxy": (85, 165, 235, 290),
        "fg_point": (162, 214),
        "bg_points": [(65, 145), (255, 310)],
        "depth_scale": 0.0002500000118743628,
        "height": 480,
        "width": 640,
    },
    "ycbv_000048_obj0": {
        "bbox_xyxy": (206, 128, 338, 320),
        "fg_point": (272, 224),
        "bg_points": [(180, 110), (360, 340)],
        "depth_scale": 1e-4,
        "height": 480,
        "width": 640,
    },
}


def xywh_to_xyxy(bbox_xywh: Sequence[float]) -> tuple[float, float, float, float]:
    x, y, w, h = [float(v) for v in bbox_xywh]
    return (x, y, x + w, y + h)


def xyxy_to_xywh(bbox_xyxy: Sequence[float]) -> list[int]:
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    return [int(round(x1)), int(round(y1)), int(round(x2 - x1)), int(round(y2 - y1))]


def mask_to_tight_xyxy(mask: np.ndarray) -> np.ndarray | None:
    ys, xs = np.where(np.asarray(mask) > 0)
    if xs.size == 0:
        return None
    return np.array(
        [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)],
        dtype=np.float64,
    )


def compute_mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    a = np.asarray(mask_a) > 0
    b = np.asarray(mask_b) > 0
    union = int(np.logical_or(a, b).sum())
    if union == 0:
        return 0.0
    return float(np.logical_and(a, b).sum()) / float(union)


def compute_bbox_iou(box_a_xyxy: Sequence[float], box_b_xyxy: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a_xyxy]
    bx1, by1, bx2, by2 = [float(v) for v in box_b_xyxy]
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def choose_cli_flag(help_text: str, *candidates: str) -> str:
    """Return the first CLI flag present in ``help_text``, failing if none exist."""
    for flag in candidates:
        if flag in help_text:
            return flag
    raise AssertionError(
        f"None of CLI flags {candidates!r} found in --help output:\n{help_text}"
    )


def get_cli_help(script_rel_path: str, timeout: int = 30) -> str:
    proc = run_cli(
        [os.path.join(ROOT, script_rel_path), "--help"],
        cwd=ROOT,
        extra_env={"PYOPENGL_PLATFORM": "egl"},
        timeout=timeout,
    )
    assert proc.returncode == 0, (
        f"{script_rel_path} --help failed (rc={proc.returncode}):\n"
        f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    return proc.stdout + "\n" + proc.stderr


def make_model_free_sandbox(
    tmp_path: Path,
    testcases: Sequence[str],
    num_frames: int,
    include_masks: bool = False,
    include_mesh: bool = False,
    include_assets: bool = False,
) -> Path:
    """Stage an isolated sandbox in ``tmp_path`` for model-free (or explicit regression) runs.

    When ``include_mesh=False`` (default), ``mesh/`` is explicitly excluded so there is
    zero CAD leakage into model-free tests.
    """
    tmp_path = Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    link_dirs = ["src", "FoundationPose", "Cutie", "cnosv2"]
    if include_assets:
        link_dirs.append("assets")
    for name in link_dirs:
        src_p = os.path.join(ROOT, name)
        dst_p = tmp_path / name
        if os.path.exists(src_p) and not dst_p.exists() and not dst_p.is_symlink():
            os.symlink(src_p, str(dst_p))
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)

    for tc in testcases:
        src_dir = os.path.join(OFFLINE_DIR, tc)
        if not os.path.isdir(src_dir):
            raise FileNotFoundError(f"Missing sequence directory: {src_dir}")
        dst_dir = tmp_path / "offline" / tc
        for sub in ("rgb", "depth"):
            (dst_dir / sub).mkdir(parents=True, exist_ok=True)
            files = sorted(f for f in os.listdir(os.path.join(src_dir, sub)) if f.endswith(".png"))
            files = files[:num_frames]
            if len(files) < num_frames:
                raise RuntimeError(f"{src_dir}/{sub} has only {len(files)} < {num_frames} frames")
            for fn in files:
                dst_f = dst_dir / sub / fn
                if not dst_f.exists() and not dst_f.is_symlink():
                    os.symlink(os.path.join(src_dir, sub, fn), str(dst_f))

        for fn in ("cam_K.txt", "depth_scale.txt"):
            shutil.copy(os.path.join(src_dir, fn), str(dst_dir / fn))

        if include_masks:
            (dst_dir / "masks").mkdir(exist_ok=True)
            src_m = os.path.join(src_dir, "masks", "000000.png")
            dst_m = dst_dir / "masks" / "000000.png"
            if os.path.exists(src_m) and not dst_m.exists() and not dst_m.is_symlink():
                os.symlink(src_m, str(dst_m))

        if include_mesh:
            src_mesh = os.path.join(src_dir, "mesh")
            dst_mesh = dst_dir / "mesh"
            if os.path.isdir(src_mesh) and not dst_mesh.exists() and not dst_mesh.is_symlink():
                os.symlink(src_mesh, str(dst_mesh))

    return tmp_path


def make_ycbv_model_free_sandbox(
    tmp_path: Path,
    scene: str = "000048",
    max_frames: int = 30,
    inst_idx: int = 0,
    include_mask: bool = False,
) -> tuple[Path, str, dict[int, np.ndarray]]:
    """Stage a single YCB-V scene as an isolated model-free offline sequence.

    Explicitly excludes ``models/``, ``models_eval/``, and ``scene_gt.json`` from the
    staged sequence directory. Returns ``(sandbox_root, testcase_name, obs_masks_by_idx)``
    where ``obs_masks_by_idx`` contains ``mask_visib`` masks for opaque-box verification
    ONLY (never placed in ``offline/`` unless ``include_mask=True`` for frame 0).
    """
    tmp_path = Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    for name in ("src", "FoundationPose", "Cutie", "cnosv2"):
        src_p = os.path.join(ROOT, name)
        dst_p = tmp_path / name
        if os.path.exists(src_p) and not dst_p.exists() and not dst_p.is_symlink():
            os.symlink(src_p, str(dst_p))
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)

    src_scene = os.path.join(YCBV_DIR, "test", scene)
    if not os.path.isdir(src_scene):
        raise FileNotFoundError(f"Missing BOP scene: {src_scene}")

    with open(os.path.join(src_scene, "scene_camera.json"), "r", encoding="utf-8") as f:
        cam_json = json.load(f)

    tc_name = f"ycbv_{scene}_obj{inst_idx}"
    dst_dir = tmp_path / "offline" / tc_name
    (dst_dir / "rgb").mkdir(parents=True, exist_ok=True)
    (dst_dir / "depth").mkdir(parents=True, exist_ok=True)

    frame_keys = sorted((int(k) for k in cam_json.keys()))[:max_frames]
    if not frame_keys:
        raise RuntimeError(f"No frames in {src_scene}/scene_camera.json")

    first_cam = cam_json[str(frame_keys[0])]
    K = np.asarray(first_cam["cam_K"], dtype=np.float64).reshape(3, 3)
    # BOP depth_scale is in mm -> meters = raw * 1e-3 * depth_scale
    depth_scale_m = float(first_cam["depth_scale"]) * 1e-3
    np.savetxt(str(dst_dir / "cam_K.txt"), K)
    np.savetxt(str(dst_dir / "depth_scale.txt"), [depth_scale_m])

    obs_masks: dict[int, np.ndarray] = {}
    for seq_idx, orig_fid in enumerate(frame_keys):
        orig_fn = f"{orig_fid:06d}.png"
        dst_fn = f"{seq_idx:06d}.png"
        os.symlink(os.path.join(src_scene, "rgb", orig_fn), str(dst_dir / "rgb" / dst_fn))
        os.symlink(os.path.join(src_scene, "depth", orig_fn), str(dst_dir / "depth" / dst_fn))
        visib_path = os.path.join(src_scene, "mask_visib", f"{orig_fid:06d}_{inst_idx:06d}.png")
        if os.path.isfile(visib_path):
            m = cv2.imread(visib_path, cv2.IMREAD_GRAYSCALE)
            if m is not None:
                obs_masks[seq_idx] = m > 0

    if include_mask and 0 in obs_masks:
        (dst_dir / "masks").mkdir(exist_ok=True)
        cv2.imwrite(
            str(dst_dir / "masks" / "000000.png"),
            (obs_masks[0].astype(np.uint8) * 255),
        )

    return tmp_path, tc_name, obs_masks


def load_sequence_frames(
    seq_dir: Path | str,
    max_frames: int | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, float, np.ndarray | None]:
    """Load RGB (uint8 HWC), depth (float32 meters), K (3x3), depth_scale, and optional frame-0 mask."""
    seq_dir = Path(seq_dir)
    rgb_files = sorted((seq_dir / "rgb").glob("*.png"))
    depth_files = sorted((seq_dir / "depth").glob("*.png"))
    if max_frames is not None:
        rgb_files = rgb_files[:max_frames]
        depth_files = depth_files[:max_frames]
    K = np.loadtxt(str(seq_dir / "cam_K.txt")).reshape(3, 3)
    depth_scale = float(np.loadtxt(str(seq_dir / "depth_scale.txt")))

    rgbs: list[np.ndarray] = []
    depths_m: list[np.ndarray] = []
    for rf, df in zip(rgb_files, depth_files):
        bgr = cv2.imread(str(rf), cv2.IMREAD_COLOR)
        assert bgr is not None, f"Failed to read {rf}"
        rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        d_raw = cv2.imread(str(df), cv2.IMREAD_UNCHANGED)
        assert d_raw is not None, f"Failed to read {df}"
        depths_m.append(d_raw.astype(np.float32) * depth_scale)

    mask0: np.ndarray | None = None
    if rgb_files:
        m0_path = seq_dir / "masks" / rgb_files[0].name
        if m0_path.is_file():
            m0 = cv2.imread(str(m0_path), cv2.IMREAD_GRAYSCALE)
            if m0 is not None:
                mask0 = ((m0 > 0).astype(np.uint8) * 255)
    return rgbs, depths_m, K, depth_scale, mask0


def _subdivided_textured_box(
    extents: tuple[float, float, float] = (0.10, 0.08, 0.06),
    subdiv: int = 5,
) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Build a box mesh with >= 100 vertices & faces and per-face RGB colors."""
    hx, hy, hz = [e / 2.0 for e in extents]
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    face_colors: list[tuple[int, int, int]] = []

    palette = [
        (220, 60, 60),
        (60, 200, 80),
        (60, 120, 230),
        (230, 190, 50),
        (190, 70, 210),
        (60, 210, 210),
    ]
    # 6 faces: (origin, u_axis, v_axis, outward_normal_sign)
    specs = [
        (np.array([-hx, -hy, hz]), np.array([2 * hx, 0, 0]), np.array([0, 2 * hy, 0])),
        (np.array([hx, -hy, -hz]), np.array([-2 * hx, 0, 0]), np.array([0, 2 * hy, 0])),
        (np.array([-hx, -hy, -hz]), np.array([2 * hx, 0, 0]), np.array([0, 0, 2 * hz])),
        (np.array([hx, hy, -hz]), np.array([-2 * hx, 0, 0]), np.array([0, 0, 2 * hz])),
        (np.array([hx, -hy, -hz]), np.array([0, 2 * hy, 0]), np.array([0, 0, 2 * hz])),
        (np.array([-hx, hy, -hz]), np.array([0, -2 * hy, 0]), np.array([0, 0, 2 * hz])),
    ]
    for f_idx, (orig, u_vec, v_vec) in enumerate(specs):
        base_idx = len(verts)
        for j in range(subdiv + 1):
            for i in range(subdiv + 1):
                p = orig + (i / subdiv) * u_vec + (j / subdiv) * v_vec
                verts.append(p.tolist())
        base_col = np.array(palette[f_idx], dtype=np.int32)
        for j in range(subdiv):
            for i in range(subdiv):
                v00 = base_idx + j * (subdiv + 1) + i
                v10 = v00 + 1
                v01 = v00 + (subdiv + 1)
                v11 = v01 + 1
                checker = ((i + j) % 2) * 35 - 15
                col = np.clip(base_col + checker, 20, 250)
                c_tup = (int(col[0]), int(col[1]), int(col[2]))
                faces.append([v00, v10, v11])
                face_colors.append(c_tup)
                faces.append([v00, v11, v01])
                face_colors.append(c_tup)

    mesh = trimesh.Trimesh(
        vertices=np.asarray(verts, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int64),
        process=False,
    )
    rgba = np.zeros((len(faces), 4), dtype=np.uint8)
    rgba[:, :3] = np.asarray(face_colors, dtype=np.uint8)
    rgba[:, 3] = 255
    mesh.visual.face_colors = rgba
    return mesh, np.asarray(face_colors, dtype=np.uint8)


def rasterize_mesh_cpu(
    mesh: trimesh.Trimesh,
    ob_in_cam: np.ndarray,
    K: np.ndarray,
    H: int,
    W: int,
    face_colors_rgb: np.ndarray | None = None,
    bg_rgb: tuple[int, int, int] = (30, 35, 45),
) -> tuple[np.ndarray, np.ndarray, float]:
    """Pure-CPU OpenCV/NumPy Z-ordered triangle rasterizer in OpenCV camera coordinates.

    Returns ``(rgb_uint8, depth_m_float32, vtx_in_frame_ratio)``.
    """
    rgb = np.empty((H, W, 3), dtype=np.uint8)
    rgb[:, :] = bg_rgb
    depth = np.zeros((H, W), dtype=np.float32)

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if verts.size == 0 or faces.size == 0:
        return rgb, depth, 0.0

    R = ob_in_cam[:3, :3]
    t = ob_in_cam[:3, 3]
    v_cam = (R @ verts.T).T + t.reshape(1, 3)

    z = v_cam[:, 2]
    pos_z = z > 0.05
    vtx_in_frame = 0.0
    if np.any(pos_z):
        u_all = K[0, 0] * v_cam[pos_z, 0] / z[pos_z] + K[0, 2]
        v_all = K[1, 1] * v_cam[pos_z, 1] / z[pos_z] + K[1, 2]
        in_box = (u_all >= 0.0) & (u_all < W) & (v_all >= 0.0) & (v_all < H)
        vtx_in_frame = float(in_box.sum()) / float(len(verts))

    face_z = v_cam[faces, 2]
    valid_faces = np.all(face_z > 0.05, axis=1)
    if not np.any(valid_faces):
        return rgb, depth, vtx_in_frame

    valid_idx = np.where(valid_faces)[0]
    cent_z = face_z[valid_idx].mean(axis=1)
    # Back-to-front painter's order
    order = valid_idx[np.argsort(-cent_z)]

    u_v = K[0, 0] * v_cam[:, 0] / np.where(z > 1e-4, z, 1e-4) + K[0, 2]
    v_v = K[1, 1] * v_cam[:, 1] / np.where(z > 1e-4, z, 1e-4) + K[1, 2]

    if face_colors_rgb is None:
        if hasattr(mesh.visual, "face_colors") and len(mesh.visual.face_colors) == len(faces):
            face_colors_rgb = np.asarray(mesh.visual.face_colors[:, :3], dtype=np.uint8)
        else:
            face_colors_rgb = np.full((len(faces), 3), 180, dtype=np.uint8)

    for fi in order:
        tri = faces[fi]
        pts = np.stack([u_v[tri], v_v[tri]], axis=1)
        if (
            pts[:, 0].max() < 0
            or pts[:, 0].min() >= W
            or pts[:, 1].max() < 0
            or pts[:, 1].min() >= H
        ):
            continue
        pts_i = np.round(pts).astype(np.int32)
        zc = float(v_cam[tri, 2].mean())
        cv2.fillConvexPoly(depth, pts_i, zc)
        c = face_colors_rgb[fi]
        cv2.fillConvexPoly(rgb, pts_i, (int(c[0]), int(c[1]), int(c[2])))

    return rgb, depth, vtx_in_frame


def make_synthetic_rgbd_orbit(
    tmp_path: Path,
    n_frames: int = 16,
    H: int = 120,
    W: int = 160,
    box_extents: tuple[float, float, float] = (0.10, 0.08, 0.06),
    depth_scale: float = 0.001,
    radius: float = 0.45,
    include_mesh: bool = False,
    write_masks: bool = True,
    static_indices: Sequence[int] = (),
) -> dict[str, Any]:
    """Create a deterministic multi-view RGB-D orbit sequence with known geometry.

    ``mesh/mesh.obj`` is written ONLY when ``include_mesh=True``.
    """
    seq_dir = Path(tmp_path) / "synth_orbit"
    (seq_dir / "rgb").mkdir(parents=True, exist_ok=True)
    (seq_dir / "depth").mkdir(parents=True, exist_ok=True)
    if write_masks:
        (seq_dir / "masks").mkdir(parents=True, exist_ok=True)
    if include_mesh:
        (seq_dir / "mesh").mkdir(parents=True, exist_ok=True)

    K = np.array(
        [[180.0, 0.0, W / 2.0], [0.0, 180.0, H / 2.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    np.savetxt(str(seq_dir / "cam_K.txt"), K)
    np.savetxt(str(seq_dir / "depth_scale.txt"), [float(depth_scale)])

    mesh, face_colors = _subdivided_textured_box(extents=box_extents, subdiv=5)
    if include_mesh:
        mesh.export(str(seq_dir / "mesh" / "mesh.obj"))

    static_set = set(static_indices)
    rgbs: list[np.ndarray] = []
    depths_m: list[np.ndarray] = []
    masks: list[np.ndarray] = []
    gt_ob_in_cam: list[np.ndarray] = []
    gt_cam_in_obs: list[np.ndarray] = []

    last_pose: np.ndarray | None = None
    for i in range(n_frames):
        if i in static_set and last_pose is not None:
            ob_in_cam = last_pose.copy()
        else:
            az = 2.0 * np.pi * (i / max(1, n_frames))
            el = 0.30 * np.sin(2.0 * az)
            # Object rotated in camera frame at constant viewing distance
            R_obj = Rotation.from_euler("yxz", [az, el, 0.15 * np.cos(az)]).as_matrix()
            ob_in_cam = np.eye(4, dtype=np.float64)
            ob_in_cam[:3, :3] = R_obj
            ob_in_cam[:3, 3] = [0.015 * np.sin(az), -0.01 * np.cos(az), radius]
            last_pose = ob_in_cam.copy()

        rgb_i, depth_i, _ = rasterize_mesh_cpu(
            mesh, ob_in_cam, K, H, W, face_colors_rgb=face_colors
        )
        mask_i = ((depth_i > 0.05).astype(np.uint8) * 255)
        depth_raw = np.round(depth_i / depth_scale).astype(np.uint16)

        cv2.imwrite(str(seq_dir / "rgb" / f"{i:06d}.png"), cv2.cvtColor(rgb_i, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(seq_dir / "depth" / f"{i:06d}.png"), depth_raw)
        if write_masks:
            cv2.imwrite(str(seq_dir / "masks" / f"{i:06d}.png"), mask_i)

        rgbs.append(rgb_i)
        depths_m.append(depth_i)
        masks.append(mask_i)
        gt_ob_in_cam.append(ob_in_cam)
        gt_cam_in_obs.append(np.linalg.inv(ob_in_cam))

    return {
        "seq_dir": seq_dir,
        "K": K,
        "depth_scale": float(depth_scale),
        "rgbs": np.stack(rgbs, axis=0),
        "depths_m": np.stack(depths_m, axis=0),
        "masks": np.stack(masks, axis=0),
        "gt_ob_in_cam": np.stack(gt_ob_in_cam, axis=0),
        "gt_cam_in_obs": np.stack(gt_cam_in_obs, axis=0),
        "gt_extents": np.asarray(box_extents, dtype=np.float64),
        "ref_mesh": mesh,
    }


@dataclass
class GeometryCheckResult:
    passed: bool
    failures: list[str] = field(default_factory=list)
    mesh_extents: tuple[float, float, float] = (0.0, 0.0, 0.0)
    mesh_n_verts: int = 0
    mesh_n_faces: int = 0
    valid_pose_ratio: float = 0.0
    frame0_metrics: dict[str, float] = field(default_factory=dict)
    median_metrics: dict[str, float] = field(default_factory=dict)
    per_frame_metrics: dict[int, dict[str, float]] = field(default_factory=dict)


def _is_valid_se3(pose: np.ndarray) -> bool:
    if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
        return False
    R = pose[:3, :3]
    det = float(np.linalg.det(R))
    if not (0.99 <= det <= 1.01):
        return False
    if float(np.linalg.norm(R.T @ R - np.eye(3))) >= 1e-2:
        return False
    tz = float(pose[2, 3])
    return 0.05 < tz < 10.0


def _render_nvdiffrast_depth(
    mesh: trimesh.Trimesh,
    ob_in_cam: np.ndarray,
    K: np.ndarray,
    H: int,
    W: int,
    glctx: Any,
    mesh_tensors: Any,
) -> np.ndarray:
    import torch
    from FoundationPose.Utils import nvdiffrast_render

    pose_t = torch.as_tensor(ob_in_cam, dtype=torch.float32, device="cuda").reshape(1, 4, 4)
    _, depth_t, _ = nvdiffrast_render(
        K=K, H=H, W=W, ob_in_cams=pose_t, glctx=glctx, mesh_tensors=mesh_tensors
    )
    return depth_t[0].detach().cpu().numpy().astype(np.float32)


def verify_model_free_geometry(
    mesh_or_path: trimesh.Trimesh | str | Path,
    poses_ob_in_cam: np.ndarray,
    K: np.ndarray,
    depths_m: Mapping[int, np.ndarray] | Sequence[np.ndarray] | np.ndarray,
    obs_masks: Mapping[int, np.ndarray] | None = None,
    bboxes_xywh: np.ndarray | None = None,
    eval_indices: Sequence[int] | None = None,
    use_gpu_render: bool | None = None,
    thresholds: dict[str, float] | None = None,
    raise_on_fail: bool = True,
) -> GeometryCheckResult:
    """Opaque-box geometric & reprojection consistency verifier (ZERO CAD GT).

    Reads ONLY the reconstructed mesh, estimated poses, camera intrinsics, observed
    depths, observed 2D masks, and estimated 2D bounding boxes.
    """
    cfg = {
        "min_verts": 100,
        "min_faces": 100,
        "min_extent_m": 0.02,
        "min_minor_extent_m": 0.005,
        "max_extent_m": 1.5,
        "min_valid_pose_ratio": 0.80,
        "min_bbox_iou": 0.50,
        "f0_min_mask_iou": 0.55,
        "f0_min_bbox_iou": 0.65,
        "f0_min_vtx_in_mask": 0.70,
        "f0_max_depth_med_err_m": 0.035,
        "f0_min_depth_inlier_3cm": 0.50,
        "f0_min_depth_scale_ratio": 0.85,
        "f0_max_depth_scale_ratio": 1.15,
        "med_min_bbox_iou": 0.55,
        "med_max_depth_med_err_m": 0.04,
        "med_min_depth_inlier_3cm": 0.45,
        "med_min_mask_iou": 0.45,
    }
    if thresholds:
        cfg.update(thresholds)

    failures: list[str] = []
    if isinstance(mesh_or_path, (str, Path)):
        mesh = trimesh.load(str(mesh_or_path), force="mesh")
    else:
        mesh = mesh_or_path

    if not isinstance(mesh, trimesh.Trimesh):
        failures.append(f"Expected trimesh.Trimesh, got {type(mesh)}")
        res = GeometryCheckResult(passed=False, failures=failures)
        if raise_on_fail:
            raise AssertionError("; ".join(failures))
        return res

    n_verts = int(len(mesh.vertices))
    n_faces = int(len(mesh.faces))
    if n_verts < cfg["min_verts"] or n_faces < cfg["min_faces"]:
        failures.append(f"Mesh too small: verts={n_verts}, faces={n_faces}")
    if n_verts == 0 or not np.all(np.isfinite(mesh.vertices)):
        failures.append("Mesh has empty or non-finite vertices")
        res = GeometryCheckResult(
            passed=False, failures=failures, mesh_n_verts=n_verts, mesh_n_faces=n_faces
        )
        if raise_on_fail:
            raise AssertionError("; ".join(failures))
        return res

    extents = tuple(float(v) for v in mesh.extents)
    max_ext = max(extents)
    min_ext = min(extents)
    if not (cfg["min_extent_m"] <= max_ext <= cfg["max_extent_m"]):
        failures.append(
            f"Mesh max extent {max_ext:.4f}m outside [{cfg['min_extent_m']}, {cfg['max_extent_m']}]"
        )
    if min_ext < cfg["min_minor_extent_m"]:
        failures.append(
            f"Mesh min extent {min_ext:.4f}m < {cfg['min_minor_extent_m']} (planar/degenerate)"
        )
    elif n_verts >= 3:
        verts_f = np.asarray(mesh.vertices, dtype=np.float64)
        vc = verts_f - verts_f.mean(axis=0, keepdims=True)
        _, eigvecs = np.linalg.eigh(vc.T @ vc)
        proj = vc @ eigvecs
        pca_min_ext = float(np.min(proj.max(axis=0) - proj.min(axis=0)))
        if pca_min_ext < cfg["min_minor_extent_m"]:
            failures.append(
                f"Mesh minor PCA extent {pca_min_ext:.4f}m < {cfg['min_minor_extent_m']} (planar/degenerate)"
            )

    poses = np.asarray(poses_ob_in_cam, dtype=np.float64)
    if poses.ndim == 2:
        poses = poses.reshape(1, 4, 4)
    T = len(poses)
    valid_flags = [_is_valid_se3(poses[i]) for i in range(T)]
    valid_pose_ratio = float(sum(valid_flags)) / float(max(1, T))
    if valid_pose_ratio < cfg["min_valid_pose_ratio"]:
        failures.append(
            f"Valid SE(3) pose ratio {valid_pose_ratio:.3f} < {cfg['min_valid_pose_ratio']}"
        )

    valid_indices = [i for i, ok in enumerate(valid_flags) if ok]
    if not valid_indices:
        failures.append("No valid SE(3) poses available for projection")
        res = GeometryCheckResult(
            passed=False,
            failures=failures,
            mesh_extents=extents,
            mesh_n_verts=n_verts,
            mesh_n_faces=n_faces,
            valid_pose_ratio=valid_pose_ratio,
        )
        if raise_on_fail:
            raise AssertionError("; ".join(failures))
        return res

    if not valid_flags[0]:
        failures.append("frame0 pose is missing or invalid SE(3)")

    if eval_indices is None:
        if len(valid_indices) <= 5:
            chosen = list(valid_indices)
        else:
            picks = np.linspace(0, len(valid_indices) - 1, 5, dtype=int)
            chosen = sorted(set(int(valid_indices[p]) for p in picks))
    else:
        chosen = [int(i) for i in eval_indices if i in valid_indices]
        if not chosen:
            failures.append("None of requested eval_indices have valid poses")

    bboxes_arr: np.ndarray | None = None
    if bboxes_xywh is not None:
        bboxes_arr = np.asarray(bboxes_xywh, dtype=np.float64)
        if bboxes_arr.ndim == 1 and bboxes_arr.size == 4:
            bboxes_arr = bboxes_arr.reshape(1, 4)
        if bboxes_arr.ndim != 2 or bboxes_arr.shape[1] != 4:
            failures.append(f"bboxes_xywh must have shape (N, 4), got {bboxes_arr.shape}")
            bboxes_arr = None

    if use_gpu_render is None:
        try:
            import torch

            use_gpu_render = (
                os.environ.get("PP_GPU_TESTS") == "1" and torch.cuda.is_available()
            )
        except Exception:
            use_gpu_render = False

    glctx = None
    mesh_tensors = None
    if use_gpu_render:
        fp_dir = os.path.join(ROOT, "FoundationPose")
        if fp_dir not in sys.path:
            sys.path.insert(0, fp_dir)
        from FoundationPose.Utils import dr, make_mesh_tensors

        glctx = dr.RasterizeCudaContext()
        mesh_tensors = make_mesh_tensors(mesh)

    K_arr = np.asarray(K, dtype=np.float64).reshape(3, 3)
    per_frame: dict[int, dict[str, float]] = {}
    kernel5 = np.ones((5, 5), dtype=np.uint8)

    for idx in chosen:
        obs_depth = np.asarray(depths_m[idx], dtype=np.float32)
        H, W = obs_depth.shape[:2]
        pose_t = poses[idx]

        if use_gpu_render:
            ren_depth = _render_nvdiffrast_depth(
                mesh, pose_t, K_arr, H, W, glctx, mesh_tensors
            )
        else:
            _, ren_depth, _ = rasterize_mesh_cpu(mesh, pose_t, K_arr, H, W)

        ren_mask = ren_depth > 0.01
        obs_mask = None
        if obs_masks is not None and idx in obs_masks and obs_masks[idx] is not None:
            obs_mask = np.asarray(obs_masks[idx]) > 0

        # Vertex pinhole projection for vtx_in_mask_ratio
        R = pose_t[:3, :3]
        t_vec = pose_t[:3, 3]
        v_cam = (R @ mesh.vertices.T).T + t_vec.reshape(1, 3)
        z = v_cam[:, 2]
        front = z > 0.05
        u = np.where(front, K_arr[0, 0] * v_cam[:, 0] / np.where(front, z, 1.0) + K_arr[0, 2], -1.0)
        v = np.where(front, K_arr[1, 1] * v_cam[:, 1] / np.where(front, z, 1.0) + K_arr[1, 2], -1.0)
        ui = np.round(u).astype(np.int64)
        vi = np.round(v).astype(np.int64)
        in_bounds = front & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)

        vtx_in_mask = 0.0
        if obs_mask is not None and np.any(obs_mask):
            dilated = cv2.dilate(obs_mask.astype(np.uint8), kernel5) > 0
            hits = np.zeros(len(mesh.vertices), dtype=bool)
            hits[in_bounds] = dilated[vi[in_bounds], ui[in_bounds]]
            vtx_in_mask = float(hits.sum()) / float(len(mesh.vertices))
        elif bboxes_xywh is not None and idx < len(bboxes_xywh):
            bx, by, bw, bh = bboxes_xywh[idx]
            if bw > 0 and bh > 0:
                hits = (
                    in_bounds
                    & (u >= bx - 3)
                    & (u <= bx + bw + 3)
                    & (v >= by - 3)
                    & (v <= by + bh + 3)
                )
                vtx_in_mask = float(hits.sum()) / float(len(mesh.vertices))

        metrics_i: dict[str, float] = {"vtx_in_mask_ratio": vtx_in_mask}
        if obs_mask is not None:
            metrics_i["mask_iou"] = compute_mask_iou(ren_mask, obs_mask)
            obs_area = int(obs_mask.sum())
            metrics_i["mask_recall"] = (
                float(np.logical_and(ren_mask, obs_mask).sum()) / float(obs_area)
                if obs_area > 0
                else 0.0
            )

        ren_xyxy = mask_to_tight_xyxy(ren_mask)
        obs_xyxy = mask_to_tight_xyxy(obs_mask) if (obs_mask is not None and np.any(obs_mask)) else None
        bbox_xyxy: np.ndarray | None = None
        if bboxes_arr is not None:
            if idx >= len(bboxes_arr):
                failures.append(f"frame {idx} missing bbox_2d entry (len={len(bboxes_arr)})")
            else:
                bx, by, bw, bh = bboxes_arr[idx]
                if not (
                    np.all(np.isfinite([bx, by, bw, bh]))
                    and bw > 0
                    and bh > 0
                    and bx >= 0
                    and by >= 0
                ):
                    failures.append(
                        f"frame {idx} invalid bbox_2d xywh={[float(bx), float(by), float(bw), float(bh)]}"
                    )
                else:
                    bbox_xyxy = np.array([bx, by, bx + bw, by + bh], dtype=np.float64)
                    iou_ren = compute_bbox_iou(ren_xyxy, bbox_xyxy) if ren_xyxy is not None else 0.0
                    metrics_i["bbox_2d_vs_render_iou"] = iou_ren
                    if iou_ren < cfg["min_bbox_iou"]:
                        failures.append(
                            f"frame {idx} bbox_2d vs render IoU={iou_ren:.3f} < {cfg['min_bbox_iou']}"
                        )
                    if obs_xyxy is not None:
                        iou_obs = compute_bbox_iou(obs_xyxy, bbox_xyxy)
                        metrics_i["bbox_2d_vs_obs_iou"] = iou_obs
                        if iou_obs < cfg["min_bbox_iou"]:
                            failures.append(
                                f"frame {idx} bbox_2d vs obs_mask IoU={iou_obs:.3f} < {cfg['min_bbox_iou']}"
                            )

        target_xyxy = obs_xyxy if obs_xyxy is not None else bbox_xyxy
        if ren_xyxy is not None and target_xyxy is not None:
            metrics_i["bbox_iou"] = compute_bbox_iou(ren_xyxy, target_xyxy)
        else:
            metrics_i["bbox_iou"] = 0.0

        valid_obs_d = (obs_depth > 0.05) & (obs_depth < 10.0)
        overlap = ren_mask & (ren_depth > 0.05) & valid_obs_d
        if obs_mask is not None and np.any(obs_mask):
            masked_overlap = overlap & obs_mask
            if np.any(masked_overlap):
                overlap = masked_overlap
        if np.any(overlap):
            abs_err = np.abs(ren_depth[overlap] - obs_depth[overlap])
            metrics_i["depth_med_err_m"] = float(np.median(abs_err))
            metrics_i["depth_inlier_3cm"] = float(np.mean(abs_err < 0.03))
            med_obs = float(np.median(obs_depth[overlap]))
            metrics_i["depth_scale_ratio"] = (
                float(np.median(ren_depth[overlap]) / med_obs) if med_obs > 1e-6 else 0.0
            )
        else:
            metrics_i["depth_med_err_m"] = float("inf")
            metrics_i["depth_inlier_3cm"] = 0.0
            metrics_i["depth_scale_ratio"] = 0.0

        per_frame[idx] = metrics_i

    frame0_metrics = per_frame.get(0, {})
    if 0 in per_frame:
        f0 = per_frame[0]
        if "mask_iou" in f0 and f0["mask_iou"] < cfg["f0_min_mask_iou"]:
            failures.append(f"frame0 mask_iou={f0['mask_iou']:.3f} < {cfg['f0_min_mask_iou']}")
        if f0["bbox_iou"] < cfg["f0_min_bbox_iou"]:
            failures.append(f"frame0 bbox_iou={f0['bbox_iou']:.3f} < {cfg['f0_min_bbox_iou']}")
        if (obs_masks is not None and 0 in obs_masks) or bboxes_xywh is not None:
            if f0["vtx_in_mask_ratio"] < cfg["f0_min_vtx_in_mask"]:
                failures.append(
                    f"frame0 vtx_in_mask_ratio={f0['vtx_in_mask_ratio']:.3f} < {cfg['f0_min_vtx_in_mask']}"
                )
        if f0["depth_med_err_m"] > cfg["f0_max_depth_med_err_m"]:
            failures.append(
                f"frame0 depth_med_err_m={f0['depth_med_err_m']:.4f} > {cfg['f0_max_depth_med_err_m']}"
            )
        if f0["depth_inlier_3cm"] < cfg["f0_min_depth_inlier_3cm"]:
            failures.append(
                f"frame0 depth_inlier_3cm={f0['depth_inlier_3cm']:.3f} < {cfg['f0_min_depth_inlier_3cm']}"
            )
        if not (cfg["f0_min_depth_scale_ratio"] <= f0["depth_scale_ratio"] <= cfg["f0_max_depth_scale_ratio"]):
            failures.append(
                f"frame0 depth_scale_ratio={f0['depth_scale_ratio']:.3f} outside "
                f"[{cfg['f0_min_depth_scale_ratio']}, {cfg['f0_max_depth_scale_ratio']}]"
            )

    med_metrics: dict[str, float] = {}
    if per_frame:
        med_metrics["bbox_iou"] = float(np.median([m["bbox_iou"] for m in per_frame.values()]))
        med_metrics["depth_med_err_m"] = float(
            np.median([m["depth_med_err_m"] for m in per_frame.values()])
        )
        med_metrics["depth_inlier_3cm"] = float(
            np.median([m["depth_inlier_3cm"] for m in per_frame.values()])
        )
        mask_ious = [m["mask_iou"] for m in per_frame.values() if "mask_iou" in m]
        if mask_ious:
            med_metrics["mask_iou"] = float(np.median(mask_ious))

        if med_metrics["bbox_iou"] < cfg["med_min_bbox_iou"]:
            failures.append(
                f"median bbox_iou={med_metrics['bbox_iou']:.3f} < {cfg['med_min_bbox_iou']}"
            )
        if med_metrics["depth_med_err_m"] > cfg["med_max_depth_med_err_m"]:
            failures.append(
                f"median depth_med_err_m={med_metrics['depth_med_err_m']:.4f} > {cfg['med_max_depth_med_err_m']}"
            )
        if med_metrics["depth_inlier_3cm"] < cfg["med_min_depth_inlier_3cm"]:
            failures.append(
                f"median depth_inlier_3cm={med_metrics['depth_inlier_3cm']:.3f} < {cfg['med_min_depth_inlier_3cm']}"
            )
        if "mask_iou" in med_metrics and med_metrics["mask_iou"] < cfg["med_min_mask_iou"]:
            failures.append(
                f"median mask_iou={med_metrics['mask_iou']:.3f} < {cfg['med_min_mask_iou']}"
            )

    passed = len(failures) == 0
    res = GeometryCheckResult(
        passed=passed,
        failures=failures,
        mesh_extents=extents,
        mesh_n_verts=n_verts,
        mesh_n_faces=n_faces,
        valid_pose_ratio=valid_pose_ratio,
        frame0_metrics=frame0_metrics,
        median_metrics=med_metrics,
        per_frame_metrics=per_frame,
    )
    if raise_on_fail and not passed:
        raise AssertionError("Model-free geometry verification failed: " + "; ".join(failures))
    return res


def observe_masks_with_sam2(
    rgbs: Sequence[np.ndarray],
    bboxes_xywh: np.ndarray,
    indices: Sequence[int],
    frame0_mask: np.ndarray | None = None,
) -> dict[int, np.ndarray]:
    """GPU helper: independently segment sampled frames via SAM2 using estimated bboxes.

    Used ONLY by Tier 4 opaque-box verification when per-frame binary masks are not stored
    on disk, completely independent of the reconstructed 3D mesh.
    """
    from model_free.segmentor import Sam2PromptSegmentor
    from model_free.types import PromptSpec

    obs: dict[int, np.ndarray] = {}
    if frame0_mask is not None:
        obs[0] = np.asarray(frame0_mask) > 0

    seg = Sam2PromptSegmentor(checkpoint_path=SAM2_CKPT, config_name=SAM2_CFG)
    try:
        for idx in indices:
            if idx == 0 and 0 in obs:
                continue
            bx, by, bw, bh = bboxes_xywh[idx]
            if bw <= 0 or bh <= 0:
                continue
            m = seg.segment(
                rgbs[idx],
                PromptSpec(mode="bbox", bbox_xyxy=(float(bx), float(by), float(bx + bw), float(by + bh))),
            )
            obs[int(idx)] = np.asarray(m) > 0
    finally:
        seg.cleanup()
    return obs
