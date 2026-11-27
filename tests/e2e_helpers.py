"""Shared opaque-box helpers for E2E requirement tests (tests/test_e2e_requirements.py).

Design constraints:
- Never import M1–M4 newly added symbols at module top level so pytest collection
  always succeeds cleanly while milestones are developed in parallel.
- Never write into repository results/ or mutate offline/ or datasets/.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import pytest
import torch
import trimesh
from scipy.spatial.transform import Rotation

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(ROOT, "src")
OFFLINE_DIR = os.path.join(ROOT, "offline")
YCBV_DIR = os.path.join(ROOT, "datasets", "ycbv")

GPU_SKIP = pytest.mark.skipif(
    os.environ.get("PP_GPU_TESTS") != "1",
    reason="Set PP_GPU_TESTS=1 to run GPU E2E tests",
)

DEFAULT_K = np.array(
    [[500.0, 0.0, 32.0], [0.0, 500.0, 24.0], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)


def run_python_code(
    code: str,
    cwd: str | Path = ROOT,
    extra_env: dict[str, str] | None = None,
    unset_env: tuple[str, ...] = (),
    timeout: int = 120,
) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    for key in unset_env:
        env.pop(key, None)
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def run_cli(
    cmd: list[str],
    cwd: str | Path = ROOT,
    extra_env: dict[str, str] | None = None,
    timeout: int = 900,
) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable] + cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def make_offline_seq(
    base_dir: Path,
    n_frames: int = 8,
    H: int = 48,
    W: int = 64,
    K: np.ndarray | None = None,
    depth_scale: float = 0.001,
    depth_m: float = 0.6,
    mask_box: tuple[int, int, int, int] = (12, 16, 20, 20),
    mesh_extents: tuple[float, float, float] = (0.10, 0.08, 0.06),
    symmetry: dict | None = None,
) -> Path:
    """Create a self-contained metric offline/<name>/ sequence under tmp_path."""
    for sub in ("rgb", "depth", "masks", "mesh"):
        (base_dir / sub).mkdir(parents=True, exist_ok=True)
    raw_depth = int(round(depth_m / depth_scale))
    for i in range(n_frames):
        rgb = np.full((H, W, 3), 20 + (i % 10), dtype=np.uint8)
        x, y, w, h = mask_box
        rgb[y : y + h, x : x + w] = [180, 90, 40]
        assert cv2.imwrite(str(base_dir / "rgb" / f"{i:06d}.png"), rgb)
        depth = np.full((H, W), raw_depth, dtype=np.uint16)
        assert cv2.imwrite(str(base_dir / "depth" / f"{i:06d}.png"), depth)

    m0 = np.zeros((H, W), dtype=np.uint8)
    x, y, w, h = mask_box
    m0[y : y + h, x : x + w] = 255
    assert cv2.imwrite(str(base_dir / "masks" / "000000.png"), m0)

    if K is None:
        K = np.array(
            [[500.0, 0.0, W / 2.0], [0.0, 500.0, H / 2.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
    np.savetxt(str(base_dir / "cam_K.txt"), np.asarray(K, dtype=np.float64))
    np.savetxt(str(base_dir / "depth_scale.txt"), [float(depth_scale)])
    trimesh.creation.box(extents=list(mesh_extents)).export(str(base_dir / "mesh" / "mesh.obj"))
    if symmetry is not None:
        (base_dir / "symmetry.json").write_text(json.dumps(symmetry, indent=2))
    return base_dir


def _shift_image(arr: np.ndarray, dx: int, dy: int) -> np.ndarray:
    if dx == 0 and dy == 0:
        return arr.copy()
    out = np.zeros_like(arr)
    H, W = arr.shape[:2]
    src_x0 = max(0, -dx)
    src_x1 = min(W, W - dx)
    src_y0 = max(0, -dy)
    src_y1 = min(H, H - dy)
    dst_x0 = max(0, dx)
    dst_x1 = dst_x0 + (src_x1 - src_x0)
    dst_y0 = max(0, dy)
    dst_y1 = dst_y0 + (src_y1 - src_y0)
    if src_x1 > src_x0 and src_y1 > src_y0:
        out[dst_y0:dst_y1, dst_x0:dst_x1] = arr[src_y0:src_y1, src_x0:src_x1]
    return out


def make_offline_sandbox(
    tmp_path: Path,
    testcases: list[str],
    num_frames: int,
    symmetry_by_tc: dict[str, dict] | None = None,
    occlude_frames: dict[str, list[int]] | None = None,
    occlude_roi_by_tc: dict[str, tuple[int, int, int, int]] | None = None,
    composite_by_tc: dict[str, tuple[int, int]] | None = None,
) -> Path:
    """Build an isolated symlink sandbox for offline GPU runs without touching repo results/."""
    tmp_path = Path(tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    for name in ("src", "FoundationPose", "Cutie", "cnosv2"):
        src_p = os.path.join(ROOT, name)
        dst_p = tmp_path / name
        if os.path.exists(src_p) and not dst_p.exists() and not dst_p.is_symlink():
            os.symlink(src_p, str(dst_p))
    (tmp_path / "results").mkdir(parents=True, exist_ok=True)

    base_tc = testcases[0] if testcases else None
    overlay_specs: list[tuple[str, int, int, np.ndarray]] = []
    if composite_by_tc:
        for ov_tc, (dx, dy) in composite_by_tc.items():
            if ov_tc == base_tc:
                continue
            ov_dir = os.path.join(OFFLINE_DIR, ov_tc)
            if not os.path.isdir(ov_dir):
                pytest.skip(f"Missing external dataset directory: {ov_dir}")
            ov_mask_raw = cv2.imread(os.path.join(ov_dir, "masks", "000000.png"), cv2.IMREAD_UNCHANGED)
            if ov_mask_raw is None:
                pytest.skip(f"Missing mask in {ov_dir}/masks/000000.png")
            ov_mask_shifted = _shift_image((ov_mask_raw > 0).astype(np.uint8), int(dx), int(dy)) > 0
            overlay_specs.append((ov_tc, int(dx), int(dy), ov_mask_shifted))

    for tc in testcases:
        src_dir = os.path.join(OFFLINE_DIR, tc)
        if not os.path.isdir(src_dir):
            pytest.skip(f"Missing external dataset directory: {src_dir}")
        dst_dir = tmp_path / "offline" / tc
        for sub in ("rgb", "depth"):
            (dst_dir / sub).mkdir(parents=True, exist_ok=True)
            files = sorted(os.listdir(os.path.join(src_dir, sub)))[:num_frames]
            if len(files) < num_frames:
                pytest.skip(f"{src_dir}/{sub} has fewer than {num_frames} frames")
            for idx, fn in enumerate(files):
                src_file = os.path.join(src_dir, sub, fn)
                dst_file = dst_dir / sub / fn
                need_composite = tc == base_tc and len(overlay_specs) > 0
                need_occlude = bool(occlude_frames and idx in occlude_frames.get(tc, []))
                if need_composite or need_occlude:
                    img = cv2.imread(src_file, cv2.IMREAD_UNCHANGED)
                    if need_composite:
                        for ov_tc, dx, dy, ov_mask_shifted in overlay_specs:
                            ov_file = os.path.join(OFFLINE_DIR, ov_tc, sub, fn)
                            ov_img = cv2.imread(ov_file, cv2.IMREAD_UNCHANGED)
                            if ov_img is None:
                                pytest.skip(f"{OFFLINE_DIR}/{ov_tc}/{sub}/{fn} missing")
                            ov_shifted = _shift_image(ov_img, dx, dy)
                            img[ov_mask_shifted] = ov_shifted[ov_mask_shifted]
                    if need_occlude:
                        roi = occlude_roi_by_tc.get(tc) if occlude_roi_by_tc else None
                        if roi is None:
                            img = np.zeros_like(img)
                        else:
                            x0, y0, x1, y1 = roi
                            img[y0:y1, x0:x1] = 0
                    assert cv2.imwrite(str(dst_file), img)
                else:
                    os.symlink(src_file, str(dst_file))

        (dst_dir / "masks").mkdir(exist_ok=True)
        src_mask_path = os.path.join(src_dir, "masks", "000000.png")
        dst_mask_path = dst_dir / "masks" / "000000.png"
        if composite_by_tc and tc in composite_by_tc:
            dx, dy = composite_by_tc[tc]
            m_raw = cv2.imread(src_mask_path, cv2.IMREAD_UNCHANGED)
            m_shifted = _shift_image(m_raw, int(dx), int(dy))
            assert cv2.imwrite(str(dst_mask_path), m_shifted)
        else:
            os.symlink(src_mask_path, str(dst_mask_path))
        os.symlink(os.path.join(src_dir, "mesh"), str(dst_dir / "mesh"))
        for fn in ("cam_K.txt", "depth_scale.txt"):
            shutil.copy(os.path.join(src_dir, fn), str(dst_dir / fn))
        if symmetry_by_tc and tc in symmetry_by_tc:
            (dst_dir / "symmetry.json").write_text(json.dumps(symmetry_by_tc[tc], indent=2))
    return tmp_path


def make_bop_subset_sandbox(
    tmp_path: Path,
    scene: str,
    frame_ids: list[int],
    split: str = "test",
) -> Path:
    """Create a mini-BOP dataset in tmp_path containing only the selected keyframes."""
    tmp_path = Path(tmp_path)
    src_scene = os.path.join(YCBV_DIR, split, scene)
    if not os.path.isdir(src_scene):
        pytest.skip(f"Missing external BOP scene: {src_scene}")
    bop_root = tmp_path / "bop_mini"
    bop_root.mkdir(parents=True, exist_ok=True)
    for mdir in ("models", "models_eval"):
        p = os.path.join(YCBV_DIR, mdir)
        dst_m = bop_root / mdir
        if os.path.isdir(p) and not dst_m.exists() and not dst_m.is_symlink():
            os.symlink(p, str(dst_m))

    dst_scene = bop_root / split / scene
    for sub in ("rgb", "depth", "mask_visib"):
        (dst_scene / sub).mkdir(parents=True, exist_ok=True)

    with open(os.path.join(src_scene, "scene_camera.json"), "r") as f:
        cam = json.load(f)
    with open(os.path.join(src_scene, "scene_gt.json"), "r") as f:
        gt = json.load(f)

    sub_cam = {}
    sub_gt = {}
    for fid in frame_ids:
        key = str(int(fid))
        if key not in cam:
            pytest.skip(f"Frame {fid} missing in {src_scene}/scene_camera.json")
        sub_cam[key] = cam[key]
        if key in gt:
            sub_gt[key] = gt[key]
            for inst_idx in range(len(gt[key])):
                m_fn = f"{fid:06d}_{inst_idx:06d}.png"
                m_src = os.path.join(src_scene, "mask_visib", m_fn)
                if os.path.exists(m_src):
                    os.symlink(m_src, str(dst_scene / "mask_visib" / m_fn))
        for sub in ("rgb", "depth"):
            fn = f"{fid:06d}.png"
            os.symlink(os.path.join(src_scene, sub, fn), str(dst_scene / sub / fn))

    (dst_scene / "scene_camera.json").write_text(json.dumps(sub_cam))
    (dst_scene / "scene_gt.json").write_text(json.dumps(sub_gt))
    return bop_root


def make_pose(t=(0.0, 0.0, 0.6), axis=(0.0, 0.0, 1.0), deg: float = 0.0) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    ax = np.asarray(axis, dtype=np.float64)
    if deg != 0.0 and np.linalg.norm(ax) > 1e-12:
        ax = ax / np.linalg.norm(ax)
        T[:3, :3] = Rotation.from_rotvec(ax * np.deg2rad(deg)).as_matrix()
    T[:3, 3] = np.asarray(t, dtype=np.float64)
    return T


def spin_axis_step_angles_deg(poses: np.ndarray, axis: np.ndarray | list[float]) -> np.ndarray:
    """Compute |dot(Log(R_{t-1}^T R_t), axis)| in degrees across valid consecutive poses."""
    ax = np.asarray(axis, dtype=np.float64).reshape(3)
    ax = ax / np.linalg.norm(ax)
    angles = []
    for i in range(1, len(poses)):
        if np.isnan(poses[i - 1]).any() or np.isnan(poses[i]).any():
            continue
        R_rel = poses[i - 1, :3, :3].T @ poses[i, :3, :3]
        rv = Rotation.from_matrix(R_rel).as_rotvec()
        angles.append(float(np.rad2deg(abs(np.dot(rv, ax)))))
    return np.asarray(angles, dtype=np.float64)


def geodesic_step_angles_deg(poses: np.ndarray) -> np.ndarray:
    angles = []
    for i in range(1, len(poses)):
        if np.isnan(poses[i - 1]).any() or np.isnan(poses[i]).any():
            continue
        R_rel = poses[i - 1, :3, :3].T @ poses[i, :3, :3]
        angles.append(float(np.rad2deg(np.linalg.norm(Rotation.from_matrix(R_rel).as_rotvec()))))
    return np.asarray(angles, dtype=np.float64)


def rms(arr: np.ndarray) -> float:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(arr))))


def pose_diff(T_a: np.ndarray, T_b: np.ndarray) -> tuple[float, float]:
    """Return (translation_err_m, rotation_err_deg) between two 4x4 matrices."""
    t_err = float(np.linalg.norm(T_a[:3, 3] - T_b[:3, 3]))
    dR = T_a[:3, :3] @ T_b[:3, :3].T
    r_err = float(np.rad2deg(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))
    return t_err, r_err


class MockScorer:
    """Lightweight scorer compatible with FoundationPose.scorer.predict(...) calls."""

    def __init__(self, score_fn: Callable | None = None):
        self.score_fn = score_fn
        self.calls = 0

    def predict(self, *args, ob_in_cams=None, **kwargs):
        self.calls += 1
        if ob_in_cams is None:
            if len(args) >= 4:
                ob_in_cams = args[3]
            elif len(args) == 1:
                ob_in_cams = args[0]
        if len(args) >= 3:
            kwargs.setdefault("rgb", args[0])
            kwargs.setdefault("depth", args[1])
            kwargs.setdefault("K", args[2])
        if len(args) >= 5:
            kwargs.setdefault("normal_map", args[4])
        n = 1 if ob_in_cams is None else len(ob_in_cams)
        if self.score_fn is not None:
            return self.score_fn(ob_in_cams=ob_in_cams, **kwargs)
        return torch.full((n,), 0.9, dtype=torch.float32), None


class MockFoundationPose:
    """CPU fake of FoundationPose.estimater.FoundationPose preserving centered-mesh frame."""

    def __init__(
        self,
        model_pts,
        model_normals,
        mesh,
        symmetry_tfs=None,
        scorer=None,
        refiner=None,
        glctx=None,
        debug_dir=None,
        **kwargs,
    ):
        max_xyz = mesh.vertices.max(axis=0)
        min_xyz = mesh.vertices.min(axis=0)
        self.model_center = (min_xyz + max_xyz) / 2.0
        self.mesh_ori = mesh.copy()
        centered = mesh.copy()
        centered.vertices = centered.vertices - self.model_center.reshape(1, 3)
        self.mesh = centered
        self.diameter = float(np.linalg.norm(mesh.extents))
        self.symmetry_tfs = symmetry_tfs
        self.scorer = scorer if scorer is not None else MockScorer()
        self.refiner = refiner
        self.glctx = glctx
        self.debug_dir = debug_dir
        self.pose_last = None

        self.register_calls = 0
        self.track_one_calls = 0
        self.register_masks: list[np.ndarray] = []
        self.track_init_poses: list[np.ndarray] = []

        self.next_reg_pose: np.ndarray | None = make_pose((0.0, 0.0, 0.6))
        self.next_track_pose: np.ndarray | None = make_pose((0.0, 0.0, 0.6))
        self.reg_fn: Callable | None = None
        self.track_fn: Callable | None = None
        self.fail_reg = False
        self.fail_track = False

    def get_tf_to_centered_mesh(self):
        tf = torch.eye(4, dtype=torch.float32)
        tf[:3, 3] = -torch.as_tensor(self.model_center, dtype=torch.float32)
        return tf

    def _to_centered(self, pose_orig: np.ndarray) -> np.ndarray:
        tf = self.get_tf_to_centered_mesh().numpy()
        return np.asarray(pose_orig, dtype=np.float64).reshape(4, 4) @ np.linalg.inv(tf)

    def register(self, K, rgb, depth, ob_mask, ob_id=None, glctx=None, iteration=5):
        self.register_calls += 1
        self.register_masks.append(np.asarray(ob_mask).copy())
        if self.fail_reg:
            raise RuntimeError("mock register failure")
        if self.reg_fn is not None:
            pose = self.reg_fn(self, K=K, rgb=rgb, depth=depth, ob_mask=ob_mask, iteration=iteration)
        else:
            pose = self.next_reg_pose
        pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
        self.pose_last = torch.as_tensor(self._to_centered(pose), dtype=torch.float32).reshape(1, 4, 4)
        return pose.copy()

    def track_one(self, rgb, depth, K, iteration, extra=None):
        self.track_one_calls += 1
        if self.pose_last is not None:
            self.track_init_poses.append(self.pose_last.detach().cpu().numpy().reshape(4, 4).copy())
        if self.fail_track:
            raise RuntimeError("mock track_one failure")
        if self.track_fn is not None:
            pose = self.track_fn(self, rgb=rgb, depth=depth, K=K, iteration=iteration)
        else:
            pose = self.next_track_pose
        pose = np.asarray(pose, dtype=np.float64).reshape(4, 4)
        self.pose_last = torch.as_tensor(self._to_centered(pose), dtype=torch.float32).reshape(1, 4, 4)
        return pose.copy()


class MockCutie:
    """CPU fake of VOT.Cutie supporting both single-object and multi-object contracts."""

    def __init__(
        self,
        label_fn: Callable[[int, dict[int, np.ndarray]], np.ndarray] | None = None,
    ):
        self._label_fn = label_fn
        self.frame_idx = 0
        self.active_masks: dict[int, np.ndarray] = {}
        self.reinitialize_calls: list[tuple[int, int]] = []
        self.track_with_mask_calls = 0
        self.track_mask_calls = 0
        self.shape = None

    def reset(self):
        self.active_masks.clear()
        self.frame_idx = 0

    def initialize(self, init_frame, init_info, mask_visualization_path=None, bbox_visualization_path=None):
        raw = np.asarray(init_info["mask"])
        self.shape = raw.shape[:2]
        self.active_masks.clear()
        for oid in np.unique(raw):
            if oid > 0:
                self.active_masks[int(oid)] = (raw == oid).astype(np.uint8)
        self.frame_idx = 0
        from utils.pose_utils import mask_to_bbox
        return mask_to_bbox(raw > 0)

    def _current_label(self) -> np.ndarray:
        if self._label_fn is not None:
            return self._label_fn(self.frame_idx, self.active_masks)
        label = np.zeros(self.shape, dtype=np.uint8)
        for oid, m in sorted(self.active_masks.items()):
            label[m > 0] = oid
        return label

    def track_mask(self, frame: np.ndarray) -> np.ndarray:
        self.track_mask_calls += 1
        self.frame_idx += 1
        return self._current_label()

    def track_with_mask(self, frame: np.ndarray, mask_visualization_path=None, bbox_visualization_path=None):
        self.track_with_mask_calls += 1
        label = self.track_mask(frame)
        mask = (label > 0).astype(np.uint8)
        from utils.pose_utils import mask_to_bbox
        return mask_to_bbox(mask), mask

    def track(self, frame: np.ndarray, mask_visualization_path=None, bbox_visualization_path=None):
        bbox, _ = self.track_with_mask(frame)
        return bbox

    def reinitialize_object(self, frame: np.ndarray, obj_id: int, mask: np.ndarray):
        self.reinitialize_calls.append((self.frame_idx, int(obj_id)))
        self.active_masks[int(obj_id)] = (np.asarray(mask) > 0).astype(np.uint8)


class MockReDetector:
    """CPU fake implementing src/redetector.py BaseReDetector contract."""

    def __init__(self, detect_fn: Callable):
        self._detect_fn = detect_fn
        self.detect_calls: list[tuple[int, list[int]]] = []
        self._step = 0

    def detect(self, rgb, target_ids, meshes, cam_K=None):
        self._step += 1
        ids = [int(x) for x in target_ids]
        self.detect_calls.append((self._step, ids))
        return self._detect_fn(rgb, ids, meshes, cam_K)


def read_readme_sections(readme_text: str) -> dict[str, str]:
    """Split README.md into {lowercase_heading: body_text} for ## headings."""
    sections: dict[str, str] = {}
    current = "_preamble"
    buf: list[str] = []
    for line in readme_text.splitlines():
        m = re.match(r"^##\s+(.+?)\s*$", line)
        if m:
            sections[current] = "\n".join(buf)
            current = m.group(1).strip().lower()
            buf = []
        else:
            buf.append(line)
    sections[current] = "\n".join(buf)
    return sections
