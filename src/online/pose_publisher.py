"""ZeroMQ real-time 6-DoF pose stream publisher with optional hand-eye calibration transform.

Uses pre-installed `pyzmq` (zero external dependency additions). Publishes non-blocking
multipart frames `[b"pose", json_utf8_bytes]` so subscribers never stall the tracking loop.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.spatial.transform import Rotation

logger = logging.getLogger(__name__)


def _mat4_to_pos_quat(T: np.ndarray) -> tuple[list[float], list[float]]:
    """Convert a 4x4 SE(3) matrix into ([tx, ty, tz], [qx, qy, qz, qw])."""
    mat = np.asarray(T, dtype=np.float64).reshape(4, 4)
    t = [float(mat[0, 3]), float(mat[1, 3]), float(mat[2, 3])]
    q = Rotation.from_matrix(mat[:3, :3]).as_quat()  # scipy xyzw
    return t, [float(q[0]), float(q[1]), float(q[2]), float(q[3])]


def _validate_and_project_se3(raw: Any, *, strict: bool = True, label: str = "SE(3) 矩阵") -> Optional[np.ndarray]:
    """校验 4x4 刚体变换矩阵（有限性、底行 [0,0,0,1]、SO(3) 正交性与行列式）并经 SVD 投影到精确 SO(3)。"""
    try:
        mat = np.asarray(raw, dtype=np.float64)
    except Exception as exc:
        if strict:
            raise ValueError(f"{label} 无法转换为浮点矩阵：{exc}") from exc
        return None
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        if strict:
            raise ValueError(f"{label} 必须为有限 4x4 矩阵，收到 shape={mat.shape}")
        return None
    if not np.allclose(mat[3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-3):
        if strict:
            raise ValueError(f"{label} 底行必须为 [0, 0, 0, 1]，收到 {mat[3, :].tolist()}")
        return None
    R_raw = mat[:3, :3]
    ortho_err = float(np.linalg.norm(R_raw.T @ R_raw - np.eye(3), ord="fro"))
    det_r = float(np.linalg.det(R_raw))
    if ortho_err > 0.15 or det_r < 0.85 or det_r > 1.15:
        if strict:
            raise ValueError(
                f"{label} 旋转子块非法（ortho_err={ortho_err:.4f}, det={det_r:.4f}）"
            )
        return None
    U, _, Vt = np.linalg.svd(R_raw)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    out = np.eye(4, dtype=np.float64)
    out[:3, :3] = R
    out[:3, 3] = mat[:3, 3]
    return out


def _sanitize_bbox_xywh(raw_box: Any) -> Optional[List[int]]:
    if raw_box is None:
        return None
    try:
        arr = np.asarray(raw_box, dtype=np.float64).reshape(-1)
        if arr.size < 4 or not np.all(np.isfinite(arr[:4])):
            return None
        return [int(round(float(v))) for v in arr[:4]]
    except Exception:
        return None


def load_hand_eye_matrix(path: str | os.PathLike) -> np.ndarray:
    """Load a 4x4 `T_cam_in_base` hand-eye calibration matrix from YAML, JSON, NPY, or TXT."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"手眼标定文件不存在：{p}")
    suf = p.suffix.lower()
    raw = None
    try:
        if suf == ".npy":
            raw = np.load(str(p))
        elif suf == ".json":
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                for k in ("T_cam_in_base", "T_base_cam", "hand_eye", "matrix", "extrinsic"):
                    if k in data:
                        raw = data[k]
                        break
            else:
                raw = data
        elif suf in (".yaml", ".yml"):
            import yaml

            with open(p, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            if isinstance(data, dict):
                for k in ("T_cam_in_base", "T_base_cam", "hand_eye", "matrix", "extrinsic"):
                    if k in data:
                        raw = data[k]
                        break
            else:
                raw = data
        else:
            raw = np.loadtxt(str(p), dtype=np.float64)
    except Exception as exc:
        raise ValueError(f"解析手眼标定文件失败 ({p})：{exc}") from exc

    if raw is None:
        raise ValueError(f"无法从手眼标定文件解析 4x4 矩阵：{p}")
    out = _validate_and_project_se3(raw, strict=True, label="手眼标定矩阵")
    assert out is not None
    return out


class ZeroMQPosePublisher:
    """Non-blocking ZeroMQ PUB publisher for single/multi-object 6-DoF poses."""

    def __init__(
        self,
        endpoint: str,
        *,
        hand_eye_matrix: Optional[np.ndarray] = None,
        topic: str = "pose",
        sndhwm: int = 2,
    ) -> None:
        import zmq

        self.endpoint = str(endpoint).strip()
        if not self.endpoint:
            raise ValueError("ZeroMQPosePublisher endpoint 不能为空")
        self.topic = str(topic).encode("utf-8")
        self.hand_eye: Optional[np.ndarray] = (
            _validate_and_project_se3(hand_eye_matrix, strict=True, label="hand_eye_matrix")
            if hand_eye_matrix is not None
            else None
        )
        self._lock = threading.Lock()
        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.PUB)
        try:
            self._sock.setsockopt(zmq.SNDHWM, int(max(1, sndhwm)))
            self._sock.setsockopt(zmq.LINGER, 0)
            self._sock.bind(self.endpoint)
        except Exception:
            try:
                self._sock.close(linger=0)
            except Exception:
                pass
            self._sock = None
            raise
        self._closed = False
        self._published_count = 0
        logger.info(
            "ZeroMQ 位姿发布已绑定 %s（topic=%s, hand_eye=%s）",
            self.endpoint,
            topic,
            "enabled" if self.hand_eye is not None else "none",
        )

    @property
    def published_count(self) -> int:
        return int(self._published_count)

    def publish(
        self,
        *,
        frame_id: str,
        timestamp: float,
        mode: str,
        fps: float,
        active_objects: List[str],
        per_object_poses: Dict[str, Optional[np.ndarray]],
        per_object_bboxes: Optional[Dict[str, Optional[List[int]]]] = None,
        per_object_fail_counts: Optional[Dict[str, int]] = None,
    ) -> bool:
        """Publish one frame's 6-DoF poses without blocking the caller."""
        import zmq

        objects_payload: Dict[str, Any] = {}
        bboxes_map = per_object_bboxes or {}
        fails_map = per_object_fail_counts or {}
        for name in active_objects:
            pose = per_object_poses.get(name)
            entry: Dict[str, Any] = {
                "valid": False,
                "fail_count": int(fails_map.get(name, 0)),
                "bbox_xywh": _sanitize_bbox_xywh(bboxes_map.get(name)),
            }
            if pose is not None:
                try:
                    mat = _validate_and_project_se3(pose, strict=False, label=f"pose({name})")
                    if mat is not None:
                        t_c, q_c = _mat4_to_pos_quat(mat)
                        if not (np.all(np.isfinite(t_c)) and np.all(np.isfinite(q_c))):
                            mat = None
                    if mat is not None:
                        pose_base_fields: Dict[str, Any] = {}
                        base_ok = True
                        if self.hand_eye is not None:
                            mat_b = self.hand_eye @ mat
                            if not np.all(np.isfinite(mat_b)):
                                base_ok = False
                            else:
                                t_b, q_b = _mat4_to_pos_quat(mat_b)
                                if not (np.all(np.isfinite(t_b)) and np.all(np.isfinite(q_b))):
                                    base_ok = False
                                else:
                                    pose_base_fields = {
                                        "pose_base": mat_b.tolist(),
                                        "position_base_m": t_b,
                                        "quat_base_xyzw": q_b,
                                    }
                        if base_ok:
                            entry["pose_cam"] = mat.tolist()
                            entry["position_cam_m"] = t_c
                            entry["quat_cam_xyzw"] = q_c
                            entry.update(pose_base_fields)
                            entry["valid"] = True
                except Exception as exc_mat:
                    logger.debug("ZeroMQ 忽略异常位姿 (%s): %s", name, exc_mat)
            objects_payload[name] = entry

        ts_val = float(timestamp) if np.isfinite(timestamp) else 0.0
        fps_val = float(fps) if np.isfinite(fps) else 0.0
        msg = {
            "frame_id": str(frame_id),
            "timestamp": ts_val,
            "mode": str(mode),
            "fps": fps_val,
            "has_hand_eye": self.hand_eye is not None,
            "objects": objects_payload,
        }
        payload_bytes = json.dumps(msg, separators=(",", ":"), allow_nan=False).encode("utf-8")

        with self._lock:
            if self._closed or self._sock is None:
                return False
            try:
                self._sock.send_multipart([self.topic, payload_bytes], flags=zmq.NOBLOCK)
                self._published_count += 1
                return True
            except zmq.Again:
                return False
            except Exception as exc:
                logger.debug("ZeroMQ publish skipped: %s", exc)
                return False

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._sock is not None:
                try:
                    self._sock.close(linger=0)
                except Exception:
                    pass
                self._sock = None
