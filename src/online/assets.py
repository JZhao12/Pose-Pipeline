"""在线模式物体资产管理（独立于 offline/ 录像目录）。

默认物体目录为 `<repo_root>/assets/objects/<object_name>/mesh/mesh.obj`，
同时也兼容 `<object_name>/mesh/*.{obj,ply}` 与 `<object_name>/*.{obj,ply}`。
"""
import glob
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import trimesh

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_OBJECTS_DIR = os.path.join(REPO_ROOT, "assets", "objects")
DEFAULT_CACHE_DIR = os.path.join(REPO_ROOT, "cache", "templates")


@dataclass(frozen=True)
class ObjectAsset:
    """单个可追踪物体的 CAD 资产描述。"""
    name: str
    root_dir: str
    mesh_path: str


def find_mesh_in_dir(obj_dir: str) -> Optional[str]:
    """在物体目录中按优先级查找 CAD mesh 文件，找不到返回 None。"""
    if not os.path.isdir(obj_dir):
        return None

    candidates = [
        os.path.join(obj_dir, "mesh", "mesh.obj"),
        os.path.join(obj_dir, "mesh.obj"),
    ]
    for path in candidates:
        if os.path.isfile(path):
            return os.path.abspath(path)

    patterns = [
        os.path.join(obj_dir, "mesh", "*.obj"),
        os.path.join(obj_dir, "mesh", "*.ply"),
        os.path.join(obj_dir, "*.obj"),
        os.path.join(obj_dir, "*.ply"),
    ]
    for pat in patterns:
        matches = sorted(glob.glob(pat))
        if matches:
            return os.path.abspath(matches[0])

    return None


def discover_objects(objects_dir: str = DEFAULT_OBJECTS_DIR) -> Dict[str, ObjectAsset]:
    """扫描独立物体资产目录，返回按物体名排序的 `{name: ObjectAsset}`。"""
    objects: Dict[str, ObjectAsset] = {}
    if not objects_dir or not os.path.isdir(objects_dir):
        return objects

    for entry in sorted(os.listdir(objects_dir)):
        if entry.startswith("."):
            continue
        obj_dir = os.path.join(objects_dir, entry)
        if not os.path.isdir(obj_dir):
            continue
        mesh_path = find_mesh_in_dir(obj_dir)
        if mesh_path is None:
            continue
        objects[entry] = ObjectAsset(
            name=entry,
            root_dir=os.path.abspath(obj_dir),
            mesh_path=mesh_path,
        )
    return objects


def mesh_fingerprint(mesh_path: str) -> Dict[str, Any]:
    """返回 mesh 文件的轻量指纹，用于模板/特征缓存失效校验。"""
    abs_path = os.path.abspath(mesh_path)
    st = os.stat(abs_path)
    return {
        "path": abs_path,
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
    }


def load_mesh_as_trimesh(mesh_path: str) -> trimesh.Trimesh:
    """将 `.obj` / `.ply` 加载为单个 `trimesh.Trimesh`（要求米制单位）。"""
    if not os.path.isfile(mesh_path):
        raise FileNotFoundError(f"找不到物体网格文件：{mesh_path}")
    mesh = trimesh.load(mesh_path, force="mesh")
    if isinstance(mesh, trimesh.Scene):
        mesh = trimesh.util.concatenate(mesh.dump())
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0:
        raise ValueError(f"网格文件无效或无顶点：{mesh_path}")
    max_extent = float(np.max(mesh.extents))
    if max_extent > 5.0:
        logging.warning(
            f"{mesh_path}: mesh 最大边长 {max_extent:.2f}，疑似毫米单位；"
            f"在线追踪流水线要求 mesh 单位为米"
        )
    return mesh
