"""CPU-only smoke & contract tests for src/eval_model_free_recon.py."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import trimesh

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
for _p in (str(ROOT), str(SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _assert_no_nan_inf(obj, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj!r}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_no_nan_inf(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_no_nan_inf(v, f"{path}[{i}]")


def test_eval_cli_help_and_lazy_imports():
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYOPENGL_PLATFORM"] = "egl"
    proc = subprocess.run(
        [sys.executable, str(SRC_DIR / "eval_model_free_recon.py"), "--help"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"--help failed:\n{proc.stderr}"
    out = proc.stdout + "\n" + proc.stderr
    for flag in (
        "--methods",
        "--include_single_view",
        "--no_single_view",
        "--ycbv_objects",
        "--realsense_seqs",
        "--hand_cream_seq",
        "--skip_ycbv",
        "--skip_realsense",
        "--skip_hand_cream",
        "--skip_pose_eval",
        "--output_dir",
    ):
        assert flag in out, f"Missing CLI flag {flag!r}"

    # Importing src.eval_model_free_recon + parsing args must not import heavy GPU modules
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        f"sys.path.insert(0, {str(SRC_DIR)!r})\n"
        "import eval_model_free_recon as ev\n"
        "p = ev.build_arg_parser()\n"
        "args = p.parse_args([])\n"
        "assert args.methods == 'bundlesdf,tsdf_nvdiffrast,2dgs'\n"
        "for mod in ('torch', 'FoundationPose', 'bundlesdf', 'cnosv2', 'sam2', 'gsplat', 'nvdiffrast', 'kornia'):\n"
        "    assert mod not in sys.modules, f'{mod} eagerly imported at CLI parse time!'\n"
        "print('EVAL_LAZY_OK')\n"
    )
    proc_lazy = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc_lazy.returncode == 0 and "EVAL_LAZY_OK" in proc_lazy.stdout, (
        f"stdout={proc_lazy.stdout}\nstderr={proc_lazy.stderr}"
    )


def test_make_slender_tube_proxy_sequence_contracts():
    from src.eval_model_free_recon import make_slender_tube_proxy_sequence

    seq = make_slender_tube_proxy_sequence(n_frames=8, H=120, W=160, seed=42)
    assert seq["n_frames"] == 8
    assert seq["K"].shape == (3, 3)
    assert seq["rgbs"].shape == (8, 120, 160, 3) and seq["rgbs"].dtype == np.uint8
    assert seq["depths_m"].shape == (8, 120, 160) and seq["depths_m"].dtype == np.float32
    assert seq["masks"].shape == (8, 120, 160) and seq["masks"].dtype == np.uint8
    assert seq["occ_masks_gt"].shape == (8, 120, 160)
    assert seq["gt_ob_in_cam"].shape == (8, 4, 4)
    assert seq["gt_cam_in_obs"].shape == (8, 4, 4)

    for i in range(8):
        fg = seq["masks"][i] > 0
        assert int(fg.sum()) >= 100, f"Frame {i} mask too small"
        fg_depths = seq["depths_m"][i][fg]
        valid_fg = fg_depths[fg_depths > 0.0]
        assert len(valid_fg) >= 50
        assert np.all(np.isfinite(valid_fg))
        assert float(valid_fg.min()) >= 0.03 and float(valid_fg.max()) <= 5.0

    nz = seq["depths_m"][seq["depths_m"] > 0.0]
    assert np.all(np.isfinite(nz))
    assert float(nz.min()) >= 0.03 and float(nz.max()) <= 5.0

    gt_mesh = seq["gt_mesh"]
    assert isinstance(gt_mesh, trimesh.Trimesh)
    assert np.allclose(gt_mesh.extents, [0.0453, 0.1339, 0.0473], atol=0.002)


def test_compute_mesh_metrics_and_rigid_icp_align_fixed_scale():
    from scipy.spatial.transform import Rotation
    from src.eval_model_free_recon import (
        compute_mesh_metrics,
        rigid_icp_align_fixed_scale,
        transform_symmetries_to_ob,
    )

    base = trimesh.creation.box(extents=[0.06, 0.10, 0.14])
    for _ in range(3):
        base = base.subdivide()

    # 1. Identical meshes -> near-zero CD, F@5mm == 1.0, 1 watertight component
    m_same = compute_mesh_metrics(base, base, n_samples=15000, seed=0)
    assert m_same["cd_l1_mm"] < 1.0
    assert m_same["oneway_mean_mm"] < 1.0
    assert m_same["fscore_5mm"] == pytest.approx(1.0)
    assert m_same["fscore_10mm"] == pytest.approx(1.0)
    assert m_same["n_components"] == 1
    assert m_same["is_watertight"] is True
    assert m_same["extent_error_pct"] < 0.1

    # 2. Rigid SE(3) perturbation -> rigid_icp_align_fixed_scale preserves scale=1.0 & recovers alignment
    T_true = np.eye(4, dtype=np.float64)
    T_true[:3, :3] = Rotation.from_euler("xyz", [15.0, -22.0, 10.0], degrees=True).as_matrix()
    T_true[:3, 3] = [0.018, -0.012, 0.025]
    tgt = base.copy()
    tgt.apply_transform(T_true)

    T_est_global, info_global = rigid_icp_align_fixed_scale(base, tgt, T_init=None, n_samples=5000, seed=0)
    assert info_global["mode"] == "global_pca_octahedral_icp"
    R_est = T_est_global[:3, :3]
    assert np.isclose(np.linalg.det(R_est), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.svd(R_est, compute_uv=False), [1.0, 1.0, 1.0], atol=1e-5)

    aligned_global = base.copy()
    aligned_global.apply_transform(T_est_global)
    m_global = compute_mesh_metrics(aligned_global, tgt, n_samples=12000, seed=1)
    assert m_global["cd_l1_mm"] < 1.5
    assert m_global["fscore_5mm"] > 0.98
    assert m_global["extent_error_pct"] < 1.0

    # 3. Constrained ICP from slightly perturbed T_init
    T_pert = T_true.copy()
    T_pert[:3, :3] = T_pert[:3, :3] @ Rotation.from_euler("z", 6.0, degrees=True).as_matrix()
    T_pert[:3, 3] += np.array([0.006, -0.005, 0.004])
    T_est_init, info_init = rigid_icp_align_fixed_scale(base, tgt, T_init=T_pert, n_samples=5000, seed=2)
    assert info_init["mode"] == "constrained_icp_from_init"
    assert np.isclose(np.linalg.det(T_est_init[:3, :3]), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.svd(T_est_init[:3, :3], compute_uv=False), [1.0, 1.0, 1.0], atol=1e-5)

    aligned_init = base.copy()
    aligned_init.apply_transform(T_est_init)
    m_init = compute_mesh_metrics(aligned_init, tgt, n_samples=12000, seed=3)
    assert m_init["cd_l1_mm"] < 1.5
    assert m_init["fscore_5mm"] > 0.98

    # 4. Symmetry transform into ob frame preserves SO(3) and unit axes
    sym_cad = np.stack([np.eye(4), np.diag([-1.0, -1.0, 1.0, 1.0])], axis=0)
    cont_cad = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
    sym_ob, cont_ob = transform_symmetries_to_ob(sym_cad, cont_cad, T_true)
    assert sym_ob is not None and sym_ob.shape == (2, 4, 4)
    assert np.isclose(np.linalg.det(sym_ob[1, :3, :3]), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(cont_ob, axis=1), 1.0, atol=1e-6)


def test_hand_cream_asset_protection_and_benchmark_json_schema():
    from src.eval_model_free_recon import (
        HAND_CREAM_ASSET_DIR,
        HAND_CREAM_ASSET_MESH,
        HAND_CREAM_CACHE_DIR,
        audit_mesh_health,
        main,
    )

    assert HAND_CREAM_ASSET_MESH.is_file(), f"Missing baseline asset {HAND_CREAM_ASSET_MESH}"
    stat_before = HAND_CREAM_ASSET_MESH.stat()

    health = audit_mesh_health(HAND_CREAM_ASSET_MESH)
    expected_keys = {
        "n_verts",
        "n_faces",
        "n_components",
        "is_watertight",
        "raw_uv_components",
        "raw_is_watertight",
        "extents",
        "obb_extents_sorted",
        "diameter_m",
        "has_uv_texture",
        "tex_size",
    }
    assert expected_keys.issubset(health.keys()), f"Missing health keys: {expected_keys - set(health.keys())}"
    assert isinstance(health["n_verts"], int) and health["n_verts"] > 100
    assert isinstance(health["n_faces"], int) and health["n_faces"] > 100
    assert isinstance(health["n_components"], int) and health["n_components"] >= 1
    assert isinstance(health["raw_uv_components"], int) and health["raw_uv_components"] >= 1
    assert isinstance(health["is_watertight"], bool)
    assert isinstance(health["raw_is_watertight"], bool)
    ext = np.asarray(health["extents"], dtype=np.float64)
    assert ext.shape == (3,) and np.all(np.isfinite(ext))
    ext_sorted = np.sort(ext)
    assert 0.02 <= ext_sorted[0] <= 0.08
    assert 0.02 <= ext_sorted[1] <= 0.08
    assert 0.10 <= ext_sorted[2] <= 0.18
    assert 0.10 <= float(health["diameter_m"]) <= 0.25

    # Benchmark must bidirectionally refuse exact, nested, and ancestor paths of protected hand_cream dirs
    for bad_dir in (
        HAND_CREAM_ASSET_MESH.parent,
        HAND_CREAM_ASSET_DIR,
        HAND_CREAM_ASSET_MESH.parent / "nested",
        HAND_CREAM_ASSET_DIR.parent,
        HAND_CREAM_CACHE_DIR,
        HAND_CREAM_CACHE_DIR / "nested",
        HAND_CREAM_CACHE_DIR.parent,
    ):
        with pytest.raises(RuntimeError, match="Refusing to write"):
            main([
                "--output_dir", str(bad_dir),
                "--skip_ycbv", "--skip_realsense", "--skip_hand_cream", "--skip_pose_eval",
            ])

    stat_after = HAND_CREAM_ASSET_MESH.stat()
    assert stat_after.st_mtime_ns == stat_before.st_mtime_ns
    assert stat_after.st_size == stat_before.st_size

    # If benchmark_results.json exists, validate schema & absence of NaN/Inf
    bench_json = ROOT / "results" / "recon_benchmark" / "benchmark_results.json"
    if bench_json.is_file():
        data = json.loads(bench_json.read_text(encoding="utf-8"))
        assert isinstance(data, dict)
        for key in ("metadata", "ycbv", "realsense", "hand_cream"):
            assert key in data, f"Missing top-level key {key!r} in benchmark_results.json"
        _assert_no_nan_inf(data)
        meta = data["metadata"]
        assert isinstance(meta, dict) and isinstance(meta.get("methods"), list) and len(meta["methods"]) >= 1
        if data["hand_cream"] is not None:
            hc = data["hand_cream"]
            assert isinstance(hc.get("existing_asset_audit"), dict)
            assert isinstance(hc.get("methods"), dict) and len(hc["methods"]) >= 1


def test_offline_io_async_writer_submit_failure_and_redetector_scene_contracts(monkeypatch):
    from utils.offline_io import AsyncWriter
    from redetector import CnosReDetector

    # 1. AsyncWriter.submit must release semaphore if pool.submit raises
    aw = AsyncWriter(max_workers=1, max_pending=1)
    try:
        orig_submit = aw._pool.submit
        monkeypatch.setattr(aw._pool, "submit", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("boom")))
        with pytest.raises(RuntimeError, match="boom"):
            aw.submit(lambda: None)
        # Semaphore must not be leaked: a subsequent real submit succeeds without deadlock
        monkeypatch.setattr(aw._pool, "submit", orig_submit)
        ran = []
        aw.submit(ran.append, 1)
        aw.close()
        assert ran == [1]
    finally:
        aw.close(raise_on_error=False)

    # 2. CnosReDetector handles trimesh.Scene safely in _mesh_signature & detect, and honors num_max_dets
    b1 = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    b2 = trimesh.creation.box(extents=[0.1, 0.1, 0.1])
    b2.apply_translation([0.2, 0.0, 0.0])
    sc = trimesh.Scene([b1, b2])
    sig_sc = CnosReDetector._mesh_signature(sc)
    assert sig_sc[0] == len(b1.vertices) + len(b2.vertices)
    assert sig_sc[1] == len(b1.faces) + len(b2.faces)
    assert CnosReDetector._mesh_signature(trimesh.Scene()) == (0, 0, ())
    assert CnosReDetector._as_trimesh(trimesh.Scene()) is None

    import torch

    det = CnosReDetector(conf_threshold=0.5, num_max_dets=1)
    det._loaded = True
    det._device = torch.device("cpu")
    m0 = torch.zeros((48, 64), dtype=torch.bool); m0[4:20, 4:20] = True
    m1 = torch.zeros((48, 64), dtype=torch.bool); m1[20:36, 36:52] = True

    class _FakeDets:
        def __init__(self, raw):
            self.masks = raw["masks"]
        def __len__(self):
            return int(self.masks.shape[0])
        def filter(self, idx):
            self.masks = self.masks[idx]

    class _FakeModel:
        class segmentor_model:
            stability_score_thresh = 0.8
            @staticmethod
            def generate_masks(rgb):
                return {"masks": torch.stack([m0, m1], dim=0)}
        class descriptor_model:
            @staticmethod
            def forward(rgb, detections):
                return torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)

    det._model = _FakeModel()
    det._detections_cls = _FakeDets
    det._metric = lambda q, r: torch.nn.functional.cosine_similarity(q, r, dim=-1).clamp(0.0, 1.0)
    # With num_max_dets=1, target 2 only keeps its top-1 candidate (prop 0, score 0.9),
    # which collides with target 1 (prop 0, score 1.0) -> target 2 is NOT matched to prop 1.
    det._ref_feats_cache[1] = (sig_sc, torch.tensor([[1.0, 0.0]], dtype=torch.float32))
    det._ref_feats_cache[2] = (sig_sc, torch.tensor([[0.9, 0.7]], dtype=torch.float32))
    rgb = np.zeros((48, 64, 3), dtype=np.uint8)
    out_cap1 = det.detect(rgb, [1, 2], {1: sc, 2: sc})
    assert set(out_cap1.keys()) == {1}
    det.num_max_dets = 10
    out_cap10 = det.detect(rgb, [1, 2], {1: sc, 2: sc})
    assert set(out_cap10.keys()) == {1, 2}
