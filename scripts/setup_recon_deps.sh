#!/usr/bin/env bash
set -euo pipefail

# Idempotent dependency setup & verification script for Pose-Pipeline's
# model-free 3D reconstruction & pose estimation modules.
#
# Usage:
#   bash scripts/setup_recon_deps.sh
#   INSTALL_SAM3D=1 HF_TOKEN=... bash scripts/setup_recon_deps.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEFAULT_CONDA_PY="${CONDA_PREFIX:+${CONDA_PREFIX}/bin/python}"
PIPELINE_PY="${PIPELINE_PY:-${DEFAULT_CONDA_PY:-$(command -v python3 || command -v python)}}"
CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"

if [[ ! -x "${PIPELINE_PY}" ]]; then
  echo "[ERROR] Expected Python at ${PIPELINE_PY}" >&2
  exit 1
fi

echo "=== [1/4] Verifying pinned core packages in pipeline env ==="
"${PIPELINE_PY}" - <<'PY'
import importlib
import importlib.metadata
import sys

expected_prefixes = {
    "torch": "2.8.0",
    "torchvision": "0.23.0",
    "pytorch3d": "0.7.9",
    "nvdiffrast": "0.4.0",
    "hydra": "1.3.8",
    "open3d": "0.18.0",
    "trimesh": "4.2.2",
    "kornia": "0.7.2",
}
dist_aliases = {
    "hydra": "hydra-core",
}
required_modules = ["sam2", "cutie", "xatlas", "scipy", "skimage"]

for pkg, prefix in expected_prefixes.items():
    mod = importlib.import_module(pkg)
    ver = getattr(mod, "__version__", None)
    if not ver or ver == "unknown":
        try:
            ver = importlib.metadata.version(dist_aliases.get(pkg, pkg))
        except importlib.metadata.PackageNotFoundError:
            ver = "unknown"
    if ver == "unknown" or not str(ver).startswith(prefix):
        raise RuntimeError(f"Pinned package mismatch for {pkg}: got {ver}, expected {prefix}*")
    print(f"  OK: {pkg} == {ver}")

for mod_name in required_modules:
    importlib.import_module(mod_name)
    print(f"  OK: {mod_name} importable")
PY

echo "=== [2/4] Checking / installing gsplat==1.5.3 (without touching core pins) ==="
if ! "${PIPELINE_PY}" -c "import gsplat; assert getattr(gsplat, '__version__', '').startswith('1.5.')" 2>/dev/null; then
  echo "Installing gsplat==1.5.3 with --no-build-isolation --no-deps ..."
  CUDA_HOME="${CUDA_HOME}" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
    "${PIPELINE_PY}" -m pip install --no-build-isolation --no-deps "gsplat==1.5.3"
  "${PIPELINE_PY}" -c "import numpy as np; major=int(np.__version__.split('.')[0]); assert major < 2, f'numpy bumped to {np.__version__}'"
else
  echo "  OK: gsplat already installed ($("${PIPELINE_PY}" -c 'import gsplat; print(gsplat.__version__)'))"
fi

echo "=== [2b/4] Verifying gsplat 2DGS CUDA kernel compilation & execution ==="
CUDA_HOME="${CUDA_HOME}" TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
"${PIPELINE_PY}" - <<'PY'
import torch
import gsplat
import gsplat.rendering as gr

print("  gsplat version:", getattr(gsplat, "__version__", "unknown"))
assert hasattr(gr, "rasterization_2dgs"), "gsplat.rendering.rasterization_2dgs not found"
if not torch.cuda.is_available():
    print("  [WARN] CUDA not available in current shell; skipping GPU rasterization_2dgs check.")
else:
    device = "cuda"
    N = 32
    means = torch.tensor([[0.0, 0.0, 0.5]], device=device).repeat(N, 1).requires_grad_(True)
    quats = torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=device).repeat(N, 1).requires_grad_(True)
    scales = torch.full((N, 3), 0.02, device=device, requires_grad=True)
    opacities = torch.full((N,), 0.8, device=device, requires_grad=True)
    colors = torch.full((N, 3), 0.5, device=device, requires_grad=True)
    viewmats = torch.eye(4, device=device)[None]
    Ks = torch.tensor([[[500.0, 0.0, 32.0], [0.0, 500.0, 32.0], [0.0, 0.0, 1.0]]], device=device)
    out = gr.rasterization_2dgs(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors[None],
        viewmats=viewmats,
        Ks=Ks,
        width=64,
        height=64,
        near_plane=0.005,
        far_plane=10.0,
        packed=False,
        render_mode="RGB+ED",
        distloss=True,
        depth_mode="expected",
    )
    loss = out[0].sum() + out[1].sum() + out[2].sum() + out[4].sum()
    loss.backward()
    assert means.grad is not None and torch.isfinite(means.grad).all()
    print(f"  OK: gsplat.rendering.rasterization_2dgs verified on {torch.cuda.get_device_name(0)}")
PY

echo "=== [3/4] Pre-caching & verifying kornia LoFTR weights ==="
"${PIPELINE_PY}" - <<'PY'
import kornia.feature as KF
matcher = KF.LoFTR(pretrained="outdoor")
del matcher
print("  OK: kornia.feature.LoFTR(pretrained='outdoor') cached and loadable")
PY

echo "=== [4/4] Checking optional SAM 3D Objects status (never modifying pipeline env) ==="
"${PIPELINE_PY}" - <<'PY'
from huggingface_hub import HfApi
import os

api = HfApi(token=os.environ.get("HF_TOKEN"))
try:
    info = api.model_info("facebook/sam-3d-objects")
    print(f"  HF facebook/sam-3d-objects: gated={info.gated}")
    if info.gated and not os.environ.get("HF_TOKEN"):
        print("  [INFO] facebook/sam-3d-objects is manually gated; set HF_TOKEN after requesting access on HuggingFace.")
except Exception as exc:
    print(f"  [INFO] Could not query HF facebook/sam-3d-objects ({type(exc).__name__}: {exc})")
PY

if [[ "${INSTALL_SAM3D:-0}" == "1" ]]; then
  SAM3D_DIR="${SAM3D_DIR:-${REPO_ROOT}/third_party/sam-3d-objects}"
  mkdir -p "$(dirname "${SAM3D_DIR}")"
  if [[ ! -d "${SAM3D_DIR}/.git" ]]; then
    git clone --depth 1 https://github.com/facebookresearch/sam-3d-objects.git "${SAM3D_DIR}"
  else
    echo "  OK: ${SAM3D_DIR} already cloned"
  fi
  echo "  [INFO] Follow ${SAM3D_DIR}/doc/setup.md to create isolated conda env 'sam3d' (do NOT install into pipeline)."
fi

echo "=== Re-verifying pinned core packages ==="
"${PIPELINE_PY}" - <<'PY'
import torch, torchvision, pytorch3d, nvdiffrast, hydra, open3d, trimesh, xatlas, sam2, cutie
assert torch.__version__.startswith("2.8.0"), torch.__version__
assert torchvision.__version__.startswith("0.23.0"), torchvision.__version__
assert pytorch3d.__version__.startswith("0.7.9"), pytorch3d.__version__
assert nvdiffrast.__version__.startswith("0.4.0"), nvdiffrast.__version__
assert hydra.__version__.startswith("1.3.8"), hydra.__version__
assert open3d.__version__.startswith("0.18.0"), open3d.__version__
assert trimesh.__version__.startswith("4.2.2"), trimesh.__version__
print("  ALL PINNED PACKAGES INTACT.")
PY
