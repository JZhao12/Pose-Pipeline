#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CNOS_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${CNOS_ROOT}"

export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export LIGHTING_ITENSITY="${LIGHTING_ITENSITY:-1.0}" # lighting intensity
export RADIUS="${RADIUS:-0.4}" # distance to camera
python -m src.poses.pyrender "${CAD_PATH}" ./src/poses/predefined_poses/obj_poses_level0.npy "${OUTPUT_DIR}" 0 False "${LIGHTING_ITENSITY}" "${RADIUS}"
