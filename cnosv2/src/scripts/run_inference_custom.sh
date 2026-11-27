#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CNOS_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
cd "${CNOS_ROOT}"

python -m src.scripts.inference_custom --template_dir "${OUTPUT_DIR}" --rgb_path "${RGB_PATH}" --mask_path "${MASK_PATH}" --stability_score_thresh 0.8
