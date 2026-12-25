#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
DEFAULT_CONDA_PYTEST="${CONDA_PREFIX:+${CONDA_PREFIX}/bin/pytest}"
PYTEST_BIN="${PYTEST_BIN:-${DEFAULT_CONDA_PYTEST:-$(command -v pytest || echo pytest)}}"

export QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"

MODE="${1:-all-cpu}"
shift || true

cd "${REPO_ROOT}"

case "${MODE}" in
  --contracts-only|contracts-only)
    exec "${PYTEST_BIN}" tests/e2e_online_client/ -m "contract and not realsense and not gpu" -q --tb=short "$@"
    ;;
  --all-cpu|all-cpu)
    exec "${PYTEST_BIN}" tests/e2e_online_client/ -m "not realsense and not gpu" -q --tb=short "$@"
    ;;
  --realsense|realsense)
    exec "${PYTEST_BIN}" tests/e2e_online_client/ -m "realsense" -q --tb=short "$@"
    ;;
  --screenshots|screenshots)
    if [[ -n "${E2E_SCREENSHOT_DIR:-}" ]]; then
      mkdir -p "${E2E_SCREENSHOT_DIR}"
    fi
    exec "${PYTEST_BIN}" tests/e2e_online_client/test_tier4_workflows.py -k "screenshots" -q --tb=short "$@"
    ;;
  *)
    echo "Usage: $0 [--contracts-only | --all-cpu | --realsense | --screenshots] [extra pytest args...]" >&2
    exit 2
    ;;
esac
