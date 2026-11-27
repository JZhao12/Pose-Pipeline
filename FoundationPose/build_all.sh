#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)"

cd "${DIR}/mycpp" && mkdir -p build && cd build && cmake .. -DPYTHON_EXECUTABLE="$(which python)" && make -j"$(nproc)"
if [ -d /kaolin ]; then
  cd /kaolin && rm -rf build *egg* && python -m pip install -e . --no-build-isolation
fi
cd "${DIR}/bundlesdf/mycuda" && rm -rf build *egg* && python -m pip install -e . --no-build-isolation

cd "${DIR}"
