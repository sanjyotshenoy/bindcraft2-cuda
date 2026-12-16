#!/usr/bin/env bash
# Build native bc2_cuda._core XLA FFI extension and optional colabfold-cuda cf-af2 binary.
#
# Usage:
#   bash scripts/build_ext.sh                       # builds _core for sm_80;89;90;120 using .venv
#   BC2_CUDA_ARCHS="90" bash scripts/build_ext.sh   # single-arch fast build (H100/H200)
#   BC2_BUILD_CF_AF2=1 bash scripts/build_ext.sh    # also rebuild colabfold-cuda featurise + cf-af2
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-${ROOT}/.venv/bin/python}"
ARCHS="${BC2_CUDA_ARCHS:-80;89;90;120}"
BUILD_DIR="${BC2_BUILD_DIR:-${ROOT}/build_csrc}"
CMAKE_BIN="${CMAKE_BIN:-$(command -v cmake || echo /usr/bin/cmake)}"

mkdir -p "${ROOT}/tmp"
export TMPDIR="${TMPDIR:-${ROOT}/tmp}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  echo "ERROR: Python interpreter not found at ${PYTHON_BIN}. Set PYTHON_BIN=/path/to/python." >&2
  exit 1
fi

echo "=== Building bc2_cuda._core (CUDA archs: ${ARCHS}) ==="
"${CMAKE_BIN}" -S "${ROOT}/csrc" -B "${BUILD_DIR}" \
  -DPython_EXECUTABLE="${PYTHON_BIN}" \
  -DCMAKE_CUDA_ARCHITECTURES="${ARCHS}" \
  -DBC2_ENABLE_UNIFIED_MEM_ADVISE="${BC2_ENABLE_UNIFIED_MEM_ADVISE:-OFF}"
"${CMAKE_BIN}" --build "${BUILD_DIR}" -j"$(nproc)"
ls -lh "${ROOT}"/bc2_cuda/_core*.so

if [[ "${BC2_BUILD_CF_AF2:-0}" == "1" ]]; then
  echo "=== Building colabfold-cuda featurise + cf-af2 (archs: ${ARCHS//;/,}) ==="
  bash "${ROOT}/third_party/colabfold-cuda/build.sh" featurise
  bash "${ROOT}/third_party/colabfold-cuda/build.sh" --archs="${ARCHS//;/,}" af2
fi

echo "=== Build complete ==="
