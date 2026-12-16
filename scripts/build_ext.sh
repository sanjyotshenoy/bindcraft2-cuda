#!/usr/bin/env bash
# Install or build the native bc2_cuda._core XLA FFI extension and, optionally,
# the colabfold-cuda featurisers + resident cf-af2 refolding binary.
#
# By default, attempts to fetch SHA-256-verified prebuilt manylinux_2_28 binaries
# matching this checkout's source hash (no local CUDA toolkit required) and falls
# back cleanly to local nvcc compilation if no matching release exists.
#
# Usage:
#   bash scripts/build_ext.sh                          # fetch prebuilt _core or build sm_80;89;90;120
#   bash scripts/build_ext.sh --with-cf-af2            # also fetch/build cf-af2 refolding binary
#   bash scripts/build_ext.sh --from-source            # force local nvcc compilation
#   bash scripts/build_ext.sh --archs 90               # single-arch fast local build (H100/H200)
#   bash scripts/build_ext.sh --prebuilt-only          # fetch prebuilt only (fail if unavailable)
#   bash scripts/build_ext.sh --help
#
# Environment overrides (equivalent to the flags above):
#   BC2_CUDA_ARCHS, BC2_BUILD_CF_AF2, BC2_FROM_SOURCE, BC2_PREBUILT_ONLY,
#   BC2_PREBUILT_CUDA, BC2_PREBUILT_REPO, BC2_BUILD_DIR, PYTHON_BIN, CMAKE_BIN,
#   BC2_ENABLE_UNIFIED_MEM_ADVISE (ON for DGX Spark / GH200 unified memory).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCHS="${BC2_CUDA_ARCHS:-80;89;90;120}"
BUILD_CF_AF2="${BC2_BUILD_CF_AF2:-0}"
FROM_SOURCE="${BC2_FROM_SOURCE:-0}"
PREBUILT_ONLY="${BC2_PREBUILT_ONLY:-0}"
BUILD_DIR="${BC2_BUILD_DIR:-${ROOT}/build_csrc}"
CMAKE_BIN="${CMAKE_BIN:-$(command -v cmake || true)}"

usage() { sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
fail() { echo "ERROR: $*" >&2; exit 1; }

while (($#)); do
  case "$1" in
    --archs)
      (($# >= 2)) || fail "--archs requires a value such as 90 or '80;89;90;120'"
      ARCHS="$2"; FROM_SOURCE=1; shift ;;
    --with-cf-af2) BUILD_CF_AF2=1 ;;
    --from-source) FROM_SOURCE=1 ;;
    --prebuilt-only) PREBUILT_ONLY=1 ;;
    -h|--help) usage; exit 0 ;;
    *) fail "Unknown option: $1 (see --help)" ;;
  esac
  shift
done

if [[ "${FROM_SOURCE}" == "1" && "${PREBUILT_ONLY}" == "1" ]]; then
  fail "--from-source and --prebuilt-only are mutually exclusive."
fi

# Prefer an explicit interpreter, then this checkout's .venv, then an activated
# environment, then python3 on PATH, so conda/uv/system layouts all work.
if [[ -n "${PYTHON_BIN:-}" ]]; then
  :
elif [[ -x "${ROOT}/.venv/bin/python" ]]; then
  PYTHON_BIN="${ROOT}/.venv/bin/python"
elif [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
  PYTHON_BIN="${VIRTUAL_ENV}/bin/python"
else
  PYTHON_BIN="$(command -v python3 || true)"
fi
[[ -x "${PYTHON_BIN}" ]] || fail "No Python interpreter found. Create .venv, activate your environment, or set PYTHON_BIN=/path/to/python."

[[ -f "${ROOT}/third_party/colabfold-cuda/grad/af2.cuh" ]] || \
  fail "third_party/colabfold-cuda is not checked out. Run: git submodule update --init --recursive"

# Try verified prebuilt release binaries first unless --from-source / --archs was given.
if [[ "${FROM_SOURCE}" != "1" ]]; then
  fetch_args=()
  [[ "${BUILD_CF_AF2}" == "1" ]] && fetch_args+=(--with-cf-af2)
  if "${PYTHON_BIN}" "${ROOT}/scripts/fetch_prebuilt.py" "${fetch_args[@]}"; then
    echo "=== Prebuilt installation complete ==="
    echo "Verify with: bc2-cuda selfcheck"
    exit 0
  fi
  if [[ "${PREBUILT_ONLY}" == "1" ]]; then
    fail "Could not fetch prebuilt binaries and --prebuilt-only was set."
  fi
  echo "Falling back to local source compilation..."
fi

[[ -n "${CMAKE_BIN}" ]] || fail "cmake not found on PATH. Install CMake >= 3.24 or set CMAKE_BIN."
cmake_version="$("${CMAKE_BIN}" --version | head -1 | awk '{print $3}')"
printf '%s\n%s\n' "3.24" "${cmake_version}" | sort -V -C || fail "CMake >= 3.24 is required (found ${cmake_version})."
command -v nvcc >/dev/null || fail "nvcc not found on PATH. Install the CUDA 12.9+ or CUDA 13 toolkit, or wait for prebuilt binaries."
"${PYTHON_BIN}" - <<'PY' || fail "Python dependencies are missing. Run: pip install -e third_party/BindCraft2 && pip install -e \".[cuda12,dev]\"  (or .[cuda13,dev])"
import importlib.util
import sys
missing = [name for name in ("nanobind", "jax") if importlib.util.find_spec(name) is None]
if missing:
    print(f"missing modules: {', '.join(missing)}", file=sys.stderr)
    raise SystemExit(1)
PY

mkdir -p "${ROOT}/tmp"
export TMPDIR="${TMPDIR:-${ROOT}/tmp}"

echo "=== Building bc2_cuda._core (python: ${PYTHON_BIN}, CUDA archs: ${ARCHS}) ==="
"${CMAKE_BIN}" -S "${ROOT}/csrc" -B "${BUILD_DIR}" \
  -DPython_EXECUTABLE="${PYTHON_BIN}" \
  -DCMAKE_CUDA_ARCHITECTURES="${ARCHS}" \
  -DBC2_ENABLE_UNIFIED_MEM_ADVISE="${BC2_ENABLE_UNIFIED_MEM_ADVISE:-OFF}"
"${CMAKE_BIN}" --build "${BUILD_DIR}" -j"${BC2_BUILD_JOBS:-$(nproc)}"
rm -f "${ROOT}/bc2_cuda/_core.srchash"
ls -lh "${ROOT}"/bc2_cuda/_core*.so

if [[ "${BUILD_CF_AF2}" == "1" ]]; then
  cf_archs="${ARCHS//;/ }"
  echo "=== Building colabfold-cuda featurise + cf-af2 (archs: ${cf_archs}) ==="
  bash "${ROOT}/third_party/colabfold-cuda/build.sh" featurise
  bash "${ROOT}/third_party/colabfold-cuda/build.sh" --archs="${cf_archs}" af2
  rm -f "${ROOT}/third_party/colabfold-cuda/cf-af2.srchash"
fi

echo "=== Build complete ==="
echo "Verify with: bc2-cuda selfcheck"
