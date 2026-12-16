#!/usr/bin/env bash
# Install, build and smoke-test on NVIDIA DGX Spark (aarch64 GB10, CUDA 13).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCH="${BC2_SPARK_ARCH:-121}"
DOWNLOAD_WEIGHTS=1
TESTS=smoke
CONSTRAINTS=""

usage() {
  cat <<'HELP'
Usage: bash scripts/build_spark.sh [options]

Initializes missing submodules, installs both editable packages in .venv, downloads
AlphaFold weights, builds the native binaries and runs a focused GPU smoke test.
Requires an accessible GB10 GPU, CUDA 13 nvcc, a C++ compiler, CMake >=3.24 and uv.
New environments use uv-managed Python 3.12, including its development headers.
Existing usable environments are preserved and their dependencies checked.

  --skip-weights          Use existing weights; do not download them
  --skip-tests            Run installation/GPU checks but skip model tests
  --full-tests            Run all pytest modules (some need oracle fixtures)
  --constraints PATH     Constrain Python packages to a saved requirements file
  --arch 121|120         CUDA target (default 121); 120 is an explicit fallback
  -h, --help             Show this help

BINDCRAFT_WEIGHTS defaults to <repo>/weights. Tests currently require checkpoints
under <repo>/weights/alphafold, even when the runtime uses another weights path.
BC2_BUILD_JOBS controls CMake build parallelism (default: nproc).
HELP
}

fail() { echo "ERROR: $*" >&2; exit 1; }

while (($#)); do
  case "$1" in
    --skip-weights) DOWNLOAD_WEIGHTS=0 ;;
    --skip-tests) TESTS=none ;;
    --full-tests) TESTS=full ;;
    --constraints)
      (($# >= 2)) || fail "--constraints requires a file path"
      [[ -f "$2" ]] || fail "Constraints file not found: $2"
      CONSTRAINTS="$(realpath "$2")"
      shift ;;
    --arch)
      (($# >= 2)) || fail "--arch requires 121 or 120"
      ARCH="$2"
      shift ;;
    -h|--help) usage; exit 0 ;;
    *) fail "Unknown option: $1 (see --help)" ;;
  esac
  shift
done
[[ "$ARCH" == 121 || "$ARCH" == 120 ]] || fail "Supported Spark targets are 121 and 120"
cd "$ROOT"

for cmd in git uv nvcc nvidia-smi cmake g++; do
  command -v "$cmd" >/dev/null || fail "Missing prerequisite: $cmd. Install it and rerun this script."
done
[[ "$(uname -m)" == aarch64 ]] || fail "This script targets aarch64 DGX Spark; use scripts/build_ext.sh on other hosts."
[[ "$(nvcc --version)" == *"release 13."* ]] || fail "Spark setup requires CUDA 13 nvcc on PATH."
[[ "$(nvcc --list-gpu-code)" == *"sm_${ARCH}"* ]] || fail "nvcc does not support sm_${ARCH}; install CUDA 13 or explicitly try --arch 120."

echo "=== DGX Spark environment ==="
nvcc --version
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
# Initialize only missing checkouts; preserve developers' existing submodule branches.
[[ -f third_party/BindCraft2/pyproject.toml ]] || git submodule update --init --recursive -- third_party/BindCraft2
[[ -f third_party/colabfold-cuda/build.sh ]] || git submodule update --init --recursive -- third_party/colabfold-cuda
[[ -f third_party/colabfold-cuda/cpp/featurise/featurise.cpp ]] || git -C third_party/colabfold-cuda submodule update --init --recursive -- cpp

PYTHON_BIN="${ROOT}/.venv/bin/python"
if [[ ! -e "${ROOT}/.venv" ]]; then
  uv venv --managed-python --python 3.12 "${ROOT}/.venv"
fi
[[ -x "$PYTHON_BIN" ]] || fail ".venv exists but has no working Python. Move it aside and rerun to create a managed environment."
"$PYTHON_BIN" - <<'PY'
import sys
import sysconfig
from pathlib import Path
if sys.version_info < (3, 12):
    raise SystemExit("Python >=3.12 is required. Move .venv aside and rerun setup.")
if not (Path(sysconfig.get_path("include")) / "Python.h").is_file():
    raise SystemExit("Python development headers are missing. Install matching headers, or move .venv aside and rerun setup to use managed Python.")
PY

install_args=()
[[ -z "$CONSTRAINTS" ]] || install_args+=(--constraint "$CONSTRAINTS")
echo "=== Installing CUDA 13 Python dependencies ==="
# Upstream's cuda13 extra pins an older cuEquivariance; use its base package and
# let this project's cuda13 extra select a single consistent dependency set.
uv pip install --python "$PYTHON_BIN" "${install_args[@]}" \
  -e "${ROOT}/third_party/BindCraft2" -e "${ROOT}[cuda13,dev]"
uv pip check --python "$PYTHON_BIN"

export BINDCRAFT_WEIGHTS="${BINDCRAFT_WEIGHTS:-${ROOT}/weights}"
export XLA_PYTHON_CLIENT_ALLOCATOR="${XLA_PYTHON_CLIENT_ALLOCATOR:-cuda_async}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export BC2_UNIFIED_MEM_ADVISE="${BC2_UNIFIED_MEM_ADVISE:-1}"
# Fail on CPU fallback before downloading weights or doing expensive compilation.
"$PYTHON_BIN" - <<'PY'
from bc2_cuda.runtime import configure_cuda_runtime
configure_cuda_runtime()
import jax
import jax.numpy as jnp
if jax.default_backend() != "gpu":
    raise SystemExit("JAX has no GPU backend; check driver access and CUDA libraries.")
x = jnp.ones((16, 16), dtype=jnp.float32)
assert float((x @ x).block_until_ready()[0, 0]) == 16.0
print(f"JAX {jax.__version__}: {jax.devices()}", flush=True)
PY

if ((DOWNLOAD_WEIGHTS)); then
  "${ROOT}/.venv/bin/bindcraft" fetch-weights
fi

mkdir -p "${ROOT}/tmp" "${ROOT}/logs"
export TMPDIR="${TMPDIR:-${ROOT}/tmp}"
echo "=== Building cf-af2 and featurisers for sm_${ARCH} ==="
# The af2 build already builds all required CPU featurisers.
bash "${ROOT}/third_party/colabfold-cuda/build.sh" --archs="${ARCH}" af2

echo "=== Building bc2_cuda._core for sm_${ARCH} ==="
cmake -S "${ROOT}/csrc" -B "${ROOT}/build_spark" \
  -DPython_EXECUTABLE="$PYTHON_BIN" \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
  -DBC2_ENABLE_UNIFIED_MEM_ADVISE=ON
cmake --build "${ROOT}/build_spark" -j"${BC2_BUILD_JOBS:-$(nproc)}"
"${ROOT}/.venv/bin/bc2-cuda" selfcheck

# Save exact installed package versions alongside the build identity for benchmarks.
uv pip freeze --python "$PYTHON_BIN" --exclude-editable > "${ROOT}/logs/spark-requirements.txt"
{
  date -u +%FT%TZ
  uname -a
  "$PYTHON_BIN" --version
  git rev-parse HEAD
  git submodule status --recursive
  nvcc --version
  nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader
  echo "CUDA architecture: ${ARCH}"
} > "${ROOT}/logs/spark-environment.txt"

if [[ "$TESTS" != none ]]; then
  [[ -f "${ROOT}/weights/alphafold/params_model_1_multimer_v3.npz" ]] || \
    fail "Model tests require repo/weights/alphafold. Download weights, link your existing checkpoint directory there, or use --skip-tests."
  if [[ "$TESTS" == full ]]; then
    echo "=== Full regression suite (oracle-dependent tests may skip) ==="
    "$PYTHON_BIN" -m pytest -v -rs tests
  else
    echo "=== Native design and ProteinMPNN smoke tests ==="
    "$PYTHON_BIN" -m pytest -v -s \
      tests/test_weight_mapping.py::test_residue_geometry_tables \
      'tests/test_weight_mapping.py::test_checkpoint_mapping_completeness[model_1_multimer_v3]' \
      tests/test_phase_a_pipeline.py::test_design_workspace_release_and_fast_mpnn_gpu
  fi
fi

echo "=== Spark setup complete (sm_${ARCH}) ==="
echo "Activate with: source scripts/activate_spark.sh"
echo "Package versions and hardware details: logs/spark-{requirements,environment}.txt"
