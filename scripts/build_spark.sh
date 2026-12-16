#!/usr/bin/env bash
# Phase 5: Build & verify bindcraft2-cuda on NVIDIA DGX Spark (aarch64 GB10, CUDA 13.0, sm_121).
# Falls back to sm_120 (PTX-compatible Blackwell) automatically if nvcc flags an sm_121 edge case.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ARCH="${BC2_SPARK_ARCH:-121}"
FALLBACK_ARCH="120"

echo "=== DGX Spark Environment ==="
uname -m
nvcc --version
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader

if [[ ! -d "${ROOT}/.venv" ]]; then
  echo "=== Creating Python 3.12 .venv for DGX Spark (aarch64) ==="
  uv venv --seed --python 3.12 "${ROOT}/.venv"
  (uv pip install --python "${ROOT}/.venv/bin/python" -e "${ROOT}/third_party/BindCraft2[cuda13]" \
    nanobind pytest nvidia-ml-py && \
   uv pip install --python "${ROOT}/.venv/bin/python" --no-deps --upgrade \
    "cuequivariance-ops-cu13>=0.14.0" "cuequivariance-jax>=0.14.0") || \
  (uv pip install --python "${ROOT}/.venv/bin/python" -e "${ROOT}/third_party/BindCraft2[cuda12]" \
    nanobind pytest nvidia-ml-py && \
   uv pip install --python "${ROOT}/.venv/bin/python" --no-deps --upgrade \
    "cuequivariance-ops-cu12>=0.14.0" "cuequivariance-jax>=0.14.0")
fi

echo "=== Step 1: Building colabfold-cuda CPU featurisers ==="
bash "${ROOT}/third_party/colabfold-cuda/build.sh" featurise

echo "=== Step 2: Building colabfold-cuda cf-af2 for sm_${ARCH} (fallback sm_${FALLBACK_ARCH}) ==="
if ! bash "${ROOT}/third_party/colabfold-cuda/build.sh" --archs="${ARCH}" af2; then
  echo "WARN: sm_${ARCH} build failed for cf-af2; retrying with sm_${FALLBACK_ARCH}..."
  ARCH="${FALLBACK_ARCH}"
  bash "${ROOT}/third_party/colabfold-cuda/build.sh" --archs="${ARCH}" af2
fi

echo "=== Step 3: Recording & verifying colabfold-cuda gate.py baseline on DGX Spark ==="
python3 "${ROOT}/third_party/colabfold-cuda/af2/gate.py" --write
python3 "${ROOT}/third_party/colabfold-cuda/af2/gate.py"

echo "=== Step 4: Building bc2_cuda._core for sm_${ARCH} ==="
cmake -S "${ROOT}/csrc" -B "${ROOT}/build_spark" \
  -DPython_EXECUTABLE="${ROOT}/.venv/bin/python" \
  -DCMAKE_CUDA_ARCHITECTURES="${ARCH}" \
  -DBC2_ENABLE_UNIFIED_MEM_ADVISE=ON
cmake --build "${ROOT}/build_spark" -j"$(nproc)"
ls -lh "${ROOT}"/bc2_cuda/_core*.so

echo "=== Step 5: Running CPU + GPU verification suite on DGX Spark ==="
export BINDCRAFT_WEIGHTS="${BINDCRAFT_WEIGHTS:-${ROOT}/weights}"
export XLA_PYTHON_CLIENT_ALLOCATOR="${XLA_PYTHON_CLIENT_ALLOCATOR:-cuda_async}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export BC2_ENABLE_CUDA_GRAPHS="${BC2_ENABLE_CUDA_GRAPHS:-1}"
export BC2_UNIFIED_MEM_ADVISE="${BC2_UNIFIED_MEM_ADVISE:-1}"
export BC2_AUTO_LOW_VRAM="${BC2_AUTO_LOW_VRAM:-1}"
export BC2_USE_CUEQ="${BC2_USE_CUEQ:-1}"  # Auto-falls back to pure C++/CUDA fused backup on sm_121 / aarch64
export BC2_CF_AF2_REFOLD="${BC2_CF_AF2_REFOLD:-1}"
export BC2_CF_AF2_PRECISION="${BC2_CF_AF2_PRECISION:-fp16}"
export BC2_CACHE_BF16_WEIGHTS="${BC2_CACHE_BF16_WEIGHTS:-1}"
"${ROOT}/.venv/bin/python" -m pytest -v -s \
  tests/test_weight_mapping.py \
  tests/test_phase_a_pipeline.py \
  tests/test_milestone1_remat.py \
  tests/test_milestone2_cueq_and_fused.py \
  tests/test_val_parity.py \
  tests/test_cf_af2_val_parity.py \
  tests/test_grad_parity.py \
  tests/test_e2e_campaign.py \
  tests/test_scheduler.py \
  tests/test_batched_design.py \
  tests/test_dropout_whole_graph.py \
  tests/test_keep_and_blackwell_cueq.py

echo "=== DGX Spark build & verification complete (sm_${ARCH}) ==="
