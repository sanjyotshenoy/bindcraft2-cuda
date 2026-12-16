#!/usr/bin/env bash
# Usage: source scripts/activate_spark.sh
if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  echo "Run: source scripts/activate_spark.sh" >&2
  exit 1
fi

_bc2_spark_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${_bc2_spark_root}/.venv/bin/activate"
export BINDCRAFT_WEIGHTS="${BINDCRAFT_WEIGHTS:-${_bc2_spark_root}/weights}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_ALLOCATOR="${XLA_PYTHON_CLIENT_ALLOCATOR:-cuda_async}"
export BC2_UNIFIED_MEM_ADVISE="${BC2_UNIFIED_MEM_ADVISE:-1}"
unset _bc2_spark_root
