"""CUDA runtime allocator configuration, workspace release, and complex-aligned bucketing."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bindcraft.protein import Protein, ProteinStates


def _preload_wheel_cublas() -> None:
    """Preload pip-bundled libcublas/libcublasLt so prebuilt _core works without a system CUDA toolkit."""
    try:
        import ctypes
        import glob
        import sys
        from pathlib import Path

        lib_dirs = sorted(
            glob.glob(os.path.join(sys.prefix, "lib", "python*", "site-packages", "nvidia", "*", "lib"))
        )
        for lib_name in ("libcublasLt.so.13", "libcublas.so.13", "libcublasLt.so.12", "libcublas.so.12"):
            for d in lib_dirs:
                cand = Path(d) / lib_name
                if cand.is_file():
                    try:
                        ctypes.CDLL(str(cand), mode=ctypes.RTLD_GLOBAL)
                    except OSError:
                        pass
                    break
    except Exception:
        pass


def _preload_cueq_cuda_deps(lib_path: str) -> None:
    """Preload wheel-bundled CUDA libs (e.g., cu13 libcublas/libnvrtc) when absent from system paths."""
    try:
        import ctypes
        import importlib.util
        from pathlib import Path

        spec = importlib.util.find_spec("cuequivariance_ops")
        if spec is None or not spec.submodule_search_locations:
            return
        site_pkgs = Path(spec.submodule_search_locations[0]).parent
        nv_root = site_pkgs / "nvidia"
        if not nv_root.is_dir():
            return
        # Load cu13 libs if cuequivariance-ops-cu13 is installed (cu12 is provided by system module / jax).
        import importlib.metadata as md

        is_cu13 = False
        try:
            md.version("cuequivariance-ops-cu13")
            is_cu13 = True
        except Exception:
            pass
        if not is_cu13:
            return
        for rel in (
            "cu13/lib/libcublasLt.so.13",
            "cu13/lib/libcublas.so.13",
            "cu13/lib/libnvrtc.so.13",
            "cublas/lib/libcublasLt.so.13",
            "cublas/lib/libcublas.so.13",
            "cuda_nvrtc/lib/libnvrtc.so.13",
        ):
            cand = nv_root / rel
            if cand.is_file():
                ctypes.CDLL(str(cand), mode=ctypes.RTLD_GLOBAL)
    except Exception:
        pass


def ensure_cueq_env() -> str | None:
    """Auto-populate BC2_CUEQ_LIB_PATH from installed cuequivariance_ops if present."""
    # cuequivariance-ops-cu12 < 0.14 lacks sm_120 FMHA CUBINs on Blackwell; guard sm_120 automatically
    # while allowing cu12 >= 0.14, cu13 >= 0.14, or explicit user overrides to run on sm_120.
    if "BC2_CUEQ_DISABLE_SM120" not in os.environ:
        try:
            import importlib.metadata as md

            ver = md.version("cuequivariance-ops-cu12")
            parts = tuple(int(x) for x in ver.split(".")[:2])
            if parts < (0, 14):
                os.environ["BC2_CUEQ_DISABLE_SM120"] = "1"
        except Exception:
            pass

    existing = os.environ.get("BC2_CUEQ_LIB_PATH")
    if existing:
        _preload_cueq_cuda_deps(existing)
        return existing
    try:
        import importlib.util
        from pathlib import Path

        spec = importlib.util.find_spec("cuequivariance_ops")
        if spec is not None and spec.submodule_search_locations:
            cand = Path(spec.submodule_search_locations[0]) / "lib" / "libcue_ops.so"
            if cand.is_file():
                os.environ["BC2_CUEQ_LIB_PATH"] = str(cand)
                _preload_cueq_cuda_deps(str(cand))
                return str(cand)
    except Exception:
        pass
    return None


def configure_cuda_runtime() -> dict[str, str]:
    """Configure CUDA async memory pooling and single-worker defaults before JAX initializes.

    Must be called prior to importing `jax` so XLA honors `XLA_PYTHON_CLIENT_ALLOCATOR`.
    Explicit user-provided environment variables are never overwritten.
    """
    applied: dict[str, str] = {}
    if os.environ.get("BC2_CUDA_ASYNC_ALLOCATOR", "1") != "0":
        if "XLA_PYTHON_CLIENT_ALLOCATOR" not in os.environ:
            os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] = "cuda_async"
            applied["XLA_PYTHON_CLIENT_ALLOCATOR"] = "cuda_async"
        if "XLA_PYTHON_CLIENT_PREALLOCATE" not in os.environ:
            os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
            applied["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    if os.environ.get("BC2_DEFAULT_SINGLE_WORKER", "1") != "0":
        if "BINDCRAFT_WORKERS_PER_GPU" not in os.environ:
            os.environ["BINDCRAFT_WORKERS_PER_GPU"] = "1"
            applied["BINDCRAFT_WORKERS_PER_GPU"] = "1"

    _preload_wheel_cublas()
    cueq_path = ensure_cueq_env()
    if cueq_path is not None:
        applied["BC2_CUEQ_LIB_PATH"] = cueq_path

    return applied


def release_design_workspace() -> int:
    """Release transient CUDA design workspace (graphs, staging, Stack, VMM ARENA/keep).

    Immutable resident AF2 checkpoint weights stay loaded on GPU.
    Returns bytes freed (approximate).
    """
    try:
        from bc2_cuda import _core
    except Exception:
        return 0
    before = int(_core.design_workspace_bytes())
    if before > 0:
        _core.release_design_workspace()
    return before


def maybe_release_design_workspace(min_free_gib: float | None = None) -> int:
    """Release transient design workspace before validation only when free VRAM is tight.

    Controlled by `BC2_RELEASE_DESIGN_ON_VAL`:
      - `auto` (default): release only when GPU free VRAM < `BC2_VAL_MIN_FREE_GIB` (default 6.0 GiB),
        preserving captured whole-step CUDA graphs and VMM arenas across trajectories on GPUs with headroom.
      - `1` / `always` / `true`: unconditionally release before validation.
      - `0` / `never` / `false`: never release automatically.
    """
    mode = os.environ.get("BC2_RELEASE_DESIGN_ON_VAL", "auto").strip().lower()
    if mode in ("0", "false", "no", "off", "never"):
        return 0
    if mode in ("1", "true", "yes", "on", "always"):
        return release_design_workspace()

    threshold_gib = (
        float(min_free_gib)
        if min_free_gib is not None
        else float(os.environ.get("BC2_VAL_MIN_FREE_GIB", "6.0"))
    )
    threshold_bytes = int(max(0.0, threshold_gib) * (1024.0 ** 3))
    try:
        from bc2_cuda import _core

        free_bytes, total_bytes = _core.cuda_mem_info()
    except Exception:
        return release_design_workspace()

    if total_bytes > 0 and free_bytes >= threshold_bytes:
        return 0
    return release_design_workspace()


def design_workspace_bytes() -> int:
    """Return approximate GPU bytes currently held by the transient design workspace."""
    try:
        from bc2_cuda import _core
    except Exception:
        return 0
    return int(_core.design_workspace_bytes())


def aligned_total_length(total_len: int, step: int) -> int:
    if step <= 1:
        return total_len
    return -(-total_len // step) * step


def pad_complex_aligned(
    protein_complex: dict[str, "Protein"],
    bucket_size: int = 32,
    target_pad_length: int = 0,
) -> dict[str, "Protein"]:
    """Pad a protein complex so total length L is aligned to a Tensor-Core-friendly multiple.

    - Preserves exact unpadded shapes when `bucket_size <= 1` (required for oracle parity tests).
    - When `BC2_COMPLEX_ALIGN=0`, falls back to BindCraft2's upstream binder-only padding.
    - For single-design-chain complexes (binder + target or binder monomer), aligns total complex
      length L to `step = min(bucket_size, int(BC2_COMPLEX_ALIGN_STEP or 16))` by padding the
      design chain, reducing padding waste on variable-length campaigns while keeping every CUDA
      GEMM/FlashAttention tile aligned and maximizing whole-step CUDA Graph reuse.
    """
    from bindcraft.af2 import padded_prediction_complex
    from bindcraft.protein import ResidueFlags, has_residue_flag

    if bucket_size <= 1 or os.environ.get("BC2_COMPLEX_ALIGN", "1") == "0":
        return padded_prediction_complex(protein_complex, bucket_size, target_pad_length)

    design_chains = [
        name
        for name, protein in protein_complex.items()
        if bool(has_residue_flag(protein.flags, ResidueFlags.DESIGN).any())
    ]
    if len(design_chains) != 1:
        return padded_prediction_complex(protein_complex, bucket_size, target_pad_length)

    design_name = design_chains[0]
    padded: dict[str, "Protein"] = {}
    fixed_total = 0
    for name, protein in protein_complex.items():
        if name == design_name:
            continue
        p = protein.padded_to(target_pad_length)
        padded[name] = p
        fixed_total += len(p)

    design_protein = protein_complex[design_name]
    raw_total = fixed_total + len(design_protein)
    env_step = os.environ.get("BC2_COMPLEX_ALIGN_STEP", "").strip()
    if env_step:
        align_step = max(1, min(int(bucket_size), int(env_step)))
    elif int(bucket_size) <= 16:
        align_step = max(1, int(bucket_size))
    else:
        # 16-aa complex alignment avoids costly L^3 over-padding across variable-length ranges
        # (e.g. PD-L1 [60..100] pads 200->208 instead of 224, saving ~20% L^3 FLOPs; IL-2R 457->464)
        # while our 3-stage XLA decomposition compiles each bucket in ~2s instead of ~25s.
        align_step = min(int(bucket_size), 16)

    target_total = aligned_total_length(raw_total, align_step)
    padded_design_len = max(len(design_protein), target_total - fixed_total)
    padded[design_name] = design_protein.padded_to(padded_design_len)
    return {name: padded[name] for name in protein_complex}


def pad_design_states_aligned(
    protein_states: "ProteinStates",
    bucket_size: int = 32,
    target_pad_length: int = 0,
) -> "ProteinStates":
    return {
        state_name: pad_complex_aligned(protein_complex, bucket_size, target_pad_length)
        for state_name, protein_complex in protein_states.items()
    }
