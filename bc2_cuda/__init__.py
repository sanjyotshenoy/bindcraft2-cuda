"""Native CUDA AlphaFold 2 forward & differentiable design engine for BindCraft2."""
from __future__ import annotations

from typing import Any

__version__ = "0.2.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "BC2BatchedDesignModel": ("bc2_cuda.batched_design", "BC2BatchedDesignModel"),
    "make_batched_differentiable_af2_trunk": ("bc2_cuda.batched_design", "make_batched_differentiable_af2_trunk"),
    "run_batched_campaign": ("bc2_cuda.batched_design", "run_batched_campaign"),
    "BC2DesignModel": ("bc2_cuda.design_step", "BC2DesignModel"),
    "make_differentiable_af2_trunk": ("bc2_cuda.design_step", "make_differentiable_af2_trunk"),
    "BC2ValPredictor": ("bc2_cuda.predictor", "BC2ValPredictor"),
    "configure_cuda_runtime": ("bc2_cuda.runtime", "configure_cuda_runtime"),
    "design_workspace_bytes": ("bc2_cuda.runtime", "design_workspace_bytes"),
    "ensure_cueq_env": ("bc2_cuda.runtime", "ensure_cueq_env"),
    "release_design_workspace": ("bc2_cuda.runtime", "release_design_workspace"),
    "LoadedCheckpoint": ("bc2_cuda.weights", "LoadedCheckpoint"),
    "load_af2_checkpoint_params": ("bc2_cuda.weights", "load_af2_checkpoint_params"),
    "residue_geometry_tables": ("bc2_cuda.weights", "residue_geometry_tables"),
}

__all__ = ["__version__", *_LAZY_EXPORTS.keys()]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    import importlib

    mod = importlib.import_module(mod_name)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val
