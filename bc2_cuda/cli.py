"""CLI entrypoint rebinding BindCraft2's design, MPNN, and validation pipeline to native CUDA."""
from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from pathlib import Path

from bc2_cuda.runtime import configure_cuda_runtime, ensure_cueq_env, maybe_release_design_workspace


@contextmanager
def patch_bindcraft_cuda(use_bf16: bool = True, accelerate_design: bool = True):
    """Temporarily rebind BindCraft2's AF2 trunk, MPNN sampler, and async stage to bc2_cuda."""
    import bindcraft.campaign as campaign
    import bindcraft.trajectory as trajectory
    from bc2_cuda.async_stage import run_gradient_design_stage_async
    from bc2_cuda.design_step import BC2DesignModel
    from bc2_cuda.mpnn_fast import FastProteinMPNNModel
    from bc2_cuda.predictor import BC2ValPredictor

    original_cls = campaign.AlphaFoldDesignModel
    original_mpnn_cls = campaign.ProteinMPNNSequenceModel
    original_grad_stage = trajectory.run_gradient_design_stage
    original_redesign = campaign.redesign_and_validate_binders
    original_len_bucket = campaign.campaign_length_bucket

    def _cuda_factory(*args, **kwargs):
        if kwargs.get("dropout", True) is False and kwargs.get("models") is None:
            return BC2ValPredictor(*args, use_bf16=use_bf16, **kwargs)
        if accelerate_design:
            return BC2DesignModel(*args, use_bf16=use_bf16, **kwargs)
        return original_cls(*args, **kwargs)

    def _redesign_with_workspace_release(*args, **kwargs):
        maybe_release_design_workspace()
        return original_redesign(*args, **kwargs)

    def _cuda_campaign_length_bucket(settings: dict) -> int:
        if settings.get("length_bucket_size") is not None:
            return int(settings["length_bucket_size"])
        # Fixed-length campaigns (e.g. binder_lengths=[64, 64] or [70, 70]) only need 8-aa
        # Tensor-Core / sm_120 FMHA alignment (179->184, 457->464), cutting L^3 padding FLOPs
        # without sacrificing graph reuse. Variable-length ranges keep 32-aa bucketing.
        bl = settings.get("binder_lengths")
        if isinstance(bl, (list, tuple)) and len(bl) == 2 and int(bl[0]) == int(bl[1]):
            return 8
        return int(original_len_bucket(settings))

    campaign.AlphaFoldDesignModel = _cuda_factory  # type: ignore[assignment]
    if os.environ.get("BC2_FAST_MPNN", "1") != "0":
        campaign.ProteinMPNNSequenceModel = FastProteinMPNNModel  # type: ignore[assignment]
    if os.environ.get("BC2_ASYNC_DESIGN_STAGE", "1") != "0":
        trajectory.run_gradient_design_stage = run_gradient_design_stage_async  # type: ignore[assignment]
    campaign.redesign_and_validate_binders = _redesign_with_workspace_release  # type: ignore[assignment]
    if os.environ.get("BC2_COMPLEX_ALIGN", "1") != "0":
        campaign.campaign_length_bucket = _cuda_campaign_length_bucket  # type: ignore[assignment]
    try:
        yield
    finally:
        campaign.AlphaFoldDesignModel = original_cls
        campaign.ProteinMPNNSequenceModel = original_mpnn_cls
        trajectory.run_gradient_design_stage = original_grad_stage
        campaign.redesign_and_validate_binders = original_redesign
        campaign.campaign_length_bucket = original_len_bucket


# Backward-compatible alias for Phase 2 callers.
patch_bindcraft_validation_predictor = patch_bindcraft_cuda


def _run_selfcheck() -> int:
    """Print environment, native extension, cuEquivariance, cf-af2, and GPU readiness."""
    from bc2_cuda import __version__

    print(f"bc2-cuda {__version__}")
    print(f"python   : {sys.executable}")

    # 1. Native _core extension
    core_ok = False
    try:
        from bc2_cuda import _core

        core_ok = True
        print(f"_core    : OK ({Path(_core.__file__).name})")
    except Exception as exc:
        print(f"_core    : MISSING/ERROR ({exc})")

    # 2. Optional cuEquivariance discovery
    cueq_path = ensure_cueq_env()
    cueq_ver = "not installed"
    try:
        import importlib.metadata as md

        for dist_name in ("cuequivariance-ops-cu13", "cuequivariance-ops-cu12"):
            try:
                cueq_ver = f"{dist_name}=={md.version(dist_name)}"
                break
            except Exception:
                pass
    except Exception:
        pass
    print(
        f"cuEq     : {cueq_ver} | lib={cueq_path or 'none'} | "
        f"disable_sm120={os.environ.get('BC2_CUEQ_DISABLE_SM120', '0')}"
    )

    # 3. Resident cf-af2 binary & AF2 weights
    from bc2_cuda.cf_af2_predictor import find_cf_af2_binary

    repo_root = Path(__file__).resolve().parent.parent
    cf_bin = find_cf_af2_binary()
    weights_dir = Path(os.environ.get("BINDCRAFT_WEIGHTS", str(repo_root / "weights"))) / "alphafold"
    n_npz = len(list(weights_dir.glob("params_model_*.npz"))) if weights_dir.is_dir() else 0
    print(f"cf-af2   : {'OK' if cf_bin is not None else 'missing'} ({cf_bin or repo_root / 'third_party/colabfold-cuda/cf-af2'})")
    print(f"weights  : {n_npz} AF2 .npz checkpoints in {weights_dir}")

    # 4. JAX / GPU check
    try:
        import jax

        devs = jax.devices()
        print(f"jax      : {jax.__version__} | backend={jax.default_backend()} | devices={[str(d) for d in devs]}")
    except Exception as exc:
        print(f"jax      : ERROR ({exc})")

    return 0 if core_ok else 1


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)

    if args and args[0] in ("--version", "-V"):
        from bc2_cuda import __version__

        print(f"bc2-cuda {__version__}")
        return 0

    if args and args[0] == "selfcheck":
        configure_cuda_runtime()
        return _run_selfcheck()

    # Configure XLA cuda_async allocator and single-worker default BEFORE importing JAX/BindCraft2.
    configure_cuda_runtime()

    from bindcraft import cli as bc_cli

    use_bf16 = os.environ.get("BC2_CUDA_BF16", "1") != "0"
    accelerate_design = os.environ.get("BC2_CUDA_DESIGN", "1") != "0"
    with patch_bindcraft_cuda(use_bf16=use_bf16, accelerate_design=accelerate_design):
        if argv is not None:
            old_argv = sys.argv
            sys.argv = ["bc2-cuda", *argv]
            try:
                return int(bc_cli.main() or 0)
            finally:
                sys.argv = old_argv
        return int(bc_cli.main() or 0)


if __name__ == "__main__":
    raise SystemExit(main())
