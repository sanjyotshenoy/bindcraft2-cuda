"""Benchmark & parity check for whole-step CUDA Graph capture + bf16Res/bf16Carry."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.bench_scaling import WEIGHTS_DIR, _make_synthetic_states


def _flatten_grad(grads) -> np.ndarray:
    import jax

    leaves = [np.asarray(x, dtype=np.float64).ravel() for x in jax.tree_util.tree_leaves(grads)]
    return np.concatenate(leaves) if leaves else np.zeros((1,), dtype=np.float64)


def _grad_metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    cos = float(np.dot(a, b) / max(na * nb, 1e-12))
    rel_l2 = float(np.linalg.norm(a - b) / max(nb, 1e-12))
    max_abs = float(np.max(np.abs(a - b)))
    return {
        "cos_sim": round(cos, 6),
        "rel_l2": round(rel_l2, 6),
        "max_abs": round(max_abs, 6),
        "norm_ratio": round(na / max(nb, 1e-12), 4),
    }


def _run_cuda_mode(
    label: str,
    model,
    states,
    active_losses,
    model_name: str,
    steps: int,
    env_overrides: dict[str, str],
) -> tuple[dict, np.ndarray, float]:
    import jax

    old_env = {k: os.environ.get(k) for k in env_overrides}
    try:
        for k, v in env_overrides.items():
            os.environ[k] = v

        def _call():
            preds, grads, lv = model.sequence_gradients(
                states,
                active_losses,
                model=model_name,
                softmax_weight=1.0,
                one_hot_weight=0.0,
                temperature=1.0,
                logit_scale=2.0,
            )
            jax.block_until_ready((lv, grads))
            return preds, grads, lv

        t0 = time.perf_counter()
        _, g1, lv1 = _call()
        call1_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        _, g2, lv2 = _call()
        call2_ms = (time.perf_counter() - t1) * 1000.0

        step_ms: list[float] = []
        last_g = g2
        last_lv = lv2
        for _ in range(steps):
            ts = time.perf_counter()
            _, last_g, last_lv = _call()
            step_ms.append((time.perf_counter() - ts) * 1000.0)

        gvec = _flatten_grad(last_g)
        loss_val = float(np.asarray(last_lv))
        stats = {
            "label": label,
            "env": env_overrides,
            "call1_warmup_ms": round(call1_ms, 2),
            "call2_capture_ms": round(call2_ms, 2),
            "median_ms": round(float(np.median(step_ms)), 2),
            "mean_ms": round(float(np.mean(step_ms)), 2),
            "min_ms": round(float(np.min(step_ms)), 2),
            "max_ms": round(float(np.max(step_ms)), 2),
            "loss": round(loss_val, 6),
        }
        return stats, gvec, loss_val
    finally:
        for k, prev in old_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev


def _run_jax_mode(
    settings,
    design_settings,
    states,
    mcb,
    active_losses,
    model_name: str,
    num_recycle: int,
    steps: int,
) -> tuple[dict, np.ndarray, float]:
    import jax
    from bindcraft.af2 import AlphaFoldDesignModel, campaign_length_bucket
    from bindcraft.settings import resolve_cyclic_offset_mode

    jax_model = AlphaFoldDesignModel(
        presets=(model_name,),
        data_dir=str(WEIGHTS_DIR),
        num_recycle=num_recycle,
        cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
        length_bucket_size=campaign_length_bucket(settings),
        multi_chain_binders=mcb,
        amino_acid_bias=design_settings.binder.amino_acid_bias,
        use_cueq=False,
        use_remat=True,
        dropout=False,
    )

    def _call():
        preds, grads, lv = jax_model.sequence_gradients(
            states,
            active_losses,
            model=model_name,
            softmax_weight=1.0,
            one_hot_weight=0.0,
            temperature=1.0,
            logit_scale=2.0,
        )
        jax.block_until_ready((lv, grads))
        return preds, grads, lv

    t0 = time.perf_counter()
    _, g1, lv1 = _call()
    compile_s = time.perf_counter() - t0
    _call()

    step_ms: list[float] = []
    last_g, last_lv = g1, lv1
    for _ in range(steps):
        ts = time.perf_counter()
        _, last_g, last_lv = _call()
        step_ms.append((time.perf_counter() - ts) * 1000.0)

    gvec = _flatten_grad(last_g)
    loss_val = float(np.asarray(last_lv))
    stats = {
        "label": "bindcraft2_jax_cudnn",
        "compile_plus_first_s": round(compile_s, 3),
        "median_ms": round(float(np.median(step_ms)), 2),
        "mean_ms": round(float(np.mean(step_ms)), 2),
        "min_ms": round(float(np.min(step_ms)), 2),
        "max_ms": round(float(np.max(step_ms)), 2),
        "loss": round(loss_val, 6),
    }
    return stats, gvec, loss_val


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", type=int, nargs="+", default=[194, 384])
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--num-recycle", type=int, default=1)
    parser.add_argument("--model", type=str, default="model_1_multimer_v3")
    parser.add_argument("--skip-jax", action="store_true")
    args = parser.parse_args()

    import jax
    from bindcraft.af2 import campaign_length_bucket
    from bindcraft.settings import resolve_cyclic_offset_mode
    from bc2_cuda.design_step import BC2DesignModel

    print(f"JAX devices: {jax.devices()}", flush=True)

    modes = [
        (
            "per_block_graph_fp32res",
            {"BC2_WHOLE_GRAPH": "0", "BC2_ENABLE_CUDA_GRAPHS": "1", "BC2_BF16_RES": "0", "BC2_BF16_CARRY": "0"},
        ),
        (
            "whole_graph_fp32res",
            {"BC2_WHOLE_GRAPH": "1", "BC2_ENABLE_CUDA_GRAPHS": "1", "BC2_BF16_RES": "0", "BC2_BF16_CARRY": "0"},
        ),
        (
            "whole_graph_bf16res",
            {"BC2_WHOLE_GRAPH": "1", "BC2_ENABLE_CUDA_GRAPHS": "1", "BC2_BF16_RES": "1", "BC2_BF16_CARRY": "0"},
        ),
        (
            "whole_graph_bf16res_carry",
            {"BC2_WHOLE_GRAPH": "1", "BC2_ENABLE_CUDA_GRAPHS": "1", "BC2_BF16_RES": "1", "BC2_BF16_CARRY": "1"},
        ),
    ]

    for L in args.lengths:
        print(f"\n================ L = {L} (num_recycle={args.num_recycle}, steps={args.steps}) ================", flush=True)
        settings, design_settings, states, mcb, active_losses, _ = _make_synthetic_states(L, seed=42)
        cuda_model = BC2DesignModel(
            presets=(args.model, "model_2_multimer_v3"),
            data_dir=str(WEIGHTS_DIR),
            num_recycle=args.num_recycle,
            cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
            length_bucket_size=campaign_length_bucket(settings),
            multi_chain_binders=mcb,
            amino_acid_bias=design_settings.binder.amino_acid_bias,
            use_bf16=True,
            dropout=False,
        )

        results: dict[str, dict] = {}
        grads_by_mode: dict[str, np.ndarray] = {}
        losses_by_mode: dict[str, float] = {}

        for label, env_map in modes:
            st, gvec, lval = _run_cuda_mode(label, cuda_model, states, active_losses, args.model, args.steps, env_map)
            results[label] = st
            grads_by_mode[label] = gvec
            losses_by_mode[label] = lval
            print(f"[L={L}] {json.dumps(st)}", flush=True)

        # Quick multi-checkpoint switch test under whole-step graph mode (model_1 <-> model_2).
        os.environ["BC2_WHOLE_GRAPH"] = "1"
        os.environ["BC2_BF16_RES"] = "0"
        os.environ["BC2_BF16_CARRY"] = "0"
        for mname in (args.model, "model_2_multimer_v3", args.model, "model_2_multimer_v3"):
            _, g_sw, lv_sw = cuda_model.sequence_gradients(
                states, active_losses, model=mname, softmax_weight=1.0, one_hot_weight=0.0, temperature=1.0, logit_scale=2.0
            )
            jax.block_until_ready((lv_sw, g_sw))
        sw_ms = []
        for i in range(6):
            mname = args.model if (i % 2 == 0) else "model_2_multimer_v3"
            ts = time.perf_counter()
            _, g_sw, lv_sw = cuda_model.sequence_gradients(
                states, active_losses, model=mname, softmax_weight=1.0, one_hot_weight=0.0, temperature=1.0, logit_scale=2.0
            )
            jax.block_until_ready((lv_sw, g_sw))
            sw_ms.append((time.perf_counter() - ts) * 1000.0)
        print(f"[L={L} switch model_1<->model_2] median_ms={np.median(sw_ms):.2f} min_ms={np.min(sw_ms):.2f}", flush=True)

        jax_gvec = None
        jax_loss = None
        if not args.skip_jax:
            jst, jax_gvec, jax_loss = _run_jax_mode(
                settings, design_settings, states, mcb, active_losses, args.model, args.num_recycle, args.steps
            )
            results["bindcraft2_jax_cudnn"] = jst
            print(f"[L={L}] {json.dumps(jst)}", flush=True)

        base_g = grads_by_mode["per_block_graph_fp32res"]
        base_ms = results["per_block_graph_fp32res"]["median_ms"]
        jax_ms = results.get("bindcraft2_jax_cudnn", {}).get("median_ms")
        print(f"\n[L={L} Summary]", flush=True)
        for label, _ in modes:
            ms = results[label]["median_ms"]
            vs_prev = base_ms / max(ms, 1e-6)
            vs_jax = f"{jax_ms / max(ms, 1e-6):.2f}x vs JAX" if jax_ms else "n/a"
            par_base = _grad_metrics(grads_by_mode[label], base_g)
            par_jax = _grad_metrics(grads_by_mode[label], jax_gvec) if jax_gvec is not None else None
            print(
                f"  {label:28s}: {ms:7.2f} ms ({vs_prev:.2f}x vs per-block, {vs_jax}) | "
                f"vs_per_block={par_base} | vs_jax={par_jax}",
                flush=True,
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
