"""Benchmark & Nsight profiling driver: BC2DesignModel (CUDA) vs BindCraft2 (JAX)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = REPO_ROOT / "weights" / "alphafold"
SETTINGS_PATH = REPO_ROOT / "third_party" / "BindCraft2" / "examples" / "pdl1_denovo.json"


def _bench_model(label: str, model, states, losses, model_name: str, steps: int) -> dict:
    import jax

    # Warmup / compile step (not timed in steady state).
    t_c0 = time.perf_counter()
    preds, grads, lv = model.sequence_gradients(
        states,
        losses,
        model=model_name,
        softmax_weight=1.0,
        one_hot_weight=0.0,
        temperature=1.0,
        logit_scale=2.0,
    )
    jax.block_until_ready((lv, grads))
    compile_plus_first_s = time.perf_counter() - t_c0

    step_times_ms: list[float] = []
    for _ in range(steps):
        t0 = time.perf_counter()
        preds, grads, lv = model.sequence_gradients(
            states,
            losses,
            model=model_name,
            softmax_weight=1.0,
            one_hot_weight=0.0,
            temperature=1.0,
            logit_scale=2.0,
        )
        jax.block_until_ready((lv, grads))
        step_times_ms.append((time.perf_counter() - t0) * 1000.0)

    stats = {
        "label": label,
        "compile_plus_first_s": round(compile_plus_first_s, 3),
        "median_ms": round(float(np.median(step_times_ms)), 2),
        "mean_ms": round(float(np.mean(step_times_ms)), 2),
        "min_ms": round(float(np.min(step_times_ms)), 2),
        "max_ms": round(float(np.max(step_times_ms)), 2),
        "loss": round(float(np.asarray(lv)), 5),
    }
    print(f"[bench {label}] {json.dumps(stats)}", flush=True)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--num-recycle", type=int, default=1)
    parser.add_argument("--model", type=str, default="model_1_multimer_v3")
    parser.add_argument("--compare-jax", action="store_true")
    parser.add_argument("--bench-refold", action="store_true")
    args = parser.parse_args()

    import jax
    from bindcraft.af2 import AlphaFoldDesignModel, campaign_length_bucket
    from bindcraft.protein_preparation import initialize_design_trajectory, sampled_trajectory_values
    from bindcraft.settings import build_design_settings, resolve_cyclic_offset_mode
    from bindcraft.target_schedule import losses_for_active_states
    from bc2_cuda.design_step import BC2DesignModel
    from tests.dump_oracle_fixtures import load_campaign_settings

    settings = load_campaign_settings(SETTINGS_PATH, seed=42, dropout=False)
    design_settings = build_design_settings(settings)
    key = jax.random.PRNGKey(42)
    traj_key = jax.random.fold_in(key, 0)
    _, targets = sampled_trajectory_values(design_settings, traj_key)
    bkey, _ = jax.random.split(traj_key)
    states, mcb, losses = initialize_design_trajectory(design_settings, bkey, targets)
    active = losses_for_active_states(losses, states)

    cuda_model = BC2DesignModel(
        presets=(args.model,),
        data_dir=str(WEIGHTS_DIR),
        num_recycle=args.num_recycle,
        cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
        length_bucket_size=campaign_length_bucket(settings),
        multi_chain_binders=mcb,
        amino_acid_bias=design_settings.binder.amino_acid_bias,
        use_bf16=True,
        dropout=False,
    )
    cuda_stats = _bench_model("bc2_cuda", cuda_model, states, active, args.model, args.steps)

    if args.compare_jax:
        jax_model = AlphaFoldDesignModel(
            presets=(args.model,),
            data_dir=str(WEIGHTS_DIR),
            num_recycle=args.num_recycle,
            cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
            length_bucket_size=campaign_length_bucket(settings),
            multi_chain_binders=mcb,
            amino_acid_bias=design_settings.binder.amino_acid_bias,
            use_cueq=False,
            use_remat=True,
            dropout=False,
        )
        jax_stats = _bench_model("bindcraft2_jax", jax_model, states, active, args.model, args.steps)
        speedup = jax_stats["median_ms"] / max(cuda_stats["median_ms"], 1e-6)
        print(
            f"[bench speedup] CUDA vs JAX steady-state step: {speedup:.2f}x "
            f"({jax_stats['median_ms']:.1f} ms -> {cuda_stats['median_ms']:.1f} ms); "
            f"compile+first: {jax_stats['compile_plus_first_s']:.1f}s -> {cuda_stats['compile_plus_first_s']:.1f}s",
            flush=True,
        )

    if args.bench_refold:
        from bc2_cuda.predictor import BC2ValPredictor

        cuda_val = BC2ValPredictor(
            presets=(args.model,),
            data_dir=str(WEIGHTS_DIR),
            num_recycle=3,
            cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
            length_bucket_size=campaign_length_bucket(settings),
            multi_chain_binders=mcb,
            use_bf16=True,
        )
        t_c0 = time.perf_counter()
        jax.block_until_ready(cuda_val.predict(states, model=args.model))
        c_first = time.perf_counter() - t_c0
        c_ms = []
        for _ in range(5):
            t0 = time.perf_counter()
            jax.block_until_ready(cuda_val.predict(states, model=args.model))
            c_ms.append((time.perf_counter() - t0) * 1000.0)
        print(
            f"[bench refold bc2_cuda (3 recycles)] compile+first={c_first:.2f}s median={np.median(c_ms):.1f} ms",
            flush=True,
        )
        if args.compare_jax:
            jax_val = AlphaFoldDesignModel(
                presets=(args.model,),
                data_dir=str(WEIGHTS_DIR),
                num_recycle=3,
                cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
                length_bucket_size=campaign_length_bucket(settings),
                multi_chain_binders=mcb,
                use_cueq=False,
                use_remat=True,
                dropout=False,
            )
            t_j0 = time.perf_counter()
            jax.block_until_ready(jax_val.predict(states, model=args.model))
            j_first = time.perf_counter() - t_j0
            j_ms = []
            for _ in range(5):
                t0 = time.perf_counter()
                jax.block_until_ready(jax_val.predict(states, model=args.model))
                j_ms.append((time.perf_counter() - t0) * 1000.0)
            print(
                f"[bench refold bindcraft2_jax (3 recycles)] compile+first={j_first:.2f}s median={np.median(j_ms):.1f} ms "
                f"(speedup={np.median(j_ms)/max(np.median(c_ms), 1e-6):.2f}x)",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
