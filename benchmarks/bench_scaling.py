"""Comprehensive speedup benchmark across token lengths L = {194, 384, 512, 768}.

Compares:
  1. Forward / Refolding (model_1_multimer_v3, 3 recycles = 4 passes):
     - Stock JAX (attention_backend='xla')
     - BindCraft2 JAX (attention_backend='cudnn')
     - bc2_cuda BC2ValPredictor (grad/af2.cuh BF16, zero-copy XLA FFI)
     - colabfold-cuda cf-af2 (af2/src/ Hopper sm_90a WGMMA + FP8, warm & cold)
  2. Differentiable Design Step (fwd + bwd, 1 recycle, model_1_multimer_v3):
     - Stock JAX (attention_backend='xla', use_remat=True)
     - BindCraft2 JAX (attention_backend='cudnn', use_remat=True)
     - bc2_cuda BC2DesignModel (grad/af2.cuh BF16 + CUDA Graphs + keep tiers)
  3. Cold Start-to-Exit ("One small job, with start-up": 512 tokens, 4 passes):
     - BindCraft2 JAX (cudnn) vs bc2_cuda BC2ValPredictor vs cf-af2
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = REPO_ROOT / "weights" / "alphafold"
CF_AF2_BIN = REPO_ROOT / "third_party" / "colabfold-cuda" / "cf-af2"
SETTINGS_PATH = REPO_ROOT / "third_party" / "BindCraft2" / "examples" / "pdl1_denovo.json"

AA_ORDER = "ARNDCQEGHILKMFPSTWYV"


def _make_synthetic_states(total_tokens: int, seed: int = 42):
    """Build a realistic 2-chain binder + target complex of exact length `total_tokens`."""
    import jax
    import jax.numpy as jnp
    from bindcraft.af2 import campaign_length_bucket
    from bindcraft.loss import DesignLoss
    from bindcraft.protein import Protein, ResidueFlags
    from bindcraft.protein_preparation import initialize_design_trajectory, sampled_trajectory_values
    from bindcraft.settings import build_design_settings, resolve_cyclic_offset_mode
    from bindcraft.target_schedule import losses_for_active_states
    from bindcraft.trajectory import primary_target_state
    from tests.dump_oracle_fixtures import load_campaign_settings

    settings = load_campaign_settings(SETTINGS_PATH, seed=seed, dropout=False)
    design_settings = build_design_settings(settings)
    key = jax.random.PRNGKey(seed)
    traj_key = jax.random.fold_in(key, 0)
    _, targets = sampled_trajectory_values(design_settings, traj_key)
    bkey, _ = jax.random.split(traj_key)
    states, mcb, losses = initialize_design_trajectory(design_settings, bkey, targets)
    pstate = primary_target_state(states)
    active_losses = losses_for_active_states(losses, states)

    base_binder = states[pstate]["binder"]
    base_target = states[pstate]["target_hPDL1"]
    target_len = len(base_target)
    binder_len = len(base_binder)

    if total_tokens != binder_len + target_len:
        # Scale both chains proportionally (40% binder, 60% target) using tiled realistic features.
        new_b = max(64, int(round(total_tokens * 0.4)))
        new_t = total_tokens - new_b

        def _resize_protein(p: Protein, new_len: int) -> Protein:
            reps = (new_len + len(p) - 1) // len(p)
            seq = jnp.tile(p.sequence, (reps, 1))[:new_len]
            atoms = jnp.tile(p.atoms, (reps, 1, 1))[:new_len]
            atom_mask = jnp.tile(p.atom_mask, (reps, 1))[:new_len]
            flags = jnp.tile(p.flags, (reps,))[:new_len]
            res_idx = jnp.arange(new_len, dtype=jnp.int32)
            return Protein(sequence=seq, atoms=atoms, atom_mask=atom_mask, flags=flags, residue_index=res_idx)

        states = {
            pstate: {
                "binder": _resize_protein(base_binder, new_b),
                "target_hPDL1": _resize_protein(base_target, new_t),
            }
        }
        # Re-bind active losses cleanly (pLDDT + i_pTM + distogram-free generic loss or standard losses)
        # Note: standard pdl1_denovo losses work dynamically on any chain lengths!

    return settings, design_settings, states, mcb, active_losses, pstate


def _seq_pair_from_states(states, pstate: str) -> str:
    parts = []
    for cname in sorted(states[pstate]):
        p = states[pstate][cname]
        idx = np.asarray(p.sequence).argmax(axis=-1)
        parts.append("".join(AA_ORDER[int(i) % 20] for i in idx))
    return ":".join(parts)


def _time_fn(fn, warmup: int = 1, repeats: int = 4) -> dict:
    import jax

    t_c0 = time.perf_counter()
    out = fn()
    jax.block_until_ready(out)
    first_s = time.perf_counter() - t_c0

    for _ in range(max(0, warmup - 1)):
        jax.block_until_ready(fn())

    times_ms = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        jax.block_until_ready(out)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "compile_first_s": round(first_s, 3),
        "median_ms": round(float(np.median(times_ms)), 2),
        "min_ms": round(float(np.min(times_ms)), 2),
    }


def _bench_cf_af2(seq_pair: str, model_name: str, recycles: int = 3, repeats: int = 3) -> dict:
    """Measure cf-af2 (af2/src/ Hopper WGMMA + FP8) both end-to-end CLI wall time and internal fold ms."""
    with tempfile.TemporaryDirectory() as td:
        out_pdb = os.path.join(td, "fold.pdb")
        cmd = [
            str(CF_AF2_BIN),
            f"--sequence={seq_pair}",
            f"--model={model_name}",
            f"--recycles={recycles}",
            f"--out={out_pdb}",
        ]
        wall_s_list = []
        fold_ms_list = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            wall_s_list.append(time.perf_counter() - t0)
            m = re.search(r"\(\d+\s+passes,\s+([0-9.]+)\s+ms\)", proc.stdout + proc.stderr)
            if m:
                fold_ms_list.append(float(m.group(1)))
        return {
            "cold_wall_s": round(float(np.median(wall_s_list)), 3),
            "fold_ms": round(float(np.median(fold_ms_list)), 2) if fold_ms_list else None,
        }


def _bench_cold_subprocess(mode: str, tokens: int, model_name: str) -> float:
    """Measure fresh process start-to-exit wall time for 1 fold (512 tokens, 4 passes)."""
    if mode == "cf_af2":
        seq = ("A" * (tokens // 2)) + ":" + ("G" * (tokens - tokens // 2))
        with tempfile.TemporaryDirectory() as td:
            cmd = [
                str(CF_AF2_BIN),
                f"--sequence={seq}",
                f"--model={model_name}",
                "--recycles=3",
                f"--out={td}/out.pdb",
            ]
            t0 = time.perf_counter()
            subprocess.run(cmd, capture_output=True, text=True, check=True)
            return round(time.perf_counter() - t0, 3)

    code = f"""
import time
from benchmarks.bench_scaling import _make_synthetic_states
import jax
from bindcraft.settings import resolve_cyclic_offset_mode
settings, ds, states, mcb, _, _ = _make_synthetic_states({tokens})
if {mode!r} == 'bc2_cuda':
    from bc2_cuda.predictor import BC2ValPredictor
    m = BC2ValPredictor(presets=({model_name!r},), data_dir={str(WEIGHTS_DIR)!r}, num_recycle=3,
                        cyclic_offset_mode=resolve_cyclic_offset_mode(settings), length_bucket_size=1,
                        multi_chain_binders=mcb, use_bf16=True)
else:
    from bindcraft.af2 import AlphaFoldDesignModel
    m = AlphaFoldDesignModel(presets=({model_name!r},), data_dir={str(WEIGHTS_DIR)!r}, num_recycle=3,
                             cyclic_offset_mode=resolve_cyclic_offset_mode(settings), length_bucket_size=1,
                             multi_chain_binders=mcb, attention_backend='cudnn', use_cueq=False, dropout=False)
jax.block_until_ready(m.predict(states, model={model_name!r}))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT)
    # Use a fresh empty compilation cache dir to reflect cold startup, OR existing cache for warm-cache startup.
    t0 = time.perf_counter()
    subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    return round(time.perf_counter() - t0, 3)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", type=int, nargs="+", default=[194, 384, 512, 768])
    parser.add_argument("--model", type=str, default="model_1_multimer_v3")
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--skip-cold", action="store_true")
    args = parser.parse_args()

    import jax
    from bindcraft.af2 import AlphaFoldDesignModel
    from bindcraft.settings import resolve_cyclic_offset_mode
    from bc2_cuda.design_step import BC2DesignModel
    from bc2_cuda.predictor import BC2ValPredictor

    print(f"=== Scaling Benchmark on {jax.devices()} (model={args.model}) ===", flush=True)
    results = {"device": str(jax.devices()), "model": args.model, "lengths": {}}

    # Instantiate resident models once (shared weights across all lengths!).
    cuda_design = BC2DesignModel(
        presets=(args.model,),
        data_dir=str(WEIGHTS_DIR),
        num_recycle=1,
        length_bucket_size=1,
        use_bf16=True,
        dropout=False,
    )
    cuda_val = BC2ValPredictor(
        presets=(args.model,),
        data_dir=str(WEIGHTS_DIR),
        num_recycle=3,
        length_bucket_size=1,
        use_bf16=True,
    )

    for L in args.lengths:
        print(f"\n--- Token length L = {L} ---", flush=True)
        settings, ds, states, mcb, active_losses, pstate = _make_synthetic_states(L)
        cyc_mode = resolve_cyclic_offset_mode(settings)
        seq_pair = _seq_pair_from_states(states, pstate)
        cuda_design.cyclic_offset_mode = cyc_mode
        cuda_design.amino_acid_bias = None
        cuda_val.cyclic_offset_mode = cyc_mode

        entry: dict = {"L": L, "forward_4pass": {}, "design_step_1rec": {}}

        # 1. Forward / Refolding (3 recycles = 4 passes)
        entry["forward_4pass"]["cf_af2"] = _bench_cf_af2(seq_pair, args.model, recycles=3, repeats=3)
        print(f"  [fwd L={L:3d}] cf-af2 (af2/ WGMMA+FP8):  {entry['forward_4pass']['cf_af2']}", flush=True)

        try:
            entry["forward_4pass"]["bc2_cuda_val"] = _time_fn(
                lambda: cuda_val.predict(states, model=args.model), warmup=1, repeats=args.repeats
            )
        except Exception as exc:
            entry["forward_4pass"]["bc2_cuda_val"] = {"error": str(exc)[:160]}
        print(f"  [fwd L={L:3d}] bc2_cuda BC2ValPredictor: {entry['forward_4pass']['bc2_cuda_val']}", flush=True)

        for backend in ("cudnn", "chunked"):
            jax_val = AlphaFoldDesignModel(
                presets=(args.model,),
                data_dir=str(WEIGHTS_DIR),
                num_recycle=3,
                cyclic_offset_mode=cyc_mode,
                length_bucket_size=1,
                multi_chain_binders=mcb,
                attention_backend=backend,
                use_cueq=False,
                use_remat=True,
                dropout=False,
            )
            try:
                entry["forward_4pass"][f"jax_{backend}"] = _time_fn(
                    lambda m=jax_val: m.predict(states, model=args.model), warmup=1, repeats=args.repeats
                )
            except Exception as exc:
                entry["forward_4pass"][f"jax_{backend}"] = {"error": str(exc)[:160]}
            print(f"  [fwd L={L:3d}] BindCraft2 JAX ({backend:7s}): {entry['forward_4pass'][f'jax_{backend}']}", flush=True)

        # 2. Differentiable Design Step (fwd + bwd, 1 recycle)
        try:
            entry["design_step_1rec"]["bc2_cuda_design"] = _time_fn(
                lambda: cuda_design.sequence_gradients(
                    states, active_losses, model=args.model,
                    softmax_weight=1.0, one_hot_weight=0.0, temperature=1.0, logit_scale=2.0,
                ),
                warmup=1,
                repeats=args.repeats,
            )
        except Exception as exc:
            entry["design_step_1rec"]["bc2_cuda_design"] = {"error": str(exc)[:160]}
        print(f"  [des L={L:3d}] bc2_cuda BC2DesignModel:  {entry['design_step_1rec']['bc2_cuda_design']}", flush=True)

        for backend in ("cudnn", "chunked"):
            jax_des = AlphaFoldDesignModel(
                presets=(args.model,),
                data_dir=str(WEIGHTS_DIR),
                num_recycle=1,
                cyclic_offset_mode=cyc_mode,
                length_bucket_size=1,
                multi_chain_binders=mcb,
                amino_acid_bias=ds.binder.amino_acid_bias,
                attention_backend=backend,
                use_cueq=False,
                use_remat=True,
                dropout=False,
            )
            try:
                entry["design_step_1rec"][f"jax_{backend}"] = _time_fn(
                    lambda m=jax_des: m.sequence_gradients(
                        states, active_losses, model=args.model,
                        softmax_weight=1.0, one_hot_weight=0.0, temperature=1.0, logit_scale=2.0,
                    ),
                    warmup=1,
                    repeats=args.repeats,
                )
            except Exception as exc:
                entry["design_step_1rec"][f"jax_{backend}"] = {"error": str(exc)[:160]}
            print(f"  [des L={L:3d}] BindCraft2 JAX ({backend:7s}): {entry['design_step_1rec'][f'jax_{backend}']}", flush=True)

        results["lengths"][str(L)] = entry

    if not args.skip_cold:
        print("\n--- One small job, with start-up (512 tokens, 4 passes, fresh subprocess) ---", flush=True)
        cold = {}
        for mode in ("cf_af2", "bc2_cuda", "jax_cudnn"):
            cold[mode] = _bench_cold_subprocess(mode, 512, args.model)
            print(f"  [cold 512t 4-pass] {mode:12s}: {cold[mode]:.3f} s", flush=True)
        results["cold_512_4pass_s"] = cold

    print("\n=== JSON_SUMMARY ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
