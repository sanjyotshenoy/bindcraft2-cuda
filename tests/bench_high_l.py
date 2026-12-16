"""High-L (512, 768, 1024) validation and efficiency benchmark: bc2_cuda vs BindCraft2 JAX.

Runs each (L, mode) in an isolated subprocess with XLA_PYTHON_CLIENT_PREALLOCATE=false so
neither framework interferes with the other's VRAM or keep-tier sizing, and measures:
  1. Same-GPU FP32 exact forward & 4-head backward parity at L=512 (bc2_cuda vs JAX).
  2. BF16 whole-step CUDA Graph parity vs per-block + 5-step Adam convergence at L=512.
  3. Isolated efficiency & peak VRAM scaling across L in {512, 768, 1024}.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = REPO_ROOT / "weights" / "alphafold"
SETTINGS_PATH = REPO_ROOT / "third_party" / "BindCraft2" / "examples" / "pdl1_denovo.json"


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / max(float(np.linalg.norm(af) * np.linalg.norm(bf)), 1e-12))


def _ca_rmsd(pos_a: np.ndarray, pos_b: np.ndarray, mask: np.ndarray) -> float:
    # CA is atom index 1 in atom37.
    valid = mask[:, 1].astype(bool)
    a = pos_a[valid, 1, :].astype(np.float64)
    b = pos_b[valid, 1, :].astype(np.float64)
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(a.T @ b)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        r = u @ vt
    diff = (a @ r) - b
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def _make_nonclashing_states(total_tokens: int, seed: int = 42):
    """Build a realistic 2-chain complex of exact length `total_tokens` with non-overlapping tiled domains."""
    import jax
    import jax.numpy as jnp
    from bindcraft.protein import Protein
    from bindcraft.protein_preparation import initialize_design_trajectory, sampled_trajectory_values
    from bindcraft.settings import build_design_settings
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
    if total_tokens == len(base_binder) + len(base_target):
        return settings, design_settings, states, mcb, active_losses, pstate

    # Keep a realistic binder length (80-160 aa) and scale the target receptor to reach total_tokens.
    new_b = min(160, max(80, int(round(total_tokens * 0.25))))
    new_t = total_tokens - new_b

    def _resize_protein(p: Protein, new_len: int, shift_step: float) -> Protein:
        base_len = len(p)
        reps = (new_len + base_len - 1) // base_len
        seq_parts, atom_parts, mask_parts, flag_parts = [], [], [], []
        for r in range(reps):
            seq_parts.append(p.sequence)
            # Translate each tiled domain along x so template coordinates never sterically overlap.
            shift = jnp.asarray([shift_step * r, 0.0, 0.0], dtype=p.atoms.dtype)
            atom_parts.append(p.atoms + shift[None, None, :])
            mask_parts.append(p.atom_mask)
            flag_parts.append(p.flags)
        seq = jnp.concatenate(seq_parts, axis=0)[:new_len]
        atoms = jnp.concatenate(atom_parts, axis=0)[:new_len]
        atom_mask = jnp.concatenate(mask_parts, axis=0)[:new_len]
        flags = jnp.concatenate(flag_parts, axis=0)[:new_len]
        res_idx = jnp.arange(new_len, dtype=jnp.int32)
        return Protein(sequence=seq, atoms=atoms, atom_mask=atom_mask, flags=flags, residue_index=res_idx)

    states = {
        pstate: {
            "binder": _resize_protein(base_binder, new_b, shift_step=28.0),
            "target_hPDL1": _resize_protein(base_target, new_t, shift_step=40.0),
        }
    }
    return settings, design_settings, states, mcb, active_losses, pstate


class _VramPoller:
    """Polls nvidia-smi memory.used in a background thread to record true peak GPU VRAM (MiB)."""

    def __init__(self, interval_s: float = 0.2):
        self.interval_s = interval_s
        self.peak_mib = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> float:
        try:
            cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
            vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
            if vis:
                cmd.extend(["-i", vis.split(",")[0]])
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
            vals = [float(line.strip()) for line in out.splitlines() if line.strip()]
            return vals[0] if vals else 0.0
        except Exception:
            return 0.0

    def _run(self) -> None:
        while not self._stop.is_set():
            v = self._sample()
            if v > self.peak_mib:
                self.peak_mib = v
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "_VramPoller":
        self.peak_mib = self._sample()
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        v = self._sample()
        if v > self.peak_mib:
            self.peak_mib = v


def _worker_fp32_parity(L: int, model_name: str, num_recycle: int) -> dict:
    """Exact same-GPU FP32 forward & 4-head backward parity at token length L."""
    import jax
    import jax.numpy as jnp
    from bindcraft.af.alphafold.model import config as af_config, data as af_data, model as af_model
    from bindcraft.af2 import (
        alphafold_input_features,
        cyclic_sequence_offsets,
        recycled_alphafold_outputs,
        residue_entity_ids,
        target_template_features,
    )
    from bindcraft.prediction import concatenate_chain_arrays, residue_chain_ids
    from bindcraft.protein import real_residue_weights
    from bindcraft.settings import resolve_cyclic_offset_mode
    from bc2_cuda.design_step import BC2DesignModel, make_differentiable_af2_trunk
    from bc2_cuda.predictor import _template_1d_features

    # Force true FP32 matmuls in JAX (disable TF32) so comparison against CUDA SGEMM is exact.
    jax.config.update("jax_default_matmul_precision", "highest")

    settings, design_settings, states, mcb, _, pstate = _make_nonclashing_states(L, seed=42)
    chain_names = tuple(states[pstate].keys())
    chain_lengths = tuple(len(states[pstate][c]) for c in chain_names)
    binder_len = chain_lengths[0]
    cyc_mode = resolve_cyclic_offset_mode(settings)

    arrs = concatenate_chain_arrays(
        chain_names, states[pstate], "sequence", "atoms", "atom_mask", "flags", "residue_index"
    )
    seq_raw = arrs["sequence"].astype(jnp.float32)
    # Only apply softmax to the binder logits; keep the target sequence clean one-hot.
    binder_probs = jax.nn.softmax(seq_raw[:binder_len], axis=-1)
    target_probs = seq_raw[binder_len:]
    seq_feat = jnp.concatenate([binder_probs, target_probs], axis=0)
    seq_prof = seq_feat

    asym_id = residue_chain_ids(chain_lengths)
    entity_id = residue_entity_ids(chain_names, chain_lengths, mcb)
    seq_mask = real_residue_weights(arrs["flags"])
    offset = cyclic_sequence_offsets(arrs["residue_index"], asym_id, arrs["flags"], seq_mask, cyc_mode)
    msa_mask = (jnp.ones((1, L), dtype=jnp.float32) * seq_mask[None]).astype(jnp.float32)
    drop_seed = jnp.zeros((2,), dtype=jnp.int32)
    aatype = jax.lax.stop_gradient(seq_feat.argmax(-1).astype(jnp.int32))
    tmpl = target_template_features(
        aatype, arrs["atoms"], arrs["atom_mask"], arrs["flags"], arrs["residue_index"], 0.0
    )
    t_aa = tmpl["template_aatype"].astype(jnp.int32)
    t_pos = tmpl["template_all_atom_positions"].astype(jnp.float32)
    t_mask = tmpl["template_all_atom_mask"].astype(jnp.float32)
    t1d_feat, t1d_mask = _template_1d_features(t_aa, t_pos, t_mask, is_multimer=True)

    cuda_pool = BC2DesignModel(
        presets=(model_name,),
        data_dir=str(WEIGHTS_DIR),
        num_recycle=num_recycle,
        length_bucket_size=1,
        use_bf16=False,
        dropout=False,
    )
    mid = cuda_pool.model_ids[model_name]
    trunk_fp32 = make_differentiable_af2_trunk(mid, L, num_recycle=num_recycle, use_bf16=False, dropout=False)

    cfg = copy.deepcopy(af_config.model_config(model_name))
    cfg.model.global_config.use_dgram = False
    cfg.model.global_config.use_remat = True
    cfg.model.global_config.bfloat16 = False
    cfg.model.global_config.subbatch_size = None
    cfg.model.global_config.attention_backend = "cudnn"
    cfg.model.global_config.use_cueq = False
    cfg.model.num_recycle = 0
    runner = af_model.RunModel(cfg, params=None, use_multimer=True)
    params = af_data.get_model_haiku_params(model_name=model_name, data_dir=str(WEIGHTS_DIR), fuse=True)

    def _jax_f(sf, sp):
        inp = alphafold_input_features(
            sf, sp, arrs["atoms"], arrs["atom_mask"], arrs["residue_index"],
            asym_id, seq_mask, arrs["flags"], jnp.asarray(False), cyc_mode, entity_id, 0.0, False,
        )
        out = recycled_alphafold_outputs(runner, params, jax.random.PRNGKey(0), inp, num_recycle)
        return (
            out["structure_module"]["final_atom_positions"].astype(jnp.float32),
            out["predicted_lddt"]["logits"].astype(jnp.float32),
            out["predicted_aligned_error"]["logits"].astype(jnp.float32),
            out["distogram"]["logits"].astype(jnp.float32),
        )

    def _cuda_f(sf, sp):
        tf = jnp.pad(sf, [[0, 0], [0, 1]])
        mf = jnp.zeros((1, L, 49), dtype=jnp.float32).at[:, :, 0:20].set(sf[None]).at[:, :, 25:45].set(sp[None])
        a37, _am, plddt_l, pae_l, dgram_l, _exp_l = trunk_fp32(
            tf, mf, aatype, arrs["residue_index"].astype(jnp.int32), offset.astype(jnp.int32),
            asym_id.astype(jnp.int32), entity_id.astype(jnp.int32), asym_id.astype(jnp.int32),
            seq_mask.astype(jnp.float32), msa_mask, t_aa, t_pos, t_mask, t1d_feat, t1d_mask, drop_seed,
        )
        return a37, plddt_l, pae_l, dgram_l

    j_outs, j_vjp = jax.vjp(_jax_f, seq_feat, seq_prof)
    c_outs, c_vjp = jax.vjp(_cuda_f, seq_feat, seq_prof)
    jax.block_until_ready((j_outs, c_outs))

    ca_mask = np.ones((L, 37), dtype=bool)
    fwd_rmsd = _ca_rmsd(np.asarray(c_outs[0]), np.asarray(j_outs[0]), ca_mask)
    fwd_max_plddt = float(np.max(np.abs(np.asarray(c_outs[1]) - np.asarray(j_outs[1]))))
    fwd_max_pae = float(np.max(np.abs(np.asarray(c_outs[2]) - np.asarray(j_outs[2]))))
    fwd_max_dgram = float(np.max(np.abs(np.asarray(c_outs[3]) - np.asarray(j_outs[3]))))

    rng = np.random.default_rng(123)
    cotangents = tuple(
        jnp.asarray(rng.standard_normal(x.shape, dtype=np.float32) * (1.0 / np.sqrt(x.size)))
        for x in j_outs
    )
    head_metrics = {}
    for idx, h_name in enumerate(("atom37", "plddt", "pae", "distogram")):
        ct = tuple(cotangents[idx] if i == idx else jnp.zeros_like(j_outs[i]) for i in range(4))
        jsf, jsp = j_vjp(ct)
        csf, csp = c_vjp(ct)
        jax.block_until_ready((jsf, jsp, csf, csp))
        head_metrics[h_name] = {
            "sf_cos": round(_cos_sim(np.asarray(csf[:binder_len]), np.asarray(jsf[:binder_len])), 6),
            "sp_cos": round(_cos_sim(np.asarray(csp[:binder_len]), np.asarray(jsp[:binder_len])), 6),
        }

    return {
        "task": "fp32_parity",
        "L": L,
        "binder_len": binder_len,
        "target_len": L - binder_len,
        "fwd_ca_rmsd_A": round(fwd_rmsd, 5),
        "fwd_max_abs_plddt_logits": round(fwd_max_plddt, 5),
        "fwd_max_abs_pae_logits": round(fwd_max_pae, 5),
        "fwd_max_abs_dgram_logits": round(fwd_max_dgram, 5),
        "heads": head_metrics,
    }


def _worker_convergence(L: int, model_name: str, num_recycle: int, opt_steps: int = 5) -> dict:
    """Verify BF16 whole-step CUDA Graph parity vs per-block + 5-step Adam convergence at length L."""
    import jax
    import jax.numpy as jnp
    import optax
    from bindcraft.settings import resolve_cyclic_offset_mode
    from bc2_cuda.design_step import BC2DesignModel

    settings, design_settings, states, mcb, active_losses, pstate = _make_nonclashing_states(L, seed=42)
    cuda_model = BC2DesignModel(
        presets=(model_name,),
        data_dir=str(WEIGHTS_DIR),
        num_recycle=num_recycle,
        cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
        length_bucket_size=1,
        multi_chain_binders=mcb,
        amino_acid_bias=design_settings.binder.amino_acid_bias,
        use_bf16=True,
        dropout=False,
    )

    # 1. Compare per-block vs whole-step graph at step 0.
    os.environ["BC2_WHOLE_GRAPH"] = "0"
    _, g_pb, lv_pb = cuda_model.sequence_gradients(
        states, active_losses, model=model_name, softmax_weight=1.0, one_hot_weight=0.0, temperature=1.0, logit_scale=2.0
    )
    jax.block_until_ready((lv_pb, g_pb))

    os.environ["BC2_WHOLE_GRAPH"] = "1"
    # Warmup + capture + steady-state replay
    for _ in range(3):
        _, g_wg, lv_wg = cuda_model.sequence_gradients(
            states, active_losses, model=model_name, softmax_weight=1.0, one_hot_weight=0.0, temperature=1.0, logit_scale=2.0
        )
        jax.block_until_ready((lv_wg, g_wg))

    wg_cos = _cos_sim(np.asarray(g_wg["binder"]), np.asarray(g_pb["binder"]))
    wg_loss_diff = abs(float(np.asarray(lv_wg)) - float(np.asarray(lv_pb)))

    # 2. Run opt_steps Adam steps under whole-step CUDA graph (keep optimizer params in fp32).
    optimizer = optax.adam(learning_rate=0.2)
    seq = states[pstate]["binder"].sequence.astype(jnp.float32)
    opt_state = optimizer.init(seq)
    losses_hist: list[float] = []
    step_ms: list[float] = []
    cur_states = states
    for _ in range(opt_steps):
        t0 = time.perf_counter()
        _, grads, lv = cuda_model.sequence_gradients(
            cur_states, active_losses, model=model_name,
            softmax_weight=1.0, one_hot_weight=0.0, temperature=1.0, logit_scale=2.0,
        )
        jax.block_until_ready((lv, grads))
        step_ms.append((time.perf_counter() - t0) * 1000.0)
        g_b = grads["binder"]
        assert bool(np.all(np.isfinite(np.asarray(g_b)))), "Non-finite gradient during high-L optimization!"
        losses_hist.append(round(float(np.asarray(lv)), 4))
        updates, opt_state = optimizer.update(g_b, opt_state, seq)
        seq = optax.apply_updates(seq, updates)
        cur_states = {pstate: {**cur_states[pstate], "binder": cur_states[pstate]["binder"].replace(sequence=seq)}}

    return {
        "task": "convergence",
        "L": L,
        "whole_vs_per_block_loss_diff": round(wg_loss_diff, 6),
        "whole_vs_per_block_grad_cos": round(wg_cos, 6),
        "adam_losses": losses_hist,
        "loss_delta": round(losses_hist[-1] - losses_hist[0], 4),
        "median_step_ms": round(float(np.median(step_ms)), 2),
    }


def _worker_bench(L: int, backend: str, model_name: str, num_recycle: int, steps: int) -> dict:
    """Isolated timing + true peak VRAM benchmark for a single (L, backend)."""
    import jax
    from bindcraft.af2 import AlphaFoldDesignModel
    from bindcraft.settings import resolve_cyclic_offset_mode
    from bc2_cuda.design_step import BC2DesignModel

    settings, design_settings, states, mcb, active_losses, _ = _make_nonclashing_states(L, seed=42)

    with _VramPoller(interval_s=0.15) as vram:
        if backend == "jax_cudnn":
            model = AlphaFoldDesignModel(
                presets=(model_name,),
                data_dir=str(WEIGHTS_DIR),
                num_recycle=num_recycle,
                cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
                length_bucket_size=1,
                multi_chain_binders=mcb,
                amino_acid_bias=design_settings.binder.amino_acid_bias,
                use_cueq=False,
                use_remat=True,
                dropout=False,
            )
        else:
            model = BC2DesignModel(
                presets=(model_name,),
                data_dir=str(WEIGHTS_DIR),
                num_recycle=num_recycle,
                cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
                length_bucket_size=1,
                multi_chain_binders=mcb,
                amino_acid_bias=design_settings.binder.amino_acid_bias,
                use_bf16=True,
                dropout=False,
            )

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
        call1_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        _, g2, lv2 = _call()
        call2_ms = (time.perf_counter() - t1) * 1000.0

        times_ms: list[float] = []
        last_g, last_lv = g2, lv2
        for _ in range(steps):
            ts = time.perf_counter()
            _, last_g, last_lv = _call()
            times_ms.append((time.perf_counter() - ts) * 1000.0)

        g_arr = np.asarray(last_g["binder"], dtype=np.float32)
        finite = bool(np.all(np.isfinite(g_arr)))
        grad_norm = float(np.linalg.norm(g_arr))
        loss_val = float(np.asarray(last_lv))

    return {
        "task": "bench",
        "L": L,
        "backend": backend,
        "compile_plus_first_s": round(call1_s, 3),
        "call2_capture_ms": round(call2_ms, 2),
        "median_ms": round(float(np.median(times_ms)), 2),
        "min_ms": round(float(np.min(times_ms)), 2),
        "max_ms": round(float(np.max(times_ms)), 2),
        "peak_vram_gib": round(vram.peak_mib / 1024.0, 2),
        "loss": round(loss_val, 5),
        "grad_norm": round(grad_norm, 4),
        "grad_finite": finite,
    }


def _run_subprocess(args_list: list[str], extra_env: dict[str, str]) -> dict:
    env = os.environ.copy()
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env["PYTHONPATH"] = str(REPO_ROOT)
    env.update(extra_env)
    cmd = [sys.executable, __file__, *args_list]
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:"):])
    return {
        "error": True,
        "returncode": proc.returncode,
        "stdout_tail": proc.stdout[-800:],
        "stderr_tail": proc.stderr[-1200:],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, choices=["fp32_parity", "convergence", "bench"], default=None)
    parser.add_argument("--L", type=int, default=512)
    parser.add_argument("--backend", type=str, default="bc2_cuda")
    parser.add_argument("--model", type=str, default="model_1_multimer_v3")
    parser.add_argument("--num-recycle", type=int, default=1)
    parser.add_argument("--steps", type=int, default=3)
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 768, 1024])
    parser.add_argument("--skip-jax-lengths", type=int, nargs="*", default=[])
    parser.add_argument("--fp32-recycles", type=int, default=0)
    args = parser.parse_args()

    if args.worker == "fp32_parity":
        res = _worker_fp32_parity(args.L, args.model, args.num_recycle)
        print("RESULT_JSON:" + json.dumps(res), flush=True)
        return 0
    if args.worker == "convergence":
        res = _worker_convergence(args.L, args.model, args.num_recycle, opt_steps=5)
        print("RESULT_JSON:" + json.dumps(res), flush=True)
        return 0
    if args.worker == "bench":
        res = _worker_bench(args.L, args.backend, args.model, args.num_recycle, args.steps)
        print("RESULT_JSON:" + json.dumps(res), flush=True)
        return 0

    # Parent orchestrator
    print(f"=== 1. Same-GPU Exact FP32 Forward & 4-Head Backward Parity at L=512 (num_recycle={args.fp32_recycles}) ===", flush=True)
    p512 = _run_subprocess(
        ["--worker", "fp32_parity", "--L", "512", "--model", args.model, "--num-recycle", str(args.fp32_recycles)],
        {"BC2_WHOLE_GRAPH": "0"},
    )
    print(json.dumps(p512, indent=2), flush=True)

    print("\n=== 2. BF16 Whole-Step Graph Parity & 5-Step Adam Convergence at L=512 ===", flush=True)
    c512 = _run_subprocess(
        ["--worker", "convergence", "--L", "512", "--model", args.model, "--num-recycle", str(args.num_recycle)],
        {"BC2_WHOLE_GRAPH": "1", "BC2_BF16_RES": "0", "BC2_BF16_CARRY": "0"},
    )
    print(json.dumps(c512, indent=2), flush=True)

    print("\n=== 3. Isolated Efficiency & Peak VRAM Benchmark across High L ===", flush=True)
    # Detect total GPU VRAM to size optional big-keep mode safely (~50% of total VRAM).
    try:
        qcmd = ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"]
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis:
            qcmd.extend(["-i", vis.split(",")[0]])
        tot_mib = float(subprocess.check_output(qcmd, text=True).splitlines()[0].strip())
    except Exception:
        tot_mib = 48000.0
    big_keep_bytes = str(int(max(8.0, (tot_mib / 1024.0) * 0.48) * (1024 ** 3)))
    print(f"Detected GPU VRAM: {tot_mib/1024.0:.1f} GiB -> big_keep_bytes={int(big_keep_bytes)/(1024**3):.1f} GiB", flush=True)

    all_rows = []
    skip_jax = set(args.skip_jax_lengths)
    for L in args.lengths:
        steps = 4 if L <= 512 else (2 if L <= 768 else 1)
        modes = [
            ("jax_cudnn", "jax_cudnn", {}),
            (
                "bc2_whole_fp32res_8g",
                "bc2_cuda",
                {"BC2_WHOLE_GRAPH": "1", "BC2_BF16_RES": "0", "BC2_BF16_CARRY": "0"},
            ),
            (
                "bc2_whole_bf16res_bigkeep",
                "bc2_cuda",
                {"BC2_WHOLE_GRAPH": "1", "BC2_BF16_RES": "1", "BC2_BF16_CARRY": "0", "BC2_KEEP_BYTES": big_keep_bytes},
            ),
            (
                "bc2_whole_bf16res_carry_bigkeep",
                "bc2_cuda",
                {"BC2_WHOLE_GRAPH": "1", "BC2_BF16_RES": "1", "BC2_BF16_CARRY": "1", "BC2_KEEP_BYTES": big_keep_bytes},
            ),
        ]
        if L >= 1024:
            # Skip redundant middle mode at L=1024 to stay comfortably inside 10-min limit.
            modes = [modes[1], modes[3], modes[0]]
        if L in skip_jax:
            modes = [m for m in modes if m[0] != "jax_cudnn"]

        print(f"\n--- L = {L} (steps={steps}, num_recycle={args.num_recycle}) ---", flush=True)
        jax_ms = None
        for label, backend, env_map in modes:
            res = _run_subprocess(
                [
                    "--worker", "bench",
                    "--L", str(L),
                    "--backend", backend,
                    "--model", args.model,
                    "--num-recycle", str(args.num_recycle),
                    "--steps", str(steps),
                ],
                env_map,
            )
            res["label"] = label
            all_rows.append(res)
            if not res.get("error"):
                if label == "jax_cudnn":
                    jax_ms = res["median_ms"]
                sp = f"{jax_ms / res['median_ms']:.2f}x" if (jax_ms and res["median_ms"] > 0) else "n/a"
                print(
                    f"  [L={L:4d}] {label:32s}: median={res['median_ms']:8.2f} ms ({sp:>6s} vs JAX) | "
                    f"compile+1st={res['compile_plus_first_s']:6.2f}s | peak_vram={res['peak_vram_gib']:5.2f} GiB | "
                    f"loss={res['loss']} finite={res['grad_finite']}",
                    flush=True,
                )
            else:
                print(f"  [L={L:4d}] {label:32s}: FAILED rc={res['returncode']}\n{res['stderr_tail'][-500:]}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
