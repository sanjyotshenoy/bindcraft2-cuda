#!/usr/bin/env python3
"""Capture deterministic JAX oracle fixtures from BindCraft2 for CUDA parity tests.

Generates three fixture groups under --out (default: fixtures/pdl1_denovo_seed42):
  1. target_features.npz     - Static target/complex input features for the trajectory.
  2. design_steps/step_*.npz - Per-step logits, soft/hard sequence X_t, model name,
                               AF2 forward outputs, upstream cotangents from JAX losses,
                               and ground-truth dL/dX_t and dL/dTheta_t.
  3. refold_cases/*.npz      - Monomer (ptm) and multimer (multimer_v3) forward refolding
                               inputs + outputs (atom37, pLDDT, PAE, pTM, ipTM, i_pDAE).

Use --dry-run-cpu to validate settings, weights, and target preparation on a CPU node
without invoking JAX GPU compilation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_STEPS = (0, 1, 49, 50, 74, 75, 119, 120)
REPO_ROOT = Path(__file__).resolve().parent.parent


def _to_np(x: Any) -> np.ndarray:
    return np.asarray(x)


def _compute_interface_pdae(
    pae: np.ndarray,
    binder_len: int,
    total_len: int,
) -> float:
    """Compute mean symmetric interface PAE / 31.0 (BindCraft2 i_pDAE convention)."""
    if binder_len <= 0 or binder_len >= total_len:
        return float("nan")
    # Assumes chains are ordered alphabetically: binder vs target; exact per-slice
    # i_pDAE is also stored from BindCraft2's own INTERFACE_PDAE_METRICS when available.
    b_to_t = pae[:binder_len, binder_len:total_len]
    t_to_b = pae[binder_len:total_len, :binder_len]
    return float(0.5 * (b_to_t.mean() + t_to_b.mean()))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--settings",
        type=Path,
        default=REPO_ROOT / "third_party/BindCraft2/examples/pdl1_denovo.json",
        help="Path to BindCraft2 campaign JSON.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO_ROOT / "fixtures/pdl1_denovo_seed42",
        help="Output directory for .npz oracle fixtures.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--steps",
        type=int,
        nargs="+",
        default=list(DEFAULT_STEPS),
        help="Global design step indices to capture.",
    )
    parser.add_argument(
        "--max-refold-seqs",
        type=int,
        default=2,
        help="Number of redesigned (or trajectory) sequences to capture for refold parity.",
    )
    parser.add_argument(
        "--dropout",
        action="store_true",
        help="Enable dropout during design steps (disabled by default for deterministic grad parity).",
    )
    parser.add_argument(
        "--dry-run-cpu",
        action="store_true",
        help="Validate imports, settings, weights, and target preparation on CPU and exit.",
    )
    return parser.parse_args()


def load_campaign_settings(settings_path: Path, seed: int, dropout: bool) -> dict[str, Any]:
    from bindcraft.preflight import cleaned_campaign_settings
    from bindcraft.settings import read_settings

    overrides = {
        "campaign_seed": seed,
        "autotune": False,
        "desperation": False,
        "use_cueq": False,
        "design_dropout": bool(dropout),
        "number_of_final_designs": 1,
        "max_trajectories": 1,
        "compile_next_length": False,
    }
    raw = read_settings(str(settings_path), overrides)
    return cleaned_campaign_settings(raw)


def main() -> int:
    args = parse_args()

    # Default AF2 weights to repo-local git-ignored weights/ directory if unset.
    if not os.environ.get("BINDCRAFT_WEIGHTS") and not os.environ.get("BINDCRAFT_AF2_PARAMS"):
        local_weights = REPO_ROOT / "weights"
        if (local_weights / "alphafold").is_dir():
            os.environ["BINDCRAFT_WEIGHTS"] = str(local_weights)

    import jax
    import jax.numpy as jnp

    from bindcraft.af2 import (
        AlphaFoldDesignModel,
        MONOMER_POOL,
        MULTIMER_POOL,
        alphafold_input_features,
        alphafold_prediction_metrics,
        align_prediction_to_target_template,
        interface_asym_ids,
        prepare_design_sequence_features,
        recycled_alphafold_outputs,
        residue_entity_ids,
    )
    from bindcraft.campaign import campaign_design_model, campaign_design_plan
    from bindcraft.filters import (
        INTERFACE_PDAE_METRICS,
        binder_chain_sequences,
    )
    from bindcraft.loss import frozen_interface_arguments
    from bindcraft.model_weights import missing_model_weights, model_weights
    from bindcraft.prediction import (
        collect_shared_chains,
        concatenate_chain_arrays,
        residue_chain_ids,
        split_residue_arrays_by_chain,
    )
    from bindcraft.protein import (
        BINDER_ALONE,
        Protein,
        ResidueFlags,
        StructurePrediction,
        has_residue_flag,
        real_residue_weights,
    )
    from bindcraft.protein_preparation import (
        initialize_design_trajectory,
        sampled_trajectory_values,
    )
    from bindcraft.proteinmpnn import ProteinMPNNSequenceModel
    from bindcraft.settings import (
        build_design_settings,
        resolve_cyclic_offset_mode,
        select_design_and_validation_models,
    )
    from bindcraft.trajectory import (
        STAGE_NAMES,
        build_stage_plan,
        primary_target_state,
        run_gradient_design_stage,
        transfer_binder_sequences,
    )
    from bindcraft.target_schedule import (
        FixedTargetSchedule,
        losses_for_active_states,
    )

    af2_weights, mpnn_weights = model_weights(download=False)
    missing = missing_model_weights(af2_weights, mpnn_weights)
    if missing:
        raise RuntimeError("Missing model weights:\n  " + "\n  ".join(missing))

    settings = load_campaign_settings(args.settings, args.seed, args.dropout)
    design_settings = build_design_settings(settings)
    selected_models = select_design_and_validation_models(settings, MULTIMER_POOL, MONOMER_POOL)

    key = jax.random.PRNGKey(args.seed)
    traj_key = jax.random.fold_in(key, 0)
    drawn, trajectory_targets = sampled_trajectory_values(design_settings, traj_key)
    binder_init_key, _ = jax.random.split(traj_key)
    protein_states, multi_chain_binders, losses = initialize_design_trajectory(
        design_settings, binder_init_key, trajectory_targets
    )
    primary_state = primary_target_state(protein_states)
    chain_names = tuple(sorted(protein_states[primary_state]))
    chain_lengths = tuple(len(protein_states[primary_state][c]) for c in chain_names)

    summary = {
        "settings": str(args.settings),
        "seed": args.seed,
        "dropout": bool(args.dropout),
        "jax_backend": jax.default_backend(),
        "jax_devices": [str(d) for d in jax.devices()],
        "af2_weights": af2_weights,
        "design_models": list(selected_models.design_models),
        "validation_models": list(selected_models.validation_models),
        "binder_length": int(drawn["binder_length"]),
        "primary_state": primary_state,
        "chain_names": list(chain_names),
        "chain_lengths": list(chain_lengths),
        "capture_steps": sorted(set(args.steps)),
    }
    print("Oracle fixture configuration:", json.dumps(summary, indent=2), flush=True)

    if args.dry_run_cpu:
        print("DRY RUN CPU OK: settings, weights, and trajectory initialization verified.")
        return 0

    if jax.default_backend() != "gpu":
        raise RuntimeError(
            f"Refusing to dump oracle fixtures on backend={jax.default_backend()!r}; run on a GPU node."
        )

    out_dir: Path = args.out
    steps_dir = out_dir / "design_steps"
    refold_dir = out_dir / "refold_cases"
    steps_dir.mkdir(parents=True, exist_ok=True)
    refold_dir.mkdir(parents=True, exist_ok=True)

    # Save static target & complex features.
    concat = concatenate_chain_arrays(
        chain_names, protein_states[primary_state], "sequence", "atoms", "atom_mask", "flags", "residue_index"
    )
    asym_id = residue_chain_ids(chain_lengths)
    entity_id = residue_entity_ids(chain_names, chain_lengths, multi_chain_binders)
    seq_mask = real_residue_weights(concat["flags"])
    init_inputs = alphafold_input_features(
        concat["sequence"],
        concat["sequence"],
        concat["atoms"],
        concat["atom_mask"],
        concat["residue_index"],
        asym_id,
        seq_mask,
        concat["flags"],
        jnp.asarray(False),
        cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
        entity_id=entity_id,
        target_flexibility=float(settings.get("target_flexibility", 0.0)),
        large_complex_initialization=False,
    )
    np.savez(
        out_dir / "target_features.npz",
        chain_names=np.asarray(chain_names),
        chain_lengths=np.asarray(chain_lengths, dtype=np.int32),
        aatype=_to_np(init_inputs["aatype"]),
        residue_index=_to_np(init_inputs["residue_index"]),
        offset=_to_np(init_inputs["offset"]),
        asym_id=_to_np(init_inputs["asym_id"]),
        entity_id=_to_np(init_inputs["entity_id"]),
        sym_id=_to_np(init_inputs["sym_id"]),
        seq_mask=_to_np(init_inputs["seq_mask"]),
        flags=_to_np(concat["flags"]),
        atoms=_to_np(concat["atoms"]),
        atom_mask=_to_np(concat["atom_mask"]),
        template_aatype=_to_np(init_inputs["template_aatype"]),
        template_all_atom_positions=_to_np(init_inputs["template_all_atom_positions"]),
        template_all_atom_mask=_to_np(init_inputs["template_all_atom_mask"]),
        template_pseudo_beta=_to_np(init_inputs["template_pseudo_beta"]),
        template_pseudo_beta_mask=_to_np(init_inputs["template_pseudo_beta_mask"]),
        init_sequence=_to_np(concat["sequence"]),
    )
    print(f"Saved {out_dir / 'target_features.npz'}", flush=True)

    design_plan = campaign_design_plan(settings)
    design_model = campaign_design_model(design_plan, selected_models.design_models, af2_weights, settings)
    design_model.key = traj_key
    design_model.dropout = bool(args.dropout)

    capture_steps = set(args.steps)
    step_counter = {"t": 0}
    captured_steps: list[int] = []

    capture_jit_cache: dict[tuple[Any, ...], Any] = {}

    def capture_step_oracle(
        t: int,
        stage_name: str,
        active_states: dict[str, dict[str, Protein]],
        active_losses: dict[str, Any],
        model_name: str,
        softmax_weight: float,
        one_hot_weight: float,
        temperature: float,
        logit_scale: float,
        step_key: jax.Array,
    ) -> dict[str, np.ndarray]:
        """Compute exact forward tensors, upstream loss cotangents, and dL/dX, dL/dTheta."""
        complex_chains = active_states[primary_state]
        c_names = tuple(sorted(complex_chains))
        c_lengths = tuple(len(complex_chains[c]) for c in c_names)
        arrs = concatenate_chain_arrays(c_names, complex_chains, "sequence", "atoms", "atom_mask", "flags", "residue_index")
        c_asym = residue_chain_ids(c_lengths)
        c_entity = residue_entity_ids(c_names, c_lengths, design_model.multi_chain_binders)
        c_iface_asym = interface_asym_ids(c_names, c_lengths)
        c_seq_mask = real_residue_weights(arrs["flags"])
        dropout_arr = jnp.asarray(design_model.dropout)

        model_family = design_model.model_families[model_name]
        runner = design_model._alphafold_runner(model_family, None)
        params = design_model.model_parameters[model_name]

        weights_map = {name: jnp.asarray(entry.weight, dtype=jnp.float32) for name, entry in active_losses.items()}
        _, shared_chains = collect_shared_chains(active_states)
        frozen_ifaces = frozen_interface_arguments(active_losses, shared_chains)

        jit_key = (model_family, c_names, c_lengths, tuple(sorted(active_losses)), design_model.num_recycle)
        compiled_capture = capture_jit_cache.get(jit_key)
        if compiled_capture is None:
            def _capture_fn(
                p_params, p_key, seq_logits, atoms, atom_mask, flags, res_idx,
                asym, entity, iface_asym, s_mask, d_out, w_map, f_ifaces,
                sw, oh, temp, lscale,
            ):
                def trunk_fn(seq_feat: jax.Array, seq_prof: jax.Array):
                    inputs = alphafold_input_features(
                        seq_feat, seq_prof, atoms, atom_mask, res_idx, asym, s_mask, flags, d_out,
                        design_model.cyclic_offset_mode, entity, design_model.target_flexibility,
                        design_model.large_complex_initialization,
                    )
                    af_out = recycled_alphafold_outputs(runner, p_params, p_key, inputs, design_model.num_recycle)
                    atom37 = af_out["structure_module"]["final_atom_positions"].astype(jnp.float32)
                    atom37_mask = af_out["structure_module"]["final_atom_mask"].astype(bool)
                    distogram_logits = af_out["distogram"]["logits"].astype(jnp.float32)
                    plddt_logits = af_out["predicted_lddt"]["logits"].astype(jnp.float32)
                    pae_logits = af_out["predicted_aligned_error"]["logits"].astype(jnp.float32)
                    pae_breaks = af_out["predicted_aligned_error"]["breaks"].astype(jnp.float32)
                    exp_res_logits = af_out["experimentally_resolved"]["logits"].astype(jnp.float32)
                    return (distogram_logits, plddt_logits, pae_logits, atom37), (atom37_mask, pae_breaks, exp_res_logits)

                def loss_from_outputs(
                    distogram_logits, plddt_logits, pae_logits, atom37,
                    atom37_mask, pae_breaks, exp_res_logits,
                ):
                    fake_af_out = {
                        "distogram": {"logits": distogram_logits},
                        "predicted_lddt": {"logits": plddt_logits},
                        "predicted_aligned_error": {"logits": pae_logits, "breaks": pae_breaks},
                        "experimentally_resolved": {"logits": exp_res_logits},
                    }
                    metrics = alphafold_prediction_metrics(fake_af_out, s_mask, iface_asym)
                    aligned_pos = align_prediction_to_target_template(
                        atom37.astype(jnp.float16), atom37_mask, atoms, atom_mask, flags
                    )
                    in_split = split_residue_arrays_by_chain(
                        c_names, c_lengths,
                        sequence=seq_logits, atoms=atoms, atom_mask=atom_mask, flags=flags, residue_index=res_idx,
                    )
                    pred_split = split_residue_arrays_by_chain(
                        c_names, c_lengths, atoms=aligned_pos, atom_mask=atom37_mask
                    )
                    in_complex = {n: Protein(**in_split[n]) for n in c_names}
                    pred_complex = {n: in_complex[n].replace(**pred_split[n]) for n in c_names}
                    p_states = {primary_state: in_complex}
                    preds = {primary_state: StructurePrediction(protein_complex=pred_complex, metrics=dict(metrics))}
                    w_losses = {
                        name: w_map[name] * entry.function(p_states, preds, **f_ifaces.get(name, {}))
                        for name, entry in active_losses.items()
                    }
                    total = sum(w_losses.values()) if w_losses else jnp.asarray(0.0)
                    return total, metrics

                def param_fn(logits: jax.Array):
                    return prepare_design_sequence_features(
                        logits, flags, sw, oh, temp, lscale, design_model.amino_acid_bias
                    )

                (seq_feat, seq_prof), vjp_param = jax.vjp(param_fn, seq_logits)
                (dist_logits, plddt_logits, pae_logits, atom37), vjp_trunk, (atom37_mask, pae_breaks, exp_res_logits) = (
                    jax.vjp(trunk_fn, seq_feat, seq_prof, has_aux=True)
                )
                (total_loss, metrics), (g_dist, g_plddt_logits, g_pae_logits, g_atom37) = jax.value_and_grad(
                    loss_from_outputs, argnums=(0, 1, 2, 3), has_aux=True
                )(dist_logits, plddt_logits, pae_logits, atom37, atom37_mask, pae_breaks, exp_res_logits)
                g_seq_feat, g_seq_prof = vjp_trunk((g_dist, g_plddt_logits, g_pae_logits, g_atom37))
                (g_logits,) = vjp_param((g_seq_feat, g_seq_prof))
                return (
                    seq_feat, seq_prof, dist_logits, plddt_logits, pae_logits, pae_breaks,
                    atom37, atom37_mask, total_loss, metrics,
                    g_dist, g_plddt_logits, g_pae_logits, g_atom37, g_seq_feat, g_seq_prof, g_logits,
                )

            compiled_capture = jax.jit(_capture_fn)
            capture_jit_cache[jit_key] = compiled_capture

        seq_logits = arrs["sequence"].astype(jnp.float32)
        (
            seq_feat, seq_prof, dist_logits, plddt_logits, pae_logits, pae_breaks,
            atom37, atom37_mask, total_loss, metrics,
            g_dist, g_plddt_logits, g_pae_logits, g_atom37, g_seq_feat, g_seq_prof, g_logits,
        ) = compiled_capture(
            params, step_key, seq_logits, arrs["atoms"], arrs["atom_mask"], arrs["flags"], arrs["residue_index"],
            c_asym, c_entity, c_iface_asym, c_seq_mask, dropout_arr, weights_map, frozen_ifaces,
            jnp.asarray(softmax_weight, dtype=jnp.float32),
            jnp.asarray(one_hot_weight, dtype=jnp.float32),
            jnp.asarray(temperature, dtype=jnp.float32),
            jnp.asarray(logit_scale, dtype=jnp.float32),
        )

        return {
            "step": np.asarray(t, dtype=np.int32),
            "stage": np.asarray(stage_name),
            "model_name": np.asarray(model_name),
            "num_recycle": np.asarray(design_model.num_recycle, dtype=np.int32),
            "dropout": np.asarray(design_model.dropout, dtype=np.bool_),
            "softmax_weight": np.asarray(softmax_weight, dtype=np.float32),
            "one_hot_weight": np.asarray(one_hot_weight, dtype=np.float32),
            "temperature": np.asarray(temperature, dtype=np.float32),
            "logit_scale": np.asarray(logit_scale, dtype=np.float32),
            "logits_in": _to_np(seq_logits),
            "sequence_features": _to_np(seq_feat),
            "sequence_profile": _to_np(seq_prof),
            "flags": _to_np(arrs["flags"]),
            "distogram_logits": _to_np(dist_logits),
            "plddt_logits": _to_np(plddt_logits),
            "plddt": _to_np(metrics["plddt"]),
            "pae_logits": _to_np(pae_logits),
            "pae_breaks": _to_np(pae_breaks),
            "pae": _to_np(metrics["pae"]),
            "ptm": _to_np(metrics["ptm"]),
            "iptm": _to_np(metrics["iptm"]),
            "atom37_positions": _to_np(atom37),
            "atom37_mask": _to_np(atom37_mask),
            "total_loss": _to_np(total_loss),
            "grad_distogram": _to_np(g_dist),
            "grad_plddt_logits": _to_np(g_plddt_logits),
            "grad_pae_logits": _to_np(g_pae_logits),
            "grad_atom37": _to_np(g_atom37),
            "grad_sequence_features": _to_np(g_seq_feat),
            "grad_sequence_profile": _to_np(g_seq_prof),
            "grad_logits": _to_np(g_logits),
        }

    # Run all 4 gradient stages cleanly (without early stage filter abort) so we cover
    # every requested step index across screen -> refine -> anneal -> harden.
    stage_plan = build_stage_plan(design_settings, losses, multi_chain_binders, design_model, protein_states)
    current_states = protein_states
    last_predictions = None

    for stage in stage_plan:
        opt = stage.sequence_optimizer
        design_model.dropout = bool(args.dropout) and stage.dropout
        n_iters = int(opt.iterations)
        print(f"Running stage {stage.name!r}: {n_iters} steps (global step starts at {step_counter['t']})", flush=True)
        for _ in range(n_iters):
            t = step_counter["t"]
            sw, oh, temp, lscale = opt.sequence_parameters()
            active_losses = losses_for_active_states(losses, current_states)
            # Sample model once so captured step and actual trajectory step use the identical model + key.
            model_name = design_model._sample_design_model()
            step_key = design_model.key

            captured_payload = None
            if t in capture_steps:
                captured_payload = capture_step_oracle(
                    t, stage.name, current_states, active_losses, model_name,
                    float(sw), float(oh), float(temp), float(lscale), step_key
                )

            preds, chain_grads, loss_val = design_model.sequence_gradients(
                current_states,
                active_losses,
                model=model_name,
                softmax_weight=float(sw),
                one_hot_weight=float(oh),
                temperature=float(temp),
                logit_scale=float(lscale),
            )
            last_predictions = preds
            accum = {name: [grad] for name, grad in chain_grads.items()}
            next_states = transfer_binder_sequences(current_states, opt.update_sequence(current_states, accum))

            if captured_payload is not None:
                next_concat = concatenate_chain_arrays(chain_names, next_states[primary_state], "sequence")
                captured_payload["logits_out"] = _to_np(next_concat["sequence"].astype(jnp.float32))
                captured_payload["traj_total_loss"] = _to_np(loss_val)
                step_file = steps_dir / f"step_{t:04d}.npz"
                np.savez(step_file, **captured_payload)
                captured_steps.append(t)
                print(
                    f"  [captured step {t:4d} ({stage.name:6s}, {model_name})] "
                    f"loss={float(loss_val):.4f} plddt={float(captured_payload['plddt'].mean()):.3f} "
                    f"iptm={float(captured_payload['iptm']):.3f}",
                    flush=True,
                )

            current_states = next_states
            step_counter["t"] += 1

    # Refolding cases: generate ProteinMPNN sequences from the final trajectory complex
    # and run both multimer_v3 and ptm validation models (3 recycles, dropout=False).
    print("Capturing refold oracle cases (multimer_v3 + ptm)...", flush=True)
    mpnn_model = ProteinMPNNSequenceModel(
        data_dir=mpnn_weights,
        max_cache_size=16,
        model_name=settings.get("mpnn_model", "v_48_020"),
        variant=settings.get("mpnn_variant", "negative"),
        omitted_amino_acids=design_settings.binder.omitted_amino_acids,
        amino_acid_bias=design_settings.binder.amino_acid_bias,
        multi_chain_binders=multi_chain_binders,
        length_bucket_size=design_plan.length_bucket_size,
        target_pad_length=design_plan.target_pad_length,
    )
    mpnn_model.key = traj_key

    refold_models = ("model_1_multimer_v3", "model_2_multimer_v3", "model_1_ptm", "model_2_ptm")
    val_model = AlphaFoldDesignModel(
        presets=refold_models,
        data_dir=af2_weights,
        max_cache_size=16,
        num_recycle=int(settings.get("validation_recycles", 3)),
        cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
        subbatch_size=design_plan.subbatch_size,
        attention_backend=design_plan.attention_backend,
        use_cueq=False,
        use_remat=True,
        length_bucket_size=design_plan.length_bucket_size,
        dropout=False,
        multi_chain_binders=multi_chain_binders,
        target_pad_length=design_plan.target_pad_length,
    )
    val_model.key = traj_key

    binder_chain = design_settings.designed_binder_chain
    target_chain = f"{design_settings.target_chain_prefix}_{primary_state}"
    candidate_states_list = [current_states]

    # Try generating MPNN redesigns from the final predicted complex.
    if last_predictions is not None and primary_state in last_predictions:
        from bindcraft.MPNN_stage import mark_redesign_residues

        pred_complex = last_predictions[primary_state].protein_complex
        redesign_complex = mark_redesign_residues(
            pred_complex, binder_chain, target_chain, settings, multi_chain_binder=multi_chain_binders
        )
        for _ in range(max(0, args.max_refold_seqs - 1)):
            sampled = mpnn_model.predict({primary_state: redesign_complex})
            if primary_state in sampled:
                cand_complex = dict(current_states[primary_state])
                cand_complex[binder_chain] = cand_complex[binder_chain].replace(
                    sequence=sampled[primary_state].protein_complex[binder_chain].sequence
                )
                candidate_states_list.append({primary_state: cand_complex})

    refold_manifest = []
    for cand_idx, cand_states in enumerate(candidate_states_list[: args.max_refold_seqs]):
        binder_seq_str = binder_chain_sequences(cand_states[primary_state], binder_chain)
        for model_name in refold_models:
            is_multimer = "multimer" in model_name
            eval_states = (
                cand_states
                if is_multimer
                else {BINDER_ALONE: {binder_chain: cand_states[primary_state][binder_chain]}}
            )
            state_key = primary_state if is_multimer else BINDER_ALONE
            preds = val_model.predict(eval_states, model=model_name)
            pred = preds[state_key]

            c_names = tuple(sorted(eval_states[state_key]))
            c_lengths = tuple(len(eval_states[state_key][c]) for c in c_names)
            in_arrs = concatenate_chain_arrays(
                c_names, eval_states[state_key], "sequence", "atoms", "atom_mask", "flags", "residue_index"
            )
            out_arrs = concatenate_chain_arrays(c_names, pred.protein_complex, "atoms", "atom_mask")

            ipdae_metrics = {}
            if is_multimer:
                for m_name, fn in INTERFACE_PDAE_METRICS.items():
                    val = fn(eval_states, preds, prediction_state=primary_state, binder=binder_chain, target=target_chain)
                    if val is not None:
                        ipdae_metrics[m_name] = float(val)

            case_file = refold_dir / f"cand{cand_idx:02d}_{model_name}.npz"
            np.savez(
                case_file,
                model_name=np.asarray(model_name),
                is_multimer=np.asarray(is_multimer, dtype=np.bool_),
                num_recycle=np.asarray(val_model.num_recycle, dtype=np.int32),
                binder_sequence=np.asarray(binder_seq_str),
                chain_names=np.asarray(c_names),
                chain_lengths=np.asarray(c_lengths, dtype=np.int32),
                sequence=_to_np(in_arrs["sequence"]),
                aatype=_to_np(in_arrs["sequence"].argmax(-1).astype(jnp.int32)),
                input_atoms=_to_np(in_arrs["atoms"]),
                input_atom_mask=_to_np(in_arrs["atom_mask"]),
                flags=_to_np(in_arrs["flags"]),
                residue_index=_to_np(in_arrs["residue_index"]),
                atom37_positions=_to_np(out_arrs["atoms"].astype(jnp.float32)),
                atom37_mask=_to_np(out_arrs["atom_mask"]),
                plddt=_to_np(pred.metrics["plddt"]),
                pae=_to_np(pred.metrics["pae"]),
                ptm=_to_np(pred.metrics["ptm"]),
                iptm=_to_np(pred.metrics["iptm"]),
                ipdae_json=np.asarray(json.dumps(ipdae_metrics)),
            )
            entry = {
                "file": str(case_file.relative_to(out_dir)),
                "model": model_name,
                "is_multimer": is_multimer,
                "mean_plddt": float(np.asarray(pred.metrics["plddt"]).mean()),
                "ptm": float(np.asarray(pred.metrics["ptm"])),
                "iptm": float(np.asarray(pred.metrics["iptm"])),
                "ipdae": ipdae_metrics,
            }
            refold_manifest.append(entry)
            print(
                f"  [refold cand{cand_idx:02d} {model_name:20s}] "
                f"pLDDT={entry['mean_plddt']:.3f} pTM={entry['ptm']:.3f} ipTM={entry['iptm']:.3f} "
                f"i_pDAE={ipdae_metrics}",
                flush=True,
            )

    manifest = {
        **summary,
        "total_steps_executed": step_counter["t"],
        "captured_steps": captured_steps,
        "refold_cases": refold_manifest,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Done. Wrote oracle manifest to {out_dir / 'manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
