"""Phase 3 end-to-end BindCraft2 campaign regression tests (pdl1_denovo & pdl1_vhh).

Runs short deterministic design + ProteinMPNN + refold loops via BC2DesignModel and
BC2ValPredictor on both de novo and VHH nanobody examples, including dropout=True.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = REPO_ROOT / "weights" / "alphafold"
MPNN_DIR = REPO_ROOT / "weights" / "proteinmpnn"
EXAMPLES_DIR = REPO_ROOT / "third_party" / "BindCraft2" / "examples"


@pytest.mark.parametrize("example_file", ["pdl1_denovo.json", "pdl1_vhh.json"])
def test_e2e_design_and_refold(example_file: str) -> None:
    import jax
    import jax.numpy as jnp
    from bindcraft.protein import BINDER_ALONE, Protein
    from bindcraft.protein_preparation import initialize_design_trajectory, sampled_trajectory_values
    from bindcraft.proteinmpnn import ProteinMPNNSequenceModel
    from bindcraft.settings import (
        build_design_settings,
        resolve_cyclic_offset_mode,
        select_design_and_validation_models,
    )
    from bindcraft.af2 import MONOMER_POOL, MULTIMER_POOL, campaign_length_bucket
    from bindcraft.model_weights import model_weights
    from bindcraft.target_schedule import losses_for_active_states
    from bindcraft.trajectory import build_stage_plan, primary_target_state, transfer_binder_sequences
    from bc2_cuda.design_step import BC2DesignModel
    from bc2_cuda.predictor import BC2ValPredictor
    from tests.dump_oracle_fixtures import load_campaign_settings

    if jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA GPU")

    settings_path = EXAMPLES_DIR / example_file
    if not settings_path.is_file():
        pytest.skip(f"Missing {settings_path}")

    settings = load_campaign_settings(settings_path, seed=42, dropout=True)
    design_settings = build_design_settings(settings)
    selected = select_design_and_validation_models(settings, MULTIMER_POOL, MONOMER_POOL)

    key = jax.random.PRNGKey(42)
    traj_key = jax.random.fold_in(key, 0)
    _, trajectory_targets = sampled_trajectory_values(design_settings, traj_key)
    binder_init_key, _ = jax.random.split(traj_key)
    protein_states, multi_chain_binders, losses = initialize_design_trajectory(
        design_settings, binder_init_key, trajectory_targets
    )
    primary_state = primary_target_state(protein_states)
    active_losses = losses_for_active_states(losses, protein_states)

    design_model = BC2DesignModel(
        presets=selected.design_models[:2],  # 2 multimer models for fast E2E smoke
        data_dir=str(WEIGHTS_DIR),
        num_recycle=1,
        cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
        length_bucket_size=campaign_length_bucket(settings),
        multi_chain_binders=multi_chain_binders,
        amino_acid_bias=design_settings.binder.amino_acid_bias,
        use_bf16=True,
        dropout=True,
    )

    stage_plan = build_stage_plan(design_settings, losses, multi_chain_binders, design_model, protein_states)
    stage0 = stage_plan[0]
    opt = stage0.sequence_optimizer
    current_states = protein_states
    loss_history: list[float] = []
    last_preds = None

    # Run 6 optimization steps with dropout=True.
    for step in range(6):
        sw, oh, temp, lscale = opt.sequence_parameters()
        m_name = selected.design_models[step % 2]
        preds, grads, loss_val = design_model.sequence_gradients(
            current_states,
            active_losses,
            model=m_name,
            softmax_weight=float(sw),
            one_hot_weight=float(oh),
            temperature=float(temp),
            logit_scale=float(lscale),
        )
        lv = float(np.asarray(loss_val))
        assert np.isfinite(lv), f"{example_file} step {step}: non-finite loss {lv}"
        for cname, g in grads.items():
            assert np.all(np.isfinite(np.asarray(g))), f"{example_file} step {step}: non-finite grad on {cname}"
        loss_history.append(lv)
        accum = {name: [grad] for name, grad in grads.items()}
        current_states = transfer_binder_sequences(current_states, opt.update_sequence(current_states, accum))
        last_preds = preds

    # Redesign with ProteinMPNN and refold with BC2ValPredictor (both multimer and ptm).
    val_models = ("model_1_multimer_v3", "model_1_ptm")
    val_model = BC2ValPredictor(
        presets=val_models,
        data_dir=str(WEIGHTS_DIR),
        num_recycle=2,
        cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
        length_bucket_size=campaign_length_bucket(settings),
        multi_chain_binders=multi_chain_binders,
        use_bf16=True,
    )
    _af2_w, mpnn_weights = model_weights(download=False)
    mpnn_model = ProteinMPNNSequenceModel(
        data_dir=str(mpnn_weights),
        max_cache_size=8,
        model_name=settings.get("mpnn_model", "v_48_020"),
        variant=settings.get("mpnn_variant", "negative"),
        omitted_amino_acids=design_settings.binder.omitted_amino_acids,
        amino_acid_bias=design_settings.binder.amino_acid_bias,
        multi_chain_binders=multi_chain_binders,
        length_bucket_size=campaign_length_bucket(settings),
    )
    mpnn_model.key = traj_key
    designed_preds = mpnn_model.predict({primary_state: last_preds[primary_state].protein_complex})
    cand_complex = designed_preds[primary_state].protein_complex

    refold_complex = val_model.predict({primary_state: cand_complex}, model="model_1_multimer_v3")[primary_state]
    binder_only = {k: v for k, v in cand_complex.items() if "binder" in k}
    refold_monomer = val_model.predict({BINDER_ALONE: binder_only}, model="model_1_ptm")[BINDER_ALONE]

    plddt_c = float(np.asarray(refold_complex.metrics["plddt"]).mean())
    ptm_c = float(np.asarray(refold_complex.metrics["ptm"]))
    plddt_m = float(np.asarray(refold_monomer.metrics["plddt"]).mean())
    print(
        f"  [e2e {example_file}] losses={[round(x, 3) for x in loss_history]} "
        f"refold_complex(pLDDT={plddt_c:.3f}, pTM={ptm_c:.3f}) refold_monomer(pLDDT={plddt_m:.3f})",
        flush=True,
    )
    assert 0.0 < plddt_c <= 1.0
    assert 0.0 < ptm_c <= 1.0
    assert 0.0 < plddt_m <= 1.0
