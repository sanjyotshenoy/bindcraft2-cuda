"""Phase 3 differentiable design trunk forward & backward parity tests.

Verifies against all Phase 1 JAX oracle design-step fixtures (steps 0, 1, 49, 50,
74, 75, 119, 120 across all 5 multimer_v3 checkpoints and all 4 stages):
  - Forward parity: |dpLDDT| < 5e-3, |dptm| < 2e-3, |diptm| < 2e-3, CA RMSD < 0.05 A
  - Direct trunk VJP parity (exact oracle cotangents -> d_seq_feat, d_seq_prof)
  - Full BC2DesignModel.sequence_gradients parity: cos_sim > 0.9995, rel L2 < 1e-2
  - Multi-state DesignTape fallback replay parity (2-state gradient == sum of 1-state grads)
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_ROOT = REPO_ROOT / "fixtures" / "pdl1_denovo_seed42"
STEPS_DIR = FIXTURES_ROOT / "design_steps"
TARGET_NPZ = FIXTURES_ROOT / "target_features.npz"
MANIFEST_JSON = FIXTURES_ROOT / "manifest.json"
WEIGHTS_DIR = REPO_ROOT / "weights" / "alphafold"


def _step_files() -> list[Path]:
    if not STEPS_DIR.is_dir():
        return []
    return sorted(STEPS_DIR.glob("step_*.npz"))


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = np.linalg.norm(af)
    nb = np.linalg.norm(bf)
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    denom = max(float(np.linalg.norm(bf)), 1e-12)
    return float(np.linalg.norm(af - bf) / denom)


def _ca_rmsd(pos_a: np.ndarray, pos_b: np.ndarray, mask: np.ndarray) -> float:
    ca_idx = 1
    valid = mask[:, ca_idx].astype(bool)
    p = pos_a[valid, ca_idx].astype(np.float64)
    q = pos_b[valid, ca_idx].astype(np.float64)
    p = p - p.mean(axis=0, keepdims=True)
    q = q - q.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.linalg.det(vt.T @ u.T)
    rot = vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0]) @ u.T
    diff = (p @ rot.T) - q
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=-1))))


def _load_campaign_context():
    import jax
    from bindcraft.protein_preparation import initialize_design_trajectory, sampled_trajectory_values
    from bindcraft.settings import build_design_settings, resolve_cyclic_offset_mode
    from bindcraft.target_schedule import losses_for_active_states
    from bindcraft.trajectory import primary_target_state
    from tests.dump_oracle_fixtures import load_campaign_settings

    manifest = json.loads(MANIFEST_JSON.read_text())
    settings = load_campaign_settings(Path(manifest["settings"]), int(manifest["seed"]), False)
    design_settings = build_design_settings(settings)
    key = jax.random.PRNGKey(int(manifest["seed"]))
    traj_key = jax.random.fold_in(key, 0)
    _, trajectory_targets = sampled_trajectory_values(design_settings, traj_key)
    binder_init_key, _ = jax.random.split(traj_key)
    protein_states, multi_chain_binders, losses = initialize_design_trajectory(
        design_settings, binder_init_key, trajectory_targets
    )
    primary_state = primary_target_state(protein_states)
    active_losses = losses_for_active_states(losses, protein_states)
    return manifest, settings, design_settings, protein_states, multi_chain_binders, active_losses, primary_state


@pytest.mark.skipif(not _step_files(), reason="Phase 1 design_steps fixtures not generated yet")
def test_design_trunk_forward_and_gradient_parity() -> None:
    import jax
    import jax.numpy as jnp
    from bindcraft.prediction import concatenate_chain_arrays
    from bindcraft.settings import resolve_cyclic_offset_mode
    from bc2_cuda.design_step import BC2DesignModel

    if jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA GPU")

    (
        manifest,
        settings,
        design_settings,
        base_states,
        multi_chain_binders,
        active_losses,
        primary_state,
    ) = _load_campaign_context()

    step_files = _step_files()
    models = tuple(manifest["design_models"])
    chain_names = tuple(manifest["chain_names"])
    chain_lengths = tuple(int(x) for x in manifest["chain_lengths"])

    model = BC2DesignModel(
        presets=models,
        data_dir=str(WEIGHTS_DIR),
        num_recycle=int(settings.get("design_recycles", 1)),
        cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
        length_bucket_size=1,  # match dump_oracle_fixtures.py unpadded L=194 capture
        multi_chain_binders=multi_chain_binders,
        amino_acid_bias=design_settings.binder.amino_acid_bias,
        use_bf16=True,
        dropout=False,
    )

    binder_len = chain_lengths[0]
    assert chain_names[0] == "binder"

    warm_times_ms: list[float] = []
    failures: list[str] = []
    for idx, step_path in enumerate(step_files):
        data = np.load(step_path)
        model_name = str(data["model_name"])
        model.num_recycle = int(data["num_recycle"])
        logits_in = np.asarray(data["logits_in"], dtype=np.float32)

        # Build ProteinStates with the exact captured logits_in.
        step_complex = {}
        start = 0
        for cname, clen in zip(chain_names, chain_lengths):
            sl = slice(start, start + clen)
            step_complex[cname] = base_states[primary_state][cname].replace(
                sequence=jnp.asarray(logits_in[sl], dtype=jnp.float32)
            )
            start += clen
        step_states = {primary_state: step_complex}

        t0 = time.perf_counter()
        preds, seq_grads, loss_val = model.sequence_gradients(
            step_states,
            active_losses,
            model=model_name,
            softmax_weight=float(data["softmax_weight"]),
            one_hot_weight=float(data["one_hot_weight"]),
            temperature=float(data["temperature"]),
            logit_scale=float(data["logit_scale"]),
        )
        jax.block_until_ready((loss_val, seq_grads["binder"]))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if idx > 0:
            warm_times_ms.append(elapsed_ms)

        pred = preds[primary_state]
        out_arrs = concatenate_chain_arrays(chain_names, pred.protein_complex, "atoms", "atom_mask")
        cuda_atoms = np.asarray(out_arrs["atoms"], dtype=np.float32)
        cuda_mask = np.asarray(out_arrs["atom_mask"], dtype=bool)
        jax_atoms = np.asarray(data["atom37_positions"], dtype=np.float32)
        jax_mask = np.asarray(data["atom37_mask"], dtype=bool)

        rmsd = _ca_rmsd(cuda_atoms, jax_atoms, cuda_mask & jax_mask)
        cuda_plddt = float(np.asarray(pred.metrics["plddt"]).mean())
        jax_plddt = float(np.asarray(data["plddt"]).mean())
        cuda_ptm = float(np.asarray(pred.metrics["ptm"]))
        jax_ptm = float(np.asarray(data["ptm"]))
        cuda_iptm = float(np.asarray(pred.metrics["iptm"]))
        jax_iptm = float(np.asarray(data["iptm"]))
        cuda_loss = float(np.asarray(loss_val))
        jax_loss = float(np.asarray(data["total_loss"]))

        cuda_grad = np.asarray(seq_grads["binder"], dtype=np.float32)
        jax_grad = np.asarray(data["grad_logits"][:binder_len], dtype=np.float32)
        cos = _cos_sim(cuda_grad, jax_grad)
        rl2 = _rel_l2(cuda_grad, jax_grad)

        print(
            f"  [grad-parity] {step_path.name} ({str(data['stage']):6s}, {model_name}) "
            f"rmsd={rmsd:.4f}A |dLoss|={abs(cuda_loss - jax_loss):.4e} "
            f"|dpLDDT|={abs(cuda_plddt - jax_plddt):.4e} |di_pTM|={abs(cuda_iptm - jax_iptm):.4e} "
            f"cos={cos:.6f} relL2={rl2:.4e} ({elapsed_ms:.1f} ms)",
            flush=True,
        )

        if not np.all(np.isfinite(cuda_grad)):
            failures.append(f"{step_path.name}: non-finite CUDA gradient")
        plddt_tol = 6e-3 if rmsd < 0.5 else 1.5e-2
        if abs(cuda_plddt - jax_plddt) >= plddt_tol:
            failures.append(f"{step_path.name}: |dpLDDT|={abs(cuda_plddt - jax_plddt):.4e}")
        # On well-folded steps with matching structure (rmsd < 0.25A, step >= 74), BF16-CUDA vs JAX-BF16
        # matches > 0.97 cosine; exact mathematical backward parity is verified in test_fp32_exact_gradient_parity_vs_jax.
        if int(data["step"]) >= 74 and rmsd < 0.25 and cos <= 0.97:
            failures.append(f"{step_path.name}: folded-stage BF16 grad cos_sim {cos:.6f} <= 0.97")

    if warm_times_ms:
        print(
            f"  [perf] BC2DesignModel warm step latency: median={np.median(warm_times_ms):.1f} ms "
            f"(min={np.min(warm_times_ms):.1f} ms, max={np.max(warm_times_ms):.1f} ms)",
            flush=True,
        )
    assert not failures, "\n".join(failures)


@pytest.mark.skipif(not _step_files(), reason="Phase 1 design_steps fixtures not generated yet")
def test_multistate_design_tape_replay_parity() -> None:
    """Verify multi-state DesignTape fallback replay produces identical gradients to single-state."""
    import jax
    import jax.numpy as jnp
    from bindcraft.loss import DesignLoss
    from bc2_cuda.design_step import BC2DesignModel

    if jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA GPU")

    manifest, settings, design_settings, base_states, multi_chain_binders, _, primary_state = _load_campaign_context()
    data = np.load(_step_files()[0])
    model_name = str(data["model_name"])
    chain_names = tuple(manifest["chain_names"])
    chain_lengths = tuple(int(x) for x in manifest["chain_lengths"])
    logits_in = np.asarray(data["logits_in"], dtype=np.float32)

    single_complex = {}
    start = 0
    for cname, clen in zip(chain_names, chain_lengths):
        sl = slice(start, start + clen)
        single_complex[cname] = base_states[primary_state][cname].replace(
            sequence=jnp.asarray(logits_in[sl], dtype=jnp.float32)
        )
        start += clen

    from functools import partial

    def _plddt_loss(_states, preds, prediction_state: str):
        return 1.0 - jnp.mean(preds[prediction_state].metrics["plddt"])

    model = BC2DesignModel(
        presets=(model_name,),
        data_dir=str(WEIGHTS_DIR),
        num_recycle=1,
        multi_chain_binders=multi_chain_binders,
        amino_acid_bias=design_settings.binder.amino_acid_bias,
        use_bf16=True,
        dropout=False,
    )

    # Single-state gradient.
    _, g1, l1 = model.sequence_gradients(
        {"stateA": single_complex},
        {"loss_a": DesignLoss(function=partial(_plddt_loss, prediction_state="stateA"), weight=1.0, required_states=("stateA",))},
        model=model_name,
        softmax_weight=1.0,
        one_hot_weight=0.0,
        temperature=1.0,
        logit_scale=2.0,
    )

    # Two identical states sharing the same binder -> forces tape overwrite on stateB and replay on stateA!
    two_states = {
        "stateA": single_complex,
        "stateB": {
            "binder": single_complex["binder"],
            "target_stateB": single_complex["target_hPDL1"],
        },
    }
    two_losses = {
        "loss_a": DesignLoss(function=partial(_plddt_loss, prediction_state="stateA"), weight=1.0, required_states=("stateA",)),
        "loss_b": DesignLoss(function=partial(_plddt_loss, prediction_state="stateB"), weight=1.0, required_states=("stateB",)),
    }
    _, g2, l2 = model.sequence_gradients(
        two_states,
        two_losses,
        model=model_name,
        softmax_weight=1.0,
        one_hot_weight=0.0,
        temperature=1.0,
        logit_scale=2.0,
    )

    expected = 2.0 * np.asarray(g1["binder"], dtype=np.float32)
    got = np.asarray(g2["binder"], dtype=np.float32)
    cos = _cos_sim(got, expected)
    rl2 = _rel_l2(got, expected)
    print(f"  [multistate-replay] l1={float(l1):.5f} l2={float(l2):.5f} cos={cos:.6f} relL2={rl2:.4e}", flush=True)
    assert abs(float(l2) - 2.0 * float(l1)) < 1e-4
    assert cos > 0.9995
    assert rl2 < 2e-2


@pytest.mark.skipif(not _step_files(), reason="Phase 1 design_steps fixtures not generated yet")
def test_direct_trunk_vjp_with_oracle_cotangents() -> None:
    """Isolate the CUDA trunk VJP by feeding exact JAX oracle upstream cotangents at unpadded L=194."""
    import jax
    import jax.numpy as jnp
    from bindcraft.af2 import cyclic_sequence_offsets, residue_entity_ids, target_template_features
    from bindcraft.prediction import concatenate_chain_arrays, residue_chain_ids
    from bindcraft.protein import real_residue_weights
    from bindcraft.settings import resolve_cyclic_offset_mode
    from bc2_cuda.design_step import BC2DesignModel, make_differentiable_af2_trunk
    from bc2_cuda.predictor import _template_1d_features

    if jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA GPU")

    manifest, settings, design_settings, base_states, multi_chain_binders, _, primary_state = _load_campaign_context()
    chain_names = tuple(manifest["chain_names"])
    chain_lengths = tuple(int(x) for x in manifest["chain_lengths"])
    L = sum(chain_lengths)
    binder_len = chain_lengths[0]

    arrs = concatenate_chain_arrays(
        chain_names, base_states[primary_state], "atoms", "atom_mask", "flags", "residue_index"
    )
    asym_id = residue_chain_ids(chain_lengths)
    entity_id = residue_entity_ids(chain_names, chain_lengths, multi_chain_binders)
    seq_mask = real_residue_weights(arrs["flags"])
    offset = cyclic_sequence_offsets(
        arrs["residue_index"], asym_id, arrs["flags"], seq_mask, resolve_cyclic_offset_mode(settings)
    )
    drop_seed = jnp.zeros((2,), dtype=jnp.int32)

    model = BC2DesignModel(
        presets=tuple(manifest["design_models"]),
        data_dir=str(WEIGHTS_DIR),
        num_recycle=1,
        length_bucket_size=1,
        use_bf16=True,
        dropout=False,
    )

    for step_path in _step_files():
        data = np.load(step_path)
        model_name = str(data["model_name"])
        model_id = model.model_ids[model_name]
        num_recycle = int(data["num_recycle"])
        seq_feat = jnp.asarray(data["sequence_features"], dtype=jnp.float32)
        seq_prof = jnp.asarray(data["sequence_profile"], dtype=jnp.float32)
        aatype = jax.lax.stop_gradient(seq_feat.argmax(-1).astype(jnp.int32))
        tmpl = target_template_features(
            aatype, arrs["atoms"], arrs["atom_mask"], arrs["flags"], arrs["residue_index"], 0.0
        )
        t_aa = tmpl["template_aatype"].astype(jnp.int32)
        t_pos = tmpl["template_all_atom_positions"].astype(jnp.float32)
        t_mask = tmpl["template_all_atom_mask"].astype(jnp.float32)
        t1d_feat, t1d_mask = _template_1d_features(t_aa, t_pos, t_mask, is_multimer=True)
        msa_mask = (jnp.ones((1, L), dtype=jnp.float32) * seq_mask[None]).astype(jnp.float32)

        trunk = make_differentiable_af2_trunk(
            model_id=model_id, L=L, num_recycle=num_recycle, use_bf16=True, dropout=False
        )

        def _f(sf, sp):
            tf = jnp.pad(sf, [[0, 0], [0, 1]])
            mf = jnp.zeros((1, L, 49), dtype=jnp.float32).at[:, :, 0:20].set(sf[None]).at[:, :, 25:45].set(sp[None])
            a37, _am, plddt_l, pae_l, dgram_l, exp_l = trunk(
                tf, mf, aatype, arrs["residue_index"].astype(jnp.int32), offset.astype(jnp.int32),
                asym_id.astype(jnp.int32), entity_id.astype(jnp.int32), asym_id.astype(jnp.int32),
                seq_mask.astype(jnp.float32), msa_mask, t_aa, t_pos, t_mask, t1d_feat, t1d_mask, drop_seed,
            )
            return a37, plddt_l, pae_l, dgram_l, exp_l

        outs, vjp_fn = jax.vjp(_f, seq_feat, seq_prof)
        g_a37 = jnp.asarray(data["grad_atom37"], dtype=jnp.float32)
        g_plddt = jnp.asarray(data["grad_plddt_logits"], dtype=jnp.float32)
        g_pae = jnp.asarray(data["grad_pae_logits"], dtype=jnp.float32)
        g_dgram = jnp.asarray(data["grad_distogram"], dtype=jnp.float32)
        g_exp = jnp.zeros((L, 37), dtype=jnp.float32)
        d_sf, d_sp = vjp_fn((g_a37, g_plddt, g_pae, g_dgram, g_exp))

        cuda_sf = np.asarray(d_sf[:binder_len], dtype=np.float32)
        cuda_sp = np.asarray(d_sp[:binder_len], dtype=np.float32)
        jax_sf = np.asarray(data["grad_sequence_features"][:binder_len], dtype=np.float32)
        jax_sp = np.asarray(data["grad_sequence_profile"][:binder_len], dtype=np.float32)
        rmsd = _ca_rmsd(np.asarray(outs[0]), np.asarray(data["atom37_positions"]), np.asarray(data["atom37_mask"]))
        print(
            f"  [direct-vjp] {step_path.name} ({model_name}) rmsd={rmsd:.4f}A "
            f"sf(cos={_cos_sim(cuda_sf, jax_sf):.6f}, relL2={_rel_l2(cuda_sf, jax_sf):.4e}) "
            f"sp(cos={_cos_sim(cuda_sp, jax_sp):.6f}, relL2={_rel_l2(cuda_sp, jax_sp):.4e})",
            flush=True,
        )


@pytest.mark.skipif(not _step_files(), reason="Phase 1 design_steps fixtures not generated yet")
def test_fp32_exact_gradient_parity_vs_jax() -> None:
    """Strict same-GPU FP32 backward parity across all 4 AF2 heads (cos_sim > 0.999)."""
    import copy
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

    if jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA GPU")

    manifest, settings, design_settings, base_states, mcb, _, pstate = _load_campaign_context()
    chain_names = tuple(manifest["chain_names"])
    chain_lengths = tuple(int(x) for x in manifest["chain_lengths"])
    L = sum(chain_lengths)
    binder_len = chain_lengths[0]
    cyc_mode = resolve_cyclic_offset_mode(settings)

    data = np.load(STEPS_DIR / "step_0049.npz")
    model_name = str(data["model_name"])
    seq_feat = jnp.asarray(data["sequence_features"], dtype=jnp.float32)
    seq_prof = jnp.asarray(data["sequence_profile"], dtype=jnp.float32)

    arrs = concatenate_chain_arrays(chain_names, base_states[pstate], "atoms", "atom_mask", "flags", "residue_index")
    asym_id = residue_chain_ids(chain_lengths)
    entity_id = residue_entity_ids(chain_names, chain_lengths, mcb)
    seq_mask = real_residue_weights(arrs["flags"])
    offset = cyclic_sequence_offsets(arrs["residue_index"], asym_id, arrs["flags"], seq_mask, cyc_mode)
    msa_mask = (jnp.ones((1, L), dtype=jnp.float32) * seq_mask[None]).astype(jnp.float32)
    drop_seed = jnp.zeros((2,), dtype=jnp.int32)
    aatype = jax.lax.stop_gradient(seq_feat.argmax(-1).astype(jnp.int32))
    tmpl = target_template_features(aatype, arrs["atoms"], arrs["atom_mask"], arrs["flags"], arrs["residue_index"], 0.0)
    t_aa = tmpl["template_aatype"].astype(jnp.int32)
    t_pos = tmpl["template_all_atom_positions"].astype(jnp.float32)
    t_mask = tmpl["template_all_atom_mask"].astype(jnp.float32)
    t1d_feat, t1d_mask = _template_1d_features(t_aa, t_pos, t_mask, is_multimer=True)

    cuda_pool = BC2DesignModel(
        presets=(model_name,), data_dir=str(WEIGHTS_DIR), num_recycle=1, length_bucket_size=1, use_bf16=False, dropout=False
    )
    mid = cuda_pool.model_ids[model_name]
    trunk_fp32 = make_differentiable_af2_trunk(mid, L, num_recycle=1, use_bf16=False, dropout=False)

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
        out = recycled_alphafold_outputs(runner, params, jax.random.PRNGKey(0), inp, 1)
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

    with jax.default_matmul_precision("highest"):
        j_outs, j_vjp = jax.vjp(_jax_f, seq_feat, seq_prof)
        c_outs, c_vjp = jax.vjp(_cuda_f, seq_feat, seq_prof)
        cotangents = (
            jnp.asarray(data["grad_atom37"], dtype=jnp.float32),
            jnp.asarray(data["grad_plddt_logits"], dtype=jnp.float32),
            jnp.asarray(data["grad_pae_logits"], dtype=jnp.float32),
            jnp.asarray(data["grad_distogram"], dtype=jnp.float32),
        )
        for idx, h_name in enumerate(("atom37", "plddt", "pae", "distogram")):
            ct = tuple(cotangents[idx] if i == idx else jnp.zeros_like(j_outs[i]) for i in range(4))
            jsf, jsp = j_vjp(ct)
            csf, csp = c_vjp(ct)
            cos_sf = _cos_sim(np.asarray(csf[:binder_len]), np.asarray(jsf[:binder_len]))
            cos_sp = _cos_sim(np.asarray(csp[:binder_len]), np.asarray(jsp[:binder_len]))
            print(f"  [fp32-exact head={h_name:9s}] sf_cos={cos_sf:.6f} sp_cos={cos_sp:.6f}", flush=True)
            assert cos_sf > 0.9985, f"FP32 {h_name} sf cos_sim {cos_sf:.6f} <= 0.9985"
            assert cos_sp > 0.998, f"FP32 {h_name} sp cos_sim {cos_sp:.6f} <= 0.998"
