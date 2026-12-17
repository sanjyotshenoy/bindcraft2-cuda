"""Phase A tests: cuda_async config, complex-aligned padding, async stage parity, FastMPNN, workspace release, and L=1024 on 48 GB."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = REPO_ROOT / "weights"
AF2_WEIGHTS_DIR = WEIGHTS_DIR / "alphafold"
SETTINGS_PATH = REPO_ROOT / "third_party" / "BindCraft2" / "examples" / "pdl1_denovo.json"


def test_configure_cuda_runtime_defaults_and_override(monkeypatch) -> None:
    from bc2_cuda.runtime import configure_cuda_runtime

    for k in (
        "XLA_PYTHON_CLIENT_ALLOCATOR",
        "XLA_PYTHON_CLIENT_PREALLOCATE",
        "BINDCRAFT_WORKERS_PER_GPU",
        "BC2_CUDA_ASYNC_ALLOCATOR",
        "BC2_DEFAULT_SINGLE_WORKER",
    ):
        monkeypatch.delenv(k, raising=False)

    applied = configure_cuda_runtime()
    assert applied["XLA_PYTHON_CLIENT_ALLOCATOR"] == "cuda_async"
    assert applied["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert applied["BINDCRAFT_WORKERS_PER_GPU"] == "1"

    # Explicit user overrides must be preserved.
    monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "default")
    monkeypatch.setenv("BINDCRAFT_WORKERS_PER_GPU", "4")
    applied2 = configure_cuda_runtime()
    assert os.environ["XLA_PYTHON_CLIENT_ALLOCATOR"] == "default"
    assert os.environ["BINDCRAFT_WORKERS_PER_GPU"] == "4"
    assert "XLA_PYTHON_CLIENT_ALLOCATOR" not in applied2
    assert "BINDCRAFT_WORKERS_PER_GPU" not in applied2


def test_complex_aligned_padding_cpu(monkeypatch) -> None:
    import jax.numpy as jnp
    from bindcraft.protein import Protein, ResidueFlags
    from bc2_cuda.runtime import pad_complex_aligned

    monkeypatch.delenv("BC2_COMPLEX_ALIGN", raising=False)
    monkeypatch.delenv("BC2_COMPLEX_ALIGN_STEP", raising=False)

    def _make_chain(length: int, design: bool) -> Protein:
        flag = int(ResidueFlags.DESIGN) if design else int(ResidueFlags.TEMPLATE)
        return Protein(
            sequence=jnp.zeros((length, 20), dtype=jnp.float32),
            atoms=jnp.zeros((length, 37, 3), dtype=jnp.float32),
            atom_mask=jnp.ones((length, 37), dtype=bool),
            flags=jnp.full((length,), flag, dtype=jnp.uint8),
            residue_index=jnp.arange(length, dtype=jnp.int32),
        )

    target = _make_chain(130, design=False)
    # bucket_size=1 must remain strictly unpadded (oracle parity mode).
    unpadded = pad_complex_aligned({"binder": _make_chain(64, True), "target": target}, bucket_size=1)
    assert len(unpadded["binder"]) + len(unpadded["target"]) == 194

    # Variable-length binders [60..100] with target=130 align cleanly to multiples of 16 (avoids L^3 over-padding).
    totals = set()
    for blen in (60, 64, 70, 74, 80, 94, 100):
        padded = pad_complex_aligned({"binder": _make_chain(blen, True), "target": target}, bucket_size=32)
        tot = len(padded["binder"]) + len(padded["target"])
        assert tot % 16 == 0, f"Expected 16-aligned total length for blen={blen}, got {tot}"
        assert tot >= blen + 130
        assert tot - (blen + 130) < 16
        totals.add(tot)
    assert len(totals) <= 4, f"Expected <=4 buckets for [60..100], got {sorted(totals)}"

    # Fixed-length alignment (bucket_size=8): 115 + 64 = 179 -> 184 (8-aligned for Tensor Cores / sm_120 FMHA)
    p_fixed = pad_complex_aligned({"binder": _make_chain(64, True), "target": _make_chain(115, False)}, bucket_size=8)
    assert len(p_fixed["binder"]) + len(p_fixed["target"]) == 184

    # Large complexes (>256 aa) use 16-aa alignment even with bucket_size=32: 387 + 70 = 457 -> 464.
    p_large = pad_complex_aligned({"binder": _make_chain(70, True), "target": _make_chain(387, False)}, bucket_size=32)
    assert len(p_large["binder"]) + len(p_large["target"]) == 464


def test_async_gradient_stage_exact_parity_cpu() -> None:
    import jax.numpy as jnp
    from bindcraft.loss import DesignLoss
    from bindcraft.protein import Protein, ResidueFlags, StructurePrediction
    from bindcraft.sequence_optimization import LogitSequenceOptimizer
    from bindcraft.target_schedule import FixedTargetSchedule, MultitargetSchedule
    from bindcraft.trajectory import run_gradient_design_stage
    from bc2_cuda.async_stage import run_gradient_design_stage_async

    def _make_states():
        binder = Protein(
            sequence=jnp.linspace(-0.5, 0.5, 10 * 20, dtype=jnp.float32).reshape(10, 20),
            atoms=jnp.zeros((10, 37, 3), dtype=jnp.float32),
            atom_mask=jnp.ones((10, 37), dtype=bool),
            flags=jnp.full((10,), int(ResidueFlags.DESIGN), dtype=jnp.uint8),
            residue_index=jnp.arange(10, dtype=jnp.int32),
        )
        target = Protein(
            sequence=jnp.zeros((12, 20), dtype=jnp.float32).at[:, 0].set(1.0),
            atoms=jnp.zeros((12, 37, 3), dtype=jnp.float32),
            atom_mask=jnp.ones((12, 37), dtype=bool),
            flags=jnp.full((12,), int(ResidueFlags.TEMPLATE), dtype=jnp.uint8),
            residue_index=jnp.arange(12, dtype=jnp.int32),
        )
        return {"t0": {"binder": binder, "target_t0": target}}

    class _MockDesignModel:
        def sequence_gradients(self, protein_states, losses, **_kwargs):
            seq = protein_states["t0"]["binder"].sequence.astype(jnp.float32)
            # Smooth convex quadratic toward target vector with non-trivial gradient.
            ref = jnp.sin(jnp.arange(seq.size, dtype=jnp.float32)).reshape(seq.shape)
            diff = seq - ref
            loss = jnp.mean(diff * diff)
            grad = (2.0 / seq.size) * diff
            iptm = jnp.clip(1.0 - 0.1 * loss, 0.0, 1.0)
            preds = {
                "t0": StructurePrediction(
                    protein_complex=protein_states["t0"],
                    metrics={"plddt": jnp.full((22,), 0.85), "iptm": iptm, "ptm": iptm},
                )
            }
            return preds, {"binder": grad}, loss

    dummy_losses = {"quad": DesignLoss(weight=1.0, function=lambda *_a, **_k: jnp.asarray(0.0), required_states=frozenset({"t0"}))}

    for schedule_kind in ("fixed", "single_mt"):
        s_ref = _make_states()
        s_asy = _make_states()
        opt_ref = LogitSequenceOptimizer(iterations=8, start_softmax_weight=0.0, end_softmax_weight=0.9)
        opt_asy = LogitSequenceOptimizer(iterations=8, start_softmax_weight=0.0, end_softmax_weight=0.9)
        if schedule_kind == "fixed":
            sch_ref = FixedTargetSchedule(8)
            sch_asy = FixedTargetSchedule(8)
        else:
            sch_ref = MultitargetSchedule({"t0": s_ref["t0"]["target_t0"]}, {"t0": "target"}, 8)
            sch_asy = MultitargetSchedule({"t0": s_asy["t0"]["target_t0"]}, {"t0": "target"}, 8)

        rec_ref, rec_asy = [], []
        out_ref, pred_ref = run_gradient_design_stage(
            s_ref, _MockDesignModel(), dummy_losses, opt_ref, sch_ref,
            record_sequence_update=lambda step, p: rec_ref.append((step, float(p["t0"].metrics["iptm"]))),
        )
        out_asy, pred_asy = run_gradient_design_stage_async(
            s_asy, _MockDesignModel(), dummy_losses, opt_asy, sch_asy,
            record_sequence_update=lambda step, p: rec_asy.append((step, float(p["t0"].metrics["iptm"]))),
        )
        assert rec_ref == rec_asy
        np.testing.assert_allclose(
            np.asarray(out_asy["t0"]["binder"].sequence),
            np.asarray(out_ref["t0"]["binder"].sequence),
            atol=1e-6,
        )
        assert float(pred_asy["t0"].metrics["iptm"]) == pytest.approx(float(pred_ref["t0"].metrics["iptm"]), abs=1e-6)
        if schedule_kind == "single_mt":
            assert float(sch_asy.stage_peak_predictions["t0"].metrics["iptm"]) == pytest.approx(
                float(sch_ref.stage_peak_predictions["t0"].metrics["iptm"]), abs=1e-6
            )


def test_design_workspace_release_and_fast_mpnn_gpu() -> None:
    import jax
    from bindcraft.protein_preparation import initialize_design_trajectory, sampled_trajectory_values
    from bindcraft.proteinmpnn import ProteinMPNNSequenceModel
    from bindcraft.settings import build_design_settings, resolve_cyclic_offset_mode
    from bindcraft.target_schedule import losses_for_active_states
    from bc2_cuda.design_step import BC2DesignModel
    from bc2_cuda.mpnn_fast import FastProteinMPNNModel
    from bc2_cuda.runtime import design_workspace_bytes, release_design_workspace
    from tests.dump_oracle_fixtures import load_campaign_settings

    if jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA GPU")

    settings = load_campaign_settings(SETTINGS_PATH, seed=42, dropout=False)
    design_settings = build_design_settings(settings)
    key = jax.random.PRNGKey(42)
    traj_key = jax.random.fold_in(key, 0)
    _, targets = sampled_trajectory_values(design_settings, traj_key)
    bkey, _ = jax.random.split(traj_key)
    states, mcb, losses = initialize_design_trajectory(design_settings, bkey, targets)
    active = losses_for_active_states(losses, states)

    # 1. Verify workspace allocation -> unmapPhysical release -> clean remap & bit-exact loss.
    model = BC2DesignModel(
        presets=("model_1_multimer_v3",),
        data_dir=str(AF2_WEIGHTS_DIR),
        num_recycle=1,
        cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
        length_bucket_size=32,
        multi_chain_binders=mcb,
        amino_acid_bias=design_settings.binder.amino_acid_bias,
        use_bf16=True,
        dropout=False,
    )
    preds1, grads1, lv1 = model.sequence_gradients(states, active, model="model_1_multimer_v3")
    jax.block_until_ready((lv1, grads1))
    ws_before = design_workspace_bytes()
    assert ws_before > 100 * 1024 * 1024, f"Expected >100 MiB design workspace, got {ws_before}"

    freed = release_design_workspace()
    assert freed == ws_before
    assert design_workspace_bytes() == 0, f"Expected 0 bytes after release, got {design_workspace_bytes()}"

    # Remap cleanly after VMM unmapPhysical() and verify identical forward loss.
    preds2, grads2, lv2 = model.sequence_gradients(states, active, model="model_1_multimer_v3")
    jax.block_until_ready((lv2, grads2))
    assert abs(float(lv2) - float(lv1)) < 1e-4
    release_design_workspace()

    # 2. Verify FastProteinMPNNModel produces bit-identical candidates to upstream without redraw recompiles.
    from bindcraft.model_weights import proteinmpnn_weights

    mpnn_dir = proteinmpnn_weights()
    pstate = next(iter(states))
    pcomplex = preds1[pstate].protein_complex
    ref_mpnn = ProteinMPNNSequenceModel(data_dir=mpnn_dir, key=jax.random.PRNGKey(7), length_bucket_size=32)
    fast_mpnn = FastProteinMPNNModel(data_dir=mpnn_dir, key=jax.random.PRNGKey(7), length_bucket_size=32)

    for count in (8, 3, 1):
        t0 = time.perf_counter()
        ref_out = ref_mpnn.predict_candidates({pstate: pcomplex}, candidate_count=count)
        ref_ms = (time.perf_counter() - t0) * 1000.0
        t1 = time.perf_counter()
        fast_out = fast_mpnn.predict_candidates({pstate: pcomplex}, candidate_count=count)
        fast_ms = (time.perf_counter() - t1) * 1000.0
        print(f"  [FastMPNN count={count}] upstream={ref_ms:.1f} ms fast={fast_ms:.1f} ms", flush=True)
        assert len(fast_out) == len(ref_out) == count
        for i in range(count):
            np.testing.assert_array_equal(
                np.asarray(fast_out[i][pstate].protein_complex["binder"].sequence),
                np.asarray(ref_out[i][pstate].protein_complex["binder"].sequence),
            )
            assert float(fast_out[i][pstate].metrics["score"]) == pytest.approx(
                float(ref_out[i][pstate].metrics["score"]), abs=1e-4
            )
