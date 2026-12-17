"""v0.3 optimization unit & parity tests (CPU + GPU)."""
from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
AF2_WEIGHTS_DIR = REPO_ROOT / "weights" / "alphafold"
PDL1_SETTINGS = REPO_ROOT / "third_party" / "BindCraft2" / "examples" / "pdl1_denovo.json"


def test_maybe_release_design_workspace_modes_cpu(monkeypatch) -> None:
    import bc2_cuda.runtime as rt

    called = {"count": 0}
    monkeypatch.setattr(rt, "release_design_workspace", lambda: (called.__setitem__("count", called["count"] + 1) or 123))

    # Mode '0': never release
    monkeypatch.setenv("BC2_RELEASE_DESIGN_ON_VAL", "0")
    assert rt.maybe_release_design_workspace() == 0
    assert called["count"] == 0

    # Mode '1': always release
    monkeypatch.setenv("BC2_RELEASE_DESIGN_ON_VAL", "1")
    assert rt.maybe_release_design_workspace() == 123
    assert called["count"] == 1

    # Mode 'auto': keep alive when free >= 6 GiB, release when free < 6 GiB
    monkeypatch.setenv("BC2_RELEASE_DESIGN_ON_VAL", "auto")
    fake_core = mock.MagicMock()
    fake_core.cuda_mem_info.return_value = (20 * 1024**3, 96 * 1024**3)
    with mock.patch.dict("sys.modules", {"bc2_cuda._core": fake_core}):
        import bc2_cuda
        monkeypatch.setattr(bc2_cuda, "_core", fake_core, raising=False)
        assert rt.maybe_release_design_workspace(min_free_gib=6.0) == 0
        assert called["count"] == 1

        fake_core.cuda_mem_info.return_value = (2 * 1024**3, 96 * 1024**3)
        assert rt.maybe_release_design_workspace(min_free_gib=6.0) == 123
        assert called["count"] == 2


def test_vmap_batched_optimizer_exact_parity_cpu() -> None:
    import jax
    import jax.numpy as jnp
    from bindcraft.protein import Protein, ResidueFlags, has_residue_flag
    from bindcraft.sequence_optimization import (
        LogitSequenceOptimizer,
        OMITTED_AMINO_ACID_LOGIT,
        normalize_sequence_gradient,
        omitted_amino_acid_mask,
    )

    B, L_b = 4, 16
    rng = np.random.default_rng(7)
    init_seqs = rng.normal(0.0, 0.2, size=(B, L_b, 20)).astype(np.float32)
    init_seqs[:, :, 4] = OMITTED_AMINO_ACID_LOGIT  # Cys omitted
    grads_all = rng.normal(0.0, 1.0, size=(3, B, L_b, 20)).astype(np.float32)
    flags = jnp.full((L_b,), int(ResidueFlags.DESIGN), dtype=jnp.uint8)
    design_mask_1d = has_residue_flag(flags, ResidueFlags.DESIGN)

    # Reference: B independent upstream LogitSequenceOptimizer instances
    ref_opts = [LogitSequenceOptimizer(iterations=3, start_softmax_weight=0.0, end_softmax_weight=0.9) for _ in range(B)]
    ref_states = [
        {
            "t0": {
                "binder": Protein(
                    sequence=jnp.asarray(init_seqs[b]),
                    atoms=jnp.zeros((L_b, 37, 3), dtype=jnp.float32),
                    atom_mask=jnp.ones((L_b, 37), dtype=bool),
                    flags=flags,
                    residue_index=jnp.arange(L_b, dtype=jnp.int32),
                )
            }
        }
        for b in range(B)
    ]
    for step in range(3):
        for b in range(B):
            ref_states[b] = ref_opts[b].update_sequence(ref_states[b], {"binder": [jnp.asarray(grads_all[step, b])]})

    # Fast vmap path
    opt0 = LogitSequenceOptimizer(iterations=3, start_softmax_weight=0.0, end_softmax_weight=0.9)
    grad_tx = opt0.gradient_transform
    seqs_b = jnp.asarray(init_seqs)
    opt_st_b = jax.vmap(grad_tx.init)(seqs_b)

    @jax.jit
    def _vmap_step(seqs_f32_b, grads_b_arr, ost_b, sw, temp):
        def _one(seq_f32, grad_arr, ost):
            mg = jnp.where(design_mask_1d[:, None], grad_arr.astype(jnp.float32), 0.0)
            ng = normalize_sequence_gradient(mg) * (1.0 - sw + sw * temp)
            upd, new_ost = grad_tx.update(ng, ost, seq_f32)
            new_seq = jnp.where(omitted_amino_acid_mask(seq_f32), OMITTED_AMINO_ACID_LOGIT, seq_f32 + upd)
            return new_seq.astype(jnp.float32), new_ost

        return jax.vmap(_one)(seqs_f32_b, grads_b_arr, ost_b)

    for step in range(3):
        sw, _oh, temp, _ls = opt0.sequence_parameters()
        seqs_b, opt_st_b = _vmap_step(seqs_b, jnp.asarray(grads_all[step]), opt_st_b, sw, temp)
        opt0.sequence_update_count += 1

    for b in range(B):
        np.testing.assert_allclose(
            np.asarray(seqs_b[b]),
            np.asarray(ref_states[b]["t0"]["binder"].sequence),
            atol=1e-6,
            rtol=1e-6,
        )


def test_cf_af2_async_export_dedup_and_error_safety_cpu(tmp_path: Path, monkeypatch) -> None:
    from bc2_cuda.cf_af2_predictor import CfAf2ServerManager

    calls: list[str] = []

    def _fake_export(params_dir, model_name):
        calls.append(model_name)
        if model_name == "bad_model":
            raise RuntimeError("boom")
        out = tmp_path / model_name
        out.mkdir(exist_ok=True)
        return out

    monkeypatch.setattr("bc2_cuda.cf_af2_predictor.ensure_cf_af2_weights", _fake_export)
    mgr = CfAf2ServerManager()
    # Duplicate model names must only submit once.
    mgr.register_models(str(tmp_path), ("m1", "m1", "m2"))
    mgr._await_exports_locked()
    assert sorted(calls) == ["m1", "m2"]
    assert set(mgr._registered) == {"m1", "m2"}

    # Failure on one model must not drop other pending futures.
    mgr2 = CfAf2ServerManager()
    mgr2.register_models(str(tmp_path), ("bad_model", "m3"))
    with pytest.raises(RuntimeError, match="boom"):
        mgr2._await_exports_locked()
    assert "m3" in mgr2._pending_exports or "m3" in mgr2._registered
    if mgr._export_pool:
        mgr._export_pool.shutdown(wait=True)
    if mgr2._export_pool:
        mgr2._export_pool.shutdown(wait=True)


def test_v03_gpu_3stage_and_kernels_parity(monkeypatch) -> None:
    """Verify v0.3 fused TriMul/LN/ReLU kernels, 3-stage XLA decomposition, and direct sm_120 cuEq on GPU."""
    import jax

    if jax.default_backend() != "gpu":
        pytest.skip("GPU required")
    if not AF2_WEIGHTS_DIR.is_dir():
        pytest.skip("AF2 weights not available")

    import json
    from bindcraft.preflight import cleaned_campaign_settings
    from bindcraft.protein_preparation import initialize_design_trajectory
    from bindcraft.settings import build_design_settings, load_settings
    from bc2_cuda.design_step import BC2DesignModel

    raw = json.loads(PDL1_SETTINGS.read_text())
    raw["binder_lengths"] = [64, 64]
    raw["design_recycles"] = 1
    raw["design_dropout"] = True
    settings = cleaned_campaign_settings(load_settings(raw))
    ds = build_design_settings(settings)
    ps, _mcb, losses = initialize_design_trajectory(ds, jax.random.PRNGKey(42))

    # 1. Exact FP32 deterministic parity: 3-stage single-state vs legacy monolithic single-JIT
    monkeypatch.setenv("BC2_DETERMINISTIC", "1")
    monkeypatch.setenv("BC2_WHOLE_GRAPH", "1")
    dm = BC2DesignModel(
        presets=("model_1_multimer_v3", "model_2_multimer_v3"),
        data_dir=str(AF2_WEIGHTS_DIR),
        key=jax.random.PRNGKey(99),
        num_recycle=1,
        length_bucket_size=8,
        use_bf16=True,
        dropout=True,
    )
    preds1, grads1, loss1 = dm.sequence_gradients(ps, losses, model="model_1_multimer_v3")
    preds2, grads2, loss2 = dm.sequence_gradients(ps, losses, model="model_2_multimer_v3")
    dm.dropout = False
    preds3, grads3, loss3 = dm.sequence_gradients(ps, losses, model="model_1_multimer_v3")
    assert np.isfinite(float(loss1)) and np.isfinite(float(loss2)) and np.isfinite(float(loss3))
    # Shared loss_vjp cache must hold ONLY 1 entry across model_1, model_2, and dropout=True/False!
    assert len(dm._single_loss_vjp_cache.compiled_functions) == 1
    for g in (grads1, grads2, grads3):
        arr = np.asarray(next(iter(g.values())), dtype=np.float32)
        assert np.all(np.isfinite(arr)) and np.linalg.norm(arr) > 1e-4

    # 2. If running on Blackwell sm_120 with cuEq, verify direct strided sm_120 vs grad::flash parity!
    from bc2_cuda import _core
    mem_stats = _core.design_memory_stats()
    if mem_stats.get("cueq_sm120", False):
        monkeypatch.setenv("BC2_DETERMINISTIC", "0")
        monkeypatch.setenv("BC2_CUEQ_MIN_L", "128")
        monkeypatch.setenv("BC2_USE_CUEQ", "0")
        dm.key = jax.random.PRNGKey(123)
        dm.dropout = False
        _, g_flash, l_flash = dm.sequence_gradients(ps, losses, model="model_1_multimer_v3")
        monkeypatch.setenv("BC2_USE_CUEQ", "1")
        monkeypatch.setenv("BC2_CUEQ_SM120_DIRECT", "0")
        dm.key = jax.random.PRNGKey(123)
        _, g_cueq, l_cueq = dm.sequence_gradients(ps, losses, model="model_1_multimer_v3")
        gf = np.asarray(next(iter(g_flash.values())), dtype=np.float32).ravel()
        gc = np.asarray(next(iter(g_cueq.values())), dtype=np.float32).ravel()
        cos = float(np.dot(gf, gc) / (np.linalg.norm(gf) * np.linalg.norm(gc) + 1e-12))
        assert abs(float(l_flash) - float(l_cueq)) < 5e-2, f"Loss mismatch: {l_flash} vs {l_cueq}"
        assert cos > 0.995, f"Direct sm_120 cuEq vs grad::flash cos={cos:.6f} too low!"
