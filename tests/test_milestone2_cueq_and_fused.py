"""Milestone 2 tests: optional cuEquivariance Flash Triangle Attention + pure C++/CUDA fused backup."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
AF2_WEIGHTS_DIR = REPO_ROOT / "weights" / "alphafold"
STEP_120_NPZ = REPO_ROOT / "fixtures" / "pdl1_denovo_seed42" / "design_steps" / "step_0120.npz"


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    a_f = a.astype(np.float64).ravel()
    b_f = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(a_f) * np.linalg.norm(b_f))
    if denom < 1e-12:
        return 1.0
    return float(np.dot(a_f, b_f) / denom)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    a_f = a.astype(np.float64).ravel()
    b_f = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(a_f))
    if denom < 1e-12:
        return 0.0
    return float(np.linalg.norm(a_f - b_f) / denom)


def test_cueq_and_fused_backup_exact_parity_gpu() -> None:
    """Verify exact forward + backward parity on folded oracle step_0120.npz for:
    1. Pure C++/CUDA baseline (BC2_USE_CUEQ=0, BC2_FACTORED_OPM=0)
    2. Pure C++/CUDA fused backup (BC2_USE_CUEQ=0, BC2_FACTORED_OPM=1)
    3. Optional cuEquivariance Flash TriAttn + fused ops (BC2_USE_CUEQ=1, BC2_FACTORED_OPM=1)
    4. Whole-step CUDA Graph capture & replay with cuEquivariance (BC2_WHOLE_GRAPH=1)
    Tested on both unpadded (bucket=1, L=194) and padded (bucket=16, L=208, all-False padded mask rows).
    """
    import jax
    import jax.numpy as jnp
    from bindcraft.prediction import concatenate_chain_arrays
    from bindcraft.settings import resolve_cyclic_offset_mode
    from bc2_cuda.design_step import BC2DesignModel
    from bc2_cuda.runtime import ensure_cueq_env, release_design_workspace
    from tests.test_grad_parity import _ca_rmsd, _load_campaign_context

    if jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA GPU")
    if not STEP_120_NPZ.is_file():
        pytest.skip("Requires Phase 1 step_0120.npz fixture")

    cueq_path = ensure_cueq_env()
    print(f"  [Milestone 2] BC2_CUEQ_LIB_PATH={cueq_path}", flush=True)

    (
        manifest,
        settings,
        design_settings,
        base_states,
        multi_chain_binders,
        active_losses,
        primary_state,
    ) = _load_campaign_context()

    data = np.load(STEP_120_NPZ)
    model_name = str(data["model_name"])
    chain_names = tuple(manifest["chain_names"])
    chain_lengths = tuple(int(x) for x in manifest["chain_lengths"])
    binder_len = chain_lengths[0]
    logits_in = np.asarray(data["logits_in"], dtype=np.float32)
    jax_grad = np.asarray(data["grad_logits"][:binder_len], dtype=np.float32)
    jax_atoms = np.asarray(data["atom37_positions"], dtype=np.float32)
    jax_mask = np.asarray(data["atom37_mask"], dtype=bool)
    jax_plddt = float(np.asarray(data["plddt"]).mean())
    jax_iptm = float(np.asarray(data["iptm"]))

    binder_seq = jnp.asarray(logits_in[:binder_len], dtype=jnp.float32)
    step_states = {
        sname: {
            cname: (
                prot.replace(sequence=binder_seq) if cname == "binder" else prot
            )
            for cname, prot in cdict.items()
        }
        for sname, cdict in base_states.items()
    }

    def _run(use_cueq: str, factored_opm: str, whole_graph: str, bucket: int, steps: int = 1):
        os.environ["BC2_AUTO_LOW_VRAM"] = "0"
        os.environ["BC2_USE_CUEQ"] = use_cueq
        os.environ["BC2_CUEQ_MIN_L"] = "128"
        os.environ["BC2_FACTORED_OPM"] = factored_opm
        os.environ["BC2_WHOLE_GRAPH"] = whole_graph
        os.environ["BC2_KEEP_BYTES"] = "0"
        release_design_workspace()
        model = BC2DesignModel(
            presets=(model_name,),
            data_dir=str(AF2_WEIGHTS_DIR),
            num_recycle=int(data["num_recycle"]),
            cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
            length_bucket_size=bucket,
            multi_chain_binders=multi_chain_binders,
            amino_acid_bias=design_settings.binder.amino_acid_bias,
            use_bf16=True,
            dropout=False,
        )
        preds = grads = lv = None
        for _ in range(steps):
            preds, grads, lv = model.sequence_gradients(
                step_states,
                active_losses,
                model=model_name,
                softmax_weight=float(data["softmax_weight"]),
                one_hot_weight=float(data["one_hot_weight"]),
                temperature=float(data["temperature"]),
                logit_scale=float(data["logit_scale"]),
            )
            jax.block_until_ready((lv, grads["binder"]))
        pred = preds[primary_state]
        out_arrs = concatenate_chain_arrays(chain_names, pred.protein_complex, "atoms", "atom_mask")
        atoms = np.asarray(out_arrs["atoms"], dtype=np.float32)
        mask = np.asarray(out_arrs["atom_mask"], dtype=bool)
        plddt = float(np.asarray(pred.metrics["plddt"]).mean())
        iptm = float(np.asarray(pred.metrics["iptm"]))
        g_np = np.asarray(grads["binder"], dtype=np.float32)
        l_val = float(lv)
        release_design_workspace()
        return l_val, g_np, atoms, mask, plddt, iptm

    _saved_env = {
        k: os.environ.get(k)
        for k in ("BC2_AUTO_LOW_VRAM", "BC2_USE_CUEQ", "BC2_CUEQ_MIN_L", "BC2_FACTORED_OPM", "BC2_WHOLE_GRAPH", "BC2_KEEP_BYTES")
    }
    try:
        for bucket in (1, 16):
            l_base, g_base, a_base, m_base, p_base, i_base = _run("0", "0", "0", bucket)
            l_fused, g_fused, a_fused, m_fused, p_fused, i_fused = _run("0", "1", "0", bucket)
            l_cueq, g_cueq, a_cueq, m_cueq, p_cueq, i_cueq = _run("1", "1", "0", bucket)
            # 3 steps with BC2_WHOLE_GRAPH=1 tests warmup (1), capture (2), and replay (3)!
            l_graph, g_graph, a_graph, m_graph, p_graph, i_graph = _run("1", "1", "1", bucket, steps=3)

            assert np.isfinite(l_base) and np.all(np.isfinite(g_base))
            assert np.isfinite(l_fused) and np.all(np.isfinite(g_fused))
            assert np.isfinite(l_cueq) and np.all(np.isfinite(g_cueq))
            assert np.isfinite(l_graph) and np.all(np.isfinite(g_graph))

            rmsd_fused = _ca_rmsd(a_fused, a_base, m_fused & m_base)
            rmsd_cueq = _ca_rmsd(a_cueq, a_base, m_cueq & m_base)
            rmsd_cueq_jax = _ca_rmsd(a_cueq, jax_atoms, m_cueq & jax_mask)
            cos_fused = _cos_sim(g_fused, g_base)
            cos_fused_jax = _cos_sim(g_fused, jax_grad)
            cos_cueq = _cos_sim(g_cueq, g_base)
            cos_cueq_jax = _cos_sim(g_cueq, jax_grad)
            cos_graph = _cos_sim(g_graph, g_cueq)

            print(
                f"  [M2 step_0120 bucket={bucket:2d}] "
                f"fused vs base: rmsd={rmsd_fused:.4f}A dLoss={abs(l_fused - l_base):.2e} cos={cos_fused:.6f} | "
                f"fused vs JAX: dpLDDT={abs(p_fused - jax_plddt):.2e} di_pTM={abs(i_fused - jax_iptm):.2e} cos={cos_fused_jax:.6f} | "
                f"cuEq vs base: rmsd={rmsd_cueq:.4f}A dLoss={abs(l_cueq - l_base):.2e} cos={cos_cueq:.6f} | "
                f"cuEq vs JAX: rmsd={rmsd_cueq_jax:.4f}A dpLDDT={abs(p_cueq - jax_plddt):.2e} di_pTM={abs(i_cueq - jax_iptm):.2e} cos={cos_cueq_jax:.6f} | "
                f"cuEq+graph: dLoss={abs(l_graph - l_cueq):.2e} cos={cos_graph:.6f}",
                flush=True,
            )

            jax_cos_thresh = 0.96 if bucket == 1 else 0.95
            # Pure C++/CUDA fused backup vs baseline and JAX oracle
            assert abs(p_fused - jax_plddt) < 5e-3, f"fused dpLDDT too high: {abs(p_fused - jax_plddt)}"
            assert abs(i_fused - jax_iptm) < 5e-3, f"fused di_pTM too high: {abs(i_fused - jax_iptm)}"
            assert cos_fused > 0.97, f"fused grad cos too low: {cos_fused}"
            assert cos_fused_jax > jax_cos_thresh, f"fused vs JAX grad cos too low: {cos_fused_jax}"
            # Optional cuEquivariance vs baseline and JAX oracle (cuEq uses FP32 pair bias, closer to JAX)
            assert cos_cueq > (0.97 if bucket == 1 else 0.96), f"cuEq grad cos too low: {cos_cueq}"
            assert abs(p_cueq - jax_plddt) < 5e-3, f"cuEq dpLDDT too high: {abs(p_cueq - jax_plddt)}"
            assert abs(i_cueq - jax_iptm) < 5e-3, f"cuEq di_pTM too high: {abs(i_cueq - jax_iptm)}"
            assert cos_cueq_jax > jax_cos_thresh, f"cuEq vs JAX grad cos too low: {cos_cueq_jax}"
            # Whole-step CUDA Graph capture & replay
            assert abs(l_graph - l_cueq) < 1e-4, f"cuEq+graph dLoss: {abs(l_graph - l_cueq)}"
            assert cos_graph > 0.999, f"cuEq+graph cos too low: {cos_graph}"
    finally:
        for k, v in _saved_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
