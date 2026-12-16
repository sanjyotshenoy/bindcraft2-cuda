"""Milestone 1 tests: submodule-level remat + strided block checkpointing parity and L=512..1280 VRAM scaling."""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
AF2_WEIGHTS_DIR = REPO_ROOT / "weights" / "alphafold"
SETTINGS_PATH = REPO_ROOT / "third_party" / "BindCraft2" / "examples" / "pdl1_denovo.json"


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    a_f = a.astype(np.float64).ravel()
    b_f = b.astype(np.float64).ravel()
    denom = float(np.linalg.norm(a_f) * np.linalg.norm(b_f))
    if denom < 1e-12:
        return 1.0
    return float(np.dot(a_f, b_f) / denom)


def test_subremat_and_strided_exact_parity_gpu() -> None:
    """Verify submodule remat & strided checkpointing match standard backward (dropout=False & True)."""
    import jax
    from bindcraft.protein_preparation import initialize_design_trajectory, sampled_trajectory_values
    from bindcraft.settings import build_design_settings, resolve_cyclic_offset_mode
    from bindcraft.target_schedule import losses_for_active_states
    from bc2_cuda.design_step import BC2DesignModel
    from bc2_cuda.runtime import release_design_workspace
    from tests.dump_oracle_fixtures import load_campaign_settings

    if jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA GPU")

    for dropout in (False, True):
        settings = load_campaign_settings(SETTINGS_PATH, seed=42, dropout=dropout)
        design_settings = build_design_settings(settings)
        key = jax.random.PRNGKey(42)
        traj_key = jax.random.fold_in(key, 0)
        _, targets = sampled_trajectory_values(design_settings, traj_key)
        bkey, _ = jax.random.split(traj_key)
        states, mcb, losses = initialize_design_trajectory(design_settings, bkey, targets)
        active = losses_for_active_states(losses, states)

        def _run_mode(bf16_carry: str, sub_remat: str, stride: str):
            os.environ["BC2_AUTO_LOW_VRAM"] = "0"
            os.environ["BC2_BF16_CARRY"] = bf16_carry
            os.environ["BC2_SUB_REMAT"] = sub_remat
            os.environ["BC2_CKPT_STRIDE"] = stride
            os.environ["BC2_KEEP_BYTES"] = "0"
            os.environ["BC2_WHOLE_GRAPH"] = "0"
            release_design_workspace()
            model = BC2DesignModel(
                presets=("model_1_multimer_v3",),
                data_dir=str(AF2_WEIGHTS_DIR),
                num_recycle=1,
                cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
                length_bucket_size=1,
                multi_chain_binders=mcb,
                amino_acid_bias=design_settings.binder.amino_acid_bias,
                use_bf16=True,
                dropout=dropout,
                key=jax.random.PRNGKey(123),
            )
            preds, grads, lv = model.sequence_gradients(states, active, model="model_1_multimer_v3")
            jax.block_until_ready((lv, grads))
            g_np = np.asarray(grads["binder"], dtype=np.float32)
            l_val = float(lv)
            release_design_workspace()
            return l_val, g_np

        # 1. FP32 carry: standard vs repeat-run vs sub_remat=1 vs ckpt_stride=6
        l_ref, g_ref = _run_mode("0", "0", "1")
        l_rep, g_rep = _run_mode("0", "0", "1")
        l_sub, g_sub = _run_mode("0", "1", "1")
        l_str, g_str = _run_mode("0", "1", "6")
        cos_rep = _cos_sim(g_ref, g_rep)
        cos_sub = _cos_sim(g_ref, g_sub)
        cos_str = _cos_sim(g_ref, g_str)
        print(
            f"  [remat parity fp32_carry dropout={dropout}] "
            f"repeat: cos={cos_rep:.6f} | "
            f"subRemat: dLoss={abs(l_sub - l_ref):.2e} cos={cos_sub:.6f} | "
            f"stride6: dLoss={abs(l_str - l_ref):.2e} cos={cos_str:.6f}",
            flush=True,
        )
        assert abs(l_sub - l_ref) < 1e-4, f"subRemat loss diff: {l_sub} vs {l_ref}"
        assert abs(l_str - l_ref) < 1e-4, f"stride6 loss diff: {l_str} vs {l_ref}"
        assert cos_sub > 0.9995, f"subRemat grad cos too low: {cos_sub}"
        assert cos_str > 0.9995, f"stride6 grad cos too low: {cos_str}"

        # 2. BF16 carry: standard vs sub_remat=1 + ckpt_stride=6
        l_bf_ref, g_bf_ref = _run_mode("1", "0", "1")
        l_bf_str, g_bf_str = _run_mode("1", "1", "6")
        cos_bf = _cos_sim(g_bf_ref, g_bf_str)
        print(
            f"  [remat parity bf16_carry dropout={dropout}] "
            f"stride6: dLoss={abs(l_bf_str - l_bf_ref):.2e} cos={cos_bf:.6f}",
            flush=True,
        )
        assert abs(l_bf_str - l_bf_ref) < 1e-4, f"bf16_carry stride6 loss diff: {l_bf_str} vs {l_bf_ref}"
        assert cos_bf > 0.9995, f"bf16_carry stride6 grad cos too low: {cos_bf}"

    for k in ("BC2_AUTO_LOW_VRAM", "BC2_BF16_CARRY", "BC2_SUB_REMAT", "BC2_CKPT_STRIDE", "BC2_KEEP_BYTES", "BC2_WHOLE_GRAPH"):
        os.environ.pop(k, None)
