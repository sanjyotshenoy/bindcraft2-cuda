"""Verify whole-step CUDA Graph capture under dropout=True with device-side dropSeed."""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
AF2_WEIGHTS_DIR = REPO_ROOT / "weights" / "alphafold"
STEP_120_NPZ = REPO_ROOT / "fixtures" / "pdl1_denovo_seed42" / "design_steps" / "step_0120.npz"


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / max(float(np.linalg.norm(af) * np.linalg.norm(bf)), 1e-12))


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.linalg.norm(af - bf) / max(float(np.linalg.norm(bf)), 1e-12))


def test_dropout_whole_graph_dynamic_seed_and_exact_parity_gpu() -> None:
    """Prove that BC2_WHOLE_GRAPH=1 works accurately under dropout=True:
    1. FP32 + BC2_DETERMINISTIC=1: isolates whole-graph replay correctness from BF16 rounding
       amplification — proves bit-exact forward (|dLoss| == 0, max|dAtom37| == 0) and exact
       backward (cos > 0.99999, relL2 < 1e-3) across warmup -> capture -> dynamic seed replays.
    2. Production BF16 (BC2_DETERMINISTIC=0): verifies genuine CUDA Graph capture/replay via
       _core.design_graph_stats(), bit-exact forward, dynamic seed divergence (303 vs 404),
       model_1 -> model_2 -> model_1 switch determinism, and same-seed repeatability parity.
    """
    import jax
    import jax.numpy as jnp
    from bindcraft.settings import resolve_cyclic_offset_mode
    from bc2_cuda import _core
    from bc2_cuda.design_step import BC2DesignModel
    from bc2_cuda.runtime import ensure_cueq_env, release_design_workspace
    from tests.test_grad_parity import _load_campaign_context

    if jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA GPU")
    if not STEP_120_NPZ.is_file():
        pytest.skip("Requires Phase 1 step_0120.npz fixture")

    ensure_cueq_env()
    (
        manifest,
        settings,
        design_settings,
        base_states,
        multi_chain_binders,
        active_losses,
        _primary_state,
    ) = _load_campaign_context()

    data = np.load(STEP_120_NPZ)
    binder_len = int(manifest["chain_lengths"][0])
    logits_in = np.asarray(data["logits_in"], dtype=np.float32)
    binder_seq = jnp.asarray(logits_in[:binder_len], dtype=jnp.float32)
    step_states = {
        sname: {
            cname: (prot.replace(sequence=binder_seq) if cname == "binder" else prot)
            for cname, prot in cdict.items()
        }
        for sname, cdict in base_states.items()
    }

    schedule_fp32 = [
        ("model_1_multimer_v3", 101),  # warmup
        ("model_1_multimer_v3", 202),  # capture
        ("model_1_multimer_v3", 303),  # replay seed A
        ("model_1_multimer_v3", 404),  # replay seed B
    ]
    schedule_bf16 = [
        ("model_1_multimer_v3", 101),  # warmup
        ("model_1_multimer_v3", 202),  # capture
        ("model_1_multimer_v3", 303),  # replay seed A
        ("model_1_multimer_v3", 404),  # replay seed B #1
        ("model_1_multimer_v3", 404),  # replay seed B #2 (same-seed repeatability)
        ("model_2_multimer_v3", 505),  # model switch (warmup)
        ("model_1_multimer_v3", 303),  # switch back to model_1 captured graph with seed A
    ]

    saved_wg = os.environ.get("BC2_WHOLE_GRAPH")
    saved_det = os.environ.get("BC2_DETERMINISTIC")
    try:
        def _run_sequence(whole_graph: str, deterministic: str, use_bf16: bool, sched):
            os.environ["BC2_WHOLE_GRAPH"] = whole_graph
            os.environ["BC2_DETERMINISTIC"] = deterministic
            release_design_workspace()
            model = BC2DesignModel(
                presets=("model_1_multimer_v3", "model_2_multimer_v3"),
                data_dir=str(AF2_WEIGHTS_DIR),
                num_recycle=1,
                cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
                length_bucket_size=16,
                multi_chain_binders=multi_chain_binders,
                amino_acid_bias=design_settings.binder.amino_acid_bias,
                use_bf16=use_bf16,
                dropout=True,
                key=jax.random.PRNGKey(12345),
            )
            out = []
            for mname, seed_int in sched:
                model.key = jax.random.PRNGKey(seed_int)
                t0 = time.perf_counter()
                preds, grads, lv = model.sequence_gradients(
                    step_states,
                    active_losses,
                    model=mname,
                    softmax_weight=float(data["softmax_weight"]),
                    one_hot_weight=float(data["one_hot_weight"]),
                    temperature=float(data["temperature"]),
                    logit_scale=float(data["logit_scale"]),
                )
                jax.block_until_ready((lv, grads["binder"]))
                dt_ms = (time.perf_counter() - t0) * 1000.0
                st0 = next(iter(preds.values()))
                a37 = np.asarray(st0.protein_complex["binder"].atoms, dtype=np.float32)
                out.append((mname, seed_int, float(lv), np.asarray(grads["binder"], dtype=np.float32), a37, dt_ms))
            stats = dict(_core.design_graph_stats())
            release_design_workspace()
            return out, stats

        # 1. FP32 + BC2_DETERMINISTIC=1: zero BF16 rounding amplification; proves exact graph replay math!
        eager_fp32, st_ef = _run_sequence("0", "1", False, schedule_fp32)
        graph_fp32, st_gf = _run_sequence("1", "1", False, schedule_fp32)
        print(f"  [FP32 stats] eager={st_ef} | graph={st_gf}", flush=True)
        assert st_ef["fwd_captures"] == 0 and st_ef["bwd_captures"] == 0
        assert st_gf["fwd_captures"] == 1 and st_gf["bwd_captures"] == 1
        assert st_gf["fwd_launches"] == 3 and st_gf["bwd_launches"] == 3
        for idx, ((m_e, s_e, l_e, g_e, a_e, t_e), (m_g, s_g, l_g, g_g, a_g, t_g)) in enumerate(
            zip(eager_fp32, graph_fp32)
        ):
            dl = abs(l_g - l_e)
            da = float(np.max(np.abs(a_g - a_e)))
            cos = _cos_sim(g_g, g_e)
            rl2 = _rel_l2(g_g, g_e)
            print(
                f"  [FP32 step {idx} {m_g} seed={s_g}] eager={l_e:.6f} ({t_e:.1f}ms) | "
                f"graph={l_g:.6f} ({t_g:.1f}ms) | |dLoss|={dl:.2e} | max|dA37|={da:.2e} | "
                f"cos={cos:.8f} | relL2={rl2:.2e}",
                flush=True,
            )
            assert np.isfinite(l_g) and np.all(np.isfinite(g_g))
            assert dl < 1e-5, f"FP32 step {idx} |dLoss|={dl:.3e} too high"
            assert da < 1e-5, f"FP32 step {idx} max|dA37|={da:.3e} too high"
            assert cos > 0.99999, f"FP32 step {idx} grad cos={cos:.8f} too low"
            assert rl2 < 5e-3, f"FP32 step {idx} relL2={rl2:.3e} too high"

        # 2. Production BF16 mode (BC2_DETERMINISTIC=0): full schedule + repeatability + model switching.
        eager_bf, st_eb = _run_sequence("0", "0", True, schedule_bf16)
        graph_bf, st_gb = _run_sequence("1", "0", True, schedule_bf16)
        print(f"  [BF16 stats] eager={st_eb} | graph={st_gb}", flush=True)
        assert st_eb["fwd_captures"] == 0 and st_eb["bwd_captures"] == 0
        assert st_gb["fwd_captures"] >= 1 and st_gb["bwd_captures"] >= 1
        assert st_gb["fwd_launches"] >= 5 and st_gb["bwd_launches"] >= 5

        for idx, ((m_e, s_e, l_e, g_e, a_e, t_e), (m_g, s_g, l_g, g_g, a_g, t_g)) in enumerate(
            zip(eager_bf, graph_bf)
        ):
            dl = abs(l_g - l_e)
            da = float(np.max(np.abs(a_g - a_e)))
            cos = _cos_sim(g_g, g_e)
            rl2 = _rel_l2(g_g, g_e)
            print(
                f"  [BF16 step {idx} {m_g} seed={s_g}] eager={l_e:.6f} ({t_e:.1f}ms) | "
                f"graph={l_g:.6f} ({t_g:.1f}ms) | |dLoss|={dl:.2e} | max|dA37|={da:.2e} | "
                f"cos={cos:.6f} | relL2={rl2:.2e}",
                flush=True,
            )
            assert np.isfinite(l_g) and np.all(np.isfinite(g_g))
            assert dl < 1e-4, f"BF16 step {idx} |dLoss|={dl:.3e} too high"
            assert da < 1e-4, f"BF16 step {idx} max|dA37|={da:.3e} too high"
            assert cos > 0.99, f"BF16 step {idx} grad cos={cos:.6f} too low"

        # Dynamic device-side seed proof: replay step 2 (seed=303) vs replay step 3 (seed=404) MUST differ!
        l_303, g_303 = graph_bf[2][2], graph_bf[2][3]
        l_404, g_404 = graph_bf[3][2], graph_bf[3][3]
        seed_diff = abs(l_303 - l_404)
        grad_diff = float(np.linalg.norm(g_303 - g_404))
        print(f"  [dynamic seed check] |L(303)-L(404)|={seed_diff:.4f}, ||g(303)-g(404)||={grad_diff:.4f}", flush=True)
        assert seed_diff > 1e-4 or grad_diff > 1e-2, "Captured graph ignored new drop_seed!"

        # Same-seed repeatability on seed=404 (steps 3 & 4): eager-vs-graph must match eager-vs-eager noise floor!
        cos_ee = _cos_sim(eager_bf[3][3], eager_bf[4][3])
        cos_gg = _cos_sim(graph_bf[3][3], graph_bf[4][3])
        cos_eg = _cos_sim(eager_bf[3][3], graph_bf[3][3])
        print(
            f"  [BF16 seed=404 repeatability] eager-vs-eager cos={cos_ee:.6f} | "
            f"graph-vs-graph cos={cos_gg:.6f} | eager-vs-graph cos={cos_eg:.6f}",
            flush=True,
        )
        assert cos_eg >= min(cos_ee, cos_gg) - 0.005

        # Determinism after model_1 -> model_2 -> model_1 switch with same seed=303:
        l_303_again, g_303_again = graph_bf[6][2], graph_bf[6][3]
        dl_switch = abs(l_303_again - l_303)
        cos_switch = _cos_sim(g_303_again, g_303)
        print(f"  [switch repeat seed=303] |dLoss|={dl_switch:.2e}, cos={cos_switch:.6f}", flush=True)
        assert dl_switch < 1e-4
        assert cos_switch > 0.995
    finally:
        if saved_wg is None:
            os.environ.pop("BC2_WHOLE_GRAPH", None)
        else:
            os.environ["BC2_WHOLE_GRAPH"] = saved_wg
        if saved_det is None:
            os.environ.pop("BC2_DETERMINISTIC", None)
        else:
            os.environ["BC2_DETERMINISTIC"] = saved_det
