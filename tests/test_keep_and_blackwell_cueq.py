"""Verify & benchmark:
1. Dynamic VRAM-scaled keepBytes (#1): parity + speedup vs legacy 4 GiB cap on IL-2R (457 aa).
2. cuEquivariance >= 0.14.0 native sm_120 Blackwell FMHA (#2): parity + speedup vs BC2_USE_CUEQ=0.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from benchmarks.benchmark_utils import format_gib, memory_mib


AF2_WEIGHTS_DIR = REPO_ROOT / "weights" / "alphafold"
IL2R_SETTINGS = REPO_ROOT / "third_party" / "BindCraft2" / "examples" / "il2_receptor.json"


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / max(float(np.linalg.norm(af) * np.linalg.norm(bf)), 1e-12))


def _gpu_info() -> tuple[str, int, int, float | None]:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    ).strip().splitlines()[0]
    name, cc, mem_mib = [x.strip() for x in out.split(",")]
    maj, min_ = (int(x) for x in cc.split(".")[:2])
    total_mib = memory_mib(mem_mib)
    return name, maj, min_, None if total_mib is None else total_mib / 1024.0


def _build_il2r_context(binder_len: int = 70):
    import jax
    from bindcraft.preflight import cleaned_campaign_settings
    from bindcraft.protein_preparation import initialize_design_trajectory, sampled_trajectory_values
    from bindcraft.settings import build_design_settings, load_settings, resolve_cyclic_offset_mode
    from bindcraft.target_schedule import losses_for_active_states
    from bindcraft.trajectory import primary_target_state

    tmp_dir = Path(tempfile.mkdtemp(prefix="bc2_keep_cueq_", dir=str(REPO_ROOT / "tmp")))
    raw = json.loads(IL2R_SETTINGS.read_text())
    raw["core"] = "benchmark"
    raw["binder_lengths"] = [int(binder_len), int(binder_len)]
    raw["design_dropout"] = True
    raw["autotune"] = False
    raw["subbatch_size"] = None
    raw["use_remat"] = True
    raw["project_folder"] = str(tmp_dir / "proj")
    settings = cleaned_campaign_settings(load_settings(raw))
    design_settings = build_design_settings(settings)

    key = jax.random.PRNGKey(0)
    traj_key = jax.random.fold_in(key, 0)
    _, targets = sampled_trajectory_values(design_settings, traj_key)
    bkey, _ = jax.random.split(traj_key)
    states, mcb, losses = initialize_design_trajectory(design_settings, bkey, targets)
    pstate = primary_target_state(states)
    active_losses = losses_for_active_states(losses, states)
    actual_L = sum(len(p) for p in states[pstate].values())
    return settings, design_settings, states, mcb, active_losses, actual_L, resolve_cyclic_offset_mode(settings), tmp_dir


def _run_bench_mode(
    ctx,
    env_overrides: dict[str, str],
    warmup_steps: int = 2,
    bench_steps: int = 4,
    dropout: bool = True,
) -> dict:
    import jax
    from bc2_cuda import _core
    from bc2_cuda.design_step import BC2DesignModel
    from bc2_cuda.runtime import configure_cuda_runtime, release_design_workspace
    from benchmarks.bench_il2r_baseline import _NvmlPoller

    settings, design_settings, states, mcb, active_losses, actual_L, cyc_mode, _tmp_dir = ctx
    saved = {k: os.environ.get(k) for k in env_overrides}
    try:
        for k, v in env_overrides.items():
            if v == "":
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        configure_cuda_runtime()
        release_design_workspace()

        model = BC2DesignModel(
            presets=("model_1_multimer_v3",),
            data_dir=str(AF2_WEIGHTS_DIR),
            num_recycle=1,
            cyclic_offset_mode=cyc_mode,
            length_bucket_size=16,
            multi_chain_binders=mcb,
            amino_acid_bias=design_settings.binder.amino_acid_bias,
            use_bf16=True,
            dropout=dropout,
            key=jax.random.PRNGKey(42),
        )

        with _NvmlPoller(interval_s=0.05) as poller:
            def _step(seed_i: int):
                model.key = jax.random.PRNGKey(seed_i)
                _preds, grads, lv = model.sequence_gradients(
                    states,
                    active_losses,
                    model="model_1_multimer_v3",
                    softmax_weight=0.5,
                    one_hot_weight=0.0,
                    temperature=1.0,
                    logit_scale=1.0,
                )
                jax.block_until_ready((lv, grads["binder"]))
                return float(lv), np.asarray(grads["binder"], dtype=np.float32)

            # Step 0 = warmup, Step 1 = capture
            for i in range(warmup_steps):
                _step(100 + i)

            times = []
            loss_ref = 0.0
            grad_ref = None
            for i in range(bench_steps):
                t0 = time.perf_counter()
                lv, gr = _step(200 + i)
                times.append((time.perf_counter() - t0) * 1000.0)
                if i == 0:
                    loss_ref, grad_ref = lv, gr

            mem_stats = dict(_core.design_memory_stats())
            graph_stats = dict(_core.design_graph_stats())

        peak_gib = None if poller.peak_mib is None else round(poller.peak_mib / 1024.0, 3)
        release_design_workspace()
        return {
            "actual_L": actual_L,
            "warm_ms": float(np.median(times)),
            "all_ms": [round(t, 2) for t in times],
            "loss": loss_ref,
            "grad": grad_ref,
            "peak_nvml_gib": peak_gib,
            "mem_stats": mem_stats,
            "graph_stats": graph_stats,
        }
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_dynamic_keep_and_blackwell_cueq_gpu() -> None:
    import shutil
    from bc2_cuda.runtime import configure_cuda_runtime

    # Configure cuda_async BEFORE importing JAX so XLA does not preallocate 75%+ VRAM
    # and starve dynamic keepBytes on 80-141 GB GPUs.
    configure_cuda_runtime()
    import jax

    if jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA GPU")

    (REPO_ROOT / "tmp").mkdir(exist_ok=True)
    gpu_name, cc_maj, cc_min, tot_gib = _gpu_info()
    print(f"\n=== GPU: {gpu_name} (sm_{cc_maj}{cc_min}, {format_gib(tot_gib)}) | Python: {sys.executable} ===", flush=True)

    ctx = _build_il2r_context(binder_len=70)
    try:
        # 1. Verify #1: Legacy 4 GiB keep cap vs New dynamic VRAM-scaled keep cap on IL-2R (457 aa)
        res_cap4 = _run_bench_mode(
            ctx,
            {"BC2_KEEP_CAP_GIB": "4", "BC2_KEEP_BYTES": "", "BC2_WHOLE_GRAPH": "1", "BC2_USE_CUEQ": "0"},
        )
        res_dyn = _run_bench_mode(
            ctx,
            {"BC2_KEEP_CAP_GIB": "", "BC2_KEEP_BYTES": "", "BC2_WHOLE_GRAPH": "1", "BC2_USE_CUEQ": ""},
        )
        dl_keep = abs(res_dyn["loss"] - res_cap4["loss"])
        cos_keep = _cos_sim(res_dyn["grad"], res_cap4["grad"])
        sp_keep = res_cap4["warm_ms"] / res_dyn["warm_ms"]
        print(
            f"  [#1 L={res_cap4['actual_L']} cap=4GiB] {res_cap4['warm_ms']:.1f} ms | kept={res_cap4['mem_stats']['kept_blocks']}/48 "
            f"graded={res_cap4['mem_stats']['graded_blocks']} keep={res_cap4['mem_stats']['keep_held_bytes']/(1024**3):.2f} GiB "
            f"| NVML={format_gib(res_cap4['peak_nvml_gib'])} | graphs={res_cap4['graph_stats']}",
            flush=True,
        )
        print(
            f"  [#1 L={res_dyn['actual_L']} dynamic ] {res_dyn['warm_ms']:.1f} ms | kept={res_dyn['mem_stats']['kept_blocks']}/48 "
            f"graded={res_dyn['mem_stats']['graded_blocks']} keep={res_dyn['mem_stats']['keep_held_bytes']/(1024**3):.2f} GiB "
            f"| NVML={format_gib(res_dyn['peak_nvml_gib'])} | speedup={sp_keep:.3f}x | |dLoss|={dl_keep:.2e} | cos={cos_keep:.6f} "
            f"| auto_cueq={res_dyn['mem_stats']['cueq_enabled']}",
            flush=True,
        )
        assert np.isfinite(res_dyn["loss"]) and np.all(np.isfinite(res_dyn["grad"]))
        if cc_maj in (9, 12):
            assert res_dyn["mem_stats"]["cueq_enabled"] is False, (
                "Expected auto default to select faster pure C++/CUDA grad::flash on Hopper/Blackwell"
            )
            assert dl_keep < 1e-4, f"keep cap changed loss: {dl_keep:.3e}"
            assert cos_keep > 0.995, f"keep cap changed grad: cos={cos_keep:.6f}"
        if tot_gib is not None and tot_gib >= 64.0:
            assert res_dyn["mem_stats"]["kept_blocks"] > res_cap4["mem_stats"]["kept_blocks"], (
                "Expected dynamic keep budget to keep more full Evoformer blocks on >=64 GiB GPU"
            )

        # 2. Verify #2: explicit BC2_USE_CUEQ=1 (including native sm_120 ABI on Blackwell) runs cleanly
        #    and log IL-2R (457 aa) timing vs pure C++/CUDA backup.
        res_cueq = _run_bench_mode(
            ctx,
            {"BC2_KEEP_CAP_GIB": "", "BC2_KEEP_BYTES": "", "BC2_WHOLE_GRAPH": "1", "BC2_USE_CUEQ": "1"},
        )
        assert np.isfinite(res_cueq["loss"]) and np.all(np.isfinite(res_cueq["grad"]))
        sp_cueq = res_dyn["warm_ms"] / res_cueq["warm_ms"]
        print(
            f"  [#2 L={res_cueq['actual_L']} BC2_USE_CUEQ=1] {res_cueq['warm_ms']:.1f} ms vs auto {res_dyn['warm_ms']:.1f} ms "
            f"({sp_cueq:.3f}x) | cueq={res_cueq['mem_stats']['cueq_enabled']} sm120={res_cueq['mem_stats']['cueq_sm120']}",
            flush=True,
        )
        # grad/cueq.cuh only wires sm_8x, sm_90 and desktop Blackwell sm_120. Other
        # architectures (Grace-Blackwell GB10 sm_121) have no verified FMHA CUBINs, so
        # explicit opt-in must fall back to native grad::flash rather than fail.
        if cc_maj in (8, 9) or (cc_maj == 12 and cc_min == 0):
            assert res_cueq["mem_stats"]["cueq_enabled"] is True, "Expected explicit BC2_USE_CUEQ=1 to enable cuEquivariance"
            if cc_maj == 12 and cc_min == 0:
                assert res_cueq["mem_stats"]["cueq_sm120"] is True, "Expected native sm_120 cuEquivariance 0.14+ on Blackwell!"
        else:
            assert res_cueq["mem_stats"]["cueq_enabled"] is False, (
                f"cuEquivariance is not wired for sm_{cc_maj}{cc_min}; expected a clean grad::flash fallback"
            )
            dl_cueq = abs(res_cueq["loss"] - res_dyn["loss"])
            cos_cueq = _cos_sim(res_cueq["grad"], res_dyn["grad"])
            print(f"  [#2 fallback parity] |dLoss|={dl_cueq:.2e} | cos={cos_cueq:.6f}", flush=True)
            assert dl_cueq < 1e-4, f"cuEq fallback changed loss: {dl_cueq:.3e}"
            assert cos_cueq > 0.995, f"cuEq fallback changed grad: cos={cos_cueq:.6f}"

        # 3. Verify cuEquivariance 0.14.0 vs pure C++/CUDA numerical parity on folded oracle step_0120.npz
        #    (well-conditioned gradients without random-init clash noise).
        step_120 = REPO_ROOT / "fixtures" / "pdl1_denovo_seed42" / "design_steps" / "step_0120.npz"
        if step_120.is_file():
            from tests.test_milestone2_cueq_and_fused import test_cueq_and_fused_backup_exact_parity_gpu
            test_cueq_and_fused_backup_exact_parity_gpu()
    finally:
        shutil.rmtree(ctx[7], ignore_errors=True)
