"""Exact replication of the TurboCraft2 vs. Upstream BindCraft2 baseline graphic:

Panel A — End-to-End IL-2R (457 aa) Binder Throughput:
  Uses third_party/BindCraft2/examples/il2_receptor.json (--core benchmark, binder_lengths=[70, 70] -> 457 aa,
  sequence_candidates=2, relaxed acceptance filters so zero trajectories exit early), measuring cold T1,
  warm T2, design+compile vs MPNN+refold breakdown, and peak NVML VRAM.

Panel B — Peak GPU Memory & Unchunked Capacity Ladder on L40S 48 GB:
  Probes single unchunked design gradient step (subbatch_size=None, model_1_multimer_v3, 1 recycle, dropout=False)
  across exact real target+binder complexes:
    - Small (179 aa): hPDL1 (115) + binder 64
    - Medium (457 aa): hIL2R (387) + binder 70
    - Large (617 aa): hIL2R (387) + binder 230
    - XL Unchunked (768 aa): hIL2R (387) + binder 381
    - Bonus (1024 aa): hIL2R (387) + binder 637
  Runs each (engine, size) in a fresh isolated subprocess to record exact NVML peak GiB, JAX peak GiB,
  cold compile time, warm step time, and PASS vs OOM status.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np


REPO_ROOT = Path(os.path.abspath(__file__)).parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from benchmarks.benchmark_utils import format_gib, memory_mib


AF2_WEIGHTS_DIR = REPO_ROOT / "weights" / "alphafold"
PDL1_SETTINGS = REPO_ROOT / "third_party" / "BindCraft2" / "examples" / "pdl1_denovo.json"
IL2R_SETTINGS = REPO_ROOT / "third_party" / "BindCraft2" / "examples" / "il2_receptor.json"

LADDER_SPECS = {
    179: ("Small (179 aa)", PDL1_SETTINGS, 64),
    457: ("Medium (457 aa)", IL2R_SETTINGS, 70),
    617: ("Large (617 aa)", IL2R_SETTINGS, 230),
    768: ("XL Unchunked (768 aa)", IL2R_SETTINGS, 381),
    1024: ("XXL Unchunked (1024 aa)", IL2R_SETTINGS, 637),
}


def _get_gpu_name() -> str:
    try:
        cmd = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis:
            cmd.extend(["-i", vis.split(",")[0]])
        return subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip().splitlines()[0].strip()
    except Exception:
        return "unknown"


class _NvmlPoller:
    """Sample device-wide memory.used; None means unavailable (e.g. GB10)."""

    def __init__(self, interval_s: float = 0.05):
        self.interval_s = interval_s
        self.peak_mib: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> float | None:
        try:
            cmd = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
            vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
            if vis:
                cmd.extend(["-i", vis.split(",")[0]])
            out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL, timeout=2.0).strip()
            return memory_mib(out.splitlines()[0])
        except Exception:
            return None

    def _run(self) -> None:
        while not self._stop.is_set():
            v = self._sample()
            if v is not None and (self.peak_mib is None or v > self.peak_mib):
                self.peak_mib = v
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "_NvmlPoller":
        self.peak_mib = self._sample()
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        v = self._sample()
        if v is not None and (self.peak_mib is None or v > self.peak_mib):
            self.peak_mib = v


def _maybe_disable_cueq_on_blackwell_cu12() -> None:
    """cuequivariance-ops-cu12 0.11.1 lacks sm_120 FMHA CUBINs; fall back to pure CUDA backup on sm_120."""
    if "BC2_USE_CUEQ" in os.environ:
        return
    try:
        cmd = ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis:
            cmd.extend(["-i", vis.split(",")[0]])
        cc = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip().splitlines()[0].strip()
        major = int(cc.split(".")[0])
        if major >= 12:
            import importlib.metadata as md
            try:
                ver = md.version("cuequivariance-ops-cu12")
                parts = tuple(int(x) for x in ver.split(".")[:2])
                if parts < (0, 14):
                    os.environ["BC2_USE_CUEQ"] = "0"
            except Exception:
                pass
    except Exception:
        pass


# ---------------------------------------------------------------------------
# Panel B: Single-Step Unchunked VRAM & Latency Ladder Worker
# ---------------------------------------------------------------------------
def _vram_worker(engine: str, total_len: int, out_json: Path, warmup_steps: int, bench_steps: int) -> dict:
    label, settings_path, binder_len = LADDER_SPECS[total_len]

    if engine.startswith("bc2_cuda"):
        _maybe_disable_cueq_on_blackwell_cu12()
        from bc2_cuda.runtime import configure_cuda_runtime

        configure_cuda_runtime()
        if engine == "bc2_cuda_remat":
            os.environ["BC2_KEEP_BYTES"] = "0"
            os.environ["BC2_SUB_REMAT"] = "1"
            os.environ["BC2_CKPT_STRIDE"] = "6"
            os.environ["BC2_BF16_CARRY"] = "1"
            os.environ["BC2_AUTO_LOW_VRAM"] = "0"
        else:
            os.environ.setdefault("BC2_AUTO_LOW_VRAM", "1")
            os.environ.setdefault("BC2_WHOLE_GRAPH", "1")
            os.environ.setdefault("BC2_USE_CUEQ", "1")
            os.environ.setdefault("BC2_FACTORED_OPM", "1")
            os.environ.setdefault("BC2_CACHE_BF16_WEIGHTS", "1")
    else:
        # Stock upstream BindCraft2 JAX defaults (default BFC allocator, no preallocate override unless set)
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    import jax
    import jax.numpy as jnp
    from bindcraft.af2 import AlphaFoldDesignModel
    from bindcraft.preflight import cleaned_campaign_settings
    from bindcraft.protein_preparation import initialize_design_trajectory, sampled_trajectory_values
    from bindcraft.settings import build_design_settings, load_settings, resolve_cyclic_offset_mode
    from bindcraft.target_schedule import losses_for_active_states
    from bindcraft.trajectory import primary_target_state

    raw = json.loads(settings_path.read_text())
    raw["core"] = "benchmark"
    raw["binder_lengths"] = [int(binder_len), int(binder_len)]
    raw["design_dropout"] = False
    raw["autotune"] = False
    raw["subbatch_size"] = None  # forced unchunked (exact Tier 3 / Panel B protocol)
    raw["use_remat"] = True
    raw["project_folder"] = str(out_json.parent / "proj")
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

    model_name = "model_1_multimer_v3"
    if engine.startswith("bc2_cuda"):
        from bc2_cuda.design_step import BC2DesignModel

        model = BC2DesignModel(
            presets=(model_name,),
            data_dir=str(AF2_WEIGHTS_DIR),
            num_recycle=1,
            cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
            length_bucket_size=16,
            multi_chain_binders=mcb,
            amino_acid_bias=design_settings.binder.amino_acid_bias,
            use_bf16=True,
            dropout=False,
        )
    else:
        model = AlphaFoldDesignModel(
            presets=(model_name,),
            data_dir=str(AF2_WEIGHTS_DIR),
            num_recycle=1,
            cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
            length_bucket_size=32,
            multi_chain_binders=mcb,
            amino_acid_bias=design_settings.binder.amino_acid_bias,
            use_remat=True,
            subbatch_size=None,
            dropout=False,
        )

    def _one_step():
        preds, grads, lv = model.sequence_gradients(
            states,
            active_losses,
            model=model_name,
            softmax_weight=0.5,
            one_hot_weight=0.0,
            temperature=1.0,
            logit_scale=1.0,
        )
        jax.block_until_ready((lv, grads["binder"]))
        return float(lv), bool(np.all(np.isfinite(np.asarray(grads["binder"]))))

    t0 = time.perf_counter()
    loss0, finite0 = _one_step()
    cold_first_s = time.perf_counter() - t0

    # Extra warmup steps (for whole-step CUDA graph capture on step 2)
    for _ in range(max(warmup_steps - 1, 0)):
        _one_step()

    times = []
    for _ in range(bench_steps):
        ts = time.perf_counter()
        loss_v, fin = _one_step()
        times.append(time.perf_counter() - ts)
        finite0 = finite0 and fin

    jax_peak_gib = 0.0
    try:
        ms = jax.devices()[0].memory_stats() or {}
        jax_peak_gib = float(ms.get("peak_bytes_in_use", 0)) / (1024.0 ** 3)
    except Exception:
        pass

    ws_gib = 0.0
    if engine.startswith("bc2_cuda"):
        try:
            from bc2_cuda import _core
            ws_gib = float(_core.design_workspace_bytes()) / (1024.0 ** 3)
        except Exception:
            pass

    warm_med_s = float(np.median(times))
    res = {
        "engine": engine,
        "label": label,
        "target_L": total_len,
        "actual_L": actual_L,
        "status": "PASS",
        "cold_first_s": round(cold_first_s, 3),
        "compile_est_s": round(max(cold_first_s - warm_med_s, 0.0), 3),
        "warm_step_s": round(warm_med_s, 4),
        "warm_step_ms": round(warm_med_s * 1000.0, 2),
        "jax_peak_gib": round(jax_peak_gib, 3),
        "csrc_ws_gib": round(ws_gib, 3),
        "loss": round(loss0, 5),
        "finite": finite0,
    }
    out_json.write_text(json.dumps(res, indent=2))
    return res


def _run_vram_isolated(engine: str, total_len: int, warmup_steps: int, bench_steps: int) -> dict:
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"bc2_vram_{engine}_{total_len}_"))
    out_json = tmp_dir / "result.json"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--mode=vram-worker",
        f"--engine={engine}",
        f"--total-len={total_len}",
        f"--out-json={out_json}",
        f"--warmup-steps={warmup_steps}",
        f"--bench-steps={bench_steps}",
    ]
    with _NvmlPoller(interval_s=0.05) as poller:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    peak_nvml_gib = None if poller.peak_mib is None else round(poller.peak_mib / 1024.0, 3)
    if proc.returncode == 0 and out_json.is_file():
        res = json.loads(out_json.read_text())
        res["nvml_peak_gib"] = peak_nvml_gib
    else:
        err_tail = (proc.stderr or proc.stdout or "")[-600:]
        is_oom = any(k in err_tail.lower() for k in ("out of memory", "resource_exhausted", "oom", "cudamalloc", "allocation failed"))
        res = {
            "engine": engine,
            "label": LADDER_SPECS[total_len][0],
            "target_L": total_len,
            "status": "OOM" if is_oom else f"ERR({proc.returncode})",
            "nvml_peak_gib": peak_nvml_gib,
            "error_tail": err_tail.strip().splitlines()[-1] if err_tail.strip() else "",
        }
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return res


# ---------------------------------------------------------------------------
# Panel A: End-to-End IL-2R (457 aa) Paired Campaign Worker
# ---------------------------------------------------------------------------
def _il2r_campaign_worker(engine: str, num_traj: int, seq_candidates: int, out_json: Path) -> dict:
    if engine.startswith("bc2_cuda"):
        _maybe_disable_cueq_on_blackwell_cu12()
        from bc2_cuda.runtime import configure_cuda_runtime

        configure_cuda_runtime()
        os.environ.setdefault("BC2_AUTO_LOW_VRAM", "1")
        os.environ.setdefault("BC2_WHOLE_GRAPH", "1")
        os.environ.setdefault("BC2_USE_CUEQ", "1")
        os.environ.setdefault("BC2_FACTORED_OPM", "1")
        os.environ.setdefault("BC2_CACHE_BF16_WEIGHTS", "1")
        os.environ.setdefault("BC2_CF_AF2_REFOLD", "1")
        os.environ.setdefault("BC2_CF_AF2_PRECISION", "fp16")

    import jax
    import bindcraft.campaign as campaign
    from bindcraft.model_weights import proteinmpnn_weights
    from bindcraft.preflight import cleaned_campaign_settings
    from bindcraft.settings import load_settings

    mpnn_dir = proteinmpnn_weights()
    out_dir = out_json.parent / "il2r_campaign"
    raw = json.loads(IL2R_SETTINGS.read_text())
    raw["core"] = "benchmark"
    raw["binder_lengths"] = [70, 70]  # 387 (hIL2R A+B) + 70 = 457 aa exact
    raw["max_trajectories"] = int(num_traj)
    raw["number_of_final_designs"] = int(num_traj) * 10
    raw["sequence_candidates"] = int(seq_candidates)
    raw["enough_passing_sequences"] = int(seq_candidates) + 1  # refold all sc candidates (constant compute)
    raw["relax_accepted_designs"] = False
    raw["autotune"] = False
    raw["desperation"] = False
    raw["betasheet_reopt_extra_refine_steps"] = 0
    raw["betasheet_reopt_extra_anneal_steps"] = 0
    # Zero early exits (exact paired methodology)
    raw["min_plddt_screen"] = 0.0
    raw["min_plddt_refine"] = 0.0
    raw["min_plddt_anneal"] = 0.0
    raw["min_plddt_harden"] = 0.0
    raw["min_plddt_mutate"] = 0.0
    raw["min_iptm_anneal"] = 0.0
    raw["min_iptm_harden"] = 0.0
    raw["min_iptm_mutate"] = 0.0
    raw["min_iptm_final"] = 0.0
    raw["min_plddt_final"] = 0.0
    raw["min_receptor_chains_contacted_final"] = 0
    raw["project_folder"] = str(out_dir)
    settings = cleaned_campaign_settings(load_settings(raw))

    design_times: list[float] = []
    redesign_times: list[float] = []

    t_start = time.perf_counter()
    if engine == "bc2_cuda":
        from bc2_cuda.cf_af2_predictor import shutdown_cf_af2_servers
        from bc2_cuda.cli import patch_bindcraft_cuda

        with patch_bindcraft_cuda(use_bf16=True, accelerate_design=True):
            orig_run_traj = campaign.run_trajectory
            orig_redesign = campaign.redesign_and_validate_binders

            def _timed_traj(*args, **kwargs):
                t0 = time.perf_counter()
                res = orig_run_traj(*args, **kwargs)
                design_times.append(time.perf_counter() - t0)
                print(f"  [bc2_cuda] trajectory {len(design_times)} design={design_times[-1]:.2f}s failed={res[2]}", flush=True)
                return res

            def _timed_redesign(*args, **kwargs):
                t0 = time.perf_counter()
                res = orig_redesign(*args, **kwargs)
                redesign_times.append(time.perf_counter() - t0)
                print(f"  [bc2_cuda] trajectory {len(redesign_times)} mpnn+refold={redesign_times[-1]:.2f}s", flush=True)
                return res

            campaign.run_trajectory = _timed_traj  # type: ignore[assignment]
            campaign.redesign_and_validate_binders = _timed_redesign  # type: ignore[assignment]
            try:
                campaign.run_campaign(
                    settings,
                    str(out_dir),
                    af2_weights=str(AF2_WEIGHTS_DIR),
                    mpnn_weights=mpnn_dir,
                    key=jax.random.PRNGKey(0),
                    max_trajectories=int(num_traj),
                )
            finally:
                campaign.run_trajectory = orig_run_traj
                campaign.redesign_and_validate_binders = orig_redesign
                shutdown_cf_af2_servers()
    elif engine == "upstream":
        orig_run_traj = campaign.run_trajectory
        orig_redesign = campaign.redesign_and_validate_binders

        def _timed_traj(*args, **kwargs):
            t0 = time.perf_counter()
            res = orig_run_traj(*args, **kwargs)
            design_times.append(time.perf_counter() - t0)
            print(f"  [upstream] trajectory {len(design_times)} design={design_times[-1]:.2f}s failed={res[2]}", flush=True)
            return res

        def _timed_redesign(*args, **kwargs):
            t0 = time.perf_counter()
            res = orig_redesign(*args, **kwargs)
            redesign_times.append(time.perf_counter() - t0)
            print(f"  [upstream] trajectory {len(redesign_times)} mpnn+refold={redesign_times[-1]:.2f}s", flush=True)
            return res

        campaign.run_trajectory = _timed_traj  # type: ignore[assignment]
        campaign.redesign_and_validate_binders = _timed_redesign  # type: ignore[assignment]
        try:
            campaign.run_campaign(
                settings,
                str(out_dir),
                af2_weights=str(AF2_WEIGHTS_DIR),
                mpnn_weights=mpnn_dir,
                key=jax.random.PRNGKey(0),
                max_trajectories=int(num_traj),
            )
        finally:
            campaign.run_trajectory = orig_run_traj
            campaign.redesign_and_validate_binders = orig_redesign
    else:
        raise ValueError(f"Unknown engine: {engine}")

    total_wall_s = time.perf_counter() - t_start
    n_done = len(design_times)
    traj_times = [
        design_times[i] + (redesign_times[i] if i < len(redesign_times) else 0.0)
        for i in range(n_done)
    ]
    warm_traj_s = float(np.mean(traj_times[1:])) if len(traj_times) >= 2 else (traj_times[0] if traj_times else total_wall_s)
    res = {
        "engine": engine,
        "gpu": _get_gpu_name(),
        "complex_L": 457,
        "num_traj": num_traj,
        "sequence_candidates": seq_candidates,
        "total_wall_s": round(total_wall_s, 2),
        "first_traj_s": round(traj_times[0], 2) if traj_times else None,
        "design_times_s": [round(x, 2) for x in design_times],
        "redesign_val_times_s": [round(x, 2) for x in redesign_times],
        "traj_times_s": [round(x, 2) for x in traj_times],
        "warm_traj_s": round(warm_traj_s, 2),
        "warm_traj_per_hr": round(3600.0 / max(warm_traj_s, 1e-6), 2),
        "total_traj_per_hr": round(3600.0 * num_traj / max(total_wall_s, 1e-6), 2),
    }
    out_json.write_text(json.dumps(res, indent=2))
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("vram-ladder", "vram-worker", "il2r-campaign", "il2r-worker", "dry-run-cpu"), required=True)
    ap.add_argument("--engine", default="bc2_cuda")
    ap.add_argument("--engines", nargs="+", default=["upstream", "bc2_cuda", "bc2_cuda_remat"])
    ap.add_argument("--lengths", nargs="+", type=int, default=[179, 457, 617, 768])
    ap.add_argument("--total-len", type=int, default=457)
    ap.add_argument("--warmup-steps", type=int, default=2)
    ap.add_argument("--bench-steps", type=int, default=3)
    ap.add_argument("--num-traj", type=int, default=2)
    ap.add_argument("--seq-candidates", type=int, default=2)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.mode == "dry-run-cpu":
        for L, (label, path, blen) in LADDER_SPECS.items():
            assert path.is_file(), f"Missing {path}"
            print(f"  OK {label}: {path.name} binder_len={blen}")
        return 0

    if args.mode == "vram-worker":
        assert args.out_json is not None
        _vram_worker(args.engine, args.total_len, args.out_json, args.warmup_steps, args.bench_steps)
        return 0

    if args.mode == "il2r-worker":
        assert args.out_json is not None
        _il2r_campaign_worker(args.engine, args.num_traj, args.seq_candidates, args.out_json)
        return 0

    if args.mode == "vram-ladder":
        gpu = _get_gpu_name()
        print(f"=== Panel B: Unchunked VRAM & Step Ladder on {gpu} ===", flush=True)
        results = {"gpu": gpu, "runs": []}
        for eng in args.engines:
            for L in args.lengths:
                if eng == "upstream" and L > 768:
                    continue
                print(f"\n--- [{eng}] {LADDER_SPECS[L][0]} ---", flush=True)
                r = _run_vram_isolated(eng, L, args.warmup_steps, args.bench_steps)
                results["runs"].append(r)
                if r["status"] == "PASS":
                    print(
                        f"  PASS | NVML={format_gib(r['nvml_peak_gib'])} | JAX={r['jax_peak_gib']:.2f} GiB | "
                        f"csrc_ws={r['csrc_ws_gib']:.2f} GiB | warm={r['warm_step_s']:.3f}s | "
                        f"compile={r['compile_est_s']:.2f}s | finite={r['finite']}",
                        flush=True,
                    )
                else:
                    print(
                        f"  {r['status']} | NVML={format_gib(r['nvml_peak_gib'])} | {r.get('error_tail', '')}",
                        flush=True,
                    )
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(results, indent=2))
        return 0

    if args.mode == "il2r-campaign":
        gpu = _get_gpu_name()
        print(
            f"=== Panel A: IL-2R (457 aa) Campaign on {gpu} | engine={args.engine} | "
            f"num_traj={args.num_traj} | sc={args.seq_candidates} ===",
            flush=True,
        )
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"bc2_il2r_{args.engine}_"))
        worker_json = tmp_dir / "res.json"
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--mode=il2r-worker",
            f"--engine={args.engine}",
            f"--num-traj={args.num_traj}",
            f"--seq-candidates={args.seq_candidates}",
            f"--out-json={worker_json}",
        ]
        with _NvmlPoller(interval_s=0.10) as poller:
            proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
        peak_nvml_gib = None if poller.peak_mib is None else round(poller.peak_mib / 1024.0, 3)
        if proc.returncode != 0 or not worker_json.is_file():
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise RuntimeError(f"IL-2R worker failed (rc={proc.returncode})")
        res = json.loads(worker_json.read_text())
        res["nvml_peak_gib"] = peak_nvml_gib
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print(
            f"\n=== SUMMARY [{res['engine']} on {res['gpu']}] ===\n"
            f"  Total wall ({res['num_traj']}t): {res['total_wall_s']:.2f}s ({res['total_traj_per_hr']:.2f} traj/hr)\n"
            f"  Traj times     : {res['traj_times_s']} s\n"
            f"  MPNN+refold    : {res['redesign_val_times_s']} s\n"
            f"  Warm traj      : {res['warm_traj_s']:.2f}s -> {res['warm_traj_per_hr']:.2f} traj/hr\n"
            f"  Peak NVML VRAM : {format_gib(res['nvml_peak_gib'])}\n",
            flush=True,
        )
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(res, indent=2))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
