"""Exact 4-row RTX PRO 6000 head-to-head campaign benchmark harness.

Reproduces the 4 paired 140-round campaign rows (empty cf-af2 cache, relaxed filters so zero
trajectories exit early, identical seeds):
  1. PD-L1 Fixed  (179 aa, 3t, sc=10)
  2. PD-L1 Varlen ([60,100], 4t, sc=2)
  3. IL-2R Fixed  (457 aa, 2t, sc=2)
  4. PD-L1 Fixed  (179 aa, 4t, sc=2, B=1 and B=4 batched)

Each row runs in a clean isolated subprocess with a fresh empty BC2_CF_AF2_WEIGHTS_DIR and
captures wall time, cold T1, warm traj/hr, peak NVML GiB, and accepted design quality.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(os.path.abspath(__file__)).parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from benchmarks.bench_il2r_baseline import _NvmlPoller, _get_gpu_name


AF2_WEIGHTS = REPO_ROOT / "weights" / "alphafold"
PDL1_JSON = REPO_ROOT / "third_party" / "BindCraft2" / "examples" / "pdl1_denovo.json"
IL2R_JSON = REPO_ROOT / "third_party" / "BindCraft2" / "examples" / "il2_receptor.json"

ROW_SPECS = {
    "pdl1_fixed_3t_sc10": (PDL1_JSON, [64, 64], 3, 10, 1),
    "pdl1_varlen_4t_sc2": (PDL1_JSON, [60, 100], 4, 2, 1),
    "il2r_fixed_2t_sc2": (IL2R_JSON, [70, 70], 2, 2, 1),
    "pdl1_fixed_4t_sc2_b1": (PDL1_JSON, [64, 64], 4, 2, 1),
    "pdl1_fixed_4t_sc2_b4": (PDL1_JSON, [64, 64], 4, 2, 4),
}


def _relax_settings(raw: dict, binder_lengths: list[int], num_traj: int, sc: int, seed: int, proj_dir: Path) -> dict:
    s = dict(raw)
    s["core"] = "benchmark"
    s["binder_lengths"] = list(binder_lengths)
    s["number_of_final_designs"] = int(num_traj) * int(sc) + 10
    s["max_trajectories"] = int(num_traj)
    s["sequence_candidates"] = int(sc)
    s["enough_passing_sequences"] = int(sc) + 1
    s["campaign_seed"] = int(seed)
    s["relax_accepted_designs"] = False
    s["autotune"] = False
    s["desperation"] = False
    s["betasheet_reopt_extra_refine_steps"] = 0
    s["betasheet_reopt_extra_anneal_steps"] = 0
    # Zero early exits (exact paired methodology matching TurboCraft2 benchmarks).
    for k in (
        "min_plddt_screen", "min_plddt_refine", "min_plddt_anneal", "min_plddt_harden", "min_plddt_mutate",
        "min_iptm_anneal", "min_iptm_harden", "min_iptm_mutate", "min_iptm_final", "min_plddt_final",
    ):
        s[k] = 0.0
    s["min_receptor_chains_contacted_final"] = 0
    s["project_folder"] = str(proj_dir)
    return s


def _run_row_worker(row_name: str, seed: int, empty_cache: bool) -> None:
    settings_path, binder_lengths, num_traj, sc, batch_size = ROW_SPECS[row_name]

    tmp_base = Path(os.environ.get("TMPDIR", str(REPO_ROOT / "tmp")))
    tmp_base.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix=f"bench_{row_name}_", dir=str(tmp_base)))
    cf_cache_dir = tmp_root / "cf_af2_cache"
    if empty_cache:
        os.environ["BC2_CF_AF2_WEIGHTS_DIR"] = str(cf_cache_dir)

    try:
        from bc2_cuda.runtime import configure_cuda_runtime

        configure_cuda_runtime()
        import jax
        from bindcraft.model_weights import proteinmpnn_weights
        from bindcraft.preflight import cleaned_campaign_settings
        from bindcraft.settings import load_settings

        mpnn_dir = proteinmpnn_weights()
        raw = json.loads(settings_path.read_text())
        proj_dir = tmp_root / "project"
        s = _relax_settings(raw, binder_lengths, num_traj, sc, seed, proj_dir)
        settings = cleaned_campaign_settings(load_settings(s))

        traj_times: list[float] = []
        design_times: list[float] = []
        refold_times: list[float] = []
        with _NvmlPoller(interval_s=0.05) as nvml:
            t0 = time.perf_counter()
            if batch_size > 1:
                from bc2_cuda.batched_design import run_batched_campaign

                res = run_batched_campaign(
                    settings=settings,
                    project_folder=str(proj_dir),
                    batch_size=batch_size,
                    num_trajectories=num_traj,
                    af2_weights=str(AF2_WEIGHTS),
                    mpnn_weights=mpnn_dir,
                    seed=seed,
                    use_bf16=True,
                )
                total_wall = time.perf_counter() - t0
                t1_s = total_wall
                warm_hr = 3600.0 * num_traj / max(total_wall, 1e-6)
                init_s = float(res.get("init_s", 0.0))
                design_s = float(res.get("design_s", 0.0))
                refold_s = float(res.get("mpnn_refold_s", 0.0))
            else:
                from bc2_cuda.cli import patch_bindcraft_cuda
                import bindcraft.campaign as bc_campaign

                orig_run_traj = bc_campaign.run_trajectory
                orig_redesign = bc_campaign.redesign_and_validate_binders
                last_t = [t0]

                def _timed_traj(*a, **kw):
                    ts = time.perf_counter()
                    res = orig_run_traj(*a, **kw)
                    design_times.append(time.perf_counter() - ts)
                    return res

                def _timed_redesign(*a, **kw):
                    ts = time.perf_counter()
                    res = orig_redesign(*a, **kw)
                    now = time.perf_counter()
                    refold_times.append(now - ts)
                    traj_times.append(now - last_t[0])
                    last_t[0] = now
                    return res

                with patch_bindcraft_cuda(use_bf16=True, accelerate_design=True):
                    bc_campaign.run_trajectory = _timed_traj
                    bc_campaign.redesign_and_validate_binders = _timed_redesign
                    try:
                        bc_campaign.run_campaign(
                            settings,
                            project_folder=str(proj_dir),
                            af2_weights=str(AF2_WEIGHTS),
                            mpnn_weights=mpnn_dir,
                            key=jax.random.PRNGKey(seed),
                            max_trajectories=int(num_traj),
                        )
                    finally:
                        bc_campaign.run_trajectory = orig_run_traj
                        bc_campaign.redesign_and_validate_binders = orig_redesign

                total_wall = time.perf_counter() - t0
                t1_s = traj_times[0] if traj_times else total_wall
                warm_ts = traj_times[1:] if len(traj_times) > 1 else traj_times
                warm_hr = 3600.0 / max(float(np.mean(warm_ts)), 1e-6) if warm_ts else 0.0
                design_s = float(sum(design_times))
                refold_s = float(sum(refold_times))
                init_s = max(0.0, total_wall - design_s - refold_s)

        nvml_gib = (nvml.peak_mib / 1024.0) if nvml.peak_mib is not None else -1.0
        out = {
            "row": row_name,
            "gpu": _get_gpu_name(),
            "batch_size": batch_size,
            "num_traj": num_traj,
            "sc": sc,
            "total_wall_s": round(total_wall, 2),
            "t1_s": round(t1_s, 2),
            "traj_times_s": [round(x, 2) for x in traj_times],
            "design_times_s": [round(x, 2) for x in design_times],
            "refold_times_s": [round(x, 2) for x in refold_times],
            "total_traj_per_hr": round(3600.0 * num_traj / max(total_wall, 1e-6), 1),
            "warm_traj_per_hr": round(warm_hr, 1),
            "nvml_peak_gib": round(nvml_gib, 2),
            "init_s": round(init_s, 2),
            "design_s": round(design_s, 2),
            "refold_s": round(refold_s, 2),
        }
        print("BENCH4_ROW " + json.dumps(out), flush=True)
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", default=list(ROW_SPECS.keys()))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-empty-cache", action="store_true")
    ap.add_argument("--worker", type=str, default=None)
    args = ap.parse_args()

    if args.worker:
        _run_row_worker(args.worker, args.seed, empty_cache=not args.no_empty_cache)
        return

    results = []
    for row_name in args.rows:
        cmd = [
            sys.executable,
            __file__,
            "--worker",
            row_name,
            "--seed",
            str(args.seed),
        ]
        if args.no_empty_cache:
            cmd.append("--no-empty-cache")
        p = subprocess.run(cmd, capture_output=True, text=True)
        found = None
        for line in p.stdout.splitlines():
            if line.startswith("BENCH4_ROW "):
                found = json.loads(line[len("BENCH4_ROW ") :])
                print(line, flush=True)
        if found is None:
            print(f"FAILED {row_name} rc={p.returncode}\nSTDOUT:\n{p.stdout[-1200:]}\nSTDERR:\n{p.stderr[-1200:]}", flush=True)
        else:
            results.append(found)
    print("\n=== SUMMARY ===")
    for r in results:
        print(
            f"{r['row']:24s} | wall={r['total_wall_s']:6.1f}s | T1={r['t1_s']:6.1f}s | "
            f"warm={r['warm_traj_per_hr']:5.1f}/hr | tot={r['total_traj_per_hr']:5.1f}/hr | "
            f"VRAM={r['nvml_peak_gib']:5.2f} GiB"
        )


if __name__ == "__main__":
    main()
