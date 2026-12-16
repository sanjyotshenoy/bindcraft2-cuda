"""Apples-to-apples paired 140-round campaign benchmark: upstream BindCraft2 vs bindcraft2-cuda (Phase A + Phase B).

Runs each engine in a fresh isolated subprocess with identical settings, seed, trajectory count,
and relaxed intermediate filters so both engines execute the exact same optimization steps,
ProteinMPNN redesigns, and complex + monomer AF2 refolds.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from benchmarks.benchmark_utils import format_gib, memory_mib


AF2_WEIGHTS_DIR = REPO_ROOT / "weights" / "alphafold"
SETTINGS_PATH = REPO_ROOT / "third_party" / "BindCraft2" / "examples" / "pdl1_denovo.json"


def _poll_gpu_vram_mib(stop_evt: threading.Event, out: list[float | None], gpu_idx: str) -> None:
    peak = None
    while not stop_evt.is_set():
        try:
            res = subprocess.run(
                [
                    "nvidia-smi",
                    f"--id={gpu_idx}",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=2.0,
            )
            if res.returncode == 0 and res.stdout.strip():
                val = memory_mib(res.stdout.strip().splitlines()[0])
                if val is not None and (peak is None or val > peak):
                    peak = val
        except Exception:
            pass
        stop_evt.wait(0.25)
    out.append(peak)


def _environment_metadata() -> dict:
    def command(*args: str) -> str | None:
        try:
            return subprocess.check_output(args, cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL, timeout=5).strip()
        except (OSError, subprocess.SubprocessError):
            return None

    packages = {}
    for name in ("bc2-cuda", "bindcraft", "jax", "jaxlib", "jax-cuda13-plugin", "jax-cuda12-plugin", "cuequivariance-ops-cu13", "cuequivariance-ops-cu12"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    gpu_idx = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    return {
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": sys.version,
        "packages": packages,
        "gpu": command("nvidia-smi", f"--id={gpu_idx}", "--query-gpu=name,compute_cap,driver_version", "--format=csv,noheader"),
        "git_commit": command("git", "rev-parse", "HEAD"),
        "git_status": command("git", "status", "--short"),
        "submodules": command("git", "submodule", "status", "--recursive"),
        "runtime_environment": {k: v for k, v in sorted(os.environ.items()) if k.startswith(("BC2_", "XLA_", "JAX_")) or k in ("CUDA_VISIBLE_DEVICES", "BINDCRAFT_WORKERS_PER_GPU")},
        "memory_measurement": "sampled device-wide nvidia-smi memory.used; null means unavailable, not zero usage",
    }


def _run_worker(engine: str, num_traj: int, seed: int, out_dir: Path, binder_len: int | None) -> dict:
    # Configure Phase A runtime BEFORE importing JAX for bc2_cuda; leave upstream untouched!
    if engine == "bc2_cuda":
        from bc2_cuda.runtime import configure_cuda_runtime

        configure_cuda_runtime()

    import jax
    import bindcraft.campaign as campaign
    from bindcraft.model_weights import proteinmpnn_weights
    from bindcraft.preflight import cleaned_campaign_settings
    from bindcraft.settings import load_settings

    mpnn_dir = proteinmpnn_weights()
    raw_settings = json.loads(SETTINGS_PATH.read_text())
    raw_settings["core"] = "benchmark"
    raw_settings["campaign_seed"] = int(seed)
    raw_settings["max_trajectories"] = int(num_traj)
    raw_settings["number_of_final_designs"] = int(num_traj) * 10
    # Fixed 140-round schedule, with no confidence-dependent early exits or
    # adaptive extra rounds. Both engines must reach redesign on every trajectory.
    for stage, rounds in {"screen": 50, "refine": 25, "anneal": 45, "harden": 5, "mutate": 15}.items():
        raw_settings[f"{stage}_steps"] = rounds
    for stage in ("screen", "refine", "anneal", "harden", "mutate", "final"):
        raw_settings[f"min_plddt_{stage}"] = 0.0
        raw_settings[f"min_iptm_{stage}"] = 0.0
    raw_settings["autotune"] = False
    raw_settings["desperation"] = False
    raw_settings["compile_next_length"] = False
    raw_settings["betasheet_reopt_extra_refine_steps"] = 0
    raw_settings["betasheet_reopt_extra_anneal_steps"] = 0
    raw_settings["sequence_candidates"] = 2
    raw_settings["enough_passing_sequences"] = 3  # never stop after the first passing candidate
    # Validation otherwise stops an ensemble as soon as a confidence or geometric
    # filter fails. Keep these metrics (and the unbound-binder refold) enabled,
    # but make the PD-L1 filters non-rejecting for this throughput measurement.
    raw_settings["filters"] = {
        "Unbound_Binder_pLDDT": {"threshold": 0.0, "higher": True},
        "pTM": {"threshold": 0.0, "higher": True},
        "i_pTM": {"threshold": 0.0, "higher": True},
        "i_pAE": {"threshold": 1.0, "higher": False},
        "Backbone_Clashes": {"threshold": 1e9, "higher": False},
        "Interface_Residues": {"threshold": 0.0, "higher": True},
        "Binder_RMSD": {"threshold": 1e9, "higher": False},
    }
    raw_settings["relax_accepted_designs"] = False
    raw_settings["project_folder"] = str(out_dir)
    if binder_len is not None:
        raw_settings["binder_lengths"] = [int(binder_len), int(binder_len)]
    settings = cleaned_campaign_settings(load_settings(raw_settings))

    stage_timings: dict[str, list[float]] = {"redesign_val": []}
    orig_redesign = campaign.redesign_and_validate_binders

    def _timed_redesign(*args, **kwargs):
        t_r = time.perf_counter()
        res = orig_redesign(*args, **kwargs)
        stage_timings["redesign_val"].append(time.perf_counter() - t_r)
        return res

    t_start = time.perf_counter()
    if engine == "bc2_cuda":
        from bc2_cuda.cf_af2_predictor import shutdown_cf_af2_servers
        from bc2_cuda.cli import patch_bindcraft_cuda

        with patch_bindcraft_cuda(use_bf16=True, accelerate_design=True):
            patched_redesign = campaign.redesign_and_validate_binders

            def _timed_bc2_redesign(*args, **kwargs):
                t_r = time.perf_counter()
                res = patched_redesign(*args, **kwargs)
                stage_timings["redesign_val"].append(time.perf_counter() - t_r)
                return res

            campaign.redesign_and_validate_binders = _timed_bc2_redesign  # type: ignore[assignment]
            try:
                campaign.run_campaign(
                    settings,
                    str(out_dir),
                    af2_weights=str(AF2_WEIGHTS_DIR),
                    mpnn_weights=mpnn_dir,
                    key=jax.random.PRNGKey(int(seed)),
                    max_trajectories=int(num_traj),
                )
            finally:
                campaign.redesign_and_validate_binders = patched_redesign
                shutdown_cf_af2_servers()
    elif engine == "upstream":
        campaign.redesign_and_validate_binders = _timed_redesign  # type: ignore[assignment]
        try:
            campaign.run_campaign(
                settings,
                str(out_dir),
                af2_weights=str(AF2_WEIGHTS_DIR),
                mpnn_weights=mpnn_dir,
                key=jax.random.PRNGKey(int(seed)),
                max_trajectories=int(num_traj),
            )
        finally:
            campaign.redesign_and_validate_binders = orig_redesign
    else:
        raise ValueError(f"Unknown engine: {engine}")

    total_s = time.perf_counter() - t_start

    # Parse BindCraft2's campaign metrics CSV if present for per-trajectory timing and quality.
    csv_candidates = list(out_dir.rglob("*.csv"))
    accepted = 0
    best_iptm = 0.0
    best_plddt = 0.0
    for cpath in csv_candidates:
        try:
            text = cpath.read_text()
            lines = [ln for ln in text.splitlines() if ln.strip()]
            if len(lines) > 1 and "iptm" in lines[0].lower():
                hdr = [h.strip().lower() for h in lines[0].split(",")]
                iptm_i = next((i for i, h in enumerate(hdr) if h in ("average_iptm", "iptm", "i_ptm")), None)
                plddt_i = next((i for i, h in enumerate(hdr) if h in ("average_plddt", "plddt")), None)
                for row in lines[1:]:
                    cols = row.split(",")
                    accepted += 1
                    if iptm_i is not None and iptm_i < len(cols):
                        try:
                            best_iptm = max(best_iptm, float(cols[iptm_i]))
                        except ValueError:
                            pass
                    if plddt_i is not None and plddt_i < len(cols):
                        try:
                            best_plddt = max(best_plddt, float(cols[plddt_i]))
                        except ValueError:
                            pass
        except OSError:
            pass

    return {
        "engine": engine,
        "num_traj": num_traj,
        "total_s": total_s,
        "redesign_val_s": stage_timings["redesign_val"],
        "redesign_val_total_s": sum(stage_timings["redesign_val"]),
        "design_and_compile_s": total_s - sum(stage_timings["redesign_val"]),
        "traj_per_hr_total": 3600.0 * num_traj / max(total_s, 1e-6),
        "accepted_rows": accepted,
        "best_iptm": best_iptm,
        "best_plddt": best_plddt,
    }


def _run_isolated(engine: str, num_traj: int, seed: int, binder_len: int | None) -> dict:
    gpu_idx = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0"
    tmp_dir = Path(tempfile.mkdtemp(prefix=f"bc2_paired_{engine}_"))
    out_json = tmp_dir / "result.json"
    stop_evt = threading.Event()
    vram_out: list[float | None] = []
    poller = threading.Thread(target=_poll_gpu_vram_mib, args=(stop_evt, vram_out, gpu_idx), daemon=True)
    poller.start()
    try:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            f"--engine={engine}",
            f"--num-traj={num_traj}",
            f"--seed={seed}",
            f"--out-dir={tmp_dir / 'campaign'}",
            f"--out-json={out_json}",
        ]
        if binder_len is not None:
            cmd.append(f"--binder-len={binder_len}")
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
        if proc.returncode != 0 or not out_json.is_file():
            raise RuntimeError(f"Paired benchmark worker {engine} failed (rc={proc.returncode})")
        res = json.loads(out_json.read_text())
    finally:
        stop_evt.set()
        poller.join(timeout=3.0)
        shutil.rmtree(tmp_dir, ignore_errors=True)
    peak_mib = vram_out[0] if vram_out else None
    res["peak_vram_gib"] = None if peak_mib is None else peak_mib / 1024.0
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--engine", default="bc2_cuda")
    ap.add_argument("--num-traj", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--binder-len", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    if args.worker:
        assert args.out_dir is not None and args.out_json is not None
        res = _run_worker(args.engine, args.num_traj, args.seed, args.out_dir, args.binder_len)
        args.out_json.write_text(json.dumps(res, indent=2))
        return 0

    print(
        f"=== Paired 140-Round Campaign Benchmark (pdl1_denovo, num_traj={args.num_traj}, "
        f"seed={args.seed}, binder_len={args.binder_len or 'sampled [60,100]'}) ===",
        flush=True,
    )
    results = {}
    report = {
        "environment": _environment_metadata(),
        "parameters": {"num_traj": args.num_traj, "seed": args.seed, "binder_len": args.binder_len, "settings": str(SETTINGS_PATH.relative_to(REPO_ROOT))},
        "results": results,
    }

    def save_report() -> None:
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2) + "\n")

    save_report()
    for eng in ("upstream", "bc2_cuda"):
        print(f"\n--- Running {eng} ---", flush=True)
        res = _run_isolated(eng, args.num_traj, args.seed, args.binder_len)
        results[eng] = res
        save_report()
        print(
            f"  [{eng:8s}] total={res['total_s']:6.2f}s | design+compile={res['design_and_compile_s']:6.2f}s | "
            f"mpnn+refold={res['redesign_val_total_s']:5.2f}s ({[round(x, 2) for x in res['redesign_val_s']]}) | "
            f"peak_vram={format_gib(res['peak_vram_gib'])} | rate={res['traj_per_hr_total']:.1f} traj/hr",
            flush=True,
        )

    up = results["upstream"]
    cu = results["bc2_cuda"]
    tot_speedup = up["total_s"] / max(cu["total_s"], 1e-6)
    val_speedup = up["redesign_val_total_s"] / max(cu["redesign_val_total_s"], 1e-6)
    des_speedup = up["design_and_compile_s"] / max(cu["design_and_compile_s"], 1e-6)
    vram_delta = None if up["peak_vram_gib"] is None or cu["peak_vram_gib"] is None else up["peak_vram_gib"] - cu["peak_vram_gib"]
    report["speedups"] = {"total": tot_speedup, "design_and_compile": des_speedup, "mpnn_and_refold": val_speedup}
    report["peak_vram_delta_gib"] = vram_delta
    save_report()
    print(
        f"\n=== Paired Summary ===\n"
        f"  Total wall speedup     : {tot_speedup:.2f}x ({up['total_s']:.2f}s -> {cu['total_s']:.2f}s)\n"
        f"  Design+compile speedup : {des_speedup:.2f}x ({up['design_and_compile_s']:.2f}s -> {cu['design_and_compile_s']:.2f}s)\n"
        f"  MPNN+refold speedup    : {val_speedup:.2f}x ({up['redesign_val_total_s']:.2f}s -> {cu['redesign_val_total_s']:.2f}s)\n"
        f"  Peak GPU VRAM          : {format_gib(up['peak_vram_gib'])} -> {format_gib(cu['peak_vram_gib'])} (delta {format_gib(vram_delta)})\n",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
