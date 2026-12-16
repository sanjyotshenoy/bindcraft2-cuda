"""Benchmark suite for Pre-Packed Frozen BF16 Weights, Fused resAdd+LN, and Batched B-Trajectory Design.

Modes:
  --mode scaling   : Measures B=1..8 step time, ms/trajectory, speedup vs B=1, and peak VRAM at L=194 and L=384.
  --mode campaign  : Runs 4-trajectory 140-round pdl1_denovo campaigns at B=4 vs B=1 (measuring traj/hr,
                     accepted binders/hr, i_pTM/pLDDT/Binder_RMSD quality, and peak VRAM).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from bc2_cuda.runtime import configure_cuda_runtime, release_design_workspace

configure_cuda_runtime()

import jax
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_DIR = REPO_ROOT / "weights" / "alphafold"
PDL1_SETTINGS = REPO_ROOT / "third_party" / "BindCraft2" / "examples" / "pdl1_denovo.json"


class PeakVramMonitor:
    """Polls nvidia-smi in a background thread to record true process/GPU peak VRAM (GiB)."""

    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self.peak_mib = 0.0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip()
                if out:
                    val = max(float(line.strip()) for line in out.splitlines() if line.strip())
                    if val > self.peak_mib:
                        self.peak_mib = val
            except Exception:
                pass
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "PeakVramMonitor":
        self.peak_mib = 0.0
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)

    @property
    def peak_gib(self) -> float:
        return self.peak_mib / 1024.0


def _make_batch(B: int, binder_len: int):
    from bindcraft.protein_preparation import initialize_design_trajectory
    from bindcraft.settings import build_design_settings, read_settings

    raw = read_settings(str(PDL1_SETTINGS))
    raw["binder_lengths"] = [binder_len, binder_len]
    ds = build_design_settings(raw)
    base_key = jax.random.PRNGKey(42)
    states_list = []
    losses_ref = None
    shared_targets = None
    for b in range(B):
        k = jax.random.fold_in(base_key, b + 1)
        ps, _mcb, losses = initialize_design_trajectory(ds, k, shared_targets)
        if b == 0:
            losses_ref = losses
            s0 = next(iter(ps))
            tc = [c for c in ps[s0] if c.startswith("target")][0]
            shared_targets = {s0: ps[s0][tc]}
        states_list.append(ps)
    return ds, states_list, losses_ref


def run_scaling_benchmark(batch_sizes_194: list[int], batch_sizes_384: list[int], n_iters: int = 6) -> dict:
    from bc2_cuda.batched_design import BC2BatchedDesignModel

    model = BC2BatchedDesignModel(
        presets=("model_1_multimer_v3",),
        data_dir=str(WEIGHTS_DIR),
        key=jax.random.PRNGKey(0),
        num_recycle=1,
        use_bf16=True,
        dropout=False,
    )

    results: dict[str, list[dict]] = {}
    for label, binder_len, b_list in [
        ("L194", 64, batch_sizes_194),
        ("L384", 256, batch_sizes_384),
    ]:
        rows = []
        b1_ms_per_traj = None
        for B in b_list:
            release_design_workspace()
            _ds, states_list, losses = _make_batch(B=B, binder_len=binder_len)
            with PeakVramMonitor() as mon:
                # 3 warmup calls: call 0 compile+warm, call 1 capture whole graph, call 2 steady-state warm.
                t_c0 = time.perf_counter()
                for _ in range(3):
                    _, grads_b, losses_b = model.batched_sequence_gradients(
                        states_list, losses, model="model_1_multimer_v3", softmax_weight=0.5
                    )
                    jax.block_until_ready((losses_b, grads_b[0]["binder"]))
                warmup_s = time.perf_counter() - t_c0

                times_ms = []
                for _ in range(n_iters):
                    t0 = time.perf_counter()
                    _, grads_b, losses_b = model.batched_sequence_gradients(
                        states_list, losses, model="model_1_multimer_v3", softmax_weight=0.5
                    )
                    jax.block_until_ready((losses_b, grads_b[0]["binder"]))
                    times_ms.append((time.perf_counter() - t0) * 1000.0)

            med_step_ms = float(np.median(times_ms))
            ms_per_traj = med_step_ms / float(B)
            if b1_ms_per_traj is None:
                b1_ms_per_traj = ms_per_traj
            speedup = b1_ms_per_traj / ms_per_traj
            row = {
                "B": B,
                "binder_len": binder_len,
                "med_step_ms": round(med_step_ms, 2),
                "min_step_ms": round(float(np.min(times_ms)), 2),
                "ms_per_traj": round(ms_per_traj, 2),
                "throughput_speedup_vs_B1": round(speedup, 3),
                "traj_steps_per_sec": round(1000.0 / ms_per_traj, 3),
                "peak_vram_gib": round(mon.peak_gib, 2),
                "warmup_3calls_s": round(warmup_s, 2),
            }
            rows.append(row)
            print(
                f"[{label}] B={B}: step={row['med_step_ms']:.2f} ms | "
                f"per_traj={row['ms_per_traj']:.2f} ms ({row['throughput_speedup_vs_B1']:.2f}x vs B=1) | "
                f"peak_vram={row['peak_vram_gib']:.2f} GiB",
                flush=True,
            )
        results[label] = rows
    return results


def run_campaign_benchmark(batch_sizes: list[int], num_trajectories: int = 4, binder_len: int = 64) -> dict:
    from bindcraft.settings import read_settings
    from bc2_cuda.batched_design import run_batched_campaign

    base_settings = read_settings(str(PDL1_SETTINGS))
    base_settings["binder_lengths"] = [binder_len, binder_len]
    base_settings["max_trajectories"] = num_trajectories
    base_settings["number_of_final_designs"] = max(8, num_trajectories * 4)
    base_settings["save_design_frames"] = False
    base_settings["save_design_animations"] = False
    base_settings["save_loss_plots"] = False

    out = {}
    for B in batch_sizes:
        release_design_workspace()
        with tempfile.TemporaryDirectory(prefix=f"bc2_batched_b{B}_") as tmpdir:
            with PeakVramMonitor() as mon:
                summary = run_batched_campaign(
                    settings=dict(base_settings),
                    project_folder=tmpdir,
                    batch_size=B,
                    num_trajectories=num_trajectories,
                    af2_weights=str(WEIGHTS_DIR),
                    seed=42,
                    use_bf16=True,
                )
            summary["peak_vram_gib"] = round(mon.peak_gib, 2)
            # Summarize accepted design quality metrics.
            acc = summary["accepted_designs"]
            iptms = [float(r["i_pTM"]) for r in acc if "i_pTM" in r and r["i_pTM"] is not None]
            plddts = [float(r["pLDDT"]) for r in acc if "pLDDT" in r and r["pLDDT"] is not None]
            rmsds = [float(r["Binder_RMSD"]) for r in acc if "Binder_RMSD" in r and r["Binder_RMSD"] is not None]
            summary["quality"] = {
                "mean_i_pTM": round(float(np.mean(iptms)), 4) if iptms else None,
                "mean_pLDDT": round(float(np.mean(plddts)), 4) if plddts else None,
                "mean_Binder_RMSD": round(float(np.mean(rmsds)), 4) if rmsds else None,
            }
            out[f"B{B}"] = {k: v for k, v in summary.items() if k != "accepted_designs"}
            print(
                f"[Campaign B={B}, N={num_trajectories}] total={summary['total_wall_s']:.2f}s "
                f"(init={summary['init_s']:.2f}s, design={summary['design_s']:.2f}s, "
                f"mpnn+refold={summary['mpnn_refold_s']:.2f}s) | "
                f"traj/hr={summary['traj_per_hr']:.1f} | accepted={summary['accepted_count']} "
                f"({summary['accepted_per_hr']:.1f}/hr) | peak_vram={summary['peak_vram_gib']:.2f} GiB | "
                f"quality={summary['quality']}",
                flush=True,
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("scaling", "campaign", "both"), default="scaling")
    parser.add_argument("--batches-194", type=str, default="1,2,4,8")
    parser.add_argument("--batches-384", type=str, default="1,2,4")
    parser.add_argument("--campaign-batches", type=str, default="1,4")
    parser.add_argument("--num-traj", type=int, default=4)
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument("--out-json", type=str, default="")
    args = parser.parse_args()

    payload: dict = {}
    if args.mode in ("scaling", "both"):
        b194 = [int(x) for x in args.batches_194.split(",") if x.strip()]
        b384 = [int(x) for x in args.batches_384.split(",") if x.strip()]
        payload["scaling"] = run_scaling_benchmark(b194, b384, n_iters=args.iters)
    if args.mode in ("campaign", "both"):
        bc = [int(x) for x in args.campaign_batches.split(",") if x.strip()]
        payload["campaign"] = run_campaign_benchmark(bc, num_trajectories=args.num_traj)

    print("JSON_SUMMARY:" + json.dumps(payload, indent=2), flush=True)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
