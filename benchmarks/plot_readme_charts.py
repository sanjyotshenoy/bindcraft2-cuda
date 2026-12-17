"""Generate publication-grade benchmark charts for README.md (saved to docs/assets/).

Uses only verified benchmark numbers from this repository and saves clean,
light-card PNG figures (200 DPI) that render crisply in both GitHub Light and
GitHub Dark modes.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TMP_DIR = REPO_ROOT / "tmp"
TMP_DIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(TMP_DIR / "mplconfig"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

OUT_DIR = REPO_ROOT / "docs" / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Warm editorial palette matching docs/index.html
C_BG = "#FCFCFB"
C_PANEL = "#F6F5F0"
C_INK = "#111110"
C_MUTED = "#5C5A55"
C_GRID = "#E2E0D8"
C_REF = "#6B6963"
C_REF_LT = "#B4B1A8"
C_BLUE = "#2563EB"
C_TEAL = "#0D9488"
C_ORANGE = "#EA580C"
C_PURPLE = "#6D28D9"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.edgecolor": C_GRID,
    "axes.linewidth": 0.9,
    "axes.facecolor": C_BG,
    "figure.facecolor": C_BG,
    "savefig.facecolor": C_BG,
    "xtick.color": C_MUTED,
    "ytick.color": C_INK,
    "text.color": C_INK,
})


def _style_ax(ax, grid_axis: str = "x") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(C_GRID)
    ax.spines["bottom"].set_color(C_GRID)
    ax.grid(axis=grid_axis, color=C_GRID, linewidth=0.75, linestyle="--", alpha=0.85)
    ax.set_axisbelow(True)


def _badge(ax, x: float, y: float, text: str, color: str, ha: str = "left") -> None:
    ax.text(
        x,
        y,
        text,
        ha=ha,
        va="center",
        fontsize=8.3,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.26,rounding_size=0.35", facecolor=color, edgecolor="none"),
    )


def build_campaign_throughput() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(left=0.145, right=0.975, top=0.82, bottom=0.15, wspace=0.36)

    fig.suptitle(
        "End-to-End 140-Round Binder Design Throughput & Stage Breakdown",
        fontsize=13.2,
        fontweight="bold",
        x=0.02,
        ha="left",
        y=0.955,
    )
    fig.text(
        0.02,
        0.895,
        "Paired pdl1_denovo (L=194, 140 rounds + ProteinMPNN + AF2 refold, zero early exits) & IL-2R (457 aa) across 5 NVIDIA GPUs",
        fontsize=9.1,
        color=C_MUTED,
    )

    # Panel A: Throughput (traj/hr)
    labels = [
        "DGX Spark GB10\n(sm_121, B=1)",
        "A100 80 GB\n(sm_80, B=1)",
        "L40S 48 GB\n(sm_89, B=1)",
        "H200 NVL 141 GB\n(sm_90, B=1)",
        "H200 NVL 141 GB\n(sm_90, B=4 batched)",
    ]
    upstream = [6.9, 17.6, 21.0, 33.3, 33.3]
    bc2 = [13.0, 37.3, 42.6, 65.3, 74.1]
    speedups = ["1.89x", "2.12x", "2.03x", "1.96x", "2.23x"]
    colors = [C_BLUE, C_BLUE, C_BLUE, C_BLUE, C_TEAL]

    y = np.arange(len(labels))
    h = 0.34
    ax1.barh(y - h / 2, upstream, height=h, color=C_REF_LT, edgecolor="none", label="Upstream BindCraft2")
    ax1.barh(y + h / 2, bc2, height=h, color=colors, edgecolor="none", label="bc2-cuda (B=1 / B=4)")

    for i in range(len(labels)):
        ax1.text(upstream[i] + 1.0, y[i] - h / 2, f"{upstream[i]:.1f}", va="center", ha="left", fontsize=8.1, color=C_MUTED)
        ax1.text(bc2[i] + 1.0, y[i] + h / 2, f"{bc2[i]:.1f}", va="center", ha="left", fontsize=8.4, fontweight="bold", color=C_INK)
        _badge(ax1, bc2[i] + 8.6, y[i] + h / 2, speedups[i], C_TEAL if i == 4 else C_BLUE)

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.6)
    ax1.set_xlabel("Completed Trajectories / Hour  (higher is better)", fontsize=9.0, color=C_MUTED)
    ax1.set_title("A. Paired 140-Round Campaign Throughput", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax1.set_xlim(0, 96)
    _style_ax(ax1, "x")
    ax1.legend(loc="lower right", frameon=True, facecolor=C_BG, edgecolor=C_GRID, fontsize=8.2)

    # Panel B: Wall-time breakdown per trajectory (Design+Compile vs MPNN+Refold)
    b_labels = [
        "DGX Spark\nUpstream",
        "DGX Spark\nbc2-cuda",
        "L40S\nUpstream",
        "L40S\nbc2-cuda",
        "H200\nUpstream",
        "H200\nbc2-cuda B=4",
    ]
    # Per-trajectory seconds (design+compile, mpnn+refold)
    des = [422.5, 261.5, 123.35, 78.95, 77.60, 46.42]
    val = [97.9, 14.4, 48.18, 5.53, 30.59, 1.93]
    val_notes = ["", "6.80x val", "", "8.71x val", "", "15.9x val/traj"]

    yb = np.arange(len(b_labels))
    bar_colors_des = [C_REF, C_BLUE, C_REF, C_BLUE, C_REF, C_TEAL]
    bar_colors_val = [C_REF_LT, C_ORANGE, C_REF_LT, C_ORANGE, C_REF_LT, C_ORANGE]
    ax2.barh(yb, des, height=0.56, color=bar_colors_des, label="140 Design Rounds + Compile")
    ax2.barh(yb, val, left=des, height=0.56, color=bar_colors_val, label="ProteinMPNN + AF2 Refold")

    for i in range(len(b_labels)):
        tot = des[i] + val[i]
        txt = f"{tot:.1f} s"
        ax2.text(tot + 7, yb[i], txt, va="center", ha="left", fontsize=8.2, fontweight="bold" if i % 2 else "normal", color=C_INK if i % 2 else C_MUTED)
        if val_notes[i]:
            _badge(ax2, tot + 105, yb[i], val_notes[i], C_ORANGE)

    ax2.set_yticks(yb)
    ax2.set_yticklabels(b_labels, fontsize=8.4)
    ax2.invert_yaxis()
    ax2.set_xlabel("Wall Time per Trajectory (seconds, lower is better)", fontsize=9.0, color=C_MUTED)
    ax2.set_title("B. Per-Trajectory Stage Time Breakdown", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax2.set_xlim(0, 680)
    _style_ax(ax2, "x")
    ax2.legend(loc="lower right", frameon=True, facecolor=C_BG, edgecolor=C_GRID, fontsize=8.0)

    out = OUT_DIR / "campaign_throughput.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_scaling_and_vram() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.6))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.81, bottom=0.16, wspace=0.26)

    fig.suptitle(
        "Unchunked Single-Step Latency & Peak Memory Scaling (179 aa to 1,024 aa)",
        fontsize=13.2,
        fontweight="bold",
        x=0.02,
        ha="left",
        y=0.955,
    )
    fig.text(
        0.02,
        0.892,
        "Measured head-to-head on NVIDIA A100-SXM4 80 GB (model_1_multimer_v3, 1 recycle, subbatch_size=None) — Upstream OOMs at 1,024 aa",
        fontsize=9.0,
        color=C_MUTED,
    )

    lengths = ["179 aa\n(Small)", "457 aa\n(IL-2R)", "617 aa\n(Large)", "768 aa\n(XL)", "1,024 aa\n(XXL)"]
    x = np.arange(len(lengths))
    w = 0.25

    # Panel A: Step Latency (s)
    up_s = [0.587, 5.109, 9.023, 13.862, 0.0]
    def_s = [0.425, 2.634, 4.983, 8.261, 21.58]
    rem_s = [0.631, 3.604, 6.695, 10.980, 22.40]

    ax1.bar(x[:4] - w, up_s[:4], width=w, color=C_REF_LT, label="Upstream BindCraft2")
    # OOM hatched bar at 1,024 aa
    ax1.bar(x[4] - w, 25.0, width=w, facecolor="#FEE2E2", edgecolor=C_ORANGE, hatch="///", linewidth=1.2)
    ax1.text(x[4] - w, 12.5, "OOM", ha="center", va="center", fontsize=8.5, fontweight="bold", color=C_ORANGE, rotation=90)

    ax1.bar(x, def_s, width=w, color=C_BLUE, label="bc2-cuda Default")
    ax1.bar(x + w, rem_s, width=w, color=C_TEAL, label="bc2-cuda Remat")

    sp_labels = ["1.38x", "1.94x", "1.81x", "1.68x", "Fits!"]
    for i in range(4):
        up_lbl = f"{up_s[i]:.2f}" if up_s[i] < 10 else f"{up_s[i]:.1f}"
        def_lbl = f"{def_s[i]:.2f}"
        ax1.text(x[i] - w - 0.02, up_s[i] + 0.35, up_lbl, ha="center", va="bottom", fontsize=7.2, color=C_MUTED)
        ax1.text(x[i], def_s[i] + 0.35, def_lbl, ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_BLUE)
        _badge(ax1, x[i], max(up_s[i], rem_s[i]) + 2.4, sp_labels[i], C_BLUE, ha="center")
    ax1.text(x[4], def_s[4] + 0.35, "21.6", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_BLUE)
    ax1.text(x[4] + w + 0.02, rem_s[4] + 0.35, "22.4", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=C_TEAL)

    ax1.set_xticks(x)
    ax1.set_xticklabels(lengths, fontsize=8.6)
    ax1.set_ylabel("Warm Step Latency (seconds, lower is better)", fontsize=9.0, color=C_MUTED)
    ax1.set_title("A. Unchunked Forward + Backward Step Time", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax1.set_ylim(0, 27.5)
    _style_ax(ax1, "y")
    ax1.legend(loc="upper left", frameon=True, facecolor=C_BG, edgecolor=C_GRID, fontsize=8.1)

    # Panel B: Peak Active Memory (GiB)
    up_mem = [1.62, 9.76, 18.68, 28.91, 60.8]
    rem_mem = [1.06, 5.41, 9.74, 14.70, 25.95]
    rem_nvml = [2.25, 7.06, 11.61, 17.36, 29.86]
    w2 = 0.28

    ax2.bar(x[:4] - w2, up_mem[:4], width=w2, color=C_REF_LT, label="Upstream JAX Allocator")
    ax2.bar(x[4] - w2, up_mem[4], width=w2, facecolor="#FEE2E2", edgecolor=C_ORANGE, hatch="///", linewidth=1.2, label="Upstream OOM Crash")
    ax2.text(x[4] - w2, up_mem[4] + 1.1, "60.8 GiB\nOOM", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_ORANGE)

    ax2.bar(x, rem_mem, width=w2, color=C_TEAL, label="bc2-cuda Remat (ws+JAX)")
    ax2.bar(x + w2, rem_nvml, width=w2, color=C_PURPLE, alpha=0.82, label="bc2-cuda Remat (NVML total)")

    for i in range(5):
        if i < 4:
            ax2.text(x[i] - w2, up_mem[i] + 0.8, f"{up_mem[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color=C_MUTED)
        ax2.text(x[i], rem_mem[i] + 0.8, f"{rem_mem[i]:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=C_TEAL)
        ax2.text(x[i] + w2, rem_nvml[i] + 0.8, f"{rem_nvml[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color=C_PURPLE)

    ax2.axhline(40.0, color=C_ORANGE, linestyle="--", linewidth=1.35)
    ax2.text(-0.38, 41.3, "40 GB GPU Envelope (1,024 aa fits at 29.9 GiB NVML)", fontsize=7.9, fontweight="bold", color=C_ORANGE)

    ax2.set_xticks(x)
    ax2.set_xticklabels(lengths, fontsize=8.6)
    ax2.set_ylabel("Peak GPU Memory (GiB, lower is better)", fontsize=9.0, color=C_MUTED)
    ax2.set_title("B. Unchunked Peak Memory Footprint", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax2.set_ylim(0, 71)
    _style_ax(ax2, "y")
    ax2.legend(loc="upper left", frameon=True, facecolor=C_BG, edgecolor=C_GRID, fontsize=7.8)

    out = OUT_DIR / "scaling_and_vram.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_batching_and_keepbytes() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.5))
    fig.subplots_adjust(left=0.08, right=0.955, top=0.81, bottom=0.16, wspace=0.31)

    fig.suptitle(
        "Hopper & Blackwell Lossless Scaling: True Batched B=1..8 & Dynamic VRAM keepBytes",
        fontsize=13.2,
        fontweight="bold",
        x=0.02,
        ha="left",
        y=0.955,
    )
    fig.text(
        0.02,
        0.892,
        "NVIDIA H200 NVL (141 GB) — Zero accuracy loss (B=4 symmetry 0.000e+00; dynamic keepBytes |dLoss|=0.00e+00, cos=0.99994)",
        fontsize=9.0,
        color=C_MUTED,
    )

    # Panel A: Batched B=1..8 on H200 (L=194)
    b_labels = ["JAX\nB=1", "bc2-cuda\nB=1", "bc2-cuda\nB=2", "bc2-cuda\nB=4", "bc2-cuda\nB=8"]
    ms_per_traj = [406.3, 237.7, 219.8, 206.0, 200.2]
    vram_b = [None, 6.93, 8.78, 13.85, 22.62]
    b_colors = [C_REF_LT, C_BLUE, C_TEAL, C_TEAL, C_TEAL]
    xb = np.arange(len(b_labels))

    ax1.bar(xb, ms_per_traj, width=0.56, color=b_colors)
    for i, val in enumerate(ms_per_traj):
        sp = ms_per_traj[0] / val
        ax1.text(xb[i], val + 8, f"{val:.1f} ms", ha="center", va="bottom", fontsize=8.2, fontweight="bold" if i > 0 else "normal", color=C_INK if i > 0 else C_MUTED)
        if i > 0:
            _badge(ax1, xb[i], val - 38, f"{sp:.2f}x", "#0F172A", ha="center")
        if vram_b[i] is not None:
            ax1.text(xb[i], 14, f"{vram_b[i]:.1f} GiB", ha="center", va="bottom", fontsize=7.4, color="white", fontweight="bold")

    ax1.set_xticks(xb)
    ax1.set_xticklabels(b_labels, fontsize=8.6)
    ax1.set_ylabel("Amortized Step Time (ms / traj, lower is better)", fontsize=8.9, color=C_MUTED)
    ax1.set_title("A. Batched Evoformer Scaling (L=194, H200 NVL)", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax1.set_ylim(0, 470)
    _style_ax(ax1, "y")

    # Panel B: Dynamic keepBytes sweep on IL-2R (457 aa, dropout=True, whole-graph)
    caps = ["0 GiB\n(no keep)", "4 GiB\n(legacy)", "12 GiB\ncap", "32 GiB\ncap", "Dynamic\n(64 GiB cap)"]
    lat_ms = [1753.6, 1689.8, 1639.4, 1603.0, 1534.9]
    kept_blks = [0, 0, 2, 9, 21]
    nvml_k = [14.2, 17.6, 24.4, 40.1, 67.1]
    xk = np.arange(len(caps))

    ax2.plot(xk, lat_ms, marker="o", markersize=7.5, linewidth=2.4, color=C_BLUE, label="Warm step latency (ms)")
    ax2.fill_between(xk, lat_ms, 1450, color=C_BLUE, alpha=0.08)
    for i, (m, kb, nv) in enumerate(zip(lat_ms, kept_blks, nvml_k)):
        ax2.text(xk[i], m + 16, f"{m:.0f} ms", ha="center", va="bottom", fontsize=8.1, fontweight="bold" if i == 4 else "normal", color=C_INK)
        ax2.text(xk[i], m - 26, f"{kb}/48 kept\n({nv:.0f} GiB)", ha="center", va="top", fontsize=7.2, color=C_MUTED)

    _badge(ax2, 3.65, 1735, "+14.2% vs 0 GiB\n+10.1% vs 4 GiB", C_TEAL, ha="center")
    ax2.set_xticks(xk)
    ax2.set_xticklabels(caps, fontsize=8.4)
    ax2.set_ylabel("Warm Step Latency (ms, lower is better)", fontsize=8.9, color=C_MUTED)
    ax2.set_title("B. Dynamic keepBytes Sweep (IL-2R 457 aa, dropout=True)", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax2.set_ylim(1450, 1820)
    _style_ax(ax2, "y")

    out = OUT_DIR / "batching_and_keepbytes.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_refold_and_compile() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6), gridspec_kw={"width_ratios": [1.12, 1.0]})
    fig.subplots_adjust(left=0.165, right=0.975, top=0.81, bottom=0.16, wspace=0.28)

    fig.suptitle(
        "Validation Pipeline Speedup (cf-af2 + vmap MPNN) & Cold Compilation Elimination",
        fontsize=13.2,
        fontweight="bold",
        x=0.02,
        ha="left",
        y=0.955,
    )
    fig.text(
        0.02,
        0.892,
        "Persistent cf-af2 FP16 achieves 0.017–0.108 A CA RMSD parity; native XLA FFI removes 100% of Evoformer XLA graph compilation",
        fontsize=9.0,
        color=C_MUTED,
    )

    # Panel A: Refold + MPNN speedup factors (log-friendly / clean horizontal bars)
    stages = [
        "Refold L=194\n(cf-af2 FP16 vs JAX)",
        "Refold L=384\n(cf-af2 FP16 vs JAX)",
        "Refold L=194\n(cf-af2 vs _core BF16)",
        "MPNN+Refold\n(DGX Spark GB10)",
        "MPNN+Refold\n(L40S 48 GB)",
        "ProteinMPNN vmap\n(DGX Spark, 3 cand.)",
        "ProteinMPNN vmap\n(L40S, bit-exact)",
    ]
    factors = [3.35, 3.85, 4.39, 6.80, 8.71, 21.3, 27.4]
    raw_lbl = [
        "559 -> 167 ms",
        "2,932 -> 762 ms",
        "733 -> 167 ms",
        "97.9 -> 14.4 s",
        "96.4 -> 11.1 s",
        "3,330 -> 156 ms",
        "3,548 -> 130 ms",
    ]
    f_colors = [C_BLUE, C_BLUE, C_BLUE, C_TEAL, C_TEAL, C_ORANGE, C_ORANGE]
    ys = np.arange(len(stages))
    ax1.barh(ys, factors, height=0.58, color=f_colors)
    for i, (fac, note) in enumerate(zip(factors, raw_lbl)):
        ax1.text(fac + 0.45, ys[i], f"{fac:.2f}x  ({note})" if fac < 10 else f"{fac:.1f}x  ({note})", va="center", ha="left", fontsize=8.0, fontweight="bold", color=C_INK)

    ax1.set_yticks(ys)
    ax1.set_yticklabels(stages, fontsize=8.1)
    ax1.invert_yaxis()
    ax1.set_xlabel("Measured Speedup Multiplier (higher is better)", fontsize=8.9, color=C_MUTED)
    ax1.set_title("A. Refolding & ProteinMPNN Validation Speedups", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax1.set_xlim(0, 39.5)
    _style_ax(ax1, "x")

    # Panel B: Cold Compile Time (s)
    c_labels = [
        "DGX Spark\n179 aa",
        "DGX Spark\n457 aa",
        "A100 80GB\n457 aa",
        "A100 80GB\n512 aa",
        "A100 80GB\n768 aa",
    ]
    up_cmp = [43.41, 46.90, 70.0, 98.66, 120.3]
    bc_cmp = [7.03, 7.61, 10.3, 5.33, 11.3]
    xc = np.arange(len(c_labels))
    wc = 0.34

    ax2.bar(xc - wc / 2, up_cmp, width=wc, color=C_REF_LT, label="Upstream JAX/XLA Compile")
    ax2.bar(xc + wc / 2, bc_cmp, width=wc, color=C_BLUE, label="bc2-cuda Native Compile")
    for i in range(len(c_labels)):
        ax2.text(xc[i] - wc / 2, up_cmp[i] + 2.0, f"{up_cmp[i]:.1f}s", ha="center", va="bottom", fontsize=7.6, color=C_MUTED)
        ax2.text(xc[i] + wc / 2, bc_cmp[i] + 2.0, f"{bc_cmp[i]:.1f}s", ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=C_BLUE)
        _badge(ax2, xc[i], up_cmp[i] + 13.5, f"{up_cmp[i]/bc_cmp[i]:.1f}x", C_TEAL, ha="center")

    ax2.set_xticks(xc)
    ax2.set_xticklabels(c_labels, fontsize=8.4)
    ax2.set_ylabel("Cold Compile Time (seconds, lower is better)", fontsize=8.9, color=C_MUTED)
    ax2.set_title("B. Cold Compilation Elimination (6.2x–18.5x Faster)", fontsize=10.2, fontweight="bold", loc="left", pad=8)
    ax2.set_ylim(0, 146)
    _style_ax(ax2, "y")
    ax2.legend(loc="upper left", frameon=True, facecolor=C_BG, edgecolor=C_GRID, fontsize=8.1)

    out = OUT_DIR / "refold_and_compile.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def build_twitter_headliner() -> Path:
    """16:9 (1600x900) high-impact social/X headliner card."""
    fig = plt.figure(figsize=(16.0, 9.0), dpi=100)
    fig.patch.set_facecolor(C_BG)

    # Top accent bar
    top_bar = fig.add_axes([0.0, 0.985, 1.0, 0.015])
    top_bar.set_facecolor(C_BLUE)
    top_bar.axis("off")

    # Header text
    fig.text(
        0.032,
        0.935,
        "bindcraft2-cuda: Native C++/CUDA Acceleration for BindCraft2",
        fontsize=24.5,
        fontweight="bold",
        color=C_INK,
        ha="left",
        va="center",
    )
    fig.text(
        0.032,
        0.888,
        "Drop-in · Lossless FP32-residual gradients · Zero-copy XLA FFI · Whole-step CUDA Graphs (dropout=True) · 5 NVIDIA GPUs incl. DGX Spark",
        fontsize=12.4,
        color=C_MUTED,
        ha="left",
        va="center",
    )

    # 4 KPI Cards across top
    kpis = [
        ("2.23x", "End-to-End Throughput", "74.1 vs 33.3 traj/hr (H200 B=4)", C_TEAL),
        ("8.71x", "MPNN + Refold Stage", "cf-af2 FP16 + vmap ProteinMPNN", C_BLUE),
        ("-60%", "Unchunked Peak VRAM", "1,024 aa fits on 40 GB (29.9 GiB)", C_PURPLE),
        ("18.5x", "Faster Cold Compile", "5.3 s vs 98.7 s at L=512", C_ORANGE),
    ]
    kx0 = 0.032
    kw = 0.220
    kgap = 0.0185
    for idx, (val, title, sub, col) in enumerate(kpis):
        x = kx0 + idx * (kw + kgap)
        axk = fig.add_axes([x, 0.728, kw, 0.125])
        axk.set_xlim(0, 1)
        axk.set_ylim(0, 1)
        axk.axis("off")
        axk.add_patch(
            FancyBboxPatch(
                (0.01, 0.04),
                0.98,
                0.92,
                boxstyle="round,pad=0.01,rounding_size=0.08",
                facecolor=C_PANEL,
                edgecolor=C_GRID,
                linewidth=1.3,
            )
        )
        axk.add_patch(
            FancyBboxPatch(
                (0.01, 0.87),
                0.98,
                0.09,
                boxstyle="round,pad=0.0,rounding_size=0.04",
                facecolor=col,
                edgecolor="none",
            )
        )
        axk.text(0.07, 0.62, val, fontsize=25.0, fontweight="bold", color=col, va="center", ha="left")
        axk.text(0.07, 0.34, title, fontsize=11.0, fontweight="bold", color=C_INK, va="center", ha="left")
        axk.text(0.07, 0.14, sub, fontsize=9.2, color=C_MUTED, va="center", ha="left")

    # Panel A (Left): End-to-End 140-Round Campaign Throughput across 5 GPUs
    ax1 = fig.add_axes([0.155, 0.185, 0.365, 0.475])
    labels = [
        "DGX Spark GB10\n(sm_121 · B=1)",
        "A100 80 GB\n(sm_80 · B=1)",
        "L40S 48 GB\n(sm_89 · B=1)",
        "H200 NVL 141 GB\n(sm_90 · B=1)",
        "H200 NVL 141 GB\n(sm_90 · B=4)",
    ]
    upstream = [6.9, 17.6, 21.0, 33.3, 33.3]
    bc2 = [13.0, 37.3, 42.6, 65.3, 74.1]
    speedups = ["1.89x", "2.12x", "2.03x", "1.96x", "2.23x"]
    bar_cols = [C_BLUE, C_BLUE, C_BLUE, C_BLUE, C_TEAL]

    y = np.arange(len(labels))
    h = 0.35
    ax1.barh(y - h / 2, upstream, height=h, color=C_REF_LT, label="Upstream BindCraft2")
    ax1.barh(y + h / 2, bc2, height=h, color=bar_cols, label="bc2-cuda (B=1 / B=4)")

    for i in range(len(labels)):
        ax1.text(upstream[i] + 1.2, y[i] - h / 2, f"{upstream[i]:.1f}", va="center", ha="left", fontsize=9.8, color=C_MUTED)
        ax1.text(bc2[i] + 1.2, y[i] + h / 2, f"{bc2[i]:.1f}", va="center", ha="left", fontsize=10.4, fontweight="bold", color=C_INK)
        ax1.text(
            bc2[i] + 11.5,
            y[i] + h / 2,
            speedups[i],
            ha="left",
            va="center",
            fontsize=9.8,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.35", facecolor=C_TEAL if i == 4 else C_BLUE, edgecolor="none"),
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=10.5, fontweight="bold")
    ax1.set_xlabel("Completed Trajectories / Hour  (paired 140-round pdl1_denovo, higher is better)", fontsize=10.0, color=C_MUTED, labelpad=8)
    ax1.set_title("A. End-to-End 140-Round Campaign Throughput", fontsize=13.5, fontweight="bold", loc="left", pad=12)
    ax1.set_xlim(0, 99)
    _style_ax(ax1, "x")
    ax1.legend(loc="lower right", frameon=True, facecolor=C_BG, edgecolor=C_GRID, fontsize=9.8)

    # Small note under Panel A for IL-2R
    fig.text(
        0.032,
        0.092,
        "IL-2R (457 aa, 140r):  RTX PRO 6000 2.14x (311s vs 666s)  ·  A100 1.85x (492s vs 912s)  ·  DGX Spark step 2.39x (11.5s vs 27.4s)",
        fontsize=9.6,
        fontweight="bold",
        color=C_INK,
    )

    # Panel B (Right): Unchunked Peak Active Memory & Capacity (179 aa -> 1,024 aa)
    ax2 = fig.add_axes([0.590, 0.185, 0.378, 0.475])
    sz = ["179 aa\nSmall", "457 aa\nIL-2R", "617 aa\nLarge", "768 aa\nXL", "1,024 aa\nXXL"]
    x2 = np.arange(len(sz))
    w2 = 0.36
    up_mem = [1.62, 9.76, 18.68, 28.91, 60.8]
    rem_mem = [1.06, 5.41, 9.74, 14.70, 25.95]
    drops = ["-35%", "-45%", "-48%", "-49%", "Fits 40 GB"]

    ax2.bar(x2[:4] - w2 / 2, up_mem[:4], width=w2, color=C_REF_LT, label="Upstream BindCraft2 (JAX)")
    ax2.bar(x2[4] - w2 / 2, up_mem[4], width=w2, facecolor="#FEE2E2", edgecolor=C_ORANGE, hatch="///", linewidth=1.5, label="Upstream OOM Crash")
    ax2.bar(x2 + w2 / 2, rem_mem, width=w2, color=C_TEAL, label="bc2-cuda Remat (ws+JAX)")

    for i in range(4):
        ax2.text(x2[i] - w2 / 2, up_mem[i] + 1.0, f"{up_mem[i]:.1f}", ha="center", va="bottom", fontsize=9.2, color=C_MUTED)
        ax2.text(x2[i] + w2 / 2, rem_mem[i] + 1.0, f"{rem_mem[i]:.1f}", ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=C_TEAL)
        ax2.text(
            x2[i],
            up_mem[i] + 6.2,
            drops[i],
            ha="center",
            va="center",
            fontsize=8.8,
            fontweight="bold",
            color="white",
            bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.35", facecolor=C_TEAL, edgecolor="none"),
        )

    ax2.text(x2[4] - w2 / 2, up_mem[4] + 1.4, "60.8 GiB\nOOM", ha="center", va="bottom", fontsize=9.4, fontweight="bold", color=C_ORANGE)
    ax2.text(x2[4] + w2 / 2 + 0.03, rem_mem[4] + 1.2, "25.9", ha="center", va="bottom", fontsize=9.8, fontweight="bold", color=C_TEAL)
    ax2.text(
        x2[4] + w2 / 2 + 0.06,
        rem_mem[4] + 8.8,
        "Fits 40 GB",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="white",
        bbox=dict(boxstyle="round,pad=0.25,rounding_size=0.35", facecolor=C_PURPLE, edgecolor="none"),
    )

    ax2.axhline(40.0, color=C_ORANGE, linestyle="--", linewidth=1.6)
    ax2.text(-0.42, 41.6, "40 GB GPU VRAM Envelope  (1,024 aa NVML peak: 29.9 GiB)", fontsize=9.5, fontweight="bold", color=C_ORANGE)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(sz, fontsize=10.3, fontweight="bold")
    ax2.set_ylabel("Peak Active GPU Memory (GiB, lower is better)", fontsize=10.0, color=C_MUTED)
    ax2.set_title("B. Unchunked Memory & Capacity (A100 80 GB)", fontsize=13.5, fontweight="bold", loc="left", pad=12)
    ax2.set_ylim(0, 72)
    _style_ax(ax2, "y")
    ax2.legend(loc="upper left", frameon=True, facecolor=C_BG, edgecolor=C_GRID, fontsize=9.5)

    # Footer strip
    foot = fig.add_axes([0.0, 0.0, 1.0, 0.062])
    foot.set_facecolor(C_PANEL)
    foot.axis("off")
    foot.axhline(1.0, color=C_GRID, linewidth=1.2)
    foot.text(
        0.032,
        0.50,
        "github.com/sanjyotshenoy/bindcraft2-cuda   ·   sanjyotshenoy.github.io/bindcraft2-cuda",
        fontsize=10.6,
        fontweight="bold",
        color=C_BLUE,
        va="center",
        ha="left",
    )
    foot.text(
        0.968,
        0.50,
        "Built on PacesaLab/BindCraft2 & sokrypton/colabfold-cuda  ·  FP32 dropout graph parity cos = 1.00000000",
        fontsize=9.6,
        color=C_MUTED,
        va="center",
        ha="right",
    )

    out = OUT_DIR / "twitter_headliner.png"
    fig.savefig(out, dpi=150)  # 2400x1350 ultra-crisp 16:9 for X/Twitter
    plt.close(fig)
    return out


def build_v03_rtx6k_comparison() -> Path:
    """Two-panel v0.3.0 RTX PRO 6000 Blackwell (96 GB, CUDA 13) 4-row campaign comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.1), gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(left=0.175, right=0.975, top=0.80, bottom=0.16, wspace=0.30)

    fig.suptitle(
        "v0.3.0 Lossless Optimization Leap on RTX PRO 6000 Blackwell (96 GB · CUDA 13)",
        fontsize=13.2,
        fontweight="bold",
        x=0.02,
        ha="left",
        y=0.955,
    )
    fig.text(
        0.02,
        0.892,
        "Paired 140-round end-to-end campaigns (empty cache, zero early exits, seed 42, lossless FP32 residuals) — v0.2.0 vs v0.3.0 vs TurboCraft2 v1.1.1",
        fontsize=9.0,
        color=C_MUTED,
    )

    rows = [
        "IL-2R Fixed\n(457 aa · 2t · sc=2)",
        "PD-L1 Varlen\n([60,100] · 4t · sc=2)",
        "PD-L1 Fixed 4t\n(179 aa · sc=2 · B=4)",
        "PD-L1 Fixed 4t\n(179 aa · sc=2 · B=1)",
        "PD-L1 Fixed\n(179 aa · 3t · sc=10)",
    ]
    v02_wall = [592.7, 382.3, 275.3, 275.3, 213.4]
    tc2_wall = [423.9, 220.2, 159.0, 159.0, 145.6]
    v03_wall = [445.5, 238.0, 157.9, 145.3, 127.7]
    speedups = ["1.33x", "1.61x", "1.74x", "1.90x", "1.67x"]

    y = np.arange(len(rows))
    h = 0.26
    ax1.barh(y - h, v02_wall, height=h, color=C_REF_LT, label="bc2-cuda v0.2.0")
    ax1.barh(y, tc2_wall, height=h, color=C_ORANGE, alpha=0.82, label="TurboCraft2 v1.1.1 (BF16 res)")
    ax1.barh(y + h, v03_wall, height=h, color=C_TEAL, label="bc2-cuda v0.3.0 (FP32 res)")

    for i in range(len(rows)):
        ax1.text(v02_wall[i] + 7, y[i] - h, f"{v02_wall[i]:.1f}s", va="center", ha="left", fontsize=7.9, color=C_MUTED)
        ax1.text(tc2_wall[i] + 7, y[i], f"{tc2_wall[i]:.1f}s", va="center", ha="left", fontsize=7.9, color=C_ORANGE)
        ax1.text(v03_wall[i] + 7, y[i] + h, f"{v03_wall[i]:.1f}s", va="center", ha="left", fontsize=8.3, fontweight="bold", color=C_INK)
        _badge(ax1, max(v02_wall[i], tc2_wall[i], v03_wall[i]) + 62, y[i] + h, f"{speedups[i]} vs v0.2", C_TEAL)

    ax1.set_yticks(y)
    ax1.set_yticklabels(rows, fontsize=8.5, fontweight="bold")
    ax1.set_xlabel("Total Campaign Wall Time (seconds, lower is better)", fontsize=9.0, color=C_MUTED)
    ax1.set_title("A. Total Wall Time (Cold Compile + All Trajectories + Refold)", fontsize=10.3, fontweight="bold", loc="left", pad=10)
    ax1.set_xlim(0, 790)
    _style_ax(ax1, "x")
    ax1.legend(loc="upper right", frameon=True, facecolor=C_BG, edgecolor=C_GRID, fontsize=8.2)

    # Panel B: Peak NVML VRAM reduction (v0.2.0 -> v0.3.0)
    v02_vram = [69.89, 36.99, 61.63, 61.63, 28.28]
    v03_vram = [33.11, 13.68, 17.98, 12.38, 12.38]
    drops = ["-53%", "-63%", "-71%", "-80%", "-56%"]

    h2 = 0.34
    ax2.barh(y - h2 / 2, v02_vram, height=h2, color=C_REF_LT, label="bc2-cuda v0.2.0")
    ax2.barh(y + h2 / 2, v03_vram, height=h2, color=C_BLUE, label="bc2-cuda v0.3.0")

    for i in range(len(rows)):
        ax2.text(v02_vram[i] + 1.0, y[i] - h2 / 2, f"{v02_vram[i]:.1f}", va="center", ha="left", fontsize=8.0, color=C_MUTED)
        ax2.text(v03_vram[i] + 1.0, y[i] + h2 / 2, f"{v03_vram[i]:.1f} GiB", va="center", ha="left", fontsize=8.2, fontweight="bold", color=C_INK)
        _badge(ax2, max(v02_vram[i], v03_vram[i]) + 10.5, y[i] + h2 / 2, drops[i], C_PURPLE)

    ax2.set_yticks(y)
    ax2.set_yticklabels([""] * len(rows))
    ax2.set_xlabel("Peak NVML GPU Memory (GiB, lower is better)", fontsize=9.0, color=C_MUTED)
    ax2.set_title("B. Peak Campaign VRAM Reduction (v0.2.0 -> v0.3.0)", fontsize=10.3, fontweight="bold", loc="left", pad=10)
    ax2.set_xlim(0, 96)
    _style_ax(ax2, "x")
    ax2.legend(loc="upper right", frameon=True, facecolor=C_BG, edgecolor=C_GRID, fontsize=8.2)

    out = OUT_DIR / "v03_rtx6k_comparison.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def main() -> None:
    paths = [
        build_campaign_throughput(),
        build_scaling_and_vram(),
        build_batching_and_keepbytes(),
        build_refold_and_compile(),
        build_v03_rtx6k_comparison(),
        build_twitter_headliner(),
    ]
    for p in paths:
        print(f"Wrote {p.relative_to(REPO_ROOT)} ({p.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    main()
