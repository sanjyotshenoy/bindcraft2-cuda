# `bindcraft2-cuda` (`bc2-cuda`)

**[Interactive Benchmark & Technical Report Page](https://sanjyotshenoy.github.io/bindcraft2-cuda/)** · **[CUDA Engine Fork (`feat/af2-multimer-grad`)](https://github.com/sanjyotshenoy/colabfold-cuda/tree/feat/af2-multimer-grad)**

Native C++/CUDA AlphaFold 2 acceleration for [BindCraft2](https://github.com/PacesaLab/BindCraft2) built on [`colabfold-cuda`](https://github.com/sokrypton/colabfold-cuda) via `nanobind` and zero-copy XLA FFI on JAX's CUDA stream.

`bc2-cuda` is a **drop-in, mathematically lossless** accelerator for BindCraft2 binder hallucination, ProteinMPNN sequence redesign, and multimer/monomer refolding across NVIDIA Ampere (`sm_80`), Ada (`sm_89`), Hopper (`sm_90`), Blackwell (`sm_120`), and Grace-Blackwell DGX Spark (`aarch64` / `sm_121`).

![End-to-End 140-Round Binder Design Throughput & Stage Breakdown](docs/assets/campaign_throughput.png)

---

## Architecture Overview

```mermaid
flowchart LR
    A["BindCraft2 JAX Controller<br/>Losses · Kabsch · Adam · B=1..8 logits"] --> B["Zero-Copy XLA FFI & Whole CUDA Graphs<br/>0 MB D2H · 56x less dispatch · device dropSeed"]
    B --> C["Native C++/CUDA AF2 Trunk<br/>48-blk Evoformer + SM · Pre-packed BF16<br/>Fused resAdd+LN · Factored OPM · Submodule Remat"]
    C --> D["FastProteinMPNN (vmap)<br/>19–27x faster · Bit-exact sequences"]
    D --> E["Resident cf-af2 Refold Server<br/>Persistent FP16/FP8 · 3.6–4.4x faster"]
```

---

## Key Capabilities

- **Zero-Copy Native Differentiable Design Trunk (`BC2DesignModel`):** Replaces JAX/XLA's AlphaFold 2 forward + frozen-weight backward pass inside `@jax.custom_vjp` with native C++/CUDA kernels on JAX's stream (`0.000 MB` D2H transfer), using a 3-stage model/dropout-independent XLA decomposition (`feat_fwd`, native FFI trunk, `loss_vjp` + `feat_bwd`) and `CompiledModelCache(64)` to cut cold compile time **10–18×** while keeping BindCraft2's custom losses, optimizers, and schedules untouched.
- **Whole-Step CUDA Graph Capture (including `dropout=True`) & Graph Persistence:** Captures the entire forward and backward design step into per-`(model_id, shape, flags, cueq_mode)` `cudaGraphExec_t` pairs using fixed-address staging buffers and device-side dynamic `dropSeedPtr` (eliminating ~20,000 per-step kernel launches; FP32 deterministic parity `cos = 1.00000000`, `|Δloss| = 0.00e+00`), while `BC2_RELEASE_DESIGN_ON_VAL=auto` preserves captured graphs across trajectories whenever GPU free memory is comfortable (`>= 6 GiB`).
- **Lossless Fused Pure-CUDA Kernels & Native CUDA 13 Blackwell TMA:** Pre-packs frozen Evoformer BF16 weights via a single-slab 16B-aligned upload (`BC2_CACHE_BF16_WEIGHTS=1`), fuses residual-add + LayerNorm + pair-bias projection + counter-hash dropout (`resAddLnFwdPairBias128K`, `resSwapAddLnFwdRegK`, `dropoutBf8K`), fuses `triCenter` LayerNorm (`triCenterLnFwdBf128K`/`Bwd`), fuses `cuBLASLt` bias+residual epilogues (`ltLinearTry`), uses frozen-only `sh=0` backward kernels (`lnBwdRegK<false>`, `gateBwdLdDiBf8K<false>`, `outGateBwdLdBf8K<false>`, `mergeGateBwdLdBfK<false>`) and 32×-fewer-FLOP factored OPM (`BC2_FACTORED_OPM=1`), and unlocks native Blackwell `sm_120` TMA `nvjet_sm120` Tensor Core GEMMs on CUDA 13 (`+9.6%` over CUDA 12 at `IL-2R`) with driver-version-safe VMM entry-point lookup (`cudaGetDriverEntryPointByVersion` + `dlsym` fallback).
- **Submodule Remat, Strided Checkpointing & Pareto `keepBytes`:** Cuts unchunked peak VRAM **57–60%** (`L = 1,024` fits unchunked in **28.5 GiB**; `IL-2R 457 aa` completes end-to-end on a 40 GB A100), while `v0.3.0`'s lean default `keep` cap (`4 GiB` for `L <= 320`, `7 GiB` on `>=64 GiB` GPUs for `L > 320`) slashes end-to-end campaign peak VRAM by **53–80%** (`12.4 GiB` on PD-L1, `33.1 GiB` on IL-2R) with opt-in `BC2_MAX_KEEP=1` / `BC2_KEEP_CAP_GIB=<N>` for full retention.
- **True Batched `B`-Trajectory Evoformer (`BC2BatchedDesignModel` / `run_batched_campaign`):** Amortizes frozen AlphaFold 2 weight reads, static target geometry, and `jax.vmap` optimizer updates across `B = 2..8` concurrent trajectories sharing one GPU.
- **Resident `cf-af2` FP16 Refolding + Async Weight Export + `vmap` ProteinMPNN:** Exports `cf-af2` weights asynchronously in the background during trajectory 1 (zero blocking init stall), fuses Kabsch template alignment into bucketed JIT post-processing, accelerates sequence redesign **18–22×** (bit-identical sequences), and refolds multimer/monomer complexes in **0.66–0.84 s/traj** (`sc=2`) / **4.15 s/traj** (`sc=10`) at `0.017–0.108 Å` Cα RMSD parity.

---

## Verified Benchmarks

### `v0.3.0` RTX PRO 6000 Blackwell (96 GB, CUDA 13) 4-Row Campaign Benchmark

Paired 140-round end-to-end campaigns (empty cache, relaxed filters so zero trajectories exit early, identical seeds, **lossless FP32 Evoformer residuals** vs `bc2-cuda v0.2.0` and TurboCraft2 v1.1.1 BF16-residual reference on identical hardware):

![v0.3.0 Lossless Optimization Leap on RTX PRO 6000 Blackwell](docs/assets/v03_rtx6k_comparison.png)

| Campaign (RTX PRO 6000 96 GB, CUDA 13) | `bc2-cuda v0.2.0` | TurboCraft2 v1.1.1 (BF16 res) | **`bc2-cuda v0.3.0` (FP32 res)** | `v0.3.0` vs `v0.2.0` |
|---|---:|---:|---:|---|
| **PD-L1 Fixed** (`179 aa`, 3t, `sc=10`) | 213.4 s (`T1 114.2 s`, `98.6 /hr`, `28.3 GiB`) | 145.6 s (`T1 72.0 s`, `111.9 /hr`, `4.5 GiB`) | **127.7 s** (`T1 66.7 s`, **`118.1 /hr`**, `12.4 GiB`) | **1.67× faster wall · −56% VRAM** (`1.14×` vs TC2) |
| **PD-L1 Varlen** (`[60,100]`, 4t, `sc=2`) | 382.3 s (`T1 116.8 s`, `50.4 /hr`, `37.0 GiB`) | 220.2 s (`T1 76.8 s`, `85.2 /hr`, `4.8 GiB`) | **238.0 s** (**`T1 71.7 s`**, `65.0 /hr`, `13.7 GiB`) | **1.61× faster wall · −63% VRAM** (`−5.1 s` faster T1) |
| **IL-2R Fixed** (`457 aa`, 2t, `sc=2`) | 592.7 s (`T1 322.9 s`, `14.8 /hr`, `69.9 GiB`) | 423.9 s (`T1 226.2 s`, `19.2 /hr`, `9.6 GiB`) | **445.5 s** (`T1 242.7 s`, `17.8 /hr`, `33.1 GiB`) | **1.33× faster wall · −53% VRAM** (`2.66 s` warm refold) |
| **PD-L1 Fixed 4t** (`sc=2`, `B=1`) | 275.3 s (`B=4`, `52.3 /hr`, `61.6 GiB`) | 159.0 s (`90.6 /hr` tot / `133.9 /hr` warm, `4.5 GiB`) | **145.3 s** (**`99.1 /hr` tot** / `132.7 /hr` warm, `12.4 GiB`) | **1.90× faster wall · −80% VRAM** (`1.09×` vs TC2) |
| **PD-L1 Fixed 4t** (`sc=2`, `B=4` batched) | 275.3 s (`52.3 /hr`, `61.6 GiB`) | 159.0 s (`B=1`, `90.6 /hr`, `4.5 GiB`) | **157.9 s** (**`91.2 /hr` tot**, `18.0 GiB`) | **1.74× faster wall · −71% VRAM** (`1.01×` vs TC2) |

*(Reproducible via `python benchmarks/bench_rtx6k_4row.py --seed 42`.)*

### End-to-End 140-Round Campaign Speedups vs. Upstream BindCraft2 (Paired Seed & Target)

| Benchmark / GPU | Upstream BindCraft2 | `bc2-cuda` | Speedup | Peak VRAM | Accepted Quality |
|---|---:|---:|---:|---:|---|
| `pdl1_denovo` (`L=194`, 140r) — **L40S 48 GB** | 343.1 s (`21.0 traj/hr`) | **169.0 s** (`42.6 traj/hr`) | **2.03×** (`8.71×` MPNN+refold) | 9.50 GiB | 3/3 accepted (`i_pTM 0.81–0.82`, `RMSD 0.36–0.55 Å`) |
| `pdl1_denovo` (`L=194`, 140r) — **A100 80 GB** | 409.5 s (`17.6 traj/hr`) | **193.1 s** (`37.3 traj/hr`) | **2.12×** | 7.33 GiB | Exact parity |
| `pdl1_denovo` (`L=194`, 140r) — **H200 NVL 141 GB** (`B=1`) | 216.4 s (`33.3 traj/hr`) | **110.3 s** (`65.3 traj/hr`) | **1.96×** | 14.0 GiB | Exact parity |
| `pdl1_denovo` (`L=194`, 140r) — **H200 NVL 141 GB** (`B=4`) | 216.4 s (`33.3 traj/hr`) | **97.2 s/traj** (`74.1 traj/hr`) | **2.23×** (`+15.4%` vs `B=1`) | 19.9 GiB | `i_pTM 0.815`, `pLDDT 0.936`, `RMSD 0.331 Å` |
| `il2_receptor` (`L=457`, 140r, `sc=2`) — **A100-SXM4 80 GB** | 911.7 s | **492.3 s** (`16.1 s` MPNN+refold) | **1.85×** | 33.5 → 17.4 GiB | Zero early exits |
| `il2_receptor` (`L=457`, 140r, `sc=2`) — **RTX PRO 6000 96 GB** | 665.5 s | **310.7 s** (`11.3 s` MPNN+refold) | **2.14×** | 17.5 GiB | Zero early exits |

### Unchunked Single-Step Latency & VRAM Scaling (A100-SXM4 80 GB)

![Unchunked Single-Step Latency & Peak Memory Scaling (179 aa to 1,024 aa)](docs/assets/scaling_and_vram.png)

| Complex Length (`L`) | Upstream Step | `bc2-cuda` Default Step | Speedup | Compile Speedup | Upstream NVML VRAM | `bc2-cuda` Remat NVML VRAM |
|---:|---:|---:|---:|---:|---:|---:|
| `179 aa` (Small) | 0.587 s | **0.425 s** | **1.38×** | 6.8× | 4.5 GiB | **2.3 GiB** (`-50%`) |
| `457 aa` (IL-2R) | 5.109 s | **2.634 s** | **1.94×** | 6.9× | 33.5 GiB | **7.1 GiB** (`-79%`) |
| `617 aa` (Large) | 9.023 s | **4.983 s** | **1.81×** | 7.8× | 36.5 GiB | **11.6 GiB** (`-68%`) |
| `768 aa` (XL) | 13.862 s | **8.261 s** | **1.68×** | 8.8× | 37.0 GiB | **17.4 GiB** (`-53%`) |
| `1,024 aa` (XXL) | OOM / >80 GiB | **22.40 s** (remat) | Fits unchunked | **9.66 s** compile | OOM | **29.9 GiB** (fits on 40 GB GPU) |

### True Batched `B=1..8` Scaling, Dynamic `keepBytes`, Validation & Compile Speedups

![Hopper & Blackwell Lossless Scaling: True Batched B=1..8 & Dynamic VRAM keepBytes](docs/assets/batching_and_keepbytes.png)

![Validation Pipeline Speedup (cf-af2 + vmap MPNN) & Cold Compilation Elimination](docs/assets/refold_and_compile.png)

*(All five figures above are reproducible from `python benchmarks/plot_readme_charts.py`.)*

### NVIDIA DGX Spark (GB10 `sm_121`, 128 GB Unified Memory)

Measured on one DGX Spark (`aarch64` GB10, driver `580.178.04`, CUDA 13.0 toolkit, JAX `0.11.2` `cuda13` wheels,
`bc2-cuda 0.2.0`, `dropout=True` 140-round schedule). Every command below writes its raw JSON, the exact package
versions, and the hardware/commit capture into `logs/`.

GB10 reports no GPU memory counter at all (`nvidia-smi` returns `[N/A]` for `memory.used` on unified memory), so
VRAM columns read `unavailable` instead of a misleading `0`; the engine's own workspace accounting is reported
instead.

**Paired 140-round `pdl1_denovo` campaign** — identical settings, seed, and trajectory count per engine, all
intermediate filters relaxed so neither engine exits early (`L=194`, `binder_len=64`, 1 trajectory, repeated at two
seeds):

| Stage (`seed=42` / `seed=7`) | Upstream BindCraft2 | `bc2-cuda` | Speedup |
|---|---:|---:|---:|
| Total wall clock | 520.4 s / 518.5 s (`6.9 traj/hr`) | **275.9 s / 275.9 s** (`13.0 traj/hr`) | **1.89× / 1.88×** |
| 140 design rounds + compile | 422.5 s / 421.0 s | **261.5 s / 261.7 s** | **1.62× / 1.61×** |
| ProteinMPNN redesign + refold | 97.9 s / 97.6 s | **14.4 s / 14.3 s** | **6.80× / 6.84×** |

```bash
python benchmarks/bench_campaign_paired.py --num-traj 1 --seed 42 --binder-len 64 --out-json logs/spark-paired-campaign.json
```

Both engines completed all 140 rounds and accepted their redesigns at both seeds. Design *quality* is not
comparable at one trajectory per seed: hallucination diverges between the engines within a few BF16 rounds, so the
accepted binders differ (`seed=42`: upstream `i_pTM 0.82`, `bc2-cuda` `0.71`; `seed=7`: upstream `i_pTM 0.13`,
`bc2-cuda` `0.65`). The per-stage *timings*, which is what this benchmark measures, reproduce to within 1% across
seeds.

**Single unchunked design step** (`model_1_multimer_v3`, 1 recycle, `dropout=False`, `subbatch_size=None`):

| Complex | Upstream step | `bc2-cuda` step | Speedup | Upstream compile | `bc2-cuda` compile | Compile speedup | Remat step | Remat workspace |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `179 aa` (hPD-L1 + 64) | 2.531 s | **1.401 s** | **1.81×** | 43.41 s | **7.03 s** | **6.2×** | 2.412 s | **0.86 GiB** |
| `457 aa` (hIL-2R + 70) | 27.389 s | **11.456 s** | **2.39×** | 46.90 s | **7.61 s** | **6.2×** | 17.311 s | **4.91 GiB** |

```bash
python benchmarks/bench_il2r_baseline.py --mode vram-ladder --lengths 179 457 \
  --engines upstream bc2_cuda bc2_cuda_remat --out-json logs/spark-step-ladder.json
```

**Dynamic `keepBytes`** on IL-2R (`457 aa`, `dropout=True`, whole-step CUDA Graph): `13.79 s/step` under the legacy
4 GiB cap (`0/48` blocks kept) → **`12.91 s/step`** under the unified-memory-scaled cap (`14/48` blocks kept,
36.9 GiB retained), at `|ΔLoss| = 0.00e+00` and `cos = 0.999887`.

**ProteinMPNN redesign** (`BC2_FAST_MPNN=1`, 64-residue binder, bit-identical sequences): `3,330 ms → 156 ms` for 3
candidates (**21×**) and `3,427 ms → 178 ms` for 1 candidate (**19×**).

Two findings are specific to `sm_121`:

- `cuEquivariance 0.14` ships no verified GB10 FMHA kernels, so `BC2_USE_CUEQ=1` falls back to the native
  `grad::flash` path instead of failing (`|ΔLoss| = 0.00e+00`, `cos = 0.999924`). `tests/test_keep_and_blackwell_cueq.py`
  now asserts that fallback on architectures cuEquivariance does not cover.
- Batched `B=4` design on `sm_121`: `B=4` symmetry (`max_slot_diff == 0.0`), cross-slot isolation (`|ΔLoss| == 0.0`,
  `cos > 0.9995`), and `B=1` batched vs unbatched all pass on GB10; the earlier `CA RMSD = 0.29 Å, cos = 0.75` failure
  occurred when `tests/test_batched_design.py` fell back to unfolded random-coil step-0 BF16 logits in the absence of
  the git-ignored `step_0120.npz` fixture (updated to run FP32 when fixtures are absent; pending re-verification on
  GB10 — run Spark campaigns at `B=1` until re-verified).

---

## Installation

### 0. Prerequisites

| Requirement | Notes |
|---|---|
| NVIDIA driver | Required. A local CUDA 12.9+ / 13.0 toolkit (`nvcc` + CMake >= 3.24 + C++17 compiler) is **optional** when prebuilt `manylinux_2_28` binaries are available on GitHub Releases (`scripts/build_ext.sh` fetches and SHA-256-verifies them automatically, falling back to source build if needed). |
| Python 3.12 | Prebuilt `_core` binaries target CPython 3.12 (`x86_64` and `aarch64`, CUDA 12 & 13). Building from source requires `Python.h` development headers. |
| Disk | ~5.3 GB for the AlphaFold 2 archive plus its extracted checkpoints, and a few GB for the CUDA build. |

On DGX Spark, skip to [NVIDIA DGX Spark](#nvidia-dgx-spark-aarch64-gb10-cuda-130-sm_121), which performs steps 2–4
in one script.

### 1. Clone with Submodules

```bash
git clone --recursive https://github.com/sanjyotshenoy/bindcraft2-cuda.git
cd bindcraft2-cuda
```

### 2. Python Environment (`cuda12` or `cuda13`)

```bash
python3.12 -m venv .venv
source .venv/bin/activate

# Install upstream BindCraft2 + bc2-cuda extras (CUDA 12.9+ or CUDA 13)
pip install -e third_party/BindCraft2
pip install -e ".[cuda12,dev]"   # or ".[cuda13,dev]" for CUDA 13 / Blackwell sm_120+sm_121
```

### 3. Download AlphaFold 2 Weights (5.3 GB)

```bash
export BINDCRAFT_WEIGHTS="$PWD/weights"
bindcraft fetch-weights
```

### 4. Install Prebuilt (or Build) Native CUDA Extension & `cf-af2` Refolding Binary

```bash
# Fetches SHA-256-verified prebuilt manylinux_2_28 binaries matching this checkout's
# source hash (no CUDA toolkit needed), or falls back to local nvcc compilation:
bash scripts/build_ext.sh --with-cf-af2

# Force a local source build (e.g. single-arch fast build for H100/H200 only)
bash scripts/build_ext.sh --from-source --archs 90 --with-cf-af2

# Verify installation
bc2-cuda selfcheck
```

`scripts/build_ext.sh --help` lists every flag and the equivalent environment variables. It uses this checkout's
`.venv` when present, otherwise the activated environment, otherwise `python3` on `PATH`, and refuses to start with a
named prerequisite if CMake, `nvcc`, the submodules, or the Python dependencies are missing.

### NVIDIA DGX Spark (`aarch64` GB10, CUDA 13.0, `sm_121`)

The Spark installer replaces steps 2–4 above. It requires the NVIDIA driver,
CUDA 13 toolkit (`nvcc`), a C++ compiler, CMake 3.24 or newer, Git, and
[uv](https://docs.astral.sh/uv/getting-started/installation/) on `PATH`.
Allow disk space for the Python/CUDA dependencies and the 5.3 GB AlphaFold archive
plus its extracted checkpoints.

```bash
bash scripts/build_spark.sh
source scripts/activate_spark.sh
bc2-cuda selfcheck
```

The script initializes missing submodules and creates `.venv` with uv-managed
Python 3.12, including the headers needed to compile ARM64 dependencies. It
installs BindCraft2 and `bc2-cuda` in editable mode with CUDA 13 dependencies,
downloads the weights, builds `cf-af2` and `bc2_cuda._core` for `sm_121` with unified
memory hints, and checks GPU execution, native design gradients, workspace
release, and ProteinMPNN parity. Existing usable environments and submodule
checkouts are preserved. No system package changes or `sudo` are required by the
script; the prerequisites must already be installed.

Rerun the same command after source changes. Use `--skip-weights` when the
checkpoints are already present, `--skip-tests` to build and check GPU availability
without running model tests, or `--full-tests` for the full regression suite.
Some regression tests require separately generated oracle fixtures and will skip
without them. `--arch 120` is an explicit fallback for toolkit issues with
`sm_121`; build failures are otherwise reported directly. See
`bash scripts/build_spark.sh --help` for all options.

Package versions and hardware/build details are saved in
`logs/spark-requirements.txt` and `logs/spark-environment.txt`. Keep a copy with
benchmark results. To reuse the same package versions on another Spark checkout,
pass the saved requirements file with `--constraints /path/to/spark-requirements.txt`.
Use the same repository and submodule revisions, Python, toolkit, and driver when
comparing benchmark runs.

The default weights directory is `weights/alphafold`. `BINDCRAFT_WEIGHTS` can
select another runtime cache, but the current regression tests expect
`weights/alphafold` in this checkout; link an existing checkpoint directory there
before running those tests. If an existing `.venv` lacks `Python.h`, install its
matching development headers or move it aside and rerun setup to create a managed
environment.

### Troubleshooting

**Native design or refold dies immediately with `grad/core.cuh:... invalid argument`.** JAX's CUDA wheels bundle their
own `libcudart.so.13`, and that copy is frequently a newer CUDA *minor* release than the installed driver (for
example `nvidia-cuda-runtime 13.2` on a CUDA 13.0 driver). Whichever library is loaded first wins for the whole
process, so the extension could end up asking the driver for entry points at a version it does not implement, and
every `cudaGetDriverEntryPoint()` call then fails. `_core` therefore links the CUDA runtime statically and keeps its
symbols private (`BC2_STATIC_CUDART`, `ON` by default), so the extension always uses the toolkit it was compiled
against. Configure with `-DBC2_STATIC_CUDART=OFF` to restore dynamic linking, in which case the toolkit, the CUDA
wheels, and the driver all have to agree.

**`bc2-cuda selfcheck` prints `backend=cpu` or a JAX import error.** The `cuda12`/`cuda13` extra does not match the
driver. Reinstall with the other extra, and check that `nvidia-smi` and `nvcc --version` report the same CUDA major
version.

**`_core : MISSING/ERROR`.** The extension was never built, or was built for another interpreter. Rerun
`bash scripts/build_ext.sh` with that interpreter active, or set `PYTHON_BIN=/path/to/python`.

**`weights : 0 AF2 .npz checkpoints`.** Run `bindcraft fetch-weights` with `BINDCRAFT_WEIGHTS` pointing at the
directory you want (checkpoints land in `$BINDCRAFT_WEIGHTS/alphafold`). The download is a single 5.3 GB HTTP
transfer that cannot resume; on a slow link, fetch
`https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar` with a resuming downloader and extract it
into `weights/alphafold` yourself.

**Tests skipped with `Phase 1 ... fixtures not generated yet`.** The JAX oracle fixtures are not committed. Generate
them with `tests/dump_oracle_fixtures.py` to enable the exact-parity modules; everything else runs without them.

---

## Usage

### Drop-in CLI (Identical Flags to `bindcraft`)

```bash
bc2-cuda --version
bc2-cuda selfcheck
bc2-cuda design third_party/BindCraft2/examples/pdl1_denovo.json
```

### Batched `B`-Trajectory Campaign API (Max Throughput on H100/H200/Blackwell)

```python
from bc2_cuda import configure_cuda_runtime, run_batched_campaign

configure_cuda_runtime()
summary = run_batched_campaign(
    settings_path="third_party/BindCraft2/examples/pdl1_denovo.json",
    batch_size=4,
    num_trajectories=8,
)
```

---

## Runtime Environment Variables

| Variable | Default | Description |
|---|---:|---|
| `BC2_WHOLE_GRAPH` | `1` | Whole-step CUDA Graph capture for forward & backward (supported for both `dropout=False` and `dropout=True`). |
| `BC2_CACHE_BF16_WEIGHTS` | `1` | Pre-cast and pre-pack frozen Evoformer BF16 weights once at load (`+0.17 GiB`/checkpoint). |
| `BC2_USE_CUEQ` | auto | Auto-enables `dlopen` `libcue_ops.so` on Ampere/Ada (`sm_8x`) for `L ∈ [384, 1024]`; defaults to faster pure C++/CUDA `grad::flash` on Hopper (`sm_90`) & Blackwell (`sm_120`/`sm_121`), with `1`/`0` manual override. |
| `BC2_FACTORED_OPM` | `1` | Factored frozen-weight OuterProductMean (32× fewer FLOPs, zero intermediate `op` buffers). |
| `BC2_AUTO_LOW_VRAM` | `1` | Automatic 4-tier VRAM ladder (`subRemat` → `bf16Carry` → `ckptStride=6/8`) preventing OOM at high `L`. |
| `BC2_KEEP_CAP_GIB` | auto | Override activation-keep VRAM cap (auto: `4 GiB` for `L <= 320`, `7 GiB` on `>=64 GiB` GPUs for `L > 320`; set `BC2_MAX_KEEP=1` for aggressive 65% retention). |
| `BC2_RELEASE_DESIGN_ON_VAL` | `auto` | Workspace release policy at the design→refold boundary (`auto`: preserves captured CUDA graphs across trajectories when `>= 6 GiB` free VRAM remains; `1`: always release; `0`: never). |
| `BC2_CF_AF2_REFOLD` | `1` | Use resident `cf-af2` engine (`BC2_CF_AF2_PRECISION=fp16`) for 3.6–4.4× faster refolding. |
| `BC2_FAST_MPNN` | `1` | Fixed-batch `vmap` ProteinMPNN redesign (18–22× faster, bit-identical sequences). |
| `BC2_DETERMINISTIC` | `0` | Fixed-point deterministic FlashAttention backward (`cos = 1.00000000` in FP32). |

---

## Testing

```bash
# CPU-only unit tests (no GPU, no weights required)
pytest -v tests/test_weight_mapping.py tests/test_benchmark_metadata.py tests/test_prebuilt_fetch.py

# Full parity & regression suite
pytest -v -rs tests
```

The suite needs AF2 checkpoints under `weights/alphafold` in this checkout. Modules that compare against committed
JAX oracle fixtures (`test_val_parity`, `test_cf_af2_val_parity`, `test_grad_parity`, `test_dropout_whole_graph`,
`test_milestone2_cueq_and_fused`) skip with a reason unless those fixtures have been generated with
`tests/dump_oracle_fixtures.py`.

Last verified full 14-module regression run (`v0.3.0`, native CUDA 13.5 `_core`, RTX PRO 6000 Blackwell 96 GB): **44 passed, 6 subtests passed in 4m 56s** (zero failures, zero warnings — including FP32 4-head exact parity, `dropout=True` whole-step CUDA graph parity, `B=4` batched parity, `cf-af2` refolding, and `pdl1_denovo` + `pdl1_vhh` end-to-end campaigns). On DGX Spark (GB10 `sm_121`, `v0.2.0` baseline): 27 passed, 8 skipped (fixture-gated), 1 failed (`B=4` fallback test, now updated for fresh clones; pending re-verification on GB10).

---

## Repository Structure

```text
bindcraft2-cuda/
├── bc2_cuda/          # Python package: CLI, runtime, design trunk, batched engine, cf-af2 refolder, vmap MPNN
├── csrc/              # Native C++/CUDA engine & nanobind/XLA FFI bindings (CMake, static cudart)
├── scripts/           # Build & environment setup (build_ext.sh, build_spark.sh, activate_spark.sh)
├── tests/             # Automated pytest verification suite & oracle fixture generator
├── benchmarks/        # Reproducible benchmark harnesses + raw hardware results (dgx-spark-gb10/)
├── docs/              # Static GitHub Pages technical report site
└── third_party/       # Upstream BindCraft2 & colabfold-cuda submodules
```

---

## License & Attribution

`bindcraft2-cuda`'s original integration code (`bc2_cuda/`, `csrc/`, `scripts/`, `benchmarks/`, `tests/`) is released under ["THE COFFEE-WARE LICENSE" (Revision 42)](LICENSE), except [`bc2_cuda/async_stage.py`](bc2_cuda/async_stage.py), which closely mirrors [TurboCraft2](https://github.com/cytokineking/TurboCraft2)'s pipelined design stage (`_consume_pending` / schedule guard) and is governed by the [Ariax Bio Source-Available License 1.0](LICENSES/AriaxBio-SAL-1.0.txt) (`LicenseRef-AriaxBio-SAL-1.0`). Several optimization patterns in this repository (`cuda_async` memory management, submodule rematerialization, and fixed-batch `vmap` ProteinMPNN) also build on ideas from TurboCraft2. See [NOTICE](NOTICE) for full attribution and upstream license terms covering `BindCraft2`, `colabfold-cuda`, `TurboCraft2`, AlphaFold 2 model parameters, and optional `cuEquivariance`.
