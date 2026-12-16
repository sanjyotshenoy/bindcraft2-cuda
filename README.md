# `bindcraft2-cuda` (`bc2-cuda`)

**[Interactive Benchmark & Technical Report Page](https://sanjyotshenoy.github.io/bindcraft2-cuda/)** · **[CUDA Engine Fork (`feat/af2-multimer-grad`)](https://github.com/sanjyotshenoy/colabfold-cuda/tree/feat/af2-multimer-grad)**

Native C++/CUDA AlphaFold 2 acceleration for [BindCraft2](https://github.com/PacesaLab/BindCraft2) built on [`colabfold-cuda`](https://github.com/sokrypton/colabfold-cuda) via `nanobind` and zero-copy XLA FFI on JAX's CUDA stream.

`bc2-cuda` is a **drop-in, mathematically lossless** accelerator for BindCraft2 binder hallucination, ProteinMPNN sequence redesign, and multimer/monomer refolding across NVIDIA Ampere (`sm_80`), Ada (`sm_89`), Hopper (`sm_90`), Blackwell (`sm_120`), and Grace-Blackwell DGX Spark (`aarch64` / `sm_121`).

---

## Key Capabilities

- **Zero-Copy Native Differentiable Design Trunk (`BC2DesignModel`):** Replaces JAX/XLA's AlphaFold 2 forward + frozen-weight backward pass inside `@jax.custom_vjp` with native C++/CUDA kernels on JAX's stream (`0.000 MB` D2H transfer), cutting cold compile time **10–18×** while keeping BindCraft2's custom losses, optimizers, and schedules untouched.
- **Whole-Step CUDA Graph Capture (including `dropout=True`):** Captures the entire forward and backward design step into per-`(model_id, shape, flags)` `cudaGraphExec_t` pairs using fixed-address staging buffers and device-side dynamic `dropSeedPtr` (eliminating ~20,000 per-step kernel launches and per-step host seed syncs; FP32 deterministic parity `cos = 1.00000000`, `|Δloss| = 0.00e+00`).
- **Pre-Packed Frozen BF16 Weights & Fused Pure-CUDA Kernels:** Pre-packs frozen Evoformer weights once at checkpoint load (`BC2_CACHE_BF16_WEIGHTS=1`), fuses residual-add + LayerNorm (`resAddLnFwdRegK` / `resSwapAddLnFwdRegK`), uses 32×-fewer-FLOP factored frozen-weight OPM (`BC2_FACTORED_OPM=1`), and dynamically `dlopen`s NVIDIA `cuEquivariance >= 0.14.0` automatically on Ampere/Ada (`sm_8x`), while defaulting to our faster zero-copy pure C++/CUDA `grad::flash` on Hopper (`sm_90`: `+9.6%` to `+12.0%` faster than `cuEq 0.14.0` at `L=457`) and Blackwell (`sm_120`/`sm_121`, opt-in via `BC2_USE_CUEQ=1`).
- **Submodule Remat, Strided Checkpointing & Dynamic `keepBytes`:** Cuts unchunked peak VRAM **57–60%** (`L = 1,024` fits unchunked in **28.5 GiB**; `IL-2R 457 aa` completes end-to-end on a 40 GB A100), while dynamically scaling activation retention on 80–141 GB GPUs and 128 GB DGX Spark — cutting `IL-2R (457 aa, dropout=True)` step time **+10.1%** on H200 (`1,690 → 1,535 ms`, `21/48` blocks kept, `|ΔLoss|=0`, `cos=0.99994`) and **+8.3%** on RTX PRO 6000 (`2,013 → 1,859 ms`, `18/48` blocks kept, `cos=0.99992`).
- **True Batched `B`-Trajectory Evoformer (`BC2BatchedDesignModel` / `run_batched_campaign`):** Amortizes frozen AlphaFold 2 weight reads and static target geometry across `B = 2..8` concurrent trajectories sharing one GPU.
- **Resident `cf-af2` FP16 Refolding + `vmap` ProteinMPNN:** Accelerates sequence redesign **18–22×** (bit-identical sequences) and multimer/monomer refolding **3.6–4.4×** (`0.017–0.108 Å` Cα RMSD parity; **6.8–8.7×** faster combined MPNN + refold stage).

---

## Verified Benchmarks

### End-to-End 140-Round Campaign Speedups (Paired Seed & Target)

| Benchmark / GPU | Upstream BindCraft2 | `bc2-cuda` | Speedup | Peak VRAM | Accepted Quality |
|---|---:|---:|---:|---:|---|
| `pdl1_denovo` (`L=194`, 140r) — **L40S 48 GB** | 343.1 s (`21.0 traj/hr`) | **169.0 s** (`42.6 traj/hr`) | **2.03×** (`8.71×` MPNN+refold) | 9.50 GiB | 3/3 accepted (`i_pTM 0.81–0.82`, `RMSD 0.36–0.55 Å`) |
| `pdl1_denovo` (`L=194`, 140r) — **A100 80 GB** | 409.5 s (`17.6 traj/hr`) | **193.1 s** (`37.3 traj/hr`) | **2.12×** | 7.33 GiB | Exact parity |
| `pdl1_denovo` (`L=194`, 140r) — **H200 NVL 141 GB** (`B=1`) | 216.4 s (`33.3 traj/hr`) | **110.3 s** (`65.3 traj/hr`) | **1.96×** | 14.0 GiB | Exact parity |
| `pdl1_denovo` (`L=194`, 140r) — **H200 NVL 141 GB** (`B=4`) | 216.4 s (`33.3 traj/hr`) | **97.2 s/traj** (`74.1 traj/hr`) | **2.23×** (`+15.4%` vs `B=1`) | 19.9 GiB | `i_pTM 0.815`, `pLDDT 0.936`, `RMSD 0.331 Å` |
| `il2_receptor` (`L=457`, 140r, `sc=2`) — **A100-SXM4 80 GB** | 911.7 s | **492.3 s** (`16.1 s` MPNN+refold) | **1.85×** | 33.5 → 17.4 GiB | Zero early exits |
| `il2_receptor` (`L=457`, 140r, `sc=2`) — **RTX PRO 6000 96 GB** | 665.5 s | **310.7 s** (`11.3 s` MPNN+refold) | **2.14×** | 17.5 GiB | Zero early exits |

### Unchunked Single-Step Latency & VRAM Scaling (A100-SXM4 80 GB)

| Complex Length (`L`) | Upstream Step | `bc2-cuda` Default Step | Speedup | Compile Speedup | Upstream NVML VRAM | `bc2-cuda` Remat NVML VRAM |
|---:|---:|---:|---:|---:|---:|---:|
| `179 aa` (Small) | 0.587 s | **0.425 s** | **1.38×** | 6.8× | 4.5 GiB | **2.3 GiB** (`-50%`) |
| `457 aa` (IL-2R) | 5.109 s | **2.634 s** | **1.94×** | 6.9× | 33.5 GiB | **7.1 GiB** (`-79%`) |
| `617 aa` (Large) | 9.023 s | **4.983 s** | **1.81×** | 7.8× | 36.5 GiB | **11.6 GiB** (`-68%`) |
| `768 aa` (XL) | 13.862 s | **8.261 s** | **1.68×** | 8.8× | 37.0 GiB | **17.4 GiB** (`-53%`) |
| `1,024 aa` (XXL) | OOM / >80 GiB | **22.40 s** (remat) | Fits unchunked | **9.66 s** compile | OOM | **29.9 GiB** (fits on 40 GB GPU) |

---

## Installation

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
python -m bindcraft.download_weights --dest "$BINDCRAFT_WEIGHTS/alphafold"
```

### 4. Build Native CUDA Extension & `cf-af2` Refolding Binary

```bash
# Default multi-arch build (sm_80;89;90;120)
BC2_BUILD_CF_AF2=1 bash scripts/build_ext.sh

# Verify installation
bc2-cuda selfcheck
```

### NVIDIA DGX Spark (`aarch64` GB10, CUDA 13.0, `sm_121`)

```bash
bash scripts/build_spark.sh
```

`build_spark.sh` builds `cf-af2` and `bc2_cuda._core` for `sm_121` (automatic `sm_120` fallback), enables `cudaMemAdvise` unified memory hints, installs `cuequivariance-ops-cu13 >= 0.14.0`, and runs the full 12-module `pytest` verification suite.

---

## Usage

### Drop-in CLI (Identical Flags to `bindcraft`)

```bash
bc2-cuda --version
bc2-cuda selfcheck
bc2-cuda run --settings third_party/BindCraft2/examples/pdl1_denovo.json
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
| `BC2_KEEP_CAP_GIB` | auto | Override dynamic activation-keep VRAM cap (auto: up to 65% VRAM / 64 GiB on `>=64 GiB` GPUs, 12 GiB on `40–48 GiB` GPUs). |
| `BC2_CF_AF2_REFOLD` | `1` | Use resident `cf-af2` engine (`BC2_CF_AF2_PRECISION=fp16`) for 3.6–4.4× faster refolding. |
| `BC2_FAST_MPNN` | `1` | Fixed-batch `vmap` ProteinMPNN redesign (18–22× faster, bit-identical sequences). |
| `BC2_DETERMINISTIC` | `0` | Fixed-point deterministic FlashAttention backward (`cos = 1.00000000` in FP32). |

---

## Testing

```bash
# CPU-only unit tests (no GPU required)
pytest -v tests/test_weight_mapping.py

# Full GPU parity & regression suite (12 test modules / 33 tests)
pytest -v \
  tests/test_weight_mapping.py \
  tests/test_val_parity.py \
  tests/test_cf_af2_val_parity.py \
  tests/test_grad_parity.py \
  tests/test_e2e_campaign.py \
  tests/test_scheduler.py \
  tests/test_phase_a_pipeline.py \
  tests/test_milestone1_remat.py \
  tests/test_milestone2_cueq_and_fused.py \
  tests/test_batched_design.py \
  tests/test_dropout_whole_graph.py \
  tests/test_keep_and_blackwell_cueq.py
```

---

## License & Attribution

`bindcraft2-cuda`'s native integration code (`bc2_cuda/`, `csrc/`, `scripts/`, `tests/`) is released under ["THE COFFEE-WARE LICENSE" (Revision 42)](LICENSE). See [NOTICE](NOTICE) for upstream license terms covering `BindCraft2`, `colabfold-cuda`, AlphaFold 2 model parameters, and optional `cuEquivariance`.
