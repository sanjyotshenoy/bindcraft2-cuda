# DGX Spark (GB10, `sm_121`) benchmark run

Raw output of the benchmark drivers in `benchmarks/`, measured on one NVIDIA DGX Spark.

| | |
|---|---|
| GPU | NVIDIA GB10 (`sm_121`, `aarch64`), 128 GB unified memory |
| Driver / toolkit | `580.178.04` / CUDA 13.0 (`nvcc` 13.0.88) |
| Python stack | Python 3.12.13, JAX 0.11.2 (`cuda13` wheels), `cuequivariance-ops-cu13` 0.14.0 |
| Package versions | [`requirements.txt`](requirements.txt) (`uv pip freeze`) |
| Repository commit | recorded in each JSON under `environment.git_commit` / `environment.submodules` |

## Files

| File | Produced by |
|---|---|
| `paired-campaign-seed42.json` | `python benchmarks/bench_campaign_paired.py --num-traj 1 --seed 42 --binder-len 64 --out-json ...` |
| `paired-campaign-seed7.json` | the same command with `--seed 7` |
| `step-ladder.json` | `python benchmarks/bench_il2r_baseline.py --mode vram-ladder --lengths 179 457 --engines upstream bc2_cuda bc2_cuda_remat --warmup-steps 1 --bench-steps 2 --out-json ...` |

## Results

Paired 140-round `pdl1_denovo` campaign (`L=194`, `binder_len=64`, 1 trajectory, all intermediate filters relaxed so
neither engine exits early):

| Stage | `seed=42` | `seed=7` |
|---|---|---|
| Total wall clock | 520.4 s → 275.9 s (**1.89×**) | 518.5 s → 275.9 s (**1.88×**) |
| 140 design rounds + compile | 422.5 s → 261.5 s (**1.62×**) | 421.0 s → 261.7 s (**1.61×**) |
| ProteinMPNN redesign + refold | 97.9 s → 14.4 s (**6.80×**) | 97.6 s → 14.3 s (**6.84×**) |

Single unchunked design step (`model_1_multimer_v3`, 1 recycle, `dropout=False`):

| Complex | Upstream step / compile | `bc2-cuda` step / compile | Remat step / workspace |
|---|---|---|---|
| 179 aa | 2.531 s / 43.41 s | 1.401 s / 7.03 s (**1.81×**, **6.2×**) | 2.412 s / 0.86 GiB |
| 457 aa | 27.389 s / 46.90 s | 11.456 s / 7.61 s (**2.39×**, **6.2×**) | 17.311 s / 4.91 GiB |

## Reading `null` memory fields

GB10 reports no GPU memory counter: `nvidia-smi --query-gpu=memory.used` returns `[N/A]` on unified memory. Every
memory field sampled from NVML is therefore `null` in these files, which means *unavailable*, not zero. The CUDA
engine's own workspace accounting (`csrc_ws_gib`) and JAX's reported peak (`jax_peak_gib`) are measured normally.
