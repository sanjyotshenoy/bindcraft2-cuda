"""Multi-trajectory concurrent scheduler (Phase 4) sharing one resident BC2WeightPool.

Coordinates K >= 2 concurrent trajectory workers on a single GPU so that host-side
filtering, PDB/JSON I/O, sequence optimization, and ProteinMPNN bookkeeping in one
worker overlap with GPU Evoformer forward/backward steps in another worker.

Per-step GPU coordination (`_gpu_step_lock`) guarantees that:
  1. Only one differentiable step holds `DesignTape` at a time (zero wasted fallback replays).
  2. Resident checkpoints in `bc2_cuda._core` are loaded once and shared read-only across all workers.
  3. Total GPU memory stays bounded by resident weights + active workspace (no multi-worker OOM).
"""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from jax import Array

from bindcraft.loss import DesignLoss
from bindcraft.prediction import DifferentiableProteinPredictor, ProteinPredictor
from bindcraft.protein import ProteinStates, StructurePredictions


# Conservative per-checkpoint footprint (~370 MB FP32 weights) and activation scaling.
BYTES_PER_CHECKPOINT = 370 * 1024 * 1024
BYTES_PER_GIB = 1 << 30


def estimate_trajectory_activation_bytes(L: int, num_msa: int = 2, use_bf16: bool = True) -> int:
    """Estimate peak GPU activation + keep-tier workspace bytes for a single trajectory of length L."""
    # Pair states [L, L, 128] + MSA [S, L, 256] + 48-block graded/whole keep + Structure Module scratch.
    pair_bytes = L * L * 128 * 4
    msa_bytes = num_msa * L * 256 * 4
    one_block_work = pair_bytes * 14 + msa_bytes * 8
    # Graded attention keep across 48 blocks (~20% of full keep) + 49 block inputs:
    stack_inputs = 49 * (pair_bytes + msa_bytes)
    graded_keep = 48 * (pair_bytes * (2 if use_bf16 else 4))
    return int(one_block_work + stack_inputs + graded_keep + 256 * 1024 * 1024)


def recommend_worker_count(
    L: int,
    total_vram_bytes: int,
    num_resident_checkpoints: int = 7,
    max_workers: int = 3,
    jax_mem_fraction: float = 0.55,
    use_bf16: bool = True,
) -> int:
    """Recommend concurrent trajectory worker count K bounded by VRAM and CPU overlap efficiency.

    Because workers serialize per-step Evoformer calls over a single shared DesignTape,
    K=2 or K=3 provides host/GPU overlap without multiplying activation memory by K.
    """
    resident = num_resident_checkpoints * BYTES_PER_CHECKPOINT
    traj_mem = estimate_trajectory_activation_bytes(L, use_bf16=use_bf16)
    usable = int(total_vram_bytes * (1.0 - max(0.0, min(0.85, jax_mem_fraction * 0.5))))
    headroom = usable - resident - traj_mem
    if headroom < 2 * BYTES_PER_GIB:
        return 1
    if headroom < 8 * BYTES_PER_GIB:
        return min(2, max_workers)
    return min(3, max_workers)


class SynchronizedDesignModel(DifferentiableProteinPredictor):
    """Thread-safe wrapper around BC2DesignModel / BC2ValPredictor sharing one GPU step lock."""

    def __init__(self, inner: DifferentiableProteinPredictor, gpu_lock: threading.RLock) -> None:
        self._inner = inner
        self._gpu_lock = gpu_lock
        self.gpu_step_count = 0
        self.gpu_busy_seconds = 0.0
        self.lock_wait_seconds = 0.0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def predict(self, protein_states: ProteinStates, model: str | None = None, **kwargs) -> StructurePredictions:
        t_wait0 = time.perf_counter()
        with self._gpu_lock:
            t_run0 = time.perf_counter()
            self.lock_wait_seconds += t_run0 - t_wait0
            out = self._inner.predict(protein_states, model=model, **kwargs)
            import jax
            jax.block_until_ready(out)
            self.gpu_busy_seconds += time.perf_counter() - t_run0
            self.gpu_step_count += 1
            return out

    def sequence_gradients(
        self,
        protein_states: ProteinStates,
        losses: dict[str, DesignLoss],
        model: str | None = None,
        softmax_weight: float = 1.0,
        one_hot_weight: float = 0.0,
        temperature: float = 1.0,
        logit_scale: float = 2.0,
        reference_predictions: StructurePredictions | None = None,
        **kwargs,
    ) -> tuple[StructurePredictions, dict[str, Array], Array]:
        t_wait0 = time.perf_counter()
        with self._gpu_lock:
            t_run0 = time.perf_counter()
            self.lock_wait_seconds += t_run0 - t_wait0
            preds, grads, loss_val = self._inner.sequence_gradients(
                protein_states,
                losses,
                model=model,
                softmax_weight=softmax_weight,
                one_hot_weight=one_hot_weight,
                temperature=temperature,
                logit_scale=logit_scale,
                reference_predictions=reference_predictions,
                **kwargs,
            )
            import jax
            jax.block_until_ready((loss_val, grads))
            self.gpu_busy_seconds += time.perf_counter() - t_run0
            self.gpu_step_count += 1
            return preds, grads, loss_val


class SynchronizedValPredictor(ProteinPredictor):
    """Thread-safe wrapper around BC2ValPredictor sharing the same GPU step lock."""

    def __init__(self, inner: ProteinPredictor, gpu_lock: threading.RLock) -> None:
        self._inner = inner
        self._gpu_lock = gpu_lock

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def predict(self, protein_states: ProteinStates, model: str | None = None, **kwargs) -> StructurePredictions:
        with self._gpu_lock:
            out = self._inner.predict(protein_states, model=model, **kwargs)
            import jax
            jax.block_until_ready(out)
            return out


@dataclass
class TrajectoryTaskResult:
    trajectory_id: int
    worker_thread: str
    elapsed_seconds: float
    payload: Any


class MultiTrajectoryScheduler:
    """Runs K concurrent trajectory callables sharing resident CUDA AF2 models."""

    def __init__(
        self,
        design_model: DifferentiableProteinPredictor,
        val_model: ProteinPredictor | None = None,
        num_workers: int = 2,
    ) -> None:
        if num_workers < 1:
            raise ValueError(f"num_workers must be >= 1, got {num_workers}")
        self.num_workers = int(num_workers)
        self.gpu_lock = threading.RLock()
        self.design_model = SynchronizedDesignModel(design_model, self.gpu_lock)
        self.val_model = SynchronizedValPredictor(val_model, self.gpu_lock) if val_model is not None else None

    def run(
        self,
        trajectory_ids: Sequence[int],
        worker_fn: Callable[[int, SynchronizedDesignModel, SynchronizedValPredictor | None], Any],
    ) -> list[TrajectoryTaskResult]:
        """Execute `worker_fn(traj_id, sync_design_model, sync_val_model)` across K worker threads."""
        results: list[TrajectoryTaskResult] = []

        def _wrapped(tid: int) -> TrajectoryTaskResult:
            t0 = time.perf_counter()
            payload = worker_fn(tid, self.design_model, self.val_model)
            return TrajectoryTaskResult(
                trajectory_id=tid,
                worker_thread=threading.current_thread().name,
                elapsed_seconds=time.perf_counter() - t0,
                payload=payload,
            )

        with ThreadPoolExecutor(max_workers=self.num_workers, thread_name_prefix="bc2-traj") as pool:
            futures = [pool.submit(_wrapped, int(tid)) for tid in trajectory_ids]
            for fut in as_completed(futures):
                results.append(fut.result())

        results.sort(key=lambda r: r.trajectory_id)
        return results
