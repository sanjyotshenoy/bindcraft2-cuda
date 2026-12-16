"""Phase 4 tests for MultiTrajectoryScheduler (CPU + GPU concurrency)."""
from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import pytest

from bc2_cuda.scheduler import (
    BYTES_PER_GIB,
    MultiTrajectoryScheduler,
    estimate_trajectory_activation_bytes,
    recommend_worker_count,
)


def test_memory_estimator_and_worker_count_cpu() -> None:
    m194 = estimate_trajectory_activation_bytes(194, use_bf16=True)
    m512 = estimate_trajectory_activation_bytes(512, use_bf16=True)
    assert 0.5 * BYTES_PER_GIB < m194 < 6.0 * BYTES_PER_GIB
    assert m512 > m194 * 4

    # L40S 48 GB, A100 80 GB, DGX Spark 128 GB
    assert recommend_worker_count(194, 48 * BYTES_PER_GIB) >= 2
    assert recommend_worker_count(194, 80 * BYTES_PER_GIB) == 3
    assert recommend_worker_count(194, 128 * BYTES_PER_GIB) == 3
    assert recommend_worker_count(1024, 16 * BYTES_PER_GIB) == 1


def test_scheduler_host_gpu_overlap_cpu() -> None:
    """Verify K=2 workers serialize GPU steps cleanly while overlapping host work."""
    active_gpu = 0
    max_concurrent_gpu = 0
    guard = threading.Lock()

    class _FakeModel:
        def predict(self, states, model=None, **kwargs):
            return states

        def sequence_gradients(self, states, losses, **kwargs):
            nonlocal active_gpu, max_concurrent_gpu
            with guard:
                active_gpu += 1
                max_concurrent_gpu = max(max_concurrent_gpu, active_gpu)
            time.sleep(0.02)
            with guard:
                active_gpu -= 1
            return {}, {"binder": np.zeros((4, 20), dtype=np.float32)}, np.asarray(1.0, dtype=np.float32)

    sched = MultiTrajectoryScheduler(_FakeModel(), num_workers=2)

    def _worker(tid: int, dmodel, _vmodel):
        for _ in range(3):
            dmodel.sequence_gradients({}, {})
            time.sleep(0.02)  # simulated host-side filtering / I/O
        return tid * 10

    t0 = time.perf_counter()
    res = sched.run([0, 1], _worker)
    elapsed = time.perf_counter() - t0

    assert [r.trajectory_id for r in res] == [0, 1]
    assert [r.payload for r in res] == [0, 10]
    assert max_concurrent_gpu == 1, "GPU step lock failed to serialize concurrent calls"
    assert sched.design_model.gpu_step_count == 6
    # Serial would be 6*(0.02+0.02)=0.24s; overlapped should be noticeably faster.
    assert elapsed < 0.22


def test_scheduler_concurrent_gpu_trajectories() -> None:
    """Run K=2 real CUDA trajectories sharing one resident BC2DesignModel + BC2ValPredictor."""
    import jax
    from bindcraft.af2 import MONOMER_POOL, MULTIMER_POOL, campaign_length_bucket
    from bindcraft.protein_preparation import initialize_design_trajectory, sampled_trajectory_values
    from bindcraft.settings import (
        build_design_settings,
        resolve_cyclic_offset_mode,
        select_design_and_validation_models,
    )
    from bindcraft.target_schedule import losses_for_active_states
    from bindcraft.trajectory import build_stage_plan, primary_target_state, transfer_binder_sequences
    from bc2_cuda.design_step import BC2DesignModel
    from bc2_cuda.predictor import BC2ValPredictor
    from tests.dump_oracle_fixtures import load_campaign_settings

    if jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA GPU")

    repo_root = Path(__file__).resolve().parent.parent
    weights_dir = repo_root / "weights" / "alphafold"
    settings_path = repo_root / "third_party" / "BindCraft2" / "examples" / "pdl1_denovo.json"

    settings = load_campaign_settings(settings_path, seed=42, dropout=False)
    design_settings = build_design_settings(settings)
    selected = select_design_and_validation_models(settings, MULTIMER_POOL, MONOMER_POOL)

    design_model = BC2DesignModel(
        presets=selected.design_models[:2],
        data_dir=str(weights_dir),
        num_recycle=1,
        cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
        length_bucket_size=campaign_length_bucket(settings),
        amino_acid_bias=design_settings.binder.amino_acid_bias,
        use_bf16=True,
        dropout=False,
    )
    val_model = BC2ValPredictor(
        presets=("model_1_multimer_v3", "model_1_ptm"),
        data_dir=str(weights_dir),
        num_recycle=2,
        cyclic_offset_mode=resolve_cyclic_offset_mode(settings),
        length_bucket_size=campaign_length_bucket(settings),
        use_bf16=True,
    )

    sched = MultiTrajectoryScheduler(design_model, val_model=val_model, num_workers=2)

    def _run_traj(tid: int, dmodel, vmodel):
        key = jax.random.PRNGKey(100 + tid)
        _, targets = sampled_trajectory_values(design_settings, key)
        bkey, _ = jax.random.split(key)
        states, mcb, losses = initialize_design_trajectory(design_settings, bkey, targets)
        pstate = primary_target_state(states)
        active = losses_for_active_states(losses, states)
        stage0 = build_stage_plan(design_settings, losses, mcb, design_model, states)[0]
        opt = stage0.sequence_optimizer
        cur = states
        loss_vals = []
        last_pred = None
        for step in range(4):
            sw, oh, temp, lscale = opt.sequence_parameters()
            preds, grads, lv = dmodel.sequence_gradients(
                cur,
                active,
                model=selected.design_models[step % 2],
                softmax_weight=float(sw),
                one_hot_weight=float(oh),
                temperature=float(temp),
                logit_scale=float(lscale),
            )
            loss_vals.append(float(np.asarray(lv)))
            cur = transfer_binder_sequences(cur, opt.update_sequence(cur, {k: [v] for k, v in grads.items()}))
            last_pred = preds[pstate]
        refold = vmodel.predict({pstate: last_pred.protein_complex}, model="model_1_multimer_v3")[pstate]
        return {"losses": loss_vals, "refold_ptm": float(np.asarray(refold.metrics["ptm"]))}

    t0 = time.perf_counter()
    results = sched.run([0, 1], _run_traj)
    wall = time.perf_counter() - t0
    print(
        f"  [scheduler K=2] wall={wall:.2f}s gpu_steps={sched.design_model.gpu_step_count} "
        f"gpu_busy={sched.design_model.gpu_busy_seconds:.2f}s results={[r.payload for r in results]}",
        flush=True,
    )
    assert len(results) == 2
    for r in results:
        assert all(np.isfinite(x) for x in r.payload["losses"])
        assert 0.0 < r.payload["refold_ptm"] <= 1.0
