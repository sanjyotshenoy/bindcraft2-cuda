# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.0 AND LicenseRef-BindCraft2-SAL
# Adapted from the 1-step pipelined gradient-stage pattern (`_consume_pending` and
# single-target schedule guard) in Ariax Bio's TurboCraft2 (`bindcraft/trajectory.py`,
# https://github.com/cytokineking/TurboCraft2, Copyright (c) 2026 Ariax Bio, LLC),
# built on upstream PacesaLab/BindCraft2. See `LICENSES/AriaxBio-SAL-1.0.txt` and `NOTICE`.
"""1-step pipelined async gradient stage eliminating per-step host sync stalls."""
from __future__ import annotations

import math
import os
from typing import Callable

from jax import Array

from bindcraft.loss import DesignLoss, weighted_design_loss
from bindcraft.prediction import DifferentiableProteinPredictor
from bindcraft.protein import ProteinStates, StructurePredictions
from bindcraft.sequence_optimization import SequenceOptimizer
from bindcraft.target_schedule import (
    DesignSchedule,
    FixedTargetSchedule,
    MultitargetSchedule,
    losses_for_active_states,
)
from bindcraft.trajectory import (
    run_gradient_design_stage as _upstream_run_gradient_design_stage,
    transfer_binder_sequences,
)


def run_gradient_design_stage_async(
    protein_states: ProteinStates,
    design_model: DifferentiableProteinPredictor,
    losses: dict[str, DesignLoss],
    sequence_optimizer: SequenceOptimizer,
    design_schedule: DesignSchedule,
    record_sequence_update: Callable[[int, StructurePredictions], None] | None = None,
    select_best_round: bool = True,
    select_filtered_round: Callable[[ProteinStates, StructurePredictions], bool] | None = None,
    reference_predictions: StructurePredictions | None = None,
    first_sequence_update: int = 0,
    refresh_reference_predictions: Callable[[ProteinStates, int, SequenceOptimizer], StructurePredictions | None] | None = None,
) -> tuple[ProteinStates, StructurePredictions | None]:
    """Drop-in replacement for BindCraft2's `run_gradient_design_stage` with 1-step host/GPU pipelining.

    On standard single-state `FixedTargetSchedule` stages (screen / refine / anneal / harden),
    upstream BindCraft2 executes `float(graph_design_loss)` synchronously on EVERY step before
    enqueueing the GPU optimizer update and next AF2 forward/backward pass, leaving the GPU idle
    during host scalar readback and CSV logging.

    Here we enqueue the optimizer update on device arrays immediately and read step `t - 1`'s
    scalar loss + run step `t - 1`'s recorder while step `t` is already executing on GPU.
    Produces identical optimization updates and `best_protein_states` selection.
    """
    is_single_target_mt = (
        isinstance(design_schedule, MultitargetSchedule) and len(design_schedule.target_entries) == 1
    )
    can_pipeline = (
        os.environ.get("BC2_ASYNC_DESIGN_STAGE", "1") != "0"
        and (isinstance(design_schedule, FixedTargetSchedule) or is_single_target_mt)
        and select_filtered_round is None
        and refresh_reference_predictions is None
    )
    if not can_pipeline:
        return _upstream_run_gradient_design_stage(
            protein_states,
            design_model,
            losses,
            sequence_optimizer,
            design_schedule,
            record_sequence_update=record_sequence_update,
            select_best_round=select_best_round,
            select_filtered_round=select_filtered_round,
            reference_predictions=reference_predictions,
            first_sequence_update=first_sequence_update,
            refresh_reference_predictions=refresh_reference_predictions,
        )

    sequence_updates = first_sequence_update
    best_design_loss: float | None = None
    best_protein_states: ProteinStates = protein_states
    best_predictions: StructurePredictions | None = None
    measured_predictions: StructurePredictions | None = None

    # Pending previous step waiting for scalar loss readback + recording while current step runs on GPU.
    pending: tuple[ProteinStates, ProteinStates, dict[str, DesignLoss], StructurePredictions, Array, int] | None = None

    def _retire_pending(item) -> bool:
        nonlocal best_design_loss, best_protein_states, best_predictions, measured_predictions
        p_states, p_active_states, p_active_losses, p_preds, p_graph_loss, p_step_num = item
        loss_val = float(p_graph_loss)
        if not math.isfinite(loss_val):
            loss_val = float(
                weighted_design_loss(
                    p_active_losses, p_active_states, {**p_preds, **(reference_predictions or {})}
                )
            )
        if not math.isfinite(loss_val):
            return False
        measured_predictions = p_preds
        if is_single_target_mt:
            design_schedule.record_stage_peak(p_preds)
        if select_best_round and (best_design_loss is None or loss_val < best_design_loss):
            best_design_loss, best_protein_states, best_predictions = (loss_val, p_states, p_preds)
        if record_sequence_update is not None:
            record_sequence_update(p_step_num, p_preds)
        return True

    while not design_schedule.is_complete(None):
        step_states = protein_states
        active_protein_states = design_schedule.select_protein_states(step_states, None)
        softmax_weight, one_hot_weight, temperature, logit_scale = sequence_optimizer.sequence_parameters()
        active_losses = losses_for_active_states(losses, active_protein_states)

        # Enqueue AF2 forward + loss + backward asynchronously on GPU.
        predictions, chain_gradients, graph_design_loss = design_model.sequence_gradients(
            active_protein_states,
            active_losses,
            softmax_weight=softmax_weight,
            one_hot_weight=one_hot_weight,
            temperature=temperature,
            logit_scale=logit_scale,
            reference_predictions=reference_predictions,
        )

        # Enqueue optimizer update asynchronously on GPU BEFORE syncing previous step's scalar loss.
        accumulated = {name: [grad] for name, grad in chain_gradients.items()}
        protein_states = transfer_binder_sequences(
            step_states, sequence_optimizer.update_sequence(active_protein_states, accumulated)
        )
        design_schedule.record_sequence_update()
        sequence_updates += 1

        # Retire step t-1 on host while step t is executing on GPU.
        if pending is not None:
            if not _retire_pending(pending):
                pending = None
                break

        pending = (step_states, active_protein_states, active_losses, predictions, graph_design_loss, sequence_updates)

    if pending is not None:
        _retire_pending(pending)

    return (best_protein_states, best_predictions) if best_predictions is not None else (protein_states, measured_predictions)
