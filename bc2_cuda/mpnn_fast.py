"""Fixed-batch jax.vmap ProteinMPNN wrapper eliminating XLA recompiles on candidate redraws."""
from __future__ import annotations

import jax
import jax.numpy as jnp

from bindcraft.af2 import padded_prediction_complex
from bindcraft.prediction import (
    concatenate_chain_arrays,
    split_residue_arrays_by_chain,
)
from bindcraft.protein import Protein, ResidueFlags, StructurePrediction, has_residue_flag
from bindcraft.proteinmpnn import ProteinMPNNSequenceModel, tied_chain_residue_groups


def _next_batch_bucket(count: int, min_bucket: int = 8) -> int:
    if count <= 1:
        return 1
    b = min_bucket
    while b < count:
        b *= 2
    return b


class FastProteinMPNNModel(ProteinMPNNSequenceModel):
    """ProteinMPNNSequenceModel that pads vmap batch sizes to fixed buckets.

    Upstream BindCraft2 calls `predict_candidates(..., candidate_count=remaining)` inside
    `distinct_sequence_candidates`, which shrinks `candidate_count` on duplicate redraws
    (e.g. 8 -> 3 -> 1) and triggers fresh XLA compilations for every new batch size.
    Padding the key batch to a fixed bucket while preserving the exact first `candidate_count`
    keys and `self.key` state produces bit-identical sequences with zero redraw recompiles.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._shape_batch_buckets: dict[tuple, int] = {}

    def _predict_complex(
        self,
        protein_complex: dict[str, Protein],
        tied_residue_groups: tuple = (),
        chain_groups: tuple[tuple[str, ...], ...] = (),
        candidate_count: int = 1,
    ) -> list[StructurePrediction]:
        chain_names = tuple(sorted(protein_complex))
        true_lengths = tuple(len(protein_complex[name]) for name in chain_names)
        padded_complex = padded_prediction_complex(
            protein_complex, self.length_bucket_size, self.target_pad_length
        )
        chain_lengths = tuple(len(padded_complex[name]) for name in chain_names)
        chain_arrays = concatenate_chain_arrays(
            chain_names, padded_complex, "atoms", "atom_mask", "residue_index", "flags", "sequence"
        )
        atoms = chain_arrays["atoms"]
        atom_mask = chain_arrays["atom_mask"]
        residue_index = chain_arrays["residue_index"]
        flags = chain_arrays["flags"]
        sequence = chain_arrays["sequence"].astype(jnp.float32)
        fixed_residue_mask = jnp.logical_not(has_residue_flag(flags, ResidueFlags.DESIGN))

        # Preserve exact RNG state & first `candidate_count` keys for 1:1 parity with upstream.
        self.key, *sampling_random_keys = jax.random.split(self.key, candidate_count + 1)

        resolved_tied = tied_residue_groups or tied_chain_residue_groups(
            chain_names, chain_lengths, chain_groups or self.multi_chain_binders
        )
        shape_key = (chain_lengths, resolved_tied)
        prev_bucket = self._shape_batch_buckets.get(shape_key, 0)
        if candidate_count <= prev_bucket:
            batch_size = prev_bucket
        else:
            batch_size = _next_batch_bucket(candidate_count)
            self._shape_batch_buckets[shape_key] = batch_size

        if batch_size > candidate_count:
            pad_keys = list(jax.random.split(sampling_random_keys[-1], batch_size - candidate_count))
            batched_keys = jnp.stack([*sampling_random_keys, *pad_keys])
        else:
            batched_keys = jnp.stack(sampling_random_keys)

        compiled_sequence_prediction = self._compiled_complex_prediction(chain_lengths, resolved_tied)
        updated_sequence, sequence_negative_log_likelihood, sequence_recovery = compiled_sequence_prediction(
            self.model_parameters,
            batched_keys,
            atoms,
            atom_mask,
            residue_index,
            sequence,
            fixed_residue_mask,
            jnp.asarray(self.temperature),
        )
        redesigned_chain_arrays = [
            split_residue_arrays_by_chain(chain_names, chain_lengths, sequence=updated_sequence[idx])
            for idx in range(candidate_count)
        ]
        return [
            StructurePrediction(
                protein_complex={
                    name: protein_complex[name].replace(sequence=candidate[name]["sequence"][:true_length])
                    for name, true_length in zip(chain_names, true_lengths)
                },
                metrics={
                    "score": sequence_negative_log_likelihood[idx],
                    "seqid": sequence_recovery[idx],
                },
            )
            for idx, candidate in enumerate(redesigned_chain_arrays)
        ]
