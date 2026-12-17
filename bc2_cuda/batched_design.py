"""Batched B-trajectory differentiable CUDA AlphaFold 2 design trunk and campaign runner.

Fuses `B` independent binder trajectories (sharing the same target protein and complex length `L`)
into ONE Evoformer forward and backward pass via `bc2_af2_design_fwd_batched` /
`bc2_af2_design_bwd_batched`, amortizing all 93M frozen AF2 weight loads B-fold with zero accuracy
loss compared to independent B=1 trajectories.
"""
from __future__ import annotations

import math
import os
import time
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from bindcraft.af2 import (
    DEFAULT_LENGTH_BUCKET,
    align_prediction_to_target_template,
    alphafold_prediction_metrics,
    canonical_chain_names,
    canonical_state_names,
    cyclic_sequence_offsets,
    interface_asym_ids,
    monomer_chain_break_indices,
    prepare_design_sequence_features,
    protein_state_shapes,
    real_residue_positions,
    renamed_protein_states,
    residue_entity_ids,
    target_template_features,
    trim_padded_metrics,
)
from bindcraft.loss import (
    DesignLoss,
    frozen_interface_arguments,
    renamed_loss_name,
    renamed_state_losses,
    weighted_design_loss,
)
from bindcraft.prediction import (
    CompiledModelCache,
    collect_shared_chains,
    concatenate_chain_arrays,
    residue_chain_ids,
    split_residue_arrays_by_chain,
)
from bindcraft.protein import (
    Protein,
    ProteinStates,
    StructurePrediction,
    StructurePredictions,
    real_residue_weights,
)

from bc2_cuda.design_step import BC2DesignModel, _ensure_design_ffi_registered
from bc2_cuda.predictor import _PAE_BREAKS_NP, _template_1d_features
from bc2_cuda.runtime import ensure_cueq_env, maybe_release_design_workspace, pad_design_states_aligned


_BATCHED_DESIGN_FFI_REGISTERED = False


def _ensure_batched_design_ffi_registered() -> None:
    global _BATCHED_DESIGN_FFI_REGISTERED
    ensure_cueq_env()
    from bc2_cuda import _core

    _ensure_design_ffi_registered()
    if not _BATCHED_DESIGN_FFI_REGISTERED:
        jax.ffi.register_ffi_target(
            "bc2_af2_design_fwd_batched",
            _core.design_fwd_batched_ffi_capsule(),
            platform="CUDA",
        )
        jax.ffi.register_ffi_target(
            "bc2_af2_design_bwd_batched",
            _core.design_bwd_batched_ffi_capsule(),
            platform="CUDA",
        )
        _BATCHED_DESIGN_FFI_REGISTERED = True


def make_batched_differentiable_af2_trunk(
    model_id: int,
    B: int,
    L: int,
    num_recycle: int,
    use_bf16: bool = True,
    mask_template_interchain: bool = True,
    dropout: bool = False,
) -> Callable:
    """Build a @jax.custom_vjp batched CUDA AF2 trunk for fixed (model_id, B, L, num_recycle)."""
    _ensure_batched_design_ffi_registered()

    fwd_ffi = jax.ffi.ffi_call(
        "bc2_af2_design_fwd_batched",
        (
            jax.ShapeDtypeStruct((B, L, 37, 3), jnp.float32),   # out_atom37
            jax.ShapeDtypeStruct((B, L, 37), jnp.float32),      # out_atom37_mask
            jax.ShapeDtypeStruct((B, L, 50), jnp.float32),      # out_plddt
            jax.ShapeDtypeStruct((B, L, L, 64), jnp.float32),   # out_pae
            jax.ShapeDtypeStruct((B, L, L, 64), jnp.float32),   # out_distogram
            jax.ShapeDtypeStruct((B, L, 37), jnp.float32),      # out_exp_res
            jax.ShapeDtypeStruct((B, L, 256), jnp.float32),     # out_prev_row
            jax.ShapeDtypeStruct((B, L, L, 128), jnp.float32),  # out_prev_pair
            jax.ShapeDtypeStruct((B, L, 37, 3), jnp.float32),   # out_prev_pos
            jax.ShapeDtypeStruct((2,), jnp.int32),              # out_tape_id
        ),
        vmap_method="sequential",
    )

    bwd_ffi = jax.ffi.ffi_call(
        "bc2_af2_design_bwd_batched",
        (
            jax.ShapeDtypeStruct((B, L, 21), jnp.float32),      # out_d_target_feat
            jax.ShapeDtypeStruct((B, 1, L, 49), jnp.float32),   # out_d_msa_feat
        ),
        vmap_method="sequential",
    )

    @jax.custom_vjp
    def _trunk(
        target_feat: Array,
        msa_feat: Array,
        aatype: Array,
        residue_index: Array,
        offset: Array,
        asym_id: Array,
        entity_id: Array,
        sym_id: Array,
        seq_mask: Array,
        msa_mask: Array,
        t_aatype: Array,
        t_pos: Array,
        t_mask: Array,
        t1d_feat: Array,
        t1d_mask: Array,
        drop_seed: Array,
    ):
        (
            atom37,
            atom37_mask,
            plddt,
            pae,
            dgram,
            exp_res,
            _prev_row,
            _prev_pair,
            _prev_pos,
            _tape_id,
        ) = fwd_ffi(
            target_feat,
            msa_feat,
            aatype,
            residue_index,
            offset,
            asym_id,
            entity_id,
            sym_id,
            seq_mask,
            msa_mask,
            t_aatype,
            t_pos,
            t_mask,
            t1d_feat,
            t1d_mask,
            drop_seed,
            model_id=np.int32(model_id),
            num_recycle=np.int32(num_recycle),
            use_bf16=bool(use_bf16),
            mask_template_interchain=bool(mask_template_interchain),
            dropout=bool(dropout),
        )
        return atom37, atom37_mask, plddt, pae, dgram, exp_res

    def _trunk_fwd(
        target_feat: Array,
        msa_feat: Array,
        aatype: Array,
        residue_index: Array,
        offset: Array,
        asym_id: Array,
        entity_id: Array,
        sym_id: Array,
        seq_mask: Array,
        msa_mask: Array,
        t_aatype: Array,
        t_pos: Array,
        t_mask: Array,
        t1d_feat: Array,
        t1d_mask: Array,
        drop_seed: Array,
    ):
        (
            atom37,
            atom37_mask,
            plddt,
            pae,
            dgram,
            exp_res,
            prev_row,
            prev_pair,
            prev_pos,
            tape_id,
        ) = fwd_ffi(
            target_feat,
            msa_feat,
            aatype,
            residue_index,
            offset,
            asym_id,
            entity_id,
            sym_id,
            seq_mask,
            msa_mask,
            t_aatype,
            t_pos,
            t_mask,
            t1d_feat,
            t1d_mask,
            drop_seed,
            model_id=np.int32(model_id),
            num_recycle=np.int32(num_recycle),
            use_bf16=bool(use_bf16),
            mask_template_interchain=bool(mask_template_interchain),
            dropout=bool(dropout),
        )
        residuals = (
            target_feat,
            msa_feat,
            aatype,
            residue_index,
            offset,
            asym_id,
            entity_id,
            sym_id,
            seq_mask,
            msa_mask,
            t_aatype,
            t_pos,
            t_mask,
            t1d_feat,
            t1d_mask,
            prev_row,
            prev_pair,
            prev_pos,
            drop_seed,
            tape_id,
        )
        return (atom37, atom37_mask, plddt, pae, dgram, exp_res), residuals

    def _trunk_bwd(residuals, cotangents):
        (
            target_feat,
            msa_feat,
            aatype,
            residue_index,
            offset,
            asym_id,
            entity_id,
            sym_id,
            seq_mask,
            msa_mask,
            t_aatype,
            t_pos,
            t_mask,
            t1d_feat,
            t1d_mask,
            prev_row,
            prev_pair,
            prev_pos,
            drop_seed,
            tape_id,
        ) = residuals
        g_atom37, _g_atom37_mask, g_plddt, g_pae, g_dgram, g_exp_res = cotangents

        d_target_feat, d_msa_feat = bwd_ffi(
            target_feat,
            msa_feat,
            aatype,
            residue_index,
            offset,
            asym_id,
            entity_id,
            sym_id,
            seq_mask,
            msa_mask,
            t_aatype,
            t_pos,
            t_mask,
            t1d_feat,
            t1d_mask,
            prev_row,
            prev_pair,
            prev_pos,
            drop_seed,
            tape_id,
            jnp.asarray(g_atom37, dtype=jnp.float32),
            jnp.asarray(g_plddt, dtype=jnp.float32),
            jnp.asarray(g_pae, dtype=jnp.float32),
            jnp.asarray(g_dgram, dtype=jnp.float32),
            jnp.asarray(g_exp_res, dtype=jnp.float32),
            model_id=np.int32(model_id),
            use_bf16=bool(use_bf16),
            mask_template_interchain=bool(mask_template_interchain),
            dropout=bool(dropout),
        )
        return (
            d_target_feat,
            d_msa_feat,
            None,  # aatype
            None,  # residue_index
            None,  # offset
            None,  # asym_id
            None,  # entity_id
            None,  # sym_id
            jnp.zeros_like(seq_mask),
            jnp.zeros_like(msa_mask),
            None,  # t_aatype
            jnp.zeros_like(t_pos),
            jnp.zeros_like(t_mask),
            jnp.zeros_like(t1d_feat),
            jnp.zeros_like(t1d_mask),
            None,  # drop_seed
        )

    _trunk.defvjp(_trunk_fwd, _trunk_bwd)
    return _trunk


class BC2BatchedDesignModel(BC2DesignModel):
    """Batched B-trajectory CUDA differentiable design model sharing resident weights."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        _ensure_batched_design_ffi_registered()
        cache_cap = max(1, getattr(self.gradient_compile_cache, "max_size", 64))
        self.batched_gradient_compile_cache = CompiledModelCache(cache_cap)
        self._batched_feat_fwd_cache = CompiledModelCache(cache_cap)
        self._batched_feat_bwd_cache = CompiledModelCache(cache_cap)
        self._batched_loss_vjp_cache = CompiledModelCache(cache_cap)
        self._batched_trunk_fwd_cache = CompiledModelCache(max(cache_cap, 64))
        self._batched_trunk_bwd_cache = CompiledModelCache(max(cache_cap, 64))

    def _compiled_batched_trunk_ops(self, model_id: int, B: int, L: int, dropout: bool) -> tuple[Callable, Callable]:
        fwd_key = (model_id, B, L, self.num_recycle, self.use_bf16, dropout)
        fwd_fn = self._batched_trunk_fwd_cache.get(fwd_key)
        if fwd_fn is None:
            _ensure_batched_design_ffi_registered()
            fwd_ffi = jax.ffi.ffi_call(
                "bc2_af2_design_fwd_batched",
                (
                    jax.ShapeDtypeStruct((B, L, 37, 3), jnp.float32),
                    jax.ShapeDtypeStruct((B, L, 37), jnp.float32),
                    jax.ShapeDtypeStruct((B, L, 50), jnp.float32),
                    jax.ShapeDtypeStruct((B, L, L, 64), jnp.float32),
                    jax.ShapeDtypeStruct((B, L, L, 64), jnp.float32),
                    jax.ShapeDtypeStruct((B, L, 37), jnp.float32),
                    jax.ShapeDtypeStruct((B, L, 256), jnp.float32),
                    jax.ShapeDtypeStruct((B, L, L, 128), jnp.float32),
                    jax.ShapeDtypeStruct((B, L, 37, 3), jnp.float32),
                    jax.ShapeDtypeStruct((2,), jnp.int32),
                ),
                vmap_method="sequential",
            )
            num_recycle = self.num_recycle
            use_bf16 = self.use_bf16

            @jax.jit
            def _run_fwd(
                target_feat, msa_feat, aatype, res_idx, offset, asym_id, entity_id,
                sym_id, seq_mask, msa_mask, t_aatype, t_pos, t_mask, t1d_feat, t1d_mask, drop_seed,
            ):
                return fwd_ffi(
                    target_feat, msa_feat, aatype, res_idx, offset, asym_id, entity_id,
                    sym_id, seq_mask, msa_mask, t_aatype, t_pos, t_mask, t1d_feat, t1d_mask, drop_seed,
                    model_id=np.int32(model_id),
                    num_recycle=np.int32(num_recycle),
                    use_bf16=bool(use_bf16),
                    mask_template_interchain=True,
                    dropout=bool(dropout),
                )

            self._batched_trunk_fwd_cache.set(fwd_key, _run_fwd)
            fwd_fn = _run_fwd

        bwd_key = (model_id, B, L, self.use_bf16, dropout)
        bwd_fn = self._batched_trunk_bwd_cache.get(bwd_key)
        if bwd_fn is None:
            _ensure_batched_design_ffi_registered()
            bwd_ffi = jax.ffi.ffi_call(
                "bc2_af2_design_bwd_batched",
                (
                    jax.ShapeDtypeStruct((B, L, 21), jnp.float32),
                    jax.ShapeDtypeStruct((B, 1, L, 49), jnp.float32),
                ),
                vmap_method="sequential",
            )
            use_bf16 = self.use_bf16

            @jax.jit
            def _run_bwd(
                target_feat, msa_feat, aatype, res_idx, offset, asym_id, entity_id,
                sym_id, seq_mask, msa_mask, t_aatype, t_pos, t_mask, t1d_feat, t1d_mask,
                prev_row, prev_pair, prev_pos, drop_seed, tape_id,
                g_atom37, g_plddt, g_pae, g_dgram, g_exp_res,
            ):
                return bwd_ffi(
                    target_feat, msa_feat, aatype, res_idx, offset, asym_id, entity_id,
                    sym_id, seq_mask, msa_mask, t_aatype, t_pos, t_mask, t1d_feat, t1d_mask,
                    prev_row, prev_pair, prev_pos, drop_seed, tape_id,
                    jnp.asarray(g_atom37, dtype=jnp.float32),
                    jnp.asarray(g_plddt, dtype=jnp.float32),
                    jnp.asarray(g_pae, dtype=jnp.float32),
                    jnp.asarray(g_dgram, dtype=jnp.float32),
                    jnp.asarray(g_exp_res, dtype=jnp.float32),
                    model_id=np.int32(model_id),
                    use_bf16=bool(use_bf16),
                    mask_template_interchain=True,
                    dropout=bool(dropout),
                )

            self._batched_trunk_bwd_cache.set(bwd_key, _run_bwd)
            bwd_fn = _run_bwd

        return fwd_fn, bwd_fn

    def _compiled_batched_stages(
        self,
        is_multimer: bool,
        has_templates: bool,
        batch_size: int,
        complex_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...],
        losses: dict[str, DesignLoss],
    ) -> tuple[Callable, Callable, Callable]:
        """Return model/dropout-independent (feat_fwd, loss_vjp, feat_bwd) JITs for batched design."""
        if len(complex_shapes) != 1:
            raise ValueError("BC2BatchedDesignModel requires single-state complex_shapes")

        state_name, state_chain_names, chain_lengths = complex_shapes[0]
        L = sum(chain_lengths)
        arch_sig = (is_multimer, has_templates)
        feat_key = (
            arch_sig,
            int(batch_size),
            complex_shapes,
            self.multi_chain_binders,
            self.target_flexibility,
            self.cyclic_offset_mode,
        )
        feat_fwd = self._batched_feat_fwd_cache.get(feat_key)
        feat_bwd = self._batched_feat_bwd_cache.get(feat_key)
        if feat_fwd is None or feat_bwd is None:
            multi_chain_binders = self.multi_chain_binders
            target_flexibility = self.target_flexibility
            cyclic_offset_mode = self.cyclic_offset_mode
            aa_bias = self.amino_acid_bias

            def _batched_seq_to_target_msa(batched_sequences, flags, softmax_weight, one_hot_weight, temperature, logit_scale):
                concat_seqs = jnp.concatenate([batched_sequences[c] for c in state_chain_names], axis=1)

                def _prep_one(seq_one: Array):
                    seq_feat, seq_prof = prepare_design_sequence_features(
                        seq_one, flags, softmax_weight, one_hot_weight, temperature, logit_scale, aa_bias
                    )
                    target_feat_one = jnp.pad(seq_feat.astype(jnp.float32), [[0, 0], [0, 1]])
                    msa_feat_one = (
                        jnp.zeros((1, L, 49), dtype=jnp.float32)
                        .at[:, :, 0:20]
                        .set(seq_feat[None].astype(jnp.float32))
                        .at[:, :, 25:45]
                        .set(seq_prof[None].astype(jnp.float32))
                    )
                    return target_feat_one, msa_feat_one, seq_feat

                return jax.vmap(_prep_one)(concat_seqs)

            @jax.jit
            def _feat_fwd(batched_sequences, template, softmax_weight, one_hot_weight, temperature, logit_scale):
                atoms = template["atoms"]
                atom_mask = template["atom_mask"]
                flags = template["flags"]
                residue_index = template["residue_index"]
                asym_id = residue_chain_ids(chain_lengths)
                entity_id = residue_entity_ids(state_chain_names, chain_lengths, multi_chain_binders)
                res_idx = (
                    monomer_chain_break_indices(chain_lengths, residue_index)
                    if (not is_multimer and len(state_chain_names) > 1)
                    else residue_index
                )
                seq_mask = real_residue_weights(flags)
                msa_mask = (jnp.ones((1, L), dtype=jnp.float32) * seq_mask[None]).astype(jnp.float32)
                offset = cyclic_sequence_offsets(res_idx, asym_id, flags, seq_mask, cyclic_offset_mode)
                target_feat_b, msa_feat_b, seq_feat_b = _batched_seq_to_target_msa(
                    batched_sequences, flags, softmax_weight, one_hot_weight, temperature, logit_scale
                )
                aatype_b = jax.lax.stop_gradient(seq_feat_b.argmax(-1).astype(jnp.int32))
                tmpl = target_template_features(aatype_b[0], atoms, atom_mask, flags, res_idx, target_flexibility)
                t_aatype = tmpl["template_aatype"].astype(jnp.int32)
                t_pos = tmpl["template_all_atom_positions"].astype(jnp.float32)
                t_mask = tmpl["template_all_atom_mask"].astype(jnp.float32)
                if has_templates:
                    t1d_feat, t1d_mask = _template_1d_features(t_aatype, t_pos, t_mask, is_multimer)
                else:
                    t1d_feat = jnp.zeros((1, L, 1), dtype=jnp.float32)
                    t1d_mask = jnp.zeros((1, L), dtype=jnp.float32)
                return (
                    target_feat_b,
                    msa_feat_b,
                    aatype_b,
                    res_idx.astype(jnp.int32),
                    offset.astype(jnp.int32),
                    asym_id.astype(jnp.int32),
                    entity_id.astype(jnp.int32),
                    asym_id.astype(jnp.int32),
                    seq_mask.astype(jnp.float32),
                    msa_mask,
                    t_aatype,
                    t_pos,
                    t_mask,
                    t1d_feat,
                    t1d_mask,
                )

            @jax.jit
            def _feat_bwd(
                batched_sequences,
                flags,
                softmax_weight,
                one_hot_weight,
                temperature,
                logit_scale,
                d_target_feat_b,
                d_msa_feat_b,
                d_sequences_direct,
            ):
                def _f(seqs):
                    tf, mf, _ = _batched_seq_to_target_msa(
                        seqs, flags, softmax_weight, one_hot_weight, temperature, logit_scale
                    )
                    return tf, mf

                _, vjp_fn = jax.vjp(_f, batched_sequences)
                (d_sequences_trunk,) = vjp_fn((d_target_feat_b, d_msa_feat_b))
                return {c: d_sequences_direct[c] + d_sequences_trunk[c] for c in batched_sequences}

            self._batched_feat_fwd_cache.set(feat_key, _feat_fwd)
            self._batched_feat_bwd_cache.set(feat_key, _feat_bwd)
            feat_fwd, feat_bwd = _feat_fwd, _feat_bwd

        loss_signature = tuple((name, losses[name].function, losses[name].required_states) for name in sorted(losses))
        loss_key = (arch_sig, int(batch_size), complex_shapes, loss_signature)
        loss_vjp = self._batched_loss_vjp_cache.get(loss_key)
        if loss_vjp is None:
            pae_breaks = jnp.asarray(_PAE_BREAKS_NP, dtype=jnp.float32)
            iface_asym = interface_asym_ids(state_chain_names, chain_lengths)

            def _batched_loss_from_trunk(
                batched_sequences,
                trunk_diff_outputs,
                atom37_mask_f_b,
                template,
                weights,
                frozen_interfaces,
            ):
                atom37_b, plddt_b, pae_b, dgram_b, exp_res_b = trunk_diff_outputs
                atoms = template["atoms"]
                atom_mask = template["atom_mask"]
                flags = template["flags"]
                residue_index = template["residue_index"]
                seq_mask = real_residue_weights(flags)
                concat_seqs = jnp.concatenate([batched_sequences[c] for c in state_chain_names], axis=1)

                def _score_one(seq_one, atom37, atom37_mask_f, plddt_logits, pae_logits, dgram_logits, exp_res_logits):
                    af_outputs = {
                        "predicted_lddt": {"logits": plddt_logits},
                        "predicted_aligned_error": {"logits": pae_logits, "breaks": pae_breaks},
                        "experimentally_resolved": {"logits": exp_res_logits},
                        "distogram": {"logits": dgram_logits},
                    }
                    pred_pos = atom37.astype(jnp.float16)
                    pred_mask = atom37_mask_f.astype(bool)
                    metrics = alphafold_prediction_metrics(af_outputs, seq_mask, iface_asym)
                    pred_pos = align_prediction_to_target_template(pred_pos, pred_mask, atoms, atom_mask, flags)
                    input_chain_arrays = split_residue_arrays_by_chain(
                        state_chain_names,
                        chain_lengths,
                        sequence=seq_one,
                        atoms=atoms,
                        atom_mask=atom_mask,
                        flags=flags,
                        residue_index=residue_index,
                    )
                    pred_chain_arrays = split_residue_arrays_by_chain(
                        state_chain_names,
                        chain_lengths,
                        atoms=pred_pos,
                        atom_mask=pred_mask,
                    )
                    input_complex = {name: Protein(**input_chain_arrays[name]) for name in state_chain_names}
                    pred_complex = {
                        name: input_complex[name].replace(**pred_chain_arrays[name]) for name in state_chain_names
                    }
                    protein_states_one = {state_name: input_complex}
                    predictions_one = {
                        state_name: StructurePrediction(protein_complex=pred_complex, metrics=dict(metrics))
                    }
                    weighted_losses = {
                        name: weights[name]
                        * entry.function(protein_states_one, predictions_one, **frozen_interfaces.get(name, {}))
                        for name, entry in losses.items()
                    }
                    total_loss_one = (
                        sum(weighted_losses.values()) if weighted_losses else jnp.asarray(0.0, dtype=jnp.float32)
                    )
                    metrics_out = dict(metrics)
                    for name in losses:
                        metrics_out[name] = weighted_losses[name]
                    return total_loss_one, pred_pos, pred_mask, metrics_out

                losses_b, pred_pos_b, pred_mask_b, metrics_b = jax.vmap(_score_one)(
                    concat_seqs, atom37_b, atom37_mask_f_b, plddt_b, pae_b, dgram_b, exp_res_b
                )
                return jnp.sum(losses_b), (losses_b, pred_pos_b, pred_mask_b, metrics_b)

            loss_vjp = jax.jit(jax.value_and_grad(_batched_loss_from_trunk, argnums=(0, 1), has_aux=True))
            self._batched_loss_vjp_cache.set(loss_key, loss_vjp)

        return feat_fwd, loss_vjp, feat_bwd

    def _compiled_batched_sequence_gradients(
        self,
        model: str,
        batch_size: int,
        complex_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...],
        losses: dict[str, DesignLoss],
    ) -> Callable:
        model_id = self.model_ids[model]
        ckpt = self.checkpoints[model]
        loss_signature = tuple((name, losses[name].function, losses[name].required_states) for name in sorted(losses))
        cache_key = (
            model_id,
            int(batch_size),
            complex_shapes,
            loss_signature,
            self.multi_chain_binders,
            self.num_recycle,
            self.target_flexibility,
            self.cyclic_offset_mode,
            self.use_bf16,
            self.dropout,
        )
        cached = self.batched_gradient_compile_cache.get(cache_key)
        if cached is not None:
            return cached

        if len(complex_shapes) != 1:
            raise ValueError("BC2BatchedDesignModel requires single-state complex_shapes")

        state_name, state_chain_names, chain_lengths = complex_shapes[0]
        L = sum(chain_lengths)
        is_multimer = ckpt.is_multimer
        has_templates = ckpt.has_templates
        pae_breaks = jnp.asarray(_PAE_BREAKS_NP, dtype=jnp.float32)

        trunk_fn = make_batched_differentiable_af2_trunk(
            model_id=model_id,
            B=int(batch_size),
            L=L,
            num_recycle=self.num_recycle,
            use_bf16=self.use_bf16,
            mask_template_interchain=True,
            dropout=self.dropout,
        )

        def batched_design_loss(
            batched_sequences: dict[str, Array],  # {chain_name: [B, L_chain, 20]}
            template: dict[str, Array],           # shared target/complex geometry
            weights: dict[str, Array],
            frozen_interfaces: dict[str, dict[str, Array]],
            drop_seed: Array,
            softmax_weight: Array,
            one_hot_weight: Array,
            temperature: Array,
            logit_scale: Array,
        ):
            atoms = template["atoms"]
            atom_mask = template["atom_mask"]
            flags = template["flags"]
            residue_index = template["residue_index"]

            asym_id = residue_chain_ids(chain_lengths)
            entity_id = residue_entity_ids(state_chain_names, chain_lengths, self.multi_chain_binders)
            res_idx = (
                monomer_chain_break_indices(chain_lengths, residue_index)
                if (not is_multimer and len(state_chain_names) > 1)
                else residue_index
            )
            seq_mask = real_residue_weights(flags)
            msa_mask = (jnp.ones((1, L), dtype=jnp.float32) * seq_mask[None]).astype(jnp.float32)
            offset = cyclic_sequence_offsets(res_idx, asym_id, flags, seq_mask, self.cyclic_offset_mode)

            # Concatenated sequences across chains: [B, L, 20]
            concat_seqs = jnp.concatenate([batched_sequences[c] for c in state_chain_names], axis=1)

            def _prep_one_seq(seq_one: Array):
                seq_feat, seq_prof = prepare_design_sequence_features(
                    seq_one, flags, softmax_weight, one_hot_weight, temperature, logit_scale, self.amino_acid_bias
                )
                aatype_one = jax.lax.stop_gradient(seq_feat.argmax(-1).astype(jnp.int32))
                target_feat_one = jnp.pad(seq_feat.astype(jnp.float32), [[0, 0], [0, 1]])
                msa_feat_one = (
                    jnp.zeros((1, L, 49), dtype=jnp.float32)
                    .at[:, :, 0:20]
                    .set(seq_feat[None].astype(jnp.float32))
                    .at[:, :, 25:45]
                    .set(seq_prof[None].astype(jnp.float32))
                )
                return target_feat_one, msa_feat_one, aatype_one

            target_feat_b, msa_feat_b, aatype_b = jax.vmap(_prep_one_seq)(concat_seqs)

            # Shared target template features computed ONCE (target positions are identical across B,
            # binder residues are masked out of template_aatype/positions by flags).
            tmpl = target_template_features(
                aatype_b[0], atoms, atom_mask, flags, res_idx, self.target_flexibility
            )
            t_aatype = tmpl["template_aatype"].astype(jnp.int32)
            t_pos = tmpl["template_all_atom_positions"].astype(jnp.float32)
            t_mask = tmpl["template_all_atom_mask"].astype(jnp.float32)
            if has_templates:
                t1d_feat, t1d_mask = _template_1d_features(t_aatype, t_pos, t_mask, is_multimer)
            else:
                t1d_feat = jnp.zeros((1, L, 1), dtype=jnp.float32)
                t1d_mask = jnp.zeros((1, L), dtype=jnp.float32)

            atom37_b, atom37_mask_f_b, plddt_b, pae_b, dgram_b, exp_res_b = trunk_fn(
                target_feat_b,
                msa_feat_b,
                aatype_b,
                res_idx.astype(jnp.int32),
                offset.astype(jnp.int32),
                asym_id.astype(jnp.int32),
                entity_id.astype(jnp.int32),
                asym_id.astype(jnp.int32),
                seq_mask.astype(jnp.float32),
                msa_mask,
                t_aatype,
                t_pos,
                t_mask,
                t1d_feat,
                t1d_mask,
                drop_seed,
            )

            iface_asym = interface_asym_ids(state_chain_names, chain_lengths)

            def _score_one(seq_one, atom37, atom37_mask_f, plddt_logits, pae_logits, dgram_logits, exp_res_logits):
                af_outputs = {
                    "predicted_lddt": {"logits": plddt_logits},
                    "predicted_aligned_error": {"logits": pae_logits, "breaks": pae_breaks},
                    "experimentally_resolved": {"logits": exp_res_logits},
                    "distogram": {"logits": dgram_logits},
                }
                pred_pos = atom37.astype(jnp.float16)
                pred_mask = atom37_mask_f.astype(bool)
                metrics = alphafold_prediction_metrics(af_outputs, seq_mask, iface_asym)
                pred_pos = align_prediction_to_target_template(pred_pos, pred_mask, atoms, atom_mask, flags)

                input_chain_arrays = split_residue_arrays_by_chain(
                    state_chain_names,
                    chain_lengths,
                    sequence=seq_one,
                    atoms=atoms,
                    atom_mask=atom_mask,
                    flags=flags,
                    residue_index=residue_index,
                )
                pred_chain_arrays = split_residue_arrays_by_chain(
                    state_chain_names,
                    chain_lengths,
                    atoms=pred_pos,
                    atom_mask=pred_mask,
                )
                input_complex = {name: Protein(**input_chain_arrays[name]) for name in state_chain_names}
                pred_complex = {
                    name: input_complex[name].replace(**pred_chain_arrays[name]) for name in state_chain_names
                }
                protein_states_one = {state_name: input_complex}
                predictions_one = {
                    state_name: StructurePrediction(protein_complex=pred_complex, metrics=dict(metrics))
                }
                weighted_losses = {
                    name: weights[name]
                    * entry.function(protein_states_one, predictions_one, **frozen_interfaces.get(name, {}))
                    for name, entry in losses.items()
                }
                total_loss_one = (
                    sum(weighted_losses.values()) if weighted_losses else jnp.asarray(0.0, dtype=jnp.float32)
                )
                metrics_out = dict(metrics)
                for name in losses:
                    metrics_out[name] = weighted_losses[name]
                return total_loss_one, pred_pos, pred_mask, metrics_out

            losses_b, pred_pos_b, pred_mask_b, metrics_b = jax.vmap(_score_one)(
                concat_seqs,
                atom37_b,
                atom37_mask_f_b,
                plddt_b,
                pae_b,
                dgram_b,
                exp_res_b,
            )
            # Sum of independent per-trajectory losses: d(sum L_b)/d(seq_k) == d(L_k)/d(seq_k) exactly!
            return jnp.sum(losses_b), (losses_b, pred_pos_b, pred_mask_b, metrics_b)

        compiled_fn = jax.jit(jax.value_and_grad(batched_design_loss, argnums=0, has_aux=True))
        self.batched_gradient_compile_cache.set(cache_key, compiled_fn)
        return compiled_fn

    def batched_sequence_gradients(
        self,
        protein_states_batch: list[ProteinStates],
        losses: dict[str, DesignLoss],
        model: str | None = None,
        softmax_weight: float = 1.0,
        one_hot_weight: float = 0.0,
        temperature: float = 1.0,
        logit_scale: float = 2.0,
        compile_only: bool = False,
    ) -> tuple[list[StructurePredictions], list[dict[str, Array]], Array]:
        """Compute forward predictions and exact per-trajectory sequence gradients for B states in 1 GPU pass."""
        B = len(protein_states_batch)
        if B == 0:
            return [], [], jnp.zeros((0,), dtype=jnp.float32)

        model_name = self._resolve_model_name(model)

        ref_states = protein_states_batch[0]
        _, original_shared_chains = collect_shared_chains(ref_states)
        state_names = canonical_state_names(ref_states)
        chain_names = canonical_chain_names(ref_states, state_names)
        state_source_names = {canonical: name for name, canonical in state_names.items()}
        chain_source_names = {canonical: name for name, canonical in chain_names.items()}
        metric_source_names = {renamed_loss_name(name, state_names): name for name in losses}
        renamed_losses = renamed_state_losses(losses, state_names)

        padded_batch = [
            pad_design_states_aligned(
                renamed_protein_states(ps, state_names, chain_names),
                self.length_bucket_size,
                self.target_pad_length,
            )
            for ps in protein_states_batch
        ]
        complex_shapes = protein_state_shapes(padded_batch[0])
        canonical_state, canonical_chains, chain_lengths = complex_shapes[0]
        shared_chain_names, shared_chains0 = collect_shared_chains(padded_batch[0])

        batched_sequences = {
            cname: jnp.stack(
                [collect_shared_chains(pb)[1][cname].sequence for pb in padded_batch],
                axis=0,
            )
            for cname in shared_chain_names
        }
        template = concatenate_chain_arrays(
            canonical_chains, padded_batch[0][canonical_state], "atoms", "atom_mask", "flags", "residue_index"
        )
        weights = {name: jnp.asarray(entry.weight, dtype=jnp.float32) for name, entry in renamed_losses.items()}
        frozen_interfaces = frozen_interface_arguments(renamed_losses, shared_chains0)

        self.key, subkey = jax.random.split(self.key)
        drop_seed = jax.random.bits(subkey, (2,), dtype=jnp.uint32).view(jnp.int32)

        sw_arr = jnp.asarray(softmax_weight, dtype=jnp.float32)
        oh_arr = jnp.asarray(one_hot_weight, dtype=jnp.float32)
        t_arr = jnp.asarray(temperature, dtype=jnp.float32)
        ls_arr = jnp.asarray(logit_scale, dtype=jnp.float32)

        model_id = self.model_ids[model_name]
        ckpt = self.checkpoints[model_name]
        L = sum(chain_lengths)
        feat_fwd, loss_vjp, feat_bwd = self._compiled_batched_stages(
            ckpt.is_multimer, ckpt.has_templates, B, complex_shapes, renamed_losses
        )
        trunk_fwd_op, trunk_bwd_op = self._compiled_batched_trunk_ops(model_id, B, L, self.dropout)
        if compile_only:
            feat_fwd.lower(batched_sequences, template, sw_arr, oh_arr, t_arr, ls_arr).compile()
            rf0 = ckpt.tmpl_row_features if ckpt.has_templates else 1
            abs_feat = (
                jax.ShapeDtypeStruct((B, L, 21), jnp.float32),
                jax.ShapeDtypeStruct((B, 1, L, 49), jnp.float32),
                jax.ShapeDtypeStruct((B, L), jnp.int32),
                jax.ShapeDtypeStruct((L,), jnp.int32),
                jax.ShapeDtypeStruct((L, L), jnp.int32),
                jax.ShapeDtypeStruct((L,), jnp.int32),
                jax.ShapeDtypeStruct((L,), jnp.int32),
                jax.ShapeDtypeStruct((L,), jnp.int32),
                jax.ShapeDtypeStruct((L,), jnp.float32),
                jax.ShapeDtypeStruct((1, L), jnp.float32),
                jax.ShapeDtypeStruct((1, L), jnp.int32),
                jax.ShapeDtypeStruct((1, L, 37, 3), jnp.float32),
                jax.ShapeDtypeStruct((1, L, 37), jnp.float32),
                jax.ShapeDtypeStruct((1, L, rf0), jnp.float32),
                jax.ShapeDtypeStruct((1, L), jnp.float32),
            )
            trunk_fwd_op.lower(*abs_feat, drop_seed).compile()
            abs_trunk_diff = (
                jax.ShapeDtypeStruct((B, L, 37, 3), jnp.float32),
                jax.ShapeDtypeStruct((B, L, 50), jnp.float32),
                jax.ShapeDtypeStruct((B, L, L, 64), jnp.float32),
                jax.ShapeDtypeStruct((B, L, L, 64), jnp.float32),
                jax.ShapeDtypeStruct((B, L, 37), jnp.float32),
            )
            loss_vjp.lower(
                batched_sequences,
                abs_trunk_diff,
                jax.ShapeDtypeStruct((B, L, 37), jnp.float32),
                template,
                weights,
                frozen_interfaces,
            ).compile()
            trunk_bwd_op.lower(
                *abs_feat,
                jax.ShapeDtypeStruct((B, L, 256), jnp.float32),
                jax.ShapeDtypeStruct((B, L, L, 128), jnp.float32),
                jax.ShapeDtypeStruct((B, L, 37, 3), jnp.float32),
                drop_seed,
                jax.ShapeDtypeStruct((2,), jnp.int32),
                *abs_trunk_diff,
            ).compile()
            abs_dseq = {c: jax.ShapeDtypeStruct(a.shape, a.dtype) for c, a in batched_sequences.items()}
            feat_bwd.lower(
                batched_sequences,
                template["flags"],
                sw_arr,
                oh_arr,
                t_arr,
                ls_arr,
                jax.ShapeDtypeStruct((B, L, 21), jnp.float32),
                jax.ShapeDtypeStruct((B, 1, L, 49), jnp.float32),
                abs_dseq,
            ).compile()
            return [], [], jnp.zeros((B,), dtype=jnp.float32)

        (
            target_feat_b,
            msa_feat_b,
            aatype_b,
            res_idx,
            offset,
            asym_id,
            entity_id,
            sym_id,
            seq_mask,
            msa_mask,
            t_aatype,
            t_pos,
            t_mask,
            t1d_feat,
            t1d_mask,
        ) = feat_fwd(batched_sequences, template, sw_arr, oh_arr, t_arr, ls_arr)

        (
            atom37_b,
            atom37_mask_f_b,
            plddt_b,
            pae_b,
            dgram_b,
            exp_res_b,
            prev_row_b,
            prev_pair_b,
            prev_pos_b,
            tape_id,
        ) = trunk_fwd_op(
            target_feat_b,
            msa_feat_b,
            aatype_b,
            res_idx,
            offset,
            asym_id,
            entity_id,
            sym_id,
            seq_mask,
            msa_mask,
            t_aatype,
            t_pos,
            t_mask,
            t1d_feat,
            t1d_mask,
            drop_seed,
        )

        (_sum_loss, (losses_b, pred_pos_b, pred_mask_b, metrics_b)), (d_sequences_direct, trunk_cotangents) = loss_vjp(
            batched_sequences,
            (atom37_b, plddt_b, pae_b, dgram_b, exp_res_b),
            atom37_mask_f_b,
            template,
            weights,
            frozen_interfaces,
        )
        g_atom37, g_plddt, g_pae, g_dgram, g_exp_res = trunk_cotangents

        d_target_feat_b, d_msa_feat_b = trunk_bwd_op(
            target_feat_b,
            msa_feat_b,
            aatype_b,
            res_idx,
            offset,
            asym_id,
            entity_id,
            sym_id,
            seq_mask,
            msa_mask,
            t_aatype,
            t_pos,
            t_mask,
            t1d_feat,
            t1d_mask,
            prev_row_b,
            prev_pair_b,
            prev_pos_b,
            drop_seed,
            tape_id,
            g_atom37,
            g_plddt,
            g_pae,
            g_dgram,
            g_exp_res,
        )
        batched_grads = feat_bwd(
            batched_sequences,
            template["flags"],
            sw_arr,
            oh_arr,
            t_arr,
            ls_arr,
            d_target_feat_b,
            d_msa_feat_b,
            d_sequences_direct,
        )

        state_name = state_source_names[canonical_state]
        source_chains = tuple(chain_source_names[c] for c in canonical_chains)
        true_lengths = tuple(len(ref_states[state_name][c]) for c in source_chains)
        real_pos = real_residue_positions(chain_lengths, true_lengths)

        predictions_out: list[StructurePredictions] = []
        grads_out: list[dict[str, Array]] = []
        for b in range(B):
            positions_b = pred_pos_b[b]
            mask_b = pred_mask_b[b]
            predicted_chain_arrays = split_residue_arrays_by_chain(
                canonical_chains, chain_lengths, atoms=positions_b, atom_mask=mask_b
            )
            predicted_complex = {
                src_name: protein_states_batch[b][state_name][src_name].replace(
                    **{field: value[:tlen] for field, value in predicted_chain_arrays[can_name].items()}
                )
                for src_name, can_name, tlen in zip(source_chains, canonical_chains, true_lengths)
            }
            metrics_one = {
                metric_source_names.get(k, k): v[b] for k, v in metrics_b.items()
            }
            if chain_lengths != true_lengths:
                metrics_one = trim_padded_metrics(metrics_one, real_pos)
            predictions_out.append(
                {
                    state_name: StructurePrediction(
                        protein_complex=predicted_complex,
                        metrics=metrics_one,
                    )
                }
            )
            grads_out.append(
                {
                    chain_source_names[cname]: batched_grads[cname][
                        b, : len(original_shared_chains[chain_source_names[cname]])
                    ]
                    for cname in shared_chain_names
                }
            )

        return predictions_out, grads_out, losses_b


def run_batched_trajectories(
    design_settings,
    design_model: BC2BatchedDesignModel,
    keys: list[Array],
    targets_list: list[dict[str, Protein] | None] | None = None,
) -> list[tuple[ProteinStates, StructurePredictions, str | None]]:
    """Run B independent BindCraft2 trajectories in lockstep through all 5 stages.

    Gradient stages (`screen -> refine -> anneal -> harden`) execute in a single batched
    Evoformer forward/backward pass per step across all active trajectories, then surviving
    trajectories complete mutation polish (`mutate`) using the exact BindCraft2 protocol.
    """
    from bindcraft.filters import design_stage_filters, evaluate_design_filters
    from bindcraft.protein_preparation import initialize_design_trajectory
    from bindcraft.sequence_optimization import (
        LogitSequenceOptimizer,
        OneHotSequenceOptimizer,
        SequenceAnnealingOptimizer,
    )
    from bindcraft.settings import DEFAULT_SETTINGS, merged_gradient_sequence_updates
    from bindcraft.trajectory import run_mutation_polish, transfer_binder_sequences

    B = len(keys)
    settings = design_settings.settings
    stage_rounds = merged_gradient_sequence_updates(design_settings)
    use_dropout_setting = bool(settings.get("design_dropout", DEFAULT_SETTINGS["design_dropout"]))
    target_names = tuple(state.name for state in design_settings.prepared_states)

    # Initialize B independent trajectories with identical binder length & target structure.
    states_list: list[ProteinStates] = []
    wild_types: list[ProteinStates] = []
    mut_keys: list[Array] = []
    conf_keys: list[Array] = []
    losses_ref: dict[str, DesignLoss] = {}
    multi_chain_binders: tuple[tuple[str, ...], ...] = ()

    for b, k in enumerate(keys):
        b_init_key, mut_key = jax.random.split(k)
        conf_key = jax.random.split(b_init_key)[1]
        tgt = targets_list[b] if targets_list is not None else None
        ps, mcb, losses = initialize_design_trajectory(design_settings, b_init_key, tgt)
        states_list.append(ps)
        wild_types.append(ps)
        mut_keys.append(mut_key)
        conf_keys.append(conf_key)
        if b == 0:
            losses_ref = losses
            multi_chain_binders = mcb

    stage_specs = [
        ("screen", stage_rounds["screen"], True),
        ("refine", stage_rounds["refine"], True),
        ("anneal", stage_rounds["anneal"], True),
        ("harden", stage_rounds["harden"], False),
    ]

    failed: list[str | None] = [None] * B
    last_preds: list[StructurePredictions] = [{} for _ in range(B)]

    for stage_name, n_rounds, stage_dropout in stage_specs:
        if n_rounds <= 0:
            continue
        active_indices = [b for b in range(B) if failed[b] is None]
        if not active_indices:
            break

        # Build independent optimizer instance per trajectory (identical schedule, independent Adam state).
        opts = []
        for _ in active_indices:
            if stage_name == "screen":
                opts.append(
                    LogitSequenceOptimizer(
                        iterations=n_rounds,
                        start_softmax_weight=0.0,
                        end_softmax_weight=0.9,
                        multi_chain_binders=multi_chain_binders,
                    )
                )
            elif stage_name == "refine":
                opts.append(
                    LogitSequenceOptimizer(
                        iterations=n_rounds,
                        start_softmax_weight=0.9,
                        end_softmax_weight=1.0,
                        multi_chain_binders=multi_chain_binders,
                    )
                )
            elif stage_name == "anneal":
                opts.append(
                    SequenceAnnealingOptimizer(
                        iterations=n_rounds,
                        multi_chain_binders=multi_chain_binders,
                    )
                )
            else:
                opts.append(
                    OneHotSequenceOptimizer(
                        iterations=n_rounds,
                        multi_chain_binders=multi_chain_binders,
                    )
                )

        design_model.dropout = bool(stage_dropout and use_dropout_setting)
        best_losses: list[float | None] = [None] * len(active_indices)
        best_states: list[ProteinStates] = [states_list[i] for i in active_indices]
        best_preds: list[StructurePredictions | None] = [None] * len(active_indices)
        cur_states: list[ProteinStates] = [states_list[i] for i in active_indices]

        # 1-step host/GPU pipelining over the batched design loop!
        pending = None

        def _retire(item):
            p_states, p_preds, p_losses_b = item
            losses_host = np.asarray(p_losses_b, dtype=np.float32)
            for idx_local in range(len(active_indices)):
                lv = float(losses_host[idx_local])
                if not math.isfinite(lv):
                    lv = float(weighted_design_loss(losses_ref, p_states[idx_local], p_preds[idx_local]))
                if math.isfinite(lv) and (best_losses[idx_local] is None or lv < best_losses[idx_local]):
                    best_losses[idx_local] = lv
                    best_states[idx_local] = p_states[idx_local]
                    best_preds[idx_local] = p_preds[idx_local]

        # Build a single vectorized JIT optimizer step for all active trajectories (eliminates B-way
        # eager Python optax/JAX dispatch overhead per step while preserving exact SGD updates).
        from bindcraft.protein import ResidueFlags, has_residue_flag
        from bindcraft.sequence_optimization import (
            OMITTED_AMINO_ACID_LOGIT,
            normalize_sequence_gradient,
            omitted_amino_acid_mask,
        )

        ref_cnames, ref_chains = collect_shared_chains(cur_states[0])
        designed_cnames = tuple(
            c for c in ref_cnames if bool(has_residue_flag(ref_chains[c].flags, ResidueFlags.DESIGN).any())
        )
        use_fast_vmap_opt = (len(designed_cnames) == 1) and (not multi_chain_binders)
        if use_fast_vmap_opt:
            dname = designed_cnames[0]
            design_mask_1d = has_residue_flag(ref_chains[dname].flags, ResidueFlags.DESIGN)
            grad_tx = opts[0].gradient_transform
            seq_dtype = ref_chains[dname].sequence.dtype
            seq_batch_init = jnp.stack(
                [collect_shared_chains(st)[1][dname].sequence.astype(jnp.float32) for st in cur_states], axis=0
            )
            opt_states_b = jax.vmap(grad_tx.init)(seq_batch_init)

            @jax.jit
            def _vmap_opt_step(seqs_f32_b, grads_b_arr, opt_st_b, sw, temp):
                def _one(seq_f32, grad_arr, ost):
                    mg = jnp.where(design_mask_1d[:, None], grad_arr.astype(jnp.float32), 0.0)
                    ng = normalize_sequence_gradient(mg) * (1.0 - sw + sw * temp)
                    upd, new_ost = grad_tx.update(ng, ost, seq_f32)
                    new_seq = jnp.where(omitted_amino_acid_mask(seq_f32), OMITTED_AMINO_ACID_LOGIT, seq_f32 + upd)
                    return new_seq.astype(seq_dtype), new_ost

                return jax.vmap(_one)(seqs_f32_b, grads_b_arr, opt_st_b)

        for _step in range(n_rounds):
            softmax_w, one_hot_w, temp, logit_scale = opts[0].sequence_parameters()
            step_states = list(cur_states)

            preds_b, grads_b, losses_b = design_model.batched_sequence_gradients(
                step_states,
                losses_ref,
                softmax_weight=softmax_w,
                one_hot_weight=one_hot_w,
                temperature=temp,
                logit_scale=logit_scale,
            )

            # Enqueue independent optimizer updates on device before retiring previous step's host readback.
            if use_fast_vmap_opt:
                seqs_f32_b = jnp.stack(
                    [collect_shared_chains(st)[1][dname].sequence.astype(jnp.float32) for st in step_states], axis=0
                )
                grads_arr_b = jnp.stack([grads_b[i][dname] for i in range(len(opts))], axis=0)
                new_seqs_b, opt_states_b = _vmap_opt_step(seqs_f32_b, grads_arr_b, opt_states_b, softmax_w, temp)
                for opt in opts:
                    opt.sequence_update_count += 1
                next_states: list[ProteinStates] = []
                for idx_local in range(len(opts)):
                    st_old = step_states[idx_local]
                    updated = {
                        sname: {
                            cname: (prot.replace(sequence=new_seqs_b[idx_local]) if cname == dname else prot)
                            for cname, prot in pcomp.items()
                        }
                        for sname, pcomp in st_old.items()
                    }
                    next_states.append(updated)
                cur_states = next_states
            else:
                next_states = []
                for idx_local, opt in enumerate(opts):
                    accum = {name: [g] for name, g in grads_b[idx_local].items()}
                    updated = transfer_binder_sequences(
                        step_states[idx_local], opt.update_sequence(step_states[idx_local], accum)
                    )
                    next_states.append(updated)
                cur_states = next_states

            if pending is not None:
                _retire(pending)
            pending = (step_states, preds_b, losses_b)

        if pending is not None:
            _retire(pending)

        # Evaluate stage filters per trajectory.
        for idx_local, traj_idx in enumerate(active_indices):
            ps_best = best_states[idx_local]
            pr_best = best_preds[idx_local]
            if pr_best is None:
                failed[traj_idx] = stage_name
                continue
            states_list[traj_idx] = ps_best
            last_preds[traj_idx] = pr_best
            stage_filters = design_stage_filters(design_settings, ps_best, stage_name)
            if stage_filters:
                f_res, _measured = evaluate_design_filters(stage_filters, ps_best, pr_best)
                if f_res is not True:
                    failed[traj_idx] = stage_name

    # Stage 5: Semigreedy mutation polish on surviving trajectories.
    results: list[tuple[ProteinStates, StructurePredictions, str | None]] = []
    for b in range(B):
        if failed[b] is not None:
            results.append((states_list[b], last_preds[b], failed[b]))
            continue
        ps_mut, pred_mut, mut_failed = run_mutation_polish(
            design_settings=design_settings,
            design_model=design_model,
            protein_states=states_list[b],
            wild_type_states=wild_types[b],
            losses=losses_ref,
            binder_alone_reference=None,
            multi_chain_binders=multi_chain_binders,
            mutation_random_key=mut_keys[b],
            conformation_random_key=conf_keys[b],
            target_names=target_names,
            recorder=None,
        )
        results.append((ps_mut, pred_mut, mut_failed))

    return results


def run_batched_campaign(
    settings: dict[str, Any],
    project_folder: str,
    batch_size: int = 4,
    num_trajectories: int = 4,
    af2_weights: str | None = None,
    mpnn_weights: str | None = None,
    seed: int = 42,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """Run an end-to-end BindCraft2 campaign using batched B-trajectory design + FastMPNN + cf-af2 refold."""
    from bindcraft.MPNN_stage import redesign_and_validate_binders
    from bindcraft.af2 import MONOMER_POOL, MULTIMER_POOL, campaign_length_bucket
    from bindcraft.campaign import scored_trajectory_metrics
    from bindcraft.campaign_output import (
        RANK_STAGE,
        REFOLD_STAGE,
        TRAJECTORY_STAGE,
        append_accepted_design,
        append_campaign_metrics,
        stage_folder,
        stage_table,
        target_ordered_row,
        weighted_target_order,
        write_campaign_summary,
    )
    from bindcraft.filters import design_sequence_report
    from bindcraft.protein import BINDER_ALONE, write_structure
    from bindcraft.protein_preparation import (
        receptor_chain_layouts,
        sampled_trajectory_values,
        validation_target_states,
    )
    from bindcraft.settings import (
        DEFAULT_SETTINGS,
        build_design_settings,
        resolve_cyclic_offset_mode,
        select_design_and_validation_models,
    )
    from bindcraft.trajectory import primary_target_state

    from bc2_cuda.mpnn_fast import FastProteinMPNNModel
    from bc2_cuda.predictor import BC2ValPredictor

    os.makedirs(project_folder, exist_ok=True)
    trajectories_csv = stage_table(project_folder, TRAJECTORY_STAGE)
    candidates_csv = stage_table(project_folder, REFOLD_STAGE)
    accepted_dir = stage_folder(project_folder, RANK_STAGE)
    os.makedirs(accepted_dir, exist_ok=True)

    design_settings = build_design_settings(settings)
    receptor_chains = receptor_chain_layouts(design_settings)
    target_chain_prefix = design_settings.target_chain_prefix
    target_order = weighted_target_order(design_settings.prepared_states)
    selected = select_design_and_validation_models(settings, MULTIMER_POOL, MONOMER_POOL)
    cyclic_mode = resolve_cyclic_offset_mode(settings)
    if settings.get("length_bucket_size") is not None:
        length_bucket = int(settings["length_bucket_size"])
    else:
        bl = settings.get("binder_lengths")
        if isinstance(bl, (list, tuple)) and len(bl) == 2 and int(bl[0]) == int(bl[1]):
            length_bucket = 8
        else:
            length_bucket = campaign_length_bucket(settings)

    t0_wall = time.perf_counter()
    key = jax.random.PRNGKey(int(seed))

    design_model = BC2BatchedDesignModel(
        presets=tuple(selected.design_models),
        data_dir=af2_weights,
        key=key,
        num_recycle=int(settings.get("design_recycles", DEFAULT_SETTINGS["design_recycles"])),
        cyclic_offset_mode=cyclic_mode,
        length_bucket_size=length_bucket,
        target_flexibility=float(settings.get("target_flexibility", DEFAULT_SETTINGS["target_flexibility"])),
        amino_acid_bias=design_settings.binder.amino_acid_bias,
        use_bf16=use_bf16,
        dropout=bool(settings.get("design_dropout", DEFAULT_SETTINGS["design_dropout"])),
    )
    validation_model = BC2ValPredictor(
        presets=tuple(selected.validation_models),
        data_dir=af2_weights,
        key=key,
        num_recycle=int(settings.get("validation_recycles", DEFAULT_SETTINGS["validation_recycles"])),
        cyclic_offset_mode=cyclic_mode,
        length_bucket_size=length_bucket,
        target_flexibility=float(settings.get("target_flexibility", DEFAULT_SETTINGS["target_flexibility"])),
        use_bf16=use_bf16,
        dropout=False,
    )
    from bindcraft.model_weights import proteinmpnn_weights

    resolved_mpnn_weights = mpnn_weights or proteinmpnn_weights()
    mpnn_model = FastProteinMPNNModel(
        data_dir=resolved_mpnn_weights,
        max_cache_size=16,
        model_name=settings.get("mpnn_model", "v_48_020"),
        variant=settings.get("mpnn_variant", "negative"),
        omitted_amino_acids=design_settings.binder.omitted_amino_acids,
        amino_acid_bias=design_settings.binder.amino_acid_bias,
        length_bucket_size=length_bucket,
        key=key,
    )
    t_init = time.perf_counter() - t0_wall

    t_design_total = 0.0
    t_mpnn_refold_total = 0.0
    accepted_designs: list[dict[str, Any]] = []
    trajectory_outcomes: list[dict[str, Any]] = []

    traj_done = 0
    while traj_done < num_trajectories:
        cur_B = min(int(batch_size), num_trajectories - traj_done)
        batch_keys: list[Array] = []
        batch_drawn: list[dict[str, Any]] = []
        batch_targets: list[dict[str, Protein] | None] = []

        # Sample trajectory seeds; pin batch binder length to trajectory 0's drawn length so all B
        # trajectories share the exact same padded complex length L (random across batches).
        for offset_i in range(cur_B):
            traj_num = traj_done + offset_i + 1
            tk = jax.random.fold_in(key, traj_num)
            drawn, tgt = sampled_trajectory_values(design_settings, tk)
            batch_keys.append(tk)
            batch_drawn.append(drawn)
            batch_targets.append(tgt)

        batch_len = int(batch_drawn[0]["binder_length"])
        batch_settings = dict(settings)
        batch_settings["binder_lengths"] = [batch_len, batch_len]
        batch_design_settings = build_design_settings(batch_settings)
        for d in batch_drawn:
            d["binder_length"] = batch_len
        shared_tgt = batch_targets[0]
        batch_targets = [shared_tgt] * cur_B

        design_model.key = batch_keys[0]
        t_d0 = time.perf_counter()
        batch_results = run_batched_trajectories(
            design_settings=batch_design_settings,
            design_model=design_model,
            keys=batch_keys,
            targets_list=batch_targets,
        )
        t_design_total += time.perf_counter() - t_d0

        # Release design workspace before MPNN + refold only when GPU free VRAM is tight.
        maybe_release_design_workspace()

        t_r0 = time.perf_counter()
        for idx_b, (ps, preds, failed_stage) in enumerate(batch_results):
            traj_num = traj_done + idx_b + 1
            name = f"batched_traj{traj_num}_l{batch_drawn[idx_b]['binder_length']}"
            metrics = scored_trajectory_metrics(design_settings, ps, preds) if failed_stage is None else {}
            append_campaign_metrics(
                trajectories_csv,
                target_ordered_row(
                    {
                        "design": name,
                        "trajectory": traj_num,
                        "length": batch_drawn[idx_b]["binder_length"],
                        "terminated": failed_stage or "",
                        **metrics,
                    },
                    target_order,
                ),
            )
            trajectory_outcomes.append(
                {
                    "trajectory": traj_num,
                    "design": name,
                    "failed_stage": failed_stage,
                    "metrics": {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float, np.floating))},
                }
            )
            if failed_stage is not None:
                continue

            validation_model.key = batch_keys[idx_b]
            mpnn_model.key = batch_keys[idx_b]
            primary_target = primary_target_state(ps)
            binder_chain = design_settings.designed_binder_chain
            validated = redesign_and_validate_binders(
                preds[primary_target].protein_complex,
                validation_model,
                mpnn_model,
                design_settings,
                selected.validation_models,
                binder=binder_chain,
                target=f"{target_chain_prefix}_{primary_target}",
                prediction_state=primary_target,
                target_states=validation_target_states(
                    design_settings,
                    {k: v for k, v in ps.items() if k != BINDER_ALONE},
                    batch_drawn[idx_b]["trajectory_seed"],
                ),
                predicted_states={k: v.protein_complex for k, v in preds.items() if k != BINDER_ALONE},
                multi_chain_binder=(),
                binder_alone_complex=None,
                design_pae=preds[primary_target].metrics.get("pae"),
                trajectory_seed=batch_drawn[idx_b]["trajectory_seed"],
                design=name,
                design_hash=f"b{traj_num:04d}",
                candidates_csv=candidates_csv,
                project_folder=project_folder,
            )
            for ci, vb in enumerate(validated):
                cname = f"{name}_seq{ci}"
                primary_complex = vb.predictions[primary_target].protein_complex
                write_structure(
                    primary_complex,
                    os.path.join(accepted_dir, f"{cname}.cif"),
                    plddt=vb.predictions[primary_target].metrics.get("plddt"),
                    receptor_chains=receptor_chains,
                )
                row = {
                    "design": cname,
                    "length": batch_drawn[idx_b]["binder_length"],
                    **vb.metrics,
                    **design_sequence_report(
                        vb.predictions,
                        prediction_state=primary_target,
                        binder=binder_chain,
                        target=f"{target_chain_prefix}_{primary_target}",
                        receptor_chains=receptor_chains,
                    ),
                }
                append_accepted_design(project_folder, target_ordered_row(row, target_order))
                accepted_designs.append(row)
        t_mpnn_refold_total += time.perf_counter() - t_r0
        traj_done += cur_B

    write_campaign_summary(project_folder)
    total_wall = time.perf_counter() - t0_wall
    return {
        "batch_size": int(batch_size),
        "num_trajectories": int(num_trajectories),
        "init_s": t_init,
        "design_s": t_design_total,
        "mpnn_refold_s": t_mpnn_refold_total,
        "total_wall_s": total_wall,
        "traj_per_hr": 3600.0 * num_trajectories / max(total_wall, 1e-6),
        "accepted_count": len(accepted_designs),
        "accepted_per_hr": 3600.0 * len(accepted_designs) / max(total_wall, 1e-6),
        "accepted_designs": accepted_designs,
        "trajectories": trajectory_outcomes,
    }
