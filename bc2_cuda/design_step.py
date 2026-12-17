"""Differentiable CUDA AlphaFold 2 design trunk (@jax.custom_vjp) and BC2DesignModel.

Implements BindCraft2's DifferentiableProteinPredictor protocol using:
  - Resident immutable AF2 checkpoints in bc2_cuda._core (shared with BC2ValPredictor)
  - Zero-copy JAX FFI forward (`bc2_af2_design_fwd`) and frozen-weight backward (`bc2_af2_design_bwd`)
    executing directly on XLA's active CUDA stream
  - BindCraft2's exact input featurization, recycle stop-gradient semantics, confidence metrics,
    Kabsch alignment, and loss functions inside `jax.jit(jax.value_and_grad(...))`.
"""
from __future__ import annotations

from typing import Callable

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
    pad_design_chains,
    prepare_design_sequence_features,
    protein_state_shapes,
    real_residue_positions,
    reference_state_confidence,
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
)
from bindcraft.prediction import (
    CompiledModelCache,
    DifferentiableProteinPredictor,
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

from bc2_cuda.predictor import (
    BC2ValPredictor,
    _PAE_BREAKS_NP,
    _ensure_ffi_registered,
    _template_1d_features,
)
from bc2_cuda.runtime import ensure_cueq_env, pad_design_states_aligned


_DESIGN_FFI_REGISTERED = False


def _ensure_design_ffi_registered() -> None:
    global _DESIGN_FFI_REGISTERED
    ensure_cueq_env()
    from bc2_cuda import _core

    _ensure_ffi_registered()
    if not _DESIGN_FFI_REGISTERED:
        jax.ffi.register_ffi_target(
            "bc2_af2_design_fwd",
            _core.design_fwd_ffi_capsule(),
            platform="CUDA",
        )
        jax.ffi.register_ffi_target(
            "bc2_af2_design_bwd",
            _core.design_bwd_ffi_capsule(),
            platform="CUDA",
        )
        _DESIGN_FFI_REGISTERED = True


def make_differentiable_af2_trunk(
    model_id: int,
    L: int,
    num_recycle: int,
    use_bf16: bool = True,
    mask_template_interchain: bool = True,
    dropout: bool = False,
) -> Callable:
    """Build a @jax.custom_vjp differentiable CUDA AF2 trunk for fixed (model_id, L, num_recycle)."""
    _ensure_design_ffi_registered()

    fwd_ffi = jax.ffi.ffi_call(
        "bc2_af2_design_fwd",
        (
            jax.ShapeDtypeStruct((L, 37, 3), jnp.float32),   # out_atom37
            jax.ShapeDtypeStruct((L, 37), jnp.float32),      # out_atom37_mask
            jax.ShapeDtypeStruct((L, 50), jnp.float32),      # out_plddt
            jax.ShapeDtypeStruct((L, L, 64), jnp.float32),   # out_pae
            jax.ShapeDtypeStruct((L, L, 64), jnp.float32),   # out_distogram
            jax.ShapeDtypeStruct((L, 37), jnp.float32),      # out_exp_res
            jax.ShapeDtypeStruct((L, 256), jnp.float32),     # out_prev_row
            jax.ShapeDtypeStruct((L, L, 128), jnp.float32),  # out_prev_pair
            jax.ShapeDtypeStruct((L, 37, 3), jnp.float32),   # out_prev_pos
            jax.ShapeDtypeStruct((2,), jnp.int32),           # out_tape_id (u64 packed in 2x int32)
        ),
        vmap_method="sequential",
    )

    bwd_ffi = jax.ffi.ffi_call(
        "bc2_af2_design_bwd",
        (
            jax.ShapeDtypeStruct((L, 21), jnp.float32),      # out_d_target_feat
            jax.ShapeDtypeStruct((1, L, 49), jnp.float32),   # out_d_msa_feat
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
            None,  # aatype (int32)
            None,  # residue_index (int32)
            None,  # offset (int32)
            None,  # asym_id (int32)
            None,  # entity_id (int32)
            None,  # sym_id (int32)
            jnp.zeros_like(seq_mask),
            jnp.zeros_like(msa_mask),
            None,  # t_aatype (int32)
            jnp.zeros_like(t_pos),
            jnp.zeros_like(t_mask),
            jnp.zeros_like(t1d_feat),
            jnp.zeros_like(t1d_mask),
            None,  # drop_seed (int32)
        )

    _trunk.defvjp(_trunk_fwd, _trunk_bwd)
    return _trunk


class BC2DesignModel(BC2ValPredictor, DifferentiableProteinPredictor):
    """Drop-in CUDA DifferentiableProteinPredictor for BindCraft2 design + refolding."""

    def __init__(
        self,
        presets: str | tuple[str, ...] = tuple(f"model_{i}_multimer_v3" for i in range(1, 6)),
        data_dir: str | None = None,
        key: Array | None = None,
        max_cache_size: int = 64,
        models: tuple[str, ...] | None = None,
        num_recycle: int = 1,
        cyclic_offset_mode: str = "direction",
        length_bucket_size: int = DEFAULT_LENGTH_BUCKET,
        multi_chain_binders: tuple[tuple[str, ...], ...] = (),
        target_pad_length: int = 0,
        target_flexibility: float = 0.0,
        large_complex_initialization: bool = False,
        amino_acid_bias: dict[str, float] | None = None,
        use_bf16: bool = True,
        dropout: bool = True,
        **_unused_kwargs,
    ) -> None:
        super().__init__(
            presets=presets,
            data_dir=data_dir,
            key=key,
            num_recycle=num_recycle,
            cyclic_offset_mode=cyclic_offset_mode,
            length_bucket_size=length_bucket_size,
            multi_chain_binders=multi_chain_binders,
            target_pad_length=target_pad_length,
            target_flexibility=target_flexibility,
            large_complex_initialization=large_complex_initialization,
            amino_acid_bias=amino_acid_bias,
            use_bf16=use_bf16,
            dropout=False,
        )
        _ensure_design_ffi_registered()
        self.dropout = bool(dropout)
        self.models = self.presets if models is None else tuple(models)
        cache_cap = max(1, int(max_cache_size))
        self.gradient_compile_cache = CompiledModelCache(cache_cap)
        self._single_feat_fwd_cache = CompiledModelCache(cache_cap)
        self._single_feat_bwd_cache = CompiledModelCache(cache_cap)
        self._single_loss_vjp_cache = CompiledModelCache(cache_cap)
        self._trunk_fwd_op_cache = CompiledModelCache(max(cache_cap, 64))
        self._trunk_bwd_op_cache = CompiledModelCache(max(cache_cap, 64))
        self.attention_backend = "cuda_native"
        self.last_attention_backend = "cuda_native"
        self.executed_lengths: set[int] = set()

    def predict(
        self,
        protein_states: ProteinStates,
        model: str | None = None,
        softmax_weight: float = 1.0,
        one_hot_weight: float = 1.0,
        temperature: float = 0.01,
        logit_scale: float = 2.0,
        compile_only: bool = False,
        compile_blocking: bool = True,
    ) -> StructurePredictions:
        # Forward-only prediction runs deterministically (dropout=False) on resident weights.
        saved_dropout = self.dropout
        self.dropout = False
        try:
            return super().predict(
                protein_states,
                model=model,
                softmax_weight=softmax_weight,
                one_hot_weight=one_hot_weight,
                temperature=temperature,
                logit_scale=logit_scale,
                compile_only=compile_only,
                compile_blocking=compile_blocking,
            )
        finally:
            self.dropout = saved_dropout

    def _compiled_trunk_ops(self, model_id: int, L: int, dropout: bool) -> tuple[Callable, Callable]:
        """Return lightweight 1-op JIT wrappers for bc2_af2_design_{fwd,bwd} (compiles in ~10ms)."""
        fwd_key = (model_id, L, self.num_recycle, self.use_bf16, dropout)
        fwd_fn = self._trunk_fwd_op_cache.get(fwd_key)
        if fwd_fn is None:
            _ensure_design_ffi_registered()
            fwd_ffi = jax.ffi.ffi_call(
                "bc2_af2_design_fwd",
                (
                    jax.ShapeDtypeStruct((L, 37, 3), jnp.float32),
                    jax.ShapeDtypeStruct((L, 37), jnp.float32),
                    jax.ShapeDtypeStruct((L, 50), jnp.float32),
                    jax.ShapeDtypeStruct((L, L, 64), jnp.float32),
                    jax.ShapeDtypeStruct((L, L, 64), jnp.float32),
                    jax.ShapeDtypeStruct((L, 37), jnp.float32),
                    jax.ShapeDtypeStruct((L, 256), jnp.float32),
                    jax.ShapeDtypeStruct((L, L, 128), jnp.float32),
                    jax.ShapeDtypeStruct((L, 37, 3), jnp.float32),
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

            self._trunk_fwd_op_cache.set(fwd_key, _run_fwd)
            fwd_fn = _run_fwd

        bwd_key = (model_id, L, self.use_bf16, dropout)
        bwd_fn = self._trunk_bwd_op_cache.get(bwd_key)
        if bwd_fn is None:
            _ensure_design_ffi_registered()
            bwd_ffi = jax.ffi.ffi_call(
                "bc2_af2_design_bwd",
                (
                    jax.ShapeDtypeStruct((L, 21), jnp.float32),
                    jax.ShapeDtypeStruct((1, L, 49), jnp.float32),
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

            self._trunk_bwd_op_cache.set(bwd_key, _run_bwd)
            bwd_fn = _run_bwd

        return fwd_fn, bwd_fn

    def _compiled_single_state_stages(
        self,
        is_multimer: bool,
        has_templates: bool,
        complex_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...],
        reference_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...],
        losses: dict[str, DesignLoss],
    ) -> tuple[Callable, Callable, Callable]:
        """Return shared model/dropout-independent (feat_fwd, loss_vjp, feat_bwd) JITs.

        Decouples heavy BindCraft2 loss + Kabsch + metrics XLA compilation from `model_id` and
        `dropout`, cutting XLA compilations from 10 (5 models x 2 dropout modes) down to 1 per shape.
        """
        state_name, state_chain_names, chain_lengths = complex_shapes[0]
        L = sum(chain_lengths)
        arch_sig = (is_multimer, has_templates)
        feat_key = (
            arch_sig,
            complex_shapes,
            self.multi_chain_binders,
            self.target_flexibility,
            self.cyclic_offset_mode,
        )
        feat_fwd = self._single_feat_fwd_cache.get(feat_key)
        feat_bwd = self._single_feat_bwd_cache.get(feat_key)
        if feat_fwd is None or feat_bwd is None:
            multi_chain_binders = self.multi_chain_binders
            target_flexibility = self.target_flexibility
            cyclic_offset_mode = self.cyclic_offset_mode
            aa_bias = self.amino_acid_bias

            def _seq_to_target_msa(sequences, flags, softmax_weight, one_hot_weight, temperature, logit_scale):
                sequence = jnp.concatenate([sequences[c] for c in state_chain_names], axis=0)
                seq_feat, seq_prof = prepare_design_sequence_features(
                    sequence, flags, softmax_weight, one_hot_weight, temperature, logit_scale, aa_bias
                )
                target_feat = jnp.pad(seq_feat.astype(jnp.float32), [[0, 0], [0, 1]])
                msa_feat = (
                    jnp.zeros((1, L, 49), dtype=jnp.float32)
                    .at[:, :, 0:20]
                    .set(seq_feat[None].astype(jnp.float32))
                    .at[:, :, 25:45]
                    .set(seq_prof[None].astype(jnp.float32))
                )
                return target_feat, msa_feat, seq_feat

            @jax.jit
            def _feat_fwd(sequences, template, softmax_weight, one_hot_weight, temperature, logit_scale):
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
                target_feat, msa_feat, seq_feat = _seq_to_target_msa(
                    sequences, flags, softmax_weight, one_hot_weight, temperature, logit_scale
                )
                aatype = jax.lax.stop_gradient(seq_feat.argmax(-1).astype(jnp.int32))
                msa_mask = (jnp.ones((1, L), dtype=jnp.float32) * seq_mask[None]).astype(jnp.float32)
                offset = cyclic_sequence_offsets(res_idx, asym_id, flags, seq_mask, cyclic_offset_mode)
                tmpl = target_template_features(aatype, atoms, atom_mask, flags, res_idx, target_flexibility)
                t_aatype = tmpl["template_aatype"].astype(jnp.int32)
                t_pos = tmpl["template_all_atom_positions"].astype(jnp.float32)
                t_mask = tmpl["template_all_atom_mask"].astype(jnp.float32)
                if has_templates:
                    t1d_feat, t1d_mask = _template_1d_features(t_aatype, t_pos, t_mask, is_multimer)
                else:
                    t1d_feat = jnp.zeros((1, L, 1), dtype=jnp.float32)
                    t1d_mask = jnp.zeros((1, L), dtype=jnp.float32)
                return (
                    target_feat,
                    msa_feat,
                    aatype,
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
                sequences,
                flags,
                softmax_weight,
                one_hot_weight,
                temperature,
                logit_scale,
                d_target_feat,
                d_msa_feat,
                d_sequences_direct,
            ):
                def _f(seqs):
                    tf, mf, _ = _seq_to_target_msa(
                        seqs, flags, softmax_weight, one_hot_weight, temperature, logit_scale
                    )
                    return tf, mf

                _, vjp_fn = jax.vjp(_f, sequences)
                (d_sequences_trunk,) = vjp_fn((d_target_feat, d_msa_feat))
                return {c: d_sequences_direct[c] + d_sequences_trunk[c] for c in sequences}

            self._single_feat_fwd_cache.set(feat_key, _feat_fwd)
            self._single_feat_bwd_cache.set(feat_key, _feat_bwd)
            feat_fwd, feat_bwd = _feat_fwd, _feat_bwd

        loss_signature = tuple((name, losses[name].function, losses[name].required_states) for name in sorted(losses))
        loss_key = (arch_sig, complex_shapes, reference_shapes, loss_signature)
        loss_vjp = self._single_loss_vjp_cache.get(loss_key)
        if loss_vjp is None:
            pae_breaks = jnp.asarray(_PAE_BREAKS_NP, dtype=jnp.float32)

            def _loss_from_trunk(
                sequences,
                trunk_diff_outputs,
                atom37_mask_f,
                template,
                reference_templates,
                weights,
                frozen_interfaces,
            ):
                atom37, plddt_logits, pae_logits, dgram_logits, exp_res_logits = trunk_diff_outputs
                atoms = template["atoms"]
                atom_mask = template["atom_mask"]
                flags = template["flags"]
                residue_index = template["residue_index"]
                seq_mask = real_residue_weights(flags)
                sequence = jnp.concatenate([sequences[c] for c in state_chain_names], axis=0)

                af_outputs = {
                    "predicted_lddt": {"logits": plddt_logits},
                    "predicted_aligned_error": {"logits": pae_logits, "breaks": pae_breaks},
                    "experimentally_resolved": {"logits": exp_res_logits},
                    "distogram": {"logits": dgram_logits},
                }
                predicted_atom_positions = atom37.astype(jnp.float16)
                predicted_atom_mask = atom37_mask_f.astype(bool)
                metrics = alphafold_prediction_metrics(
                    af_outputs, seq_mask, interface_asym_ids(state_chain_names, chain_lengths)
                )
                predicted_atom_positions = align_prediction_to_target_template(
                    predicted_atom_positions, predicted_atom_mask, atoms, atom_mask, flags
                )
                input_chain_arrays = split_residue_arrays_by_chain(
                    state_chain_names,
                    chain_lengths,
                    sequence=sequence,
                    atoms=atoms,
                    atom_mask=atom_mask,
                    flags=flags,
                    residue_index=residue_index,
                )
                predicted_chain_arrays = split_residue_arrays_by_chain(
                    state_chain_names,
                    chain_lengths,
                    atoms=predicted_atom_positions,
                    atom_mask=predicted_atom_mask,
                )
                input_complex = {name: Protein(**input_chain_arrays[name]) for name in state_chain_names}
                protein_complex = {
                    name: input_complex[name].replace(**predicted_chain_arrays[name]) for name in state_chain_names
                }
                protein_states = {state_name: input_complex}
                predictions = {state_name: StructurePrediction(protein_complex=protein_complex, metrics=dict(metrics))}
                prediction_arrays = {state_name: (predicted_atom_positions, predicted_atom_mask, metrics)}

                loss_predictions = dict(predictions)
                for ref_state, ref_chains, ref_lengths in reference_shapes:
                    ref_tmpl = reference_templates[ref_state]
                    chain_arrays = split_residue_arrays_by_chain(
                        ref_chains,
                        ref_lengths,
                        sequence=jnp.concatenate([sequences[name] for name in ref_chains], axis=0),
                        atoms=ref_tmpl["atoms"],
                        atom_mask=ref_tmpl["atom_mask"],
                        flags=ref_tmpl["flags"],
                        residue_index=ref_tmpl["residue_index"],
                    )
                    loss_predictions[ref_state] = StructurePrediction(
                        protein_complex={name: Protein(**chain_arrays[name]) for name in ref_chains},
                        metrics={"plddt": ref_tmpl["plddt"]},
                    )

                weighted_losses = {
                    name: weights[name]
                    * entry.function(protein_states, loss_predictions, **frozen_interfaces.get(name, {}))
                    for name, entry in losses.items()
                }
                total_loss = sum(weighted_losses.values()) if weighted_losses else jnp.asarray(0.0, dtype=jnp.float32)
                for name, entry in losses.items():
                    for sname in (entry.required_states or prediction_arrays.keys()) & prediction_arrays.keys():
                        smetrics = prediction_arrays[sname][2]
                        if name in smetrics:
                            raise ValueError(f"loss {name!r} would overwrite an existing metric on {sname!r}")
                        smetrics[name] = weighted_losses[name]
                return total_loss, prediction_arrays

            loss_vjp = jax.jit(jax.value_and_grad(_loss_from_trunk, argnums=(0, 1), has_aux=True))
            self._single_loss_vjp_cache.set(loss_key, loss_vjp)

        return feat_fwd, loss_vjp, feat_bwd

    def _compiled_sequence_gradients(
        self,
        model: str,
        complex_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...],
        reference_shapes: tuple[tuple[str, tuple[str, ...], tuple[int, ...]], ...],
        losses: dict[str, DesignLoss],
    ) -> Callable:
        model_id = self.model_ids[model]
        ckpt = self.checkpoints[model]
        loss_signature = tuple((name, losses[name].function, losses[name].required_states) for name in sorted(losses))
        cache_key = (
            model_id,
            complex_shapes,
            reference_shapes,
            loss_signature,
            self.multi_chain_binders,
            self.num_recycle,
            self.target_flexibility,
            self.cyclic_offset_mode,
            self.use_bf16,
            self.dropout,
        )
        compiled_gradient = self.gradient_compile_cache.get(cache_key)
        if compiled_gradient is not None:
            return compiled_gradient

        is_multimer = ckpt.is_multimer
        has_templates = ckpt.has_templates
        pae_breaks = jnp.asarray(_PAE_BREAKS_NP, dtype=jnp.float32)

        state_trunks = {
            state_name: make_differentiable_af2_trunk(
                model_id=model_id,
                L=sum(chain_lengths),
                num_recycle=self.num_recycle,
                use_bf16=self.use_bf16,
                mask_template_interchain=True,
                dropout=self.dropout,
            )
            for state_name, _, chain_lengths in complex_shapes
        }

        def predict_complex_arrays(
            trunk_fn: Callable,
            chain_names: tuple[str, ...],
            chain_lengths: tuple[int, ...],
            sequence: Array,
            atoms: Array,
            atom_mask: Array,
            flags: Array,
            residue_index: Array,
            drop_seed: Array,
            softmax_weight: Array,
            one_hot_weight: Array,
            temperature: Array,
            logit_scale: Array,
        ):
            L = sum(chain_lengths)
            asym_id = residue_chain_ids(chain_lengths)
            entity_id = residue_entity_ids(chain_names, chain_lengths, self.multi_chain_binders)
            res_idx = (
                monomer_chain_break_indices(chain_lengths, residue_index)
                if (not is_multimer and len(chain_names) > 1)
                else residue_index
            )
            seq_mask = real_residue_weights(flags)

            seq_feat, seq_prof = prepare_design_sequence_features(
                sequence, flags, softmax_weight, one_hot_weight, temperature, logit_scale, self.amino_acid_bias
            )
            aatype = jax.lax.stop_gradient(seq_feat.argmax(-1).astype(jnp.int32))
            target_feat = jnp.pad(seq_feat.astype(jnp.float32), [[0, 0], [0, 1]])
            msa_feat = (
                jnp.zeros((1, L, 49), dtype=jnp.float32)
                .at[:, :, 0:20]
                .set(seq_feat[None].astype(jnp.float32))
                .at[:, :, 25:45]
                .set(seq_prof[None].astype(jnp.float32))
            )
            msa_mask = (jnp.ones((1, L), dtype=jnp.float32) * seq_mask[None]).astype(jnp.float32)
            offset = cyclic_sequence_offsets(res_idx, asym_id, flags, seq_mask, self.cyclic_offset_mode)

            tmpl = target_template_features(
                aatype, atoms, atom_mask, flags, res_idx, self.target_flexibility
            )
            t_aatype = tmpl["template_aatype"].astype(jnp.int32)
            t_pos = tmpl["template_all_atom_positions"].astype(jnp.float32)
            t_mask = tmpl["template_all_atom_mask"].astype(jnp.float32)
            if has_templates:
                t1d_feat, t1d_mask = _template_1d_features(t_aatype, t_pos, t_mask, is_multimer)
            else:
                t1d_feat = jnp.zeros((1, L, 1), dtype=jnp.float32)
                t1d_mask = jnp.zeros((1, L), dtype=jnp.float32)

            atom37, atom37_mask_f, plddt_logits, pae_logits, dgram_logits, exp_res_logits = trunk_fn(
                target_feat,
                msa_feat,
                aatype,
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

            af_outputs = {
                "predicted_lddt": {"logits": plddt_logits},
                "predicted_aligned_error": {"logits": pae_logits, "breaks": pae_breaks},
                "experimentally_resolved": {"logits": exp_res_logits},
                "distogram": {"logits": dgram_logits},
            }
            predicted_atom_positions = atom37.astype(jnp.float16)
            predicted_atom_mask = atom37_mask_f.astype(bool)
            metrics = alphafold_prediction_metrics(af_outputs, seq_mask, interface_asym_ids(chain_names, chain_lengths))
            predicted_atom_positions = align_prediction_to_target_template(
                predicted_atom_positions, predicted_atom_mask, atoms, atom_mask, flags
            )
            input_chain_arrays = split_residue_arrays_by_chain(
                chain_names,
                chain_lengths,
                sequence=sequence,
                atoms=atoms,
                atom_mask=atom_mask,
                flags=flags,
                residue_index=residue_index,
            )
            predicted_chain_arrays = split_residue_arrays_by_chain(
                chain_names,
                chain_lengths,
                atoms=predicted_atom_positions,
                atom_mask=predicted_atom_mask,
            )
            input_complex = {name: Protein(**input_chain_arrays[name]) for name in chain_names}
            protein_complex = {
                name: input_complex[name].replace(**predicted_chain_arrays[name]) for name in chain_names
            }
            return input_complex, protein_complex, predicted_atom_positions, predicted_atom_mask, metrics

        def sequence_design_loss(
            sequences: dict[str, Array],
            state_templates: dict[str, dict[str, Array]],
            reference_templates: dict[str, dict[str, Array]],
            weights: dict[str, Array],
            frozen_interfaces: dict[str, dict[str, Array]],
            drop_seeds: dict[str, Array],
            softmax_weight: Array,
            one_hot_weight: Array,
            temperature: Array,
            logit_scale: Array,
        ):
            protein_states: ProteinStates = {}
            predictions: StructurePredictions = {}
            prediction_arrays: dict[str, tuple[Array, Array, dict]] = {}
            for state_name, state_chain_names, chain_lengths in complex_shapes:
                template = state_templates[state_name]
                (
                    original_complex,
                    predicted_complex,
                    predicted_atom_positions,
                    predicted_atom_mask,
                    metrics,
                ) = predict_complex_arrays(
                    state_trunks[state_name],
                    state_chain_names,
                    chain_lengths,
                    jnp.concatenate([sequences[chain_name] for chain_name in state_chain_names], axis=0),
                    template["atoms"],
                    template["atom_mask"],
                    template["flags"],
                    template["residue_index"],
                    drop_seeds[state_name],
                    softmax_weight,
                    one_hot_weight,
                    temperature,
                    logit_scale,
                )
                protein_states[state_name] = original_complex
                predictions[state_name] = StructurePrediction(protein_complex=predicted_complex, metrics=dict(metrics))
                prediction_arrays[state_name] = (predicted_atom_positions, predicted_atom_mask, metrics)

            loss_predictions = dict(predictions)
            for state_name, state_chain_names, chain_lengths in reference_shapes:
                template = reference_templates[state_name]
                chain_arrays = split_residue_arrays_by_chain(
                    state_chain_names,
                    chain_lengths,
                    sequence=jnp.concatenate([sequences[name] for name in state_chain_names], axis=0),
                    atoms=template["atoms"],
                    atom_mask=template["atom_mask"],
                    flags=template["flags"],
                    residue_index=template["residue_index"],
                )
                loss_predictions[state_name] = StructurePrediction(
                    protein_complex={name: Protein(**chain_arrays[name]) for name in state_chain_names},
                    metrics={"plddt": template["plddt"]},
                )

            weighted_losses = {
                name: weights[name] * entry.function(protein_states, loss_predictions, **frozen_interfaces.get(name, {}))
                for name, entry in losses.items()
            }
            total_loss = sum(weighted_losses.values()) if weighted_losses else jnp.asarray(0.0, dtype=jnp.float32)
            for name, entry in losses.items():
                for state_name in (entry.required_states or prediction_arrays.keys()) & prediction_arrays.keys():
                    metrics = prediction_arrays[state_name][2]
                    if name in metrics:
                        raise ValueError(f"loss {name!r} would overwrite an existing metric on {state_name!r}")
                    metrics[name] = weighted_losses[name]
            return total_loss, prediction_arrays

        compiled_gradient = jax.jit(jax.value_and_grad(sequence_design_loss, argnums=0, has_aux=True))
        self.gradient_compile_cache.set(cache_key, compiled_gradient)
        return compiled_gradient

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
        compile_only: bool = False,
        compile_blocking: bool = True,
    ) -> tuple[StructurePredictions, dict[str, Array], Array]:
        if self.large_complex_initialization:
            raise NotImplementedError("BC2DesignModel does not yet support large_complex_initialization=True")

        model_name = self._resolve_model_name(model)
        _, original_shared_chains = collect_shared_chains(protein_states)
        state_names = canonical_state_names(protein_states)
        chain_names = canonical_chain_names(protein_states, state_names)
        padded_states = pad_design_states_aligned(
            renamed_protein_states(protein_states, state_names, chain_names),
            self.length_bucket_size,
            self.target_pad_length,
        )
        metric_source_names = {renamed_loss_name(name, state_names): name for name in losses}
        losses = renamed_state_losses(losses, state_names)
        state_source_names = {canonical: name for name, canonical in state_names.items()}
        chain_source_names = {canonical: name for name, canonical in chain_names.items()}
        complex_shapes = protein_state_shapes(padded_states)
        shared_chain_names, shared_chains = collect_shared_chains(padded_states)
        sequences = {name: shared_chains[name].sequence for name in shared_chain_names}
        state_templates = {
            state_name: concatenate_chain_arrays(
                state_chain_names, padded_states[state_name], "atoms", "atom_mask", "flags", "residue_index"
            )
            for state_name, state_chain_names, _ in complex_shapes
        }
        reference_states = {
            state_names.get(state, state): {
                chain_names.get(name, name): protein.padded_to(len(shared_chains[chain_names.get(name, name)]))
                for name, protein in prediction.protein_complex.items()
                if chain_names.get(name, name) in shared_chains
            }
            for state, prediction in (reference_predictions or {}).items()
        }
        reference_states = {state: pc for state, pc in reference_states.items() if pc}
        reference_shapes = protein_state_shapes(reference_states)
        reference_confidence = {
            state_names.get(state, state): prediction for state, prediction in (reference_predictions or {}).items()
        }
        reference_templates = {
            state_name: {
                **concatenate_chain_arrays(
                    state_chain_names, reference_states[state_name], "atoms", "atom_mask", "flags", "residue_index"
                ),
                "plddt": reference_state_confidence(
                    reference_confidence[state_name], chain_names, shared_chains, state_chain_names
                ),
            }
            for state_name, state_chain_names, _ in reference_shapes
        }
        weights = {name: jnp.asarray(entry.weight, dtype=jnp.float32) for name, entry in losses.items()}
        frozen_interfaces = frozen_interface_arguments(losses, shared_chains)

        drop_seeds: dict[str, Array] = {}
        for state_name, _, _ in complex_shapes:
            self.key, subkey = jax.random.split(self.key)
            drop_seeds[state_name] = jax.random.bits(subkey, (2,), dtype=jnp.uint32).view(jnp.int32)

        sw_arr = jnp.asarray(softmax_weight, dtype=jnp.float32)
        oh_arr = jnp.asarray(one_hot_weight, dtype=jnp.float32)
        t_arr = jnp.asarray(temperature, dtype=jnp.float32)
        ls_arr = jnp.asarray(logit_scale, dtype=jnp.float32)

        if len(complex_shapes) == 1:
            state_name0, _, chain_lengths0 = complex_shapes[0]
            L0 = sum(chain_lengths0)
            model_id = self.model_ids[model_name]
            ckpt = self.checkpoints[model_name]
            feat_fwd, loss_vjp, feat_bwd = self._compiled_single_state_stages(
                ckpt.is_multimer, ckpt.has_templates, complex_shapes, reference_shapes, losses
            )
            trunk_fwd_op, trunk_bwd_op = self._compiled_trunk_ops(model_id, L0, self.dropout)
            tmpl0 = state_templates[state_name0]
            dseed0 = drop_seeds[state_name0]
            if compile_only:
                feat_args = (sequences, tmpl0, sw_arr, oh_arr, t_arr, ls_arr)
                feat_fwd.lower(*feat_args).compile()
                rf0 = ckpt.tmpl_row_features if ckpt.has_templates else 1
                abs_feat = (
                    jax.ShapeDtypeStruct((L0, 21), jnp.float32),
                    jax.ShapeDtypeStruct((1, L0, 49), jnp.float32),
                    jax.ShapeDtypeStruct((L0,), jnp.int32),
                    jax.ShapeDtypeStruct((L0,), jnp.int32),
                    jax.ShapeDtypeStruct((L0, L0), jnp.int32),
                    jax.ShapeDtypeStruct((L0,), jnp.int32),
                    jax.ShapeDtypeStruct((L0,), jnp.int32),
                    jax.ShapeDtypeStruct((L0,), jnp.int32),
                    jax.ShapeDtypeStruct((L0,), jnp.float32),
                    jax.ShapeDtypeStruct((1, L0), jnp.float32),
                    jax.ShapeDtypeStruct((1, L0), jnp.int32),
                    jax.ShapeDtypeStruct((1, L0, 37, 3), jnp.float32),
                    jax.ShapeDtypeStruct((1, L0, 37), jnp.float32),
                    jax.ShapeDtypeStruct((1, L0, rf0), jnp.float32),
                    jax.ShapeDtypeStruct((1, L0), jnp.float32),
                )
                trunk_fwd_op.lower(*abs_feat, dseed0).compile()
                abs_trunk_diff = (
                    jax.ShapeDtypeStruct((L0, 37, 3), jnp.float32),
                    jax.ShapeDtypeStruct((L0, 50), jnp.float32),
                    jax.ShapeDtypeStruct((L0, L0, 64), jnp.float32),
                    jax.ShapeDtypeStruct((L0, L0, 64), jnp.float32),
                    jax.ShapeDtypeStruct((L0, 37), jnp.float32),
                )
                loss_vjp.lower(
                    sequences,
                    abs_trunk_diff,
                    jax.ShapeDtypeStruct((L0, 37), jnp.float32),
                    tmpl0,
                    reference_templates,
                    weights,
                    frozen_interfaces,
                ).compile()
                trunk_bwd_op.lower(
                    *abs_feat,
                    jax.ShapeDtypeStruct((L0, 256), jnp.float32),
                    jax.ShapeDtypeStruct((L0, L0, 128), jnp.float32),
                    jax.ShapeDtypeStruct((L0, 37, 3), jnp.float32),
                    dseed0,
                    jax.ShapeDtypeStruct((2,), jnp.int32),
                    *abs_trunk_diff,
                ).compile()
                abs_dseq = {c: jax.ShapeDtypeStruct(a.shape, a.dtype) for c, a in sequences.items()}
                feat_bwd.lower(
                    sequences,
                    tmpl0["flags"],
                    sw_arr,
                    oh_arr,
                    t_arr,
                    ls_arr,
                    jax.ShapeDtypeStruct((L0, 21), jnp.float32),
                    jax.ShapeDtypeStruct((1, L0, 49), jnp.float32),
                    abs_dseq,
                ).compile()
                return {}, {}, jnp.asarray(0.0, dtype=jnp.float32)

            (
                target_feat,
                msa_feat,
                aatype,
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
            ) = feat_fwd(sequences, tmpl0, sw_arr, oh_arr, t_arr, ls_arr)

            (
                atom37,
                atom37_mask_f,
                plddt_logits,
                pae_logits,
                dgram_logits,
                exp_res_logits,
                prev_row,
                prev_pair,
                prev_pos,
                tape_id,
            ) = trunk_fwd_op(
                target_feat,
                msa_feat,
                aatype,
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
                dseed0,
            )

            (design_loss, prediction_arrays), (d_sequences_direct, trunk_cotangents) = loss_vjp(
                sequences,
                (atom37, plddt_logits, pae_logits, dgram_logits, exp_res_logits),
                atom37_mask_f,
                tmpl0,
                reference_templates,
                weights,
                frozen_interfaces,
            )
            g_atom37, g_plddt, g_pae, g_dgram, g_exp_res = trunk_cotangents

            d_target_feat, d_msa_feat = trunk_bwd_op(
                target_feat,
                msa_feat,
                aatype,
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
                prev_row,
                prev_pair,
                prev_pos,
                dseed0,
                tape_id,
                g_atom37,
                g_plddt,
                g_pae,
                g_dgram,
                g_exp_res,
            )
            shared_chain_gradients = feat_bwd(
                sequences,
                tmpl0["flags"],
                sw_arr,
                oh_arr,
                t_arr,
                ls_arr,
                d_target_feat,
                d_msa_feat,
                d_sequences_direct,
            )
        else:
            compiled_grad = self._compiled_sequence_gradients(model_name, complex_shapes, reference_shapes, losses)
            grad_args = (
                sequences,
                state_templates,
                reference_templates,
                weights,
                frozen_interfaces,
                drop_seeds,
                sw_arr,
                oh_arr,
                t_arr,
                ls_arr,
            )
            if compile_only:
                compiled_grad.lower(*grad_args).compile()
                return {}, {}, jnp.asarray(0.0, dtype=jnp.float32)

            (design_loss, prediction_arrays), shared_chain_gradients = compiled_grad(*grad_args)

        predictions: StructurePredictions = {}
        for canonical_state, canonical_chains, chain_lengths in complex_shapes:
            state_name = state_source_names[canonical_state]
            source_chains = tuple(chain_source_names[name] for name in canonical_chains)
            positions, mask, metrics = prediction_arrays[canonical_state]
            predicted_chain_arrays = split_residue_arrays_by_chain(
                canonical_chains, chain_lengths, atoms=positions, atom_mask=mask
            )
            true_lengths = tuple(len(protein_states[state_name][name]) for name in source_chains)
            predicted_complex = {
                name: protein_states[state_name][name].replace(
                    **{field: value[:true_length] for field, value in predicted_chain_arrays[canonical_chain].items()}
                )
                for name, canonical_chain, true_length in zip(source_chains, canonical_chains, true_lengths)
            }
            metrics = {metric_source_names.get(name, name): value for name, value in metrics.items()}
            predictions[state_name] = StructurePrediction(
                protein_complex=predicted_complex,
                metrics=(
                    trim_padded_metrics(metrics, real_residue_positions(chain_lengths, true_lengths))
                    if chain_lengths != true_lengths
                    else metrics
                ),
            )
        seq_grads = {
            chain_source_names[name]: shared_chain_gradients[name][: len(original_shared_chains[chain_source_names[name]])]
            for name in shared_chain_names
        }
        return predictions, seq_grads, design_loss
