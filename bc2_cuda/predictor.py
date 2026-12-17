"""Drop-in CUDA forward refolding predictor (BC2ValPredictor) for BindCraft2.

Implements BindCraft2's ProteinPredictor protocol (predict(...)) using:
  - Resident immutable AF2 checkpoints in bc2_cuda._core (0 disk reloads, O(1) swap)
  - Zero-copy JAX FFI execution directly on XLA's active CUDA stream
  - BindCraft2's exact alphafold_prediction_metrics(...) and align_prediction_to_target_template(...)
    on GPU for 100% parity on symmetrized PAE, interface_asym_ids, masked d0, i_pDAE, and Kabsch.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from bindcraft.af.alphafold.model import all_atom, all_atom_multimer, geometry
from bindcraft.af2 import (
    DEFAULT_LENGTH_BUCKET,
    align_prediction_to_target_template,
    alphafold_model_family,
    alphafold_prediction_metrics,
    cyclic_sequence_offsets,
    interface_asym_ids,
    monomer_chain_break_indices,
    padded_prediction_complex,
    padded_prediction_length,
    prepare_design_sequence_features,
    real_residue_positions,
    residue_entity_ids,
    target_template_features,
    trim_padded_metrics,
    trim_prediction_padding,
)
from bindcraft.prediction import (
    ProteinPredictor,
    concatenate_chain_arrays,
    residue_chain_ids,
    split_residue_arrays_by_chain,
)
from bindcraft.protein import (
    AMINO_ACIDS,
    Protein,
    ProteinStates,
    ResidueFlags,
    StructurePrediction,
    StructurePredictions,
    real_residue_weights,
)

from bc2_cuda.cf_af2_predictor import cf_af2_enabled, get_cf_af2_manager
from bc2_cuda.runtime import maybe_release_design_workspace
from bc2_cuda.weights import LoadedCheckpoint, load_af2_checkpoint_params, residue_geometry_tables


_FFI_REGISTERED = False
_PAE_BREAKS_NP = np.linspace(0.0, 31.0, 63, dtype=np.float32)


def _ensure_ffi_registered() -> None:
    global _FFI_REGISTERED
    from bc2_cuda import _core

    if not _FFI_REGISTERED:
        jax.ffi.register_ffi_target(
            "bc2_af2_forward",
            _core.forward_ffi_capsule(),
            platform="CUDA",
        )
        _FFI_REGISTERED = True

    if not _core.has_residue_tables():
        _core.set_residue_tables(residue_geometry_tables())


def _upload_checkpoint_to_pool(model_name: str, ckpt: LoadedCheckpoint) -> tuple[int, LoadedCheckpoint]:
    from bc2_cuda import _core

    _ensure_ffi_registered()
    if _core.has_model(model_name):
        return _core.get_model_id(model_name), ckpt

    meta = _core.CheckpointMeta()
    meta.is_multimer = ckpt.is_multimer
    meta.has_templates = ckpt.has_templates
    meta.has_pae = ckpt.has_pae
    meta.n_extra_blocks = ckpt.n_extra_blocks
    meta.n_main_blocks = ckpt.n_main_blocks
    meta.n_tmpl_blocks = ckpt.n_tmpl_blocks
    meta.tmpl_heads = ckpt.tmpl_heads
    meta.tmpl_factor = ckpt.tmpl_factor
    meta.tmpl_att_heads = ckpt.tmpl_att_heads
    meta.tmpl_att_dim = ckpt.tmpl_att_dim
    meta.tmpl_row_features = ckpt.tmpl_row_features
    meta.msa_classes = ckpt.msa_classes
    meta.position_scale = ckpt.position_scale

    model_id = _core.load_checkpoint(model_name, meta, ckpt.params)
    return model_id, ckpt


def _load_into_pool(params_dir: str, model_name: str) -> tuple[int, LoadedCheckpoint]:
    ckpt = load_af2_checkpoint_params(params_dir, model_name)
    return _upload_checkpoint_to_pool(model_name, ckpt)


def _load_many_into_pool(params_dir: str, model_names: tuple[str, ...]) -> dict[str, tuple[int, LoadedCheckpoint]]:
    """Decompress & transform `.npz` checkpoints in parallel on CPU, then upload each to GPU."""
    from bc2_cuda import _core

    _ensure_ffi_registered()
    if len(model_names) <= 1:
        return {m: _load_into_pool(params_dir, m) for m in model_names}

    with ThreadPoolExecutor(max_workers=min(5, len(model_names)), thread_name_prefix="af2_npz") as pool:
        futs = [(m, pool.submit(load_af2_checkpoint_params, params_dir, m)) for m in model_names]
        loaded = [(m, fut.result()) for m, fut in futs]

    out: dict[str, tuple[int, LoadedCheckpoint]] = {}
    for m, ckpt in loaded:
        out[m] = _upload_checkpoint_to_pool(m, ckpt)
    return out


def _template_1d_features(
    template_aatype: Array,
    template_pos: Array,
    template_mask: Array,
    is_multimer: bool,
) -> tuple[Array, Array]:
    """Compute exact BindCraft2 template 1D torsion features and mask on GPU.

    Matches modules_multimer.py:765-788 (multimer, 34 channels) and
    modules.py:1548-1578 (monomer, 57 channels).
    """
    aatype_1hot = jax.nn.one_hot(template_aatype, 22, axis=-1, dtype=jnp.float32)
    num_tmpl, num_res = template_aatype.shape
    if is_multimer:
        atom_pos = geometry.Vec3Array.from_array(template_pos[0])
        chi_angles, chi_mask = all_atom_multimer.compute_chi_angles(
            atom_pos, template_mask[0], template_aatype[0]
        )
        chi_angles = chi_angles[None]
        chi_mask = chi_mask[None]
        feat = jnp.concatenate(
            [
                aatype_1hot,
                jnp.sin(chi_angles) * chi_mask,
                jnp.cos(chi_angles) * chi_mask,
                chi_mask,
            ],
            axis=-1,
        ).astype(jnp.float32)
        mask = chi_mask[:, :, 0].astype(jnp.float32)
        return feat, mask

    ret = all_atom.atom37_to_torsion_angles(
        aatype=template_aatype,
        all_atom_pos=template_pos,
        all_atom_mask=template_mask,
        placeholder_for_undefined=False,
    )
    feat = jnp.concatenate(
        [
            aatype_1hot,
            jnp.reshape(ret["torsion_angles_sin_cos"], (num_tmpl, num_res, 14)),
            jnp.reshape(ret["alt_torsion_angles_sin_cos"], (num_tmpl, num_res, 14)),
            ret["torsion_angles_mask"],
        ],
        axis=-1,
    ).astype(jnp.float32)
    mask = ret["torsion_angles_mask"][:, :, 2].astype(jnp.float32)
    return feat, mask


class BC2ValPredictor(ProteinPredictor):
    """Resident-weight CUDA forward predictor implementing BindCraft2's ProteinPredictor."""

    provides_distogram: bool = True

    def __init__(
        self,
        presets: str | tuple[str, ...] = ("model_1_ptm", "model_2_ptm"),
        data_dir: str | None = None,
        key: Array | None = None,
        num_recycle: int = 3,
        cyclic_offset_mode: str = "direction",
        length_bucket_size: int = DEFAULT_LENGTH_BUCKET,
        multi_chain_binders: tuple[tuple[str, ...], ...] = (),
        target_pad_length: int = 0,
        target_flexibility: float = 0.0,
        large_complex_initialization: bool = False,
        amino_acid_bias: dict[str, float] | None = None,
        use_bf16: bool = True,
        dropout: bool = False,
        use_cf_af2: bool | None = None,
        **_unused_kwargs,
    ) -> None:
        if not data_dir:
            raise ValueError("BC2ValPredictor requires data_dir pointing to AlphaFold 2 params_*.npz")
        self.data_dir = str(data_dir)
        self.presets = (presets,) if isinstance(presets, str) else tuple(presets)
        self.models = self.presets
        self.key = jax.random.PRNGKey(0) if key is None else key
        self.num_recycle = int(num_recycle)
        self.cyclic_offset_mode = cyclic_offset_mode
        self.length_bucket_size = int(length_bucket_size)
        self.multi_chain_binders = multi_chain_binders
        self.target_pad_length = int(target_pad_length)
        self.target_flexibility = float(target_flexibility)
        self.large_complex_initialization = bool(large_complex_initialization)
        self.use_bf16 = bool(use_bf16)
        self.dropout = bool(dropout)
        if self.large_complex_initialization:
            raise NotImplementedError("BC2ValPredictor does not yet support large_complex_initialization=True")
        if self.dropout:
            raise NotImplementedError("BC2ValPredictor is a deterministic validation predictor (dropout must be False)")
        self.amino_acid_bias = (
            None
            if not amino_acid_bias
            else jnp.asarray([amino_acid_bias.get(aa, 0.0) for aa in AMINO_ACIDS], dtype=jnp.float32)
        )

        if use_cf_af2 is None:
            self._use_cf_af2 = type(self) is BC2ValPredictor and self.use_bf16 and cf_af2_enabled()
        else:
            self._use_cf_af2 = bool(use_cf_af2) and self.use_bf16 and cf_af2_enabled()

        self.model_families: dict[str, tuple] = {}
        self.model_ids: dict[str, int] = {}
        self.checkpoints: dict[str, LoadedCheckpoint] = {}
        for model_name in self.presets:
            self.model_families[model_name] = alphafold_model_family(model_name)

        if self._use_cf_af2:
            # Schedule background CPU export/cache of DeepMind float32 weights for cf-af2;
            # do not duplicate them in _core VRAM.
            get_cf_af2_manager().register_models(self.data_dir, self.presets)
        else:
            for model_name, (mid, ckpt) in _load_many_into_pool(self.data_dir, self.presets).items():
                self.model_ids[model_name] = mid
                self.checkpoints[model_name] = ckpt

        self._jit_cache: dict[tuple, Callable] = {}
        self._fwd_prep_cache: dict[tuple, Callable] = {}
        self._fwd_op_cache: dict[tuple, Callable] = {}
        self._fwd_post_cache: dict[int, Callable] = {}
        self._metrics_jit_cache: dict[int, Callable] = {}

    def _ensure_core_model_loaded(self, model_name: str) -> tuple[int, LoadedCheckpoint]:
        if model_name not in self.model_ids:
            mid, ckpt = _load_into_pool(self.data_dir, model_name)
            self.model_ids[model_name] = mid
            self.checkpoints[model_name] = ckpt
        return self.model_ids[model_name], self.checkpoints[model_name]

    def _resolve_model_name(self, model: str | None) -> str:
        if model is None:
            self.key, subkey = jax.random.split(self.key)
            return self.models[int(jax.random.randint(subkey, (), 0, len(self.models)))]
        if model not in self.model_families:
            raise KeyError(f"model {model!r} not in BC2ValPredictor pool {self.presets}")
        return model

    def _compiled_metrics(self, bucket_length: int) -> Callable:
        fn = self._metrics_jit_cache.get(bucket_length)
        if fn is not None:
            return fn
        pae_breaks = jnp.asarray(_PAE_BREAKS_NP, dtype=jnp.float32)

        @jax.jit
        def _run_metrics_and_align(
            plddt_logits: Array,
            pae_logits: Array,
            seq_mask: Array,
            interface_asym_id: Array,
            pos37: Array,
            mask37: Array,
            atoms: Array,
            atom_mask: Array,
            flags: Array,
        ):
            metrics = alphafold_prediction_metrics(
                {
                    "predicted_lddt": {"logits": plddt_logits},
                    "predicted_aligned_error": {"logits": pae_logits, "breaks": pae_breaks},
                },
                seq_mask,
                interface_asym_id,
            )
            aligned = align_prediction_to_target_template(pos37, mask37, atoms, atom_mask, flags)
            return aligned, metrics

        self._metrics_jit_cache[bucket_length] = _run_metrics_and_align
        return _run_metrics_and_align

    def _model_has_templates(self, model_name: str) -> bool:
        if "multimer" in model_name:
            return True
        return model_name.startswith("model_1") or model_name.startswith("model_2")

    def _can_use_cf_af2(
        self,
        protein_complex: dict[str, Protein],
        model_name: str,
        softmax_weight: float,
        one_hot_weight: float,
    ) -> bool:
        if not self._use_cf_af2:
            return False
        if not ("multimer" in model_name or "ptm" in model_name):
            return False
        if abs(float(softmax_weight) - 1.0) > 1e-6 or abs(float(one_hot_weight) - 1.0) > 1e-6:
            return False
        for chain in protein_complex.values():
            flags_np = np.asarray(chain.flags, dtype=np.uint8)
            if np.any((flags_np & int(ResidueFlags.CYCLIC)) != 0):
                return False
        return True

    def _compiled_forward(self, model_name: str, padded_length: int) -> Callable:
        """Model-independent 3-stage forward predictor (1 prep + 1 post XLA compile per length across all 5 models)."""
        model_id, ckpt = self._ensure_core_model_loaded(model_name)
        is_multimer = ckpt.is_multimer
        has_templates = ckpt.has_templates
        L = padded_length

        prep_key = (is_multimer, has_templates, L, self.target_flexibility, self.cyclic_offset_mode)
        prep_fn = self._fwd_prep_cache.get(prep_key)
        if prep_fn is None:
            aa_bias = self.amino_acid_bias
            cyclic_mode = self.cyclic_offset_mode
            target_flex = self.target_flexibility

            @jax.jit
            def _prep_arrays(
                sequence: Array,
                atoms: Array,
                atom_mask: Array,
                residue_index: Array,
                asym_id: Array,
                entity_id: Array,
                seq_mask: Array,
                flags: Array,
                softmax_weight: Array,
                one_hot_weight: Array,
                temperature: Array,
                logit_scale: Array,
            ):
                seq_feat, seq_prof = prepare_design_sequence_features(
                    sequence, flags, softmax_weight, one_hot_weight, temperature, logit_scale, aa_bias
                )
                aatype = seq_feat.argmax(-1).astype(jnp.int32)
                target_feat = jnp.pad(seq_feat.astype(jnp.float32), [[0, 0], [0, 1]])
                msa_feat = (
                    jnp.zeros((1, L, 49), dtype=jnp.float32)
                    .at[:, :, 0:20]
                    .set(seq_feat[None].astype(jnp.float32))
                    .at[:, :, 25:45]
                    .set(seq_prof[None].astype(jnp.float32))
                )
                msa_mask = (jnp.ones((1, L), dtype=jnp.float32) * seq_mask[None]).astype(jnp.float32)
                offset = cyclic_sequence_offsets(residue_index, asym_id, flags, seq_mask, cyclic_mode)
                tmpl = target_template_features(aatype, atoms, atom_mask, flags, residue_index, target_flex)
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
                    residue_index.astype(jnp.int32),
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

            self._fwd_prep_cache[prep_key] = _prep_arrays
            prep_fn = _prep_arrays

        op_key = (model_id, L, self.num_recycle, self.use_bf16)
        op_fn = self._fwd_op_cache.get(op_key)
        if op_fn is None:
            ffi_fn = jax.ffi.ffi_call(
                "bc2_af2_forward",
                (
                    jax.ShapeDtypeStruct((L, 37, 3), jnp.float32),
                    jax.ShapeDtypeStruct((L, 37), jnp.float32),
                    jax.ShapeDtypeStruct((L, 50), jnp.float32),
                    jax.ShapeDtypeStruct((L, L, 64), jnp.float32),
                    jax.ShapeDtypeStruct((L, L, 64), jnp.float32),
                    jax.ShapeDtypeStruct((L, 37), jnp.float32),
                ),
                vmap_method="sequential",
            )
            num_recycle = self.num_recycle
            use_bf16 = self.use_bf16

            @jax.jit
            def _run_op(*feat_args):
                return ffi_fn(
                    *feat_args,
                    model_id=np.int32(model_id),
                    num_recycle=np.int32(num_recycle),
                    use_bf16=bool(use_bf16),
                    mask_template_interchain=True,
                )

            self._fwd_op_cache[op_key] = _run_op
            op_fn = _run_op

        post_fn = self._fwd_post_cache.get(L)
        if post_fn is None:
            pae_breaks = jnp.asarray(_PAE_BREAKS_NP, dtype=jnp.float32)

            @jax.jit
            def _post_arrays(
                atom37: Array,
                atom37_mask_f: Array,
                plddt_logits: Array,
                pae_logits: Array,
                dgram_logits: Array,
                exp_res_logits: Array,
                seq_mask: Array,
                interface_asym_id: Array,
                atoms: Array,
                atom_mask: Array,
                flags: Array,
            ):
                af_outputs = {
                    "predicted_lddt": {"logits": plddt_logits},
                    "predicted_aligned_error": {"logits": pae_logits, "breaks": pae_breaks},
                    "experimentally_resolved": {"logits": exp_res_logits},
                    "distogram": {"logits": dgram_logits},
                }
                metrics = alphafold_prediction_metrics(af_outputs, seq_mask, interface_asym_id)
                pos_f16 = atom37.astype(jnp.float16)
                mask_b = atom37_mask_f.astype(bool)
                aligned = align_prediction_to_target_template(pos_f16, mask_b, atoms, atom_mask, flags)
                return aligned, mask_b, metrics

            self._fwd_post_cache[L] = _post_arrays
            post_fn = _post_arrays

        return prep_fn, op_fn, post_fn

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
        if self.large_complex_initialization:
            raise NotImplementedError("BC2ValPredictor does not yet support large_complex_initialization=True")
        if self.dropout:
            raise NotImplementedError("BC2ValPredictor is a deterministic validation predictor (dropout must be False)")
        # Release transient design workspace at the design->validation boundary only when GPU
        # free VRAM is tight (controlled by BC2_RELEASE_DESIGN_ON_VAL=auto|1|0).
        if not compile_only and type(self) is BC2ValPredictor:
            maybe_release_design_workspace()
        model_name = self._resolve_model_name(model)
        return {
            name: self._predict_complex(
                protein_complex, model_name, softmax_weight, one_hot_weight, temperature, logit_scale, compile_only
            )
            for name, protein_complex in protein_states.items()
        }

    def _predict_complex_cf_af2(
        self,
        protein_complex: dict[str, Protein],
        model: str,
        softmax_weight: float,
        one_hot_weight: float,
        temperature: float,
        logit_scale: float,
    ) -> StructurePrediction:
        chain_names = tuple(sorted(protein_complex))
        chain_lengths = tuple(len(protein_complex[name]) for name in chain_names)
        residue_count = sum(chain_lengths)

        arrs = concatenate_chain_arrays(
            chain_names, protein_complex, "sequence", "atoms", "atom_mask", "flags", "residue_index"
        )
        sequence, atoms, atom_mask, flags, residue_index = (
            arrs["sequence"],
            arrs["atoms"],
            arrs["atom_mask"],
            arrs["flags"],
            arrs["residue_index"],
        )
        asym_id = residue_chain_ids(chain_lengths)
        entity_id = residue_entity_ids(chain_names, chain_lengths, self.multi_chain_binders)
        interface_asym_id = interface_asym_ids(chain_names, chain_lengths)
        if self.model_families[model][0] == "monomer" and len(chain_names) > 1:
            residue_index = monomer_chain_break_indices(chain_lengths, residue_index)
        seq_mask = real_residue_weights(flags)

        seq_feat, seq_prof = prepare_design_sequence_features(
            sequence,
            flags,
            jnp.asarray(softmax_weight, dtype=jnp.float32),
            jnp.asarray(one_hot_weight, dtype=jnp.float32),
            jnp.asarray(temperature, dtype=jnp.float32),
            jnp.asarray(logit_scale, dtype=jnp.float32),
            self.amino_acid_bias,
        )
        aatype = seq_feat.argmax(-1).astype(jnp.int32)
        seq_feat_np = np.asarray(seq_feat, dtype=np.float32)
        seq_prof_np = np.asarray(seq_prof, dtype=np.float32)
        seq_mask_np = np.asarray(seq_mask, dtype=np.float32)
        aatype_np = np.asarray(aatype, dtype=np.int32)
        ri_np = np.asarray(residue_index, dtype=np.int32)
        asym_np = np.asarray(asym_id, dtype=np.int32)
        entity_np = np.asarray(entity_id, dtype=np.int32)

        msa_feat_np = np.zeros((1, residue_count, 49), dtype=np.float32)
        msa_feat_np[0, :, 0:20] = seq_feat_np
        msa_feat_np[0, :, 25:45] = seq_prof_np
        msa_mask_np = seq_mask_np[None, :]

        if self._model_has_templates(model):
            tmpl = target_template_features(
                aatype, atoms, atom_mask, flags, residue_index, self.target_flexibility
            )
            t_aatype_np = np.asarray(tmpl["template_aatype"], dtype=np.int32)
            t_pos_np = np.asarray(tmpl["template_all_atom_positions"], dtype=np.float32)
            t_mask_np = np.asarray(tmpl["template_all_atom_mask"], dtype=np.float32)
        else:
            t_aatype_np = t_pos_np = t_mask_np = None

        pos37_np, mask37_np, plddt_logits_np, pae_logits_np = get_cf_af2_manager().fold_raw(
            model,
            aatype=aatype_np,
            residue_index=ri_np,
            seq_mask=seq_mask_np,
            asym_id=asym_np,
            entity_id=entity_np,
            sym_id=asym_np,
            msa_feat=msa_feat_np,
            msa_mask=msa_mask_np,
            template_aatype=t_aatype_np,
            template_pos=t_pos_np,
            template_mask=t_mask_np,
            num_recycle=self.num_recycle,
            mask_template_interchain=True,
        )

        # Compute exact BindCraft2 metrics on GPU using a 32-bucketed tiny JAX kernel (zero per-L recompiles).
        bucket_len = padded_prediction_length(residue_count, max(self.length_bucket_size, 32))
        pad = bucket_len - residue_count
        if pad:
            plddt_in = np.pad(plddt_logits_np, ((0, pad), (0, 0)))
            pae_in = np.pad(pae_logits_np, ((0, pad), (0, pad), (0, 0)))
            sm_in = np.pad(seq_mask_np, (0, pad))
            iasym_in = np.pad(np.asarray(interface_asym_id, dtype=np.int32), (0, pad), constant_values=len(chain_names))
            pos_in = np.pad(pos37_np.astype(np.float16), ((0, pad), (0, 0), (0, 0)))
            mask_in = np.pad(mask37_np.astype(bool), ((0, pad), (0, 0)))
            atoms_in = jnp.pad(atoms, [[0, pad], [0, 0], [0, 0]])
            amask_in = jnp.pad(atom_mask, [[0, pad], [0, 0]])
            flags_in = jnp.pad(flags, [0, pad])
        else:
            plddt_in = plddt_logits_np
            pae_in = pae_logits_np
            sm_in = seq_mask_np
            iasym_in = np.asarray(interface_asym_id, dtype=np.int32)
            pos_in = pos37_np.astype(np.float16)
            mask_in = mask37_np.astype(bool)
            atoms_in = atoms
            amask_in = atom_mask
            flags_in = flags

        post_fn = self._compiled_metrics(bucket_len)
        aligned_pad, metrics = post_fn(
            jnp.asarray(plddt_in, dtype=jnp.float32),
            jnp.asarray(pae_in, dtype=jnp.float32),
            jnp.asarray(sm_in, dtype=jnp.float32),
            jnp.asarray(iasym_in, dtype=jnp.int32),
            jnp.asarray(pos_in, dtype=jnp.float16),
            jnp.asarray(mask_in, dtype=bool),
            atoms_in,
            amask_in,
            flags_in,
        )
        metrics = {name: trim_prediction_padding(value, residue_count) for name, value in metrics.items()}
        positions = aligned_pad[:residue_count]
        mask = jnp.asarray(mask37_np, dtype=bool)
        predicted_chain_arrays = split_residue_arrays_by_chain(
            chain_names, chain_lengths, atoms=positions, atom_mask=mask
        )
        predicted_complex = {
            name: protein_complex[name].replace(
                **{field: value for field, value in predicted_chain_arrays[name].items()}
            )
            for name in chain_names
        }
        return StructurePrediction(protein_complex=predicted_complex, metrics=metrics)

    def _predict_complex(
        self,
        protein_complex: dict[str, Protein],
        model: str,
        softmax_weight: float,
        one_hot_weight: float,
        temperature: float,
        logit_scale: float,
        compile_only: bool = False,
    ) -> StructurePrediction:
        if self._can_use_cf_af2(protein_complex, model, softmax_weight, one_hot_weight):
            if compile_only:
                return StructurePrediction(protein_complex=protein_complex, metrics={})
            return self._predict_complex_cf_af2(
                protein_complex, model, softmax_weight, one_hot_weight, temperature, logit_scale
            )
        chain_names = tuple(sorted(protein_complex))
        true_lengths = tuple(len(protein_complex[name]) for name in chain_names)
        padded_complex = (
            padded_prediction_complex(protein_complex, self.length_bucket_size, self.target_pad_length)
            if self.target_pad_length
            else protein_complex
        )
        chain_lengths = tuple(len(padded_complex[name]) for name in chain_names)
        residue_count = sum(chain_lengths)
        padded_residue_count = padded_prediction_length(residue_count, self.length_bucket_size)
        padding_length = padded_residue_count - residue_count

        arrs = concatenate_chain_arrays(
            chain_names, padded_complex, "sequence", "atoms", "atom_mask", "flags", "residue_index"
        )
        sequence, atoms, atom_mask, flags, residue_index = (
            arrs["sequence"],
            arrs["atoms"],
            arrs["atom_mask"],
            arrs["flags"],
            arrs["residue_index"],
        )
        asym_id = residue_chain_ids(chain_lengths)
        entity_id = residue_entity_ids(chain_names, chain_lengths, self.multi_chain_binders)
        interface_asym_id = interface_asym_ids(chain_names, chain_lengths)
        if self.model_families[model][0] == "monomer" and len(chain_names) > 1:
            residue_index = monomer_chain_break_indices(chain_lengths, residue_index)
        seq_mask = real_residue_weights(flags)

        if padding_length:
            sequence = jnp.pad(sequence, [[0, padding_length], [0, 0]])
            atoms = jnp.pad(atoms, [[0, padding_length], [0, 0], [0, 0]])
            atom_mask = jnp.pad(atom_mask, [[0, padding_length], [0, 0]])
            flags = jnp.pad(flags, [0, padding_length])
            residue_index = jnp.pad(residue_index, [0, padding_length])
            asym_id = jnp.pad(asym_id, [0, padding_length], constant_values=len(chain_names))
            entity_id = jnp.pad(entity_id, [0, padding_length], constant_values=len(chain_names))
            interface_asym_id = jnp.pad(interface_asym_id, [0, padding_length], constant_values=len(chain_names))
            seq_mask = jnp.pad(seq_mask, [0, padding_length])

        prep_fn, op_fn, post_fn = self._compiled_forward(model, padded_residue_count)
        prep_args = (
            sequence,
            atoms,
            atom_mask,
            residue_index,
            asym_id,
            entity_id,
            seq_mask,
            flags,
            jnp.asarray(softmax_weight, dtype=jnp.float32),
            jnp.asarray(one_hot_weight, dtype=jnp.float32),
            jnp.asarray(temperature, dtype=jnp.float32),
            jnp.asarray(logit_scale, dtype=jnp.float32),
        )
        if compile_only:
            prep_fn.lower(*prep_args).compile()
            L = padded_residue_count
            has_tmpl = self._model_has_templates(model)
            is_multimer = self.model_families[model][0] == "multimer"
            t1d_c = (34 if is_multimer else 57) if has_tmpl else 1
            feat_shapes = (
                jax.ShapeDtypeStruct((L, 21), jnp.float32),
                jax.ShapeDtypeStruct((1, L, 49), jnp.float32),
                jax.ShapeDtypeStruct((L,), jnp.int32),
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
                jax.ShapeDtypeStruct((1, L, t1d_c), jnp.float32),
                jax.ShapeDtypeStruct((1, L), jnp.float32),
            )
            op_fn.lower(*feat_shapes).compile()
            post_fn.lower(
                jax.ShapeDtypeStruct((L, 37, 3), jnp.float32),
                jax.ShapeDtypeStruct((L, 37), jnp.float32),
                jax.ShapeDtypeStruct((L, 50), jnp.float32),
                jax.ShapeDtypeStruct((L, L, 64), jnp.float32),
                jax.ShapeDtypeStruct((L, L, 64), jnp.float32),
                jax.ShapeDtypeStruct((L, 37), jnp.float32),
                seq_mask,
                interface_asym_id,
                atoms,
                atom_mask,
                flags,
            ).compile()
            return StructurePrediction(protein_complex=protein_complex, metrics={})

        feats = prep_fn(*prep_args)
        atom37, atom37_mask_f, plddt_logits, pae_logits, dgram_logits, exp_res_logits = op_fn(*feats)
        positions_pad, mask_pad, metrics = post_fn(
            atom37,
            atom37_mask_f,
            plddt_logits,
            pae_logits,
            dgram_logits,
            exp_res_logits,
            seq_mask,
            interface_asym_id,
            atoms,
            atom_mask,
            flags,
        )
        positions, mask = positions_pad[:residue_count], mask_pad[:residue_count]
        metrics = {name: trim_prediction_padding(value, residue_count) for name, value in metrics.items()}
        predicted_chain_arrays = split_residue_arrays_by_chain(
            chain_names, chain_lengths, atoms=positions, atom_mask=mask
        )
        predicted_complex = {
            name: protein_complex[name].replace(
                **{field: value[:true_length] for field, value in predicted_chain_arrays[name].items()}
            )
            for name, true_length in zip(chain_names, true_lengths)
        }
        if chain_lengths != true_lengths:
            metrics = trim_padded_metrics(metrics, real_residue_positions(chain_lengths, true_lengths))
        return StructurePrediction(protein_complex=predicted_complex, metrics=metrics)
