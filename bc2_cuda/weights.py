"""Load DeepMind AlphaFold 2 .npz checkpoints into colabfold-cuda/grad flat parameter maps.

Matches the exact Haiku -> multimer-graph conversions in:
  - third_party/colabfold-cuda/cpp/featurise/af2_weights.h
  - third_party/colabfold-cuda/grad/{af2io,af2,af2tmpl,af2sm}.cuh

Supports all 5 multimer_v3 checkpoints and all 5 ptm monomer checkpoints (1-2 with
monomer template embedder, 3-5 template-free).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np


PREFIX = "alphafold/alphafold_iteration/"


@dataclass(frozen=True)
class LoadedCheckpoint:
    model_name: str
    is_multimer: bool
    has_templates: bool
    has_pae: bool
    n_extra_blocks: int
    n_main_blocks: int
    n_tmpl_blocks: int
    tmpl_heads: int
    tmpl_factor: int
    tmpl_att_heads: int
    tmpl_att_dim: int
    tmpl_row_features: int
    msa_classes: int
    position_scale: float
    params: dict[str, np.ndarray]


def _resolve_npz_path(params_dir: str | os.PathLike[str], model_name: str) -> Path:
    base = Path(params_dir)
    for rel in (
        Path("params") / f"params_{model_name}.npz",
        Path(f"params_{model_name}.npz"),
        Path("params") / f"{model_name}.npz",
        Path(f"{model_name}.npz"),
    ):
        cand = base / rel
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"AlphaFold checkpoint {model_name!r} not found under {params_dir}")


def _split_monomer_ipa(raw: dict[str, np.ndarray], out: dict[str, np.ndarray]) -> None:
    """Split DeepMind monomer IPA fused projections into multimer per-head layout.

    Mirrors third_party/colabfold-cuda/cpp/featurise/af2_weights.h lines 144-193.
    """
    ipa_base = "structure_module/fold_iteration/invariant_point_attention/"
    H = int(raw[ipa_base + "trainable_point_weights"].shape[0])
    C = int(raw[ipa_base + "q_scalar/weights"].shape[0])
    S = int(raw[ipa_base + "q_scalar/bias"].size // H)
    Pq = int(raw[ipa_base + "q_point_local/bias"].size // (3 * H))
    Pkv = int(raw[ipa_base + "kv_point_local/bias"].size // (3 * H))
    Pv = Pkv - Pq

    # q_scalar: [C, H*S] -> [C, H, S], bias [H*S] -> [H, S]
    out[ipa_base + "q_scalar_projection/weights"] = np.ascontiguousarray(
        raw[ipa_base + "q_scalar/weights"].reshape(C, H, S), dtype=np.float32
    )
    out[ipa_base + "q_scalar_projection/bias"] = np.ascontiguousarray(
        raw[ipa_base + "q_scalar/bias"].reshape(H, S), dtype=np.float32
    )

    # kv_scalar: [C, H, 2, S] -> k [C, H, S], v [C, H, S]
    kv_w = raw[ipa_base + "kv_scalar/weights"].reshape(C, H, 2, S)
    kv_b = raw[ipa_base + "kv_scalar/bias"].reshape(H, 2, S)
    out[ipa_base + "k_scalar_projection/weights"] = np.ascontiguousarray(kv_w[:, :, 0, :], dtype=np.float32)
    out[ipa_base + "v_scalar_projection/weights"] = np.ascontiguousarray(kv_w[:, :, 1, :], dtype=np.float32)
    out[ipa_base + "k_scalar_projection/bias"] = np.ascontiguousarray(kv_b[:, 0, :], dtype=np.float32)
    out[ipa_base + "v_scalar_projection/bias"] = np.ascontiguousarray(kv_b[:, 1, :], dtype=np.float32)

    # q_point_local: [C, 3, H, Pq] -> transpose to [C, H, 3, Pq] -> [C, H, 3*Pq]
    qp_w = raw[ipa_base + "q_point_local/weights"].reshape(C, 3, H, Pq).transpose(0, 2, 1, 3).reshape(C, H, 3 * Pq)
    qp_b = raw[ipa_base + "q_point_local/bias"].reshape(3, H, Pq).transpose(1, 0, 2).reshape(H, 3 * Pq)
    out[ipa_base + "q_point_projection/point_projection/weights"] = np.ascontiguousarray(qp_w, dtype=np.float32)
    out[ipa_base + "q_point_projection/point_projection/bias"] = np.ascontiguousarray(qp_b, dtype=np.float32)

    # kv_point_local: [C, 3, H, Pkv] -> split Pkv into (Pq, Pv), transpose to [C, H, 3, P*] -> [C, H, 3*P*]
    kvp_w = raw[ipa_base + "kv_point_local/weights"].reshape(C, 3, H, Pkv).transpose(0, 2, 1, 3)
    kvp_b = raw[ipa_base + "kv_point_local/bias"].reshape(3, H, Pkv).transpose(1, 0, 2)
    out[ipa_base + "k_point_projection/point_projection/weights"] = np.ascontiguousarray(
        kvp_w[:, :, :, :Pq].reshape(C, H, 3 * Pq), dtype=np.float32
    )
    out[ipa_base + "v_point_projection/point_projection/weights"] = np.ascontiguousarray(
        kvp_w[:, :, :, Pq:].reshape(C, H, 3 * Pv), dtype=np.float32
    )
    out[ipa_base + "k_point_projection/point_projection/bias"] = np.ascontiguousarray(
        kvp_b[:, :, :Pq].reshape(H, 3 * Pq), dtype=np.float32
    )
    out[ipa_base + "v_point_projection/point_projection/bias"] = np.ascontiguousarray(
        kvp_b[:, :, Pq:].reshape(H, 3 * Pv), dtype=np.float32
    )


def _expand_stacked(name: str, arr: np.ndarray, out: dict[str, np.ndarray], stacked_prefixes: tuple[str, ...]) -> None:
    for pfx in stacked_prefixes:
        if name.startswith(pfx):
            for b in range(arr.shape[0]):
                out[f"{name}@{b}"] = np.ascontiguousarray(arr[b], dtype=np.float32)
            return
    out[name] = np.ascontiguousarray(arr, dtype=np.float32)


def load_af2_checkpoint_params(params_dir: str | os.PathLike[str], model_name: str) -> LoadedCheckpoint:
    """Load and convert an AF2 DeepMind .npz checkpoint into grad::af2 parameter keys."""
    npz_path = _resolve_npz_path(params_dir, model_name)
    is_multimer = "multimer" in model_name

    raw: dict[str, np.ndarray] = {}
    with np.load(npz_path, allow_pickle=False) as archive:
        for k in archive.files:
            clean = k.removeprefix(PREFIX).replace("//", "/")
            raw[clean] = np.asarray(archive[k], dtype=np.float32)

    converted: dict[str, np.ndarray] = {}
    ipa_base = "structure_module/fold_iteration/invariant_point_attention/"
    monomer_ipa_consumed = {
        ipa_base + "q_scalar/weights",
        ipa_base + "q_scalar/bias",
        ipa_base + "kv_scalar/weights",
        ipa_base + "kv_scalar/bias",
        ipa_base + "q_point_local/weights",
        ipa_base + "q_point_local/bias",
        ipa_base + "kv_point_local/weights",
        ipa_base + "kv_point_local/bias",
    }

    if not is_multimer:
        _split_monomer_ipa(raw, converted)

    for key, arr in raw.items():
        if not is_multimer and key in monomer_ipa_consumed:
            continue

        # Triangle multiplication naming + fused projection/gate for monomer checkpoints.
        if "triangle_multiplication_" in key:
            if "/right_projection/" in key or "/right_gate/" in key:
                continue
            if "/left_projection/" in key or "/left_gate/" in key:
                right_key = key.replace("/left_projection/", "/right_projection/").replace("/left_gate/", "/right_gate/")
                fused_key = key.replace("/left_projection/", "/projection/").replace("/left_gate/", "/gate/")
                arr = np.concatenate([arr, raw[right_key]], axis=-1)
                key = fused_key
            key = key.replace("/layer_norm_input/", "/left_norm_input/")
            key = key.replace("/center_layer_norm/", "/center_norm/")

        # Monomer affine_update -> multimer quat_rigid/rigid.
        if "/affine_update/" in key:
            key = key.replace("/affine_update/", "/quat_rigid/rigid/")

        # Monomer relative encoding: pair_activiations [65, 128] -> padded [73, 128].
        if key == "evoformer/pair_activiations/weights":
            padded = np.zeros((73, arr.shape[1]), dtype=np.float32)
            padded[: arr.shape[0]] = arr
            key = "evoformer/~_relative_encoding/position_activations/weights"
            arr = padded
        elif key == "evoformer/pair_activiations/bias":
            key = "evoformer/~_relative_encoding/position_activations/bias"

        # Monomer 22-class target_feat projections -> last 21 rows (matching af2_weights.h:195).
        if (
            not is_multimer
            and key in ("evoformer/left_single/weights", "evoformer/right_single/weights", "evoformer/preprocess_1d/weights")
            and arr.shape[0] == 22
        ):
            arr = arr[1:, :]

        # Multimer IPA scalar projections have no bias in DeepMind checkpoints -> zero biases.
        converted[key] = np.ascontiguousarray(arr, dtype=np.float32)

    if is_multimer:
        for proj in ("q_scalar_projection", "k_scalar_projection", "v_scalar_projection"):
            bkey = f"{ipa_base}{proj}/bias"
            if bkey not in converted:
                w = converted[f"{ipa_base}{proj}/weights"]  # [C, H, S]
                converted[bkey] = np.zeros((w.shape[1], w.shape[2]), dtype=np.float32)

    # Expand stacked layers into "<key>@<block>" to match grad/af2*.cuh forEachParam.
    tmpl_stack_pfx = (
        "evoformer/template_embedding/single_template_embedding/template_embedding_iteration/"
        if is_multimer
        else "evoformer/template_embedding/single_template_embedding/template_pair_stack/__layer_stack_no_state/"
    )
    stacked_prefixes = (
        "evoformer/extra_msa_stack/",
        "evoformer/evoformer_iteration/",
        tmpl_stack_pfx,
    )
    flat_params: dict[str, np.ndarray] = {}
    for key, arr in converted.items():
        _expand_stacked(key, arr, flat_params, stacked_prefixes)

    n_extra = int(converted["evoformer/extra_msa_stack/outer_product_mean/left_projection/weights"].shape[0])
    n_main = int(converted["evoformer/evoformer_iteration/outer_product_mean/left_projection/weights"].shape[0])
    has_pae = "predicted_aligned_error_head/logits/weights" in converted
    msa_classes = int(converted["masked_msa_head/logits/bias"].shape[0])

    tmpl_probe = tmpl_stack_pfx + "pair_transition/transition1/weights"
    has_templates = tmpl_probe in converted
    if has_templates:
        t_trans = converted[tmpl_probe]
        n_tmpl = int(t_trans.shape[0])
        tmpl_factor = int(t_trans.shape[2] // 64)
        tmpl_heads = int(converted[tmpl_stack_pfx + "triangle_attention_starting_node/feat_2d_weights"].shape[2])
        if is_multimer:
            tmpl_att_heads, tmpl_att_dim = 0, 0
        else:
            q_shape = converted["evoformer/template_embedding/attention/query_w"].shape
            tmpl_att_heads, tmpl_att_dim = int(q_shape[1]), int(q_shape[2])
        tmpl_row_features = int(converted["evoformer/template_single_embedding/weights"].shape[0])
    else:
        n_tmpl = tmpl_heads = tmpl_factor = tmpl_att_heads = tmpl_att_dim = tmpl_row_features = 0

    return LoadedCheckpoint(
        model_name=model_name,
        is_multimer=is_multimer,
        has_templates=has_templates,
        has_pae=has_pae,
        n_extra_blocks=n_extra,
        n_main_blocks=n_main,
        n_tmpl_blocks=n_tmpl,
        tmpl_heads=tmpl_heads,
        tmpl_factor=tmpl_factor,
        tmpl_att_heads=tmpl_att_heads,
        tmpl_att_dim=tmpl_att_dim,
        tmpl_row_features=tmpl_row_features,
        msa_classes=msa_classes,
        position_scale=20.0 if is_multimer else 10.0,
        params=flat_params,
    )


def residue_geometry_tables() -> dict[str, np.ndarray]:
    """Return AlphaFold 2 residue geometry tables expected by grad::af2::ResidueTables."""
    from bindcraft.af.alphafold.common import residue_constants as rc

    return {
        "default_frames": np.ascontiguousarray(rc.restype_rigid_group_default_frame, dtype=np.float32),
        "lit_pos": np.ascontiguousarray(rc.restype_atom14_rigid_group_positions, dtype=np.float32),
        "atom14_mask": np.ascontiguousarray(rc.restype_atom14_mask, dtype=np.float32),
        "atom37_mask": np.ascontiguousarray(rc.restype_atom37_mask, dtype=np.float32),
        "atom14_group": np.ascontiguousarray(rc.restype_atom14_to_rigid_group, dtype=np.int32),
        "atom37_to_14": np.ascontiguousarray(rc.restype_atom37_to_atom14, dtype=np.int32),
    }
