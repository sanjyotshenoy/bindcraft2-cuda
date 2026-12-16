"""Export DeepMind AlphaFold 2 .npz checkpoints into colabfold-cuda/af2 (--weights=<dir>) format.

Produces exact float32 `model.idx` + `model.bin` directories matching the weight graph expected by
`third_party/colabfold-cuda/af2/src/{af2.cu,evoformer.cuh,templates.cuh,structure.cuh}`:
  - Preserves exact DeepMind float32 weights (zero int5 quantization loss).
  - Preserves `template_single_embedding`, `template_projection`, and `distogram_head` on all
    checkpoints that carry them (unlike LocalFold's slimmed web bundles).
  - Applies the exact Haiku -> AF2-multimer graph transforms (`af2_weights.h`) while keeping
    Evoformer/Extra-MSA/Template layers stacked (`[48, ...]`, `[4, ...]`, `[2, ...]`).
"""
from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import numpy as np

from bc2_cuda.weights import PREFIX, _resolve_npz_path, _split_monomer_ipa, residue_geometry_tables


_SCHEMA_VERSION = "bc2_cf_af2_v1"


def convert_npz_to_cf_af2_tensors(
    params_dir: str | os.PathLike[str],
    model_name: str,
) -> tuple[dict[str, np.ndarray], bool]:
    """Convert a DeepMind AF2 .npz checkpoint into stacked `w/<module>/<param>` arrays."""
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

        # Triangle multiplication fused naming + projection/gate concat for monomer checkpoints.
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

        # Monomer 22-class target_feat projections -> last 21 rows (af2_weights.h:195).
        if (
            not is_multimer
            and key in ("evoformer/left_single/weights", "evoformer/right_single/weights", "evoformer/preprocess_1d/weights")
            and arr.shape[0] == 22
        ):
            arr = arr[1:, :]

        converted[key] = np.ascontiguousarray(arr, dtype=np.float32)

    if is_multimer:
        for proj in ("q_scalar_projection", "k_scalar_projection", "v_scalar_projection"):
            bkey = f"{ipa_base}{proj}/bias"
            if bkey not in converted:
                w = converted[f"{ipa_base}{proj}/weights"]  # [C, H, S]
                converted[bkey] = np.zeros((w.shape[1], w.shape[2]), dtype=np.float32)

    return converted, is_multimer


def default_cf_af2_weights_root(params_dir: str | os.PathLike[str]) -> Path:
    env_dir = os.environ.get("BC2_CF_AF2_WEIGHTS_DIR")
    if env_dir:
        return Path(env_dir)
    base = Path(params_dir).resolve()
    if base.name == "params":
        base = base.parent
    return base.parent / "cf_af2_weights"


def export_cf_af2_weights(
    params_dir: str | os.PathLike[str],
    model_name: str,
    out_dir: str | os.PathLike[str],
) -> Path:
    """Write `<out_dir>/{model.idx,model.bin}` for `cf-af2 --weights=<out_dir>` atomically."""
    out_path = Path(out_dir)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    marker = out_path / ".schema"
    if (out_path / "model.idx").is_file() and (out_path / "model.bin").is_file():
        if marker.is_file() and marker.read_text().strip() == _SCHEMA_VERSION:
            return out_path

    converted, is_multimer = convert_npz_to_cf_af2_tensors(params_dir, model_name)
    tables = residue_geometry_tables()

    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{model_name}_tmp_", dir=str(out_path.parent)))
    try:
        idx_lines: list[str] = []
        offset_words = 0
        bin_path = tmp_dir / "model.bin"
        with open(bin_path, "wb") as bf:

            def _write_array(kind: str, name: str, arr: np.ndarray, write_shape_meta: bool = False) -> None:
                nonlocal offset_words
                # 16-byte (4-word) alignment for vectorized cuBLAS/CUDA loads.
                pad_words = (-offset_words) & 3
                if pad_words:
                    bf.write(b"\x00" * (pad_words * 4))
                    offset_words += pad_words
                dtype = np.int32 if kind == "i" else np.float32
                flat = np.ascontiguousarray(arr, dtype=dtype).ravel()
                bf.write(flat.tobytes())
                n = int(flat.size)
                idx_lines.append(f"{kind} {name} {offset_words} {n}\n")
                offset_words += n
                if write_shape_meta:
                    idx_lines.append(f"m {name}#r {arr.ndim}\n")
                    for axis, dim in enumerate(arr.shape):
                        idx_lines.append(f"m {name}#{axis} {int(dim)}\n")

            for key in sorted(converted):
                _write_array("t", f"w/{key}", converted[key], write_shape_meta=True)

            # Structure module residue geometry tables (af2_weights.h:238-244, structure.cuh:612).
            _write_array("t", "c/rigid_group_default_frame", tables["default_frames"])
            _write_array("i", "c/atom14_to_rigid_group", tables["atom14_group"])
            _write_array("t", "c/atom14_rigid_group_positions", tables["lit_pos"])
            _write_array("t", "c/atom14_mask", tables["atom14_mask"])
            _write_array("i", "c/atom37_to_atom14", tables["atom37_to_14"])
            _write_array("t", "c/atom37_mask", tables["atom37_mask"])

        idx_lines.append(f"m meta/multimer {1 if is_multimer else 0}\n")
        idx_lines.append(f"m meta/position_scale {20.0 if is_multimer else 10.0}\n")
        idx_lines.append(f"m meta/opm_first {1 if is_multimer else 0}\n")

        (tmp_dir / "model.idx").write_text("".join(idx_lines))
        (tmp_dir / ".schema").write_text(_SCHEMA_VERSION + "\n")

        if out_path.exists():
            shutil.rmtree(out_path, ignore_errors=True)
        try:
            tmp_dir.rename(out_path)
        except OSError:
            # Another concurrent process won the race and already populated out_path.
            if (out_path / "model.idx").is_file() and (out_path / "model.bin").is_file():
                shutil.rmtree(tmp_dir, ignore_errors=True)
                return out_path
            raise
        return out_path
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def ensure_cf_af2_weights(
    params_dir: str | os.PathLike[str],
    model_name: str,
    cache_root: str | os.PathLike[str] | None = None,
) -> Path:
    root = Path(cache_root) if cache_root is not None else default_cf_af2_weights_root(params_dir)
    return export_cf_af2_weights(params_dir, model_name, root / model_name)
