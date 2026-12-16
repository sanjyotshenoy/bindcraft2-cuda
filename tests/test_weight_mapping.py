"""CPU unit tests verifying DeepMind AF2 .npz -> grad::af2 parameter mapping for all 10 checkpoints."""
from __future__ import annotations

from pathlib import Path
import pytest

from bc2_cuda.weights import load_af2_checkpoint_params, residue_geometry_tables


WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights" / "alphafold"
ALL_MODELS = [
    *(f"model_{i}_multimer_v3" for i in range(1, 6)),
    *(f"model_{i}_ptm" for i in range(1, 6)),
]


@pytest.mark.skipif(not WEIGHTS_DIR.is_dir(), reason="AF2 weights not present")
@pytest.mark.parametrize("model_name", ALL_MODELS)
def test_checkpoint_mapping_completeness(model_name: str) -> None:
    ckpt = load_af2_checkpoint_params(WEIGHTS_DIR, model_name)
    is_multimer = "multimer" in model_name
    assert ckpt.is_multimer is is_multimer
    assert ckpt.has_pae is True
    assert ckpt.n_extra_blocks == 4
    assert ckpt.n_main_blocks == 48
    assert ckpt.position_scale == (20.0 if is_multimer else 10.0)

    expected_tmpl = is_multimer or model_name in ("model_1_ptm", "model_2_ptm")
    assert ckpt.has_templates is expected_tmpl

    # Core embedder keys & exact sizes expected by grad/af2io.cuh
    assert ckpt.params["evoformer/preprocess_msa/weights"].shape == (49, 256)
    assert ckpt.params["evoformer/preprocess_1d/weights"].shape == (21, 256)
    assert ckpt.params["evoformer/left_single/weights"].shape == (21, 128)
    assert ckpt.params["evoformer/right_single/weights"].shape == (21, 128)
    assert ckpt.params["evoformer/~_relative_encoding/position_activations/weights"].shape == (73, 128)
    assert ckpt.params["evoformer/extra_msa_activations/weights"].shape == (25, 64)

    # Stacked blocks expanded cleanly to @0 .. @47 and @0 .. @3
    for b in (0, 47):
        assert ckpt.params[f"evoformer/evoformer_iteration/triangle_multiplication_outgoing/projection/weights@{b}"].shape == (128, 256)
        assert ckpt.params[f"evoformer/evoformer_iteration/triangle_multiplication_outgoing/gate/weights@{b}"].shape == (128, 256)
        assert ckpt.params[f"evoformer/evoformer_iteration/triangle_multiplication_outgoing/left_norm_input/scale@{b}"].shape == (128,)
        assert ckpt.params[f"evoformer/evoformer_iteration/triangle_multiplication_outgoing/center_norm/scale@{b}"].shape == (128,)
    for b in (0, 3):
        assert ckpt.params[f"evoformer/extra_msa_stack/outer_product_mean/left_projection/weights@{b}"].shape == (64, 32)

    # Structure module IPA & quat_rigid shapes
    ipa = "structure_module/fold_iteration/invariant_point_attention/"
    assert ckpt.params[ipa + "q_scalar_projection/weights"].shape == (384, 12, 16)
    assert ckpt.params[ipa + "q_scalar_projection/bias"].shape == (12, 16)
    assert ckpt.params[ipa + "k_point_projection/point_projection/weights"].shape == (384, 12, 12)
    assert ckpt.params[ipa + "v_point_projection/point_projection/weights"].shape == (384, 12, 24)
    assert ckpt.params["structure_module/fold_iteration/quat_rigid/rigid/weights"].shape == (384, 6)

    # Heads
    assert ckpt.params["predicted_lddt_head/logits/weights"].shape == (128, 50)
    assert ckpt.params["predicted_aligned_error_head/logits/weights"].shape == (128, 64)
    assert ckpt.params["distogram_head/half_logits/weights"].shape == (128, 64)
    assert ckpt.params["experimentally_resolved_head/logits/weights"].shape == (384, 37)

    if expected_tmpl:
        assert ckpt.n_tmpl_blocks == 2
        assert ckpt.tmpl_row_features == (34 if is_multimer else 57)


def test_residue_geometry_tables() -> None:
    t = residue_geometry_tables()
    assert t["default_frames"].shape == (21, 8, 4, 4)
    assert t["lit_pos"].shape == (21, 14, 3)
    assert t["atom14_mask"].shape == (21, 14)
    assert t["atom37_mask"].shape == (21, 37)
    assert t["atom14_group"].shape == (21, 14)
    assert t["atom37_to_14"].shape == (21, 37)
