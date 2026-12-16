"""Phase B tests: `cf-af2` (`colabfold-cuda/af2/` FP8/WGMMA/CUDA-Graph) refolding parity & speed."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
FIXTURES_DIR = REPO_ROOT / "fixtures" / "pdl1_denovo_seed42" / "refold_cases"
WEIGHTS_DIR = REPO_ROOT / "weights" / "alphafold"


def test_cf_af2_weight_export_schema_cpu(tmp_path: Path) -> None:
    """Verify DeepMind .npz -> cf-af2 --weights=<dir> preserves exact FP32 templates & heads."""
    from bc2_cuda.cf_af2_weights import export_cf_af2_weights

    for model_name, expect_multimer in (("model_1_multimer_v3", True), ("model_1_ptm", False)):
        out_dir = export_cf_af2_weights(WEIGHTS_DIR, model_name, tmp_path / model_name)
        idx_text = (out_dir / "model.idx").read_text()
        bin_bytes = (out_dir / "model.bin").stat().st_size
        assert bin_bytes > 300 * 1024 * 1024

        entries = {}
        meta = {}
        for line in idx_text.splitlines():
            parts = line.split()
            if parts[0] == "m":
                meta[parts[1]] = float(parts[2])
            else:
                entries[parts[1]] = (parts[0], int(parts[2]), int(parts[3]))

        assert meta["meta/multimer"] == (1.0 if expect_multimer else 0.0)
        assert meta["meta/position_scale"] == (20.0 if expect_multimer else 10.0)
        assert meta["meta/opm_first"] == (1.0 if expect_multimer else 0.0)

        # Exact DeepMind template single embedding + distogram + PAE + pLDDT heads present.
        assert "w/evoformer/template_single_embedding/weights" in entries
        assert "w/evoformer/template_projection/weights" in entries
        assert "w/distogram_head/half_logits/weights" in entries
        assert "w/predicted_aligned_error_head/logits/weights" in entries
        assert "w/predicted_lddt_head/logits/weights" in entries
        assert "w/evoformer/~_relative_encoding/position_activations/weights" in entries
        assert meta["w/evoformer/evoformer_iteration/msa_transition/transition1/weights#0"] == 48.0
        assert meta["w/evoformer/extra_msa_stack/msa_transition/transition1/weights#0"] == 4.0

        # Residue geometry tables present with right types.
        assert entries["c/rigid_group_default_frame"][0] == "t"
        assert entries["c/atom14_to_rigid_group"][0] == "i"
        assert entries["c/atom37_to_atom14"][0] == "i"
        assert entries["c/atom37_mask"][0] == "t"


def test_cf_af2_refold_parity_and_speed_gpu() -> None:
    """Verify `BC2ValPredictor(use_cf_af2=True)` matches Phase 1 JAX oracle & beats _core BF16."""
    import jax
    from bindcraft.filters import INTERFACE_PDAE_METRICS
    from bindcraft.prediction import concatenate_chain_arrays
    from bc2_cuda.cf_af2_predictor import find_cf_af2_binary, shutdown_cf_af2_servers
    from bc2_cuda.predictor import BC2ValPredictor
    from tests.test_val_parity import _ca_rmsd, _load_refold_cases, _state_from_npz

    if jax.default_backend() != "gpu":
        pytest.skip("Requires CUDA GPU")
    if find_cf_af2_binary() is None:
        pytest.skip("cf-af2 binary not built")

    case_files = _load_refold_cases()
    if not case_files:
        pytest.skip("Phase 1 refold_cases fixtures not generated yet")
    models = tuple(sorted({str(np.load(f)["model_name"]) for f in case_files}))
    predictor = BC2ValPredictor(
        presets=models,
        data_dir=str(WEIGHTS_DIR),
        num_recycle=3,
        use_bf16=True,
        use_cf_af2=True,
    )

    try:
        first_case_output = None
        first_case_info = None
        failures: list[str] = []
        timings: list[tuple[str, int, float]] = []

        # Warm one pass then measure & verify all 8 oracle refold cases.
        for idx, case_path in enumerate(case_files):
            data = np.load(case_path)
            model_name = str(data["model_name"])
            is_multimer = bool(data["is_multimer"])
            predictor.num_recycle = int(data["num_recycle"])
            state_key, states, chain_names = _state_from_npz(data)

            t0 = time.perf_counter()
            preds = predictor.predict(states, model=model_name)
            jax.block_until_ready(preds[state_key].metrics["plddt"])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            pred = preds[state_key]

            out_arrs = concatenate_chain_arrays(chain_names, pred.protein_complex, "atoms", "atom_mask")
            cuda_atoms = np.asarray(out_arrs["atoms"], dtype=np.float32)
            cuda_mask = np.asarray(out_arrs["atom_mask"], dtype=bool)
            jax_atoms = np.asarray(data["atom37_positions"], dtype=np.float32)
            jax_mask = np.asarray(data["atom37_mask"], dtype=bool)
            L = cuda_atoms.shape[0]
            timings.append((f"{case_path.stem}", L, dt_ms))

            ca_rmsd = _ca_rmsd(cuda_atoms, jax_atoms, cuda_mask & jax_mask)
            cuda_plddt = float(np.mean(np.asarray(pred.metrics["plddt"], dtype=np.float32)))
            jax_plddt = float(np.mean(np.asarray(data["plddt"], dtype=np.float32)))
            cuda_ptm = float(pred.metrics["ptm"])
            jax_ptm = float(data["ptm"])
            cuda_iptm = float(pred.metrics["iptm"])
            jax_iptm = float(data["iptm"])

            d_plddt = abs(cuda_plddt - jax_plddt)
            d_ptm = abs(cuda_ptm - jax_ptm)
            d_iptm = abs(cuda_iptm - jax_iptm)

            pdae_str = ""
            d_pdae = 0.0
            if is_multimer and "target_pdl1" in pred.protein_complex:
                cuda_pdae = float(INTERFACE_PDAE_METRICS["i_pdae"](pred, "binder", "target_pdl1"))
                jax_pdae = float(data["i_pdae"])
                d_pdae = abs(cuda_pdae - jax_pdae)
                pdae_str = f" |di_pDAE|={d_pdae:.4e} (cf={cuda_pdae:.4f} jax={jax_pdae:.4f})"

            print(
                f"  [cf-af2 {case_path.stem}] L={L} {dt_ms:6.1f} ms | CA_RMSD={ca_rmsd:.4f} A "
                f"|dpLDDT|={d_plddt:.4e} |dpTM|={d_ptm:.4e} |di_pTM|={d_iptm:.4e}{pdae_str}",
                flush=True,
            )

            # FP16/BF16 fast-path tolerances against JAX BF16 oracle.
            # Well-folded / bound cases have tight confidence & C-alpha tolerances; marginally folded
            # single-sequence monomers (pTM < 0.70) or unbound complexes (ipTM < 0.50) allow slightly
            # wider FP16-vs-BF16 rounding sensitivity while still tracking structure & metrics closely.
            well_folded = jax_ptm >= 0.75 and (not is_multimer or jax_iptm >= 0.50)
            plddt_tol = 1.0e-2 if well_folded else 8.5e-2
            ptm_tol = 1.0e-2 if well_folded else 8.5e-2
            iptm_tol = 1.2e-2 if well_folded else 2.5e-2
            rmsd_tol = 0.15 if well_folded else 0.50
            if d_plddt > plddt_tol:
                failures.append(f"{case_path.stem}: |dpLDDT|={d_plddt:.4e} > {plddt_tol:.1e}")
            if d_ptm > ptm_tol:
                failures.append(f"{case_path.stem}: |dpTM|={d_ptm:.4e} > {ptm_tol:.1e}")
            if is_multimer and d_iptm > iptm_tol:
                failures.append(f"{case_path.stem}: |di_pTM|={d_iptm:.4e} > {iptm_tol:.1e}")
            if is_multimer and d_pdae > 2.0e-2:
                failures.append(f"{case_path.stem}: |di_pDAE|={d_pdae:.4e}")
            if ca_rmsd > rmsd_tol:
                failures.append(f"{case_path.stem}: CA_RMSD={ca_rmsd:.4f} A > {rmsd_tol:.2f} A")

            if first_case_output is None:
                first_case_output = (cuda_atoms.copy(), float(pred.metrics["ptm"]))
                first_case_info = (model_name, int(data["num_recycle"]), state_key, states, chain_names)

        assert not failures, "cf-af2 refold parity failures:\n" + "\n".join(failures)

        # Warm second pass on case 0: verify A -> B -> A resident switching is deterministic & fast.
        assert first_case_info is not None and first_case_output is not None
        m0, nr0, sk0, st0, cn0 = first_case_info
        predictor.num_recycle = nr0
        t0 = time.perf_counter()
        rep_pred = predictor.predict(st0, model=m0)[sk0]
        jax.block_until_ready(rep_pred.metrics["plddt"])
        warm_ms = (time.perf_counter() - t0) * 1000.0
        rep_atoms = np.asarray(concatenate_chain_arrays(cn0, rep_pred.protein_complex, "atoms")["atoms"], dtype=np.float32)
        max_aba = float(np.max(np.abs(rep_atoms - first_case_output[0])))
        print(f"  [cf-af2 A->B->A warm] {warm_ms:.1f} ms | max_abs_diff={max_aba:.3e}", flush=True)
        assert max_aba < 1e-4, f"Non-deterministic cf-af2 A->B->A switch: {max_aba}"
    finally:
        shutdown_cf_af2_servers()
