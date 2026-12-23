#!/usr/bin/env python3
"""Pytest verification suite for Channel E (C09: e+e- -> D*+ D*-).

Checks:
1. Exact 3x3 L-S <-> Helicity orthogonality, pure partial-wave fractions,
   Theorem E.1 (pure P-wave bound f_TL <= 3/5, algebraic ellipse, alpha <= -1/7),
   and Theorem E.2 (HQSS 3S1, 3D1 exact H_TL + H_LL = 0, psi_11, psi_01).
2. Exact 9x9 density matrix validation (Hermiticity, Tr=1, PSD, rank <= 2, zero-rate guard),
   Theorem E.3 closed-form N(pi/2), pi/2 complete phase removal, general-Theta gauge
   reduction (d1, d2) -> (0, d2 - 2*d1), and Delta_star <-> -Delta_star invariance.
3. Exact nested parameter embedding consistency for all coherent resonance models.
4. Verbatim primary-source data checks on literature/data_E.json (198 Belle bins,
   28 BESIII points, exact 4.235 GeV Belle & 4.2357 GeV BESIII cross-checks).
5. Strict finite JSON check, nested fit monotonicity, calibrated bootstrap integrity,
   and valid decoded non-blank PNG verification on channel_e/results_E.json and figures.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.qi_observables import cglmp_I3, negativity, purity, stabilizer_renyi_entropy_M2, validate_rho
from channel_e.run_channel_e import (
    FIXED_BENCHMARKS,
    MODEL_BASE_NPARAMS,
    U_LS_TO_HEL,
    V_HQSS_01,
    V_HQSS_11,
    V_HQSS_3D1_P,
    V_HQSS_3S1,
    V_HQSS_5F1,
    angular_asymmetry_alpha,
    build_rho_channel_e,
    embed_nested_seed,
    eval_resonance_model,
    load_inputs,
    negativity_pi2_closed_form,
    purity_closed_form,
)


def _assert_all_finite(obj, path: str = "root") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"


def test_partial_wave_unitarity_and_theorems_e1_e2() -> None:
    assert np.allclose(U_LS_TO_HEL.T @ U_LS_TO_HEL, np.eye(3), atol=1e-14)
    assert np.allclose(U_LS_TO_HEL @ U_LS_TO_HEL.T, np.eye(3), atol=1e-14)

    # Pure waves
    for j, expected in enumerate([(2 / 3, 0.0, 1 / 3), (2 / 15, 3 / 5, 4 / 15), (1 / 5, 2 / 5, 2 / 5)]):
        v = np.zeros(3)
        v[j] = 1.0
        assert np.allclose((U_LS_TO_HEL @ v) ** 2, expected, atol=1e-14)

    # Theorem E.1: pure P-wave ellipse & f_TL <= 3/5 & alpha <= -1/7
    rng = np.random.default_rng(12345)
    for _ in range(300):
        c1 = rng.normal() + 1j * rng.normal()
        c2 = rng.normal() + 1j * rng.normal()
        v = np.array([c1, c2, 0.0], dtype=np.complex128)
        v /= np.linalg.norm(v)
        f = np.abs(U_LS_TO_HEL @ v) ** 2
        assert abs(float(np.sum(f)) - 1.0) < 1e-13
        assert f[1] <= 0.6 + 1e-14
        assert angular_asymmetry_alpha(float(f[1])) <= -1.0 / 7.0 + 1e-14
        lhs = (f[0] - (2.0 / 3.0 - (8.0 / 9.0) * f[1])) ** 2
        rhs = (16.0 / 27.0) * f[1] * max(0.0, 1.0 - (5.0 / 3.0) * f[1])
        assert lhs <= rhs + 1e-13

    # Theorem E.2: HQSS 3S1, psi_11, psi_01, and exact 3D1 (P+F) identity H_TL + H_LL == 0
    assert np.allclose((U_LS_TO_HEL @ V_HQSS_3S1) ** 2, [2 / 7, 4 / 7, 1 / 7], atol=1e-14)
    assert np.allclose((U_LS_TO_HEL @ V_HQSS_11) ** 2, [0.0, 0.5, 0.5], atol=1e-14)
    assert np.allclose((U_LS_TO_HEL @ V_HQSS_01) ** 2, [2 / 3, 0.0, 1 / 3], atol=1e-14)
    assert np.allclose((U_LS_TO_HEL @ V_HQSS_3D1_P) ** 2, [4 / 5, 1 / 10, 1 / 10], atol=1e-14)

    for _ in range(100):
        cP = rng.normal() + 1j * rng.normal()
        cF = rng.normal() + 1j * rng.normal()
        v3d = cP * V_HQSS_3D1_P + cF * V_HQSS_5F1
        h3d = U_LS_TO_HEL @ v3d
        assert abs(h3d[1] + h3d[2]) < 1e-13
        f3d = np.abs(h3d) ** 2 / np.sum(np.abs(h3d) ** 2)
        assert abs(f3d[1] - f3d[2]) < 1e-13
        assert f3d[1] <= 0.5 + 1e-13


def test_density_matrix_and_theorem_e3() -> None:
    rng = np.random.default_rng(9876)
    for _ in range(60):
        raw = rng.exponential(1.0, size=3)
        ftt, ftl, fll = (raw / np.sum(raw)).tolist()
        d1 = float(rng.uniform(-math.pi, math.pi))
        d2 = float(rng.uniform(-math.pi, math.pi))
        th = float(rng.uniform(0.1, math.pi - 0.1))

        rho = build_rho_channel_e(ftt, ftl, fll, th, d1, d2)
        validate_rho(rho, atol=1e-12)
        evals = np.linalg.eigvalsh(0.5 * (rho + rho.conj().T))
        assert evals[0] >= -1e-12
        assert np.max(np.abs(evals[:7])) < 1e-12  # rank <= 2
        assert abs(purity(rho) - purity_closed_form(ftt, ftl, fll, th)) < 1e-12

        # General-Theta gauge reduction
        u_g = np.diag([np.exp(-1j * d1), 1.0, np.exp(-1j * d1)])
        u2_g = np.kron(u_g, u_g)
        rho_red = build_rho_channel_e(ftt, ftl, fll, th, 0.0, d2 - 2.0 * d1)
        assert np.allclose(u2_g @ rho @ u2_g.conj().T, rho_red, atol=1e-12)

        # Delta_star -> -Delta_star symmetry on Negativity
        rho_neg = build_rho_channel_e(ftt, ftl, fll, th, 0.0, -(d2 - 2.0 * d1))
        assert abs(negativity(rho_red, (3, 3)) - negativity(rho_neg, (3, 3))) < 1e-12

        # Theta = pi/2 complete phase removal & closed-form N(pi/2)
        rho90 = build_rho_channel_e(ftt, ftl, fll, 0.5 * math.pi, d1, d2)
        assert abs(negativity(rho90, (3, 3)) - negativity_pi2_closed_form(ftt, ftl, fll)) < 1e-12

    # Exact benchmark checks: Pure 1P1 maximally entangled (N=1, I3=2.8729), HQSS 3S1 (N=0.4), Pure TL (N=0.5)
    assert abs(negativity_pi2_closed_form(*FIXED_BENCHMARKS["Pure_1P1_Hybrid_psi01"]) - 1.0) < 1e-14
    assert abs(negativity_pi2_closed_form(*FIXED_BENCHMARKS["HQSS_3S1_nonrel"]) - 0.4) < 1e-14
    assert abs(negativity_pi2_closed_form(*FIXED_BENCHMARKS["Pure_TL"]) - 0.5) < 1e-14
    rho_1p1 = build_rho_channel_e(*FIXED_BENCHMARKS["Pure_1P1_Hybrid_psi01"], 0.5 * math.pi)
    i3_1p1 = cglmp_I3(rho_1p1, optimize=True, n_starts=6, seed=42)["I3_max"]
    assert abs(i3_1p1 - 4.0 * (3.0 + 2.0 * math.sqrt(3.0)) / 9.0) < 1e-4

    # Zero-rate guard: f_TL = 0 at theta = 0 must raise ValueError
    with pytest.raises(ValueError):
        build_rho_channel_e(2.0 / 3.0, 0.0, 1.0 / 3.0, 0.0)


def test_m2_non_clifford_delta2_dependence_at_pi2() -> None:
    """At Theta=pi/2, rho(pi/2) is identically independent of delta_1 and LU-invariant N is
    independent of (delta_1, delta_2), whereas non-Clifford Weyl-Heisenberg M2 genuinely varies with delta_2."""
    # 1. Exact delta_1 invariance of the density matrix rho(pi/2) itself:
    rho_a = build_rho_channel_e(*FIXED_BENCHMARKS["HQSS_3S1_nonrel"], 0.5 * math.pi, 0.0, 0.7)
    rho_b = build_rho_channel_e(*FIXED_BENCHMARKS["HQSS_3S1_nonrel"], 0.5 * math.pi, 1.9, 0.7)
    assert np.allclose(rho_a, rho_b, atol=1e-14)

    # 2. Pure 1P1: delta_2=0 gives M2=0, while JW physical phase delta_2=pi gives M2=ln(81/49)
    rho_1p1_0 = build_rho_channel_e(*FIXED_BENCHMARKS["Pure_1P1_Hybrid_psi01"], 0.5 * math.pi, 0.0, 0.0)
    rho_1p1_pi = build_rho_channel_e(*FIXED_BENCHMARKS["Pure_1P1_Hybrid_psi01"], 0.5 * math.pi, 0.0, math.pi)
    assert abs(negativity(rho_1p1_0, (3, 3)) - negativity(rho_1p1_pi, (3, 3))) < 1e-14
    assert abs(stabilizer_renyi_entropy_M2(rho_1p1_0, (3, 3)) - 0.0) < 1e-12
    assert abs(stabilizer_renyi_entropy_M2(rho_1p1_pi, (3, 3)) - math.log(81.0 / 49.0)) < 1e-12

    # 3. HQSS 3S1: N(pi/2)=0.4 invariant across delta_2, while M2 has spread > 0.24 nats
    m2_3s1 = []
    for d2 in np.linspace(0.0, math.pi, 37):
        rho = build_rho_channel_e(*FIXED_BENCHMARKS["HQSS_3S1_nonrel"], 0.5 * math.pi, 0.3, float(d2))
        assert abs(negativity(rho, (3, 3)) - 0.4) < 1e-13
        m2_3s1.append(stabilizer_renyi_entropy_M2(rho, (3, 3)))
    assert max(m2_3s1) - min(m2_3s1) > 0.20


def test_nested_parameter_embeddings() -> None:
    rng = np.random.default_rng(77)
    E_test = np.array([4.05, 4.18, 4.235, 4.415, 4.58])
    pairs = [
        ("E1a_HQSS_Ponly", "E1b_HQSS_4160F"),
        ("E1a_HQSS_Ponly", "E1c_Conv_GeneralP"),
        ("E1b_HQSS_4160F", "E2_Conv_FreePF"),
        ("E1c_Conv_GeneralP", "E2_Conv_FreePF"),
        ("E2_Conv_FreePF", "E2_Conv_FloatMG"),
        ("E2_Conv_FreePF", "E3a_Conv_Y4230_Ponly"),
        ("E3a_Conv_Y4230_Ponly", "E3b_Conv_Y4230_FreePF"),
    ]
    for src, dst in pairs:
        th = rng.normal(0.0, 1.0, size=MODEL_BASE_NPARAMS[src])
        th[0] = abs(th[0]) + 0.3
        th[1] = abs(th[1]) + 0.5
        emb = embed_nested_seed(src, th, dst)
        s0 = eval_resonance_model(E_test, src, th)[:3]
        s1 = eval_resonance_model(E_test, dst, emb)[:3]
        for a_arr, b_arr in zip(s0, s1):
            assert np.allclose(a_arr, b_arr, atol=1e-12), f"Embedding mismatch {src} -> {dst}"


def test_primary_data_provenance() -> None:
    raw = json.loads((ROOT / "literature" / "data_E.json").read_text(encoding="utf-8"))
    _assert_all_finite(raw, "data_E")
    data = load_inputs()
    assert len(data.E_all) == 198
    assert len(data.E_b) == 58
    assert len(data.E_bes) == 28

    # Verbatim cross-check at Belle 4.235 GeV (PRD 97, 012002 Table II & III)
    idx_b = int(np.argmin(np.abs(data.E_b - 4.235)))
    assert abs(data.E_b[idx_b] - 4.235) < 1e-9
    assert np.allclose(data.Y_b[idx_b], [0.012, 0.570, 0.101], atol=1e-9)
    assert abs(data.y_btot[idx_b] - 0.674) < 1e-9

    # Verbatim cross-check at BESIII 4.2357 GeV (JHEP 05 (2022) 155 Table 1)
    idx_bes = int(np.argmin(np.abs(data.E_bes - 4.2357)))
    assert abs(data.E_bes[idx_bes] - 4.2357) < 1e-9
    assert abs(data.y_bes[idx_bes] - 0.327) < 1e-9
    assert abs(data.e_bes[idx_bes] - 0.023) < 1e-9


def test_results_json_and_figures_integrity() -> None:
    res_path = ROOT / "channel_e" / "results_E.json"
    assert res_path.exists(), "channel_e/results_E.json missing — run channel_e/run_channel_e.py first"
    res = json.loads(res_path.read_text(encoding="utf-8"))
    _assert_all_finite(res, "results_E")

    # Verify strict nested monotonicity across all fitting modes
    nested_edges = [
        ("E1a_HQSS_Ponly", "E1b_HQSS_4160F"),
        ("E1a_HQSS_Ponly", "E1c_Conv_GeneralP"),
        ("E1b_HQSS_4160F", "E2_Conv_FreePF"),
        ("E1c_Conv_GeneralP", "E2_Conv_FreePF"),
        ("E2_Conv_FreePF", "E2_Conv_FloatMG"),
        ("E2_Conv_FreePF", "E3a_Conv_Y4230_Ponly"),
        ("E3a_Conv_Y4230_Ponly", "E3b_Conv_Y4230_FreePF"),
    ]
    for mode, mfits in res["coherent_resonance_fits"].items():
        for parent, child in nested_edges:
            assert mfits[child]["chi2_total"] <= mfits[parent]["chi2_total"] + 1e-3, (
                f"Monotonicity violated in {mode}: {child} > {parent}"
            )
        for mname, st in mfits.items():
            assert st["optimizer"]["best_status"] > 0

    # Verify bootstrap plus-one p-value formula & exact counts
    for ckey, cobj in res["algebraic_and_hqss_bootstrap_tests"]["covariance_models"].items():
        for hname, wins in cobj["hypotheses"].items():
            for wname, wobj in wins.items():
                k, n = wobj["k_exceed"], wobj["n_toys"]
                assert abs(wobj["p_mc_plus_one"] - (k + 1.0) / (n + 1.0)) < 1e-12
                lo, hi = wobj["p_mc_clopper_pearson_95ci"]
                assert 0.0 <= lo <= hi <= 1.0

    for tname, tobj in res["coherent_nested_bootstrap"]["tests"].items():
        k, n = tobj["k_delta_chi2_exceed"], tobj["n_toys"]
        assert abs(tobj["p_mc_delta_chi2"] - (k + 1.0) / (n + 1.0)) < 1e-12

    # Verify M2 is cleanly separated from LU-invariant pi2_phase_independent and Pure_1P1/Pure_TL scans exist
    qi = res["qi_tomography_and_phase_audit"]
    for grp in (qi["key_energies"], qi["theory_benchmarks"]):
        for name, item in grp.items():
            assert "M2_nats" not in item["pi2_phase_independent"], f"Non-LU-invariant M2 inside pi2_phase_independent for {name}"
            m2blk = item["pi2_basis_and_phase_dependent_M2"]
            assert m2blk["M2_min_nats"] <= m2blk["M2_max_nats"] + 1e-12
    assert "I3_min" in qi["theory_benchmarks"]["Pure_1P1_Hybrid_psi01"]["pi4_phase_scan_Delta_star_0_to_pi"]
    assert "I3_min" in qi["theory_benchmarks"]["Pure_TL"]["pi4_phase_scan_Delta_star_0_to_pi"]

    # Verify all 4 PNG figures exist, > 1 KB, decode cleanly, and are non-blank
    from matplotlib import image as mpimg

    figs = res["figures"]
    assert len(figs) == 4
    for rel in figs:
        p = ROOT / rel
        assert p.exists(), f"Missing figure: {p}"
        assert p.stat().st_size > 1024, f"Suspiciously small PNG: {p}"
        img = mpimg.imread(str(p))
        assert img.ndim >= 2 and img.shape[0] > 100 and img.shape[1] > 100
        assert float(np.std(img)) > 0.02, f"Blank or uniform PNG: {p}"
