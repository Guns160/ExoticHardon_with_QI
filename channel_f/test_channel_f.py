#!/usr/bin/env python3
"""
Unit & regression test suite for Channel F:
  Spin-2 all-charm tetraquark candidates X(6600)/X(6900)/X(7100) -> J/psi J/psi & J/psi psi(2S)
  and tensor glueball benchmark f_2(2340) -> phi phi.
"""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from common import qi_observables as qi  # noqa: E402
from channel_f import run_channel_f as cf  # noqa: E402
DATA_F = REPO_ROOT / "literature" / "data_F.json"
RESULTS_F = REPO_ROOT / "channel_f" / "results_F.json"
FIG_DIR = REPO_ROOT / "channel_f" / "figures"


def _assert_all_finite(obj, path="root"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")
    elif isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"


def test_json_files_exist_and_strictly_finite():
    assert DATA_F.is_file()
    assert RESULTS_F.is_file()
    with open(DATA_F, "r", encoding="utf-8") as f:
        d = json.load(f)
    with open(RESULTS_F, "r", encoding="utf-8") as f:
        r = json.load(f)
    _assert_all_finite(d, "data_F")
    _assert_all_finite(r, "results_F")
    assert r["status"] == "STATUS: BLOCKED_BY_INPUT_GAP"


def test_ls_helicity_orthogonality_and_bose_rules():
    assert np.allclose(cf.U_ID.T @ cf.U_ID, np.eye(4), atol=1e-14)
    assert np.allclose(cf.U_ID @ cf.U_ID.T, np.eye(4), atol=1e-14)
    assert np.allclose(cf.U_NONID.T @ cf.U_NONID, np.eye(5), atol=1e-14)
    assert np.allclose(cf.U_NONID @ cf.U_NONID.T, np.eye(5), atol=1e-14)
    # ^3D_2 (column 2 of U_NONID) couples EXCLUSIVELY to (A_{+0} - A_{0+})/sqrt(2)
    assert abs(cf.U_NONID[0, 2]) < 1e-15
    assert abs(cf.U_NONID[1, 2]) < 1e-15
    assert abs(cf.U_NONID[4, 2]) < 1e-15
    assert abs(cf.U_NONID[2, 2] + cf.U_NONID[3, 2]) < 1e-15


def test_covariant_benchmarks_threshold_and_massless_limits():
    mV = 3.0969
    # Threshold limit M -> 2 mV recovers pure ^5S_2 identically for 2_m^+, Contact, F*F
    A_ref = np.array(cf.model_amplitudes_equal_mass("pure_5S2", 6.847, mV))
    for name in ["minimal_2m_plus", "contact_g5", "field_strength_g1"]:
        A_thr = np.array(cf.model_amplitudes_equal_mass(name, 2.0 * mV + 1e-6, mV))
        assert np.allclose(A_thr, A_ref, atol=1e-5), f"{name} threshold limit failed"
    # Ultra-relativistic limit beta -> 1 of F*F (g1=1) leaves ONLY A_{+-}
    A_ff_hi = cf.model_amplitudes_equal_mass("field_strength_g1", 1000.0, mV)
    assert 2 * abs(A_ff_hi[3]) ** 2 > 0.9999
    # Exact 2_m^+ at M=6.9 GeV matches Bolognesi/JHUGen mod_Graviton.F90
    A00, App, Ap0, Apm = cf.model_amplitudes_equal_mass("minimal_2m_plus", 6.9, mV)
    assert abs(abs(A00) ** 2 - 0.1243) < 1e-3
    assert abs(2 * abs(App) ** 2 - 0.0495) < 1e-3
    assert abs(4 * abs(Ap0) ** 2 - 0.3687) < 1e-3
    assert abs(2 * abs(Apm) ** 2 - 0.4575) < 1e-3


def test_theorem_f6_ppt_and_f7_icosahedral_separability():
    # Exact 3-inequality PPT check across compact S-wave models
    for name in ["pure_5S2", "minimal_2m_plus", "contact_g5", "field_strength_g1", "chen_model_II_DQM_trace"]:
        amps = cf.model_amplitudes_equal_mass(name, 6.847, 3.0969)
        rho = cf.build_rho_VV_2pp(*amps, theta_star=None)
        qi.validate_rho(rho)
        assert qi.negativity(rho, (3, 3)) < 1e-14, f"{name} unpolarized must be PPT!"
        assert cf.realignment_norm(rho) <= 1.0 + 1e-12
    # Pure ^5S_2 unpolarized has purity = 1/5 and exact 12-vertex icosahedral separable decomposition
    amps_5s2 = cf.model_amplitudes_equal_mass("pure_5S2", 6.847, 3.0969)
    rho_5s2 = cf.build_rho_VV_2pp(*amps_5s2, theta_star=None)
    assert abs(qi.purity(rho_5s2) - 0.2) < 1e-14

    phi = (1.0 + np.sqrt(5.0)) / 2.0
    verts = np.array([
        [0, 1, phi], [0, -1, phi], [0, 1, -phi], [0, -1, -phi],
        [1, phi, 0], [-1, phi, 0], [1, -phi, 0], [-1, -phi, 0],
        [phi, 0, 1], [-phi, 0, 1], [phi, 0, -1], [-phi, 0, -1],
    ], dtype=np.float64)
    verts /= np.linalg.norm(verts, axis=1, keepdims=True)
    Sx = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=complex) / np.sqrt(2)
    Sy = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], dtype=complex) / np.sqrt(2)
    Sz = np.diag([1.0, 0.0, -1.0]).astype(complex)
    UB = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=complex)
    rho_sep = np.zeros((9, 9), dtype=complex)
    for nx, ny, nz in verts:
        Sn = nx * Sx + ny * Sy + nz * Sz
        pA = 0.5 * Sn @ (np.eye(3) + Sn)
        # Verify each term is a pure rank-1 state
        assert abs(np.trace(pA) - 1.0) < 1e-14
        assert abs(np.trace(pA @ pA) - 1.0) < 1e-14
        pB = UB @ pA @ UB.conj().T
        rho_sep += np.kron(pA, pB) / 12.0
    assert np.allclose(rho_sep, rho_5s2, atol=1e-14)


def test_direct_lorentz_contraction_matches_W3_signs():
    """Verify eval_W3_from_F matches direct 4-vector Lorentz contraction to 1e-14 for BOTH ll and PP."""
    M, m = 6.847, 3.0969
    E = M / 2.0
    p = np.sqrt(E**2 - m**2)
    q1 = np.array([E, 0, 0, +p])
    q2 = np.array([E, 0, 0, -p])
    P_spin2 = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    P_spin2[i, j, k, l] = 0.5 * ((i == k) * (j == l) + (i == l) * (j == k)) - (1.0 / 3.0) * (i == j) * (k == l)

    A00, App, Ap0, Apm = cf.model_amplitudes_equal_mass("contact_g5", M, m)
    F_con = np.array([[App, Ap0, Apm], [Ap0, A00, Ap0], [Apm, Ap0, App]], dtype=complex)
    rng = np.random.default_rng(123)
    pts = [(rng.uniform(0.2, 2.9), rng.uniform(0.2, 2.9), rng.uniform(0.1, 6.0)) for _ in range(8)]
    for mode in ["ll", "PP"]:
        ratios = []
        for th1, th2, ph in pts:
            k1 = np.array([(p / m) * np.cos(th1), np.sin(th1), 0.0, (E / m) * np.cos(th1)])
            k2 = np.array([(p / m) * np.cos(th2), np.sin(th2) * np.cos(ph), np.sin(th2) * np.sin(ph), -(E / m) * np.cos(th2)])
            if mode == "PP":
                T1 = np.outer(k1[1:], k1[1:])
                T2 = np.outer(k2[1:], k2[1:])
            else:
                T1 = np.eye(3) + np.outer(q1[1:], q1[1:]) / m**2 - np.outer(k1[1:], k1[1:])
                T2 = np.eye(3) + np.outer(q2[1:], q2[1:]) / m**2 - np.outer(k2[1:], k2[1:])
            v_lor = float(np.einsum("ijkl,ik,jl->", P_spin2, T1, T2))
            v_w3 = float(cf.eval_W3_from_F(F_con, np.array([np.cos(th1)]), np.array([np.cos(th2)]), np.array([ph]), mode=mode)[0])
            ratios.append(v_lor / v_w3)
        assert np.std(ratios) / np.mean(ratios) < 1e-14


def test_w3_normalization_universal_phi_bound_and_mimicry():
    c1, c2, ph, w = cf.make_quadrature_3d(16, 32)
    for mname in ["pure_5S2", "minimal_2m_plus", "contact_g5", "field_strength_g1", "2h_plus_g4", "mimic_1pp"]:
        A00, App, Ap0, Apm = cf.model_amplitudes_equal_mass(mname, 6.847, 3.0969)
        F = np.array([[App, Ap0, Apm], [Ap0, A00, Ap0], [Apm, Ap0, App]], dtype=complex)
        for mode in ["ll", "PP"]:
            W = cf.eval_W3_from_F(F, c1, c2, ph, mode=mode)
            assert np.all(W >= -1e-14)
            assert abs(np.sum(w * W) - 1.0) < 1e-13
            c_cos1 = float(np.sum(w * W * 2.0 * np.cos(ph)))
            c_cos2 = float(np.sum(w * W * 2.0 * np.cos(2.0 * ph)))
            assert abs(c_cos1) < 1e-13
            if mode == "ll":
                assert abs(c_cos2) <= 0.25 + 1e-12
                assert abs(c_cos2 - abs(App) ** 2 / 2.0) < 1e-13
            else:
                assert abs(c_cos2 - 2.0 * abs(App) ** 2) < 1e-13

    # Exact mimicry: 2_h^+ == 0_h^+ and mimic_1pp == 1^+ in 3D
    W_2hp = cf.eval_W3_from_F(
        (lambda x: np.array([[x[1], x[2], x[3]], [x[2], x[0], x[2]], [x[3], x[2], x[1]]], dtype=complex))(
            cf.model_amplitudes_equal_mass("2h_plus_g4", 6.9, 3.0969)
        ), c1, c2, ph, mode="ll"
    )
    W_0hp = cf.eval_W3_from_F(cf.make_F_cms_model("0_h^+", 6.9, 3.0969), c1, c2, ph, mode="ll")
    assert np.allclose(W_2hp, W_0hp, atol=1e-14)

    W_m1p = cf.eval_W3_from_F(
        (lambda x: np.array([[x[1], x[2], x[3]], [x[2], x[0], x[2]], [x[3], x[2], x[1]]], dtype=complex))(
            cf.model_amplitudes_equal_mass("mimic_1pp", 6.9, 3.0969)
        ), c1, c2, ph, mode="ll"
    )
    W_1p = cf.eval_W3_from_F(cf.make_F_cms_model("1^+", 6.9, 3.0969), c1, c2, ph, mode="ll")
    assert np.allclose(W_m1p, W_1p, atol=1e-14)


def test_5d_unpolarized_equals_3d_fisher_and_phase_rank():
    with open(RESULTS_F, "r", encoding="utf-8") as f:
        r = json.load(f)
    fim3 = np.array(r["fisher_tomography"]["FIM_3d_2mp_ll_pure"])
    fim5_unp = np.array(r["fisher_tomography"]["FIM_5d_2mp_unpol"])
    assert np.allclose(fim3, fim5_unp, rtol=1e-4, atol=1e-6)
    # Phase blindness at delta=0 in 3D
    assert abs(r["fisher_tomography"]["phase_FIM_delta0_ll"]) < 1e-15
    # 5D polarized M=0 unlocks all 6 parameters (3 ratios + 3 phases) vs only 4/6 unpolarized
    assert r["fisher_tomography"]["rank_6param_with_phases_unpol"] == 4
    assert r["fisher_tomography"]["rank_6param_with_phases_M0"] == 6
    # PP analyzer outperforms ll by > 1000x in 3D FIM determinant
    assert r["fisher_tomography"]["det_gain_PP_over_ll_3d"] > 1000.0


def test_polarized_m0_bell_violation_and_unpolarized_no_violation():
    with open(RESULTS_F, "r", encoding="utf-8") as f:
        r = json.load(f)
    b2m = r["benchmarks_X6900_6p847GeV"]["minimal_2m_plus"]
    assert b2m["QI_unpolarized_rank5"]["is_PPT"] is True
    assert b2m["QI_unpolarized_rank5"]["cglmp_I3_max"] < 2.0
    m0_90 = r["polarization_scan_QI"]["minimal_2m_plus"]["M0_pure"]["pi_over_2"]
    assert m0_90["violates_bell"] is True
    assert m0_90["cglmp_I3_max"] > 2.5


def test_mc_toy_validation_and_figures_present():
    with open(RESULTS_F, "r", encoding="utf-8") as f:
        r = json.load(f)
    mc = r["mc_toy_validation"]
    assert mc["n_failed"] == 0, f"MC optimizer failed on {mc['n_failed']} toys"
    assert mc["n_converged"] == mc["n_toys"]
    ratios = mc["ratio_emp_to_cr"]
    for val in ratios:
        assert 0.80 < val < 1.25, f"MC empirical/CRB ratio out of range: {ratios}"

    expected_figs = [
        "fig1_spin2_qi_polarization.png",
        "fig2_2pp_amplitude_space_map.png",
        "fig3_fisher_reach_comparison.png",
        "fig4_acceptance_and_layers_audit.png",
    ]
    for fn in expected_figs:
        p = FIG_DIR / fn
        assert p.is_file() and p.stat().st_size > 20_000, f"Missing or tiny figure: {p}"
