"""Comprehensive unit and regression tests for the PHYS-2026-001 calibration module."""

from __future__ import annotations

import math
import numpy as np
import pytest

from calibration import run_calibration as cal
from channel_b import run_channel_b as chb
from channel_c import run_channel_c as chc
from common import qi_observables as qi


@pytest.fixture(scope="module")
def data_cal():
    return cal.load_data_cal()


@pytest.fixture(scope="module")
def i3_settings():
    return cal.build_0pp_I3_settings(n_grid=11)


# ---------------------------------------------------------------------------
# 1. Exact Clebsch-Gordan Unitarity & Identical-Boson Bose Symmetry
# ---------------------------------------------------------------------------

def test_ls_helicity_orthogonality_and_bose_selection():
    maps = cal.verify_ls_helicity_maps()
    assert maps["J0_orthogonality_error_JW"] < 1e-14
    assert maps["J0_orthogonality_error_rot"] < 1e-14
    assert maps["J2_orthogonality_error_JW"] < 1e-14
    assert maps["J2_orthogonality_error_rot"] < 1e-14

    # J=1++: (0,1) and (2,1) violate identical-boson Bose symmetry; ONLY (2,2) survives
    j1 = maps["J1_bose_symmetry_waves"]
    assert j1["L0_S1"]["bose_allowed"] is False and j1["L0_S1"]["max_bose_sym_residual"] > 0.5
    assert j1["L2_S1"]["bose_allowed"] is False and j1["L2_S1"]["max_bose_sym_residual"] > 0.5
    assert j1["L2_S2"]["bose_allowed"] is True and j1["L2_S2"]["max_bose_sym_residual"] < 1e-14
    assert j1["L2_S2"]["u1_exact"] == pytest.approx(1.0, abs=1e-14)
    assert j1["L2_S2"]["u2_exact"] == pytest.approx(0.0, abs=1e-14)

    # J=2++: (2,1) violates Bose symmetry; pure partial waves match exact algebraic ratios
    assert maps["J2_L2_S1_bose_forbidden_residual"] > 0.9
    pw = maps["J2_pure_partial_wave_ratios"]
    assert pw["L0_S2"]["omega_1"] == pytest.approx(math.sqrt(3.0) / 2.0, abs=1e-14)
    assert pw["L0_S2"]["omega_2"] == pytest.approx(math.sqrt(6.0) / 2.0, abs=1e-14)
    assert pw["L0_S2"]["omega_4"] == pytest.approx(0.5, abs=1e-14)
    assert pw["L2_S0"]["omega_1"] == pytest.approx(0.0, abs=1e-14)
    assert pw["L2_S0"]["omega_2"] == pytest.approx(0.0, abs=1e-14)
    assert pw["L2_S0"]["omega_4"] == pytest.approx(1.0, abs=1e-14)
    assert pw["L2_S2"]["omega_1"] == pytest.approx(math.sqrt(3.0) / 4.0, abs=1e-14)
    assert pw["L4_S2"]["omega_2"] == pytest.approx(math.sqrt(6.0) / 12.0, abs=1e-14)


# ---------------------------------------------------------------------------
# 2. Density-Matrix Physicality, Input Guardrails, & Channel B/C Cross-Checks
# ---------------------------------------------------------------------------

def test_density_matrix_validity_and_invalid_inputs():
    for fL, d in ((0.0, 0.0), (1.0 / 3.0, 0.7), (0.848319, math.pi), (1.0, 0.0)):
        qi.validate_rho(cal.pure_state_0pp(fL, d), atol=1e-12)
    qi.validate_rho(cal.rho_chic1_unpolarized(1.0, 0.0), atol=1e-12)
    qi.validate_rho(cal.rho_chic1_unpolarized(1.05, 0.07, phi_10=0.4, phi_11=1.2), atol=1e-12)
    qi.validate_rho(cal.rho_chic2_unpolarized(1.265, 1.450, 0.808, delta4=1.1), atol=1e-12)
    for a, dp, th in ((0.82, 0.36, 0.7), (-0.5, -1.2, 1.9), (0.0, 0.8, math.pi / 4.0)):
        qi.validate_rho(cal.build_rho_bbbar_common(a, dp, th), atol=1e-12)
        qi.validate_rho(cal.build_rho_bbbar_perotti(a, dp, th), atol=1e-12)

    # Guardrails on unphysical inputs
    with pytest.raises(ValueError):
        cal.fL_from_x_transverse_over_long(-0.1)
    with pytest.raises(ValueError):
        cal.rho_chic1_unpolarized(-1.0, 0.0)
    with pytest.raises(ValueError):
        cal.rho_chic2_unpolarized(1.0, -0.2, 0.5)
    with pytest.raises(ValueError):
        cal.kinematics_equal_mass(1.733, 1.01946)  # below phi-phi threshold
    with pytest.raises(ValueError):
        cal.build_rho_bbbar_common(-1.0, 0.2, 0.0)  # zero angular rate


def test_exact_consistency_with_channel_b_and_channel_c():
    # Channel B cross-check: 0++ -> VV state & closed-form QI
    for fL, d in ((0.1918, 0.0), (0.3333, 1.1), (0.848319, 2.3)):
        r_cal = cal.pure_state_0pp(fL, d)
        r_b = chb.pure_state_from_fL_delta(fL, d)
        np.testing.assert_allclose(r_cal, r_b, rtol=0, atol=1e-15)
        a_cal = cal.analytic_qi_0pp(fL, d)
        a_b = chb.analytic_qi_pure(fL, d)
        for key in ("negativity", "entropy_S", "concurrence_3", "I3_fixed", "W_coschi", "W_cos2chi", "M2_magic"):
            assert a_cal[key] == pytest.approx(a_b[key], abs=1e-14)

    # Channel C cross-check: 1-- -> B Bbar state, Perotti unitary equivalence, & closed-form QI
    u_per = np.kron(qi.SIGMA_I, qi.SIGMA_X)
    for a, dp, th in ((0.82, math.radians(20.6), 0.7), (0.305, -0.55, math.pi / 4.0), (-0.226, -0.1, 1.2)):
        r_cal = cal.build_rho_bbbar_common(a, dp, th)
        r_c = chc.build_rho_channel_c(a, dp, th)
        np.testing.assert_allclose(r_cal, r_c, rtol=0, atol=1e-15)
        r_per = cal.build_rho_bbbar_perotti(a, dp, math.pi - th)
        np.testing.assert_allclose(r_per, u_per @ r_cal @ u_per.conj().T, rtol=0, atol=1e-14)
        q_cal = cal.qi_bbbar_closed_form(a, math.sin(dp), th)
        q_c = chc.qi_closed_form(a, math.sin(dp), th)
        for key in ("C", "N", "m12", "M2", "purity"):
            assert float(q_cal[key]) == pytest.approx(float(q_c[key]), abs=1e-14)
        assert qi.horodecki_m12(r_per) == pytest.approx(qi.horodecki_m12(r_cal), abs=1e-13)
        assert qi.concurrence_2x2(r_per) == pytest.approx(qi.concurrence_2x2(r_cal), abs=1e-13)


# ---------------------------------------------------------------------------
# 3. BESIII chi_{c0,1,2} -> phi phi Exact Calibration & Symmetry Checks
# ---------------------------------------------------------------------------

def test_chic0_phiphi_reproduction_and_cglmp_lu_rescue(data_cal, i3_settings):
    res = cal.run_chic0_calibration(data_cal, i3_settings)
    assert res["kinematics"]["kappa"] == pytest.approx(4.60967, abs=2e-4)
    cq = res["central_qi"]
    # x = 0.299 => f_L = 1 / (1 + 2 * 0.299^2) = 0.848319
    assert cq["f_L"] == pytest.approx(1.0 / (1.0 + 2.0 * 0.299**2), abs=1e-12)
    assert cq["negativity"] == pytest.approx(0.583135, abs=1e-5)
    # Crucial real-data finding: fixed-basis and Schmidt both stay < 2, yet SU(3)xSU(3) LU exceeds 2!
    assert cq["I3_fixed_delta_range"][1] < 2.0
    assert cq["I3_schmidt"] < 2.0
    assert cq["I3_found"] > 2.29 and cq["violates_cglmp_opt"] is True
    # Phase-blindness check
    assert res["phase_blindness_verification"]["max_spread_N"] < 1e-13
    assert res["phase_blindness_verification"]["max_spread_S"] < 1e-13
    assert res["phase_blindness_verification"]["max_spread_I3_found"] < 1e-5
    # Benchmark comparisons: pQCD consistent (<0.5 sigma), field-strength H_B1 far transverse
    assert abs(res["benchmarks"]["pQCD_Zhou2005"]["pull_x_sigma"]) < 0.3
    assert res["benchmarks"]["field_strength_GVmunu_HB1"]["f_L"] < 0.03
    assert res["benchmarks"]["contact_VmuVmu_HB2"]["f_L"] > 0.90


def test_chic1_bose_null_test_and_exact_5d1_observables(data_cal):
    res = cal.run_chic1_calibration(data_cal)
    bt = res["bose_null_test"]
    # u_1 = 1.05 +/- 0.05 (1 sigma), u_2 = 0.07 +/- 0.04 (1.75 sigma) => chi2 = 4.0625
    assert bt["chi2"] == pytest.approx(1.0**2 + 1.75**2, abs=1e-12)
    assert bt["p_value"] == pytest.approx(math.exp(-4.0625 / 2.0), abs=1e-12)
    assert bt["consistent_with_exact_bose"] is True

    # Exact analytic zero-parameter values for unpolarized ^5D_1 chi_c1 -> phi phi
    uq = res["exact_bose_unpolarized_qi"]
    assert uq["negativity"] == pytest.approx(1.0 / (2.0 * math.sqrt(2.0)), abs=1e-12)
    assert uq["entropy_S"] == pytest.approx(1.5 * math.log(2.0), abs=1e-12)
    assert uq["purity"] == pytest.approx(0.5, abs=1e-12)
    assert uq["I3_found"] == pytest.approx(1.0 + 1.0 / math.sqrt(3.0), abs=1e-5)
    assert uq["M2_magic"] == pytest.approx(math.log(8.0 / 3.0), abs=1e-12)

    # Pure |M=+/-1> Bell substate violates CGLMP (> 2.29)
    pq = res["exact_bose_pure_M_pm1_qi"]
    assert pq["negativity"] == pytest.approx(0.5, abs=1e-12)
    assert pq["I3_found"] > 2.29 and pq["violates_cglmp_opt"] is True

    # Exact E1+Bose zero-rate node at theta0=0, theta1=0; pure maximally entangled state at theta0=0, theta1=pi/2
    r_node, rate_node = cal.rho_chic1_e1_aligned(0.0, 0.0)
    assert r_node is None and rate_node == 0.0
    r_pure, rate_pure = cal.rho_chic1_e1_aligned(0.0, 0.5 * math.pi)
    assert r_pure is not None and rate_pure > 0.0
    assert qi.purity(r_pure) == pytest.approx(1.0, abs=1e-12)
    assert qi.negativity(r_pure, (3, 3)) == pytest.approx(0.5, abs=1e-12)


def test_chic2_phiphi_phase_blindness_and_substate_mixing(data_cal, i3_settings):
    res = cal.run_chic2_calibration(data_cal, i3_settings)
    uq = res["central_unpolarized_qi"]
    assert uq["p_M0"] + uq["p_M_pm1"] + uq["p_M_pm2"] == pytest.approx(1.0, abs=1e-14)
    # Exact delta_4 phase-blindness theorem for unpolarized chi_c2 LU invariants
    pb = res["phase_blindness_verification"]
    assert pb["max_spread_N"] < 1e-13
    assert pb["max_spread_S"] < 1e-13
    assert pb["max_spread_purity"] < 1e-13
    assert pb["max_spread_I3_found"] < 1e-5
    # Spin-2 M-mixing suppresses negativity strongly relative to M=0 substate
    m0 = res["conditional_M0_substate_qi"]
    assert m0["f_L"] == pytest.approx(1.0 / (1.0 + 2.0 * 0.808**2), abs=1e-12)
    assert m0["negativity"] > 0.98 and m0["I3_found"] > 2.85
    assert uq["negativity"] < 0.06 and uq["I3_found"] < 2.0


# ---------------------------------------------------------------------------
# 4. BESIII psi(3686) -> Lambda Lambdabar Exact Reproduction (2509.15276v2)
# ---------------------------------------------------------------------------

def test_psi3686_lambda_exact_m12_Py_and_lrt_reproduction(data_cal):
    res = cal.run_psi3686_lambda_calibration(data_cal)
    # Closed-form vs qi_observables and Perotti frame equivalence
    ver = res["analytical_and_frame_verification"]
    assert max(ver["max_closed_form_vs_core_error"].values()) < 1e-12
    assert max(ver["max_perotti_vs_common_error"].values()) < 1e-12

    # Exact Table S1 -> Table S2 reproduction across all 10 bins
    bt = res["binned_tomography_reproduction"]
    assert bt["max_S1_to_S2_m12_diff"] < 5e-4
    assert bt["max_S1_to_S2_C_diff"] < 5e-4

    # Exact reproduction of BESIII weighted m_bar_12 (10, 8, 12 bins + binning systematic)
    assert bt["weighted_m_bar_12_10bins"]["m_bar_12"] == pytest.approx(1.266, abs=1e-3)
    assert bt["weighted_m_bar_12_10bins"]["stat"] == pytest.approx(0.078, abs=1e-3)
    assert bt["weighted_m_bar_12_10bins"]["syst"] == pytest.approx(0.042, abs=1e-3)
    assert bt["weighted_m_bar_12_8bins"]["m_bar_12"] == pytest.approx(1.240, abs=1e-3)
    assert bt["weighted_m_bar_12_12bins"]["m_bar_12"] == pytest.approx(1.250, abs=1e-3)
    comb = bt["combined_10bin_m_bar_12"]
    assert comb["val"] == pytest.approx(1.266, abs=1e-3)
    assert comb["stat"] == pytest.approx(0.078, abs=1e-3)
    assert comb["syst"] == pytest.approx(0.049, abs=1e-3)
    # Consistency between independent binned m_bar_12 and global-fit theory expectation (< 1 sigma)
    assert abs(comb["pull_vs_global_fit_invvar_sigma"]) < 1.0

    # Exact reproduction of BESIII LRT test statistic t_data = 12.306 and 3.7 sigma CHSH significance
    lrt = bt["lrt_chsh_significance"]
    assert lrt["t_data_reproduced"] == pytest.approx(12.306, abs=0.01)
    assert lrt["Z_exact_gaussian_sigma"] == pytest.approx(3.7, abs=0.08)
    assert lrt["Z_toy_mc_10000_sigma"] == pytest.approx(lrt["Z_exact_gaussian_sigma"], abs=0.08)

    # Exact Py_max = 0.5 * sqrt(1 - alpha) * sin(DeltaPhi) and positive-correlation variance reduction
    gf = res["global_fit_central_predictions"]
    assert gf["Py_max"] == pytest.approx(0.07464, abs=1e-4)
    assert gf["C_pi2"] == pytest.approx(0.82, abs=1e-12)
    assert gf["m12_pi2"] == pytest.approx(1.0 + 0.82**2, abs=1e-12)
    mc_corr = res["mc_error_propagation"]["stat_correlated_rho0330"]
    mc_uncorr = res["mc_error_propagation"]["stat_uncorrelated_rho0"]
    assert mc_corr["Py_max"]["std"] < mc_uncorr["Py_max"]["std"]
    assert res["mc_error_propagation"]["syst_rounded_001_06deg"]["Py_max"]["std"] == pytest.approx(0.003, abs=5e-4)

    # L-S partial-wave check vs Table 1 of 2509.15276v2
    assert gf["LS_delta_rad"] == pytest.approx(-0.203, abs=2e-3)
    assert gf["LS_GammaS_percent"] == pytest.approx(83.7, abs=0.2)
