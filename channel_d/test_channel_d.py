"""Regression and first-principles physics tests for Channel D (PHYS-2026-001)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from channel_d import run_channel_d as d
from common import qi_observables as qi


def _assert_all_finite(obj, path="root"):
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{idx}]")


def test_data_d_integrity_and_kinematic_guardrail():
    data = d.load_data_d()
    _assert_all_finite(data)
    p15 = data["papers"]["1504.06339"]["fit_results_1pp"]
    assert p15["abs_B21_sq_over_B01_sq"]["val"] == pytest.approx(0.002)
    assert p15["abs_B22_sq_over_B01_sq"]["val"] == pytest.approx(0.007)
    assert p15["f_D_upper_limit_95CL_percent"] == pytest.approx(4.0)
    t21 = data["papers"]["2103.01803"]["Table_1_X_Jpsi_phi_and_Zcs"]
    assert t21["X(4500)"]["mass_MeV"]["val"] == pytest.approx(4474.0)
    assert t21["X(4700)"]["mass_MeV"]["val"] == pytest.approx(4694.0)
    assert t21["X(4685)"]["mass_MeV"]["val"] == pytest.approx(4684.0)

    # Hard kinematic guardrail: M_X <= m1 + m2 forbidden unless allow_offpole=True
    with pytest.raises(ValueError, match="KINEMATIC GUARDRAIL"):
        d.check_onshell_kinematics("below_threshold", 4.100, 3.0969, 1.01946)
    off = d.check_onshell_kinematics("X(3872)_offpole", 3.87164, 3.0969, 0.77526, allow_offpole=True)
    assert off["onshell"] is False


def test_lhcb_eq2_normalization_factor_of_5():
    # Exact 1/5 factor: (0.002 + 0.007) / (5 + 0.002 + 0.007) = 9 / 5009 ~= 0.1797%
    f_exact = d.f_D_lhcb_exact(0.002, 0.007, 1.0)
    f_naive = d.f_D_naive_wrong(0.002, 0.007, 1.0)
    assert f_exact == pytest.approx(9.0 / 5009.0, abs=1e-15)
    assert f_exact * 100.0 == pytest.approx(0.17967658, abs=1e-6)
    assert f_naive * 100.0 == pytest.approx(0.89197225, abs=1e-6)
    assert f_naive > 4.9 * f_exact


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_bohr_rank2_theorem_and_qi_crosscheck(seed):
    rng = np.random.default_rng(2026 + seed)
    b21 = complex(rng.normal(scale=0.6), rng.normal(scale=0.6))
    b22 = complex(rng.normal(scale=0.6), rng.normal(scale=0.6))
    th_X = float(rng.uniform(0.15, math.pi / 2.0))

    psi_mat, rho, _ = d.state_1pp_matrix_and_rho(b21, b22, th_X)
    qi.validate_rho(rho)

    # Exact determinant zero & rank <= 2
    assert abs(np.linalg.det(psi_mat)) < 1e-14
    svals = np.linalg.svd(psi_mat, compute_uv=False)
    assert svals[2] < 1e-14
    assert svals[0] ** 2 + svals[1] ** 2 == pytest.approx(1.0, abs=1e-13)

    # Cross-check analytic vs common/qi_observables.py
    an = d.eval_1pp_analytic(b21, b22, th_X)
    assert an["negativity"] <= 0.5 + 1e-13
    assert qi.negativity(rho, (3, 3)) == pytest.approx(an["negativity"], abs=1e-12)
    rho_A = qi.reduced_density_matrix(rho, (3, 3), keep=0)
    assert qi.von_neumann_entropy(rho_A) == pytest.approx(an["entropy_S"], abs=1e-12)
    assert qi.purity(rho) == pytest.approx(1.0, abs=1e-12)

    # Pure ^3S_1 + ^3D_1 (B_22 = 0) => N(theta_X) == 1/2 identically!
    an_no_b22 = d.eval_1pp_analytic(b21, 0.0, th_X)
    assert an_no_b22["negativity"] == pytest.approx(0.5, abs=1e-14)
    assert an_no_b22["A_L"] == pytest.approx(0.0, abs=1e-14)


@pytest.mark.parametrize("f_D", [0.0018, 0.01, 0.04, 0.10, 0.25, 1.0 / 3.0])
def test_exact_minimum_negativity_theorem_90deg(f_D):
    # Theorem: N_min(90 deg; f_D) = 1/2 - (3/2) f_D for 0 <= f_D <= 1/3
    R2 = 5.0 * f_D / (1.0 - f_D)
    b_opt = -R2 / math.sqrt(10.0)
    c_opt = math.sqrt(max(0.0, R2 - b_opt**2))
    an = d.eval_1pp_analytic(b_opt, c_opt, math.pi / 2.0)
    expected = 0.5 - 1.5 * f_D
    assert an["f_D"] == pytest.approx(f_D, abs=1e-14)
    assert an["negativity"] == pytest.approx(expected, abs=1e-12)


def test_5d_1pp_normalization_t_even_blindness_and_fisher():
    F_basis, W_grid = d.build_5d_1pp_quadrature(n_c=8, n_p=10)
    # Verify exact complex conjugation invariance W(A*; Omega) == W(A; Omega)
    th_pos = (0.35, 0.28, -0.22, 0.41)
    th_conj = (0.35, -0.28, -0.22, -0.41)
    amps_pos = np.array(d.helicity_amplitudes_1pp_lhcb(complex(*th_pos[:2]), complex(*th_pos[2:])), dtype=np.complex128)
    amps_conj = np.array(d.helicity_amplitudes_1pp_lhcb(complex(*th_conj[:2]), complex(*th_conj[2:])), dtype=np.complex128)
    M_pos = np.tensordot(amps_pos, F_basis, axes=([0], [0]))
    M_conj = np.tensordot(amps_conj, F_basis, axes=([0], [0]))
    I_pos = np.sum(np.abs(M_pos) ** 2, axis=0)
    I_conj = np.sum(np.abs(M_conj) ** 2, axis=0)
    Z_pos = float(np.dot(W_grid, I_pos))
    Z_conj = float(np.dot(W_grid, I_conj))
    assert Z_pos == pytest.approx(Z_conj, rel=1e-14)
    # Note: W(A*; thX, th1, phi1, th2, phi2) == W(A; thX, th1, -phi1, th2, -phi2) == W(A; thX, th1, phi1, th2, phi2)!
    # Check pointwise equality after accounting for exact reflection symmetry:
    np.testing.assert_allclose(I_pos / Z_pos, I_conj / Z_conj, rtol=1e-12, atol=1e-14)

    # Real slice => exact zero Fisher eigenvalues along Im B_21 and Im B_22
    res_real = d.fisher_5d_1pp_cartesian((0.2, 0.0, 0.4, 0.0), F_basis, W_grid, p_sig=0.94)
    F_real = res_real["F_cart"]
    assert np.max(np.abs(F_real[1, :])) < 1e-13
    assert np.max(np.abs(F_real[3, :])) < 1e-13
    assert res_real["eigvals"][0] < 1e-13 and res_real["eigvals"][2] > 0.2

    # Complex point => strictly positive-definite 4x4 Fisher matrix
    res_cx = d.fisher_5d_1pp_cartesian(th_pos, F_basis, W_grid, p_sig=0.94)
    assert res_cx["eigvals"][0] > 1e-3


@pytest.mark.parametrize("fL,delta,p_sig", [(0.184513, 0.0, 1.0), (0.524923, 0.7, 0.94), (2.0 / 3.0, math.pi, 0.70)])
def test_0pp_mixed_analyzer_pdf_and_exact_moments(fL, delta, p_sig):
    # Independently integrate in Channel B's shared azimuth chi = phi_1 - phi_2^global:
    # 1) Direct Lorentz decay tensor |v|^2 - |v.n1|^2
    # 2) Wigner-D helicity sum with exact R_y(pi) azimuth map phi_1 + phi_2^rot = chi + pi
    x, w = np.polynomial.legendre.leggauss(10)
    chi = 2.0 * np.pi * np.arange(16) / 16.0
    C1, C2, H = np.meshgrid(x, x, chi, indexing="ij")
    S1 = np.sqrt(1.0 - C1**2)
    S2 = np.sqrt(1.0 - C2**2)

    a0 = math.sqrt(fL)
    ap = math.sqrt(0.5 * (1.0 - fL)) * np.exp(-1j * delta)
    # Direct Lorentz tensor contraction: v = (-ap*S2, 0, a0*C2), n1 = (S1 cosH, S1 sinH, C1)
    v_norm2 = abs(ap) ** 2 * (S2**2) + (a0**2) * (C2**2)
    v_dot_n1 = a0 * C1 * C2 - ap * S1 * S2 * np.cos(H)
    I_lorentz = v_norm2 - np.abs(v_dot_n1) ** 2

    # Wigner-D sum with exp(+-i (chi + pi)) = -exp(+-i chi)
    ep_rot = -np.exp(1j * H)
    em_rot = -np.exp(-1j * H)
    amp_p = ap * ((1.0 + C1) / 2.0) * (-S2 / math.sqrt(2.0)) * ep_rot + a0 * (S1 / math.sqrt(2.0)) * C2 + ap * ((1.0 - C1) / 2.0) * (S2 / math.sqrt(2.0)) * em_rot
    amp_m = ap * ((1.0 - C1) / 2.0) * (-S2 / math.sqrt(2.0)) * ep_rot + a0 * (-S1 / math.sqrt(2.0)) * C2 + ap * ((1.0 + C1) / 2.0) * (S2 / math.sqrt(2.0)) * em_rot
    I_wigner = np.abs(amp_p) ** 2 + np.abs(amp_m) ** 2
    np.testing.assert_allclose(I_lorentz, I_wigner, rtol=1e-13, atol=1e-14)

    pdf = p_sig * (9.0 / (16.0 * np.pi)) * I_lorentz + (1.0 - p_sig) / (8.0 * np.pi)
    mass = pdf * w[:, None, None] * w[None, :, None] * (2.0 * np.pi / len(chi))

    assert mass.sum() == pytest.approx(1.0, abs=1e-14)
    obs = d.evaluate_0pp_qi(fL, delta)
    # Verify + sign on <4 c1 s1 c2 s2 cos(chi)> (EXACT -1/2 x Channel B PP-PP)
    assert obs["W_4coschi_mixed"] == pytest.approx(+(4.0 / 25.0) * math.sqrt(2.0 * fL * (1.0 - fL)) * math.cos(delta), abs=1e-14)
    for weight, expected in [
        (0.5 * (3.0 * C1**2 - 1.0), obs["P2_Jpsi"]),
        (0.5 * (3.0 * C2**2 - 1.0), obs["P2_phi"]),
        (np.cos(H), 0.0),
        (np.cos(2.0 * H), obs["W_cos2chi_mixed"]),
        (4.0 * C1 * S1 * C2 * S2 * np.cos(H), obs["W_4coschi_mixed"]),
    ]:
        assert (weight * mass).sum() == pytest.approx(p_sig * expected, abs=1e-13)


def test_0pp_mixed_fisher_boundary_node_convergence_and_dpi():
    # Pure-signal |cos delta|=1 boundary must raise ValueError (no silent clipping!)
    for cd in (-1.0, 1.0):
        with pytest.raises(ValueError, match="Nonregular"):
            d.fisher_3d_mixed_0pp(0.1845, cd, p_sig=1.0)

    # Interior pure-signal (~4e-6) and diluted boundary (~3e-8 at p=0.94, <1e-10 at p=0.70)
    for cd, p_sig, tol in [(0.5, 1.0, 1e-5), (1.0, 0.94, 1e-7), (1.0, 0.70, 1e-8)]:
        F_lo = d.fisher_3d_mixed_0pp(0.1845, cd, p_sig, n_ct=48, n_chi=72)
        F_hi = d.fisher_3d_mixed_0pp(0.1845, cd, p_sig, n_ct=64, n_chi=96)
        np.testing.assert_allclose(F_lo, F_hi, rtol=tol, atol=1e-9)
        assert np.linalg.eigvalsh(F_lo)[0] > 0.0
        # Data-processing inequality: 3D marginalized precision on f_L >= polar-only precision!
        assert 1.0 / np.linalg.inv(F_lo)[0, 0] >= d.fisher_polar_mixed_0pp(0.1845, p_sig) - 1e-10
        # Mixed polar info < Channel B PP-PP polar info (alpha_psi = -1/2 vs alpha_phi = +1)
        assert d.fisher_polar_mixed_0pp(0.1845, p_sig) < d.fisher_polar_pppp_0pp(0.1845, p_sig)


def test_d2_barriers_and_d3_benchmarks_and_folding():
    m_jpsi, m_phi = 3.096900, 1.019460
    R_05 = 0.5 / d.HBAR_C_GEV_FM
    q4140 = d.check_onshell_kinematics("X4140", 4.118, m_jpsi, m_phi)["q_GeV"]
    q4274 = d.check_onshell_kinematics("X4274", 4.294, m_jpsi, m_phi)["q_GeV"]
    q4685 = d.check_onshell_kinematics("X4685", 4.684, m_jpsi, m_phi)["q_GeV"]
    assert d.blatt_weisskopf_L2(q4140, R_05) == pytest.approx(2.8858e-5, rel=1e-3)
    assert d.blatt_weisskopf_L2(q4274, R_05) == pytest.approx(0.18865, rel=1e-3)
    assert d.blatt_weisskopf_L2(q4685, R_05) == pytest.approx(0.59428, rel=1e-3)

    # X(4500) and X(4700) exact benchmarks and folding pitfall
    x45 = d.check_onshell_kinematics("X4500", 4.474, m_jpsi, m_phi)["x_boost"]
    x47 = d.check_onshell_kinematics("X4700", 4.694, m_jpsi, m_phi)["x_boost"]
    assert x45 == pytest.approx(1.48655, abs=1e-4)
    assert x47 == pytest.approx(1.80598, abs=1e-4)

    fs45 = d.evaluate_0pp_qi(*d.fL_delta_from_0pp_ratio(1.0 / x45))
    ct45 = d.evaluate_0pp_qi(*d.fL_delta_from_0pp_ratio(x45))
    assert fs45["f_L"] == pytest.approx(0.184513, abs=1e-5)
    assert ct45["f_L"] == pytest.approx(0.524923, abs=1e-5)
    assert abs(ct45["f_L"] - fs45["f_L"]) == pytest.approx(0.34041, abs=1e-4)
    assert abs(fs45["negativity"] - ct45["negativity"]) == pytest.approx(0.012553, abs=1e-4)

    fs47 = d.evaluate_0pp_qi(*d.fL_delta_from_0pp_ratio(1.0 / x47))
    ct47 = d.evaluate_0pp_qi(*d.fL_delta_from_0pp_ratio(x47))
    assert fs47["f_L"] == pytest.approx(0.132924, abs=1e-5)
    assert ct47["f_L"] == pytest.approx(0.619885, abs=1e-5)


def test_results_json_and_figures_nonblank():
    res_path = ROOT_DIR / "channel_d" / "results_D.json"
    if not res_path.exists():
        pytest.skip("results_D.json not yet generated")
    with open(res_path, "r", encoding="utf-8") as f:
        res = json.load(f)
    _assert_all_finite(res)
    assert res["subchannel_verdicts"]["D2_X4274_X4685_B07_B08"] == "BLOCKED_BY_INPUT_GAP"
    assert res["subchannel_verdicts"]["D3_X4500_X4700_B04_B05"] == "BLOCKED_BY_INPUT_GAP"
    s90 = res["part_D1_X3872"]["summary_90deg"]
    assert s90["pure_3S1_plus_3D1_B22_zero_fD_le_4pct"]["fL_sum_range"] == pytest.approx(
        s90["cl95_fD_le_4pct"]["fL_sum_range"], abs=1e-6
    )
    assert s90["cl95_fD_le_4pct"]["A_L_range"][1] == pytest.approx(0.3232395, abs=1e-5)
    assert len(res["figures"]) == 4

    import matplotlib.image as mpimg
    for rel_fig in res["figures"]:
        fp = ROOT_DIR / rel_fig
        assert fp.exists() and fp.stat().st_size > 20_000, f"Missing or tiny PNG: {fp}"
        img = mpimg.imread(fp)
        assert img.ndim == 3 and img.shape[0] > 200 and img.shape[1] > 400
        assert float(np.std(img[:, :, :3])) > 0.05, f"Blank or near-blank PNG: {fp}"
