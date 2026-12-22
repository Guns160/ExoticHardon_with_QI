"""Channel A: analyzer-level closure, degeneracies and conditional observables."""

import numpy as np
import pytest

from channel_a import run_channel_a as a
from common import qi_observables as qi


def integrated_moments(x, phi, pol, alpha):
    """Measure all 23 means by integrating W, independently of the spin traces."""
    # Products through degree four after the Fourier sum: the three-node
    # Gauss rule is exact. Use its analytic weights to limit cancellation.
    c = np.array([-1, 0, 1]) * np.sqrt(np.longdouble(3) / 5)
    w = np.array([5, 8, 5], dtype=np.longdouble) / 9
    angles = np.arange(8) * np.pi / 4
    cp, pp, cl, pl = np.meshgrid(c, angles, c, angles, indexing="ij")
    weights = w[:, None, None, None] * w[None, None, :, None] * (np.pi / 4)**2
    pdf = a.W_4body_and_grad(cp, pp, cl, pl, x, phi, *pol, alpha)
    assert np.sum(weights * pdf) == pytest.approx(1, abs=2e-15)
    sp, sl = np.sqrt(1 - cp**2), np.sqrt(1 - cl**2)
    psi = {"": 1, "P20": (3 * cp**2 - 1) / 2,
           "P21c": 2 * sp * cp * np.cos(pp), "P21s": 2 * sp * cp * np.sin(pp),
           "P22c": sp**2 * np.cos(2 * pp), "P22s": sp**2 * np.sin(2 * pp)}
    lam = {"": 1, "nz": cl, "nx": sl * np.cos(pl), "ny": sl * np.sin(pl)}
    return {f"{f}_{g}".strip("_"): np.sum(weights * pdf * u * v)
            for f, u in psi.items() for g, v in lam.items() if f or g}


@pytest.mark.parametrize("pol", [(0, 0, -0.7), (0.5, 0, 0), (0, -0.3, 0), (0.3, -0.2, 0.4)])
@pytest.mark.parametrize("x,phi,alpha", [(0.5, 2.4, 0.748), (0.22, -0.7, -0.758)])
def test_analyzer_and_distribution_roundtrip(pol, x, phi, alpha):
    rho = a.rho_1half_minus(x, phi, *pol)
    m = integrated_moments(x, phi, pol, alpha)
    assert len(m) == 23
    assert a.angular_moments_23(rho, alpha) == pytest.approx(m, abs=2e-15)
    inv = a.invert_moments_1half(m, alpha)
    expected = dict(x=x, Px=pol[0], Py=pol[1], Pz=pol[2], sin_dPhi=np.sin(phi),
                    cos_dPhi=np.cos(phi), dPhi_rad=phi)
    assert inv == pytest.approx(expected, abs=2e-14)


def test_unpolarized_measures_sine_not_phase_branch():
    x, phi = 0.37, 0.51
    rho = a.rho_1half_minus(x, phi)
    other = a.rho_1half_minus(x, np.pi - phi)
    assert not np.allclose(rho, other)
    m = integrated_moments(x, phi, (0, 0, 0), 0.748)
    assert m == pytest.approx(a.angular_moments_23(other), abs=2e-15)
    inv = a.invert_moments_1half(m)
    assert inv["sin_dPhi"] == pytest.approx(np.sin(phi), abs=2e-15)
    assert inv["cos_dPhi"] is inv["dPhi_rad"] is None
    with pytest.raises(ValueError, match="Singular"):
        a.fisher_4body(x, np.pi / 2)


@pytest.mark.parametrize("x", [0.0, 1.0])
@pytest.mark.parametrize("pol", [(0, 0, 0), (0.3, -0.2, -0.5)])
def test_helicity_endpoints(x, pol):
    m = integrated_moments(x, 1.3, pol, 0.748)
    assert m == pytest.approx(a.angular_moments_23(a.rho_1half_minus(x, 0, *pol)), abs=2e-15)
    inv = a.invert_moments_1half(m)
    assert inv["x"] == x
    assert (inv["Px"], inv["Py"], inv["Pz"]) == pytest.approx(pol, abs=2e-15)
    assert inv["sin_dPhi"] is inv["cos_dPhi"] is inv["dPhi_rad"] is None
    with pytest.raises(ValueError, match="0 < x < 1"):
        a.fisher_4body(x, 1.3, *pol)
    # With x=1 the state is a product; the transverse pair has zero weight.
    expected = 2 * (np.linalg.norm(pol) if x == 1 else np.sqrt(1 + pol[0]**2 + pol[1]**2))
    assert a.chsh_pair_analytic_1half(x, np.hypot(*pol[:2]), pol[2]) == pytest.approx(expected, abs=2e-15)


def test_bad_analyzer_or_fraction_is_not_silently_clipped():
    m = a.angular_moments_23(a.rho_1half_minus(0.4))
    with pytest.raises(ValueError, match="alpha_L"):
        a.invert_moments_1half(m, alpha_L=0)
    with pytest.raises(ValueError, match="P20"):
        a.invert_moments_1half({**m, "P20": 0.11})


def test_unpolarized_s_wave_blindness_despite_different_density_matrices():
    r12 = a.rho_1half_minus(1 / 3)
    r32 = a.rho_3half_minus(*a.U_3HALF[:, 1])
    np.testing.assert_allclose(2 * r12 + 4 * r32, np.eye(6), rtol=0, atol=5e-16)
    for w in (0, 0.17, 1 / 3, 0.5, 0.82, 1):
        rho = w * r12 + (1 - w) * r32
        m = a.angular_moments_23(rho)
        assert len(m) == 23 and max(map(abs, m.values())) < 1e-16
        assert qi.negativity(rho, (3, 2)) == pytest.approx(max(0, w - 2 / 3), abs=1e-15)
        assert qi.purity(rho) == pytest.approx(w**2 / 2 + (1 - w)**2 / 4, abs=1e-15)


def test_local_fisher_scale_is_distinct_from_single_point_toys():
    alpha = 0.748
    fisher = a.fisher_4body(1 / 3, 0, alpha_L=alpha)
    assert fisher["sigma_x_sqrtN_margP"] == pytest.approx(np.sqrt(20 / 9), rel=1e-9)
    assert fisher["sigma_sin_dPhi_sqrtN_margP"] == pytest.approx(np.sqrt(45 / 2) / alpha, rel=1e-9)
    toys = a.verify_fisher_with_monte_carlo(N_eff=5000, n_toys=2)
    assert toys["dPhi_true_rad"] == 0.25
    assert (toys["Px_true"], toys["Py_true"], toys["Pz_true"]) == (0.5, 0, 0)
    assert toys["n_toys"] == 2


def test_zero_regulator_and_small_mass_shift():
    args = (4.335**2, 3.0969**2, 1.115683**2, 2.47044**2, 1.86484**2, 1.8672)
    for order in (1, 2):
        coeffs = a.tl.pv_3pt_with_ff(*args, 1.8672, n_ff=order)
        assert all(v == 0 for v in coeffs.values())
    tiny = a.tl.pv_3pt_with_ff(*args, 1.8672 + 1e-8, n_ff=1)['C0']
    assert 0 < abs(tiny) < 1e-10


def test_fisher_small_nonzero_phase_derivative():
    f = a.fisher_4body(.4, np.arccos(.05), Px=.4)
    assert f['sigma_sin_dPhi_sqrtN_margP'] == pytest.approx(.05*f['sigma_dPhi_rad_sqrtN_margP'])
    with pytest.raises(ValueError, match='polarization'):
        a.fisher_4body(.4, 0., Px=1.2)
    with pytest.raises(ValueError, match='polarization'):
        a.rho_1half_minus(.4, Px=.8, Pz=.8)
    with pytest.raises(ValueError, match='rate'):
        a.rho_3half_minus(0, 0, 0)


def test_scalar_integral_just_below_neutral_threshold():
    # Direct 2D integration of -u/(16 pi^2 Delta) at 4.335 GeV, without
    # the code's analytic u reduction; unequal masses move t_min below 1/2.
    args = (4.335**2, 3.0969**2, 1.115683**2, 2.47044**2, 1.86484**2, 1.8672**2)
    coeffs = a.tl._pv_3pt_single_mass(*args, eps=0)
    assert coeffs["C0"].real == pytest.approx(-0.003856021305343466, abs=1e-14)
    assert max(abs(v.imag) for v in coeffs.values()) < 1e-15


def test_scalar_cutkosky_above_threshold():
    a.tl.verify_cutkosky_C0()


@pytest.mark.parametrize("shift,peak_slope", [(0.26, 2.38516121), (0.65, 0.03493375)])
def test_threshold_grid_slope(shift, peak_slope):
    # Local regression around the neutral threshold (same 0.5 MeV spacing as Fig. 3).
    masses = np.arange(4334, 4337.1, 0.5) / 1000
    negativity = []
    for mass in masses:
        components = [a.tl.triangle_amplitudes_Xic_Dbar(mass, m1, m2, 3.0969, 1.115683, 1.86725 + shift)
                      for m1, m2 in [(2.46771, 1.86966), (2.47044, 1.86484)]]
        ht, hl = [sum(part[key] for part in components) for key in ("H_T", "H_L")]
        x = abs(hl)**2 / (abs(ht)**2 + abs(hl)**2)
        negativity.append(qi.negativity(a.rho_1half_minus(x), (3, 2)))
    slopes = np.gradient(negativity, masses)
    assert np.argmin(slopes) == 2
    assert -min(slopes) == pytest.approx(peak_slope, abs=1e-7)


def test_production_angle_keeps_alignment_information():
    poles = a.load_lit_data()["papers"]["2504.07693"]["negative_parity_poles_Table_II_and_III"]
    pole = next(p for p in poles if p.get("experiment_match") == "P_ccs(4459) LHCb")
    h_obe = a.U_3HALF @ [a.parse_complex_str(pole["g_Jpsi_Lambda_" + wave]) for wave in ("2D", "4S", "4D")]
    for degrees, expected in [(0, 0.322108831729595), (30, 0.032925044778680), (90, 0.052008112946272)]:
        theta = np.radians(degrees)
        parent = a.rho_X_3half_Xib_aligned(theta)
        pure_s = a.rho_3half_minus(*a.U_3HALF[:, 1], rho_X=parent)
        obe = a.rho_3half_minus(*h_obe, rho_X=parent)
        assert qi.negativity(pure_s, (3, 2)) == pytest.approx(1 / np.sqrt(3) - 1 / 3, abs=1e-15)
        assert qi.negativity(obe, (3, 2)) == pytest.approx(expected, abs=2e-15)
        p20 = -(1 + 3 * np.cos(2 * theta)) / 40
        assert a.angular_moments_23(pure_s)["P20"] == pytest.approx(p20, abs=2e-16)
