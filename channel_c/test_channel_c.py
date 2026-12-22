"""Regression checks for channel C; no dependency on archived fits or figures."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from channel_c import run_channel_c as c


@pytest.fixture(scope="module")
def inputs():
    return c.load_inputs()


def test_fsi_is_invisible_to_moduli_but_not_to_phase(inputs):
    data, chen = inputs
    theta = np.r_[chen, 0.25, 4.67]
    base = c.obs_from_GE_GM(data.E_sig, *c._molecule_amplitudes(data.E_sig, theta))
    for phase in [-3., -0.15, 0.8, 3.]:
        ge, gm = c.model_H_C2_mol_fsi(data.E_sig, np.append(theta, phase))
        shifted = c.obs_from_GE_GM(data.E_sig, ge, gm)
        for key in ("sigma_pb", "R", "alpha"):
            np.testing.assert_allclose(shifted[key], base[key], rtol=2e-15, atol=1e-15)
        beta = np.sqrt(1 - c.S_TH_LC / data.E_sig**2)
        expected = np.sin(base["dphi_besiii"] - phase * beta)
        np.testing.assert_allclose(shifted["sin_dphi_besiii"], expected, atol=1e-15, rtol=0)
        assert not np.allclose(shifted["sin_dphi_besiii"], base["sin_dphi_besiii"])


def test_blind_fit_has_no_fsi_direction_or_phase_prediction(inputs):
    data, chen = inputs
    unusable_phase = data._replace(sdp_val=np.full(13, np.nan), sdp_err=np.zeros(13))
    p0 = np.r_[chen, 0.4, 4.66]
    first, second = [c.fit_multistart(c.model_H_C2_mol_fsi, np.append(p0, phase),
                                      *c.MOL_BOUNDS, *d, include_sdp=False, n_starts=2, seed=201)
                     for phase, d in [(-3., data), (3., unusable_phase)]]
    np.testing.assert_array_equal(first.x, second.x)
    assert first.jac.shape == (29, 11)
    assert np.linalg.matrix_rank(first.jac) == 11
    st = c.evaluate_model_stats("H_C2_molecule_FSI_cal29", c.model_H_C2_mol_fsi,
                                first.x, data, None, mode="cal29", result=first)
    assert st["n_params"] == len(st["theta"]) == 11
    assert st["nominal_dof"] == 18
    assert st["unidentified_parameters"] == ["c_FSI"]
    assert st["chi2_total_29"] == pytest.approx(st["chi2_sigma_16"] + st["chi2_alpha_13"])
    assert st["chi2_total_29"] == pytest.approx(50.71981323, abs=1e-7)
    assert st["optimizer"]["active_mask"][2] == 1
    assert not any(s in key for key in st for s in ("_42", "sinDP", "dphi", "global", "qi_"))
    with pytest.raises(ValueError):
        c.model_H_C2_mol_fsi(data.E_sig, first.x)


def test_fsi_is_fitted_with_all_components(inputs):
    data, chen = inputs
    vmd = c.fit_multistart(c.model_H_C1_vmd, chen, *c.VMD_BOUNDS, *data,
                           include_sdp=True, n_starts=3, seed=102)
    assert 2 * vmd.cost == pytest.approx(59.90449806, abs=1e-7)
    mol = c.fit_multistart(c.model_H_C2_mol_fsi, np.r_[vmd.x, .3, 4.665, .4],
                           *c.MOL_BOUNDS, *data, include_sdp=True, n_starts=1)
    assert mol.jac.shape == (42, 12)
    assert np.linalg.matrix_rank(mol.jac) == 12
    assert 2 * mol.cost == pytest.approx(63.90666502, abs=1e-7)
    assert mol.x[-1] == pytest.approx(.49183, abs=1e-5)
    qi, _ = c.propagate_measurements(data, n_draws=512)
    st = c.evaluate_model_stats(c.MOLECULE, c.model_H_C2_mol_fsi, mol.x, data, qi,
                                mode="glo42", result=mol)
    assert st["nominal_dof"] == 30
    assert st["n_params"] == len(st["theta"]) == 12
    assert st["chi2_total_42"] == pytest.approx(2 * mol.cost)
    assert 0 < st["chi2_sinDP_13"] < st["chi2_total_42"]
    assert st["optimizer"]["success"] and st["optimizer"]["status"] > 0


def test_fixed_score_uses_no_fitted_parameters_or_additive_qi(inputs):
    data, chen = inputs
    qi, _ = c.propagate_measurements(data)
    st = c.evaluate_model_stats(c.FIXED, c.model_H_C1_vmd, chen, data, qi, mode="fixed")
    assert st["nominal_dof"] == st["n_components"] == 42
    assert st["n_params"] == 0 and len(st["theta"]) == 9
    assert st["chi2_total_42"] == pytest.approx(235.58193037499484, abs=1e-10)
    assert st["chi2_total_42"] == pytest.approx(sum(st[k] for k in
        ("chi2_sigma_16", "chi2_alpha_13", "chi2_sinDP_13")))
    q45 = c.qi_closed_form(st["alpha_at_13_pts"], st["sin_dphi_at_13_pts"], math.pi/4)
    total = 0.0
    for i, pt in enumerate(qi):
        delta = np.array([q45["C"][i] - pt["C_pi4"]["mc_mean"],
                          q45["m12"][i] - pt["m12_pi4"]["mc_mean"]])
        total += delta @ np.linalg.solve(pt["cov_C45_m1245"], delta)
    assert st["qi_cov_2d_C45_m1245"] == {"distance_squared": pytest.approx(total, rel=1e-12)}
    assert qi[-1]["projected_counts"]["alpha"] > 0
    assert qi[-1]["projected_counts"]["sin_dphi"] > 0
    assert qi[4]["C_pi2"]["central"] == pytest.approx(.008)
    assert qi[4]["C_pi2"]["p50"] > qi[4]["C_pi2"]["central"]
    record = json.dumps(st, allow_nan=False)
    assert all(key not in record for key in ("p_value", "sigma_excl", "sigma_equiv", "p_global"))
    qi[0]["cov_C45_m1245"] = [[1., 1.], [1., 1.]]
    with pytest.raises(np.linalg.LinAlgError):
        c.evaluate_model_stats(c.FIXED, c.model_H_C1_vmd, chen, data, qi, mode="fixed")


def test_matched_slice_and_dipole_domain(inputs):
    data, chen = inputs
    assert c.VMD_BOUNDS[0, 0] * c.S_TH_LC > 1
    vmd = c.model_H_C1_vmd(data.E_sig, chen)
    real = np.r_[c._matched_parameters(chen), c._kappa(chen)]
    np.testing.assert_allclose(c.model_H_C3_complex_kR(data.E_sig, np.r_[real, 0.]), vmd,
                               rtol=0, atol=1e-13)
    with pytest.raises(ValueError, match="undefined"):
        c._kappa(np.zeros(9))


def test_zero_residue_has_no_exported_vertex_ratio():
    stats = {c.VMD: {'theta': [0.] * 9}, c.COMPLEX: {'theta': [0.] * 8 + [1., -2.]}}
    result = c.kappa_benchmarks(stats)
    assert all(v is None for key, v in result.items() if key.startswith('fitted_'))
    assert math.isfinite(result['pure_3D1_kappa_R'])


def test_input_grid_sorting_and_mismatched_records(inputs, tmp_path, monkeypatch):
    data, th = inputs
    path = tmp_path / 'data.json'
    contents = json.loads(c.DATA_PATH.read_text())
    cross = contents['papers']['2307.07316']['all_16_energy_points']
    pol = contents['papers']['2508.11400']['table_II_PT_13_energy_points']
    cross.reverse()
    pol.reverse()
    path.write_text(json.dumps(contents))
    monkeypatch.setattr(c, 'DATA_PATH', path)
    reordered, _ = c.load_inputs()
    for v, w in zip(reordered, data):
        np.testing.assert_array_equal(v, w)
    qi, slopes = c.propagate_measurements(reordered, n_draws=154, seed=11)
    assert slopes['interval_GeV'] == [4.6612, 4.6988]
    stats = {c.VMD: {'theta': th}, c.COMPLEX: {'theta': np.r_[c._matched_parameters(th), -.9, 0.]}}
    metadata = c.results_payload({}, qi, slopes, stats, [])['analysis_scope']['input_mc']
    assert (metadata['draws_per_energy'], metadata['seed']) == (154, 11)
    with pytest.raises(ValueError, match='record energies'):
        c.evaluate_model_stats(c.FIXED, c.model_H_C1_vmd, th, data, qi[::-1], mode='fixed')
    pol[0] = pol[1]
    path.write_text(json.dumps(contents))
    with pytest.raises(ValueError, match='matching'):
        c.load_inputs()
    with pytest.raises(ValueError, match='exactly one'):
        c.energy_index(np.array([4.6, 4.6]), 4.6)


def test_even_acceptance_can_change_separability():
    a = -.226
    x, weights = np.polynomial.legendre.leggauss(8)
    states = [c.build_rho_channel_c(a, -.4, math.acos(t)) for t in x]
    weights *= 1 + a*x**2
    uniform = np.average(states, axis=0, weights=weights)
    nonuniform = np.average(states, axis=0, weights=weights*(1-x**2))
    assert c.concurrence_2x2(uniform) == pytest.approx(0., abs=1e-14)
    assert c.concurrence_2x2(nonuniform) == pytest.approx(.027230833682446585, abs=1e-14)


def test_nonfinite_crosscheck_fails_explicitly():
    for bad in (math.nan, math.inf, 1e-10):
        with pytest.raises(ArithmeticError, match='QI mismatch'):
            c._record_error({'C': 0.}, 'C', bad)


def test_real_ratio_fit_selects_lower_interference_branch(inputs):
    data, _ = inputs
    starts = [[.20, .8, .45, .04, .30, .24, -.27, -.20, -.30],
              [.16, .8, .05, .03, .20, .45, -.18, -.42, 0.]]
    fit = c.fit_multistart(c.model_H_C4_hadrocharm, starts, *c.HC_BOUNDS, *data,
                           include_sdp=True, n_starts=2)
    np.testing.assert_allclose(fit.start_costs, [302.17166182, 293.52409012], atol=1e-7, rtol=0)
    assert 2 * fit.cost == min(fit.start_costs)
    assert fit.active_mask[-1] == -1
    assert fit.x[-1] == pytest.approx(-.35, abs=1e-12)


def test_fit_fails_loudly_even_if_another_start_succeeds(monkeypatch):
    solver = c.least_squares

    def bad_fit(fun, x0, **kwargs):
        if x0[0] == 0:
            return solver(fun, x0, **kwargs)
        return SimpleNamespace(success=False, status=0, cost=0, message="max_nfev")

    starts = np.array([[0.0], [0.5]])
    bounds = np.array([[-1.0], [1.0]])
    monkeypatch.setattr(c, "least_squares", bad_fit)
    with pytest.raises(RuntimeError, match="start 2.*max_nfev"):
        c._best_of_starts(lambda x: x, starts, bounds, "test")
    monkeypatch.setattr(c, "least_squares", solver)
    with pytest.raises(ZeroDivisionError):
        c._best_of_starts(lambda x: 1 / 0, starts, bounds, "test")
    invalid = SimpleNamespace(success=True, status=2, x=starts[0], fun=[0],
                              cost=0, jac=[[np.nan]], optimality=0)
    monkeypatch.setattr(c, "least_squares", lambda *args, **kwargs: invalid)
    with pytest.raises(FloatingPointError, match="non-finite"):
        c._best_of_starts(lambda x: x, starts, bounds, "test")


def test_interior_separable_angles_and_zero_rate():
    a = -0.6
    threshold = -a / (1 - a)
    q = .5  # above the true threshold; the former expression gave a value > 1
    theta0 = math.acos(math.sqrt(-a / (q + a*a*(1 - q))))
    for theta in (theta0, math.pi - theta0):
        cf = c.qi_closed_form(a, math.sqrt(q), theta)
        assert abs(cf["C"]) < 1e-14 and abs(cf["N"]) < 1e-14
        rho = c.build_rho_channel_c(a, math.asin(math.sqrt(q)), theta)
        assert c.negativity(rho, (2, 2)) < 1e-14
        assert c.qi_closed_form(a, math.sqrt(threshold), theta)["C"] > 0
    for theta in (0., math.pi):
        with pytest.raises(ValueError, match="zero angular rate"):
            c.build_rho_channel_c(-1., .1, theta)
        with pytest.raises(ValueError, match="zero angular rate"):
            c.qi_closed_form(-1., .2, theta)
    assert c.qi_closed_form(-1., 1., 1e-10)["C"] == 1
    with pytest.raises(ValueError):
        c.qi_closed_form(1.01, .2, math.pi/4)


def test_bell_window_scalar_vector_boundaries():
    a = np.array([-1., 1., 0., 0., -1e-16, -.8, -1e-16])
    sp = np.array([1., 1., 0., .7, 0., 1e-12, 1.])
    widths = c.bell_window_deg(a, sp)
    np.testing.assert_array_equal(widths[:5], [180., 180., 0., 0., 180.])
    assert 179.99999999 < widths[5] < 180.
    assert 0 < widths[6] < 1e-13
    np.testing.assert_allclose(widths, [math.degrees(c.bell_window_rad_scalar(x, y))
                                        for x, y in zip(a, sp)], rtol=1e-15, atol=0)
    for a, sp in [(-.99, 1.), (-.6, .7), (-.226, -.098), (.305, -.524)]:
        half = c.bell_window_rad_scalar(a, sp) / 2
        edge = math.pi / 2 - half
        assert abs(c.qi_closed_form(a, sp, edge)["m12"] - 1) < 1e-13
        for theta, inside in [(edge / 2, False), (edge + half / 2, True)]:
            rho = c.build_rho_channel_c(a, math.asin(sp), theta)
            assert (c.horodecki_m12(rho) > 1) == inside
