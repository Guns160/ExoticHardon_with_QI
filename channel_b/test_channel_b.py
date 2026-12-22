"""Regression cases for the physical witnesses and statistical experiments in B."""
import math
import numpy as np
import pytest

from channel_b import run_channel_b as b
from common import qi_observables as qi


@pytest.fixture(scope='module')
def settings():
    return b.build_I3_candidates(n_grid=5)


@pytest.mark.parametrize('f', [0., .017, .191, (3-math.sqrt(3))/6, b.F_ACIN, .25, 1/3, .492, .983, 1.])
def test_attainable_bell_bounds_and_phase_blindness(f, settings):
    t = math.sqrt((1-f)/2)
    permuted = qi.cglmp_I3_pure_schmidt(math.sqrt(f), t, t)
    points = [b.evaluate_qi_full(f, d, settings) for d in (0, .71, math.pi)]
    for pt in points:
        assert pt['I3_max'] + 1e-10 >= max(pt['I3_fixed'], permuted)
        assert pt['I3_max'] <= qi.CGLMP_QUANTUM_MAX_VALUE + 1e-10
    assert np.ptp([p['I3_max'] for p in points]) < 1e-12
    if f in (b.F_ACIN, .25, (3-math.sqrt(3))/6):
        assert points[0]['I3_max'] == pytest.approx(permuted, abs=1e-10)


def test_off_grid_regression_and_direct_setting(settings):
    f = .191
    old = 2.901360709552229
    assert b.reachable_I3(f, settings) > old + 4e-4
    q = b.evaluate_qi_full(b.F_ACIN, 0, settings)
    assert q['I3_fixed'] == pytest.approx(1+math.sqrt(11/3), abs=2e-14)
    rho = b.pure_state_from_fL_delta(.017, .8)
    res = qi.cglmp_I3(rho, n_starts=3, seed=12)
    u = np.kron(res['U_A'], res['U_B'])
    np.testing.assert_allclose(u.conj().T @ u, np.eye(9), rtol=0, atol=1e-10)
    assert qi.cglmp_I3_canonical(u @ rho @ u.conj().T) == pytest.approx(res['I3_max'], abs=1e-10)


def test_zero_helicity_and_zero_rate_are_distinct():
    assert b.fL_delta_from_amplitudes(1j, 0) == (1., 0.)
    assert b.fL_delta_from_amplitudes(0, 1j) == (0., 0.)
    assert b.fL_delta_from_amplitudes(2j, 1j) == pytest.approx((2/3, 0))
    assert b.fL_delta_from_ratio(1e200)[0] == 1.
    with pytest.raises(ValueError, match='nonzero rate'):
        b.fL_delta_from_amplitudes(0, 0)
    with pytest.raises(ValueError):
        b.evaluate_qi_full(1.001, 0.)
    l, t = b._amplitudes_3P0_NR(math.sqrt(1.5), 1.)
    assert abs(t) < 1e-15 and abs(l) == pytest.approx(1.)


def test_single_smeared_daughter_and_empty_tail():
    args = (1.733, .15, .89, .89, lambda _m, _a, _b, k, _p: k)
    a = b.bw_mass_averaged_qi(*args, 2.1, gamma1=.05)
    c = b.bw_mass_averaged_qi(*args, 2.1, gamma2=.05)
    assert a['f_L_avg'] == pytest.approx(c['f_L_avg'], abs=1e-13)
    assert 0 < a['purity'] <= 1
    with pytest.raises(ValueError, match='Empty'):
        b.bw_mass_averaged_qi(*args, 1.77)


def test_magic_does_not_follow_the_sign_of_cosine():
    q = b.analytic_qi_pure(1/3, 2*math.pi/3)
    assert q['cos_delta'] < 0 and q['M2_magic'] == pytest.approx(0, abs=2e-15)
    assert b.analytic_qi_pure(1/3, math.pi)['M2_magic'] == pytest.approx(math.log(81/49))


def test_threshold_and_reciprocal_cubic_splitting():
    with pytest.raises(ValueError, match='forbidden'):
        b.check_onshell_kinematics('forbidden', 1.733, 1.01946, 1.01946)
    eps = 1e-3
    k = 1 + eps
    g, m = [b.analytic_qi_pure(*b.fL_delta_from_ratio(z)) for z in (1/k, k)]
    assert (g['negativity'] - m['negativity']) / eps**3 == pytest.approx(2/9, rel=.002)
    assert (g['entropy_S'] - m['entropy_S']) / eps**3 == pytest.approx(32/81, rel=.002)


@pytest.mark.parametrize('M,m,tag', [(1.733, .78266, 'ww'), (2.095, 1.01946, 'phiphi')])
def test_routing_convergence_and_coherent_counterexample(M, m, tag, settings):
    nominal = b.compute_t_channel_Kstar_loop(M, m, m)
    refined = b.compute_t_channel_Kstar_loop(M, m, m, nk=124, nct=32)
    assert nominal['max_routing_error_GeV'] < 1e-12
    assert nominal['ratio_pure_t'] == pytest.approx(refined['ratio_pure_t'], abs=5e-9)
    # Previous numerator prescription with two on-shell energies fails here.
    assert abs(2*math.hypot(.95, .89383) - M) > .1
    model = b.eval_HB2_molecule(M, m, m, tag, b.load_data_b(), settings)
    ex = model['relaxed_phase_counterexample_qmax095']
    assert ex['f_L'] == pytest.approx(1/(1+2*nominal['kappa']**2), abs=1e-12)
    assert ex['abs_z_minus_target'] < 1e-12
    assert 0 < ex['coherent_to_incoherent_rate'] < .1
    assert model['scan_summary']['f_L']['min'] > ex['f_L']


@pytest.mark.parametrize('f,d,p', [(.1918155, 0., 1.), (.4, 2*math.pi/3, .7), (.33, .8, .3)])
def test_angular_moments_from_amplitude(f, d, p):
    # Independent of the Fisher derivatives: integrate the complex amplitude.
    x, w = np.polynomial.legendre.leggauss(8)
    chi = 2*np.pi*np.arange(12)/12
    c1, c2, h = np.meshgrid(x, x, chi, indexing='ij')
    ss = np.sqrt((1-c1**2)*(1-c2**2))
    amp = math.sqrt(f)*c1*c2 - math.sqrt((1-f)/2)*np.exp(-1j*d)*ss*np.cos(h)
    pdf = (p*9*abs(amp)**2 + 1-p)/(8*np.pi)
    mass = pdf * w[:, None, None] * w[None, :, None] * (2*np.pi/len(chi))
    obs = b.analytic_qi_pure(f, d)
    assert mass.sum() == pytest.approx(1., abs=1e-14)
    for weight, expected in [(np.cos(h), 0.), (np.cos(2*h), obs['W_cos2chi']),
                             ((3*c1**2-1)/2, (3*f-1)/5),
                             (4*c1*c2*ss*np.cos(h), obs['W_coschi'])]:
        assert (weight*mass).sum() == pytest.approx(p*expected, abs=1e-14)


def test_polar_information_vs_independent_quadrature():
    # Inverse information from direct 2D integration of the marginal PDF.
    for f, expected in [(0.19181551843779854, .26932074), (.5129875582491171, .38681760)]:
        assert 1/b.fisher_polar(f) == pytest.approx(expected, abs=6e-8)
        assert b.fisher_polar(f, .7) < b.fisher_polar(f)
        a = b.fisher_information_3d(f, 1., .7)
        np.testing.assert_allclose(a, b.fisher_information_3d(f, 1., .7, 64, 96), rtol=1e-8)
        assert np.linalg.eigvalsh(a)[0] > 0
        assert 1/np.linalg.inv(a)[0, 0] >= b.fisher_polar(f, .7)


@pytest.mark.parametrize('c', [-1., 1.])
def test_nonregular_joint_fit_not_clipped(c):
    with pytest.raises(ValueError, match='Nonregular'):
        b.fisher_information_3d(.2, c)
    q = b.analytic_qi_pure(.19181551843779854, math.acos(c))
    other = b.analytic_qi_pure(.44786444721610147, .02)
    est = b.compute_neff_separation(q, other)
    assert est['polar_only_fL_N_eff'] == pytest.approx(44.91779, abs=1e-5)
    assert est['joint_2D_fL_cosdelta_N_eff'] is None and est['by_observable'] is None
    diluted = b.compute_neff_separation(q, other, .7)
    assert 'boundary' in diluted['joint_status']
    assert diluted['by_observable']['f_L']['N_eff'] < diluted['polar_only_fL_N_eff']
    same = b.compute_neff_separation(other, other, .7)
    assert same['polar_only_fL_N_eff'] is None and same['joint_2D_fL_cosdelta_N_eff'] is None


@pytest.mark.parametrize('f,c,p', [(0, 0, 1), (1, .5, .5), (.5, 1.1, 1), (.5, .5, 0), (.5, 0, 1.1)])
def test_unphysical_or_unidentified_fisher_input(f, c, p):
    with pytest.raises(ValueError):
        b.fisher_information_3d(f, c, p)
