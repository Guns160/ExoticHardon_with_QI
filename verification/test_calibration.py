import numpy as np
import pytest

from verification import calibrate_channel_c as cal


def test_finite_resolution_and_failed_toy():
    t = cal.tail(7., [1., 2., 3.])
    assert t['p_mc_plus_one'] == .25
    assert t['mc_tail_interval_95'][0] == 0
    assert cal.tail(1., [1., 2., 3.])['exceedances_ge'] == 3
    with pytest.raises(ValueError):
        cal.tail(1, [2, float('nan')])
    with pytest.raises(ValueError):
        cal.calibrate(n_toys=0)
    with pytest.raises(ValueError):
        cal.calibrate(n_pilot=2)


def test_qi_clipping_does_not_change_raw_measurements():
    data, _ = cal.c.load_inputs()
    y, errors = cal.vectors(data)
    x = y.copy()
    x[16] = -1.2
    x[29] = 1.1
    q = cal.qi_vector(x)
    assert q.shape == (13, 2) and np.all(np.isfinite(q))
    assert x[16] == -1.2 and x[29] == 1.1
    assert np.allclose(q, cal.qi_vector(np.clip(x, -1, 1)))
    assert np.allclose(cal.qi_vector(x), cal.qi_vector(np.r_[x[:29], -x[29:]]))
    assert errors.shape == (42,)


def test_bootstrap_pipeline_reproducible_and_refits():
    result = cal.calibrate(n_toys=2, n_pilot=128, seed=32)
    assert result == cal.calibrate(n_toys=2, n_pilot=128, seed=32)
    fixed = result['fixed_published_VMD']['raw_chi2']
    assert fixed['observed'] == pytest.approx(235.581930375, abs=1e-7)
    assert fixed['conditional_reference_p_df42'] == pytest.approx(9.12171e-29, rel=1e-6, abs=0)
    fit = result['bounded_refit_VMD']
    assert fit['n_completed'] == 2
    assert fit['raw_chi2']['observed'] < fixed['observed']
    assert 'conditional_reference_p_df42' not in fit['raw_chi2']


def test_failed_refit_aborts(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError('test failed fit')
    monkeypatch.setattr(cal.c, 'fit_multistart', fail)
    with pytest.raises(RuntimeError, match='test failed fit'):
        cal.calibrate(n_toys=1, n_pilot=128)
