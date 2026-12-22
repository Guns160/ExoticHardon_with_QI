#!/usr/bin/env python3
"""Conditional VMD goodness-of-fit calibration, not a model-selection test.

Uses the 42-component diagonal Gaussian working model. Refit pseudo-data
with the same bounds and deterministic starts as the observed data. The QI
statistic here uses a null pilot metric, not the data-centered descriptive
covariance in results_C.json. Never add it to the raw objective.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
from scipy.stats import beta, chi2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from channel_c import run_channel_c as c


SEED = 20261223
N_TOYS = 999
N_PILOT = 8192


def vectors(data):
    values = np.r_[data.sig_val, data.alp_val, data.sdp_val]
    errors = np.r_[data.sig_err, data.alp_err, data.sdp_err]
    if values.shape != (42,) or not np.all(np.isfinite([values, errors])) or np.any(errors <= 0):
        raise ValueError('Expected 42 finite values with positive uncertainties')
    return values, errors


def prediction(data, theta):
    obs = c.obs_from_GE_GM(data.E_sig, *c.model_H_C1_vmd(data.E_sig, theta))
    return np.r_[obs['sigma_pb'], obs['alpha'][3:], obs['sin_dphi_besiii'][3:]]


def refit(data, starts, y):
    # Raw Gaussian measurements, including excursions outside [-1,1],
    # are not clipped for the objective. The model prediction is physical.
    pseudo = data._replace(sig_val=y[:16], alp_val=y[16:29], sdp_val=y[29:])
    result = c.fit_multistart(c.model_H_C1_vmd, starts, *c.VMD_BOUNDS, *pseudo,
                              include_sdp=True, n_starts=len(starts), seed=102)
    if not result.success or not np.isfinite(result.cost):
        raise RuntimeError('VMD fit failed: do not condition on successful toys')
    return prediction(data, result.x), float(2 * result.cost)


def qi_vector(y):
    """Map the last 26 components to 13 pairs, symmetrically for data and toys."""
    a, s = np.split(np.clip(y[..., 16:], -1, 1), 2, axis=-1)
    obs = c.qi_closed_form(a, s, math.pi / 4)
    return np.stack([obs['C'], obs['m12']], axis=-1)


def pilot_precision(pilot):
    q = qi_vector(pilot)
    centered = q - q.mean(axis=0)
    cov = np.einsum('nki,nkj->kij', centered, centered) / (len(q) - 1)
    if not np.all(np.linalg.eigvalsh(cov) > 0):
        raise ValueError('Singular null pilot covariance')
    return np.linalg.inv(cov)


def statistics(y, mu, errors, precision):
    raw = np.sum(((y - mu) / errors)**2, axis=-1)
    delta = qi_vector(y) - qi_vector(mu)
    derived = np.einsum('...ki,kij,...kj->...', delta, precision, delta)
    return raw, derived


def tail(observed, null):
    """Upper-tail count, plus-one MC convention and exact binomial interval for MC error."""
    null = np.asarray(null)
    if not null.size or null.ndim != 1 or not np.all(np.isfinite(null)) or not np.isfinite(observed):
        raise ValueError('Invalid observed or simulated statistic')
    n = len(null)
    k = int(np.count_nonzero(null >= observed))
    return {
        'observed': float(observed), 'exceedances_ge': k,
        'p_mc_plus_one': (k + 1) / (n + 1),
        'mc_tail_interval_95': [float(beta.ppf(.025, k, n-k+1)) if k else 0.0,
                                float(beta.ppf(.975, k+1, n-k)) if k < n else 1.0],
        'null_quantiles_50_90_95': np.quantile(null, [.5, .9, .95]).tolist(),
    }


def calibrate(n_toys=N_TOYS, n_pilot=N_PILOT, seed=SEED):
    if n_toys < 1 or n_pilot < 3:
        raise ValueError('Need at least one toy and three pilot samples')
    data, published = c.load_inputs()
    y, errors = vectors(data)
    streams = np.random.SeedSequence(seed).spawn(4)
    output = {
        'seed': seed, 'n_toys_per_null': n_toys, 'n_independent_pilot_per_null': n_pilot,
        'min_reportable_p_mc': 1 / (n_toys + 1),
        'noise': '42 diagonal Gaussian components; stat and syst in quadrature; no joint covariance supplied',
        'refit': 'Local bounded VMD bootstrap: 16 starts (seed 102) for pilot fit, then two common plug-in starts; no failed toys dropped',
        'qi': 'C and m12 at pi/4; clip only for QI; null-pilot covariance per energy fixed across toys. Not additive with raw chi2.',
        'interpretation': 'Conditional goodness of fit only. MC interval covers simulation error, not model or experimental systematics.',
    }
    for i, key in enumerate(('fixed_published_VMD', 'bounded_refit_VMD')):
        if i == 0:
            mu = prediction(data, published)
        else:
            # Estimate the null once, then apply the same local statistic to
            # y and every draw. Anchor both starts on the fitted branch, not
            # on the distant published point; vary the threshold width.
            pilot_fit = c.fit_multistart(c.model_H_C1_vmd, published, *c.VMD_BOUNDS, *data,
                                         include_sdp=True, n_starts=16, seed=102)
            starts = np.stack([pilot_fit.x, pilot_fit.x])
            starts[1, 1] *= .70
            output['common_refit_starts'] = starts.tolist()
            mu, fit_cost = refit(data, starts, y)
            if not math.isclose(fit_cost, 2*pilot_fit.cost, rel_tol=1e-8):
                raise ArithmeticError('Local refit disagrees with production fit')
        pilot_rng, test_rng = map(np.random.default_rng, streams[2*i:2*i+2])
        precision = pilot_precision(pilot_rng.normal(mu, errors, (n_pilot, 42)))
        raw_obs, qi_obs = statistics(y, mu, errors, precision)
        if i and not math.isclose(raw_obs, fit_cost, rel_tol=1e-10):
            raise ArithmeticError('Observed residual mismatch')
        samples = test_rng.normal(mu, errors, (n_toys, 42))
        predicted = mu
        if i:
            fitted = []
            for index, sample in enumerate(samples):
                try:
                    fit_mu, cost = refit(data, starts, sample)
                except (RuntimeError, ValueError, FloatingPointError) as exc:
                    raise RuntimeError(f'Bootstrap failed on draw {index}') from exc
                if not math.isclose(np.sum(((sample-fit_mu)/errors)**2), cost, rel_tol=1e-10):
                    raise ArithmeticError(f'Bootstrap residual mismatch: draw {index}')
                fitted.append(fit_mu)
            predicted = np.stack(fitted)
        raw_null, qi_null = statistics(samples, predicted, errors, precision)
        result = {
            'n_completed': len(samples),
            'toys_with_QI_clipping': int(np.any(np.abs(samples[:, 16:]) > 1, axis=1).sum()),
            'raw_chi2': tail(raw_obs, raw_null),
            'derived_QI_null_metric': tail(qi_obs, qi_null),
        }
        if i == 0:
            result['raw_chi2']['conditional_reference_p_df42'] = float(chi2.sf(raw_obs, 42))
        output[key] = result
        print(f"{key}: {n_toys} samples; raw tail={result['raw_chi2']['exceedances_ge']}, "
              f"derived tail={result['derived_QI_null_metric']['exceedances_ge']}", flush=True)
    return output


if __name__ == '__main__':
    out = Path(__file__).with_name('calibration_C.json')
    out.write_text(json.dumps(calibrate(), indent=2, allow_nan=False) + '\n', encoding='utf-8')
