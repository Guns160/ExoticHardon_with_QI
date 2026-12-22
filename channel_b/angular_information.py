"""Local Fisher diagnostics for a known isotropic mixture, with full angular acceptance."""
from __future__ import annotations

import math
import numpy as np


def _check(fL, p_sig):
    if not (0 < fL < 1 and 0 < p_sig <= 1):
        raise ValueError('Require 0 < f_L < 1 and 0 < p_sig <= 1')


def fisher_polar(fL: float, p_sig: float = 1.0, n_ct: int = 96) -> float:
    """Information on f_L from both polar cosines after integrating out chi."""
    _check(fL, p_sig)
    x, w = np.polynomial.legendre.leggauss(n_ct)
    a = np.outer(x**2, x**2)
    b = np.outer(1 - x**2, 1 - x**2) / 4
    pdf = 2.25 * p_sig * (fL * a + (1 - fL) * b) + (1 - p_sig) / 4
    derivative = 2.25 * p_sig * (a - b)
    return float(w @ (derivative**2 / pdf) @ w)


def fisher_information_3d(fL: float, cos_delta: float, p_sig: float = 1.0,
                          n_ct: int = 48, n_chi: int = 72) -> np.ndarray:
    """Per-event information in (f_L, cos(delta)) for the full three-angle density.

    The pure |cos(delta)|=1 model has nodes where the phase-coordinate score
    is nonregular. No clipping or mesh-dependent regularization is used. With
    background at that boundary, this returns a formal local metric only.
    """
    _check(fL, p_sig)
    if not -1 <= cos_delta <= 1:
        raise ValueError('Require -1 <= cos(delta) <= 1')
    if p_sig == 1 and abs(cos_delta) == 1:
        raise ValueError('Nonregular pure-signal node at |cos(delta)|=1')
    x, w = np.polynomial.legendre.leggauss(n_ct)
    chi = np.arange(n_chi) * (2 * np.pi / n_chi)
    weights = np.outer(w, w)[:, :, None] * (2 * np.pi / n_chi)
    s = np.sqrt(1 - x**2)
    u = np.outer(x, x)[:, :, None]
    v = np.outer(s, s)[:, :, None] * np.cos(chi) / math.sqrt(2)
    # Write the PDF as a sum of squares to preserve positivity near nodes.
    amp = math.sqrt(fL) * u - cos_delta * math.sqrt(1 - fL) * v
    norm = 9 * p_sig / (8 * np.pi)
    pdf = norm * (amp**2 + (1 - cos_delta**2) * (1 - fL) * v**2) + (1 - p_sig) / (8 * np.pi)
    if np.any(pdf <= 0):
        raise ArithmeticError('Degenerate angular quadrature; use even polar order')
    root = math.sqrt(fL * (1 - fL))
    df = norm * (u**2 - v**2 - (1 - 2 * fL) / root * cos_delta * u * v)
    dc = -2 * norm * root * u * v
    weighted = weights / pdf
    cross = np.sum(weighted * df * dc)
    return np.array([[np.sum(weighted * df**2), cross], [cross, np.sum(weighted * dc**2)]])


def separation(qi_1, qi_2, p_sig, sigma_level, observable_fn):
    """Symmetric local-variance proxy, not a power calculation or a minimum sample size."""
    if not math.isfinite(sigma_level) or sigma_level <= 0:
        raise ValueError('Require a positive finite reference distance')
    points = [(q['f_L'], q['cos_delta']) for q in (qi_1, qi_2)]
    if any(not -1 <= c <= 1 for _, c in points):
        raise ValueError('Require -1 <= cos(delta) <= 1')
    polar_var = np.mean([1 / fisher_polar(f, p_sig) for f, _ in points])
    df, dc = np.subtract(*points)
    boundary = any(abs(c) == 1 for _, c in points)
    result = {
        'p_sig': float(p_sig), 'sigma_level': float(sigma_level),
        'polar_only_fL_N_eff': float(sigma_level**2 * polar_var / df**2) if df else None,
        'joint_2D_fL_cosdelta_N_eff': None,
        'by_observable': None,
    }
    if boundary and p_sig == 1:
        result['joint_status'] = 'undefined: nonregular pure-signal node at |cos_delta|=1'
        return result
    result['joint_status'] = 'formal metric at constrained boundary' if boundary else 'interior local metric'
    covs = [np.linalg.inv(fisher_information_3d(f, c, p_sig)) for f, c in points]
    delta = np.array([df, dc])
    distance2 = delta @ np.linalg.solve(np.mean(covs, axis=0), delta)
    if distance2 > 0:
        result['joint_2D_fL_cosdelta_N_eff'] = float(sigma_level**2 / distance2)

    # Gradients of the same observables at both endpoints; use a one-sided
    # difference at |c|=1. cos(3 delta) is a polynomial in c, not singular.
    gradients = []
    for f, c in points:
        h = min(1e-5, 0.25*f, 0.25*(1-f))
        lo, hi = max(-1, c - 1e-5), min(1, c + 1e-5)
        fm, fp = [observable_fn(x, math.acos(c)) for x in (f - h, f + h)]
        cm, cp = [observable_fn(f, math.acos(x)) for x in (lo, hi)]
        gradients.append({key: np.array([(fp[key] - fm[key]) / (2*h), (cp[key] - cm[key]) / (hi - lo)])
                          for key in ('f_L', 'negativity', 'entropy_S', 'I3_fixed', 'M2_magic', 'W_coschi', 'W_cos2chi')})
    derived = {}
    for key in gradients[0]:
        diff = abs(qi_1[key] - qi_2[key])
        variance = np.mean([g[key] @ cov @ g[key] for g, cov in zip(gradients, covs)])
        derived[key] = {
            'delta_obs': float(diff), 'sigma_per_sqrtN': math.sqrt(variance),
            'N_eff': float(sigma_level**2 * variance / diff**2) if diff > 1e-12 else None,
        }
    result['by_observable'] = derived
    return result
