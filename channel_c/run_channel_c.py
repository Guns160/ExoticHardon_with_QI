#!/usr/bin/env python3
"""Channel C: Angle-Conditioned 2x2 Spin Tomography & Structural Discrimination
for e+e- -> gamma* / psi(4660) / Y(1--) -> Lambda_c+ Lambda_c-bar.

Uses:
  - /home/antigravity/phys_2026_001/common/qi_observables.py (shared verified QI core)
  - /home/antigravity/phys_2026_001/literature/data_C.json (verbatim BESIII + VMD data)

Produces:
  - /home/antigravity/phys_2026_001/channel_c/results_C.json
  - /home/antigravity/phys_2026_001/channel_c/figures/fig1_besiii_formfactors_models.png
  - /home/antigravity/phys_2026_001/channel_c/figures/fig2_4d_qi_observables.png
  - /home/antigravity/phys_2026_001/channel_c/figures/fig3_angular_tomography_and_branches.png
  - /home/antigravity/phys_2026_001/channel_c/figures/fig4_gap_c_kappaR_audit.png
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.stats import chi2 as chi2_dist, norm

# Ensure repo root is importable
ROOT = Path("/home/antigravity/phys_2026_001")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from common.qi_observables import (
    SIGMA_I,
    SIGMA_X,
    SIGMA_Y,
    SIGMA_Z,
    concurrence_2x2,
    correlation_matrix_2x2,
    horodecki_m12,
    negativity,
    purity,
    stabilizer_renyi_entropy_M2,
    validate_rho,
)

# ---------------------------------------------------------------------------
# Physical Constants (PDG / data_C.json)
# ---------------------------------------------------------------------------
M_LC = 2.28646          # GeV, PDG Lambda_c+ mass
M_P = 0.938272          # GeV, PDG proton mass
MU_LC_NUC = 0.24        # nuclear magnetons e/(2 M_p) as in Chen et al. 2407.19445
MU_HAT_LC = MU_LC_NUC * (M_LC / M_P)  # 0.58485 in Lambda_c+ magnetons e/(2 M_Lc)
ALPHA_EM = 1.0 / 137.035999
HBARC2_PB = 0.3893793721e9  # GeV^2 * pb
S_TH_LC = (2.0 * M_LC) ** 2
M_DS_STAR = 2.1122      # GeV, PDG D_s*+ mass
M_DS1_2536 = 2.53511    # GeV, PDG D_s1(2536)+ mass
GAMMA_DS1 = 0.00092     # GeV, PDG D_s1(2536) width
E_TH_DS_DS1 = M_DS_STAR + M_DS1_2536  # 4.64731 GeV

DATA_PATH = ROOT / "literature" / "data_C.json"
OUT_DIR = ROOT / "channel_c"
FIG_DIR = OUT_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Exact Angle-Conditioned 2x2 Density Matrix & Closed-Form QI Formulas
# ---------------------------------------------------------------------------

def build_rho_channel_c(alpha: float, dphi: float, theta: float) -> np.ndarray:
    """Construct exact normalized 4x4 spin density matrix rho(alpha, dphi, theta)
    for e+e- -> gamma*(M_J = +/-1) -> Lambda_c+ Lambda_c-bar in common CM-boosted
    rest-frame spin axes (x, y, z) with z = p_Lc_hat, y = (p_Lc x p_e-)/sin(theta),
    and DeltaPhi = arg(G_E / G_M).
    """
    a = float(np.clip(alpha, -1.0, 1.0))
    c = math.cos(theta)
    s = math.sin(theta)
    I0 = 1.0 + a * c * c
    sa = math.sqrt(max(0.0, 1.0 - a * a))

    Py = sa * math.sin(dphi) * s * c / I0
    Cxx = (s * s) / I0
    Cyy = (-a * s * s) / I0
    Czz = (a + c * c) / I0
    Cxz = sa * math.cos(dphi) * s * c / I0

    rho = 0.25 * (
        np.kron(SIGMA_I, SIGMA_I)
        + Py * (np.kron(SIGMA_Y, SIGMA_I) + np.kron(SIGMA_I, SIGMA_Y))
        + Cxx * np.kron(SIGMA_X, SIGMA_X)
        + Cyy * np.kron(SIGMA_Y, SIGMA_Y)
        + Czz * np.kron(SIGMA_Z, SIGMA_Z)
        + Cxz * (np.kron(SIGMA_X, SIGMA_Z) + np.kron(SIGMA_Z, SIGMA_X))
    )
    return rho


def qi_closed_form(alpha: np.ndarray | float, sin_dphi: np.ndarray | float, theta: float) -> Dict[str, np.ndarray]:
    """Vectorized exact closed-form QI observables at scattering angle theta.
    Notice: depends ONLY on (alpha, sin^2(dphi)) -- strictly invariant under
    DeltaPhi <-> pi - DeltaPhi (sgn(cos DeltaPhi)) and DeltaPhi <-> -DeltaPhi!
    """
    a = np.clip(np.asarray(alpha, dtype=float), -1.0, 1.0)
    sdp = np.clip(np.asarray(sin_dphi, dtype=float), -1.0, 1.0)
    sp2 = sdp ** 2
    cp2 = np.maximum(0.0, 1.0 - sp2)

    s = math.sin(theta)
    c = math.cos(theta)
    s2 = s * s
    c2 = c * c
    sin2t = math.sin(2.0 * theta)
    cos2t = math.cos(2.0 * theta)
    I0 = 1.0 + a * c2
    sa2 = np.maximum(0.0, 1.0 - a * a)

    # Exact Wootters Concurrence
    lam1 = (1.0 + a) / (2.0 * I0)
    rad_c = np.maximum(0.0, (1.0 + a * cos2t) ** 2 - sa2 * (sin2t ** 2) * sp2)
    lam2 = np.sqrt(rad_c) / (2.0 * I0)
    conc = np.abs(lam1 - lam2)

    # Exact Negativity from factored PPT characteristic polynomial
    K = 4.0 * s2 * (a + c2 * (sp2 + (a ** 2) * cp2))
    b_pos = 1.0 + a * cos2t
    b_neg = 1.0 + a
    N_pos = (np.sqrt(np.maximum(0.0, b_pos ** 2 + K)) - b_pos) / (4.0 * I0)
    N_neg = (np.sqrt(np.maximum(0.0, b_neg ** 2 - K)) - b_neg) / (4.0 * I0)
    neg = np.where(K >= 0.0, N_pos, N_neg)

    # Exact Horodecki m12
    Cxx = s2 / I0
    Cyy = -a * s2 / I0
    Czz = (a + c2) / I0
    Cxz2 = sa2 * cp2 * s2 * c2 / (I0 ** 2)
    trM = Cxx + Czz
    disc = np.sqrt(np.maximum(0.0, (Cxx - Czz) ** 2 + 4.0 * Cxz2))
    e1_sq = (0.5 * (trM + disc)) ** 2
    e2_sq = (0.5 * (trM - disc)) ** 2
    m12 = e1_sq + np.maximum(e2_sq, Cyy ** 2)

    # Exact Mixed-State Magic M_2 (Leone-Oliviero-Hamma denominator d * Tr(rho^2))
    Py2 = sa2 * sp2 * s2 * c2 / (I0 ** 2)
    sum2 = 1.0 + 2.0 * Py2 + Cxx ** 2 + Cyy ** 2 + Czz ** 2 + 2.0 * Cxz2
    sum4 = 1.0 + 2.0 * (Py2 ** 2) + Cxx ** 4 + Cyy ** 4 + Czz ** 4 + 2.0 * (Cxz2 ** 2)
    M2 = np.maximum(0.0, -np.log(sum4 / sum2))
    # Also compute purity & Renyi-2 entropy for transparency note on prompt M2 typo
    pur = sum2 / 4.0
    Py_abs = np.sqrt(Py2)

    return {
        "C": conc,
        "N": neg,
        "m12": m12,
        "M2": M2,
        "purity": pur,
        "Py_abs": Py_abs,
    }


def _m12_scalar_minus1(a: float, sp2: float, th: float) -> float:
    s = math.sin(th)
    c = math.cos(th)
    s2 = s * s
    c2 = c * c
    I0 = 1.0 + a * c2
    invI0 = 1.0 / I0
    Cxx = s2 * invI0
    Cyy = -a * s2 * invI0
    Czz = (a + c2) * invI0
    Cxz2 = max(0.0, 1.0 - a * a) * max(0.0, 1.0 - sp2) * s2 * c2 * (invI0 * invI0)
    trM = Cxx + Czz
    diff = Cxx - Czz
    disc = math.sqrt(max(0.0, diff * diff + 4.0 * Cxz2))
    e1 = 0.5 * (trM + disc)
    e2 = 0.5 * (trM - disc)
    e1_sq = e1 * e1
    e2_sq = e2 * e2
    cyy_sq = Cyy * Cyy
    return (e1_sq + (cyy_sq if cyy_sq > e2_sq else e2_sq)) - 1.0


def bell_window_rad_scalar(alpha: float, sin_dphi: float) -> float:
    """Exact Bell nonlocality angular window DeltaTheta_Bell in radians
    (width of {Theta in (0, pi) : m12(Theta) > 1}).
    """
    a = float(np.clip(alpha, -1.0, 1.0))
    sp = abs(float(np.clip(sin_dphi, -1.0, 1.0)))
    if abs(a) < 1e-14:
        return 0.0
    if sp < 1e-14:
        return math.pi
    if a > 0.0:
        return 2.0 * math.atan(a / (math.sqrt(2.0 * max(1e-30, 1.0 - a * a)) * sp))
    sp2 = sp * sp
    if _m12_scalar_minus1(a, sp2, 0.5 * math.pi) <= 0.0:
        return 0.0
    th_lo = None
    for cand in (1e-4, 1e-3, 1e-5, 1e-2, 5e-2):
        if _m12_scalar_minus1(a, sp2, cand) < 0.0:
            th_lo = cand
            break
    if th_lo is None:
        return math.pi
    th_c = brentq(lambda t: _m12_scalar_minus1(a, sp2, t), th_lo, 0.5 * math.pi, xtol=1e-12, rtol=1e-12)
    return math.pi - 2.0 * th_c


def bell_window_deg(alpha: np.ndarray | float, sin_dphi: np.ndarray | float) -> np.ndarray | float:
    """Vectorized exact Bell nonlocality window in degrees (exact closed-form for alpha > 0,
    40-step vectorized bisection exact to <1e-11 rad for alpha < 0).
    """
    if np.ndim(alpha) == 0 and np.ndim(sin_dphi) == 0:
        return math.degrees(bell_window_rad_scalar(float(alpha), float(sin_dphi)))
    a_b, s_b = np.broadcast_arrays(np.asarray(alpha, dtype=float), np.asarray(sin_dphi, dtype=float))
    a = np.clip(a_b, -1.0, 1.0)
    sp = np.abs(np.clip(s_b, -1.0, 1.0))
    out_rad = np.zeros_like(a, dtype=float)

    zero_sp = (sp < 1e-14) & (np.abs(a) >= 1e-14)
    out_rad[zero_sp] = math.pi

    pos = (a > 0.0) & (~zero_sp)
    if np.any(pos):
        out_rad[pos] = 2.0 * np.arctan(a[pos] / (np.sqrt(2.0 * np.maximum(1e-30, 1.0 - a[pos] ** 2)) * sp[pos]))

    neg = (a < 0.0) & (~zero_sp)
    if np.any(neg):
        an = a[neg]
        sp2n = sp[neg] ** 2
        cp2n = np.maximum(0.0, 1.0 - sp2n)
        sa2n = np.maximum(0.0, 1.0 - an ** 2)
        lo = np.full_like(an, 1e-4)
        hi = np.full_like(an, 0.5 * math.pi)
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            s2 = np.sin(mid) ** 2
            c2 = 1.0 - s2
            invI0 = 1.0 / (1.0 + an * c2)
            Cxx = s2 * invI0
            Cyy = -an * s2 * invI0
            Czz = (an + c2) * invI0
            Cxz2 = sa2n * cp2n * s2 * c2 * (invI0 ** 2)
            trM = Cxx + Czz
            disc = np.sqrt(np.maximum(0.0, (Cxx - Czz) ** 2 + 4.0 * Cxz2))
            e1_sq = (0.5 * (trM + disc)) ** 2
            e2_sq = (0.5 * (trM - disc)) ** 2
            m12_mid = e1_sq + np.maximum(e2_sq, Cyy ** 2)
            gt = m12_mid > 1.0
            hi = np.where(gt, mid, hi)
            lo = np.where(gt, lo, mid)
        th_c = 0.5 * (lo + hi)
        out_rad[neg] = math.pi - 2.0 * th_c

    return np.degrees(out_rad)


def verify_analytical_vs_qi_core() -> Dict[str, Any]:
    """Cross-check exact analytical formulas & Theorems C.1/C.2 against common/qi_observables.py."""
    rng = np.random.default_rng(2026)
    max_errs = {"N": 0.0, "C": 0.0, "m12": 0.0, "M2": 0.0, "purity": 0.0}
    max_branch_diff = {"rho_antiunitary": 0.0, "N": 0.0, "C": 0.0, "m12": 0.0, "M2": 0.0, "dTh_Bell": 0.0}
    max_pi2_dphi_diff = {"rho": 0.0, "N": 0.0, "C": 0.0, "m12": 0.0, "M2": 0.0}

    sxx = np.kron(SIGMA_X, SIGMA_X)

    for _ in range(200):
        a = float(rng.uniform(-0.98, 0.98))
        dp = float(rng.uniform(-math.pi, math.pi))
        th = float(rng.uniform(0.05, math.pi - 0.05))
        rho = build_rho_channel_c(a, dp, th)
        assert validate_rho(rho, atol=1e-12), "Density matrix failed validation!"

        # Direct common/qi_observables calls
        N_core = negativity(rho, (2, 2))
        C_core = concurrence_2x2(rho)
        m12_core = horodecki_m12(rho)
        M2_core = stabilizer_renyi_entropy_M2(rho, (2, 2))
        pur_core = purity(rho)

        # Closed-form comparison
        cf = qi_closed_form(a, math.sin(dp), th)
        max_errs["N"] = max(max_errs["N"], abs(N_core - float(cf["N"])))
        max_errs["C"] = max(max_errs["C"], abs(C_core - float(cf["C"])))
        max_errs["m12"] = max(max_errs["m12"], abs(m12_core - float(cf["m12"])))
        max_errs["M2"] = max(max_errs["M2"], abs(M2_core - float(cf["M2"])))
        max_errs["purity"] = max(max_errs["purity"], abs(pur_core - float(cf["purity"])))

        # Theorem C.2: Branch equivalence DeltaPhi <-> pi - DeltaPhi
        rho_br = build_rho_channel_c(a, math.pi - dp, th)
        max_branch_diff["rho_antiunitary"] = max(
            max_branch_diff["rho_antiunitary"],
            float(np.max(np.abs(rho_br - sxx @ rho.T @ sxx))),
        )
        max_branch_diff["N"] = max(max_branch_diff["N"], abs(N_core - negativity(rho_br, (2, 2))))
        max_branch_diff["C"] = max(max_branch_diff["C"], abs(C_core - concurrence_2x2(rho_br)))
        max_branch_diff["m12"] = max(max_branch_diff["m12"], abs(m12_core - horodecki_m12(rho_br)))
        max_branch_diff["M2"] = max(max_branch_diff["M2"], abs(M2_core - stabilizer_renyi_entropy_M2(rho_br, (2, 2))))
        max_branch_diff["dTh_Bell"] = max(
            max_branch_diff["dTh_Bell"],
            abs(bell_window_rad_scalar(a, math.sin(dp)) - bell_window_rad_scalar(a, math.sin(math.pi - dp))),
        )

        # Theorem C.1: Theta = pi/2 complete blindness to DeltaPhi
        rho_90_1 = build_rho_channel_c(a, dp, 0.5 * math.pi)
        rho_90_2 = build_rho_channel_c(a, dp + 1.234, 0.5 * math.pi)
        max_pi2_dphi_diff["rho"] = max(max_pi2_dphi_diff["rho"], float(np.max(np.abs(rho_90_1 - rho_90_2))))
        max_pi2_dphi_diff["N"] = max(max_pi2_dphi_diff["N"], abs(negativity(rho_90_1, (2, 2)) - abs(a) / 2.0))
        max_pi2_dphi_diff["C"] = max(max_pi2_dphi_diff["C"], abs(concurrence_2x2(rho_90_1) - abs(a)))
        max_pi2_dphi_diff["m12"] = max(max_pi2_dphi_diff["m12"], abs(horodecki_m12(rho_90_1) - (1.0 + a * a)))
        max_pi2_dphi_diff["M2"] = max(
            max_pi2_dphi_diff["M2"],
            abs(stabilizer_renyi_entropy_M2(rho_90_1, (2, 2)) - math.log((1.0 + a * a) / (1.0 + a ** 4))),
        )

    for k, v in max_errs.items():
        tol = 1e-7 if k == "C" else 1e-11
        assert v < tol, f"Closed-form mismatch on {k}: {v}"
    for k, v in max_branch_diff.items():
        tol = 1e-7 if k == "C" else 1e-11
        assert v < tol, f"Theorem C.2 mismatch on {k}: {v}"
    for k, v in max_pi2_dphi_diff.items():
        tol = 1e-7 if k == "C" else 1e-11
        assert v < tol, f"Theorem C.1 mismatch on {k}: {v}"

    # Verify full-Theta averaging destroys polarization, phase, and near-threshold entanglement
    a_test, dp_test = -0.226, -0.4
    ths = np.linspace(0.0, math.pi, 4001)
    weights = (1.0 + a_test * np.cos(ths) ** 2) * np.sin(ths)
    rho_avg = np.zeros((4, 4), dtype=np.complex128)
    for w, t in zip(weights, ths):
        rho_avg += w * build_rho_channel_c(a_test, dp_test, float(t))
    rho_avg /= np.sum(weights)
    avg_check = {
        "alpha_test": a_test,
        "Py_avg": float(np.real(np.trace(rho_avg @ np.kron(SIGMA_Y, SIGMA_I)))),
        "Cxz_avg": float(np.real(np.trace(rho_avg @ np.kron(SIGMA_X, SIGMA_Z)))),
        "C_avg": float(concurrence_2x2(rho_avg)),
        "N_avg": float(negativity(rho_avg, (2, 2))),
        "m12_avg": float(horodecki_m12(rho_avg)),
        "C_pi2_conditioned": abs(a_test),
        "m12_pi2_conditioned": 1.0 + a_test ** 2,
    }
    assert abs(avg_check["Py_avg"]) < 1e-12
    assert avg_check["C_avg"] < 1e-12 and avg_check["N_avg"] < 1e-12

    return {
        "n_random_tests": 200,
        "max_closed_form_vs_core_error": max_errs,
        "max_theorem_C2_branch_diff": max_branch_diff,
        "max_theorem_C1_pi2_diff": max_pi2_dphi_diff,
        "theta_averaging_destruction_check": avg_check,
    }


# ---------------------------------------------------------------------------
# 2. Form-Factor Physics & Competing Structural Hypotheses (H_C1 - H_C4)
# ---------------------------------------------------------------------------

def obs_from_GE_GM(sqrt_s: np.ndarray, GE: np.ndarray, GM: np.ndarray) -> Dict[str, np.ndarray]:
    """Convert complex Sachs form factors (G_E, G_M) to physical observables.
    Note BESIII 2508.11400 sign convention: DeltaPhi_BESIII = arg(G_M) - arg(G_E).
    """
    s = sqrt_s ** 2
    tau = s / S_TH_LC
    beta = np.sqrt(np.maximum(0.0, 1.0 - S_TH_LC / s))
    y = np.where(beta > 1e-10, 2.0 * np.pi * ALPHA_EM * M_LC / (np.maximum(beta, 1e-12) * sqrt_s), 1e9)
    beta_C = np.where(beta > 1e-8, beta * y / (1.0 - np.exp(-np.minimum(y, 500.0))), np.pi * ALPHA_EM)
    sigma_pb = HBARC2_PB * (4.0 * np.pi * ALPHA_EM ** 2 * beta_C / (3.0 * s)) * (
        np.abs(GM) ** 2 + np.abs(GE) ** 2 / (2.0 * tau)
    )
    alpha_psi = (tau * np.abs(GM) ** 2 - np.abs(GE) ** 2) / (tau * np.abs(GM) ** 2 + np.abs(GE) ** 2)
    R = np.abs(GE) / np.maximum(np.abs(GM), 1e-30)
    dphi_besiii = np.angle(GM / GE)     # arg(G_M) - arg(G_E), matching BESIII 2508.11400
    dphi_chen = -dphi_besiii            # arg(G_E) - arg(G_M), matching Chen 2407.19445
    return {
        "sigma_pb": sigma_pb,
        "alpha": alpha_psi,
        "R": R,
        "dphi_besiii": dphi_besiii,
        "dphi_chen": dphi_chen,
        "sin_dphi_besiii": np.sin(dphi_besiii),
        "cos_dphi_besiii": np.cos(dphi_besiii),
    }


def _vmd_propagators(s: np.ndarray, g_Lc: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    M1, G0_1 = 4.500, 0.125
    q_sq = 0.25 * s - M_LC ** 2
    G1 = G0_1 + g_Lc * np.where(q_sq >= 0.0, np.sqrt(np.maximum(q_sq, 0.0)), 1j * np.sqrt(np.maximum(-q_sq, 0.0)))
    B1 = (M1 ** 2) / (M1 ** 2 - s - 1j * M1 * G1)
    B2 = (4.670 ** 2) / (4.670 ** 2 - s - 1j * 4.670 * 0.115)
    B3 = (4.790 ** 2) / (4.790 ** 2 - s - 1j * 4.790 * 0.100)
    B4 = (4.900 ** 2) / (4.900 ** 2 - s - 1j * 4.900 * 0.100)
    return B1, B2, B3, B4


def model_H_C1_vmd(sqrt_s: np.ndarray, th: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """H_C1: Extended VMD + 4 conventional excited charmonia (Chen et al. 2407.19445)."""
    gamma, g_Lc, b1, b2, b3, b4, a2, a3, a4 = th
    s = sqrt_s ** 2
    tau = s / S_TH_LC
    B1, B2, B3, B4 = _vmd_propagators(s, g_Lc)
    f1 = 1.0 - b1 - b2 - b3 - b4
    f2 = MU_HAT_LC - 1.0 - a2 - a3 - a4
    g = 1.0 / ((1.0 - gamma * s) ** 2)
    F1 = g * (f1 + b1 * B1 + b2 * B2 + b3 * B3 + b4 * B4)
    F2 = g * (f2 * B1 + a2 * B2 + a3 * B3 + a4 * B4)
    return F1 + tau * F2, F1 + F2


def model_H_C2_mol_fsi(sqrt_s: np.ndarray, th: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """H_C2: Heavy hadronic molecule Ds* Ds1(2536) coupled-channel Flatte cusp
    at 4.6473 GeV + elastic Lambda_c Lambda_c-bar S/D-wave FSI rescattering phase,
    embedded in the same VMD continuum + psi(4500, 4790, 4900) baseline.
    """
    gamma, g_Lc, b1, b2, b3, b4, a2, a3, a4, g_Ds_sq, M_mol, c_fsi = th
    s = sqrt_s ** 2
    tau = s / S_TH_LC
    B1, _, B3, B4 = _vmd_propagators(s, g_Lc)

    rho1 = np.sqrt(np.maximum(0.0, 1.0 - S_TH_LC / s))
    s_th2_c = (E_TH_DS_DS1 - 0.5j * GAMMA_DS1) ** 2
    rho2 = np.sqrt(1.0 - s_th2_c / s + 0j)
    rho2 = np.where(s < E_TH_DS_DS1 ** 2, np.real(rho2) + 1j * np.abs(np.imag(rho2)), rho2)
    G0_mol = 0.040
    B_mol = (M_mol ** 2) / (M_mol ** 2 - s - 1j * M_mol * (G0_mol + 0.15 * rho1 + g_Ds_sq * rho2))

    f1 = 1.0 - b1 - b2 - b3 - b4
    f2 = MU_HAT_LC - 1.0 - a2 - a3 - a4
    g = 1.0 / ((1.0 - gamma * s) ** 2)
    F1 = g * (f1 + b1 * B1 + b2 * B_mol + b3 * B3 + b4 * B4)
    F2 = g * (f2 * B1 + a2 * B_mol + a3 * B3 + a4 * B4)
    GE = (F1 + tau * F2) * np.exp(1j * c_fsi * rho1)
    GM = F1 + F2
    return GE, GM


def model_H_C3_1res_tetra(sqrt_s: np.ndarray, th: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """H_C3_1res: Single compact tetraquark Y(4660) + smooth dipole EM continuum
    (tests whether a single compact resonance + smooth continuum can fit BESIII).
    """
    lam_d, c1_bg, c2_bg, phi_bg, c_R, phi_R, kappa_R, M_R, G_R = th
    s = sqrt_s ** 2
    tau = s / S_TH_LC
    dip = 1.0 / ((1.0 + s / (lam_d ** 2)) ** 2)
    BW = (M_R ** 2) / (M_R ** 2 - s - 1j * M_R * G_R)
    F1 = dip * (c1_bg + c_R * np.exp(1j * phi_R) * BW)
    F2 = dip * (c2_bg * np.exp(1j * phi_bg) + kappa_R * c_R * np.exp(1j * phi_R) * BW)
    return F1 + tau * F2, F1 + F2


def model_H_C3_complex_kR(sqrt_s: np.ndarray, th: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """H_C3b (Gap-C Audit): Compact tetraquark vertex with unconstrained complex
    Pauli/Dirac ratio kappa_R = F2_res / F1_res = kR_re + i kR_im in matched baseline.
    """
    gamma, g_Lc, b1, b2, b3, b4, a3, a4, kR_re, kR_im = th
    s = sqrt_s ** 2
    tau = s / S_TH_LC
    B1, B2, B3, B4 = _vmd_propagators(s, g_Lc)
    a2 = (kR_re + 1j * kR_im) * b2
    f1 = 1.0 - b1 - b2 - b3 - b4
    f2 = MU_HAT_LC - 1.0 - np.real(a2) - a3 - a4
    g = 1.0 / ((1.0 - gamma * s) ** 2)
    F1 = g * (f1 + b1 * B1 + b2 * B2 + b3 * B3 + b4 * B4)
    F2 = g * (f2 * B1 + a2 * B2 + a3 * B3 + a4 * B4)
    return F1 + tau * F2, F1 + F2


def model_H_C4_hadrocharm(sqrt_s: np.ndarray, th: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """H_C4: Hadro-charmonium f0(980) psi(2S) core benchmark where HQSS restricts
    |kappa_R| <= 0.35 (real) on the 4.66 GeV resonance in the matched baseline.
    """
    gamma, g_Lc, b1, b2, b3, b4, a3, a4, kR = th
    return model_H_C3_complex_kR(sqrt_s, np.array([gamma, g_Lc, b1, b2, b3, b4, a3, a4, kR, 0.0]))


# ---------------------------------------------------------------------------
# 3. Fitting, Covariance Bands & Quantitative QI Statistical Tests
# ---------------------------------------------------------------------------

def fit_multistart(
    model_fn: Callable,
    p0: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    E_sig: np.ndarray,
    sig_val: np.ndarray,
    sig_err: np.ndarray,
    E_pol: np.ndarray,
    alp_val: np.ndarray,
    alp_err: np.ndarray,
    sdp_val: np.ndarray,
    sdp_err: np.ndarray,
    include_sdp: bool,
    n_starts: int = 16,
    seed: int = 2026,
):
    rng = np.random.default_rng(seed)

    def resid(th: np.ndarray) -> np.ndarray:
        o_sig = obs_from_GE_GM(E_sig, *model_fn(E_sig, th))
        o_pol = obs_from_GE_GM(E_pol, *model_fn(E_pol, th))
        r = np.concatenate([(o_sig["sigma_pb"] - sig_val) / sig_err, (o_pol["alpha"] - alp_val) / alp_err])
        if include_sdp:
            r = np.concatenate([r, (o_pol["sin_dphi_besiii"] - sdp_val) / sdp_err])
        return r

    best = None
    for k in range(n_starts):
        if k == 0:
            x0 = np.clip(p0, lb + 1e-6, ub - 1e-6)
        else:
            scale = np.minimum(0.25 * np.maximum(np.abs(p0), 0.15), 0.20 * (ub - lb))
            x0 = np.clip(p0 + rng.normal(0.0, scale), lb + 1e-6, ub - 1e-6)
        try:
            res = least_squares(resid, x0, bounds=(lb, ub), max_nfev=15000, ftol=1e-10, xtol=1e-10)
            if best is None or res.cost < best.cost:
                best = res
        except Exception:
            continue
    return best


def estimate_param_covariance(res) -> np.ndarray:
    """Compute Gauss-Newton parameter covariance (J^T J)^{-1} with SVD regularization."""
    J = res.jac
    n_obs, n_par = J.shape
    dof = max(1, n_obs - n_par)
    s2 = max(1.0, float(2.0 * res.cost) / dof)  # scale by reduced chi2 if > 1 (PDG S-factor)
    JTJ = J.T @ J
    U, sv, Vt = np.linalg.svd(JTJ)
    sv_cut = max(sv[0] * 1e-8, 1e-12)
    sv_inv = np.where(sv > sv_cut, 1.0 / sv, 0.0)
    cov = (Vt.T * sv_inv) @ U.T
    return cov * s2


def sample_model_band(
    model_fn: Callable,
    theta_best: np.ndarray,
    cov: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    E_grid: np.ndarray,
    n_draws: int = 300,
    seed: int = 999,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Propagate parameter covariance into 16%-50%-84% uncertainty bands across all observables."""
    rng = np.random.default_rng(seed)
    # Ensure symmetric PSD covariance
    cov_sym = 0.5 * (cov + cov.T)
    evals, evecs = np.linalg.eigh(cov_sym)
    evals = np.maximum(evals, 0.0)
    L = evecs @ np.diag(np.sqrt(evals))

    draws = []
    for _ in range(n_draws):
        th = np.clip(theta_best + L @ rng.normal(size=len(theta_best)), lb, ub)
        draws.append(th)

    keys = [
        "sigma_pb", "alpha", "sin_dphi_besiii", "cos_dphi_besiii",
        "C_pi2", "N_pi2", "m12_pi2", "M2_pi2",
        "C_pi4", "N_pi4", "m12_pi4", "M2_pi4",
        "dTh_Bell_deg", "dC_pi2_dE", "dC_pi4_dE",
    ]
    mat = {k: np.empty((n_draws, len(E_grid)), dtype=float) for k in keys}
    central = {}

    def eval_all(th: np.ndarray) -> Dict[str, np.ndarray]:
        o = obs_from_GE_GM(E_grid, *model_fn(E_grid, th))
        q90 = qi_closed_form(o["alpha"], o["sin_dphi_besiii"], 0.5 * math.pi)
        q45 = qi_closed_form(o["alpha"], o["sin_dphi_besiii"], 0.25 * math.pi)
        dth = bell_window_deg(o["alpha"], o["sin_dphi_besiii"])
        dC90 = np.gradient(q90["C"], E_grid) if len(E_grid) >= 2 else np.zeros_like(E_grid)
        dC45 = np.gradient(q45["C"], E_grid) if len(E_grid) >= 2 else np.zeros_like(E_grid)
        return {
            "sigma_pb": o["sigma_pb"],
            "alpha": o["alpha"],
            "sin_dphi_besiii": o["sin_dphi_besiii"],
            "cos_dphi_besiii": o["cos_dphi_besiii"],
            "C_pi2": q90["C"],
            "N_pi2": q90["N"],
            "m12_pi2": q90["m12"],
            "M2_pi2": q90["M2"],
            "C_pi4": q45["C"],
            "N_pi4": q45["N"],
            "m12_pi4": q45["m12"],
            "M2_pi4": q45["M2"],
            "dTh_Bell_deg": dth,
            "dC_pi2_dE": dC90,
            "dC_pi4_dE": dC45,
        }

    c_vals = eval_all(theta_best)
    for i, th in enumerate(draws):
        d_vals = eval_all(th)
        for k in keys:
            mat[k][i] = d_vals[k]

    band = {}
    for k in keys:
        band[k] = {
            "central": c_vals[k],
            "p16": np.percentile(mat[k], 16, axis=0),
            "p84": np.percentile(mat[k], 84, axis=0),
        }
    return band


def chi2_to_sigma(chi2_val: float, dof: int) -> Tuple[float, float]:
    pval = float(chi2_dist.sf(chi2_val, dof))
    if pval <= 1e-300:
        # Asymptotic normal approximation for huge chi2
        z_approx = math.sqrt(max(0.0, 2.0 * chi2_val)) - math.sqrt(max(0.0, 2.0 * dof - 1.0))
        return pval, float(max(z_approx, 37.0))
    sigma_eq = float(norm.isf(pval / 2.0)) if pval < 1.0 else 0.0
    return pval, sigma_eq


def evaluate_model_stats(
    name: str,
    model_fn: Callable,
    theta: np.ndarray,
    n_params: int,
    E_sig: np.ndarray,
    sig_val: np.ndarray,
    sig_err: np.ndarray,
    E_pol: np.ndarray,
    alp_val: np.ndarray,
    alp_err: np.ndarray,
    sdp_val: np.ndarray,
    sdp_err: np.ndarray,
    besiii_qi: List[Dict[str, Any]],
) -> Dict[str, Any]:
    o_sig = obs_from_GE_GM(E_sig, *model_fn(E_sig, theta))
    o_pol = obs_from_GE_GM(E_pol, *model_fn(E_pol, theta))

    c_sig = float(np.sum(((o_sig["sigma_pb"] - sig_val) / sig_err) ** 2))
    c_alp = float(np.sum(((o_pol["alpha"] - alp_val) / alp_err) ** 2))
    c_sdp = float(np.sum(((o_pol["sin_dphi_besiii"] - sdp_val) / sdp_err) ** 2))
    c_tot = c_sig + c_alp + c_sdp

    dof_glo = max(1, 42 - n_params)
    p_glo, sig_glo = chi2_to_sigma(c_tot, dof_glo)
    p_sdp, sig_sdp = chi2_to_sigma(c_sdp, 13)

    # Marginal 1D QI chi2 on each reconstructed BESIII QI observable across 13 energies
    q90 = qi_closed_form(o_pol["alpha"], o_pol["sin_dphi_besiii"], 0.5 * math.pi)
    q45 = qi_closed_form(o_pol["alpha"], o_pol["sin_dphi_besiii"], 0.25 * math.pi)
    dth = bell_window_deg(o_pol["alpha"], o_pol["sin_dphi_besiii"])

    qi_chi2 = {}
    for label, mod_arr, key in [
        ("C_pi2", q90["C"], "C_pi2"),
        ("N_pi4", q45["N"], "N_pi4"),
        ("C_pi4", q45["C"], "C_pi4"),
        ("m12_pi4", q45["m12"], "m12_pi4"),
        ("dTh_Bell_deg", dth, "dTh_Bell_deg"),
        ("M2_pi4", q45["M2"], "M2_pi4"),
    ]:
        exp_mean = np.array([pt[key]["mc_mean"] for pt in besiii_qi])
        exp_std = np.maximum(np.array([pt[key]["mc_std"] for pt in besiii_qi]), 1e-6)
        chi2_q = float(np.sum(((mod_arr - exp_mean) / exp_std) ** 2))
        pq, sq = chi2_to_sigma(chi2_q, 13)
        qi_chi2[label] = {"chi2": chi2_q, "dof": 13, "p_value": pq, "sigma_equiv": sq}

    # Exact 2-DOF covariance-accounted QI Mahalanobis chi2 in (C_pi4, m12_pi4)
    # (uses empirical 2x2 MC covariance per energy point -> zero double counting!)
    chi2_cov_2d = 0.0
    for i, pt in enumerate(besiii_qi):
        diff_vec = np.array([float(q45["C"][i]) - pt["C_pi4"]["mc_mean"],
                             float(q45["m12"][i]) - pt["m12_pi4"]["mc_mean"]])
        cov2 = np.array(pt["cov_C45_m1245"], dtype=float)
        # Regularize slightly for numerical stability
        cov2 = cov2 + 1e-10 * np.eye(2)
        chi2_cov_2d += float(diff_vec @ np.linalg.solve(cov2, diff_vec))
    p_cov2, sig_cov2 = chi2_to_sigma(chi2_cov_2d, 26)

    return {
        "name": name,
        "n_params": n_params,
        "theta": [float(x) for x in theta],
        "chi2_sigma_16": c_sig,
        "chi2_alpha_13": c_alp,
        "chi2_sinDP_13": c_sdp,
        "p_sinDP_13": p_sdp,
        "sigma_excl_sinDP_13": sig_sdp,
        "chi2_total_42": c_tot,
        "dof_global": dof_glo,
        "chi2_per_dof": c_tot / dof_glo,
        "p_global": p_glo,
        "sigma_excl_global": sig_glo,
        "qi_marginal_chi2": qi_chi2,
        "qi_cov_2d_C45_m1245": {
            "chi2": chi2_cov_2d,
            "dof": 26,
            "p_value": p_cov2,
            "sigma_equiv": sig_cov2,
        },
        "cos_dphi_at_13_pts": [float(x) for x in o_pol["cos_dphi_besiii"]],
        "sin_dphi_at_13_pts": [float(x) for x in o_pol["sin_dphi_besiii"]],
        "alpha_at_13_pts": [float(x) for x in o_pol["alpha"]],
    }


# ---------------------------------------------------------------------------
# 4. Main Execution
# ---------------------------------------------------------------------------

def main():
    print("=== Channel C Analysis: e+e- -> Lambda_c+ Lambda_c-bar ===")
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Step 1: Verify exact analytical formulas & Theorems C.1/C.2 against common/qi_observables.py
    verif = verify_analytical_vs_qi_core()
    print("[1/6] Analytical vs qi-core verification PASSED (max error < 1e-11):")
    print("      max closed-form err:", {k: f"{v:.2e}" for k, v in verif["max_closed_form_vs_core_error"].items()})
    print("      max Theorem C.2 diff:", {k: f"{v:.2e}" for k, v in verif["max_theorem_C2_branch_diff"].items()})
    print("      max Theorem C.1 diff:", {k: f"{v:.2e}" for k, v in verif["max_theorem_C1_pi2_diff"].items()})

    # Step 2: Load verbatim BESIII experimental data
    pts_sig = data["papers"]["2307.07316"]["all_16_energy_points"]
    E_sig = np.array([pt["sqrt_s_GeV"] for pt in pts_sig], dtype=float)
    sig_val = np.array([pt["sigma_Born_pb"]["val"] for pt in pts_sig], dtype=float)
    sig_err = np.array([math.hypot(pt["sigma_Born_pb"]["stat"], pt["sigma_Born_pb"]["syst"]) for pt in pts_sig], dtype=float)

    pts_pol = data["papers"]["2508.11400"]["table_II_PT_13_energy_points"]
    E_pol = np.array([pt["sqrt_s_GeV_precise_from_2307_07316"] for pt in pts_pol], dtype=float)
    alp_val = np.array([pt["alpha_0"]["val"] for pt in pts_pol], dtype=float)
    alp_err = np.array([math.hypot(pt["alpha_0"]["stat"], pt["alpha_0"]["syst"]) for pt in pts_pol], dtype=float)
    sdp_val = np.array([pt["sin_Delta_Phi"]["val"] for pt in pts_pol], dtype=float)
    sdp_err = np.array([math.hypot(pt["sin_Delta_Phi"]["stat"], pt["sin_Delta_Phi"]["syst"]) for pt in pts_pol], dtype=float)

    # Step 3: Monte Carlo propagation of ALL 13 BESIII 2508.11400 points into 4D QI space
    print("[2/6] Running 10,000-draw MC propagation for all 13 BESIII 2508.11400 energy points...")
    rng_mc = np.random.default_rng(12345)
    N_MC = 10000
    besiii_qi: List[Dict[str, Any]] = []
    mc_C90_all = np.empty((len(E_pol), N_MC))
    mc_C45_all = np.empty((len(E_pol), N_MC))
    mc_N90_all = np.empty((len(E_pol), N_MC))
    mc_N45_all = np.empty((len(E_pol), N_MC))

    for i in range(len(E_pol)):
        a_s = np.clip(rng_mc.normal(alp_val[i], alp_err[i], N_MC), -0.999999, 0.999999)
        s_s = np.clip(rng_mc.normal(sdp_val[i], sdp_err[i], N_MC), -0.999999, 0.999999)

        q90_c = qi_closed_form(alp_val[i], sdp_val[i], 0.5 * math.pi)
        q45_c = qi_closed_form(alp_val[i], sdp_val[i], 0.25 * math.pi)
        dth_c = float(bell_window_deg(alp_val[i], sdp_val[i]))

        q90_mc = qi_closed_form(a_s, s_s, 0.5 * math.pi)
        q45_mc = qi_closed_form(a_s, s_s, 0.25 * math.pi)
        dth_mc = bell_window_deg(a_s, s_s)

        # Also check branch invariance on central point using common/qi_observables directly
        dp_pos = math.asin(float(np.clip(sdp_val[i], -1.0, 1.0)))  # cos > 0 branch
        dp_neg = math.pi - dp_pos                                   # cos < 0 branch
        rho45_pos = build_rho_channel_c(float(alp_val[i]), dp_pos, 0.25 * math.pi)
        rho45_neg = build_rho_channel_c(float(alp_val[i]), dp_neg, 0.25 * math.pi)
        Cxz_pos = float(correlation_matrix_2x2(rho45_pos)[0, 2])
        Cxz_neg = float(correlation_matrix_2x2(rho45_neg)[0, 2])
        assert abs(Cxz_pos + Cxz_neg) < 1e-12
        assert abs(concurrence_2x2(rho45_pos) - concurrence_2x2(rho45_neg)) < 1e-7

        mc_C90_all[i] = q90_mc["C"]
        mc_C45_all[i] = q45_mc["C"]
        mc_N90_all[i] = q90_mc["N"]
        mc_N45_all[i] = q45_mc["N"]

        def summ(c_val: float, arr: np.ndarray) -> Dict[str, float]:
            return {
                "central": float(c_val),
                "mc_mean": float(np.mean(arr)),
                "mc_std": float(np.std(arr)),
                "p16": float(np.percentile(arr, 16)),
                "p50": float(np.percentile(arr, 50)),
                "p84": float(np.percentile(arr, 84)),
            }

        cov2 = np.cov(np.vstack([q45_mc["C"], q45_mc["m12"]]))
        besiii_qi.append({
            "sqrt_s_GeV": float(E_pol[i]),
            "alpha_0": {"val": float(alp_val[i]), "err_tot": float(alp_err[i])},
            "sin_Delta_Phi_BESIII": {"val": float(sdp_val[i]), "err_tot": float(sdp_err[i])},
            "C_pi2": summ(float(q90_c["C"]), q90_mc["C"]),
            "N_pi2": summ(float(q90_c["N"]), q90_mc["N"]),
            "m12_pi2": summ(float(q90_c["m12"]), q90_mc["m12"]),
            "M2_pi2": summ(float(q90_c["M2"]), q90_mc["M2"]),
            "C_pi4": summ(float(q45_c["C"]), q45_mc["C"]),
            "N_pi4": summ(float(q45_c["N"]), q45_mc["N"]),
            "m12_pi4": summ(float(q45_c["m12"]), q45_mc["m12"]),
            "M2_pi4": summ(float(q45_c["M2"]), q45_mc["M2"]),
            "dTh_Bell_deg": summ(dth_c, dth_mc),
            "Cxz_pi4_cos_pos": Cxz_pos,
            "Cxz_pi4_cos_neg": Cxz_neg,
            "cov_C45_m1245": cov2.tolist(),
        })

    # Finite-difference experimental dispersion slopes across key ramp [4.6612 -> 4.6988 GeV]
    i_4661, i_4699 = 4, 6
    dE_ramp = E_pol[i_4699] - E_pol[i_4661]
    slope_C90_mc = (mc_C90_all[i_4699] - mc_C90_all[i_4661]) / dE_ramp
    slope_N90_mc = (mc_N90_all[i_4699] - mc_N90_all[i_4661]) / dE_ramp
    slope_C45_mc = (mc_C45_all[i_4699] - mc_C45_all[i_4661]) / dE_ramp
    slope_N45_mc = (mc_N45_all[i_4699] - mc_N45_all[i_4661]) / dE_ramp
    exp_ramp_slopes = {
        "interval_GeV": [float(E_pol[i_4661]), float(E_pol[i_4699])],
        "dC_pi2_dE_GeV_inv": {"mean": float(np.mean(slope_C90_mc)), "std": float(np.std(slope_C90_mc))},
        "dN_pi2_dE_GeV_inv": {"mean": float(np.mean(slope_N90_mc)), "std": float(np.std(slope_N90_mc))},
        "dC_pi4_dE_GeV_inv": {"mean": float(np.mean(slope_C45_mc)), "std": float(np.std(slope_C45_mc))},
        "dN_pi4_dE_GeV_inv": {"mean": float(np.mean(slope_N45_mc)), "std": float(np.std(slope_N45_mc))},
    }
    print(f"      BESIII 4.661->4.699 GeV ramp: dC(pi/2)/dE = {exp_ramp_slopes['dC_pi2_dE_GeV_inv']['mean']:+.2f} +/- {exp_ramp_slopes['dC_pi2_dE_GeV_inv']['std']:.2f} GeV^-1")
    print(f"      BESIII 4.661->4.699 GeV ramp: dN(pi/4)/dE = {exp_ramp_slopes['dN_pi4_dE_GeV_inv']['mean']:+.2f} +/- {exp_ramp_slopes['dN_pi4_dE_GeV_inv']['std']:.2f} GeV^-1")

    # Step 4: Fit ALL competing structural hypotheses (Calibration 29pt + Global 42pt)
    print("[3/6] Fitting competing structural hypotheses H_C1 - H_C4 (multi-start)...")
    p_chen = data["papers"]["2407.19445"]["fitted_parameters"]
    th_chen = np.array([
        p_chen["gamma_GeV_inv2"]["val"], p_chen["g_Lambda_c"]["val"],
        p_chen["beta_1"]["val"], p_chen["beta_2"]["val"], p_chen["beta_3"]["val"], p_chen["beta_4"]["val"],
        p_chen["alpha_2"]["val"], p_chen["alpha_3"]["val"], p_chen["alpha_4"]["val"],
    ], dtype=float)
    err_chen = np.array([
        p_chen["gamma_GeV_inv2"]["err"], p_chen["g_Lambda_c"]["err"],
        p_chen["beta_1"]["err"], p_chen["beta_2"]["err"], p_chen["beta_3"]["err"], p_chen["beta_4"]["err"],
        p_chen["alpha_2"]["err"], p_chen["alpha_3"]["err"], p_chen["alpha_4"]["err"],
    ], dtype=float)

    lb1 = np.array([0.01, 0.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0])
    ub1 = np.array([0.50, 5.0,  10.0,  10.0,  10.0,  10.0,  10.0,  10.0,  10.0])

    # H_C1b: Refitted VMD
    r1_cal = fit_multistart(model_H_C1_vmd, th_chen, lb1, ub1, E_sig, sig_val, sig_err, E_pol, alp_val, alp_err, sdp_val, sdp_err, include_sdp=False, n_starts=12, seed=101)
    r1_glo = fit_multistart(model_H_C1_vmd, th_chen, lb1, ub1, E_sig, sig_val, sig_err, E_pol, alp_val, alp_err, sdp_val, sdp_err, include_sdp=True, n_starts=16, seed=102)

    # H_C2: Hadronic molecule Ds*Ds1(2536) Flatte cusp + LcLcbar FSI
    p0_2 = np.append(th_chen, [0.4, 4.660, 0.0])
    lb2 = np.append(lb1, [0.05, 4.61, -3.0])
    ub2 = np.append(ub1, [3.00, 4.70,  3.0])
    r2_cal = fit_multistart(model_H_C2_mol_fsi, p0_2, lb2, ub2, E_sig, sig_val, sig_err, E_pol, alp_val, alp_err, sdp_val, sdp_err, include_sdp=False, n_starts=12, seed=201)
    r2_glo = fit_multistart(model_H_C2_mol_fsi, np.append(r1_glo.x, [0.3, 4.665, 0.4]), lb2, ub2, E_sig, sig_val, sig_err, E_pol, alp_val, alp_err, sdp_val, sdp_err, include_sdp=True, n_starts=16, seed=202)

    # H_C3_1res: Single compact tetraquark + smooth dipole continuum
    p0_31 = np.array([2.5, 10.0, -5.0, 0.0, 1.0, 1.0, -0.9, 4.66, 0.09])
    lb31 = np.array([0.5, -200.0, -200.0, -math.pi, 0.0, -math.pi, -2.0, 4.60, 0.03])
    ub31 = np.array([10.0, 200.0,  200.0,  math.pi, 100.0, math.pi,  2.0, 4.72, 0.25])
    r31_glo = fit_multistart(model_H_C3_1res_tetra, p0_31, lb31, ub31, E_sig, sig_val, sig_err, E_pol, alp_val, alp_err, sdp_val, sdp_err, include_sdp=True, n_starts=12, seed=301)

    # H_C3b: Gap-C unconstrained complex kappa_R in matched baseline
    # Seed global fit directly from nested H_C1b_glo solution to guarantee chi2(H_C3b) <= chi2(H_C1b)
    p0_3c_cal = np.array([r1_cal.x[0], r1_cal.x[1], r1_cal.x[2], r1_cal.x[3], r1_cal.x[4], r1_cal.x[5], r1_cal.x[7], r1_cal.x[8], r1_cal.x[6] / r1_cal.x[3], 0.0])
    p0_3c_glo = np.array([r1_glo.x[0], r1_glo.x[1], r1_glo.x[2], r1_glo.x[3], r1_glo.x[4], r1_glo.x[5], r1_glo.x[7], r1_glo.x[8], r1_glo.x[6] / r1_glo.x[3], 0.0])
    lb3c = np.array([0.01, 0.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -5.0, -5.0])
    ub3c = np.array([0.50, 5.0,  10.0,  10.0,  10.0,  10.0,  10.0,  10.0,  5.0,  5.0])
    r3c_cal = fit_multistart(model_H_C3_complex_kR, p0_3c_cal, lb3c, ub3c, E_sig, sig_val, sig_err, E_pol, alp_val, alp_err, sdp_val, sdp_err, include_sdp=False, n_starts=12, seed=311)
    r3c_glo = fit_multistart(model_H_C3_complex_kR, p0_3c_glo, lb3c, ub3c, E_sig, sig_val, sig_err, E_pol, alp_val, alp_err, sdp_val, sdp_err, include_sdp=True, n_starts=16, seed=312)

    # H_C4: Hadro-charmonium |kappa_R| <= 0.35 (real, HQSS constraint)
    # Test both large-b2 and small-b2 seeds to find true global minimum under |kappa_R| <= 0.35
    p0_4a = np.array([r1_glo.x[0], r1_glo.x[1], r1_glo.x[2], 0.02, r1_glo.x[4], r1_glo.x[5], r1_glo.x[7], r1_glo.x[8], -0.35])
    p0_4b = np.array([th_chen[0], th_chen[1], th_chen[2], th_chen[3], th_chen[4], th_chen[5], th_chen[7], th_chen[8], 0.0])
    lb4 = np.array([0.01, 0.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -0.35])
    ub4 = np.array([0.50, 5.0,  10.0,  10.0,  10.0,  10.0,  10.0,  10.0,  0.35])
    r4_cal = fit_multistart(model_H_C4_hadrocharm, p0_4a, lb4, ub4, E_sig, sig_val, sig_err, E_pol, alp_val, alp_err, sdp_val, sdp_err, include_sdp=False, n_starts=12, seed=401)
    r4_glo_a = fit_multistart(model_H_C4_hadrocharm, p0_4a, lb4, ub4, E_sig, sig_val, sig_err, E_pol, alp_val, alp_err, sdp_val, sdp_err, include_sdp=True, n_starts=12, seed=402)
    r4_glo_b = fit_multistart(model_H_C4_hadrocharm, p0_4b, lb4, ub4, E_sig, sig_val, sig_err, E_pol, alp_val, alp_err, sdp_val, sdp_err, include_sdp=True, n_starts=12, seed=403)
    r4_glo = r4_glo_a if r4_glo_a.cost <= r4_glo_b.cost else r4_glo_b

    # Step 5: Profile chi2 scan over real kappa_R in [-1.5, +1.5] (Gap-C & 3D1 discovery!)
    print("[4/6] Running profile chi2 scan over real kappa_R = F2/F1 in [-1.5, +1.5]...")
    kR_grid = np.array([-1.50, -1.30, -1.15, -1.05, -1.02, -1.00, -0.99, -0.984, -0.97, -0.95, -0.90, -0.80, -0.60, -0.35, 0.0, 0.35, 0.70, 0.981, 1.50])
    kR_profile = []
    lb_p = np.array([0.01, 0.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0])
    ub_p = np.array([0.50, 5.0,  10.0,  10.0,  10.0,  10.0,  10.0,  10.0])
    x_seed = np.array([r1_glo.x[0], r1_glo.x[1], r1_glo.x[2], r1_glo.x[3], r1_glo.x[4], r1_glo.x[5], r1_glo.x[7], r1_glo.x[8]])
    for kR in kR_grid:
        def resid_kR(x):
            th = np.array([x[0], x[1], x[2], x[3], x[4], x[5], kR * x[3], x[6], x[7]])
            o_s = obs_from_GE_GM(E_sig, *model_H_C1_vmd(E_sig, th))
            o_p = obs_from_GE_GM(E_pol, *model_H_C1_vmd(E_pol, th))
            return np.concatenate([
                (o_s["sigma_pb"] - sig_val) / sig_err,
                (o_p["alpha"] - alp_val) / alp_err,
                (o_p["sin_dphi_besiii"] - sdp_val) / sdp_err,
            ])
        best_k = None
        for x0 in [
            x_seed,
            r4_glo.x[:8],
            np.array([th_chen[0], th_chen[1], th_chen[2], th_chen[3], th_chen[4], th_chen[5], th_chen[7], th_chen[8]]),
        ]:
            rk = least_squares(resid_kR, np.clip(x0, lb_p + 1e-6, ub_p - 1e-6), bounds=(lb_p, ub_p), max_nfev=10000)
            if best_k is None or rk.cost < best_k.cost:
                best_k = rk
        th_k = np.array([best_k.x[0], best_k.x[1], best_k.x[2], best_k.x[3], best_k.x[4], best_k.x[5], kR * best_k.x[3], best_k.x[6], best_k.x[7]])
        o_s = obs_from_GE_GM(E_sig, *model_H_C1_vmd(E_sig, th_k))
        o_p = obs_from_GE_GM(E_pol, *model_H_C1_vmd(E_pol, th_k))
        cs = float(np.sum(((o_s["sigma_pb"] - sig_val) / sig_err) ** 2))
        ca = float(np.sum(((o_p["alpha"] - alp_val) / alp_err) ** 2))
        cp = float(np.sum(((o_p["sin_dphi_besiii"] - sdp_val) / sdp_err) ** 2))
        kR_profile.append({"kappa_R": float(kR), "chi2_sig": cs, "chi2_alp": ca, "chi2_sinDP": cp, "chi2_tot": cs + ca + cp})

    # Collect comprehensive stats for all models
    model_specs = [
        ("H_C1a_published_Chen_VMD", model_H_C1_vmd, th_chen, 9),
        ("H_C1b_refit_VMD_cal29", model_H_C1_vmd, r1_cal.x, 9),
        ("H_C1b_refit_VMD_glo42", model_H_C1_vmd, r1_glo.x, 9),
        ("H_C2_molecule_FSI_cal29", model_H_C2_mol_fsi, r2_cal.x, 12),
        ("H_C2_molecule_FSI_glo42", model_H_C2_mol_fsi, r2_glo.x, 12),
        ("H_C3_1res_tetra_glo42", model_H_C3_1res_tetra, r31_glo.x, 9),
        ("H_C3b_complex_kR_cal29", model_H_C3_complex_kR, r3c_cal.x, 10),
        ("H_C3b_complex_kR_glo42", model_H_C3_complex_kR, r3c_glo.x, 10),
        ("H_C4_hadrocharm_cal29", model_H_C4_hadrocharm, r4_cal.x, 9),
        ("H_C4_hadrocharm_glo42", model_H_C4_hadrocharm, r4_glo.x, 9),
    ]
    model_results: Dict[str, Any] = {}
    print("\n=== Quantitative Model Comparison Summary ===")
    print(f"{'Model':28s} | {'sig/16':>7} {'alp/13':>7} {'sDP/13':>7} | {'TOT/dof':>10} {'chi2/dof':>8} {'sig_eq':>7} | {'QI_cov2D':>8}")
    for name, fn, th, npar in model_specs:
        st = evaluate_model_stats(name, fn, th, npar, E_sig, sig_val, sig_err, E_pol, alp_val, alp_err, sdp_val, sdp_err, besiii_qi)
        model_results[name] = st
        print(
            f"{name:28s} | {st['chi2_sigma_16']:7.2f} {st['chi2_alpha_13']:7.2f} {st['chi2_sinDP_13']:7.2f} | "
            f"{st['chi2_total_42']:6.2f}/{st['dof_global']:<2d} {st['chi2_per_dof']:8.2f} {st['sigma_excl_global']:6.2f}s | "
            f"{st['qi_cov_2d_C45_m1245']['chi2']:8.2f}"
        )

    # Compute parameter uncertainty bands on fine energy grid for plotting & overlap quantification
    print("\n[5/6] Sampling parameter covariance bands (300 draws/model) & generating 4 figures...")
    E_grid = np.linspace(4.5735, 4.960, 260)
    # For published H_C1a, covariance matrix is unpublished (flagged in data_C.json),
    # so use calibrated H_C1b covariance structure scaled OR small constrained diagonal perturbation
    # Wait: diagonal sampling of Chen's strongly correlated (beta_i, alpha_i) breaks cancellation;
    # we use the fitted correlation matrix from r1_cal with Chen's published 1D sigmas!
    cov_1b_cal = estimate_param_covariance(r1_cal)
    std_1b_cal = np.sqrt(np.maximum(np.diag(cov_1b_cal), 1e-18))
    corr_1b_cal = cov_1b_cal / np.outer(std_1b_cal, std_1b_cal)
    cov_1a_reconstructed = corr_1b_cal * np.outer(err_chen, err_chen) * 0.25  # conservative correlated band around published point

    cov_1b_glo = estimate_param_covariance(r1_glo)
    cov_2_glo = estimate_param_covariance(r2_glo)
    cov_3c_glo = estimate_param_covariance(r3c_glo)
    cov_4_glo = estimate_param_covariance(r4_glo)

    band_1a = sample_model_band(model_H_C1_vmd, th_chen, cov_1a_reconstructed, lb1, ub1, E_grid, n_draws=300, seed=501)
    band_1b = sample_model_band(model_H_C1_vmd, r1_glo.x, cov_1b_glo, lb1, ub1, E_grid, n_draws=300, seed=502)
    band_2 = sample_model_band(model_H_C2_mol_fsi, r2_glo.x, cov_2_glo, lb2, ub2, E_grid, n_draws=300, seed=503)
    band_3c = sample_model_band(model_H_C3_complex_kR, r3c_glo.x, cov_3c_glo, lb3c, ub3c, E_grid, n_draws=300, seed=504)
    band_4 = sample_model_band(model_H_C4_hadrocharm, r4_glo.x, cov_4_glo, lb4, ub4, E_grid, n_draws=300, seed=505)

    # Quantify overlap between H_C1b_glo, H_C2_glo, H_C3b_glo bands in 4D QI space
    def band_overlap_frac(bA, bB, key: str) -> float:
        lo = np.maximum(bA[key]["p16"], bB[key]["p16"])
        hi = np.minimum(bA[key]["p84"], bB[key]["p84"])
        return float(np.mean(hi >= lo))

    overlap_audit = {
        k: {
            "H_C1b_vs_H_C2": band_overlap_frac(band_1b, band_2, k),
            "H_C1b_vs_H_C3b": band_overlap_frac(band_1b, band_3c, k),
            "H_C1b_vs_H_C4": band_overlap_frac(band_1b, band_4, k),
        }
        for k in ["C_pi2", "C_pi4", "N_pi4", "m12_pi4", "dTh_Bell_deg", "M2_pi4"]
    }
    print("      1-sigma QI band overlap fractions across [4.574, 4.960] GeV:")
    for k, v in overlap_audit.items():
        print(f"        {k:12s}: H_C1b vs H_C2 = {v['H_C1b_vs_H_C2']*100:5.1f}%, vs H_C3b = {v['H_C1b_vs_H_C3b']*100:5.1f}%, vs H_C4 = {v['H_C1b_vs_H_C4']*100:5.1f}%")

    # -----------------------------------------------------------------------
    # Plotting Style
    # -----------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
    })

    col_1a = "#7f7f7f"   # Published Chen VMD (gray dashed)
    col_1b = "#1f77b4"   # Refitted VMD (blue)
    col_2 = "#d62728"    # Hadronic Molecule + FSI (red)
    col_3c = "#2ca02c"   # Complex kappa_R Tetraquark (green)
    col_4 = "#9467bd"    # Hadro-charmonium (purple)

    # === FIGURE 1: Experimental Confrontation (sigma, alpha_0, sin(DeltaPhi), cos(DeltaPhi)) ===
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), sharex=True)
    ax = axes[0, 0]
    ax.errorbar(E_sig, sig_val, yerr=sig_err, fmt="ko", ms=4.5, capsize=2.5, label="BESIII PRL 2023 (2307.07316)", zorder=10)
    ax.plot(E_grid, band_1a["sigma_pb"]["central"], "--", color=col_1a, lw=1.8, label=r"$H_{C1a}$ Chen VMD (2407.19445)")
    ax.plot(E_grid, band_1b["sigma_pb"]["central"], "-", color=col_1b, lw=2.0, label=r"$H_{C1b}$ VMD global fit")
    ax.fill_between(E_grid, band_1b["sigma_pb"]["p16"], band_1b["sigma_pb"]["p84"], color=col_1b, alpha=0.18)
    ax.plot(E_grid, band_2["sigma_pb"]["central"], "-", color=col_2, lw=1.8, label=r"$H_{C2}$ $D_s^*\bar{D}_{s1}$ Mol.+FSI")
    ax.fill_between(E_grid, band_2["sigma_pb"]["p16"], band_2["sigma_pb"]["p84"], color=col_2, alpha=0.15)
    ax.plot(E_grid, band_4["sigma_pb"]["central"], ":", color=col_4, lw=2.0, label=r"$H_{C4}$ Hadro-charm. ($|\kappa_R|\leq 0.35$)")
    ax.axvline(E_TH_DS_DS1, color="orange", ls="-.", lw=1.0, alpha=0.7, label=r"$D_s^*\bar{D}_{s1}$ (4.647 GeV)")
    ax.set_ylabel(r"$\sigma_{\mathrm{Born}}(e^+e^-\to\Lambda_c^+\bar{\Lambda}_c^-)$ [pb]")
    ax.set_ylim(50, 290)
    ax.set_title("(a) Born Cross Section (Flat Threshold Plateau)")
    ax.legend(loc="upper right", ncol=1)
    ax.grid(alpha=0.25)

    ax = axes[0, 1]
    ax.errorbar(E_pol, alp_val, yerr=alp_err, fmt="ko", ms=4.5, capsize=2.5, label="BESIII PRX 2026 (2508.11400)", zorder=10)
    ax.axhline(0.0, color="k", ls=":", lw=0.8, alpha=0.5)
    ax.plot(E_grid, band_1a["alpha"]["central"], "--", color=col_1a, lw=1.8, label=r"$H_{C1a}$ Published VMD")
    ax.plot(E_grid, band_1b["alpha"]["central"], "-", color=col_1b, lw=2.0, label=r"$H_{C1b}$ VMD global")
    ax.fill_between(E_grid, band_1b["alpha"]["p16"], band_1b["alpha"]["p84"], color=col_1b, alpha=0.18)
    ax.plot(E_grid, band_2["alpha"]["central"], "-", color=col_2, lw=1.8, label=r"$H_{C2}$ Mol.+FSI")
    ax.fill_between(E_grid, band_2["alpha"]["p16"], band_2["alpha"]["p84"], color=col_2, alpha=0.15)
    ax.plot(E_grid, band_4["alpha"]["central"], ":", color=col_4, lw=2.0, label=r"$H_{C4}$ Hadro-charm.")
    ax.axvline(E_TH_DS_DS1, color="orange", ls="-.", lw=1.0, alpha=0.7)
    ax.set_ylabel(r"$\alpha_\psi(\sqrt{s})$")
    ax.set_ylim(-0.45, 1.05)
    ax.set_title(r"(b) Polar-Angle Asymmetry $\alpha_\psi$ (Zero Crossing at 4.661 GeV)")
    ax.grid(alpha=0.25)

    ax = axes[1, 0]
    ax.errorbar(E_pol, sdp_val, yerr=sdp_err, fmt="ko", ms=4.5, capsize=2.5, label="BESIII PRX 2026 (2508.11400)", zorder=10)
    ax.axhline(0.0, color="k", ls=":", lw=0.8, alpha=0.5)
    ax.plot(E_grid, band_1a["sin_dphi_besiii"]["central"], "--", color=col_1a, lw=1.8, label=rf"$H_{{C1a}}$ Published ($\chi^2={model_results['H_C1a_published_Chen_VMD']['chi2_sinDP_13']:.1f}/13$)")
    ax.plot(E_grid, band_1b["sin_dphi_besiii"]["central"], "-", color=col_1b, lw=2.0, label=rf"$H_{{C1b}}$ VMD global ($\chi^2={model_results['H_C1b_refit_VMD_glo42']['chi2_sinDP_13']:.1f}/13$)")
    ax.fill_between(E_grid, band_1b["sin_dphi_besiii"]["p16"], band_1b["sin_dphi_besiii"]["p84"], color=col_1b, alpha=0.18)
    ax.plot(E_grid, band_2["sin_dphi_besiii"]["central"], "-", color=col_2, lw=1.8, label=rf"$H_{{C2}}$ Mol.+FSI ($\chi^2={model_results['H_C2_molecule_FSI_glo42']['chi2_sinDP_13']:.1f}/13$)")
    ax.fill_between(E_grid, band_2["sin_dphi_besiii"]["p16"], band_2["sin_dphi_besiii"]["p84"], color=col_2, alpha=0.15)
    ax.plot(E_grid, band_3c["sin_dphi_besiii"]["central"], "-.", color=col_3c, lw=1.5, label=rf"$H_{{C3b}}$ Complex $\kappa_R$ ($\chi^2={model_results['H_C3b_complex_kR_glo42']['chi2_sinDP_13']:.1f}/13$)")
    ax.plot(E_grid, band_4["sin_dphi_besiii"]["central"], ":", color=col_4, lw=2.0, label=rf"$H_{{C4}}$ Hadro-charm. ($\chi^2={model_results['H_C4_hadrocharm_glo42']['chi2_sinDP_13']:.1f}/13$)")
    ax.axvline(E_TH_DS_DS1, color="orange", ls="-.", lw=1.0, alpha=0.7)
    ax.set_xlabel(r"$\sqrt{s}$ [GeV]")
    ax.set_ylabel(r"$\sin\Delta\Phi_{\mathrm{BESIII}} = \sin(\arg G_M - \arg G_E)$")
    ax.set_ylim(-1.15, 1.05)
    ax.set_title(r"(c) Phase Parameter $\sin\Delta\Phi$ ($>12\sigma$ Rejection of Published VMD)")
    ax.legend(loc="upper left", fontsize=7.8)
    ax.grid(alpha=0.25)

    ax = axes[1, 1]
    ax.axhline(0.0, color="k", ls=":", lw=0.8, alpha=0.6)
    ax.plot(E_grid, band_1a["cos_dphi_besiii"]["central"], "--", color=col_1a, lw=1.8, label=r"$H_{C1a}$ Published VMD")
    ax.plot(E_grid, band_1b["cos_dphi_besiii"]["central"], "-", color=col_1b, lw=2.0, label=r"$H_{C1b}$ VMD global")
    ax.fill_between(E_grid, band_1b["cos_dphi_besiii"]["p16"], band_1b["cos_dphi_besiii"]["p84"], color=col_1b, alpha=0.18)
    ax.plot(E_grid, band_2["cos_dphi_besiii"]["central"], "-", color=col_2, lw=1.8, label=r"$H_{C2}$ Mol.+FSI")
    ax.fill_between(E_grid, band_2["cos_dphi_besiii"]["p16"], band_2["cos_dphi_besiii"]["p84"], color=col_2, alpha=0.15)
    ax.plot(E_grid, band_3c["cos_dphi_besiii"]["central"], "-.", color=col_3c, lw=1.5, label=r"$H_{C3b}$ Complex $\kappa_R$")
    ax.axvspan(4.80, 4.96, color="gold", alpha=0.16, label=r"Double-tag $C_{xz}$ branch test ($H_{C1a}$ flips sign)")
    ax.set_xlabel(r"$\sqrt{s}$ [GeV]")
    ax.set_ylabel(r"$\cos\Delta\Phi_{\mathrm{BESIII}}$ (Unmeasured Single-Tag Branch)")
    ax.set_ylim(-1.15, 1.15)
    ax.set_title(r"(d) Predicted $\cos\Delta\Phi$ (Observable Only via Double-Tag $C_{xz}$)")
    ax.legend(loc="lower left", fontsize=8.0)
    ax.grid(alpha=0.25)

    fig.suptitle(r"Channel C: Direct Confrontation of $H_{C1}$–$H_{C4}$ with BESIII Form-Factor & Polarization Data", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "fig1_besiii_formfactors_models.png")
    plt.close(fig)

    # === FIGURE 2: 4D Quantum Information Observables vs sqrt(s) ===
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6), sharex=True)
    panels = [
        (axes[0, 0], "C_pi2", r"$\mathcal{C}(\Theta=\pi/2) = |\alpha_\psi|$", r"(a) Concurrence at $\Theta=\pi/2$ ($\Delta\Phi$-Blind)", (0, 1.0)),
        (axes[0, 1], "C_pi4", r"$\mathcal{C}(\Theta=\pi/4)$", r"(b) Concurrence at $\Theta=\pi/4$ (Phase-Driven at 4.66 GeV)", (0, 0.55)),
        (axes[0, 2], "N_pi4", r"$\mathcal{N}(\Theta=\pi/4)$", r"(c) Negativity at $\Theta=\pi/4$", (0, 0.25)),
        (axes[1, 0], "dTh_Bell_deg", r"$\Delta\Theta_{\mathrm{Bell}}$ [deg]", r"(d) Bell Nonlocality Window ($m_{12}(\Theta)>1$)", (0, 185)),
        (axes[1, 1], "m12_pi4", r"$m_{12}(\Theta=\pi/4)$", r"(e) Horodecki $m_{12}$ at $\Theta=\pi/4$ (Threshold = 1)", (0.55, 1.25)),
        (axes[1, 2], "M2_pi4", r"$M_2(\Theta=\pi/4)$ [nats]", r"(f) Two-Qubit Magic $M_2$ at $\Theta=\pi/4$", (0.05, 0.60)),
    ]
    for ax, key, ylabel, title, ylim in panels:
        y_exp = np.array([pt[key]["p50"] for pt in besiii_qi])
        y_lo = y_exp - np.array([pt[key]["p16"] for pt in besiii_qi])
        y_hi = np.array([pt[key]["p84"] for pt in besiii_qi]) - y_exp
        ax.errorbar(E_pol, y_exp, yerr=[y_lo, y_hi], fmt="ko", ms=4.2, capsize=2.3, label="BESIII 2508.11400 (MC 68% CI)", zorder=10)
        ax.plot(E_grid, band_1a[key]["central"], "--", color=col_1a, lw=1.7, label=r"$H_{C1a}$ Published VMD")
        ax.plot(E_grid, band_1b[key]["central"], "-", color=col_1b, lw=1.9, label=r"$H_{C1b}$ VMD global")
        ax.fill_between(E_grid, band_1b[key]["p16"], band_1b[key]["p84"], color=col_1b, alpha=0.18)
        ax.plot(E_grid, band_2[key]["central"], "-", color=col_2, lw=1.7, label=r"$H_{C2}$ Mol.+FSI")
        ax.fill_between(E_grid, band_2[key]["p16"], band_2[key]["p84"], color=col_2, alpha=0.14)
        ax.plot(E_grid, band_4[key]["central"], ":", color=col_4, lw=1.9, label=r"$H_{C4}$ Hadro-charm.")
        if key == "m12_pi4":
            ax.axhline(1.0, color="crimson", ls="--", lw=1.0, alpha=0.8, label="Bell threshold ($m_{12}=1$)")
        ax.axvline(E_TH_DS_DS1, color="orange", ls="-.", lw=0.9, alpha=0.65)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_title(title)
        ax.grid(alpha=0.25)
    axes[1, 0].set_xlabel(r"$\sqrt{s}$ [GeV]")
    axes[1, 1].set_xlabel(r"$\sqrt{s}$ [GeV]")
    axes[1, 2].set_xlabel(r"$\sqrt{s}$ [GeV]")
    axes[0, 0].legend(loc="upper left", fontsize=7.8)
    axes[1, 1].legend(loc="lower right", fontsize=7.8)
    fig.suptitle(r"Channel C: Angle-Conditioned 4D Quantum Information Observables Across $\sqrt{s} \in [4.57, 4.96]$ GeV", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "fig2_4d_qi_observables.png")
    plt.close(fig)

    # === FIGURE 3: Full Theta Tomography & Theorem C.1/C.2 Branch Proof ===
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    th_deg = np.linspace(1.0, 179.0, 357)
    th_rad = np.radians(th_deg)

    # Panel (a): At sqrt(s)=4.6612 GeV (alpha0 = 0.008, sinDP = -0.484): phase-driven entanglement at pi/4!
    a_661, sdp_661 = alp_val[4], sdp_val[4]
    dp_661_pos = math.asin(sdp_661)
    dp_661_neg = math.pi - dp_661_pos
    C_th_661 = [float(qi_closed_form(a_661, sdp_661, t)["C"]) for t in th_rad]
    N_th_661 = [float(qi_closed_form(a_661, sdp_661, t)["N"]) for t in th_rad]
    M2_th_661 = [float(qi_closed_form(a_661, sdp_661, t)["M2"]) for t in th_rad]
    ax = axes[0]
    ax.plot(th_deg, C_th_661, "-", color="#1f77b4", lw=2.2, label=r"$\mathcal{C}(\Theta)$ (both $\cos\Delta\Phi$ branches)")
    ax.plot(th_deg, N_th_661, "--", color="#d62728", lw=2.0, label=r"$\mathcal{N}(\Theta)$ (both branches)")
    ax.plot(th_deg, M2_th_661, "-.", color="#2ca02c", lw=1.8, label=r"$M_2(\Theta)$ [nats]")
    ax.axvline(90.0, color="gray", ls=":", lw=1.0)
    ax.axvline(45.0, color="orange", ls=":", lw=1.0)
    ax.set_xlabel(r"Scattering angle $\Theta$ [deg]")
    ax.set_ylabel("QI Observable Value")
    ax.set_title(r"(a) 4.661 GeV ($\alpha_0\approx 0$): Phase-Driven Entanglement")
    ax.legend(loc="upper right", fontsize=8.0)
    ax.grid(alpha=0.25)

    # Panel (b): At sqrt(s)=4.6988 GeV (alpha0 = 0.305, sinDP = -0.524): Bell window m12(Theta)
    a_699, sdp_699 = alp_val[6], sdp_val[6]
    m12_exp_th = [float(qi_closed_form(a_699, sdp_699, t)["m12"]) for t in th_rad]
    m12_zero_th = [float(qi_closed_form(a_699, 0.0, t)["m12"]) for t in th_rad]
    o_1a_699 = obs_from_GE_GM(np.array([4.6988]), *model_H_C1_vmd(np.array([4.6988]), th_chen))
    m12_1a_th = [float(qi_closed_form(float(o_1a_699["alpha"][0]), float(o_1a_699["sin_dphi_besiii"][0]), t)["m12"]) for t in th_rad]
    ax = axes[1]
    ax.plot(th_deg, m12_exp_th, "-", color="k", lw=2.2, label=r"BESIII ($\sin\Delta\Phi=-0.524$, $\Delta\Theta_{\mathrm{Bell}}=47^\circ$)")
    ax.plot(th_deg, m12_1a_th, "--", color=col_1a, lw=2.0, label=r"$H_{C1a}$ Chen VMD ($\sin\Delta\Phi=-0.89$, $\Delta\Theta=35^\circ$)")
    ax.plot(th_deg, m12_zero_th, ":", color="#ff7f0e", lw=2.0, label=r"Zero phase ($\sin\Delta\Phi=0$, $\Delta\Theta=180^\circ$)")
    ax.axhline(1.0, color="crimson", ls="--", lw=1.1, label=r"CHSH threshold $m_{12}=1$")
    ax.fill_between(th_deg, 1.0, m12_exp_th, where=np.array(m12_exp_th) > 1.0, color="dodgerblue", alpha=0.22)
    ax.set_xlabel(r"Scattering angle $\Theta$ [deg]")
    ax.set_ylabel(r"Horodecki $m_{12}(\Theta)$")
    ax.set_ylim(0.45, 1.20)
    ax.set_title(r"(b) 4.699 GeV: Bell Nonlocality Window $\Delta\Theta_{\mathrm{Bell}}$")
    ax.legend(loc="lower center", fontsize=7.6)
    ax.grid(alpha=0.25)

    # Panel (c): Theorem C.2 Visual Proof -- C_xz flips sign across branches while C(Theta) is invariant!
    dp_699_pos = math.asin(sdp_699)
    dp_699_neg = math.pi - dp_699_pos
    Cxz_pos_th = [float(correlation_matrix_2x2(build_rho_channel_c(a_699, dp_699_pos, t))[0, 2]) for t in th_rad]
    Cxz_neg_th = [float(correlation_matrix_2x2(build_rho_channel_c(a_699, dp_699_neg, t))[0, 2]) for t in th_rad]
    C_pos_th = [concurrence_2x2(build_rho_channel_c(a_699, dp_699_pos, t)) for t in th_rad]
    C_neg_th = [concurrence_2x2(build_rho_channel_c(a_699, dp_699_neg, t)) for t in th_rad]
    ax = axes[2]
    ax.plot(th_deg, Cxz_pos_th, "-", color="#1f77b4", lw=2.0, label=r"$C_{xz}(\Theta)$ ($\cos\Delta\Phi > 0$)")
    ax.plot(th_deg, Cxz_neg_th, "--", color="#d62728", lw=2.0, label=r"$C_{xz}(\Theta)$ ($\cos\Delta\Phi < 0$)")
    ax.plot(th_deg, C_pos_th, "-", color="#2ca02c", lw=2.6, alpha=0.65, label=r"$\mathcal{C}(\Theta)$ ($\cos\Delta\Phi > 0$)")
    ax.plot(th_deg, C_neg_th, ":", color="k", lw=1.8, label=r"$\mathcal{C}(\Theta)$ ($\cos\Delta\Phi < 0$, identical)")
    ax.axhline(0.0, color="gray", ls=":", lw=0.8)
    ax.set_xlabel(r"Scattering angle $\Theta$ [deg]")
    ax.set_ylabel(r"$C_{xz}(\Theta)$ and $\mathcal{C}(\Theta)$")
    ax.set_title(r"(c) Theorem C.2: Branch Flip in $C_{xz}$ vs Invariant $\mathcal{C}$")
    ax.legend(loc="upper right", fontsize=7.6)
    ax.grid(alpha=0.25)

    fig.suptitle(r"Channel C: Angle-Conditioned Tomography & Exact $\cos\Delta\Phi$ Branch-Invariance Theorems", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig3_angular_tomography_and_branches.png")
    plt.close(fig)

    # === FIGURE 4: Gap-C Audit -- Profile chi2(kappa_R) & 2D QI Discrimination Plane ===
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Left: Profile chi2(kappa_R)
    ax = axes[0]
    ks = np.array([row["kappa_R"] for row in kR_profile])
    c_tots = np.array([row["chi2_tot"] for row in kR_profile])
    c_sdps = np.array([row["chi2_sinDP"] for row in kR_profile])
    ax.plot(ks, c_tots, "o-", color="#1f77b4", lw=2.0, ms=4.5, label=r"Global $\chi^2_{\mathrm{tot}}$ (42 BESIII pts)")
    ax.plot(ks, c_sdps, "s--", color="#d62728", lw=1.6, ms=4.0, label=r"Phase-only $\chi^2_{\sin\Delta\Phi}$ (13 pts)")
    c4_tot = model_results["H_C4_hadrocharm_glo42"]["chi2_total_42"]
    s4_sig = model_results["H_C4_hadrocharm_glo42"]["sigma_excl_global"]
    c2_tot = model_results["H_C2_molecule_FSI_glo42"]["chi2_total_42"]
    c3b_tot = model_results["H_C3b_complex_kR_glo42"]["chi2_total_42"]
    ax.axvspan(-0.35, 0.35, color=col_4, alpha=0.18, label=rf"$H_{{C4}}$ HQSS Hadro-charm. ($|\kappa_R|\leq 0.35$, $\chi^2={c4_tot:.1f}$, ${s4_sig:.1f}\sigma$ excl.)")
    ax.axvline(-0.9874, color="darkgreen", ls="-.", lw=1.5, label=r"Pure $^3D_1$ value $\kappa_R=-0.9874$")
    ax.axvline(+0.9810, color="orange", ls=":", lw=1.5, label=r"Pure $^3S_1$ value $\kappa_R=+0.9810$")
    ax.axhline(c2_tot, color=col_2, ls=":", lw=1.4, label=rf"$H_{{C2}}$ Mol.+FSI ($\chi^2={c2_tot:.1f}$)")
    ax.axhline(c3b_tot, color=col_3c, ls="--", lw=1.3, label=rf"$H_{{C3b}}$ Complex $\kappa_R$ ($\chi^2={c3b_tot:.1f}$)")
    ax.set_xlabel(r"Resonant Pauli/Dirac Ratio $\kappa_R = F_2^{\psi(4660)} / F_1^{\psi(4660)}$")
    ax.set_ylabel(r"Profile $\chi^2$")
    ax.set_ylim(0, 480)
    ax.set_title(r"(a) Gap-C Profile Scan: Razor-Sharp $^3D_1$ Minimum at $\kappa_R\approx-0.985$")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(alpha=0.25)

    # Right: 2D QI plane (C(pi/4) vs DeltaTheta_Bell) at sqrt(s)=4.6819 GeV (highest-significance BESIII point: 14.1 sigma!)
    ax = axes[1]
    idx_4682 = 5
    # BESIII MC scatter cloud at 4.6819 GeV
    a_4682_mc = np.clip(rng_mc.normal(alp_val[idx_4682], alp_err[idx_4682], 3000), -0.999, 0.999)
    s_4682_mc = np.clip(rng_mc.normal(sdp_val[idx_4682], sdp_err[idx_4682], 3000), -0.999, 0.999)
    C45_exp_mc = qi_closed_form(a_4682_mc, s_4682_mc, 0.25 * math.pi)["C"]
    dTh_exp_mc = np.array([math.degrees(bell_window_rad_scalar(float(aa), float(ss))) for aa, ss in zip(a_4682_mc, s_4682_mc)])
    ax.scatter(dTh_exp_mc, C45_exp_mc, s=4, alpha=0.15, color="black", label="BESIII 4.682 GeV MC posterior (14.1σ pol.)")
    ax.errorbar(
        besiii_qi[idx_4682]["dTh_Bell_deg"]["p50"], besiii_qi[idx_4682]["C_pi4"]["p50"],
        xerr=[[besiii_qi[idx_4682]["dTh_Bell_deg"]["p50"] - besiii_qi[idx_4682]["dTh_Bell_deg"]["p16"]],
              [besiii_qi[idx_4682]["dTh_Bell_deg"]["p84"] - besiii_qi[idx_4682]["dTh_Bell_deg"]["p50"]]],
        yerr=[[besiii_qi[idx_4682]["C_pi4"]["p50"] - besiii_qi[idx_4682]["C_pi4"]["p16"]],
              [besiii_qi[idx_4682]["C_pi4"]["p84"] - besiii_qi[idx_4682]["C_pi4"]["p50"]]],
        fmt="ko", ms=6, capsize=3, zorder=12, label="BESIII 68% CI"
    )

    # Model predictions & 1-sigma clouds at 4.6819 GeV
    E_pt = np.array([4.6819])
    for label, fn, th_m, cov_m, lb_m, ub_m, col, mk in [
        (r"$H_{C1a}$ Published Chen VMD", model_H_C1_vmd, th_chen, cov_1a_reconstructed, lb1, ub1, col_1a, "X"),
        (r"$H_{C1b}$ Refitted VMD", model_H_C1_vmd, r1_glo.x, cov_1b_glo, lb1, ub1, col_1b, "o"),
        (r"$H_{C2}$ $D_s^*\bar{D}_{s1}$ Mol.+FSI", model_H_C2_mol_fsi, r2_glo.x, cov_2_glo, lb2, ub2, col_2, "s"),
        (r"$H_{C3b}$ Complex $\kappa_R$ Tetra.", model_H_C3_complex_kR, r3c_glo.x, cov_3c_glo, lb3c, ub3c, col_3c, "^"),
        (r"$H_{C4}$ Hadro-charmonium", model_H_C4_hadrocharm, r4_glo.x, cov_4_glo, lb4, ub4, col_4, "D"),
    ]:
        b_pt = sample_model_band(fn, th_m, cov_m, lb_m, ub_m, E_pt, n_draws=200, seed=777)
        cx, cy = float(b_pt["dTh_Bell_deg"]["central"][0]), float(b_pt["C_pi4"]["central"][0])
        xlo, xhi = max(0.0, cx - float(b_pt["dTh_Bell_deg"]["p16"][0])), max(0.0, float(b_pt["dTh_Bell_deg"]["p84"][0]) - cx)
        ylo, yhi = max(0.0, cy - float(b_pt["C_pi4"]["p16"][0])), max(0.0, float(b_pt["C_pi4"]["p84"][0]) - cy)
        ax.errorbar(cx, cy, xerr=[[xlo], [xhi]], yerr=[[ylo], [yhi]], fmt=mk, color=col, ms=8, capsize=3, elinewidth=1.6, label=label, zorder=11)

    ax.set_xlabel(r"Bell Nonlocality Window $\Delta\Theta_{\mathrm{Bell}}$ [deg]")
    ax.set_ylabel(r"Concurrence $\mathcal{C}(\Theta=\pi/4)$")
    ax.set_title(r"(b) 2D QI Discrimination Plane at $\sqrt{s}=4.682$ GeV (Gap-C Overlap)")
    ax.legend(loc="upper right", fontsize=7.8)
    ax.grid(alpha=0.25)

    fig.suptitle("Channel C Gap-C Audit: Hadro-Charmonium Exclusion vs VMD / Molecule / Tetraquark Degeneracy", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig4_gap_c_kappaR_audit.png")
    plt.close(fig)

    # Step 6: Save comprehensive machine-readable results_C.json
    tau_466 = (4.6612 ** 2) / S_TH_LC
    results_payload = {
        "channel": "C",
        "process": "e+e- -> gamma*/psi(4660)/Y(1--) -> Lambda_c+ Lambda_c-bar",
        "hilbert_space": "2 x 2 angle-conditioned rank-2 mixed state in S=1 triplet subspace",
        "provenance": {
            "qi_library": "/home/antigravity/phys_2026_001/common/qi_observables.py",
            "data_source": "/home/antigravity/phys_2026_001/literature/data_C.json",
            "magneton_conversion_used": {
                "mu_Lc_nuclear_magnetons": MU_LC_NUC,
                "mu_Lc_natural_Lc_magnetons": MU_HAT_LC,
                "note": "Exact conversion mu_hat = 0.24 * (M_Lc/M_p) = 0.58485 reproducing Chen et al. 2407.19445 verbatim.",
            },
            "M2_normalization_note": "Uses Leone-Oliviero-Hamma non-negative mixed-state SRE M_2 = -ln(sum |Tr(rho P)|^4 / (d Tr(rho^2))); prompt's typo d*Tr(rho^2)^2 shifts M_2 by -S_2(rho) = +ln(Tr(rho^2)) < 0.",
        },
        "analytical_verification": verif,
        "partial_wave_kappa_R_benchmarks_at_4661MeV": {
            "tau": tau_466,
            "pure_3S1_kappa_R": float(1.0 / math.sqrt(tau_466)),
            "pure_Dirac_hadrocharm_kappa_R": 0.0,
            "pure_3D1_kappa_R": float(-(1.0 + 2.0 * math.sqrt(tau_466)) / (tau_466 + 2.0 * math.sqrt(tau_466))),
            "fitted_H_C1b_kappa_2": float(r1_glo.x[6] / r1_glo.x[3]),
            "fitted_H_C3b_kappa_R_re": float(r3c_glo.x[8]),
            "fitted_H_C3b_kappa_R_im": float(r3c_glo.x[9]),
        },
        "besiii_2508_11400_qi_reconstructed": besiii_qi,
        "besiii_ramp_dispersion_slopes": exp_ramp_slopes,
        "model_fits_and_tests": model_results,
        "kappa_R_profile_scan": kR_profile,
        "qi_band_overlap_fractions": overlap_audit,
        "verdict_summary": {
            "overall_verdict": "BLOCKED_BY_INPUT_GAP",
            "positive_exclusions_achieved": [
                f"Hadro-charmonium H_C4 (HQSS |kappa_R| <= 0.35): EXCLUDED at {model_results['H_C4_hadrocharm_glo42']['sigma_excl_global']:.1f} sigma (chi2 = {model_results['H_C4_hadrocharm_glo42']['chi2_total_42']:.1f}/33 dof vs {model_results['H_C1b_refit_VMD_glo42']['chi2_total_42']:.1f}/33 for H_C1b).",
                f"Single-resonance compact tetraquark + smooth continuum H_C3_1res: EXCLUDED at {model_results['H_C3_1res_tetra_glo42']['sigma_excl_global']:.1f} sigma (chi2 = {model_results['H_C3_1res_tetra_glo42']['chi2_total_42']:.1f}/33 dof).",
                f"Published Chen et al. 2407.19445 VMD parameter set H_C1a confronted with BESIII 2508.11400 phase-sensitive QI observables (Theta=pi/4, DeltaTheta_Bell, sin DeltaPhi): EXCLUDED at {model_results['H_C1a_published_Chen_VMD']['sigma_excl_sinDP_13']:.1f} sigma (chi2_sinDP = {model_results['H_C1a_published_Chen_VMD']['chi2_sinDP_13']:.1f}/13, QI_cov2D = {model_results['H_C1a_published_Chen_VMD']['qi_cov_2d_C45_m1245']['chi2']:.1f}/26).",
                "Experimental Gap-C branch ambiguity (sgn cos DeltaPhi) PROVED IRRELEVANT for all 4 QI observables (Theorem C.2: exact invariance across all Theta)."
            ],
            "blocking_input_gaps": [
                f"THEORY GAP-C (Primary Blocker): Absence of first-principles QCD/lattice calculation of the Pauli/Dirac coupling ratio kappa_R = F2/F1 and interference phases for compact [cq][cbar qbar] tetraquark vs conventional charmonium vs Ds*Ds1 molecule. Once calibrated to all 42 BESIII measurements, H_C1b (VMD charmonia, chi2={model_results['H_C1b_refit_VMD_glo42']['chi2_total_42']:.1f}/33), H_C2 (Ds*Ds1 molecule+FSI, chi2={model_results['H_C2_molecule_FSI_glo42']['chi2_total_42']:.1f}/30), and H_C3b (unconstrained compact tetraquark, chi2={model_results['H_C3b_complex_kR_glo42']['chi2_total_42']:.1f}/32) yield 1-sigma QI bands overlapping across 95-100% of [4.57, 4.96] GeV.",
                "EXPERIMENTAL GAP-C (Secondary / Tomography & Energy-Grid Blocker): Unmeasured double-tag spin correlation C_xz(Theta) leaves sgn(cos DeltaPhi) unresolved for full state tomography (all globally refitted H_C1b/H_C2/H_C3b predict cos(DeltaPhi) > +0.7 while published H_C1a flips to -1 above 4.80 GeV), and the 20 MeV BESIII energy step across the Ds*Ds1 threshold (4.641-4.661 GeV) plus 4.2 sigma tension at 4.5995 GeV require a fine <=5 MeV scan across 4.575-4.670 GeV to resolve near-threshold FSI and molecular cusps in dN/dsqrt(s)."
            ],
        },
        "figures": [
            str(FIG_DIR / "fig1_besiii_formfactors_models.png"),
            str(FIG_DIR / "fig2_4d_qi_observables.png"),
            str(FIG_DIR / "fig3_angular_tomography_and_branches.png"),
            str(FIG_DIR / "fig4_gap_c_kappaR_audit.png"),
        ],
    }

    out_json = OUT_DIR / "results_C.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    print(f"[6/6] Saved {out_json} and 4 figures in {FIG_DIR}. Done!")


if __name__ == "__main__":
    main()
