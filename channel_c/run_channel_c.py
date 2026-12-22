#!/usr/bin/env python3
"""Channel C: Angle-Conditioned 2x2 Spin Tomography & Structural Discrimination
for e+e- -> gamma* / psi(4660) / Y(1--) -> Lambda_c+ Lambda_c-bar.

Uses:
  - common/qi_observables.py (shared verified QI core)
  - literature/data_C.json (tabulated BESIII measurements and VMD constants)

Produces:
  - channel_c/results_C.json
  - channel_c/figures/fig1_besiii_formfactors_models.png
  - channel_c/figures/fig2_4d_qi_observables.png
  - channel_c/figures/fig3_angular_tomography_and_branches.png
  - channel_c/figures/fig4_gap_c_kappaR_audit.png
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Tuple

import numpy as np
from scipy.optimize import least_squares

# Ensure repo root is importable
ROOT = Path(__file__).resolve().parent.parent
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


# ---------------------------------------------------------------------------
# 1. Exact Angle-Conditioned 2x2 Density Matrix & Closed-Form QI Formulas
# ---------------------------------------------------------------------------

def _unit_interval(value, name):
    value = np.asarray(value, dtype=float)
    if not np.all(np.isfinite(value) & (np.abs(value) <= 1.0)):
        raise ValueError(f"{name} must be finite and in [-1, 1]")
    return value


def _angular_factors(a, theta: float):
    """Stable x=sin²(theta)/I0, y=(1+a)cos²(theta)/I0 and interference."""
    if not 0.0 <= theta <= math.pi:
        raise ValueError("theta must be in [0, pi]")
    s = 0.0 if theta == math.pi else math.sin(theta)
    c = 0.0 if theta == math.pi / 2 else math.cos(theta)
    u, v = s * s, (1.0 + a) * c * c
    if np.any(u + v == 0):
        raise ValueError("zero angular rate: no conditional state at alpha=-1 and theta=0 or pi")
    x, y = u / (u + v), v / (u + v)
    interference = math.copysign(1.0, c) * np.sqrt((1.0 - a) * x * y)
    return x, y, interference


def build_rho_channel_c(alpha: float, dphi: float, theta: float) -> np.ndarray:
    """Normalized state on common axes, z=p_Lc, y along p_Lc x p_e-, dphi=arg(GE/GM)."""
    a = float(_unit_interval(alpha, "alpha"))
    if not math.isfinite(dphi):
        raise ValueError("dphi must be finite")
    x, y, interference = _angular_factors(a, theta)
    Py = interference * math.sin(dphi)
    Cxx, Cyy, Czz = x, -a * x, y + a * x
    Cxz = interference * math.cos(dphi)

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
    a = _unit_interval(alpha, "alpha")
    sdp = _unit_interval(sin_dphi, "sin_dphi")
    x, y, interference = _angular_factors(a, theta)
    Cxx, Cyy, Czz = x, -a * x, y + a * x
    Py2 = (interference * sdp) ** 2
    Cxz2 = interference ** 2 * (1.0 - sdp ** 2)

    # disc/2 is the second Wootters root. Use a sum of squares and
    # rationalize the small differences at separability (D = K / (4 I0²)).
    trM = 1.0 + a * x
    disc = np.sqrt((Cxx - Czz) ** 2 + 4.0 * Cxz2)
    D = a * x + Py2
    conc = 2.0 * np.abs(D) / (trM + disc)
    b = np.where(D >= 0, 1.0 - a * x, trM)
    neg = np.abs(D) / (np.sqrt(b * b + 4.0 * np.abs(D)) + b)

    e1_sq = (0.5 * (trM + disc)) ** 2
    e2_sq = (0.5 * (trM - disc)) ** 2
    m12 = e1_sq + np.maximum(e2_sq, Cyy ** 2)

    # Pauli fourth moment normalized by d * Tr(rho²), in the specified axes.
    sum2 = 1.0 + 2.0 * Py2 + Cxx ** 2 + Cyy ** 2 + Czz ** 2 + 2.0 * Cxz2
    sum4 = 1.0 + 2.0 * (Py2 ** 2) + Cxx ** 4 + Cyy ** 4 + Czz ** 4 + 2.0 * (Cxz2 ** 2)
    M2 = np.maximum(0.0, -np.log(sum4 / sum2))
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


def _bell_window_rad(alpha, sin_dphi):
    """Width of the open CHSH-violating interval, not a measured CHSH signal."""
    a, sp = np.broadcast_arrays(_unit_interval(alpha, "alpha"),
                                np.abs(_unit_interval(sin_dphi, "sin_dphi")))
    scale = np.sqrt((1.0 - a) * (1.0 + a)) * sp
    # For a>0 the half-width is explicit. Include a=0 (no violation),
    # pure endpoints |a|=1 and sp=0 (full width if a!=0) exactly.
    half = np.arctan2(np.abs(a), math.sqrt(2.0) * scale)
    neg = (a < 0.0) & (scale > 0.0)
    if np.any(neg):
        # a=-b<0: at the boundary tan(half)=b*z/scale, z²=h(t),
        # t=b/(1+(1-b)tan²(half)). h increases with t, t decreases
        # with z. Bracket z, avoiding cancellation in m12-1 near 0 or pi/2.
        b = -a[neg]
        v = np.sqrt(1.0 + b) * sp[neg]
        lo, hi = np.full_like(b, math.sqrt(0.5)), np.ones_like(b)
        for _ in range(52):
            z = 0.5 * (lo + hi)
            t = b * (v / np.hypot(v, b * z)) ** 2
            w = np.sqrt((1.0 - t) * (1.0 + t))
            below = z * z < (t + w) / (1.0 + w)
            lo, hi = np.where(below, z, lo), np.where(below, hi, z)
        half = np.array(half, copy=True)
        half[neg] = np.arctan2(b * (0.5 * (lo + hi)), scale[neg])
    return 2.0 * np.where(a == 0.0, 0.0, half)


def bell_window_rad_scalar(alpha: float, sin_dphi: float) -> float:
    return float(_bell_window_rad(alpha, sin_dphi))


def bell_window_deg(alpha: np.ndarray | float, sin_dphi: np.ndarray | float) -> np.ndarray | float:
    return np.degrees(_bell_window_rad(alpha, sin_dphi))


def _record_error(errors, key, value):
    # Explicit checks survive python -O. max(old, NaN) would mask NaNs.
    if not math.isfinite(value) or value >= 1e-11:
        raise ArithmeticError(f"QI mismatch on {key}: {value}")
    errors[key] = max(errors[key], float(value))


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
        validate_rho(rho, atol=1e-12)

        # Direct common/qi_observables calls
        N_core = negativity(rho, (2, 2))
        C_core = concurrence_2x2(rho)
        m12_core = horodecki_m12(rho)
        M2_core = stabilizer_renyi_entropy_M2(rho, (2, 2))
        pur_core = purity(rho)

        # Closed-form comparison
        cf = qi_closed_form(a, math.sin(dp), th)
        _record_error(max_errs, "N", abs(N_core - float(cf["N"])))
        _record_error(max_errs, "C", abs(C_core - float(cf["C"])))
        _record_error(max_errs, "m12", abs(m12_core - float(cf["m12"])))
        _record_error(max_errs, "M2", abs(M2_core - float(cf["M2"])))
        _record_error(max_errs, "purity", abs(pur_core - float(cf["purity"])))

        # Theorem C.2: Branch equivalence DeltaPhi <-> pi - DeltaPhi
        rho_br = build_rho_channel_c(a, math.pi - dp, th)
        _record_error(max_branch_diff, "rho_antiunitary", float(np.max(np.abs(rho_br - sxx @ rho.T @ sxx))))
        _record_error(max_branch_diff, "N", abs(N_core - negativity(rho_br, (2, 2))))
        _record_error(max_branch_diff, "C", abs(C_core - concurrence_2x2(rho_br)))
        _record_error(max_branch_diff, "m12", abs(m12_core - horodecki_m12(rho_br)))
        _record_error(max_branch_diff, "M2", abs(M2_core - stabilizer_renyi_entropy_M2(rho_br, (2, 2))))
        width_diff = bell_window_rad_scalar(a, math.sin(dp)) - bell_window_rad_scalar(a, math.sin(math.pi - dp))
        _record_error(max_branch_diff, "dTh_Bell", abs(width_diff))

        # Theorem C.1: Theta = pi/2 complete blindness to DeltaPhi
        rho_90_1 = build_rho_channel_c(a, dp, 0.5 * math.pi)
        rho_90_2 = build_rho_channel_c(a, dp + 1.234, 0.5 * math.pi)
        _record_error(max_pi2_dphi_diff, "rho", float(np.max(np.abs(rho_90_1 - rho_90_2))))
        _record_error(max_pi2_dphi_diff, "N", abs(negativity(rho_90_1, (2, 2)) - abs(a) / 2.0))
        _record_error(max_pi2_dphi_diff, "C", abs(concurrence_2x2(rho_90_1) - abs(a)))
        _record_error(max_pi2_dphi_diff, "m12", abs(horodecki_m12(rho_90_1) - (1.0 + a * a)))
        expected_m2 = math.log((1.0 + a * a) / (1.0 + a ** 4))
        _record_error(max_pi2_dphi_diff, "M2", abs(stabilizer_renyi_entropy_M2(rho_90_1, (2, 2)) - expected_m2))

    # Uniform angular acceptance, with the physical production weight.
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
    for name in ("Cxz_avg", "Py_avg", "C_avg", "N_avg"):
        if not abs(avg_check[name]) < 1e-12:
            raise ArithmeticError(f"Uniform angular average failed: {name}={avg_check[name]}")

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

def _moduli_observables(sqrt_s, GE, GM):
    """Cross section and alpha only. No phases enter the 29-component fit."""
    if np.any(sqrt_s < 2.0 * M_LC):
        raise ValueError("sqrt(s) is below the pair threshold")
    s = sqrt_s ** 2
    tau = s / S_TH_LC
    beta = np.sqrt(1.0 - S_TH_LC / s)
    beta_y = 2.0 * np.pi * ALPHA_EM * M_LC / sqrt_s
    y = np.divide(beta_y, beta, out=np.full_like(beta, np.inf), where=beta != 0)
    beta_C = beta_y / (-np.expm1(-y))  # finite threshold limit pi*alpha_EM
    gm2, ge2 = np.abs(GM) ** 2, np.abs(GE) ** 2
    if np.any((gm2 + ge2) == 0):
        raise ValueError("alpha undefined when both form factors vanish")
    sigma_pb = HBARC2_PB * (4.0 * np.pi * ALPHA_EM ** 2 * beta_C / (3.0 * s)) * (
        gm2 + ge2 / (2.0 * tau)
    )
    return sigma_pb, (tau * gm2 - ge2) / (tau * gm2 + ge2)


def obs_from_GE_GM(sqrt_s: np.ndarray, GE: np.ndarray, GM: np.ndarray) -> Dict[str, np.ndarray]:
    """Convert complex Sachs form factors (G_E, G_M) to physical observables.
    Note BESIII 2508.11400 sign convention: DeltaPhi_BESIII = arg(G_M) - arg(G_E).
    """
    sigma_pb, alpha_psi = _moduli_observables(sqrt_s, GE, GM)
    if np.any(GE == 0) or np.any(GM == 0):
        raise ValueError("relative phase undefined for a vanishing form factor")
    R = np.abs(GE) / np.abs(GM)
    dphi_besiii = np.angle(GM * np.conj(GE))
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


def _molecule_amplitudes(sqrt_s: np.ndarray, th: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Eleven coefficients entering |GE| and |GM|; no inference about the FSI phase."""
    gamma, g_Lc, b1, b2, b3, b4, a2, a3, a4, g_Ds_sq, M_mol = th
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
    return F1 + tau * F2, F1 + F2


def model_H_C2_mol_fsi(sqrt_s: np.ndarray, th: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """H_C2: Flatte amplitude and a phase multiplying GE only (12 parameters)."""
    GE, GM = _molecule_amplitudes(sqrt_s, th[:-1])
    beta = np.sqrt(np.maximum(0.0, 1.0 - S_TH_LC / sqrt_s ** 2))
    return GE * np.exp(1j * th[-1] * beta), GM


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
    """H_C3b (Gap-C Audit): Compact tetraquark vertex with bounded complex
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
    """H_C4: Hadro-charmonium f0(980) psi(2S) core benchmark assuming
    |kappa_R| <= 0.35 (real) on the 4.66 GeV resonance in the matched baseline.
    """
    gamma, g_Lc, b1, b2, b3, b4, a3, a4, kR = th
    return model_H_C3_complex_kR(sqrt_s, np.array([gamma, g_Lc, b1, b2, b3, b4, a3, a4, kR, 0.0]))


# ---------------------------------------------------------------------------
# 3. Raw-data fits. Derived QI distances are diagnostics, not extra data.
# ---------------------------------------------------------------------------

class Measurements(NamedTuple):
    E_sig: np.ndarray
    sig_val: np.ndarray
    sig_err: np.ndarray
    E_pol: np.ndarray
    alp_val: np.ndarray
    alp_err: np.ndarray
    sdp_val: np.ndarray
    sdp_err: np.ndarray


def energy_index(energies, target):
    indices = np.flatnonzero(np.isclose(energies, target, atol=1e-10, rtol=0.0))
    if len(indices) != 1:
        raise ValueError(f"Expected exactly one measurement at {target} GeV")
    return int(indices[0])


def _check_qi_grid(data, points):
    if not np.array_equal([pt["sqrt_s_GeV"] for pt in points], data.E_pol):
        raise ValueError("QI record energies do not match the polarization grid")


def load_inputs():
    with DATA_PATH.open(encoding="utf-8") as f:
        data = json.load(f)
    pts_sig = data["papers"]["2307.07316"]["all_16_energy_points"]
    pts_sig = sorted(pts_sig, key=lambda pt: pt["sqrt_s_GeV"])
    E_sig = np.array([pt["sqrt_s_GeV"] for pt in pts_sig], dtype=float)
    sig_val = np.array([pt["sigma_Born_pb"]["val"] for pt in pts_sig], dtype=float)
    sig_err = np.array([math.hypot(pt["sigma_Born_pb"]["stat"], pt["sigma_Born_pb"]["syst"]) for pt in pts_sig], dtype=float)

    pts_pol = data["papers"]["2508.11400"]["table_II_PT_13_energy_points"]
    pts_pol = sorted(pts_pol, key=lambda pt: pt["sqrt_s_GeV_precise_from_2307_07316"])
    E_pol = np.array([pt["sqrt_s_GeV_precise_from_2307_07316"] for pt in pts_pol], dtype=float)
    alp_val = np.array([pt["alpha_0"]["val"] for pt in pts_pol], dtype=float)
    alp_err = np.array([math.hypot(pt["alpha_0"]["stat"], pt["alpha_0"]["syst"]) for pt in pts_pol], dtype=float)
    sdp_val = np.array([pt["sin_Delta_Phi"]["val"] for pt in pts_pol], dtype=float)
    sdp_err = np.array([math.hypot(pt["sin_Delta_Phi"]["stat"], pt["sin_Delta_Phi"]["syst"]) for pt in pts_pol], dtype=float)

    p_chen = data["papers"]["2407.19445"]["fitted_parameters"]
    th_chen = np.array([
        p_chen["gamma_GeV_inv2"]["val"], p_chen["g_Lambda_c"]["val"],
        p_chen["beta_1"]["val"], p_chen["beta_2"]["val"], p_chen["beta_3"]["val"], p_chen["beta_4"]["val"],
        p_chen["alpha_2"]["val"], p_chen["alpha_3"]["val"], p_chen["alpha_4"]["val"],
    ], dtype=float)
    if ((len(E_sig), len(E_pol)) != (16, 13) or not np.all(np.diff(E_sig) > 0)
            or not np.array_equal(E_sig[3:], E_pol)):
        raise ValueError("expected 16 cross sections with 13 matching polarization energies")
    for energy in (4.6612, 4.6819, 4.6988):
        energy_index(E_pol, energy)
    if not all(np.all(np.isfinite(v)) for v in (E_sig, sig_val, sig_err, alp_val, alp_err, sdp_val, sdp_err, th_chen)):
        raise ValueError("Non-finite C measurement or VMD parameter")
    if any(np.any(v <= 0) for v in (sig_err, alp_err, sdp_err)):
        raise ValueError("Reported uncertainties must be positive")
    return Measurements(E_sig, sig_val, sig_err, E_pol, alp_val, alp_err, sdp_val, sdp_err), th_chen


# gamma >= 0.05 GeV^-2 keeps the intrinsic dipole pole below pair threshold
# on the branch containing the published point. These are scan choices, not laws.
VMD_BOUNDS = np.array([[0.05, 0., *([-10.] * 7)], [0.50, 5., *([10.] * 7)]])
MOL_BOUNDS = np.column_stack((VMD_BOUNDS, [[0.05, 4.61, -3.], [3., 4.70, 3.]]))
MATCHED_BOUNDS = VMD_BOUNDS[:, :8]
COMPLEX_BOUNDS = np.column_stack((MATCHED_BOUNDS, [[-5., -5.], [5., 5.]]))
HC_BOUNDS = np.column_stack((MATCHED_BOUNDS, [-0.35, 0.35]))
# Fix the overall sign (c1 >= 0), use one period for phi_R and absorb
# the redundant sign of exp(i*phi_bg) into the signed c2 coefficient.
ONE_RES_BOUNDS = np.array([
    [0.5, 0., -200., -math.pi/2, 0., -math.pi, -2., 4.60, 0.03],
    [10., 200., 200., math.pi/2, 100., math.pi, 2., 4.72, 0.25],
])


def _fit_model(model_fn, include_sdp):
    if not include_sdp and model_fn is model_H_C2_mol_fsi:
        return _molecule_amplitudes
    return model_fn


def _predictions(model_fn, theta, data, include_sdp):
    """Evaluate once on the common grid; never calculate a blind phase residual."""
    GE, GM = _fit_model(model_fn, include_sdp)(data.E_sig, theta)
    sigma, alpha = _moduli_observables(data.E_sig, GE, GM)
    if not include_sdp:
        return sigma, alpha[3:], None
    if np.any(GE[3:] == 0) or np.any(GM[3:] == 0):
        raise ValueError("relative phase undefined for a vanishing form factor")
    return sigma, alpha[3:], np.angle(GM[3:] * np.conj(GE[3:]))


def residuals(model_fn, theta, data, include_sdp):
    sigma, alpha, phase = _predictions(model_fn, theta, data, include_sdp)
    parts = [(sigma - data.sig_val) / data.sig_err, (alpha - data.alp_val) / data.alp_err]
    if include_sdp:
        parts.append((np.sin(phase) - data.sdp_val) / data.sdp_err)
    return np.concatenate(parts)


def _checked_fit(fun, x0, lb, ub, label):
    """A failed solve is an error, never a candidate for the smallest cost."""
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        result = least_squares(fun, x0, bounds=(lb, ub), x_scale="jac", max_nfev=15000,
                               ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if not result.success or result.status <= 0:
        raise RuntimeError(f"{label}: least_squares failed ({result.status}): {result.message}")
    if not all(np.all(np.isfinite(v)) for v in (result.x, result.fun, result.jac,
                                                 result.cost, result.optimality)):
        raise FloatingPointError(f"{label}: non-finite fit result")
    if np.any(result.x < lb) or np.any(result.x > ub):
        raise RuntimeError(f"{label}: solution outside specified bounds")
    return result


def _best_of_starts(fun, starts, bounds, label):
    lb, ub = bounds
    if not len(starts):
        raise ValueError("at least one fit start required")
    results = [_checked_fit(fun, x0, lb, ub, f"{label}, start {i}")
               for i, x0 in enumerate(starts, start=1)]
    best = min(results, key=lambda r: r.cost)
    best.bounds = np.array(bounds)
    best.start_costs = [float(2.0 * r.cost) for r in results]
    return best


def fit_multistart(model_fn, p0, lb, ub, E_sig, sig_val, sig_err, E_pol, alp_val, alp_err,
                   sdp_val, sdp_err, include_sdp, n_starts=16, seed=2026):
    """Bounded local search. p0 may contain several physically motivated starts."""
    data = Measurements(E_sig, sig_val, sig_err, E_pol, alp_val, alp_err, sdp_val, sdp_err)
    if not np.array_equal(E_sig[3:], E_pol):
        raise ValueError("polarization grid does not match the cross section data")
    starts = np.atleast_2d(p0).astype(float)
    lb, ub = np.asarray(lb), np.asarray(ub)
    if _fit_model(model_fn, include_sdp) is _molecule_amplitudes:
        # Accept the original full initialization but remove the null direction
        # *before* generating any starts or differentiating the residuals.
        starts, lb, ub = starts[:, :11], lb[:11], ub[:11]
    if n_starts < len(starts) or np.any(starts < lb) or np.any(starts > ub):
        raise ValueError("invalid start count or initial values outside the bounds")
    rng = np.random.default_rng(seed)
    candidates = list(starts)
    for i in range(n_starts - len(starts)):
        base = starts[i % len(starts)]
        scale = np.minimum(0.25 * np.maximum(np.abs(base), 0.15), 0.20 * (ub - lb))
        step = rng.normal(size=len(base)) * scale
        # Preserve the near-cancellation of Pauli and Dirac pole strengths
        # in the starts, without imposing any relation on the optimization.
        if model_fn in (model_H_C1_vmd, model_H_C2_mol_fsi):
            step[6:9] = -step[3:6] + 0.05 * step[6:9]
        elif model_fn in (model_H_C3_complex_kR, model_H_C4_hadrocharm):
            step[6:8] = -step[4:6] + 0.05 * step[6:8]
            if model_fn is model_H_C3_complex_kR:
                step[8:] *= 0.10
        # Reflect excursions instead of planting many starts on the same wall.
        span = ub - lb
        candidates.append(lb + span - np.abs((base + step - lb) % (2.0 * span) - span))
    return _best_of_starts(lambda th: residuals(model_fn, th, data, include_sdp),
                           candidates, (lb, ub), model_fn.__name__)


def _fit_diagnostics(result):
    return {
        "method": "bounded multistart least_squares, best found; no global guarantee",
        "start_chi2": result.start_costs,
        "success": bool(result.success), "status": int(result.status),
        "nfev": int(result.nfev), "optimality": float(result.optimality),
        "active_mask": result.active_mask.tolist(),  # -1: lower, +1: upper
        "jacobian_rank": int(np.linalg.matrix_rank(result.jac)),
    }


def qi_predictions(alpha, sin_dphi):
    q90 = qi_closed_form(alpha, sin_dphi, math.pi/2)
    q45 = qi_closed_form(alpha, sin_dphi, math.pi/4)
    return {"C_pi2": q90["C"], "N_pi4": q45["N"], "C_pi4": q45["C"],
            "m12_pi4": q45["m12"], "M2_pi4": q45["M2"],
            "dTh_Bell_deg": bell_window_deg(alpha, sin_dphi)}


def _qi_distances(alpha, sin_dphi, besiii_qi):
    """Separate summaries of the same 13 pairs, without a chi-square reference law."""
    differences, marginal = {}, {}
    for key, predicted in qi_predictions(alpha, sin_dphi).items():
        diff = predicted - np.array([pt[key]["mc_mean"] for pt in besiii_qi])
        std = np.array([pt[key]["mc_std"] for pt in besiii_qi])
        if np.any(std <= 0) or not np.all(np.isfinite(std)):
            raise ValueError(f"invalid MC scale for {key}")
        differences[key] = diff
        marginal[key] = float(np.sum((diff / std) ** 2))
    delta = np.column_stack((differences["C_pi4"], differences["m12_pi4"]))
    cov = np.array([pt["cov_C45_m1245"] for pt in besiii_qi])
    whitened = np.linalg.solve(np.linalg.cholesky(cov), delta[..., None])
    return {"qi_marginal_distance_squared": marginal,
            "qi_cov_2d_C45_m1245": {"distance_squared": float(np.sum(whitened ** 2))}}


def evaluate_model_stats(name, model_fn, theta, data, besiii_qi, *, mode, result=None):
    """Raw fit objective on the specified subset; no automatic significance assignment."""
    if mode not in ("cal29", "glo42", "fixed") or (result is None) != (mode == "fixed"):
        raise ValueError("expected a fit result for cal29/glo42 only")
    include_sdp = mode != "cal29"
    n_params = 0 if mode == "fixed" else len(theta)
    r = residuals(model_fn, theta, data, include_sdp)
    if result is not None and not np.array_equal(r, result.fun):
        raise ValueError("reported parameters and fitted residuals disagree")
    _, alpha, phase = _predictions(model_fn, theta, data, include_sdp)
    stats = {
        "name": name, "mode": mode, "n_params": n_params, "n_components": len(r),
        "nominal_dof": len(r) - n_params, "theta": np.asarray(theta).tolist(),
        "chi2_sigma_16": float(r[:16] @ r[:16]), "chi2_alpha_13": float(r[16:29] @ r[16:29]),
        f"chi2_total_{len(r)}": float(r @ r), "alpha_at_13_pts": alpha.tolist(),
    }
    if result is not None:
        stats.update(bounds=result.bounds.tolist(), optimizer=_fit_diagnostics(result))
    if not include_sdp:
        if model_fn is model_H_C2_mol_fsi:
            stats["unidentified_parameters"] = ["c_FSI"]
        return stats
    sin_dp = np.sin(phase)
    stats.update(chi2_sinDP_13=float(r[29:] @ r[29:]),
                 cos_dphi_at_13_pts=np.cos(phase).tolist(), sin_dphi_at_13_pts=sin_dp.tolist())
    _check_qi_grid(data, besiii_qi)
    stats.update(_qi_distances(alpha, sin_dp, besiii_qi))
    return stats


def propagate_measurements(data, n_draws=10000, seed=12345):
    """Independent input perturbations projected to physical limits; not a posterior."""
    if not isinstance(n_draws, int) or n_draws < 3:
        raise ValueError("At least three draws needed for the 2D covariance")
    E_pol, alp_val, alp_err, sdp_val, sdp_err = data[3:]
    rng_mc = np.random.default_rng(seed)
    N_MC = n_draws
    besiii_qi: List[Dict[str, Any]] = []
    mc_C90_all = np.empty((len(E_pol), N_MC))
    mc_C45_all = np.empty((len(E_pol), N_MC))
    mc_N90_all = np.empty((len(E_pol), N_MC))
    mc_N45_all = np.empty((len(E_pol), N_MC))

    for i in range(len(E_pol)):
        raw_a = rng_mc.normal(alp_val[i], alp_err[i], N_MC)
        raw_s = rng_mc.normal(sdp_val[i], sdp_err[i], N_MC)
        a_s, s_s = np.clip(raw_a, -1.0, 1.0), np.clip(raw_s, -1.0, 1.0)

        q90_c = qi_closed_form(alp_val[i], sdp_val[i], 0.5 * math.pi)
        q45_c = qi_closed_form(alp_val[i], sdp_val[i], 0.25 * math.pi)
        dth_c = float(bell_window_deg(alp_val[i], sdp_val[i]))

        q90_mc = qi_closed_form(a_s, s_s, 0.5 * math.pi)
        q45_mc = qi_closed_form(a_s, s_s, 0.25 * math.pi)
        dth_mc = bell_window_deg(a_s, s_s)

        # Also check branch invariance on central point using common/qi_observables directly
        dp_pos = -math.asin(float(sdp_val[i]))  # cos > 0 branch
        dp_neg = math.pi - dp_pos                                   # cos < 0 branch
        rho45_pos = build_rho_channel_c(float(alp_val[i]), dp_pos, 0.25 * math.pi)
        rho45_neg = build_rho_channel_c(float(alp_val[i]), dp_neg, 0.25 * math.pi)
        Cxz_pos = float(correlation_matrix_2x2(rho45_pos)[0, 2])
        Cxz_neg = float(correlation_matrix_2x2(rho45_neg)[0, 2])
        if not (abs(Cxz_pos + Cxz_neg) < 1e-12 and
                abs(concurrence_2x2(rho45_pos) - concurrence_2x2(rho45_neg)) < 1e-11):
            raise ArithmeticError(f"Branch identity failed at {E_pol[i]} GeV")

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
            "projected_counts": {"alpha": int(np.count_nonzero(raw_a != a_s)),
                                 "sin_dphi": int(np.count_nonzero(raw_s != s_s))},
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
    i_4661, i_4699 = energy_index(E_pol, 4.6612), energy_index(E_pol, 4.6988)
    dE_ramp = E_pol[i_4699] - E_pol[i_4661]
    slope_C90_mc = (mc_C90_all[i_4699] - mc_C90_all[i_4661]) / dE_ramp
    slope_N90_mc = (mc_N90_all[i_4699] - mc_N90_all[i_4661]) / dE_ramp
    slope_C45_mc = (mc_C45_all[i_4699] - mc_C45_all[i_4661]) / dE_ramp
    slope_N45_mc = (mc_N45_all[i_4699] - mc_N45_all[i_4661]) / dE_ramp
    exp_ramp_slopes = {
        "input_mc": {"draws_per_energy": n_draws, "seed": seed},
        "interval_GeV": [float(E_pol[i_4661]), float(E_pol[i_4699])],
        "dC_pi2_dE_GeV_inv": {"mean": float(np.mean(slope_C90_mc)), "std": float(np.std(slope_C90_mc))},
        "dN_pi2_dE_GeV_inv": {"mean": float(np.mean(slope_N90_mc)), "std": float(np.std(slope_N90_mc))},
        "dC_pi4_dE_GeV_inv": {"mean": float(np.mean(slope_C45_mc)), "std": float(np.std(slope_C45_mc))},
        "dN_pi4_dE_GeV_inv": {"mean": float(np.mean(slope_N45_mc)), "std": float(np.std(slope_N45_mc))},
    }
    return besiii_qi, exp_ramp_slopes


# ---------------------------------------------------------------------------
# 4. Comparing the specified parameterizations
# ---------------------------------------------------------------------------

FIXED = "H_C1a_published_Chen_VMD"
VMD = "H_C1b_refit_VMD_glo42"
MOLECULE = "H_C2_molecule_FSI_glo42"
ONE_RES = "H_C3_1res_tetra_glo42"
COMPLEX = "H_C3b_complex_kR_glo42"
HADRO = "H_C4_hadrocharm_glo42"


def _matched_parameters(vmd):
    return np.delete(vmd, 6)  # omit alpha_2; the matched models use kappa_R instead


def _kappa(vmd):
    if vmd[3] == 0:
        raise ValueError("kappa_R undefined for beta_2=0")
    return float(vmd[6] / vmd[3])


def fit_models(data, th_chen, besiii_qi):
    """Keep every blind calibration independent of phase measurements and 42-fit seeds."""
    stats = {FIXED: evaluate_model_stats(FIXED, model_H_C1_vmd, th_chen, data, besiii_qi, mode="fixed")}

    def fit(name, fn, p0, bounds, seed, n_starts):
        calibration = name.endswith("_cal29")
        result = fit_multistart(fn, p0, *bounds, *data, include_sdp=not calibration,
                                n_starts=n_starts, seed=seed)
        stats[name] = evaluate_model_stats(name, fn, result.x, data, besiii_qi,
                                           mode="cal29" if calibration else "glo42", result=result)
        return result.x

    for blind in (True, False):
        vmd = fit("H_C1b_refit_VMD_cal29" if blind else VMD, model_H_C1_vmd,
                  th_chen, VMD_BOUNDS, 101 if blind else 102, 12 if blind else 16)
        if blind:
            mol_starts = [np.r_[th_chen, 0.4, 4.660], np.r_[vmd, 0.2, 4.680]]
            fit("H_C2_molecule_FSI_cal29", model_H_C2_mol_fsi, mol_starts,
                MOL_BOUNDS[:, :11], 201, 12)
        else:
            mol_starts = [np.r_[vmd, 0.3, 4.665, 0.4], np.r_[th_chen, 0.4, 4.660, 0.0]]
            fit(MOLECULE, model_H_C2_mol_fsi, mol_starts, MOL_BOUNDS, 202, 16)

        # The real slice is the VMD solution only when beta_2 != 0 and
        # alpha_2/beta_2 lies within the chosen bounds.
        matched = _matched_parameters(vmd)
        k_seed = np.clip(_kappa(vmd), -5., 5.) if vmd[3] != 0 else 0.0
        fit("H_C3b_complex_kR_cal29" if blind else COMPLEX, model_H_C3_complex_kR,
            np.r_[matched, k_seed, 0.0], COMPLEX_BOUNDS, 311 if blind else 312, 12 if blind else 16)
        # Simply replacing the VMD kappa (~ -1) destroys the cancellation in
        # GM. Use distinct small and large residue branches from exploratory
        # restarts of the corresponding objective, not a 42-fit seed for cal29.
        hc_starts = [
            [0.30, 1.0, 4.0, 1.0, -4.0, -2.0, 3.9, 1.8, -0.30],
            [0.40, 1.0, -7.0, -1.0, 7.0, 3.0, -6.8, -2.7, -0.30],
            [0.20, 0.8, 0.45, 0.04, 0.30, 0.24, -0.27, -0.20, -0.30],
            [0.25, 1.0, 1.0, 0.2, 0.1, -1.5, -0.15, 1.4, 0.25],
        ]
        if not blind:
            hc_starts.append([0.16, 0.8, 0.05, 0.03, 0.2, 0.45, -0.18, -0.42, 0.0])
        fit("H_C4_hadrocharm_cal29" if blind else HADRO, model_H_C4_hadrocharm,
            hc_starts, HC_BOUNDS, 401 if blind else 402, 24)

    fit(ONE_RES, model_H_C3_1res_tetra,
        [[2.5, 10., -5., 0., 1., 1., -0.9, 4.66, 0.09],
         [1.5, 100., -70., 0.2, 15., 2., -1., 4.62, 0.20]], ONE_RES_BOUNDS, 301, 12)
    return stats


def profile_kappa(data, th_chen, model_results):
    """Discrete real-kappa scan, refitting eight nuisance parameters per point."""
    grid = [-1.50, -1.30, -1.15, -1.05, -1.02, -1.00, -0.99, -0.984, -0.97,
            -0.95, -0.90, -0.80, -0.60, -0.35, 0.0, 0.35, 0.70, 0.981, 1.50]
    starts = [_matched_parameters(model_results[VMD]["theta"]),
              np.array(model_results[HADRO]["theta"][:8]), _matched_parameters(th_chen)]
    rows = []
    for k in grid:
        def objective(x):
            return residuals(model_H_C4_hadrocharm, np.append(x, k), data, True)

        best = _best_of_starts(objective, starts, MATCHED_BOUNDS, f"profile kappa_R={k}")
        r = best.fun
        rows.append({"kappa_R": k, "chi2_sig": float(r[:16] @ r[:16]),
                     "chi2_alp": float(r[16:29] @ r[16:29]), "chi2_sinDP": float(r[29:] @ r[29:]),
                     "chi2_tot": float(r @ r), "optimizer": _fit_diagnostics(best)})
    return rows


def kappa_benchmarks(model_results):
    u = 4.6612 / (2 * M_LC)
    vmd, comp = model_results[VMD]["theta"], model_results[COMPLEX]["theta"]
    return {
        "tau": u ** 2,
        "pure_3S1_kappa_R": 1.0 / u,
        "pure_Dirac_hadrocharm_kappa_R": 0.0,
        "pure_3D1_kappa_R": -(1.0 + 2.0 * u) / (u ** 2 + 2.0 * u),
        "fitted_H_C1b_kappa_2": _kappa(vmd) if vmd[3] != 0 else None,
        "fitted_H_C3b_kappa_R_re": float(comp[8]) if comp[3] != 0 else None,
        "fitted_H_C3b_kappa_R_im": float(comp[9]) if comp[3] != 0 else None,
    }


def _curve(fn, theta, energies):
    o = obs_from_GE_GM(energies, *fn(energies, theta))
    return {**o, **qi_predictions(o["alpha"], o["sin_dphi_besiii"])}


def plot_results(data, besiii_qi, model_results, kR_profile):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    E_sig, sig_val, sig_err, E_pol, alp_val, alp_err, sdp_val, sdp_err = data
    _check_qi_grid(data, besiii_qi)
    th_chen = model_results[FIXED]["theta"]
    E_grid = np.linspace(4.5735, 4.960, 260)
    curves = {name: _curve(fn, model_results[name]["theta"], E_grid)
              for name, fn in [(FIXED, model_H_C1_vmd), (VMD, model_H_C1_vmd),
                               (MOLECULE, model_H_C2_mol_fsi), (COMPLEX, model_H_C3_complex_kR),
                               (HADRO, model_H_C4_hadrocharm)]}
    benchmarks = kappa_benchmarks(model_results)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    # Plotting Style
    # -----------------------------------------------------------------------
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 8.5,
        "figure.dpi": 150,
    })

    col_1a = "#666666"
    col_1b, col_2, col_3c, col_4 = "#1f77b4", "#d66b08", "#2ca02c", "#9467bd"
    styles = {
        FIXED: (r"$H_{C1a}$ fixed Chen VMD", col_1a, "--", "X"),
        VMD: (r"$H_{C1b}$ refitted VMD", col_1b, "-", "o"),
        MOLECULE: (r"$H_{C2}$ molecule + FSI", col_2, (0, (5, 2)), "s"),
        COMPLEX: (r"$H_{C3b}$ complex $\kappa_R$", col_3c, "-.", "^"),
        HADRO: (r"$H_{C4}$ real $|\kappa_R|\leq 0.35$", col_4, ":", "D"),
    }

    def plot_curves(ax, key):
        for name, (label, color, ls, _) in styles.items():
            ax.plot(E_grid, curves[name][key], ls=ls, color=color, lw=1.8, label=label)
        ax.axvline(E_TH_DS_DS1, color="0.5", ls="-.", lw=1.0, alpha=0.7,
                   label=r"$D_s^*\bar{D}_{s1}$ threshold")
        ax.grid(alpha=0.25)

    # === FIGURE 1: Measured components and the unmeasured cosine branch ===
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), sharex=True)
    for ax, key, title, ylabel, values, errors in [
        (axes[0, 0], "sigma_pb", "(a) Born cross section", r"$\sigma_{\rm Born}$ [pb]", sig_val, sig_err),
        (axes[0, 1], "alpha", "(b) Polar-angle asymmetry", r"$\alpha_0$", alp_val, alp_err),
        (axes[1, 0], "sin_dphi_besiii", "(c) Phase-sensitive component",
         r"$\sin\Delta\Phi_{\mathrm{BESIII}}$", sdp_val, sdp_err),
        (axes[1, 1], "cos_dphi_besiii", r"(d) Model predictions: branch not fixed by single tags",
         r"$\cos\Delta\Phi_{\mathrm{BESIII}}$", None, None),
    ]:
        plot_curves(ax, key)
        if values is not None:
            ax.errorbar(E_sig if key == "sigma_pb" else E_pol, values, yerr=errors, fmt="ko",
                        ms=4.5, capsize=2.5, label="BESIII (stat. + syst. in quadrature)", zorder=10)
        if key != "sigma_pb":
            ax.axhline(0.0, color="k", ls=":", lw=0.8, alpha=0.5)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    for ax in axes[1]:
        ax.set_xlabel(r"$\sqrt{s}$ [GeV]")
    fig.suptitle("Channel C: fixed benchmark and selected 42-component fits (central curves only)",
                 fontsize=12.5, fontweight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=4)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(FIG_DIR / "fig1_besiii_formfactors_models.png")
    plt.close(fig)

    # === FIGURE 2: Different nonlinear views of the same angular measurements ===
    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.6), sharex=True)
    panels = [
        ("C_pi2", r"$\mathcal{C}(\pi/2)=|\alpha_0|$", r"(a) Concurrence at $\Theta=\pi/2$ (phase blind)"),
        ("C_pi4", r"$\mathcal{C}(\pi/4)$", r"(b) Concurrence at $\Theta=\pi/4$"),
        ("N_pi4", r"$\mathcal{N}(\pi/4)$", r"(c) Negativity at $\Theta=\pi/4$"),
        ("dTh_Bell_deg", r"$\Delta\Theta_{\mathrm{Bell}}$ [deg]", r"(d) CHSH window ($m_{12}>1$)"),
        ("m12_pi4", r"$m_{12}(\pi/4)$", r"(e) Horodecki $m_{12}$ at $\Theta=\pi/4$ (threshold = 1)"),
        ("M2_pi4", r"$M_2(\pi/4)$ [nats]", r"(f) Pauli-moment $M_2$ at $\Theta=\pi/4$"),
    ]
    for ax, (key, ylabel, title) in zip(axes.flat, panels):
        plot_curves(ax, key)
        y_exp = np.array([pt[key]["p50"] for pt in besiii_qi])
        y_lo = y_exp - np.array([pt[key]["p16"] for pt in besiii_qi])
        y_hi = np.array([pt[key]["p84"] for pt in besiii_qi]) - y_exp
        ax.errorbar(E_pol, y_exp, yerr=[y_lo, y_hi], fmt="ko", ms=4.2, capsize=2.3,
                    label="BESIII input MC: median, 16–84%", zorder=10)
        if key == "m12_pi4":
            ax.axhline(1.0, color="0.35", ls="--", lw=1.0)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    for ax in axes[1]:
        ax.set_xlabel(r"$\sqrt{s}$ [GeV]")
    fig.suptitle("Channel C: derived QI observables from the same data, not independent tests",
                 fontsize=12.5, fontweight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.5, 0.95), ncol=4)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(FIG_DIR / "fig2_4d_qi_observables.png")
    plt.close(fig)

    # === FIGURE 3: Full Theta Tomography & Theorem C.1/C.2 Branch Proof ===
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8))
    th_deg = np.linspace(1.0, 179.0, 357)
    th_rad = np.radians(th_deg)

    # Panel (a): At sqrt(s)=4.6612 GeV (alpha0 = 0.008, sinDP = -0.484): phase-driven entanglement at pi/4!
    idx_661 = energy_index(E_pol, 4.6612)
    a_661, sdp_661 = alp_val[idx_661], sdp_val[idx_661]
    C_th_661 = [float(qi_closed_form(a_661, sdp_661, t)["C"]) for t in th_rad]
    N_th_661 = [float(qi_closed_form(a_661, sdp_661, t)["N"]) for t in th_rad]
    M2_th_661 = [float(qi_closed_form(a_661, sdp_661, t)["M2"]) for t in th_rad]
    ax = axes[0]
    ax.plot(th_deg, C_th_661, "-", color=col_1b, lw=2.2, label=r"$\mathcal{C}(\Theta)$ (both $\cos\Delta\Phi$ branches)")
    ax.plot(th_deg, N_th_661, "--", color=col_2, lw=2.0, label=r"$\mathcal{N}(\Theta)$ (both branches)")
    ax.plot(th_deg, M2_th_661, "-.", color=col_3c, lw=1.8, label=r"$M_2(\Theta)$ [nats]")
    ax.axvline(90.0, color="gray", ls=":", lw=1.0)
    ax.axvline(45.0, color="0.4", ls=":", lw=1.0)
    ax.set_xlabel(r"Scattering angle $\Theta$ [deg]")
    ax.set_ylabel("QI Observable Value")
    ax.set_title(r"(a) 4.661 GeV ($\alpha_0\approx 0$): Angular profiles")
    ax.set_ylim(-0.02, 1.35 * max(M2_th_661))
    ax.legend(loc="upper center", fontsize=8.0)
    ax.grid(alpha=0.25)

    # Panel (b): At sqrt(s)=4.6988 GeV (alpha0 = 0.305, sinDP = -0.524): Bell window m12(Theta)
    idx_699 = energy_index(E_pol, 4.6988)
    a_699, sdp_699 = alp_val[idx_699], sdp_val[idx_699]
    m12_exp_th = [float(qi_closed_form(a_699, sdp_699, t)["m12"]) for t in th_rad]
    m12_zero_th = [float(qi_closed_form(a_699, 0.0, t)["m12"]) for t in th_rad]
    o_1a_699 = obs_from_GE_GM(np.array([4.6988]), *model_H_C1_vmd(np.array([4.6988]), th_chen))
    m12_1a_th = [float(qi_closed_form(float(o_1a_699["alpha"][0]), float(o_1a_699["sin_dphi_besiii"][0]), t)["m12"]) for t in th_rad]
    ax = axes[1]
    w_data = bell_window_deg(a_699, sdp_699)
    w_chen = bell_window_deg(o_1a_699["alpha"][0], o_1a_699["sin_dphi_besiii"][0])
    ax.plot(th_deg, m12_exp_th, "-", color="k", lw=2.2,
            label=rf"BESIII inputs ($\Delta\Theta={w_data:.1f}^\circ$)")
    ax.plot(th_deg, m12_1a_th, "--", color=col_1a, lw=2.0,
            label=rf"Fixed Chen ($\Delta\Theta={w_chen:.1f}^\circ$)")
    ax.plot(th_deg, m12_zero_th, ":", color=col_2, lw=2.0,
            label=r"Same $\alpha_0$, zero phase ($\Delta\Theta=180^\circ$)")
    ax.axhline(1.0, color="0.3", ls="--", lw=1.1, label=r"CHSH threshold $m_{12}=1$")
    ax.fill_between(th_deg, 1.0, m12_exp_th, where=np.array(m12_exp_th) > 1.0, color=col_1b, alpha=0.22)
    ax.set_xlabel(r"Scattering angle $\Theta$ [deg]")
    ax.set_ylabel(r"Horodecki $m_{12}(\Theta)$")
    ax.set_ylim(0.45, 1.20)
    ax.set_title(r"(b) 4.699 GeV: Bell Nonlocality Window $\Delta\Theta_{\mathrm{Bell}}$")
    ax.legend(loc="lower center", fontsize=7.6)
    ax.grid(alpha=0.25)

    # Panel (c): Theorem C.2 illustration -- C_xz flips sign across branches while C(Theta) is invariant!
    dp_699_pos = -math.asin(sdp_699)
    dp_699_neg = math.pi - dp_699_pos
    Cxz_pos_th = [float(correlation_matrix_2x2(build_rho_channel_c(a_699, dp_699_pos, t))[0, 2]) for t in th_rad]
    Cxz_neg_th = [float(correlation_matrix_2x2(build_rho_channel_c(a_699, dp_699_neg, t))[0, 2]) for t in th_rad]
    C_pos_th = [concurrence_2x2(build_rho_channel_c(a_699, dp_699_pos, t)) for t in th_rad]
    C_neg_th = [concurrence_2x2(build_rho_channel_c(a_699, dp_699_neg, t)) for t in th_rad]
    ax = axes[2]
    ax.plot(th_deg, Cxz_pos_th, "-", color=col_1b, lw=2.0, label=r"$C_{xz}(\Theta)$ ($\cos\Delta\Phi > 0$)")
    ax.plot(th_deg, Cxz_neg_th, "--", color=col_2, lw=2.0, label=r"$C_{xz}(\Theta)$ ($\cos\Delta\Phi < 0$)")
    ax.plot(th_deg, C_pos_th, "-", color=col_3c, lw=2.6, alpha=0.65, label=r"$\mathcal{C}(\Theta)$ ($\cos\Delta\Phi > 0$)")
    ax.plot(th_deg, C_neg_th, ":", color="k", lw=1.8, label=r"$\mathcal{C}(\Theta)$ ($\cos\Delta\Phi < 0$, identical)")
    ax.axhline(0.0, color="gray", ls=":", lw=0.8)
    ax.set_xlabel(r"Scattering angle $\Theta$ [deg]")
    ax.set_ylabel(r"$C_{xz}(\Theta)$ and $\mathcal{C}(\Theta)$")
    ax.set_title(r"(c) Theorem C.2: Branch Flip in $C_{xz}$ vs Invariant $\mathcal{C}$")
    ax.set_ylim(-0.4, 0.65)
    ax.legend(loc="upper center", ncol=2, fontsize=7.6)
    ax.grid(alpha=0.25)

    fig.suptitle(r"Channel C: Angle-Conditioned Tomography & Exact $\cos\Delta\Phi$ Branch-Invariance Theorems", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig3_angular_tomography_and_branches.png")
    plt.close(fig)

    # === FIGURE 4: Discrete real-kappa scan and derived QI plane ===
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))
    ax = axes[0]
    ks = np.array([row["kappa_R"] for row in kR_profile])
    c_tots = np.array([row["chi2_tot"] for row in kR_profile])
    c_sdps = np.array([row["chi2_sinDP"] for row in kR_profile])
    ax.plot(ks, c_tots, "o-", color=col_1b, lw=2.0, ms=4.5, label=r"Total $\chi^2$ (42 components)")
    ax.plot(ks, c_sdps, "s--", color=col_2, lw=1.6, ms=4.0, label=r"$\sin\Delta\Phi$ contribution to total")
    ax.axvspan(-0.35, 0.35, color=col_4, alpha=0.18, label=r"Assumed $H_{C4}$ range")
    for key, label, color, ls in [("pure_3D1_kappa_R", r"$^3D_1$", col_3c, "-."),
                                  ("pure_3S1_kappa_R", r"$^3S_1$", "0.3", ":")]:
        ax.axvline(benchmarks[key], color=color, ls=ls, lw=1.5,
                   label=label + rf" at 4.6612 GeV: $\kappa_R={benchmarks[key]:+.4f}$")
    ax.set_xlabel(r"Real resonance coefficient ratio $\kappa_R$")
    ax.set_ylabel(r"$\chi^2$ (diagonal errors)")
    ax.set_title(r"(a) Bounded refits on the indicated grid")
    ax.legend(loc="upper center", ncol=2, fontsize=7.8)
    ax.set_ylim(0, 1.38 * max(c_tots))
    ax.grid(alpha=0.25)

    ax = axes[1]
    idx_4682 = energy_index(E_pol, 4.6819)
    rng_mc = np.random.default_rng(4682)
    a_4682_mc = np.clip(rng_mc.normal(alp_val[idx_4682], alp_err[idx_4682], 3000), -1.0, 1.0)
    s_4682_mc = np.clip(rng_mc.normal(sdp_val[idx_4682], sdp_err[idx_4682], 3000), -1.0, 1.0)
    C45_exp_mc = qi_closed_form(a_4682_mc, s_4682_mc, 0.25 * math.pi)["C"]
    dTh_exp_mc = bell_window_deg(a_4682_mc, s_4682_mc)
    ax.scatter(dTh_exp_mc, C45_exp_mc, s=4, alpha=0.15, color="black", label="Simulated input propagation")
    ax.errorbar(
        besiii_qi[idx_4682]["dTh_Bell_deg"]["p50"], besiii_qi[idx_4682]["C_pi4"]["p50"],
        xerr=[[besiii_qi[idx_4682]["dTh_Bell_deg"]["p50"] - besiii_qi[idx_4682]["dTh_Bell_deg"]["p16"]],
              [besiii_qi[idx_4682]["dTh_Bell_deg"]["p84"] - besiii_qi[idx_4682]["dTh_Bell_deg"]["p50"]]],
        yerr=[[besiii_qi[idx_4682]["C_pi4"]["p50"] - besiii_qi[idx_4682]["C_pi4"]["p16"]],
              [besiii_qi[idx_4682]["C_pi4"]["p84"] - besiii_qi[idx_4682]["C_pi4"]["p50"]]],
        fmt="ko", ms=6, capsize=3, zorder=12, label="Input MC: median, 16–84%"
    )

    # Central predictions only: no published Chen covariance, no Gaussian
    # parameter bands clipped at the refit boundaries.
    for name, (label, color, _, marker) in styles.items():
        st = model_results[name]
        q = qi_predictions(st["alpha_at_13_pts"][idx_4682], st["sin_dphi_at_13_pts"][idx_4682])
        ax.plot(q["dTh_Bell_deg"], q["C_pi4"], marker=marker, color=color, ls="none", ms=8,
                label=label, zorder=11)

    ax.set_xlabel(r"Bell Nonlocality Window $\Delta\Theta_{\mathrm{Bell}}$ [deg]")
    ax.set_ylabel(r"Concurrence $\mathcal{C}(\Theta=\pi/4)$")
    ax.set_title(r"(b) Central predictions at $\sqrt{s}=4.6819$ GeV")
    ax.legend(loc="upper center", ncol=2, fontsize=7.8)
    low, high = ax.get_ylim()
    ax.set_ylim(low, high + 0.3 * (high - low))
    ax.grid(alpha=0.25)

    fig.suptitle("Channel C: conditional fit diagnostics, not structural exclusions", fontsize=12.2, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIG_DIR / "fig4_gap_c_kappaR_audit.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. Terminal and JSON outputs
# ---------------------------------------------------------------------------


def results_payload(verif, besiii_qi, slopes, models, profile):
    return {
        "channel": "C",
        "process": "e+e- -> gamma*/psi(4660)/Y(1--) -> Lambda_c+ Lambda_c-bar",
        "hilbert_space": "2 x 2 angle-conditioned state of rank <= 2 in the triplet subspace (positive rate)",
        "provenance": {
            "qi_library": "common/qi_observables.py",
            "data_source": "literature/data_C.json",
            "magneton_conversion_used": {
                "mu_Lc_nuclear_magnetons": MU_LC_NUC,
                "mu_Lc_natural_Lc_magnetons": MU_HAT_LC,
                "note": "mu_hat = 0.24 * M_Lc/M_p; rounded published VMD parameters.",
            },
            "M2_normalization_note": "Pauli moment -ln(sum |Tr(rho P)|^4 / (4 Tr(rho^2))) in the chosen axes.",
        },
        "analysis_scope": {
            "raw_data": "16 cross sections + 13 alpha + 13 sin(DeltaPhi_BESIII); stat and syst in quadrature. Unknown correlations ignored, not established independence.",
            "nominal_dof": "Number of components scored minus parameters optimized here; bookkeeping only, not a calibrated reference distribution.",
            "fixed": "Nine published constants, zero refitted. Original calibration used overlapping data. No full Chen covariance or parameter band available.",
            "cal29": "Only cross sections and alpha; no phase or 42-component score. H_C2 c_FSI is unidentified and absent from theta.",
            "glo42": "Bounded local fits reuse all data. Nonlinearity, correlations and active bounds limit goodness-of-fit inference; no global minimum guarantee.",
            "profile": "Discrete real kappa_R grid, eight nuisance parameters refitted; the phase contribution is part of the total, not another test.",
            "qi": "Squared standardized distances to input-MC means. Joint distance uses per-energy sample covariance. Nonlinear transformations reuse the angular data; not added to raw chi2 or calibrated as significances.",
            "input_mc": {**slopes["input_mc"],
                         "method": "Independent Gaussian perturbations about measured alpha and sin(DeltaPhi), projected to [-1,1]; quantiles are descriptive, not confidence intervals."},
        },
        "analytical_verification": verif,
        "partial_wave_kappa_R_benchmarks_at_4661MeV": kappa_benchmarks(models),
        "besiii_2508_11400_qi_reconstructed": besiii_qi,
        "besiii_ramp_dispersion_slopes": {k: v for k, v in slopes.items() if k != "input_mc"},
        "model_fits_and_tests": models,
        "kappa_R_profile_scan": profile,
        "verdict_summary": {
            "overall_verdict": "BLOCKED_BY_INPUT_GAP",
            "interpretation": "Fit quality of specific parameterizations, not an exclusion of microscopic structures. QI scalars are branch invariant where the conditional state exists.",
            "blocking_input_gaps": [
                "Independent constraints on resonance couplings, phases and continuum amplitudes.",
                "Joint experimental covariance or likelihood and finer threshold sampling.",
                "The sign of cos(DeltaPhi) for full tomography when Cxz is nonzero, not for the QI scalars.",
            ],
        },
        "figures": [
            "channel_c/figures/fig1_besiii_formfactors_models.png",
            "channel_c/figures/fig2_4d_qi_observables.png",
            "channel_c/figures/fig3_angular_tomography_and_branches.png",
            "channel_c/figures/fig4_gap_c_kappaR_audit.png",
        ],
    }


def print_summary(models):
    print("Diagonal-error fit diagnostics only. Counts n-p are nominal, not calibrated dof.")
    print("Chen is fixed (overlapping data, no parameter covariance); other fits are bounded local searches.")
    print("Correlations unknown. QI distances reuse the same inputs; not extra tests or structural exclusions.")
    print(f"{'Model':30s} |  n   p |   sigma   alpha   sinDP |    total | QI 2D distance^2 | active bounds (0-based)")
    for name, st in models.items():
        n = st["n_components"]
        phase = f"{st['chi2_sinDP_13']:.2f}" if n == 42 else "--"
        qi = f"{st['qi_cov_2d_C45_m1245']['distance_squared']:.2f}" if n == 42 else "--"
        active = np.flatnonzero(st.get("optimizer", {}).get("active_mask", [])).tolist()
        print(f"{name:30s} | {n:2} {st['n_params']:3} | {st['chi2_sigma_16']:7.2f} "
              f"{st['chi2_alpha_13']:7.2f} {phase:>7} | {st[f'chi2_total_{n}']:8.2f} | {qi:>16} | {active}")
        if "unidentified_parameters" in st:
            print("    c_FSI unidentified: absent from 29-component calibration; no phase prediction.")


def main():
    print("=== Channel C: angle-conditioned tomography ===")
    verif = verify_analytical_vs_qi_core()
    print("[1/6] QI cross-checks passed (200 sampled triples, discrepancies < 1e-11)")
    for key in ("max_closed_form_vs_core_error", "max_theorem_C2_branch_diff", "max_theorem_C1_pi2_diff"):
        print(key, {k: f"{v:.2e}" for k, v in verif[key].items()})
    data, th_chen = load_inputs()
    print("[2/6] Projected input MC, 10,000 draws per energy (not confidence intervals)")
    besiii_qi, slopes = propagate_measurements(data)
    print("Finite differences (MC means and SDs, GeV^-1):", {k: v for k, v in slopes.items() if k.startswith("d")})
    print("[3/6] Blind calibrations and 42-component fits")
    models = fit_models(data, th_chen, besiii_qi)
    print_summary(models)
    print("[4/6] Discrete real kappa_R profile, bounded nuisance refits")
    profile = profile_kappa(data, th_chen, models)
    payload = results_payload(verif, besiii_qi, slopes, models, profile)
    text = json.dumps(payload, indent=2, allow_nan=False)
    print("[5/6] Plotting central curves and input propagation only")
    plot_results(data, besiii_qi, models, profile)
    out_json = OUT_DIR / "results_C.json"
    out_json.write_text(text + "\n", encoding="utf-8")
    print(f"[6/6] Saved {out_json} and 4 figures in {FIG_DIR}.")


if __name__ == "__main__":
    main()
