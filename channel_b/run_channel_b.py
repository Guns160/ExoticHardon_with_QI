#!/usr/bin/env python3
"""
Channel B (PHYS-2026-001): Two-Qutrit (3 x 3) Final-State Quantum Information Observables
for Scalar Exotic Candidates:
  - Primary on-shell benchmarks: f_0(1710) -> omega omega, f_0(2100) -> phi phi
  - Near-threshold upper-tail channels: f_0(1710) -> omega phi, f_0(1710) -> K* Kbar*
  - Cross-flavor lever-arm channel: f_0(2100) -> omega omega

Strictly enforces:
  - Hard kinematic guardrail: 2 m_phi > M_{f_0(1710)} (on-shell f_0(1710) -> phi phi FORBIDDEN)
  - Literature inputs from literature/data_B.json plus explicit model assumptions
  - Pure-state QI formulas cross-checked against common/qi_observables.py.
    I3_max denotes a numerically attained lower bound, not a global certificate.

Outputs:
  - channel_b/results_B.json
  - channel_b/figures/fig1_qi_landscape_redundancy.png
  - channel_b/figures/fig2_model_bands_f01710_ww.png
  - channel_b/figures/fig3_model_bands_f02100_phiphi.png
  - channel_b/figures/fig4_cross_flavor_and_purity.png
  - channel_b/figures/fig5_fisher_neff_besiii.png
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Ensure repository root is importable
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from channel_b.angular_information import fisher_information_3d, fisher_polar, separation
from common.qi_observables import (
    CGLMP_CLASSICAL_BOUND,
    CGLMP_QUANTUM_MAX_VALUE,
    cglmp_I3,
    cglmp_I3_canonical,
    cglmp_I3_pure_schmidt,
    cglmp_bell_operator,
    negativity,
    purity,
    reduced_density_matrix,
    stabilizer_renyi_entropy_M2,
    validate_rho,
    von_neumann_entropy,
)

CHAN_B_DIR = Path(__file__).resolve().parent
FIG_DIR = CHAN_B_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
DATA_B_PATH = ROOT_DIR / "literature" / "data_B.json"

ETA4 = np.diag([1.0, -1.0, -1.0, -1.0])


# =============================================================================
# 1. Load Verified Literature Inputs & Enforce Kinematic Guardrails
# =============================================================================

def load_data_b() -> Dict[str, Any]:
    with open(DATA_B_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def check_onshell_kinematics(name: str, M_X: float, m1: float, m2: float, allow_tail: bool = False) -> Dict[str, float]:
    """Compute exact 2-body kinematics and enforce hard on-shell threshold guardrail."""
    if not all(math.isfinite(m) and m > 0 for m in (M_X, m1, m2)):
        raise ValueError("Require finite positive masses")
    thr = m1 + m2
    if M_X <= thr and not allow_tail:
        raise ValueError(
            f"KINEMATIC GUARDRAIL VIOLATION: {name} has M_X={M_X*1000:.2f} MeV <= "
            f"m1+m2={thr*1000:.2f} MeV. On-shell decay is strictly forbidden!"
        )
    if M_X <= thr:
        return {
            "M_X_GeV": float(M_X),
            "m1_GeV": float(m1),
            "m2_GeV": float(m2),
            "threshold_GeV": float(thr),
            "onshell": False,
            "kappa": float((M_X**2 - m1**2 - m2**2) / (2.0 * m1 * m2)),
            "p_GeV": 0.0,
        }
    E1 = (M_X**2 + m1**2 - m2**2) / (2.0 * M_X)
    E2 = (M_X**2 + m2**2 - m1**2) / (2.0 * M_X)
    p = math.sqrt(max(0.0, E1**2 - m1**2))
    p1_dot_p2 = 0.5 * (M_X**2 - m1**2 - m2**2)
    kappa = p1_dot_p2 / (m1 * m2)
    return {
        "M_X_GeV": float(M_X),
        "m1_GeV": float(m1),
        "m2_GeV": float(m2),
        "threshold_GeV": float(thr),
        "onshell": True,
        "E1_GeV": float(E1),
        "E2_GeV": float(E2),
        "p_GeV": float(p),
        "kappa": float(kappa),
        "inv_kappa": float(1.0 / kappa),
    }


# =============================================================================
# 2. Pure & Mixed 3 x 3 Density Matrix Construction and Exact QI Evaluation
# =============================================================================

def pure_state_from_fL_delta(fL: float, delta: float) -> np.ndarray:
    """
    Construct 9 x 9 density matrix rho = |psi><psi| for 0++ -> V1 V2 in the canonical
    pure-R_y(pi) helicity basis {|+1>, |0>, |-1>}^{x 2}:
        |psi> = sqrt(f_L) |0,0> + sqrt((1-f_L)/2) e^{-i delta} (|+1,+1> + |-1,-1>)
    where delta = arg(H_00 / H_++).
    """
    if not (0.0 <= fL <= 1.0 and math.isfinite(delta)):
        raise ValueError("Require a physical f_L and finite phase")
    fL = float(fL)
    a = math.sqrt(fL)
    b = math.sqrt(0.5 * (1.0 - fL)) * np.exp(-1j * delta)
    ket = np.zeros(9, dtype=np.complex128)
    # Basis ordering: |+1>=0, |0>=1, |-1>=2 -> |++>=0, |00>=4, |-->=8
    ket[0] = b
    ket[4] = a
    ket[8] = b
    rho = np.outer(ket, ket.conj())
    return rho


def fL_delta_from_amplitudes(h00: complex, hpp: complex) -> Tuple[float, float]:
    """Normalize without a ratio pole. Zero is a phase convention at either endpoint."""
    if not (np.isfinite(h00) and np.isfinite(hpp)) or h00 == hpp == 0:
        raise ValueError("Need finite amplitudes with nonzero rate")
    if hpp == 0:
        return 1.0, 0.0
    if h00 == 0:
        return 0.0, 0.0
    scale = max(abs(h00), abs(hpp))
    a, b = h00 / scale, hpp / scale
    fL = abs(a)**2 / (abs(a)**2 + 2 * abs(b)**2)
    return float(fL), float(np.angle(a * np.conj(b)))


def fL_delta_from_ratio(z: complex) -> Tuple[float, float]:
    """Convert a finite helicity ratio H00/H++ to f_L and its relative phase."""
    return fL_delta_from_amplitudes(z, 1.)


def ratio_from_gD_over_gS(gD_over_gS: complex, kappa: float, M_X: float, m1: float, m2: float) -> complex:
    """Exact helicity ratio H_00 / H_++ = kappa + (p^2 / (m1 m2)) * (g_D / g_S)."""
    # Using exact identity p^2 / (m1 m2) = m1 m2 (kappa^2 - 1) / M_X^2
    pref = (m1 * m2 * (kappa**2 - 1.0)) / (M_X**2)
    return kappa + pref * gD_over_gS


def analytic_qi_pure(fL: float, delta: float) -> Dict[str, float]:
    """Exact analytical formulas for pure 0++ -> VV state (f_L, delta)."""
    if not (0.0 <= fL <= 1.0 and math.isfinite(delta)):
        raise ValueError("Require a physical f_L and finite phase")
    fL = float(fL)
    # Dim I: Negativity, Entanglement Entropy, Concurrence (2412.13455)
    N_val = 0.5 * (1.0 - fL) + math.sqrt(max(0.0, 2.0 * fL * (1.0 - fL)))
    S_val = 0.0
    if fL > 1e-15:
        S_val -= fL * math.log(fL)
    if 1.0 - fL > 1e-15:
        S_val -= (1.0 - fL) * math.log(0.5 * (1.0 - fL))
    C3_val = math.sqrt(max(0.0, 1.0 + 2.0 * fL - 3.0 * fL**2))

    # Dim II: Fixed-basis CGLMP I3 (canonical helicity ordering (+,0,-))
    I3_fixed = 2.0 * (1.0 - fL) + 4.0 * math.sqrt(max(0.0, (2.0 / 3.0) * fL * (1.0 - fL))) * math.cos(delta)

    # Dim III: Decay-plane azimuthal interference witnesses & exact Weyl-Heisenberg Magic M2
    W_coschi = -(8.0 / 25.0) * math.sqrt(max(0.0, 2.0 * fL * (1.0 - fL))) * math.cos(delta)
    W_quad_coschi = -math.sqrt(max(0.0, 0.5 * fL * (1.0 - fL))) * math.cos(delta)
    W_cos2chi = 0.5 * (1.0 - fL)

    # Exact closed-form Weyl-Heisenberg M_2(f_L, delta)
    p_poly = 0.5 * (7.0 * fL**4 - 4.0 * fL**3 - 6.0 * fL**2 + 4.0 * fL + 1.0)
    p_phase = 2.0 * math.sqrt(2.0) * (fL ** 1.5) * ((1.0 - fL) ** 2.5) * math.cos(3.0 * delta)
    sigma4_over_9 = min(1.0, max(1e-300, p_poly + p_phase))
    M2_val = max(0.0, -math.log(sigma4_over_9))

    return {
        "f_L": fL,
        "delta_rad": float(delta),
        "cos_delta": float(math.cos(delta)),
        "sin_delta": float(math.sin(delta)),
        "negativity": float(N_val),
        "entropy_S": float(S_val),
        "concurrence_3": float(C3_val),
        "I3_fixed": float(I3_fixed),
        "W_coschi": float(W_coschi),
        "W_quad_coschi": float(W_quad_coschi),
        "W_cos2chi": float(W_cos2chi),
        "M2_magic": float(M2_val),
    }


F_ACIN = (11.0 - math.sqrt(33.0)) / 22.0


def build_I3_candidates(n_grid: int = 65) -> np.ndarray:
    """Store *settings*, not interpolated extrema, on the two-amplitude subspace.

    A local rephasing removes delta. In the orthonormal basis (|00>,
    (|++>+|-->)/sqrt(2)), each setting gives a 2x2 Hermitian quadratic form.
    Include identity and the simultaneous swap placing the larger Schmidt
    coefficients at the ends, regardless of optimizer convergence.
    """
    basis = np.zeros((9, 2))
    basis[4, 0] = 1.0
    basis[[0, 8], 1] = 1 / math.sqrt(2)
    bell = cglmp_bell_operator()
    settings = []

    def add(ua, ub):
        state = np.kron(ua, ub) @ basis
        if not np.allclose(state.conj().T @ state, np.eye(2), rtol=0, atol=1e-10):
            raise ValueError('Non-isometric CGLMP setting')
        settings.append((state.conj().T @ bell @ state).real)

    eye = np.eye(3)
    add(eye, eye)
    add(eye[[1, 0, 2]], eye[[1, 0, 2]])
    for idx, angle in enumerate(np.linspace(0, math.pi / 2, n_grid)):
        rho = pure_state_from_fL_delta(math.sin(angle)**2, 0.0)
        res = cglmp_I3(rho, optimize=True, n_starts=6, seed=42 + idx)
        add(res['U_A'], res['U_B'])
    return np.asarray(settings)


def reachable_I3(fL: float, settings: np.ndarray) -> float:
    """Largest attainable witness among the supplied settings at this exact fL."""
    amplitudes = np.array([math.sqrt(fL), math.sqrt(1 - fL)])
    values = np.einsum('i,nij,j->n', amplitudes, settings, amplitudes)
    return float(np.max(values))


def evaluate_qi_full(
    fL: float,
    delta: float,
    i3_settings: np.ndarray | None = None,
    refine_cglmp: bool = False,
) -> Dict[str, float]:
    """Compute all 4 QI dimensions using common/qi_observables.py and analytic cross-checks."""
    rho = pure_state_from_fL_delta(fL, delta)
    validate_rho(rho)
    an = analytic_qi_pure(fL, delta)

    N_lib = negativity(rho, (3, 3))
    rho_A = reduced_density_matrix(rho, (3, 3), keep=0)
    S_lib = von_neumann_entropy(rho_A)
    I3_canon_lib = cglmp_I3_canonical(rho)
    M2_lib = stabilizer_renyi_entropy_M2(rho, (3, 3))
    pur_lib = purity(rho)

    for key, value in (("negativity", N_lib), ("entropy_S", S_lib),
                       ("I3_fixed", I3_canon_lib), ("M2_magic", M2_lib)):
        if not abs(value - an[key]) < 1e-10:
            raise ArithmeticError(f"{key} mismatch: {value} vs {an[key]}")

    # All candidates below are actual settings on this state. In particular,
    # the simultaneous permutation is allowed for every value of the phase.
    t = math.sqrt(0.5 * (1 - fL))
    schmidt = cglmp_I3_pure_schmidt(math.sqrt(fL), t, t)
    i3_max = schmidt if i3_settings is None else reachable_I3(fL, i3_settings)
    if refine_cglmp or i3_settings is None:
        zero_phase = pure_state_from_fL_delta(fL, 0.0)
        direct = cglmp_I3(zero_phase, optimize=True, n_starts=16, seed=42)
        i3_max = max(i3_max, direct["I3_max"])
    if not max(I3_canon_lib, schmidt) - 1e-10 <= i3_max <= CGLMP_QUANTUM_MAX_VALUE + 1e-10:
        raise ArithmeticError(f"CGLMP bounds violated at f_L={fL}, delta={delta}")

    out = dict(an)
    out["I3_max"] = float(i3_max)
    out["purity"] = float(pur_lib)
    out["violates_bell_fixed"] = bool(I3_canon_lib > CGLMP_CLASSICAL_BOUND + 1e-9)
    out["violates_bell_opt"] = bool(i3_max > CGLMP_CLASSICAL_BOUND + 1e-9)
    return out


# =============================================================================
# 3. Reduced three-dimensional t-channel exchange ansatz for H_B2
# =============================================================================

def _ym_vertex_batch(k: np.ndarray, p: np.ndarray, eps_conj: np.ndarray) -> np.ndarray:
    """
    Vectorized Yang-Mills 3-vector vertex contracted with outgoing polarization eps*^beta:
      T_{alpha, mu} = V_{alpha, beta, mu}(k, p) * eps*^beta
    k: shape (N, 4), p: shape (4,), eps_conj: shape (4,) complex
    Returns: shape (N, 4, 4) complex (lower indices alpha, mu).
    """
    kp_low = (k + p[None, :]) @ ETA4        # (N, 4)
    k2p_low = (k - 2.0 * p[None, :]) @ ETA4 # (N, 4)
    p2k = p[None, :] - 2.0 * k              # (N, 4)
    e_low = ETA4 @ eps_conj                 # (4,)
    p2k_dot_e = (p2k @ ETA4) @ eps_conj     # (N,)
    # outer(e_low, kp_low) + outer(k2p_low, e_low) + p2k_dot_e * ETA4
    T = (
        e_low[None, :, None] * kp_low[:, None, :]
        + k2p_low[:, :, None] * e_low[None, None, :]
        + p2k_dot_e[:, None, None] * ETA4[None, :, :]
    )
    return T


def compute_t_channel_Kstar_loop(
    M_X: float,
    m1: float,
    m2: float,
    mK: float = 0.89383,
    GammaK: float = 0.05055,
    m_ex: float = 0.89383,
    qmax: float = 0.95,
    nk: int = 96,
    nct: int = 24,
) -> Dict[str, Any]:
    """
    Reduced 3D model, not a covariant loop integral:
        X(0++) -> K*(k1) Kbar*(k2) --(t-channel K* exchange)--> V1(p1) V2(p2)
    Use M_X/2 for each off-shell numerator momentum and omega_k in the
    reduced scalar resolvent. Do not put both numerator momenta on shell: that
    would fail energy closure except at the two-particle cut.
    """
    kin = check_onshell_kinematics("t-loop", M_X, m1, m2)
    E1, E2, p = kin["E1_GeV"], kin["E2_GeV"], kin["p_GeV"]
    p1 = np.array([E1, 0.0, 0.0, p], dtype=np.float64)
    p2 = np.array([E2, 0.0, 0.0, -p], dtype=np.float64)

    eps1_0 = np.array([p / m1, 0.0, 0.0, E1 / m1], dtype=np.complex128)
    eps2_0 = np.array([p / m2, 0.0, 0.0, -E2 / m2], dtype=np.complex128)
    eps1_p = np.array([0.0, -1.0 / math.sqrt(2.0), +1j / math.sqrt(2.0), 0.0], dtype=np.complex128)
    eps2_p = np.array([0.0, +1.0 / math.sqrt(2.0), +1j / math.sqrt(2.0), 0.0], dtype=np.complex128)

    xk, wk = np.polynomial.legendre.leggauss(nk)
    ks = 0.5 * qmax * (xk + 1.0)
    wks = 0.5 * qmax * wk
    cts, wcts = np.polynomial.legendre.leggauss(nct)
    phis = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    wphi = 2.0 * np.pi / len(phis)

    # Meshgrid over (k, ct, phi)
    K, CT, PHI = np.meshgrid(ks, cts, phis, indexing="ij")
    WK, WCT, _ = np.meshgrid(wks, wcts, np.ones_like(phis), indexing="ij")
    K = K.ravel()
    CT = CT.ravel()
    PHI = PHI.ravel()
    ST = np.sqrt(np.maximum(0.0, 1.0 - CT**2))

    W = np.sqrt(K**2 + mK**2)
    s = M_X**2
    denom_s = s - (2.0 * W - 1j * GammaK) ** 2
    WT = (K**2 * WK.ravel() * WCT.ravel() * wphi / (2.0 * np.pi) ** 3) / (W * denom_s)

    kx = K * ST * np.cos(PHI)
    ky = K * ST * np.sin(PHI)
    kz = K * CT
    k0 = np.full_like(K, M_X / 2)
    k1 = np.stack([k0, kx, ky, kz], axis=-1)
    k2 = np.stack([k0, -kx, -ky, -kz], axis=-1)

    # Spin-sum propagator contraction S^{alpha, rho} = P1^{alpha, lam} g_{lam, tau} P2^{tau, rho}
    P1 = -ETA4[None, :, :] + np.einsum("ni,nj->nij", k1, k1) / (mK**2)
    P2 = -ETA4[None, :, :] + np.einsum("ni,nj->nij", k2, k2) / (mK**2)
    S_ar = np.einsum("nal,lt,ntr->nar", P1, ETA4, P2)

    q = k1 - p1[None, :]
    routing_error = float(np.max(np.abs(q - (p2[None, :] - k2))))
    if routing_error > 1e-12:
        raise ArithmeticError("Inconsistent exchange momentum at the two vertices")
    q2 = q[:, 0] ** 2 - q[:, 1] ** 2 - q[:, 2] ** 2 - q[:, 3] ** 2
    D_mn = (-ETA4[None, :, :] + np.einsum("ni,nj->nij", q, q) / (m_ex**2)) / (q2 - m_ex**2)[:, None, None]

    T1_0 = _ym_vertex_batch(k1, p1, eps1_0)
    T2_0 = _ym_vertex_batch(k2, p2, eps2_0)
    amp_0 = np.einsum("bar,bam,bmn,brn->b", S_ar, T1_0, D_mn, T2_0)

    T1_p = _ym_vertex_batch(k1, p1, eps1_p)
    T2_p = _ym_vertex_batch(k2, p2, eps2_p)
    amp_p = np.einsum("bar,bam,bmn,brn->b", S_ar, T1_p, D_mn, T2_p)

    H00_t = complex(np.sum(WT * amp_0))
    Hpp_t = complex(np.sum(WT * amp_p))
    G_scalar = complex(np.sum(WT))

    # Off-shell k_i^2 need not equal mK^2; contract rather than using
    # the on-shell shortcut 2 + (k1.k2/mK^2)^2.
    spin_trace = np.einsum("nar,ar->n", S_ar, ETA4)
    G_contact = complex(np.sum(WT * spin_trace))

    # Extract equivalent g_D / g_S of the pure t-channel loop:
    # H00/Hpp = kappa + pref * (g_D/g_S)
    r_t = H00_t / Hpp_t
    kappa = kin["kappa"]
    pref = (m1 * m2 * (kappa**2 - 1.0)) / (M_X**2)
    gD_over_gS_t = (r_t - kappa) / pref if pref > 1e-12 else 0.0j

    return {
        "max_routing_error_GeV": routing_error,
        "H00_t": H00_t,
        "Hpp_t": Hpp_t,
        "G_scalar": G_scalar,
        "G_contact": G_contact,
        "ratio_pure_t": r_t,
        "gD_over_gS_pure_t": gD_over_gS_t,
        "kappa": kappa,
    }


# =============================================================================
# 4. Competing Structural Hypotheses H_B1 .. H_B4 (Exact Formulas & Scans)
# =============================================================================

def eval_HB1_glueball(
    M_X: float,
    m1: float,
    m2: float,
    dM_plus: float,
    dM_minus: float,
    i3_settings: np.ndarray,
) -> Dict[str, Any]:
    """
    H_B1: Pure scalar glueball G V_{mu nu} V^{mu nu} + subleading finite-size / higher-dim
    operator correction xi_G * m1 m2 (eps1*.eps2*) and small unitarity FSI phase phi_G:
        H_00 / H_++ = ((1 + xi_G * kappa) / (kappa + xi_G)) * exp(i phi_G).
    """
    kin0 = check_onshell_kinematics("H_B1", M_X, m1, m2)
    kappa0 = kin0["kappa"]
    z_lead = complex(1.0 / kappa0, 0.0)
    lead = evaluate_qi_full(*fL_delta_from_ratio(z_lead), i3_settings=i3_settings, refine_cglmp=True)

    # Full uncertainty scan: xi_G in [-0.25, +0.25], phi_G in [-0.25, +0.25] rad, M_X +/- dM
    pts = []
    M_vals = [M_X - dM_minus, M_X, M_X + dM_plus]
    xi_vals = np.linspace(-0.25, 0.25, 11)
    phi_vals = np.linspace(-0.25, 0.25, 9)
    for m_cur in M_vals:
        kap = check_onshell_kinematics("H_B1_scan", m_cur, m1, m2)["kappa"]
        for xi in xi_vals:
            for phi in phi_vals:
                z = ((1.0 + xi * kap) / (kap + xi)) * np.exp(1j * phi)
                pts.append(evaluate_qi_full(*fL_delta_from_ratio(z), i3_settings=i3_settings))
    return {
        "benchmark_leading": lead,
        "scan_summary": summarize_scan(pts),
        "points": pts,
    }


def eval_HB2_molecule(
    M_X: float,
    m1: float,
    m2: float,
    channel_tag: str,
    data_b: Dict[str, Any],
    i3_settings: np.ndarray,
) -> Dict[str, Any]:
    """
    H_B2: Dynamically generated vector-vector molecule (Geng & Oset 0812.1199):
      - Benchmark 2a: Pure non-derivative contact operator V_mu V^mu (g_D = 0 => H00/Hpp = kappa)
      - Benchmark 2b: Illustrative in-phase contact + reduced K* exchange kernel with
        q_max in [0.85, 1.05] GeV, g = M_rho / (2 f_pi) = 4.1693, plus coupled-channel
        pseudoscalar-box unitarity phase uncertainty |delta_box| <= 0.20 rad.
    """
    kin0 = check_onshell_kinematics("H_B2", M_X, m1, m2)
    kappa0 = kin0["kappa"]
    contact_bench = evaluate_qi_full(*fL_delta_from_ratio(complex(kappa0, 0.0)), i3_settings=i3_settings, refine_cglmp=True)

    # Magnitude prior inspired by potentials in 0812.1199, not a helicity fit:
    # Table V (S=0, I=0, J=0): V_contact(K*K* -> ww) = -2 g^2, (w phi) = +4 g^2, (phi phi) = -4 g^2
    # Table XVIII (t+u exchange at threshold):
    #   V_tu(K*K* -> ww) = -g^2 (2 m_w^2 + 2 m_K*^2 - 3s)/(2 m_K*^2)
    #   V_tu(K*K* -> phi phi) = g^2 (-2 m_phi^2 - 2 m_K*^2 + 3s)/m_K*^2
    #   V_tu(K*K* -> w phi) = g^2 (m_phi^2 + m_w^2 + 2 m_K*^2 - 3s)/m_K*^2
    mK = data_b["papers"]["0812.1199"]["input_parameters"]["masses_MeV"]["M_Kstar"] / 1000.0
    GammaK = data_b["papers"]["0812.1199"]["input_parameters"]["masses_MeV"]["Gamma_Kstar"] / 1000.0
    s = M_X**2
    if channel_tag == "ww":
        c_cont = -2.0
        v_tu_eff = -(2.0 * m1**2 + 2.0 * mK**2 - 3.0 * s) / (2.0 * mK**2)
    elif channel_tag == "phiphi":
        c_cont = -4.0
        v_tu_eff = (-2.0 * m1**2 - 2.0 * mK**2 + 3.0 * s) / (mK**2)
    elif channel_tag == "wphi":
        c_cont = +4.0
        v_tu_eff = (m1**2 + m2**2 + 2.0 * mK**2 - 3.0 * s) / (mK**2)
    else:  # K*K*bar
        c_cont = +6.0
        v_tu_eff = (4.0 * mK**2 - 3.0 * s) / (mK**2)

    # Compute reduced exchange kernel across qmax in [0.85, 0.90, 0.95, 1.00, 1.05] GeV
    qmax_vals = [0.85, 0.90, 0.95, 1.00, 1.05]
    t_loop_table = []
    pts = []

    # At center qmax=0.95 GeV: combine contact + t-channel using an assumed magnitude weight
    # w_t = |V_tu| / (|V_contact| + |V_tu|) from Geng-Oset Tables V & XVIII, and scan w_t in [0, 1]
    # to cover both pure contact, nominal contact+t-exchange, and pure t-exchange limits!
    w_t_nominal = abs(v_tu_eff) / (abs(c_cont) + abs(v_tu_eff))

    center_combined = None
    for qmax in qmax_vals:
        tl = compute_t_channel_Kstar_loop(M_X, m1, m2, mK=mK, GammaK=GammaK, m_ex=mK, qmax=qmax)
        r_t = tl["ratio_pure_t"]
        t_loop_table.append({
            "qmax_GeV": qmax,
            "max_routing_error_GeV": tl["max_routing_error_GeV"],
            "ratio_pure_t_real": float(r_t.real),
            "ratio_pure_t_imag": float(r_t.imag),
            "fL_pure_t": float(fL_delta_from_ratio(r_t)[0]),
            "delta_pure_t_rad": float(fL_delta_from_ratio(r_t)[1]),
            "gD_over_gS_pure_t_real": float(tl["gD_over_gS_pure_t"].real),
            "gD_over_gS_pure_t_imag": float(tl["gD_over_gS_pure_t"].imag),
        })
        # Combined amplitude: H = (1 - w_t) * H_contact + w_t * H_t_normalized
        # where H_contact has (H00, Hpp) = (kappa, 1) and H_t_normalized has (r_t, 1)
        # Scan w_t around w_t_nominal (0.0 to 1.0) and coupled-channel box FSI phase in [-0.20, +0.20] rad
        for w_t in [0.0, 0.5 * w_t_nominal, w_t_nominal, min(1.0, 1.3 * w_t_nominal), 1.0]:
            z_base = (1.0 - w_t) * kappa0 + w_t * r_t
            for phi_box in np.linspace(-0.20, 0.20, 5):
                z = z_base * np.exp(1j * phi_box)
                qi_pt = evaluate_qi_full(*fL_delta_from_ratio(z), i3_settings=i3_settings)
                pts.append(qi_pt)
            if abs(qmax - 0.95) < 1e-6 and abs(w_t - w_t_nominal) < 1e-9:
                center_combined = evaluate_qi_full(*fL_delta_from_ratio(z_base), i3_settings=i3_settings, refine_cglmp=True)

    # Counterexample to an unconditional separation claim. If the relative
    # transverse amplitude a is complex, z=(kappa+a*r_t)/(1+a) can equal the
    # field-strength benchmark exactly. Report the cancellation cost as well.
    center = t_loop_table[qmax_vals.index(0.95)]
    rt = complex(center["ratio_pure_t_real"], center["ratio_pure_t_imag"])
    target = 1.0 / kappa0
    a = (kappa0 - target) / (target - rt)
    matched = (kappa0 + a * rt) / (1.0 + a)
    coherent_example = {
        "relative_magnitude": float(abs(a)), "relative_phase_rad": float(np.angle(a)),
        "coherent_to_incoherent_rate": float((abs(kappa0 + a*rt)**2 + 2*abs(1+a)**2)
                                             / (kappa0**2 + 2 + abs(a)**2 * (abs(rt)**2 + 2))),
        "f_L": fL_delta_from_ratio(matched)[0], "cos_delta": math.cos(np.angle(matched)),
        "abs_z_minus_target": float(abs(matched - target)),
    }
    return {
        "assumptions": "3D reduced exchange, k0=M/2; in-phase transverse weights, final phase scanned separately",
        "relaxed_phase_counterexample_qmax095": coherent_example,
        "benchmark_contact": contact_bench,
        "benchmark_contact_plus_t_qmax095": center_combined,
        "w_t_magnitude_prior": float(w_t_nominal),
        "t_channel_loop_scan": t_loop_table,
        "scan_summary": summarize_scan(pts),
        "points": pts,
    }


def _amplitudes_3P0_NR(p: float, beta: float, radial_n: int = 1) -> Tuple[float, float]:
    """
    Normalized oscillator benchmark, using H_++ >= 0 as phase convention:
      - 1^3P_0 -> 1^3S_1 + 1^3S_1: (3 beta^2 + 2 p^2) / (3 beta^2 - 2 p^2)
      - 2^3P_0 -> 1^3S_1 + 1^3S_1: (45 beta^4 + 36 beta^2 p^2 - 4 p^4) / (45 beta^4 - 48 beta^2 p^2 + 4 p^4)
    """
    x = (p / beta) ** 2
    if radial_n == 1:
        num = 3.0 + 2.0 * x
        den = 3.0 - 2.0 * x
    else:
        num = 45.0 + 36.0 * x - 4.0 * x**2
        den = 45.0 - 48.0 * x + 4.0 * x**2
    norm = math.hypot(num, math.sqrt(2)*den)
    return math.copysign(1., den) * num / norm, abs(den) / norm


def eval_HB3_mixed_glueball_qqbar(
    M_X: float,
    m1: float,
    m2: float,
    resonance_tag: str,
    channel_tag: str,
    data_b: Dict[str, Any],
    i3_settings: np.ndarray,
) -> Dict[str, Any]:
    """
    H_B3: Glueball - qqbar mixed state inspired by hep-ph/0607206 & 2103.09680 + 3P0 SHO model.
    Explicitly separates TWO regimes to quantify Gap-B:
      1. `tight_CCL_NR_real`: CCL-2006 (for f0(1710)) or Sarantsev-2021 (for f0(2100)) mixing
         with direct NR 3P0 matching, beta_HO in [0.35, 0.45] GeV, real relative phase phi_Gq in {0, pi}.
      2. `full_GapB_matching_scan`: Full Gap-B uncertainty scanning ALL mixing matrices
         (CCL-2006, LW-1999, BP-1998, CZ-2005 / Sarantsev-2021), beta_HO in [0.35, 0.45] GeV,
         relativistic matching parameter lambda_rel in [0, 1] interpolating between NR 3P0
         (longitudinal-enhanced) and Ward-identity relativistic quark-triangle (transverse 1/kappa),
         AND unfixed strong glueball-qqbar phase phi_Gq in [-pi, pi].
    """
    kin0 = check_onshell_kinematics("H_B3", M_X, m1, m2)
    kappa = kin0["kappa"]
    p = kin0["p_GeV"]
    radial_n = 1 if resonance_tag == "f0_1710" else 2

    # Use tabulated mixing coefficients for 1710 and explicit examples for 2100.
    ccl = data_b["papers"]["hep-ph/0607206"]
    if resonance_tag == "f0_1710":
        mixings = {
            "CCL_2006": ccl["CCL_2006_mixing_matrix_Eq_wf"]["f0_1710"],
            "LW_1999": ccl["comparison_mixing_matrices_Appendix_A"]["Lee_Weingarten_1999"]["f0_1710"],
            "BP_1998": ccl["comparison_mixing_matrices_Appendix_A"]["Burakovsky_Page_1998"]["f0_1710"],
            "CZ_2005": ccl["comparison_mixing_matrices_Appendix_A"]["Close_Zhao_2005"]["f0_1710"],
        }
    else:
        # For f_0(2100), illustrative weights inspired by radiative yields in 2103.09680,
        # not mixing amplitudes measured by that analysis.
        mixings = {
            "Sarantsev_lowG": {"N": 0.25, "S": 0.88, "G": 0.40},
            "Sarantsev_midG": {"N": 0.25, "S": 0.78, "G": 0.57},
            "Sarantsev_highG": {"N": 0.25, "S": 0.65, "G": 0.72},
        }

    # Coupling projection of |N>, |S>, |G> to V1 V2:
    #   omega omega couples to |N> (OZI-allowed) and |G> (flavor singlet); |S> -> ww is OZI-suppressed.
    #   phi phi couples to |S> (OZI-allowed) and |G> (flavor singlet); |N> -> phiphi is OZI-suppressed.
    #   omega phi is doubly-OZI suppressed for pure N/S, couples primarily via |G> (or small OZI violation).
    #   K* Kbar* couples to both (N/sqrt(2) + S) and |G>.
    def q_weight(m: Dict[str, float]) -> float:
        if channel_tag == "ww":
            return abs(m["N"])
        elif channel_tag == "phiphi":
            return abs(m["S"])
        elif channel_tag == "wphi":
            # Doubly OZI-suppressed: quarkonium amplitude suppressed by OZI factor ~0.15
            return 0.15 * math.sqrt(m["N"]**2 + m["S"]**2)
        else:
            return 0.5 * abs(m["N"] / math.sqrt(2.0) + m["S"])

    # Normalized helicity vector helper: (H00, Hpp) with |H00|^2 + 2|Hpp|^2 = 1
    def norm_vec(r: complex) -> Tuple[complex, complex]:
        nrm = math.sqrt(abs(r) ** 2 + 2.0)
        return r / nrm, 1.0 / nrm

    H00_G, Hpp_G = norm_vec(1.0 / kappa)

    # 1. Tight NR-matched benchmark (CCL_2006 for f0(1710), Sarantsev_midG for f0(2100)), real phase,
    #    relative decay amplitude scale rho_qG = |A_q| / |A_G| in [0.5, 2.0]
    tight_pts = []
    primary_mix = mixings["CCL_2006"] if resonance_tag == "f0_1710" else mixings["Sarantsev_midG"]
    alpha_G0 = abs(primary_mix["G"])
    alpha_q0 = q_weight(primary_mix)
    beta_vals = np.linspace(0.35, 0.45, 7)

    for beta in beta_vals:
        H00_q, Hpp_q = _amplitudes_3P0_NR(p, beta, radial_n)
        for rho_qG in [0.5, 1.0, 2.0]:
            w_q = alpha_q0 * rho_qG
            w_G = alpha_G0
            for sign_rel in [+1.0, -1.0]:
                H00 = w_G * H00_G + sign_rel * w_q * H00_q
                Hpp = w_G * Hpp_G + sign_rel * w_q * Hpp_q
                # Assumed rate cut: remove >85% destructive cancellation
                if (abs(H00) ** 2 + 2.0 * abs(Hpp) ** 2) < 0.15 * (w_G**2 + w_q**2):
                    continue
                tight_pts.append(evaluate_qi_full(*fL_delta_from_amplitudes(H00, Hpp), i3_settings=i3_settings))

    # 2. Full Gap-B scan: all mixing matrices x beta_HO x relativistic matching lambda_rel in [0, 1]
    #    x rho_qG in [0.5, 2.0] x unfixed strong phase phi_Gq in [-pi, pi]
    full_pts = []
    for mix in mixings.values():
        alpha_G = abs(mix["G"])
        alpha_q = q_weight(mix)
        for beta in [0.35, 0.40, 0.45]:
            H00_nr, Hpp_nr = _amplitudes_3P0_NR(p, beta, radial_n)
            # Relativistic matching interpolation for qqbar -> VV:
            # lambda_rel = 0: pure NR 3P0 (H00/Hpp = r_nr)
            # lambda_rel = 1: assumed transverse operator endpoint (H00/Hpp = 1/kappa)
            # intermediate lambda_rel: illustrative amplitude interpolation
            for lam_rel in [0.0, 0.35, 0.7, 1.0]:
                H00_q = (1.0 - lam_rel) * H00_nr + lam_rel * H00_G
                Hpp_q = (1.0 - lam_rel) * Hpp_nr + lam_rel * Hpp_G
                nrm_q = math.sqrt(abs(H00_q) ** 2 + 2.0 * abs(Hpp_q) ** 2)
                H00_q, Hpp_q = H00_q / nrm_q, Hpp_q / nrm_q
                for rho_qG in [0.5, 1.0, 2.0]:
                    w_q = alpha_q * rho_qG
                    w_G = alpha_G
                    for phi_Gq in np.linspace(-np.pi, np.pi, 13, endpoint=False):
                        H00 = w_G * H00_G + w_q * np.exp(1j * phi_Gq) * H00_q
                        Hpp = w_G * Hpp_G + w_q * np.exp(1j * phi_Gq) * Hpp_q
                        # Assumed rate cut: reject fine-tuned destructive cancellations
                        if (abs(H00) ** 2 + 2.0 * abs(Hpp) ** 2) < 0.15 * (w_G**2 + w_q**2):
                            continue
                        full_pts.append(evaluate_qi_full(*fL_delta_from_amplitudes(H00, Hpp), i3_settings=i3_settings))

    # Pure 3P0 reference point (beta = 0.40 GeV, no glueball)
    ref = _amplitudes_3P0_NR(p, 0.40, radial_n)
    pure_3p0_ref = evaluate_qi_full(*fL_delta_from_amplitudes(*ref), i3_settings=i3_settings, refine_cglmp=True)

    return {
        "pure_3P0_beta040_ref": pure_3p0_ref,
        "tight_CCL_NR_summary": summarize_scan(tight_pts),
        "full_GapB_summary": summarize_scan(full_pts),
        "tight_points": tight_pts,
        "full_points": full_pts,
    }


def eval_HB4_tetraquark(
    M_X: float,
    m1: float,
    m2: float,
    i3_settings: np.ndarray,
) -> Dict[str, Any]:
    """
    H_B4: Compact diquark-antidiquark tetraquark [qs][qbar sbar] via a factorized Fierz-inspired
    covariant projection:
        H_++(theta_diq, r_T) = (sqrt(3)/2) cos(theta_diq) * (1 + r_T * kappa)/(1 + r_T) - (1/2) sin(theta_diq)
        H_00(theta_diq, r_T) = (sqrt(3)/2) cos(theta_diq) * (kappa + r_T)/(1 + r_T)     - (1/2) sin(theta_diq) * kappa
    where r_T = (f_V^T / f_V)^2 in [0.50, 0.70] (lattice QCD: f_V^T/f_V ~ 0.72-0.80; NR limit r_T = 1).
    Reports BOTH:
      - `rate_cut`: omitting the assumed cancellation region |H00|^2 + 2|Hpp|^2 < 0.15
        (heuristic, not fitted to observed widths).
      - `full_GapB_matching` (same rate cut): including non-factorizable relativistic matching delta_match in [-0.30, +0.30]
        and small FSI phase |phi_T| <= 0.30 rad (Gap-B matching audit!).
    """
    kin0 = check_onshell_kinematics("H_B4", M_X, m1, m2)
    kappa = kin0["kappa"]

    # Reference pure scalar diquark (theta=0, r_T=0.58) and pure axial-vector diquark (theta=pi/2)
    r_sc = (kappa + 0.58) / (1.0 + 0.58 * kappa)
    ref_scalar_diq = evaluate_qi_full(*fL_delta_from_ratio(complex(r_sc, 0.0)), i3_settings=i3_settings, refine_cglmp=True)
    ref_axial_diq = evaluate_qi_full(*fL_delta_from_ratio(complex(kappa, 0.0)), i3_settings=i3_settings, refine_cglmp=True)

    cal_pts = []
    full_pts = []
    thetas = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 73)
    rT_vals = [0.50, 0.58, 0.70, 1.00]

    for theta in thetas:
        ct, st = math.cos(theta), math.sin(theta)
        for rT in rT_vals:
            Hpp_0 = 0.5 * math.sqrt(3.0) * ct * (1.0 + rT * kappa) / (1.0 + rT) - 0.5 * st
            H00_0 = 0.5 * math.sqrt(3.0) * ct * (kappa + rT) / (1.0 + rT) - 0.5 * st * kappa
            rate = abs(H00_0) ** 2 + 2.0 * abs(Hpp_0) ** 2
            # Rate-cut Fierz ansatz (real tree-level + lattice r_T)
            if rate >= 0.15:
                cal_pts.append(evaluate_qi_full(*fL_delta_from_amplitudes(H00_0, Hpp_0), i3_settings=i3_settings))
            # Full Gap-B band with non-factorizable matching & small FSI phase
            for d_match in [-0.30, 0.0, +0.30]:
                for phi_T in [-0.30, 0.0, +0.30]:
                    # Non-factorizable matching shifts g_D/g_S (i.e. shifts H00/Hpp by d_match*(kappa - 1/kappa))
                    H00_m = H00_0 + d_match * (kappa - 1.0 / kappa) * Hpp_0
                    rate_m = abs(H00_m) ** 2 + 2.0 * abs(Hpp_0) ** 2
                    if rate_m >= 0.15:
                        state = fL_delta_from_amplitudes(H00_m * np.exp(1j * phi_T), Hpp_0)
                        full_pts.append(evaluate_qi_full(*state, i3_settings=i3_settings))

    return {
        "ref_scalar_diquark_rT058": ref_scalar_diq,
        "ref_axial_diquark": ref_axial_diq,
        "rate_cut_summary": summarize_scan(cal_pts),
        "full_GapB_matching_summary": summarize_scan(full_pts),
        "rate_cut_points": cal_pts,
        "full_points": full_pts,
    }


def summarize_scan(pts: List[Dict[str, float]]) -> Dict[str, Any]:
    keys = ["f_L", "cos_delta", "negativity", "entropy_S", "concurrence_3",
            "I3_fixed", "I3_max", "M2_magic", "W_coschi", "W_cos2chi"]
    out: Dict[str, Any] = {"n_points": len(pts)}
    for k in keys:
        arr = np.array([p[k] for p in pts], dtype=np.float64)
        out[k] = {
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "median": float(np.median(arr)),
        }
    return out


# =============================================================================
# 5. Finite-Width / Upper-Tail Averaging & Cross-Flavor Scaling Delta N_f
# =============================================================================

def bw_mass_averaged_qi(
    M0: float,
    Gamma0: float,
    m1: float,
    m2: float,
    model_ratio_fn,
    M_max: float,
    gamma1: float = 0.0,
    gamma2: float = 0.0,
    nM: int = 80,
) -> Dict[str, Any]:
    """
    Compute phase-space x Breit-Wigner weighted incoherently averaged density matrix
    rho_avg = int dM w(M) rho(M) / int dM w(M) across the resonance lineshape (and for K*K*bar,
    finite-width double-BW smearing of m1, m2!).
    Note: incoherent averaging over invariant mass M slightly reduces purity Tr(rho^2) < 1!
    """
    if min(gamma1, gamma2) < 0 or Gamma0 <= 0 or nM < 2:
        raise ValueError("Invalid widths or mass grid")
    if M_max <= m1 + m2 - 2 * (gamma1 + gamma2) + (0.005 if gamma1 or gamma2 else 1e-4):
        raise ValueError("Empty BW mass range")
    if gamma1 == gamma2 == 0:
        M_min = m1 + m2 + 1e-4
        Ms = np.linspace(M_min, M_max, nM)
        rho_sum = np.zeros((9, 9), dtype=np.complex128)
        w_sum = 0.0
        M_eff_num = 0.0
        kappa_eff_num = 0.0
        fL_eff_num = 0.0
        for M in Ms:
            kin = check_onshell_kinematics("bw", float(M), m1, m2)
            p = kin["p_GeV"]
            # Relativistic BW x 2-body phase space (p / M^2)
            bw2 = 1.0 / ((M**2 - M0**2) ** 2 + (M0 * Gamma0) ** 2)
            z = model_ratio_fn(float(M), m1, m2, kin["kappa"], p)
            # No extra mass-dependent helicity intensity is assumed.
            w = (p / (M**2)) * bw2
            fL, delta = fL_delta_from_ratio(z)
            rho_sum += w * pure_state_from_fL_delta(fL, delta)
            w_sum += w
            M_eff_num += w * M
            kappa_eff_num += w * kin["kappa"]
            fL_eff_num += w * fL
        if not np.isfinite(w_sum) or w_sum <= 0:
            raise ValueError("No positive spectral weight in mass range")
        rho_avg = rho_sum / w_sum
        M_eff = M_eff_num / w_sum
        kappa_eff = kappa_eff_num / w_sum
        fL_eff = fL_eff_num / w_sum
    else:
        # Finite-width smearing of m1, m2 (for K* Kbar*) over [m_i - 2 Gamma_i, m_i + 2 Gamma_i]
        m1s = np.linspace(m1 - 2.0 * gamma1, m1 + 2.0 * gamma1, 11 if gamma1 else 1)
        m2s = np.linspace(m2 - 2.0 * gamma2, m2 + 2.0 * gamma2, 11 if gamma2 else 1)
        Ms = np.linspace(min(m1s) + min(m2s) + 0.005, M_max, 36)
        rho_sum = np.zeros((9, 9), dtype=np.complex128)
        w_sum = 0.0
        M_eff_num = 0.0
        kappa_eff_num = 0.0
        fL_eff_num = 0.0
        for ma in m1s:
            bwa = (ma * gamma1) / ((ma**2 - m1**2) ** 2 + (m1 * gamma1) ** 2) if gamma1 else 1.0
            for mb in m2s:
                bwb = (mb * gamma2) / ((mb**2 - m2**2) ** 2 + (m2 * gamma2) ** 2) if gamma2 else 1.0
                for M in Ms:
                    if M <= ma + mb + 1e-3:
                        continue
                    kin = check_onshell_kinematics("bw_smear", float(M), float(ma), float(mb))
                    p = kin["p_GeV"]
                    bwX = 1.0 / ((M**2 - M0**2) ** 2 + (M0 * Gamma0) ** 2)
                    z = model_ratio_fn(float(M), float(ma), float(mb), kin["kappa"], p)
                    w = bwa * bwb * (p / (M**2)) * bwX
                    fL, delta = fL_delta_from_ratio(z)
                    rho_sum += w * pure_state_from_fL_delta(fL, delta)
                    w_sum += w
                    M_eff_num += w * M
                    kappa_eff_num += w * kin["kappa"]
                    fL_eff_num += w * fL
        if not np.isfinite(w_sum) or w_sum <= 0:
            raise ValueError("No positive spectral weight in mass range")
        rho_avg = rho_sum / w_sum
        M_eff = M_eff_num / w_sum
        kappa_eff = kappa_eff_num / w_sum
        fL_eff = fL_eff_num / w_sum

    validate_rho(rho_avg)
    N_avg = negativity(rho_avg, (3, 3))
    S_avg = von_neumann_entropy(reduced_density_matrix(rho_avg, (3, 3), keep=0))
    I3_res = cglmp_I3(rho_avg, optimize=True, n_starts=12, seed=101)
    M2_avg = stabilizer_renyi_entropy_M2(rho_avg, (3, 3))
    pur_avg = purity(rho_avg)

    return {
        "M_eff_GeV": float(M_eff),
        "kappa_eff": float(kappa_eff),
        "f_L_avg": float(fL_eff),
        "negativity": float(N_avg),
        "entropy_S": float(S_avg),
        "I3_fixed": float(I3_res["I3_canonical"]),
        "I3_max": float(I3_res["I3_max"]),
        "M2_magic": float(M2_avg),
        "purity": float(pur_avg),
    }


# =============================================================================
# 6. Dim IV: Incoherent Background / Overlapping Resonance Purity Degradation
# =============================================================================

def build_background_states() -> Dict[str, np.ndarray]:
    """
    Construct physical competing-state density matrices in the {|+1>, |0>, |-1>}^{x 2} basis:
      - `isotropic`: maximally mixed non-resonant VV background I_9 / 9
      - `pseudoscalar_0mp`: pure 0-+ -> VV state (e.g. eta(2100) / eta(2225) in BESIII 1602.01523):
            H_00 = 0, H_++ = -H_-- => |psi_{0-+}> = (|++> - |-->)/sqrt(2)
      - `tensor_f2_unpol`: unpolarized 2++ -> VV S-wave (L=0, S=2) averaged over M_J = -2..+2:
            Exact Clebsch-Gordan mixture of the 5 M_J spin-2 substates of 1 x 1!
    """
    rho_iso = np.eye(9, dtype=np.complex128) / 9.0

    ket_0mp = np.zeros(9, dtype=np.complex128)
    ket_0mp[0] = 1.0 / math.sqrt(2.0)
    ket_0mp[8] = -1.0 / math.sqrt(2.0)
    rho_0mp = np.outer(ket_0mp, ket_0mp.conj())

    # Construct exact spin-2 projector P_{S=2} in |m1, m2> basis, then transform particle 2 by R_y(pi)
    # R_y(pi) in {|+1>, |0>, |-1>} basis: |+1>->|-1>, |0>->-|0>, |-1>->|+1>
    Ry_pi = np.array([[0, 0, 1], [0, -1, 0], [1, 0, 0]], dtype=np.complex128)
    # 5 orthonormal |S=2, M> states in common z-basis (indices 0:+1, 1:0, 2:-1):
    s2_kets = []
    # M = +2: |+, +>
    v = np.zeros(9, complex); v[0] = 1.0; s2_kets.append(v)
    # M = +1: (|+, 0> + |0, +>)/sqrt(2)
    v = np.zeros(9, complex); v[1] = 1 / math.sqrt(2); v[3] = 1 / math.sqrt(2); s2_kets.append(v)
    # M = 0: (|+ -> + 2|0 0> + |- +>)/sqrt(6)
    v = np.zeros(9, complex); v[2] = 1 / math.sqrt(6); v[4] = 2 / math.sqrt(6); v[6] = 1 / math.sqrt(6); s2_kets.append(v)
    # M = -1: (|0 -> + |- 0>)/sqrt(2)
    v = np.zeros(9, complex); v[5] = 1 / math.sqrt(2); v[7] = 1 / math.sqrt(2); s2_kets.append(v)
    # M = -2: |- ->
    v = np.zeros(9, complex); v[8] = 1.0; s2_kets.append(v)

    U_rot = np.kron(np.eye(3, dtype=np.complex128), Ry_pi.conj().T)
    rho_f2 = np.zeros((9, 9), dtype=np.complex128)
    for ket in s2_kets:
        k_hel = U_rot @ ket
        rho_f2 += np.outer(k_hel, k_hel.conj()) / 5.0
    validate_rho(rho_f2)
    return {"isotropic": rho_iso, "pseudoscalar_0mp": rho_0mp, "tensor_f2_unpol": rho_f2}


def purity_degradation_analysis(fL_sig: float, delta_sig: float, bg_states: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """
    Evaluate Negativity, I3_max, Magic M2, and Purity Tr(rho^2) as signal purity p_sig varies
    in [0, 1] for three physical contamination channels:
      (a) isotropic non-resonant VV background (I_9/9)
      (b) overlapping 0-+ pseudoscalar (eta(2100)/eta(2225) in BESIII 1602.01523)
      (c) overlapping unpolarized 2++ tensor (f_2(2010) in BESIII 1602.01523)
    """
    rho_sig = pure_state_from_fL_delta(fL_sig, delta_sig)
    p_grid = np.linspace(0.0, 1.0, 21)
    results = {}
    for bg_name, rho_bg in bg_states.items():
        curve = []
        p_crit_bell = None
        for p_sig in p_grid:
            rho = p_sig * rho_sig + (1.0 - p_sig) * rho_bg
            N_val = negativity(rho, (3, 3))
            i3 = cglmp_I3(rho, optimize=True, n_starts=10, seed=77)
            M2_val = stabilizer_renyi_entropy_M2(rho, (3, 3))
            pur = purity(rho)
            curve.append({
                "p_sig": float(p_sig),
                "purity": float(pur),
                "negativity": float(N_val),
                "I3_canonical": float(i3["I3_canonical"]),
                "I3_max": float(i3["I3_max"]),
                "M2_magic": float(M2_val),
            })
        # Estimate a bracketed crossing of the numerical witness, if present
        lo, hi = 0.0, 1.0
        i3_lo = curve[0]["I3_max"]
        i3_hi = curve[-1]["I3_max"]
        if i3_lo < 2.0 < i3_hi:
            for _ in range(18):
                mid = 0.5 * (lo + hi)
                rho_m = mid * rho_sig + (1.0 - mid) * rho_bg
                val_m = cglmp_I3(rho_m, optimize=True, n_starts=10, seed=77)["I3_max"]
                if val_m > 2.0:
                    hi = mid
                else:
                    lo = mid
            p_crit_bell = float(0.5 * (lo + hi))
            pur_crit = float(purity(p_crit_bell * rho_sig + (1.0 - p_crit_bell) * rho_bg))
        else:
            pur_crit = None
        results[bg_name] = {
            "p_crit_I3_gt_2": p_crit_bell,
            "purity_crit_I3_gt_2": pur_crit,
            "curve": curve,
        }
    return results


# =============================================================================
# 7. Local sensitivity, with separate polar and three-angle experiments
# =============================================================================

def compute_neff_separation(qi_1, qi_2, p_sig=1.0, sigma_level=3.0):
    return separation(qi_1, qi_2, p_sig, sigma_level, analytic_qi_pure)


def check_band_overlap(s1: Dict[str, Any], s2: Dict[str, Any], key: str) -> Dict[str, Any]:
    lo1, hi1 = s1[key]["min"], s1[key]["max"]
    lo2, hi2 = s2[key]["min"], s2[key]["max"]
    overlap = max(0.0, min(hi1, hi2) - max(lo1, lo2))
    gap = max(0.0, max(lo1, lo2) - min(hi1, hi2))
    return {
        "band1": [lo1, hi1],
        "band2": [lo2, hi2],
        "separated": bool(gap > 0.0),
        "gap": float(gap),
        "overlap_width": float(overlap),
    }


# =============================================================================
# 8. Plotting Routines (5 Publication-Quality Figures)
# =============================================================================

def make_figures(results: Dict[str, Any], i3_settings: np.ndarray) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "legend.fontsize": 8.5,
        "figure.dpi": 180,
    })

    # --- Figure 1: QI Landscape, Redundancy, Phase-Blindness & Reciprocal Duality ---
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    # Panel (a): 1D functions of f_L & Mirror Degeneracy
    ax = axes[0]
    fLs = np.linspace(0.001, 0.999, 250)
    N_arr = [analytic_qi_pure(x, 0.0)["negativity"] for x in fLs]
    S_arr = [analytic_qi_pure(x, 0.0)["entropy_S"] for x in fLs]
    I3_fix_0 = [analytic_qi_pure(x, 0.0)["I3_fixed"] / 3.0 for x in fLs]
    I3_max_arr = [reachable_I3(x, i3_settings) / 3.0 for x in fLs]

    ax.plot(fLs, N_arr, label=r"Negativity $\mathcal{N}(f_L)$ (blind to $\delta$)", lw=2.2, color="#1f77b4")
    ax.plot(fLs, S_arr, label=r"Entropy $S(\rho_V)$ [nats] (blind to $\delta$)", lw=2.0, ls="--", color="#2ca02c")
    ax.plot(fLs, I3_max_arr, label=r"$I_3^{\rm found}(f_L)/3$ (blind to $\delta$)", lw=2.0, ls="-.", color="#9467bd")
    ax.plot(fLs, I3_fix_0, label=r"$I_3^{\mathrm{fixed}}(f_L, \delta=0)/3$", lw=1.8, color="#ad3a49")
    ax.axvline(1.0 / 3.0, color="gray", ls=":", lw=1.2)
    # Mark f0(1710)->ww glueball vs molecule
    fL_gb_ww = results["channels"]["f0_1710_ww"]["H_B1"]["benchmark_leading"]["f_L"]
    fL_mol_ww = results["channels"]["f0_1710_ww"]["H_B2"]["benchmark_contact"]["f_L"]
    ax.scatter([fL_gb_ww, fL_mol_ww],
               [analytic_qi_pure(fL_gb_ww, 0)["negativity"], analytic_qi_pure(fL_mol_ww, 0)["negativity"]],
               color=["#1f77b4", "#d66b08"], s=55, zorder=6, edgecolor="black")
    ax.annotate(r"$f_0(1710)\to\omega\omega$: close negativities" + "\n" + r"Field strength vs contact",
                xy=(fL_mol_ww, analytic_qi_pure(fL_mol_ww, 0)["negativity"]), xytext=(0.19, 0.48),
                arrowprops=dict(arrowstyle="->", color="black", lw=0.9), fontsize=8.2,
                bbox=dict(boxstyle="round,pad=0.25", fc="#fff8e7", ec="#cc9900", alpha=0.9))
    ax.set_xlabel(r"Longitudinal polarization fraction $f_L$")
    ax.set_ylabel("Observable value")
    ax.set_title(r"(a) 1D Collapse & Cubic Mirror Degeneracy at $f_L=1/3$")
    ax.legend(loc="lower left", frameon=True)
    ax.grid(alpha=0.25)

    # Panel (b): Phase sensitivity of Magic M_2(f_L, delta) & I_3^fixed vs LU-invariant blindness
    ax = axes[1]
    deltas = np.linspace(-np.pi, np.pi, 300)
    for fL_val, col, ls in [(0.192, "#1f77b4", "-"), (1.0 / 3.0, "#ad3a49", "--"), (0.513, "#d66b08", "-.")]:
        m2_d = [analytic_qi_pure(fL_val, d)["M2_magic"] for d in deltas]
        ax.plot(deltas / np.pi, m2_d, color=col, ls=ls, lw=2.0,
                label=rf"$f_L={fL_val:.3f}$")
    ax.axhline(0.0, color="gray", lw=0.8)
    ax.set_xlabel(r"Relative helicity phase $\delta / \pi$")
    ax.set_ylabel(r"Weyl–Heisenberg Magic $M_2(\rho)$ [nats]")
    ax.set_title(r"(b) Exact $\cos(3\delta)$ Sensitivity of Qutrit Magic $M_2$")
    ax.set_ylim(-.03, .84)
    ax.legend(loc="upper center", ncol=3, fontsize=7, frameon=False)
    ax.grid(alpha=0.25)

    # Panel (c): Reciprocal trajectories vs boost factor kappa
    ax = axes[2]
    kappas = np.linspace(1.0, 2.8, 250)
    fL_gb_k = 1.0 / (1.0 + 2.0 * kappas**2)
    fL_mol_k = kappas**2 / (kappas**2 + 2.0)
    ax.plot(kappas, fL_gb_k, color="#1f77b4", lw=2.3, label=r"Glueball $G V_{\mu\nu}V^{\mu\nu}$: $H_{00}/H_{++}=1/\kappa$")
    ax.plot(kappas, fL_mol_k, color="#d66b08", lw=2.3, ls="--", label=r"Contact $V_\mu V^\mu$: $H_{00}/H_{++}=\kappa$")
    ax.axhline(1.0 / 3.0, color="gray", ls=":", lw=1.1, label=r"Threshold $S$-wave ($f_L=1/3$)")
    marks = [
        (results["kinematics"]["f0_2100_phiphi_PDG2025"]["kappa"], r"$f_0(2100)\to\phi\phi$", 0.08),
        (results["kinematics"]["f0_1710_ww"]["kappa"], r"$f_0(1710)\to\omega\omega$", 0.12),
        (results["kinematics"]["f0_2100_ww"]["kappa"], r"$f_0(2100)\to\omega\omega$", -0.22),
    ]
    for kv, lbl, dx in marks:
        ax.axvline(kv, color="#555555", ls="--", lw=1.0, alpha=0.7)
        ax.text(kv + dx * 0.33, 0.88 if kv < 2.0 else 0.36, lbl, rotation=90, va="top", ha="center", fontsize=8)
    ax.set_xlabel(r"Kinematic boost factor $\kappa = (p_1\cdot p_2)/(m_1 m_2)$")
    ax.set_ylabel(r"Longitudinal fraction $f_L$")
    ax.set_title(r"(c) Zero-Parameter Reciprocal Benchmarks vs $\kappa$")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="center right", frameon=True)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_qi_landscape_redundancy.png")
    plt.close(fig)

    # --- Helper for Figures 2 & 3: 4-panel model bands ---
    def plot_channel_bands(ch_key: str, title_prefix: str, out_name: str):
        ch = results["channels"][ch_key]
        fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.2))
        styles = [
            ("H_B3_full", ch["H_B3"]["full_points"], "#9467bd", 0.3, 15, r"$H_{B3}$ Mixed (extended matching)"),
            ("H_B4_full", ch["H_B4"]["full_points"], "#ad3a49", 0.36, 16, r"$H_{B4}$ Tetraquark (rate cut + matching)"),
            ("H_B3_tight", ch["H_B3"]["tight_points"], "#2ca02c", 0.55, 22, r"$H_{B3}$ Restricted NR-${}^3P_0$ (real $\phi$)"),
            ("H_B2", ch["H_B2"]["points"], "#d66b08", 0.72, 26, r"$H_{B2}$ In-phase contact + exchange scan"),
            ("H_B1", ch["H_B1"]["points"], "#1f77b4", 0.78, 28, r"$H_{B1}$ Field strength + corrections"),
        ]
        panels = [
            (axes[0, 0], "f_L", "cos_delta", r"$f_L$", r"$\cos\delta$", r"(a) Direct Tomography $(f_L, \cos\delta)$"),
            (axes[0, 1], "negativity", "I3_fixed", r"Negativity $\mathcal{N}(\rho)$ (Dim I)", r"Fixed-basis CGLMP $I_3^{\mathrm{fixed}}$ (Dim II)", r"(b) Negativity and fixed-basis Bell value"),
            (axes[1, 0], "I3_max", "M2_magic", r"Attained CGLMP $I_3^{\rm found}$ (Dim II)", r"Weyl–Heisenberg Magic $M_2$ (Dim III)", r"(c) Attained Bell $I_3^{\rm found}$ vs Magic $M_2$"),
            (axes[1, 1], "f_L", "W_coschi", r"$f_L$", r"Azimuthal Witness $W_{\cos\chi}$ (Dim III)", r"(d) Polar vs Decay-Plane Azimuthal Witness"),
        ]
        for ax, xk, yk, xl, yl, ttl in panels:
            for marker, (_, pts, col, alp, sz, lbl) in zip(("o", "^", "P", "s", "D"), styles):
                xs = [p[xk] for p in pts]
                ys = [p[yk] for p in pts]
                ax.scatter(xs, ys, c=col, marker=marker, alpha=alp, s=sz, label=lbl, edgecolors="none")
            # Mark zero-parameter benchmarks as big stars
            b1 = ch["H_B1"]["benchmark_leading"]
            b2c = ch["H_B2"]["benchmark_contact"]
            b2t = ch["H_B2"]["benchmark_contact_plus_t_qmax095"]
            ax.scatter([b1[xk]], [b1[yk]], marker="*", s=180, color="#003388", edgecolor="white", lw=0.7, zorder=10,
                       label=r"Exact $G V_{\mu\nu}V^{\mu\nu}$")
            ax.scatter([b2c[xk]], [b2c[yk]], marker="D", s=85, color="#cc4400", edgecolor="white", lw=0.7, zorder=10,
                       label=r"Exact Contact $V_\mu V^\mu$")
            ax.scatter([b2t[xk]], [b2t[yk]], marker="s", s=75, color="#ffaa00", edgecolor="black", lw=0.7, zorder=10,
                       label=r"In-phase contact + reduced exchange")
            if yk == "I3_fixed":
                ax.axhline(2.0, color="#444444", ls=":", lw=1.1, label="CGLMP classical bound ($I_3=2$)")
            if xk == "I3_max":
                ax.axvline(2.0, color="#444444", ls=":", lw=1.1)
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
            ax.set_title(ttl)
            ax.grid(alpha=0.25)

        handles, labels = axes[0, 1].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.005), frameon=True)
        fig.suptitle(f"{title_prefix} — Model grids ($H_{{B1}}$–$H_{{B4}}$), not confidence regions", fontsize=13, y=0.98)
        fig.tight_layout(rect=[0, 0.09, 1, 0.95])
        fig.savefig(FIG_DIR / out_name)
        plt.close(fig)

    plot_channel_bands("f0_1710_ww", r"$f_0(1710) \to \omega\omega$ ($\kappa=1.451$)", "fig2_model_bands_f01710_ww.png")
    plot_channel_bands("f0_2100_phiphi", r"$f_0(2100) \to \phi\phi$ ($\kappa=1.1115$, PDG 2025)", "fig3_model_bands_f02100_phiphi.png")

    # --- Figure 4: Dim IV Cross-Flavor Scaling & BESIII Purity Degradation ---
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # Panel (a): Cross-flavor Negativity & f_L across channels for H_B1 vs H_B2
    ax = axes[0]
    cf = results["cross_flavor_scaling"]
    ch_names = [
        r"$f_0(1710)\to\omega\omega$" + "\n(BW avg)",
        r"$f_0(1710)\to\omega\phi$" + "\n(BW tail)",
        r"$f_0(1710)\to K^*\bar{K}^*$" + "\n(smeared tail)",
        r"$f_0(2100)\to\phi\phi$" + "\n(BW avg)",
        r"$f_0(2100)\to\omega\omega$" + "\n(BW avg)",
    ]
    keys_cf = ["f0_1710_ww_bw", "f0_1710_wphi_tail", "f0_1710_KstarKstar_tail", "f0_2100_phiphi_bw", "f0_2100_ww_bw"]
    x_pos = np.arange(len(ch_names))
    width = 0.34
    N_gb = [cf[k]["H_B1_glueball"]["negativity"] for k in keys_cf]
    N_mol = [cf[k]["H_B2_contact_mol"]["negativity"] for k in keys_cf]
    ax.bar(x_pos - width / 2, N_gb, width, label=r"$H_{B1}$ Pure Glueball ($1/\kappa$)", color="#1f77b4", alpha=0.85)
    ax.bar(x_pos + width / 2, N_mol, width, label=r"$H_{B2}$ Contact Molecule ($\kappa$)", color="#d66b08", alpha=0.85, hatch="//", edgecolor="white")
    for i in range(len(ch_names)):
        ax.text(x_pos[i] - width / 2, N_gb[i] + 0.012, f"{N_gb[i]:.3f}", ha="center", va="bottom", fontsize=7.8)
        ax.text(x_pos[i] + width / 2, N_mol[i] + 0.012, f"{N_mol[i]:.3f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(ch_names, fontsize=8.5)
    ax.set_ylim(0, 1.25)
    ax.set_ylabel(r"BW/Tail-Averaged Negativity $\mathcal{N}(\rho)$")
    ax.set_title(r"(a) Cross-flavor comparison under the chosen BW weights")
    ax.legend(loc="upper center", ncol=2, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel (b): Purity degradation of I3_max under BESIII 1602.01523 background types
    ax = axes[1]
    pd_res = results["purity_degradation_f02100_phiphi"]
    bg_styles = [
        ("isotropic", "#1f77b4", "-", r"Isotropic ($I_9/9$)"),
        ("pseudoscalar_0mp", "#ad3a49", "--", r"$0^{-+}$ overlap"),
        ("tensor_f2_unpol", "#2ca02c", "-.", r"$2^{++}$ overlap"),
    ]
    for bg_k, col, ls, lbl in bg_styles:
        c = pd_res[bg_k]["curve"]
        ps = [pt["p_sig"] for pt in c]
        i3s = [pt["I3_max"] for pt in c]
        pc = pd_res[bg_k]["p_crit_I3_gt_2"]
        lbl_full = lbl + (f" ($p_{{\\rm crit}}={pc:.2f}$)" if pc is not None else " (no single threshold)")
        ax.plot(ps, i3s, color=col, ls=ls, lw=2.2, label=lbl_full)
    ax.axhline(2.0, color="black", ls=":", lw=1.3, label="CGLMP Bell threshold ($I_3 = 2$)")
    ax.set_xlabel(r"Signal purity fraction $p_{\mathrm{sig}}$ in $\rho = p_{\mathrm{sig}}\rho_{0^{++}} + (1-p_{\mathrm{sig}})\rho_{\mathrm{BG}}$")
    ax.set_ylabel(r"Attained CGLMP $I_3^{\rm found}(\rho)$")
    ax.set_title(r"(b) Incoherent background models and CGLMP witnesses")
    ax.legend(loc="lower right", frameon=True, fontsize=7.3)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_cross_flavor_and_purity.png")
    plt.close(fig)

    # Figure 5: no extrapolation through pure-signal nodes, no raw yield overlay.
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), layout="constrained")
    for ax, name, label in zip(axes, ["f0_1710_ww", "f0_2100_phiphi"],
                               [r"(a) $f_0(1710)\to\omega\omega$", r"(b) $f_0(2100)\to\phi\phi$"]):
        cases = results["fisher_neff"][name]
        rows = [cases[f"HB1_vs_HB2_combined_{key}_3sigma"] for key in ("pure", "p07", "p03")]
        polar = [row["polar_only_fL_N_eff"] for row in rows]
        joint = [row["joint_2D_fL_cosdelta_N_eff"] for row in rows]
        for i, (values, marker, col, legend) in enumerate([
                (polar, 'o', '#1f77b4', r"Polar angles only ($f_L$)"),
                (joint, 's', '#d66b08', r"Three angles (formal metric)")]):
            for j, value in enumerate(values):
                y = 2 - j + (0.12 if i == 0 else -0.12)
                if value is None:
                    ax.text(0.03, y, 'Joint metric undefined at node', transform=ax.get_yaxis_transform(),
                            va='center', fontsize=9)
                    continue
                ax.scatter(value, y, marker=marker, s=58, color=col, label=legend if j == 1 else None)
                ax.annotate(f'{value:,.1f}', (value, y), xytext=(8, 0), textcoords='offset points',
                            va='center', fontsize=9)
        ax.set_yticks([2, 1, 0], [r'$p=1$', r'$p=0.7$', r'$p=0.3$'])
        ax.set_xscale('log')
        ax.set_xlim(min(polar + joint[1:]) * 0.68, max(polar + joint[1:]) * 2.8)
        ax.set_ylim(-0.46, 2.46)
        ax.set_title(label)
        ax.set_xlabel('Local event-count proxy (log scale)')
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(axis='x', alpha=0.2)
    fig.suptitle(r'Field strength vs in-phase contact + exchange: local $3\sigma$ scale, not a power guarantee')
    fig.savefig(FIG_DIR / "fig5_fisher_neff_besiii.png")
    plt.close(fig)


# =============================================================================
# 9. Main Orchestration
# =============================================================================

def main() -> None:
    print("[chan-b] Loading literature/data_B.json ...")
    data_b = load_data_b()
    pdg = data_b["pdg_reference_parameters"]

    m_omega = pdg["omega_782"]["mass_MeV"]["val"] / 1000.0
    m_phi = pdg["phi_1020"]["mass_MeV"]["val"] / 1000.0
    m_Kstar0 = pdg["Kstar_892_0"]["mass_MeV"]["val"] / 1000.0
    g_Kstar0 = pdg["Kstar_892_0"]["width_MeV"]["val"] / 1000.0
    m_Kstarp = pdg["Kstar_892_plus"]["mass_MeV"]["val"] / 1000.0
    g_Kstarp = pdg["Kstar_892_plus"]["width_MeV"]["val"] / 1000.0
    m_Kstar_avg = 0.5 * (m_Kstar0 + m_Kstarp)
    g_Kstar_avg = 0.5 * (g_Kstar0 + g_Kstarp)

    M_1710 = pdg["f0_1710"]["mass_MeV"]["val"] / 1000.0
    dM_1710_p = pdg["f0_1710"]["mass_MeV"]["err_plus"] / 1000.0
    dM_1710_m = pdg["f0_1710"]["mass_MeV"]["err_minus"] / 1000.0
    G_1710 = pdg["f0_1710"]["width_MeV"]["val"] / 1000.0

    M_2100_pdg = pdg["f0_2100"]["PDG_2025_OUR_AVERAGE"]["mass_MeV"]["val"] / 1000.0
    dM_2100_p = pdg["f0_2100"]["PDG_2025_OUR_AVERAGE"]["mass_MeV"]["err_plus"] / 1000.0
    dM_2100_m = pdg["f0_2100"]["PDG_2025_OUR_AVERAGE"]["mass_MeV"]["err_minus"] / 1000.0
    G_2100_pdg = pdg["f0_2100"]["PDG_2025_OUR_AVERAGE"]["width_MeV"]["val"] / 1000.0
    M_2100_bes = pdg["f0_2100"]["PDG_2014_fixed_in_1602_01523"]["mass_MeV"] / 1000.0
    M_2100_sar = 2.075  # Sarantsev 2103.09680 Table MW: 2075 +/- 20 MeV

    # --- Hard Kinematic Guardrail Test ---
    guardrail_triggered = False
    try:
        check_onshell_kinematics("FORBIDDEN_f0_1710_to_phiphi", M_1710, m_phi, m_phi, allow_tail=False)
    except ValueError:
        guardrail_triggered = True
    if not guardrail_triggered:
        raise ArithmeticError("Kinematic guardrail failed to block on-shell f_0(1710) -> phi phi")
    print(f"[chan-b] Hard kinematic guardrail verified: 2 m_phi = {2*m_phi*1000:.2f} MeV > M_f0(1710) = {M_1710*1000:.2f} MeV.")

    kinematics = {
        "f0_1710_ww": check_onshell_kinematics("f0(1710)->ww", M_1710, m_omega, m_omega),
        "f0_2100_phiphi_PDG2025": check_onshell_kinematics("f0(2100)->phiphi (PDG2025)", M_2100_pdg, m_phi, m_phi),
        "f0_2100_phiphi_BESIII1602": check_onshell_kinematics("f0(2100)->phiphi (1602.01523)", M_2100_bes, m_phi, m_phi),
        "f0_2100_phiphi_Sarantsev2103": check_onshell_kinematics("f0(2100)->phiphi (2103.09680)", M_2100_sar, m_phi, m_phi),
        "f0_1710_wphi_peak_below_thr": check_onshell_kinematics("f0(1710)->wphi (below thr)", M_1710, m_omega, m_phi, allow_tail=True),
        "f0_1710_KstarKstar_peak_below_thr": check_onshell_kinematics("f0(1710)->K*K* (below thr)", M_1710, m_Kstar_avg, m_Kstar_avg, allow_tail=True),
        "f0_2100_ww": check_onshell_kinematics("f0(2100)->ww", M_2100_pdg, m_omega, m_omega),
        "forbidden_f0_1710_phiphi_check": {
            "M_f0_1710_MeV": M_1710 * 1000.0,
            "two_m_phi_MeV": 2.0 * m_phi * 1000.0,
            "deficit_MeV": (M_1710 - 2.0 * m_phi) * 1000.0,
            "guardrail_enforced": guardrail_triggered,
        },
    }

    # --- Generate reusable local-unitary settings (never interpolate Bell values) ---
    print("[chan-b] Searching CGLMP settings for attainable lower bounds ...")
    i3_settings = build_I3_candidates()

    # --- Verify Analytic Theorems (Phase-Blindness, Magic cos(3 delta), Cubic Mirror Degeneracy) ---
    print("[chan-b] Verifying analytical theorems against common/qi_observables.py ...")
    phase_test_fL = 0.25
    deltas_chk = [0.0, 0.5, np.pi / 3.0, np.pi / 2.0, np.pi]
    N_chk = [negativity(pure_state_from_fL_delta(phase_test_fL, d), (3, 3)) for d in deltas_chk]
    S_chk = [von_neumann_entropy(reduced_density_matrix(pure_state_from_fL_delta(phase_test_fL, d), (3, 3), 0)) for d in deltas_chk]
    I3max_chk = [cglmp_I3(pure_state_from_fL_delta(phase_test_fL, d), optimize=True, n_starts=12, seed=42)["I3_max"] for d in deltas_chk]
    M2_chk = [stabilizer_renyi_entropy_M2(pure_state_from_fL_delta(phase_test_fL, d), (3, 3)) for d in deltas_chk]
    M2_an_chk = [analytic_qi_pure(phase_test_fL, d)["M2_magic"] for d in deltas_chk]

    for key, values, tol in [("negativity", N_chk, 1e-12), ("entropy", S_chk, 1e-12),
                             ("I3 LU search", I3max_chk, 1e-6)]:
        if not np.ptp(values) < tol:
            raise ArithmeticError(f"Unexpected phase spread for {key} at f_L={phase_test_fL}")
    if not np.max(np.abs(np.subtract(M2_chk, M2_an_chk))) < 1e-12:
        raise ArithmeticError("Closed-form M2 mismatch")
    if not np.ptp(M2_chk) > 0.30:
        raise ArithmeticError("Missing M2 phase dependence at the benchmark")

    theorem_checks = {
        "phase_blindness_max_spread_N": float(max(N_chk) - min(N_chk)),
        "phase_blindness_max_spread_S": float(max(S_chk) - min(S_chk)),
        "phase_blindness_max_spread_I3_max": float(max(I3max_chk) - min(I3max_chk)),
        "magic_M2_analytic_max_err": float(max(abs(a - b) for a, b in zip(M2_chk, M2_an_chk))),
        "magic_M2_at_fL_1_3_delta_0": float(stabilizer_renyi_entropy_M2(pure_state_from_fL_delta(1 / 3, 0.0), (3, 3))),
        "magic_M2_at_fL_1_3_delta_pi": float(stabilizer_renyi_entropy_M2(pure_state_from_fL_delta(1 / 3, np.pi), (3, 3))),
        "magic_M2_exact_ln_81_49": float(math.log(81.0 / 49.0)),
        "I3_max_at_fL_0_bell_state": float(cglmp_I3(pure_state_from_fL_delta(0.0, 0.0), optimize=True, n_starts=20, seed=42)["I3_max"]),
        "I3_max_at_fL_1_3": float(cglmp_I3(pure_state_from_fL_delta(1 / 3, 0.0), optimize=True, n_starts=20, seed=42)["I3_max"]),
        "Acin_fL": F_ACIN,
        "I3_max_at_Acin_opt": float(cglmp_I3(pure_state_from_fL_delta(F_ACIN, 0.0), optimize=True, n_starts=20, seed=42)["I3_max"]),
    }

    # --- Evaluate All 4 Competing Hypotheses on Primary On-Shell Benchmarks ---
    print("[chan-b] Running full parameter scans for H_B1..H_B4 on f_0(1710) -> omega omega ...")
    ch_1710_ww = {
        "H_B1": eval_HB1_glueball(M_1710, m_omega, m_omega, dM_1710_p, dM_1710_m, i3_settings),
        "H_B2": eval_HB2_molecule(M_1710, m_omega, m_omega, "ww", data_b, i3_settings),
        "H_B3": eval_HB3_mixed_glueball_qqbar(M_1710, m_omega, m_omega, "f0_1710", "ww", data_b, i3_settings),
        "H_B4": eval_HB4_tetraquark(M_1710, m_omega, m_omega, i3_settings),
    }

    print("[chan-b] Running full parameter scans for H_B1..H_B4 on f_0(2100) -> phi phi (PDG 2025) ...")
    ch_2100_pp = {
        "H_B1": eval_HB1_glueball(M_2100_pdg, m_phi, m_phi, dM_2100_p, dM_2100_m, i3_settings),
        "H_B2": eval_HB2_molecule(M_2100_pdg, m_phi, m_phi, "phiphi", data_b, i3_settings),
        "H_B3": eval_HB3_mixed_glueball_qqbar(M_2100_pdg, m_phi, m_phi, "f0_2100", "phiphi", data_b, i3_settings),
        "H_B4": eval_HB4_tetraquark(M_2100_pdg, m_phi, m_phi, i3_settings),
    }

    # Sensitivity check at BESIII 1602.01523 (2101 MeV) and Sarantsev 2103.09680 (2075 MeV)
    f0_2100_mass_sensitivity = {}
    for lbl, M_val in [("PDG2025_2095", M_2100_pdg), ("BESIII1602_2101", M_2100_bes), ("Sarantsev2103_2075", M_2100_sar)]:
        kap = check_onshell_kinematics(lbl, M_val, m_phi, m_phi)["kappa"]
        f0_2100_mass_sensitivity[lbl] = {
            "M_MeV": M_val * 1000.0,
            "kappa": kap,
            "H_B1_leading": evaluate_qi_full(*fL_delta_from_ratio(1.0 / kap), i3_settings=i3_settings, refine_cglmp=True),
            "H_B2_contact": evaluate_qi_full(*fL_delta_from_ratio(kap), i3_settings=i3_settings, refine_cglmp=True),
        }

    # --- Overlap / Separation Audit Matrix across H_B1 .. H_B4 ---
    overlap_audit = {}
    for ch_key, ch_obj in [("f0_1710_ww", ch_1710_ww), ("f0_2100_phiphi", ch_2100_pp)]:
        s_b1 = ch_obj["H_B1"]["scan_summary"]
        s_b2 = ch_obj["H_B2"]["scan_summary"]
        s_b3_tight = ch_obj["H_B3"]["tight_CCL_NR_summary"]
        s_b3_full = ch_obj["H_B3"]["full_GapB_summary"]
        s_b4_cal = ch_obj["H_B4"]["rate_cut_summary"]
        s_b4_full = ch_obj["H_B4"]["full_GapB_matching_summary"]
        obs_keys = ["f_L", "negativity", "entropy_S", "I3_fixed", "I3_max", "M2_magic", "W_coschi"]
        overlap_audit[ch_key] = {
            "HB1_vs_HB2": {k: check_band_overlap(s_b1, s_b2, k) for k in obs_keys},
            "HB1_vs_HB3_tight": {k: check_band_overlap(s_b1, s_b3_tight, k) for k in obs_keys},
            "HB1_vs_HB3_full_GapB": {k: check_band_overlap(s_b1, s_b3_full, k) for k in obs_keys},
            "HB2_vs_HB3_full_GapB": {k: check_band_overlap(s_b2, s_b3_full, k) for k in obs_keys},
            "HB1_vs_HB4_rate_cut": {k: check_band_overlap(s_b1, s_b4_cal, k) for k in obs_keys},
            "HB2_vs_HB4_rate_cut": {k: check_band_overlap(s_b2, s_b4_cal, k) for k in obs_keys},
            "HB1_vs_HB4_full_GapB": {k: check_band_overlap(s_b1, s_b4_full, k) for k in obs_keys},
        }

    # --- Dim IV: Finite-Width / Upper-Tail & Cross-Flavor Scaling Delta N_f ---
    print("[chan-b] Computing BW/upper-tail averages & cross-flavor scaling Delta N_f ...")
    fn_gb = lambda M, m1, m2, kap, p: complex(1.0 / kap, 0.0)
    fn_mol = lambda M, m1, m2, kap, p: complex(kap, 0.0)
    fn_tet_sc = lambda M, m1, m2, kap, p: complex((kap + 0.58) / (1.0 + 0.58 * kap), 0.0)

    cf_channels = {
        "f0_1710_ww_bw": (M_1710, G_1710, m_omega, m_omega, 2.05, 0.0, 0.0),
        "f0_1710_wphi_tail": (M_1710, G_1710, m_omega, m_phi, 2.10, 0.0, 0.0),
        "f0_1710_KstarKstar_tail": (M_1710, G_1710, m_Kstar_avg, m_Kstar_avg, 2.10, g_Kstar_avg, g_Kstar_avg),
        "f0_2100_phiphi_bw": (M_2100_pdg, G_2100_pdg, m_phi, m_phi, 2.55, 0.0, 0.0),
        "f0_2100_ww_bw": (M_2100_pdg, G_2100_pdg, m_omega, m_omega, 2.55, 0.0, 0.0),
    }
    cross_flavor = {}
    for k, (M0, G0, ma, mb, Mmax, ga, gb) in cf_channels.items():
        cross_flavor[k] = {
            "H_B1_glueball": bw_mass_averaged_qi(M0, G0, ma, mb, fn_gb, Mmax, ga, gb),
            "H_B2_contact_mol": bw_mass_averaged_qi(M0, G0, ma, mb, fn_mol, Mmax, ga, gb),
            "H_B4_scalar_diq": bw_mass_averaged_qi(M0, G0, ma, mb, fn_tet_sc, Mmax, ga, gb),
        }

    # Explicit cross-flavor differences Delta N_f and Delta f_L
    cross_flavor_diffs = {
        "f0_1710_ww_minus_wphi": {
            m: {
                "Delta_N": cross_flavor["f0_1710_ww_bw"][m]["negativity"] - cross_flavor["f0_1710_wphi_tail"][m]["negativity"],
                "Delta_fL": cross_flavor["f0_1710_ww_bw"][m]["f_L_avg"] - cross_flavor["f0_1710_wphi_tail"][m]["f_L_avg"],
                "Delta_I3_fixed": cross_flavor["f0_1710_ww_bw"][m]["I3_fixed"] - cross_flavor["f0_1710_wphi_tail"][m]["I3_fixed"],
            }
            for m in ["H_B1_glueball", "H_B2_contact_mol", "H_B4_scalar_diq"]
        },
        "f0_1710_ww_minus_KstarKstar": {
            m: {
                "Delta_N": cross_flavor["f0_1710_ww_bw"][m]["negativity"] - cross_flavor["f0_1710_KstarKstar_tail"][m]["negativity"],
                "Delta_fL": cross_flavor["f0_1710_ww_bw"][m]["f_L_avg"] - cross_flavor["f0_1710_KstarKstar_tail"][m]["f_L_avg"],
                "Delta_I3_fixed": cross_flavor["f0_1710_ww_bw"][m]["I3_fixed"] - cross_flavor["f0_1710_KstarKstar_tail"][m]["I3_fixed"],
            }
            for m in ["H_B1_glueball", "H_B2_contact_mol", "H_B4_scalar_diq"]
        },
        "f0_2100_ww_minus_phiphi": {
            m: {
                "Delta_N": cross_flavor["f0_2100_ww_bw"][m]["negativity"] - cross_flavor["f0_2100_phiphi_bw"][m]["negativity"],
                "Delta_fL": cross_flavor["f0_2100_ww_bw"][m]["f_L_avg"] - cross_flavor["f0_2100_phiphi_bw"][m]["f_L_avg"],
                "Delta_I3_fixed": cross_flavor["f0_2100_ww_bw"][m]["I3_fixed"] - cross_flavor["f0_2100_phiphi_bw"][m]["I3_fixed"],
            }
            for m in ["H_B1_glueball", "H_B2_contact_mol", "H_B4_scalar_diq"]
        },
    }

    # --- Dim IV: Incoherent Background / Purity Degradation (illustrative mixtures) ---
    print("[chan-b] Computing purity degradation & Bell-threshold p_crit ...")
    bg_states = build_background_states()
    pur_deg_1710 = purity_degradation_analysis(ch_1710_ww["H_B1"]["benchmark_leading"]["f_L"], 0.0, bg_states)
    pur_deg_2100 = purity_degradation_analysis(ch_2100_pp["H_B1"]["benchmark_leading"]["f_L"], 0.0, bg_states)

    # --- Local Fisher sensitivity with known signal fraction ---
    print("[chan-b] Computing local Fisher diagnostics; no joint metric at pure nodes ...")
    fisher_neff = {}
    for ch_key, ch_obj in [("f0_1710_ww", ch_1710_ww), ("f0_2100_phiphi", ch_2100_pp)]:
        b1 = ch_obj["H_B1"]["benchmark_leading"]
        b2c = ch_obj["H_B2"]["benchmark_contact"]
        b2t = ch_obj["H_B2"]["benchmark_contact_plus_t_qmax095"]
        fisher_neff[ch_key] = {
            "HB1_vs_HB2_contact_pure_3sigma": compute_neff_separation(b1, b2c, p_sig=1.0, sigma_level=3.0),
            "HB1_vs_HB2_combined_pure_3sigma": compute_neff_separation(b1, b2t, p_sig=1.0, sigma_level=3.0),
            "HB1_vs_HB2_combined_pure_5sigma": compute_neff_separation(b1, b2t, p_sig=1.0, sigma_level=5.0),
            "HB1_vs_HB2_combined_p07_3sigma": compute_neff_separation(b1, b2t, p_sig=0.7, sigma_level=3.0),
            "HB1_vs_HB2_combined_p03_3sigma": compute_neff_separation(b1, b2t, p_sig=0.3, sigma_level=3.0),
        }

    # Illustrative scaling: a fit fraction is NOT a signal probability or efficiency.
    # 1602.01523: 1.3106e9 J/psi -> 45852 events x 6.5% = 2980 f0(2100)->phiphi events
    n_f02100_1602 = 45852.0 * 0.065
    n_f02100_10B = n_f02100_1602 * (10.0e9 / 1.3106e9)
    # 1211.5668: 225.3e6 J/psi -> 1319 X(1810)->wphi events
    n_wphi_10B = 1319.0 * (10.0e9 / 225.3e6)
    besiii_yields_10B = {
        "f0_2100_phiphi": {
            "source": "BESIII 1602.01523 scaled from 1.3106e9 to 1e10 J/psi",
            "events_in_1602": round(n_f02100_1602, 1),
            "projected_events_10B_Jpsi": round(n_f02100_10B, 0),
            "raw_fit_fraction_percent": 6.5,
        },
        "X1810_wphi_not_assigned_to_f01710": {
            "source": "BESIII 1211.5668 scaled from 2.253e8 to 1e10 J/psi",
            "events_in_1211": 1319,
            "projected_events_10B_Jpsi": round(n_wphi_10B, 0),
            "efficiency_percent": 6.8,
        },
    }

    # --- Assemble JSON Results (strip raw dense point lists from JSON to keep it clean & readable) ---
    def strip_points(ch_obj: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "H_B1": {k: v for k, v in ch_obj["H_B1"].items() if k != "points"},
            "H_B2": {k: v for k, v in ch_obj["H_B2"].items() if k != "points"},
            "H_B3": {k: v for k, v in ch_obj["H_B3"].items() if not k.endswith("points")},
            "H_B4": {k: v for k, v in ch_obj["H_B4"].items() if not k.endswith("points")},
        }

    results_for_plot = {
        "kinematics": kinematics,
        "theorem_checks": theorem_checks,
        "channels": {"f0_1710_ww": ch_1710_ww, "f0_2100_phiphi": ch_2100_pp},
        "f0_2100_mass_sensitivity": f0_2100_mass_sensitivity,
        "overlap_audit": overlap_audit,
        "cross_flavor_scaling": cross_flavor,
        "cross_flavor_diffs": cross_flavor_diffs,
        "purity_degradation_f01710_ww": pur_deg_1710,
        "purity_degradation_f02100_phiphi": pur_deg_2100,
        "fisher_neff": fisher_neff,
        "besiii_yields_10B": besiii_yields_10B,
    }

    results_json = dict(results_for_plot)
    results_json["channels"] = {
        "f0_1710_ww": strip_points(ch_1710_ww),
        "f0_2100_phiphi": strip_points(ch_2100_pp),
    }
    results_json["verdict_summary"] = {
        "channel_B_status": "BLOCKED_BY_INPUT_GAP",
        "I3_max": "Attainable lower bound from LU settings; no certificate of global optimality.",
        "bands": "Finite grid envelopes, not confidence intervals. HB2 uses an in-phase transverse prior; relaxing it permits exact HB1 mimicry.",
        "sensitivity": "Local covariance proxies for two fixed points and known isotropic fraction. Null = nonregular or zero separation. Not a power or minimum-N guarantee.",
        "yields": "Illustrative raw scaling, not effective independent signal counts or likelihood purity.",
        "four_model_full_audit": "Missing helicity fits and unconstrained matching prevent an unconditional four-structure verdict.",
    }

    out_json_path = CHAN_B_DIR / "results_B.json"
    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(results_json, f, indent=2, allow_nan=False)
    print(f"[chan-b] Wrote {out_json_path}")

    print("[chan-b] Generating 5 figures in channel_b/figures/ ...")
    make_figures(results_for_plot, i3_settings)

    # --- Concise Terminal Summary ---
    print("\n================ CHANNEL B SUMMARY ================")
    for ch_key in ["f0_1710_ww", "f0_2100_phiphi"]:
        ch = results_json["channels"][ch_key]
        print(f"\n--- {ch_key} ---")
        b1 = ch["H_B1"]["benchmark_leading"]
        b2c = ch["H_B2"]["benchmark_contact"]
        b2t = ch["H_B2"]["benchmark_contact_plus_t_qmax095"]
        print(f"  H_B1 leading:    fL={b1['f_L']:.4f}, N={b1['negativity']:.4f}, S={b1['entropy_S']:.4f}, I3_fix={b1['I3_fixed']:.4f}, I3_found={b1['I3_max']:.4f}, M2={b1['M2_magic']:.4f}")
        print(f"  H_B2 contact:    fL={b2c['f_L']:.4f}, N={b2c['negativity']:.4f}, S={b2c['entropy_S']:.4f}, I3_fix={b2c['I3_fixed']:.4f}, I3_found={b2c['I3_max']:.4f}, M2={b2c['M2_magic']:.4f}")
        print(f"  H_B2 cont+tloop: fL={b2t['f_L']:.4f}, N={b2t['negativity']:.4f}, S={b2t['entropy_S']:.4f}, I3_fix={b2t['I3_fixed']:.4f}, I3_found={b2t['I3_max']:.4f}, M2={b2t['M2_magic']:.4f}, delta={b2t['delta_rad']:+.4f}")
        for mkey, skey in [("H_B1", "scan_summary"), ("H_B2", "scan_summary"),
                           ("H_B3", "tight_CCL_NR_summary"), ("H_B3", "full_GapB_summary"),
                           ("H_B4", "rate_cut_summary"), ("H_B4", "full_GapB_matching_summary")]:
            s = ch[mkey][skey]
            print(f"  {mkey} ({skey}): fL=[{s['f_L']['min']:.3f},{s['f_L']['max']:.3f}], N=[{s['negativity']['min']:.3f},{s['negativity']['max']:.3f}], I3_fix=[{s['I3_fixed']['min']:.3f},{s['I3_fixed']['max']:.3f}], M2=[{s['M2_magic']['min']:.3f},{s['M2_magic']['max']:.3f}]")
        nf = fisher_neff[ch_key]["HB1_vs_HB2_combined_pure_3sigma"]
        nf7 = fisher_neff[ch_key]["HB1_vs_HB2_combined_p07_3sigma"]
        print(f"  Polar-only local 3-sigma scales: p=1: {nf['polar_only_fL_N_eff']:.2f}; "
              f"p=0.7: {nf7['polar_only_fL_N_eff']:.2f}")
        print(f"  Joint metric: p=1: {nf['joint_status']}; p=0.7 (formal): {nf7['joint_2D_fL_cosdelta_N_eff']:.2f}")
    print("\n[chan-b] Done successfully!")


if __name__ == "__main__":
    main()
