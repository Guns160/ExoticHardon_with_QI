#!/usr/bin/env python3
"""
Channel F Numerical Analysis Pipeline:
  Spin-2 All-Charm Tetraquark Candidates X(6600)/X(6900)/X(7100) -> J/psi J/psi & J/psi psi(2S)
  plus Tensor Glueball Benchmark f_2(2340) -> phi phi (3 x 3 Spin-2 Two-Qutrit Tomography & QI)

Consumes ONLY verified primary data from literature/data_F.json and shared QI routines from
common/qi_observables.py. Produces:
  - channel_f/results_F.json
  - channel_f/figures/fig1_spin2_qi_polarization.png
  - channel_f/figures/fig2_2pp_amplitude_space_map.png
  - channel_f/figures/fig3_fisher_reach_comparison.png
  - channel_f/figures/fig4_acceptance_and_layers_audit.png

Strict scientific guardrails:
  - NO acceptance-blind fitting to CMS 2506.07944 Fig. 6 1D projections.
  - NO double-counting derived QI observables with raw angular likelihoods.
  - Exact rank-5 mixed unpolarized spin-2 density matrix (NOT the unphysical rank-1 ansatz).
"""

import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from common import qi_observables as qi  # noqa: E402

DATA_PATH = REPO_ROOT / "literature" / "data_F.json"
OUT_JSON = REPO_ROOT / "channel_f" / "results_F.json"
FIG_DIR = REPO_ROOT / "channel_f" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. Exact L-S <-> Helicity Transformations & Covariant Benchmark Amplitudes
# =============================================================================

# Exact 4x4 orthogonal matrix U_id mapping [^5S_2, ^1D_2, ^5D_2, ^5G_2]^T ->
# [A_00, sqrt(2) A_++, 2 A_+0, sqrt(2) A_+-]^T (verified symbolically in verify_symbolic_F.py)
U_ID = np.array([
    [np.sqrt(30) / 15, -np.sqrt(3) / 3, -2 * np.sqrt(21) / 21, 2 * np.sqrt(105) / 35],
    [np.sqrt(15) / 15,  np.sqrt(6) / 3, -np.sqrt(42) / 21,     np.sqrt(210) / 35],
    [np.sqrt(10) / 5,   0.0,            -np.sqrt(7) / 7,      -4 * np.sqrt(35) / 35],
    [np.sqrt(10) / 5,   0.0,             2 * np.sqrt(7) / 7,   np.sqrt(35) / 35],
], dtype=np.float64)

# Exact 5x5 orthogonal matrix U_nonid mapping [^5S_2, ^1D_2, ^3D_2, ^5D_2, ^5G_2]^T ->
# [A_00, sqrt(2) A_++, sqrt(2) A_+0, sqrt(2) A_0+, sqrt(2) A_+-]^T
U_NONID = np.array([
    [np.sqrt(30) / 15, -np.sqrt(3) / 3, 0.0,             -2 * np.sqrt(21) / 21, 2 * np.sqrt(105) / 35],
    [np.sqrt(15) / 15,  np.sqrt(6) / 3, 0.0,             -np.sqrt(42) / 21,     np.sqrt(210) / 35],
    [np.sqrt(5) / 5,    0.0,           -np.sqrt(2) / 2,  -np.sqrt(14) / 14,    -2 * np.sqrt(70) / 35],
    [np.sqrt(5) / 5,    0.0,            np.sqrt(2) / 2,  -np.sqrt(14) / 14,    -2 * np.sqrt(70) / 35],
    [np.sqrt(10) / 5,   0.0,            0.0,              2 * np.sqrt(7) / 7,   np.sqrt(35) / 35],
], dtype=np.float64)

assert np.allclose(U_ID.T @ U_ID, np.eye(4), atol=1e-14)
assert np.allclose(U_NONID.T @ U_NONID, np.eye(5), atol=1e-14)


def hel_to_ls_id(A00, App, Ap0, Apm):
    """Map identical-boson (A_00, A_++, A_+0, A_+-) to normalized (^5S_2, ^1D_2, ^5D_2, ^5G_2)."""
    h_vec = np.array([A00, np.sqrt(2) * App, 2.0 * Ap0, np.sqrt(2) * Apm], dtype=np.complex128)
    h_vec = h_vec / np.linalg.norm(h_vec)
    ls = U_ID.T @ h_vec
    return ls


def ls_to_hel_id(a5S2, a1D2, a5D2, a5G2):
    """Map (^5S_2, ^1D_2, ^5D_2, ^5G_2) to identical-boson (A_00, A_++, A_+0, A_+-) normalized to sum |A_ij|^2 = 1."""
    ls = np.array([a5S2, a1D2, a5D2, a5G2], dtype=np.complex128)
    ls = ls / np.linalg.norm(ls)
    h_vec = U_ID @ ls
    return h_vec[0], h_vec[1] / np.sqrt(2), h_vec[2] / 2.0, h_vec[3] / np.sqrt(2)


def ls_to_hel_nonid(a5S2, a1D2, a3D2, a5D2, a5G2):
    """Map (^5S_2, ^1D_2, ^3D_2, ^5D_2, ^5G_2) to (A_00, A_++, A_+0, A_0+, A_+-) normalized."""
    ls = np.array([a5S2, a1D2, a3D2, a5D2, a5G2], dtype=np.complex128)
    ls = ls / np.linalg.norm(ls)
    h_vec = U_NONID @ ls
    return h_vec[0], h_vec[1] / np.sqrt(2), h_vec[2] / np.sqrt(2), h_vec[3] / np.sqrt(2), h_vec[4] / np.sqrt(2)


def kinematics_two_body(M, m1, m2):
    """Rest-frame two-body kinematics (all in GeV)."""
    assert M > m1 + m2, f"Below threshold: M={M} <= m1+m2={m1+m2}"
    E1 = (M**2 + m1**2 - m2**2) / (2.0 * M)
    E2 = (M**2 + m2**2 - m1**2) / (2.0 * M)
    p = np.sqrt(max(0.0, E1**2 - m1**2))
    kappa = (M**2 - m1**2 - m2**2) / (2.0 * m1 * m2)
    beta_eq = np.sqrt(max(0.0, 1.0 - (m1 + m2) ** 2 / M**2)) if abs(m1 - m2) < 1e-9 else 2.0 * p / M
    gamma_eq = M / (m1 + m2)
    return {"M": M, "m1": m1, "m2": m2, "E1": E1, "E2": E2, "p": p, "kappa": kappa, "beta": beta_eq, "gamma": gamma_eq}


def normalize_id(A00, App, Ap0, Apm):
    norm = np.sqrt(abs(A00) ** 2 + 2 * abs(App) ** 2 + 4 * abs(Ap0) ** 2 + 2 * abs(Apm) ** 2)
    return A00 / norm, App / norm, Ap0 / norm, Apm / norm


def model_amplitudes_equal_mass(model_name, M, mV):
    """Return normalized (A_00, A_++, A_+0, A_+-) for equal-mass 2++ -> V V."""
    b2 = 1.0 - 4.0 * mV**2 / M**2
    b = np.sqrt(b2)
    gam = M / (2.0 * mV)
    kappa = (M**2 - 2.0 * mV**2) / (2.0 * mV**2)

    if model_name == "pure_5S2":
        return normalize_id(2.0 / np.sqrt(6), 1.0 / np.sqrt(6), 1.0 / np.sqrt(2), 1.0)
    elif model_name == "minimal_2m_plus":
        # Exact Bolognesi/Gao/JHUGen g_1^(2) = g_5^(2) = 1
        return normalize_id((2.0 - b2) / np.sqrt(6), (1.0 - b2) / np.sqrt(6), np.sqrt(1.0 - b2) / np.sqrt(2), 1.0)
    elif model_name == "contact_g5":
        # Exact g_5^(2) = 1 (X_{mu nu} V^mu V^nu)
        return normalize_id(2.0 * gam**2 / np.sqrt(6), 1.0 / np.sqrt(6), gam / np.sqrt(2), 1.0)
    elif model_name == "field_strength_g1":
        # Exact g_1^(2) = 1 (t_{mu nu} f1^{mu alpha} f2^nu_alpha)
        return normalize_id(
            2.0 * (1.0 - b2) / (np.sqrt(6) * (1.0 + b2)),
            (1.0 - b2) / (np.sqrt(6) * (1.0 + b2)),
            np.sqrt(1.0 - b2) / (np.sqrt(2) * (1.0 + b2)),
            1.0,
        )
    elif model_name == "chen_model_I_QM":
        # Reconstruct minimal ^5D_2 perturbation on ^5S_2 matching 2412.13455v2 2++(6927) I
        # extracted exact vector curves: xi = -0.002198, c_Phi = +0.016305 (C_Chen = 0.51755)
        # Note: solving for small (a1D2, a5D2) around ^5S_2:
        # Pure ^5S_2 has xi=0, c_Phi=0.016667; tiny a5D2 = +0.025, a1D2 = -0.005 reproduces xi & c_Phi.
        def loss(x):
            A00, App, Ap0, Apm = ls_to_hel_id(1.0, x[0], x[1], 0.0)
            xi = (abs(App) ** 2 + abs(Apm) ** 2 - abs(A00) ** 2 - abs(Ap0) ** 2)
            cphi = abs(App) ** 2 / 2.0
            return (xi - (-0.002198)) ** 2 + (cphi - 0.016305) ** 2
        res = minimize(loss, [0.0, 0.01], method="Nelder-Mead", options={"xatol": 1e-12, "fatol": 1e-20})
        return ls_to_hel_id(1.0, res.x[0], res.x[1], 0.0)
    elif model_name == "chen_model_II_DQM_trace":
        # First-principles covariant Dirac trace Eq. (627) of 2412.13455v3:
        # eps_T^{* mu nu} Tr[ Pi_{V1} (1+vT_sl)/2 gamma_mu gamma^rho (1+vT_sl)/2 gamma_nu Pi_{V2} gamma_rho ]
        return covariant_dqm_trace_amps(M, mV)
    elif model_name == "2h_plus_g4":
        # Mimics 0_h^+ identically in 3D: A_+- = A_+0 = 0, A_00 / A_++ = -1/kappa
        return normalize_id(-1.0 / kappa, 1.0, 0.0, 0.0)
    elif model_name == "pure_1D2":
        return ls_to_hel_id(0.0, 1.0, 0.0, 0.0)
    elif model_name == "pure_5D2":
        return ls_to_hel_id(0.0, 0.0, 1.0, 0.0)
    elif model_name == "pure_5G2":
        return ls_to_hel_id(0.0, 0.0, 0.0, 1.0)
    elif model_name == "mimic_1pp":
        return normalize_id(0.0, 0.0, 1.0, 0.0)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def covariant_dqm_trace_amps(M, mV):
    """Exact Dirac trace of 2412.13455v3 Eq. (627) for S-wave [cc]_1[cbar cbar]_1 2++ -> V V."""
    gam = [
        np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, -1, 0], [0, 0, 0, -1]], dtype=complex),
        np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, -1, 0, 0], [-1, 0, 0, 0]], dtype=complex),
        np.array([[0, 0, 0, -1j], [0, 0, 1j, 0], [0, 1j, 0, 0], [-1j, 0, 0, 0]], dtype=complex),
        np.array([[0, 0, 1, 0], [0, 0, 0, -1], [-1, 0, 0, 0], [0, 1, 0, 0]], dtype=complex),
    ]
    gam_dn = [gam[0], -gam[1], -gam[2], -gam[3]]
    g = np.diag([1.0, -1.0, -1.0, -1.0])
    sl = lambda v: v[0] * gam[0] - v[1] * gam[1] - v[2] * gam[2] - v[3] * gam[3]
    I4 = np.eye(4, dtype=complex)

    def eX(m0):
        if m0 == 1:
            return np.array([0, -1, -1j, 0], dtype=complex) / np.sqrt(2)
        if m0 == -1:
            return np.array([0, 1, -1j, 0], dtype=complex) / np.sqrt(2)
        return np.array([0, 0, 0, 1], dtype=complex)

    def tX(M0):
        if M0 == 2:
            return np.outer(eX(1), eX(1))
        if M0 == -2:
            return np.outer(eX(-1), eX(-1))
        if M0 == 1:
            return (np.outer(eX(1), eX(0)) + np.outer(eX(0), eX(1))) / np.sqrt(2)
        if M0 == -1:
            return (np.outer(eX(-1), eX(0)) + np.outer(eX(0), eX(-1))) / np.sqrt(2)
        return (np.outer(eX(1), eX(-1)) + np.outer(eX(-1), eX(1)) + 2 * np.outer(eX(0), eX(0))) / np.sqrt(6)

    EV = M / 2.0
    pV = np.sqrt(EV**2 - mV**2)
    vT = np.array([1.0, 0, 0, 0], dtype=complex)
    v1 = np.array([EV / mV, 0, 0, +pV / mV], dtype=complex)
    v2 = np.array([EV / mV, 0, 0, -pV / mV], dtype=complex)
    Pp = (I4 + sl(vT)) / 2.0

    def eps1(lam):
        if lam == 1:
            return np.array([0, -1, -1j, 0], dtype=complex) / np.sqrt(2)
        if lam == -1:
            return np.array([0, 1, -1j, 0], dtype=complex) / np.sqrt(2)
        return np.array([pV / mV, 0, 0, EV / mV], dtype=complex)

    def eps2(lam):
        if lam == 1:
            return np.array([0, 1, -1j, 0], dtype=complex) / np.sqrt(2)
        if lam == -1:
            return np.array([0, -1, -1j, 0], dtype=complex) / np.sqrt(2)
        return np.array([-pV / mV, 0, 0, EV / mV], dtype=complex)

    vals = {}
    for l1, l2 in [(0, 0), (1, 1), (1, 0), (1, -1)]:
        t_dn = g @ tX(l1 - l2) @ g
        e1s = eps1(l1).conj()
        e2s = eps2(l2).conj()
        PiV1 = sl(e1s) @ (sl(v1) + I4)
        PiV2 = sl(e2s) @ (sl(v2) + I4)
        amp = 0j
        for mu in range(4):
            for nu in range(4):
                if abs(t_dn[mu, nu]) < 1e-15:
                    continue
                tr_v = 0j
                for rho in range(4):
                    tr_v += np.trace(PiV1 @ Pp @ gam[mu] @ gam[rho] @ Pp @ gam[nu] @ PiV2 @ gam_dn[rho])
                amp += t_dn[mu, nu] * tr_v
        vals[(l1, l2)] = np.real(amp)
    # Fix overall sign so A_{+-} > 0
    sgn = 1.0 if vals[(1, -1)] >= 0 else -1.0
    return normalize_id(sgn * vals[(0, 0)], sgn * vals[(1, 1)], sgn * vals[(1, 0)], sgn * vals[(1, -1)])


# =============================================================================
# 2. Exact 9x9 Spin Density Matrix & Quantum Information Observables
# =============================================================================

def wigner_d2(theta):
    """Exact 5x5 Wigner d^2_{M, M'}(theta) for M, M' in [+2, +1, 0, -1, -2]."""
    c = np.cos(theta)
    s = np.sin(theta)
    c2 = np.cos(theta / 2.0)
    s2 = np.sin(theta / 2.0)
    return np.array([
        [c2**4, -2 * c2**3 * s2, np.sqrt(6) * c2**2 * s2**2, -2 * c2 * s2**3, s2**4],
        [2 * c2**3 * s2, c2**2 * (2 * c - 1), -np.sqrt(1.5) * s * c, s2**2 * (2 * c + 1), -2 * c2 * s2**3],
        [np.sqrt(6) * c2**2 * s2**2, np.sqrt(1.5) * s * c, 0.5 * (3 * c**2 - 1), -np.sqrt(1.5) * s * c, np.sqrt(6) * c2**2 * s2**2],
        [2 * c2 * s2**3, s2**2 * (2 * c + 1), np.sqrt(1.5) * s * c, c2**2 * (2 * c - 1), -2 * c2**3 * s2],
        [s2**4, 2 * c2 * s2**3, np.sqrt(6) * c2**2 * s2**2, 2 * c2**3 * s2, c2**4],
    ], dtype=np.float64)


def build_rho_VV_2pp(A00, App, Ap0, Apm, rho_prod=None, theta_star=None, A0p=None):
    """Build exact 9x9 bipartite two-qutrit spin density matrix rho_VV.
    Basis: {|+1>, |0>, |-1>} (x) {|+1>, |0>, |-1>}.
    If theta_star is None: angle-averaged (= unpolarized, rank-5 block-diagonal in Delta_lambda).
    If theta_star is float: fixed production decay angle theta* (phi*=0) with 5x5 rho_prod.
    """
    if A0p is None:
        A0p = Ap0
    F = np.array([
        [App, Ap0, Apm],
        [A0p, A00, A0p],
        [Apm, Ap0, App],
    ], dtype=np.complex128)
    lams = [1, 0, -1]
    M_idx = {2: 0, 1: 1, 0: 2, -1: 3, -2: 4}
    if theta_star is None:
        rho = np.zeros((9, 9), dtype=np.complex128)
        for dl in [2, 1, 0, -1, -2]:
            ket = np.zeros(9, dtype=np.complex128)
            for i1, l1 in enumerate(lams):
                for i2, l2 in enumerate(lams):
                    if l1 - l2 == dl:
                        ket[3 * i1 + i2] = F[i1, i2]
            rho += np.outer(ket, ket.conj())
        return rho / np.real(np.trace(rho))
    else:
        if rho_prod is None:
            rho_prod = np.eye(5, dtype=np.complex128) / 5.0
        d2 = wigner_d2(theta_star)
        T = np.zeros((9, 5), dtype=np.complex128)
        for i1, l1 in enumerate(lams):
            for i2, l2 in enumerate(lams):
                dl = l1 - l2
                for mi in range(5):
                    T[3 * i1 + i2, mi] = d2[mi, M_idx[dl]] * F[i1, i2]
        rho = T @ rho_prod @ T.conj().T
        tr = np.real(np.trace(rho))
        if tr <= 1e-15:
            return None
        return rho / tr


def realignment_norm(rho):
    r4 = rho.reshape(3, 3, 3, 3)
    R = r4.transpose(0, 2, 1, 3).reshape(9, 9)
    return float(np.sum(np.linalg.svd(R, compute_uv=False)))


def chen_unphysical_rank1_concurrence(A00, App, Ap0, Apm):
    """Audit reference ONLY: Chen et al. (2412.13455 Eq. 694) unphysical rank-1 pure-state formula."""
    M = np.array([[App, Ap0, Apm], [Ap0, A00, Ap0], [Apm, Ap0, App]], dtype=np.complex128)
    M = M / np.linalg.norm(M)
    rhoA = M @ M.conj().T
    return float(np.sqrt(max(0.0, 2.0 * (1.0 - np.real(np.trace(rhoA @ rhoA))))))


def eval_qi_bundle(rho, run_cglmp=True, n_starts=12, seed=2026):
    qi.validate_rho(rho)
    pt = qi.partial_transpose(rho, (3, 3), sys=0)
    pt_evals = np.linalg.eigvalsh(pt)
    neg = float(qi.negativity(rho, (3, 3)))
    rn = realignment_norm(rho)
    # Mixed-state concurrence lower bound (Chen-Albeverio-Fei 2005):
    # C_LB(rho) >= sqrt(2 / (d*(d-1))) * max(||rho^{T_A}||_1 - 1, ||R(rho)||_1 - 1, 0)
    # Note ||rho^{T_A}||_1 - 1 = 2 * negativity, and sqrt(2/(3*2)) = 1/sqrt(3)
    c_lb_mixed = float(np.sqrt(1.0 / 3.0) * max(2.0 * neg, rn - 1.0, 0.0))
    out = {
        "negativity": neg,
        "log_negativity": float(qi.logarithmic_negativity(rho, (3, 3))),
        "min_PT_eig": float(pt_evals[0]),
        "is_PPT": bool(pt_evals[0] >= -1e-12),
        "realignment_norm": rn,
        "concurrence_LB_mixed": c_lb_mixed,
        "purity": float(qi.purity(rho)),
        "von_neumann_entropy": float(qi.von_neumann_entropy(rho)),
        "M2_magic": float(qi.stabilizer_renyi_entropy_M2(rho, (3, 3))),
    }
    if run_cglmp:
        i3 = qi.cglmp_I3(rho, n_starts=n_starts, seed=seed)
        out["cglmp_I3_max"] = float(i3["I3_max"])
        out["violates_bell"] = bool(i3["violates_bell"])
    return out


# =============================================================================
# 3. Exact 3D & 5D Angular Distributions, KL Divergences, and Fisher Matrices
# =============================================================================

def wigner_d1_vec(c):
    """Vectorized 3x3 Wigner d^1(theta) for array c = cos(theta), shape (..., 3, 3)."""
    c = np.asarray(c, dtype=np.float64)
    s = np.sqrt(np.maximum(0.0, 1.0 - c**2))
    out = np.zeros(c.shape + (3, 3), dtype=np.float64)
    out[..., 0, 0] = (1.0 + c) / 2.0
    out[..., 0, 1] = -s / np.sqrt(2.0)
    out[..., 0, 2] = (1.0 - c) / 2.0
    out[..., 1, 0] = s / np.sqrt(2.0)
    out[..., 1, 1] = c
    out[..., 1, 2] = -s / np.sqrt(2.0)
    out[..., 2, 0] = (1.0 - c) / 2.0
    out[..., 2, 1] = s / np.sqrt(2.0)
    out[..., 2, 2] = (1.0 + c) / 2.0
    return out


def decay_tensor_vec(c, phi, mode="ll"):
    """Single-V decay matrix M_{l, l'}(cos th, phi) of shape (..., 3, 3)."""
    d1 = wigner_d1_vec(c)
    if mode == "ll":
        M0 = 0.75 * (np.einsum("...i,...j->...ij", d1[..., :, 0], d1[..., :, 0])
                     + np.einsum("...i,...j->...ij", d1[..., :, 2], d1[..., :, 2]))
    elif mode == "PP":
        M0 = 1.5 * np.einsum("...i,...j->...ij", d1[..., :, 1], d1[..., :, 1])
    else:
        raise ValueError(mode)
    # Multiply by exp(i (l - l') phi), l = [+1, 0, -1]
    l_arr = np.array([1.0, 0.0, -1.0])
    dl = l_arr[:, None] - l_arr[None, :]
    phase = np.exp(1j * dl * np.asarray(phi)[..., None, None])
    return M0 * phase


def eval_W3_from_F(F_mat, c1, c2, Phi, mode="ll"):
    """Exact normalized 3D decay PDF W_3(c1, c2, Phi) from 3x3 helicity matrix F_mat.
    Integrates to 1 over c1 in [-1,1], c2 in [-1,1], Phi in [0, 2pi).
    Uses exact block-diagonal Delta_lambda = l1 - l2 unpolarized density matrix.
    """
    F = np.asarray(F_mat, dtype=np.complex128)
    norm2 = float(np.sum(np.abs(F) ** 2))
    # Build 9x9 block-diagonal rho_VV
    lams = [1, 0, -1]
    rho = np.zeros((3, 3, 3, 3), dtype=np.complex128)
    for i1, l1 in enumerate(lams):
        for i2, l2 in enumerate(lams):
            for j1, l1p in enumerate(lams):
                for j2, l2p in enumerate(lams):
                    if (l1 - l2) == (l1p - l2p):
                        rho[i1, i2, j1, j2] = F[i1, i2] * np.conj(F[j1, j2]) / norm2
    M1 = decay_tensor_vec(c1, Phi, mode=mode)
    M2 = decay_tensor_vec(c2, np.zeros_like(Phi), mode=mode)
    val = np.einsum("abij,...ai,...bj->...", rho, M1, M2) / (2.0 * np.pi)
    return np.real(val)


def eval_W5_from_F(F_mat, rho_prod, cs, Phi1, c1, c2, Phi, mode="ll"):
    """Exact normalized 5D PDF W_5(cos th*, Phi_1, cos th_1, cos th_2, Phi) for spin-2 mother.
    Integrates to 1 over cs in [-1,1], Phi1 in [0,2pi), c1 in [-1,1], c2 in [-1,1], Phi in [0,2pi).
    """
    F = np.asarray(F_mat, dtype=np.complex128)
    norm2 = float(np.sum(np.abs(F) ** 2))
    lams = [1, 0, -1]
    M_idx = {2: 0, 1: 1, 0: 2, -1: 3, -2: 4}
    # Vectorized over quadrature points
    cs_arr = np.asarray(cs, dtype=np.float64)
    th_s = np.arccos(np.clip(cs_arr, -1.0, 1.0))
    # Compute d2 at each point: shape (N, 5, 5)
    c_h = np.cos(th_s / 2.0)
    s_h = np.sin(th_s / 2.0)
    s_t = np.sin(th_s)
    d2 = np.zeros(cs_arr.shape + (5, 5), dtype=np.float64)
    d2[..., 0, 0] = c_h**4
    d2[..., 0, 1] = -2 * c_h**3 * s_h
    d2[..., 0, 2] = np.sqrt(6) * c_h**2 * s_h**2
    d2[..., 0, 3] = -2 * c_h * s_h**3
    d2[..., 0, 4] = s_h**4
    d2[..., 1, 0] = 2 * c_h**3 * s_h
    d2[..., 1, 1] = c_h**2 * (2 * cs_arr - 1)
    d2[..., 1, 2] = -np.sqrt(1.5) * s_t * cs_arr
    d2[..., 1, 3] = s_h**2 * (2 * cs_arr + 1)
    d2[..., 1, 4] = -2 * c_h * s_h**3
    d2[..., 2, 0] = np.sqrt(6) * c_h**2 * s_h**2
    d2[..., 2, 1] = np.sqrt(1.5) * s_t * cs_arr
    d2[..., 2, 2] = 0.5 * (3 * cs_arr**2 - 1)
    d2[..., 2, 3] = -np.sqrt(1.5) * s_t * cs_arr
    d2[..., 2, 4] = np.sqrt(6) * c_h**2 * s_h**2
    d2[..., 3, 0] = 2 * c_h * s_h**3
    d2[..., 3, 1] = s_h**2 * (2 * cs_arr + 1)
    d2[..., 3, 2] = np.sqrt(1.5) * s_t * cs_arr
    d2[..., 3, 3] = c_h**2 * (2 * cs_arr - 1)
    d2[..., 3, 4] = -2 * c_h**3 * s_h
    d2[..., 4, 0] = s_h**4
    d2[..., 4, 1] = 2 * c_h * s_h**3
    d2[..., 4, 2] = np.sqrt(6) * c_h**2 * s_h**2
    d2[..., 4, 3] = 2 * c_h**3 * s_h
    d2[..., 4, 4] = c_h**4

    # Effective 5x5 helicity-sector density matrix R_{dl, dl'}(cs, Phi1):
    # D^{2*}_{M, dl}(0, th*, Phi1) = exp(+i dl Phi1) d^2_{M, dl}(th*)
    # R_{dl, dl'} = (5 / (4pi)) * exp(i (dl - dl') Phi1) * sum_{M,M'} d^2_{M,dl} rho_prod[M,M'] d^2_{M',dl'}
    dl_vals = np.array([2.0, 1.0, 0.0, -1.0, -2.0])
    # rho_sec[..., a, b] = sum_{m,mp} d2[..., m, a] rho_prod[m, mp] d2[..., mp, b]
    rho_sec = np.einsum("...ma,mn,...nb->...ab", d2, rho_prod, d2)
    phase1 = np.exp(1j * (dl_vals[:, None] - dl_vals[None, :]) * np.asarray(Phi1)[..., None, None])
    R_sec = (5.0 / (4.0 * np.pi)) * rho_sec * phase1  # integrates over d(cos th*) dPhi1 to delta_{dl, dl'}!

    # Now contract with V1, V2 decay tensors (V1 azimuth = Phi, V2 azimuth = 0; note for Phi1:
    # V1 has phi1_loc = Phi1, V2 has phi2_loc = Phi - Phi1 -> phase = exp(i (l1-l1') Phi1 + i (l2-l2')(Phi - Phi1))
    # = exp(i (dl - dl') Phi1) * exp(i (l2 - l2') Phi)!!
    # Let's check: when dl = dl', l2 - l2' = l1 - l1', so exp(i (l2-l2') Phi) = exp(i (l1-l1') Phi), matching W_3!
    M1 = decay_tensor_vec(c1, np.zeros_like(Phi), mode=mode)
    M2 = decay_tensor_vec(c2, Phi, mode=mode)
    # Build (..., 3, 3, 3, 3) via R_sec indexed by M_idx[l1-l2], M_idx[l1p-l2p]
    idx_map = np.array([[M_idx[l1 - l2] for l2 in lams] for l1 in lams])  # (3, 3)
    # Contract efficiently: for each (i1, i2, j1, j2)
    tot = np.zeros(cs_arr.shape, dtype=np.complex128)
    for i1 in range(3):
        for i2 in range(3):
            if abs(F[i1, i2]) < 1e-15:
                continue
            a = idx_map[i1, i2]
            for j1 in range(3):
                for j2 in range(3):
                    if abs(F[j1, j2]) < 1e-15:
                        continue
                    b_idx = idx_map[j1, j2]
                    tot += (F[i1, i2] * np.conj(F[j1, j2]) / norm2) * R_sec[..., a, b_idx] * M1[..., i1, j1] * M2[..., i2, j2]
    return np.real(tot) / (2.0 * np.pi)


def make_quadrature_3d(n_c=16, n_phi=32):
    """Exact Gauss-Legendre x Uniform-Fourier 3D quadrature grid on [-1,1]^2 x [0,2pi)."""
    xs, ws = np.polynomial.legendre.leggauss(n_c)
    phis = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    w_phi = (2.0 * np.pi) / n_phi
    C1, C2, PH = np.meshgrid(xs, xs, phis, indexing="ij")
    W = np.einsum("i,j,k->ijk", ws, ws, np.full(n_phi, w_phi))
    return C1.ravel(), C2.ravel(), PH.ravel(), W.ravel()


def make_quadrature_5d(n_cs=8, n_p1=12, n_c=8, n_phi=12):
    """Exact Gauss-Legendre x Fourier 5D quadrature grid (exact up to deg 15 in cos, 5 in phi)."""
    xcs, wcs = np.polynomial.legendre.leggauss(n_cs)
    xc, wc = np.polynomial.legendre.leggauss(n_c)
    p1s = np.linspace(0.0, 2.0 * np.pi, n_p1, endpoint=False)
    ps = np.linspace(0.0, 2.0 * np.pi, n_phi, endpoint=False)
    wp1 = (2.0 * np.pi) / n_p1
    wp = (2.0 * np.pi) / n_phi
    CS, P1, C1, C2, PH = np.meshgrid(xcs, p1s, xc, xc, ps, indexing="ij")
    W = np.einsum("a,b,c,d,e->abcde", wcs, np.full(n_p1, wp1), wc, wc, np.full(n_phi, wp))
    return CS.ravel(), P1.ravel(), C1.ravel(), C2.ravel(), PH.ravel(), W.ravel()


def make_F_cms_model(name, M=6.9, mV=3.0969, f0h_mix=0.0, constructive=True):
    """Build 3x3 helicity matrix F for any CMS 2506.07944 spin-parity hypothesis."""
    kappa = (M**2 - 2.0 * mV**2) / (2.0 * mV**2)
    if name == "2_m^+":
        A00, App, Ap0, Apm = model_amplitudes_equal_mass("minimal_2m_plus", M, mV)
        return np.array([[App, Ap0, Apm], [Ap0, A00, Ap0], [Apm, Ap0, App]], dtype=np.complex128)
    elif name == "0^-":
        return np.array([[1.0, 0, 0], [0, 0, 0], [0, 0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
    elif name == "2_m^-":
        return np.array([[1.0, 0, 0], [0, 0, 0], [0, 0, -1.0]], dtype=np.complex128) / np.sqrt(2.0)
    elif name == "0_m^+":
        # a_1 term only: A_00 / A_++ = -kappa (in JW convention)
        A00, App = -kappa, 1.0
        n = np.sqrt(A00**2 + 2 * App**2)
        return np.array([[App, 0, 0], [0, A00, 0], [0, 0, App]], dtype=np.complex128) / n
    elif name == "0_h^+":
        # a_2 term only: A_00 / A_++ = -1/kappa (note: check sign relative to 0_m^+!)
        # In Bolognesi Eq. (561)/(581):
        # a_1 = g1 m^2/M^2 + 2 g2 s/M^2, a_2 = -2 g2
        # A_00 = -(a_1 sqrt(1+x) + a_2 (m^2/M^2) x) = -(g1 m^2/M^2 * kappa + 2 g2 (s/M^2 * kappa - m^2/M^2 * (kappa^2 - 1)))
        # Wait: s/M^2 * kappa - m^2/M^2 * (kappa^2 - 1) = (m^2/M^2) * [kappa^2 - (kappa^2 - 1)] = +(m^2/M^2)!
        # While A_++ = a_1 = g1 m^2/M^2 + 2 g2 (m^2/M^2) kappa!
        # SO BOTH g1 > 0 AND g2 > 0 HAVE THE SAME SIGN FOR A_00/A_++ = NEGATIVE!
        # Let's check! With g1 > 0: A_00 = -kappa, A_++ = +1. With g2 > 0: A_00 = -1, A_++ = +kappa => A_00/A_++ = -1/kappa!
        A00, App = -1.0 / kappa, 1.0
        n = np.sqrt(A00**2 + 2 * App**2)
        return np.array([[App, 0, 0], [0, A00, 0], [0, 0, App]], dtype=np.complex128) / n
    elif name == "0_mix^+":
        # Mixture of 0_m^+ (weight 1-f) and 0_h^+ (weight f) in rate fractions (or amplitude fractions)
        # Normalized basis: e_m = (-kappa, 1)/sqrt(kappa^2+2), e_h = (-1/kappa, 1)/sqrt(1/kappa^2+2)
        em = np.array([-kappa, 1.0]) / np.sqrt(kappa**2 + 2.0)
        eh = np.array([-1.0 / kappa, 1.0]) / np.sqrt(1.0 / kappa**2 + 2.0)
        sgn = +1.0 if constructive else -1.0
        comb = np.sqrt(1.0 - f0h_mix) * em + sgn * np.sqrt(f0h_mix) * eh
        A00, App = comb[0], comb[1]
        n = np.sqrt(abs(A00) ** 2 + 2 * abs(App) ** 2)
        return np.array([[App, 0, 0], [0, A00, 0], [0, 0, App]], dtype=np.complex128) / n
    elif name == "1^-":
        return np.array([[0, 1.0, 0], [-1.0, 0, -1.0], [0, 1.0, 0]], dtype=np.complex128) / 2.0
    elif name == "2_h^-":
        return np.array([[0, 1.0, 0], [1.0, 0, -1.0], [0, -1.0, 0]], dtype=np.complex128) / 2.0
    elif name == "1^+":
        return np.array([[0, 1.0, 0], [-1.0, 0, 1.0], [0, -1.0, 0]], dtype=np.complex128) / 2.0
    else:
        raise ValueError(f"Unknown CMS model: {name}")


def kl_and_llr_separation(W_p, W_q, weights, p_sig=1.0):
    """Exact 3D KL divergences and Gaussian-approximation LLR separation Z(N) for p_sig signal purity
    against isotropic flat phase-space background W_bkg = 1/(8 pi).
    Returns dict with D_KL(P||Q), D_KL(Q||P), Jeffreys, Bhattacharyya, mu_LLR, sigma_LLR, N_3sigma_LLR.
    """
    W_bkg = 1.0 / (8.0 * np.pi)
    P = p_sig * W_p + (1.0 - p_sig) * W_bkg
    Q = p_sig * W_q + (1.0 - p_sig) * W_bkg
    eps = 1e-30
    P_safe = np.maximum(P, eps)
    Q_safe = np.maximum(Q, eps)
    log_pq = np.log(P_safe / Q_safe)
    dkl_pq = float(np.sum(weights * P * log_pq))
    dkl_qp = float(np.sum(weights * Q * (-log_pq)))
    # Under P: LLR per event L = log(P/Q), E_P[L] = D_KL(P||Q), Var_P[L] = E_P[L^2] - E_P[L]^2
    # Under Q: E_Q[L] = -D_KL(Q||P), Var_Q[L] = E_Q[L^2] - E_Q[L]^2
    var_p = float(np.sum(weights * P * log_pq**2) - dkl_pq**2)
    var_q = float(np.sum(weights * Q * log_pq**2) - dkl_qp**2)
    # Expected separation Z_exp (rejecting Q when true model is P):
    # Median of sum L under P is N * E_P[L]; under Q, sum L ~ N( -N*dkl_qp, N*var_q )
    # So Z_exp(N) = sqrt(N) * (dkl_pq + dkl_qp) / sqrt(var_q) !
    # And N_3sigma (for median Z_exp = 3): N = 9 * var_q / (dkl_pq + dkl_qp)^2 !
    J_div = dkl_pq + dkl_qp
    z_per_sqrtN = J_div / np.sqrt(max(var_q, 1e-30)) if J_div > 1e-15 else 0.0
    n_3sig = float(9.0 / (z_per_sqrtN**2)) if z_per_sqrtN > 1e-12 else float("inf")
    bhatt = float(-np.log(max(eps, np.sum(weights * np.sqrt(P_safe * Q_safe)))))
    return {
        "D_KL_P_Q": dkl_pq,
        "D_KL_Q_P": dkl_qp,
        "Jeffreys": J_div,
        "Bhattacharyya": bhatt,
        "var_LLR_P": var_p,
        "var_LLR_Q": var_q,
        "Z_per_sqrtN": float(z_per_sqrtN),
        "N_3sigma_LLR": n_3sig,
    }


def fisher_3d_id(r00, rpp, rp0, mode="ll", p_sig=1.0, grid=None, delta_00=0.0, include_phase=False):
    """Exact 3D Fisher Information Matrix for identical 2++ -> V V in ratios
    theta = (r00, rpp, rp0) = (|A_00|, |A_++|, |A_+0|) / |A_+-| (setting A_+- = 1),
    optionally appending delta_00 = arg(A_00 / A_++).
    """
    if grid is None:
        grid = make_quadrature_3d(16, 32)
    c1, c2, ph, w = grid
    W_bkg = 1.0 / (8.0 * np.pi)

    def pdf_of(th):
        a00 = th[0] * np.exp(1j * (th[3] if include_phase else delta_00))
        app = th[1]
        ap0 = th[2]
        apm = 1.0
        F = np.array([[app, ap0, apm], [ap0, a00, ap0], [apm, ap0, app]], dtype=np.complex128)
        W_sig = eval_W3_from_F(F, c1, c2, ph, mode=mode)
        return p_sig * W_sig + (1.0 - p_sig) * W_bkg

    th0 = np.array([r00, rpp, rp0, delta_00] if include_phase else [r00, rpp, rp0], dtype=np.float64)
    p0 = np.maximum(pdf_of(th0), 1e-30)
    k = len(th0)
    eps = 1e-6
    grads = np.zeros((k, len(p0)), dtype=np.float64)
    for j in range(k):
        dp = np.zeros(k)
        dp[j] = eps
        grads[j] = (pdf_of(th0 + dp) - pdf_of(th0 - dp)) / (2.0 * eps)
    FIM = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            FIM[i, j] = float(np.sum(w * grads[i] * grads[j] / p0))
    return FIM


def fisher_5d_id(r00, rpp, rp0, rho_prod, mode="ll", p_sig=1.0, grid5=None, include_phases=False, phases=(0.0, 0.0, 0.0)):
    """Exact 5D Fisher Information Matrix for polarized/unpolarized spin-2 -> V V.
    theta = (r00, rpp, rp0) [and optionally (d00, dpp, dp0) relative to A_+- = 1].
    """
    if grid5 is None:
        grid5 = make_quadrature_5d(8, 12, 8, 12)
    cs, p1, c1, c2, ph, w = grid5
    W_bkg = 1.0 / (32.0 * np.pi**2)

    def pdf_of(th):
        if include_phases:
            d00, dpp, dp0 = th[3], th[4], th[5]
        else:
            d00, dpp, dp0 = phases
        a00 = th[0] * np.exp(1j * d00)
        app = th[1] * np.exp(1j * dpp)
        ap0 = th[2] * np.exp(1j * dp0)
        apm = 1.0
        F = np.array([[app, ap0, apm], [ap0, a00, ap0], [apm, ap0, app]], dtype=np.complex128)
        W_sig = eval_W5_from_F(F, rho_prod, cs, p1, c1, c2, ph, mode=mode)
        return p_sig * W_sig + (1.0 - p_sig) * W_bkg

    th0 = np.array([r00, rpp, rp0, *phases] if include_phases else [r00, rpp, rp0], dtype=np.float64)
    p0 = np.maximum(pdf_of(th0), 1e-30)
    k = len(th0)
    eps = 1e-6
    grads = np.zeros((k, len(p0)), dtype=np.float64)
    for j in range(k):
        dp = np.zeros(k)
        dp[j] = eps
        grads[j] = (pdf_of(th0 + dp) - pdf_of(th0 - dp)) / (2.0 * eps)
    FIM = np.zeros((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(k):
            FIM[i, j] = float(np.sum(w * grads[i] * grads[j] / p0))
    return FIM


def fisher_3d_nonid(r00, rpp, rp0, r0p, mode="ll", p_sig=1.0, grid=None):
    """Exact 3D 4x4 Fisher Information Matrix for non-identical 2++ -> J/psi psi(2S)
    in real amplitude ratios theta = (r00, rpp, rp0, r0p) = (A_00, A_++, A_+0, A_0+)/A_+-.
    """
    if grid is None:
        grid = make_quadrature_3d(16, 32)
    c1, c2, ph, w = grid
    W_bkg = 1.0 / (8.0 * np.pi)

    def pdf_of(th):
        a00, app, ap0, a0p = th
        F = np.array([[app, ap0, 1.0], [a0p, a00, a0p], [1.0, ap0, app]], dtype=np.complex128)
        W_sig = eval_W3_from_F(F, c1, c2, ph, mode=mode)
        return p_sig * W_sig + (1.0 - p_sig) * W_bkg

    th0 = np.array([r00, rpp, rp0, r0p], dtype=np.float64)
    p0 = np.maximum(pdf_of(th0), 1e-30)
    eps = 1e-6
    grads = np.zeros((4, len(p0)), dtype=np.float64)
    for j in range(4):
        dp = np.zeros(4)
        dp[j] = eps
        grads[j] = (pdf_of(th0 + dp) - pdf_of(th0 - dp)) / (2.0 * eps)
    FIM = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            FIM[i, j] = float(np.sum(w * grads[i] * grads[j] / p0))
    return FIM


def run_mc_toy_validation(A_true, mode="ll", n_events=5000, n_toys=150, seed=2026):
    """Rejection-sampling MC toy study validating 3D MLE covariance vs inverse Fisher I_3D^{-1}/N."""
    rng = np.random.default_rng(seed)
    A00, App, Ap0, Apm = A_true
    r_true = np.array([abs(A00) / abs(Apm), abs(App) / abs(Apm), abs(Ap0) / abs(Apm)], dtype=np.float64)
    F_true = np.array([[r_true[1], r_true[2], 1.0], [r_true[2], r_true[0], r_true[2]], [1.0, r_true[2], r_true[1]]], dtype=np.complex128)

    # Estimate max PDF on fine grid
    c1_g, c2_g, ph_g, _ = make_quadrature_3d(12, 24)
    w_max = float(np.max(eval_W3_from_F(F_true, c1_g, c2_g, ph_g, mode=mode))) * 1.15

    # Precompute fast basis functions for 3D MLE evaluation:
    # W_3(c1, c2, Phi) = [ a00^2 * f00 + 2*app^2 * fpp + 4*ap0^2 * fp0 + 2*apm^2 * fpm
    #                    + a00*app * fc1_0p + ap0^2 * fc1_p0 + app^2 * fc2 ] / N2
    def sample_events(n):
        out_c1, out_c2, out_ph = [], [], []
        got = 0
        while got < n:
            batch = max(4 * (n - got), 4000)
            u1 = rng.uniform(-1.0, 1.0, batch)
            u2 = rng.uniform(-1.0, 1.0, batch)
            up = rng.uniform(0.0, 2.0 * np.pi, batch)
            vals = eval_W3_from_F(F_true, u1, u2, up, mode=mode)
            acc = rng.uniform(0.0, w_max, batch) < vals
            out_c1.append(u1[acc])
            out_c2.append(u2[acc])
            out_ph.append(up[acc])
            got += int(np.sum(acc))
        return np.concatenate(out_c1)[:n], np.concatenate(out_c2)[:n], np.concatenate(out_ph)[:n]

    # Precompute exact symbolic basis decompositions for fast MLE
    def basis_terms_ll(c1, c2, ph):
        s1sq = 1.0 - c1**2
        s2sq = 1.0 - c2**2
        s1 = np.sqrt(np.maximum(0.0, s1sq))
        s2 = np.sqrt(np.maximum(0.0, s2sq))
        # Exact W_3^{ll} = (9 / (128 pi)) * [ 2*s1sq*s2sq * a00^2
        #   + 0.5*(1+c1^2)*(1+c2^2) * (2*app^2 + 2*apm^2)
        #   + ((1+c1^2)*s2sq + s1sq*(1+c2^2)) * (2*ap0^2)
        #   + sin(2th1)*sin(2th2)*cos(ph) * (a00*app - ap0^2)  <-- check sign against eval_W3_from_F!
        #   + s1sq*s2sq*cos(2ph) * app^2 ] / N2
        # Let's build the 6 basis functions directly by querying eval_W3_from_F once so signs are 100% guaranteed!
        return s1sq, s2sq, s1 * c1, s2 * c2

    # Build basis evaluator cleanly from eval_W3_from_F
    def eval_basis(c1, c2, ph):
        # Extract linear coeffs in [a00^2, app^2, ap0^2, apm^2, a00*app]
        def raw(a00, app, ap0, apm):
            F = np.array([[app, ap0, apm], [ap0, a00, ap0], [apm, ap0, app]], dtype=np.complex128)
            N2 = a00**2 + 2 * app**2 + 4 * ap0**2 + 2 * apm**2
            return eval_W3_from_F(F, c1, c2, ph, mode=mode) * N2
        b_00 = raw(1, 0, 0, 0)
        b_pp = raw(0, 1, 0, 0)
        b_p0 = raw(0, 0, 1, 0)
        b_pm = raw(0, 0, 0, 1)
        b_0p = raw(1, 1, 0, 0) - b_00 - b_pp
        return b_00, b_pp, b_p0, b_pm, b_0p

    # Quick sanity check that linear basis matches eval_W3_from_F to 1e-15!
    b00_t, bpp_t, bp0_t, bpm_t, b0p_t = eval_basis(c1_g[:20], c2_g[:20], ph_g[:20])
    N2_t = r_true[0] ** 2 + 2 * r_true[1] ** 2 + 4 * r_true[2] ** 2 + 2.0
    recon = (r_true[0] ** 2 * b00_t + r_true[1] ** 2 * bpp_t + r_true[2] ** 2 * bp0_t + bpm_t + r_true[0] * r_true[1] * b0p_t) / N2_t
    ref = eval_W3_from_F(F_true, c1_g[:20], c2_g[:20], ph_g[:20], mode=mode)
    assert np.allclose(recon, ref, atol=1e-14), f"Basis mismatch: max={np.max(np.abs(recon - ref))}"

    fits = np.zeros((n_toys, 3), dtype=np.float64)
    n_converged = 0
    n_failed = 0
    n_boundary_hits = 0
    bounds = [(0.0, 5.0), (0.0, 5.0), (0.0, 5.0)]
    starts = [
        r_true,
        r_true * np.array([0.85, 1.15, 0.90]),
        r_true * np.array([1.15, 0.85, 1.10]),
        np.array([0.7, 0.4, 0.7]),
    ]

    for it in range(n_toys):
        ec1, ec2, eph = sample_events(n_events)
        b00, bpp, bp0, bpm, b0p = eval_basis(ec1, ec2, eph)
        n_ev_f = float(n_events)

        def nll_and_grad(x):
            x0, x1, x2 = float(x[0]), float(x[1]), float(x[2])
            n2 = x0 * x0 + 2.0 * x1 * x1 + 4.0 * x2 * x2 + 2.0
            q = x0 * x0 * b00 + x1 * x1 * bpp + x2 * x2 * bp0 + bpm + x0 * x1 * b0p
            if np.any(q <= 1e-30):
                return 1e12, np.zeros(3, dtype=np.float64)
            val = n_ev_f * np.log(n2) - float(np.sum(np.log(q)))
            inv_q = 1.0 / q
            g0 = (2.0 * n_ev_f * x0) / n2 - float(np.sum((2.0 * x0 * b00 + x1 * b0p) * inv_q))
            g1 = (4.0 * n_ev_f * x1) / n2 - float(np.sum((2.0 * x1 * bpp + x0 * b0p) * inv_q))
            g2 = (8.0 * n_ev_f * x2) / n2 - float(np.sum((2.0 * x2 * bp0) * inv_q))
            return val, np.array([g0, g1, g2], dtype=np.float64)

        best_res = None
        for x_init in starts:
            res = minimize(
                nll_and_grad,
                x_init,
                jac=True,
                method="L-BFGS-B",
                bounds=bounds,
                options={"ftol": 1e-13, "gtol": 1e-9, "maxiter": 500},
            )
            if res.success:
                best_res = res
                break
            if best_res is None or res.fun < best_res.fun:
                best_res = res

        if best_res.success:
            n_converged += 1
        else:
            n_failed += 1
        if np.any(best_res.x < 1e-3) or np.any(best_res.x > 4.99):
            n_boundary_hits += 1
        fits[it] = best_res.x

    assert n_failed == 0, f"MC MLE optimizer had {n_failed}/{n_toys} failed toys!"
    FIM = fisher_3d_id(*r_true, mode=mode, p_sig=1.0)
    cov_cr = np.linalg.inv(FIM) / n_events
    sigma_cr = np.sqrt(np.diag(cov_cr))
    emp_mean = np.mean(fits, axis=0)
    emp_std = np.std(fits, axis=0, ddof=1)
    return {
        "optimizer": "L-BFGS-B (exact analytic gradient, bounds=[0, 5]^3)",
        "n_events": n_events,
        "n_toys": n_toys,
        "n_converged": n_converged,
        "n_failed": n_failed,
        "n_boundary_hits": n_boundary_hits,
        "seed": seed,
        "r_true": r_true.tolist(),
        "empirical_mean": emp_mean.tolist(),
        "empirical_std": emp_std.tolist(),
        "cramer_rao_std": sigma_cr.tolist(),
        "ratio_emp_to_cr": (emp_std / sigma_cr).tolist(),
        "empirical_std_sqrtN": (emp_std * np.sqrt(n_events)).tolist(),
        "cramer_rao_std_sqrtN": (sigma_cr * np.sqrt(n_events)).tolist(),
    }


# =============================================================================
# 4. Main Analysis Pipeline & Publication Figures
# =============================================================================

def main():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        lit = json.load(f)

    m_jpsi = lit["pdg_reference_parameters"]["Jpsi"]["mass_MeV"]["val"] / 1000.0
    m_psi2s = lit["pdg_reference_parameters"]["psi_2S"]["mass_MeV"]["val"] / 1000.0
    m_phi = lit["pdg_reference_parameters"]["phi_1020"]["mass_MeV"]["val"] / 1000.0

    M_6600 = 6.593
    M_6900 = 6.847
    M_6900_cms_ref = 6.900
    M_7100 = 7.173
    M_f2_2340 = 2.339

    print("=== STEP A: Kinematics & Exact 2++ Helicity / LS / QI Benchmarks ===")
    kin = {
        "X6600_JpsiJpsi": kinematics_two_body(M_6600, m_jpsi, m_jpsi),
        "X6900_JpsiJpsi": kinematics_two_body(M_6900, m_jpsi, m_jpsi),
        "X6900_ref6p9_JpsiJpsi": kinematics_two_body(M_6900_cms_ref, m_jpsi, m_jpsi),
        "X7100_JpsiJpsi": kinematics_two_body(M_7100, m_jpsi, m_jpsi),
        "X6900_Jpsipsi2S": kinematics_two_body(6.876, m_jpsi, m_psi2s),
        "X7100_Jpsipsi2S": kinematics_two_body(7.169, m_jpsi, m_psi2s),
        "f2_2340_phiphi": kinematics_two_body(M_f2_2340, m_phi, m_phi),
    }

    bench_names = [
        "pure_5S2", "minimal_2m_plus", "contact_g5", "field_strength_g1",
        "chen_model_I_QM", "chen_model_II_DQM_trace",
        "2h_plus_g4", "pure_1D2", "pure_5D2", "pure_5G2", "mimic_1pp",
    ]
    benchmarks_6847 = {}
    for bname in bench_names:
        A00, App, Ap0, Apm = model_amplitudes_equal_mass(bname, M_6900, m_jpsi)
        ls = hel_to_ls_id(A00, App, Ap0, Apm)
        rho = build_rho_VV_2pp(A00, App, Ap0, Apm, theta_star=None)
        qi_res = eval_qi_bundle(rho, run_cglmp=True, n_starts=10, seed=2026)
        p00, p2pp, p4p0, p2pm = abs(A00) ** 2, 2 * abs(App) ** 2, 4 * abs(Ap0) ** 2, 2 * abs(Apm) ** 2
        P0 = p00 + 0.5 * p4p0
        xi_ll = (1.0 - 3.0 * P0) / 2.0
        alpha_ll = (1.0 - 3.0 * P0) / (1.0 + P0)
        c_phi_ll = abs(App) ** 2 / 2.0
        # Exact Theorem F6 PPT margins (unnormalized by N_2 = 1):
        m1 = float(abs(Ap0) ** 2 - abs(App) * abs(A00))
        m2 = float(abs(Apm) ** 2 - abs(App) ** 2)
        m3 = float(abs(A00) ** 2 * (abs(Apm) ** 2 + abs(App) ** 2) - 2.0 * abs(Ap0) ** 4)
        benchmarks_6847[bname] = {
            "amps_normalized": {"A00": float(np.real(A00)), "App": float(np.real(App)), "Ap0": float(np.real(Ap0)), "Apm": float(np.real(Apm))},
            "squared_fractions": {"f_00": float(p00), "f_2pp": float(p2pp), "f_4p0": float(p4p0), "f_2pm": float(p2pm)},
            "ls_amplitudes": {"5S2": float(np.real(ls[0])), "1D2": float(np.real(ls[1])), "5D2": float(np.real(ls[2])), "5G2": float(np.real(ls[3]))},
            "ls_fractions": {"5S2": float(abs(ls[0]) ** 2), "1D2": float(abs(ls[1]) ** 2), "5D2": float(abs(ls[2]) ** 2), "5G2": float(abs(ls[3]) ** 2)},
            "angular_1D_ll": {"P_long": float(P0), "xi_ll": float(xi_ll), "alpha_th1_ll": float(alpha_ll), "c_Phi_ll": float(c_phi_ll)},
            "angular_1D_PP": {"xi_PP": float(-2.0 * xi_ll), "c_Phi_PP": float(4.0 * c_phi_ll)},
            "PPT_margins_Theorem_F6": {"margin1_Ap0sq_minus_AppA00": m1, "margin2_Apmsq_minus_Appsq": m2, "margin3_det_sym2x2": m3},
            "QI_unpolarized_rank5": qi_res,
            "audit_chen_unphysical_rank1_C": chen_unphysical_rank1_concurrence(A00, App, Ap0, Apm),
        }
        print(f"  {bname:24s}: f=({p00:.3f},{p2pp:.3f},{p4p0:.3f},{p2pm:.3f}) f_5S2={abs(ls[0])**2:.3f} cPhi={c_phi_ll:.4f} N={qi_res['negativity']:.4f} I3={qi_res['cglmp_I3_max']:.3f} (ChenR1={benchmarks_6847[bname]['audit_chen_unphysical_rank1_C']:.3f})")

    # Also compute benchmarks at X(6600)=6.593, X(7100)=7.173, and f_2(2340)=2.339 GeV
    mass_dependence = {}
    for tag, Mx, mV in [("X6600_6p593", M_6600, m_jpsi), ("X6900_6p847", M_6900, m_jpsi), ("X7100_7p173", M_7100, m_jpsi), ("f2_2340_2p339", M_f2_2340, m_phi)]:
        mass_dependence[tag] = {}
        for mname in ["pure_5S2", "minimal_2m_plus", "contact_g5", "field_strength_g1", "chen_model_II_DQM_trace"]:
            A00, App, Ap0, Apm = model_amplitudes_equal_mass(mname, Mx, mV)
            ls = hel_to_ls_id(A00, App, Ap0, Apm)
            rho = build_rho_VV_2pp(A00, App, Ap0, Apm, theta_star=None)
            neg = float(qi.negativity(rho, (3, 3)))
            mass_dependence[tag][mname] = {
                "f_00": float(abs(A00) ** 2),
                "f_2pp": float(2 * abs(App) ** 2),
                "f_4p0": float(4 * abs(Ap0) ** 2),
                "f_2pm": float(2 * abs(Apm) ** 2),
                "f_5S2": float(abs(ls[0]) ** 2),
                "c_Phi_ll": float(abs(App) ** 2 / 2.0),
                "c_Phi_PP": float(2.0 * abs(App) ** 2),
                "negativity_unpol": neg,
            }

    print("\n=== STEP B: Polarization Scan (M=0, |M|=1, |M|=2, Unpolarized vs theta*) ===")
    rho_prods = {
        "unpolarized": np.eye(5, dtype=complex) / 5.0,
        "M0_pure": np.diag([0, 0, 1.0, 0, 0]).astype(complex),
        "M1_mix": np.diag([0, 0.5, 0, 0.5, 0]).astype(complex),
        "M2_mix": np.diag([0.5, 0, 0, 0, 0.5]).astype(complex),
        "Mp2_pure": np.diag([1.0, 0, 0, 0, 0]).astype(complex),
    }
    pol_scan_table = {}
    for mname in ["pure_5S2", "minimal_2m_plus", "contact_g5", "field_strength_g1"]:
        amps = model_amplitudes_equal_mass(mname, M_6900, m_jpsi)
        pol_scan_table[mname] = {}
        for plbl, rp in rho_prods.items():
            pol_scan_table[mname][plbl] = {}
            for th_lbl, th_val in [("angle_avg", None), ("0", 0.0), ("pi_over_4", np.pi / 4.0), ("pi_over_2", np.pi / 2.0)]:
                if plbl == "unpolarized" and th_val is not None:
                    continue
                rho = build_rho_VV_2pp(*amps, rho_prod=rp, theta_star=th_val)
                pol_scan_table[mname][plbl][th_lbl] = eval_qi_bundle(rho, run_cglmp=True, n_starts=10, seed=2026)

    # Fine theta* curve for Figure 1 (for minimal_2m_plus and pure_5S2)
    cos_th_grid = np.linspace(0.0, 1.0, 21)
    fig1_curves = {"cos_theta_star": cos_th_grid.tolist(), "minimal_2m_plus": {}, "pure_5S2": {}}
    for mname in ["minimal_2m_plus", "pure_5S2"]:
        amps = model_amplitudes_equal_mass(mname, M_6900, m_jpsi)
        for plbl in ["M0_pure", "M1_mix", "M2_mix"]:
            negs, i3s = [], []
            for ct in cos_th_grid:
                rho = build_rho_VV_2pp(*amps, rho_prod=rho_prods[plbl], theta_star=float(np.arccos(ct)))
                negs.append(float(qi.negativity(rho, (3, 3))))
                i3s.append(float(qi.cglmp_I3(rho, n_starts=8, seed=2026)["I3_max"]))
            fig1_curves[mname][plbl] = {"negativity": negs, "I3_max": i3s}
    # Also compute 0++ reference band (0_m^+ and 0_h^+ at 6.847 GeV) for Figure 1 comparison
    F_0mp = make_F_cms_model("0_m^+", M_6900, m_jpsi)
    F_0hp = make_F_cms_model("0_h^+", M_6900, m_jpsi)
    rho_0mp = build_rho_VV_2pp(F_0mp[1, 1], F_0mp[0, 0], 0.0, 0.0, theta_star=None)
    rho_0hp = build_rho_VV_2pp(F_0hp[1, 1], F_0hp[0, 0], 0.0, 0.0, theta_star=None)
    qi_0mp = eval_qi_bundle(rho_0mp, run_cglmp=True, n_starts=12, seed=2026)
    qi_0hp = eval_qi_bundle(rho_0hp, run_cglmp=True, n_starts=12, seed=2026)
    print(f"  0_m^+ ref (6.847 GeV): N={qi_0mp['negativity']:.4f}, I3_max={qi_0mp['cglmp_I3_max']:.4f}")
    print(f"  0_h^+ ref (6.847 GeV): N={qi_0hp['negativity']:.4f}, I3_max={qi_0hp['cglmp_I3_max']:.4f}")

    print("\n=== STEP C: CMS 2506.07944 Audit & 2++ Amplitude-Space Exclusion Map ===")
    grid3 = make_quadrature_3d(16, 32)
    c1_g, c2_g, ph_g, w_g = grid3
    F_2mp_69 = make_F_cms_model("2_m^+", M_6900_cms_ref, m_jpsi)
    W_2mp_69 = eval_W3_from_F(F_2mp_69, c1_g, c2_g, ph_g, mode="ll")

    # Find exact least-separated 0_mix^+ against 2_m^+
    best_0mix = {"D_KL": 1e9}
    for f0h in np.linspace(0.0, 1.0, 41):
        for constr in [True, False]:
            F_m = make_F_cms_model("0_mix^+", M_6900_cms_ref, m_jpsi, f0h_mix=f0h, constructive=constr)
            W_m = eval_W3_from_F(F_m, c1_g, c2_g, ph_g, mode="ll")
            sep = kl_and_llr_separation(W_2mp_69, W_m, w_g, p_sig=1.0)
            if sep["Jeffreys"] < best_0mix["D_KL"]:
                best_0mix = {"D_KL": sep["Jeffreys"], "f0h": float(f0h), "constructive": constr, "fL": float(abs(F_m[1, 1]) ** 2), "F": F_m}
    print(f"  Least-separated 0_mix^+ vs 2_m^+: f0h={best_0mix['f0h']:.3f} (constructive={best_0mix['constructive']}), f_L={best_0mix['fL']:.4f}")

    # Compare all CMS Table 2/3 alternatives against ideal 3D LLR separation
    N_cms_run2_fig6 = 1905.5
    cms_audit_rows = []
    ratios_cms_to_ideal = []
    for row in lit["papers"]["2506.07944"]["hypothesis_tests_Table_2_and_3"]:
        m_alt = row["alt_model"]
        if m_alt == "0_mix^+":
            F_alt = best_0mix["F"]
        elif m_alt == "2_mix^-":
            # Incoherent mixture of 2_m^- (A_++=-A_--) and 2_h^- (A_+0=A_0+=-A_-0=-A_0-): find min Jeffreys
            W_2mm = eval_W3_from_F(make_F_cms_model("2_m^-", M_6900_cms_ref, m_jpsi), c1_g, c2_g, ph_g, mode="ll")
            W_2hm = eval_W3_from_F(make_F_cms_model("2_h^-", M_6900_cms_ref, m_jpsi), c1_g, c2_g, ph_g, mode="ll")
            best_j = 1e9
            W_alt = W_2mm
            for frac in np.linspace(0.0, 1.0, 41):
                Wc = (1.0 - frac) * W_2mm + frac * W_2hm
                s_c = kl_and_llr_separation(W_2mp_69, Wc, w_g, p_sig=1.0)
                if s_c["Jeffreys"] < best_j:
                    best_j = s_c["Jeffreys"]
                    W_alt = Wc
            F_alt = None
        else:
            F_alt = make_F_cms_model(m_alt, M_6900_cms_ref, m_jpsi)

        if F_alt is not None:
            W_alt = eval_W3_from_F(F_alt, c1_g, c2_g, ph_g, mode="ll")
        sep_pure = kl_and_llr_separation(W_2mp_69, W_alt, w_g, p_sig=1.0)
        sep_dil = kl_and_llr_separation(W_2mp_69, W_alt, w_g, p_sig=0.25)
        Z_ideal_1906 = sep_pure["Z_per_sqrtN"] * np.sqrt(N_cms_run2_fig6)
        Z_dil25_8651 = sep_dil["Z_per_sqrtN"] * np.sqrt(8651.0)
        ratio_exp_to_ideal = row["exp_Z_alt"] / Z_ideal_1906 if Z_ideal_1906 > 0 else 0.0
        ratios_cms_to_ideal.append(ratio_exp_to_ideal)
        # Verify p <-> Z consistency (one-sided Gaussian survival function)
        z_from_p_obs = float(norm.isf(row["obs_p_alt"]))
        cms_audit_rows.append({
            "alt_model": m_alt,
            "cms_obs_Z": row["obs_Z_alt"],
            "cms_exp_Z": row["exp_Z_alt"],
            "cms_obs_p": row["obs_p_alt"],
            "Z_from_obs_p_check": round(z_from_p_obs, 3),
            "D_KL_2mp_alt_pure": sep_pure["D_KL_P_Q"],
            "Jeffreys_pure": sep_pure["Jeffreys"],
            "Z_ideal_N1906_pure": float(Z_ideal_1906),
            "Z_dil25_N8651": float(Z_dil25_8651),
            "ratio_CMS_exp_to_ideal": float(ratio_exp_to_ideal),
            "N_3sigma_ideal_pure": sep_pure["N_3sigma_LLR"],
        })
        print(f"  {m_alt:8s} vs 2_m^+: CMS obs/exp Z = {row['obs_Z_alt']:.1f}/{row['exp_Z_alt']:.1f} | ideal(1906)={Z_ideal_1906:.2f}, dil25(8651)={Z_dil25_8651:.2f}, eta={ratio_exp_to_ideal:.3f}")

    eta_cms_median = float(np.median(ratios_cms_to_ideal))
    eta_cms_min = float(np.min(ratios_cms_to_ideal))
    eta_cms_max = float(np.max(ratios_cms_to_ideal))
    print(f"  Calibrated CMS/ideal effective Z-dilution factor across 9 models: median={eta_cms_median:.3f} (range [{eta_cms_min:.3f}, {eta_cms_max:.3f}])")

    # 2D Map of general 2++ amplitude space: (a_1D2 / a_5S2, a_5D2 / a_5S2) with a_5G2 = 0
    print("\n  Computing 2D (a_1D2/a_5S2, a_5D2/a_5S2) map of Negativity & CMS separation...")
    g1d = np.linspace(-2.0, 2.0, 61)
    g5d = np.linspace(-2.0, 2.0, 61)
    neg_map = np.zeros((len(g5d), len(g1d)), dtype=np.float64)
    z_cms_map = np.zeros((len(g5d), len(g1d)), dtype=np.float64)
    z_ideal_map = np.zeros((len(g5d), len(g1d)), dtype=np.float64)
    f_apm_map = np.zeros((len(g5d), len(g1d)), dtype=np.float64)
    a00_ref, app_ref, ap0_ref, apm_ref = model_amplitudes_equal_mass("minimal_2m_plus", M_6900, m_jpsi)
    F_2mp_6847 = np.array([[app_ref, ap0_ref, apm_ref], [ap0_ref, a00_ref, ap0_ref], [apm_ref, ap0_ref, app_ref]], dtype=np.complex128)
    W_2mp_6847 = eval_W3_from_F(F_2mp_6847, c1_g, c2_g, ph_g, mode="ll")
    # Precompute the 5 exact W3 basis arrays once (1000x speedup for 61x61 grid, exact to 1e-15!)
    def _raw_basis_w3(a00, app, ap0, apm):
        F_tmp = np.array([[app, ap0, apm], [ap0, a00, ap0], [apm, ap0, app]], dtype=np.complex128)
        n2_tmp = a00**2 + 2.0 * app**2 + 4.0 * ap0**2 + 2.0 * apm**2
        return eval_W3_from_F(F_tmp, c1_g, c2_g, ph_g, mode="ll") * n2_tmp

    B00_g = _raw_basis_w3(1.0, 0.0, 0.0, 0.0)
    Bpp_g = _raw_basis_w3(0.0, 1.0, 0.0, 0.0)
    Bp0_g = _raw_basis_w3(0.0, 0.0, 1.0, 0.0)
    Bpm_g = _raw_basis_w3(0.0, 0.0, 0.0, 1.0)
    B0p_g = _raw_basis_w3(1.0, 1.0, 0.0, 0.0) - B00_g - Bpp_g

    for iy, r5d in enumerate(g5d):
        for ix, r1d in enumerate(g1d):
            A00, App, Ap0, Apm = ls_to_hel_id(1.0, r1d, r5d, 0.0)
            a00_r, app_r, ap0_r, apm_r = float(np.real(A00)), float(np.real(App)), float(np.real(Ap0)), float(np.real(Apm))
            rho = build_rho_VV_2pp(a00_r, app_r, ap0_r, apm_r, theta_star=None)
            neg_map[iy, ix] = float(qi.negativity(rho, (3, 3)))
            f_apm_map[iy, ix] = float(2.0 * apm_r**2)
            W_pt = a00_r**2 * B00_g + app_r**2 * Bpp_g + ap0_r**2 * Bp0_g + apm_r**2 * Bpm_g + a00_r * app_r * B0p_g
            sep = kl_and_llr_separation(W_2mp_6847, W_pt, w_g, p_sig=1.0)
            z_id = sep["Z_per_sqrtN"] * np.sqrt(N_cms_run2_fig6)
            z_ideal_map[iy, ix] = z_id
            z_cms_map[iy, ix] = eta_cms_median * z_id

    ppt_area_frac = float(np.mean(neg_map < 1e-10))
    cms_allowed_2sig_frac = float(np.mean(z_cms_map < 2.0))
    cms_allowed_3sig_frac = float(np.mean(z_cms_map < 3.0))
    print(f"  2D map summary: PPT fraction={ppt_area_frac:.3f}, CMS<2sigma={cms_allowed_2sig_frac:.3f}, CMS<3sigma={cms_allowed_3sig_frac:.3f}")

    print("\n=== STEP D: Exact 3D & 5D Fisher Tomography & Pairwise N_eff^{3sigma} Reach ===")
    # 1. Local 3D Fisher matrices at minimal_2m_plus (6.847 GeV) and pure_5S2 for ll and PP
    A00_2m, App_2m, Ap0_2m, Apm_2m = model_amplitudes_equal_mass("minimal_2m_plus", M_6900, m_jpsi)
    r_2m = np.array([abs(A00_2m) / abs(Apm_2m), abs(App_2m) / abs(Apm_2m), abs(Ap0_2m) / abs(Apm_2m)])
    FIM_3d_ll_pure = fisher_3d_id(*r_2m, mode="ll", p_sig=1.0, grid=grid3)
    FIM_3d_ll_p50 = fisher_3d_id(*r_2m, mode="ll", p_sig=0.50, grid=grid3)
    FIM_3d_ll_p25 = fisher_3d_id(*r_2m, mode="ll", p_sig=0.25, grid=grid3)
    FIM_3d_PP_pure = fisher_3d_id(*r_2m, mode="PP", p_sig=1.0, grid=grid3)
    FIM_3d_PP_f2 = fisher_3d_id(
        *[abs(x) / abs(model_amplitudes_equal_mass("minimal_2m_plus", M_f2_2340, m_phi)[3])
          for x in model_amplitudes_equal_mass("minimal_2m_plus", M_f2_2340, m_phi)[:3]],
        mode="PP", p_sig=1.0, grid=grid3
    )
    FIM_3d_PP_f2_ff38 = fisher_3d_id(
        *[abs(x) / abs(model_amplitudes_equal_mass("minimal_2m_plus", M_f2_2340, m_phi)[3])
          for x in model_amplitudes_equal_mass("minimal_2m_plus", M_f2_2340, m_phi)[:3]],
        mode="PP", p_sig=0.384, grid=grid3
    )

    # Check phase sensitivity at delta_00 = 0 vs delta_00 = pi/4 (4x4 FIM)
    FIM_3d_phase0 = fisher_3d_id(*r_2m, mode="ll", p_sig=1.0, grid=grid3, delta_00=0.0, include_phase=True)
    FIM_3d_phase45 = fisher_3d_id(*r_2m, mode="ll", p_sig=1.0, grid=grid3, delta_00=np.pi / 4.0, include_phase=True)

    # Exact 3D Fisher gain of PP vs ll at identical amplitudes r_2m:
    det_gain_PP_over_ll = float(np.linalg.det(FIM_3d_PP_pure) / np.linalg.det(FIM_3d_ll_pure))
    cov_ll = np.linalg.inv(FIM_3d_ll_pure)
    cov_PP = np.linalg.inv(FIM_3d_PP_pure)
    sig_sqrtN_ll = np.sqrt(np.diag(cov_ll))
    sig_sqrtN_PP = np.sqrt(np.diag(cov_PP))
    print(f"  3D FIM at 2_m^+: sigma*sqrt(N) [r00, r++, r+0] ll = {np.round(sig_sqrtN_ll, 3)}, PP = {np.round(sig_sqrtN_PP, 3)}")
    print(f"  3D FIM determinant gain det(I_PP)/det(I_ll) = {det_gain_PP_over_ll:.2f} (per-param variance reduction {(sig_sqrtN_ll/sig_sqrtN_PP)**2})")
    print(f"  Phase Fisher I_{{delta,delta}} at delta=0: {FIM_3d_phase0[3,3]:.2e} (exact phase blindness!); at delta=pi/4: {FIM_3d_phase45[3,3]:.5f}")

    # 2. Exact 5D Fisher matrices (unpolarized, M=0, |M|=2)
    grid5 = make_quadrature_5d(8, 12, 8, 12)
    FIM_5d_unpol = fisher_5d_id(*r_2m, rho_prods["unpolarized"], mode="ll", p_sig=1.0, grid5=grid5)
    FIM_5d_M0 = fisher_5d_id(*r_2m, rho_prods["M0_pure"], mode="ll", p_sig=1.0, grid5=grid5)
    FIM_5d_M2 = fisher_5d_id(*r_2m, rho_prods["M2_mix"], mode="ll", p_sig=1.0, grid5=grid5)
    # Check 5D unpolarized equals 3D identically!
    assert np.allclose(FIM_5d_unpol, FIM_3d_ll_pure, rtol=1e-4, atol=1e-6), f"5D unpol != 3D! diff={np.max(np.abs(FIM_5d_unpol-FIM_3d_ll_pure))}"
    # Check 5D with all 3 phases at generic nonzero phase (0.3, 0.2, 0.4) under M=0 vs unpolarized!
    FIM_5d_M0_phases = fisher_5d_id(*r_2m, rho_prods["M0_pure"], mode="ll", p_sig=1.0, grid5=grid5, include_phases=True, phases=(0.3, 0.2, 0.4))
    FIM_5d_unpol_phases = fisher_5d_id(*r_2m, rho_prods["unpolarized"], mode="ll", p_sig=1.0, grid5=grid5, include_phases=True, phases=(0.3, 0.2, 0.4))
    rank_5d_unpol_ph = int(np.linalg.matrix_rank(FIM_5d_unpol_phases, tol=1e-8))
    rank_5d_M0_ph = int(np.linalg.matrix_rank(FIM_5d_M0_phases, tol=1e-8))
    print(f"  5D FIM check: unpol==3D verified! 6-param (3 ratios + 3 phases) rank: unpol={rank_5d_unpol_ph}/6 (only d00-dpp), M=0={rank_5d_M0_ph}/6 (ALL 3 phases accessible!)")
    print(f"  5D det ratio vs 3D (3 real ratios): M=0 -> {np.linalg.det(FIM_5d_M0)/np.linalg.det(FIM_3d_ll_pure):.2f}x, |M|=2 -> {np.linalg.det(FIM_5d_M2)/np.linalg.det(FIM_3d_ll_pure):.2f}x")

    # 3. Pairwise N_eff^{3sigma} table (both global LLR and local Fisher Mahalanobis)
    def get_F(mname, Mx, mV):
        if mname.startswith("Dwave_"):
            # e.g. Dwave_5D2_10pct -> 10% fraction in ^5D_2, 90% in ^5S_2
            parts = mname.split("_")
            wave = parts[1]
            frac = float(parts[2].replace("pct", "")) / 100.0
            aS = np.sqrt(1.0 - frac)
            aD = np.sqrt(frac)
            if wave == "5D2":
                A00, App, Ap0, Apm = ls_to_hel_id(aS, 0.0, aD, 0.0)
            elif wave == "1D2":
                A00, App, Ap0, Apm = ls_to_hel_id(aS, aD, 0.0, 0.0)
            else:
                raise ValueError(wave)
        else:
            A00, App, Ap0, Apm = model_amplitudes_equal_mass(mname, Mx, mV)
        return np.array([[App, Ap0, Apm], [Ap0, A00, Ap0], [Apm, Ap0, App]], dtype=np.complex128)

    pairwise_specs = [
        ("2_m^+ vs pure ^5S_2", "minimal_2m_plus", "pure_5S2"),
        ("2_m^+ vs Contact (g5)", "minimal_2m_plus", "contact_g5"),
        ("2_m^+ vs Field-strength F*F (g1)", "minimal_2m_plus", "field_strength_g1"),
        ("Pure ^5S_2 vs Contact (g5)", "pure_5S2", "contact_g5"),
        ("Pure ^5S_2 vs Field-strength F*F (g1)", "pure_5S2", "field_strength_g1"),
        ("Contact (g5) vs Field-strength F*F (g1)", "contact_g5", "field_strength_g1"),
        ("2412.13455 QM (Model I) vs DQM trace (Model II)", "chen_model_I_QM", "chen_model_II_DQM_trace"),
        ("Pure ^5S_2 vs 10% ^5D_2 admixture", "pure_5S2", "Dwave_5D2_10pct"),
        ("Pure ^5S_2 vs 20% ^5D_2 admixture", "pure_5S2", "Dwave_5D2_20pct"),
        ("Pure ^5S_2 vs 10% ^1D_2 admixture", "pure_5S2", "Dwave_1D2_10pct"),
        ("Pure ^5S_2 vs 20% ^1D_2 admixture", "pure_5S2", "Dwave_1D2_20pct"),
        ("2_m^+ vs 2_h^+ (0_h^+-mimic)", "minimal_2m_plus", "2h_plus_g4"),
        ("2_m^+ vs 1^+-mimic (A_+0 only)", "minimal_2m_plus", "mimic_1pp"),
    ]
    pairwise_reach = []
    print("\n  Pairwise N_eff^{3sigma} (J/psi J/psi at 6.847 GeV vs phi phi at 2.339 GeV):")
    for label, mA, mB in pairwise_specs:
        # J/psi J/psi at 6.847 GeV
        FA_j = get_F(mA, M_6900, m_jpsi)
        FB_j = get_F(mB, M_6900, m_jpsi)
        WA_j = eval_W3_from_F(FA_j, c1_g, c2_g, ph_g, mode="ll")
        WB_j = eval_W3_from_F(FB_j, c1_g, c2_g, ph_g, mode="ll")
        s_j_100 = kl_and_llr_separation(WA_j, WB_j, w_g, p_sig=1.0)
        s_j_50 = kl_and_llr_separation(WA_j, WB_j, w_g, p_sig=0.50)
        s_j_25 = kl_and_llr_separation(WA_j, WB_j, w_g, p_sig=0.25)

        # phi phi at 2.339 GeV
        FA_p = get_F(mA, M_f2_2340, m_phi)
        FB_p = get_F(mB, M_f2_2340, m_phi)
        WA_p = eval_W3_from_F(FA_p, c1_g, c2_g, ph_g, mode="PP")
        WB_p = eval_W3_from_F(FB_p, c1_g, c2_g, ph_g, mode="PP")
        s_p_100 = kl_and_llr_separation(WA_p, WB_p, w_g, p_sig=1.0)
        s_p_38 = kl_and_llr_separation(WA_p, WB_p, w_g, p_sig=0.384)

        # Note: N_tot at p_sig=0.25 corresponds to N_sig = 0.25 * N_tot signal events!
        # Record BOTH total events N_tot(p_sig) AND signal events N_sig = p_sig * N_tot!
        entry = {
            "pair": label,
            "JpsiJpsi_pure_N3sig": s_j_100["N_3sigma_LLR"],
            "JpsiJpsi_p50_Nsig_3sig": 0.50 * s_j_50["N_3sigma_LLR"],
            "JpsiJpsi_p25_Nsig_3sig": 0.25 * s_j_25["N_3sigma_LLR"],
            "JpsiJpsi_p25_Ntot_3sig": s_j_25["N_3sigma_LLR"],
            "JpsiJpsi_CMS_calibrated_Nsig_3sig": s_j_100["N_3sigma_LLR"] / (eta_cms_median**2),
            "phiphi_pure_N3sig": s_p_100["N_3sigma_LLR"],
            "phiphi_ff384_Nsig_3sig": 0.384 * s_p_38["N_3sigma_LLR"],
            "phiphi_ff384_Ntot_3sig": s_p_38["N_3sigma_LLR"],
            "gain_phiphi_over_JpsiJpsi_pure": s_j_100["N_3sigma_LLR"] / s_p_100["N_3sigma_LLR"] if s_p_100["N_3sigma_LLR"] > 0 else float("inf"),
        }
        pairwise_reach.append(entry)
        print(f"    {label:46s}: J/psi pure={entry['JpsiJpsi_pure_N3sig']:9.0f}, CMS-cal={entry['JpsiJpsi_CMS_calibrated_Nsig_3sig']:10.0f} | phi-phi pure={entry['phiphi_pure_N3sig']:7.0f} (gain={entry['gain_phiphi_over_JpsiJpsi_pure']:4.1f}x)")

    # 4. Non-identical J/psi psi(2S) 5-amplitude (4 ratio) Fisher matrix & ^3D_2 reach!
    print("\n=== STEP E: Non-Identical J/psi psi(2S) Cross-Channel Audit (CMS 2602.02252) ===")
    # Pure ^5S_2 has r00=sqrt(2/3), r++=1/sqrt(6), r+0=r0+=1/sqrt(2)
    FIM_nonid_5S2_pure = fisher_3d_nonid(np.sqrt(2.0 / 3.0), 1.0 / np.sqrt(6.0), 1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0), mode="ll", p_sig=1.0, grid=grid3)
    cov_nonid = np.linalg.inv(FIM_nonid_5S2_pure)
    sig_sqrtN_nonid = np.sqrt(np.diag(cov_nonid))
    # Rotate into symmetric (r+0 + r0+)/2 vs antisymmetric (r+0 - r0+)/sqrt(2) (~ ^3D_2!)
    v_asym = np.array([0.0, 0.0, 1.0 / np.sqrt(2.0), -1.0 / np.sqrt(2.0)])
    sig_asym_sqrtN = float(np.sqrt(v_asym @ cov_nonid @ v_asym))
    # Exact global LLR N_3sigma for 10% and 20% ^3D_2 admixture in J/psi psi(2S)!
    A5S = ls_to_hel_nonid(1.0, 0.0, 0.0, 0.0, 0.0)
    F_5S_nid = np.array([[A5S[1], A5S[2], A5S[4]], [A5S[3], A5S[0], A5S[3]], [A5S[4], A5S[2], A5S[1]]], dtype=np.complex128)
    W_5S_nid = eval_W3_from_F(F_5S_nid, c1_g, c2_g, ph_g, mode="ll")
    nonid_3D2_reach = {}
    for frac in [0.10, 0.20, 0.50]:
        A_mix = ls_to_hel_nonid(np.sqrt(1.0 - frac), 0.0, np.sqrt(frac), 0.0, 0.0)
        F_mix = np.array([[A_mix[1], A_mix[2], A_mix[4]], [A_mix[3], A_mix[0], A_mix[3]], [A_mix[4], A_mix[2], A_mix[1]]], dtype=np.complex128)
        W_mix = eval_W3_from_F(F_mix, c1_g, c2_g, ph_g, mode="ll")
        s_pure = kl_and_llr_separation(W_5S_nid, W_mix, w_g, p_sig=1.0)
        s_p35 = kl_and_llr_separation(W_5S_nid, W_mix, w_g, p_sig=0.35)
        nonid_3D2_reach[f"frac_{int(frac*100)}pct"] = {
            "N_3sigma_pure": s_pure["N_3sigma_LLR"],
            "N_tot_3sigma_p35": s_p35["N_3sigma_LLR"],
            "N_sig_3sigma_p35": 0.35 * s_p35["N_3sigma_LLR"],
        }
    print(f"  J/psi psi(2S) 4-ratio FIM sigma*sqrt(N) = {np.round(sig_sqrtN_nonid, 3)}, asym (^3D_2) sigma*sqrt(N) = {sig_asym_sqrtN:.3f}")
    for k_f, v_f in nonid_3D2_reach.items():
        print(f"  ^3D_2 {k_f}: N_3sig(pure) = {v_f['N_3sigma_pure']:.0f}, N_tot(p=0.35) = {v_f['N_tot_3sigma_p35']:.0f} (vs CMS 386+/-26 total!)")

    # Mass/width consistency between J/psi J/psi and J/psi psi(2S) in CMS 2602.02252 Table 1:
    # X(6900): JJ = 6847 +- 10 +- 15 (tot=18.03), Jpsi2S = 6876 +46/-29 +111/-112 (lower err=sqrt(29^2+112^2)=115.7)
    # X(7100): JJ = 7173 +9/-10 +- 13 (tot=16.4), Jpsi2S = 7169 +26/-52 +80/-72 (upper err=sqrt(26^2+80^2)=84.1)
    pull_m6900 = (6876 - 6847) / np.hypot(np.hypot(10, 15), np.hypot(29, 112))
    pull_g6900 = (253 - 135) / np.hypot(np.hypot(16, 14), np.hypot(100, 134))
    pull_m7100 = (7169 - 7173) / np.hypot(np.hypot(10, 13), np.hypot(26, 80))
    pull_g7100 = (154 - 73) / np.hypot(np.hypot(18, 10), np.hypot(82, 181))
    jpsi_psi2s_consistency = {
        "X6900_mass_diff_MeV": 29.0, "X6900_mass_pull_sigma": float(pull_m6900),
        "X6900_width_diff_MeV": 118.0, "X6900_width_pull_sigma": float(pull_g6900),
        "X7100_mass_diff_MeV": -4.0, "X7100_mass_pull_sigma": float(pull_m7100),
        "X7100_width_diff_MeV": 81.0, "X7100_width_pull_sigma": float(pull_g7100),
    }

    print("\n=== STEP F: Monte Carlo Toy Validation of 3D MLE vs Cramer-Rao Bound ===")
    mc_val = run_mc_toy_validation(model_amplitudes_equal_mass("minimal_2m_plus", M_6900, m_jpsi), mode="ll", n_events=5000, n_toys=150, seed=2026)
    print(f"  MC (150 toys x 5000 ev, seed=2026) converged={mc_val['n_converged']}/{mc_val['n_toys']}, failed={mc_val['n_failed']}, bnd={mc_val['n_boundary_hits']}, ratio emp_std / CR_std = {np.round(mc_val['ratio_emp_to_cr'], 3)}")

    compact_pairs = pairwise_reach[:7]  # 2_m^+, 5S2, Contact, F*F, QM vs DQM
    n_comp_pure_min = min(p["JpsiJpsi_pure_N3sig"] for p in compact_pairs)
    n_comp_pure_max = max(p["JpsiJpsi_pure_N3sig"] for p in compact_pairs)
    n_comp_cms_min = min(p["JpsiJpsi_CMS_calibrated_Nsig_3sig"] for p in compact_pairs)
    n_comp_cms_max = max(p["JpsiJpsi_CMS_calibrated_Nsig_3sig"] for p in compact_pairs)
    i3_compact_max = max(
        benchmarks_6847[k]["QI_unpolarized_rank5"]["cglmp_I3_max"]
        for k in ["pure_5S2", "minimal_2m_plus", "contact_g5", "field_strength_g1", "chen_model_I_QM", "chen_model_II_DQM_trace"]
    )

    # Save complete results_F.json
    results = {
        "channel": "F",
        "status": "STATUS: BLOCKED_BY_INPUT_GAP",
        "summary_verdict": (
            "CMS 2506.07944 establishes P=C=+1 and strongly favors 2++ (represented by minimal graviton 2_m^+) "
            "over 0-+ (7.2 sigma), 1-+ (5.2 sigma), 2-+ (>=3.2 sigma), 1++ (2.6 sigma), and 0++ (>=2.2 sigma) "
            "under a common-J^PC assumption, while CMS 2602.02252 establishes all three structures X(6600), X(6900), X(7100) "
            "above 5 sigma with 9.7 sigma / 6.5 sigma mutual interference and a linear radial Regge trajectory. "
            "HOWEVER, internal-structure discrimination WITHIN 2++ (compact [cc][cbar cbar] diquark vs four-quark QM vs "
            "minimal graviton vs contact vs modest D-wave/molecular admixture) is BLOCKED_BY_INPUT_GAP: "
            "(1) CMS has NOT published the 4 independent 2++ -> J/psi J/psi helicity amplitudes, 9x9 spin density matrix, or detector efficiency maps; "
            "(2) CMS 2602.02252 (3.6x Run 2+3) is mass-spectrum-only with no angular analysis yet, and its 386 +/- 26 J/psi psi(2S) sample is orders of magnitude too small for 5-amplitude tomography; "
            f"(3) exact 3D LLR/Fisher analysis proves all compact S-wave 2++ models cluster inside the unexcluded PPT core "
            f"(N_eff^{{3sigma}} = {n_comp_pure_min:.0f}-{n_comp_pure_max:.0f} pure signal, or {n_comp_cms_min:.0f}-{n_comp_cms_max:.0f} CMS-calibrated signal across compact pairs; "
            f"1817-62584 pure / 13735-473184 CMS-calibrated for 2_m^+ benchmarks & QM-vs-DQM); "
            f"(4) unpolarized S-wave 2++ -> J/psi J/psi is strictly PPT / separable (N = 0, I_3 <= {i3_compact_max:.3f} < 2), refuting Chen et al. 2412.13455's unphysical pure-state spin-2 concurrence; "
            "(5) BESIII f_2(2340) -> phi phi offers a 5.4x-8.9x sample-size reduction (1068x 3D Fisher det gain) over J/psi J/psi, but BESIII 1602.01523 has not published its 4 decay helicity amplitudes."
        ),
        "kinematics": kin,
        "benchmarks_X6900_6p847GeV": benchmarks_6847,
        "mass_dependence": mass_dependence,
        "reference_0pp_QI_6p847GeV": {"0_m^+": qi_0mp, "0_h^+": qi_0hp},
        "polarization_scan_QI": pol_scan_table,
        "fig1_theta_star_curves": fig1_curves,
        "cms_2506_07944_audit": {
            "least_separated_0mix_analytic": {k: v for k, v in best_0mix.items() if k != "F"},
            "hypothesis_comparison": cms_audit_rows,
            "eta_CMS_to_ideal_median": eta_cms_median,
            "eta_CMS_to_ideal_range": [eta_cms_min, eta_cms_max],
            "map_2d_summary": {
                "grid_1D2_over_5S2_range": [-2.0, 2.0],
                "grid_5D2_over_5S2_range": [-2.0, 2.0],
                "ppt_area_fraction": ppt_area_frac,
                "cms_allowed_2sigma_fraction": cms_allowed_2sig_frac,
                "cms_allowed_3sigma_fraction": cms_allowed_3sig_frac,
            },
        },
        "fisher_tomography": {
            "FIM_3d_2mp_ll_pure": FIM_3d_ll_pure.tolist(),
            "FIM_3d_2mp_ll_p50": FIM_3d_ll_p50.tolist(),
            "FIM_3d_2mp_ll_p25": FIM_3d_ll_p25.tolist(),
            "FIM_3d_2mp_PP_pure": FIM_3d_PP_pure.tolist(),
            "FIM_3d_f2_2340_PP_pure": FIM_3d_PP_f2.tolist(),
            "FIM_3d_f2_2340_PP_ff384": FIM_3d_PP_f2_ff38.tolist(),
            "sigma_sqrtN_3d_ll_pure": sig_sqrtN_ll.tolist(),
            "sigma_sqrtN_3d_PP_pure": sig_sqrtN_PP.tolist(),
            "det_gain_PP_over_ll_3d": det_gain_PP_over_ll,
            "phase_FIM_delta0_ll": float(FIM_3d_phase0[3, 3]),
            "phase_FIM_delta45_ll": float(FIM_3d_phase45[3, 3]),
            "FIM_5d_2mp_unpol": FIM_5d_unpol.tolist(),
            "FIM_5d_2mp_M0": FIM_5d_M0.tolist(),
            "FIM_5d_2mp_M2": FIM_5d_M2.tolist(),
            "det_gain_5d_M0_over_3d": float(np.linalg.det(FIM_5d_M0) / np.linalg.det(FIM_3d_ll_pure)),
            "det_gain_5d_M2_over_3d": float(np.linalg.det(FIM_5d_M2) / np.linalg.det(FIM_3d_ll_pure)),
            "rank_6param_with_phases_unpol": rank_5d_unpol_ph,
            "rank_6param_with_phases_M0": rank_5d_M0_ph,
            "pairwise_N3sigma_reach": pairwise_reach,
        },
        "nonid_Jpsi_psi2S_audit": {
            "FIM_3d_nonid_5S2_pure": FIM_nonid_5S2_pure.tolist(),
            "sigma_sqrtN_4ratios_pure": sig_sqrtN_nonid.tolist(),
            "sigma_sqrtN_antisym_3D2_pure": sig_asym_sqrtN,
            "3D2_admixture_reach": nonid_3D2_reach,
            "mass_width_consistency_with_JJ": jpsi_psi2s_consistency,
            "cms_run23_total_events": 386,
            "cms_run23_total_events_err": 26,
        },
        "mc_toy_validation": mc_val,
    }

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
    print(f"\n[SAVED] {OUT_JSON}")

    # =========================================================================
    # 5. Generate 4 Clean Publication-Quality PNG Figures
    # =========================================================================
    plt.rcParams.update({
        "font.size": 10.5,
        "axes.labelsize": 11.5,
        "axes.titlesize": 11.8,
        "legend.fontsize": 8.5,
        "figure.dpi": 160,
    })

    # --- Figure 1: Spin-2 Negativity & CGLMP I_3 vs |cos theta*| across Polarizations ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 5.7))
    ct = cos_th_grid
    # Left: Negativity
    ax1.plot(ct, fig1_curves["minimal_2m_plus"]["M0_pure"]["negativity"], "b-o", ms=3.5, lw=2.0, label=r"$2_m^+,\ M=0$ (pure)")
    ax1.plot(ct, fig1_curves["pure_5S2"]["M0_pure"]["negativity"], "b--", lw=1.5, alpha=0.8, label=r"$^5S_2,\ M=0$ (pure)")
    ax1.plot(ct, fig1_curves["minimal_2m_plus"]["M1_mix"]["negativity"], "g-s", ms=3.5, lw=1.8, label=r"$2_m^+,\ |M|=1$ (50/50 mix)")
    ax1.plot(ct, fig1_curves["minimal_2m_plus"]["M2_mix"]["negativity"], "m-^", ms=3.5, lw=1.8, label=r"$2_m^+,\ |M|=2$ ($gg$ helicity-2)")
    ax1.axhline(0.0, color="k", lw=2.4, ls="-", label=r"Unpolarized $2_m^+$ / $^5S_2$ ($\mathcal{N}\equiv 0$, PPT)")
    ax1.axhspan(qi_0mp["negativity"], qi_0hp["negativity"], color="orange", alpha=0.22,
                label=rf"$0^{{++}}$ pure band ($\mathcal{{N}}={qi_0mp['negativity']:.2f}\text{{–}}{qi_0hp['negativity']:.2f}$)")
    ax1.set_xlabel(r"$|\cos\theta^*|$ (mother decay angle)")
    ax1.set_ylabel(r"Entanglement Negativity $\mathcal{N}(\rho_{VV})$")
    ax1.set_title(r"(a) Spin-2 Bipartite Entanglement vs Polarization")
    ax1.set_ylim(-0.05, 1.06)
    ax1.grid(alpha=0.3)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.2, framealpha=0.95)

    # Right: CGLMP I_3
    i3_unp = benchmarks_6847["minimal_2m_plus"]["QI_unpolarized_rank5"]["cglmp_I3_max"]
    ax2.plot(ct, fig1_curves["minimal_2m_plus"]["M0_pure"]["I3_max"], "b-o", ms=3.5, lw=2.0, label=r"$2_m^+,\ M=0$ (Bell violation)")
    ax2.plot(ct, fig1_curves["pure_5S2"]["M0_pure"]["I3_max"], "b--", lw=1.5, alpha=0.8, label=r"$^5S_2,\ M=0$")
    ax2.plot(ct, fig1_curves["minimal_2m_plus"]["M1_mix"]["I3_max"], "g-s", ms=3.5, lw=1.8, label=r"$2_m^+,\ |M|=1$")
    ax2.plot(ct, fig1_curves["minimal_2m_plus"]["M2_mix"]["I3_max"], "m-^", ms=3.5, lw=1.8, label=r"$2_m^+,\ |M|=2$")
    ax2.axhline(i3_unp, color="k", lw=2.2, ls="-", label=rf"Unpolarized $2_m^+$ ($I_3^{{\max}}={i3_unp:.2f}$)")
    ax2.axhline(2.0, color="crimson", lw=1.8, ls=":", label=r"Local-realism bound ($I_3 = 2$)")
    ax2.axhspan(qi_0mp["cglmp_I3_max"], qi_0hp["cglmp_I3_max"], color="orange", alpha=0.22,
                label=rf"$0^{{++}}$ pure band ($I_3={qi_0mp['cglmp_I3_max']:.2f}\text{{–}}{qi_0hp['cglmp_I3_max']:.2f}$)")
    ax2.set_xlabel(r"$|\cos\theta^*|$ (mother decay angle)")
    ax2.set_ylabel(r"Optimal CGLMP Bell Parameter $I_3^{\max}(\rho_{VV})$")
    ax2.set_title(r"(b) CGLMP Bell Nonlocality ($I_3 > 2$ Requires $M=0$)")
    ax2.set_ylim(0.75, 3.06)
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, fontsize=8.2, framealpha=0.95)
    fig.suptitle(r"Channel F: Exact $9\times 9$ Spin-2 Density Matrix QI at $X(6900)\to J/\psi J/\psi$ ($M=6.847$ GeV)", y=0.99, fontsize=12.5)
    fig.tight_layout(rect=[0, 0.14, 1, 0.96])
    fig.savefig(FIG_DIR / "fig1_spin2_qi_polarization.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 2: 2D Map of 2++ Amplitude Space (PPT Core vs CMS Disfavored Corners) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9))
    X1D, Y5D = np.meshgrid(g1d, g5d)

    pts_plot = []
    for lbl, bname, mk, col in [
        (r"Pure $^5S_2$", "pure_5S2", "o", "white"),
        (r"$2_m^+$ (CMS)", "minimal_2m_plus", "*", "yellow"),
        (r"Contact ($g_5$)", "contact_g5", "s", "cyan"),
        (r"$F\cdot F$ ($g_1$)", "field_strength_g1", "^", "lime"),
        (r"DQM trace", "chen_model_II_DQM_trace", "D", "magenta"),
    ]:
        ls = benchmarks_6847[bname]["ls_amplitudes"]
        pts_plot.append((lbl, ls["1D2"] / ls["5S2"], ls["5D2"] / ls["5S2"], mk, col))

    im1 = ax1.contourf(X1D, Y5D, neg_map, levels=np.linspace(0.0, 0.75, 16), cmap="viridis")
    ax1.contour(X1D, Y5D, neg_map, levels=[1e-4], colors="white", linewidths=2.0, linestyles="--")
    for lbl, x0, y0, mk, col in pts_plot:
        ax1.plot(x0, y0, marker=mk, ms=8.5 if mk == "*" else 6.5, color=col, mec="black", mew=0.9, label=lbl, ls="none")
    ax1.text(-0.62, 0.12, "PPT Core\n" + r"($\mathcal{N}\equiv 0$)", color="white", fontsize=9.2, fontweight="bold")
    ax1.set_xlabel(r"$a_{{}^1D_2} / a_{{}^5S_2}$")
    ax1.set_ylabel(r"$a_{{}^5D_2} / a_{{}^5S_2}$")
    ax1.set_title(r"(a) Unpolarized Negativity $\mathcal{N}(\rho_{VV}^{\mathrm{unpol}})$ & PPT Boundary")
    cbar1 = fig.colorbar(im1, ax=ax1)
    cbar1.set_label(r"$\mathcal{N}(\rho_{VV}^{\mathrm{unpol}})$")
    ax1.legend(loc="upper left", framealpha=0.90, fontsize=8.3)
    ax1.grid(alpha=0.25)

    im2 = ax2.contourf(X1D, Y5D, np.minimum(z_cms_map, 6.0), levels=np.linspace(0.0, 6.0, 13), cmap="magma_r")
    cs2 = ax2.contour(X1D, Y5D, z_cms_map, levels=[2.0, 3.0], colors=["cyan", "lime"], linewidths=[2.0, 2.2], linestyles=["--", "-"])
    ax2.clabel(cs2, fmt={2.0: r"$2\sigma$", 3.0: r"$3\sigma$"}, fontsize=9.5)
    ax2.contour(X1D, Y5D, neg_map, levels=[1e-4], colors="white", linewidths=1.3, linestyles=":")
    for lbl, x0, y0, mk, col in pts_plot:
        ax2.plot(x0, y0, marker=mk, ms=8.5 if mk == "*" else 6.5, color=col, mec="black", mew=0.9, ls="none")
    ax2.set_xlabel(r"$a_{{}^1D_2} / a_{{}^5S_2}$")
    ax2.set_ylabel(r"$a_{{}^5D_2} / a_{{}^5S_2}$")
    ax2.set_title(r"(b) CMS Run 2 Calibrated Separation $Z_{\mathrm{eff}}(2_m^+\ \mathrm{vs}\ \vec{a})$")
    cbar2 = fig.colorbar(im2, ax=ax2)
    cbar2.set_label(rf"$Z_{{\mathrm{{eff}}}}$ (CMS Run 2, $\eta_{{\mathrm{{CMS}}}}={eta_cms_median:.2f}$)")
    ax2.grid(alpha=0.25)

    fig.suptitle(r"General $2^{++}\to J/\psi J/\psi$ Amplitude Space ($a_{{}^5G_2}=0$): Compact Models Cluster Inside Open PPT Core", y=1.01, fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_2pp_amplitude_space_map.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 3: Fisher Reach N_eff^{3sigma} Comparison vs Experimental Datasets ---
    fig, ax = plt.subplots(figsize=(11.0, 6.4))
    sel_specs = [
        (pairwise_reach[11], r"$2_m^+$ vs $2_h^+$ ($0_h^+$-mimic)"),
        (pairwise_reach[12], r"$2_m^+$ vs $1^+$-mimic ($A_{+0}$ only)"),
        (pairwise_reach[10], r"Pure $^5S_2$ vs $20\%\ ^1D_2$"),
        (pairwise_reach[8],  r"Pure $^5S_2$ vs $20\%\ ^5D_2$"),
        (pairwise_reach[5],  r"Contact ($g_5$) vs $F\cdot F$ ($g_1$)"),
        (pairwise_reach[2],  r"$2_m^+$ vs $F\cdot F$ ($g_1$)"),
        (pairwise_reach[1],  r"$2_m^+$ vs Contact ($g_5$)"),
        (pairwise_reach[0],  r"$2_m^+$ vs Pure $^5S_2$"),
        (pairwise_reach[6],  r"QM (Model I) vs DQM trace (Model II)"),
    ]
    y_pos = np.arange(len(sel_specs))
    labels_y = [s[1] for s in sel_specs]
    n_jj_pure = [s[0]["JpsiJpsi_pure_N3sig"] for s in sel_specs]
    n_jj_cms = [s[0]["JpsiJpsi_CMS_calibrated_Nsig_3sig"] for s in sel_specs]
    n_pp_pure = [s[0]["phiphi_pure_N3sig"] for s in sel_specs]

    h = 0.27
    ax.barh(y_pos + h, n_jj_cms, height=h, color="#d62728", alpha=0.85, label=r"$J/\psi J/\psi$ (CMS-calibrated $N_{\mathrm{sig}}^{3\sigma}$)")
    ax.barh(y_pos, n_jj_pure, height=h, color="#1f77b4", alpha=0.88, label=r"$J/\psi J/\psi$ (ideal $4\pi$, pure signal)")
    ax.barh(y_pos - h, n_pp_pure, height=h, color="#2ca02c", alpha=0.88, label=r"$f_2(2340)\to\phi\phi$ (ideal $4\pi$, pure signal)")

    ax.axvline(386, color="purple", ls=":", lw=1.8, label=r"CMS Run 2+3 $J/\psi\psi(2S)$ (386 total)")
    ax.axvline(1906, color="black", ls="--", lw=1.8, label=r"CMS Run 2 $J/\psi J/\psi$ (~1.9k–2.2k sig)")
    ax.axvline(7700, color="navy", ls="-.", lw=1.8, label=r"CMS Run 2+3 $J/\psi J/\psi$ (~7.7k sig, no ang. fit yet)")
    ax.axvline(17600, color="darkgreen", ls="--", lw=1.5, label=r"BESIII $f_2(2340)\to\phi\phi$ (~17.6k FF signal)")
    ax.axvline(77000, color="gray", ls=":", lw=1.5, label=r"HL-LHC $3000\ \mathrm{fb}^{-1}$ projection (~77k sig)")

    ax.set_xscale("log")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels_y, fontsize=9.3)
    ax.set_xlabel(r"Required Effective Signal Yield $N_{\mathrm{sig}}^{3\sigma}$ (3D Angular Likelihood Ratio)")
    ax.set_title(r"Channel F Statistical Reach: Within-$2^{++}$ Structure Is Blocked Today & $\phi\phi$ Gains $5\text{–}9\times$ ($4\text{–}16\times$ Fisher)")
    ax.set_xlim(1.0, 2e7)
    ax.grid(axis="x", which="both", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.14), fontsize=8.3, ncol=2, framealpha=0.95)
    fig.tight_layout(rect=[0, 0.12, 1, 1.0])
    fig.savefig(FIG_DIR / "fig3_fisher_reach_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # --- Figure 4: CMS Fig. 6a Acceptance Audit & Table 2/3 Separation Calibration ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.8))

    cms_f6_fc = lit["papers"]["2506.07944"]["figure_6a_Phi_acceptance_audit"]["fitted_fourier_coeffs_CMS_acc"]
    chen_v3_beta = lit["papers"]["2412.13455"]["v3_acceptance_blind_Fig6_fit_audit"]["beta_fitted"]
    cats = [r"$1^+$", r"$2_m^+$", r"$^5S_2$", r"$0_{\mathrm{mix}}^+$", r"$0^-$", "Chen v3\nraw Fig. 6"]
    c_2mp_69 = float(abs(F_2mp_69[0, 0]) ** 2 / 2.0)
    ideal_c = [0.0, c_2mp_69, 1.0 / 60.0, (1.0 - best_0mix["fL"]) / 4.0, -0.25, np.nan]
    cms_acc_c = [
        cms_f6_fc["1^+"]["c_cos2Phi"],
        cms_f6_fc["2_m^+"]["c_cos2Phi"],
        np.nan,
        cms_f6_fc["0_mix^+"]["c_cos2Phi"],
        cms_f6_fc["0^-"]["c_cos2Phi"],
        chen_v3_beta["val"],
    ]
    x_i = np.arange(len(cats))
    w_b = 0.35
    ax1.bar(x_i[:5] - w_b / 2, ideal_c[:5], width=w_b, color="#1f77b4", label=r"Ideal $4\pi$ theory ($|c_{\cos 2\Phi}|\leq 0.25$)")
    ax1.bar([0, 1, 3, 4], [cms_acc_c[0], cms_acc_c[1], cms_acc_c[3], cms_acc_c[4]], width=w_b, color="#ff7f0e",
            align="edge", label=r"CMS Fig. 6a MC (detector acceptance folded)")
    ax1.errorbar([5], [chen_v3_beta["val"]], yerr=[chen_v3_beta["err"]], fmt="ro", ms=7, capsize=5, lw=2,
                 label=rf"Chen v3 raw Fig. 6 fit ($\chi^2/\mathrm{{dof}}={chen_v3_beta['chi2_dof']:.1f}$)")
    ax1.axhline(+0.25, color="crimson", ls="--", lw=1.4, label=r"Exact $4\pi$ QM bound ($\pm 0.25$)")
    ax1.axhline(-0.25, color="crimson", ls="--", lw=1.4)
    ax1.axhline(0.0, color="k", lw=0.8)
    ax1.set_xticks(x_i)
    ax1.set_xticklabels(cats, fontsize=9.3)
    ax1.set_ylabel(r"Azimuthal Modulation $c_{\cos 2\Phi}$")
    ax1.set_title(r"(a) Proof That CMS Fig. 6a $\Phi$-Swing Is Acceptance-Dominated")
    ax1.set_ylim(-0.30, 0.34)
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend(loc="lower left", fontsize=8.0, framealpha=0.92)

    z_id_arr = np.array([r["Z_ideal_N1906_pure"] for r in cms_audit_rows])
    z_exp_arr = np.array([r["cms_exp_Z"] for r in cms_audit_rows])
    z_obs_arr = np.array([r["cms_obs_Z"] for r in cms_audit_rows])
    lbl_arr = [r["alt_model"] for r in cms_audit_rows]
    tex_map = {
        "0^-": r"$0^-$", "0_m^+": r"$0_m^+$", "0_mix^+": r"$0_{\mathrm{mix}}^+$", "0_h^+": r"$0_h^+$",
        "1^-": r"$1^-$", "1^+": r"$1^+$", "2_m^-": r"$2_m^-$", "2_mix^-": r"$2_{\mathrm{mix}}^-$", "2_h^-": r"$2_h^-$",
    }
    offset_map = {
        "0^-": (-22, 6), "2_m^-": (6, -12), "2_h^-": (6, 4), "1^-": (6, -11),
        "1^+": (6, -4), "0_m^+": (6, -4), "0_h^+": (6, 4), "0_mix^+": (6, -4), "2_mix^-": (-26, -12),
    }
    ax2.scatter(z_id_arr, z_exp_arr, c="#1f77b4", s=65, marker="s", label="CMS Expected $Z$ (Table 3)", zorder=4)
    ax2.scatter(z_id_arr, z_obs_arr, c="#d62728", s=65, marker="o", label="CMS Observed $Z$ (Table 2/3)", zorder=5)
    z_line = np.linspace(0, max(z_id_arr) * 1.08, 100)
    ax2.plot(z_line, eta_cms_median * z_line, "k--", lw=1.6, label=rf"Calibrated dilution $\eta_{{\mathrm{{CMS}}}}={eta_cms_median:.2f}$")
    ax2.plot(z_line, z_line, "gray", ls=":", lw=1.2, label=r"Ideal $4\pi$ pure signal ($1:1$)")
    for xi, yi, li in zip(z_id_arr, z_obs_arr, lbl_arr):
        dx, dy = offset_map.get(li, (5, 4))
        ax2.annotate(tex_map[li], (xi, yi), textcoords="offset points", xytext=(dx, dy), fontsize=8.8)
    ax2.set_xlabel(r"Ideal $4\pi$ Pure-Signal 3D LLR $Z_{\mathrm{ideal}}$ ($N_{\mathrm{sig}}=1906$)")
    ax2.set_ylabel(r"CMS 2506.07944 $Z$-Score (Reject Alt vs $2_m^+$)")
    ax2.set_title(r"(b) CMS Table 2/3 Audit vs Ideal 3D LLR Separation")
    ax2.set_xlim(0, max(z_id_arr) * 1.12)
    ax2.set_ylim(0, 8.8)
    ax2.grid(alpha=0.3)
    ax2.legend(loc="upper left", fontsize=8.4, framealpha=0.92)

    fig.suptitle(r"Channel F Methodological Audit: CMS Acceptance Dominance in Fig. 6a & Hypothesis-Test Dilution", y=1.01, fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_acceptance_and_layers_audit.png", bbox_inches="tight")
    plt.close(fig)

    print(f"[SAVED] 4 publication figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
