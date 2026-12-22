#!/usr/bin/env python3
"""
Master Reproducible Analysis Script for Channel A (PHYS-2026-001):
  3 x 2 Mixed State: P_cs(4338)^0 / P_cs(4459)^0 -> J/psi(1^-) + Lambda(1/2^+)

Uses ../literature/data_A.json together with the model assumptions below,
../common/qi_observables.py for QI diagnostics, and triangle_loop_A.py for
D/D*-exchange triangle loops with a scalar Im(C0) Cutkosky check.

Generates:
  - results_A.json: complete machine-readable numerical results, bands, overlaps,
    Fisher information, Monte Carlo checks, and N_eff^{3sigma} estimates.
  - figures/fig1_4d_qi_landscape_pcs4338.png
  - figures/fig2_pcs4459_twopole_dispersion.png
  - figures/fig3_triangle_loop_cusp_and_cutoffs.png
  - figures/fig4_fisher_Neff_LHCb.png
"""

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from sympy.physics.wigner import wigner_9j, wigner_6j

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Ensure repo root is on PYTHONPATH
THIS_DIR = Path(__file__).resolve().parent
ROOT_DIR = THIS_DIR.parent
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(THIS_DIR))

from common import qi_observables as qi
import triangle_loop_A as tl

FIG_DIR = THIS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# 1. LOAD LITERATURE DATA (VERBATIM FROM literature/data_A.json)
# =============================================================================
def load_lit_data():
    path = ROOT_DIR / "literature" / "data_A.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_complex_str(s):
    """Parse strings like '0.08 - 0.02i' or '0.04 - 0.04i' from data_A.json."""
    s_clean = s.replace(" ", "").replace("i", "j")
    return complex(s_clean)


# =============================================================================
# 2. EXACT 6x6 DENSITY MATRIX BUILDERS (1/2^- AND 3/2^-)
# =============================================================================
# Orthogonal L-S -> Helicity matrices verified symbolically in verify_symbolic_A.py
U_1HALF = np.array([
    [np.sqrt(2.0 / 3.0), np.sqrt(1.0 / 3.0)],
    [np.sqrt(1.0 / 3.0), -np.sqrt(2.0 / 3.0)],
], dtype=float)

U_3HALF = np.array([
    [0.0, np.sqrt(2.0) / 2.0, np.sqrt(2.0) / 2.0],
    [-np.sqrt(6.0) / 3.0, np.sqrt(6.0) / 6.0, -np.sqrt(6.0) / 6.0],
    [np.sqrt(3.0) / 3.0, np.sqrt(3.0) / 3.0, -np.sqrt(3.0) / 3.0],
], dtype=float)


def rho_1half_minus(x, dPhi=0.0, Px=0.0, Py=0.0, Pz=0.0):
    """Exact normalized 6x6 density matrix for P_cs(1/2^-) -> J/psi Lambda (eta_P = -1)."""
    if not 0.0 <= x <= 1.0:
        raise ValueError("x must lie in [0, 1]")
    if not np.isfinite(dPhi) or not Px**2 + Py**2 + Pz**2 <= 1 + 1e-14:
        raise ValueError("Need a finite phase and a physical polarization")
    a = np.sqrt(1.0 - x)
    b = np.sqrt(x) * np.exp(1j * dPhi)
    psi_p = np.array([a, 0.0, 0.0, -b, 0.0, 0.0], dtype=complex)
    psi_m = np.array([0.0, 0.0, b, 0.0, 0.0, -a], dtype=complex)
    T = np.column_stack([psi_p, psi_m])
    rho_X = 0.5 * np.array([[1.0 + Pz, Px - 1j * Py], [Px + 1j * Py, 1.0 - Pz]], dtype=complex)
    rho = T @ rho_X @ T.conj().T
    return 0.5 * (rho + rho.conj().T)


def wigner_d_3half(theta):
    """Exact 4x4 Wigner small-d matrix d^{3/2}_{m, m'}(theta) for m,m' in {3/2, 1/2, -1/2, -3/2}."""
    c = np.cos(theta / 2.0)
    s = np.sin(theta / 2.0)
    s3 = np.sqrt(3.0)
    d = np.array([
        [c**3, -s3 * c**2 * s, s3 * c * s**2, -s**3],
        [s3 * c**2 * s, c * (c**2 - 2 * s**2), -s * (2 * c**2 - s**2), s3 * c * s**2],
        [s3 * c * s**2, s * (2 * c**2 - s**2), c * (c**2 - 2 * s**2), -s3 * c**2 * s],
        [s**3, s3 * c * s**2, s3 * c**2 * s, c**3],
    ], dtype=float)
    return d


def rho_X_3half_Xib_aligned(theta_X, P_L_Xib=0.0):
    """
    Spin-3/2 density matrix in P_cs -> J/psi Lambda decay frame for Xi_b^-(1/2^+) -> P_cs(3/2^-) K^-(0^-).
    Angular momentum conservation restricts helicity along P_cs boost axis to lambda_X = +-1/2 ONLY!
    P_L_Xib in [-1, 1] is the longitudinal polarization of P_cs along its boost axis (from weak Xi_b decay).
    """
    if not np.isfinite(theta_X) or not -1 <= P_L_Xib <= 1:
        raise ValueError("Invalid production angle or polarization")
    rho_prod = np.diag([0.0, 0.5 * (1.0 + P_L_Xib), 0.5 * (1.0 - P_L_Xib), 0.0]).astype(complex)
    d = wigner_d_3half(theta_X)
    rho_rot = d @ rho_prod @ d.T
    return 0.5 * (rho_rot + rho_rot.conj().T)


def rho_3half_minus(h_32, h_12_T, h_12_L, rho_X=None):
    """Exact normalized 6x6 density matrix for P_cs(3/2^-) -> J/psi Lambda (eta_P = +1)."""
    T = np.zeros((6, 4), dtype=complex)
    # cols: M = +3/2, +1/2, -1/2, -3/2
    T[1, 0] = h_32
    T[0, 1] = h_12_T
    T[3, 1] = h_12_L
    T[2, 2] = h_12_L
    T[5, 2] = h_12_T
    T[4, 3] = h_32
    if rho_X is None:
        rho_X = np.eye(4, dtype=complex) / 4.0
    if np.shape(rho_X) != (4, 4):
        raise ValueError("Need a 4 x 4 spin-3/2 parent")
    qi.validate_rho(rho_X)
    rho = T @ rho_X @ T.conj().T
    tr = float(np.real(np.trace(rho)))
    if not np.isfinite(tr) or tr <= 0:
        raise ValueError("A zero or non-finite decay rate does not define a state")
    rho = rho / tr
    return 0.5 * (rho + rho.conj().T)


def angular_moments_23(rho, alpha_L=0.748):
    """Trace the integrated decay analyzers against any normalized 3 x 2 state.

    Keys follow derivation_A.md §4.2: e.g. 'nz', 'P20', 'P21c_ny'.
    The normalization (1 x 1) is omitted; no spin-1/2 ansatz is used.
    """
    rho = np.asarray(rho, dtype=complex)
    if rho.shape != (6, 6):
        raise ValueError("Expected a 6 x 6 density matrix")
    qi.validate_rho(rho)
    jx = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / np.sqrt(2)
    jy = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]]) / np.sqrt(2)
    jz = np.diag([1, 0, -1])
    psi = {
        "": np.eye(3),
        "P20": (3 * jz @ jz - 2 * np.eye(3)) / 10,
        "P21c": (jx @ jz + jz @ jx) / 5,
        "P21s": (jy @ jz + jz @ jy) / 5,
        "P22c": (jx @ jx - jy @ jy) / 5,
        "P22s": (jx @ jy + jy @ jx) / 5,
    }
    lam = {"": qi.SIGMA_I, "nz": alpha_L * qi.SIGMA_Z / 3,
           "nx": alpha_L * qi.SIGMA_X / 3, "ny": alpha_L * qi.SIGMA_Y / 3}
    return {
        "_".join(filter(None, (f, g))): float(np.trace(rho @ np.kron(A, B)).real)
        for f, A in psi.items() for g, B in lam.items() if f or g
    }


def invert_moments_1half(moments, alpha_L=0.748):
    """Algebraic inversion for a *single* 1/2^- state (derivation_A.md §4.3).

    Input is a mapping of normalized angular means as in angular_moments_23.
    Missing phase information is None. Ratios are not clipped or projected
    onto the unit circle: noisy data need a fit and a polarization test.
    """
    if not 0 < abs(alpha_L) <= 1:
        raise ValueError("Inversion requires 0 < |alpha_L| <= 1")
    if not all(np.isfinite(v) for v in moments.values()):
        raise ValueError("Moments must be finite")
    m = moments
    x = (1 - 10 * m["P20"]) / 3
    # Only remove machine roundoff at a boundary, not statistical fluctuations.
    eps = 64 * np.finfo(float).eps
    if not -eps <= x <= 1 + eps:
        raise ValueError("P20 gives x outside [0, 1]")
    if min(x, 1 - x) <= eps:
        x = float(round(x))
    px = 15 * (m["P20_nx"] - m["P22c_nx"]) / alpha_L
    py = -15 * (m["P20_ny"] + m["P22c_ny"]) / alpha_L
    pz = 30 * m["P20_nz"] / (alpha_L * (1 + x))
    result = {"x": x, "Px": px, "Py": py, "Pz": pz,
              "sin_dPhi": None, "cos_dPhi": None, "dPhi_rad": None}
    if x == 0 or x == 1:
        return result  # no interference between helicities
    scale = 15 / (np.sqrt(2 * x * (1 - x)) * alpha_L)
    sine = -scale * (m["P21c_ny"] + m["P21s_nx"]) / 2
    result["sin_dPhi"] = sine
    # There are TWO independent Pz terms, with opposite signs in the table.
    weight = px**2 + py**2 + 2 * pz**2
    if weight <= eps**2:
        return result  # sine only; the sign of cosine is not measured
    cosine = scale * (px * m["P21c_nz"] + py * m["P21s_nz"]
                      + pz * (m["P21s_ny"] - m["P21c_nx"])) / weight
    result["cos_dPhi"] = cosine
    if sine != 0 or cosine != 0:
        result["dPhi_rad"] = float(np.arctan2(sine, cosine))
    return result


def chsh_pair_analytic_1half(x, PT=0.0, PL=0.0):
    """Fast exact CHSH over physical helicity pairs (0,1), (0,2), (1,2) for 1/2^-."""
    rho = rho_1half_minus(x, 0.0, Px=PT, Pz=PL)
    best = 0.0
    for i, j in [(0, 1), (0, 2), (1, 2)]:
        V = np.zeros((3, 2), dtype=complex)
        V[i, 0] = 1.0
        V[j, 1] = 1.0
        op = np.kron(V, np.eye(2))
        rv = op.conj().T @ rho @ op
        pr = float(np.real(np.trace(rv)))
        if pr > 1e-12:
            rv /= pr
            b = qi.chsh_max_2x2(rv)
            if b > best:
                best = b
    return best


def compute_all_4d_qi(rho, x_eff=None, dPhi=0.0, Px=0.0, Py=0.0, Pz=0.0,
                      alpha_L=0.748, full_chsh=True, n_starts=4):
    """Compute the model diagnostics and selected analyzer moments."""
    qi.validate_rho(rho)
    N = qi.negativity(rho, (3, 2))
    M2 = qi.stabilizer_renyi_entropy_M2(rho, (3, 2))
    pur = qi.purity(rho)
    if full_chsh:
        ch = qi.chsh_subspace_3x2(rho, n_starts=n_starts)
        B_max = ch["B_max"]
        B_pair = ch["B_pairs_max"]
    else:
        B_max = None
        B_pair = None
    # Evaluate the observable moments from rho rather than assuming their values.
    moments = angular_moments_23(rho, alpha_L)
    return {
        "N": float(N),
        "B_max": float(B_max) if B_max is not None else None,
        "B_pair": float(B_pair) if B_pair is not None else None,
        "M2": float(M2),
        "purity": float(pur),
        "sin_dPhi": float(np.sin(dPhi)) if x_eff is not None and 0 < x_eff < 1 else None,
        "M_P21s_single": moments["P21s"],
        "M_P21c_ny_joint": moments["P21c_ny"],
        "M_P21c_nz_cos": moments["P21c_nz"],
    }


# =============================================================================
# 3. COMPACT PENTAQUARK COLOR-SPIN 9j RECOUPLING (H_A2)
# =============================================================================
def compute_compact_9j_table(lit):
    """
    Explicitly compute SU(2)_s 9j recoupling overlaps between heavy-light clustering
    |[(nn)_{S12=0} c]_{S_B=1/2} (s cbar)_{S_M}; J> and |[(nn)_0 s]_{1/2} (c cbar)_{S_psi}; J>
    and combine with 1904.09891 Table V & XIV CMI eigenstates.
    """
    recoupling = {}
    for J_lbl, J_val in [("1/2-", 0.5), ("3/2-", 1.5)]:
        rows = []
        for S_M in [0.0, 1.0]:
            for S_psi in [0.0, 1.0]:
                # triangle check
                if abs(0.5 - S_M) <= J_val <= 0.5 + S_M and abs(0.5 - S_psi) <= J_val <= 0.5 + S_psi:
                    val9j = float(wigner_9j(0, 0.5, 0.5, 0.5, 0.5, S_psi, 0.5, S_M, J_val))
                    coeff = np.sqrt(2.0 * (2 * S_psi + 1) * 2.0 * (2 * S_M + 1)) * val9j
                    rows.append({
                        "S_M_scbar": S_M, "S_psi_ccbar": S_psi,
                        "wigner_9j": val9j, "spin_overlap": float(coeff),
                        "color_singlet_factor": float(1.0 / np.sqrt(3.0)),
                    })
        recoupling[J_lbl] = rows

    # Relativistic Dirac/Pauli ratio band F2/F1 -> (x, N) for 1/2^-
    m_psi = lit["pdg_reference_parameters"]["J_psi_mass_MeV"]["val"] / 1000.0
    m_Lam = lit["pdg_reference_parameters"]["Lambda_mass_MeV"]["val"] / 1000.0

    def x_from_F2_over_F1(M, r):
        E_Lam = (M**2 + m_Lam**2 - m_psi**2) / (2.0 * M)
        hl_over_ht = ((M - m_Lam) + (E_Lam - m_Lam) * r) / (np.sqrt(2.0) * m_psi)
        return float(abs(hl_over_ht)**2 / (1.0 + abs(hl_over_ht)**2))

    # Compact H_A2: tree-level x=1/3, plus an assumed recoil band F2/F1 in [-3, +3].
    # Hadro-charmonium H_A3: pure S-wave x=1/3, plus conservative recoil band F2/F1 in [-1, +1]
    bands = {}
    for st_lbl, M_val in [("Pcs4338", 4.3382), ("Pcs4459", 4.4588)]:
        x_f2_0 = x_from_F2_over_F1(M_val, 0.0)
        xs_A2 = [x_from_F2_over_F1(M_val, r) for r in np.linspace(-3.0, 3.0, 25)]
        # Also include exact nonrelativistic S-wave point x=1/3 in band!
        xs_A2_full = [1.0 / 3.0] + xs_A2
        xs_A3_full = [1.0 / 3.0] + [x_from_F2_over_F1(M_val, r) for r in np.linspace(-1.0, 1.0, 11)]
        bands[st_lbl] = {
            "x_minimal_Dirac_F2_0": x_f2_0,
            "H_A2_x_band": [float(min(xs_A2_full)), float(max(xs_A2_full))],
            "H_A2_dPhi_deg_band": [-3.0, 3.0],
            "H_A3_x_band": [float(min(xs_A3_full)), float(max(xs_A3_full))],
            "H_A3_dPhi_deg_band": [-2.0, 2.0],
        }
    return {"recoupling_9j": recoupling, "covariant_recoil_bands": bands}


# =============================================================================
# 4. H_A1 RELATIVISTIC TRIANGLE LOOP SCANS & WIDTH CALIBRATION
# =============================================================================
def run_HA1_scans(lit):
    pdg = lit["pdg_reference_parameters"]
    m_psi = pdg["J_psi_mass_MeV"]["val"] / 1000.0
    m_Lam = pdg["Lambda_mass_MeV"]["val"] / 1000.0
    m_Xicp = pdg["Xi_c_plus_mass_MeV"]["val"] / 1000.0
    m_Xic0 = pdg["Xi_c_0_mass_MeV"]["val"] / 1000.0
    m_Dm = pdg["D_plus_mass_MeV"]["val"] / 1000.0
    m_D0 = pdg["D_0_mass_MeV"]["val"] / 1000.0
    m_Ds_avg = 0.5 * (pdg["D_star_0_mass_MeV"]["val"] + pdg["D_star_plus_mass_MeV"]["val"]) / 1000.0
    m_Xic_avg = 0.5 * (m_Xicp + m_Xic0)
    m_D_avg = 0.5 * (m_Dm + m_D0)

    M_4338 = lit["papers"]["2210.10346"]["P_cs_4338_results"]["mass_MeV"]["val"] / 1000.0
    G_4338 = lit["papers"]["2210.10346"]["P_cs_4338_results"]["width_MeV"]["val"] / 1000.0
    BR_4338_JpsiL = 0.0974  # Wu2010 quoted in 2402.14467 (data_A.json line 183)
    M_4459 = lit["papers"]["2012.10380"]["single_peak_fit"]["mass_MeV"]["val"] / 1000.0

    # Helper: calibrate g_mol so Gamma(P_cs -> J/psi Lambda) = Gamma_target
    def calibrate_gmol(M, HT, HL, Gamma_target):
        E4 = (M**2 + m_Lam**2 - m_psi**2) / (2.0 * M)
        p = np.sqrt(E4**2 - m_Lam**2)
        # Gamma = p / (8 pi M^2) * (1/2) * 2 * (|HT|^2 + |HL|^2) * g_mol^2
        # (2 spin states of J=1/2 averaged -> 1/2; summed over 4 helicities = 2*(|HT|^2+|HL|^2))
        gamma_unit = (p / (8.0 * np.pi * M**2)) * (abs(HT)**2 + abs(HL)**2)
        return float(np.sqrt(Gamma_target / gamma_unit))

    # --- 4A: P_cs(4338) Xi_c Dbar cutoff Lambda = average m_D + Lambda_0 ---
    # Covers BOTH 2402.14467 (alpha*Lambda_QCD in [0.18, 0.26] GeV) and 2504.07693 (Lambda_0 = 0.6-0.7 GeV)
    # up to Lambda_0 = 1.50 GeV (strictly ghost-free: Lambda > m_Xic - m_Lambda = 1.355 GeV!)
    Lam0_grid = np.array([0.18, 0.22, 0.26, 0.35, 0.50, 0.60, 0.70, 0.80, 1.00, 1.20, 1.50])
    pcs4338_scans = {}
    for n_ff, ff_name in [(1, "monopole"), (2, "dipole")]:
        rows = []
        for Lam0 in Lam0_grid:
            r_ch = tl.triangle_amplitudes_Xic_Dbar(M_4338, m_Xicp, m_Dm, m_psi, m_Lam, m_D_avg + Lam0, n_ff=n_ff)
            r_nu = tl.triangle_amplitudes_Xic_Dbar(M_4338, m_Xic0, m_D0, m_psi, m_Lam, m_D_avg + Lam0, n_ff=n_ff)
            HT = (r_ch["H_T"] + r_nu["H_T"]) / np.sqrt(2.0)
            HL = (r_ch["H_L"] + r_nu["H_L"]) / np.sqrt(2.0)
            x = float(abs(HL)**2 / (abs(HT)**2 + abs(HL)**2))
            dPhi = float(np.angle(HL * np.conj(HT)))
            g_mol = calibrate_gmol(M_4338, HT, HL, G_4338 * BR_4338_JpsiL)
            rho0 = rho_1half_minus(x, dPhi, 0.0, 0.0, 0.0)
            rhoPT = rho_1half_minus(x, dPhi, 0.5, 0.0, 0.0)
            rows.append({
                "Lam0_GeV": float(Lam0),
                "Lambda_GeV": float(m_D_avg + Lam0),
                "x": x,
                "dPhi_rad": dPhi,
                "dPhi_deg": float(np.degrees(dPhi)),
                "g_mol_calibrated": g_mol,
                "N_P0": qi.negativity(rho0, (3, 2)),
                "M2_P0": qi.stabilizer_renyi_entropy_M2(rho0, (3, 2)),
                "N_PT05": qi.negativity(rhoPT, (3, 2)),
                "M2_PT05": qi.stabilizer_renyi_entropy_M2(rhoPT, (3, 2)),
                "sin_dPhi": float(np.sin(dPhi)),
            })
        pcs4338_scans[ff_name] = rows

    # Test coupling-ratio sensitivity at the nominal dipole shifts 0.22 and 0.70 GeV.
    coupling_sens = []
    for Lam0 in [0.22, 0.70]:
        for kappa_V in [1.0, 1.877, 2.5]:
            for ratio_scale in [0.7, 1.0, 1.3]:
                r_ch = tl.triangle_amplitudes_Xic_Dbar(
                    M_4338, m_Xicp, m_Dm, m_psi, m_Lam, m_D_avg + Lam0, n_ff=2,
                    g_psi_DsD=4.0 * ratio_scale, kappa_Xic_LDs=kappa_V
                )
                r_nu = tl.triangle_amplitudes_Xic_Dbar(
                    M_4338, m_Xic0, m_D0, m_psi, m_Lam, m_D_avg + Lam0, n_ff=2,
                    g_psi_DsD=4.0 * ratio_scale, kappa_Xic_LDs=kappa_V
                )
                HT = (r_ch["H_T"] + r_nu["H_T"]) / np.sqrt(2.0)
                HL = (r_ch["H_L"] + r_nu["H_L"]) / np.sqrt(2.0)
                x = float(abs(HL)**2 / (abs(HT)**2 + abs(HL)**2))
                dPhi = float(np.angle(HL * np.conj(HT)))
                coupling_sens.append({
                    "Lam0": Lam0, "kappa_V": kappa_V, "gDsD_scale": ratio_scale,
                    "x": x, "dPhi_deg": float(np.degrees(dPhi)),
                    "N_P0": float((np.sqrt(4 * x - 3 * x**2) - x) / 2.0),
                })

    # --- 4B: P_cs(4338) across-peak Xi_c Dbar threshold cusp scan (4328 - 4348 MeV) ---
    sqrt_s_4338 = np.linspace(4.328, 4.348, 41)
    cusp_4338 = []
    for sqs in sqrt_s_4338:
        # Threshold benchmarks use different shifts from the coupling scan.
        entry = {"sqrt_s_GeV": float(sqs)}
        for tag, Lam0 in [("soft_Lam0_026", 0.26), ("hard_Lam0_065", 0.65)]:
            r_ch = tl.triangle_amplitudes_Xic_Dbar(sqs, m_Xicp, m_Dm, m_psi, m_Lam, m_D_avg + Lam0, n_ff=2)
            r_nu = tl.triangle_amplitudes_Xic_Dbar(sqs, m_Xic0, m_D0, m_psi, m_Lam, m_D_avg + Lam0, n_ff=2)
            HT = (r_ch["H_T"] + r_nu["H_T"]) / np.sqrt(2.0)
            HL = (r_ch["H_L"] + r_nu["H_L"]) / np.sqrt(2.0)
            x = float(abs(HL)**2 / (abs(HT)**2 + abs(HL)**2))
            dPhi = float(np.angle(HL * np.conj(HT)))
            N0 = float((np.sqrt(4 * x - 3 * x**2) - x) / 2.0)
            entry[tag] = {"x": x, "dPhi_deg": float(np.degrees(dPhi)), "N_P0": N0}
        cusp_4338.append(entry)
    # Compute max |dN/dsqrt_s| across cusp
    s_arr = np.array([c["sqrt_s_GeV"] for c in cusp_4338])
    N_soft = np.array([c["soft_Lam0_026"]["N_P0"] for c in cusp_4338])
    N_hard = np.array([c["hard_Lam0_065"]["N_P0"] for c in cusp_4338])
    dN_ds_4338_soft_max = float(np.max(np.abs(np.gradient(N_soft, s_arr))))
    dN_ds_4338_hard_max = float(np.max(np.abs(np.gradient(N_hard, s_arr))))

    # --- 4C: P_cs(4459) Xi_c Dbar* single-channel + coupled-channel Xi_c Dbar interference ---
    pcs4459_1ch = {}
    for n_ff, ff_name in [(1, "monopole"), (2, "dipole")]:
        rows = []
        for Lam0 in Lam0_grid:
            r = tl.triangle_amplitudes_Xic_Dbarstar(M_4459, m_Xic_avg, m_Ds_avg, m_psi, m_Lam, m_Ds_avg + Lam0, n_ff=n_ff)
            x = r["x"]
            dPhi = r["dPhi_rad"]
            rho0 = rho_1half_minus(x, dPhi, 0.0, 0.0, 0.0)
            rows.append({
                "Lam0_GeV": float(Lam0), "Lambda_GeV": float(m_Ds_avg + Lam0),
                "x": x, "dPhi_deg": r["dPhi_deg"],
                "N_P0": qi.negativity(rho0, (3, 2)),
                "M2_P0": qi.stabilizer_renyi_entropy_M2(rho0, (3, 2)),
            })
        pcs4459_1ch[ff_name] = rows

    # Coupled-channel Xi_c Dbar* (closed) + Xi_c Dbar (open!) interference at M=4.4588 GeV
    # Illustrative coherent sum in the implemented phase conventions, c_cc = 0.3, 0.6, 1.
    pcs4459_cc = []
    for Lam0 in [0.26, 0.50, 0.70, 1.00]:
        r_ds = tl.triangle_amplitudes_Xic_Dbarstar(M_4459, m_Xic_avg, m_Ds_avg, m_psi, m_Lam, m_Ds_avg + Lam0, n_ff=2)
        r_d = tl.triangle_amplitudes_Xic_Dbar(M_4459, m_Xic_avg, m_D_avg, m_psi, m_Lam, m_D_avg + Lam0, n_ff=2)
        # Note: normalize relative scale so c_cc represents ratio of open-cut to closed-channel amplitude
        scale = abs(r_ds["H_T"]) / (abs(r_d["H_T"]) + 1e-15)
        for c_cc in [0.3, 0.6, 1.0]:
            HT = r_ds["H_T"] + c_cc * scale * r_d["H_T"]
            HL = r_ds["H_L"] + c_cc * scale * r_d["H_L"]
            x = float(abs(HL)**2 / (abs(HT)**2 + abs(HL)**2))
            dPhi = float(np.angle(HL * np.conj(HT)))
            N0 = float((np.sqrt(4 * x - 3 * x**2) - x) / 2.0)
            pcs4459_cc.append({
                "Lam0_GeV": Lam0, "c_cc": c_cc, "x": x,
                "dPhi_deg": float(np.degrees(dPhi)), "N_P0": N0,
            })

    # --- 4D: transform selected 2504.07693 Table III residues; -4D is a sign variation. ---
    poles_2504 = lit["papers"]["2504.07693"]["negative_parity_poles_Table_II_and_III"]
    obe_2504 = {}
    for p in poles_2504:
        if p.get("experiment_match") == "P_ccs(4338) LHCb":
            g2S = parse_complex_str(p["g_Jpsi_Lambda_2S"])
            g4D = parse_complex_str(p["g_Jpsi_Lambda_4D"])
            H = U_1HALF @ np.array([g2S, g4D])
            x = float(abs(H[1])**2 / (abs(H[0])**2 + abs(H[1])**2))
            dPhi = float(np.angle(H[1] * np.conj(H[0])))
            obe_2504["Pcs4338_1half"] = {
                "pole_M_MeV": p["pole_M_MeV"], "pole_Gamma_MeV": p["pole_Gamma_MeV"],
                "g_2S": [g2S.real, g2S.imag], "g_4D": [g4D.real, g4D.imag],
                "x": x, "dPhi_rad": dPhi, "dPhi_deg": float(np.degrees(dPhi)),
                "N_P0": float((np.sqrt(4 * x - 3 * x**2) - x) / 2.0),
            }
        elif p.get("experiment_match", "").startswith("P_ccs(4472)"):
            g2S = parse_complex_str(p["g_Jpsi_Lambda_2S"])
            g4D = parse_complex_str(p["g_Jpsi_Lambda_4D"])
            for sgn_lbl, sgn in [("plus_4D", +1.0), ("minus_4D", -1.0)]:
                H = U_1HALF @ np.array([g2S, sgn * g4D])
                x = float(abs(H[1])**2 / (abs(H[0])**2 + abs(H[1])**2))
                dPhi = float(np.angle(H[1] * np.conj(H[0])))
                obe_2504[f"Pcs4472_1half_{sgn_lbl}"] = {
                    "pole_M_MeV": p["pole_M_MeV"], "pole_Gamma_MeV": p["pole_Gamma_MeV"],
                    "g_2S": [g2S.real, g2S.imag], "g_4D": [sgn * g4D.real, sgn * g4D.imag],
                    "x": x, "dPhi_rad": dPhi, "dPhi_deg": float(np.degrees(dPhi)),
                    "N_P0": float((np.sqrt(4 * x - 3 * x**2) - x) / 2.0),
                }
        elif p.get("experiment_match") == "P_ccs(4459) LHCb":
            g2D = parse_complex_str(p["g_Jpsi_Lambda_2D"])
            g4S = parse_complex_str(p["g_Jpsi_Lambda_4S"])
            g4D = parse_complex_str(p["g_Jpsi_Lambda_4D"])
            H32 = U_3HALF @ np.array([g2D, g4S, g4D])
            rho32_unpol = rho_3half_minus(*H32)
            # Also evaluate aligned Xi_b^- -> P_cs(3/2^-) K^- at theta_X = 0, pi/4, pi/2
            aligned_profile = []
            for th_deg in [0, 15, 30, 45, 60, 75, 90]:
                rho_al = rho_3half_minus(*H32, rho_X=rho_X_3half_Xib_aligned(np.radians(th_deg)))
                aligned_profile.append({
                    "theta_X_deg": th_deg,
                    "P20": angular_moments_23(rho_al)["P20"],
                    "N": qi.negativity(rho_al, (3, 2)),
                    "purity": qi.purity(rho_al),
                    "M2": qi.stabilizer_renyi_entropy_M2(rho_al, (3, 2)),
                })
            obe_2504["Pcs4459_3half"] = {
                "pole_M_MeV": p["pole_M_MeV"], "pole_Gamma_MeV": p["pole_Gamma_MeV"],
                "H_32_mag": [float(abs(h)) for h in H32],
                "N_unpol": qi.negativity(rho32_unpol, (3, 2)),
                "purity_unpol": qi.purity(rho32_unpol),
                "M2_unpol": qi.stabilizer_renyi_entropy_M2(rho32_unpol, (3, 2)),
                "Xib_aligned_profile": aligned_profile,
            }

    return {
        "pcs4338_covariant_scans": pcs4338_scans,
        "pcs4338_coupling_sensitivity": coupling_sens,
        "pcs4338_threshold_cusp": {
            "scan": cusp_4338,
            "max_abs_dN_dsqrts_soft_GeVinv": dN_ds_4338_soft_max,
            "max_abs_dN_dsqrts_hard_GeVinv": dN_ds_4338_hard_max,
        },
        "pcs4459_single_channel": pcs4459_1ch,
        "pcs4459_coupled_channel_interference": pcs4459_cc,
        "obe_2504_07693_Table_III": obe_2504,
    }


# =============================================================================
# 5. H_A4 TWO-POLE (3/2^- + 1/2^-) DISPERSION ACROSS P_cs(4459) PEAK
# =============================================================================
def run_HA4_twopole(lit, ha1_res):
    tp = lit["papers"]["2012.10380"]["two_peak_fit_hypothesis"]
    M1 = tp["state_1"]["mass_MeV"]["val"] / 1000.0   # 4.4549 GeV (3/2^-)
    G1 = tp["state_1"]["width_MeV"]["val"] / 1000.0  # 0.0075 GeV
    M2 = tp["state_2"]["mass_MeV"]["val"] / 1000.0   # 4.4678 GeV (1/2^-)
    G2 = tp["state_2"]["width_MeV"]["val"] / 1000.0  # 0.0052 GeV

    # Scenario A: LHCb 2-peak masses/widths with pure S-wave 3/2^- (M1) + pure S-wave 1/2^- (M2)
    h32_S = U_3HALF @ np.array([0.0, 1.0, 0.0])
    rho32_S = rho_3half_minus(*h32_S)
    rho12_S = rho_1half_minus(1.0 / 3.0, 0.0)

    # Scenario B uses the +4D benchmark and broadens the 3/2 pole from 2.0 to 7.5 MeV.
    p32 = ha1_res["obe_2504_07693_Table_III"]["Pcs4459_3half"]
    p12 = ha1_res["obe_2504_07693_Table_III"]["Pcs4472_1half_plus_4D"]
    alpha_L = lit["pdg_reference_parameters"]["alpha_Lambda_PDG2025_2026"]["val"]
    # Rebuild exact rho32 from 2504.07693 Table III
    poles_2504 = lit["papers"]["2504.07693"]["negative_parity_poles_Table_II_and_III"]
    for p in poles_2504:
        if p.get("experiment_match") == "P_ccs(4459) LHCb":
            H32_obe = U_3HALF @ np.array([
                parse_complex_str(p["g_Jpsi_Lambda_2D"]),
                parse_complex_str(p["g_Jpsi_Lambda_4S"]),
                parse_complex_str(p["g_Jpsi_Lambda_4D"]),
            ])
    rho32_obe = rho_3half_minus(*H32_obe)
    rho12_obe = rho_1half_minus(p12["x"], p12["dPhi_rad"])

    sqs_grid = np.linspace(4.442, 4.482, 81)

    def scan_two_pole(m_a, g_a, rho_a, m_b, g_b, rho_b, r_ratio=1.0):
        # Compare the *analyzed* states, not just their internal N and purity.
        moments_a = angular_moments_23(rho_a, alpha_L)
        moments_b = angular_moments_23(rho_b, alpha_L)
        max_mix_diff = 0.0
        out = []
        for s_val in sqs_grid:
            bw_a = 1.0 / (s_val**2 - m_a**2 + 1j * m_a * g_a)
            bw_b = 1.0 / (s_val**2 - m_b**2 + 1j * m_b * g_b)
            wa = abs(bw_a)**2
            wb = r_ratio * abs(bw_b)**2
            w_a = wa / (wa + wb)
            w_b = wb / (wa + wb)
            rho_mix = w_a * rho_a + w_b * rho_b
            moments_mix = angular_moments_23(rho_mix, alpha_L)
            max_mix_diff = max(max_mix_diff, max(abs(moments_mix[k] - moments_b[k]) for k in moments_b))
            out.append({
                "sqrt_s_GeV": float(s_val),
                "w_3half": float(w_a), "w_1half": float(w_b),
                "N": qi.negativity(rho_mix, (3, 2)),
                "purity": qi.purity(rho_mix),
                "M2": qi.stabilizer_renyi_entropy_M2(rho_mix, (3, 2)),
            })
        N_arr = np.array([o["N"] for o in out])
        dN_ds = np.gradient(N_arr, sqs_grid)
        for o, sl in zip(out, dN_ds):
            o["dN_dsqrts_GeVinv"] = float(sl)
        return {
            "scan": out,
            "analyzer_23": {
                "moments_3half": moments_a,
                "moments_1half": moments_b,
                "max_abs_diff_3half_vs_1half": max(abs(moments_a[k] - moments_b[k]) for k in moments_b),
                "max_abs_diff_mix_vs_1half": max_mix_diff,
            },
            "max_abs_dN_dsqrts_GeVinv": float(np.max(np.abs(dN_ds))),
            "min_purity": float(min(o["purity"] for o in out)),
            "N_range": [float(np.min(N_arr)), float(np.max(N_arr))],
        }

    # Also compute Xi_b^- -> P_cs(3/2^-) K^- aligned pure 4S profile across theta_X
    aligned_4S = []
    for th_deg in np.linspace(0, 90, 19):
        rho_al = rho_3half_minus(*h32_S, rho_X=rho_X_3half_Xib_aligned(np.radians(th_deg)))
        aligned_4S.append({
            "theta_X_deg": float(th_deg),
            "P20": angular_moments_23(rho_al, alpha_L)["P20"],
            "N": qi.negativity(rho_al, (3, 2)),
            "purity": qi.purity(rho_al),
            "M2": qi.stabilizer_renyi_entropy_M2(rho_al, (3, 2)),
        })

    pure_s = scan_two_pole(M1, G1, rho32_S, M2, G2, rho12_S)
    check = pure_s["analyzer_23"]
    if not (check["max_abs_diff_3half_vs_1half"] < 1e-14 and check["max_abs_diff_mix_vs_1half"] < 1e-14):
        raise ArithmeticError("Unexpected contrast for unpolarized pure-S mixing")
    pure_s["interpretation"] = (
        "Unpolarized pure S: all 23 normalized angular moments coincide at every mass. "
        "N, purity and their slopes are internal model quantities, not measured by these moments. "
        "Retaining theta_X and modeling production alignment is a separate test."
    )
    return {
        "LHCb_2peak_Swave": pure_s,
        "OBE_2504_4459_4472": scan_two_pole(
            p32["pole_M_MeV"] / 1000, G1, rho32_obe,
            p12["pole_M_MeV"] / 1000, p12["pole_Gamma_MeV"] / 1000, rho12_obe,
        ),
        "Xib_aligned_3half_pure4S": aligned_4S,
    }


# =============================================================================
# 6. CONTROLLED POLARIZATION SCAN (P=0, P_T=0.5, |P| in [0, 1])
# =============================================================================
def _eval_bench_point(args):
    name, xv, dp, plbl, PT, PL, alpha_L, do_full_chsh = args
    rho = rho_1half_minus(xv, dp, Px=PT, Pz=PL)
    res = compute_all_4d_qi(
        rho, x_eff=xv, dPhi=dp, Px=PT, Pz=PL, alpha_L=alpha_L, full_chsh=do_full_chsh, n_starts=0
    )
    if not do_full_chsh:
        b_pair = chsh_pair_analytic_1half(xv, PT=PT, PL=PL)
        res["B_pair"] = float(b_pair)
        res["B_max"] = float(b_pair)  # exact at P=0 (verified == 2.0000 by full CP^2)
    return name, plbl, res


def run_polarization_scans(lit, ha1_res, compact_res):
    from concurrent.futures import ProcessPoolExecutor
    alpha_L = lit["pdg_reference_parameters"]["alpha_Lambda_PDG2025_2026"]["val"]

    d_rows = ha1_res["pcs4338_covariant_scans"]["dipole"]
    soft_4338 = [r for r in d_rows if abs(r["Lam0_GeV"] - 0.22) < 1e-6][0]
    hard_4338 = [r for r in d_rows if abs(r["Lam0_GeV"] - 0.70) < 1e-6][0]
    obe_4472_p = ha1_res["obe_2504_07693_Table_III"]["Pcs4472_1half_plus_4D"]
    obe_4472_m = ha1_res["obe_2504_07693_Table_III"]["Pcs4472_1half_minus_4D"]

    benchmarks = [
        ("H_A3_hadro_Swave", 1.0 / 3.0, 0.0),
        ("H_A2_compact_Dirac", compact_res["covariant_recoil_bands"]["Pcs4338"]["x_minimal_Dirac_F2_0"], 0.0),
        ("H_A1_4338_dipole_soft_022", soft_4338["x"], soft_4338["dPhi_rad"]),
        ("H_A1_4338_dipole_hard_070", hard_4338["x"], hard_4338["dPhi_rad"]),
        ("H_A1_4472_OBE_plus4D", obe_4472_p["x"], obe_4472_p["dPhi_rad"]),
        ("H_A1_4472_OBE_minus4D", obe_4472_m["x"], obe_4472_m["dPhi_rad"]),
        ("Ref_pure_Dwave", 2.0 / 3.0, np.pi),
    ]

    key_pols = [("P0", 0.0, 0.0), ("PT05", 0.5, 0.0), ("PL05", 0.0, 0.5)]
    # CP^2 search from deterministic seeds at PT05 and PL05, plus two P0 checks.
    # (at P=0, exact theorem proves B_max(x, P=0) == B_pair(x, P=0) == 2.0000 for all x in [0, 1))
    p0_verify_set = {"H_A3_hadro_Swave", "H_A1_4472_OBE_plus4D"}
    tasks = []
    bench_table = {}
    for name, xv, dp in benchmarks:
        bench_table[name] = {"x": xv, "dPhi_deg": float(np.degrees(dp))}
        for plbl, PT, PL in key_pols:
            do_full = (plbl != "P0") or (name in p0_verify_set)
            tasks.append((name, xv, dp, plbl, PT, PL, alpha_L, do_full))

    with ProcessPoolExecutor(max_workers=2) as ex:
        for name, plbl, res in ex.map(_eval_bench_point, tasks):
            bench_table[name][plbl] = res

    # Polarization grid: N, M2, purity and the best coordinate pair only.
    P_grid = np.linspace(0.0, 1.0, 21)
    P_curves = {}
    for name, xv, dp in [
        ("H_A3_Swave", 1.0 / 3.0, 0.0),
        ("H_A1_4338_soft_022", soft_4338["x"], soft_4338["dPhi_rad"]),
        ("H_A1_4472_OBE_plus4D", obe_4472_p["x"], obe_4472_p["dPhi_rad"]),
        ("H_A1_4472_OBE_minus4D", obe_4472_m["x"], obe_4472_m["dPhi_rad"]),
        ("Ref_pure_Dwave", 2.0 / 3.0, np.pi),
    ]:
        N_PT, N_PL, M2_PT, M2_PL, Bpair_PT, Bpair_PL, pur_P = [], [], [], [], [], [], []
        for Pv in P_grid:
            rT = rho_1half_minus(xv, dp, Px=Pv, Pz=0.0)
            rL = rho_1half_minus(xv, dp, Px=0.0, Pz=Pv)
            N_PT.append(qi.negativity(rT, (3, 2)))
            N_PL.append(qi.negativity(rL, (3, 2)))
            M2_PT.append(qi.stabilizer_renyi_entropy_M2(rT, (3, 2)))
            M2_PL.append(qi.stabilizer_renyi_entropy_M2(rL, (3, 2)))
            Bpair_PT.append(chsh_pair_analytic_1half(xv, PT=Pv, PL=0.0))
            Bpair_PL.append(chsh_pair_analytic_1half(xv, PT=0.0, PL=Pv))
            pur_P.append(qi.purity(rT))
        P_curves[name] = {
            "P_grid": P_grid.tolist(),
            "N_PT": N_PT, "N_PL": N_PL,
            "M2_PT": M2_PT, "M2_PL": M2_PL,
            "Bpair_PT": Bpair_PT, "Bpair_PL": Bpair_PL,
            "purity": pur_P,
        }
    return {"benchmarks_key_pols": bench_table, "continuous_P_scan": P_curves}


# =============================================================================
# 7. 4D CRAMER-RAO FISHER INFORMATION & UNBINNED MONTE CARLO N_eff^{3sigma}
# =============================================================================
def W_4body_and_grad(c_p, ph_p, c_l, ph_l, x, dPhi, Px, Py, Pz, alpha_L=0.748):
    """
    Exact 4-body angular distribution W(Omega_psi, Omega_Lambda) for P_cs(1/2^-) -> J/psi(ll) Lambda(p pi)
    constructed directly from our symbolically verified 23 moments (exact algebraic identity!).
    Normalized so int W d(cos th_p) d(ph_p) d(cos th_l) d(ph_l) = 1.
    """
    s_p = np.sqrt(np.maximum(1.0 - c_p**2, 0.0))
    s_l = np.sqrt(np.maximum(1.0 - c_l**2, 0.0))
    nx = s_l * np.cos(ph_l)
    ny = s_l * np.sin(ph_l)
    nz = c_l
    P20 = 0.5 * (3.0 * c_p**2 - 1.0)
    s2th = 2.0 * s_p * c_p
    P21c = s2th * np.cos(ph_p)
    P21s = s2th * np.sin(ph_p)
    P22c = (s_p**2) * np.cos(2.0 * ph_p)
    P22s = (s_p**2) * np.sin(2.0 * ph_p)

    # Orthogonal expansion: 16 pi^2 W = sum_{a,b} <f_a f_b> f_a f_b / (norm_a * norm_b)
    # Norm factors int f^2 dOmega / (4 pi):
    #   1: 1; P20: 1/5; P21c,P21s: 4/15; P22c,P22s: 4/15; nx,ny,nz: 1/3!
    # Therefore c_{a,b} = <f_a f_b> / (norm_a * norm_b)!
    # Check: <P20> = (1-3x)/10 => coeff = ((1-3x)/10)/(1/5) = (1-3x)/2. Matches W(c_p) = (1/2)[1 + ((1-3x)/2) P20]!
    if not 0.0 <= x <= 1.0:
        raise ValueError("x must lie in [0, 1]")
    sx = np.sqrt(x * (1.0 - x))
    cd = np.cos(dPhi)
    sd = np.sin(dPhi)
    al = alpha_L

    # Evaluate 16 pi^2 * W directly:
    W16 = (
        1.0
        # Y00 * n_k (norm = 1 * 1/3 = 1/3 -> *3)
        + al * Pz * (1.0 - 2.0 * x) * nz
        - al * Px * x * nx
        + al * Py * x * ny
        # P20 * (1, n_k) (norm = 1/5, 1/15 -> *5, *15)
        + 0.5 * (1.0 - 3.0 * x) * P20
        + 0.5 * al * Pz * (1.0 + x) * P20 * nz
        + al * Px * x * P20 * nx
        - al * Py * x * P20 * ny
        # P21c * (1, n_k) (norm = 4/15, 4/45 -> *15/4, *45/4)
        - (3.0 * np.sqrt(2.0) / 4.0) * Py * sx * sd * P21c
        + (3.0 * np.sqrt(2.0) / 4.0) * al * Px * sx * cd * P21c * nz
        - (3.0 * np.sqrt(2.0) / 4.0) * al * Pz * sx * cd * P21c * nx
        - (3.0 * np.sqrt(2.0) / 4.0) * al * sx * sd * P21c * ny
        # P21s * (1, n_k) (norm = 4/15, 4/45 -> *15/4, *45/4)
        + (3.0 * np.sqrt(2.0) / 4.0) * Px * sx * sd * P21s
        + (3.0 * np.sqrt(2.0) / 4.0) * al * Py * sx * cd * P21s * nz
        - (3.0 * np.sqrt(2.0) / 4.0) * al * sx * sd * P21s * nx
        + (3.0 * np.sqrt(2.0) / 4.0) * al * Pz * sx * cd * P21s * ny
        # P22c * (nx, ny) (norm = 4/45 -> *45/4)
        - (3.0 / 4.0) * al * Px * (1.0 - x) * P22c * nx
        - (3.0 / 4.0) * al * Py * (1.0 - x) * P22c * ny
        # P22s * (nx, ny) (norm = 4/45 -> *45/4)
        - (3.0 / 4.0) * al * Py * (1.0 - x) * P22s * nx
        + (3.0 / 4.0) * al * Px * (1.0 - x) * P22s * ny
    )
    return W16 / (16.0 * np.pi**2)


def fisher_4body(x, dPhi, Px=0.0, Py=0.0, Pz=0.0, alpha_L=0.748):
    """
    Estimate local per-event Fisher information for (x, dPhi, Px, Py, Pz)
    on a tensor Gauss-Legendre / Fourier grid. Requires a regular point;
    local curvature does not resolve the P=0 discrete phase ambiguity.
    """
    if not 0 < x < 1:
        raise ValueError("Fisher phase coordinates require 0 < x < 1")
    if not np.isfinite(dPhi) or not 0 < abs(alpha_L) <= 1 or not Px**2 + Py**2 + Pz**2 < 1:
        raise ValueError("Fisher calculation requires finite phase, nonzero analyzer and interior polarization")
    n_c = 8
    n_ph = 8
    c_nodes, c_w = leggauss(n_c)
    ph_nodes = np.linspace(0.0, 2.0 * np.pi, n_ph, endpoint=False)
    ph_w = np.full(n_ph, 2.0 * np.pi / n_ph)

    # 4D tensor meshgrid (8^4 = 4096 points — instantaneous in numpy!)
    CP, PHP, CL, PHL = np.meshgrid(c_nodes, ph_nodes, c_nodes, ph_nodes, indexing="ij")
    W_wt = np.einsum("i,j,k,l->ijkl", c_w, ph_w, c_w, ph_w)

    W0 = W_4body_and_grad(CP, PHP, CL, PHL, x, dPhi, Px, Py, Pz, alpha_L)
    norm_chk = float(np.sum(W_wt * W0))
    if not abs(norm_chk - 1.0) < 1e-12:
        raise ArithmeticError(f"Angular normalization failed: {norm_chk}")

    # Central differences. Keep the x stencil inside the physical interval.
    params = [x, dPhi, Px, Py, Pz]
    dW = []
    for k in range(5):
        h = min(1e-6, x / 2, (1 - x) / 2) if k == 0 else 1e-6
        p_plus = list(params)
        p_minus = list(params)
        p_plus[k] += h
        p_minus[k] -= h
        Wp = W_4body_and_grad(CP, PHP, CL, PHL, *p_plus, alpha_L)
        Wm = W_4body_and_grad(CP, PHP, CL, PHL, *p_minus, alpha_L)
        dW.append((Wp - Wm) / (2.0 * h))

    I_mat = np.zeros((5, 5), dtype=float)
    if np.min(W0) <= 0:
        raise ValueError("Fisher quadrature requires positive density at each node")
    invW = 1.0 / W0
    for a in range(5):
        for b in range(a, 5):
            val = float(np.sum(W_wt * dW[a] * dW[b] * invW))
            I_mat[a, b] = val
            I_mat[b, a] = val

    # A pseudoinverse would falsely give zero uncertainty in a null direction
    # (e.g. dPhi at P=0, cos(dPhi)=0).
    if np.linalg.matrix_rank(I_mat) < 5:
        raise ValueError("Singular Fisher matrix: not all parameters are locally identifiable")
    cov_per_event = np.linalg.inv(I_mat)
    cov_2x2_knownP = np.linalg.inv(I_mat[:2, :2])
    return {
        "I_5x5": I_mat.tolist(),
        "sigma_x_sqrtN_margP": float(np.sqrt(cov_per_event[0, 0])),
        "sigma_dPhi_rad_sqrtN_margP": float(np.sqrt(cov_per_event[1, 1])),
        "sigma_Px_sqrtN": float(np.sqrt(cov_per_event[2, 2])),
        "sigma_Pz_sqrtN": float(np.sqrt(cov_per_event[4, 4])),
        "sigma_x_sqrtN_knownP": float(np.sqrt(cov_2x2_knownP[0, 0])),
        "sigma_dPhi_rad_sqrtN_knownP": float(np.sqrt(cov_2x2_knownP[1, 1])),
        "sigma_sin_dPhi_sqrtN_margP": float(abs(np.cos(dPhi)) * np.sqrt(cov_per_event[1, 1])) if abs(np.cos(dPhi)) > 64*np.finfo(float).eps else None,
    }


def verify_fisher_with_monte_carlo(x_true=1.0 / 3.0, dPhi_true=0.25, Px_true=0.5, alpha_L=0.748,
                                   N_eff=5000, n_toys=300, seed=2026):
    """
    Single-point unbinned toy study of moment estimators, not a test of Fisher
    efficiency. The single-J/psi estimator uses the injected, known Px.
    """
    if not 0 < x_true < 1 or not 0 < abs(alpha_L) <= 1:
        raise ValueError("Phase toys require 0 < x < 1 and 0 < |alpha_L| <= 1")
    if (not abs(Px_true) <= 1 or not np.isfinite(dPhi_true)
            or not all(isinstance(n, (int, np.integer)) and n > 0 for n in (N_eff, n_toys))):
        raise ValueError("Invalid toy settings")
    rng = np.random.default_rng(seed)
    # Upper bound on 16 pi^2 W (<= 4 for all physical states)
    W_max = 4.0 / (16.0 * np.pi**2)
    x_ests, sd_joint_ests, sd_single_ests = [], [], []

    # Generate all samples vectorized in batches
    for _ in range(n_toys):
        # Top up short batches instead of silently dropping a requested toy.
        draws = []
        remaining = N_eff
        while remaining:
            n_prop = max(8, int(4.5 * remaining))
            cp = rng.uniform(-1.0, 1.0, n_prop)
            php = rng.uniform(0.0, 2.0 * np.pi, n_prop)
            cl = rng.uniform(-1.0, 1.0, n_prop)
            phl = rng.uniform(0.0, 2.0 * np.pi, n_prop)
            w = W_4body_and_grad(cp, php, cl, phl, x_true, dPhi_true, Px_true, 0.0, 0.0, alpha_L)
            if not np.all((w >= -1e-14) & (w <= W_max)):
                raise ArithmeticError("Invalid toy rejection envelope")
            acc = rng.uniform(0.0, W_max, n_prop) < w
            draw = np.array([u[acc][:remaining] for u in (cp, php, cl, phl)])
            draws.append(draw)
            remaining -= draw.shape[1]
        cp, php, cl, phl = np.concatenate(draws, axis=1)

        # Moment estimators from derivation_A.md Section 4.3:
        P20 = 0.5 * (3.0 * cp**2 - 1.0)
        x_hat = (1.0 - 10.0 * np.mean(P20)) / 3.0
        x_ests.append(x_hat)

        sp = np.sqrt(np.maximum(1.0 - cp**2, 0.0))
        sl = np.sqrt(np.maximum(1.0 - cl**2, 0.0))
        P21c = 2.0 * sp * cp * np.cos(php)
        P21s = 2.0 * sp * cp * np.sin(php)
        nx = sl * np.cos(phl)
        ny = sl * np.sin(phl)

        if not 0 < x_hat < 1:
            raise ValueError("Toy x estimate outside (0, 1); phase estimator is undefined")
        sx_hat = np.sqrt(x_hat * (1.0 - x_hat))
        # Joint moment estimator (works even at P=0!)
        sd_joint = -(15.0 / (2.0 * np.sqrt(2.0) * alpha_L * sx_hat)) * np.mean(P21c * ny + P21s * nx)
        sd_joint_ests.append(sd_joint)
        # Single-J/psi transverse-polarization estimator (requires Px != 0)
        if Px_true != 0:
            sd_single = (5.0 / (np.sqrt(2.0) * Px_true * sx_hat)) * np.mean(P21s)
            sd_single_ests.append(sd_single)

    return {
        "N_eff": N_eff, "n_toys": len(x_ests), "seed": seed,
        "dPhi_true_rad": dPhi_true, "Px_true": Px_true, "Py_true": 0.0, "Pz_true": 0.0,
        "scope": "Moment estimators at this injection only; single-J/psi uses known Px. Not a Fisher validation.",
        "x_true": x_true, "x_mc_mean": float(np.mean(x_ests)), "x_mc_std": float(np.std(x_ests)),
        "sin_dPhi_true": float(np.sin(dPhi_true)),
        "sin_dPhi_joint_mc_mean": float(np.mean(sd_joint_ests)),
        "sin_dPhi_joint_mc_std": float(np.std(sd_joint_ests)),
        "sin_dPhi_single_mc_mean": float(np.mean(sd_single_ests)) if sd_single_ests else None,
        "sin_dPhi_single_mc_std": float(np.std(sd_single_ests)) if sd_single_ests else None,
    }


def compute_Neff_table(lit, ha1_res, compact_res):
    alpha_L = lit["pdg_reference_parameters"]["alpha_Lambda_PDG2025_2026"]["val"]
    # Fisher bounds at benchmark points
    f_P0 = fisher_4body(1.0 / 3.0, 0.0, 0.0, 0.0, 0.0, alpha_L)
    f_PT05 = fisher_4body(1.0 / 3.0, 0.0, 0.5, 0.0, 0.0, alpha_L)
    f_PL05 = fisher_4body(1.0 / 3.0, 0.0, 0.0, 0.0, 0.5, alpha_L)
    pole = ha1_res["obe_2504_07693_Table_III"]["Pcs4472_1half_plus_4D"]
    f_4472_P0 = fisher_4body(pole["x"], pole["dPhi_rad"], alpha_L=alpha_L)
    f_4472_PT05 = fisher_4body(pole["x"], pole["dPhi_rad"], Px=0.5, alpha_L=alpha_L)

    # Sample size times fit fraction is not an effective angular yield.
    b = lit["papers"]["2210.10346"]
    xb = lit["papers"]["2012.10380"]
    N_Run12_4338 = round(b["B_minus_decay_kinematics"]["amplitude_analysis_candidates"]
                         * b["P_cs_4338_results"]["fit_fraction"]["val"])
    N_Run12_4459 = round(xb["total_Xib_signal_yield"]["val"]
                         * xb["single_peak_fit"]["fit_fraction_percent"]["val"] / 100)

    # Compute N_eff^{3sigma} = (3 * sigma_sqrtN / Delta_obs)^2 for key discrimination tests
    sx0 = f_P0["sigma_x_sqrtN_margP"]
    sd0 = f_P0["sigma_sin_dPhi_sqrtN_margP"]
    sxT = f_PT05["sigma_x_sqrtN_margP"]
    sdT = f_PT05["sigma_sin_dPhi_sqrtN_margP"]

    # Local Fisher scales at the pure S-wave reference, not a power analysis.
    # No two-pole estimate: the unpolarized pure-S mixture has zero contrast
    # in the normalized 23 moments at every mass (see run_HA4_twopole).
    def neff_3sig(delta, sig_sqrtN):
        if abs(delta) < 1e-9:
            return None
        return int(np.ceil((3.0 * sig_sqrtN / abs(delta))**2))

    # Retrieve the specified benchmark points from the cutoff scan.
    d_rows = ha1_res["pcs4338_covariant_scans"]["dipole"]
    soft_022 = [r for r in d_rows if abs(r["Lam0_GeV"] - 0.22) < 1e-6][0]
    hard_070 = [r for r in d_rows if abs(r["Lam0_GeV"] - 0.70) < 1e-6][0]
    obe_p = ha1_res["obe_2504_07693_Table_III"]["Pcs4472_1half_plus_4D"]
    obe_m = ha1_res["obe_2504_07693_Table_III"]["Pcs4472_1half_minus_4D"]

    dx_4472p = abs(obe_p["x"] - 1.0 / 3.0)
    dsin_4472p = abs(np.sin(obe_p["dPhi_rad"]))
    neff_4472p_x_only = neff_3sig(dx_4472p, sx0)
    neff_4472p_phase_P0 = neff_3sig(dsin_4472p, sd0)
    neff_4472p_phase_PT05 = neff_3sig(dsin_4472p, sdT)
    neff_4472p_comb_P0 = int(np.ceil(9.0 / ((dx_4472p / sx0)**2 + (dsin_4472p / sd0)**2)))
    neff_4472p_comb_PT05 = int(np.ceil(9.0 / ((dx_4472p / sxT)**2 + (dsin_4472p / sdT)**2)))

    # Monte Carlo cross-check
    mc_check = verify_fisher_with_monte_carlo(x_true=1.0 / 3.0, dPhi_true=0.25, Px_true=0.5, alpha_L=alpha_L)

    return {
        "LHCb_Run12_fit_fraction_proxies": {
            "Pcs4338": N_Run12_4338,
            "Pcs4459": N_Run12_4459,
            "scope": "Sample size times fit fraction, not effective angular yields.",
        },
        "Neff_scope": (
            "Ideal local Fisher estimates at x=1/3, dPhi=0, not discovery or reach forecasts. "
            "Unqualified x-only estimates use P=0. No two-pole yield from the blind pure-S moments."
        ),
        "fisher_bounds": {
            "Swave_P0": f_P0,
            "Swave_PT05": f_PT05,
            "Swave_PL05": f_PL05,
            "Pcs4472_P0": f_4472_P0,
            "Pcs4472_PT05": f_4472_PT05,
        },
        "monte_carlo_verification": mc_check,
        "Neff_3sigma_estimates": {
            "Pcs4338_HA1_softDipole022_vs_HA3_via_x": neff_3sig(soft_022["x"] - 1.0 / 3.0, sx0),
            "Pcs4338_HA1_softDipole022_vs_HA3_via_phase_P0": neff_3sig(np.sin(soft_022["dPhi_rad"]), sd0),
            "Pcs4338_HA1_softDipole022_vs_HA3_via_phase_PT05": neff_3sig(np.sin(soft_022["dPhi_rad"]), sdT),
            "Pcs4338_HA1_hardDipole070_vs_HA3_via_x": neff_3sig(hard_070["x"] - 1.0 / 3.0, sx0),
            "Pcs4472_HA1_OBE_plus4D_vs_HA3_x_only": neff_4472p_x_only,
            "Pcs4472_HA1_OBE_plus4D_vs_HA3_phase_only_P0": neff_4472p_phase_P0,
            "Pcs4472_HA1_OBE_plus4D_vs_HA3_phase_only_PT05": neff_4472p_phase_PT05,
            "Pcs4472_HA1_OBE_plus4D_vs_HA3_combined_P0": neff_4472p_comb_P0,
            "Pcs4472_HA1_OBE_plus4D_vs_HA3_combined_PT05": neff_4472p_comb_PT05,
            "Pcs4472_HA1_OBE_minus4D_vs_HA3_x_only": neff_3sig(obe_m["x"] - 1.0 / 3.0, sx0),
        },
    }


# =============================================================================
# 8. QUANTITATIVE PAIRWISE BAND-OVERLAP AUDIT
# =============================================================================
def audit_band_overlaps(ha1_res, compact_res, ha4_res):
    """Compare selected interval projections and record analyzer limitations."""
    def intervals_overlap(a, b):
        return bool((a[0] <= b[1]) and (b[0] <= a[1]))

    # Envelopes of the sampled cutoff points (monopole + dipole).
    all_4338_HA1 = ha1_res["pcs4338_covariant_scans"]["monopole"] + ha1_res["pcs4338_covariant_scans"]["dipole"]
    x_A1_4338 = [min(r["x"] for r in all_4338_HA1), max(r["x"] for r in all_4338_HA1)]
    N_A1_4338 = [min(r["N_P0"] for r in all_4338_HA1), max(r["N_P0"] for r in all_4338_HA1)]
    M2_A1_4338 = [min(r["M2_P0"] for r in all_4338_HA1), max(r["M2_P0"] for r in all_4338_HA1)]
    dPhi_A1_4338 = [min(r["dPhi_deg"] for r in all_4338_HA1), max(r["dPhi_deg"] for r in all_4338_HA1)]

    x_A2_4338 = compact_res["covariant_recoil_bands"]["Pcs4338"]["H_A2_x_band"]
    x_A3_4338 = compact_res["covariant_recoil_bands"]["Pcs4338"]["H_A3_x_band"]
    N_from_x = lambda xb: [min((np.sqrt(4 * xv - 3 * xv**2) - xv) / 2.0 for xv in np.linspace(xb[0], xb[1], 50)),
                           max((np.sqrt(4 * xv - 3 * xv**2) - xv) / 2.0 for xv in np.linspace(xb[0], xb[1], 50))]
    N_A2_4338 = N_from_x(x_A2_4338)
    N_A3_4338 = N_from_x(x_A3_4338)
    dPhi_A2_4338 = compact_res["covariant_recoil_bands"]["Pcs4338"]["H_A2_dPhi_deg_band"]
    dPhi_A3_4338 = compact_res["covariant_recoil_bands"]["Pcs4338"]["H_A3_dPhi_deg_band"]

    # P_cs(4459)/P_cs(4472): compare H_A1 (both 1-ch and 2504 OBE coupled-channel), H_A2, H_A3, H_A4 (2-pole)
    all_4459_1ch = ha1_res["pcs4459_single_channel"]["monopole"] + ha1_res["pcs4459_single_channel"]["dipole"]
    x_A1_4459_1ch = [min(r["x"] for r in all_4459_1ch), max(r["x"] for r in all_4459_1ch)]
    obe_p = ha1_res["obe_2504_07693_Table_III"]["Pcs4472_1half_plus_4D"]
    obe_m = ha1_res["obe_2504_07693_Table_III"]["Pcs4472_1half_minus_4D"]

    return {
        "Pcs4338": {
            "bands": {
                "H_A1_molecule_full_Lam0": {"x": x_A1_4338, "N_P0": N_A1_4338, "M2_P0": M2_A1_4338, "dPhi_deg": dPhi_A1_4338},
                "H_A2_compact_CMI": {"x": x_A2_4338, "N_P0": N_A2_4338, "dPhi_deg": dPhi_A2_4338},
                "H_A3_hadro_charmonium": {"x": x_A3_4338, "N_P0": N_A3_4338, "dPhi_deg": dPhi_A3_4338},
            },
            "overlap_HA1_vs_HA2_in_x": intervals_overlap(x_A1_4338, x_A2_4338),
            "overlap_HA1_vs_HA2_in_N": intervals_overlap(N_A1_4338, N_A2_4338),
            "overlap_HA1_vs_HA2_in_dPhi": intervals_overlap(dPhi_A1_4338, dPhi_A2_4338),
            "overlap_HA1_vs_HA3_in_x": intervals_overlap(x_A1_4338, x_A3_4338),
            "overlap_HA2_vs_HA3_in_x": intervals_overlap(x_A2_4338, x_A3_4338),
            "summary": (
                "H_A2 and H_A3 share the leading S-wave state. The sampled H_A1 x envelope "
                "overlaps both recoil bands, although the soft dipole benchmarks are outside. "
                "Marginal intervals are not a joint uncertainty analysis."
            ),
        },
        "Pcs4459_4472": {
            "H_A1_single_channel_x_band": x_A1_4459_1ch,
            "H_A1_OBE_2504_4472_plus4D": {"x": obe_p["x"], "dPhi_deg": obe_p["dPhi_deg"], "N_P0": obe_p["N_P0"]},
            "H_A1_OBE_2504_4472_minus4D": {"x": obe_m["x"], "dPhi_deg": obe_m["dPhi_deg"], "N_P0": obe_m["N_P0"]},
            "H_A1_OBE_2504_4459_3half": {
                "N_unpol": ha1_res["obe_2504_07693_Table_III"]["Pcs4459_3half"]["N_unpol"],
                "purity_unpol": ha1_res["obe_2504_07693_Table_III"]["Pcs4459_3half"]["purity_unpol"],
            },
            "H_A4_two_pole_max_dN_dsqrts_GeVinv": ha4_res["LHCb_2peak_Swave"]["max_abs_dN_dsqrts_GeVinv"],
            "H_A4_two_pole_min_purity": ha4_res["LHCb_2peak_Swave"]["min_purity"],
            "H_A4_unpolarized_pure_S": ha4_res["LHCb_2peak_Swave"]["interpretation"],
            "alignment_scope": (
                "Equal +/-1/2 production weights: pure 4S has constant N but varying P20; "
                "the OBE example has varying N. No general spin separation is implied."
            ),
            "phase_scope": (
                "The 4472 benchmark sines differ from the assumed near-real alternatives. "
                "For P=0 only the sine, not the cosine branch, is measured."
            ),
        },
    }


# =============================================================================
# 9. PUBLICATION-QUALITY PLOTS
# =============================================================================
def generate_figures(ha1_res, compact_res, ha4_res, pol_res, fisher_res):
    plt.rcParams.update({
        "font.size": 10.5, "axes.labelsize": 11, "axes.titlesize": 11.5,
        "legend.fontsize": 9.0, "figure.dpi": 160, "axes.grid": True, "grid.alpha": 0.3,
    })

    # --- FIGURE 1: 4D QI Landscape & Polarization Scan for P_cs(4338) & P_cs(4472) ---
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.0))
    x_grid = np.linspace(0.01, 0.99, 200)
    N_P0_curve = (np.sqrt(4.0 * x_grid - 3.0 * x_grid**2) - x_grid) / 2.0
    M2_P0_curve = -np.log(5.25 * x_grid**4 - 9.0 * x_grid**3 + 6.0 * x_grid**2 - 2.0 * x_grid + 0.75)

    # Panel (a): Dim I Negativity N(x) + hypothesis bands at P=0
    ax = axes[0, 0]
    ax.plot(x_grid, N_P0_curve, "k-", lw=2.2, label=r"Exact $\mathcal{N}(x) = (\sqrt{4x-3x^2}-x)/2$")
    ax.axvline(1.0 / 3.0, color="tab:green", ls="--", lw=1.3, label=r"Pure $S$-wave ($x=1/3, \mathcal{N}=1/3$)")
    ax.axvline(2.0 / 3.0, color="tab:purple", ls=":", lw=1.3, label=r"Pure $D$-wave ($x=2/3, \mathcal{N}=0.244$)")
    xb_A2 = compact_res["covariant_recoil_bands"]["Pcs4338"]["H_A2_x_band"]
    ax.axvspan(xb_A2[0], xb_A2[1], color="tab:orange", alpha=0.22, label=r"$H_{A2}$ Compact CMI recoil band")
    xb_A3 = compact_res["covariant_recoil_bands"]["Pcs4338"]["H_A3_x_band"]
    ax.axvspan(xb_A3[0], xb_A3[1], color="tab:green", alpha=0.25, label=r"$H_{A3}$ Hadro-charmonium band")
    # Plot H_A1 dipole scan points
    dip = ha1_res["pcs4338_covariant_scans"]["dipole"]
    ax.scatter([r["x"] for r in dip], [r["N_P0"] for r in dip], c=[r["Lam0_GeV"] for r in dip],
               cmap="Blues", s=55, zorder=5, edgecolor="k", label=r"$H_{A1}$ $\Xi_c\bar{D}$ dipole ($\Lambda_0$ scan)")
    obe_p = ha1_res["obe_2504_07693_Table_III"]["Pcs4472_1half_plus_4D"]
    ax.scatter([obe_p["x"]], [obe_p["N_P0"]], marker="*", s=180, color="crimson", zorder=6,
               label=r"$H_{A1}$ OBE $P_{cs}(4472)$ ($+{}^4D$)")
    ax.set_xlabel(r"Longitudinal helicity fraction $x = |H_{0,+1/2}|^2 / (|H_{+1,+1/2}|^2 + |H_{0,+1/2}|^2)$")
    ax.set_ylabel(r"Dim I: Unpolarized Negativity $\mathcal{N}(P=0)$")
    ax.set_title(r"(a) Dim I: $\mathcal{N}(x)$ Flat Maximum at $x=1/3$ & Band Overlap")
    ax.legend(loc="lower left", frameon=True)

    # Panel (b): Dim IIIb Magic M_2(x) vs Negativity (non-redundancy!)
    ax = axes[0, 1]
    ax.plot(x_grid, M2_P0_curve, "b-", lw=2.2, label=r"Exact $M_2(x, P=0)$ ($\mathcal{W}_3\otimes\mathcal{P}_2$)")
    ax.axvline(1.0 / 3.0, color="tab:green", ls="--", lw=1.3)
    ax.axvline(2.0 / 3.0, color="tab:purple", ls=":", lw=1.3)
    ax.axvspan(xb_A2[0], xb_A2[1], color="tab:orange", alpha=0.22)
    ax.scatter([r["x"] for r in dip], [r["M2_P0"] for r in dip], c=[r["Lam0_GeV"] for r in dip],
               cmap="Blues", s=55, zorder=5, edgecolor="k")
    ax.scatter([obe_p["x"]], [qi.stabilizer_renyi_entropy_M2(rho_1half_minus(obe_p["x"], 0.0), (3, 2))],
               marker="*", s=180, color="crimson", zorder=6)
    ax.annotate(r"Linear slope $M_2'(1/3)=6/13$" "\n" r"(while $\mathcal{N}'(1/3)=0$)",
                xy=(1.0 / 3.0, 0.731), xytext=(0.43, 0.50),
                arrowprops=dict(arrowstyle="->", color="navy"), fontsize=9.5, color="navy")
    ax.set_xlabel(r"Longitudinal helicity fraction $x$")
    ax.set_ylabel(r"Dim IIIb: Stabilizer Rényi Magic $M_2(P=0)$")
    ax.set_title(r"(b) Different local slopes of $M_2(x)$ and $\mathcal{N}(x)$")
    ax.legend(loc="lower right")

    # Panel (c): Controlled Polarization Scan |P| in [0, 1] for Negativity N(P)
    ax = axes[1, 0]
    pc = pol_res["continuous_P_scan"]
    P_g = pc["H_A3_Swave"]["P_grid"]
    ax.plot(P_g, pc["H_A3_Swave"]["N_PT"], "g-", lw=2.2, label=r"$H_{A3}$ $S$-wave (either orientation)")
    ax.plot(P_g, pc["H_A1_4338_soft_022"]["N_PT"], "b-", lw=2.0, label=r"$H_{A1}$ 4338 soft ($\Lambda_0=0.22$, $P_T$)")
    ax.plot(P_g, pc["H_A1_4338_soft_022"]["N_PL"], "b--", lw=1.6, label=r"$H_{A1}$ 4338 soft ($\Lambda_0=0.22$, $P_L$)")
    ax.plot(P_g, pc["H_A1_4472_OBE_plus4D"]["N_PT"], "r-", lw=2.0, label=r"$H_{A1}$ 4472 OBE $+{}^4D$ ($P_T$)")
    ax.plot(P_g, pc["H_A1_4472_OBE_plus4D"]["N_PL"], "r--", lw=1.6, label=r"$H_{A1}$ 4472 OBE $+{}^4D$ ($P_L$)")
    ax.plot(P_g, pc["Ref_pure_Dwave"]["N_PT"], color="purple", ls=":", lw=1.8, label=r"Pure $D$-wave ($P_T$)")
    ax.axvline(0.5, color="gray", ls="-.", lw=1.0, alpha=0.7)
    ax.set_xlabel(r"Initial polarization magnitude $|\vec{P}|$")
    ax.set_ylabel(r"Dim I: Negativity $\mathcal{N}(|\vec{P}|)$")
    ax.set_title(r"(c) Controlled Polarization Scan: Robustness vs Unknown $\vec{P}$")
    ax.legend(loc="upper left", fontsize=8.2)

    # Panel (d): Dim II Subspace CHSH B_max^sub vs |P|
    ax = axes[1, 1]
    ax.axhline(2.0, color="k", ls="--", lw=1.5, label=r"Classical CHSH bound $B = 2$")
    ax.axhline(2.0 * np.sqrt(2.0), color="gray", ls=":", lw=1.3, label=r"Tsirelson bound $2\sqrt{2}$")
    ax.plot(P_g, pc["H_A3_Swave"]["Bpair_PL"], "g-", lw=2.2, label=r"$H_{A3}$ $S$-wave pair $(+1,0)$ ($P_L$)")
    ax.plot(P_g, pc["H_A3_Swave"]["Bpair_PT"], "g--", lw=1.8, label=r"$H_{A3}$ pair $(+1,-1)$ ($P_T$, $2\sqrt{1+P_T^2}$)")
    # Numerical subspace searches at P=0 and PT=0.5; analytic S-wave limit at P=1.
    bt = pol_res["benchmarks_key_pols"]
    ax.scatter([0.0, 0.5, 1.0],
               [bt["H_A3_hadro_Swave"]["P0"]["B_max"], bt["H_A3_hadro_Swave"]["PT05"]["B_max"], 2.0 * np.sqrt(2.0)],
               c="darkgreen", s=65, zorder=6, label=r"$S$-wave: subspace benchmarks")
    ax.scatter([0.5, 0.5],
               [bt["H_A1_4472_OBE_plus4D"]["PT05"]["B_max"], bt["H_A1_4472_OBE_plus4D"]["PL05"]["B_max"]],
               c="#ad3a49", marker="^", s=75, zorder=6, label=r"4472 searches ($P_T$ or $P_L=0.5$)")
    ax.set_xlabel(r"Initial polarization magnitude $|\vec{P}|$")
    ax.set_ylabel(r"Postselected CHSH value")
    ax.set_title(r"(d) Postselected CHSH: $S$ wave and selected OBE points")
    ax.legend(loc="lower right", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_4d_qi_landscape_pcs4338.png")
    plt.close(fig)

    # --- FIGURE 2: P_cs(4459) Two-Pole Dispersion (Dim IV) & Xi_b^- Aligned 3/2^- ---
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.8))
    tp_lhcb = ha4_res["LHCb_2peak_Swave"]["scan"]
    tp_obe = ha4_res["OBE_2504_4459_4472"]["scan"]
    s_mev = np.array([o["sqrt_s_GeV"] * 1000.0 for o in tp_lhcb])

    ax = axes[0, 0]
    ax.plot(s_mev, [o["N"] for o in tp_lhcb], "b-", lw=2.3, label=r"Pure $S$ model (4455 + 4468)")
    ax.plot(s_mev, [o["N"] for o in tp_obe], "r--", lw=2.0, label=r"OBE model (4459 broadened + 4475)")
    ax.axhline(1.0 / 3.0, color="tab:green", ls=":", lw=1.6, label=r"Single-pole $1/2^-$ $S$-wave ($\mathcal{N}=1/3$)")
    ax.axhline(0.0, color="gray", ls="-.", lw=1.4, label=r"Unpolarized $3/2^-$ pure ${}^4S$ ($\mathcal{N}=0$)")
    ax.set_xlabel(r"$\sqrt{s} = m(J/\psi\,\Lambda)$ [MeV]")
    ax.set_ylabel(r"Negativity $\mathcal{N}(\sqrt{s})$")
    ax.set_title(r"(a) Model $\mathcal{N}$: pure $S$ mixing is invisible to all 23 moments")
    ax.legend(loc="center left", fontsize=8.3)

    ax = axes[0, 1]
    ax.plot(s_mev, [o["dN_dsqrts_GeVinv"] for o in tp_lhcb], "b-", lw=2.3, label=r"Pure $S$ model")
    ax.plot(s_mev, [o["dN_dsqrts_GeVinv"] for o in tp_obe], "r--", lw=2.0, label=r"$H_{A4}$ OBE 2-pole")
    ax.axhline(0.0, color="tab:green", ls=":", lw=1.6, label=r"Single pole with fixed spin state")
    ax.set_xlabel(r"$\sqrt{s} = m(J/\psi\,\Lambda)$ [MeV]")
    ax.set_ylabel(r"Dim IV: Dispersion Slope $d\mathcal{N}/d\sqrt{s}$ [$\mathrm{GeV}^{-1}$]")
    ax.set_title(r"(b) Model slope $d\mathcal{N}/d\sqrt{s}$ (0.5 MeV grid)")
    ax.legend(loc="upper right", fontsize=8.5)

    ax = axes[1, 0]
    ax.plot(s_mev, [o["purity"] for o in tp_lhcb], "b-", lw=2.3, label=r"Pure $S$ model purity")
    ax.plot(s_mev, [o["purity"] for o in tp_obe], "r--", lw=2.0, label=r"$H_{A4}$ OBE 2-pole purity")
    ax.axhline(0.5, color="tab:green", ls=":", lw=1.6, label=r"Single $1/2^-$ unpol ($\mathrm{Tr}\rho^2 = 0.50$)")
    ax.axhline(0.25, color="gray", ls="-.", lw=1.4, label=r"Single $3/2^-$ pure ${}^4S$ ($\mathrm{Tr}\rho^2 = 0.25$)")
    ax.set_xlabel(r"$\sqrt{s} = m(J/\psi\,\Lambda)$ [MeV]")
    ax.set_ylabel(r"Dim IV: Global Purity $\mathrm{Tr}(\rho^2)$")
    ax.set_title(r"(c) Model purity of the unpolarized mixtures")
    ax.legend(loc="upper left", fontsize=8.5)

    ax = axes[1, 1]
    al4S = ha4_res["Xib_aligned_3half_pure4S"]
    alOBE = ha1_res["obe_2504_07693_Table_III"]["Pcs4459_3half"]["Xib_aligned_profile"]
    ax.plot([a["theta_X_deg"] for a in al4S], [a["N"] for a in al4S], "b-o", ms=4, lw=2.0,
            label=r"$3/2^-$ pure ${}^4S$ ($\Xi_b^- \to P_{cs} K^-$ aligned)")
    ax.plot([a["theta_X_deg"] for a in alOBE], [a["N"] for a in alOBE], "r--s", ms=5, lw=2.0,
            label=r"$3/2^-$ OBE `2504.07693` ($\Xi_b^- \to P_{cs} K^-$ aligned)")
    ax.axhline(1.0 / 3.0, color="tab:green", ls=":", lw=1.8, label=r"Unpolarized $1/2^-$ pure ${}^2S$")
    ax.set_xlabel(r"$P_{cs} \to J/\psi\,\Lambda$ decay polar angle $\theta_X$ [deg]")
    ax.set_ylabel(r"$\theta_X$-Conditioned Negativity $\mathcal{N}(\theta_X)$")
    ax.set_title(r"(d) Aligned $3/2^-$: constant $\mathcal{N}$ for ${}^4S$, varying for OBE")
    ax.legend(loc="upper right", fontsize=8.3)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_pcs4459_twopole_dispersion.png")
    plt.close(fig)

    # --- FIGURE 3: Relativistic Triangle Loop Cutoff Scan & Near-Threshold Cusp ---
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.6))
    mon = ha1_res["pcs4338_covariant_scans"]["monopole"]
    dip = ha1_res["pcs4338_covariant_scans"]["dipole"]
    l0 = [r["Lam0_GeV"] for r in dip]

    ax = axes[0, 0]
    ax.plot(l0, [r["x"] for r in mon], "b-o", lw=2.0, label="Monopole ($n=1$)")
    ax.plot(l0, [r["x"] for r in dip], "r-s", lw=2.0, label="Dipole / $F^2$ ($n=2$)")
    ax.axvspan(0.18, 0.26, color="gold", alpha=0.25, label=r"`2402.14467` $\alpha\Lambda_{\rm QCD}$ window")
    ax.axvspan(0.60, 0.70, color="cyan", alpha=0.22, label=r"`2504.07693` $\Lambda_0$ window")
    ax.axhline(1.0 / 3.0, color="g", ls="--", lw=1.4, label=r"Pure $S$-wave ($x=1/3$)")
    ax.set_xlabel(r"Cutoff shift $\Lambda_0 = \Lambda - m_D$ [GeV]")
    ax.set_ylabel(r"Longitudinal helicity fraction $x$")
    ax.set_title(r"(a) $H_{A1}$ $P_{cs}(4338)$ Triangle Loop: $x(\Lambda_0)$")
    ax.legend(loc="upper right", fontsize=8.2)

    ax = axes[0, 1]
    ax.plot(l0, [r["dPhi_deg"] for r in mon], "b-o", lw=2.0, label="Monopole ($n=1$)")
    ax.plot(l0, [r["dPhi_deg"] for r in dip], "r-s", lw=2.0, label="Dipole / $F^2$ ($n=2$)")
    ax.axvspan(0.18, 0.26, color="gold", alpha=0.25)
    ax.axvspan(0.60, 0.70, color="cyan", alpha=0.22)
    ax.axhline(0.0, color="k", ls="--", lw=1.2, label=r"Tree-level compact/hadro ($\Delta\Phi=0$)")
    ax.set_xlabel(r"Cutoff shift $\Lambda_0 = \Lambda - m_D$ [GeV]")
    ax.set_ylabel(r"Dim IIIa: Strong Relative Phase $\Delta\Phi$ [deg]")
    ax.set_title(r"(b) $H_{A1}$ $P_{cs}(4338)$ Cutkosky Strong Phase $\Delta\Phi(\Lambda_0)$")
    ax.legend(loc="upper right", fontsize=8.5)

    cusp = ha1_res["pcs4338_threshold_cusp"]["scan"]
    sc_mev = [c["sqrt_s_GeV"] * 1000.0 for c in cusp]
    ax = axes[1, 0]
    ax.plot(sc_mev, [c["soft_Lam0_026"]["N_P0"] for c in cusp], "r-", lw=2.2, label=r"Dipole $\Lambda_0=0.26$ GeV")
    ax.plot(sc_mev, [c["hard_Lam0_065"]["N_P0"] for c in cusp], "b--", lw=2.0, label=r"Dipole $\Lambda_0=0.65$ GeV")
    ax.axvline(4335.28, color="gray", ls=":", lw=1.4, label=r"$\Xi_c^0 \bar{D}^0$ thr (4335.3 MeV)")
    ax.axvline(4337.37, color="k", ls="-.", lw=1.4, label=r"$\Xi_c^+ D^-$ thr (4337.4 MeV)")
    ax.axvline(4338.2, color="tab:green", ls="-", lw=1.2, alpha=0.7, label=r"$P_{cs}(4338)$ mass")
    ax.set_xlabel(r"$\sqrt{s} = m(J/\psi\,\Lambda)$ [MeV]")
    ax.set_ylabel(r"Negativity $\mathcal{N}(\sqrt{s}, P=0)$")
    ax.set_title(r"(c) Near-Threshold $\Xi_c\bar{D}$ Cusp in $\mathcal{N}(\sqrt{s})$")
    ax.legend(loc="lower left", fontsize=8.0)

    ax = axes[1, 1]
    ax.plot(sc_mev, [c["soft_Lam0_026"]["dPhi_deg"] for c in cusp], "r-", lw=2.2, label=r"Dipole $\Lambda_0=0.26$ GeV")
    ax.plot(sc_mev, [c["hard_Lam0_065"]["dPhi_deg"] for c in cusp], "b--", lw=2.0, label=r"Dipole $\Lambda_0=0.65$ GeV")
    ax.axvline(4335.28, color="gray", ls=":", lw=1.4)
    ax.axvline(4337.37, color="k", ls="-.", lw=1.4)
    ax.axvline(4338.2, color="tab:green", ls="-", lw=1.2, alpha=0.7)
    ax.set_xlabel(r"$\sqrt{s} = m(J/\psi\,\Lambda)$ [MeV]")
    ax.set_ylabel(r"Strong Phase $\Delta\Phi(\sqrt{s})$ [deg]")
    ax.set_title(r"(d) Loop phase $\Delta\Phi(\sqrt{s})$ near the $\Xi_c\bar{D}$ thresholds")
    ax.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_triangle_loop_cusp_and_cutoffs.png")
    plt.close(fig)

    # --- FIGURE 4: ideal local Fisher scales, without unrelated MC or reach projections ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.0))
    N_arr = np.logspace(2, 5, 200)
    fb = fisher_res["fisher_bounds"]

    ax1.loglog(N_arr, fb["Swave_P0"]["sigma_x_sqrtN_margP"] / np.sqrt(N_arr), "b-", lw=2.2,
               label=r"$\sigma_x$ (4D Fisher, $P=0$)")
    ax1.loglog(N_arr, fb["Swave_P0"]["sigma_sin_dPhi_sqrtN_margP"] / np.sqrt(N_arr), "r-", lw=2.2,
               label=r"$\sigma_{\sin\Delta\Phi}$ (4D Fisher, $P=0$)")
    ax1.loglog(N_arr, fb["Swave_PT05"]["sigma_sin_dPhi_sqrtN_margP"] / np.sqrt(N_arr), "m--", lw=2.2,
               label=r"$\sigma_{\sin\Delta\Phi}$ (4D Fisher, $P_T=0.5$)")
    ax1.set_xlabel(r"Effective Signal Events $N_{\mathrm{eff}}$")
    ax1.set_ylabel(r"$1\sigma$ Statistical Precision")
    ax1.set_title(r"(a) Local Fisher bounds at $x=1/3$, $\Delta\Phi=0$")
    ax1.legend(loc="lower left", fontsize=8.0)

    # Local N_eff benchmarks
    ne = fisher_res["Neff_3sigma_estimates"]
    labels = [
        "$P_{cs}(4472)$ OBE $(-{}^4D)$\n" + r"vs $H_{A3}$ ($x$, $P=0$)",
        r"$P_{cs}(4338)$ soft $\Lambda_0=0.22$" + "\n" + r"vs $H_{A3}$ ($x$, $P=0$)",
        r"$P_{cs}(4472)$ OBE $(+{}^4D)$" + "\n" + r"vs $H_{A3}$ (comb, $P_T=0.5$)",
        r"$P_{cs}(4472)$ OBE $(+{}^4D)$" + "\n" + r"vs $H_{A3}$ (comb, $P=0$)",
        r"$P_{cs}(4338)$ hard $\Lambda_0=0.70$" + "\n" + r"vs $H_{A3}$ ($x$, $P=0$)",
    ]
    vals = [
        ne["Pcs4472_HA1_OBE_minus4D_vs_HA3_x_only"],
        ne["Pcs4338_HA1_softDipole022_vs_HA3_via_x"],
        ne["Pcs4472_HA1_OBE_plus4D_vs_HA3_combined_PT05"],
        ne["Pcs4472_HA1_OBE_plus4D_vs_HA3_combined_P0"],
        ne["Pcs4338_HA1_hardDipole070_vs_HA3_via_x"],
    ]
    # Dots avoid a fictitious zero on a log axis.
    y_pos = np.arange(len(labels))
    ax2.scatter(vals, y_pos, c="#1f77b4", s=56, zorder=4)
    ax2.set_ylim(-0.55, len(labels)-0.45)
    ax2.set_xscale("log")
    ax2.set_xlim(20, max(vals) * 10)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels, fontsize=8.5)
    for i, v in enumerate(vals):
        ax2.annotate(f"{v:,}", (v, i), xytext=(8, 0), textcoords="offset points",
                     va="center", fontsize=8.5, fontweight="bold")
    ax2.set_xlabel(r"Estimated $N_{\mathrm{eff}}^{3\sigma}$ (log scale)")
    ax2.set_title(r"(b) Ideal local $3\sigma$ scales, not experimental reach")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_fisher_Neff_LHCb.png")
    plt.close(fig)


# =============================================================================
# MAIN EXECUTION
# =============================================================================
def main():
    t0 = time.time()
    print("=" * 72)
    print("PHYS-2026-001 CHANNEL A MASTER ANALYSIS: P_cs(4338)/P_cs(4459) -> J/psi Lambda")
    print("=" * 72)

    lit = load_lit_data()
    print("[1/7] Verifying triangle loop Cutkosky rules...")
    tl.verify_cutkosky_C0()

    print("[2/7] Computing compact pentaquark 9j recoupling & recoil bands (H_A2/H_A3)...")
    compact_res = compute_compact_9j_table(lit)

    print("[3/7] Running relativistic triangle loop scans & 2504.07693 OBE benchmarks (H_A1)...")
    ha1_res = run_HA1_scans(lit)

    print("[4/7] Running two-pole 3/2^- + 1/2^- dispersion & Xi_b^- alignment scans (H_A4)...")
    ha4_res = run_HA4_twopole(lit, ha1_res)

    print("[5/7] Running controlled polarization scans (P=0, P_T=0.5, P_L=0.5, |P| in [0,1])...")
    pol_res = run_polarization_scans(lit, ha1_res, compact_res)

    print("[6/7] Computing local Fisher event scales and separate single-point moment toys...")
    fisher_res = compute_Neff_table(lit, ha1_res, compact_res)

    print("[7/7] Auditing pairwise uncertainty-band overlaps & generating 4 figures...")
    overlap_res = audit_band_overlaps(ha1_res, compact_res, ha4_res)
    generate_figures(ha1_res, compact_res, ha4_res, pol_res, fisher_res)

    ne_est = fisher_res["Neff_3sigma_estimates"]
    dN_lhcb = ha4_res["LHCb_2peak_Swave"]["max_abs_dN_dsqrts_GeVinv"]
    pur_lhcb = ha4_res["LHCb_2peak_Swave"]["min_purity"]
    dN_obe = ha4_res["OBE_2504_4459_4472"]["max_abs_dN_dsqrts_GeVinv"]
    pur_obe = ha4_res["OBE_2504_4459_4472"]["min_purity"]
    n_4472_pt = ne_est["Pcs4472_HA1_OBE_plus4D_vs_HA3_combined_PT05"]
    n_4472_p0 = ne_est["Pcs4472_HA1_OBE_plus4D_vs_HA3_combined_P0"]

    results = {
        "channel": "A",
        "system": "P_cs(4338)^0 / P_cs(4459)^0 -> J/psi Lambda (3 x 2 mixed state)",
        "data_source": "../literature/data_A.json",
        "qi_library": "../common/qi_observables.py",
        "gap_A_status": {
            "experimental_helicity_ratios_published": False,
            "experimental_polarization_P_published": False,
            "literature_spin_averaged_only_except_2504_07693": True,
            "verdict_overall": "BLOCKED_BY_INPUT_GAP",
            "theoretical_layer_verdict": (
                "MIXED / PARTIAL SEPARATION: (1) H_A2 (compact CMI) vs H_A3 (hadro-charmonium) are "
                "THEORETICALLY DEGENERATE in 1/2^- J/psi Lambda spin-QI space (both pure L=0, S=1/2 at LO); "
                "(2) At P_cs(4338)^0, the sampled H_A1 x range overlaps both recoil bands. "
                "(3) H_A4 slopes and minima are model diagnostics, not model-independent observables "
                f"(pure S max |dN/dsqrt(s)| = {dN_lhcb:.2f} GeV^-1, min purity = {pur_lhcb:.4f}; "
                f"broadened OBE max = {dN_obe:.2f} GeV^-1, min purity = {pur_obe:.4f}). "
                "All 23 moments are blind to unpolarized pure-S mixing. Retaining theta_X allows a separate alignment test. "
                "(4) P_cs(4472) OBE benchmark phase sines differ from near-real alternatives; "
                f"+4D local combined 3-sigma scales: {n_4472_pt} at PT=0.5, {n_4472_p0} at P=0. No reach claim."
            ),
        },
        "compact_9j_and_recoil": compact_res,
        "H_A1_molecule": ha1_res,
        "H_A4_two_pole": ha4_res,
        "polarization_scans": pol_res,
        "fisher_and_Neff": fisher_res,
        "band_overlap_audit": overlap_res,
    }

    out_path = THIS_DIR / "results_A.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False, default=lambda o: o.item())
        f.write("\n")

    dt = time.time() - t0
    print("\n" + "=" * 72)
    print(f"CHANNEL A COMPLETE in {dt:.1f}s! Wrote {out_path} and 4 figures in {FIG_DIR}")
    print("=" * 72)
    print("\nKEY QUANTITATIVE SUMMARY:")
    print(f"  P_cs(4338) H_A1 full Lam0 band: x in {np.round(overlap_res['Pcs4338']['bands']['H_A1_molecule_full_Lam0']['x'], 4)}, "
          f"N(P=0) in {np.round(overlap_res['Pcs4338']['bands']['H_A1_molecule_full_Lam0']['N_P0'], 4)}, "
          f"dPhi in {np.round(overlap_res['Pcs4338']['bands']['H_A1_molecule_full_Lam0']['dPhi_deg'], 2)} deg")
    print(f"  P_cs(4338) H_A2 compact band:   x in {np.round(overlap_res['Pcs4338']['bands']['H_A2_compact_CMI']['x'], 4)}")
    print(f"  P_cs(4338) H_A3 hadro band:     x in {np.round(overlap_res['Pcs4338']['bands']['H_A3_hadro_charmonium']['x'], 4)}")
    print(f"  P_cs(4338) Overlaps: H_A1 vs H_A2 (x)={overlap_res['Pcs4338']['overlap_HA1_vs_HA2_in_x']}, "
          f"(dPhi)={overlap_res['Pcs4338']['overlap_HA1_vs_HA2_in_dPhi']}; "
          f"H_A2 vs H_A3 (x)={overlap_res['Pcs4338']['overlap_HA2_vs_HA3_in_x']}")
    check = ha4_res["LHCb_2peak_Swave"]["analyzer_23"]
    print(f"  H_A4 pure S model: max |dN/dsqrt(s)| = {dN_lhcb:.2f} GeV^-1, min Tr(rho^2) = {pur_lhcb:.4f}")
    print(f"    23 moments vs unpolarized 1/2: max difference 3/2={check['max_abs_diff_3half_vs_1half']:.2e}, "
          f"mixtures={check['max_abs_diff_mix_vs_1half']:.2e}; no spin test from these moments alone.")
    print("    Separate theta_X alignment model: constant N for pure 4S, varying N for OBE.")
    print(f"  P_cs(4472) OBE 2504.07693 (+4D): x={obe_4472_p_val(ha1_res):.4f}, dPhi={ha1_res['obe_2504_07693_Table_III']['Pcs4472_1half_plus_4D']['dPhi_deg']:+.2f} deg")
    print("  Local Fisher scales, x=1/3 and dPhi=0:")
    fb0 = fisher_res["fisher_bounds"]["Swave_P0"]
    fbT = fisher_res["fisher_bounds"]["Swave_PT05"]
    print(f"    sigma_x * sqrt(N) [P=0]: {fb0['sigma_x_sqrtN_margP']:.4f}")
    print(f"    sigma_sin(dPhi)*sqrt(N): P=0 {fb0['sigma_sin_dPhi_sqrtN_margP']:.4f}, "
          f"PT=0.5 {fbT['sigma_sin_dPhi_sqrtN_margP']:.4f}")
    mc = fisher_res["monte_carlo_verification"]
    print(f"  Separate moment toys: x={mc['x_true']:.4f}, dPhi={mc['dPhi_true_rad']} rad, "
          f"Px={mc['Px_true']}, {mc['n_toys']} toys of N={mc['N_eff']}")
    print(f"    SD * sqrt(N): x {mc['x_mc_std']*np.sqrt(mc['N_eff']):.4f}, "
          f"sine joint {mc['sin_dPhi_joint_mc_std']*np.sqrt(mc['N_eff']):.4f}, "
          f"sine single (known Px) {mc['sin_dPhi_single_mc_std']*np.sqrt(mc['N_eff']):.4f}")
    print("  Ideal local N_eff^{3sigma} estimates (not reach forecasts):")
    for k, v in fisher_res["Neff_3sigma_estimates"].items():
        print(f"    {k:55s}: {v}")


def obe_4472_p_val(ha1_res):
    return ha1_res["obe_2504_07693_Table_III"]["Pcs4472_1half_plus_4D"]["x"]


if __name__ == "__main__":
    main()
