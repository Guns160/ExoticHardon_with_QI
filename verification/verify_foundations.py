#!/usr/bin/env python3
"""
Independent symbolic and numerical checks of selected QI and decay
identities for Channels A, B and C. Compare independent implementations
with common/qi_observables.py on the specified benchmarks.
"""

import os
import sys
import math
import numpy as np
import sympy as sp
from scipy.linalg import eigvalsh, svdvals
from scipy.optimize import minimize


# =============================================================================
# 1. INDEPENDENT QUANTUM INFORMATION PRIMITIVES (from scratch, zero reliance
#    on common/qi_observables.py)
# =============================================================================

def ref_partial_transpose(rho: np.ndarray, dims: tuple[int, int], sys: int = 0) -> np.ndarray:
    dA, dB = dims
    t = rho.reshape(dA, dB, dA, dB)
    if sys == 0:
        t = t.transpose(2, 1, 0, 3)
    elif sys == 1:
        t = t.transpose(0, 3, 2, 1)
    else:
        raise ValueError("sys must be 0 or 1")
    return t.reshape(dA * dB, dA * dB)


def ref_negativity(rho: np.ndarray, dims: tuple[int, int], sys: int = 0) -> float:
    rho_pt = ref_partial_transpose(rho, dims, sys=sys)
    rho_pt = 0.5 * (rho_pt + rho_pt.conj().T)
    evals = eigvalsh(rho_pt)
    return float(np.sum(np.abs(evals[evals < 0.0])))


def ref_reduced_rho(rho: np.ndarray, dims: tuple[int, int], keep: int = 0) -> np.ndarray:
    dA, dB = dims
    t = rho.reshape(dA, dB, dA, dB)
    if keep == 0:
        return np.einsum("ij kj -> ik", t)
    elif keep == 1:
        return np.einsum("ij ik -> jk", t)
    raise ValueError("keep must be 0 or 1")


def ref_von_neumann_entropy(rho_sub: np.ndarray) -> float:
    rho_sub = 0.5 * (rho_sub + rho_sub.conj().T)
    evals = eigvalsh(rho_sub)
    evals = evals[evals > 1e-15]
    return float(-np.sum(evals * np.log(evals)))


def ref_concurrence_2x2(rho: np.ndarray) -> float:
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sy_sy = np.kron(sy, sy)
    rho_h = 0.5 * (rho + rho.conj().T)
    evals, evecs = np.linalg.eigh(rho_h)
    sqrt_rho = evecs @ np.diag(np.sqrt(np.maximum(evals, 0.0))) @ evecs.conj().T
    s = svdvals(sqrt_rho @ sy_sy @ sqrt_rho.conj())
    s = np.sort(s)[::-1]
    return float(max(0.0, s[0] - s[1] - s[2] - s[3]))


def ref_horodecki_m12(rho: np.ndarray) -> float:
    paulis = [
        np.array([[0, 1], [1, 0]], dtype=complex),
        np.array([[0, -1j], [1j, 0]], dtype=complex),
        np.array([[1, 0], [0, -1]], dtype=complex),
    ]
    C = np.zeros((3, 3), dtype=float)
    for i in range(3):
        for j in range(3):
            C[i, j] = float(np.real(np.trace(rho @ np.kron(paulis[i], paulis[j]))))
    evals = np.sort(eigvalsh(C.T @ C))[::-1]
    return float(evals[0] + evals[1])


def ref_weyl_heisenberg_group(d: int) -> list[np.ndarray]:
    """Generalized Pauli / Weyl-Heisenberg operators X^a Z^b for dimension d."""
    if d == 2:
        return [
            np.eye(2, dtype=complex),
            np.array([[0, 1], [1, 0]], dtype=complex),
            np.array([[0, -1j], [1j, 0]], dtype=complex),
            np.array([[1, 0], [0, -1]], dtype=complex),
        ]
    omega = np.exp(2j * np.pi / d)
    Z = np.diag([omega**k for k in range(d)])
    X = np.zeros((d, d), dtype=complex)
    for k in range(d):
        X[(k + 1) % d, k] = 1.0
    ops = []
    for a in range(d):
        Xa = np.linalg.matrix_power(X, a)
        for b in range(d):
            Zb = np.linalg.matrix_power(Z, b)
            ops.append(Xa @ Zb)
    return ops


def ref_magic_M2(rho: np.ndarray, dims: tuple[int, int]) -> float:
    """
    2nd-order stabilizer Renyi entropy (mixed-state Leone-Oliviero-Hamma normalization):
        M_2(rho) = -ln( sum_{P in G} |Tr(rho P)|^4 / (d * Tr(rho^2)) )
    Note: sum_{P in G} |Tr(rho P)|^2 = d * Tr(rho^2), so ratio <= 1 and M_2 >= 0 always.
    """
    gA = ref_weyl_heisenberg_group(dims[0])
    gB = ref_weyl_heisenberg_group(dims[1])
    d = dims[0] * dims[1]
    s2 = 0.0
    s4 = 0.0
    for pA in gA:
        for pB in gB:
            P = np.kron(pA, pB)
            val = abs(np.trace(rho @ P))
            s2 += val**2
            s4 += val**4
    pur = float(np.real(np.trace(rho @ rho)))
    assert abs(s2 - d * pur) < 1e-10, f"Parseval identity failed: {s2} vs {d * pur}"
    return float(-np.log(s4 / (d * pur)))


def ref_cglmp_operator_3x3() -> np.ndarray:
    """
    Construct the exact 3x3 CGLMP Bell operator B_CGLMP directly from
    Collins, Gisin, Linden, Massar, Popescu, PRL 88, 040404 (2002):
        I_3 = [P(A1=B1) + P(B1=A2+1) + P(A2=B2) + P(B2=A1)]
            - [P(A1=B1-1) + P(B1=A2) + P(A2=B2-1) + P(B2=A1-1)]
    using optimal measurement bases:
        |k>_{A,a} = (1/sqrt(3)) sum_{j=0}^2 exp(i 2pi/3 j (k + alpha_a)) |j>
        |l>_{B,b} = (1/sqrt(3)) sum_{j=0}^2 exp(-i 2pi/3 j (l + beta_b)) |j>
    with alpha_1 = 0, alpha_2 = 1/2, beta_1 = 1/4, beta_2 = -1/4.
    """
    d = 3
    alphas = [0.0, 0.5]
    betas = [0.25, -0.25]

    def proj_A(a_idx: int, k: int) -> np.ndarray:
        v = np.array([np.exp(2j * np.pi / d * j * (k + alphas[a_idx])) for j in range(d)]) / np.sqrt(d)
        return np.outer(v, v.conj())

    def proj_B(b_idx: int, l: int) -> np.ndarray:
        v = np.array([np.exp(2j * np.pi / d * j * (-l + betas[b_idx])) for j in range(d)]) / np.sqrt(d)
        return np.outer(v, v.conj())

    B = np.zeros((9, 9), dtype=complex)
    # Positive terms:
    # P(A1 = B1), P(B1 = A2 + 1 mod 3), P(A2 = B2), P(B2 = A1)
    for k in range(d):
        B += np.kron(proj_A(0, k), proj_B(0, k))
        B += np.kron(proj_A(1, k), proj_B(0, (k + 1) % d))
        B += np.kron(proj_A(1, k), proj_B(1, k))
        B += np.kron(proj_A(0, k), proj_B(1, k))
    # Negative terms:
    # P(A1 = B1 - 1), P(B1 = A2), P(A2 = B2 - 1), P(B2 = A1 - 1)
    for k in range(d):
        B -= np.kron(proj_A(0, k), proj_B(0, (k + 1) % d))   # A1 = B1 - 1 => B1 = A1 + 1
        B -= np.kron(proj_A(1, k), proj_B(0, k))             # B1 = A2
        B -= np.kron(proj_A(1, k), proj_B(1, (k + 1) % d))   # A2 = B2 - 1 => B2 = A2 + 1
        B -= np.kron(proj_A(0, k), proj_B(1, (k - 1) % d))   # B2 = A1 - 1
    return 0.5 * (B + B.conj().T)


# =============================================================================
# 2. SYMBOLIC & NUMERICAL VERIFICATION OF CHANNEL A, B, C FOUNDATIONS
# =============================================================================

def verify_channel_a_foundations():
    print("=" * 72)
    print("CHANNEL A FOUNDATIONS VERIFICATION")
    print("=" * 72)

    # 2.1 Jacob-Wick parity phase via exact Clebsch-Gordan L-S decomposition
    from sympy.physics.quantum.cg import CG
    # X(J, P_X) -> V(s1=1, P1=-1) + B(s2=1/2, P2=+1)
    # <J M; lam1 lam2 | J M; L S> = sqrt((2L+1)/(2J+1)) <L 0, S lam | J lam> <s1 lam1, s2 (-lam2) | S lam>
    # where lam = lam1 - lam2
    for J_val, L_val, S_val, P_X, label in [
        (sp.Rational(1, 2), 0, sp.Rational(1, 2), -1, "1/2- S-wave (L=0, S=1/2)"),
        (sp.Rational(1, 2), 2, sp.Rational(3, 2), -1, "1/2- D-wave (L=2, S=3/2)"),
        (sp.Rational(3, 2), 0, sp.Rational(3, 2), -1, "3/2- S-wave (L=0, S=3/2)"),
        (sp.Rational(3, 2), 2, sp.Rational(1, 2), -1, "3/2- D-wave (L=2, S=1/2)"),
        (sp.Rational(3, 2), 2, sp.Rational(3, 2), -1, "3/2- D-wave (L=2, S=3/2)"),
    ]:
        # Formula: eta_P = P_X * P_1 * P_2 * (-1)^(J - s1 - s2)
        eta_formula = int(P_X * (-1) * (+1) * ((-1) ** int(J_val - 1 - sp.Rational(1, 2))))
        ratios = []
        for lam1 in [1, 0, -1]:
            for lam2 in [sp.Rational(1, 2), -sp.Rational(1, 2)]:
                lam = lam1 - lam2
                if abs(lam) > J_val:
                    continue
                c_pos = sp.simplify(
                    sp.sqrt(sp.Rational(2 * L_val + 1, int(2 * J_val + 1)))
                    * CG(L_val, 0, S_val, lam, J_val, lam).doit()
                    * CG(1, lam1, sp.Rational(1, 2), -lam2, S_val, lam).doit()
                )
                c_neg = sp.simplify(
                    sp.sqrt(sp.Rational(2 * L_val + 1, int(2 * J_val + 1)))
                    * CG(L_val, 0, S_val, -lam, J_val, -lam).doit()
                    * CG(1, -lam1, sp.Rational(1, 2), lam2, S_val, -lam).doit()
                )
                if c_pos != 0:
                    ratios.append(sp.simplify(c_neg / c_pos))
        assert all(r == eta_formula for r in ratios), f"Parity sign mismatch for {label}: {ratios} vs {eta_formula}"
        print(f"  [OK] {label}: H(-l1,-l2)/H(l1,l2) = {eta_formula} (matches P_X*P_V*P_B*(-1)^(J-sV-sB))")

    # Also verify pure S-wave x=1/3 and pure D-wave x=2/3 for 1/2-!
    c_S_0 = CG(0, 0, sp.Rational(1, 2), -sp.Rational(1, 2), sp.Rational(1, 2), -sp.Rational(1, 2)).doit() * \
            CG(1, 0, sp.Rational(1, 2), -sp.Rational(1, 2), sp.Rational(1, 2), -sp.Rational(1, 2)).doit()
    c_S_1 = CG(0, 0, sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 2)).doit() * \
            CG(1, 1, sp.Rational(1, 2), -sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 2)).doit()
    x_S = sp.simplify(c_S_0**2 / (c_S_0**2 + c_S_1**2))
    assert x_S == sp.Rational(1, 3), f"Expected x_S=1/3, got {x_S}"

    c_D_0 = CG(2, 0, sp.Rational(3, 2), -sp.Rational(1, 2), sp.Rational(1, 2), -sp.Rational(1, 2)).doit() * \
            CG(1, 0, sp.Rational(1, 2), -sp.Rational(1, 2), sp.Rational(3, 2), -sp.Rational(1, 2)).doit()
    c_D_1 = CG(2, 0, sp.Rational(3, 2), sp.Rational(1, 2), sp.Rational(1, 2), sp.Rational(1, 2)).doit() * \
            CG(1, 1, sp.Rational(1, 2), -sp.Rational(1, 2), sp.Rational(3, 2), sp.Rational(1, 2)).doit()
    x_D = sp.simplify(c_D_0**2 / (c_D_0**2 + c_D_1**2))
    assert x_D == sp.Rational(2, 3), f"Expected x_D=2/3, got {x_D}"
    print(f"  [OK] 1/2- pure S-wave x = {x_S}, pure D-wave x = {x_D}")

    # 2.2 Symbolic unpolarized 1/2- negativity N(x) = (sqrt(4x - 3x^2) - x)/2
    x = sp.Symbol("x", real=True, positive=True)
    s, c = sp.symbols("s c", real=True, positive=True)
    phi = sp.Symbol("phi", real=True)
    eta_P = -1
    # Basis order: |+1,+>, |+1,->, |0,+>, |0,->, |-1,+>, |-1,->
    psi_p = sp.Matrix([c, 0, 0, eta_P * s * sp.exp(sp.I * phi), 0, 0])
    psi_m = sp.Matrix([0, 0, s * sp.exp(sp.I * phi), 0, 0, eta_P * c])
    rho = sp.Rational(1, 2) * (psi_p * psi_p.H + psi_m * psi_m.H)
    # Partial transpose on B (2x2 blocks)
    rho_TB = sp.zeros(6, 6)
    for i in range(3):
        for j in range(3):
            block = rho[2 * i:2 * i + 2, 2 * j:2 * j + 2]
            rho_TB[2 * i:2 * i + 2, 2 * j:2 * j + 2] = block.T
    ev_dict = rho_TB.eigenvals()
    # Substitute s^2 = x, c^2 = 1 - x
    neg_ev = (x - sp.sqrt(4 * x - 3 * x**2)) / 4
    refined_evs = [(sp.simplify(k.subs({s**2: x, c**2: 1 - x})), m) for k, m in ev_dict.items()]
    assert any(
        sp.simplify(k - neg_ev) == 0 and m == 2 for k, m in refined_evs
    ), f"Unexpected PT eigenvalues: {refined_evs}"
    N_exact = sp.simplify(-2 * neg_ev)
    assert sp.simplify(N_exact - (sp.sqrt(4 * x - 3 * x**2) - x) / 2) == 0
    dN_dx = sp.diff(N_exact, x)
    crit = sp.solve(dN_dx, x)
    assert crit == [sp.Rational(1, 3)], f"Expected extremum at 1/3, got {crit}"
    N_S = sp.simplify(N_exact.subs(x, sp.Rational(1, 3)))
    N_D = sp.simplify(N_exact.subs(x, sp.Rational(2, 3)))
    assert N_S == sp.Rational(1, 3)
    assert sp.simplify(N_D - (1 / sp.sqrt(3) - sp.Rational(1, 3))) == 0
    print(f"  [OK] Exact unpolarized 1/2- Negativity N(x) = {N_exact}")
    print(f"       Max at x=1/3: N_S = {N_S}; D-wave at x=2/3: N_D = {N_D} = {float(N_D):.6f}")

    # 2.3 Numerical rank of the 23 even-rank angular moments vs 5 parameters (x, phi, Px, Py, Pz)
    # J/psi (spin 1) has L=0 (1) + L=2 (5) = 6 even-rank Hermitian tensor operators T^L_M (blind to L=1!)
    # Lambda (spin 1/2) has L=0 (1) + L=1 (3) = 4 Hermitian operators (I, sigma_x, sigma_y, sigma_z)
    # Total observable bipartite operators = 6 * 4 = 24; minus trace (L_psi=0, L_Lam=0) = 23 independent real moments!
    # Check Jacobian rank of the 23 even-rank moments w.r.t. (x, phi, Px, Py, Pz) at generic polarized point vs P_T=0!
    # Basis for 3x3 Hermitian even-rank (symmetric real + diagonal) = 6 basis matrices (excluding 3 antisymmetric imag = L=1)
    # Wait: L=1 for spin-1 are J_x, J_y, J_z (antisymmetric imaginary in Cartesian basis; in helicity basis, J_z = diag(1,0,-1) is L=1, M=0!).
    # Construct exact spherical tensor operators T^L_M for spin-1 in helicity basis {+1, 0, -1}:
    Jx = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=complex) / np.sqrt(2)
    Jy = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], dtype=complex) / np.sqrt(2)
    Jz = np.diag([1.0, 0.0, -1.0]).astype(complex)
    # Even rank (L=0, 2) = 6 Hermitian basis operators:
    even_psi = [
        np.eye(3, dtype=complex),
        3 * Jz @ Jz - 2 * np.eye(3),
        Jx @ Jx - Jy @ Jy,
        Jx @ Jy + Jy @ Jx,
        Jx @ Jz + Jz @ Jx,
        Jy @ Jz + Jz @ Jy,
    ]
    lam_ops = [
        np.eye(2, dtype=complex),
        np.array([[0, 1], [1, 0]], dtype=complex),
        np.array([[0, -1j], [1j, 0]], dtype=complex),
        np.array([[1, 0], [0, -1]], dtype=complex),
    ]
    # Verify orthogonality of even_psi to L=1 (Jx, Jy, Jz)
    for E in even_psi:
        for O in [Jx, Jy, Jz]:
            assert abs(np.trace(E @ O)) < 1e-12
    assert len(even_psi) * len(lam_ops) - 1 == 23

    def moments_12minus(params):
        xv, phiv, Px, Py, Pz = params
        rhoX = 0.5 * np.array([[1 + Pz, Px - 1j * Py], [Px + 1j * Py, 1 - Pz]], dtype=complex)
        # T: 6x2 transition matrix (columns: M=+1/2, M=-1/2)
        T = np.zeros((6, 2), dtype=complex)
        T[0, 0] = np.sqrt(1 - xv)                    # |+1, +1/2> from M=+1/2
        T[3, 0] = -np.sqrt(xv) * np.exp(1j * phiv)   # |0, -1/2> from M=+1/2 (eta_P = -1)
        T[2, 1] = np.sqrt(xv) * np.exp(1j * phiv)    # |0, +1/2> from M=-1/2
        T[5, 1] = -np.sqrt(1 - xv)                   # |-1, -1/2> from M=-1/2 (eta_P = -1)
        rhoAB = T @ rhoX @ T.conj().T
        out = []
        for idx_p, Ep in enumerate(even_psi):
            for idx_l, Ol in enumerate(lam_ops):
                if idx_p == 0 and idx_l == 0:
                    continue
                out.append(float(np.real(np.trace(rhoAB @ np.kron(Ep, Ol)))))
        return np.array(out)

    def jacobian(f, p0, eps=1e-7):
        J = np.zeros((len(f(p0)), len(p0)))
        for k in range(len(p0)):
            dp = np.zeros_like(p0)
            dp[k] = eps
            J[:, k] = (f(p0 + dp) - f(p0 - dp)) / (2 * eps)
        return J

    # Generic point with P_T != 0: full Jacobian rank 5/5 (both sin(phi) and cos(phi) determined)
    J_pol = jacobian(moments_12minus, np.array([0.4, 0.7, 0.3, 0.2, 0.4]))
    rank_pol = int(np.linalg.matrix_rank(J_pol, tol=1e-8))
    assert rank_pol == 5, f"Expected Jacobian rank 5 when P_T != 0, got {rank_pol}"

    # Verify exact single-particle vs joint sensitivity to sin(phi) and cos(phi):
    # At P = 0, single-particle J/psi moments (indices 3, 7, 11, 15, 19 where idx_l==0) are blind to phi,
    # whereas joint moments (Qxz x sy, Qyz x sx) STILL measure -sqrt(2 x(1-x)) sin(phi),
    # and cos(phi) is strictly absent at P=0 (giving discrete phi <-> pi - phi degeneracy)!
    m_P0_phi = moments_12minus(np.array([0.4, 0.7, 0.0, 0.0, 0.0]))
    m_P0_pimphi = moments_12minus(np.array([0.4, np.pi - 0.7, 0.0, 0.0, 0.0]))
    assert np.allclose(m_P0_phi, m_P0_pimphi, atol=1e-12), "At P=0, all 23 moments must be invariant under phi -> pi - phi (cos(phi) absent)"
    m_P0_negphi = moments_12minus(np.array([0.4, -0.7, 0.0, 0.0, 0.0]))
    assert np.linalg.norm(m_P0_phi - m_P0_negphi) > 0.5, "At P=0, joint moments Qxz x sy and Qyz x sx must detect sin(phi)!"
    # Single-particle J/psi moments only (idx_l == 0 -> positions 3, 7, 11, 15, 19 in the 23-vector):
    jpsi_only_idx = [3, 7, 11, 15, 19]
    assert np.allclose(m_P0_phi[jpsi_only_idx], m_P0_negphi[jpsi_only_idx], atol=1e-12), "Single-particle J/psi moments must be blind to phi at P_T=0"
    m_PT_pos = moments_12minus(np.array([0.4, 0.7, 0.3, 0.2, 0.0]))
    m_PT_neg = moments_12minus(np.array([0.4, -0.7, 0.3, 0.2, 0.0]))
    assert np.linalg.norm(m_PT_pos[jpsi_only_idx] - m_PT_neg[jpsi_only_idx]) > 0.1, "Single-particle J/psi moments must detect sin(phi) when P_T != 0"
    print(f"  [OK] 23 accessible moments: local rank and branch checks in the spin-1/2 model:")
    print(f"       - Rank {rank_pol}/5 for generic P != 0 (resolves both sin(phi) and cos(phi))")
    print(f"       - At P = 0: joint (Qxz x sy, Qyz x sx) extracts sin(phi), while cos(phi) vanishes (phi <-> pi - phi degenerate)")
    print(f"       - Single-particle J/psi moments (Qxz x I, Qyz x I) extract sin(phi) ONLY when P_T != 0")


def verify_channel_b_foundations():
    print("=" * 72)
    print("CHANNEL B FOUNDATIONS VERIFICATION")
    print("=" * 72)

    # 2.1 Symbolic derivation of reciprocal benchmarks (equal and unequal masses)
    M, m1, m2 = sp.symbols("M m1 m2", positive=True)
    p = sp.sqrt((M**2 - (m1 + m2)**2) * (M**2 - (m1 - m2)**2)) / (2 * M)
    E1 = (M**2 + m1**2 - m2**2) / (2 * M)
    E2 = (M**2 + m2**2 - m1**2) / (2 * M)
    p1_dot_p2 = sp.simplify(E1 * E2 + p**2)
    assert sp.simplify(p1_dot_p2 - (M**2 - m1**2 - m2**2) / 2) == 0

    # Longitudinal contractions (eps1*(0).eps2*(0) = p1.p2/(m1*m2), (eps1*(0).p2)(eps2*(0).p1) = p^2*M^2/(m1*m2))
    e1e2_00 = p1_dot_p2 / (m1 * m2)
    e1p2_e2p1_00 = p**2 * M**2 / (m1 * m2)

    # Molecule contact V_mu V^mu: M = g_S (e1*.e2*)
    ratio_mol = sp.simplify(e1e2_00 / 1)
    assert sp.simplify(ratio_mol - (M**2 - m1**2 - m2**2) / (2 * m1 * m2)) == 0

    # Glueball field-strength V_{mu nu} V^{mu nu}: M ~ (p1.p2)(e1*.e2*) - (e1*.p2)(e2*.p1)
    H00_glue = sp.simplify(p1_dot_p2 * e1e2_00 - e1p2_e2p1_00)
    Hpp_glue = sp.simplify(p1_dot_p2 * 1)
    ratio_glue = sp.simplify(H00_glue / Hpp_glue)
    assert sp.simplify(ratio_glue - (2 * m1 * m2) / (M**2 - m1**2 - m2**2)) == 0
    assert sp.simplify(ratio_mol * ratio_glue - 1) == 0
    print(f"  [OK] Exact reciprocal benchmarks (general m1, m2):")
    print(f"       Molecule |H00/H++| = {ratio_mol}")
    print(f"       Glueball |H00/H++| = {ratio_glue}")

    # 2.2 Exact phase-blindness of S(rho_V), N(rho), I_3^max(rho) vs phase sensitivity of fixed-basis M_2
    B_cglmp = ref_cglmp_operator_3x3()
    # Check maximally entangled state
    psi_max = np.zeros(9, dtype=complex)
    for k in range(3):
        psi_max[3 * k + k] = 1.0 / np.sqrt(3.0)
    I3_max_ent = float(np.real(psi_max.conj() @ B_cglmp @ psi_max))
    I3_max_ent_exact = 4.0 * (2.0 * np.sqrt(3.0) + 3.0) / 9.0
    assert abs(I3_max_ent - I3_max_ent_exact) < 1e-12, f"{I3_max_ent} vs {I3_max_ent_exact}"

    # Check Acin et al. (2002) optimal state |psi(gamma)> = (|00> + gamma|11> + |22>)/sqrt(2+gamma^2)
    gamma_opt = (np.sqrt(11.0) - np.sqrt(3.0)) / 2.0
    psi_opt = np.zeros(9, dtype=complex)
    psi_opt[0] = 1.0
    psi_opt[4] = gamma_opt
    psi_opt[8] = 1.0
    psi_opt /= np.linalg.norm(psi_opt)
    I3_acin = float(np.real(psi_opt.conj() @ B_cglmp @ psi_opt))
    I3_acin_exact = 1.0 + np.sqrt(11.0 / 3.0)
    assert abs(I3_acin - I3_acin_exact) < 1e-12, f"{I3_acin} vs {I3_acin_exact}"
    print(f"  [OK] Exact CGLMP I_3(max ent) = {I3_max_ent:.10f} == 4(2*sqrt(3)+3)/9 = {I3_max_ent_exact:.10f}")
    print(f"  [OK] Exact CGLMP I_3(Acin opt) = {I3_acin:.10f} == 1+sqrt(11/3) = {I3_acin_exact:.10f} (gamma={gamma_opt:.6f})")

    # Verify exact analytical I_3(gamma) formula for |00> + gamma|11> + |22>
    # Also check permutation: what if gamma is in slot |00> instead of |11>?
    # State in helicity basis {+, 0, -}: |psi> = sqrt((1-fL)/2) e^{-i delta} (|++> + |-->) + sqrt(fL) |00>
    # Notice |00> is ALREADY in the middle slot (index 4 = 1*3+1)!
    # Check closed-form I_3(f_L) with delta absorbed by local unitary:
    fL_test = 0.25
    deltas = [0.0, 0.4, 1.1, np.pi / 2, 2.3]
    M2_vals = []
    for delta in deltas:
        psi = np.zeros(9, dtype=complex)
        psi[0] = np.sqrt((1 - fL_test) / 2.0) * np.exp(-1j * delta)  # |+,+>
        psi[4] = np.sqrt(fL_test)                                     # |0,0>
        psi[8] = np.sqrt((1 - fL_test) / 2.0) * np.exp(-1j * delta)  # |-,->
        rho = np.outer(psi, psi.conj())
        S_v = ref_von_neumann_entropy(ref_reduced_rho(rho, (3, 3), keep=0))
        N_v = ref_negativity(rho, (3, 3))
        S_exact = -fL_test * np.log(fL_test) - (1 - fL_test) * np.log((1 - fL_test) / 2.0)
        N_exact = (1 - fL_test) / 2.0 + np.sqrt(2 * fL_test * (1 - fL_test))
        assert abs(S_v - S_exact) < 1e-12
        assert abs(N_v - N_exact) < 1e-12
        M2_vals.append(ref_magic_M2(rho, (3, 3)))
    assert max(M2_vals) - min(M2_vals) > 0.05, f"Expected fixed-basis M_2 to vary with delta, got {M2_vals}"
    print(f"  [OK] S(rho_V) & N(rho) strictly blind to delta; fixed-basis M_2 varies with delta: min={min(M2_vals):.4f}, max={max(M2_vals):.4f}")

    # Check permutation of Schmidt coefficients in CGLMP for large f_L (e.g., f_L = 0.85, gamma = sqrt(2*0.85/0.15) = 3.367)
    fL_hi = 0.85
    a = np.sqrt((1 - fL_hi) / 2.0)
    b = np.sqrt(fL_hi)
    # Slot |11> gets b:
    psi_mid = np.zeros(9, dtype=complex); psi_mid[0] = a; psi_mid[4] = b; psi_mid[8] = a
    # Slot |00> gets b:
    psi_edge = np.zeros(9, dtype=complex); psi_edge[0] = b; psi_edge[4] = a; psi_edge[8] = a
    I3_mid = float(np.real(psi_mid.conj() @ B_cglmp @ psi_mid))
    I3_edge = float(np.real(psi_edge.conj() @ B_cglmp @ psi_edge))
    print(f"  [INFO] At f_L={fL_hi}: I_3(b in |11>) = {I3_mid:.6f}, I_3(b in |00>) = {I3_edge:.6f} (must maximize over permutations/LU!)")


def verify_channel_c_foundations():
    print("=" * 72)
    print("CHANNEL C FOUNDATIONS VERIFICATION")
    print("=" * 72)

    # Construct exact 4x4 density matrix from single-photon M = +-1 helicity amplitudes
    def rho_channel_c(alpha_psi: float, dphi: float, theta: float) -> np.ndarray:
        # |H_+-|^2 / (|H_+-|^2 + 2|H_++|^2) = (1 + alpha_psi)/2
        # Let H_+- = sqrt(1 + alpha_psi), H_++ = sqrt((1 - alpha_psi)/2) * exp(i dphi)
        H_pm = np.sqrt(1.0 + alpha_psi)
        H_pp = np.sqrt((1.0 - alpha_psi) / 2.0) * np.exp(1j * dphi)
        # Basis: |++>, |+->, |-+>, |-->
        c, s = np.cos(theta), np.sin(theta)
        # Wigner d^1_{M, lam}: d_{+1,+1} = (1+c)/2, d_{+1,-1} = (1-c)/2, d_{+1,0} = -s/sqrt(2)
        #                     d_{-1,+1} = (1-c)/2, d_{-1,-1} = (1+c)/2, d_{-1,0} = +s/sqrt(2)
        psi_p1 = np.array([
            -s / np.sqrt(2.0) * H_pp,
            0.5 * (1 + c) * H_pm,
            0.5 * (1 - c) * H_pm,
            -s / np.sqrt(2.0) * H_pp,
        ], dtype=complex)
        psi_m1 = np.array([
            +s / np.sqrt(2.0) * H_pp,
            0.5 * (1 - c) * H_pm,
            0.5 * (1 + c) * H_pm,
            +s / np.sqrt(2.0) * H_pp,
        ], dtype=complex)
        rho = np.outer(psi_p1, psi_p1.conj()) + np.outer(psi_m1, psi_m1.conj())
        rho /= np.trace(rho)
        return rho

    # Test 1: Exact analytical formulas at Theta = pi/2 (and complete independence of dphi)
    for alpha in [-0.7, -0.2, 0.0, 0.35, 0.85]:
        for dphi in [0.0, 0.6, np.pi - 0.6, -1.2]:
            rho = rho_channel_c(alpha, dphi, np.pi / 2.0)
            C = ref_concurrence_2x2(rho)
            N = ref_negativity(rho, (2, 2))
            m12 = ref_horodecki_m12(rho)
            M2 = ref_magic_M2(rho, (2, 2))
            assert abs(C - abs(alpha)) < 1e-12
            assert abs(N - abs(alpha) / 2.0) < 1e-12
            assert abs(m12 - (1.0 + alpha**2)) < 1e-12
            M2_exact = -np.log((1.0 + alpha**4) / (1.0 + alpha**2))
            assert abs(M2 - M2_exact) < 1e-12
    print("  [OK] Theta = pi/2 exact closed forms verified (completely independent of dphi):")
    print("       C = |alpha|, N = |alpha|/2, m12 = 1 + alpha^2, M2 = -ln((1+alpha^4)/(1+alpha^2))")

    # Test 2: Exact branch symmetry theorem at ALL angles Theta (especially Theta = pi/4):
    # rho(Theta; alpha, pi - dphi) == (sz x sz) rho(Theta; alpha, dphi)^* (sz x sz)
    sz = np.array([[1, 0], [0, -1]], dtype=complex)
    sx = np.array([[0, 1], [1, 0]], dtype=complex)
    sy = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sz_sz = np.kron(sz, sz)
    for theta in [np.pi / 6, np.pi / 4, np.pi / 3, np.pi / 2, 2 * np.pi / 3]:
        for alpha in [-0.6, 0.45]:
            for dphi in [0.4, 1.1, -0.8]:
                rho1 = rho_channel_c(alpha, dphi, theta)
                rho2 = rho_channel_c(alpha, np.pi - dphi, theta)
                diff = np.max(np.abs(rho2 - sz_sz @ rho1.conj() @ sz_sz))
                assert diff < 1e-13, f"Branch symmetry failed: max diff = {diff}"
                # Verify all 4 QI observables are identical to machine precision!
                assert abs(ref_negativity(rho1, (2, 2)) - ref_negativity(rho2, (2, 2))) < 1e-12
                assert abs(ref_concurrence_2x2(rho1) - ref_concurrence_2x2(rho2)) < 1e-12
                assert abs(ref_horodecki_m12(rho1) - ref_horodecki_m12(rho2)) < 1e-12
                assert abs(ref_magic_M2(rho1, (2, 2)) - ref_magic_M2(rho2, (2, 2))) < 1e-12
                # Verify P_y matches exact formula and is invariant, while C_xz flips sign!
                Py1 = float(np.real(np.trace(rho1 @ np.kron(sy, np.eye(2)))))
                Py2 = float(np.real(np.trace(rho2 @ np.kron(sy, np.eye(2)))))
                Py_exact = np.sqrt(1 - alpha**2) * np.sin(dphi) * np.sin(theta) * np.cos(theta) / (1 + alpha * np.cos(theta)**2)
                assert abs(abs(Py1) - abs(Py_exact)) < 1e-12
                assert abs(Py1 - Py2) < 1e-12
                Cxz1 = float(np.real(np.trace(rho1 @ np.kron(sx, sz))))
                Cxz2 = float(np.real(np.trace(rho2 @ np.kron(sx, sz))))
                assert abs(Cxz1 + Cxz2) < 1e-12
    print("  [OK] sgn(cos dPhi) symmetry verified on the sampled angle grid:")
    print("       rho(pi - dPhi) = (sz x sz) rho(dPhi)^* (sz x sz)")
    print("       => N, C, m12, DeltaTheta_Bell, M2 are invariant on this grid under dPhi <-> pi - dPhi!")
    print("       => Only C_xz (and continuous form-factor phase branch across sqrt(s)) flips sign.")


def verify_magic_M2_properties():
    print("=" * 72)
    print("WEYL-HEISENBERG MAGIC M_2 PROPERTIES VERIFICATION")
    print("=" * 72)
    for dims in [(2, 2), (3, 2), (3, 3)]:
        d = dims[0] * dims[1]
        # 1. Maximally mixed state I/d -> M_2 = 0
        m_mix = ref_magic_M2(np.eye(d, dtype=complex) / d, dims)
        assert abs(m_mix) < 1e-12, f"Maximally mixed M_2 != 0 for {dims}: {m_mix}"
        # 2. Computational basis stabilizer state |0,0> -> M_2 = 0
        rho0 = np.zeros((d, d), dtype=complex); rho0[0, 0] = 1.0
        m_stab = ref_magic_M2(rho0, dims)
        assert abs(m_stab) < 1e-12, f"Stabilizer |00> M_2 != 0 for {dims}: {m_stab}"
        # 3. Random mixed states -> M_2 >= 0
        rng = np.random.default_rng(42)
        for _ in range(10):
            A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
            rho = A @ A.conj().T
            rho /= np.trace(rho)
            m_rand = ref_magic_M2(rho, dims)
            assert m_rand >= -1e-12, f"Negative M_2 for {dims}: {m_rand}"
        print(f"  [OK] dims={dims}: M_2(I/d)={m_mix:.2e}, M_2(|00>)={m_stab:.2e}, random mixed states all >= 0")


def cross_check_qi_core():
    """Cross-check every single function in common/qi_observables.py against our reference."""
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    common_dir = os.path.join(repo_root, "common")
    qi_module_path = os.path.join(common_dir, "qi_observables.py")
    if not os.path.exists(qi_module_path):
        raise FileNotFoundError(
            f"Required module not found at {qi_module_path}; cannot run qi-core cross-check."
        )
    print("=" * 72)
    print("CROSS-CHECKING common/qi_observables.py")
    print("=" * 72)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    import common.qi_observables as qi

    # 1. Random mixed-state cross-checks for (2,2), (3,2), (3,3)
    rng = np.random.default_rng(2026)
    for dims in [(2, 2), (3, 2), (3, 3)]:
        d = dims[0] * dims[1]
        A = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        rho = A @ A.conj().T
        rho /= np.trace(rho)
        qi.validate_rho(rho)
        assert abs(qi.negativity(rho, dims) - ref_negativity(rho, dims)) < 1e-10
        assert abs(qi.purity(rho) - float(np.real(np.trace(rho @ rho)))) < 1e-12
        assert np.allclose(qi.reduced_density_matrix(rho, dims, keep=0), ref_reduced_rho(rho, dims, keep=0), atol=1e-12)
        assert np.allclose(qi.reduced_density_matrix(rho, dims, keep=1), ref_reduced_rho(rho, dims, keep=1), atol=1e-12)
        assert abs(qi.von_neumann_entropy(ref_reduced_rho(rho, dims, 0)) - ref_von_neumann_entropy(ref_reduced_rho(rho, dims, 0))) < 1e-12
        assert abs(qi.stabilizer_renyi_entropy_M2(rho, dims) - ref_magic_M2(rho, dims)) < 1e-10
        if dims == (2, 2):
            assert abs(qi.concurrence_2x2(rho) - ref_concurrence_2x2(rho)) < 1e-10
            assert abs(qi.horodecki_m12(rho) - ref_horodecki_m12(rho)) < 1e-10
    print("  [OK] Random-state cross-check passed for (2,2), (3,2), (3,3)")

    # 2. Exact CGLMP Bell operator & SU(3)xSU(3) maximization benchmarks
    B_qi = qi.cglmp_bell_operator()
    B_ref = ref_cglmp_operator_3x3()
    assert np.allclose(B_qi, B_ref, atol=1e-13)
    psi_me = np.zeros(9, dtype=complex); psi_me[[0, 4, 8]] = 1.0 / np.sqrt(3.0)
    res_me = qi.cglmp_I3(np.outer(psi_me, psi_me.conj()))
    assert abs(res_me["I3_canonical"] - 4.0 * (3.0 + 2.0 * np.sqrt(3.0)) / 9.0) < 1e-12
    assert abs(res_me["I3_max"] - 4.0 * (3.0 + 2.0 * np.sqrt(3.0)) / 9.0) < 1e-8
    g_opt = (np.sqrt(11.0) - np.sqrt(3.0)) / 2.0
    psi_opt = np.zeros(9, dtype=complex); psi_opt[0] = 1.0; psi_opt[4] = g_opt; psi_opt[8] = 1.0
    psi_opt /= np.linalg.norm(psi_opt)
    res_opt = qi.cglmp_I3(np.outer(psi_opt, psi_opt.conj()))
    assert abs(res_opt["I3_max"] - (1.0 + np.sqrt(11.0 / 3.0))) < 1e-8
    for fL, exp_min in [(0.0, 2.296), (0.85, 2.291), (1.0, 1.473)]:
        psi = np.zeros(9, dtype=complex)
        psi[0] = np.sqrt((1.0 - fL) / 2.0) * np.exp(-1j * 0.7)
        psi[4] = np.sqrt(fL)
        psi[8] = np.sqrt((1.0 - fL) / 2.0) * np.exp(-1j * 0.7)
        r = qi.cglmp_I3(np.outer(psi, psi.conj()))
        assert r["I3_max"] >= exp_min, f"fL={fL}: got {r['I3_max']} < {exp_min}"
    print("  [OK] CGLMP operator, max-entangled, Acin optimal, and selected LU-search benchmarks verified")

    # 3. 3x2 Subspace CHSH verification on Channel A unpolarized 1/2- states
    for xv in [1.0 / 3.0, 2.0 / 3.0]:
        psi_p = np.array([np.sqrt(1.0 - xv), 0, 0, -np.sqrt(xv), 0, 0], dtype=complex)
        psi_m = np.array([0, 0, np.sqrt(xv), 0, 0, -np.sqrt(1.0 - xv)], dtype=complex)
        rho = 0.5 * (np.outer(psi_p, psi_p.conj()) + np.outer(psi_m, psi_m.conj()))
        res = qi.chsh_subspace_3x2(rho)
        assert np.allclose(res["V_opt"].conj().T @ res["V_opt"], np.eye(2), atol=1e-12)
        assert res["B_max"] >= res["B_pairs_max"] - 1e-9
        op = np.kron(res["V_opt"], np.eye(2))
        rv = op.conj().T @ rho @ op
        rv /= np.trace(rv)
        assert abs(2.0 * np.sqrt(ref_horodecki_m12(rv)) - res["B_max"]) < 1e-9
        print(f"  [OK] chsh_subspace_3x2 (x={xv:.4f}): B_max={res['B_max']:.6f}, B_pairs_max={res['B_pairs_max']:.6f}, best_pair={res['best_pair']}")

    # At x=1/3 the (+1,0) pair switches which two squared singular values
    # enter the Horodecki criterion at Pz=1/sqrt(2). Check both branches.
    for p in (0., 0.5, 1/np.sqrt(2), 0.8, 1.):
        # Project psi_+ and psi_- onto the adjacent helicities before normalizing.
        vp = np.array([np.sqrt(2.), 0., 0., -1.])
        vm = np.array([0., 0., 1., 0.])
        pair = (1+p) * np.outer(vp, vp) + (1-p) * np.outer(vm, vm)
        pair /= np.trace(pair)
        expected = (4*(1+p)/(2+p) if p <= 1/np.sqrt(2)
                    else 2*np.sqrt(2*(1+p)**2 + (1+2*p)**2)/(2+p))
        assert abs(qi.chsh_max_2x2(pair) - expected) < 1e-12
    print("  [OK] Both longitudinal S-wave adjacent-pair CHSH branches")

    # 4. Weyl-Heisenberg unitarity, orthogonality, additivity, and qutrit Clifford invariance
    for d in [2, 3]:
        G = qi.weyl_heisenberg_group(d)
        assert len(G) == d * d
        for i, P in enumerate(G):
            assert np.allclose(P @ P.conj().T, np.eye(d), atol=1e-12)
            for j, Q in enumerate(G):
                assert abs(np.trace(P.conj().T @ Q) - (d if i == j else 0.0)) < 1e-12
    A2 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)); rA = A2 @ A2.conj().T; rA /= np.trace(rA)
    B3 = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)); rB = B3 @ B3.conj().T; rB /= np.trace(rB)
    assert abs(qi.stabilizer_renyi_entropy_M2(np.kron(rA, rB), (2, 3)) - (qi.stabilizer_renyi_entropy_M2(rA, (2,)) + qi.stabilizer_renyi_entropy_M2(rB, (3,)))) < 1e-12
    omega = np.exp(2j * np.pi / 3.0)
    F3 = np.array([[omega ** (j * k) for k in range(3)] for j in range(3)]) / np.sqrt(3.0)
    assert abs(qi.stabilizer_renyi_entropy_M2(F3 @ rB @ F3.conj().T, (3,)) - qi.stabilizer_renyi_entropy_M2(rB, (3,))) < 1e-12
    print("  [OK] Weyl-Heisenberg completeness, M_2 additivity, and qutrit Clifford invariance verified")


if __name__ == "__main__":
    verify_magic_M2_properties()
    verify_channel_a_foundations()
    verify_channel_b_foundations()
    verify_channel_c_foundations()
    cross_check_qi_core()
    print("\nALL INDEPENDENT FOUNDATIONAL CHECKS PASSED.")
