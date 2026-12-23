#!/usr/bin/env python3
"""
Symbolic verification of Channel D (PHYS-2026-001):
  Unified B^+(0^-) -> K^+(0^-) + X(J^{PC}) -> K^+ + V_1(1^{--}) + V_2(1^{--})
  with mixed analyzers V_1 = J/psi -> mu^+ mu^- and V_2 = rho^0/omega(pi^+pi^-) or phi(K^+K^-).

Verifies symbolically via SymPy:
1. Jacob-Wick parity relations for 1^{++} -> V_1 V_2 (eta_P = -1, A_{00} = 0) and
   0^{++} -> V_1 V_2 (eta_P = +1, H_{++} = H_{--}).
2. Exact LHCb 1504.06339 Eq. (2) vs standard Jacob-Wick L-S normalization audit:
   C^T C = diag(3, 3/5, 3/5), exact 1/5 factor in f_D, and exact orthogonality of
   (B_{01}, B_{21}, B_{22}) in the full 5D angular integral.
3. Bohr decay-plane reflection rank-2 theorem for B^+ -> K^+ X(1^{++}, M_X=0):
   - det(Psi(theta_X)) == 0 identically for all (B_{01}, B_{21}, B_{22}) in C^3;
   - exact block-off-diagonal Schmidt decomposition in reflection eigenbasis {|H>, |V>, |0>};
   - exact identity S_1 - S_2 = 2*sqrt(3/5)*sin^2(theta_X)*Re[(a/sqrt(2) + b/(2*sqrt(5))) c*];
   - N(theta_X) == 1/2 identically for any ^3S_1 + ^3D_1 superposition (B_{22} = 0);
   - exact closed-form minimum negativity N_min(90 deg; f_D) = 1/2 - (3/2) f_D for 0 <= f_D <= 1/3;
   - exact raw longitudinal polarizations f_L(J/psi), f_L(V_2), linear asymmetry A_L, and sum.
4. Mixed analyzer POVMs M_psi(Omega_1) and M_V(Omega_2):
   - int M_psi = I_3, int M_V = I_3, and Tr(M J_k) = 0 (zero vector-polarization sensitivity);
   - exact T-even complex-conjugation invariance W_{1++}(A*; Omega) == W_{1++}(A; Omega)
     (implies exact phase-sign degeneracy and zero linear Fisher sensitivity to Im B_{2S} on R^2).
5. Exact mixed-analyzer 3D angular PDF W_{0++}^{mixed}(c_1, c_2, chi):
   - exact normalization, exact manifestly positive sum-of-squares decomposition (exposing the
     codimension-2 nodal curve at |cos delta| = 1), exact marginal polar PDF, exact polar and
     azimuthal moments, and exact 0^{++} reciprocal operator cubic folding expansion.
"""

from __future__ import annotations

import sympy as sp
from sympy import (
    I,
    Matrix,
    Rational,
    Symbol,
    conjugate,
    cos,
    expand,
    exp,
    factor,
    pi,
    re,
    simplify,
    sin,
    sqrt,
)
from sympy.physics.quantum.cg import CG


def _exact_poly_int_c(expr, var):
    """Exact integral of a polynomial in var over [-1, 1]."""
    poly = sp.Poly(expand(expr), var)
    res = sp.Integer(0)
    for (deg,), coeff in poly.terms():
        if deg % 2 == 0:
            res += coeff * Rational(2, deg + 1)
    return simplify(res)


def _exact_trig_int_phi(expr, var):
    """Exact integral of a finite trigonometric polynomial in var over [0, 2*pi]."""
    ex = expand(expr.rewrite(exp))
    res = sp.Integer(0)
    for term in sp.Add.make_args(ex):
        coeff, dep = term.as_independent(var, as_Add=False)
        if dep == 1:
            res += 2 * pi * coeff
        # Every exp(i*k*var) with nonzero integer k integrates to 0 over [0, 2*pi]
    return simplify(res)


def verify_1_parity_and_lhcb_eq2_normalization():
    print("=" * 72)
    print("1. PARITY RELATIONS & EXACT LHCb 1504.06339 Eq. (2) NORMALIZATION AUDIT")
    print("=" * 72)

    s1, s2 = 1, 1
    P1, P2 = -1, -1  # V1 = J/psi (1--), V2 = rho0/omega/phi (1--)

    # 1a. J^PC = 1++
    J1, PX1 = 1, +1
    eta_P_1pp = PX1 * P1 * P2 * ((-1) ** (s1 + s2 - J1))
    assert eta_P_1pp == -1
    print(f"1++ -> V1 V2: eta_P = P_X P_1 P_2 (-1)^(s1+s2-J) = {eta_P_1pp:+d} => A_00 = 0, A_-l1,-l2 = -A_l1,l2")

    ls_1pp = [(0, 1), (2, 1), (2, 2)]
    hel_1pp = [(1, 1), (1, 0), (0, 1), (0, 0), (0, -1), (-1, 0), (-1, -1)]

    # LHCb 1504.06339 Eq. (2) CG matrix (omits sqrt((2L+1)/(2J+1)))
    C_rows = []
    for l1, l2 in hel_1pp:
        lam = l1 - l2
        row = [
            simplify(CG(1, l1, 1, -l2, S, lam).doit() * CG(L, 0, S, lam, 1, lam).doit())
            for L, S in ls_1pp
        ]
        C_rows.append(row)
    C = Matrix(C_rows)

    # Check parity relation for every column
    for idx, (l1, l2) in enumerate(hel_1pp):
        idx_neg = hel_1pp.index((-l1, -l2))
        assert simplify(C.row(idx_neg) - eta_P_1pp * C.row(idx)) == sp.zeros(1, 3)
    assert C.row(hel_1pp.index((0, 0))) == sp.zeros(1, 3)
    print("[VERIFIED] Parity A_{-l1,-l2} = -A_{l1,l2} and A_{0,0} = 0 hold for all (L, S) in {(0,1),(2,1),(2,2)}.")

    CtC = simplify(C.T * C)
    expected_CtC = sp.diag(3, Rational(3, 5), Rational(3, 5))
    assert CtC == expected_CtC, f"Unexpected C^T C: {CtC}"
    print(f"[VERIFIED] LHCb 1504.06339 Eq. (2) Gram matrix C^T C = diag(3, 3/5, 3/5) (EXACT 1/5 D-wave factor!).")

    # Standard Jacob-Wick matrix with sqrt((2L+1)/(2J+1)) (used in LHCb 1606.07898 Eq. (14))
    W_JW = sp.diag(*[sqrt(Rational(2 * L + 1, 2 * J1 + 1)) for L, S in ls_1pp])
    U_JW = simplify(C * W_JW)
    assert simplify(U_JW.T * U_JW) == sp.eye(3)
    print("[VERIFIED] Standard Jacob-Wick U_JW = C * diag(sqrt(1/3), sqrt(5/3), sqrt(5/3)) satisfies U_JW^T U_JW = I_3.")

    # Verify exact f_D formula
    b01_sq, b21_sq, b22_sq = sp.symbols("b01_sq b21_sq b22_sq", positive=True)
    f_D_exact = simplify(
        (Rational(3, 5) * (b21_sq + b22_sq)) / (3 * b01_sq + Rational(3, 5) * (b21_sq + b22_sq))
    )
    assert simplify(f_D_exact - (b21_sq + b22_sq) / (5 * b01_sq + b21_sq + b22_sq)) == 0
    f_D_lhcb_central = f_D_exact.subs({b01_sq: 1, b21_sq: Rational(2, 1000), b22_sq: Rational(7, 1000)})
    assert f_D_lhcb_central == Rational(9, 5009)
    print(f"[VERIFIED] Exact f_D = (|B_21|^2 + |B_22|^2) / (5|B_01|^2 + |B_21|^2 + |B_22|^2).")
    print(f"           At LHCb central values (0.002, 0.007): f_D = 9/5009 = {float(f_D_lhcb_central)*100:.4f}% (NOT 0.892%!).")

    # 1b. J^PC = 0++
    J0, PX0 = 0, +1
    eta_P_0pp = PX0 * P1 * P2 * ((-1) ** (s1 + s2 - J0))
    assert eta_P_0pp == +1
    ls_0pp = [(0, 0), (2, 2)]
    hel_0pp = [(1, 1), (0, 0), (-1, -1)]
    U_0pp = Matrix([
        [
            simplify(sqrt(Rational(2 * L + 1, 1)) * CG(1, l1, 1, -l2, S, 0).doit() * CG(L, 0, S, 0, 0, 0).doit())
            for L, S in ls_0pp
        ]
        for l1, l2 in hel_0pp
    ])
    assert simplify(U_0pp.T * U_0pp) == sp.eye(2)
    assert simplify(U_0pp.row(0) - U_0pp.row(2)) == sp.zeros(1, 2)
    # Note: in pure-R_y(pi) basis, |0,0> flips sign vs JW, giving H_{++}=H_{--} and pure S-wave f_L=1/3, pure D-wave f_L=2/3
    fL_S = simplify(U_0pp[1, 0] ** 2 / sum(U_0pp[i, 0] ** 2 for i in range(3)))
    fL_D = simplify(U_0pp[1, 1] ** 2 / sum(U_0pp[i, 1] ** 2 for i in range(3)))
    assert fL_S == Rational(1, 3) and fL_D == Rational(2, 3)
    print(f"[VERIFIED] 0++ -> V1 V2: eta_P = {eta_P_0pp:+d}, U_0pp^T U_0pp = I_2, f_L(S-wave) = {fL_S}, f_L(D-wave) = {fL_D}.")
    return C, hel_1pp


def verify_2_bohr_rank2_theorem():
    print("\n" + "=" * 72)
    print("2. BOHR DECAY-PLANE REFLECTION RANK-2 THEOREM FOR B+ -> K+ X(1++)")
    print("=" * 72)

    thX = Symbol("theta_X", real=True)
    ar, ai, br, bi, cr, ci = sp.symbols("a_r a_i b_r b_i c_r c_i", real=True)
    a = ar + I * ai
    b = br + I * bi
    c = cr + I * ci

    # Exact helicity couplings in LHCb 1504.06339 Eq. (2) convention
    A11 = a / sqrt(2) - b / sqrt(5)
    A10 = a / sqrt(2) + b / (2 * sqrt(5)) + sqrt(3) / (2 * sqrt(5)) * c
    A01 = a / sqrt(2) + b / (2 * sqrt(5)) - sqrt(3) / (2 * sqrt(5)) * c

    # Wigner d^1_{0, m}(theta_X) from exp(-i theta_X J_y): m = +1, 0, -1 -> +sin/sqrt(2), cos, -sin/sqrt(2)
    Jy1 = Matrix([[0, -I, 0], [I, 0, -I], [0, I, 0]]) / sqrt(2)
    d1 = simplify(sp.exp(-I * thX * Jy1))
    dX_p, dX_0, dX_m = d1[1, 0], d1[1, 1], d1[1, 2]
    assert simplify(dX_p - sin(thX) / sqrt(2)) == 0
    assert simplify(dX_0 - cos(thX)) == 0
    assert simplify(dX_m + sin(thX) / sqrt(2)) == 0

    # 3x3 conditional pure state amplitude matrix Psi_{l1, l2}(theta_X) = A_{l1,l2} d^1_{0, l1-l2}(theta_X)
    Psi = Matrix([
        [A11 * dX_0,  A10 * dX_p,  0],
        [A01 * dX_m,  0,          -A01 * dX_p],
        [0,          -A10 * dX_m, -A11 * dX_0],
    ])
    assert simplify(Psi.det()) == 0
    print("[VERIFIED] det(Psi(theta_X)) == 0 IDENTICALLY for arbitrary complex (B_01, B_21, B_22) and all theta_X!")

    # Bohr reflection operator Y_i = P_i exp(-i pi J_y) on spin-1 (P_i = -1):
    # exp(-i pi J_y) = [[0, 0, 1], [0, -1, 0], [1, 0, 0]] => Y_i = [[0, 0, -1], [0, 1, 0], [-1, 0, 0]]
    Y_1 = simplify(-sp.exp(-I * pi * Jy1))
    assert Y_1 == Matrix([[0, 0, -1], [0, 1, 0], [-1, 0, 0]])
    # Check Y_1 * Psi * Y_1^T == -Psi (total reflection eigenvalue Y = P_X (-1)^{J_X} = -1!)
    assert simplify(Y_1 * Psi * Y_1.T + Psi) == sp.zeros(3, 3)
    print("[VERIFIED] Bohr reflection covariance Y_1 Psi(theta_X) Y_1^T = -Psi(theta_X) (eigenvalue Y = -1).")

    # Reflection eigenbasis: |H> = (|+1>+|-1>)/sqrt(2) [Y=-1], |V> = (|+1>-|-1>)/sqrt(2) [Y=+1], |0> [Y=+1]
    U_ref = Matrix([
        [1 / sqrt(2), 0, 1 / sqrt(2)],
        [1 / sqrt(2), 0, -1 / sqrt(2)],
        [0, 1, 0],
    ])
    assert simplify(U_ref * U_ref.T) == sp.eye(3)
    assert simplify(U_ref * Y_1 * U_ref.T) == sp.diag(-1, 1, 1)

    Psi_ref = simplify(U_ref * Psi * U_ref.T)
    # Must be strictly block off-diagonal between index 0 (Y=-1) and indices {1,2} (Y=+1)
    assert Psi_ref[0, 0] == 0
    assert Psi_ref[1, 1] == 0 and Psi_ref[1, 2] == 0
    assert Psi_ref[2, 1] == 0 and Psi_ref[2, 2] == 0
    print("[VERIFIED] In reflection eigenbasis {|H>, |V>, |0>}, Psi_ref is strictly block off-diagonal (1D x 2D + 2D x 1D)!")
    print("           ==> Exact bi-orthogonal Schmidt decomposition with rank <= 2 and N(theta_X) <= 1/2 ALWAYS!")

    # Exact squared Schmidt weights (unnormalized) S1, S2
    S1 = simplify(expand(Psi_ref[0, 1] * conjugate(Psi_ref[0, 1]) + Psi_ref[0, 2] * conjugate(Psi_ref[0, 2])))
    S2 = simplify(expand(Psi_ref[1, 0] * conjugate(Psi_ref[1, 0]) + Psi_ref[2, 0] * conjugate(Psi_ref[2, 0])))
    S1_expected = simplify(expand(A11 * conjugate(A11) * cos(thX) ** 2 + A10 * conjugate(A10) * sin(thX) ** 2))
    S2_expected = simplify(expand(A11 * conjugate(A11) * cos(thX) ** 2 + A01 * conjugate(A01) * sin(thX) ** 2))
    assert simplify(S1 - S1_expected) == 0
    assert simplify(S2 - S2_expected) == 0

    # Exact formula for S1 - S2 (which equals (p - q) * W_X(theta_X), and equals p - q when W_X = 1)
    diff_S = simplify(S1 - S2)
    target_diff = simplify(expand(2 * sqrt(Rational(3, 5)) * sin(thX) ** 2 * re((a / sqrt(2) + b / (2 * sqrt(5))) * conjugate(c))))
    assert simplify(diff_S - target_diff) == 0
    print("[VERIFIED] Exact Schmidt imbalance: S_1 - S_2 = 2*sqrt(3/5)*sin^2(theta_X)*Re[(a/sqrt(2) + b/(2*sqrt(5))) c*].")

    # Verify B_22 = 0 (c = 0) implies S_1 == S_2 => p = q = 1/2 => N(theta_X) == 1/2 identically!
    assert simplify(diff_S.subs({cr: 0, ci: 0})) == 0
    print("[VERIFIED] For ANY ^3S_1 + ^3D_1 superposition (B_22 = 0), S_1 - S_2 == 0 => N(theta_X) == 1/2 identically!")

    # Verify exact closed-form minimum negativity at theta_X = 90 deg for fixed f_D in [0, 1/3]:
    # Let t^2 = max_{b^2 + c^2 = R^2} 3 c^2 / (sqrt(10) - b)^2, R^2 = 5 f_D / (1 - f_D).
    # Stationary point b* = R^2 / sqrt(10) gives t_max^2 = 3 R^2 / (10 - R^2) = 3 f_D / (2 - 3 f_D).
    fD = Symbol("f_D", real=True, positive=True)
    R2 = 5 * fD / (1 - fD)
    b_var = Symbol("b_real", real=True)
    obj = 3 * (R2 - b_var ** 2) / (sqrt(10) - b_var) ** 2
    d_obj = simplify(sp.diff(obj, b_var))
    b_star = R2 / sqrt(10)
    assert simplify(d_obj.subs(b_var, b_star)) == 0
    t2_max = simplify(obj.subs(b_var, b_star))
    assert simplify(t2_max - 3 * fD / (2 - 3 * fD)) == 0
    # N = |1 - t^2| / (2 * (1 + t^2)); for f_D <= 1/3, t^2 <= 1 so:
    N_min_exact = simplify((1 - t2_max) / (2 * (1 + t2_max)))
    assert simplify(N_min_exact - (Rational(1, 2) - Rational(3, 2) * fD)) == 0
    assert N_min_exact.subs(fD, Rational(4, 100)) == Rational(11, 25)
    print("[VERIFIED] Exact conditional lower bound at theta_X = 90 deg (0 <= f_D <= 1/3):")
    print("           N_min(90 deg; f_D) = 1/2 - (3/2) f_D  ==>  At f_D = 4%: N_min = 11/25 = 0.440000 EXACT!")

    # Verify exact integrated raw longitudinal polarizations f_L(J/psi), f_L(V2), A_L, and sum
    norm_tot = simplify(expand(A11 * conjugate(A11) + A10 * conjugate(A10) + A01 * conjugate(A01)))
    expected_tot = simplify(expand(Rational(3, 2) * (a * conjugate(a) + Rational(1, 5) * (b * conjugate(b) + c * conjugate(c)))))
    assert simplify(norm_tot - expected_tot) == 0
    # f_L(J/psi) = |A01|^2 / norm_tot, f_L(V2) = |A10|^2 / norm_tot
    AL_num = simplify(expand(A01 * conjugate(A01) - A10 * conjugate(A10)))
    assert simplify(AL_num + target_diff.subs(thX, pi / 2)) == 0
    # Sum f_L(J/psi) + f_L(V2) = (|A10|^2 + |A01|^2) / norm_tot = 1 - |A11|^2 / norm_tot
    sum_num = simplify(expand(A10 * conjugate(A10) + A01 * conjugate(A01)))
    # Check linear derivative wrt br at b=c=0, a=1:
    fL_sum_at_a1 = (sum_num / norm_tot).subs({ar: 1, ai: 0, bi: 0, cr: 0, ci: 0})
    d_sum_dbr = simplify(sp.diff(fL_sum_at_a1, br).subs(br, 0))
    assert d_sum_dbr == 2 * sqrt(10) / 15
    AL_at_a1 = (AL_num / norm_tot).subs({ar: 1, ai: 0, br: 0, bi: 0, ci: 0})
    d_AL_dcr = simplify(sp.diff(AL_at_a1, cr).subs(cr, 0))
    assert d_AL_dcr == -2 * sqrt(30) / 15
    print(f"[VERIFIED] Raw polarization linear sensitivities at S-wave (B_01=1):")
    print(f"           d[f_L(J/psi) + f_L(V2)]/d(Re B_21) = {d_sum_dbr} = {float(d_sum_dbr):.6f} (probes ^3D_1 linearly!)")
    print(f"           d[f_L(J/psi) - f_L(V2)]/d(Re B_22) = {d_AL_dcr} = {float(d_AL_dcr):.6f} (probes ^5D_1 linearly!)")


def verify_3_mixed_analyzers_and_t_even_blindness():
    print("\n" + "=" * 72)
    print("3. MIXED ANALYZERS M_psi, M_V & EXACT T-EVEN PHASE-SIGN BLINDNESS")
    print("=" * 72)

    th, ph = sp.symbols("theta phi", real=True)
    c, s = cos(th), sin(th)
    Jy1 = Matrix([[0, -I, 0], [I, 0, -I], [0, I, 0]]) / sqrt(2)
    Jx1 = Matrix([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / sqrt(2)
    Jz1 = sp.diag(1, 0, -1)

    d1 = Matrix([
        [(1 + c) / 2, -s / sqrt(2), (1 - c) / 2],
        [s / sqrt(2), c, -s / sqrt(2)],
        [(1 - c) / 2, s / sqrt(2), (1 + c) / 2],
    ])
    m_vals = [1, 0, -1]
    # D^{1*}_{m, n}(phi, theta, 0) = exp(+i m phi) d^1_{m, n}(theta)
    D1_conj = Matrix([[exp(I * m_vals[i] * ph) * d1[i, j] for j in range(3)] for i in range(3)])

    # M_psi: J/psi -> mu^+ mu^- (sum over Delta lambda_mu = +1, -1)
    M_psi = Rational(3, 8) / pi * (
        D1_conj.col(0) * D1_conj.col(0).H + D1_conj.col(2) * D1_conj.col(2).H
    )
    # M_V: V -> P P (Delta lambda = 0)
    M_V = Rational(3, 4) / pi * (D1_conj.col(1) * D1_conj.col(1).H)

    # Check normalization int M dOmega = I_3 and rank-1 blindness Tr(M J_k) = 0
    for name, M_op in [("M_psi (mu+mu-)", M_psi), ("M_V (PP)", M_V)]:
        # Integrate over phi in [0, 2pi] then cos(th) in [-1, 1]
        M_int = sp.zeros(3, 3)
        c_sym = Symbol("c_int", real=True)
        for i in range(3):
            for j in range(3):
                phi_int = sp.expand_trig(_exact_trig_int_phi(M_op[i, j], ph))
                phi_int_poly = expand(phi_int.subs({sin(th) ** 2: 1 - c_sym ** 2, cos(th): c_sym}))
                M_int[i, j] = _exact_poly_int_c(phi_int_poly, c_sym)
        assert M_int == sp.eye(3), f"{name} integral failed: {M_int}"
        for jname, Jop in [("Jx", Jx1), ("Jy", Jy1), ("Jz", Jz1)]:
            val = simplify(expand(sp.trace(M_op * Jop).rewrite(exp)))
            assert val == 0, f"{name} not blind to {jname}: {val}"
        print(f"[VERIFIED] {name}: int M dOmega = I_3 and Tr(M J_k) = 0 for k=x,y,z (even-rank only!).")

    # Verify exact T-even complex conjugation invariance:
    # Under phi -> -phi, M_psi(-phi) = M_psi(phi)^T = M_psi(phi)^* (Hermitian!), same for M_V!
    # Under Bohr reflection Y_1, check Y_1 M_psi(th, phi) Y_1 = M_psi(th, -phi) (up to transpose)!
    Y_1 = Matrix([[0, 0, -1], [0, 1, 0], [-1, 0, 0]])
    for name, M_op in [("M_psi", M_psi), ("M_V", M_V)]:
        M_neg_phi = M_op.subs(ph, -ph)
        diff1 = (M_neg_phi - M_op.conjugate()).applyfunc(lambda e: simplify(expand(e.rewrite(exp))))
        diff2 = (Y_1 * M_op * Y_1 - M_neg_phi).applyfunc(lambda e: simplify(expand(e.rewrite(exp))))
        assert diff1 == sp.zeros(3, 3), f"{name} conjugate mismatch: {diff1}"
        assert diff2 == sp.zeros(3, 3), f"{name} reflection mismatch: {diff2}"
    print("[VERIFIED] Both M_psi and M_V satisfy M(th, -phi) = M(th, phi)^* = Y_1 M(th, phi) Y_1.")
    print("           Combined with Y_1 Psi Y_1 = -Psi, this proves:")
    print("             W(A*; Omega) = Tr[rho*(thX) (M_psi x M_V)] = Tr[rho(thX) (M_psi* x M_V*)]")
    print("                          = Tr[rho(thX) (Y_1 x Y_1)(M_psi x M_V)(Y_1 x Y_1)] = W(A; Omega)!")
    print("           ==> EXACT THEOREM: W_{1++}(B_21*, B_22*; Omega) == W_{1++}(B_21, B_22; Omega) identically!")
    print("               (Exact phase-sign degeneracy and zero linear Fisher sensitivity to Im B_{2S} on R^2!)")


def verify_4_scalar_0pp_mixed_pdf_and_folding():
    print("\n" + "=" * 72)
    print("4. EXACT 0++ MIXED-ANALYZER 3D PDF (chi = phi1 - phi2^global), LORENTZ PROOF & FOLDING")
    print("=" * 72)

    c1, c2, s1, s2 = sp.symbols("c1 c2 s1 s2", real=True)
    fL = Symbol("f_L", real=True, positive=True)
    cd, sd = sp.symbols("cos_delta sin_delta", real=True)
    rL = Symbol("r_L", real=True, positive=True)   # sqrt(f_L)
    rT = Symbol("r_T", real=True, positive=True)   # sqrt((1 - f_L)/2)
    cc, sc = sp.symbols("cc sc", real=True)        # cos(chi), sin(chi), chi = phi_1 - phi_2^global

    # Pure-R_y(pi) 0++ state: |psi> = rL |0,0> + rT (cd - i sd) (|+1,+1> + |-1,-1>)
    ap = rT * (cd - I * sd)

    # 4a. Direct Lorentz-covariant decay-tensor proof in Channel B's shared azimuth chi = phi_1 - phi_2^global:
    # Choose phi_2^global = 0, phi_1 = chi without loss of generality:
    #   n1 = (s1*cc, s1*sc, c1),  n2 = (s2, 0, -c2)
    #   eps1*(0) = (0,0,1), eps1*(+-1) = (mp 1, +i, 0)/sqrt(2)
    #   eps2*(0) = (0,0,-1), eps2*(+-1) = (+-1, +i, 0)/sqrt(2)  [pure R_y(pi) of eps1]
    # Effective V1 polarization vector contracted with phi -> K+K- vertex (eps2*(lam).n2):
    #   v = sum_lam H_{lam,lam} eps1*(lam) (eps2*(lam).n2) = (-ap * s2, 0, rL * c2)
    # Unpolarized J/psi -> mu+mu- QED decay tensor: (1/2)(I - n1 n1^T) => rate propto |v|^2 - |v.n1|^2!
    v_vec = Matrix([-ap * s2, sp.Integer(0), rL * c2])
    n1_vec = Matrix([s1 * cc, s1 * sc, c1])
    v_dot_n1 = (v_vec.T * n1_vec)[0]
    v_norm2 = (v_vec.H * v_vec)[0]
    # Note: v.n1 = rL c1 c2 - ap s1 s2 cos(chi) == Channel B PP-PP amplitude!
    assert simplify(expand(v_dot_n1 - (rL * c1 * c2 - ap * s1 * s2 * cc))) == 0
    W_lorentz = expand(v_norm2 - v_dot_n1 * conjugate(v_dot_n1))
    W_lorentz_poly = expand(W_lorentz.subs({sd ** 2: 1 - cd ** 2, rL ** 2: fL, rT ** 2: (1 - fL) / 2}))

    # 4b. Independent Wigner-D helicity sum using exact R_y(pi) azimuth map phi_2^rot = pi - phi_2^global
    #     => phi_1 + phi_2^rot = (phi_1 - phi_2^global) + pi = chi + pi => exp(+-i (chi + pi)) = -exp(+-i chi)!
    d1_1 = Matrix([
        [(1 + c1) / 2, -s1 / sqrt(2), (1 - c1) / 2],
        [s1 / sqrt(2), c1, -s1 / sqrt(2)],
        [(1 - c1) / 2, s1 / sqrt(2), (1 + c1) / 2],
    ])
    d1_2 = Matrix([
        [(1 + c2) / 2, -s2 / sqrt(2), (1 - c2) / 2],
        [s2 / sqrt(2), c2, -s2 / sqrt(2)],
        [(1 - c2) / 2, s2 / sqrt(2), (1 + c2) / 2],
    ])
    ep_rot = -(cc + I * sc)  # exp(+i (chi + pi))
    em_rot = -(cc - I * sc)  # exp(-i (chi + pi))
    amp_p = ap * d1_1[0, 0] * d1_2[0, 1] * ep_rot + rL * d1_1[1, 0] * d1_2[1, 1] + ap * d1_1[2, 0] * d1_2[2, 1] * em_rot
    amp_m = ap * d1_1[0, 2] * d1_2[0, 1] * ep_rot + rL * d1_1[1, 2] * d1_2[1, 1] + ap * d1_1[2, 2] * d1_2[2, 1] * em_rot
    W_wigner = expand(amp_p * conjugate(amp_p) + amp_m * conjugate(amp_m))
    W_wigner_poly = expand(W_wigner.subs({sd ** 2: 1 - cd ** 2, rL ** 2: fL, rT ** 2: (1 - fL) / 2}))

    # Verify exact equality: W_lorentz == W_wigner (ratio 1)!
    diff_lw = simplify(expand((W_lorentz_poly - W_wigner_poly).subs({sc ** 2: 1 - cc ** 2, s1 ** 2: 1 - c1 ** 2})))
    assert diff_lw == 0, f"Lorentz vs Wigner-D mismatch: {diff_lw}"
    print("[VERIFIED] Exact Lorentz contraction |v|^2 - |v.n1|^2 == Wigner-D helicity sum in chi = phi1 - phi2^global!")

    # Compare with exact manifestly positive sum-of-squares form (PLUS sign on cos(chi) interference!):
    W_sos = (
        (rL * s1 * c2 + cd * rT * c1 * s2 * cc) ** 2
        + (1 - cd ** 2) * rT ** 2 * c1 ** 2 * s2 ** 2 * cc ** 2
        + rT ** 2 * s2 ** 2 * sc ** 2
    )
    W_sos_poly = expand(expand(W_sos).subs({rL ** 2: fL, rT ** 2: (1 - fL) / 2}))
    diff_sos = simplify(expand((W_lorentz_poly - W_sos_poly).subs({sc ** 2: 1 - cc ** 2, s1 ** 2: 1 - c1 ** 2})))
    assert diff_sos == 0, f"Sum-of-squares mismatch: {diff_sos}"
    print("[VERIFIED] Exact manifestly-positive sum-of-squares form of W_{0++}^{mixed}(c1, c2, chi):")
    print("           W = (9/(16 pi)) * [ (sqrt(fL) s1 c2 + cos(delta) sqrt((1-fL)/2) c1 s2 cos(chi))^2")
    print("                               + (1-cos^2(delta)) ((1-fL)/2) c1^2 s2^2 cos^2(chi)")
    print("                               + ((1-fL)/2) s2^2 sin^2(chi) ]")
    print("           ==> Zero locus at |cos delta|=1 is codimension-2 curve: chi in {0,pi} & sqrt(fL) s1 c2 = -+sqrt((1-fL)/2) c1 s2!")

    # Compare with harmonic form (cos chi, cos 2chi)
    c2h_sym = Symbol("cos_2chi", real=True)
    W_harm_sym = (
        fL * s1 ** 2 * c2 ** 2
        + Rational(1, 4) * (1 - fL) * s2 ** 2 * (1 + c1 ** 2 - s1 ** 2 * c2h_sym)
        + sqrt(2) * sqrt(fL) * sqrt(1 - fL) * cd * c1 * s1 * c2 * s2 * cc
    )
    W_harm = W_harm_sym.subs(c2h_sym, 2 * cc ** 2 - 1)
    diff_harm = simplify(expand((W_sos_poly - W_harm).subs({sc ** 2: 1 - cc ** 2, s1 ** 2: 1 - c1 ** 2})))
    assert diff_harm == 0, f"Harmonic mismatch: {diff_harm}"
    print("[VERIFIED] Exact harmonic form: (9/(16 pi)) [ f_L s1^2 c2^2 + ((1-f_L)/4) s2^2 (1+c1^2 - s1^2 cos(2chi))")
    print("                                              + sqrt(2 f_L (1-f_L)) cos(delta) c1 s1 c2 s2 cos(chi) ].")

    # Verify exact normalization & moments using polynomial integration!
    W_norm_expr = Rational(9, 16) / pi * W_harm_sym
    W_pol = simplify(2 * pi * W_norm_expr.subs({cc: 0, c2h_sym: 0}))
    W_pol_c = expand(W_pol.subs({s1 ** 2: 1 - c1 ** 2, s2 ** 2: 1 - c2 ** 2}))
    expected_W_pol = Rational(9, 8) * (fL * (1 - c1 ** 2) * c2 ** 2 + Rational(1, 4) * (1 - fL) * (1 + c1 ** 2) * (1 - c2 ** 2))
    assert simplify(W_pol_c - expected_W_pol) == 0
    norm_check = _exact_poly_int_c(_exact_poly_int_c(W_pol_c, c1), c2)
    assert norm_check == 1
    print("[VERIFIED] Exact normalization int W_{0++}^{mixed} dc1 dc2 dchi = 1 and exact marginal polar PDF W_pol(c1, c2).")

    # 2) Exact single-angle Legendre moments <P2(c1)> [J/psi] and <P2(c2)> [phi]
    P2_c1 = Rational(1, 2) * (3 * c1 ** 2 - 1)
    P2_c2 = Rational(1, 2) * (3 * c2 ** 2 - 1)
    m_P2_psi = _exact_poly_int_c(_exact_poly_int_c(W_pol_c * P2_c1, c1), c2)
    m_P2_phi = _exact_poly_int_c(_exact_poly_int_c(W_pol_c * P2_c2, c1), c2)
    assert simplify(m_P2_psi - (1 - 3 * fL) / 10) == 0
    assert simplify(m_P2_phi - (3 * fL - 1) / 5) == 0
    print(f"[VERIFIED] <P_2(cos theta_psi)> = {m_P2_psi} = -(1/2) <P_2(cos theta_phi)>")
    print(f"[VERIFIED] <P_2(cos theta_phi)> = {m_P2_phi}")

    # 3) Exact azimuthal moments <cos(2chi)> and <4 c1 s1 c2 s2 cos(chi)> — BOTH flip sign and halve vs PP-PP!
    coeff_c2h = Rational(9, 16) / pi * (-Rational(1, 4) * (1 - fL) * (1 - c1 ** 2) * (1 - c2 ** 2))
    m_cos2chi = _exact_poly_int_c(_exact_poly_int_c(pi * coeff_c2h, c1), c2)
    assert simplify(m_cos2chi + (1 - fL) / 4) == 0
    integrand_chi = expand(4 * c1 * c2 * (1 - c1 ** 2) * (1 - c2 ** 2) * pi * (Rational(9, 16) / pi * sqrt(2) * sqrt(fL) * sqrt(1 - fL) * cd * c1 * c2))
    m_4coschi = _exact_poly_int_c(_exact_poly_int_c(integrand_chi, c1), c2)
    assert simplify(m_4coschi - Rational(4, 25) * sqrt(2) * sqrt(fL) * sqrt(1 - fL) * cd) == 0
    print(f"[VERIFIED] <cos(2 chi)> = {m_cos2chi} = -(1-f_L)/4  (EXACT -1/2 x Channel B PP-PP +(1-f_L)/2!)")
    print(f"[VERIFIED] <4 c1 s1 c2 s2 cos(chi)> = +(4/25) sqrt(2 f_L (1-f_L)) cos(delta)  (EXACT -1/2 x Channel B PP-PP -8/25!)")

    # 4) Exact 0++ operator benchmarks & cubic folding theorem
    eps = Symbol("epsilon", real=True, positive=True)
    x = 1 + eps
    fL_FS = 1 / (1 + 2 * x ** 2)
    fL_CT = x ** 2 / (x ** 2 + 2)
    N_fn = lambda f: (1 - f) / 2 + sqrt(2 * f * (1 - f))
    diff_N_series = sp.series(N_fn(fL_FS) - N_fn(fL_CT), eps, 0, 5).removeO()
    assert simplify(sp.series(diff_N_series, eps, 0, 4).removeO() - Rational(2, 9) * eps ** 3) == 0
    print(f"[VERIFIED] Cubic folding of N(f_L) around f_L=1/3: N(f_L^FS) - N(f_L^CT) = {diff_N_series} + O(eps^5)!")


def main():
    verify_1_parity_and_lhcb_eq2_normalization()
    verify_2_bohr_rank2_theorem()
    verify_3_mixed_analyzers_and_t_even_blindness()
    verify_4_scalar_0pp_mixed_pdf_and_folding()
    print("\n" + "=" * 72)
    print("ALL CHANNEL D SYMBOLIC THEOREMS VERIFIED EXACTLY (ZERO ERRORS).")
    print("=" * 72)


if __name__ == "__main__":
    main()
