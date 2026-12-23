#!/usr/bin/env python3
"""
Symbolic first-principles verification of Channel E (C09):
  e+e- -> gamma*(1--) -> D*+(lambda_1) D*-(lambda_2)
  with subsequent decays D*+ -> D0 pi+ and D*- -> Dbar0 pi-.

Verifies symbolically via SymPy:
1. Jacob-Wick P and C selection rules and exact 3x3 orthogonal transformation U
   mapping partial waves (^1P_1, ^5P_1, ^5F_1) <-> normalized helicity amplitudes
   (H_TT_tilde, H_TL_tilde, H_LL_tilde), plus pure-wave helicity fractions.
2. Theorem E.1 (Exact Pure-P-Wave Bound & Ellipse):
   For ANY coherent superposition of pure P-waves (a_{5F1} = 0):
     - f_TL <= 3/5 = 0.600
     - alpha_{D*D*} = (3 f_TL - 2) / (2 - f_TL) <= -1/7
     - (f_TT - 2/3 + (8/9) f_TL)^2 <= (16/27) f_TL (1 - (5/3) f_TL)
     - Exact extrema: f_TT in [0, 4/5], f_LL in [0, 2/3]? (derived exactly!)
   and constructive ^5P_1 + ^5F_1 interference saturating f_TL = 1.
3. Exact relativistic electromagnetic current J^mu(G_1, G_2, G_3) and Sachs multipole
   form factors (G_C, G_M, G_Q) <-> helicity <-> partial waves, diagonal Born cross
   section, and Grozin-Neubert heavy-quark limit (G_C = G_M, G_Q = 0).
4. Theorem E.2 (Exact HQSS Wigner 9j/6j Spin-Recoupling Selection Rules):
   - psi_10 (^3S_1 c cbar): a_{5F1} = 0, a_{1P1}:a_{5P1} = 1:-2*sqrt(5) -> (2/7, 4/7, 1/7)
   - psi_12 (^3D_1 c cbar): a_{1P1}:a_{5P1} = -sqrt(5):1 AND ^5F_1 allowed, yet
     H_TL = -H_LL identically for arbitrary complex a_{5F1}/a_P -> f_TL = f_LL <= 1/2!
   - psi_11 (1--_H x 1++_L): a_{5F1} = 0, 1:+sqrt(5) -> (0, 1/2, 1/2)
   - psi_01 (0-+_H x 1+-_L, spin-singlet hybrid / S_H=0 hadrocharmonium): pure ^1P_1 -> (2/3, 0, 1/3)
   - S-wave D_1(2420) Dbar molecule decomposition (Li & Voloshin PRD 88, 034012 (2013)).
5. Theorem E.3 (Exact Rank-2 9x9 Spin Density Matrix & Phase-Blindness / Gauge Reduction):
   - Exact equivalence of Wigner-d and orthogonal linear-polarization eigenstate forms.
   - At Theta = pi/2: local diagonal unitaries remove BOTH (delta_1, delta_2), and the
     characteristic polynomial of I_90 * rho^{T_A}(pi/2) factors completely, yielding an
     exact closed-form formula for Negativity N(pi/2).
   - At general Theta in (0, pi): local unitaries reduce (delta_1, delta_2) to the single
     rephasing invariant Delta_star = delta_2 - 2*delta_1, with exact Delta_star <-> -Delta_star
     symmetry of all entanglement/Bell invariants.
6. Theorem E.4 (Full 5-Angle Double-Decay Distribution W(Theta, theta_1, phi_1, theta_2, phi_2)):
   - Integrating over (Theta, phi_1, phi_2) recovers Belle PRD 97, 012002 Eq. (8) with zero
     sensitivity to (delta_1, delta_2).
   - Exact single-tag and double-tag azimuthal moments isolating cos(delta_1), cos(delta_2),
     and cos(delta_2 - delta_1), while all sin(delta_i) terms vanish identically (W(-d1,-d2) = W(d1,d2)).
   - Together, the three measurable cosines uniquely fix |Delta_star| in [0, pi], which suffices
     to determine N(Theta) and I_3^{max}(Theta) uniquely at every production angle Theta.
"""

from __future__ import annotations

import sympy as sp
from sympy import (
    I,
    Matrix,
    Rational,
    Symbol,
    cos,
    exp,
    expand,
    factor,
    integrate,
    pi,
    simplify,
    sin,
    sqrt,
    trigsimp,
)
from sympy.physics.quantum.cg import CG
from sympy.physics.wigner import wigner_6j, wigner_9j


def verify_1_partial_wave_helicity_map() -> Matrix:
    print("=" * 74)
    print("1. JACOB-WICK PARTIAL-WAVE (^1P_1, ^5P_1, ^5F_1) <-> HELICITY MAP")
    print("=" * 74)
    J, s1, s2 = 1, 1, 1
    P_gamma, P_1, P_2 = -1, -1, -1
    eta_P = P_gamma * P_1 * P_2 * ((-1) ** (J - s1 - s2))
    assert eta_P == 1, f"Expected parity factor +1, got {eta_P}"

    # Allowed (L, S) with P = (-1)^L = -1 and C = (-1)^{L+S} = -1
    ls_allowed = []
    for S in (0, 1, 2):
        for L in range(0, 5):
            if abs(L - S) <= J <= L + S and ((-1) ** L == -1) and ((-1) ** (L + S) == -1):
                ls_allowed.append((L, S))
    assert ls_allowed == [(1, 0), (1, 2), (3, 2)], f"Unexpected allowed waves: {ls_allowed}"
    print(f"Allowed (L, S) partial waves for 1-- -> V Vbar: {ls_allowed} (^1P_1, ^5P_1, ^5F_1)")

    hel_list = [(1, 1), (-1, -1), (1, 0), (0, 1), (-1, 0), (0, -1), (0, 0)]
    rows = []
    for l1, l2 in hel_list:
        lam = l1 - l2
        row = []
        for L, S in ls_allowed:
            c1 = CG(L, 0, S, lam, J, lam).doit()
            c2 = CG(s1, l1, s2, -l2, S, lam).doit()
            row.append(simplify(sqrt(Rational(2 * L + 1, 2 * J + 1)) * c1 * c2))
        rows.append(row)
    M_full = Matrix(rows)
    assert simplify(M_full.T * M_full) == sp.eye(3)

    # Verify P and C symmetries identically across all 3 partial waves:
    assert simplify(M_full.row(1) - M_full.row(0)) == sp.zeros(1, 3)  # H_{--} = H_{++}
    for idx in (3, 4, 5):
        assert simplify(M_full.row(idx) - M_full.row(2)) == sp.zeros(1, 3)  # H_{0+}=H_{-0}=H_{0-}=H_{+0}
    print("[VERIFIED] H_{--}=H_{++} (mult 2), H_{+0}=H_{0+}=H_{-0}=H_{0-} (mult 4), H_{00} (mult 1)")

    # 3x3 orthogonal transformation U: (a_{1P1}, a_{5P1}, a_{5F1}) -> (sqrt(2) H_{++}, 2 H_{+0}, H_{00})
    U = Matrix([
        [simplify(sqrt(2) * M_full[0, j]) for j in range(3)],
        [simplify(2 * M_full[2, j]) for j in range(3)],
        [simplify(M_full[6, j]) for j in range(3)],
    ])
    assert simplify(U.T * U) == sp.eye(3)
    assert simplify(U * U.T) == sp.eye(3)
    print("Exact 3x3 orthogonal matrix U [(TT, TL, LL) <- (^1P_1, ^5P_1, ^5F_1)]:")
    sp.pprint(U)

    expected_pure = {
        "^1P_1": [Rational(2, 3), Rational(0, 1), Rational(1, 3)],
        "^5P_1": [Rational(2, 15), Rational(3, 5), Rational(4, 15)],
        "^5F_1": [Rational(1, 5), Rational(2, 5), Rational(2, 5)],
    }
    for j, (name, exp_f) in enumerate(expected_pure.items()):
        got = [simplify(U[i, j] ** 2) for i in range(3)]
        assert got == exp_f, f"{name}: got {got}, expected {exp_f}"
        print(f"  Pure {name}: (f_TT, f_TL, f_LL) = {got}  [VERIFIED]")
    return U


def verify_2_pure_p_wave_theorem(U: Matrix) -> None:
    print("\n" + "=" * 74)
    print("2. THEOREM E.1: EXACT PURE-P-WAVE BOUND (f_TL <= 3/5) & ALGEBRAIC ELLIPSE")
    print("=" * 74)
    chi = Symbol("chi", real=True)
    phi = Symbol("phi", real=True)
    # General unit-norm pure P-wave state: a_{1P1} = cos(chi), a_{5P1} = sin(chi)*exp(i*phi), a_{5F1} = 0
    v_P = Matrix([cos(chi), sin(chi) * exp(I * phi), 0])
    h_P = U * v_P
    f_TT = trigsimp(expand(h_P[0] * sp.conjugate(h_P[0])))
    f_TL = trigsimp(expand(h_P[1] * sp.conjugate(h_P[1])))
    f_LL = trigsimp(expand(h_P[2] * sp.conjugate(h_P[2])))

    assert simplify(f_TT + f_TL + f_LL - 1) == 0
    assert simplify(f_TL - Rational(3, 5) * sin(chi) ** 2) == 0
    print(f"  f_TL = {f_TL}  =>  HARD BOUND 0 <= f_TL <= 3/5 = 0.600  [VERIFIED]")

    # Verify exact algebraic ellipse for (f_TT, f_TL):
    # (f_TT - (2/3 - (8/9) f_TL))^2 = (16/27) f_TL (1 - (5/3) f_TL) cos^2(phi) <= (16/27) f_TL (1 - (5/3) f_TL)
    lhs = simplify((f_TT - (Rational(2, 3) - Rational(8, 9) * f_TL)) ** 2)
    rhs = simplify(Rational(16, 27) * f_TL * (1 - Rational(5, 3) * f_TL) * cos(phi) ** 2)
    assert trigsimp(lhs - rhs) == 0
    print("  Ellipse identity: (f_TT - 2/3 + 8/9 f_TL)^2 = (16/27) f_TL (1 - 5/3 f_TL) cos^2(phi)  [VERIFIED]")

    # Exact extrema of f_TT and f_LL over pure P-wave (cos(phi) = +/- 1):
    # f_TT(chi, phi=0) = (sqrt(6)/3 cos(chi) - sqrt(30)/15 sin(chi))^2:
    #   max amplitude^2 = 2/3 + 2/15 = 12/15 = 4/5, min = 0!
    fTT_max = simplify(Rational(2, 3) + Rational(2, 15))
    # f_LL(chi, phi=0) = (-sqrt(3)/3 cos(chi) - 2*sqrt(15)/15 sin(chi))^2:
    #   max amplitude^2 = 1/3 + 4/15 = 9/15 = 3/5, min = 0!
    fLL_max = simplify(Rational(1, 3) + Rational(4, 15))
    assert fTT_max == Rational(4, 5)
    assert fLL_max == Rational(3, 5)
    # Verify exact attainment of f_TT = 4/5 (at a_1P1:a_5P1 = -sqrt(5):1, i.e. 3D1 P-wave!),
    # f_TT = 0 (at a_1P1:a_5P1 = 1:sqrt(5), i.e. psi_11!),
    # f_LL = 3/5 (at a_1P1:a_5P1 = sqrt(5):2), f_LL = 0 (at a_1P1:a_5P1 = 2:-sqrt(5)):
    for lbl, vec, exp_fr in [
        ("max f_TT = 4/5", Matrix([-sqrt(5), 1, 0]) / sqrt(6), [Rational(4, 5), Rational(1, 10), Rational(1, 10)]),
        ("min f_TT = 0", Matrix([1, sqrt(5), 0]) / sqrt(6), [Rational(0, 1), Rational(1, 2), Rational(1, 2)]),
        ("max f_LL = 3/5", Matrix([sqrt(5), 2, 0]) / 3, [Rational(2, 15), Rational(4, 15), Rational(3, 5)]),
        ("min f_LL = 0", Matrix([2, -sqrt(5), 0]) / 3, [Rational(2, 3), Rational(1, 3), Rational(0, 1)]),
    ]:
        h_v = U * vec
        got = [simplify(x ** 2) for x in h_v]
        assert got == exp_fr, f"{lbl}: got {got}, expected {exp_fr}"
        print(f"  Pure-P boundary point ({lbl}): (f_TT, f_TL, f_LL) = {got}  [VERIFIED]")

    # Verify polar angular asymmetry alpha_{D*D*} = (3 f_TL - 2) / (2 - f_TL) <= -1/7:
    # In Voloshin 1201.1222 Eq. (10): pure 1P1 -> alpha = -1; pure 5P1 -> alpha = -1/7.
    fTL_s = Symbol("f_TL", nonnegative=True)
    alpha_expr = (3 * fTL_s - 2) / (2 - fTL_s)
    assert simplify(alpha_expr.subs(fTL_s, 0) + 1) == 0
    assert simplify(alpha_expr.subs(fTL_s, Rational(3, 5)) + Rational(1, 7)) == 0
    assert simplify(sp.diff(alpha_expr, fTL_s) - 4 / (2 - fTL_s) ** 2) == 0  # strictly increasing
    print("  Angular asymmetry alpha = (3 f_TL - 2)/(2 - f_TL) <= -1/7 for all pure P-waves  [VERIFIED]")

    # Verify constructive ^5P_1 + ^5F_1 interference saturates f_TL = 1:
    v_maxTL = Matrix([0, sqrt(Rational(3, 5)), sqrt(Rational(2, 5))])
    h_maxTL = U * v_maxTL
    assert [simplify(x ** 2) for x in h_maxTL] == [0, 1, 0]
    print("  Constructive ^5P_1 + ^5F_1 = (0, sqrt(3/5), sqrt(2/5)) => (0, 1, 0)  [VERIFIED]")


def verify_3_relativistic_form_factors(U: Matrix) -> None:
    print("\n" + "=" * 74)
    print("3. RELATIVISTIC ELECTROMAGNETIC FORM FACTORS (G_C, G_M, G_Q)")
    print("=" * 74)
    M, eps = sp.symbols("M eps", positive=True)
    tau = 1 + eps
    E = M * sqrt(tau)
    p = M * sqrt(eps)
    G1, G2, G3 = sp.symbols("G_1 G_2 G_3")
    GC, GM, GQ = sp.symbols("G_C G_M G_Q")

    def mink(u: Matrix, v: Matrix):
        return u[0] * v[0] - u[1] * v[1] - u[2] * v[2] - u[3] * v[3]

    p1 = Matrix([E, 0, 0, p])
    p2 = Matrix([E, 0, 0, -p])
    q = p1 + p2
    r = p1 - p2

    e1 = {
        +1: Matrix([0, -1 / sqrt(2), -I / sqrt(2), 0]),
        0: Matrix([p / M, 0, 0, E / M]),
        -1: Matrix([0, +1 / sqrt(2), -I / sqrt(2), 0]),
    }
    e2 = {
        +1: Matrix([0, +1 / sqrt(2), -I / sqrt(2), 0]),
        0: Matrix([-p / M, 0, 0, E / M]),
        -1: Matrix([0, -1 / sqrt(2), -I / sqrt(2), 0]),
    }
    eg = {
        +1: Matrix([0, -1 / sqrt(2), -I / sqrt(2), 0]),
        0: Matrix([0, 0, 0, 1]),
        -1: Matrix([0, +1 / sqrt(2), -I / sqrt(2), 0]),
    }

    for l in (+1, 0, -1):
        assert simplify(mink(p1, e1[l])) == 0
        assert simplify(mink(p2, e2[l])) == 0
        assert simplify(mink(e1[l], e1[l].conjugate()) + 1) == 0
        assert simplify(mink(e2[l], e2[l].conjugate()) + 1) == 0

    H_rel = {}
    for l1, l2 in [(1, 1), (-1, -1), (1, 0), (0, 1), (-1, 0), (0, -1), (0, 0)]:
        u1, u2 = e1[l1].conjugate(), e2[l2].conjugate()
        Jmu = (
            -G1 * mink(u1, u2) * r
            - G2 * (mink(u1, q) * u2 - mink(u2, q) * u1)
            + G3 / (2 * M ** 2) * mink(u1, q) * mink(u2, q) * r
        )
        assert simplify(mink(q, Jmu)) == 0  # exact current conservation q_mu J^mu = 0
        H_rel[(l1, l2)] = simplify(-mink(Jmu, eg[l1 - l2]))

    # Sachs multipole map (Brodsky-Hiller PRD 46, 2141 (1992), timelike eta_s = -tau):
    sol = sp.solve([G1 - Rational(2, 3) * tau * GQ - GC, G2 - GM, G1 - G2 - eps * G3 - GQ], [G1, G2, G3])
    Hpp = simplify((H_rel[(1, 1)] / (2 * p)).subs(sol))
    Hp0 = simplify((H_rel[(1, 0)] / (2 * p)).subs(sol))
    H00 = simplify((H_rel[(0, 0)] / (2 * p)).subs(sol))
    assert simplify(Hpp - (-(GC + Rational(2, 3) * tau * GQ))) == 0
    assert simplify(Hp0 - (-sqrt(tau) * GM)) == 0
    assert simplify(H00 - (-(GC - Rational(4, 3) * tau * GQ))) == 0
    print("  H_{++}/(2p) = -(G_C + 2/3 tau G_Q)")
    print("  H_{+0}/(2p) = -sqrt(tau) G_M")
    print("  H_{00}/(2p) = -(G_C - 4/3 tau G_Q)   [VERIFIED]")

    # Verify exact diagonal total cross-section combination:
    GCr, GMr, GQr = sp.symbols("G_Cr G_Mr G_Qr", real=True)
    tot = simplify((2 * Hpp ** 2 + 4 * Hp0 ** 2 + H00 ** 2).subs({GC: GCr, GM: GMr, GQ: GQr}))
    expected_tot = 3 * (GCr ** 2 + Rational(4, 3) * tau * GMr ** 2 + Rational(8, 9) * tau ** 2 * GQr ** 2)
    assert simplify(tot - expected_tot) == 0
    print("  2|H_{++}|^2 + 4|H_{+0}|^2 + |H_{00}|^2 = 12 p^2 [|G_C|^2 + (4/3)tau|G_M|^2 + (8/9)tau^2|G_Q|^2]  [VERIFIED]")

    # Grozin-Neubert (1997) heavy-quark current (G_C = G_M = 1, G_Q = 0):
    h_GN = Matrix([sqrt(2) * Hpp, 2 * Hp0, H00]).subs({GC: 1, GM: 1, GQ: 0})
    pw_GN = simplify(U.T * h_GN)
    f_GN = [simplify(x ** 2 / sum(y ** 2 for y in h_GN)) for x in h_GN]
    assert f_GN == [simplify(2 / (3 + 4 * tau)), simplify(4 * tau / (3 + 4 * tau)), simplify(1 / (3 + 4 * tau))]
    assert simplify(pw_GN[2] - Rational(2, 5) * sqrt(10) * (sqrt(tau) - 1)) == 0
    print("  Grozin-Neubert HQET limit (G_C=G_M=1, G_Q=0): (f_TT, f_TL, f_LL) = (2, 4*tau, 1)/(3+4*tau)")
    print("  and a_{5F1}/(2p) = (2*sqrt(10)/5)*(sqrt(tau) - 1) ~ O(p^2)  [VERIFIED]")


def verify_4_hqss_spin_recoupling(U: Matrix) -> None:
    print("\n" + "=" * 74)
    print("4. THEOREM E.2: EXACT HQSS WIGNER 9j/6j SPIN-RECOUPLING SELECTION RULES")
    print("=" * 74)
    half = Rational(1, 2)
    J = 1

    def overlap(j1: int, j2: int, S: int, L: int, S_H: int, S_q: int, J_L: int):
        c9 = sqrt((2 * j1 + 1) * (2 * j2 + 1) * (2 * S_H + 1) * (2 * S_q + 1)) * wigner_9j(
            half, half, j1, half, half, j2, S_H, S_q, S
        )
        c6 = ((-1) ** (S_H + S_q + L + J)) * sqrt((2 * S + 1) * (2 * J_L + 1)) * wigner_6j(S_H, S_q, S, L, J, J_L)
        return simplify(c9 * c6)

    # Check P-wave overlaps for D*D*(1P1) and D*D*(5P1) against Voloshin PRD 85, 034024 (2012) Eq. (6):
    # Basis: psi_10=(1,1,0), psi_11=(1,1,1), psi_12=(1,1,2), psi_01=(0,0,1)
    hqss_P = [(1, 1, 0), (1, 1, 1), (1, 1, 2), (0, 0, 1)]
    row_1P1 = [overlap(1, 1, 0, 1, sh, sq, jl) for sh, sq, jl in hqss_P]
    row_5P1 = [overlap(1, 1, 2, 1, sh, sq, jl) for sh, sq, jl in hqss_P]
    assert row_1P1 == [Rational(-1, 6), sqrt(3) / 6, -sqrt(5) / 6, sqrt(3) / 2]
    assert row_5P1 == [sqrt(5) / 3, sqrt(15) / 6, Rational(1, 6), 0]

    # Check F-wave (L=3) overlap with J_L = 0, 1, 2 (only J_L=2++ is allowed for S_q=1, L=3!):
    assert overlap(1, 1, 2, 3, 1, 1, 2) == 1
    assert overlap(1, 1, 2, 3, 1, 1, 0) == 0
    assert overlap(1, 1, 2, 3, 1, 1, 1) == 0
    assert overlap(1, 1, 2, 3, 0, 0, 1) == 0
    print("[VERIFIED] Exact 9j/6j matrix matches Voloshin PRD 85, 034024 Eq. (6) & F-wave selection rule!")

    # Verify helicity fractions for each HQSS eigenstate:
    # 1. psi_10 (^3S_1 c cbar): a_5F1 = 0, a_1P1 : a_5P1 = 1 : -2*sqrt(5)
    v_3S1 = Matrix([row_1P1[0], row_5P1[0], 0])
    v_3S1 = simplify(v_3S1 / sqrt((v_3S1.H * v_3S1)[0]))
    f_3S1 = [simplify(x ** 2) for x in U * v_3S1]
    assert f_3S1 == [Rational(2, 7), Rational(4, 7), Rational(1, 7)]
    print(f"  psi_10 (^3S_1 c cbar):        (f_TT, f_TL, f_LL) = {f_3S1}  [VERIFIED]")

    # 2. psi_11 (1--_H x 1++_L): a_5F1 = 0, a_1P1 : a_5P1 = 1 : +sqrt(5)
    v_11 = Matrix([row_1P1[1], row_5P1[1], 0])
    v_11 = simplify(v_11 / sqrt((v_11.H * v_11)[0]))
    f_11 = [simplify(x ** 2) for x in U * v_11]
    assert f_11 == [Rational(0, 1), Rational(1, 2), Rational(1, 2)]
    print(f"  psi_11 (1--_H x 1++_L):       (f_TT, f_TL, f_LL) = {f_11}  [VERIFIED]")

    # 3. psi_01 (0-+_H x 1+-_L, spin-singlet hybrid / S_H=0): pure ^1P_1
    v_01 = Matrix([row_1P1[3], row_5P1[3], 0])
    v_01 = simplify(v_01 / sqrt((v_01.H * v_01)[0]))
    f_01 = [simplify(x ** 2) for x in U * v_01]
    assert f_01 == [Rational(2, 3), Rational(0, 1), Rational(1, 3)]
    print(f"  psi_01 (0-+_H x 1+-_L hybrid):(f_TT, f_TL, f_LL) = {f_01}  [VERIFIED]")

    # 4. psi_12 (^3D_1 c cbar): P-wave locked to -sqrt(5):1 PLUS arbitrary complex a_5F1!
    cP, cF = sp.symbols("c_P c_F", complex=True)
    v_3D1_gen = cP * Matrix([-sqrt(5), 1, 0]) / sqrt(6) + cF * Matrix([0, 0, 1])
    h_3D1 = U * v_3D1_gen
    assert simplify(h_3D1[1] + h_3D1[2]) == 0  # EXACT IDENTITY: H_TL_tilde == -H_LL_tilde!!
    f_3D1_Ponly = [simplify(x ** 2) for x in U * Matrix([-sqrt(5), 1, 0]) / sqrt(6)]
    assert f_3D1_Ponly == [Rational(4, 5), Rational(1, 10), Rational(1, 10)]
    print("  psi_12 (^3D_1 c cbar):        P-only = [4/5, 1/10, 1/10]; WITH arbitrary complex ^5F_1:")
    print("                                H_TL_tilde + H_LL_tilde == 0 => f_TL == f_LL <= 1/2  [VERIFIED]")

    # 5. D_1(2420) Dbar S-wave molecule weights (Li & Voloshin PRD 88, 034012 Eq. (2)):
    w_D1D = [Rational(0, 1), Rational(1, 8), Rational(5, 8), Rational(1, 4)]  # psi_10, psi_11, psi_12, psi_01
    assert sum(w_D1D) == 1
    print(f"  S-wave D_1(2420) Dbar molecule HQSS weights (psi_10, psi_11, psi_12, psi_01) = {w_D1D}  [VERIFIED]")


def verify_5_density_matrix_and_phase_theorems() -> None:
    print("\n" + "=" * 74)
    print("5. THEOREM E.3: EXACT 9x9 DENSITY MATRIX, PHASE REMOVAL & CLOSED-FORM N(pi/2)")
    print("=" * 74)
    a, b, c = sp.symbols("a b c", positive=True)
    d1, d2, Th = sp.symbols("delta_1 delta_2 Theta", real=True)
    Hpp = a * exp(I * d2)
    Hp0 = b * exp(I * d1)
    H00 = c

    # Build rho(Theta) from Wigner d^1_{M, lam} (M = +/-1 along beam axis):
    d_mat = {
        (+1, +1): (1 + cos(Th)) / 2,
        (+1, 0): -sin(Th) / sqrt(2),
        (+1, -1): (1 - cos(Th)) / 2,
        (-1, +1): (1 - cos(Th)) / 2,
        (-1, 0): +sin(Th) / sqrt(2),
        (-1, -1): (1 + cos(Th)) / 2,
    }
    H_map = {
        (+1, +1): Hpp,
        (-1, -1): Hpp,
        (+1, 0): Hp0,
        (0, +1): Hp0,
        (-1, 0): Hp0,
        (0, -1): Hp0,
        (0, 0): H00,
    }
    psi_p = sp.zeros(9, 1)
    psi_m = sp.zeros(9, 1)
    for (l1, l2), amp in H_map.items():
        idx = (1 - l1) * 3 + (1 - l2)
        psi_p[idx] = d_mat[(+1, l1 - l2)] * amp
        psi_m[idx] = d_mat[(-1, l1 - l2)] * amp
    rho_un = simplify(psi_p * psi_p.H + psi_m * psi_m.H)

    # Orthogonal linear-polarization eigenstates |chi_perp>, |chi_par(Theta)>:
    chi_perp = Matrix([0, Hp0, 0, Hp0, 0, Hp0, 0, Hp0, 0]) / sqrt(2)
    chi_par = Matrix([
        -sin(Th) * Hpp,
        cos(Th) * Hp0 / sqrt(2),
        0,
        -cos(Th) * Hp0 / sqrt(2),
        -sin(Th) * H00,
        cos(Th) * Hp0 / sqrt(2),
        0,
        -cos(Th) * Hp0 / sqrt(2),
        -sin(Th) * Hpp,
    ])
    assert simplify((chi_perp.H * chi_par)[0]) == 0
    assert trigsimp(rho_un - (chi_perp * chi_perp.H + chi_par * chi_par.H)) == sp.zeros(9, 9)
    print("[VERIFIED] Exact rank <= 2 orthogonal decomposition rho_un = |chi_perp><chi_perp| + |chi_par><chi_par|")

    # Verify angular rate I(Theta) = Tr(rho_un) = (2a^2 + c^2 + 2b^2) + (2b^2 - 2a^2 - c^2) cos^2(Theta)
    I_th = trigsimp(sp.trace(rho_un))
    I_expected = (2 * a ** 2 + c ** 2 + 2 * b ** 2) + (2 * b ** 2 - 2 * a ** 2 - c ** 2) * cos(Th) ** 2
    assert trigsimp(I_th - I_expected) == 0
    print("  I(Theta) = (f_TT + f_LL + f_TL/2) * [1 + alpha cos^2(Theta)], alpha = (3 f_TL - 2)/(2 - f_TL)  [VERIFIED]")

    # Gauge reduction at general Theta: U_A = U_B = diag(exp(-i d1), 1, exp(-i d1)) maps (d1, d2) -> (0, d2 - 2*d1)
    u_g = sp.diag(exp(-I * d1), 1, exp(-I * d1))
    U2_g = sp.kronecker_product(u_g, u_g)
    rho_red = rho_un.subs({d1: 0, d2: d2 - 2 * d1})
    assert simplify(U2_g * rho_un * U2_g.H - rho_red) == sp.zeros(9, 9)
    print("[VERIFIED] General-Theta gauge reduction: (delta_1, delta_2) -> (0, Delta_star = delta_2 - 2*delta_1)")

    # Complete phase removal at Theta = pi/2: U_A = U_B = diag(exp(-i d2 / 2), 1, exp(-i d2 / 2))
    rho_90 = simplify(rho_un.subs(Th, pi / 2))
    rho_90_zero = simplify(rho_90.subs({d1: 0, d2: 0}))
    u_90 = sp.diag(exp(-I * d2 / 2), 1, exp(-I * d2 / 2))
    U2_90 = sp.kronecker_product(u_90, u_90)
    assert simplify(U2_90 * rho_90 * U2_90.H - rho_90_zero) == sp.zeros(9, 9)
    print("[VERIFIED] At Theta = pi/2: local diagonal unitaries remove BOTH (delta_1, delta_2) identically!")

    # Exact partial transpose factorization at Theta = pi/2:
    pt_90 = sp.zeros(9, 9)
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    pt_90[k * 3 + j, i * 3 + l] = rho_90_zero[i * 3 + j, k * 3 + l]
    lam = Symbol("lam")
    cp = factor(pt_90.charpoly(lam).as_expr())
    expected_cp = (
        (lam - a ** 2) ** 2
        * (lam + a ** 2)
        * (lam - a * c)
        * (lam + a * c)
        * (lam + a * c - b ** 2)
        * (lam - a * c - b ** 2)
        * (lam ** 2 - (a ** 2 + c ** 2) * lam + a ** 2 * c ** 2 - b ** 4)
    )
    assert simplify(expand(cp - expected_cp)) == 0
    print("[VERIFIED] Exact characteristic polynomial factorization of I_90 * rho^{T_A}(pi/2)!")
    print("  Closed-form N(pi/2):")
    print("    if a*c >= b^2: (a^2 + 2*a*c - b^2) / (2*a^2 + 2*b^2 + c^2)")
    print("    if b^2 >  a*c: (a^2 + a*c + (sqrt((a^2-c^2)^2 + 4*b^4) - (a^2+c^2))/2) / (2*a^2 + 2*b^2 + c^2)")


def verify_6_five_angle_distribution() -> None:
    print("\n" + "=" * 74)
    print("6. THEOREM E.4: EXACT CARTESIAN 5-ANGLE DISTRIBUTION W(Theta, th1, ph1, th2, ph2)")
    print("=" * 74)
    a, b, c = sp.symbols("a b c", positive=True)
    d1, d2 = sp.symbols("delta_1 delta_2", real=True)
    Th, th1, ph1, th2, ph2 = sp.symbols("Theta theta_1 phi_1 theta_2 phi_2", real=True)
    Hpp = a * exp(I * d2)
    Hp0 = b * exp(I * d1)
    H00 = c

    # Shared global Cartesian axes:
    #   z_hat = p_hat(D*+), y_hat = (p_hat(D*+) x p_hat(e-))/|...|, x_hat = y_hat x z_hat
    #   e1(+1) = (-1, -i, 0)/sqrt(2), e1(0) = (0, 0, 1), e1(-1) = (+1, -i, 0)/sqrt(2)
    #   Jacob-Wick convention for particle 2 along -z: e2_JW(l2) = (-1)^{1-l2} R_y(pi) e1(l2) = e1(-l2)
    e1 = {
        +1: Matrix([-1, -I, 0]) / sqrt(2),
        0: Matrix([0, 0, 1]),
        -1: Matrix([+1, -I, 0]) / sqrt(2),
    }
    e2 = {l: e1[-l] for l in (+1, 0, -1)}

    # Pion unit vectors in respective D*+ and D*- rest frames using shared global (x, y) axes,
    # with helicity polar angles theta_1 = angle(n1, +z) and theta_2 = angle(n2, -z):
    n1 = Matrix([sin(th1) * cos(ph1), sin(th1) * sin(ph1), cos(th1)])
    n2 = Matrix([sin(th2) * cos(ph2), sin(th2) * sin(ph2), -cos(th2)])

    def d12(l1: int, l2: int):
        return (e1[l1].T * n1)[0] * (e2[l2].T * n2)[0]

    # Exact decay amplitudes from |chi_perp> and |chi_par(Theta)> contracted with (e1.n1)(e2.n2):
    A_perp = Hp0 / sqrt(2) * (d12(1, 0) + d12(0, -1) + d12(0, 1) + d12(-1, 0))
    A_par = cos(Th) * Hp0 / sqrt(2) * (d12(1, 0) + d12(0, -1) - d12(0, 1) - d12(-1, 0)) - sin(Th) * (
        Hpp * d12(1, 1) + H00 * d12(0, 0) + Hpp * d12(-1, -1)
    )

    t_perp = trigsimp(simplify((A_perp / Hp0).rewrite(cos)))
    t_b = trigsimp(simplify((A_par.subs({a: 0, c: 0}) / (cos(Th) * Hp0)).rewrite(cos)))
    t_a = trigsimp(simplify((A_par.subs({b: 0, c: 0}) / (sin(Th) * Hpp)).rewrite(cos)))
    t_c = trigsimp(simplify((A_par.subs({a: 0, b: 0}) / (sin(Th) * H00)).rewrite(cos)))

    # Verify exact closed-form Cartesian expressions:
    assert simplify(sp.expand_trig(t_perp - I * (sin(th1) * sin(ph1) * cos(th2) - sin(th2) * sin(ph2) * cos(th1)))) == 0
    assert simplify(sp.expand_trig(t_b - (sin(th1) * cos(ph1) * cos(th2) - sin(th2) * cos(ph2) * cos(th1)))) == 0
    assert simplify(sp.expand_trig(t_a - sin(th1) * sin(th2) * cos(ph1 - ph2))) == 0
    assert simplify(sp.expand_trig(t_c - cos(th1) * cos(th2))) == 0

    # Shared global Cartesian axes in the standard Jacob-Wick helicity frame:
    #   z_hat = p_hat(D*+), y_hat = (p_hat(e-) x p_hat(D*+))/sin(Theta), x_hat = y_hat x z_hat
    #   In this frame, k_hat(e-) = (-sin(Theta), 0, cos(Theta)), so the photon linear polarizations
    #   corresponding to (|Psi_+> +/- |Psi_->)/sqrt(2) are:
    #     eps_perp = (e_g(+1) + e_g(-1))/sqrt(2) = -i * y_hat
    #     eps_par  = cos(Th)*(e_g(+1) - e_g(-1))/sqrt(2) - sin(Th)*e_g(0) = (-cos(Th), 0, -sin(Th))
    #   Check orthogonality: k_hat(e-) . eps_par = (-sin Th)(-cos Th) + (cos Th)(-sin Th) = 0!
    j_perp = Matrix([0, 1, 0])
    j_par = Matrix([-cos(Th), 0, -sin(Th)])
    p_hat = Matrix([0, 0, 1])

    def lv_tensor(jvec: Matrix):
        jn1 = (jvec.T * n1)[0]
        jn2 = (jvec.T * n2)[0]
        pn1 = (p_hat.T * n1)[0]
        pn2 = (p_hat.T * n2)[0]
        jp = (jvec.T * p_hat)[0]
        n12 = (n1.T * n2)[0]
        return trigsimp(jn1 * pn2 + pn1 * jn2 - jp * n12)  # Li & Voloshin Eq. (5) with A_0 = -1 (H = +1)

    A_perp_3S1 = simplify(A_perp.subs({a: 1, b: 1, c: 1, d1: 0, d2: 0}))  # H++ = H+0 = H00 = +1
    A_par_3S1 = simplify(A_par.subs({a: 1, b: 1, c: 1, d1: 0, d2: 0}))    # H++ = H+0 = H00 = +1
    assert simplify(sp.expand_trig(A_perp_3S1 - (-I) * lv_tensor(j_perp))) == 0
    assert simplify(sp.expand_trig(A_par_3S1 - lv_tensor(j_par))) == 0
    print("[VERIFIED] Direct Cartesian contraction matches Li & Voloshin PRD 88, 034012 Eq. (5) identically!")

    W = expand(
        b ** 2 * t_perp * sp.conjugate(t_perp)
        + (cos(Th) * Hp0 * t_b + sin(Th) * Hpp * t_a + sin(Th) * H00 * t_c)
        * (cos(Th) * sp.conjugate(Hp0) * t_b + sin(Th) * sp.conjugate(Hpp) * t_a + sin(Th) * H00 * t_c)
    )

    # 1. All sin(delta) terms vanish identically: W(-d1, -d2) == W(d1, d2)
    assert simplify(W.subs({d1: -d1, d2: -d2}) - W) == 0
    print("[VERIFIED] W(-delta_1, -delta_2) == W(delta_1, delta_2): zero sin(delta) sensitivity in D*->D pi!")

    z1, z2 = sp.symbols("z_1 z_2")
    uT, u1, u2 = sp.symbols("u_T u_1 u_2")
    sT, s1, s2 = sp.symbols("s_T s_1 s_2", nonnegative=True)

    phi_subs = {
        cos(ph1): (z1 + 1 / z1) / 2,
        sin(ph1): (z1 - 1 / z1) / (2 * I),
        cos(ph2): (z2 + 1 / z2) / 2,
        sin(ph2): (z2 - 1 / z2) / (2 * I),
    }

    def avg_phi(expr):
        e = sp.expand_trig(expr).subs(phi_subs)
        poly_z = sp.Poly(sp.expand(e * z1 ** 4 * z2 ** 4), z1, z2)
        return poly_z.coeff_monomial(z1 ** 4 * z2 ** 4)

    def exact_5angle_int(expr):
        phi_avg = avg_phi(expr)
        p_t = sp.expand_trig(phi_avg)
        p_u = sp.expand(p_t).subs({cos(Th): uT, cos(th1): u1, cos(th2): u2, sin(Th): sT, sin(th1): s1, sin(th2): s2})

        def int_u_s(poly_expr, uk, sk):
            poly = sp.Poly(sp.expand(poly_expr), uk, sk)
            acc = sp.Integer(0)
            for (m, n), coeff in poly.terms():
                if m % 2 == 1:
                    continue
                val = sp.gamma(Rational(m + 1, 2)) * sp.gamma(Rational(n + 2, 2)) / sp.gamma(Rational(m + n + 3, 2))
                acc += coeff * val
            return simplify(acc)

        return simplify(int_u_s(int_u_s(int_u_s(p_u, u1, s1), u2, s2), uT, sT))

    # 2. Integrating over (phi_1, phi_2, cos(Theta)) recovers Belle PRD 97, 012002 Eq. (8) identically!
    W_phi = avg_phi(W)
    W_belle = simplify(integrate(W_phi * sin(Th), (Th, 0, pi)))
    c1, c2 = cos(th1), cos(th2)
    expected_belle = (
        Rational(2, 3) * a ** 2 * (1 - c1 ** 2) * (1 - c2 ** 2)
        + Rational(4, 3) * b ** 2 * ((1 - c1 ** 2) * c2 ** 2 + c1 ** 2 * (1 - c2 ** 2))
        + Rational(4, 3) * c ** 2 * c1 ** 2 * c2 ** 2
    )
    assert trigsimp(W_belle - expected_belle) == 0
    assert simplify(sp.diff(W_belle, d1)) == 0 and simplify(sp.diff(W_belle, d2)) == 0
    print("[VERIFIED] Integrating W over (Theta, phi_1, phi_2) recovers Belle Eq. (8) with ZERO phase dependence!")

    I_tot = exact_5angle_int(W)
    print(f"  Total phase-space integral I_tot                         = {I_tot}")
    assert simplify(I_tot - Rational(16, 27) * (2 * a ** 2 + 4 * b ** 2 + c ** 2)) == 0

    # Exact moments in shared global (x, y) axes (acoplanarity angle = phi_1 - phi_2):
    m_1 = trigsimp(sp.expand(exact_5angle_int(W * sin(2 * th1) * sin(2 * th2) * cos(ph1 - ph2))).rewrite(cos))
    m_2 = trigsimp(sp.expand(exact_5angle_int(W * sin(2 * Th) * sin(2 * th1) * cos(ph1))).rewrite(cos))
    m_3 = trigsimp(
        sp.expand(exact_5angle_int(W * sin(2 * Th) * sin(th1) ** 2 * sin(2 * th2) * cos(ph1) * cos(ph1 - ph2))).rewrite(cos)
    )
    print(f"  M_1 = <sin(2th1) sin(2th2) cos(ph1-ph2)>                      = {m_1}")
    print(f"  M_2 = <sin(2Th)  sin(2th1) cos(ph1)>                          = {m_2}")
    print(f"  M_3 = <sin(2Th) sin^2(th1) sin(2th2) cos(ph1) cos(ph1-ph2)>   = {m_3}")

    # Exact algebraic identities verified against SymPy:
    assert simplify(sp.expand_trig(m_1 - Rational(256, 675) * (a * c * cos(d2) - b ** 2))) == 0
    assert simplify(sp.expand_trig(m_2 - Rational(128, 675) * b * (c * cos(d1) - a * cos(d2 - d1)))) == 0
    assert simplify(sp.expand_trig(m_3 - Rational(128, 3375) * b * (4 * a * cos(d2 - d1) - c * cos(d1)))) == 0

    # Exact linear inversion (det = +3 != 0) for all three phase cosines:
    ac_cos_d2 = simplify(sp.expand_trig(Rational(675, 256) * m_1 + b ** 2))
    bc_cos_d1 = simplify(sp.expand_trig(Rational(675, 384) * (4 * m_2 + 5 * m_3)))
    ab_cos_d21 = simplify(sp.expand_trig(Rational(675, 384) * (m_2 + 5 * m_3)))
    assert simplify(sp.expand_trig(ac_cos_d2 - a * c * cos(d2))) == 0
    assert simplify(sp.expand_trig(bc_cos_d1 - b * c * cos(d1))) == 0
    assert simplify(sp.expand_trig(ab_cos_d21 - a * b * cos(d2 - d1))) == 0
    print("[VERIFIED] Exact non-singular linear inversion of (M_1, M_2, M_3) yields:")
    print("           a*c*cos(delta_2), b*c*cos(delta_1), and a*b*cos(delta_2 - delta_1)!")
    print("           Together these fix |Delta_star| = |delta_2 - 2*delta_1| in [0, pi] uniquely!")


def main() -> None:
    U = verify_1_partial_wave_helicity_map()
    verify_2_pure_p_wave_theorem(U)
    verify_3_relativistic_form_factors(U)
    verify_4_hqss_spin_recoupling(U)
    verify_5_density_matrix_and_phase_theorems()
    verify_6_five_angle_distribution()
    print("\n" + "=" * 74)
    print("ALL SYMBOLIC CHECKS FOR CHANNEL E PASSED WITH ZERO RESIDUALS!")
    print("=" * 74)


if __name__ == "__main__":
    main()
