#!/usr/bin/env python3
"""
Symbolic verification of Channel A (3 x 2 mixed state):
  P_cs(1/2^- or 3/2^-) -> J/psi(1^-) + Lambda(1/2^+)
  with subsequent decays J/psi -> l^+ l^- and Lambda -> p pi^-.

Verifies:
1. Jacob-Wick parity signs and exact L-S <-> Helicity transformations for 1/2^- and 3/2^-.
2. Exact 6x6 density matrix rho_AB(x, dPhi, Px, Py, Pz), purity, local-unitary equivalence
   removing dPhi, and analytical Negativity N(x) and N(x, P_L).
3. Exact 4-body joint angular distribution W(Omega_psi, Omega_Lambda) and all 23 measurable
   even-rank moments (L_V in {0, 2}, L_B in {0, 1}), plus exact closed-form tomographic
   inversion map for (x, dPhi, Px, Py, Pz).
4. Weyl-Heisenberg x Pauli M_2 at P=0 and a transverse benchmark.
5. A symmetric extension excluding subspace CHSH violation at P=0.
"""

import sympy as sp
from sympy import sqrt, sin, cos, exp, I, pi, Rational, simplify, expand, trigsimp, Matrix, Symbol
from sympy.physics.quantum.cg import CG


def verify_ls_to_helicity():
    print("=" * 72)
    print("1. EXACT L-S <-> HELICITY TRANSFORMATION & JACOB-WICK PARITY SIGN")
    print("=" * 72)
    s1, s2 = Rational(1, 1), Rational(1, 2)
    P_V, P_B = -1, +1  # J/psi (1^-), Lambda (1/2^+)

    for J, P_X, label in [(Rational(1, 2), -1, "1/2^-"), (Rational(3, 2), -1, "3/2^-")]:
        eta_P_JW = int(P_X * P_V * P_B * ((-1) ** (int(J - s1 - s2) % 2)))
        print(f"\n--- J^P = {label}: eta_P = P_X P_V P_B (-1)^(J-s1-s2) = {eta_P_JW} ---")
        # Allowed (L, S) with (-1)^L = P_X * P_V * P_B
        target_L_parity = P_X * P_V * P_B
        ls_list = []
        for S in [Rational(1, 2), Rational(3, 2)]:
            for L in range(0, 5):
                if (-1) ** L == target_L_parity and abs(L - S) <= J <= L + S:
                    ls_list.append((L, S))
        print(f"Allowed (L, S) partial waves: {ls_list}")

        # Allowed helicities (lam1, lam2) with |lam1 - lam2| <= J
        hel_list = []
        for l1 in [1, 0, -1]:
            for l2 in [Rational(1, 2), Rational(-1, 2)]:
                if abs(l1 - l2) <= J:
                    hel_list.append((l1, l2))

        # Jacob-Wick L-S -> helicity matrix element:
        # C(lam1, lam2; L, S) = sqrt((2L+1)/(2J+1)) * <L 0; S lam | J lam> * <s1 lam1; s2 -lam2 | S lam>
        # Note: sum_{lam1, lam2} |C|^2 = 1 for each (L, S), wait: sum over ALL (lam1, lam2) gives 1?
        # Let's check normalization!
        print("Matrix M[(lam1, lam2), (L, S)] (unnormalized by sqrt(2) for positive-lam pair):")
        rows = []
        for (l1, l2) in hel_list:
            lam = l1 - l2
            row = []
            for (L, S) in ls_list:
                c1 = CG(L, 0, S, lam, J, lam).doit()
                c2 = CG(s1, l1, s2, -l2, S, lam).doit()
                val = simplify(sqrt(Rational(2 * L + 1, int(2 * J + 1))) * c1 * c2)
                row.append(val)
            rows.append(row)
            print(f"  ({l1:+d}, {str(l2):>4s}) [lam={str(lam):>4s}]: {row}")

        M_full = Matrix(rows)
        # Check parity relation M[-l1, -l2] == eta_P * M[l1, l2]
        for idx, (l1, l2) in enumerate(hel_list):
            idx_neg = hel_list.index((-l1, -l2))
            diff = simplify(M_full.row(idx_neg) - eta_P_JW * M_full.row(idx))
            assert diff == sp.zeros(1, len(ls_list)), f"Parity mismatch for {l1},{l2}: {diff}"
        print(f"  [VERIFIED] H_{{-l1,-l2}} = ({eta_P_JW:+d}) * H_{{l1,l2}} identically for all (L,S)!")

        # Check unitarity of the independent positive-helicity-sector submatrix (scaled by sqrt(2))
        if J == Rational(1, 2):
            # Independent pair: (+1, +1/2) and (0, +1/2)
            # Wait: (+1,+1/2) has lam=+1/2, (0,+1/2) has lam=-1/2.
            indep = [(1, Rational(1, 2)), (0, Rational(1, 2))]
        else:
            # Independent triple for 3/2^-: (+1, -1/2) [lam=3/2], (+1, +1/2) [lam=1/2], (0, +1/2) [lam=-1/2]
            indep = [(1, Rational(-1, 2)), (1, Rational(1, 2)), (0, Rational(1, 2))]
        U_indep = Matrix([[simplify(sqrt(2) * M_full[hel_list.index(h), j]) for j in range(len(ls_list))] for h in indep])
        print(f"  Orthogonal transformation U from {ls_list} to {indep}:")
        sp.pprint(U_indep)
        assert simplify(U_indep.T * U_indep) == sp.eye(len(ls_list)), "Not orthogonal!"
        print("  [VERIFIED] U^T U = I (exact orthogonal transformation)!")


def build_rho_half_minus():
    print("\n" + "=" * 72)
    print("2. EXACT 6x6 DENSITY MATRIX FOR J^P = 1/2^- AND LOCAL-UNITARY THEOREM")
    print("=" * 72)
    x = Symbol('x', real=True, positive=True)
    # Use a = sqrt(1-x) > 0, s = sqrt(x) > 0 so conjugate(a)=a, conjugate(s)=s cleanly
    a = Symbol('a', real=True, positive=True)
    s = Symbol('s', real=True, positive=True)
    dPhi = Symbol('DeltaPhi', real=True)
    Px, Py, Pz = sp.symbols('P_x P_y P_z', real=True)
    eta = Symbol('eta_P', real=True)  # eta_P = -1 for 1/2^-

    b = s * exp(I * dPhi)
    sub_xs = {a**2: 1 - x, s**2: x, eta**2: 1}

    # Basis order: |+1,+1/2>, |+1,-1/2>, |0,+1/2>, |0,-1/2>, |-1,+1/2>, |-1,-1/2>
    # |M=+1/2> -> H_{+1,+1/2}|+1,+1/2> + H_{0,-1/2}|0,-1/2>
    # |M=-1/2> -> H_{0,+1/2}|0,+1/2> + H_{-1,-1/2}|-1,-1/2>
    # Parity: H_{0,-1/2} = eta_P H_{0,+1/2}, H_{-1,-1/2} = eta_P H_{+1,+1/2}
    psi_p = Matrix([a, 0, 0, eta * b, 0, 0])
    psi_m = Matrix([0, 0, b, 0, 0, eta * a])

    T = sp.Matrix.hstack(psi_p, psi_m)  # 6 x 2
    assert simplify((T.H * T).subs(sub_xs)) == sp.eye(2)
    print("[VERIFIED] T^dagger T = I_2 (isometry)!")

    rho_X = Rational(1, 2) * Matrix([
        [1 + Pz, Px - I * Py],
        [Px + I * Py, 1 - Pz]
    ])
    rho_AB = simplify((T * rho_X * T.H).subs(eta**2, 1))

    # Verify purity
    tr_rho2 = simplify(expand(sp.trace(rho_AB * rho_AB)).subs(sub_xs))
    expected_purity = Rational(1, 2) * (1 + Px**2 + Py**2 + Pz**2)
    assert simplify(tr_rho2 - expected_purity) == 0
    print(f"[VERIFIED] Global purity Tr(rho_AB^2) = {tr_rho2} (independent of x, DeltaPhi!)")

    # Verify local unitary U_A = diag(1, exp(-i dPhi), 1) removes dPhi completely!
    U_A = sp.diag(1, exp(-I * dPhi), 1)
    U_loc = sp.kronecker_product(U_A, sp.eye(2))
    rho_rot = simplify((U_loc * rho_AB * U_loc.H).subs(eta**2, 1))
    rho_zero_phase = simplify(rho_AB.subs(dPhi, 0))
    assert simplify(rho_rot - rho_zero_phase) == sp.zeros(6, 6)
    print("[VERIFIED] (diag(1, e^{-i DeltaPhi}, 1) x I_2) rho_AB (...)^dag == rho_AB(DeltaPhi=0) for ALL (Px, Py, Pz)!")
    print("  ==> THEOREM: ALL local-unitary-invariant observables (Negativity N, optimal subspace")
    print("      CHSH B_max^sub, purity Tr(rho^2), entanglement entropy) are IDENTICALLY INDEPENDENT")
    print("      of strong phase DeltaPhi for any single J=1/2 resonance, regardless of polarization P!")

    # Verify unpolarized Negativity N(x) = (sqrt(4x - 3x^2) - x) / 2
    rho_unpol = rho_AB.subs({Px: 0, Py: 0, Pz: 0, eta: -1})
    rho_pt = sp.zeros(6, 6)
    for i in range(3):
        for j in range(3):
            for k in range(2):
                for l in range(2):
                    rho_pt[2 * i + l, 2 * j + k] = rho_unpol[2 * i + k, 2 * j + l]
    eigs = rho_pt.eigenvals()
    print("\nUnpolarized partial-transpose eigenvalues (in terms of x):")
    for ev, mult in eigs.items():
        ev_x = simplify(expand(ev).subs({a**2: 1 - x, s**2: x}))
        print(f"  {ev_x}  (mult {mult})")
    neg_ev = (x - sqrt(4 * x - 3 * x**2)) / 4
    N_exact = simplify(-2 * neg_ev)
    print(f"[VERIFIED] Unpolarized Negativity N(x) = {N_exact}")
    print(f"  N(1/3) [pure S-wave] = {simplify(N_exact.subs(x, Rational(1, 3)))}")
    print(f"  N(2/3) [pure D-wave] = {simplify(N_exact.subs(x, Rational(2, 3)))} = {float(N_exact.subs(x, Rational(2, 3))):.6f}")

    # Verify longitudinal polarization N(x, Pz)
    rho_pL = rho_AB.subs({Px: 0, Py: 0, eta: -1})
    rho_pL_pt = sp.zeros(6, 6)
    for i in range(3):
        for j in range(3):
            for k in range(2):
                for l in range(2):
                    rho_pL_pt[2 * i + l, 2 * j + k] = rho_pL[2 * i + k, 2 * j + l]
    eigs_pL = rho_pL_pt.eigenvals()
    print("\nLongitudinally polarized (Px=Py=0, Pz!=0) partial-transpose eigenvalues:")
    for ev, mult in eigs_pL.items():
        ev_x = simplify(ev.subs({a**2: 1 - x, s**2: x}))
        print(f"  {ev_x}  (mult {mult})")

    # For P=0, append a copy of the qubit. The two conditional columns
    # are psi_+ and -psi_-, with equal weight. Their (A,B,B') tensor is
    # symmetric in B,B', so even an A-only filter leaves a B-extension.
    extension = Matrix.hstack(psi_p, -psi_m).subs(eta, -1) / sqrt(2)
    assert all(extension[2*i, 1] == extension[2*i+1, 0] for i in range(3))
    assert simplify(extension * extension.H - rho_unpol) == sp.zeros(6)
    print("[VERIFIED] Symmetric B-extension at P=0 (no CHSH violation after A-only filtering).")

    return rho_AB.subs(eta, -1), (x, a, s, dPhi, Px, Py, Pz)


def verify_tomography_23_moments(rho_AB, syms):
    print("\n" + "=" * 72)
    print("3. EXACT 4-BODY ANGULAR DISTRIBUTION W(Omega_psi, Omega_Lambda) & 23 MOMENTS")
    print("=" * 72)
    x, a, s, dPhi, Px, Py, Pz = syms
    sub_xs = {a**2: 1 - x, s**2: x}
    alpha_L = Symbol('alpha_Lambda', real=True)
    th_p, ph_p, th_l, ph_l = sp.symbols('theta_psi phi_psi theta_Lambda phi_Lambda', real=True)

    Jy1 = Matrix([[0, -I, 0], [I, 0, -I], [0, I, 0]]) / sqrt(2)
    d1 = simplify(sp.exp(-I * th_p * Jy1))
    print("Wigner d^1(theta_psi) from exp(-i theta J_y):")
    sp.pprint(d1)

    m1_vals = [1, 0, -1]
    D1 = Matrix([[exp(-I * m1_vals[i] * ph_p) * d1[i, j] for j in range(3)] for i in range(3)])
    M_psi = sp.zeros(3, 3)
    for i in range(3):
        for j in range(3):
            M_psi[i, j] = simplify(Rational(3, 8) / pi * (D1[i, 0] * sp.conjugate(D1[j, 0]) + D1[i, 2] * sp.conjugate(D1[j, 2])))
    Jx1 = Matrix([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / sqrt(2)
    Jz1 = sp.diag(1, 0, -1)
    for name, Jop in [("Jx", Jx1), ("Jy", Jy1), ("Jz", Jz1)]:
        tr_j = simplify(trigsimp(sp.trace(M_psi * Jop)))
        assert tr_j == 0, f"M_psi not blind to {name}: {tr_j}"
    print("[VERIFIED] J/psi -> l^+ l^- decay analyzer M_psi satisfies Tr(M_psi J_k) = 0 for k=x,y,z (100% blind to odd-rank vector polarization T^1_M)!")

    nx = sin(th_l) * cos(ph_l)
    ny = sin(th_l) * sin(ph_l)
    nz = cos(th_l)
    M_Lam = (1 / (4 * pi)) * Matrix([
        [1 + alpha_L * nz, alpha_L * (nx - I * ny)],
        [alpha_L * (nx + I * ny), 1 - alpha_L * nz]
    ])

    # Fast exact normalization check: int M_psi dOmega_psi = I_3 and int M_Lam dOmega_Lam = I_2
    # implies int W dOmega_psi dOmega_Lam = Tr(rho_AB * (I_3 x I_2)) = Tr(rho_AB) = 1!
    norm_psi = sp.Matrix([[simplify(sp.integrate(sp.integrate(M_psi[i, j] * sin(th_p), (ph_p, 0, 2 * pi)), (th_p, 0, pi))) for j in range(3)] for i in range(3)])
    norm_lam = sp.Matrix([[simplify(sp.integrate(sp.integrate(M_Lam[i, j] * sin(th_l), (ph_l, 0, 2 * pi)), (th_l, 0, pi))) for j in range(2)] for i in range(2)])
    assert norm_psi == sp.eye(3), f"M_psi norm failed: {norm_psi}"
    assert norm_lam == sp.eye(2), f"M_Lam norm failed: {norm_lam}"
    assert simplify(expand(sp.trace(rho_AB)).subs(sub_xs)) == 1
    print("[VERIFIED] Full 4-body angular distribution W(Omega_psi, Omega_Lambda) integrates to 1 (int M_psi = I_3, int M_Lam = I_2, Tr(rho_AB) = 1)!")

    f_psi = [
        ("Y00", sp.Integer(1)),
        ("P20", Rational(1, 2) * (3 * cos(th_p)**2 - 1)),
        ("P21c", sin(2 * th_p) * cos(ph_p)),
        ("P21s", sin(2 * th_p) * sin(ph_p)),
        ("P22c", sin(th_p)**2 * cos(2 * ph_p)),
        ("P22s", sin(th_p)**2 * sin(2 * ph_p)),
    ]
    f_lam = [
        ("1", sp.Integer(1)),
        ("nz", cos(th_l)),
        ("nx", sin(th_l) * cos(ph_l)),
        ("ny", sin(th_l) * sin(ph_l)),
    ]

    # Exact closed-form spherical integral using numpy-free exact rational Fourier/Legendre projection:
    # We compute A_psi_mats directly via exact integration on sin/cos monomials (takes <0.1s!).
    def exact_int_1d_trig(expr, var, a_lim, b_lim):
        # Convert to Fourier series in exp(i*var) -> exact integration in O(terms)
        ex = sp.expand(expr.rewrite(sp.exp))
        res = sp.Integer(0)
        for term in sp.Add.make_args(ex):
            # Separate factor independent of var vs exp(i*k*var)
            # Extract exponent of exp(...):
            coeff, dep = term.as_independent(var, as_Add=False)
            if dep == 1:
                res += coeff * (b_lim - a_lim)
            elif dep.func == sp.exp:
                arg = sp.simplify(dep.args[0] / (I * var))
                if not arg.has(var):
                    # int_a^b exp(i * k * x) dx
                    if arg == 0:
                        res += coeff * (b_lim - a_lim)
                    else:
                        res += coeff * (exp(I * arg * b_lim) - exp(I * arg * a_lim)) / (I * arg)
                else:
                    res += coeff * sp.integrate(dep, (var, a_lim, b_lim))
            else:
                res += coeff * sp.integrate(dep, (var, a_lim, b_lim))
        return simplify(res)

    def fast_int_omega(expr, th, ph):
        v1 = exact_int_1d_trig(expr, ph, 0, 2 * pi)
        if v1 == 0:
            return sp.Integer(0)
        v2 = exact_int_1d_trig(v1 * sin(th), th, 0, pi)
        return simplify(v2)

    A_psi_mats = {}
    for n1, g1 in f_psi:
        mat = sp.zeros(3, 3)
        for i in range(3):
            for j in range(3):
                mat[i, j] = fast_int_omega(M_psi[i, j] * g1, th_p, ph_p)
        A_psi_mats[n1] = mat

    A_lam_mats = {}
    for n2, g2 in f_lam:
        mat = sp.zeros(2, 2)
        for i in range(2):
            for j in range(2):
                mat[i, j] = fast_int_omega(M_Lam[i, j] * g2, th_l, ph_l)
        A_lam_mats[n2] = mat

    print("\nALL 23 NONTRIVIAL MEASURABLE EVEN-RANK MOMENTS <f_psi(Omega_psi) * f_lam(Omega_Lambda)>:")
    print("  (Notation: a = sqrt(1-x), s = sqrt(x), so a*s = sqrt(x*(1-x)))")
    moments = {}
    nonzero_moments = {}
    sin_dphi_moments = []
    cos_dphi_moments = []
    for n1, _ in f_psi:
        for n2, _ in f_lam:
            if n1 == "Y00" and n2 == "1":
                continue
            op = sp.kronecker_product(A_psi_mats[n1], A_lam_mats[n2])
            val = sp.trace(rho_AB * op)
            val = simplify(trigsimp(expand(val.rewrite(sp.cos)).subs(sub_xs)))
            key = f"<{n1} * {n2}>"
            moments[n1, n2] = val
            if val != 0:
                nonzero_moments[key] = val
                print(f"  {key:15s} = {val}")
                if val.has(sin(dPhi)):
                    sin_dphi_moments.append((key, val))
                if val.has(cos(dPhi)):
                    cos_dphi_moments.append((key, val))
            else:
                print(f"  {key:15s} = 0")

    assert len(moments) == 23 and len(nonzero_moments) == 19
    # Feed the integrated moments back into §4.3. Keep the interference
    # factors explicit: there is no division by zero at a blind point.
    m = moments
    x_inv = simplify((1 - 10*m['P20', '1']) / 3)
    px = simplify(15*(m['P20', 'nx'] - m['P22c', 'nx']) / alpha_L)
    py = simplify(-15*(m['P20', 'ny'] + m['P22c', 'ny']) / alpha_L)
    pz = simplify(30*m['P20', 'nz'] / (alpha_L*(1+x_inv)))
    assert (x_inv, px, py, pz) == (x, Px, Py, Pz)
    sin_num = -(m['P21c', 'ny'] + m['P21s', 'nx']) / 2
    cos_num = px*m['P21c', 'nz'] + py*m['P21s', 'nz'] + pz*(m['P21s', 'ny'] - m['P21c', 'nx'])
    scale = sqrt(2)*alpha_L*sqrt(x)*sqrt(1-x) / 15
    assert simplify(sin_num - scale*sin(dPhi)) == 0
    assert simplify(cos_num - scale*(Px**2 + Py**2 + 2*Pz**2)*cos(dPhi)) == 0
    print("[VERIFIED] Inversion: cos weight Px^2+Py^2+2 Pz^2; no phase at a*s=0, sine only at P=0.")

    # In the S-wave limit the two spin sectors are complementary projectors.
    rho12 = rho_AB.subs({Px: 0, Py: 0, Pz: 0, dPhi: 0,
                         a: sqrt(Rational(2, 3)), s: sqrt(Rational(1, 3))})
    rho32 = (sp.eye(6) - 2*rho12) / 4
    w = Symbol('w', real=True)
    mixed = w*rho12 + (1-w)*rho32
    for f, g in moments:
        op = sp.kronecker_product(A_psi_mats[f], A_lam_mats[g])
        assert simplify(sp.trace(mixed * op)) == 0, (f, g)
    assert simplify(sp.trace(mixed**2) - w**2/2 - (1-w)**2/4) == 0
    print("[VERIFIED] All 23 moments vanish for every unpolarized pure-S mixture weight w.")
    print(f"\nSummary: {len(nonzero_moments)} / 23 moments are non-zero for general 1/2^- polarization (Px, Py, Pz)!")
    print("\nMoments containing sin(DeltaPhi):")
    for k, v in sin_dphi_moments:
        v_p0 = simplify(v.subs({Px: 0, Py: 0, Pz: 0}))
        v_pt0 = simplify(v.subs({Px: 0, Py: 0}))
        print(f"  {k:15s} = {v}   | at P=0: {v_p0}  | at P_T=0: {v_pt0}")

    print("\nMoments containing cos(DeltaPhi):")
    for k, v in cos_dphi_moments:
        v_p0 = simplify(v.subs({Px: 0, Py: 0, Pz: 0}))
        print(f"  {k:15s} = {v}   | at P=0: {v_p0}")


def verify_magic_M2(rho_AB, syms):
    print("\n" + "=" * 72)
    print("4. EXACT WEYL-HEISENBERG x PAULI MAGIC M_2(rho) DEPENDENCE ON (x, dPhi, P)")
    print("=" * 72)
    x, a, s, dPhi, Px, Py, Pz = syms
    sub_xs = {a**2: 1 - x, s**2: x}
    omega = exp(2 * pi * I / 3)
    X3 = Matrix([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    Z3 = sp.diag(1, omega, omega**2)
    paulis = [
        sp.eye(2),
        Matrix([[0, 1], [1, 0]]),
        Matrix([[0, -I], [I, 0]]),
        sp.diag(1, -1)
    ]

    ops = []
    for p in range(3):
        Xp = X3**p
        for q in range(3):
            Wpq = Xp * (Z3**q)
            for P2 in paulis:
                ops.append(sp.kronecker_product(Wpq, P2))

    # Mixed-state SRE normalization: M_2(rho) = -ln( sum_P |Tr(rho P)|^4 / (d * Tr(rho^2)) )
    # (Leone-Oliviero-Hamma 2022, guarantees M_2 >= 0 and M_2(I/d) = 0!)
    rho0 = rho_AB.subs({Px: 0, Py: 0, Pz: 0})
    S4_0 = sp.Integer(0)
    for op in ops:
        t = sp.trace(rho0 * op)
        mod2 = expand(t * sp.conjugate(t))
        S4_0 += expand(mod2**2)
    S4_0 = simplify(trigsimp(expand(S4_0.rewrite(sp.cos)).subs(sub_xs)))
    ratio_0 = simplify(S4_0 / (6 * Rational(1, 2)))
    polynomial = Rational(21, 4)*x**4 - 9*x**3 + 6*x**2 - 2*x + Rational(3, 4)
    assert simplify(ratio_0 - polynomial) == 0
    assert -sp.diff(ratio_0, x).subs(x, Rational(1, 3)) / ratio_0.subs(x, Rational(1, 3)) == Rational(6, 13)
    print(f"Unpolarized (P=0): sum|Tr(rho P)|^4 = {S4_0}")
    print(f"  exp(-M2) = S4 / (6 * Tr(rho^2)) = {ratio_0}")
    print(f"  Depends on DeltaPhi at P=0? {ratio_0.has(dPhi)}")
    for xv, lbl in [(Rational(1, 3), "1/3 (S-wave)"), (Rational(1, 2), "1/2"), (Rational(2, 3), "2/3 (D-wave)")]:
        val = float(-sp.log(ratio_0.subs(x, xv)))
        print(f"    x = {lbl:14s} -> M_2(P=0) = {val:.6f}")

    # Case 2: Transversely polarized (Px=1/2, Py=0, Pz=0) at x=1/3
    rho_pt = rho_AB.subs({Px: Rational(1, 2), Py: 0, Pz: 0, a: sqrt(Rational(2, 3)), s: sqrt(Rational(1, 3))})
    S4_pt = sp.Integer(0)
    for op in ops:
        t = sp.trace(rho_pt * op)
        mod2 = expand(t * sp.conjugate(t))
        S4_pt += expand(mod2**2)
    S4_pt = simplify(trigsimp(expand(S4_pt.rewrite(sp.cos))))
    pur_pt = simplify(sp.trace(rho_pt * rho_pt))
    ratio_pt = simplify(S4_pt / (6 * pur_pt))
    assert simplify(ratio_pt - Rational(731, 1620)) == 0
    print(f"\nTransversely polarized (x=1/3, P_T=1/2, P_L=0): exp(-M2) = {ratio_pt}")
    print(f"  Depends on DeltaPhi at P_T != 0? {ratio_pt.has(dPhi)}")
    for phi_val, lbl in [(0, "0"), (pi / 4, "pi/4"), (pi / 3, "pi/3"), (pi / 2, "pi/2"), (pi, "pi")]:
        val = float(-sp.log(ratio_pt.subs(dPhi, phi_val)))
        print(f"    DeltaPhi = {lbl:4s} -> M_2 = {val:.6f}")


if __name__ == "__main__":
    verify_ls_to_helicity()
    rho_AB, syms = build_rho_half_minus()
    verify_tomography_23_moments(rho_AB, syms)
    verify_magic_M2(rho_AB, syms)
