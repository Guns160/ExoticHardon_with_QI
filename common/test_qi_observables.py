"""Comprehensive unit tests for common/qi_observables.py (PHYS-2026-001)."""

from __future__ import annotations

import numpy as np
import pytest

from common import qi_observables as qi


# ---------------------------------------------------------------------------
# Helpers to build benchmark states
# ---------------------------------------------------------------------------

def _dm(ket: np.ndarray) -> np.ndarray:
    v = np.asarray(ket, dtype=np.complex128)
    v = v / np.linalg.norm(v)
    return np.outer(v, v.conj())


def _bell_2x2(kind: str = "phi+") -> np.ndarray:
    if kind == "phi+":
        return _dm([1, 0, 0, 1])
    if kind == "phi-":
        return _dm([1, 0, 0, -1])
    if kind == "psi+":
        return _dm([0, 1, 1, 0])
    if kind == "psi-":
        return _dm([0, 1, -1, 0])
    raise ValueError(kind)


def _werner_2x2(p: float) -> np.ndarray:
    """Werner state rho(p) = p |psi-><psi-| + (1 - p) I_4 / 4."""
    return p * _bell_2x2("psi-") + (1.0 - p) * np.eye(4, dtype=np.complex128) / 4.0


def _isotropic_3x3(p: float) -> np.ndarray:
    """Isotropic 3x3 state rho(p) = p |Phi_3+><Phi_3+| + (1 - p) I_9 / 9."""
    ket = np.zeros(9, dtype=np.complex128)
    ket[[0, 4, 8]] = 1.0 / np.sqrt(3.0)
    return p * np.outer(ket, ket.conj()) + (1.0 - p) * np.eye(9, dtype=np.complex128) / 9.0


def _channel_a_unpolarized_half_minus(x: float, delta_phi: float = 0.0) -> np.ndarray:
    """Unpolarized J^P = 1/2^- P_cs -> J/psi(1) + Lambda(1/2) 3x2 density matrix.

    Helicity basis: J/psi in {|+1>, |0>, |-1>} (idx 0,1,2), Lambda in {|+1/2>, |-1/2>} (idx 0,1).
      |Psi_{+1/2}> = sqrt(1-x) |+1, +1/2> + sqrt(x) e^{i delta_phi} |0, -1/2>
      |Psi_{-1/2}> = sqrt(1-x) |-1, -1/2> + sqrt(x) e^{i delta_phi} |0, +1/2>
      rho = (1/2) |Psi_{+1/2}><Psi_{+1/2}| + (1/2) |Psi_{-1/2}><Psi_{-1/2}|.
    """
    a = np.sqrt(1.0 - x)
    b = np.sqrt(x) * np.exp(1j * delta_phi)
    psi_p = np.zeros(6, dtype=np.complex128)
    psi_p[0 * 2 + 0] = a  # |+1, +1/2>
    psi_p[1 * 2 + 1] = b  # |0, -1/2>
    psi_m = np.zeros(6, dtype=np.complex128)
    psi_m[2 * 2 + 1] = a  # |-1, -1/2>
    psi_m[1 * 2 + 0] = b  # |0, +1/2>
    return 0.5 * np.outer(psi_p, psi_p.conj()) + 0.5 * np.outer(psi_m, psi_m.conj())


def _channel_b_scalar_vv(f_l: float, delta: float = 0.0) -> np.ndarray:
    """Pure 3x3 scalar decay X(0^+) -> V_1(1) V_2(1) state parameterized by (f_L, delta).

    |psi> = sqrt((1 - f_L)/2) |+1,+1> + sqrt(f_L) e^{i delta} |0,0> + sqrt((1 - f_L)/2) |-1,-1>.
    """
    c_t = np.sqrt(0.5 * (1.0 - f_l))
    c_0 = np.sqrt(f_l) * np.exp(1j * delta)
    ket = np.zeros(9, dtype=np.complex128)
    ket[0] = c_t
    ket[4] = c_0
    ket[8] = c_t
    return np.outer(ket, ket.conj())


# ---------------------------------------------------------------------------
# 1. Validation tests
# ---------------------------------------------------------------------------

def test_validate_rho_valid_and_invalid():
    rho_ok = _bell_2x2("phi+")
    assert qi.validate_rho(rho_ok) is True
    diag = qi.check_rho(rho_ok)
    assert diag["valid"] and diag["hermitian"] and diag["unit_trace"] and diag["psd"]

    # Non-Hermitian
    bad_herm = rho_ok.copy()
    bad_herm[0, 1] = 0.2
    assert qi.validate_rho(bad_herm, raise_on_error=False) is False
    with pytest.raises(ValueError, match="not Hermitian"):
        qi.validate_rho(bad_herm)

    # Bad trace
    bad_tr = 1.1 * rho_ok
    assert qi.validate_rho(bad_tr, raise_on_error=False) is False
    with pytest.raises(ValueError, match="trace != 1"):
        qi.validate_rho(bad_tr)

    # Negative eigenvalue
    bad_psd = np.diag([1.2, -0.2])
    assert qi.validate_rho(bad_psd, raise_on_error=False) is False
    with pytest.raises(ValueError, match="positive semidefinite"):
        qi.validate_rho(bad_psd)

    # Non-finite
    bad_nan = np.array([[np.nan, 0.0], [0.0, 1.0]])
    assert qi.validate_rho(bad_nan, raise_on_error=False) is False
    with pytest.raises(ValueError, match="non-finite"):
        qi.validate_rho(bad_nan)


# ---------------------------------------------------------------------------
# 2. Partial transpose, negativity, partial trace, entropy, purity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["phi+", "phi-", "psi+", "psi-"])
def test_bell_states_2x2_benchmarks(kind):
    rho = _bell_2x2(kind)
    assert qi.negativity(rho, (2, 2)) == pytest.approx(0.5, abs=1e-12)
    assert qi.logarithmic_negativity(rho, (2, 2)) == pytest.approx(np.log(2.0), abs=1e-12)
    assert qi.concurrence_2x2(rho) == pytest.approx(1.0, abs=1e-12)
    assert qi.purity(rho) == pytest.approx(1.0, abs=1e-12)
    assert qi.von_neumann_entropy(rho) == pytest.approx(0.0, abs=1e-12)

    rho_a = qi.reduced_density_matrix(rho, (2, 2), keep=0)
    rho_b = qi.reduced_density_matrix(rho, (2, 2), keep=1)
    assert np.allclose(rho_a, 0.5 * np.eye(2), atol=1e-12)
    assert np.allclose(rho_b, 0.5 * np.eye(2), atol=1e-12)
    assert qi.von_neumann_entropy(rho_a) == pytest.approx(np.log(2.0), abs=1e-12)
    assert qi.von_neumann_entropy(rho_a, base=2.0) == pytest.approx(1.0, abs=1e-12)

    assert qi.horodecki_m12(rho) == pytest.approx(2.0, abs=1e-12)
    assert qi.chsh_max_2x2(rho) == pytest.approx(2.0 * np.sqrt(2.0), abs=1e-12)


@pytest.mark.parametrize("p", [0.0, 0.2, 1.0 / 3.0, 0.5, 1.0 / np.sqrt(2.0), 0.85, 1.0])
def test_werner_states_exact_benchmarks(p):
    """Exact analytical formulas for 2x2 Werner states:
    - Entangled iff p > 1/3: C(p) = max(0, (3p - 1)/2), N(p) = max(0, (3p - 1)/4)
    - Horodecki m_12(p) = 2 p^2, B_max(p) = 2 sqrt(2) p (violates CHSH iff p > 1/sqrt(2))
    - Purity Tr(rho^2) = (1 + 3 p^2) / 4
    """
    rho = _werner_2x2(p)
    assert qi.concurrence_2x2(rho) == pytest.approx(max(0.0, (3.0 * p - 1.0) / 2.0), abs=1e-11)
    assert qi.negativity(rho, (2, 2)) == pytest.approx(max(0.0, (3.0 * p - 1.0) / 4.0), abs=1e-11)
    assert qi.horodecki_m12(rho) == pytest.approx(2.0 * p ** 2, abs=1e-11)
    assert qi.chsh_max_2x2(rho) == pytest.approx(2.0 * np.sqrt(2.0) * p, abs=1e-11)
    assert qi.purity(rho) == pytest.approx((1.0 + 3.0 * p ** 2) / 4.0, abs=1e-11)


def test_concurrence_rank_two_bell_mixture():
    # The original squared eigenproblem lost about 3e-9 at this point.
    rho = 0.625 * _bell_2x2('phi+') + 0.375 * _bell_2x2('psi+')
    assert qi.concurrence_2x2(rho) == pytest.approx(0.25, abs=1e-12)
    local = np.kron(np.diag([1, np.exp(0.63j)]), qi.SIGMA_X)
    rotated = local @ rho @ local.conj().T
    assert qi.concurrence_2x2(rotated) == pytest.approx(0.25, abs=1e-12)


def test_mixed_stabilizer_ensemble_is_not_a_faithfulness_test():
    # A convex combination of two stabilizer states can have positive M2.
    rho = np.diag([0.75, 0., 0.25, 0.])
    assert qi.stabilizer_renyi_entropy_M2(rho, (2, 2)) == pytest.approx(np.log(20/17), abs=1e-13)


def test_partial_transpose_symmetries():
    rng = np.random.default_rng(7)
    for dims in [(2, 2), (3, 2), (3, 3)]:
        d = dims[0] * dims[1]
        a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
        rho = a @ a.conj().T
        rho /= np.trace(rho)

        pt_a = qi.partial_transpose(rho, dims, sys=0)
        pt_b = qi.partial_transpose(rho, dims, sys=1)
        # Double partial transpose is identity
        assert np.allclose(qi.partial_transpose(pt_a, dims, sys=0), rho, atol=1e-12)
        assert np.allclose(qi.partial_transpose(pt_b, dims, sys=1), rho, atol=1e-12)
        # rho^{T_A} and rho^{T_B} = (rho^{T_A})^T have identical spectra
        ev_a = np.linalg.eigvalsh(0.5 * (pt_a + pt_a.conj().T))
        ev_b = np.linalg.eigvalsh(0.5 * (pt_b + pt_b.conj().T))
        assert np.allclose(ev_a, ev_b, atol=1e-12)
        # Reduced density matrices have trace 1 and correct shapes
        ra = qi.reduced_density_matrix(rho, dims, keep=0)
        rb = qi.reduced_density_matrix(rho, dims, keep=1)
        assert ra.shape == (dims[0], dims[0]) and rb.shape == (dims[1], dims[1])
        assert qi.validate_rho(ra) and qi.validate_rho(rb)


@pytest.mark.parametrize("x", [0.0, 0.1, 1.0 / 3.0, 0.5, 2.0 / 3.0, 0.9, 1.0])
@pytest.mark.parametrize("delta_phi", [0.0, 0.7, np.pi / 2.0])
def test_channel_a_analytical_negativity_3x2(x, delta_phi):
    """Exact Channel A benchmark: unpolarized 1/2^- P_cs -> J/psi Lambda has
    N(x) = (sqrt(4x - 3x^2) - x) / 2, independent of delta_phi, peaking at N=1/3 for x=1/3
    and N = 1/sqrt(3) - 1/3 at pure D-wave x=2/3.
    """
    rho = _channel_a_unpolarized_half_minus(x, delta_phi=delta_phi)
    expected = (np.sqrt(4.0 * x - 3.0 * x ** 2) - x) / 2.0
    assert qi.negativity(rho, (3, 2)) == pytest.approx(expected, abs=1e-11)
    assert qi.purity(rho) == pytest.approx(0.5, abs=1e-11)
    # Reduced Lambda state is maximally mixed I_2/2 -> S = ln 2
    rho_lam = qi.reduced_density_matrix(rho, (3, 2), keep=1)
    assert qi.von_neumann_entropy(rho_lam) == pytest.approx(np.log(2.0), abs=1e-11)


# ---------------------------------------------------------------------------
# 3. 3 x 2 Subspace CHSH tests
# ---------------------------------------------------------------------------

def test_chsh_subspace_3x2_embedded_bell_and_rotated_bell():
    # 1. Bell state directly in helicity pair (+1, -1) = (0, 2)
    ket = np.zeros(6, dtype=np.complex128)
    ket[0 * 2 + 0] = 1.0 / np.sqrt(2.0)  # |+1, +1/2>
    ket[2 * 2 + 1] = 1.0 / np.sqrt(2.0)  # |-1, -1/2>
    rho = np.outer(ket, ket.conj())
    res = qi.chsh_subspace_3x2(rho)
    assert res["B_pairs"][(0, 2)]["B"] == pytest.approx(2.0 * np.sqrt(2.0), abs=1e-10)
    assert res["B_max"] == pytest.approx(2.0 * np.sqrt(2.0), abs=1e-8)
    assert res["violates_bell"] is True

    # 2. Local SU(3) rotated Bell state where NO coordinate pair reaches 2 sqrt(2),
    #    proving full SU(3)/U(2) optimization strictly outperforms coordinate pairs!
    #    Use qutrit Fourier matrix F_3 acting on |+1>, |-1>
    w = np.exp(2j * np.pi / 3.0)
    f3 = np.array([[1, 1, 1], [1, w, w ** 2], [1, w ** 2, w]], dtype=np.complex128) / np.sqrt(3.0)
    u_tot = np.kron(f3, np.eye(2))
    rho_rot = u_tot @ rho @ u_tot.conj().T
    res_rot = qi.chsh_subspace_3x2(rho_rot, n_starts=24, seed=11)
    assert res_rot["B_pairs_max"] < 2.0 * np.sqrt(2.0) - 0.1
    assert res_rot["B_max"] == pytest.approx(2.0 * np.sqrt(2.0), abs=1e-6)
    assert res_rot["B_max"] > res_rot["B_pairs_max"] + 0.1


def test_chsh_subspace_3x2_separable_and_channel_a():
    # Maximally mixed 3x2 state: zero correlations -> B_max = 0
    rho_mix = np.eye(6, dtype=np.complex128) / 6.0
    res_mix = qi.chsh_subspace_3x2(rho_mix, n_starts=12)
    assert res_mix["B_max"] == pytest.approx(0.0, abs=1e-10)
    assert res_mix["violates_bell"] is False

    # Product state |0, +1/2>: classical correlation m_12 = 1 -> B_max = 2.0
    ket_prod = np.zeros(6, dtype=np.complex128)
    ket_prod[1 * 2 + 0] = 1.0
    res_prod = qi.chsh_subspace_3x2(np.outer(ket_prod, ket_prod.conj()), n_starts=12)
    assert res_prod["B_max"] == pytest.approx(2.0, abs=1e-8)
    assert res_prod["violates_bell"] is False

    # Channel A unpolarized 1/2^- at x=1/3 (pure S-wave)
    rho_a = _channel_a_unpolarized_half_minus(1.0 / 3.0)
    res_a = qi.chsh_subspace_3x2(rho_a, n_starts=24)
    # Check V_opt is an exact 3x2 isometry and B_max >= B_pairs_max
    assert np.allclose(res_a["V_opt"].conj().T @ res_a["V_opt"], np.eye(2), atol=1e-12)
    assert res_a["B_max"] >= res_a["B_pairs_max"] - 1e-9
    assert res_a["B_max"] <= 2.0 * np.sqrt(2.0) + 1e-9


# ---------------------------------------------------------------------------
# 4. 3 x 3 CGLMP I_3 benchmarks (Collins et al. 2002; Acin et al. 2002)
# ---------------------------------------------------------------------------

def test_cglmp_bell_operator_exact_properties():
    b_op = qi.cglmp_bell_operator()
    assert b_op.shape == (9, 9)
    assert np.allclose(b_op, b_op.conj().T, atol=1e-13)
    # Check exact eigenvalues: max eigenvalue is 1 + sqrt(11/3)
    evals = np.linalg.eigvalsh(b_op)
    assert evals[-1] == pytest.approx(qi.CGLMP_QUANTUM_MAX_VALUE, abs=1e-12)
    # Check classical product states obey I_3 <= 2
    rng = np.random.default_rng(101)
    for _ in range(30):
        va = rng.normal(size=3) + 1j * rng.normal(size=3)
        vb = rng.normal(size=3) + 1j * rng.normal(size=3)
        rho_sep = _dm(np.kron(va, vb))
        assert qi.cglmp_I3_canonical(rho_sep) <= 2.0 + 1e-10


def test_cglmp_maximally_entangled_and_optimal_qutrit():
    # Maximally entangled |Phi_3+> = (|00> + |11> + |22>) / sqrt(3)
    ket_me = np.zeros(9, dtype=np.complex128)
    ket_me[[0, 4, 8]] = 1.0 / np.sqrt(3.0)
    rho_me = np.outer(ket_me, ket_me.conj())

    assert qi.negativity(rho_me, (3, 3)) == pytest.approx(1.0, abs=1e-12)
    assert qi.von_neumann_entropy(qi.reduced_density_matrix(rho_me, (3, 3), keep=0)) == pytest.approx(
        np.log(3.0), abs=1e-12
    )
    res_me = qi.cglmp_I3(rho_me, n_starts=12)
    assert res_me["I3_canonical"] == pytest.approx(qi.CGLMP_MAX_ENTANGLED_VALUE, abs=1e-12)
    assert res_me["I3_max"] == pytest.approx(qi.CGLMP_MAX_ENTANGLED_VALUE, abs=1e-9)
    assert res_me["violates_bell"] is True

    # Optimal Acin-Durt-Gisin-Latorre state: gamma = (sqrt(11) - sqrt(3)) / 2
    gamma = (np.sqrt(11.0) - np.sqrt(3.0)) / 2.0
    ket_opt = np.zeros(9, dtype=np.complex128)
    ket_opt[[0, 4, 8]] = [1.0, gamma, 1.0]
    rho_opt = _dm(ket_opt)
    res_opt = qi.cglmp_I3(rho_opt, n_starts=12)
    assert res_opt["I3_canonical"] == pytest.approx(qi.CGLMP_QUANTUM_MAX_VALUE, abs=1e-12)
    assert res_opt["I3_max"] == pytest.approx(qi.CGLMP_QUANTUM_MAX_VALUE, abs=1e-10)
    assert qi.cglmp_I3_pure_schmidt(gamma, 1.0, 1.0) == pytest.approx(
        qi.CGLMP_QUANTUM_MAX_VALUE, abs=1e-12
    )


def test_cglmp_channel_b_scalar_vv_and_permutation_optimization():
    # For X(0^+) -> V V with large f_L (e.g. f_L = 0.8), c_0 > c_+, so permuting
    # (|00>, |++>) onto edge slots strictly improves I_3 over canonical ordering!
    rho_high_fl = _channel_b_scalar_vv(f_l=0.8, delta=0.9)
    res = qi.cglmp_I3(rho_high_fl, n_starts=15, seed=5)
    c0 = np.sqrt(0.8)
    ct = np.sqrt(0.1)
    expected_schmidt_opt = qi.cglmp_I3_pure_schmidt(c0, ct, ct, optimize_permutation=True)
    expected_canonical_no_phase = qi.cglmp_I3_pure_schmidt(c0, ct, ct, optimize_permutation=False)
    assert expected_schmidt_opt > expected_canonical_no_phase + 0.1
    assert res["I3_max"] >= expected_schmidt_opt - 1e-8
    # Independence of delta for optimal I_3, negativity, and S(rho_V)
    rho_d0 = _channel_b_scalar_vv(f_l=0.4, delta=0.0)
    rho_d1 = _channel_b_scalar_vv(f_l=0.4, delta=1.23)
    assert qi.negativity(rho_d0, (3, 3)) == pytest.approx(qi.negativity(rho_d1, (3, 3)), abs=1e-12)
    assert qi.von_neumann_entropy(qi.reduced_density_matrix(rho_d0, (3, 3), 0)) == pytest.approx(
        qi.von_neumann_entropy(qi.reduced_density_matrix(rho_d1, (3, 3), 0)), abs=1e-12
    )
    assert qi.cglmp_I3(rho_d0, n_starts=10)["I3_max"] == pytest.approx(
        qi.cglmp_I3(rho_d1, n_starts=10)["I3_max"], abs=1e-8
    )

    # Full SU(3) x SU(3) optimization strictly beats Schmidt-permutation bound off the optimal points:
    # e.g. rank-2 Bell state f_L=0 (2.2962 > 2.0) and f_L=0.85 (2.2915 > 2.0 > 1.7663)
    res_fl0 = qi.cglmp_I3(_channel_b_scalar_vv(f_l=0.0), n_starts=15, seed=7)
    assert res_fl0["I3_schmidt_pure"] == pytest.approx(2.0, abs=1e-12)
    assert res_fl0["I3_max"] == pytest.approx(2.296174, abs=1e-5)
    assert res_fl0["violates_bell"] is True

    res_fl85 = qi.cglmp_I3(_channel_b_scalar_vv(f_l=0.85), n_starts=15, seed=7)
    assert res_fl85["I3_schmidt_pure"] < 2.0
    assert res_fl85["I3_max"] == pytest.approx(2.291514, abs=1e-5)
    assert res_fl85["violates_bell"] is True

    res_fl1 = qi.cglmp_I3(_channel_b_scalar_vv(f_l=1.0), n_starts=15, seed=7)
    assert res_fl1["I3_max"] < 2.0
    assert res_fl1["violates_bell"] is False


def test_cglmp_isotropic_3x3_mixed_state():
    # Isotropic state rho(p) = p |Phi_3+><Phi_3+| + (1-p) I_9/9:
    # Since Tr(B_CGLMP) = 0, I_3(rho(p)) = p * I_3(|Phi_3+|), violating Bell iff p > 2 / I_3(|Phi_3+|) ~= 0.69615
    for p in [0.0, 0.5, 0.8, 1.0]:
        rho = _isotropic_3x3(p)
        res = qi.cglmp_I3(rho, n_starts=10, seed=3)
        expected = p * qi.CGLMP_MAX_ENTANGLED_VALUE
        assert res["I3_canonical"] == pytest.approx(expected, abs=1e-11)
        assert res["I3_max"] == pytest.approx(expected, abs=1e-7)


def test_cglmp_local_unitary_invariance():
    rng = np.random.default_rng(99)
    rho = _isotropic_3x3(0.85)
    # Apply random local unitaries U_A (x) U_B
    u_a = qi._random_unitary(3, rng)
    u_b = qi._random_unitary(3, rng)
    u_ab = np.kron(u_a, u_b)
    rho_rot = u_ab @ rho @ u_ab.conj().T
    res_rot = qi.cglmp_I3(rho_rot, n_starts=16, seed=19)
    assert res_rot["I3_max"] == pytest.approx(0.85 * qi.CGLMP_MAX_ENTANGLED_VALUE, abs=1e-6)


# ---------------------------------------------------------------------------
# 5. Stabilizer Rényi Entropy M_2 (Magic) tests
# ---------------------------------------------------------------------------

def test_weyl_heisenberg_group_orthogonality():
    for d in [2, 3, 4]:
        ops = qi.weyl_heisenberg_group(d)
        assert len(ops) == d ** 2
        for i, p_i in enumerate(ops):
            # Unitarity
            assert np.allclose(p_i.conj().T @ p_i, np.eye(d), atol=1e-12)
            for j, p_j in enumerate(ops):
                tr = np.trace(p_i.conj().T @ p_j)
                expected = float(d) if i == j else 0.0
                assert tr == pytest.approx(expected, abs=1e-12)


def test_magic_M2_stabilizer_and_maximally_mixed_states():
    # Maximally mixed states give M_2 = 0 for all dimensions
    for dims in [(2,), (3,), (2, 2), (3, 2), (3, 3)]:
        d = int(np.prod(dims))
        rho_mix = np.eye(d, dtype=np.complex128) / d
        assert qi.stabilizer_renyi_entropy_M2(rho_mix, dims) == pytest.approx(0.0, abs=1e-12)

    # Computational basis states (stabilizer states) give M_2 = 0
    for dims in [(2, 2), (3, 2), (3, 3)]:
        d = int(np.prod(dims))
        for k in [0, d // 2, d - 1]:
            ket = np.zeros(d, dtype=np.complex128)
            ket[k] = 1.0
            assert qi.stabilizer_renyi_entropy_M2(np.outer(ket, ket.conj()), dims) == pytest.approx(
                0.0, abs=1e-12
            )

    # All 2x2 Bell states are stabilizer states -> M_2 = 0
    for kind in ["phi+", "phi-", "psi+", "psi-"]:
        assert qi.stabilizer_renyi_entropy_M2(_bell_2x2(kind), (2, 2)) == pytest.approx(
            0.0, abs=1e-12
        )

    # 3x3 maximally entangled state |Phi_3+> is a qutrit stabilizer state (stabilized by XxX, ZxZ^2) -> M_2 = 0
    ket_me = np.zeros(9, dtype=np.complex128)
    ket_me[[0, 4, 8]] = 1.0 / np.sqrt(3.0)
    assert qi.stabilizer_renyi_entropy_M2(np.outer(ket_me, ket_me.conj()), (3, 3)) == pytest.approx(
        0.0, abs=1e-12
    )

    # Qutrit Fourier basis state |+> = (|0> + |1> + |2>)/sqrt(3) is a stabilizer state -> M_2 = 0
    ket_plus3 = np.ones(3, dtype=np.complex128) / np.sqrt(3.0)
    assert qi.stabilizer_renyi_entropy_M2(np.outer(ket_plus3, ket_plus3.conj()), (3,)) == pytest.approx(
        0.0, abs=1e-12
    )


def test_magic_M2_exact_analytical_magic_states_and_additivity():
    # Single-qubit T-state |T> = (|0> + e^{i pi/4} |1>) / sqrt(2): M_2 = ln(4/3)
    rho_t = _dm([1.0, np.exp(1j * np.pi / 4.0)])
    assert qi.stabilizer_renyi_entropy_M2(rho_t, (2,)) == pytest.approx(np.log(4.0 / 3.0), abs=1e-12)

    # Single-qubit maximally magical state (Bloch vector (1,1,1)/sqrt(3)): M_2 = ln(3/2)
    rho_m = 0.5 * (
        qi.SIGMA_I + (qi.SIGMA_X + qi.SIGMA_Y + qi.SIGMA_Z) / np.sqrt(3.0)
    )
    assert qi.stabilizer_renyi_entropy_M2(rho_m, (2,)) == pytest.approx(np.log(1.5), abs=1e-12)

    # Qutrit Strange state |S> = (|1> - |2>) / sqrt(2): exact max qutrit magic M_2 = ln 2
    rho_strange = _dm([0.0, 1.0, -1.0])
    assert qi.stabilizer_renyi_entropy_M2(rho_strange, (3,)) == pytest.approx(np.log(2.0), abs=1e-12)

    # Strict additivity under tensor product for 3x2: M_2(|S> (x) |T>) = ln 2 + ln(4/3) = ln(8/3)
    rho_3x2 = np.kron(rho_strange, rho_t)
    assert qi.stabilizer_renyi_entropy_M2(rho_3x2, (3, 2)) == pytest.approx(
        np.log(2.0) + np.log(4.0 / 3.0), abs=1e-12
    )

    # Strict additivity for mixed states too
    rho_mix_t = 0.7 * rho_t + 0.3 * np.eye(2) / 2.0
    rho_mix_s = 0.6 * rho_strange + 0.4 * np.eye(3) / 3.0
    m2_s = qi.stabilizer_renyi_entropy_M2(rho_mix_s, (3,))
    m2_t = qi.stabilizer_renyi_entropy_M2(rho_mix_t, (2,))
    m2_prod = qi.stabilizer_renyi_entropy_M2(np.kron(rho_mix_s, rho_mix_t), (3, 2))
    assert m2_prod == pytest.approx(m2_s + m2_t, abs=1e-12)


def test_magic_M2_clifford_invariance_and_nonnegativity():
    # Local Clifford gates: qubit Hadamard H and phase S; qutrit Fourier F_3, phase diag(1, 1, w), and basis permutations
    h_2 = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2.0)
    s_2 = np.diag([1.0, 1.0j])
    w = np.exp(2j * np.pi / 3.0)
    f_3 = np.array([[1, 1, 1], [1, w, w ** 2], [1, w ** 2, w]], dtype=np.complex128) / np.sqrt(3.0)
    # Qutrit phase gate P_3 = diag(1, 1, omega) satisfies P_3 X P_3^dag = omega^2 X Z (Clifford!)
    p_3 = np.diag([1.0, 1.0, w])
    # Transposition of basis states (0, 2, 1) is Clifford in d=3
    perm_3 = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.complex128)

    rng = np.random.default_rng(2026)
    a = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
    rho = a @ a.conj().T
    rho /= np.trace(rho)

    m2_orig = qi.stabilizer_renyi_entropy_M2(rho, (3, 2))
    assert m2_orig >= 0.0

    for c_3 in [f_3, p_3, perm_3, f_3 @ p_3]:
        for c_2 in [h_2, s_2, h_2 @ s_2]:
            u_cl = np.kron(c_3, c_2)
            rho_cl = u_cl @ rho @ u_cl.conj().T
            assert qi.stabilizer_renyi_entropy_M2(rho_cl, (3, 2)) == pytest.approx(
                m2_orig, abs=1e-11
            )

    # Check non-negativity across random mixed states in 2x2, 3x2, 3x3
    for dims in [(2, 2), (3, 2), (3, 3)]:
        d = dims[0] * dims[1]
        for _ in range(10):
            x = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
            r = x @ x.conj().T
            r /= np.trace(r)
            assert qi.stabilizer_renyi_entropy_M2(r, dims) >= -1e-12
