"""Shared Quantum Information Observables library for PHYS-2026-001.

Supports bipartite quantum states of arbitrary finite dimensions ``dims = (d_A, d_B)``,
with specialized Bell-nonlocality and entanglement routines for benchmark hadronic
spin/helicity Hilbert spaces:
  - 3 x 2 (spin-1 x spin-1/2, e.g. J/psi + p, D* + Lambda_c)
  - 3 x 3 (spin-1 x spin-1, e.g. J/psi + phi, D* + Dbar*, rho + rho)
  - 2 x 2 (spin-1/2 x spin-1/2, e.g. Lambda + Lambdabar, p + pbar)

Conventions
-----------
- Tensor product ordering: ``|i>_A (x) |j>_B`` corresponds to flat index ``i * d_B + j``,
  matching ``np.kron(A, B)`` and ``rho.reshape(d_A, d_B, d_A, d_B)``.
- For spin-1 (d = 3), the canonical helicity basis is ordered ``{|+1>, |0>, |-1>}``
  (indices ``0, 1, 2``).
- Entropies use the **natural logarithm** (nats) by default so that maximally mixed
  qubits/qutrits yield ``S = ln 2`` and ``S = ln 3``, respectively.
- 2nd-order Stabilizer Rényi Entropy (Magic ``M_2``) uses the normalized Weyl-Heisenberg
  / generalized Pauli formula valid for both pure and mixed states:
      ``M_2(rho) = -ln( sum_{P in G} |Tr(rho P)|^4 / (d * Tr(rho^2)) )``
  which satisfies ``M_2 >= 0`` for all valid density matrices, ``M_2 = 0`` for stabilizer
  states and the maximally mixed state ``I / d``, Clifford invariance, and additivity
  under tensor products.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Fundamental matrices and operators
# ---------------------------------------------------------------------------

SIGMA_I = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.complex128)
SIGMA_X = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SIGMA_Y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
SIGMA_Z = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
PAULI_VEC = (SIGMA_X, SIGMA_Y, SIGMA_Z)
PAULI_GROUP_2 = (SIGMA_I, SIGMA_X, SIGMA_Y, SIGMA_Z)

# Exact analytical constants for CGLMP I_3 (Collins et al. PRL 88, 040404 (2002);
# Acin, Durt, Gisin, Latorre PRA 65, 052325 (2002))
CGLMP_CLASSICAL_BOUND = 2.0
CGLMP_MAX_ENTANGLED_VALUE = 4.0 * (3.0 + 2.0 * np.sqrt(3.0)) / 9.0  # ~ 2.87293335
CGLMP_QUANTUM_MAX_VALUE = 1.0 + np.sqrt(11.0 / 3.0)  # ~ 2.91485422
CHSH_CLASSICAL_BOUND = 2.0
CHSH_TSIRELSON_BOUND = 2.0 * np.sqrt(2.0)


def _as_complex_matrix(rho: np.ndarray) -> np.ndarray:
    arr = np.asarray(rho, dtype=np.complex128)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1] or arr.shape[0] < 1:
        raise ValueError(f"Expected a non-empty square 2D matrix, got shape {arr.shape}.")
    return arr


def _validate_dims(rho: np.ndarray, dims: Tuple[int, int]) -> Tuple[int, int]:
    if len(dims) != 2:
        raise ValueError(f"Expected bipartite dims=(d_A, d_B), got {dims}.")
    d_a, d_b = int(dims[0]), int(dims[1])
    if d_a < 1 or d_b < 1:
        raise ValueError(f"Subsystem dimensions must be positive integers, got {dims}.")
    if rho.shape != (d_a * d_b, d_a * d_b):
        raise ValueError(
            f"Density matrix shape {rho.shape} incompatible with dims={dims} "
            f"(expected {(d_a * d_b, d_a * d_b)})."
        )
    return d_a, d_b


# ---------------------------------------------------------------------------
# 1. State validation
# ---------------------------------------------------------------------------

def check_rho(rho: np.ndarray, atol: float = 1e-9) -> Dict[str, Any]:
    """Inspect a candidate density matrix and return detailed validity diagnostics.

    Parameters
    ----------
    rho : np.ndarray
        Candidate density matrix of shape ``(d, d)``.
    atol : float, optional
        Absolute tolerance for Hermiticity, unit trace, and positive semidefiniteness.

    Returns
    -------
    dict
        Keys: ``valid``, ``finite``, ``hermitian``, ``unit_trace``, ``psd``,
        ``trace``, ``min_eigenvalue``, ``max_hermiticity_error``.
    """
    arr = _as_complex_matrix(rho)
    finite = bool(np.all(np.isfinite(arr)))
    if not finite:
        return {
            "valid": False,
            "finite": False,
            "hermitian": False,
            "unit_trace": False,
            "psd": False,
            "trace": complex(np.nan),
            "min_eigenvalue": float(np.nan),
            "max_hermiticity_error": float(np.nan),
        }

    max_herm_err = float(np.max(np.abs(arr - arr.conj().T)))
    hermitian = bool(max_herm_err <= atol)

    tr = complex(np.trace(arr))
    unit_trace = bool(abs(tr - 1.0) <= atol)

    rho_h = 0.5 * (arr + arr.conj().T)
    evals = np.linalg.eigvalsh(rho_h)
    min_eig = float(evals[0])
    psd = bool(min_eig >= -atol)

    return {
        "valid": bool(finite and hermitian and unit_trace and psd),
        "finite": finite,
        "hermitian": hermitian,
        "unit_trace": unit_trace,
        "psd": psd,
        "trace": tr,
        "min_eigenvalue": min_eig,
        "max_hermiticity_error": max_herm_err,
    }


def validate_rho(
    rho: np.ndarray,
    atol: float = 1e-9,
    raise_on_error: bool = True,
) -> bool:
    """Validate Hermiticity, unit trace, and positive semidefiniteness of ``rho``.

    Parameters
    ----------
    rho : np.ndarray
        Candidate density matrix of shape ``(d, d)``.
    atol : float, optional
        Absolute tolerance (default ``1e-9``).
    raise_on_error : bool, optional
        If ``True`` (default), raise ``ValueError`` with diagnostic details when invalid.
        If ``False``, return ``False`` instead of raising.

    Returns
    -------
    bool
        ``True`` if ``rho`` is a valid physical density matrix within ``atol``.
    """
    info = check_rho(rho, atol=atol)
    if info["valid"]:
        return True
    if raise_on_error:
        reasons = []
        if not info["finite"]:
            reasons.append("non-finite entries")
        if not info["hermitian"]:
            reasons.append(f"not Hermitian (max|rho - rho^dag| = {info['max_hermiticity_error']:.3e})")
        if not info["unit_trace"]:
            reasons.append(f"trace != 1 (Tr(rho) = {info['trace']})")
        if not info["psd"]:
            reasons.append(f"not positive semidefinite (min_eig = {info['min_eigenvalue']:.3e})")
        raise ValueError("Invalid density matrix: " + "; ".join(reasons))
    return False


# ---------------------------------------------------------------------------
# 2. Partial transpose, negativity, partial trace, entropy, purity
# ---------------------------------------------------------------------------

def partial_transpose(
    rho: np.ndarray,
    dims: Tuple[int, int],
    sys: int = 0,
) -> np.ndarray:
    """Compute the partial transpose of a bipartite matrix with respect to subsystem ``sys``.

    Parameters
    ----------
    rho : np.ndarray
        Bipartite matrix of shape ``(d_A * d_B, d_A * d_B)``.
    dims : tuple of (int, int)
        Subsystem dimensions ``(d_A, d_B)``.
    sys : {0, 1}, optional
        Subsystem to transpose: ``0`` for A (``rho^{T_A}``), ``1`` for B (``rho^{T_B}``).

    Returns
    -------
    np.ndarray
        Partially transposed matrix of shape ``(d_A * d_B, d_A * d_B)``.
    """
    arr = _as_complex_matrix(rho)
    d_a, d_b = _validate_dims(arr, dims)
    rho4 = arr.reshape(d_a, d_b, d_a, d_b)
    if sys == 0:
        pt4 = rho4.transpose(2, 1, 0, 3)
    elif sys == 1:
        pt4 = rho4.transpose(0, 3, 2, 1)
    else:
        raise ValueError(f"sys must be 0 or 1 for a bipartite system, got {sys}.")
    return pt4.reshape(d_a * d_b, d_a * d_b)


def negativity(rho: np.ndarray, dims: Tuple[int, int], atol: float = 1e-9) -> float:
    """Compute the entanglement negativity ``N(rho) = (||rho^{T_A}||_1 - 1) / 2``.

    Equals the sum of absolute values of negative eigenvalues of ``rho^{T_A}``.
    """
    arr = _as_complex_matrix(rho)
    validate_rho(arr, atol=atol)
    rho_pt = partial_transpose(arr, dims=dims, sys=0)
    rho_pt_h = 0.5 * (rho_pt + rho_pt.conj().T)
    evals = np.linalg.eigvalsh(rho_pt_h)
    neg = 0.5 * (float(np.sum(np.abs(evals))) - 1.0)
    return float(max(0.0, neg))


def logarithmic_negativity(
    rho: np.ndarray,
    dims: Tuple[int, int],
    base: Optional[float] = None,
    atol: float = 1e-9,
) -> float:
    """Compute logarithmic negativity ``E_N(rho) = ln(1 + 2 N(rho))`` (or log base ``base``)."""
    neg = negativity(rho, dims=dims, atol=atol)
    val = float(np.log1p(2.0 * neg))
    if base is not None:
        val /= float(np.log(base))
    return val


def reduced_density_matrix(
    rho: np.ndarray,
    dims: Tuple[int, int],
    keep: int = 0,
) -> np.ndarray:
    """Compute the reduced density matrix by tracing out the complementary subsystem.

    Parameters
    ----------
    rho : np.ndarray
        Bipartite density matrix of shape ``(d_A * d_B, d_A * d_B)``.
    dims : tuple of (int, int)
        Subsystem dimensions ``(d_A, d_B)``.
    keep : {0, 1}, optional
        Subsystem to keep: ``0`` returns ``rho_A = Tr_B(rho)`` of shape ``(d_A, d_A)``;
        ``1`` returns ``rho_B = Tr_A(rho)`` of shape ``(d_B, d_B)``.
    """
    arr = _as_complex_matrix(rho)
    d_a, d_b = _validate_dims(arr, dims)
    rho4 = arr.reshape(d_a, d_b, d_a, d_b)
    if keep == 0:
        return np.einsum("abcb->ac", rho4)
    if keep == 1:
        return np.einsum("abac->bc", rho4)
    raise ValueError(f"keep must be 0 or 1 for a bipartite system, got {keep}.")


def von_neumann_entropy(
    rho_sub: np.ndarray,
    base: Optional[float] = None,
    atol: float = 1e-9,
) -> float:
    """Compute von Neumann entropy ``S(rho) = -Tr(rho ln rho)`` (natural log by default).

    Parameters
    ----------
    rho_sub : np.ndarray
        Density matrix of shape ``(d, d)``.
    base : float or None, optional
        Logarithm base. ``None`` (default) uses natural logarithm (nats).
        Pass ``2.0`` for bits/ebits.
    atol : float, optional
        Validation tolerance.
    """
    arr = _as_complex_matrix(rho_sub)
    validate_rho(arr, atol=atol)
    rho_h = 0.5 * (arr + arr.conj().T)
    evals = np.linalg.eigvalsh(rho_h)
    pos = evals[evals > 1e-15]
    ent = float(-np.sum(pos * np.log(pos)))
    if base is not None:
        ent /= float(np.log(base))
    return float(max(0.0, ent))


def purity(rho: np.ndarray, atol: float = 1e-9) -> float:
    """Compute the purity ``gamma(rho) = Tr(rho^2)`` in ``[1/d, 1]``."""
    arr = _as_complex_matrix(rho)
    validate_rho(arr, atol=atol)
    val = float(np.real(np.trace(arr @ arr)))
    return float(np.clip(val, 0.0, 1.0 + atol))


# ---------------------------------------------------------------------------
# 3. 2 x 2 Entanglement & Horodecki CHSH criterion
# ---------------------------------------------------------------------------

def concurrence_2x2(rho: np.ndarray, atol: float = 1e-9) -> float:
    """Compute Wootters concurrence ``C(rho)`` for a 2 x 2 density matrix.

    Uses the numerically stable Hermitian square-root formulation:
        ``M = sqrt(rho) (sigma_y (x) sigma_y) rho^* (sigma_y (x) sigma_y) sqrt(rho)``
    whose eigenvalues ``mu_1 >= mu_2 >= mu_3 >= mu_4 >= 0`` satisfy
    ``lambda_k = sqrt(mu_k)`` and ``C(rho) = max(0, lambda_1 - lambda_2 - lambda_3 - lambda_4)``.
    """
    arr = _as_complex_matrix(rho)
    if arr.shape != (4, 4):
        raise ValueError(f"concurrence_2x2 requires a 4x4 matrix, got shape {arr.shape}.")
    validate_rho(arr, atol=atol)

    rho_h = 0.5 * (arr + arr.conj().T)
    evals, evecs = np.linalg.eigh(rho_h)
    evals = np.maximum(evals, 0.0)
    sqrt_rho = (evecs * np.sqrt(evals)) @ evecs.conj().T

    sy_sy = np.kron(SIGMA_Y, SIGMA_Y)
    rho_tilde = sy_sy @ rho_h.conj() @ sy_sy
    m_mat = sqrt_rho @ rho_tilde @ sqrt_rho
    m_mat = 0.5 * (m_mat + m_mat.conj().T)
    m_evals = np.linalg.eigvalsh(m_mat)
    lams = np.sqrt(np.maximum(m_evals[::-1], 0.0))
    return float(max(0.0, lams[0] - lams[1] - lams[2] - lams[3]))


def correlation_matrix_2x2(rho: np.ndarray, atol: float = 1e-9) -> np.ndarray:
    """Compute the 3x3 Pauli correlation tensor ``C_{ij} = Tr[rho (sigma_i (x) sigma_j)]``."""
    arr = _as_complex_matrix(rho)
    if arr.shape != (4, 4):
        raise ValueError(f"correlation_matrix_2x2 requires a 4x4 matrix, got shape {arr.shape}.")
    validate_rho(arr, atol=atol)

    c_mat = np.empty((3, 3), dtype=np.float64)
    for i, si in enumerate(PAULI_VEC):
        for j, sj in enumerate(PAULI_VEC):
            c_mat[i, j] = float(np.real(np.trace(arr @ np.kron(si, sj))))
    return c_mat


def horodecki_m12(rho: np.ndarray, atol: float = 1e-9) -> float:
    """Compute the Horodecki Bell-CHSH parameter ``m_12(rho) = mu_1 + mu_2`` for 2 x 2 states.

    Here ``mu_1 >= mu_2 >= mu_3`` are the eigenvalues of ``C^T C`` where
    ``C_{ij} = Tr[rho (sigma_i (x) sigma_j)]``. The maximal CHSH Bell value is
    ``B_max = 2 * sqrt(m_12)``, with CHSH violation iff ``m_12 > 1``.
    """
    c_mat = correlation_matrix_2x2(rho, atol=atol)
    svals = np.linalg.svd(c_mat, compute_uv=False)
    return float(svals[0] ** 2 + svals[1] ** 2)


def chsh_max_2x2(rho: np.ndarray, atol: float = 1e-9) -> float:
    """Compute maximal CHSH Bell expectation ``B_max = 2 * sqrt(m_12(rho))`` for 2 x 2 states."""
    return float(2.0 * np.sqrt(max(0.0, horodecki_m12(rho, atol=atol))))


# ---------------------------------------------------------------------------
# 4. 3 x 2 Subspace CHSH optimization over SU(3)/U(2) = CP^2
# ---------------------------------------------------------------------------

def _isometry_from_normal(n: np.ndarray) -> np.ndarray:
    """Build a 3x2 isometry V (V^dag V = I_2) spanning the orthogonal complement of unit vector n."""
    n = np.asarray(n, dtype=np.complex128)
    norm = np.linalg.norm(n)
    if norm == 0.0:
        raise ValueError("Normal vector must be non-zero.")
    n = n / norm

    # Pick the coordinate basis vector least aligned with n for numerical stability
    idx = int(np.argmin(np.abs(n)))
    e1 = np.zeros(3, dtype=np.complex128)
    e1[idx] = 1.0
    v1 = e1 - np.vdot(n, e1) * n
    v1 /= np.linalg.norm(v1)

    # Third orthonormal vector via complex cross product: conj(n x v1) is orthogonal to both n and v1
    v2 = np.conj(np.cross(n, v1))
    v2 /= np.linalg.norm(v2)
    return np.column_stack([v1, v2])


def _project_3x2_subspace(
    rho: np.ndarray,
    v_iso: np.ndarray,
    min_prob: float = 1e-9,
) -> Tuple[Optional[np.ndarray], float]:
    """Project a 3x2 state onto a 2x2 subspace via V: C^2 -> C^3."""
    op = np.kron(v_iso, SIGMA_I)  # (6, 4)
    rho_unnorm = op.conj().T @ rho @ op
    prob = float(np.real(np.trace(rho_unnorm)))
    if prob < min_prob:
        return None, prob
    rho_v = rho_unnorm / prob
    rho_v = 0.5 * (rho_v + rho_v.conj().T)
    return rho_v, prob


def _m12_fast_2x2(rho_v: np.ndarray) -> float:
    """Fast m_12 computation on an already-validated 4x4 Hermitian density matrix."""
    c_mat = np.empty((3, 3), dtype=np.float64)
    for i, si in enumerate(PAULI_VEC):
        for j, sj in enumerate(PAULI_VEC):
            c_mat[i, j] = float(np.real(np.einsum("ab,ba->", rho_v, np.kron(si, sj))))
    svals = np.linalg.svd(c_mat, compute_uv=False)
    return float(svals[0] ** 2 + svals[1] ** 2)


def chsh_subspace_3x2(
    rho: np.ndarray,
    n_starts: int = 32,
    seed: int = 42,
    min_prob: float = 1e-9,
    atol: float = 1e-9,
) -> Dict[str, Any]:
    """Compute optimal 2 x 2 subspace CHSH value for a 3 x 2 (qutrit x qubit) state.

    Because ``m_12(rho_V)`` is invariant under local ``U(2)`` basis changes on the
    projected qubit ``V -> V U``, the maximization over all isometries ``V: C^2 -> C^3``
    (``V^dag V = I_2``) depends only on the 2D subspace ``range(V) = n^perp``, i.e. on
    the 1D normal ray ``[n] in CP^2 = SU(3)/U(2)``.

    Computes BOTH:
      1. Exact projections onto the three physical coordinate/helicity pairs
         ``(0, 1)``, ``(0, 2)``, ``(1, 2)`` (corresponding to ``n = e_2, e_1, e_0``).
      2. Full global optimization over ``CP^2 = SU(3)/U(2)`` using deterministic
         high-symmetry seeds + Haar-random multi-start Powell/Nelder-Mead refinement.

    Parameters
    ----------
    rho : np.ndarray
        6 x 6 density matrix of a 3 x 2 bipartite system.
    n_starts : int, optional
        Number of additional Haar-random starting points in ``CP^2`` (default 32).
    seed : int, optional
        RNG seed for deterministic reproducibility (default 42).
    min_prob : float, optional
        Minimum projection probability ``Tr[(V V^dag (x) I_2) rho]`` required to consider
        a subspace physically populated (default ``1e-9``).
    atol : float, optional
        Validation tolerance for ``rho``.

    Returns
    -------
    dict
        Keys:
        - ``B_max``: global optimum ``max_V 2 sqrt(m_12(rho_V))`` over ``SU(3)/U(2)``
        - ``m12_max``: corresponding ``m_12``
        - ``prob_opt``: projection probability of the optimal subspace
        - ``V_opt``: optimal 3x2 isometry ``V``
        - ``n_opt``: unit normal vector ``n`` orthogonal to ``range(V_opt)``
        - ``B_pairs``: dict mapping ``(i, j)`` in ``{(0, 1), (0, 2), (1, 2)}`` to
          ``{"B": float, "m12": float, "prob": float}``
        - ``B_pairs_max``: maximum ``B`` among the three coordinate helicity pairs
        - ``best_pair``: tuple ``(i, j)`` attaining ``B_pairs_max``
        - ``violates_bell``: ``bool(B_max > 2.0 + 1e-9)``
    """
    from scipy.optimize import minimize

    arr = _as_complex_matrix(rho)
    _validate_dims(arr, (3, 2))
    validate_rho(arr, atol=atol)
    rho_h = 0.5 * (arr + arr.conj().T)

    # 1. Exact coordinate/helicity pairs: (0,1) -> n=e_2; (0,2) -> n=e_1; (1,2) -> n=e_0
    pair_specs = [
        ((0, 1), np.array([0.0, 0.0, 1.0], dtype=np.complex128)),
        ((0, 2), np.array([0.0, 1.0, 0.0], dtype=np.complex128)),
        ((1, 2), np.array([1.0, 0.0, 0.0], dtype=np.complex128)),
    ]
    b_pairs: Dict[Tuple[int, int], Dict[str, float]] = {}
    best_pair = (0, 1)
    best_pair_b = -1.0

    best_m12 = -1.0
    best_n = np.array([0.0, 0.0, 1.0], dtype=np.complex128)
    best_prob = 0.0

    for pair, n_vec in pair_specs:
        v_pair = np.zeros((3, 2), dtype=np.complex128)
        v_pair[pair[0], 0] = 1.0
        v_pair[pair[1], 1] = 1.0
        rho_v, prob = _project_3x2_subspace(rho_h, v_pair, min_prob=min_prob)
        if rho_v is None:
            m12_val = 0.0
            b_val = 0.0
        else:
            m12_val = _m12_fast_2x2(rho_v)
            b_val = float(2.0 * np.sqrt(max(0.0, m12_val)))
        b_pairs[pair] = {"B": b_val, "m12": m12_val, "prob": prob}
        if b_val > best_pair_b:
            best_pair_b = b_val
            best_pair = pair
        if rho_v is not None and m12_val > best_m12:
            best_m12 = m12_val
            best_n = n_vec.copy()
            best_prob = prob

    # 2. Full SU(3)/U(2) = CP^2 optimization
    # Parameterize n = (x0 + i y0, x1 + i y1, x2 + i y2) / ||...|| (smooth, singularity-free)
    def eval_n(n_vec: np.ndarray) -> Tuple[float, float]:
        norm = float(np.linalg.norm(n_vec))
        if norm < 1e-12:
            return 0.0, 0.0
        v_iso = _isometry_from_normal(n_vec / norm)
        rho_v, prob = _project_3x2_subspace(rho_h, v_iso, min_prob=min_prob)
        if rho_v is None:
            return 0.0, prob
        return _m12_fast_2x2(rho_v), prob

    def objective(x: np.ndarray) -> float:
        n_vec = x[:3] + 1j * x[3:]
        m12_val, prob = eval_n(n_vec)
        if prob < min_prob:
            return 1.0  # penalty for unpopulated subspace
        return -m12_val

    # High-symmetry deterministic seeds + Haar-random seeds
    seed_normals: List[np.ndarray] = [
        np.array([1.0, 0.0, 0.0], dtype=np.complex128),
        np.array([0.0, 1.0, 0.0], dtype=np.complex128),
        np.array([0.0, 0.0, 1.0], dtype=np.complex128),
        np.array([1.0, 1.0, 0.0], dtype=np.complex128) / np.sqrt(2.0),
        np.array([1.0, -1.0, 0.0], dtype=np.complex128) / np.sqrt(2.0),
        np.array([1.0, 1.0j, 0.0], dtype=np.complex128) / np.sqrt(2.0),
        np.array([1.0, 0.0, 1.0], dtype=np.complex128) / np.sqrt(2.0),
        np.array([1.0, 0.0, -1.0], dtype=np.complex128) / np.sqrt(2.0),
        np.array([1.0, 0.0, 1.0j], dtype=np.complex128) / np.sqrt(2.0),
        np.array([0.0, 1.0, 1.0], dtype=np.complex128) / np.sqrt(2.0),
        np.array([0.0, 1.0, -1.0], dtype=np.complex128) / np.sqrt(2.0),
        np.array([0.0, 1.0, 1.0j], dtype=np.complex128) / np.sqrt(2.0),
        np.array([1.0, 1.0, 1.0], dtype=np.complex128) / np.sqrt(3.0),
    ]
    rng = np.random.default_rng(seed)
    for _ in range(max(0, int(n_starts))):
        z = rng.normal(size=3) + 1j * rng.normal(size=3)
        z /= np.linalg.norm(z)
        seed_normals.append(z)

    # Evaluate all seeds first and refine the top candidates + all 3 basis seeds
    scored_seeds: List[Tuple[float, np.ndarray]] = []
    for n_vec in seed_normals:
        m12_val, prob = eval_n(n_vec)
        if prob >= min_prob:
            scored_seeds.append((m12_val, n_vec))
            if m12_val > best_m12:
                best_m12 = m12_val
                best_n = n_vec / np.linalg.norm(n_vec)
                best_prob = prob

    scored_seeds.sort(key=lambda item: item[0], reverse=True)
    # Refine top 10 distinct seeds (or all if fewer)
    refine_pool = [item[1] for item in scored_seeds[:10]]
    # Always include the 3 basis normals in refinement pool if populated
    for n_basis in seed_normals[:3]:
        _, prob = eval_n(n_basis)
        if prob >= min_prob:
            refine_pool.append(n_basis)

    for n0 in refine_pool:
        x0 = np.concatenate([n0.real, n0.imag])
        res = minimize(
            objective,
            x0,
            method="Powell",
            options={"xtol": 1e-8, "ftol": 1e-10, "maxiter": 500},
        )
        # Polish with Nelder-Mead
        res2 = minimize(
            objective,
            res.x,
            method="Nelder-Mead",
            options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 600},
        )
        for cand_x in (res.x, res2.x):
            n_cand = cand_x[:3] + 1j * cand_x[3:]
            norm = float(np.linalg.norm(n_cand))
            if norm < 1e-12:
                continue
            n_cand /= norm
            m12_val, prob = eval_n(n_cand)
            if prob >= min_prob and m12_val > best_m12:
                best_m12 = m12_val
                best_n = n_cand
                best_prob = prob

    if best_m12 < 0.0:
        best_m12 = 0.0
    v_opt = _isometry_from_normal(best_n)
    b_max = float(2.0 * np.sqrt(max(0.0, best_m12)))
    return {
        "B_max": b_max,
        "m12_max": float(best_m12),
        "prob_opt": float(best_prob),
        "V_opt": v_opt,
        "n_opt": best_n,
        "B_pairs": b_pairs,
        "B_pairs_max": float(max(0.0, best_pair_b)),
        "best_pair": best_pair,
        "violates_bell": bool(b_max > CHSH_CLASSICAL_BOUND + 1e-9),
    }


# ---------------------------------------------------------------------------
# 5. 3 x 3 CGLMP I_3 Bell operator and local-unitary optimization
# ---------------------------------------------------------------------------

def cglmp_bell_operator() -> np.ndarray:
    """Construct the exact 9 x 9 CGLMP I_3 Bell operator (Collins et al. PRL 88, 040404 (2002)).

    Uses the standard optimal Fourier-shifted measurement bases:
        ``|k>_{A,a} = (1/sqrt(3)) sum_{j=0}^2 exp(2 pi i j (k + alpha_a) / 3) |j>``
        ``|l>_{B,b} = (1/sqrt(3)) sum_{j=0}^2 exp(2 pi i j (-l + beta_b) / 3) |j>``
    with ``alpha_1 = 0, alpha_2 = 1/2, beta_1 = 1/4, beta_2 = -1/4``, and Bell expression:
        ``I_3 = [P(A_1=B_1) + P(B_1=A_2+1) + P(A_2=B_2) + P(B_2=A_1)]``
        ``    - [P(A_1=B_1-1) + P(B_1=A_2) + P(A_2=B_2-1) + P(B_2=A_1-1)]`` (mod 3).

    In the canonical basis ``{|0>, |1>, |2>}^{x 2}`` (helicity ``{|+1>, |0>, |-1>}^{x 2}``):
      - Classical LHV bound: ``I_3 <= 2``
      - Maximally entangled state ``(|00> + |11> + |22>) / sqrt(3)``:
        ``I_3 = 4(3 + 2 sqrt(3)) / 9 ~= 2.87293335``
      - Maximal quantum state ``(|00> + gamma |11> + |22>) / sqrt(2 + gamma^2)`` with
        ``gamma = (sqrt(11) - sqrt(3)) / 2``:
        ``I_3 = 1 + sqrt(11/3) ~= 2.91485422``
    """
    alphas = (0.0, 0.5)
    betas = (0.25, -0.25)
    j = np.arange(3, dtype=np.float64)

    proj_a: List[List[np.ndarray]] = []
    for alpha in alphas:
        basis = []
        for k in range(3):
            ket = np.exp(2j * np.pi * j * (k + alpha) / 3.0) / np.sqrt(3.0)
            basis.append(np.outer(ket, ket.conj()))
        proj_a.append(basis)

    proj_b: List[List[np.ndarray]] = []
    for beta in betas:
        basis = []
        for l in range(3):
            ket = np.exp(2j * np.pi * j * (-l + beta) / 3.0) / np.sqrt(3.0)
            basis.append(np.outer(ket, ket.conj()))
        proj_b.append(basis)

    b_op = np.zeros((9, 9), dtype=np.complex128)
    for k in range(3):
        # Positive terms: A1=B1, B1=A2+1, A2=B2, B2=A1
        b_op += np.kron(proj_a[0][k], proj_b[0][k])
        b_op += np.kron(proj_a[1][k], proj_b[0][(k + 1) % 3])
        b_op += np.kron(proj_a[1][k], proj_b[1][k])
        b_op += np.kron(proj_a[0][k], proj_b[1][k])
        # Negative terms: A1=B1-1 (B1=A1+1), B1=A2, A2=B2-1 (B2=A2+1), B2=A1-1
        b_op -= np.kron(proj_a[0][k], proj_b[0][(k + 1) % 3])
        b_op -= np.kron(proj_a[1][k], proj_b[0][k])
        b_op -= np.kron(proj_a[1][k], proj_b[1][(k + 1) % 3])
        b_op -= np.kron(proj_a[0][k], proj_b[1][(k - 1) % 3])

    b_op = 0.5 * (b_op + b_op.conj().T)
    return b_op


_CGLMP_B_OP = cglmp_bell_operator()


def cglmp_I3_canonical(rho: np.ndarray, atol: float = 1e-9) -> float:
    """Evaluate canonical CGLMP expectation ``I_3 = Tr(rho B_CGLMP)`` without local optimization."""
    arr = _as_complex_matrix(rho)
    _validate_dims(arr, (3, 3))
    validate_rho(arr, atol=atol)
    return float(np.real(np.trace(arr @ _CGLMP_B_OP)))


def cglmp_I3_pure_schmidt(
    c_0: complex,
    c_plus: complex,
    c_minus: complex,
    optimize_permutation: bool = True,
) -> float:
    """Exact closed-form CGLMP I_3 for a Schmidt-diagonal pure 3 x 3 state.

    State: ``|psi> = c_0 |0,0> + c_plus |+1,+1> + c_minus |-1,-1>`` (normalized automatically
    if ``|c_0|^2 + |c_plus|^2 + |c_minus|^2 != 1``).

    In the canonical helicity ordering ``{|+1>, |0>, |-1>}``, removing relative phases via
    local diagonal unitaries yields:
        ``I_3 = 4 |c_plus| |c_minus| + (4 / sqrt(3)) |c_0| (|c_plus| + |c_minus|)``.

    If ``optimize_permutation=True`` (default), places the two largest Schmidt coefficients
    ``s_1 >= s_2`` on ``|+1,+1>`` and ``|-1,-1>`` and the smallest ``s_3`` on ``|0,0>``,
    maximizing the Schmidt-aligned value:
        ``I_3^{Schmidt} = 4 s_1 s_2 + (4 / sqrt(3)) s_3 (s_1 + s_2)``.
    """
    mags = np.array([abs(c_plus), abs(c_0), abs(c_minus)], dtype=np.float64)
    norm = float(np.linalg.norm(mags))
    if norm <= 0.0:
        raise ValueError("State amplitudes cannot all be zero.")
    mags /= norm
    if optimize_permutation:
        s_sorted = np.sort(mags)[::-1]  # s1 >= s2 >= s3
        s1, s2, s3 = s_sorted[0], s_sorted[1], s_sorted[2]
        return float(4.0 * s1 * s2 + (4.0 / np.sqrt(3.0)) * s3 * (s1 + s2))
    cp, c0, cm = mags[0], mags[1], mags[2]
    return float(4.0 * cp * cm + (4.0 / np.sqrt(3.0)) * c0 * (cp + cm))


def _random_unitary(d: int, rng: np.random.Generator) -> np.ndarray:
    """Sample a Haar-random d x d unitary matrix (Mezzadri QR algorithm)."""
    z = (rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))) / np.sqrt(2.0)
    q, r = np.linalg.qr(z)
    diag = np.diag(r)
    ph = diag / np.abs(diag)
    return q * ph


# Orthonormal traceless Hermitian basis of su(3) (Tr(T_a T_b) = delta_ab)
_SU3_BASIS = np.array(
    [
        [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
        [[0, -1j, 0], [1j, 0, 0], [0, 0, 0]],
        [[1, 0, 0], [0, -1, 0], [0, 0, 0]],
        [[0, 0, 1], [0, 0, 0], [1, 0, 0]],
        [[0, 0, -1j], [0, 0, 0], [1j, 0, 0]],
        [[0, 0, 0], [0, 0, 1], [0, 1, 0]],
        [[0, 0, 0], [0, 0, -1j], [0, 1j, 0]],
        [[1, 0, 0], [0, 1, 0], [0, 0, -2]],
    ],
    dtype=np.complex128,
)
_SU3_BASIS[:7] /= np.sqrt(2.0)
_SU3_BASIS[7] /= np.sqrt(6.0)


def _expm_herm3(h_mat: np.ndarray) -> np.ndarray:
    """Exact matrix exponential exp(i H) for a 3x3 Hermitian matrix H."""
    w, v = np.linalg.eigh(h_mat)
    return (v * np.exp(1j * w)) @ v.conj().T


def _riemannian_ascent_cglmp(
    rho: np.ndarray,
    b_op: np.ndarray,
    u_a0: np.ndarray,
    u_b0: np.ndarray,
    max_iter: int = 120,
    tol: float = 1e-13,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Maximize Tr((U_A (x) U_B) rho (U_A (x) U_B)^dag B) via Barzilai-Borwein Riemannian ascent.

    Uses exact Lie-algebra gradients:
        ``G_A = i Tr_B([rho_rot, B])``,  ``G_B = i Tr_A([rho_rot, B])``
    with spectral Barzilai-Borwein step sizing and non-monotone Armijo line search.
    """
    u_a = u_a0.copy()
    u_b = u_b0.copy()
    eye3 = np.eye(3, dtype=np.complex128)

    def eval_state(ua: np.ndarray, ub: np.ndarray) -> Tuple[float, np.ndarray]:
        u_ab = np.kron(ua, ub)
        rho_rot = u_ab @ rho @ u_ab.conj().T
        val = float(np.real(np.einsum("ij,ji->", rho_rot, b_op)))
        return val, rho_rot

    def grad_at(rho_rot: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        comm = rho_rot @ b_op - b_op @ rho_rot
        icomm4 = (1j * comm).reshape(3, 3, 3, 3)
        g_a = np.einsum("abcb->ac", icomm4)
        g_b = np.einsum("abac->bc", icomm4)
        g_a = 0.5 * (g_a + g_a.conj().T)
        g_b = 0.5 * (g_b + g_b.conj().T)
        g_a -= (np.trace(g_a) / 3.0) * eye3
        g_b -= (np.trace(g_b) / 3.0) * eye3
        gn2 = float(np.real(np.vdot(g_a, g_a) + np.vdot(g_b, g_b)))
        return g_a, g_b, gn2

    val, rho_rot = eval_state(u_a, u_b)
    g_a, g_b, grad_norm_sq = grad_at(rho_rot)
    step = 0.5
    recent_vals: List[float] = [val]
    best_val = val
    best_ua = u_a.copy()
    best_ub = u_b.copy()

    for it in range(max_iter):
        if grad_norm_sq < tol:
            break

        wa, va = np.linalg.eigh(g_a)
        wb, vb = np.linalg.eigh(g_b)
        va_dag_ua = va.conj().T @ u_a
        vb_dag_ub = vb.conj().T @ u_b

        ref_val = max(recent_vals[-5:])
        cur_step = step
        accepted = False
        for _ in range(20):
            ua_new = va @ (np.exp(1j * cur_step * wa)[:, None] * va_dag_ua)
            ub_new = vb @ (np.exp(1j * cur_step * wb)[:, None] * vb_dag_ub)
            val_new, rho_new = eval_state(ua_new, ub_new)
            if val_new >= ref_val + 1e-4 * cur_step * grad_norm_sq or val_new > best_val + 1e-14:
                g_a_new, g_b_new, gn2_new = grad_at(rho_new)
                # Alternating BB1 / BB2 step estimate
                dg_a = g_a - g_a_new
                dg_b = g_b - g_b_new
                sy = float(np.real(np.vdot(g_a, dg_a) + np.vdot(g_b, dg_b)))
                if sy > 1e-14:
                    if it % 2 == 0:
                        step = cur_step * grad_norm_sq / sy
                    else:
                        yy = float(np.real(np.vdot(dg_a, dg_a) + np.vdot(dg_b, dg_b)))
                        step = cur_step * sy / max(yy, 1e-14)
                    step = float(np.clip(step, 1e-3, 50.0))
                else:
                    step = min(4.0, cur_step * 1.5)

                u_a, u_b = ua_new, ub_new
                val, rho_rot = val_new, rho_new
                g_a, g_b, grad_norm_sq = g_a_new, g_b_new, gn2_new
                recent_vals.append(val)
                if val > best_val:
                    best_val = val
                    best_ua = u_a.copy()
                    best_ub = u_b.copy()
                accepted = True
                break
            cur_step *= 0.5
        if not accepted:
            break

    # Normalize determinant to 1 (SU(3)) without affecting expectation value
    for u_mat in (best_ua, best_ub):
        det = np.linalg.det(u_mat)
        if abs(det) > 0:
            u_mat *= det ** (-1.0 / 3.0)
    return best_val, best_ua, best_ub


def _polish_cglmp_bfgs(
    rho: np.ndarray,
    b_op: np.ndarray,
    u_a0: np.ndarray,
    u_b0: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """High-precision BFGS polish in local su(3) x su(3) exponential coordinates."""
    from scipy.optimize import minimize

    def unpack(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        h_a = np.tensordot(x[:8], _SU3_BASIS, axes=(0, 0))
        h_b = np.tensordot(x[8:], _SU3_BASIS, axes=(0, 0))
        return _expm_herm3(h_a) @ u_a0, _expm_herm3(h_b) @ u_b0

    def neg_val(x: np.ndarray) -> float:
        ua, ub = unpack(x)
        u_ab = np.kron(ua, ub)
        rho_rot = u_ab @ rho @ u_ab.conj().T
        return -float(np.real(np.einsum("ij,ji->", rho_rot, b_op)))

    res = minimize(
        neg_val,
        np.zeros(16, dtype=np.float64),
        method="BFGS",
        options={"gtol": 1e-10, "maxiter": 60},
    )
    ua, ub = unpack(res.x)
    for u_mat in (ua, ub):
        det = np.linalg.det(u_mat)
        if abs(det) > 0:
            u_mat *= det ** (-1.0 / 3.0)
    val = -float(res.fun)
    return val, ua, ub


def _schmidt_seed_unitaries(ket: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Build (U_A, U_B) aligning a 3x3 pure state's Schmidt vectors to optimal CGLMP ordering.

    Places largest two Schmidt coefficients on |00> and |22> and smallest on |11>.
    """
    psi_mat = ket.reshape(3, 3)
    u_svd, _, vh_svd = np.linalg.svd(psi_mat)
    perm = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.complex128)
    u_a = perm @ u_svd.conj().T
    u_b = perm @ vh_svd.conj()
    return u_a, u_b


def cglmp_I3(
    rho: np.ndarray,
    optimize: bool = True,
    n_starts: int = 20,
    seed: int = 42,
    atol: float = 1e-9,
) -> Dict[str, Any]:
    """Compute CGLMP I_3 Bell observable for a 3 x 3 (qutrit x qutrit) density matrix.

    Evaluates BOTH:
      1. Canonical-basis expectation ``I3_canonical = Tr(rho B_CGLMP)``.
      2. Local-unitary optimized maximum
         ``I3_max = max_{U_A, U_B in SU(3)} Tr(rho (U_A (x) U_B)^dag B_CGLMP (U_A (x) U_B))``
         (when ``optimize=True``), seeded with:
           - canonical identity and basis permutations,
           - exact Schmidt alignment of dominant eigenstates of ``rho``,
           - ``n_starts`` Haar-random ``U(3) x U(3)`` starts refined by spectral
             Barzilai-Borwein Riemannian ascent on ``SU(3) x SU(3)`` followed by BFGS polish.

    Note: Even for Schmidt-diagonal pure states ``|psi> = c_0|00> + c_+|++> + c_-|-->``,
    continuous ``SU(3) x SU(3)`` optimization is always executed because ``B_CGLMP`` has
    non-zero couplings outside ``span{|00>, |11>, |22>}`` that can strictly beat the
    Schmidt-permutation bound (e.g. rank-2 Bell states reach ``I_3 ~= 2.2962 > 2.0``).

    Parameters
    ----------
    rho : np.ndarray
        9 x 9 density matrix.
    optimize : bool, optional
        If ``True`` (default), perform local-unitary maximization over ``SU(3) x SU(3)``.
        If ``False``, only compute ``I3_canonical`` (returned also as ``I3_max``).
    n_starts : int, optional
        Number of Haar-random restarts for numerical optimization (default 20).
    seed : int, optional
        RNG seed for reproducibility (default 42).
    atol : float, optional
        Validation tolerance for ``rho``.

    Returns
    -------
    dict
        Keys: ``I3_canonical``, ``I3_max``, ``U_A``, ``U_B``, ``violates_bell``,
        ``I3_schmidt_pure`` (exact Schmidt-permutation formula if state is pure within
        ``1e-8``, else ``None``).
    """
    arr = _as_complex_matrix(rho)
    _validate_dims(arr, (3, 3))
    validate_rho(arr, atol=atol)
    rho_h = 0.5 * (arr + arr.conj().T)

    i3_canon = float(np.real(np.trace(rho_h @ _CGLMP_B_OP)))
    eye3 = np.eye(3, dtype=np.complex128)

    if not optimize:
        return {
            "I3_canonical": i3_canon,
            "I3_max": i3_canon,
            "U_A": eye3,
            "U_B": eye3,
            "violates_bell": bool(i3_canon > CGLMP_CLASSICAL_BOUND + 1e-9),
            "I3_schmidt_pure": None,
        }

    # Check eigenstructure for pure-state Schmidt reference & smart seeds
    evals, evecs = np.linalg.eigh(rho_h)
    idx_desc = np.argsort(evals)[::-1]
    evals = evals[idx_desc]
    evecs = evecs[:, idx_desc]

    is_pure = bool(evals[0] > 1.0 - 1e-8)
    i3_schmidt_pure: Optional[float] = None
    if is_pure:
        svals = np.linalg.svd(evecs[:, 0].reshape(3, 3), compute_uv=False)
        i3_schmidt_pure = float(
            4.0 * svals[0] * svals[1] + (4.0 / np.sqrt(3.0)) * svals[2] * (svals[0] + svals[1])
        )

    # Build deterministic + Haar-random seed pairs (U_A, U_B)
    seeds: List[Tuple[np.ndarray, np.ndarray]] = [(eye3, eye3)]

    anti = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.complex128)
    seeds.append((eye3, anti))
    seeds.append((anti, eye3))

    for perm_idx in ((0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1)):
        p_mat = np.zeros((3, 3), dtype=np.complex128)
        for r, c in enumerate(perm_idx):
            p_mat[r, c] = 1.0
        seeds.append((p_mat, p_mat))

    # Schmidt seeds from up to top 3 populated eigenstates
    for k in range(min(3, len(evals))):
        if evals[k] > 1e-4:
            ua_s, ub_s = _schmidt_seed_unitaries(evecs[:, k])
            seeds.append((ua_s, ub_s))

    rng = np.random.default_rng(seed)
    for _ in range(max(0, int(n_starts))):
        seeds.append((_random_unitary(3, rng), _random_unitary(3, rng)))

    candidates: List[Tuple[float, np.ndarray, np.ndarray]] = [(i3_canon, eye3.copy(), eye3.copy())]
    for ua0, ub0 in seeds:
        val, ua_opt, ub_opt = _riemannian_ascent_cglmp(
            rho_h, _CGLMP_B_OP, ua0, ub0, max_iter=120, tol=1e-13
        )
        candidates.append((val, ua_opt, ub_opt))

    candidates.sort(key=lambda item: item[0], reverse=True)
    best_val, best_ua, best_ub = candidates[0]

    # Polish the top 2 candidates with high-precision BFGS in local exponential coordinates
    for val_c, ua_c, ub_c in candidates[:2]:
        val_p, ua_p, ub_p = _polish_cglmp_bfgs(rho_h, _CGLMP_B_OP, ua_c, ub_c)
        if val_p > best_val:
            best_val, best_ua, best_ub = val_p, ua_p, ub_p

    return {
        "I3_canonical": i3_canon,
        "I3_max": float(best_val),
        "U_A": best_ua,
        "U_B": best_ub,
        "violates_bell": bool(best_val > CGLMP_CLASSICAL_BOUND + 1e-9),
        "I3_schmidt_pure": i3_schmidt_pure,
    }


# ---------------------------------------------------------------------------
# 6. Stabilizer Rényi Entropy M_2 (Magic) via Weyl-Heisenberg / Pauli group
# ---------------------------------------------------------------------------

def weyl_heisenberg_group(d: int) -> List[np.ndarray]:
    """Generate the ``d^2`` generalized Pauli / Weyl-Heisenberg operators for dimension ``d``.

    - For ``d = 2``: returns ``[I, sigma_x, sigma_y, sigma_z]``.
    - For ``d >= 3`` (including ``d = 3``): returns ``{X^a Z^b : a, b in 0..d-1}`` where
      ``X |j> = |(j + 1) mod d>`` and ``Z |j> = omega^j |j>``, ``omega = exp(2 pi i / d)``.
    """
    if d < 1:
        raise ValueError(f"Dimension d must be >= 1, got {d}.")
    if d == 1:
        return [np.ones((1, 1), dtype=np.complex128)]
    if d == 2:
        return list(PAULI_GROUP_2)

    omega = np.exp(2j * np.pi / d)
    x_op = np.zeros((d, d), dtype=np.complex128)
    for j in range(d):
        x_op[(j + 1) % d, j] = 1.0
    z_op = np.diag([omega ** j for j in range(d)])

    x_pows = [np.eye(d, dtype=np.complex128)]
    z_pows = [np.eye(d, dtype=np.complex128)]
    for _ in range(1, d):
        x_pows.append(x_pows[-1] @ x_op)
        z_pows.append(z_pows[-1] @ z_op)

    ops: List[np.ndarray] = []
    for a in range(d):
        for b in range(d):
            ops.append(x_pows[a] @ z_pows[b])
    return ops


_WH_CACHE: Dict[int, np.ndarray] = {}


def _get_wh_stack(d: int) -> np.ndarray:
    """Cached (d^2, d, d) array of Weyl-Heisenberg operators for subsystem dimension d."""
    if d not in _WH_CACHE:
        _WH_CACHE[d] = np.stack(weyl_heisenberg_group(d), axis=0)
    return _WH_CACHE[d]


def stabilizer_renyi_entropy_M2(
    rho: np.ndarray,
    dims: Sequence[int],
    atol: float = 1e-9,
) -> float:
    """Compute the 2nd-order Stabilizer Rényi Entropy (Magic ``M_2``).

    Uses the Weyl-Heisenberg / generalized Pauli group ``G = G_{d_1} (x) ... (x) G_{d_k}``
    of cardinality ``d^2`` (where ``d = prod(dims)``) and the mixed-state normalized
    Leone-Oliviero-Hamma formula:

        ``M_2(rho) = -ln( sum_{P in G} |Tr(rho P)|^4 / (d * Tr(rho^2)) )``
                   ``= -ln( sum_{P in G} |Tr(rho P)|^4 / sum_{P in G} |Tr(rho P)|^2 )``.

    Properties
    ----------
    - Reduces to ``-ln( (1/d) sum_P |<psi|P|psi>|^4 )`` for pure states (``Tr(rho^2) = 1``).
    - ``M_2(rho) >= 0`` for every valid density matrix (since ``|Tr(rho P)| <= 1``).
    - ``M_2 = 0`` for all stabilizer states AND the maximally mixed state ``I_d / d``.
    - Invariant under all local and global Clifford unitaries (and basis permutations).
    - Strictly additive under tensor products: ``M_2(rho_A (x) rho_B) = M_2(rho_A) + M_2(rho_B)``.

    Parameters
    ----------
    rho : np.ndarray
        Density matrix of shape ``(d, d)`` where ``d = prod(dims)``.
    dims : int or sequence of int
        Subsystem dimensions, e.g. ``(3, 2)``, ``(3, 3)``, ``(2, 2)``, or ``(3,)`` / ``3``.
    atol : float, optional
        Validation tolerance for ``rho``.
    """
    arr = _as_complex_matrix(rho)
    if isinstance(dims, (int, np.integer)):
        dim_tuple = (int(dims),)
    else:
        dim_tuple = tuple(int(x) for x in dims)
    if len(dim_tuple) == 0 or any(x < 1 for x in dim_tuple):
        raise ValueError(f"dims must contain positive integers, got {dims}.")
    total_d = int(np.prod(dim_tuple))
    if arr.shape != (total_d, total_d):
        raise ValueError(
            f"Density matrix shape {arr.shape} incompatible with dims={dim_tuple} "
            f"(expected {(total_d, total_d)})."
        )
    validate_rho(arr, atol=atol)
    rho_h = 0.5 * (arr + arr.conj().T)

    # Fast exact contraction without allocating huge Kronecker stacks
    if len(dim_tuple) == 1:
        ops = _get_wh_stack(dim_tuple[0])  # (d^2, d, d)
        traces = np.einsum("ij,pji->p", rho_h, ops)
    elif len(dim_tuple) == 2:
        d_a, d_b = dim_tuple
        ops_a = _get_wh_stack(d_a)  # (d_a^2, d_a, d_a)
        ops_b = _get_wh_stack(d_b)  # (d_b^2, d_b, d_b)
        rho4 = rho_h.reshape(d_a, d_b, d_a, d_b)
        # Tr[rho (P_A (x) P_B)] = sum_{a,b,c,d} rho4[a,b,c,d] * P_A[c,a] * P_B[d,b]
        tmp = np.einsum("abcd,pca->pbd", rho4, ops_a)
        traces = np.einsum("pbd,qdb->pq", tmp, ops_b).ravel()
    else:
        # General multipartite fallback via iterative tensor contraction
        ops_list = [_get_wh_stack(di) for di in dim_tuple]
        cur = ops_list[0]
        for nxt in ops_list[1:]:
            # Kronecker product of operator stacks
            cur = np.einsum("pij,qkl->pqikjl", cur, nxt).reshape(
                cur.shape[0] * nxt.shape[0],
                cur.shape[1] * nxt.shape[1],
                cur.shape[2] * nxt.shape[2],
            )
        traces = np.einsum("ij,pji->p", rho_h, cur)

    abs2 = np.abs(traces) ** 2
    sum_abs4 = float(np.sum(abs2 ** 2))
    denom = float(total_d * np.real(np.trace(rho_h @ rho_h)))
    ratio = sum_abs4 / denom
    # Clamp tiny numerical overshoot above 1.0 (e.g. 1 + 1e-15)
    ratio = min(1.0, max(ratio, 1e-300))
    return float(max(0.0, -np.log(ratio)))


__all__ = [
    "SIGMA_I",
    "SIGMA_X",
    "SIGMA_Y",
    "SIGMA_Z",
    "PAULI_VEC",
    "PAULI_GROUP_2",
    "CGLMP_CLASSICAL_BOUND",
    "CGLMP_MAX_ENTANGLED_VALUE",
    "CGLMP_QUANTUM_MAX_VALUE",
    "CHSH_CLASSICAL_BOUND",
    "CHSH_TSIRELSON_BOUND",
    "check_rho",
    "validate_rho",
    "partial_transpose",
    "negativity",
    "logarithmic_negativity",
    "reduced_density_matrix",
    "von_neumann_entropy",
    "purity",
    "concurrence_2x2",
    "correlation_matrix_2x2",
    "horodecki_m12",
    "chsh_max_2x2",
    "chsh_subspace_3x2",
    "cglmp_bell_operator",
    "cglmp_I3_canonical",
    "cglmp_I3_pure_schmidt",
    "cglmp_I3",
    "weyl_heisenberg_group",
    "stabilizer_renyi_entropy_M2",
]
