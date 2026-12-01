"""Shared linear-algebra helpers reproducing Mata semantics (one copy for the package)."""

from __future__ import annotations

import numpy as np
from scipy.linalg import lapack

_EPS = float(np.finfo(float).eps)  # Mata epsilon(1)


def mm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """``A @ B`` without numpy's floating-point-flag warnings.  numpy 2.2 with Apple
    Accelerate raises spurious divide/overflow/invalid warnings from BLAS matmul on finite
    inputs (the product is exact-equal to an einsum); genuine non-finite results still show
    up as inf/NaN in the returned array, as Mata's missing values would."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        return A @ B


def mata_rank(A: np.ndarray) -> float:
    """Mata ``rank(A)`` with the default tolerance: the number of singular values greater
    than ``n * s_max * epsilon(1)``, ``n`` = number of singular values
    (rank.mata + rank_from_singular_values.mata)."""
    s = np.linalg.svd(A, compute_uv=False)
    n = s.shape[0]
    if n == 0:
        return 0.0
    if not np.isfinite(s[0]):
        return np.nan
    reltol = n * s[0] * _EPS
    if s[0] <= reltol:
        return 0.0
    return float(np.count_nonzero(s > reltol))


def luinv(A: np.ndarray) -> np.ndarray:
    """Mata ``luinv(A)``: LU-based inverse; an all-missing (NaN) matrix if ``A`` contains
    missing values or is singular.

    Mata's singularity rule (verified in Stata 19 by probing 2x2/3x3 diagonal matrices):
    after LU with partial pivoting, ``A`` is singular if any ``|U[i,i]| <= eta`` with
    ``eta = 1e-13 * trace(abs(U)) / n``.  LAPACK ``dgetrf`` / ``dgetri`` (what numpy and
    Mata both call) do the factorization and inversion.  No exception handling: the
    singular case is an explicit branch, mirroring Mata's missing-matrix return.
    """
    A = np.asarray(A, dtype=float)
    n = A.shape[0]
    nan_out = np.full(A.shape, np.nan)
    if n == 0:
        return A.copy()
    if not np.all(np.isfinite(A)):
        return nan_out
    lu, piv, info = lapack.dgetrf(A)
    if info < 0:
        raise ValueError(f"dgetrf: illegal argument {-info}")
    d = np.abs(np.diag(lu))
    eta = 1e-13 * d.sum() / n
    if info > 0 or np.any(d <= eta):
        return nan_out
    inv, info2 = lapack.dgetri(lu, piv)
    if info2 != 0:
        return nan_out
    return inv


def lexorder(M: np.ndarray) -> np.ndarray:
    """Mata ``order(M, 1..cols(M))``: stable lexicographic row order, first column slowest.

    Facet codes are small positive integers, so the columns are packed into one int64
    mixed-radix key and sorted once (stable); this is the same permutation as
    ``np.lexsort`` and several times faster.  Falls back to ``np.lexsort`` for
    non-integral or negative values, or if the key would overflow.
    """
    n, c = M.shape
    if c == 0:
        return np.arange(n)
    if c == 1:
        return np.argsort(M[:, 0], kind="stable")
    if n and np.all(M >= 0) and np.all(M == np.floor(M)):
        base = M.max(axis=0).astype(np.float64) + 1.0
        if float(np.prod(base)) < 2.0**62:
            key = np.zeros(n, dtype=np.int64)
            for j in range(c):
                key = key * np.int64(base[j]) + M[:, j].astype(np.int64)
            return np.argsort(key, kind="stable")
    return np.lexsort(tuple(M[:, j] for j in range(c - 1, -1, -1)))


def group_ids(M: np.ndarray) -> tuple[np.ndarray, int, np.ndarray]:
    """Groups of identical rows of ``M`` (non-negative integer codes), numbered in
    lexicographic order of the rows (first column slowest), as Mata ``order`` + scan.

    Returns ``(ids, n_groups, first)``: the 0-based group of each row, the number of groups
    and, per group, the index of its first row.  Rows are packed into one int64 key; groups
    are numbered through a lookup table when the key range is small (O(n), no sort), else
    with ``np.unique``.
    """
    n, c = M.shape
    if n == 0:
        return np.zeros(0, dtype=np.intp), 0, np.zeros(0, dtype=np.intp)
    if c == 0:
        return np.zeros(n, dtype=np.intp), 1, np.zeros(1, dtype=np.intp)
    key = None
    if np.all(M >= 0) and np.all(M == np.floor(M)):
        base = M.max(axis=0).astype(np.float64) + 1.0
        span = float(np.prod(base))
        if span < 2.0**62:
            key = np.zeros(n, dtype=np.int64)
            for j in range(c):
                key = key * np.int64(base[j]) + M[:, j].astype(np.int64)
    if key is not None and span <= max(4.0 * n, 2.0**20):
        seen = np.zeros(int(span), dtype=bool)
        seen[key] = True
        rank = np.cumsum(seen, dtype=np.intp) - 1
        ids = rank[key]
        ng = int(rank[-1]) + 1
    else:
        if key is None:
            _, ids = np.unique(M, axis=0, return_inverse=True)
        else:
            _, ids = np.unique(key, return_inverse=True)
        ids = ids.ravel().astype(np.intp)
        ng = int(ids.max()) + 1
    first = np.empty(ng, dtype=np.intp)
    first[ids[::-1]] = np.arange(n - 1, -1, -1, dtype=np.intp)
    return ids, ng, first
