"""Unbalanced G-study: centred CP terms, K coefficients and the CP linear system.

CP-terms (C-terms) method of Brennan (2001, Sec. 11.1.3) for designs with missing or unequal
cells, with each CP term centred at its own mean (mvgstudy 1.5.2).  For each effect ``beta``
the centred CP matrix over the unweighted ``beta``-cell means ``ybar_b`` is

    CP*(beta) = sum_b (ybar_b - u_beta)(ybar_b - u_beta)',  u_beta = mean_b ybar_b,

with expectation ``E CP*(beta) = sum_alpha K*[beta, alpha] Sigma(alpha)``, where

    K*[beta, alpha] = sum_(b,a) (n_ba / n_b)^2 - (1 / n_beta) sum_a (sum_b n_ba / n_b)^2

over the observed cells ``(b, a)`` of the union of the facets of ``beta`` and ``alpha``
(``n_ba`` their sizes, ``n_b`` the size of ``beta``-cell ``b``, ``n_beta`` the number of
observed ``beta`` cells).  The first sum is Brennan's Eq. 11.37.  Stacking the CP* matrices
and solving the m x m system gives every covariance component at once; there is no
grand-mean equation.  Centring makes the estimator exactly invariant to adding a constant to
the outcomes (the uncentred terms of 1.5.1 were not, under imbalance) and leaves balanced
results equal to the ANOVA (SSCP) path.  If ``K*`` is rank-deficient the caller falls back to
the harmonic-mean SSCP approximation (``cp_solved`` stays 0).

These functions are Engine methods (first argument ``self``) ported from the Mata class;
``# mata:<lines>`` anchors refer to ``mvgstudy.mata`` v1.5.1, ``# mata152:<lines>`` to
v1.5.2.  Cache contract used here (filled by ``self._cache_cellmeans``):

* ``cmcache[key]``: ``ncells x (nfac + k)`` array, the 1-based cell codes (columns in the
  key's token order) followed by the cell means; rows in lexicographic cell order.  For
  ``key == ""`` the ``1 x k`` grand mean.
* ``szcache[key]``: the ``ncells`` cell sizes (``""``: the number of observations).
"""

from __future__ import annotations

import numpy as np

from ._linalg import luinv as _mata_luinv
from ._linalg import mata_rank as _mata_rank
from ._linalg import group_ids
from ._linalg import mm as _mm

_EPS = float(np.finfo(float).eps)  # Mata epsilon(1)


def _tokens_flat(effect: str) -> list[str]:
    """Mata ``tokens(subinstr(subinstr(effect, "|", " "), "#", " "))``."""
    return effect.replace("|", " ").replace("#", " ").split()


def _entry(self, key: str) -> np.ndarray:
    """``cmcache[key]`` as a 2-D array (the grand mean may be stored 1-D)."""
    return np.atleast_2d(np.asarray(self.cmcache[key], dtype=float))


def _subsets(items: list[str]) -> list[list[str]]:
    """Subsets of ``items`` in Mata bitmask order (b = 0 .. 2^n - 1, bit j <-> items[j])."""
    out = []
    n = len(items)
    for b in range(2**n):
        out.append([items[j] for j in range(n) if (b >> j) & 1])
    return out


# --------------------------------------------------------------------------------------
# df (Moebius on observed cell counts)
# --------------------------------------------------------------------------------------
# mata:683-752
def get_df_unbalanced(self):
    """Degrees of freedom from observed cell counts.

    Crossed ``alpha``: ``sum_{S subset alpha} (-1)^{|alpha|-|S|} ncells(S)`` with
    ``ncells(empty) = 1``.  Nested ``A|C``: ``sum_{S subset A} (-1)^{|A|-|S|}
    ncells(S union C)`` (equals ``n_all - n_nesting`` when ``A`` is one facet).
    """
    m = len(self.effects)
    df = np.full(m, np.nan)
    for i in range(m):
        eff = self.effects[i]
        if "|" in eff:
            groups = eff.split("|")  # Mata tokens(eff, "|"): toks[1], toks[3], ...
            nested_facs = groups[0].replace("#", " ").split()
            nesting_facs: list[str] = []
            for g in groups[1:]:
                nesting_facs = nesting_facs + g.replace("#", " ").split()
            df_val_d = 0.0
            for beta_d in _subsets(nested_facs):
                sign_d = (-1.0) ** (len(nested_facs) - len(beta_d))
                key_d = self._canonical_key(beta_d + nesting_facs)
                self._cache_cellmeans(key_d)
                if key_d == "":
                    df_val_d = df_val_d + sign_d * 1
                else:
                    df_val_d = df_val_d + sign_d * _entry(self, key_d).shape[0]
            df[i] = df_val_d
        else:
            active_facets = eff.replace("#", " ").split()
            nfacets_alpha = len(active_facets)
            df_val = 0.0
            for beta_facets in _subsets(active_facets):
                sign = (-1.0) ** (nfacets_alpha - len(beta_facets))
                if len(beta_facets) == 0:
                    df_val = df_val + sign * 1
                else:
                    beta_str = self._canonical_key(beta_facets)
                    self._cache_cellmeans(beta_str)
                    df_val = df_val + sign * _entry(self, beta_str).shape[0]
            df[i] = df_val
    self.df = df


# --------------------------------------------------------------------------------------
# Observed CP matrices
# --------------------------------------------------------------------------------------
# mata152:1811-1826
def get_cp_all(self):
    """``cpcache[effect] = Mc' Mc`` with ``Mc`` the unweighted cell means of the effect's
    flat facet set centred at their (unweighted) column means; keyed by the raw effect
    string."""
    self.cpcache = {}
    for eff in self.effects:
        fkey = self._flat_key(eff)
        self._cache_cellmeans(fkey)
        Mc = self._get_means_only(fkey)
        Mc = Mc - Mc.mean(axis=0)
        self.cpcache[eff] = _mm(Mc.T, Mc)


# --------------------------------------------------------------------------------------
# K coefficients
# --------------------------------------------------------------------------------------
# mata152:1829-1840
def get_cp_coefficients(self):
    """Build the m x m coefficient matrix ``K_mat[i, j] = K*[beta_i, alpha_j]``.

    ``K*[beta, alpha]`` depends on the effects only through their flat facet sets, so values
    are memoized on the pair of flat keys within one call (exactly the same numbers).
    """
    m = len(self.effects)
    K_mat = np.zeros((m, m))
    fkeys = [self._flat_key(e) for e in self.effects]
    memo: dict[tuple[str, str], float] = {}
    for i in range(m):
        for j in range(m):
            pair = (fkeys[i], fkeys[j])
            if pair not in memo:
                memo[pair] = self._kcoef_beta_alpha(self.effects[i], self.effects[j])
            K_mat[i, j] = memo[pair]
    self.K_mat = K_mat


def _cached_groups(self, key: str, E: np.ndarray, cols: list[int]):
    """``group_ids(E[:, cols])`` for the cell table ``cmcache[key]``, memoized for as long
    as the engine keeps the same ``cmcache`` (its entries never change once built)."""
    owner = getattr(self, "_gid_cache", None)
    if owner is None or owner[0] is not self.cmcache:
        owner = (self.cmcache, {})
        self._gid_cache = owner
    k = (key, tuple(cols))
    hit = owner[1].get(k)
    if hit is None:
        hit = group_ids(E[:, cols])
        owner[1][k] = hit
    return hit


# mata152:1845-1878
def _kcoef_beta_alpha(self, beta, alpha):
    """``K*[beta, alpha] = sum_(b,a) (n_ba/n_b)^2 - (1/n_beta) sum_a (sum_b n_ba/n_b)^2``
    over the observed cells ``(b, a)`` of ``flat(beta) U flat(alpha)``.

    Columns of the cell cache are looked up by facet name, so nothing depends on the order
    of ``self.facets`` (S20).  Cells are grouped by sorting on their codes; group sums are
    sequential within each group, as Mata's ``panelsum``.
    """
    flat_a = self._flat_facets(alpha)
    flat_b = self._flat_facets(beta)
    gamma = self._setdiff(flat_a, flat_b)
    bg_key = self._canonical_key(flat_b + gamma)  # = beta's key when gamma is empty
    self._cache_cellmeans(bg_key)
    E = _entry(self, bg_key)
    sz = np.asarray(self.szcache[bg_key], dtype=float).ravel()
    bcol = self._find_facet_cols_in_key(flat_b, bg_key)
    acol = self._find_facet_cols_in_key(flat_a, bg_key)

    # n_b for each (b,a) cell: group the (b,a) cells by their beta codes
    gb, n_beta, _ = _cached_groups(self, bg_key, E, bcol)  # beta-cell id of each (b,a) cell
    nbs = np.bincount(gb, weights=sz, minlength=n_beta)   # n_b
    r = sz / nbs[gb]                            # n_ba / n_b

    # S_a = sum_b n_ba / n_b for each alpha cell
    ga, n_alpha, _ = _cached_groups(self, bg_key, E, acol)
    S = np.bincount(ga, weights=r, minlength=n_alpha)

    return float(np.sum(r**2) - np.sum(S**2) / n_beta)


# --------------------------------------------------------------------------------------
# Solve
# --------------------------------------------------------------------------------------


# mata152:1902-1942
def solve_cp_system(self):
    """Solve ``K* X = CP*_stack`` and store ``covcomps["emcp<i>"]`` (1-based i);
    ``cp_solved = 1``.  If ``rank(K*) < m`` (Mata's default SVD tolerance) nothing is
    stored, ``cp_solved = 0`` and a note is recorded (the caller then takes the
    harmonic-mean SSCP fallback)."""
    m = len(self.effects)
    k = self.Y_data.shape[1]

    # Row-major vec of each CP matrix: column (v-1)k + vp  <->  [v, vp]
    CP_stack = np.empty((m, k * k))
    for i in range(m):
        CP_stack[i, :] = np.asarray(self.cpcache[self.effects[i]], dtype=float).reshape(k * k)

    K = np.asarray(self.K_mat, dtype=float)
    rk = _mata_rank(K)
    if rk < K.shape[0]:  # NaN rank compares False, as Mata's missing does
        if not self.quiet_:
            self.notes.append(
                "Warning: CP-terms coefficient matrix is rank-deficient; falling back to "
                "harmonic-mean approximation." + _rank_deficient_detail(self, K)
            )
        self.cp_solved = 0
        return

    X_all = _mm(_mata_luinv(K), CP_stack)

    self.covcomps = {}
    for i in range(m):
        self.covcomps[f"emcp{i + 1}"] = X_all[i, :].reshape(k, k).copy()

    self.cp_solved = 1


# mata152:1892-1899
def force_cp_solve(self):
    """Re-estimate the loaded data through the CP-terms path whatever the balance of the
    design (test hook: balanced data must give the SSCP-path components).  Overwrites
    ``covcomps``, ``K_mat`` and ``cp_solved``."""
    self.cmcache = {}
    self.szcache = {}
    self.get_cp_all()
    self.get_cp_coefficients()
    self.solve_cp_system()


def _rank_deficient_detail(self, K: np.ndarray) -> str:
    """Name the effects whose K columns are involved in the linear dependence (Python-only
    addition to the Mata message)."""
    _, s, vt = np.linalg.svd(K)
    tol = K.shape[0] * s[0] * _EPS
    null = vt[s <= tol, :]
    if null.shape[0] == 0:
        return ""
    w = np.abs(null).max(axis=0)
    names = list(self.effects)
    inv = [names[j] for j in range(len(names)) if w[j] > 1e-8]
    return f" Linearly dependent K columns: {', '.join(inv)}."


# --------------------------------------------------------------------------------------
# Key and token helpers
# --------------------------------------------------------------------------------------
# mata:1704-1709
def _flat_key(self, effect):
    """Canonical key (facets in engine order, ``#``-joined) of all tokens of ``effect``."""
    return self._canonical_key(_tokens_flat(effect))


# mata:1712-1715
def _flat_facets(self, effect):
    """Sorted unique facet tokens of ``effect`` (``|`` and ``#`` stripped)."""
    return sorted(set(_tokens_flat(effect)))


# mata:1718-1732
def _setdiff(self, A, B):
    """Elements of ``A`` not in ``B``, in ``A`` order."""
    return [a for a in A if a not in B]


# mata:1736-1751
def _find_facet_cols_in_key(self, flat_b, bg_key):
    """0-based position of each facet of ``flat_b`` among the tokens of ``bg_key`` (the
    index columns of ``cmcache[bg_key]``); -1 where absent (Mata: missing)."""
    bg_facets = bg_key.replace("#", " ").split()
    cidx = []
    for f in flat_b:
        c = -1
        for j, g in enumerate(bg_facets):
            if f == g:
                c = j  # Mata keeps the last match
        cidx.append(c)
    return cidx


# mata:1763-1772
def _get_means_only(self, key):
    """The means columns of ``cmcache[key]`` (index columns stripped)."""
    if key == "":
        return _entry(self, key)
    entry = _entry(self, key)
    n_fac_cols = len(key.replace("#", " ").split())
    return entry[:, n_fac_cols:]
