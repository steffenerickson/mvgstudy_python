"""Unbalanced G-study: analogous TP terms, cross-pattern CP terms and missing(pairwise).

mvgstudy 1.6.0 (Stata) / 0.2.0 (Python); spec ``release_1_6/spec/SPEC_16.md``.

**Listwise, unbalanced (TP terms; Henderson's Method 1, Brennan 2001, Sec. 11.1.2).** For each
effect ``beta`` with observed cells ``b`` of size ``n_b`` and mean vectors ``ybar_b``

    T(beta) = sum_b n_b (ybar_b - ybar)(ybar_b - ybar)',
    E T(beta) = sum_alpha K_T[beta, alpha] Sigma(alpha),
    K_T[beta, alpha] = sum_(b,a) n_ba^2 / n_b - sum_a n_a^2 / n,

over the observed cells ``(b, a)`` of the union of the facets of ``beta`` and ``alpha``.  The
m x m system gives every covariance component at once.  The estimator is unbiased, invariant
to adding a constant, and equals the ANOVA (SSCP) path on balanced data.  If ``K_T`` is
rank-deficient the caller falls back to the harmonic-mean SSCP approximation (``cp_solved``
stays 0).  Versions up to 0.1.0 (Stata 1.5.2) used centred CP terms here.

**Pairwise (rule iii).** Outcomes with identical row sets form a block estimated as above by
a scratch engine; the covariance of two outcomes in different blocks uses the centred
cross-pattern CP terms of :func:`cpx` (Brennan 2001, Sec. 11.1.3), with a fallback to the
listwise estimator on the jointly observed rows (:func:`estimate_pairwise`).

These functions are Engine methods (first argument ``self``) ported from the Mata class;
``# mata:<lines>`` anchors refer to ``mvgstudy.mata`` v1.5.1, ``# mata152:<lines>`` to
v1.5.2, ``# mata16:`` to v1.6.0 (function names, as line numbers move).  Cache contract
used here (filled by ``self._cache_cellmeans``):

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
# TP terms (mata16: get_tp_all, get_tp_coefficients, _kcoef_tp)
# --------------------------------------------------------------------------------------
def get_tp_all(self):
    """``cpcache[effect] = (M * n)' M`` with ``M`` the cell means of the effect's flat facet
    set minus the grand mean and ``n`` the cell sizes (the TP term with ``T(mu) = 0``)."""
    self.cpcache = {}
    ybar = self.Y_data.mean(axis=0)
    for eff in self.effects:
        fkey = self._flat_key(eff)
        self._cache_cellmeans(fkey)
        M = self._get_means_only(fkey) - ybar
        sz = np.asarray(self.szcache[fkey], dtype=float).reshape(-1, 1)
        self.cpcache[eff] = _mm((M * sz).T, M)


def get_tp_coefficients(self):
    """``K_mat[i, j] = K_T[beta_i, alpha_j]``, memoized on the pair of flat keys."""
    m = len(self.effects)
    K_mat = np.zeros((m, m))
    fkeys = [self._flat_key(e) for e in self.effects]
    memo: dict[tuple[str, str], float] = {}
    for i in range(m):
        for j in range(m):
            pair = (fkeys[i], fkeys[j])
            if pair not in memo:
                memo[pair] = self._kcoef_tp(self.effects[i], self.effects[j])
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


def _kcoef_tp(self, beta, alpha):
    """``K_T[beta, alpha] = sum_(b,a) n_ba^2 / n_b - sum_a n_a^2 / n`` over the observed
    cells ``(b, a)`` of ``flat(beta) U flat(alpha)``; columns looked up by name (S20)."""
    flat_a = self._flat_facets(alpha)
    flat_b = self._flat_facets(beta)
    gamma = self._setdiff(flat_a, flat_b)
    bg_key = self._canonical_key(flat_b + gamma)  # = beta's key when gamma is empty
    self._cache_cellmeans(bg_key)
    E = _entry(self, bg_key)
    sz = np.asarray(self.szcache[bg_key], dtype=float).ravel()
    bcol = self._find_facet_cols_in_key(flat_b, bg_key)
    gb, n_beta, _ = _cached_groups(self, bg_key, E, bcol)
    nbs = np.bincount(gb, weights=sz, minlength=n_beta)   # n_b
    a_key = self._canonical_key(flat_a)
    self._cache_cellmeans(a_key)
    sza = np.asarray(self.szcache[a_key], dtype=float).ravel()
    return float(np.sum(sz**2 / nbs[gb]) - np.sum(sza**2) / self.Y_data.shape[0])


# --------------------------------------------------------------------------------------
# Cross-pattern CP terms and missing(pairwise) (mata16: _mvg_cpx, estimate_pairwise)
# --------------------------------------------------------------------------------------
def colmeans(Y: np.ndarray) -> np.ndarray:
    """Column means over the nonmissing values of each column (Mata ``_mvg_colmeans``)."""
    Y = np.atleast_2d(np.asarray(Y, dtype=float))
    out = np.full(Y.shape[1], np.nan)
    for j in range(Y.shape[1]):
        v = Y[~np.isnan(Y[:, j]), j]
        if v.size:
            out[j] = v.mean()
    return out


def _ids(Zs: np.ndarray) -> np.ndarray:
    """0-based cell id (lexicographic in the columns of ``Zs``) of every row."""
    g, _, _ = group_ids(Zs)
    return np.asarray(g, dtype=np.int64)


def cpx(Z: np.ndarray, yv: np.ndarray, yw: np.ndarray, effects: list[str],
        facets: list[str]) -> tuple[np.ndarray, np.ndarray] | None:
    """Centred cross-pattern CP terms for one outcome pair.

    ``yv``/``yw`` hold NaN where the outcome is not observed; ``Z`` holds the facet codes of
    all rows.  For effect ``beta``, ``C`` = cells observed for both outcomes and ``m_bv`` the
    mean of ``v`` over its rows in cell ``b``:

        CP*_vw(beta)  = sum_{b in C} (m_bv - u_v)(m_bw - u_w),   u_v = mean_{b in C} m_bv
        K*_vw[beta,a] = sum_{b in C} sum_a p_bva p_bwa
                        - (1/|C|) sum_a (sum_b p_bva)(sum_b p_bwa),
        p_bva = (# rows of v in b and a) / (# rows of v in b).

    Returns ``(K, q)`` or ``None`` when some effect has no common cell.  With identical row
    sets this is exactly the 1.5.2 centred CP estimator.
    """
    m = len(effects)
    mv = ~np.isnan(yv)
    mw = ~np.isnan(yw)
    xv = np.where(mv, yv - yv[mv].mean(), 0.0)
    xw = np.where(mw, yw - yw[mw].mean(), 0.0)
    cols = {e: [facets.index(f) for f in facets if f in _tokens_flat(e)] for e in effects}
    K = np.full((m, m), np.nan)
    q = np.full(m, np.nan)
    for i in range(m):
        cb = cols[effects[i]]
        idb = _ids(Z[:, cb])
        G = int(idb.max()) + 1
        nbv = np.bincount(idb, weights=mv.astype(float), minlength=G)
        nbw = np.bincount(idb, weights=mw.astype(float), minlength=G)
        inC = (nbv > 0) & (nbw > 0)
        nC = int(inC.sum())
        if nC == 0:
            return None
        mbv = np.bincount(idb, weights=xv, minlength=G)[inC] / nbv[inC]
        mbw = np.bincount(idb, weights=xw, minlength=G)[inC] / nbw[inC]
        q[i] = float(np.sum((mbv - mbv.mean()) * (mbw - mbw.mean())))
        for j in range(m):
            ca = cols[effects[j]]
            cu = sorted(set(cb) | set(ca))
            idbg = _ids(Z[:, cu])
            ida = _ids(Z[:, ca])
            Gbg = int(idbg.max()) + 1
            bmap = np.zeros(Gbg, dtype=np.int64)
            amap = np.zeros(Gbg, dtype=np.int64)
            bmap[idbg] = idb
            amap[idbg] = ida
            cv = np.bincount(idbg, weights=mv.astype(float), minlength=Gbg)
            cw = np.bincount(idbg, weights=mw.astype(float), minlength=Gbg)
            with np.errstate(invalid="ignore", divide="ignore"):
                pv = np.where(inC[bmap], cv / nbv[bmap], 0.0)
                pw = np.where(inC[bmap], cw / nbw[bmap], 0.0)
            Ga = int(ida.max()) + 1
            Sv = np.bincount(amap, weights=pv, minlength=Ga)
            Sw = np.bincount(amap, weights=pw, minlength=Ga)
            K[i, j] = float(np.sum(pv * pw) - np.sum(Sv * Sw) / nC)
    return K, q


_PW_LABEL = {0: "balanced (ANOVA)", 1: "unbalanced (analogous TP terms)",
             4: "harmonic-mean approximation (fallback)"}
_PW_PAIR = {2: "cross-pattern CP terms (Brennan, 2001, Sec. 11.1.3)",
            3: "fallback: listwise estimator on the jointly observed rows",
            4: "fallback: harmonic-mean approximation on the jointly observed rows"}


def _sub_engine(self, Y, Z, varlist):
    """A quiet listwise scratch engine on ``Y``/``Z`` (estimated)."""
    from ._engine import Engine

    sub = Engine()
    sub.quiet_ = 1
    sub.missing_rule = "listwise"
    sub.init_inputs_direct(Y, Z, self.effects, self.facets, varlist, self.facetlevels)
    sub.mvgstudy_main_routine()
    return sub


def _pw_error(self, msg: str) -> None:
    self.err_rc = 2000
    self.err_msg = msg


def estimate_pairwise(self):
    """missing(pairwise), rule (iii) (SPEC_16 Sec. 3.2 and 4).

    Outcomes with identical row sets form a block estimated jointly by a listwise scratch
    engine (balanced -> ANOVA, else TP terms, else harmonic fallback).  A pair in different
    blocks uses :func:`cpx`; if that system is rank-deficient, the listwise estimator on the
    jointly observed rows (code 3; 4 if that falls back to harmonic); none -> error 2000
    (``err_rc``; raised by the API).  Fills ``covcomps``, ``pair_method``, ``df_outcome``,
    ``cp_solved``, ``method_`` and the notes.
    """
    k = self.Y_data.shape[1]
    m = len(self.effects)
    O = ~np.isnan(self.Y_data)
    self.pair_method = np.full((k, k), np.nan)
    for v in range(k):
        if not O[:, v].any():
            _pw_error(self, f"outcome {self.varlist[v]} has no observations in the estimation "
                            "sample")
            return
    blk = np.zeros(k, dtype=int)
    nb = 0
    for v in range(k):
        if blk[v]:
            continue
        nb += 1
        blk[v] = nb
        for w in range(v + 1, k):
            if not blk[w] and np.array_equal(O[:, v], O[:, w]):
                blk[w] = nb
    comps = {f"emcp{i}": np.full((k, k), np.nan) for i in range(1, m + 1)}
    self.df_outcome = np.full((m, k), np.nan)
    for b in range(1, nb + 1):
        B = np.flatnonzero(blk == b)
        R = np.flatnonzero(O[:, B[0]])
        sub = _sub_engine(self, self.Y_data[np.ix_(R, B)], self.Z_data[R, :],
                          [self.varlist[x] for x in B])
        code = 0 if sub.is_bal else (1 if sub.cp_solved else 4)
        for i in range(1, m + 1):
            comps[f"emcp{i}"][np.ix_(B, B)] = np.asarray(sub.covcomps[f"emcp{i}"], dtype=float)
        self.pair_method[np.ix_(B, B)] = code
        self.df_outcome[:, B] = np.asarray(sub.df, dtype=float).reshape(-1, 1)
    for v in range(k):
        for w in range(v + 1, k):
            if blk[v] == blk[w]:
                continue
            Kq = cpx(self.Z_data, self.Y_data[:, v], self.Y_data[:, w], self.effects,
                     self.facets)
            code = 2
            if Kq is not None and _mata_rank(Kq[0]) < m:
                Kq = None
            if Kq is not None:
                x = _mm(_mata_luinv(Kq[0]), Kq[1].reshape(-1, 1)).ravel()
            else:
                jr = np.flatnonzero(O[:, v] & O[:, w])
                if jr.size == 0:
                    _pw_error(self, f"outcomes {self.varlist[v]} and {self.varlist[w]} are never "
                                    "observed on the same row and their cross-pattern system is "
                                    "rank-deficient; pairwise covariances cannot be estimated "
                                    "(use missing(listwise) or drop one outcome)")
                    return
                sub = _sub_engine(self, self.Y_data[np.ix_(jr, [v, w])], self.Z_data[jr, :],
                                  [self.varlist[v], self.varlist[w]])
                code = 3 if (sub.is_bal or sub.cp_solved) else 4
                x = np.array([np.asarray(sub.covcomps[f"emcp{i}"], dtype=float)[0, 1]
                              for i in range(1, m + 1)])
            for i in range(1, m + 1):
                comps[f"emcp{i}"][v, w] = x[i - 1]
                comps[f"emcp{i}"][w, v] = x[i - 1]
            self.pair_method[v, w] = self.pair_method[w, v] = code
    self.covcomps = comps
    any4 = bool((self.pair_method == 4).any())
    self.cp_solved = int(np.nanmax(self.pair_method) >= 1 and not any4)
    self.method_ = "pairwise"
    self.pw_done = 1
    if not self.quiet_:
        # one note per line of Stata's table (notes are whitespace-normalised one-liners)
        self.notes.append("Note: missing(pairwise): outcomes are observed on different rows.")
        for v in range(k):
            self.notes.append(f"{self.varlist[v]}: n = {self.n_pair[v, v]:g}, "
                              f"{_PW_LABEL[int(self.pair_method[v, v])]}")
        for v in range(k):
            for w in range(v + 1, k):
                c = int(self.pair_method[v, w])
                if c >= 2:
                    self.notes.append(f"{self.varlist[v]},{self.varlist[w]}: {_PW_PAIR[c]}; "
                                      f"n jointly observed = {self.n_pair[v, w]:g}")
        if any4:
            self.notes.append("Warning: some elements use the harmonic-mean approximation "
                              "(rank-deficient systems).")
        for v in range(k):
            for w in range(v, k):
                ne = [e for i, e in enumerate(self.effects, start=1)
                      if np.isnan(comps[f"emcp{i}"][v, w])]
                if ne:
                    who = self.varlist[v] if v == w else f"{self.varlist[v]},{self.varlist[w]}"
                    self.notes.append(f"Note: {who}: not estimable on its rows (df <= 0 there); "
                                      f"set to missing for: {' '.join(ne)}")


def count_npsd(self) -> None:
    """``npsd``: component matrices with an eigenvalue below -1e-12 x their largest absolute
    variance (Mata ``_count_npsd``); matrices with missing values are skipped."""
    n = 0
    for i in range(1, len(self.effects) + 1):
        S = np.asarray(self.covcomps[f"emcp{i}"], dtype=float)
        if np.isnan(S).any():
            continue
        tol = 1e-12 * float(np.abs(np.diag(S)).max())
        if float(np.linalg.eigvalsh((S + S.T) / 2).min()) < -tol:
            n += 1
    self.npsd = n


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
                "Warning: TP-terms coefficient matrix is rank-deficient; falling back to "
                "harmonic-mean approximation." + _rank_deficient_detail(self, K)
            )
        self.cp_solved = 0
        return

    X_all = _mm(_mata_luinv(K), CP_stack)

    self.covcomps = {}
    for i in range(m):
        self.covcomps[f"emcp{i + 1}"] = X_all[i, :].reshape(k, k).copy()

    self.cp_solved = 1


def force_unbal_solve(self):
    """Re-estimate the loaded (listwise) data through the TP-terms path whatever the balance
    of the design (test hook; ``force_cp_solve`` up to 0.1.0): balanced data must give the
    SSCP-path components.  Overwrites ``covcomps``, ``K_mat`` and ``cp_solved``."""
    self.cmcache = {}
    self.szcache = {}
    self.get_tp_all()
    self.get_tp_coefficients()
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
