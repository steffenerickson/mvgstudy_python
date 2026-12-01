"""Cluster bootstrap of G-study components, BCa intervals and D-study propagation.

Port of the bootstrap section of the Mata class (mvgstudy.mata:1776-2362) and of the
bootstrap blocks of ``mvgstudy.ado`` (L92-137) and ``mvdstudy.ado`` (L152-189).

Engine methods (``self`` first, attached to :class:`mvgstudy._engine.Engine`):
``_nesting_parents``, ``run_bootstrap``, ``bca_acceleration``, ``bca_ci``,
``run_dstudy_bootstrap``, ``push_boot_r_matrix``, ``push_dstudy_r_matrix``.

Package-level entry points called from ``_api.py``: :func:`run_gstudy_bootstrap` and
:func:`run_dstudy_bootstrap_api`.

Resampling scheme (exactly Mata's; ``# mata:`` anchors are 1-based line numbers)
-----------------------------------------------------------------------------------
* **Top-level bootunit** (one or more facets, none nested; mata:1951-1982).  For each
  bootunit facet ``f`` (in the order given), ``n_f`` levels are drawn with replacement from
  its sorted distinct levels.  The replicate data are built by enumerating the Cartesian
  product of draw *positions* (first facet slowest); for each combination the original rows
  whose bootunit facets equal the drawn levels are appended (in original row order) with
  each bootunit facet relabelled to its draw position, so a level drawn twice becomes two
  distinct levels.  Combinations that match no row are skipped.
* **Nested bootunit** (a single facet that is nested, ``f|parents``; mata:1929-1950).  For
  each combination of the parent facets (sorted, parents in alphabetical order), the child
  levels present in that group are resampled with replacement and relabelled ``1..n_group``.
* Facet-level counts of every replicate are taken from its own rows (1.5.2, S24; done by
  ``init_inputs_direct``).  Replicates use the G-study's ``missing_rule`` (0.2.0) and keep
  partly missing rows.  A replicate is skipped (its row stays NaN) when it needs a fallback
  estimator (``pair_method`` code 3 or 4) that the original estimate did not, or cannot be
  estimated (``err_rc``); a replicate that happens to be balanced is kept (1.5.2, S29).
  Elements that are missing in the original estimate stay missing in every replicate.
* Jackknife (for the BCa acceleration; 1.5.2): top-level bootunit -> delete one level of
  each bootunit facet in turn (``sum n_f`` rows, grouped by facet in ``jack_grp_``; the
  acceleration centres within groups, S34); nested bootunit -> delete one parent combination
  (S23).
* A facet is nested only via terms whose nested part is exactly that facet (``f|...``), and
  never in a facet it is crossed with in a ``#``-only term (1.5.2, S30).
* BCa (1.5.2): z0 counts replicates equal to the estimate (within 1e-12 relative) as one
  half (S25); when ``1 - a(z0 + z) <= 0`` the percentile interval is reported, with a note
  (S32); summaries use the usable (non-missing) replicates, with a note when fewer than all
  are usable (S28).

Injected draws (``indices``)
----------------------------
``run_bootstrap(..., indices=I)`` replaces the random draws by ``I``, an integer array of
shape ``(B, n_draws)`` holding **0-based** positions into the sorted distinct levels, one
row per replicate, concatenated in Mata's consumption order:

* top-level bootunit: ``n_1`` draws for the first bootunit facet, then ``n_2`` for the second
  ... (``n_draws = sum n_f``);
* nested bootunit: for each parent combination in sorted order, ``n_group`` draws among the
  sorted child levels of that group (``n_draws`` = number of distinct (parent, child) pairs).

Mata draws position ``ceil(u * n)`` from a uniform ``u``; feeding ``ceil(u * n) - 1`` for
Stata's uniform stream reproduces a Stata bootstrap exactly.  Without ``indices`` the draws
come from ``numpy.random.default_rng(seed).integers(0, n)`` in the same order.
"""

from __future__ import annotations

import itertools
import math
import warnings

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri

from ._cpterms import colmeans
from ._dstudy import StataRcError

_BOOT_COLS = ["estimate", "se", "ci_lo", "ci_hi"]


# --------------------------------------------------------------------------------------
# Small Mata helpers
# --------------------------------------------------------------------------------------
def _tok(eff: str) -> list[str]:
    # tokens(subinstr(subinstr(eff, "|", " "), "#", " "))
    return eff.replace("|", " ").replace("#", " ").split()


def _normal(x: float) -> float:
    """Mata ``normal()``; missing in -> missing out."""
    if x is None or math.isnan(x):
        return math.nan
    return float(ndtr(x))


def _invnormal(p: float) -> float:
    if p is None or math.isnan(p) or p <= 0 or p >= 1:
        return math.nan
    return float(ndtri(p))


def _mata_div(a: float, b: float) -> float:
    """Mata ``a / b``: division by zero gives missing (numpy would give inf)."""
    if b == 0 or math.isnan(a) or math.isnan(b):
        return math.nan
    return a / b


def _obj_col(self) -> int:
    """0-based Z column of the first facet of ``effects[1]`` (Mata ``_crr_obj_col``,
    mata:3100-3111).  Local copy so the bootstrap does not depend on the CRR module."""
    fac = _tok(self.effects[0])[0]
    for fc, f in enumerate(self.facets):
        if f == fac:
            return fc
    raise StataRcError(198, f"object facet '{fac}' not found among design facets")


def _pw_means_local(Y: np.ndarray, zcol: np.ndarray) -> np.ndarray:
    """Mean over the distinct values of ``zcol`` of the per-value outcome means
    (Mata ``_pw_means``).  Per outcome over its observed rows; values of ``zcol`` without the
    outcome are left out of that outcome's average (0.2.0; identical on complete data)."""
    uniq, inv = np.unique(zcol, return_inverse=True)
    obs = ~np.isnan(Y)
    sums = np.zeros((uniq.shape[0], Y.shape[1]))
    np.add.at(sums, inv, np.where(obs, Y, 0.0))
    cnt = np.zeros((uniq.shape[0], Y.shape[1]))
    np.add.at(cnt, inv, obs.astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = sums / cnt
    return colmeans(acc)


# --------------------------------------------------------------------------------------
# Engine methods
# --------------------------------------------------------------------------------------
# mata 1.5.2:2018-2054
def _nesting_parents(self, fac: str, effects_in) -> list[str]:
    """Facets that ``fac`` is nested in: the facets after the first ``|`` of every term whose
    nested part is exactly ``fac`` (``fac|...``), minus any facet that ``fac`` is crossed with
    in a ``#``-only term; sorted and deduplicated (1.5.2, S30)."""
    parent_facs: list[str] = []
    crossed: list[str] = []
    for eff in effects_in:
        pipe_pos = eff.find("|")
        if pipe_pos < 0:
            lhs_facs = eff.replace("#", " ").split()
            if fac in lhs_facs:
                crossed.extend(lhs_facs)
            continue
        lhs_facs = eff[:pipe_pos].replace("#", " ").split()
        rhs_facs = eff[pipe_pos + 1:].replace("|", " ").replace("#", " ").split()
        if len(lhs_facs) == 1 and lhs_facs[0] == fac:
            parent_facs.extend(rhs_facs)
    if parent_facs and crossed:
        parent_facs = [p for p in parent_facs if p not in crossed]
    return sorted(set(parent_facs))


# mata 1.5.2:2365-2382
def bca_acceleration(self, jack_vals, grp=None) -> float:
    """Jackknife acceleration ``sum(d^3) / (6 sum(d^2)^1.5)``, ``d = mean - jack``; with
    ``grp`` (one group id per value, 1.5.2 S34) the values are centred within groups."""
    jv = np.asarray(jack_vals, dtype=float).reshape(-1)
    if jv.shape[0] < 2:
        return 0.0
    g = None if grp is None else np.asarray(grp).reshape(-1)
    if g is None or g.shape[0] != jv.shape[0]:
        diffs = jv.mean() - jv
    else:
        diffs = np.empty_like(jv)
        for gi in np.unique(g):
            sel = g == gi
            diffs[sel] = jv[sel].mean() - jv[sel]
    sum2 = float(np.sum(diffs ** 2))
    sum3 = float(np.sum(diffs ** 3))
    if sum2 == 0:
        return 0.0
    return sum3 / (6 * sum2 ** 1.5)


def _jgrp(self, jcol) -> np.ndarray:
    """Group ids (``jack_grp_``) of the non-missing rows of a jackknife column (mata
    1.5.2 ``_jgrp``, S34)."""
    jcol = np.asarray(jcol, dtype=float).reshape(-1)
    ok = ~np.isnan(jcol)
    g = self.jack_grp_
    if g is None or g.shape[0] != jcol.shape[0]:
        return np.ones(int(ok.sum()))
    return g[ok]


def bca_prop_less(boot_vals, theta_hat: float) -> float:
    """Share of bootstrap values below ``theta_hat``, values within 1e-12 relative of it
    counting one half (Mata ``_mvg_bca_prop_less``, 1.5.2 S25).  A missing ``theta_hat``
    makes every value a tie in Mata (``. <= .`` is true), so the share is 0.5."""
    bv = np.asarray(boot_vals, dtype=float).reshape(-1)
    if bv.shape[0] == 0:
        return math.nan
    if math.isnan(theta_hat):
        return 0.5
    tol = 1e-12 * abs(theta_hat)
    tie = np.abs(bv - theta_hat) <= tol
    return float((np.sum((bv < theta_hat) & ~tie) + 0.5 * np.sum(tie)) / bv.shape[0])


# mata 1.5.2:2392-2434
def bca_ci(self, boot_vals, theta_hat: float, a: float, ci_alpha: float) -> np.ndarray:
    """BCa interval from order statistics (no interpolation): ``(lo, hi)``.  Falls back to
    the percentile interval (and counts it in ``bca_nfb_``) when ``1 - a(z0 + z) <= 0`` at
    either end (1.5.2, S32)."""
    bv = np.asarray(boot_vals, dtype=float).reshape(-1)
    B = bv.shape[0]
    if B == 0:
        return np.array([np.nan, np.nan])
    sorted_boot = np.sort(bv)  # Mata sort(): missing last; numpy sorts NaN last too

    prop_less = bca_prop_less(bv, theta_hat)
    if prop_less <= 0:
        prop_less = 1 / (2 * B)
    if prop_less >= 1:
        prop_less = 1 - 1 / (2 * B)
    z0 = _invnormal(prop_less)

    zalpha_lo = _invnormal(ci_alpha / 2)
    zalpha_hi = _invnormal(1 - ci_alpha / 2)
    # NaN comparisons are False, as Mata's missing <= 0
    if 1 - a * (z0 + zalpha_lo) <= 0 or 1 - a * (z0 + zalpha_hi) <= 0:
        self.bca_nfb_ = 1 if self.bca_nfb_ is None or math.isnan(self.bca_nfb_) \
            else self.bca_nfb_ + 1
        alpha1 = ci_alpha / 2
        alpha2 = 1 - ci_alpha / 2
    else:
        alpha1 = _normal(z0 + _mata_div(z0 + zalpha_lo, 1 - a * (z0 + zalpha_lo)))
        alpha2 = _normal(z0 + _mata_div(z0 + zalpha_hi, 1 - a * (z0 + zalpha_hi)))

    if math.isnan(alpha1) or alpha1 <= 0:
        alpha1 = 0.001
    if alpha1 >= 1:
        alpha1 = 0.999
    if math.isnan(alpha2) or alpha2 <= 0:
        alpha2 = 0.001
    if alpha2 >= 1:
        alpha2 = 0.999

    k_lo = max(1, math.floor(alpha1 * B))
    k_hi = min(B, math.ceil(alpha2 * B))
    return np.array([sorted_boot[k_lo - 1], sorted_boot[k_hi - 1]])


def _boot_notes(self, what: str, minb, nb, minj, nj) -> None:
    """Notes after a bootstrap summary (Mata 1.5.2 ``_boot_notes``): replicates with missing
    values (S28) and quantities whose BCa interval fell back to the percentile one (S32)."""
    if minb < nb or minj < nj:
        self.notes.append(
            f"Note: {what} bootstrap summaries use as few as {minb:g} of {nb:g} bootstrap and "
            f"{minj:g} of {nj:g} jackknife replicates (replicates with missing values are "
            "left out).")
    nfb = self.bca_nfb_
    if nfb > 0:
        self.notes.append(
            f"Note: {what}: the BCa adjustment is unstable (1 - a(z0 + z) <= 0) for {nfb:g} "
            f"quantit{'y' if nfb == 1 else 'ies'}; the percentile interval is reported for "
            f"{'it' if nfb == 1 else 'them'}.")


def _boot_summary(self, boot_mat, jack_mat, theta, ci_alpha, *, guard_jack: bool):
    """Rows ``(theta_hat, se, ci_lo, ci_hi)`` for each column of ``boot_mat``
    (shared by push_boot_r_matrix and run_dstudy_bootstrap).  Also returns the smallest
    numbers of usable bootstrap / jackknife values over the columns (S28).  The caller
    resets ``bca_nfb_`` before and writes the notes after."""
    ncol = boot_mat.shape[1]
    out = np.full((ncol, 4), np.nan)
    minb, minj = math.inf, math.inf
    for q in range(ncol):
        bc = boot_mat[:, q]
        bc = bc[~np.isnan(bc)]
        jraw = jack_mat[:, q]
        jc = jraw[~np.isnan(jraw)]
        jg = _jgrp(self, jraw)
        minb = min(minb, bc.shape[0])
        minj = min(minj, jc.shape[0])
        se = math.sqrt(float(np.var(bc, ddof=1))) if bc.shape[0] > 1 else math.nan
        if guard_jack:
            a = self.bca_acceleration(jc, jg) if jc.shape[0] >= 2 else 0.0
        else:
            a = self.bca_acceleration(jc, jg)  # function guards itself
        ci = (self.bca_ci(bc, theta[q], a, ci_alpha) if bc.shape[0] > 0
              else np.array([np.nan, np.nan]))
        out[q] = (theta[q], se, ci[0], ci[1])
    return out, minb, minj


class _Resampler:
    """Precomputed row groups for Mata's resampling scheme (mata:1929-1982)."""

    def __init__(self, Z, bu_cols, nested, parent_cols):
        self.nested = nested
        self.bu_cols = list(bu_cols)
        if nested:
            child = bu_cols[0]
            pcols = list(parent_cols)
            # parent_combos = uniqrows(Z[., parent_cols]): lexicographic, parents in order
            combos = np.unique(Z[:, pcols], axis=0)
            self.groups = []  # per combo: list of row-index arrays, one per sorted child
            for pc in combos:
                match = np.all(Z[:, pcols] == pc, axis=1)
                sel_pc = np.flatnonzero(match)
                if sel_pc.shape[0] == 0:
                    continue
                xs = np.unique(Z[sel_pc, child])
                self.groups.append([sel_pc[Z[sel_pc, child] == x] for x in xs])
            self.block_sizes = [len(g) for g in self.groups]
        else:
            self.levels = [np.unique(Z[:, c]) for c in bu_cols]
            self.block_sizes = [lv.shape[0] for lv in self.levels]
            # rows of each combination of bootunit levels (original row order)
            key_cols = Z[:, bu_cols]
            lvl_idx = np.column_stack([np.searchsorted(lv, key_cols[:, i])
                                       for i, lv in enumerate(self.levels)])
            self.rows_of: dict[tuple, np.ndarray] = {}
            order = np.lexsort(lvl_idx.T[::-1])
            keys = [tuple(r) for r in lvl_idx[order]]
            start = 0
            for i in range(1, len(keys) + 1):
                if i == len(keys) or keys[i] != keys[start]:
                    self.rows_of[keys[start]] = np.sort(order[start:i])
                    start = i
        self.n_draws = int(sum(self.block_sizes))

    def draw(self, rng) -> np.ndarray:
        return np.concatenate([rng.integers(0, n, size=n) for n in self.block_sizes])

    def build(self, draws, Y, Z):
        """Replicate data for one row of 0-based draws."""
        draws = np.asarray(draws, dtype=np.int64)
        if draws.shape != (self.n_draws,):
            raise ValueError(f"indices row has {draws.shape} draws, expected ({self.n_draws},)")
        rows_parts, lab_parts = [], []
        off = 0
        if self.nested:
            for grp in self.groups:
                n = len(grp)
                d = draws[off:off + n]
                off += n
                if (d < 0).any() or (d >= n).any():
                    raise ValueError("indices out of range for a nested group")
                for xi in range(n):
                    r = grp[d[xi]]
                    rows_parts.append(r)
                    lab_parts.append(np.full((r.shape[0], 1), xi + 1.0))
        else:
            per_fac = []
            for n in self.block_sizes:
                d = draws[off:off + n]
                off += n
                if (d < 0).any() or (d >= n).any():
                    raise ValueError("indices out of range for a bootunit facet")
                per_fac.append(d)
            # combos in row-major order of draw positions (mata:1965-1981)
            for pos in itertools.product(*[range(n) for n in self.block_sizes]):
                key = tuple(int(per_fac[fi][p]) for fi, p in enumerate(pos))
                r = self.rows_of.get(key)
                if r is None:
                    continue
                rows_parts.append(r)
                lab_parts.append(np.broadcast_to(np.array(pos, dtype=float) + 1.0,
                                                 (r.shape[0], len(pos))))
        if not rows_parts:  # Stata: r(3301) in _cache_cellmeans on the empty replicate
            raise StataRcError(3301, "a bootstrap replicate drew no observations (the "
                                     "resampled bootunit levels never occur together in the "
                                     "data); use fewer or different bootunit facets")
        rows = np.concatenate(rows_parts)
        labs = np.concatenate(lab_parts, axis=0)
        Zb = Z[rows].copy()
        Zb[:, self.bu_cols] = labs
        return Y[rows], Zb


def _store_rep(tmp, store, means, pwmeans, r, m, kk, pw_col, orig):
    means[r] = colmeans(tmp.Y_data)
    pwmeans[r] = _pw_means_local(tmp.Y_data, tmp.Z_data[:, pw_col])
    for ei in range(1, m + 1):
        # row-major flatten: pair (v, vp), vp fastest (mata:1999-2008); an element missing
        # in the original estimate stays missing (0.2.0)
        val = np.asarray(tmp.covcomps[f"emcp{ei}"], dtype=float).reshape(kk)
        store[f"emcp{ei}"][r] = np.where(np.isnan(orig[f"emcp{ei}"]), np.nan, val)


def _rep_fails(tmp, pm_orig) -> bool:
    """Skip rule (0.2.0): the replicate errored, or needs a fallback (code 3/4) that the
    original estimate did not."""
    if tmp.err_rc:
        return True
    pm = np.asarray(tmp.pair_method, dtype=float)
    return bool(np.any((pm >= 3) & (pm > pm_orig)))


# mata:1810-2069
def run_bootstrap(self, B, ci_alpha, bootunit_facs, *, rng=None, indices=None):
    """Cluster bootstrap + leave-one-level-out jackknife; fills ``boot_store``/``jack_store``
    (``emcp<i>`` -> reps x k^2, row-major pairs), ``boot_means``/``jack_means``,
    ``boot_pwmeans``/``jack_pwmeans``, ``boot_B``, ``boot_ci_alpha``.

    The engine's own estimates are untouched: replicates are fitted on a separate engine
    (``tmp`` in Mata), reused across replicates as Mata does.
    """
    from ._engine import Engine

    B = int(B)
    k_out = self.Y_data.shape[1]
    m = len(self.effects)
    pm_orig = np.asarray(self.pair_method, dtype=float)
    orig = {f"emcp{ei}": np.asarray(self.covcomps[f"emcp{ei}"], dtype=float).reshape(-1)
            for ei in range(1, m + 1)}
    n_boot_failed = 0
    n_jack_failed = 0

    bootunit_facs = list(bootunit_facs)
    if len(bootunit_facs) == 0:
        bootunit_facs = _tok(self.effects[0])[:1]
    nbu = len(bootunit_facs)

    Z = self.Z_data
    bu_cols = []
    bu_n = []
    for f in bootunit_facs:
        fc = self.facets.index(f)
        bu_cols.append(fc)
        bu_n.append(np.unique(Z[:, fc]).shape[0])
    self.boot_cluster_col = bu_cols[0] + 1

    bu_parents: list[str] = []
    is_nested_bu = False
    parent_cols: list[int] = []
    if nbu == 1:
        bu_parents = self._nesting_parents(bootunit_facs[0], self.effects)
    if len(bu_parents) > 0:
        is_nested_bu = True
        self.notes.append(f"Note: {bootunit_facs[0]} is nested within "
                          f"{' '.join(bu_parents)}; using within-group cluster bootstrap.")
        parent_cols = [self.facets.index(p) for p in bu_parents]
        # S23: jackknife over parent combinations (uniqrows: lexicographic)
        parent_combos = np.unique(Z[:, parent_cols], axis=0)
        n_jack_reps = parent_combos.shape[0]
        self.jack_grp_ = np.ones(n_jack_reps)
        jack_units = [~np.all(Z[:, parent_cols] == pc, axis=1) for pc in parent_combos]
        jack_label = "combinations of " + " ".join(bu_parents)
    else:
        # S34: delete one level of each bootunit facet in turn, grouped by facet
        n_jack_reps = int(sum(bu_n))
        self.jack_grp_ = np.concatenate([np.full(n, fi + 1.0) for fi, n in enumerate(bu_n)])
        jack_units = [Z[:, fc] != lv for fc in bu_cols for lv in np.unique(Z[:, fc])]
        jack_label = " ".join(bootunit_facs)

    res = _Resampler(Z, bu_cols, is_nested_bu, parent_cols)
    if indices is not None:
        indices = np.asarray(indices)
        if indices.ndim != 2 or indices.shape != (B, res.n_draws):
            raise ValueError(f"indices must have shape (reps, n_draws) = ({B}, {res.n_draws}), "
                             f"got {indices.shape}")
    elif rng is None:
        rng = np.random.default_rng()

    kk = k_out * k_out
    self.boot_store = {f"emcp{ei}": np.full((B, kk), np.nan) for ei in range(1, m + 1)}
    self.jack_store = {f"emcp{ei}": np.full((n_jack_reps, kk), np.nan)
                       for ei in range(1, m + 1)}
    self.boot_means = np.full((B, k_out), np.nan)
    self.jack_means = np.full((n_jack_reps, k_out), np.nan)
    pw_col = _obj_col(self)
    self.boot_pwmeans = np.full((B, k_out), np.nan)
    self.jack_pwmeans = np.full((n_jack_reps, k_out), np.nan)

    tmp = Engine()
    tmp.missing_rule = self.missing_rule
    # facetlevels is passed for the API only: replicate level counts come from their own
    # rows (S24, init_inputs_direct)
    fl = np.asarray(self.facetlevels, dtype=float).copy()
    for b in range(B):
        draws = indices[b] if indices is not None else res.draw(rng)
        Y_boot, Z_boot = res.build(draws, self.Y_data, Z)
        tmp.quiet_ = 1
        tmp.notes = []
        tmp.init_inputs_direct(Y_boot, Z_boot, self.effects, self.facets, self.varlist, fl)
        tmp.mvgstudy_main_routine()
        # skip a rep that needs a fallback the original did not, or cannot be estimated; a
        # rep that happens to be balanced is kept (S29)
        if _rep_fails(tmp, pm_orig):
            n_boot_failed += 1
            continue
        _store_rep(tmp, self.boot_store, self.boot_means, self.boot_pwmeans, b, m, kk, pw_col,
                   orig)

    if n_jack_reps < 10:
        msg = (f"Warning: BCa jackknife has only {n_jack_reps:g} leave-out units "
               f"({jack_label}); acceleration estimates are unreliable; check "
               "that the nesting direction in the termlist is what you intend (a|b means a "
               "nested within b).")
        self.notes.append(msg)
        warnings.warn(msg, RuntimeWarning, stacklevel=3)

    for j in range(n_jack_reps):
        sel = jack_units[j]
        if not np.any(sel):  # Stata: r(3301) on the empty leave-one-out data
            raise StataRcError(3301, "a BCa jackknife unit leaves no observations "
                                     f"(jackknife over {jack_label}, which has a single "
                                     "level); choose a bootunit with more levels")
        tmp.quiet_ = 1
        tmp.notes = []
        tmp.init_inputs_direct(self.Y_data[sel], Z[sel], self.effects, self.facets,
                               self.varlist, fl)
        tmp.mvgstudy_main_routine()
        if _rep_fails(tmp, pm_orig):
            n_jack_failed += 1
        else:
            _store_rep(tmp, self.jack_store, self.jack_means, self.jack_pwmeans, j, m, kk,
                       pw_col, orig)

    # v1.5.2 (S40): report skipped jackknife reps
    if n_jack_failed > 0:
        self.notes.append(f"Note: {n_jack_failed:g} of {n_jack_reps:g} jackknife reps needed a "
                          "fallback estimator (rank-deficient system) or could not be estimated "
                          "and were skipped.")
        if n_jack_reps - n_jack_failed < 2:
            msg = ("Warning: fewer than 2 usable jackknife reps — the BCa acceleration is "
                   "set to 0.")
            self.notes.append(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=3)

    if n_boot_failed > 0:
        self.notes.append(f"Note: {n_boot_failed:g} of {B:g} bootstrap reps needed a "
                          "fallback estimator (rank-deficient system) or could not be estimated "
                          "and were skipped.")
        if n_boot_failed > B / 2:
            msg = "Warning: more than half of bootstrap reps failed — SEs may be unreliable."
            self.notes.append(msg)
            warnings.warn(msg, RuntimeWarning, stacklevel=3)

    self.boot_B = B
    self.boot_ci_alpha = ci_alpha


# mata:2314-2362 (st_matrix -> DataFrame)
def push_boot_r_matrix(self, eff_name: str, ci_alpha: float) -> pd.DataFrame:
    """k^2 x 4 summary of one effect (``emcp<i>``): estimate, bootstrap SE, BCa limits."""
    k_out = self.Y_data.shape[1]
    theta = np.asarray(self.covcomps[eff_name], dtype=float).reshape(k_out * k_out)
    # bootstrap replicates not skipped by run_bootstrap (already reported there);
    # v1.5.2 (S40): the jackknife denominator is every jackknife rep, as in the
    # D-study and CRR notes, so skipped reps are counted
    nb_ok = int(np.sum(~np.isnan(self.boot_means[:, 0])))  # stored replicates (0.2.0)
    nj_ok = int(self.jack_store["emcp1"].shape[0])
    self.bca_nfb_ = 0
    summ, minb, minj = _boot_summary(self, self.boot_store[eff_name],
                                     self.jack_store[eff_name], theta, ci_alpha,
                                     guard_jack=False)
    _boot_notes(self, f"component {eff_name}", min(minb, nb_ok), nb_ok, min(minj, nj_ok),
                nj_ok)
    rows = [f"{v}_{vp}" for v in self.varlist for vp in self.varlist]
    return pd.DataFrame(summ, index=rows, columns=_BOOT_COLS)


# mata:2125-2268
def run_dstudy_bootstrap(self, ci_alpha_ds: float) -> None:
    """Propagate the G-study replicates through the D-study; fills ``dstudy_boot_summary``
    (name -> (n_rows*3) x 4).  Requires a prior ``mvdstudy_main_routine`` and
    ``run_bootstrap`` on this engine."""
    k_out = self.Y_data.shape[1]
    m = len(self.effects)
    n_quant = 3
    n_jack_total = self.jack_store["emcp1"].shape[0]

    saved_covcomps = {f"emcp{ei}": self.covcomps[f"emcp{ei}"] for ei in range(1, m + 1)}

    first = next(iter(self.projections.values()))
    n_rows = first.shape[0]
    names = list(self.projections.keys())
    B = int(self.boot_B)
    bs_raw = {v: np.full((B, n_rows * n_quant), np.nan) for v in names}
    jk_raw = {v: np.full((n_jack_total, n_rows * n_quant), np.nan) for v in names}

    # fix: replicate stores are in the ORIGINAL effect numbering; the reduced design's
    # component u is sum_ei aug_w[ei, u] * emcp<ei> (zero weights skipped, as in mvcrr's
    # _crr_core) -- Mata 1.5.2 ``_ds_rep_covcomps`` (S10; 1.5.1 ignored aug_w here).
    aw = self.aug_w if (self.aug_w is not None and self.aug_w.shape[0] > 0) else None

    def _replay(store, raw, nrep):
        # 0.2.0 (Stata 1.6.0): a replicate is valid when it was stored (its means row is
        # set); an element missing in the original is missing in every replicate, so
        # emcp1[0] can no longer serve as the flag
        check = self.boot_means if store is self.boot_store else self.jack_means
        for r in range(nrep):
            if np.isnan(check[r, 0]):
                continue
            if aw is None:
                for ei in range(1, m + 1):
                    self.covcomps[f"emcp{ei}"] = store[f"emcp{ei}"][r].reshape(k_out, k_out)
            else:
                for u in range(m):
                    comps = np.zeros((k_out, k_out))
                    for ei in range(aw.shape[0]):
                        if aw[ei, u] != 0:
                            comps = comps + aw[ei, u] * store[f"emcp{ei + 1}"][r].reshape(
                                k_out, k_out)
                    self.covcomps[f"emcp{u + 1}"] = comps
            self.mvdstudy_main_routine()
            for v in names:
                pr = np.asarray(self.projections[v], dtype=float)
                raw[v][r] = pr[:, pr.shape[1] - n_quant:].reshape(-1)

    self.ds_trunc_ = 1
    self.ds_ntrunc_ = 0
    _replay(self.boot_store, bs_raw, B)
    _replay(self.jack_store, jk_raw, n_jack_total)
    self.ds_trunc_ = 0
    if self.ds_ntrunc_ > 0:
        self.notes.append(f"Note: {self.ds_ntrunc_:g} negative variance component(s) across "
                          "bootstrap/jackknife replicates truncated at zero before forming "
                          "D-study ratios.")
    for ei in range(1, m + 1):
        self.covcomps[f"emcp{ei}"] = saved_covcomps[f"emcp{ei}"]
    self.mvdstudy_main_routine()

    self.dstudy_boot_summary = {}
    minb, minj = B, n_jack_total
    self.bca_nfb_ = 0
    for v in self.projections:
        pr = np.asarray(self.projections[v], dtype=float)
        theta = pr[:, pr.shape[1] - n_quant:].reshape(-1)
        summ, mb, mj = _boot_summary(self, bs_raw[v], jk_raw[v], theta, ci_alpha_ds,
                                     guard_jack=True)
        self.dstudy_boot_summary[v] = summ
        minb, minj = min(minb, mb), min(minj, mj)
    _boot_notes(self, "D-study", minb, B, minj, n_jack_total)


# mata:2272-2310
def push_dstudy_r_matrix(self, varname: str, coeff_name: str) -> pd.DataFrame:
    summ = self.dstudy_boot_summary[varname]
    n_quant = 3
    n_rows = summ.shape[0] // n_quant
    err_name = "var_delta" if coeff_name == "erho2" else "var_Delta"
    quant = [err_name, "var_tau", coeff_name]
    if n_rows == 1:
        rows = quant
    else:
        rows = [f"r{r}_{q}" for r in range(1, n_rows + 1) for q in quant]
    return pd.DataFrame(summ, index=rows, columns=_BOOT_COLS)


# --------------------------------------------------------------------------------------
# Package entry points (mvgstudy.ado L92-137, mvdstudy.ado L152-189)
# --------------------------------------------------------------------------------------
def _is_integer(x) -> bool:
    if isinstance(x, bool):
        return False
    try:
        v = float(x)
    except (TypeError, ValueError):
        return False
    return v == v and v not in (float("inf"), float("-inf")) and v.is_integer()


def _validate_ci(ci_level, cmd, integer: bool = False):
    """ci_level in percent, strictly between 0 and 100 (an integer for the G-study, as
    ``mvgstudy``'s ``ci_level(integer)``)."""
    if isinstance(ci_level, bool):
        raise StataRcError(198, "ci_level must be a number")
    try:
        cl = float(ci_level)
    except (TypeError, ValueError) as exc:
        raise StataRcError(198, "ci_level must be a number") from exc
    if not (cl > 0 and cl < 100):
        raise StataRcError(198, f"ci_level must be strictly between 0 and 100, got {ci_level}")
    if integer and not cl.is_integer():
        raise StataRcError(198, f"ci_level must be an integer for the G-study bootstrap, "
                                f"got {ci_level}")
    return cl


def run_gstudy_bootstrap(eng, *, reps=1000, ci_level=95, seed=None, bootunit=None,
                         indices=None) -> dict:
    """Bootstrap the G-study components of ``eng`` (already fitted).

    Leaves the replicate and jackknife stores on ``eng`` for a later D-study bootstrap; the
    point estimates on ``eng`` are not changed.

    Parameters
    ----------
    reps : int
        Number of bootstrap replicates (>= 1).
    ci_level : float
        Confidence level in percent, strictly between 0 and 100.
    seed : int or None
        Seed of ``numpy.random.default_rng``.
    bootunit : str, list of str or None
        Facet(s) to resample; default the first facet of the first (shortest) effect.
    indices : array of int, optional
        Injected 0-based draws, shape ``(reps, n_draws)``; see the module docstring.

    Returns
    -------
    dict with keys ``boot_tables`` (effect -> DataFrame with rows ``v_w`` and columns
    ``estimate se ci_lo ci_hi``), ``reps``, ``ci_level``, ``bootunit``, ``seed``.
    """
    # mvgstudy.ado L95-98: reps is integer
    if not _is_integer(reps):
        raise StataRcError(198, f"reps must be an integer, got {reps!r}")
    reps = int(reps)
    if reps < 1:
        raise StataRcError(198, "reps must be >= 1")
    cl = _validate_ci(ci_level, "mvgstudy", integer=True)
    if seed is not None:
        if not _is_integer(seed):
            raise StataRcError(7, f"seed must be an integer, got {seed!r}")
        seed = int(seed)
    if isinstance(bootunit, str):
        bu = bootunit.split()
    elif bootunit is None:
        bu = []
    else:
        bu = [str(x) for x in bootunit]
    if not bu:  # default: first facet of the first (shortest) effect
        bu = _tok(eng.effects[0])[:1]
    if len(set(bu)) < len(bu):
        # v1.5.2 (S41)
        raise StataRcError(198, f"bootunit() names a facet more than once: {' '.join(bu)}")
    for f in bu:
        if f not in eng.facets:
            raise StataRcError(198, f"bootunit facet '{f}' is not in the design "
                                    f"facets ({' '.join(eng.facets)})")
    ci_alpha = (100 - cl) / 100
    rng = None if indices is not None else np.random.default_rng(seed)
    eng.run_bootstrap(reps, ci_alpha, bu, rng=rng, indices=indices)
    tables = {eff: eng.push_boot_r_matrix(f"emcp{i}", ci_alpha)
              for i, eff in enumerate(eng.effects, start=1)}
    return {"boot_tables": tables, "reps": reps, "ci_level": cl, "bootunit": bu, "seed": seed}


def run_dstudy_bootstrap_api(eng, *, errortype, ci_level=95) -> dict:
    """Bootstrap the D-study on ``eng`` (the D-study's engine copy, which carries the
    G-study replicate stores).  Returns name -> DataFrame (rows as Stata's ``dboot_*``)."""
    cl = _validate_ci(ci_level, "mvdstudy")
    B = eng.boot_B
    if B is None or (isinstance(B, float) and math.isnan(B)) or B <= 0:
        raise StataRcError(198, "bootstrap=True requires a G-study fitted with "
                                "bootstrap=True")
    coeff_name = "erho2" if errortype == "relative" else "phi"
    ci_alpha_ds = (100 - cl) / 100
    eng.run_dstudy_bootstrap(ci_alpha_ds)
    return {v: eng.push_dstudy_r_matrix(v, coeff_name) for v in eng.projections}
