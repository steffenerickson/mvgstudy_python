"""Facet coding, input validation, balance check, cell-size and index-map caches.

Two parts:

* Engine methods ported from the Mata class (``init_inputs_direct``, ``is_balanced``,
  ``get_facetlevelproducts``, ``get_eff_facetlevels``, ``_canonical_key``,
  ``_build_idx_map``, ``filter_missing_values``).  They are module functions taking
  ``self`` and are attached to :class:`mvgstudy._engine.Engine`.
* The Python-only front door, :func:`prepare_input`, which turns a data frame and a
  :class:`mvgstudy._parse.ParsedDesign` into the arrays the engine takes, validating the
  input first.

Array conventions: Mata column vectors are 1-D arrays; ``Z_data`` holds 1-based sequential
facet codes (as floats).
"""

from __future__ import annotations

import fnmatch
import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ._parse import ParsedDesign, facet_in_effect, nesting_parents
from ._errors import DesignError
from ._linalg import group_ids, lexorder
from ._linalg import mm as _mm


# --------------------------------------------------------------------------------------
# Engine methods
# --------------------------------------------------------------------------------------
def _mata_round(x: float) -> float:
    """Mata ``round()``: halves round away from zero (Python's ``round`` rounds to even)."""
    if x >= 0:
        return float(math.floor(x + 0.5))
    return -float(math.floor(-x + 0.5))


# mata:468-482
def get_facetlevelproducts(self):
    """``flproducts[i]``: product over the facets absent from effect ``i`` of the facet-level
    count (balanced) or of the effective (harmonic-mean) count (unbalanced)."""
    self.flproducts = np.full(len(self.effects), np.nan)
    for i in range(len(self.effects)):
        flp = 1.0
        for j in range(len(self.facets)):
            if not facet_in_effect(self.effects[i], self.facets[j]):
                x = self.facetlevels[j] if self.is_bal else self.eff_fl_mat[i, j]
            else:
                x = 1.0
            flp = flp * x
        self.flproducts[i] = flp


# mata152:713-795
def init_inputs_direct(self, Y, Z, effects_in, facets_in, varlist_in, facetlevels_in):
    """Load data into the engine and run the SSCP (balanced), TP-terms (unbalanced) or
    pairwise path (``self.missing_rule == "pairwise"`` and outcomes observed on different
    rows; :func:`mvgstudy._cpterms.estimate_pairwise`).

    Rows with a missing outcome (pairwise: every outcome missing) are dropped first (a guard:
    :func:`prepare_input` has already excluded them).  ``Z`` may hold arbitrary numeric facet
    values; each column is re-coded to sequential 1-based ranks so the packed-integer cell
    keys work even when values have gaps, and nested facets are then renumbered within their
    parents
    (:func:`_renumber_nested`).  The facet-level counts are taken from the rows passed:
    ``facetlevels_in`` is superseded (Stata 1.5.2, S24), so bootstrap and jackknife
    replicates are counted from their own rows; it only fixes the orientation in Mata and
    is ignored here.  Notes that Stata prints are appended to ``self.notes``.
    """
    del facetlevels_in  # superseded by the counts from the data (S24)
    self.Y_data = np.array(Y, dtype=float, copy=True)
    self.Z_data = np.array(Z, dtype=float, copy=True)
    self.effects = list(effects_in)
    self.facets = list(facets_in)
    self.varlist = list(varlist_in)
    # Listwise exclusion of rows with a missing outcome (guard, S4)
    self.filter_missing_values()

    # Normalize each facet column to sequential 1-indexed ranks; count the levels
    Z_norm = self.Z_data.copy()
    fl = np.zeros(Z_norm.shape[1])
    for jj in range(Z_norm.shape[1]):
        uniq, inv = np.unique(self.Z_data[:, jj], return_inverse=True)
        Z_norm[:, jj] = inv.ravel() + 1
        fl[jj] = uniq.shape[0]
    # Nested facets: codes restart within each parent combination, level count = max per
    # parent (S3), so results do not depend on within-parent vs globally unique child IDs
    _renumber_nested(Z_norm, fl, self.effects, self.facets)
    self.Z_data = Z_norm
    self.facetlevels = fl
    self.cmcache = {}
    self.szcache = {}

    self.cp_solved = 0
    self.pw_done = 0
    self.err_rc = 0
    self.err_msg = ""
    O = ~np.isnan(self.Y_data)
    self.n_pair = _mm(O.T.astype(float), O.astype(float))
    self.df_outcome = None
    k = self.Y_data.shape[1]
    if self.missing_rule == "pairwise" and not O.all():
        # v1.6.0: outcomes observed on different rows (SPEC_16 Sec. 3.2)
        self.is_bal = self.is_balanced()
        if self.is_bal:
            self.get_df_balanced()
        else:
            self.get_df_unbalanced()
            self.get_eff_facetlevels()
        self.estimate_pairwise()
        init_inputs(self, {}, effects_in, facets_in, varlist_in, fl, self.df)
        return
    if self.missing_rule == "pairwise" and k > 1 and not self.quiet_:
        self.notes.append("Note: all outcomes are observed on the same rows; pairwise equals "
                          "listwise.")
    self.is_bal = self.is_balanced()

    if self.is_bal:
        self.get_df_balanced()
        self.get_sscp_all()
        self.method_ = "anova"
        self.pair_method = np.zeros((k, k))
    else:
        warn_exp = 1.0
        for jj in range(fl.shape[0]):
            warn_exp = warn_exp * fl[jj]
        warn_obs = len(self.szcache["#".join(facets_in)])
        warn_pct = _mata_round(100 * (warn_exp - warn_obs) / warn_exp)
        if not self.quiet_:
            self.notes.append(
                f"Note: unbalanced design detected ({warn_exp - warn_obs:g} of {warn_exp:g} "
                f"fully-crossed cells empty, {warn_pct:g}%); using analogous TP terms "
                "(Henderson Method 1; Brennan, 2001, Sec. 11.1.2)."
            )
        self.get_df_unbalanced()
        self.cp_solved = 0
        self.get_tp_all()
        self.get_tp_coefficients()
        self.solve_cp_system()
        self.get_eff_facetlevels()
        if not self.cp_solved:
            # Rank-deficient fallback: revert to harmonic-mean approximation
            self.get_sscp_all()
        self.method_ = "TP" if self.cp_solved else "harmonic"
        self.pair_method = np.full((k, k), 1.0 if self.cp_solved else 4.0)
    if self.missing_rule == "pairwise":
        self.df_outcome = np.tile(np.asarray(self.df, dtype=float).reshape(-1, 1), (1, k))

    init_inputs(self, getattr(self, "sscplist", {}), effects_in, facets_in, varlist_in,
                fl, self.df)


# mata152:804-858
def _renumber_nested(Zn: np.ndarray, fl: np.ndarray, effs: list[str], facs: list[str]) -> None:
    """Renumber nested facets 1..n within each combination of their parents (in place).

    A facet ``f`` is nested when some term is ``f|...``; its parents are given by
    :func:`mvgstudy._parse.nesting_parents`.  ``f`` is renumbered only when every term that
    contains ``f`` also contains all of its parents (then a cell is always identified jointly
    with the parents and the renumbering is a bijection on cells).  Its level count ``fl[f]``
    becomes the maximum number of children per parent combination.  Parent values are read
    from the matrix as passed, before any column is rewritten, so the order in which facets
    are processed does not matter.  Within a parent combination the children keep the order
    of their (globally normalized) codes.
    """
    Zg = Zn.copy()
    n = Zg.shape[0]
    if n == 0:
        return
    for f, fac in enumerate(facs):
        par = nesting_parents(fac, effs)
        if not par:
            continue
        if not all(facet_in_effect(e, p) for e in effs if facet_in_effect(e, fac) for p in par):
            continue
        if any(p not in facs for p in par):
            continue
        pc = [facs.index(p) for p in par]
        keys = Zg[:, pc + [f]]
        ord_ = lexorder(keys)
        ks = keys[ord_]
        newgrp = np.ones(n, dtype=bool)
        newchild = np.ones(n, dtype=bool)
        if n > 1:
            newgrp[1:] = np.any(ks[1:, :-1] != ks[:-1, :-1], axis=1)
            newchild[1:] = ks[1:, -1] != ks[:-1, -1]
        # rank within parent combination: restart at 1 on a new group, +1 on a new child
        step = np.where(newgrp, 0, newchild.astype(np.int64))
        grp_id = np.cumsum(newgrp) - 1
        csum = np.cumsum(step)
        start = csum[np.flatnonzero(newgrp)]
        rk = csum - start[grp_id] + 1
        newcol = np.empty(n)
        newcol[ord_] = rk
        Zn[:, f] = newcol
        fl[f] = float(rk.max())


# mata:342-355 (init_inputs; not an Engine member yet, called as a module function)
def init_inputs(self, sscplist, effects, facets, varlist, facetlevels, df):
    self.sscplist = sscplist
    self.effects = list(effects)
    self.facets = list(facets)
    self.varlist = list(varlist)
    self.facetlevels = np.asarray(facetlevels, dtype=float).ravel()
    self.df = df


# mata:966-983
def _build_idx_map(self, cell_idx, level_counts):
    """Packed-integer key -> row of ``cell_idx`` for a sparse cell-means matrix.

    ``cell_idx`` is ncells x nfacs of 1-based integer cell codes; ``level_counts`` the
    per-facet level counts.  The key is Mata's (1-based) packed integer; the value is the
    **0-based** row index.
    """
    cell_idx = np.asarray(cell_idx)
    idx_map: dict[int, int] = {}
    for r in range(cell_idx.shape[0]):
        key = 1
        mult = 1
        for jj in range(cell_idx.shape[1] - 1, -1, -1):
            key = key + (int(round(cell_idx[r, jj])) - 1) * mult
            mult = mult * int(round(level_counts[jj]))
        idx_map[key] = r
    return idx_map


# mata:986-1002
def _canonical_key(self, fac_names):
    """"#"-joined key of ``fac_names`` in the engine's facet order."""
    ordered: list[str] = []
    for fac in self.facets:
        for name in fac_names:
            if fac == name:
                ordered.append(fac)
                break
    return "#".join(ordered)


# mata:1004-1013
def is_balanced(self):
    """1 if all fully-saturated cells have equal size and none is missing, else 0."""
    all_key = "#".join(self.facets)
    self._cache_cellmeans(all_key)
    sizes = np.asarray(self.szcache[all_key])
    expected = 1.0
    for fl in self.facetlevels:
        expected = expected * fl
    return int(sizes.min() == sizes.max() and sizes.shape[0] == expected)


# mata:1194-1262
def get_eff_facetlevels(self):
    """Effective facet-level counts (harmonic mean of the number of distinct absent-facet
    values per alpha-cell) for each (effect, facet) pair, stored in ``eff_fl_mat``
    (n_effects x n_facets; 1 where the facet is in the effect)."""
    n_eff = len(self.effects)
    n_fac = len(self.facets)
    self.eff_fl_mat = np.ones((n_eff, n_fac))
    n_obs = self.Z_data.shape[0]

    for i in range(n_eff):
        alpha_facs = re.split(r"\s+", self.effects[i].replace("|", " ").replace("#", " ").strip())
        key = self._canonical_key(alpha_facs)
        self._cache_cellmeans(key)
        ncells_alpha = self.cmcache[key].shape[0]
        alpha_cols = [self.facets.index(f) for f in alpha_facs]
        ga, n_alpha, _ = group_ids(self.Z_data[:, alpha_cols])

        for j in range(n_fac):
            if facet_in_effect(self.effects[i], self.facets[j]):
                continue  # facet present in effect
            # number of distinct values of absent facet j within each alpha cell
            _, _, first = group_ids(self.Z_data[:, alpha_cols + [j]])
            n_dist = np.bincount(ga[first], minlength=n_alpha).astype(float)
            # harmonic sum accumulated sequentially over the cells, as in Mata
            hm_sum = float(np.cumsum(1.0 / n_dist)[-1]) if n_obs else 0.0
            self.eff_fl_mat[i, j] = ncells_alpha / hm_sum


# mata:1525-1542
def filter_missing_values(self):
    """Listwise: drop rows with any missing outcome; pairwise (1.6.0): drop rows on which
    every outcome is missing.  Clears the cell caches."""
    if self.missing_rule == "pairwise":
        keep = ~np.isnan(self.Y_data).all(axis=1)
    else:
        keep = ~np.isnan(self.Y_data).any(axis=1)
    n_dropped = self.Y_data.shape[0] - int(keep.sum())
    if n_dropped == 0:
        return
    self.Y_data = self.Y_data[keep, :]
    self.Z_data = self.Z_data[keep, :]
    if not self.quiet_:
        self.notes.append(
            f"Note: {n_dropped:g} observations excluded due to missing values in outcome "
            "variables."
        )
    # Clear caches so they are recomputed on clean data
    self.cmcache = {}
    self.szcache = {}


# --------------------------------------------------------------------------------------
# Python front door
# --------------------------------------------------------------------------------------
@dataclass
class PreparedInput:
    """Validated arrays for the estimation engine.

    Attributes
    ----------
    Y : ndarray, shape (n, v)
        Outcomes (float), rows with a missing outcome removed.
    Z : ndarray, shape (n, f)
        Facet codes, 1-based, from the sorted distinct values of each facet (columns in the
        order of ``facets``).  The engine re-codes nested facets within their parents.
    Z_raw : DataFrame
        The facet columns as given (same rows as ``Y``).
    facetlevels : ndarray, shape (f,)
        Number of distinct levels of each facet among the rows kept (the engine recounts:
        a nested facet's count there is the maximum per parent combination).
    outcomes, facets : list of str
        Outcome names (wildcards expanded, duplicates removed) and facet names.
    levels : dict
        Facet -> sorted array of distinct raw values; ``levels[f][Z[:, k] - 1]`` recovers
        the raw values.
    rows : ndarray of int
        Positional row numbers (in the input frame) of the rows kept.
    n_rows_input, n_rows_dropped, n_cells_dropped : int
        Rows in the input; rows dropped for a missing outcome; facet cells lost with them
        (equal to the rows, since each cell holds one row).
    dropped_index : list
        Index labels of the dropped rows.
    vanished_levels : dict
        Facet -> raw levels that disappeared entirely when rows were dropped.
    nesting : dict
        Nested effect -> ``"unique"`` (each child level occurs under one parent cell) or
        ``"reused"`` (child codes restart within parents); both give the same estimates.
    notes : list of str
        Human-readable account of anything dropped.
    missing : str
        ``"listwise"`` or ``"pairwise"`` (the rule the sample was built with; the caller sets
        ``Engine.missing_rule`` from it).
    """

    Y: np.ndarray
    Z: np.ndarray
    Z_raw: pd.DataFrame
    facetlevels: np.ndarray
    outcomes: list[str]
    facets: list[str]
    levels: dict[str, np.ndarray]
    rows: np.ndarray
    n_rows_input: int
    n_rows_dropped: int = 0
    n_cells_dropped: int = 0
    dropped_index: list[Any] = field(default_factory=list)
    vanished_levels: dict[str, list[Any]] = field(default_factory=dict)
    nesting: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    missing: str = "listwise"


def _expand_outcomes(tokens: list[str], columns: list[str], facets: list[str]) -> list[str]:
    """Expand Stata-style outcome tokens (``x*``, ``x?``, ``x1-x3``) against the columns;
    duplicates removed, first occurrence kept (Stata ``varlist`` union)."""
    out: list[str] = []
    skip = set(facets)
    for tok in tokens:
        if tok in columns:
            new = [tok]
        elif any(ch in tok for ch in "*?"):
            new = [c for c in columns if c not in skip and fnmatch.fnmatchcase(str(c), tok)]
            if not new:
                raise DesignError(f"outcome pattern '{tok}' matches no column of the data",
                                  rc=111)
        elif re.fullmatch(r"[^-\s]+-[^-\s]+", tok):
            lo, hi = tok.split("-")
            if lo in columns and hi in columns and columns.index(lo) <= columns.index(hi):
                new = [c for c in columns[columns.index(lo) : columns.index(hi) + 1]
                       if c not in skip]
            else:
                new = [tok]
        else:
            new = [tok]
        for v in new:
            if v not in out:
                out.append(v)
    return out


def _nested_info(effect: str) -> tuple[list[str], list[str]]:
    """Child facets (before the first ``|``) and parent facets (all later groups)."""
    groups = effect.split("|")
    child = groups[0].split("#")
    parents = [f for g in groups[1:] for f in g.split("#")]
    return child, parents


def check_nesting_spec(effects: list[str]) -> None:
    """Spec-level nesting check (Python-only guard; Stata accepts these and gives garbage).

    A facet nested in ``f|parents`` must appear in every other term either as a parent or
    as a child nested in (at least) the same parents: ``p i i|p`` (``i`` also crossed as a
    main effect) and ``p t|p p#t`` (``t`` crossed with its own parent) are rejected.

    Raises
    ------
    DesignError
        Naming the facet and the conflicting terms.
    """
    for e in effects:
        if "|" not in e:
            continue
        child, parents = _nested_info(e)
        if len(child) != 1:
            continue  # only ``f|...`` nests f (S30); ``p#i|h`` crosses p
        c = child[0]
        for o in effects:
            o_child, o_par = _nested_info(o)
            if c in o_par or c not in o_child or set(parents) <= set(o_par):
                continue
            raise DesignError(
                f"facet '{c}' is nested in '{e}' but also appears crossed in '{o}'; a "
                "facet cannot be both nested and crossed with its parent(s)",
                rc=198,
            )


def _check_columns(df: pd.DataFrame, outcomes: list[str], facets: list[str]) -> None:
    cols = list(df.columns)
    miss_f = [f for f in facets if f not in cols]
    miss_o = [o for o in outcomes if o not in cols]
    if miss_f or miss_o:
        parts = []
        if miss_f:
            parts.append(f"facet column(s) {miss_f}")
        if miss_o:
            parts.append(f"outcome column(s) {miss_o}")
        raise DesignError(
            "not found in the data: " + " and ".join(parts) + f"; available columns: {cols}",
            rc=111,
        )


def prepare_input(df: pd.DataFrame, design: ParsedDesign,
                  missing: str = "listwise") -> PreparedInput:
    """Validate ``df`` against ``design`` and build the engine inputs.

    Order of the steps, as in the Stata command (mvgstudy.ado v1.5.2):

    1. outcome and facet columns exist (rc 111); outcomes are numeric (rc 109) and finite;
    2. rows with a missing outcome are excluded (the estimation sample; a note gives the
       count); with ``missing="pairwise"`` only rows on which every outcome is missing, and
       an outcome with no observation left is an error (rc 2000); no rows left -> rc 2000;
    3. each facet, in sorted order: numeric (rc 109; string facets must be coded first, for
       example with ``pandas.factorize``), no missing value in the estimation sample (rc 416);
    4. the facets identify one row per cell in the estimation sample (rc 459);
    5. facet levels are coded from the sorted distinct values of the estimation sample.

    Raises
    ------
    DesignError
        On any violated check; ``rc`` is the Stata return code and the message names the
        offending columns or cells.
    """
    if not isinstance(df, pd.DataFrame):
        raise DesignError(f"data must be a pandas DataFrame, got {type(df).__name__}")
    facets = list(design.facets)
    outcomes = _expand_outcomes(list(design.outcomes), [str(c) for c in df.columns], facets)
    clash = [o for o in outcomes if o in facets]
    if clash:
        raise DesignError(f"column(s) {clash} are used both as outcome and as facet")
    check_nesting_spec(list(design.effects))
    _check_columns(df, outcomes, facets)

    # ---- outcomes: numeric, finite
    ycols = []
    for o in outcomes:
        s = df[o]
        if not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)):
            raise DesignError(f"outcome column '{o}' is not numeric (dtype {s.dtype})", rc=109)
        v = s.to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(v).any():
            raise DesignError(f"outcome column '{o}' contains infinite values")
        ycols.append(v)
    Y_all = np.column_stack(ycols) if ycols else np.zeros((len(df), 0))

    # ---- estimation sample: rows with a missing outcome are excluded first (S4);
    #      pairwise (1.6.0): only rows on which every outcome is missing
    if missing not in ("listwise", "pairwise"):
        raise ValueError(f"missing must be 'listwise' or 'pairwise', got {missing!r}")
    if missing == "pairwise":
        keep = ~np.isnan(Y_all).all(axis=1)
    else:
        keep = ~np.isnan(Y_all).any(axis=1)
    n_in = len(df)
    n_drop = int(n_in - keep.sum())
    if keep.sum() == 0:
        raise DesignError("no observations: every row has a missing outcome", rc=2000)
    if missing == "pairwise":
        for j, o in enumerate(outcomes):
            if np.isnan(Y_all[keep, j]).all():
                raise DesignError(f"outcome {o} has no observations in the estimation sample",
                                  rc=2000)
    rows = np.flatnonzero(keep)
    kept = df.iloc[rows]

    # ---- facets: numeric (S6) and nonmissing in the estimation sample (S5)
    for f in facets:
        s = kept[f]
        if not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)):
            raise DesignError(
                f"facet column '{f}' is not numeric (dtype {s.dtype}); facets must be numeric "
                "codes (for example pandas.factorize(..., sort=True)[0] + 1)",
                rc=109,
            )
        nmiss = int(s.isna().sum())
        if nmiss:
            raise DesignError(
                f"facet column '{f}' has {nmiss} missing value(s) in the estimation sample",
                rc=416,
            )

    # ---- one row per cell in the estimation sample (S7)
    dup = kept.duplicated(subset=facets, keep=False)
    if dup.any():
        n_rep = int(kept.duplicated(subset=facets, keep="first").sum())
        sizes = kept.loc[dup].groupby(facets, sort=True).size()
        shown = []
        for key, n in list(sizes.items())[:10]:
            key = key if isinstance(key, tuple) else (key,)
            cell = ", ".join(f"{f}={k}" for f, k in zip(facets, key, strict=True))
            shown.append(f"({cell}) x{n}")
        more = len(sizes) - len(shown)
        extra = f" (and {more} more)" if more > 0 else ""
        raise DesignError(
            f"{n_rep} observation(s) repeat a combination of the facet columns {facets}; each "
            f"cell may appear only once (replicates within cells are not supported): "
            f"{len(sizes)} repeated cell(s), e.g. " + "; ".join(shown) + extra,
            rc=459,
        )

    notes: list[str] = []
    # ---- coding from sorted distinct values of the estimation sample
    levels: dict[str, np.ndarray] = {}
    vanished: dict[str, list[Any]] = {}
    Z = np.zeros((len(kept), len(facets)))
    fl = np.zeros(len(facets))
    for k, f in enumerate(facets):
        lev, inv = np.unique(kept[f].to_numpy(dtype=float), return_inverse=True)
        levels[f] = lev
        Z[:, k] = inv.ravel() + 1
        fl[k] = lev.shape[0]
        if n_drop:
            allv = df[f].to_numpy(dtype=float)
            gone = sorted(set(allv[~np.isnan(allv)].tolist()) - set(lev.tolist()))
            if gone:
                vanished[f] = gone

    if n_drop:
        notes.append(
            f"note: {n_drop} observation(s) excluded because of missing values in the "
            "outcome variables" if missing == "listwise" else
            f"note: {n_drop} observation(s) excluded because all outcome variables are missing"
        )
        for f, g in vanished.items():
            notes.append(f"facet '{f}': level(s) {g} not present in the estimation sample")

    prep = PreparedInput(
        Y=Y_all[keep, :],
        Z=Z,
        Z_raw=kept[facets].reset_index(drop=True),
        facetlevels=fl,
        outcomes=outcomes,
        facets=facets,
        levels=levels,
        rows=rows,
        n_rows_input=n_in,
        n_rows_dropped=n_drop,
        n_cells_dropped=n_drop,
        dropped_index=list(df.index[~keep]),
        vanished_levels=vanished,
        notes=notes,
        missing=missing,
    )
    prep.nesting = _nesting_report(prep, list(design.effects))
    return prep


def _nesting_report(prep: PreparedInput, effects: list[str]) -> dict[str, str]:
    """Classify how each nested effect's child levels are coded (informational)."""
    out: dict[str, str] = {}
    col = {f: k for k, f in enumerate(prep.facets)}
    for e in effects:
        if "|" not in e:
            continue
        child, parents = _nested_info(e)
        c_idx = [col[f] for f in child]
        p_idx = sorted({col[f] for f in parents})
        key_c = [tuple(r) for r in prep.Z[:, c_idx]]
        key_p = [tuple(r) for r in prep.Z[:, p_idx]]
        under: dict[tuple, set] = {}
        for kc, kp in zip(key_c, key_p, strict=True):
            under.setdefault(kc, set()).add(kp)
        out[e] = "unique" if max(len(v) for v in under.values()) == 1 else "reused"
    return out
