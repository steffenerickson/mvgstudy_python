"""Balanced G-study: df, SSCP per effect (crossed + nested), mean CP, EMCP and P matrix.

Ports of the Mata methods ``mvgstudy_main_routine``, ``get_p``, ``get_mscplist``,
``get_compsstacked``, ``emcpmatrixprocedure`` (EMS inversion), ``get_df_balanced``,
``get_sscp_all``, ``get_sscp_for_effect`` (crossed effects; nested effects dispatch to
:mod:`mvgstudy._sscp_nested`) and ``_cache_cellmeans``.

Index conventions: Python is 0-based; Mata anchors (``# mata:<lines>``) are 1-based.
Cell codes in ``Z_data`` are 1-based (as in Mata), so the packed-row formula
``1 + sum((code_j - 1) * prod(levels after j))`` is computed as in Mata and then shifted by
one to index a numpy row.  ``sscplist`` / ``mscplist`` keys are ``"1".."n"`` and
``covcomps`` keys ``"emcp1".."emcpn"`` (both 1-based strings, as in Mata).

No ``reshape`` is used anywhere in this module.
"""

from __future__ import annotations

import numpy as np

from ._linalg import luinv as _luinv
from ._linalg import group_ids
from ._linalg import mm as _mm
from ._parse import effect_subset


def _tokens_hash(s: str) -> list[str]:
    """Mata ``tokens(subinstr(s, "#", " "))``."""
    return s.replace("#", " ").split()


def _tokens_pipe(effect: str) -> tuple[list[str], list[str]]:
    """Nested (``toks[1]``) and nesting (``toks[3], toks[5], ...``) facets of a ``|`` effect.

    Mata ``tokens(effect, "|")`` returns the ``|`` separators as tokens, so the groups are
    the odd-numbered tokens; here we split on ``|`` directly (empty groups dropped, as
    ``tokens`` drops them).
    """
    groups = [g for g in effect.split("|") if g.strip() != ""]
    nested = _tokens_hash(groups[0])
    nesting: list[str] = []
    for g in groups[1:]:
        nesting.extend(_tokens_hash(g))
    return nested, nesting


def _packed_rows(cell_idx: np.ndarray, level_counts) -> np.ndarray:
    """Mata packed-integer key ``1 + sum_j (idx_j - 1) * prod(level_counts after j)`` for
    every row of ``cell_idx`` (last column fastest), as a 1-D float array (1-based)."""
    n = cell_idx.shape[0]
    key = np.ones(n)
    mult = 1.0
    for jj in range(cell_idx.shape[1] - 1, -1, -1):
        key = key + (cell_idx[:, jj] - 1.0) * mult
        mult = mult * level_counts[jj]
    return key


def _lookup_rows(self, cell_idx_target: np.ndarray, level_counts, keyed_cells: np.ndarray,
                 is_bal) -> np.ndarray:
    """0-based rows of a cached cell-means matrix for each row of ``cell_idx_target``.

    Balanced: the packed key *is* the 1-based row (complete lexicographic grid).
    Unbalanced: Mata looks the packed key up in ``_build_idx_map`` (mata:966-983).  The
    cache rows are in lexicographic order, so their packed keys are strictly increasing and a
    sorted search is the same lookup; every target key is checked to exist, which Mata
    guarantees structurally (an observed alpha cell projects onto an observed beta cell).
    """
    key = _packed_rows(cell_idx_target, level_counts)
    if is_bal:
        return key.astype(np.intp) - 1
    map_keys = _packed_rows(keyed_cells, level_counts)
    pos = np.searchsorted(map_keys, key)
    if not (np.all(pos < map_keys.shape[0]) and np.array_equal(map_keys[pos], key)):
        raise RuntimeError("internal error: cell missing from the cell-means lookup")
    return pos


# mata:357-365
def mvgstudy_main_routine(self):
    if self.err_rc:
        return
    self.get_facetlevelproducts()
    self.get_p()
    if not (self.cp_solved or self.pw_done):
        self.get_mscplist()
        self.get_compsstacked()
        self.emcpmatrixprocedure()
    self._count_npsd()


# mata:486-512
def get_p(self):
    """EMS coefficient matrix: ``P[row, col] = flproducts[col]`` for ``row <= col`` when
    effect ``row`` is a facet subset of effect ``col``.  The last column (residual) skips the
    subset test and is ``flproducts[n]`` in every row, as in Mata."""
    n_eff = len(self.effects)
    P = np.zeros((n_eff, n_eff))
    for col in range(n_eff):
        P[: col + 1, col] = self.flproducts[col]
    # Residual (last effect) column is skipped: every effect is a subset of it.
    for row in range(n_eff):
        for col in range(n_eff - 1):
            if not effect_subset(self.effects[row], self.effects[col]):
                P[row, col] = 0.0
    self.P = P


# mata:514-524
def get_mscplist(self):
    """Mean SSCP: ``SSCP_i / df_i``.  Mata gives missing for ``df_i == 0`` (no guard); numpy
    would give inf/nan with a warning, so df == 0 is mapped to an all-NaN matrix explicitly."""
    self.mscplist = {}
    for i in range(len(self.effects)):
        sscp = np.asarray(self.sscplist[str(i + 1)], dtype=float)
        d = float(self.df[i])
        if d == 0.0:
            temp = np.full(sscp.shape, np.nan)  # Mata: x/0 = . (missing)
        else:
            temp = sscp / d
        self.mscplist[str(i + 1)] = temp


# mata:526-535
def get_compsstacked(self):
    blocks = [self.mscplist[str(i + 1)] for i in range(len(self.effects))]
    self.compsstacked = np.vstack(blocks) if blocks else np.zeros((0, 0))




# mata152:671-708
def emcpmatrixprocedure(self):
    """Covariance components ``emcp_i = sum_j inv(P)[i, j] * MSCP_j``.

    ``luinv(P)`` has no rank check in Mata: a singular P yields all-missing components,
    reproduced by :func:`_luinv`.  The j-sum is accumulated in Mata's order (start at 0, add
    ``MSCP_j * inv_p[i, j]`` for j = 1..m); vectorizing over i keeps the per-element order.

    An effect with ``df <= 0`` (or missing df) has no mean-square matrix (S2: possible on the
    rank-deficient fallback path, where df comes from observed cell counts, and for a facet
    with one level).  Its MSCP enters the sum as zero, every component whose EMS equation
    involves it (``P[i, j] != 0``) is set to missing, and a note names the effects.
    """
    self.covcomps = {}
    skip = self.compsstacked.shape[1]
    m = self.P.shape[1]
    blocks = [self.compsstacked[j * skip:(j + 1) * skip, :] for j in range(m)]
    inv_p = _luinv(self.P)
    df = np.asarray(self.df, dtype=float).ravel()
    noest = np.isnan(df) | (df <= 0)
    dropped = np.zeros(m, dtype=bool)
    res = np.zeros((m, skip, skip))
    for j in range(m):
        if noest[j]:
            dropped |= self.P[:, j] != 0
            continue
        res = res + blocks[j][None, :, :] * inv_p[:, j][:, None, None]
    for i in range(m):
        self.covcomps["emcp" + str(i + 1)] = (np.full((skip, skip), np.nan) if dropped[i]
                                              else res[i].copy())
    if noest.any() and not self.quiet_:
        self.notes.append(
            "Note: effect(s) " + " ".join(e for e, x in zip(self.effects, noest, strict=True)
                                          if x)
            + " have df <= 0 and are not estimable; components set to missing: "
            + " ".join(e for e, x in zip(self.effects, dropped, strict=True) if x)
        )


# mata:630-680
def get_df_balanced(self):
    """Crossed ``f1#f2``: prod(n_f - 1).  Nested ``f1|f2|...``: prod(n_nesting) *
    prod(n_nested - 1), nesting = every group after the first ``|``."""
    fidx = {}
    for fi, f in enumerate(self.facets):
        fidx.setdefault(f, fi)  # first match, as Mata's break
    df = np.full(len(self.effects), np.nan)
    for i, eff in enumerate(self.effects):
        if "|" in eff:
            nested_facs, nesting_facs = _tokens_pipe(eff)
            d = 1.0
            for f in nesting_facs:
                if f in fidx:
                    d = d * self.facetlevels[fidx[f]]
            for f in nested_facs:
                if f in fidx:
                    d = d * (self.facetlevels[fidx[f]] - 1)
        else:
            d = 1.0
            for f in _tokens_hash(eff):
                if f in fidx:
                    d = d * (self.facetlevels[fidx[f]] - 1)
        df[i] = d
    self.df = df


# mata:757-783
def get_sscp_all(self):
    """Balanced: effects 1..n-1 directly, residual = total SSCP minus their sum.
    Unbalanced (rank-deficient CP fallback): every effect directly, weighted by cell size."""
    self.sscplist = {}
    k = self.Y_data.shape[1]
    n_eff = len(self.effects)
    if self.is_bal:
        for i in range(n_eff - 1):
            self.sscplist[str(i + 1)] = self.get_sscp_for_effect(self.effects[i])
        Yc = self.Y_data - self.Y_data.mean(axis=0)
        sscp_total = _mm(Yc.T, Yc)
        sscp_sum = np.zeros((k, k))
        for i in range(n_eff - 1):
            sscp_sum = sscp_sum + self.sscplist[str(i + 1)]
        self.sscplist[str(n_eff)] = sscp_total - sscp_sum
    else:
        for i in range(n_eff):
            self.sscplist[str(i + 1)] = self.get_sscp_for_effect(self.effects[i])


# mata:786-899
def get_sscp_for_effect(self, effect):
    """SSCP of one crossed effect by Moebius inclusion-exclusion over its facet subsets;
    nested effects dispatch to ``get_sscp_nested``.

    Cache keys follow Mata exactly: the raw effect string for alpha, and the beta subset
    joined in alpha-token order (not canonical); cell columns follow key-token order.
    """
    if "|" in effect:
        return self.get_sscp_nested(effect)

    alpha_active = _tokens_hash(effect)
    nfacets_alpha = len(alpha_active)
    k_out = self.Y_data.shape[1]

    self._cache_cellmeans(effect)
    entry_alpha = self.cmcache[effect]
    cell_idx_alpha = entry_alpha[:, :nfacets_alpha]
    ncells_alpha = entry_alpha.shape[0]

    adj = np.zeros((ncells_alpha, k_out))
    nsubs = 2 ** nfacets_alpha

    for b in range(nsubs):
        # beta = subset of alpha_active indicated by bitmask b (bit j-1 <-> facet j)
        beta_cols = [j for j in range(nfacets_alpha) if (b >> j) & 1]
        beta_facets = [alpha_active[j] for j in beta_cols]
        nbeta = len(beta_facets)
        sign = (-1.0) ** (nfacets_alpha - nbeta)

        if nbeta == 0:
            # Grand mean: same correction for every alpha cell
            self._cache_cellmeans("")
            grand = np.asarray(self.cmcache[""]).ravel()
            adj = adj + sign * grand[None, :]
        else:
            beta_str = "#".join(beta_facets)
            self._cache_cellmeans(beta_str)
            entry_beta = self.cmcache[beta_str]
            means_beta = entry_beta[:, nbeta:]

            # Column of cell_idx_alpha for each beta facet (first match), i.e. beta_cols,
            # unless a facet name repeats inside the effect (Mata breaks at first match).
            beta_in_alpha_cols = [alpha_active.index(f) for f in beta_facets]
            beta_level_counts = [
                self.facetlevels[self.facets.index(f)] for f in beta_facets
            ]
            rows = _lookup_rows(self, cell_idx_alpha[:, beta_in_alpha_cols],
                                beta_level_counts, entry_beta[:, :nbeta], self.is_bal)
            adj = adj + sign * means_beta[rows, :]

    if self.is_bal:
        n_outside = self.Y_data.shape[0] / ncells_alpha
        return n_outside * _mm(adj.T, adj)
    # Unbalanced: weight each cell's outer product by its own cell size
    sz_u = np.asarray(self.szcache[effect], dtype=float)
    return _mm((adj * sz_u[:, None]).T, adj)


# mata:902-960
def _cache_cellmeans(self, effect):
    """Cell codes and means for the facets in ``effect`` (``"#"``-joined; key order = column
    order), sorted lexicographically (first facet slowest).

    ``cmcache[effect]``: (ncells, nfac + k) = (cell codes | cell means);
    ``szcache[effect]``: 1-D cell sizes.  ``""``: grand mean (1-D, length k) and ``[n]``.
    """
    if effect in self.cmcache:
        return

    Y = self.Y_data
    if effect == "":
        self.cmcache[""] = Y.mean(axis=0)
        self.szcache[""] = np.array([float(Y.shape[0])])
        return

    active_facets = _tokens_hash(effect)
    facet_cols = [self.facets.index(f) for f in active_facets]

    Z_sub = self.Z_data[:, facet_cols]
    # Cells in Mata order(Z_sub, 1..c) order (lexicographic, first column slowest); sums
    # accumulate in row order within each cell, as the stable sort + scan does.
    ids, ng, first = group_ids(Z_sub)
    sizes = np.bincount(ids, minlength=ng).astype(float)
    cell_idx = Z_sub[first, :]
    sums = np.column_stack([np.bincount(ids, weights=Y[:, j], minlength=ng)
                            for j in range(Y.shape[1])]) if Y.shape[1] else np.zeros((ng, 0))
    means = sums / sizes[:, None]

    self.cmcache[effect] = np.hstack([cell_idx, means])
    self.szcache[effect] = sizes
