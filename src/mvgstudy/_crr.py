"""Projected construct-relevant reliability (CRR).

Port of ``mvcrr.ado`` (1.5.2) and of the CRR section of the Mata class.  ``# mata:`` /
``# ado:`` anchors are 1-based line numbers of the 1.5.1 sources (mvgstudy.mata:2544-3323),
``# mata152:`` anchors of the 1.5.2 sources.

Engine methods (``self`` first, attached to :class:`mvgstudy._engine.Engine`):
``_crr_setup``, ``compute_crr``, ``run_crr_bootstrap``, ``compute_crr_sr``,
``_crr_resolve_idx``, ``_crr_core``, ``_pw_means``, ``_crr_obj_col``, ``_crr_facet_set``,
``_crr_union_effect``, ``_crr_psd``, ``_crr_raw_stack``, ``_crr_push``.

Package entry point called from ``_api.py``: :func:`run_crr`.

Not ported (PLAN.md §0.4): the deprecated ``biascorrect`` path (CRR_bc, lambda_bc, varC and
the Wishart plug-in coefficients built in ``_crr_setup``), the ``*_orth`` r() aliases, and
``nl(#)`` as a synonym for ``nfacet`` in standard mode.  In single-replication (SR) mode
``nl`` is the planned number of lessons and is required, as in Stata.

Index conventions
-----------------
Mata effect/variable indices are 1-based; here they are 0-based.  ``_crr_union_effect``
returns -1 (Mata 0) when no effect has the union facet set.

Corrections of Stata 1.5.1 behaviour (STATA_FIXES.md; all also in Stata 1.5.2)
------------------------------------------------------------------------------
* **S16**: ``d(eps)`` is the plain product of the random facets' D-study sizes (Stata:
  ``exp(sum(ln n))``, then ``r(d_eps)`` round-tripped through ``strofreal``).
* **S13**: ``fix`` targets are matched by facet *set*, not by spelling (shared
  ``apply_fixed_facets``); a facet given twice in ``fix`` is an error (198).
* **S26**: with ``fix``, Stata looks up the object's data column by its position
  in the *reduced* facet list, so ``pwmeans`` groups by the wrong facet when a fixed facet
  sorts before the object.  Here the column comes from the original facet list.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from ._bootstrap import _boot_notes, _jgrp
from ._cpterms import colmeans
from ._dstudy import StataRcError, _confirm_integer_number

_TABLE_ROWS = ["crr_zc", "dbeta", "crr", "Jbar", "Abar", "lambda_zc", "lambda", "erho2_zc",
               "erho2_cov"]
# core names behind the table rows (Mata qidx = (1, 8, 9, 16, 2, 3, 10, 4, 13))
_TABLE_CORE = ["crr_zc", "dbeta", "crr_orth", "Jbar", "Abar", "lam_zc", "lam_orth",
               "erho2_zc", "erho2_orth"]
_BOOT_COLS = ["estimate", "se", "ci_lo", "ci_hi"]
_COV_COLS = ["var_A", "var_J", "var_pi", "cov_AJ", "cov_Api", "cov_Jpi"]


# --------------------------------------------------------------------------------------
# Mata semantics helpers
# --------------------------------------------------------------------------------------
def _gt(a: float, b: float) -> bool:
    """Mata ``a > b``: missing (NaN) is larger than every number; ``. > .`` is false."""
    a_ = math.inf if math.isnan(a) else a
    b_ = math.inf if math.isnan(b) else b
    return a_ > b_


def _tokens(eff: str) -> list[str]:
    return eff.replace("|", " ").replace("#", " ").split()


# --------------------------------------------------------------------------------------
# Small engine methods
# --------------------------------------------------------------------------------------
# mata:2571-2578
def _crr_facet_set(self, eff: str) -> list[str]:
    """Sorted facet set of an effect string (``"h#i|p"`` -> ``["h", "i", "p"]``)."""
    return sorted(_tokens(eff))


# mata:2582-2594
def _crr_union_effect(self, e1: int, e2: int) -> int:
    """0-based index of the effect whose facet set is the union of those of ``e1`` and
    ``e2``; -1 if the design has no such effect."""
    key = sorted(set(self._crr_facet_set(self.effects[e1]))
                 | set(self._crr_facet_set(self.effects[e2])))
    for ei, eff in enumerate(self.effects):
        if self._crr_facet_set(eff) == key:
            return ei
    return -1


# mata:2598-2614
def _crr_psd(self, S: np.ndarray) -> tuple[np.ndarray, int]:
    """Nearest-PSD repair by eigenvalue clipping.  Returns ``(matrix, fl)``; ``fl = 1`` when
    an eigenvalue below -1e-12 was clipped, otherwise ``S`` is returned unchanged."""
    if not np.isfinite(S).all():
        # symeigensystem gives missing eigenvalues; min(L) < -1e-12 is false in Mata
        return S, 0
    L, X = np.linalg.eigh(S)
    if L.min() < -1e-12:
        L = L * (L > 0)
        out = X @ np.diag(L) @ X.T
        return (out + out.T) / 2, 1
    return S, 0


# mata:3115-3134
def _crr_resolve_idx(self, avn: str, jvn: str, pvn: str) -> tuple[int, int, int]:
    """0-based positions of the A, J and prevalence variables in ``varlist`` (last match
    wins, as in Mata)."""
    ai = ji = pvi = -1
    for i, v in enumerate(self.varlist):
        if v == avn:
            ai = i
        if v == jvn:
            ji = i
        if v == pvn:
            pvi = i
    if ai < 0 or ji < 0 or pvi < 0:
        raise StataRcError(198, "could not locate A/J/prevalence variables in the "
                                "G-study varlist")
    return ai, ji, pvi


# mata:3082-3095
def _pw_means(self, Y: np.ndarray, zcol: np.ndarray) -> np.ndarray:
    """Person-weighted means: the mean over the distinct values of ``zcol`` of the
    within-group column means of ``Y``.  Per outcome over its observed rows; groups without
    the outcome are left out of that outcome's average (0.2.0; identical on complete
    data)."""
    Y = np.asarray(Y, dtype=float)
    uniq, inv = np.unique(np.asarray(zcol), return_inverse=True)
    acc = np.empty((uniq.shape[0], Y.shape[1]))
    for u in range(uniq.shape[0]):
        acc[u] = colmeans(Y[inv == u])
    return colmeans(acc)


# mata:3100-3111
def _crr_obj_col(self) -> int:
    """0-based column of ``Z_data`` holding the first facet of ``effects[0]`` (the facet for
    which the G-study bootstrap stores per-replicate person-weighted means)."""
    fac = _tokens(self.effects[0])[0]
    for fc, f in enumerate(self.facets):
        if f == fac:
            return fc
    raise StataRcError(198, f"object facet '{fac}' not found among design facets")


# mata:2768-2778
def _crr_raw_stack(self, store: dict, m_orig: int) -> np.ndarray:
    """Stack ``store["emcp1"] .. store["emcp<m_orig>"]`` into an ``(m_orig*k) x k`` array."""
    k = self.Y_data.shape[1]
    if m_orig == 0:
        return np.zeros((0, k))
    return np.vstack([np.asarray(store[f"emcp{ei}"], dtype=float).reshape(k, k)
                      for ei in range(1, m_orig + 1)])


# --------------------------------------------------------------------------------------
# Design-level setup
# --------------------------------------------------------------------------------------
# mata:2628-2764
def _crr_setup(self, obj: str, avn: str, jvn: str, pvn: str, nf_names, nf_ns,
               use_current: bool, sr_mode: bool, sr_nl) -> None:
    """Design-level structures for the CRR core, on the (possibly fix-augmented) design.

    Fills ``crr_facets``, ``crr_facetn``, ``crr_deps`` and, in ``crr_state``:
    ``idx`` (A, J, pi positions), ``obj``, ``sr``, ``objcol``, ``oi`` (object effect),
    ``m``, ``use``, ``div``, ``pair``, ``names``, ``srnl``.
    """
    st: dict[str, Any] = {}
    st["idx"] = self._crr_resolve_idx(avn, jvn, pvn)
    st["obj"] = obj
    st["sr"] = bool(sr_mode)

    # Object facet column of Z_data (for pwmeans).  S26: Mata searches the facet list as
    # reduced by fix, whose positions no longer index Z_data; use the full facet list.
    full_facets = self.orig_facets if self.aug_w is not None and self.aug_w.size else \
        self.facets
    objcol = -1
    for fk, f in enumerate(full_facets):
        if f == obj:
            objcol = fk
    if objcol < 0 or obj not in self.facets:
        raise StataRcError(198, f"object={obj!r} is not a facet of the design")
    st["objcol"] = objcol

    m = len(self.effects)
    oi = -1
    for ei, eff in enumerate(self.effects):
        if eff == obj:
            oi = ei
    if oi < 0:
        raise StataRcError(198, f"object={obj!r} is not a main effect of the design "
                                "(after fix augmentation)")
    st["oi"] = oi

    if sr_mode:
        if m != 1:
            raise StataRcError(198, "single-replication mode requires a one-effect "
                                    "design")
        st["m"] = 2
        st["use"] = np.array([True, True])
        st["div"] = np.array([1.0, float(sr_nl)])
        st["pair"] = np.array([[0, 1], [1, 1]])
        st["names"] = [obj, "L_" + obj]
        st["srnl"] = float(sr_nl)
        self.crr_deps = float(sr_nl)
        self.crr_facets = []
        self.crr_facetn = np.zeros(0)
    else:
        fl = np.asarray(self.facetlevels, dtype=float).reshape(-1)
        ranfac: list[str] = []
        ran_n: list[float] = []
        for fk, f in enumerate(self.facets):
            if f == obj:
                continue
            ranfac.append(f)
            ran_n.append(float(fl[fk]) if use_current else math.nan)
        nran = len(ranfac)
        if not use_current:
            for name, n in zip(nf_names, nf_ns, strict=True):
                if name not in ranfac:
                    raise StataRcError(198, f"nfacet facet '{name}' is not a random "
                                            "non-object facet of the design")
                ran_n[ranfac.index(name)] = float(n)
            missing = [f for f, n in zip(ranfac, ran_n, strict=True) if math.isnan(n)]
            if missing:
                raise StataRcError(198, "nfacet must give a D-study size for every "
                                        "random non-object facet; missing: "
                                        + " ".join(missing))
        use = np.zeros(m, dtype=bool)
        div = np.full(m, math.nan)
        names = []
        for ei, eff in enumerate(self.effects):
            names.append(eff)  # real effect name (Stata rownames use "_" for "#" and "|")
            if ei == oi or obj in _tokens(eff):
                use[ei] = True
            if not use[ei]:
                continue
            d = 1.0
            for f in self._crr_facet_set(eff):
                if f in ranfac:
                    d = d * ran_n[ranfac.index(f)]
            div[ei] = d
        # S16: plain product (Stata: exp(sum(ln(ran_n))), not exactly an integer)
        self.crr_deps = float(math.prod(ran_n)) if nran > 0 else 1.0
        st["srnl"] = math.nan
        pair = np.zeros((m, m), dtype=int)
        for ei in range(m):
            for e2 in range(m):
                u = self._crr_union_effect(ei, e2)
                if u < 0:
                    raise StataRcError(
                        198, f"no effect of the design has the facets of "
                             f"'{self.effects[ei]}' and '{self.effects[e2]}' combined; the "
                             "termlist must be a complete decomposition")
                pair[ei, e2] = u
        st["m"] = m
        st["use"] = use
        st["div"] = div
        st["pair"] = pair
        st["names"] = names
        self.crr_facets = ranfac
        self.crr_facetn = np.array(ran_n, dtype=float)
    self.crr_state = st


# --------------------------------------------------------------------------------------
# Shared core
# --------------------------------------------------------------------------------------
# mata:2816-3008
def _crr_core(self, raw: np.ndarray, means, sm: np.ndarray, sig_mode: int, s1: float,
              s2: float, s3: float, sr_rho: float = math.nan) -> dict[str, float]:
    """Evaluate the CRR panel for one stack of raw (original-design, pre-augmentation)
    component matrices and one row of outcome means.

    Returns the core quantities by name (Mata's 25-slot row without the deprecated
    bias-corrected slots 11, 12, 22, 25): ``crr_zc Abar lam_zc erho2_zc sigmae ntrunc ub
    dbeta crr_orth lam_orth erho2_orth psdfix beta Jbar mupi VO_zc VO_orth err_zc err_orth
    num_zc num_orth``.  The per-effect detail is left in ``crr_state["last"]``.
    """
    st = self.crr_state
    raw = np.asarray(raw, dtype=float)
    means = np.asarray(means, dtype=float).reshape(-1)
    k = raw.shape[1]
    m_orig = raw.shape[0] // k
    m = st["m"]
    sr = st["sr"]
    oi = st["oi"]
    use = st["use"]
    div = st["div"]
    pair = st["pair"]
    ai, ji, pvi = st["idx"]
    idx3 = [ai, ji, pvi]
    Abar, Jbar, mupi = float(means[ai]), float(means[ji]), float(means[pvi])
    w = np.array([1.0, mupi, Jbar])

    # --- augmented (fix) components; SR mode subtracts the sampling matrix (mata:2847-2855)
    aw = np.eye(m_orig) if self.aug_w is None or self.aug_w.size == 0 else self.aug_w
    nu = 1 if sr else m
    Dst = np.zeros((m, 3, 3))
    Ast = np.zeros((m, 3, 3))
    for u in range(nu):
        comps = np.zeros((k, k))
        for ei in range(m_orig):
            if aw[ei, u] != 0:
                comps = comps + aw[ei, u] * raw[ei * k:(ei + 1) * k, :]
        if u == oi:
            comps = comps - sm
        Ast[u] = comps[np.ix_(idx3, idx3)]

    # --- truncation: zc (diagonals) and orth (row/col zeroing + PSD) (mata:2858-2884)
    # S33 (1.5.2): a variance counts as negative only below -crtol, crtol = 1e-12 x the
    # largest absolute variance in use, so rounding noise around zero is not truncated
    ntrunc = 0
    tr_person = 0
    psdfix = 0
    # Mata max((crtol, ...)) starts at 0 and skips missing values
    dg = np.abs(np.concatenate([np.diag(Ast[u]) for u in range(nu)]))
    crtol = 1e-12 * float(np.nanmax(np.append(dg, 0.0)))
    for u in range(nu):
        A = Ast[u].copy()
        D = np.diag(np.diag(A))
        for i in range(3):
            if A[i, i] < -crtol:
                if use[u]:
                    ntrunc += 1
                    if u == oi and i < 2:
                        tr_person += 1
                D[i, i] = 0.0
                A[i, :] = 0.0
                A[:, i] = 0.0
        A, fl = self._crr_psd(A)
        if use[u]:
            psdfix += fl
        Dst[u] = D
        Ast[u] = A
    if sr:
        # lesson side as a D-study parameter: (0, 0, rho_lp * s_pi) per path (mata:2885-2888)
        Dst[1] = np.diag([0.0, 0.0, sr_rho * Dst[0, 2, 2]])
        Ast[1] = np.diag([0.0, 0.0, sr_rho * Ast[0, 2, 2]])
    D = Dst[oi]
    ub = int(tr_person > 0 and D[0, 0] == 0 and D[1, 1] == 0)

    # --- second-order terms by the ordered-pair union rule (mata:2892-2911)
    Sz = np.zeros(m)
    So = np.zeros(m)
    for ei in range(m):
        for e2 in range(m):
            u = pair[ei, e2]
            Sz[u] += Dst[ei, 1, 1] * Dst[e2, 2, 2]
            So[u] += Ast[ei, 1, 1] * Ast[e2, 2, 2] + Ast[ei, 1, 2] * Ast[e2, 1, 2]
    Vz = np.full(m, math.nan)
    Vo = np.full(m, math.nan)
    for u in range(m):
        if not use[u]:
            continue
        Vz[u] = w @ Dst[u] @ w + Sz[u]
        Vo[u] = w @ Ast[u] @ w + So[u]

    # --- sigma2_eps (mata:2912-2916)
    if sig_mode == 1:
        sigmae = float(s1)
    elif sig_mode == 2:
        sigmae = (mupi * s2 + (1 - mupi) * s1 + mupi * (1 - mupi) * Jbar ** 2) / s3
    else:
        sigmae = 0.0

    # --- errors (mata:2918-2925)
    err_zc = sigmae / self.crr_deps
    err_o = sigmae / self.crr_deps
    for u in range(m):
        if not use[u] or u == oi:
            continue
        err_zc = err_zc + Vz[u] / div[u]
        err_o = err_o + Vo[u] / div[u]

    # --- zero-covariance path (mata:2927-2935)
    D = Dst[oi]
    num_zc = Jbar ** 2 * D[2, 2]
    VO_zc = Vz[oi]
    den_zc = VO_zc + err_zc
    lam_zc = num_zc / VO_zc if _gt(VO_zc, 0) else math.nan
    erho2_zc = VO_zc / den_zc if _gt(den_zc, 0) else math.nan
    crr_zc = num_zc / den_zc if _gt(den_zc, 0) else math.nan

    # --- orthogonal decomposition (mata:2937-2947)
    A = Ast[oi]
    VO_o = Vo[oi]
    beta = Jbar + (A[0, 2] + mupi * A[1, 2]) / A[2, 2] if _gt(A[2, 2], 0) else Jbar
    dbeta = beta - Jbar
    num_o = beta ** 2 * A[2, 2]
    if _gt(num_o, VO_o):  # Cauchy-Schwarz; numeric noise only
        num_o = VO_o
    den_o = VO_o + err_o
    lam_o = num_o / VO_o if _gt(VO_o, 0) else math.nan
    erho2_o = VO_o / den_o if _gt(den_o, 0) else math.nan
    crr_o = num_o / den_o if _gt(den_o, 0) else math.nan

    # --- per-effect detail for the tables (mata:2981-3003)
    comps_rows, cov_rows, names, err_rows, err_names = [], [], [], [], []
    for u in range(m):
        if not use[u]:
            continue
        D = Dst[u]
        A = Ast[u]
        comps_rows.append([D[0, 0], D[1, 1], D[2, 2]])
        cov_rows.append([A[0, 0], A[1, 1], A[2, 2], A[0, 1], A[0, 2], A[1, 2]])
        names.append(st["names"][u])
        if u == oi:
            continue
        err_rows.append([div[u], Vz[u] / div[u], Vo[u] / div[u]])
        err_names.append(st["names"][u])
    st["last"] = {
        "comps": np.array(comps_rows, dtype=float).reshape(-1, 3),
        "cov": np.array(cov_rows, dtype=float).reshape(-1, 6),
        "err": np.array(err_rows, dtype=float).reshape(-1, 3),
        "names": names,
        "errnames": err_names,
    }
    return {
        "crr_zc": crr_zc, "Abar": Abar, "lam_zc": lam_zc, "erho2_zc": erho2_zc,
        "sigmae": sigmae, "ntrunc": float(ntrunc), "ub": float(ub), "dbeta": dbeta,
        "crr_orth": crr_o, "lam_orth": lam_o, "erho2_orth": erho2_o,
        "psdfix": float(psdfix), "beta": beta, "Jbar": Jbar, "mupi": mupi,
        "VO_zc": VO_zc, "VO_orth": VO_o, "err_zc": err_zc, "err_orth": err_o,
        "num_zc": num_zc, "num_orth": num_o,
    }


# mata:3034-3075
def _crr_push(self, raw, means, sm, sig_mode, s1, s2, s3, sr_rho=math.nan) -> dict:
    """Run the core once; return the core values and the labelled detail tables
    (``components``, ``covcomps``, ``errors`` (None without error effects))."""
    res = self._crr_core(raw, means, sm, sig_mode, s1, s2, s3, sr_rho)
    last = self.crr_state["last"]
    ai, ji, pvi = self.crr_state["idx"]
    vcols = [self.varlist[ai], self.varlist[ji], self.varlist[pvi]]
    comps = pd.DataFrame(last["comps"], index=last["names"], columns=vcols)
    cov = pd.DataFrame(last["cov"], index=last["names"], columns=_COV_COLS)
    errors = (pd.DataFrame(last["err"], index=last["errnames"],
                           columns=["divisor", "err_zc", "err_orth"])
              if last["err"].shape[0] > 0 else None)
    return {"core": res, "components": comps, "covcomps": cov, "errors": errors}


def _objcol(self) -> int:
    return self.crr_state["objcol"]


# mata:3015-3030
def compute_crr(self, pw: bool, sig_mode: int, s1: float, s2: float, s3: float) -> dict:
    """Point estimate of the panel (standard mode); see :func:`_crr_push` for the output."""
    if pw:
        means = self._pw_means(self.Y_data, self.Z_data[:, _objcol(self)])
    else:
        means = colmeans(self.Y_data)
    fixed = self.aug_w is not None and self.aug_w.size > 0
    src = self.orig_covcomps if fixed else self.covcomps
    raw = self._crr_raw_stack(src, self.P.shape[0])
    k = self.Y_data.shape[1]
    return self._crr_push(raw, means, np.zeros((k, k)), sig_mode, s1, s2, s3, math.nan)


# mata:3268-3323
def compute_crr_sr(self, nu0: float, nu1: float, nutt: float, rho_lp: float, n0, n1) -> dict:
    """Single-replication mode.  ``n0``/``n1`` are the per-object gold-negative/-positive
    counts, one per row of ``Y_data`` (same order).  Returns the :func:`_crr_push` output
    plus ``sampvar`` (1 x 3 mean sampling variances subtracted in the disattenuation)."""
    means = colmeans(self.Y_data)
    k = self.Y_data.shape[1]
    ai, ji, pvi = self.crr_state["idx"]
    n0 = np.asarray(n0, dtype=float).reshape(-1)
    n1 = np.asarray(n1, dtype=float).reshape(-1)
    if n0.shape[0] != self.Y_data.shape[0] or n1.shape[0] != self.Y_data.shape[0]:
        raise StataRcError(
            198, f"observations in data ({max(n0.shape[0], n1.shape[0])}) differ from "
                 f"the G-study estimation sample ({self.Y_data.shape[0]}); re-run the G-study "
                 "on the current data")
    if (np.isnan(n0).any() or np.isnan(n1).any() or n0.min() <= 0 or n1.min() <= 0):
        raise StataRcError(198, "n0var/n1var must be positive and nonmissing for "
                                "every object")
    # 0.2.0 (SPEC_16 Sec. 9): each term is averaged over the objects that enter that
    # element (one outcome's objects for a variance, both A and J for their covariance);
    # the 0.1.0 formulas on complete data
    Y = self.Y_data
    oA, oJ, oP = ~np.isnan(Y[:, ai]), ~np.isnan(Y[:, ji]), ~np.isnan(Y[:, pvi])
    oAJ = oA & oJ
    piv = Y[oP, pvi]
    msvA = nu0 * np.mean(1 / n0[oA])
    msvJ = nu1 * np.mean(1 / n1[oJ]) + nu0 * np.mean(1 / n0[oJ])
    msvP = np.mean(piv * (1 - piv) / (n0[oP] + n1[oP]))
    sm = np.zeros((k, k))
    sm[ai, ai] = msvA
    sm[ji, ji] = msvJ
    sm[pvi, pvi] = msvP
    sm[ai, ji] = -nu0 * np.mean(1 / n0[oAJ]) if oAJ.any() else 0.0
    sm[ji, ai] = sm[ai, ji]
    raw = self._crr_raw_stack(self.covcomps, 1)
    out = self._crr_push(raw, means, sm, 2, nu0, nu1, nutt, rho_lp)
    out["sampvar"] = pd.DataFrame(
        [[msvA, msvJ, msvP]], index=["sampvar"],
        columns=[self.varlist[ai], self.varlist[ji], self.varlist[pvi]])
    return out


# mata:3145-3247
def run_crr_bootstrap(self, pw: bool, sig_mode: int, s1: float, s2: float, s3: float,
                      ci_alpha: float) -> pd.DataFrame:
    """BCa intervals for the panel from the stored G-study bootstrap/jackknife replicates.

    Each replicate's original-design components (with the fix augmentation applied inside
    the core) and per-replicate means are passed through :func:`_crr_core`.  Returns the
    9 x 4 table (rows ``crr_zc dbeta crr Jbar Abar lambda_zc lambda erho2_zc erho2_cov``,
    columns ``estimate se ci_lo ci_hi``)."""
    B = self.boot_B
    if B is None or (isinstance(B, float) and math.isnan(B)) or B <= 0:
        raise StataRcError(198, "bootstrap=True requires a G-study fitted with "
                                "bootstrap option first")
    B = int(B)
    if (self.boot_means is None or self.boot_means.shape[0] != B
            or (pw and (self.boot_pwmeans is None or self.boot_pwmeans.shape[0] != B))):
        raise StataRcError(198, "per-replicate means not found; refit the G-study with "
                                "bootstrap")
    k = self.Y_data.shape[1]
    m_orig = self.P.shape[0]
    sm = np.zeros((k, k))
    nq = len(_TABLE_CORE)
    if pw:
        bmeans, jmeans = self.boot_pwmeans, self.jack_pwmeans
        means_full = self._pw_means(self.Y_data, self.Z_data[:, _objcol(self)])
    else:
        bmeans, jmeans = self.boot_means, self.jack_means
        means_full = colmeans(self.Y_data)

    fixed = self.aug_w is not None and self.aug_w.size > 0
    src = self.orig_covcomps if fixed else self.covcomps
    res = self._crr_core(self._crr_raw_stack(src, m_orig), means_full, sm, sig_mode, s1, s2,
                         s3)
    th_full = np.array([res[q] for q in _TABLE_CORE], dtype=float)

    def _replay(store, mns, nrep):
        # a replicate is valid when it was stored (0.2.0; Stata 1.6.0 tests boot_means)
        stored = self.boot_means if store is self.boot_store else self.jack_means
        out = np.full((nrep, nq), np.nan)
        for b in range(nrep):
            mrow = mns[b]
            if np.isnan(stored[b, 0]) or np.isnan(mrow[0]):
                continue
            raw = np.vstack([store[f"emcp{ei}"][b].reshape(k, k)
                             for ei in range(1, m_orig + 1)])
            r = self._crr_core(raw, mrow, sm, sig_mode, s1, s2, s3)
            out[b] = [r[q] for q in _TABLE_CORE]
        return out

    bs = _replay(self.boot_store, bmeans, B)
    jk = _replay(self.jack_store, jmeans, self.jack_store["emcp1"].shape[0])

    summ = np.full((nq, 4), np.nan)
    minb, minj = B, jk.shape[0]
    self.bca_nfb_ = 0
    for q in range(nq):
        bvals = bs[:, q][~np.isnan(bs[:, q])]
        jvals = jk[:, q][~np.isnan(jk[:, q])]
        jgrp = _jgrp(self, jk[:, q])  # S34: grouped acceleration
        minb, minj = min(minb, bvals.shape[0]), min(minj, jvals.shape[0])
        se = math.sqrt(float(np.var(bvals, ddof=1))) if bvals.shape[0] > 1 else math.nan
        a = self.bca_acceleration(jvals, jgrp) if jvals.shape[0] >= 2 else 0.0
        if bvals.shape[0] > 0 and not math.isnan(th_full[q]):
            ci = self.bca_ci(bvals, th_full[q], a, ci_alpha)
        else:
            ci = np.array([math.nan, math.nan])
        summ[q] = (th_full[q], se, ci[0], ci[1])
    _boot_notes(self, "CRR", minb, B, minj, jk.shape[0])  # S28/S32
    return pd.DataFrame(summ, index=list(_TABLE_ROWS), columns=list(_BOOT_COLS))


# --------------------------------------------------------------------------------------
# mvcrr.ado: option validation and call flow
# --------------------------------------------------------------------------------------
def _num(x) -> float | None:
    """Stata ``confirm number``: the value, or None if ``x`` is not a (finite) number."""
    if isinstance(x, bool):
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _pairs(spec, opt: str) -> list[tuple[str, str]]:
    """``facet n`` pairs from a dict, a string ``"i 4 h 3"`` or a flat sequence."""
    if isinstance(spec, dict):
        toks = [str(x) for kv in spec.items() for x in kv]
    elif isinstance(spec, str):
        toks = spec.split()
    else:
        try:
            toks = [str(x) for x in spec]
        except TypeError:
            toks = None
        if toks is None:
            raise StataRcError(198, f"{opt} must be a dict mapping facet names to integers, "
                                    f"got {type(spec).__name__}")
    if len(toks) % 2 != 0:
        ex = "fix={'l': 4}" if opt == "fix" else "nfacet={'l': 4, 'r': 2}"
        raise StataRcError(198, f"{opt} requires alternating facet names and "
                                f"integers, e.g. {ex}")
    return [(toks[2 * i], toks[2 * i + 1]) for i in range(len(toks) // 2)]


def _given(x) -> bool:
    if x is None:
        return False
    if isinstance(x, str):
        return x.strip() != ""
    if isinstance(x, dict):
        return len(x) > 0
    try:
        return len(x) > 0
    except TypeError:
        return True


def _column(data, spec, opt: str) -> np.ndarray:
    """Per-row counts for n0var/n1var: a column name of ``data`` or an array."""
    if isinstance(spec, str):
        if data is None:
            raise StataRcError(198, f"{opt} names a variable but no data were "
                                    "supplied")
        if spec not in data.columns:
            raise StataRcError(111, f"variable {spec} not found")
        s = data[spec]
        if not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)):
            raise StataRcError(7, f"variable {spec} is not numeric")
        return s.to_numpy(dtype=float, na_value=np.nan)
    try:
        return np.asarray(spec, dtype=float).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise StataRcError(7, f"{opt} is not numeric") from exc


def run_crr(eng, *, object, nfacet=None, current=False, fix=None, avar=None, jvar=None,
            pvar=None, nu0=None, nu1=None, nutt=None, sigmae=None, n0var=None, n1var=None,
            rho_lp=None, nl=None, pwmeans=False, bootstrap=False, ci_level=95,
            data=None) -> dict:
    """Projected construct-relevant reliability on a copy of ``eng`` (never mutated).

    Validation mirrors ``mvcrr.ado``; failures raise :class:`StataRcError` with Stata's rc
    (301: no G-study; 198: invalid options; 111/7: n0var/n1var column missing/not numeric).

    ``nfacet`` / ``fix``: dict ``{facet: n}``, a string ``"i 4 h 3"`` or a flat sequence.
    ``nl``: planned number of lessons, single-replication mode only (required there).
    ``n0var`` / ``n1var`` (SR mode): column names of ``data`` (the rows the G-study was
    estimated on, in the same order) or arrays of that length.

    Returns a dict with the fields of :class:`mvgstudy.results.CRRResult`.
    """
    # --- G-study present, three outcomes (ado:46-56)
    if eng is None or not getattr(eng, "varlist", None):
        raise StataRcError(301, "no G-study results")
    if len(eng.varlist) != 3:
        raise StataRcError(198, "crr requires a G-study with exactly 3 outcome variables "
                                f"(A J prevalence); found {len(eng.varlist)}")
    obj = str(object).strip()
    facets = list(eng.facets)
    if obj not in facets:
        raise StataRcError(198, f"object={obj!r} is not a facet of the design "
                                f"(facets: {' '.join(facets)})")
    if obj not in eng.effects:
        raise StataRcError(198, f"object={obj!r} must be a main effect of the design "
                                f"(effects: {' '.join(eng.effects)})")
    srmode = len(eng.effects) == 1

    # --- variable roles (ado:72-87)
    vl = list(eng.varlist)
    avar = vl[0] if not avar else str(avar)
    jvar = vl[1] if not jvar else str(jvar)
    pvar = vl[2] if not pvar else str(pvar)
    for v in (avar, jvar, pvar):
        if v not in vl:
            raise StataRcError(198, f"variable '{v}' is not among the G-study outcome "
                                    f"variables ({' '.join(vl)})")
    if avar == jvar or avar == pvar or jvar == pvar:
        raise StataRcError(198, "avar, jvar, and pvar must name three distinct "
                                "variables")

    # --- fix (ado:92-126; S13: a facet given twice is an error)
    fixed_names: list[str] = []
    fixed_ns: list[float] = []
    if _given(fix):
        if srmode:
            raise StataRcError(198, "fix is not available in single-replication mode "
                                    "(one-effect design)")
        for fn, fv in _pairs(fix, "fix"):
            if fn not in facets:
                raise StataRcError(198, f"fix facet '{fn}' is not a facet of the "
                                        f"design (facets: {' '.join(facets)})")
            if fn == obj:
                raise StataRcError(198, f"fix facet '{fn}' is the object of "
                                        "measurement; cannot fix the object")
            if fn in fixed_names:
                raise StataRcError(198, f"facet '{fn}' given more than once in fix")
            v = _confirm_integer_number(fv)
            if v is None or v <= 0:
                raise StataRcError(198, f"fix values must be positive integers (got "
                                        f"'{fv}' for facet '{fn}')")
            fixed_names.append(fn)
            fixed_ns.append(v)

    # --- D-study sizes (ado:132-224)
    random_facets = [f for f in facets if f != obj and f not in fixed_names]
    use_current = False
    nf_names: list[str] = []
    nf_ns: list[float] = []
    sr_nl = math.nan
    if srmode:
        if _given(nfacet) or current:
            raise StataRcError(198, "single-replication mode takes nl=<int>; "
                                    "nfacet/current are not available")
        v = _confirm_integer_number(str(nl)) if nl is not None else None
        if v is None or v < 1:
            raise StataRcError(198, "nl is required in single-replication mode and "
                                    "must be a positive integer")
        sr_nl = v
    else:
        if nl is not None:
            # nl as a synonym for nfacet is deprecated in Stata and not ported
            raise StataRcError(198, "nl applies only to single-replication mode "
                                    "(one-effect design); use nfacet={facet: n, ...}")
        if _given(nfacet) and current:
            raise StataRcError(198, "nfacet and current are mutually exclusive")
        if not _given(nfacet) and not current:
            if not random_facets:
                use_current = True
            else:
                raise StataRcError(198, "specify nfacet={facet: n, ...} with a D-study "
                                        "size for every random non-object facet ("
                                        + " ".join(random_facets) + "), or current")
        if current:
            use_current = True
        if _given(nfacet):
            for fn, fv in _pairs(nfacet, "nfacet"):
                if fn == obj:
                    raise StataRcError(198, f"nfacet facet '{fn}' is the object of "
                                            "measurement")
                if fn in fixed_names:
                    raise StataRcError(198, f"facet '{fn}' is fixed via fix; do not "
                                            "also give it in nfacet")
                if fn not in random_facets:
                    raise StataRcError(198, f"nfacet facet '{fn}' is not a random "
                                            "non-object facet of the design ("
                                            + " ".join(random_facets) + ")")
                if fn in nf_names:
                    raise StataRcError(198, f"facet '{fn}' given more than once in "
                                            "nfacet")
                v = _confirm_integer_number(fv)
                if v is None or v <= 0:
                    raise StataRcError(198, f"nfacet values must be positive "
                                            f"integers (got '{fv}' for facet '{fn}')")
                nf_names.append(fn)
                nf_ns.append(v)
            missing_nf = [f for f in random_facets if f not in nf_names]
            if missing_nf:
                raise StataRcError(198, "nfacet must give a D-study size for every "
                                        "random non-object facet; missing: "
                                        + " ".join(missing_nf))

    # --- sigma2_eps (ado:232-277)
    sig_mode, s1, s2, s3 = 0, 0.0, 0.0, 0.0
    nu_given = [x is not None for x in (nu0, nu1, nutt)]
    if sigmae is not None and any(nu_given):
        raise StataRcError(198, "sigmae may not be combined with nu0/nu1/nutt")
    if any(nu_given):
        if not all(nu_given):
            raise StataRcError(198, "nu0, nu1, and nutt must be specified "
                                    "together")
        vals = {}
        for name, x in (("nu0", nu0), ("nu1", nu1), ("nutt", nutt)):
            v = _num(x)
            if v is None:
                raise StataRcError(198, f"{name} must be a number")
            vals[name] = v
        if vals["nu0"] < 0 or vals["nu1"] < 0:
            raise StataRcError(198, "nu0 and nu1 must be nonnegative")
        if vals["nutt"] <= 0:
            raise StataRcError(198, "nutt must be positive")
        sig_mode, s1, s2, s3 = 2, vals["nu0"], vals["nu1"], vals["nutt"]
    elif sigmae is not None:
        v = _num(sigmae)
        if v is None or v < 0:
            raise StataRcError(198, "sigmae must be a nonnegative number")
        sig_mode, s1 = 1, v

    # --- single-replication options (ado:285-321)
    notes: list[str] = []
    rho = math.nan
    n0 = n1 = None
    if srmode:
        if bootstrap:
            raise StataRcError(198, "bootstrap is not supported in single-replication "
                                    "mode")
        if sigmae is not None:
            raise StataRcError(198, "single-replication mode requires "
                                    "nu0/nu1/nutt; sigmae is not allowed")
        if sig_mode != 2:
            raise StataRcError(198, "single-replication mode requires nu0, nu1, "
                                    "and nutt")
        if not _given(n0var) or not _given(n1var):
            raise StataRcError(198, "single-replication mode requires n0var and "
                                    "n1var (per-object gold-negative/-positive counts)")
        n0 = _column(data, n0var, "n0var")
        n1 = _column(data, n1var, "n1var")
        rho = 1.0 if rho_lp is None else _num(rho_lp)
        if rho is None or rho < 0:
            raise StataRcError(198, "rho_lp must be a nonnegative number")
        if pwmeans:
            notes.append("pwmeans ignored in single-replication mode (one row per object)")
    elif _given(n0var) or _given(n1var) or rho_lp is not None:
        raise StataRcError(198, "n0var/n1var/rho_lp apply only to "
                                "single-replication mode (one-effect design)")

    # --- bootstrap prerequisites (ado:326-346)
    pw = bool(pwmeans) and not srmode
    ci_alpha = math.nan
    if bootstrap:
        cl = _num(ci_level)
        if cl is None or cl <= 0 or cl >= 100:
            raise StataRcError(198, "ci_level must be strictly between 0 and 100")
        B = eng.boot_B
        if B is None or (isinstance(B, float) and math.isnan(B)) or B <= 0:
            raise StataRcError(198, "bootstrap=True requires a G-study fitted "
                                    "with bootstrap first")
        if pw:
            bufac = _tokens(eng.effects[0])[0]
            if bufac != obj:
                raise StataRcError(
                    198, f"pwmeans with bootstrap requires object to be the first "
                         f"facet of the first effect ('{bufac}') because per-replicate "
                         "person-weighted means are stored for that facet")
        ci_alpha = (100 - cl) / 100

    # --- number of objects, read before fix (ado:351-353)
    n_obj = float(np.asarray(eng.facetlevels, dtype=float).reshape(-1)[facets.index(obj)])

    # --- work on a copy; fix augmentation (ado:358-360)
    c = eng.copy()
    n_notes0 = len(c.notes)
    if fixed_names:
        c.apply_fixed_facets(obj, fixed_names, np.array(fixed_ns, dtype=float))

    # --- setup and point estimate (ado:366-383)
    c._crr_setup(obj, avar, jvar, pvar, nf_names, nf_ns, use_current, srmode, sr_nl)
    if srmode:
        out = c.compute_crr_sr(s1, s2, s3, rho, n0, n1)
        nfacet_res = {"lessons": float(sr_nl)}
    else:
        out = c.compute_crr(pw, sig_mode, s1, s2, s3)
        nfacet_res = {f: float(n) for f, n in zip(c.crr_facets, c.crr_facetn, strict=True)}
    r = out["core"]

    # --- notes (ado:440-476)
    notes = list(c.notes[n_notes0:]) + notes
    if r["ntrunc"] > 0:
        notes.append(f"{r['ntrunc']:g} negative variance component(s) truncated at zero")
    if r["psdfix"] > 0:
        notes.append(f"{r['psdfix']:g} component matrix/matrices repaired to positive "
                     "semidefinite by eigenvalue clipping on the covariance-inclusive path")
    if r["ub"] == 1:
        notes.append("object-level DCF components truncated to zero; lambda_zc = 1 by "
                     "construction and CRR_zc is an upper bound, not an estimate")
    if not srmode and sig_mode > 0 and _gt(r["sigmae"], 0):
        notes.append("sigmae > 0 assumes the generalization-facet components are "
                     "disattenuated for utterance-sampling error; otherwise this noise is "
                     "counted twice")
    if n_obj < 50:
        notes.append(f"Warning: only {n_obj:g} objects (fewer than 50). Rank on CRR_zc; read "
                     "CRR as a point estimate whose sampling SD is of the same order as "
                     "CRR_zc's; use bootstrap for reportable intervals. delta_beta is "
                     "unbiased but noisy.")

    # --- bootstrap (ado:481-488)
    table = None
    if bootstrap:
        n_notes1 = len(c.notes)
        table = c.run_crr_bootstrap(pw, sig_mode, s1, s2, s3, ci_alpha)
        notes += c.notes[n_notes1:]

    # --- returned values (ado:504-542)
    vals = {
        "crr": r["crr_orth"], "crr_zc": r["crr_zc"], "Abar": r["Abar"], "Jbar": r["Jbar"],
        "dbeta": r["dbeta"], "beta": r["beta"], "lambda": r["lam_orth"],
        "lambda_zc": r["lam_zc"], "erho2": r["erho2_zc"], "erho2_cov": r["erho2_orth"],
    }
    if srmode:
        vals["erho2_dcfp"] = r["erho2_zc"]
        vals["rho_lp"] = float(rho)
        vals["nl"] = float(sr_nl)
    else:
        vals["erho2_dcfpl"] = r["erho2_zc"]
    vals.update({
        "mupi": r["mupi"], "sigmae": r["sigmae"], "d_eps": float(c.crr_deps),
        "n_obj": n_obj, "pwmeans": float(pw), "trunc": r["ntrunc"], "psdfix": r["psdfix"],
        "ub": r["ub"], "var_obj_zc": r["VO_zc"], "var_obj_orth": r["VO_orth"],
        "err_zc": r["err_zc"], "err_orth": r["err_orth"],
    })
    return {
        "object": obj,
        "values": {k: float(v) for k, v in vals.items()},
        "nfacet": nfacet_res,
        "fix": {f: int(n) for f, n in zip(fixed_names, fixed_ns, strict=True)},
        "avar": avar, "jvar": jvar, "pvar": pvar,
        "components": out["components"],
        "covcomps": out["covcomps"],
        "errors": out["errors"],
        "sampvar": out.get("sampvar"),
        "table": table,
        "single_replication": bool(srmode),
        "notes": tuple(dict.fromkeys(notes)),
        "ci_level": cl if bootstrap else None,
        "reps": int(eng.boot_B) if bootstrap else None,
    }
