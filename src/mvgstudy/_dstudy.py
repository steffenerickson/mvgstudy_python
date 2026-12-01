"""D-study: error effects, projections, composite variance and fixed facets.

Line-for-line port of the D-study section of the Mata class (mvgstudy.mata:367-451,
1260-1518, 2373-2542) plus the input validation that lives in ``mvdstudy.ado``
(exposed here as :func:`run_dstudy`).  Python indices are 0-based; ``# mata:`` anchors
use Mata's 1-based line numbers.
"""

from __future__ import annotations

import math
import re

import numpy as np

from ._parse import _facet_in_effect
from ._errors import OptionError as StataRcError


def _tokens(s: str) -> list[str]:
    # Mata tokens(s) with default parsing: whitespace-delimited words
    return s.split()


def _flatten(x) -> np.ndarray:
    return np.asarray(x, dtype=float).reshape(-1)


# mata:367-406
def init_dstudyinputs(self, objmeasurement, errortype, projectionnum_vec, observe_only_flag,
                      weights_in=None):
    self.objmeasurement = objmeasurement
    self.errortype = errortype
    self.observe_only = observe_only_flag
    if weights_in is not None:  # args()>4
        self.weights = np.asarray(weights_in, dtype=float)
    else:
        self.weights = None  # J(0,0,.)

    # Build observed-n vector for non-object facets (canonical order)
    design_nonobj_n: list[float] = []
    fl = _flatten(self.facetlevels)
    for fi in range(len(self.facets)):
        if self.facets[fi] != objmeasurement:
            design_nonobj_n.append(fl[fi])

    if observe_only_flag:
        # Use observed G-study sample sizes directly
        self.projectionnum = np.array(design_nonobj_n, dtype=float)
    else:
        pv = _flatten(projectionnum_vec)
        if len(pv) == 1:
            # Replicate single value to all non-object facets
            self.projectionnum = np.full(len(design_nonobj_n), pv[0])
        elif len(pv) == len(design_nonobj_n):
            self.projectionnum = pv.copy()
        else:
            raise StataRcError(
                198,
                f"facetnum has {len(pv)} value(s); expected 1 or "
                f"{len(design_nonobj_n)} (one per non-object facet: "
                f"{' '.join(f for f in self.facets if f != objmeasurement)})")


# mata:408-436
def mvdstudy_main_routine(self):
    self.projections = {}
    if self.weights is None:  # weights == J(0,0,.)
        for i in range(len(self.varlist)):
            variances = np.full(len(self.effects), np.nan)
            for j in range(len(self.effects)):
                name = "emcp" + str(j + 1)
                variances[j] = self.covcomps[name][i, i]
            if self.errortype == 0:
                self.relative_errors_effects(variances)
            elif self.errortype == 1:
                self.absolute_errors_effects(variances)
            result = self.errorprojections()
            self.projections[self.varlist[i]] = result
    else:
        variances = self.compositevariance()
        if self.errortype == 0:
            self.relative_errors_effects(variances)
        elif self.errortype == 1:
            self.absolute_errors_effects(variances)
        result = self.errorprojections()
        self.projections["composite"] = result


# mata:438-451 (st_matrix/st_local replaced by return values + attribute)
def export_projections(self):
    colnames = list(self.uniqueffects) + ["Error", "True", "Rel."]
    self.projection_colnames = colnames
    return dict(self.projections), colnames


# mata:283-285: declared in the class body, never defined anywhere in mvgstudy.mata
# (P0 §7 item 10).  Calling them in Stata would be a Mata "function not found" error.
def relativevariance(self, *args, **kwargs):
    raise NotImplementedError("relativevariance is declared but undefined in the Stata source")


def profilevar(self, *args, **kwargs):
    raise NotImplementedError("profilevar is declared but undefined in the Stata source")


def errorprofilevar(self, *args, **kwargs):
    raise NotImplementedError("errorprofilevar is declared but undefined in the Stata source")


# mata:1260-1274
def compositevariance(self):
    compositevariances = np.full(len(self.effects), np.nan)
    w = np.asarray(self.weights, dtype=float).reshape(-1, 1)
    for i in range(len(self.effects)):
        name = "emcp" + str(i + 1)
        M = self.covcomps[name]
        compositevariances[i] = (w.T @ M @ w)[0, 0]
    return compositevariances


def _canonical_uniqueffects(self) -> list[str]:
    # Build canonical uniqueffects: non-object facets that appear in projectionmat,
    # in the canonical order established by c.facets (alphabetical from uniqrows).
    canonical_facets: list[str] = []
    for fi in range(len(self.facets)):
        if self.facets[fi] == self.objmeasurement:
            continue
        found_in_proj = 0
        for ri in range(len(self.projectionmat)):
            # projectionmat[ri] is space-delimited facet names; compare tokens
            if sum(t == self.facets[fi] for t in _tokens(self.projectionmat[ri])) > 0:
                found_in_proj = 1
                break
        if found_in_proj:
            canonical_facets.append(self.facets[fi])
    return canonical_facets


def _projectionmat_strings(self, erroreffects: list[str]) -> list[str]:
    # v1.5.2 (S12): the object facet is dropped as a whole token (1.5.1 replaced the
    # substring, corrupting facet "pr" for object "p").
    out = []
    for e in erroreffects:
        toks = _tokens(e.replace("|", " ").replace("#", " "))
        out.append(" ".join(t for t in toks if t != self.objmeasurement))
    return out


# mata:1276-1314
def absolute_errors_effects(self, variances):
    variances = np.asarray(variances, dtype=float).reshape(-1)
    s1 = np.array([e == self.objmeasurement for e in self.effects], dtype=bool)
    s2 = ~s1  # flip_select(s1)
    # empty select (object not an effect) -> None, standing in for a 0x1 matrix
    self.objmeasurevariance = variances[s1][0] if s1.any() else None
    erroreffects = [e for e, k in zip(self.effects, s2, strict=True) if k]
    self.errorvariances = variances[s2]
    # All non-object effects absorbed (e.g., every non-object facet was fixed
    # via mvdstudy fix option).  No error sources remain.
    if len(erroreffects) == 0:
        self.projectionmat = []
        self.uniqueffects = []
        return
    self.projectionmat = _projectionmat_strings(self, erroreffects)
    self.uniqueffects = _canonical_uniqueffects(self)


# mata:1316-1364
def relative_errors_effects(self, variances):
    variances = np.asarray(variances, dtype=float).reshape(-1)
    s1 = np.array([e == self.objmeasurement for e in self.effects], dtype=bool)
    s2 = ~s1
    self.objmeasurevariance = variances[s1][0] if s1.any() else None
    erroreffects = [e for e, k in zip(self.effects, s2, strict=True) if k]
    errorvariances = variances[s2]
    # Token-based membership: keep only error effects that contain the object as a facet.
    s3 = np.zeros(len(erroreffects), dtype=bool)
    for ei in range(len(erroreffects)):
        s3[ei] = bool(_facet_in_effect(erroreffects[ei], self.objmeasurement))
    erroreffects = [e for e, k in zip(erroreffects, s3, strict=True) if k]
    self.errorvariances = errorvariances[s3]
    if len(erroreffects) == 0:
        self.projectionmat = []
        self.uniqueffects = []
        return
    self.projectionmat = _projectionmat_strings(self, erroreffects)
    self.uniqueffects = _canonical_uniqueffects(self)


# mata:1366-1457
def errorprojections(self):
    # uniqueffects is set canonically by relative/absolute_errors_effects
    colspan = len(self.uniqueffects)

    # Phase 10e: inside D-study bootstrap replicates, truncate negative components at zero.
    if self.ds_trunc_ == 1:
        if self.objmeasurevariance is None:
            raise StataRcError(3200, "the object of measurement has no variance component")
        # v1.5.2 (S31): only components below -tol are counted/truncated
        # (tol = 1e-12 x largest absolute component), so rounding noise is ignored.
        ev = np.asarray(self.errorvariances, dtype=float)
        ov = self.objmeasurevariance
        allv = np.concatenate([ev.reshape(-1), [ov]])
        allv = allv[~np.isnan(allv)]
        # Mata max() ignores missing; an all-missing set gives a missing tol, and
        # -missing is a huge number, so every non-missing value is below it.
        thr = -1e-12 * float(np.max(np.abs(allv))) if allv.size else np.inf
        with np.errstate(invalid="ignore"):
            self.ds_ntrunc_ = (self.ds_ntrunc_ + int(np.sum(ev < thr)) + int(ov < thr))
            self.errorvariances = ev * (ev >= thr)
        if ov < thr:
            self.objmeasurevariance = 0.0

    # --- All non-object facets absorbed: reliability is 1 by construction ---
    if colspan == 0:
        if self.objmeasurevariance is None:
            # (0, <0x1 matrix>, 1): Mata conformability error, r(3200)
            raise StataRcError(3200, "object of measurement "
                                     f"'{self.objmeasurement}' is not an effect")
        return np.array([[0.0, self.objmeasurevariance, 1.0]])
    if self.objmeasurevariance is None:
        raise StataRcError(3200, "object of measurement "
                                 f"'{self.objmeasurement}' is not an effect")

    # --- Single-point mode (observe_only=1) ---
    if self.observe_only:
        fl = _flatten(self.facetlevels)
        nums = np.full(len(self.uniqueffects), np.nan)
        for fi in range(len(self.uniqueffects)):
            for fj in range(len(self.facets)):
                if self.facets[fj] == self.uniqueffects[fi]:
                    nums[fi] = fl[fj]
                    break
        div = np.ones(len(self.projectionmat))
        for i in range(len(self.projectionmat)):
            toks = _tokens(self.projectionmat[i])
            for fi in range(len(self.uniqueffects)):
                if sum(t == self.uniqueffects[fi] for t in toks) > 0:
                    div[i] = div[i] * nums[fi]
        s = np.sum(self.errorvariances / div)
        ov = self.objmeasurevariance
        return np.concatenate([nums, [s, ov, ov / (ov + s)]]).reshape(1, -1)

    # --- Sweep mode (observe_only=0) ---
    # v1.5.2 (S11): projectionnum is per non-object facet in `facets` order; each
    # uniqueffects facet's size is picked by name.
    pn_all = _flatten(self.projectionnum)
    nonobj = [f for f in self.facets if f != self.objmeasurement]
    pn = np.full(colspan, np.nan)
    for fi in range(colspan):
        for fj in range(len(nonobj)):
            if nonobj[fj] == self.uniqueffects[fi]:
                pn[fi] = pn_all[fj]
    res: list[list[str]] = []
    for i in range(len(self.projectionmat)):
        toks = _tokens(self.projectionmat[i])
        difference = colspan - len(toks)
        if difference < 0:
            # Mata: J(1, negative, "") -> error 3200 (reachable only via the substring
            # corruption of STATA-BEHAVIOUR #7)
            raise StataRcError(3200, "could not build the D-study projection table "
                                     "(facetnum does not match the projected facets)")
        res.append(toks + [""] * difference)
    resarr = np.array(res, dtype=object).reshape(len(res), colspan)
    outerarray: dict[str, dict[str, np.ndarray]] = {}
    for i in range(colspan):
        outerarray[self.uniqueffects[i]] = {}
    for i in range(colspan):
        numres = (resarr == self.uniqueffects[i]).astype(float)
        for j in range(1, int(pn[i]) + 1):
            M = numres * j
            outerarray[self.uniqueffects[i]][str(j)] = M
    # Use uniqueffects directly as group_keys to guarantee canonical column ordering
    mats: dict[str, np.ndarray] = {}
    first = outerarray[self.uniqueffects[0]]["1"]
    zero = first * 0
    self.combine_matrices(outerarray, "", zero, 1, self.uniqueffects, pn, mats)
    rows = []
    for key, mat in mats.items():
        nums = self.extract_bracket_numbers(key)
        div = self.rowwise_nonzero_product(mat).reshape(-1)
        s = np.sum(self.errorvariances / div)
        ov = self.objmeasurevariance
        rows.append(np.concatenate([nums, [s, ov, ov / (ov + s)]]))
    result = np.array(rows, dtype=float).reshape(len(rows), first.shape[1] + 3)
    # sort(result, (1..cols-3)): ascending lexicographic on the n columns
    nn = result.shape[1] - 3
    order = np.lexsort(tuple(result[:, k] for k in range(nn - 1, -1, -1)))
    return result[order]


# mata:1459-1483
def combine_matrices(self, outerarray, path, acc, depth, group_keys, projectionnum, mats):
    num_groups = len(group_keys)
    if depth > num_groups:
        # Base case: all groups processed
        mats[path] = acc
        return
    group = group_keys[depth - 1]
    for i in range(1, int(projectionnum[depth - 1]) + 1):
        M = outerarray[group][str(i)]
        new_path = path + group + "[" + str(i) + "] "
        self.combine_matrices(outerarray, new_path, acc + M, depth + 1, group_keys,
                              projectionnum, mats)


# mata:1485-1499
def rowwise_nonzero_product(self, X):
    X = np.asarray(X, dtype=float)
    result = np.ones((X.shape[0], 1))
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            if X[i, j] != 0:
                result[i] = result[i] * X[i, j]
    return result


# mata:1501-1518
def extract_bracket_numbers(self, s):
    pattern = re.compile(r"\[([0-9]+)\]")
    results: list[float] = []
    pos = 0
    while True:
        m = pattern.search(s[pos:])
        if not m:
            break
        results.append(float(m.group(1)))
        pos = pos + s[pos:].index("]") + 1
    return np.array(results, dtype=float)


# mata:2373-2532
def apply_fixed_facets(self, obj_name, fixed_names, fixed_ns):
    fixed_names = list(fixed_names)
    fixed_ns = _flatten(fixed_ns)
    m = len(self.effects)
    nf = len(fixed_names)
    nfac = len(self.facets)

    # --- Validate ---
    for fi in range(nf):
        if fixed_names[fi] == obj_name:
            raise StataRcError(
                198, f"fix facet '{fixed_names[fi]}' is the object of measurement; "
                     "cannot fix the object")
        found = 0
        for ei in range(m):
            # STATA-BEHAVIOUR: exact-string match against effect names; the fixed facet must
            # itself be a single-facet effect (P0 §3.2 item 5, mata:2397-2408).
            if self.effects[ei] == fixed_names[fi]:
                found = 1
                break
        if not found:
            raise StataRcError(
                198, f"fix facet '{fixed_names[fi]}' not found as a single-facet "
                     "effect in the design")

    # --- Save originals ---
    self.orig_effects = list(self.effects)
    self.orig_facets = list(self.facets)
    self.orig_facetlevels = np.array(self.facetlevels, dtype=float)
    self.orig_covcomps = {}
    for ei in range(m):
        eff_key = "emcp" + str(ei + 1)
        self.orig_covcomps[eff_key] = self.covcomps[eff_key]

    keep = np.ones(m, dtype=bool)  # True = keep, False = absorbed into target
    aug_full = np.eye(m)  # column j: weights of original effects in effect j

    # --- Pass 1: augment targets ---
    for ei in range(m):
        eff = self.effects[ei]
        tok = eff.replace("#", " ").replace("|", " ")
        eff_tokens = _tokens(tok)
        ntok = len(eff_tokens)

        # Determine which fixed facets appear in this effect
        has_fixed = 0
        divisor = 1.0
        is_fixed_tok = np.zeros(ntok, dtype=bool)
        for fi in range(nf):
            for tk in range(ntok):
                if eff_tokens[tk] == fixed_names[fi]:
                    has_fixed = 1
                    divisor = divisor * fixed_ns[fi]
                    is_fixed_tok[tk] = True

        if not has_fixed:
            continue

        # Fixed-facet augmentation only supports fully crossed (#) effects.
        # Nested effects (| present) are removed but not augmented.
        if "|" in eff:
            self.notes.append(
                f"Note: effect '{eff}' contains a fixed facet but uses nesting (|); removed "
                "from design without augmentation.")
            keep[ei] = False
            continue

        remaining_tokens = [eff_tokens[tk] for tk in range(ntok) if not is_fixed_tok[tk]]

        if len(remaining_tokens) == 0:
            # Effect consists entirely of fixed facets: discard (fixed offset, not error)
            keep[ei] = False
            continue

        # v1.5.2 (S13): target matched by facet set, so token order does not matter.
        target_name = " ".join(sorted(remaining_tokens))

        target_ei = -1
        for ej in range(m):
            if " ".join(sorted(_tokens(
                    self.effects[ej].replace("|", " ").replace("#", " ")))) == target_name:
                target_ei = ej
                break

        if target_ei == -1:
            # Target effect not found (non-full-factorial design): discard without augmenting
            keep[ei] = False
            continue

        # Augment: covcomps[target] += covcomps[source] / divisor
        eff_key = "emcp" + str(ei + 1)
        target_key = "emcp" + str(target_ei + 1)
        self.covcomps[target_key] = self.covcomps[target_key] + self.covcomps[eff_key] / divisor
        aug_full[:, target_ei] = aug_full[:, target_ei] + aug_full[:, ei] / divisor
        keep[ei] = False

    # --- Pass 2: rebuild effects and covcomps with only kept effects ---
    new_covcomps: dict[str, np.ndarray] = {}
    new_effects_row: list[str] = []
    aug_cols: list[np.ndarray] = []
    new_idx = 0
    for ei in range(m):
        if not keep[ei]:
            continue
        new_idx += 1
        eff_key = "emcp" + str(ei + 1)
        new_key = "emcp" + str(new_idx)
        new_covcomps[new_key] = self.covcomps[eff_key]
        new_effects_row.append(self.effects[ei])
        aug_cols.append(aug_full[:, ei])
    self.aug_w = np.column_stack(aug_cols) if aug_cols else np.zeros((m, 0))
    self.effects = new_effects_row
    self.covcomps = new_covcomps

    # --- Remove fixed facets from facets and facetlevels ---
    fl = _flatten(self.facetlevels)
    keep_fac = np.ones(nfac, dtype=bool)
    for fi in range(nf):
        for fk in range(nfac):
            if self.facets[fk] == fixed_names[fi]:
                keep_fac[fk] = False
                break
    self.facets = [self.facets[fk] for fk in range(nfac) if keep_fac[fk]]
    self.facetlevels = fl[keep_fac]


# mata:2535-2542
def restore_fixed_facets(self):
    self.effects = self.orig_effects
    self.covcomps = self.orig_covcomps
    self.facets = self.orig_facets
    self.facetlevels = self.orig_facetlevels
    self.aug_w = np.zeros((0, 0))


# ---------------------------------------------------------------------------------------
# mvdstudy.ado validation + call flow (mvdstudy.ado:16-117, minus bootstrap)
# ---------------------------------------------------------------------------------------
def _confirm_integer_number(tok: str) -> float | None:
    """Stata ``confirm integer number``: the numeric value of ``tok`` if integral, else None."""
    try:
        v = float(tok)
    except ValueError:
        return None
    if not math.isfinite(v) or v != int(v):
        return None
    return v


def _parse_fix(fix) -> tuple[list[str], np.ndarray]:
    # mvdstudy.ado:61-85
    if isinstance(fix, dict):
        toks = [str(x) for kv in fix.items() for x in kv]
    elif isinstance(fix, str):
        toks = fix.split()
    else:
        try:
            toks = [str(x) for x in fix]
        except TypeError:
            raise StataRcError(198, "fix must be a dict mapping facet names to integers, "
                                    f"got {type(fix).__name__}") from None
    if len(toks) % 2 != 0:
        raise StataRcError(
            198, "fix must map facet names to integers, e.g. fix={'i': 5}")
    n_fixed = len(toks) // 2
    names: list[str] = []
    ns = np.full(n_fixed, np.nan)
    for fk in range(n_fixed):
        fn = toks[2 * fk]
        fv = toks[2 * fk + 1]
        if fn in names:
            raise StataRcError(
                198, f"facet '{fn}' given more than once in fix")
        v = _confirm_integer_number(fv)
        if v is None or v <= 0:
            raise StataRcError(
                198, f"fix values must be positive integers (got '{fv}' for "
                     f"facet '{fn}')")
        names.append(fn)
        ns[fk] = v
    return names, ns


def run_dstudy(eng, *, object, errortype, facetnum=None, current=False, weights=None,
               fix=None) -> dict:
    """Run one D-study on a copy of ``eng`` (the G-study engine is never mutated).

    Validation mirrors ``mvdstudy.ado``.  Failures raise :class:`StataRcError`
    (a ``ValueError``) carrying the Stata return code in ``.rc``:

    * 198: bad ``errortype``; ``facetnum`` with ``current`` or neither; ``weights`` not a
      numeric ``k x 1`` column (or not numeric at all, the analogue of "matrix not found");
      malformed ``fix`` (odd tokens, non-positive/non-integer value, object fixed, fixed
      facet not a single-facet effect); wrong number of ``facetnum`` values.
    * 125: ``facetnum`` values that are not integers >= 1.
    * 3200: ``object`` is not an effect of the design (Mata conformability error).
    """
    # --- errortype (ado:27-32)
    if errortype == "relative":
        etype = 0
    elif errortype == "absolute":
        etype = 1
    else:
        raise StataRcError(198, "errortype must be 'relative' or 'absolute'")

    # --- facetnum / current (ado:35-42)
    fnum = None
    if facetnum is not None:
        fnum = [facetnum] if np.ndim(facetnum) == 0 else list(np.ravel(facetnum))
        if len(fnum) == 0:
            fnum = None
    if fnum is not None:
        for v in fnum:
            try:
                fv = float(v)
            except (TypeError, ValueError):
                fv = float("nan")
            if math.isfinite(fv) and fv != int(fv):  # Stata: numlist not integer, r(126)
                raise StataRcError(126, f"facetnum: invalid value '{v}' (expected positive "
                                        "integers)")
            if not math.isfinite(fv) or fv < 1:
                raise StataRcError(125, f"facetnum: invalid value '{v}' (expected positive "
                                        "integers)")
    if fnum is not None and current:
        raise StataRcError(198, "facetnum and current are mutually exclusive")
    if fnum is None and not current:
        raise StataRcError(198, "specify either facetnum or current")

    # --- compositeweights (ado:45-56)
    w = None
    if weights is not None:
        try:
            w = np.array(weights, dtype=float)
        except (TypeError, ValueError) as exc:
            raise StataRcError(198, "weights must be a numeric "
                                    "sequence") from exc
        if w.ndim == 1:
            w = w.reshape(-1, 1)
        nvar = len(eng.varlist)
        if w.ndim != 2 or w.shape[0] != nvar or w.shape[1] != 1:
            raise StataRcError(
                198, f"weights must have one weight per outcome ({nvar})")

    c = eng.copy()  # replaces apply/restore: the caller's Engine is never touched

    # --- fix (ado:61-85)
    if fix is not None and len(fix if not isinstance(fix, str) else fix.split()) > 0:
        fixed_names, fixed_ns = _parse_fix(fix)
        c.apply_fixed_facets(object, fixed_names, fixed_ns)

    # --- projectionnum / observe_only (ado:88-117)
    if current:
        c.init_dstudyinputs(object, etype, np.zeros((1, 1)), 1, w)
    else:
        c.init_dstudyinputs(object, etype, np.array(fnum, dtype=float).reshape(1, -1), 0, w)

    c.mvdstudy_main_routine()
    projections, colnames = c.export_projections()
    return {
        "projections": projections,
        "colnames": colnames,
        "uniqueffects": list(c.uniqueffects),
        "projectionnum": c.projectionnum,
        "engine": c,
    }
