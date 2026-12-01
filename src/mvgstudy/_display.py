"""Plain-text tables for result objects.

The layout follows the Stata-style matrix listing: a title, a rule, a header row, a vertical
bar after the row labels, and right-aligned numeric columns. Missing values print as ``.``.
All functions return a string; nothing here prints.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

_COMP_DEC = 6   # decimals for variance/covariance components and D-study variances
_BOOT_DEC = 4   # decimals for bootstrap summaries and coefficients


def _num(x, dec: int) -> str:
    """Format one number with ``dec`` decimals; NaN as '.'."""
    x = float(x)
    if math.isnan(x):
        return "."
    return f"{x:.{dec}f}"


def _size(x) -> str:
    """Format a D-study sample size (an integer when integral)."""
    x = float(x)
    if math.isnan(x):
        return "."
    return str(int(round(x))) if abs(x - round(x)) < 1e-9 else f"{x:g}"


def _level(x) -> str:
    return "" if x is None else f"{float(x):g}"


def _matlist(title: str | None, rows: Sequence[str], cols: Sequence[str],
             cells: Sequence[Sequence[str]], rowhead: str = "") -> list[str]:
    """Lay out pre-formatted cells as a bar-separated table."""
    lw = max([len(rowhead)] + [len(r) for r in rows]) + 1
    widths = [max([len(c)] + [len(row[j]) for row in cells]) + 2 for j, c in enumerate(cols)]
    rule_l = "-" * (lw + 1)
    rule_r = "-" * (sum(widths) + 0)
    out = []
    if title:
        out.append(title)
    out.append(f"{rule_l}+{rule_r}")
    out.append(f"{rowhead:<{lw}} |" + "".join(f"{c:>{w}}" for c, w in zip(cols, widths,
                                                                       strict=True)))
    out.append(f"{rule_l}+{rule_r}")
    for r, row in zip(rows, cells, strict=True):
        out.append(f"{r:<{lw}} |" + "".join(f"{v:>{w}}" for v, w in zip(row, widths,
                                                                      strict=True)))
    out.append(f"{rule_l}+{rule_r}")
    return out


def _frame_table(title, df, decimals) -> list[str]:
    """A DataFrame with labelled index and columns, one decimal setting for all cells.

    A table whose entries are all smaller than 0.1 in absolute value is shown with six
    decimals so that small variance components do not print as zero.
    """
    a = np.asarray(df.to_numpy(), dtype=float)
    fin = np.abs(a[np.isfinite(a)])
    if decimals < _COMP_DEC and fin.size and fin.max() < 0.1:
        decimals = _COMP_DEC
    cells = [[_num(v, decimals) for v in row] for row in a]
    return _matlist(title, [str(i) for i in df.index], [str(c) for c in df.columns], cells)


def _clean_note(n: str) -> str:
    n = " ".join(str(n).split())
    for lead in ("Note:", "note:"):
        if n.startswith(lead):
            n = n[len(lead):].strip()
    return n


def _notes(notes) -> list[str]:
    """One line per note; notes that are warnings keep their 'Warning:' lead."""
    out = []
    for n in notes:
        n = _clean_note(n)
        out.append(n if n.startswith("Warning") else f"(note: {n})")
    return out


# ---------------------------------------------------------------------------------------
def format_gstudy(g) -> str:
    """Component matrices, notes and (if present) bootstrap summaries of a G-study."""
    k = len(g.outcomes)
    kind = "Multivariate" if k > 1 else "Univariate"
    method = {
        "anova": "balanced design (SSCP method of moments)",
        "TP": "unbalanced design (analogous TP terms, exact solution)",
        "harmonic": "unbalanced design (harmonic-mean approximation; rank-deficient system)",
        "pairwise": "missing outcomes used pairwise (method of each element: pair_method)",
    }.get(getattr(g, "method", ""), "balanced design (SSCP method of moments)"
          if g.balanced else "unbalanced design")
    lines = [f"{kind} G-study: {method}"]
    lines.append(f"  outcomes:      {' '.join(g.outcomes)}")
    lines.append(f"  effects:       {' '.join(g.effects)}")
    lines.append("  facet levels:  " + ", ".join(f"{f}={n}" for f, n in g.facet_levels.items()))
    used = f"  observations:  {g.n_obs}"
    if g.n_dropped:
        why = ("every outcome missing" if getattr(g, "missing", "listwise") == "pairwise"
               else "missing outcome")
        used += f" ({g.n_dropped} excluded: {why})"
    lines.append(used)
    if getattr(g, "method", "") == "pairwise":
        lines.append("  pair_method:   0 SSCP, 1 TP terms, 2 cross-pattern CP terms, "
                     "3 joint-row fallback, 4 harmonic")
        lines += ["  " + ln for ln in _frame_table("pair_method", g.pair_method, 0)]
        lines += ["  " + ln for ln in _frame_table("n_pair (rows used)", g.n_pair, 0)]

    for eff in g.effects:
        lines.append("")
        lines += _frame_table(f"{eff} Component", g.covcomps[eff], _COMP_DEC)
    if g.notes:
        lines.append("")
        lines += _notes(g.notes)

    if g.boot_tables:
        unit = "+".join(g.bootunit) if g.bootunit else "?"
        ci = _level(g.ci_level)
        seed = f", seed {g.seed}" if g.seed is not None else ""
        lines.append("")
        lines.append(f"Bootstrap: B={g.reps}, boot-{unit}, {ci}% BCa CIs{seed}")
        for eff in g.effects:
            if eff in g.boot_tables:
                lines.append("")
                lines += _frame_table(
                    f"Bootstrap Summary: {eff} Component ({ci}% BCa CI)",
                    g.boot_tables[eff], _BOOT_DEC)
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------
def _dstudy_cells(t, fix_cols: int) -> list[list[str]]:
    """Facet-size columns as integers, then Error and True (6 dp) and Rel. (4 dp)."""
    a = np.asarray(t.to_numpy(), dtype=float)
    ncol = a.shape[1]
    cells = []
    for row in a:
        r = []
        for j, v in enumerate(row):
            if j < ncol - 3:
                r.append(_size(v))
            elif j == ncol - 1:
                r.append(_num(v, _BOOT_DEC))
            else:
                r.append(_num(v, _COMP_DEC))
        cells.append(r)
    return cells


def format_dstudy(d) -> str:
    """Projection tables (and bootstrap summaries) of a D-study."""
    if d.errortype == "relative":
        coef = "generalizability coefficient, E rho^2"
    else:
        coef = "dependability coefficient, Phi"
    mode = "observed sample sizes" if d.mode == "current" else "sweep over facet sample sizes"
    lines = [f"D-study: object {d.object}, {d.errortype} error ({coef})",
             f"  design points: {mode}"]
    if d.fix:
        lines.append("  fixed facets:  " + ", ".join(f"{f}={n}" for f, n in d.fix.items()))
    if d.weights is not None:
        lines.append("  composite weights: " + " ".join(f"{w:g}" for w in d.weights))
    lines.append("  columns: facet sample sizes, Error (error variance), True (universe-score "
                 "variance), Rel. (coefficient)")
    for name, t in d.projections.items():
        lines.append("")
        cells = _dstudy_cells(t, 0)
        lines += _matlist(name, [str(i + 1) for i in range(len(t))],
                          [str(c) for c in t.columns], cells, rowhead="row")
    if d.notes:
        lines.append("")
        lines += _notes(d.notes)
    if d.boot_tables:
        ci = _level(d.ci_level)
        for name, t in d.boot_tables.items():
            lines.append("")
            lines += _frame_table(f"Bootstrap D-study: {name} ({ci}% BCa CI)", t, _BOOT_DEC)
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------
def format_crr(c) -> str:
    """The CRR reporting panel, component tables, notes and bootstrap summary."""
    v = c.values
    mode = ("single-replication mode: object-level DCF, disattenuated"
            if c.single_replication else f"DCF at every effect containing {c.object}")
    lines = [f"Projected Construct-Relevant Reliability ({mode})", ""]
    rule = "-" * 72

    def row(label, key, dec=4, text=None):
        val = text if text is not None else _num(v[key], dec)
        return f"  {label:<46}= {val:>9}"

    lines += [
        rule,
        row("CRR_zc  (ranking statistic; zero-covariance)", "crr_zc"),
        row("delta_beta (alignment check; beta - J-bar)", "dbeta"),
        row("CRR     (covariance-inclusive)", "crr"),
        row("J-bar   (mean class separation)", "Jbar"),
        row("A-bar   (mean false-positive intercept)", "Abar"),
        rule,
        row("lambda_zc", "lambda_zc"),
        row(f"Erho2_DCF:{c.object} (zero-covariance)", "erho2"),
        row("lambda  = corr(tau, pi)^2 (cov.-inclusive)", "lambda"),
        row(f"Erho2_DCF:{c.object} (covariance-inclusive)", "erho2_cov"),
        row("beta (slope of universe score on prevalence)", "beta"),
        row("mu_pi (mean prevalence)", "mupi"),
        row("sigma2_eps (realization variance)", "sigmae", 6),
        f"        divided by d(eps) = {_size(v['d_eps'])}",
    ]
    if c.single_replication:
        lines.append(row("rho_LP (sigma2_pi_LP / sigma2_pi)", "rho_lp"))
        lines.append(f"  D-study sizes: lessons {_size(v['nl'])}")
    else:
        sizes = " ".join(f"{f} {_size(n)}" for f, n in c.nfacet.items())
        lines.append(f"  D-study sizes: {sizes}")
    if c.fix:
        lines.append("  fixed facets:  " + " ".join(f"{f} {n}" for f, n in c.fix.items()))
    lines.append(row(f"number of objects ({c.object})", "n_obj", text=_size(v["n_obj"])))
    means = ("person-weighted means (mean of within-object means)" if v["pwmeans"]
             else "observation-weighted grand means")
    lines.append(f"  A-bar/J-bar/mu_pi from: {means}")
    lines.append(f"  outcomes: A = {c.avar}, J = {c.jvar}, prevalence = {c.pvar}")

    lines.append("")
    lines += _frame_table("Variance components as used, zero-covariance path "
                          "(post-truncation)", c.components, _COMP_DEC)
    lines.append("")
    lines += _frame_table("Covariance components as used, covariance-inclusive path "
                          "(post-truncation, PSD-repaired)", c.covcomps, _COMP_DEC)
    if c.errors is not None and len(c.errors):
        e = c.errors
        cells = [[_size(r.iloc[0])] + [_num(x, _COMP_DEC) for x in r.iloc[1:]]
                 for _, r in e.iterrows()]
        lines.append("")
        lines += _matlist("Error contributions by effect (V(e)/d(e))",
                          [str(i) for i in e.index], [str(x) for x in e.columns], cells)
    if c.sampvar is not None:
        lines.append("")
        lines += _frame_table("Mean per-object sampling variances subtracted "
                              "(disattenuation)", c.sampvar, _COMP_DEC)
    if c.notes:
        lines.append("")
        lines += _notes(c.notes)
    if c.table is not None:
        ci = _level(c.ci_level)
        lead = f"{ci}% " if ci else ""
        reps = f", B={c.reps}" if c.reps else ""
        lines.append("")
        lines += _frame_table(f"Bootstrap Summary: CRR panel ({lead}BCa CI{reps})", c.table,
                              _BOOT_DEC)
    return "\n".join(lines)
