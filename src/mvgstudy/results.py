"""Result objects returned by :func:`mvgstudy.gstudy` and its methods.

Result objects are immutable: :meth:`GStudyResult.dstudy` and :meth:`GStudyResult.crr`
return new objects and never change the G-study they are called on.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


class ContractError(RuntimeError):
    """An internal consistency check on a result failed (this indicates a bug)."""


_BOOT_COLS = ["estimate", "se", "ci_lo", "ci_hi"]


@dataclass(frozen=True, repr=False)
class GStudyResult:
    """Estimated variance-covariance components of a multivariate G-study.

    Returned by :func:`mvgstudy.gstudy`. ``print(g)`` (or ``repr(g)``) shows one
    component matrix per effect, notes, and the bootstrap summaries when present.

    Attributes
    ----------
    outcomes : list of str
        Outcome variables, in the order given in the equation (duplicates removed).
    effects : list of str
        Effects of the design after residual expansion, ordered by length. Crossed effects
        are written ``a#b`` with their facets in alphabetical order (``"i#p"`` for a term
        written ``"p#i"``); nested effects keep the written form ``a|b`` (``a`` nested in
        ``b``). These strings are the keys of ``covcomps`` and ``boot_tables`` and the index
        of ``P`` and ``df``.
    facets : list of str
        Facets of the design, in sorted order. D-study sample sizes given as a list follow
        this order (with the object of measurement left out).
    facet_levels : dict of str to int
        Number of distinct levels of each facet in the data used.
    covcomps : dict of str to pandas.DataFrame
        Variance-covariance component matrix (outcomes x outcomes) for each effect. The
        diagonal holds the variance components, the off-diagonals the covariance components.
    P : pandas.DataFrame
        Coefficient matrix linking expected mean cross-products to components (effects x
        effects), upper triangular, from the balanced (SSCP) path.
    df : pandas.Series
        Degrees of freedom of each effect.
    balanced : bool
        True if every cell of the fully crossed/nested design has exactly one observation
        (with ``missing="pairwise"``: True only if every element uses the balanced SSCP
        path, that is ``pair_method`` is 0 throughout; a cross-pattern or joint-row element
        makes it False).
    cp_solved : bool
        True if the design is unbalanced (for some element) and every element was solved
        exactly (TP terms or, under pairwise, cross-pattern CP terms); False for balanced
        designs and when the harmonic-mean approximation was used.  Superseded by
        :attr:`method` and :attr:`pair_method`.
    n_obs : int
        Rows used in estimation.
    n_dropped : int
        Rows removed because an outcome was missing (``"pairwise"``: every outcome).
    missing : str
        Missing-data rule: ``"listwise"`` or ``"pairwise"``.
    method : str
        ``"anova"`` (balanced), ``"TP"``, ``"harmonic"`` (fallback) or ``"pairwise"`` (see
        :attr:`pair_method`).
    n_pair : pandas.DataFrame
        Outcomes x outcomes: rows on which both outcomes are observed (diagonal: each
        outcome's rows).
    pair_method : pandas.DataFrame
        Outcomes x outcomes: method of each element; 0 SSCP (balanced), 1 TP terms,
        2 cross-pattern CP terms, 3 listwise estimator on the jointly observed rows
        (fallback), 4 harmonic-mean approximation.
    npsd : int
        Number of component matrices that are not positive semidefinite.
    df_outcome : pandas.DataFrame or None
        With ``missing="pairwise"``: degrees of freedom of each effect on each outcome's
        rows (effects x outcomes); ``None`` under listwise.
    notes : tuple of str
        Notes produced during estimation (unbalanced design, dropped rows, negative
        components, fallbacks).
    boot_tables : dict of str to pandas.DataFrame or None
        With ``bootstrap=True``: for each effect, a table with one row per outcome pair
        (``v_w``) and columns ``estimate``, ``se``, ``ci_lo``, ``ci_hi`` (BCa interval).
    reps : int or None
        Number of bootstrap replications (``None`` without bootstrap).
    ci_level : float or None
        Confidence level of the BCa intervals, in percent.
    bootunit : list of str or None
        Facets that were resampled.
    seed : int or None
        Seed used for the bootstrap.

    Examples
    --------
    >>> import mvgstudy as mvg
    >>> g = mvg.gstudy(mvg.load_example(), "x1 x2 = p#i#h")
    >>> g.outcomes, g.facets
    (['x1', 'x2'], ['h', 'i', 'p'])
    >>> g.df.to_dict()["p"]
    49.0
    """

    outcomes: list[str]
    effects: list[str]
    facets: list[str]
    facet_levels: dict[str, int]
    covcomps: dict[str, pd.DataFrame]
    P: pd.DataFrame
    df: pd.Series
    balanced: bool
    cp_solved: bool
    n_obs: int
    n_dropped: int
    notes: tuple[str, ...]
    missing: str = "listwise"
    method: str = ""
    n_pair: pd.DataFrame | None = None
    pair_method: pd.DataFrame | None = None
    npsd: int = 0
    df_outcome: pd.DataFrame | None = None
    boot_tables: dict[str, pd.DataFrame] | None = None
    reps: int | None = None
    ci_level: float | None = None
    bootunit: list[str] | None = None
    seed: int | None = None
    _engine: Any = field(default=None, compare=False)
    _levels: dict[str, np.ndarray] = field(default_factory=dict, compare=False)
    _data: Any = field(default=None, compare=False)

    # ---- construction ------------------------------------------------------------
    @classmethod
    def _from_engine(cls, eng, prep, *, boot: dict | None = None, data=None) -> GStudyResult:
        outs = list(eng.varlist)
        covcomps = {
            eff: pd.DataFrame(np.array(eng.covcomps[f"emcp{i}"], dtype=float),
                              index=outs, columns=outs)
            for i, eff in enumerate(eng.effects, start=1)
        }
        notes = list(prep.notes) + list(eng.notes)
        diags = [np.diag(c.to_numpy()) for c in covcomps.values()]
        if any((d[np.isfinite(d)] < 0).any() for d in diags):
            notes.append(
                "One or more variance component estimates are negative; this can happen for "
                "components near zero (Brennan, 2001, Ch. 3)."
            )
        if int(eng.npsd) > 0:
            notes.append(
                f"{int(eng.npsd)} component matrix/matrices are not positive semidefinite; "
                "this is expected for near-zero components and under pairwise estimation."
            )
        pm = np.asarray(eng.pair_method, dtype=float)
        pw = eng.missing_rule == "pairwise"
        res = cls(
            outcomes=outs,
            effects=list(eng.effects),
            facets=list(eng.facets),
            facet_levels={f: int(n) for f, n in zip(eng.facets, eng.facetlevels, strict=True)},
            covcomps=covcomps,
            P=pd.DataFrame(np.array(eng.P, dtype=float), index=eng.effects, columns=eng.effects),
            df=pd.Series(np.asarray(eng.df, dtype=float).ravel(), index=eng.effects, name="df"),
            balanced=bool((pm == 0).all()) if pw else bool(eng.is_bal),
            cp_solved=bool(eng.cp_solved),
            n_obs=int(eng.Y_data.shape[0]),
            n_dropped=int(prep.n_rows_dropped),
            notes=normalize_notes(notes),
            missing=eng.missing_rule,
            method=eng.method_,
            n_pair=pd.DataFrame(np.asarray(eng.n_pair, dtype=float), index=outs, columns=outs),
            pair_method=pd.DataFrame(pm, index=outs, columns=outs),
            npsd=int(eng.npsd),
            df_outcome=(None if eng.df_outcome is None else
                        pd.DataFrame(np.asarray(eng.df_outcome, dtype=float),
                                     index=list(eng.effects), columns=outs)),
            _engine=eng,
            _levels=dict(prep.levels),
            _data=None if data is None else data.iloc[prep.rows].reset_index(drop=True),
            **(boot or {}),
        )
        res._check_contract()
        return res

    def _check_contract(self) -> None:
        for eff, c in self.covcomps.items():
            a = c.to_numpy()
            if a.shape != (len(self.outcomes), len(self.outcomes)):
                raise ContractError(f"component {eff}: shape {a.shape}")
            fin = np.isfinite(a)
            tol = 1e-12 * max(1.0, float(np.abs(a).max())) if fin.all() else 0.0
            if fin.all() and not np.allclose(a, a.T, rtol=1e-9, atol=tol):
                raise ContractError(f"component {eff} is not symmetric")
        # S2: on the SSCP / fallback path an effect with df <= 0 is not estimable and its
        # component must be missing (the TP-terms and pairwise solutions do not use df, as in
        # Stata)
        bad = [] if (self.cp_solved or self.missing == "pairwise") else [
            e for e, d in self.df.items()
            if d <= 0 and np.isfinite(self.covcomps[e].to_numpy()).any()]
        if bad:
            raise ContractError(f"non-positive degrees of freedom but a component for {bad}")
        if self.boot_tables:
            for eff, t in self.boot_tables.items():
                lo, hi = t["ci_lo"].to_numpy(), t["ci_hi"].to_numpy()
                ok = ~(np.isfinite(lo) & np.isfinite(hi)) | (lo <= hi + 1e-12)
                if not ok.all():
                    raise ContractError(f"bootstrap interval bounds out of order for {eff}")

    # ---- convenience --------------------------------------------------------------
    def component(self, effect: str) -> pd.DataFrame:
        """Variance-covariance component matrix of one effect.

        Parameters
        ----------
        effect : str
            Effect name as listed in :attr:`effects`.

        Returns
        -------
        pandas.DataFrame
            Outcomes x outcomes; same as ``self.covcomps[effect]``.
        """
        return self.covcomps[effect]

    def variances(self) -> pd.DataFrame:
        """Variance components (the diagonals of ``covcomps``), effects x outcomes.

        Returns
        -------
        pandas.DataFrame
            One row per effect, one column per outcome.
        """
        return pd.DataFrame({o: [self.covcomps[e].loc[o, o] for e in self.effects]
                             for o in self.outcomes}, index=self.effects)

    def bootstrap_table(self, effect: str) -> pd.DataFrame:
        """BCa bootstrap summary of one effect's components.

        Parameters
        ----------
        effect : str
            Effect name as listed in :attr:`effects`.

        Returns
        -------
        pandas.DataFrame
            One row per outcome pair (``v_w``), columns ``estimate``, ``se``, ``ci_lo``,
            ``ci_hi``.

        Raises
        ------
        ValueError
            If the G-study was fitted without ``bootstrap=True``.
        """
        if not self.boot_tables:
            raise ValueError("no bootstrap results: fit with gstudy(..., bootstrap=True)")
        return self.boot_tables[effect]

    def dstudy(self, object: str, errortype: str = "relative", *, facetnum=None,
               current: bool = False, weights=None, fix=None, bootstrap: bool = False,
               ci_level: float = 95):
        """Run a D-study on these components; see :func:`mvgstudy.dstudy`.

        Equivalent to ``mvgstudy.dstudy(self, object=object, ...)``; the G-study is not
        changed.
        """
        from ._api import dstudy as _dstudy
        return _dstudy(self, object=object, errortype=errortype, facetnum=facetnum,
                       current=current, weights=weights, fix=fix, bootstrap=bootstrap,
                       ci_level=ci_level)

    def crr(self, object: str, **kwargs):
        """Projected construct-relevant reliability; see :func:`mvgstudy.crr`.

        Equivalent to ``mvgstudy.crr(self, object=object, **kwargs)``; the G-study is not
        changed.
        """
        kwargs.pop("object", None)
        from ._api import crr as _crr
        return _crr(self, object=object, **kwargs)

    def __repr__(self) -> str:
        from ._display import format_gstudy
        return format_gstudy(self)


@dataclass(frozen=True, repr=False)
class DStudyResult:
    """D-study projections.

    Returned by :func:`mvgstudy.dstudy`. ``print(d)`` shows the projection table of each
    outcome (and the composite), notes, and the bootstrap summaries when present.

    Attributes
    ----------
    object : str
        Object of measurement.
    errortype : str
        ``"relative"`` (generalizability coefficient, E rho^2) or ``"absolute"``
        (dependability, Phi).
    mode : str
        ``"current"`` (observed sample sizes) or ``"sweep"`` (all combinations of
        ``facetnum``).
    projections : dict of str to pandas.DataFrame
        One table per outcome (or ``"composite"`` with ``weights``): a column per facet that
        enters the error variance (its D-study sample size), then ``Error`` (error
        variance), ``True`` (universe-score variance) and ``Rel.`` (the coefficient).
    fix : dict of str to int
        Facets treated as fixed, with their numbers of conditions.
    weights : numpy.ndarray or None
        Composite weights.
    boot_tables : dict of str to pandas.DataFrame or None
        With ``bootstrap=True``: rows for error variance, universe-score variance and the
        coefficient (per projection row in sweep mode); columns ``estimate``, ``se``,
        ``ci_lo``, ``ci_hi``. In current mode the rows are ``var_delta`` (``var_Delta``
        for absolute error), ``var_tau`` and ``erho2`` (``phi``); in sweep mode they repeat
        per design point as ``r1_var_delta``, ``r1_var_tau``, ``r1_erho2``, ``r2_...``.
    ci_level : float or None
        Confidence level of the bootstrap intervals, in percent.
    notes : tuple of str
        Notes produced by the D-study (for example nested effects that cannot be
        augmented under ``fix``, or truncated bootstrap components).
    """

    object: str
    errortype: str
    mode: str
    projections: dict[str, pd.DataFrame]
    fix: dict[str, int]
    weights: np.ndarray | None
    boot_tables: dict[str, pd.DataFrame] | None = None
    ci_level: float | None = None
    notes: tuple[str, ...] = ()

    def _check_contract(self, gstudy: GStudyResult) -> None:
        nonneg = all((np.diag(c.to_numpy()) >= 0).all() for c in gstudy.covcomps.values())
        if not nonneg:
            return
        for name, t in self.projections.items():
            if name == "composite":  # w'Sigma w may be negative when Sigma is not PSD
                continue
            r = t["Rel."].to_numpy()
            ok = ~np.isfinite(r) | ((r >= -1e-12) & (r <= 1 + 1e-12))
            if not ok.all():
                raise ContractError(f"D-study coefficient outside [0, 1] for {name}")

    def __repr__(self) -> str:
        from ._display import format_dstudy
        return format_dstudy(self)


@dataclass(frozen=True, repr=False)
class CRRResult:
    """Projected construct-relevant reliability (CRR) and its decomposition.

    Returned by :func:`mvgstudy.crr`. ``print(c)`` shows the reporting panel, the component
    tables, notes and, if requested, the bootstrap summary. The scalar results are read as
    attributes (``c.crr``); they are floats. The same values are in the dict ``values``.

    Attributes
    ----------
    object : str
        Object of measurement.
    crr : float
        CRR, the covariance-inclusive projected construct-relevant reliability (point
        estimate of the estimand).
    crr_zc : float
        CRR_zc, the zero-covariance coefficient (ranking statistic).
    Abar, Jbar : float
        Mean false-positive intercept and mean class separation.
    dbeta : float
        Alignment diagnostic delta_beta = beta - Jbar.
    beta : float
        Slope of the universe score on true prevalence.
    lambda_ : float
        lambda = corr(tau, pi)^2, covariance-inclusive. Also available as
        ``c.values["lambda"]`` (``lambda`` is a Python keyword).
    lambda_zc : float
        Prevalence-driven share of universe-score variance, zero-covariance.
    erho2 : float
        Erho2_DCF:O on the zero-covariance path.
    erho2_cov : float
        Erho2_DCF:O on the covariance-inclusive path.
    erho2_dcfpl : float
        Same as ``erho2`` (standard mode).
    erho2_dcfp : float
        Same as ``erho2`` (single-replication mode only).
    mupi : float
        Mean prevalence.
    sigmae : float
        Resolved realization variance sigma^2_eps.
    d_eps : float
        Divisor applied to ``sigmae``.
    n_obj : float
        Number of objects of measurement.
    pwmeans : float
        1 if person-weighted means were used, else 0.
    trunc : float
        Number of components truncated at zero.
    psdfix : float
        Number of component matrices repaired to positive semidefinite on the
        covariance-inclusive path.
    ub : float
        1 if object-level DCF was fully truncated (``crr_zc`` is then an upper bound).
    var_obj_zc, var_obj_cov : float
        V(O), the variance of the object-level score, on the zero-covariance and
        covariance-inclusive paths (``var_obj_cov`` is an alias for the entry
        ``"var_obj_orth"`` of ``values``).
    err_zc, err_cov : float
        Total error (facet error plus sigma^2_eps / d(eps)) on the two paths
        (``err_cov`` is an alias for ``"err_orth"``).
    rho_lp, nl : float
        Single-replication mode only: the ``rho_lp`` used and the planned number of
        lessons.
    values : dict of str to float
        All scalar results by name; the keys are the names above, except that
        ``"lambda"``, ``"var_obj_orth"`` and ``"err_orth"`` are the keys of
        ``lambda_``, ``var_obj_cov`` and ``err_cov``.
    nfacet : dict of str to float
        Resolved D-study size of each random facet.
    fix : dict of str to int
        Fixed facets and their sizes.
    avar, jvar, pvar : str
        Outcomes used as the intercept A, the separation J and the prevalence.
    components : pandas.DataFrame
        Effects x 3 variance components (A, J, prevalence) as used on the zero-covariance
        path (post-truncation); the object effect first. Rows are labelled with the effect
        names as written in the G-study (``"l|p"``, ``"p#l"``); Stata's row names write
        ``_`` for ``#`` and ``|``.
    covcomps : pandas.DataFrame
        Effects x 6 components as used on the covariance-inclusive path (post-truncation,
        repaired to positive semidefinite): ``var_A``, ``var_J``, ``var_pi``, ``cov_AJ``,
        ``cov_Api``, ``cov_Jpi``.
    errors : pandas.DataFrame or None
        Error effects x 3: divisor d(e), then V(e)/d(e) on the zero-covariance
        (``err_zc``) and covariance-inclusive (``err_orth``) paths. ``None`` if no error
        effect remains.
    sampvar : pandas.DataFrame or None
        Single-replication mode: the 1 x 3 mean per-object sampling variances subtracted
        in the disattenuation.
    table : pandas.DataFrame or None
        With ``bootstrap=True``: 9 x 4 BCa summary (rows ``crr_zc``, ``dbeta``, ``crr``,
        ``Jbar``, ``Abar``, ``lambda_zc``, ``lambda``, ``erho2_zc``, ``erho2_cov``;
        columns ``estimate``, ``se``, ``ci_lo``, ``ci_hi``).
    single_replication : bool
        True if the single-replication mode was used.
    notes : tuple of str
        Notes: truncations, repairs, the small-sample warning, and so on.
    ci_level : float or None
        Confidence level of ``table`` in percent (``None`` without bootstrap).
    reps : int or None
        Number of bootstrap replicates of the G-study behind ``table``.

    Examples
    --------
    >>> import mvgstudy as mvg
    >>> g = mvg.gstudy(mvg.load_example("mvcrrexampledata"), "Ahat Jhat pihat = p l|p")
    >>> c = g.crr(object="p", nfacet={"l": 4})
    >>> round(c.lambda_, 3) == round(c.values["lambda"], 3)
    True
    """

    object: str
    values: dict[str, float]
    nfacet: dict[str, float]
    fix: dict[str, int]
    avar: str
    jvar: str
    pvar: str
    components: pd.DataFrame
    covcomps: pd.DataFrame
    errors: pd.DataFrame | None
    sampvar: pd.DataFrame | None = None
    table: pd.DataFrame | None = None
    single_replication: bool = False
    notes: tuple[str, ...] = ()
    ci_level: float | None = None
    reps: int | None = None

    _ALIASES = {"lambda_": "lambda", "var_obj_cov": "var_obj_orth", "err_cov": "err_orth"}

    def __getattr__(self, name: str):
        vals = object.__getattribute__(self, "values")
        name = CRRResult._ALIASES.get(name, name)
        if name in vals:
            return vals[name]
        raise AttributeError(name)

    def __repr__(self) -> str:
        from ._display import format_crr
        return format_crr(self)


def normalize_notes(notes) -> tuple[str, ...]:
    """Notes as stored on results: whitespace collapsed, no "Note:" lead, no repeats.
    Warnings keep their "Warning:" lead."""
    from ._display import _clean_note
    return tuple(dict.fromkeys(_clean_note(n) for n in notes if str(n).strip()))


def _warn_notes(notes, *, categories=("rank-deficient",)) -> None:
    """Turn notes that indicate a numerical fallback into warnings."""
    for n in notes:
        if any(c in n.lower() for c in categories):
            warnings.warn(n, RuntimeWarning, stacklevel=3)
