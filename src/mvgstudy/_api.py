"""Public entry points: :func:`gstudy`, :func:`dstudy`, :func:`crr`, :func:`load_example`."""

from __future__ import annotations

from importlib import resources

import pandas as pd

from ._design import prepare_input
from ._engine import Engine
from ._errors import DesignError, OptionError
from ._parse import parse_design
from .results import GStudyResult, _warn_notes, normalize_notes

_EXAMPLES = ("mvgstudyexampledata", "mvcrrexampledata", "mvcrrexampledata_plr")


def load_example(name: str = "mvgstudyexampledata") -> pd.DataFrame:
    """Load a shipped example dataset.

    Three simulated datasets ship with the package, so that every example in the
    documentation runs as written.

    Parameters
    ----------
    name : {"mvgstudyexampledata", "mvcrrexampledata", "mvcrrexampledata_plr"}
        Dataset to load; the default is ``"mvgstudyexampledata"``.

        ``mvgstudyexampledata``
            50 persons (``p``), 6 items (``i``) and 4 raters (``h``), measured on two
            outcomes (``x1`` and ``x2``) in a fully crossed p x i x h design
            (1,200 rows). Simulated from a multivariate random-effects model (seed 90210).
        ``mvcrrexampledata``
            1,000 persons (``p``) with 20 lessons each (``l``), and three per-cell
            outcomes: the estimated negative-class intercept ``Ahat``, class separation
            ``Jhat`` and prevalence ``pihat``. Used with :func:`crr` on the design
            ``"Ahat Jhat pihat = p l|p"``.
        ``mvcrrexampledata_plr``
            200 persons x 6 lessons x 3 raters crossed, with the same three outcomes;
            generated with zero within-effect covariances, so ``dbeta`` is close to zero.
            True CRR_zc at four lessons and two raters is about 0.24.

    Returns
    -------
    pandas.DataFrame
        A new data frame on every call.

    Raises
    ------
    OptionError
        If ``name`` is not one of the three datasets.

    Examples
    --------
    >>> import mvgstudy as mvg
    >>> df = mvg.load_example("mvgstudyexampledata")
    >>> df.shape
    (1200, 5)
    >>> list(df.columns)
    ['p', 'i', 'h', 'x1', 'x2']
    """
    if name not in _EXAMPLES:
        raise OptionError(f"unknown example {name!r}; choose one of {_EXAMPLES}")
    with resources.files("mvgstudy.datasets").joinpath(f"{name}.csv").open("r") as fh:
        return pd.read_csv(fh)


def gstudy(data: pd.DataFrame, equation: str, *, missing: str = "listwise",
           bootstrap: bool = False, reps: int = 1000, ci_level: float = 95,
           seed: int | None = None,
           bootunit: str | list[str] | None = None) -> GStudyResult:
    """Multivariate G-study: estimate variance and covariance components.

    Estimates the variance and covariance components of multifaceted generalizability
    designs, following Brennan (2001). Any combination of crossed and nested facets,
    univariate and multivariate outcomes, balanced and unbalanced designs, and data with
    missing outcome values is supported. Optionally adds bootstrap standard errors and
    bias-corrected accelerated (BCa) confidence intervals for every component.

    Parameters
    ----------
    data : pandas.DataFrame
        One row per observation. It must contain every outcome and facet column named in
        ``equation``. Facet columns hold the facet level of each row (numbers or strings;
        missing facet values are not allowed), and the facets together must identify one
        row per cell of the design.
    equation : str
        ``"y1 y2 = termlist"``: the outcome columns, an equals sign with a space on each
        side, and the effects of the design.

        * ``a#b`` is the crossing of facets ``a`` and ``b``.
        * ``a|b`` means ``a`` is nested within ``b``.
        * For a fully crossed or purely nested design only the highest-order term needs
          to be given, and the full list of effects is derived: ``"p#i"`` stands for
          ``"p i p#i"``, ``"p#i#h"`` for ``"p i h p#i p#h i#h p#i#h"``, ``"p|i"`` for
          ``"i p|i"`` and ``"p|i|h"`` for ``"h i|h p|i|h"``.
        * When ``#`` appears before the first ``|`` (as in ``"p#i|h"``) the shorthand is
          ambiguous and the full list of effects must be written out.

        The last (longest) effect is the residual and must contain every facet.
        Facets are the distinct names that occur in the effects. Result tables are keyed by
        effect, with the facets of a crossed effect in alphabetical order (``"i#p"`` for
        ``"p#i"``); nested effects keep the written form.
    missing : {"listwise", "pairwise"}, default "listwise"
        How rows with missing outcome values are used. ``"listwise"`` drops every row on
        which any outcome is missing, so all outcomes share one estimation sample.
        ``"pairwise"`` drops only rows on which every outcome is missing; each variance is
        then estimated from the rows where its outcome is observed and each covariance
        from the rows of its two outcomes (see Notes). With one outcome, or when all
        outcomes are observed on the same rows, the two rules give the same result.
    bootstrap : bool, default False
        Compute bootstrap standard errors and BCa confidence intervals for all
        components by cluster-level resampling. The replicates are kept on the result
        and are used by ``dstudy(..., bootstrap=True)`` and ``crr(..., bootstrap=True)``.
    reps : int, default 1000
        Number of bootstrap replications. 200 to 500 are enough for standard errors;
        1000 or more are recommended for stable interval endpoints.
    ci_level : float, default 95
        Confidence level of the BCa intervals in percent: an integer strictly between 0
        and 100.
    seed : int, optional
        Seed of the random number generator; makes the bootstrap reproducible. If
        omitted, results vary from run to run.
    bootunit : str or list of str, optional
        Facet or facets to resample. Every named facet must occur in the design. The
        default is the first facet of the first (shortest) effect, which by convention is
        the object of measurement. Several facets (``["p", "i"]``) are resampled
        simultaneously (Li et al., 2023); see Notes.

    Returns
    -------
    GStudyResult
        Immutable result with, among others, ``covcomps`` (one outcomes x outcomes
        covariance-component matrix per effect), ``df``, ``P``, ``balanced``,
        ``cp_solved``, ``method``, ``pair_method``, ``n_pair``, ``npsd``, ``n_obs``,
        ``n_dropped``, ``notes`` and, with ``bootstrap=True``,
        ``boot_tables``. ``print(g)`` shows all component matrices. Call
        :meth:`GStudyResult.dstudy` and :meth:`GStudyResult.crr` for the follow-up
        analyses; neither changes the G-study.

    Raises
    ------
    EquationError
        If the equation is malformed (no ``=``, a duplicate effect, a final term that
        does not contain every facet, an ambiguous mixed shorthand).
    DesignError
        If the data do not match the design: a named column is missing, a facet column is
        not numeric or has a missing value, the facets do not identify one row per cell,
        every row has a missing outcome, or the nesting is inconsistent.
    OptionError
        If a bootstrap option is invalid (``reps`` not an integer >= 1, ``ci_level`` not
        an integer strictly between 0 and 100, ``seed`` not an integer, a ``bootunit``
        facet that is not in the design).

    All three are subclasses of :class:`mvgstudy.MvgstudyError` (a ``ValueError``) and
    carry the corresponding Stata return code in ``rc``.

    Notes
    -----
    **Balanced designs.** The components come from the method of moments applied to the
    sums of squares and cross-products (SSCP) of a multivariate analysis of variance
    (Brennan, 2001, Ch. 9). The expected mean cross-products are linear in the
    components; the coefficient matrix is returned as ``P``.

    **Unbalanced designs.** When cell sizes are unequal, the analogous TP-terms method
    (Henderson's Method 1; Brennan, 2001, Sec. 11.1.2) is used automatically; no
    harmonic-mean approximation is made. For each effect the TP term is the
    count-weighted sum of squares and cross-products of its cell means about the grand
    mean; a coefficient matrix ``K`` built from the cell counts links the expected TP terms
    to the components, and the linear system is solved directly. The estimator is unbiased
    and exactly invariant to adding a constant to an outcome; its sampling variance is
    higher than in a balanced design. Version 0.1.0 (Stata 1.5.2) used CP terms (Brennan,
    2001, Sec. 11.1.3); both are unbiased, and in simulations TP terms were never
    meaningfully less precise and reduced the standard deviation of interaction and
    residual components by up to 65%, so unbalanced estimates differ from 0.1.0. If ``K``
    is rank-deficient (extreme imbalance or sparse cells), the harmonic-mean approximation
    is used instead, a ``RuntimeWarning`` is issued, ``cp_solved`` is False, and an effect
    whose degrees of freedom are not positive is reported as missing.

    Negative component estimates can occur (more often in unbalanced designs); they are
    reported as estimated and a note says so. They are truncated only inside bootstrap
    replicates of D-study quantities.

    **Missing outcomes.** With ``missing="listwise"`` a row with a missing value in any
    outcome is excluded before anything else is computed, so facet levels, balance and
    degrees of freedom refer to the rows that remain. The number of excluded rows is
    ``n_dropped`` and is shown in the printed result. A facet level that has no rows left
    is not counted.

    With ``missing="pairwise"`` only rows on which every outcome is missing are excluded.
    Outcomes observed on exactly the same rows are estimated together as above (balance
    is decided for each such group). The covariance of two outcomes observed on different
    rows uses centred cross-pattern CP terms (Brennan, 2001, Sec. 11.1.3): for each effect,
    over the cells observed for both outcomes, the products of the two outcomes' cell
    means about their means. If that system is rank-deficient, the listwise estimator on
    the rows where both outcomes are observed is used; if there are none, an error (rc
    2000) is raised. ``pair_method`` records the method of every element and ``n_pair``
    the rows behind it. Component matrices assembled this way need not be positive
    semidefinite (``npsd`` counts those that are not). ``df``, ``P`` and ``facet_levels``
    describe all rows with at least one outcome; ``df_outcome`` gives each outcome's
    degrees of freedom.

    **Nested facets.** The levels of a nested facet may be coded 1 to n within each
    parent or may be unique across the whole data set; the results do not depend on
    which. For a nested facet with unequal numbers of children per parent, ``current``
    D-studies use the largest number per parent.

    **Bootstrap.** Cluster-level resampling: for each replicate the levels of the
    ``bootunit`` facet(s) are drawn with replacement, all rows of the drawn levels are
    taken, and the level labels are re-indexed. Balanced designs stay balanced, so the
    fast SSCP path is used for every replicate; for unbalanced designs the TP-terms path
    is used. Replicates use the same ``missing`` rule; a replicate is skipped (counted in
    a note) when it needs a fallback estimator that the original estimate did not, or
    cannot be estimated at all (for example when an outcome is absent from it).
    Intervals are BCa (Efron & Tibshirani, 1993, Ch. 14). The bias correction ``z0`` is
    the normal quantile of the share of replicates below the point estimate, counting
    ties as half; the acceleration comes from a leave-one-cluster-out jackknife over the
    resampled units. BCa intervals are preferred to percentile intervals because they
    correct for bias and skewness, which are common for near-zero components.

    When a single ``bootunit`` facet is nested in other facets (for example ``i`` in
    ``"p i|p"``), child levels are resampled within each combination of parent levels.
    Several facets are resampled jointly over the Cartesian product of their levels. The
    choice of unit follows the taxonomy of Li et al. (2023); for a p x i design:

    ==================  ==================  ===============
    ``bootunit``        Resamples           Keeps fixed
    ==================  ==================  ===============
    ``"p"``             persons             items, residual
    ``"i"``             items               persons, residual
    ``["p", "i"]``      persons and items   residual
    ==================  ==================  ===============

    If the jackknife has fewer than 10 leave-out units, a warning says that the
    acceleration is unreliable. This almost always means the nesting is written in the
    wrong direction: ``"a|b"`` is ``a`` nested within ``b``, so lessons within persons is
    ``"l|p"``, not ``"p|l"``.

    References
    ----------
    Brennan, R. L. (2001). *Generalizability theory*. Springer.
    https://doi.org/10.1007/978-1-4757-3456-0

    Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. CRC Press.

    Li, G., Michaelides, M. P., & Haertel, E. (2023). Bootstrap confidence intervals for
    generalizability theory variance components. *PLOS ONE*, 18(7), e0288069.

    See Also
    --------
    dstudy : Decision study from a G-study.
    crr : Projected construct-relevant reliability.
    load_example : Example data used below.

    Examples
    --------
    Persons by items by raters, two outcomes (the example data are fully crossed and
    balanced):

    >>> import mvgstudy as mvg
    >>> df = mvg.load_example("mvgstudyexampledata")
    >>> g = mvg.gstudy(df, "x1 x2 = p#i#h")
    >>> g.balanced
    True
    >>> g.effects
    ['p', 'i', 'h', 'i#p', 'h#p', 'h#i', 'h#i#p']
    >>> print(g.covcomps["p"].round(3))
           x1     x2
    x1  1.408  0.467
    x2  0.467  0.709

    A single outcome, from the same data:

    >>> g1 = mvg.gstudy(df, "x1 = p#i#h")
    >>> print(g1.variances().round(3))
              x1
    p      1.408
    i      1.029
    h      0.276
    i#p    0.348
    h#p    0.199
    h#i    0.062
    h#i#p  0.580

    Bootstrap BCa intervals (a small number of replications, to keep the example fast),
    resampling persons:

    >>> gb = mvg.gstudy(df, "x1 x2 = p#i#h", bootstrap=True, reps=50, seed=42)
    >>> print(gb.boot_tables["p"].round(2))
           estimate    se  ci_lo  ci_hi
    x1_x1      1.41  0.25   0.95   2.11
    x1_x2      0.47  0.21   0.11   0.89
    x2_x1      0.47  0.21   0.11   0.89
    x2_x2      0.71  0.17   0.46   1.02

    Resampling persons and items simultaneously:

    >>> gpi = mvg.gstudy(df, "x1 x2 = p#i#h", bootstrap=True, reps=50, seed=42,
    ...                  bootunit=["p", "i"])
    >>> gpi.bootunit
    ['p', 'i']

    Missing outcome values are excluded and counted:

    >>> d = df.copy()
    >>> d.loc[[3, 10], "x1"] = float("nan")
    >>> gm = mvg.gstudy(d, "x1 x2 = p#i#h")
    >>> gm.n_obs, gm.n_dropped, gm.balanced
    (1198, 2, False)

    or, with ``missing="pairwise"``, kept for the other outcome:

    >>> gp = mvg.gstudy(d, "x1 x2 = p#i#h", missing="pairwise")
    >>> gp.n_obs, gp.method
    (1200, 'pairwise')
    >>> print(gp.pair_method)
         x1   x2
    x1  1.0  2.0
    x2  2.0  0.0
    """
    if missing not in ("listwise", "pairwise"):
        raise OptionError(f"missing must be 'listwise' or 'pairwise', got {missing!r}")
    design = parse_design(equation)
    prep = prepare_input(data, design, missing=missing)
    eng = Engine()
    eng.quiet_ = 0
    eng.missing_rule = missing
    eng.init_inputs_direct(prep.Y, prep.Z, design.effects, design.facets, prep.outcomes,
                           prep.facetlevels)
    eng.mvgstudy_main_routine()
    if eng.err_rc:
        raise DesignError(eng.err_msg, rc=int(eng.err_rc))
    _warn_notes(eng.notes)
    boot = None
    if bootstrap:
        from ._bootstrap import run_gstudy_bootstrap
        boot = run_gstudy_bootstrap(eng, reps=reps, ci_level=ci_level, seed=seed,
                                    bootunit=bootunit)
    return GStudyResult._from_engine(eng, prep, boot=boot, data=data)


def dstudy(g: GStudyResult, *, object: str, errortype: str = "relative", facetnum=None,
           current: bool = False, weights=None, fix=None, bootstrap: bool = False,
           ci_level: float = 95):
    """Decision study (D-study): project reliability for a proposed measurement design.

    Uses the variance and covariance components of a G-study to project the
    generalizability coefficient (relative error) or the dependability coefficient
    (absolute error), with the associated error and universe-score variances, for a
    proposed number of conditions of each facet (Brennan, 2001, Ch. 3 and 4). The
    G-study result is not changed, so any number of D-studies can be run from it.

    Parameters
    ----------
    g : GStudyResult
        Result of :func:`gstudy`. The equation must contain the interaction (residual)
        term of the design, for example ``"x1 = p i p#i"`` and not ``"x1 = p i"``;
        :func:`gstudy` enforces this.
    object : str
        Object of measurement: the facet whose variance is the numerator of the
        coefficient. Must be a facet of the G-study design.
    errortype : {"relative", "absolute"}, default "relative"
        ``"relative"``: error is the sum of the components of the effects that involve the
        object, each divided by the number of conditions it is averaged over;
        the coefficient is the generalizability coefficient E rho^2.
        ``"absolute"``: error includes every component other than the object's own;
        the coefficient is the dependability coefficient Phi.
    facetnum : sequence of int, optional
        Sweep mode. The largest number of conditions to project for each facet other than
        the object (and other than fixed facets), in the order of ``g.facets`` with those
        facets removed. For each facet every size from 1 to the given number is
        projected, and the projections cover all combinations: ``facetnum=[4, 6]`` for
        facets ``h`` and ``i`` gives 4 x 6 = 24 design points. A single value is used for
        every facet. Exactly one of
        ``facetnum`` and ``current`` is required.
    current : bool, default False
        Current mode: project at the facet sizes observed in the G-study, one row per
        outcome (after ``missing="pairwise"``: the levels of all rows with at least one
        outcome observed). For a nested facet with unequal numbers of levels per parent, the
        largest number per parent is used (with 4, 5 and 7 items in three tasks, the
        projection is for 7 items per task; use sweep mode with the mean to project at
        the mean).
    weights : sequence of float, optional
        One weight per outcome, in outcome order. The projections are then for the
        weighted composite of the outcomes only (one ``"composite"`` table, as in Stata).
        Not applicable with a single outcome.
    fix : dict of str to int, optional
        Facets treated as fixed, mapped to their number of conditions, for example
        ``{"i": 5}`` or ``{"i": 5, "h": 3}`` (mixed-model D-study; Brennan, 2001, Ch. 4).
        See Notes. ``facetnum`` then sweeps only the remaining random facets.
    bootstrap : bool, default False
        Propagate the G-study bootstrap replicates through the D-study to obtain
        standard errors and BCa intervals for the error variance, the universe-score
        variance and the coefficient. Requires ``g`` to be fitted with
        ``bootstrap=True``.
    ci_level : float, default 95
        Confidence level of the BCa intervals, as a percentage; independent of the
        level used in the G-study.

    Returns
    -------
    DStudyResult
        ``projections[name]`` is a data frame with one column per projected facet (its
        number of conditions) followed by ``Error``, ``True`` and ``Rel.``, and one row
        per design point; ``name`` is each outcome, or only ``"composite"`` when
        ``weights`` is given. With ``bootstrap=True``, ``boot_tables[name]`` holds the
        bootstrap summary (see Notes).

    Raises
    ------
    OptionError
        (a :class:`mvgstudy.MvgstudyError`) If ``object`` is not a facet of the design;
        ``errortype`` is not ``"relative"`` or ``"absolute"``; both or neither of
        ``facetnum`` and ``current`` are given; ``facetnum`` entries are not positive
        integers; ``weights`` does not have one entry per outcome; ``fix`` is malformed,
        names the object, or names a facet that is not a single-facet effect;
        ``ci_level`` is not strictly between 0 and 100; or ``bootstrap=True`` but ``g``
        was not bootstrapped.

    Notes
    -----
    **Fixed facets.** A fixed facet is not sampled from a universe: its components add to
    the remaining effects instead of contributing error. For every effect that contains
    fixed facets, the component divided by the product of the fixed sizes of the fixed
    facets it contains is added to the effect with the fixed facets removed; if nothing
    remains the component is discarded as a constant. Fixing items (``n_i``) in a
    p x i x h design:

    ========  ==============  ====================
    Effect    Contributes to  Amount
    ========  ==============  ====================
    i         discarded       fixed constant
    p#i       p               sigma^2_pi / n_i
    i#h       h               sigma^2_ih / n_i
    p#i#h     p#h             sigma^2_pih / n_i
    ========  ==============  ====================

    so that sigma^2(tau) = sigma^2_p + sigma^2_pi / n_i,
    sigma^2(delta) = (sigma^2_ph + sigma^2_pih / n_i) / n_h, and
    E rho^2 = sigma^2(tau) / (sigma^2(tau) + sigma^2(delta)). Fixing a facet never lowers
    E rho^2 relative to treating it as random at the same sizes. A nested effect that
    contains a fixed facet is removed without augmentation (a note says so). The
    G-study result is never modified.

    **Bootstrap.** Each stored G-study replicate (and jackknife sample) is passed through
    the same projection, and BCa intervals are formed for three quantities: error variance
    (``var_delta``, relative, or ``var_Delta``, absolute), universe-score variance
    (``var_tau``) and the coefficient (``erho2`` or ``phi``). No further resampling is
    done; the acceleration comes from the stored jackknife. Inside every replicate,
    negative components (error or object) are truncated at zero before the ratios are
    formed, so replicate coefficients stay in [0, 1]; point estimates are never
    truncated. A note reports the number of truncated components; a large count relative
    to the number of replicates signals a weakly identified design (also check the
    direction of nesting). In current mode ``boot_tables[name]`` has three rows
    (``var_delta``/``var_Delta``, ``var_tau``, ``erho2``/``phi``) and columns
    ``estimate``, ``se``, ``ci_lo``, ``ci_hi``; in sweep mode the three rows repeat for
    each design point as ``r1_var_delta``, ``r1_var_tau``, ``r1_erho2``, ``r2_...``. The
    replicates are those of the G-study's resampling, so with ``fix`` the same
    augmentation is applied to each replicate.

    References
    ----------
    Brennan, R. L. (2001). *Generalizability theory*. Springer.
    https://doi.org/10.1007/978-1-4757-3456-0

    Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. CRC Press.

    Li, G., Michaelides, M. P., & Haertel, E. (2023). Bootstrap confidence intervals for
    generalizability theory variance components. *PLOS ONE*, 18(7), e0288069.

    See Also
    --------
    gstudy : Estimate the components used here.
    crr : Construct-relevant reliability for classifier-based measurement designs.

    Examples
    --------
    At the observed sample sizes (n_h = 4, n_i = 6):

    >>> import mvgstudy as mvg
    >>> df = mvg.load_example("mvgstudyexampledata")
    >>> g = mvg.gstudy(df, "x1 x2 = p#i#h")
    >>> d = g.dstudy(object="p", errortype="relative", current=True)
    >>> print(d.projections["x1"].round(3))
         h    i  Error   True   Rel.
    0  4.0  6.0  0.132  1.408  0.914

    A sweep over 1 to 2 raters and 1 to 3 items (6 design points); the same call with
    ``facetnum=[4, 6]`` covers the full 24 points:

    >>> d = g.dstudy(object="p", errortype="relative", facetnum=[2, 3])
    >>> len(d.projections["x1"])
    6

    Composite of the two outcomes (60% x1, 40% x2):

    >>> d = g.dstudy(object="p", current=True, weights=[0.6, 0.4])
    >>> print(round(float(d.projections["composite"]["Rel."].iloc[0]), 3))
    0.901

    Dependability (absolute error):

    >>> d = g.dstudy(object="p", errortype="absolute", current=True)
    >>> print(round(float(d.projections["x1"]["Rel."].iloc[0]), 3))
    0.79

    Items fixed at the observed 6, raters swept from 1 to 8:

    >>> d = g.dstudy(object="p", facetnum=[8], fix={"i": 6})
    >>> print(d.projections["x1"].round(3).iloc[[0, 3]])
         h  Error   True   Rel.
    0  1.0  0.296  1.466  0.832
    3  4.0  0.074  1.466  0.952

    Bootstrap BCa intervals for the coefficient (the G-study must be bootstrapped):

    >>> gb = mvg.gstudy(df, "x1 x2 = p#i#h", bootstrap=True, reps=50, seed=42)
    >>> d = gb.dstudy(object="p", current=True, bootstrap=True, ci_level=95)
    >>> print(d.boot_tables["x1"].round(2))
               estimate    se  ci_lo  ci_hi
    var_delta      0.13  0.01   0.11   0.16
    var_tau        1.41  0.25   0.95   2.11
    erho2          0.91  0.02   0.85   0.93
    """
    import numpy as np

    from ._dstudy import _parse_fix, run_dstudy
    from .results import DStudyResult

    if object not in g.facets:
        raise OptionError(f"object {object!r} is not a facet of the design {g.facets}")
    if fix is None or (isinstance(fix, (str, dict)) and not fix):
        fixd = {}
    else:  # dict, "i 4 h 3" or a flat sequence, validated as in mvdstudy
        names, ns = _parse_fix(fix)
        fixd = {f: int(n) for f, n in zip(names, ns, strict=True)}
    out = run_dstudy(g._engine, object=object, errortype=errortype, facetnum=facetnum,
                     current=current, weights=weights, fix=fixd or None)
    eng = out["engine"]
    cols = list(out["colnames"])
    projections = {name: pd.DataFrame(np.asarray(m, dtype=float), columns=cols)
                   for name, m in out["projections"].items()}
    boot_tables = None
    if bootstrap:
        if not g.boot_tables:
            raise OptionError("D-study bootstrap requires a G-study fitted with "
                              "bootstrap=True")
        from ._bootstrap import run_dstudy_bootstrap_api
        boot_tables = run_dstudy_bootstrap_api(eng, errortype=errortype, ci_level=ci_level)
    w = None if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    res = DStudyResult(object=object, errortype=errortype,
                       mode="current" if current else "sweep", projections=projections,
                       fix={k: int(v) for k, v in fixd.items()}, weights=w,
                       boot_tables=boot_tables, ci_level=ci_level if bootstrap else None,
                       notes=normalize_notes(eng.notes[len(g._engine.notes):]))
    res._check_contract(g)
    return res


def crr(g: GStudyResult, *, object: str, nfacet=None, current: bool = False, fix=None,
        avar: str | None = None, jvar: str | None = None, pvar: str | None = None,
        nu0=None, nu1=None, nutt=None, sigmae=None, n0var=None, n1var=None, rho_lp=None,
        nl=None, pwmeans: bool = False, bootstrap: bool = False, ci_level: float = 95):
    """Projected construct-relevant reliability (CRR) after a G-study.

    For measurement designs in which an automated classifier scores each cell (for
    example person x lesson) and the G-study variables are the cell's estimated
    false-positive intercept ``A``, class separation ``J`` and prevalence, computes

    ``CRR = lambda * Erho2_DCF:O``,

    the share of observed object-score variance that is both reproducible over the
    generalization facets and driven by true prevalence, evaluated at D-study sizes you
    choose, under differential classifier functioning (DCF) at every effect of the design
    (Erickson & Wong, 2026). The result is a reporting panel of five members (CRR_zc,
    delta_beta, CRR, Jbar, Abar) with companions; see Notes.

    Parameters
    ----------
    g : GStudyResult
        Result of :func:`gstudy` with exactly three outcomes, on any crossed or nested
        design whose object of measurement is a main effect, for example
        ``"Ahat Jhat pihat = p l|p"`` or ``"Ahat Jhat pihat = p l r p#l p#r l#r p#l#r"``;
        or the one-effect design ``"Ahat Jhat pihat = p"`` for single-replication mode.
    object : str
        Object of measurement, for example ``"p"``. Must be a facet of the design that
        appears as a main effect.
    nfacet : dict of str to int, optional
        D-study size of every random facet other than the object, for example
        ``{"l": 4}`` or ``{"l": 4, "r": 2}``. A facet in ``fix`` must not appear here.
        Exactly one of ``nfacet`` and ``current`` is required, unless every non-object
        facet is fixed. A string ``"l 4 r 2"`` is also accepted.
    current : bool, default False
        Use the observed number of levels of each facet as the D-study size (for
        unbalanced designs, the number of observed levels, as in :func:`dstudy`).
    fix : dict of str to int, optional
        Facets treated as fixed, with their sizes. The mixed-design augmentation of
        Brennan (2001, Ch. 4) is applied before anything is computed, exactly as for
        :func:`dstudy`. Not available in single-replication mode.
    avar, jvar, pvar : str, optional
        Outcome columns that are the intercept A, the separation J and the prevalence.
        Defaults: the first, second and third outcome of the G-study. The three must be
        distinct.
    sigmae : float, optional
        Mean realization variance sigma^2_eps, supplied directly (nonnegative). Not
        combined with ``nu0``, ``nu1``, ``nutt``.
    nu0, nu1 : float, optional
        Pooled within-class score variances of the negative and positive class
        (nonnegative).
    nutt : float, optional
        Planned utterances per cell (positive). ``nu0``, ``nu1`` and ``nutt`` are given
        together and determine sigma^2_eps by
        ``(mu_pi * nu1 + (1 - mu_pi) * nu0 + mu_pi * (1 - mu_pi) * Jbar**2) / nutt``;
        it is divided by the product of the D-study sizes of all random non-object
        facets. If neither this nor ``sigmae`` is given, sigma^2_eps is 0; see Notes.
    n0var, n1var : str or array-like, optional
        Single-replication mode only (required there): per-object counts of gold-negative
        and gold-positive utterances, as column names of the data the G-study was fitted
        to, or arrays of one value per row of the G-study's estimation sample (``g.n_obs``
        values, in data order, after rows excluded for missing outcomes). Under
        ``missing="pairwise"`` each sampling term is averaged over the objects that enter
        it (those with the outcome observed; both A and J for their covariance).
    rho_lp : float, default 1
        Single-replication mode only: the lesson-within-object prevalence variance as a
        share of the object-level prevalence variance.
    nl : int, optional
        Single-replication mode only (required there): planned number of lessons.
    pwmeans : bool, default False
        Compute Abar, Jbar and mu_pi as person-weighted means (the mean over objects of
        within-object means) instead of the observation-weighted grand mean. The two
        coincide for balanced data. With ``bootstrap=True`` the object must be the first
        facet of the first effect. After ``gstudy(..., missing="pairwise")`` every mean
        (either kind) uses the rows on which that outcome is observed.
    bootstrap : bool, default False
        BCa confidence intervals for the whole panel, by propagating the stored G-study
        replicates (covariance-component matrices and per-replicate outcome means) through
        the same computation, re-applying ``fix`` per replicate. Requires ``g`` fitted
        with ``bootstrap=True``; no additional resampling is done. Not available in
        single-replication mode.
    ci_level : float, default 95
        Confidence level for the bootstrap intervals, strictly between 0 and 100.

    Returns
    -------
    CRRResult
        Immutable result. The scalar results are attributes: ``crr``, ``crr_zc``,
        ``Abar``, ``Jbar``, ``dbeta``, ``beta``, ``lambda_`` (alias of ``lambda``),
        ``lambda_zc``, ``erho2``, ``erho2_cov``, ``erho2_dcfpl``, ``mupi``, ``sigmae``,
        ``d_eps``, ``n_obj``, ``pwmeans``, ``trunc``, ``psdfix``, ``ub``,
        ``var_obj_zc``, ``var_obj_cov``, ``err_zc``, ``err_cov``; in single-replication
        mode also ``erho2_dcfp``, ``rho_lp`` and ``nl``. Tables: ``components``,
        ``covcomps``, ``errors``, ``sampvar`` (single-replication mode) and, with
        ``bootstrap=True``, ``table`` (9 x 4: rows ``crr_zc``, ``dbeta``, ``crr``,
        ``Jbar``, ``Abar``, ``lambda_zc``, ``lambda``, ``erho2_zc``, ``erho2_cov``;
        columns ``estimate``, ``se``, ``ci_lo``, ``ci_hi``). ``print(c)`` shows the panel.

    Raises
    ------
    OptionError
        (a :class:`mvgstudy.MvgstudyError`) If ``g`` does not have exactly three
        outcomes; ``object`` is not a main effect;
        ``nfacet``, ``current`` and ``fix`` are inconsistent (both ``nfacet`` and
        ``current``, a facet missing, repeated, fixed and also in ``nfacet``, non-positive
        sizes); the realization-variance options conflict or are out of range;
        ``avar``, ``jvar``, ``pvar`` are not three distinct outcomes; the design's effects
        are not a complete decomposition (every union of two effects must itself be an
        effect); ``bootstrap=True`` but ``g`` was not bootstrapped; or an option that
        belongs to single-replication mode is used in standard mode or vice versa.

    Notes
    -----
    Truncations, repairs and the small-sample warning are reported in the result's
    ``notes`` (and in the printed output); they do not raise Python warnings.

    **Model.** The observed cell score is q = A + J * pi. Every effect e carries a 3 x 3
    covariance-component matrix Sigma_e over (A, J, pi) estimated by the G-study, and the
    variance of q at e is V(e) = w' Sigma_e w + S(e) with w = (1, mu_pi, Jbar)' and S(e)
    the second-order term collecting products j*pi whose facets combine to e. The object
    effect O supplies the signal and the lambda penalty; every other effect that contains
    the object supplies error V(e)/d(e), where d(e) is the product of the D-study sizes
    of the random facets in e; sigma^2_eps is divided by the product of all random
    non-object sizes. Then ``lambda = num_pi / V(O)`` and
    ``Erho2_DCF:O = V(O) / (V(O) + sum_e V(e)/d(e) + sigma2_eps/d(eps))``.

    **The reporting panel.** Two definitions of the signal ``num_pi`` are reported side
    by side. The zero-covariance definition ``Jbar**2 * sigma2_pi`` ignores the
    off-diagonals of every Sigma_e (CRR_zc, ``crr_zc``). The covariance-inclusive
    definition ``beta**2 * sigma2_pi``, with
    ``beta = Jbar + (sigma_api + mu_pi*sigma_jpi) / sigma2_pi``, is the orthogonal
    (regression) decomposition, under which ``lambda = corr(tau, pi)**2`` exactly and
    CRR (``crr``) is the projected squared correlation of the D-study score with true
    prevalence. The panel, in reading order:

    1. ``crr_zc``: the ranking statistic: magnitude-aware, stable at small samples,
       exact when delta_beta = 0, an upper-bound-flavoured screen otherwise.
    2. ``dbeta`` = beta - Jbar: the assumption check, signed, in Jbar units. Near zero:
       the definitions coincide. Negative (saturation): CRR_zc is optimistic. Positive:
       lambda borrows population-specific alignment that will not transport. Unbiased but
       noisy at small samples, so read a sign pattern across configurations, not one
       value.
    3. ``crr``: the point estimate of the estimand. Nearly unbiased at realistic signal,
       biased upward only where the true value is near zero; not safe as a ranking
       statistic alone, because large anti-tracking DCF can shrink V(O) and push a
       near-useless classifier's correlation high.
    4. ``Jbar``: the separation companion; a floor on it guards against that pathology.
    5. ``Abar``: the intercept companion, required reading when absolute prevalence is the
       reported quantity (Abar cancels from every ratio but biases absolute prevalence
       estimates directly).

    Rank on CRR_zc against the floor set by your use, require the Jbar floor, inspect
    delta_beta for the survivors, and require that CRR also clear the floor. Among
    configurations with similar CRR_zc, prefer the one with delta_beta closest to zero.

    **Which effects enter.** A and J components at the object effect (after ``fix``
    augmentation) enter the lambda penalty and are not averaged away by more sampling.
    Components at random generalization effects that contain the object enter the error
    term and shrink as D-study sizes grow; main effects and interactions of other facets
    alone shift all objects equally and do not enter error, but matter through the
    second-order terms. Which of the two a component joins is not a per-effect switch: it
    follows from the universe you declare. With persons x lessons x raters, lessons random
    (``nfacet={"l": 4, "r": 2}``) puts the A/J components at p#l, p#r and p#l#r in the
    error term; lessons fixed (``fix={"l": 4}, nfacet={"r": 2}``) folds p#l into p (and so
    into the penalty) and p#l#r into p#r.

    **Truncation.** Negative component estimates are truncated at zero (with a note). On
    the zero-covariance path only the diagonal is truncated; on the covariance-inclusive
    path the whole row and column are zeroed and the matrix is repaired to positive
    semidefinite by eigenvalue clipping (the number repaired is ``psdfix``). If truncation
    removes both object-level DCF components, ``lambda_zc`` is 1 by construction and
    ``crr_zc`` is an upper bound, not an estimate (``ub`` is 1).

    **Small samples.** With fewer than 50 objects a warning is added to ``notes``. In
    simulation, CRR is nearly unbiased at realistic signal at 12 objects with a sampling
    SD of about 0.15; point estimates at validation-sample sizes are screening values and
    the bootstrap interval is the reportable inference.

    **Double counting of utterance-sampling noise.** Components estimated from per-cell
    ``A``, ``J`` and prevalence values already carry within-cell sampling error, so a
    nonzero sigma^2_eps on top counts that noise twice. The default is therefore
    sigma^2_eps = 0. If you disattenuated the per-cell estimates upstream, supply
    ``sigmae`` or ``nu0``, ``nu1``, ``nutt`` to restore the textbook decomposition (a note
    says so). The resolved value and its divisor are returned as ``sigmae`` and ``d_eps``.

    **Single-replication mode.** If the G-study has the one-effect design
    ``"A J prev = object"`` (one row per object), lesson-within-object components cannot
    be estimated and the person-only criterion is computed. The across-object covariance
    matrix is disattenuated by subtracting the mean per-object sampling covariance
    matrix (``nu0 * mean(1/n0)`` for the intercept, ``nu1 * mean(1/n1) +
    nu0 * mean(1/n0)`` for the separation, ``-nu0 * mean(1/n0)`` for their
    covariance, and ``mean(pi * (1 - pi) / n)`` for the prevalence), returned as
    ``sampvar``. The lesson side enters as D-study parameters (``nl``, ``rho_lp``), and
    sigma^2_eps by the ``nu0``, ``nu1``, ``nutt`` closed form, which is required.
    ``bootstrap`` and ``fix`` are not available and ``pwmeans`` is ignored.

    **Limitations.** An object confounded with another effect (such as a person nested in
    a group, ``"p|g"``) is not supported. The second-order terms assume within-effect
    normality (error about 0.01 under skewed prevalence in simulation).

    References
    ----------
    Brennan, R. L. (2001). *Generalizability theory*. Springer.

    Erickson, S., & Wong, V. C. (2026). Reliable measurement of teachers' instructional
    practices with LLM classifiers. Working paper, University of Virginia.
    https://steffenerickson.github.io/chapters/ch2/

    Li, G., Michaelides, M. P., & Haertel, E. (2023). Bootstrap confidence intervals for
    generalizability theory variance components. *PLOS ONE*, 18(7), e0288069.

    See Also
    --------
    gstudy : Estimate the components used here.
    dstudy : Decision study for the generalizability coefficient.

    Examples
    --------
    Two-effect design (persons, lessons nested in persons), projected to four lessons:

    >>> import mvgstudy as mvg
    >>> df = mvg.load_example("mvcrrexampledata")
    >>> g = mvg.gstudy(df, "Ahat Jhat pihat = p l|p")
    >>> c = g.crr(object="p", nfacet={"l": 4})
    >>> print(round(c.crr, 3), round(c.crr_zc, 3), round(c.dbeta, 3))
    0.238 0.262 -0.034
    >>> print(round(c.Jbar, 3), round(c.Abar, 3))
    0.552 0.151

    At the observed number of lessons per person, and with a closed-form realization
    variance for disattenuated inputs (nu_0^2 = .01, nu_1^2 = .02, 150 utterances per
    lesson):

    >>> c20 = g.crr(object="p", current=True)
    >>> c20.nfacet
    {'l': 20.0}
    >>> cs = g.crr(object="p", nfacet={"l": 4}, nu0=.01, nu1=.02, nutt=150)
    >>> print(round(cs.sigmae, 6), cs.d_eps)
    0.000257 4.0

    Bootstrap BCa intervals for the panel (the G-study is bootstrapped first; the first
    200 persons keep this example fast):

    >>> gb = mvg.gstudy(df[df["p"] <= 200], "Ahat Jhat pihat = p l|p", bootstrap=True,
    ...                 reps=50, seed=90210)
    >>> cb = gb.crr(object="p", nfacet={"l": 4}, bootstrap=True)
    >>> list(cb.table.index)[:3]
    ['crr_zc', 'dbeta', 'crr']

    Crossed persons x lessons x raters; lessons random, then lessons fixed (their DCF
    joins the lambda penalty):

    >>> plr = mvg.load_example("mvcrrexampledata_plr")
    >>> gp = mvg.gstudy(plr, "Ahat Jhat pihat = p l r p#l p#r l#r p#l#r")
    >>> c1 = gp.crr(object="p", nfacet={"l": 4, "r": 2})
    >>> c2 = gp.crr(object="p", nfacet={"r": 2}, fix={"l": 4})
    >>> print(round(c1.crr_zc, 3), round(c2.crr_zc, 3))
    0.256 0.294

    Single-replication mode, one pooled row per person with counts of gold-negative and
    gold-positive utterances:

    >>> one = df.groupby("p", as_index=False)[["Ahat", "Jhat", "pihat"]].mean()
    >>> one["n0"], one["n1"] = 100, 50
    >>> gs = mvg.gstudy(one, "Ahat Jhat pihat = p")
    >>> cr = gs.crr(object="p", nl=4, nu0=.01, nu1=.02, nutt=150, n0var="n0", n1var="n1")
    >>> cr.single_replication
    True
    """
    from ._crr import run_crr
    from .results import CRRResult

    if bootstrap and not g.boot_tables:
        raise OptionError("CRR bootstrap requires a G-study fitted with bootstrap=True")
    out = run_crr(g._engine, object=object, nfacet=nfacet, current=current, fix=fix,
                  avar=avar, jvar=jvar, pvar=pvar, nu0=nu0, nu1=nu1, nutt=nutt, sigmae=sigmae,
                  n0var=n0var, n1var=n1var, rho_lp=rho_lp, nl=nl, pwmeans=pwmeans,
                  bootstrap=bootstrap, ci_level=ci_level, data=g._data)
    out["notes"] = normalize_notes(out["notes"])
    return CRRResult(**out)
