# For Stata users: command and stored-result mapping

This page maps the Stata commands `mvgstudy`, `mvdstudy` and `mvcrr` (version 1.6.0) to the
Python API. It is the only page of this documentation that refers to the Stata implementation;
the other pages describe the methods on their own.

Python results are attributes of immutable result objects. Nothing is kept in a global session
object (there is no counterpart of the persistent `c` object and nothing to drop when finished),
and a D-study or CRR call never changes the G-study it is called on, so the save and restore of
a fixed-facet D-study has no Python equivalent. Results are not printed when a function is
called; `print(result)` shows Stata-style tables.

## Commands

| Stata | Python |
|---|---|
| `use mvgstudyexampledata.dta` | `df = mvg.load_example("mvgstudyexampledata")` |
| `mvgstudy (x1 x2 = p i p#i)` | `g = mvg.gstudy(df, "x1 x2 = p i p#i")` (spaces around `=` are optional, as in Stata 1.5.2) |
| `mvgstudy (...) if cond` | `mvg.gstudy(df.query("cond"), ...)` |
| `..., missing(listwise)` / `missing(pairwise)` | `missing="listwise"` (default) / `missing="pairwise"` (no abbreviations) |
| `..., bootstrap reps(1000) seed(42) ci_level(95)` | `bootstrap=True, reps=1000, seed=42, ci_level=95` |
| `..., bootunit(p)` / `bootunit(p r)` | `bootunit="p"` / `bootunit=["p", "r"]` |
| `mvdstudy, object(p) errortype(relative) current` | `g.dstudy(object="p", errortype="relative", current=True)` |
| `mvdstudy, ... facetnum(2 4)` | `g.dstudy(..., facetnum=[2, 4])` (facets in alphabetical order, object and fixed facets removed) |
| `mvdstudy, ... compositeweights(W)` | `g.dstudy(..., weights=[0.5, 0.5])` (a list or array, one weight per outcome) |
| `mvdstudy, ... fix(i 5)` | `g.dstudy(..., fix={"i": 5})` |
| `mvdstudy, ... bootstrap ci_level(90)` | `g.dstudy(..., bootstrap=True, ci_level=90)` (requires `g` bootstrapped) |
| `mvcrr, object(p) nfacet(l 3)` | `g.crr(object="p", nfacet={"l": 3})` |
| `mvcrr, ... current` | `g.crr(..., current=True)` |
| `mvcrr, ... avar() jvar() pvar()` | `avar=, jvar=, pvar=` |
| `mvcrr, ... nu0() nu1() nutt() sigmae() n0var() n1var() rho_lp()` | same keyword names |
| `mvcrr, ... nl(#)` (single-replication mode) | `nl=` (only in single-replication mode) |
| `mvcrr, ... pwmeans bootstrap ci_level()` | `pwmeans=True, bootstrap=True, ci_level=` |
| `mvcrr, ... fix(r 2)` | `fix={"r": 2}` |
| `mata drop c` | not needed |
| `nl()` as a synonym of `nfacet()` | not available (deprecated in Stata) |
| `biascorrect`, `r(*_orth)` and `r(*_bc)` aliases | not available (removed in Stata 1.6.0) |

## Differences in behaviour

- **Errors** are Python exceptions. Every invalid input raises a subclass of
  `mvgstudy.MvgstudyError` (itself a `ValueError`): `EquationError` for the equation,
  `DesignError` for data that do not match the design, `OptionError` for other arguments.
  The message names the Python argument; the attribute `rc` holds the return code with which
  the Stata command exits on the same input (198, 111, 459, ...).
- **Random numbers.** The bootstrap draws from NumPy's generator, seeded by `seed=`; the
  draws differ from Stata's, so bootstrap results agree with Stata's within Monte Carlo error,
  not digit for digit. Point estimates agree to numerical precision.
- **Notes and warnings** that Stata prints while running are kept in `result.notes` and shown by
  `print(result)`. Rank-deficient systems and a short jackknife also raise `RuntimeWarning`.
- **Equation parsing** follows Stata 1.5.2: `=` may be written with or without spaces;
  duplicate effects, a last effect that does not contain every facet, and malformed terms such
  as `i||p`, `p#` or `i|` raise `EquationError`.
- **Facet columns** must be numeric, as in Stata 1.5.2 (code string facets first, for example
  with `pandas.factorize`). Missing facet values and repeated cells raise `DesignError`.
- **Nesting check (Python only).** A facet nested in a parent (`i|p`) must not also appear
  crossed with that parent or as a main effect (`p i i|p`, `p t|p p#t`); Stata 1.5.2 accepts
  such termlists. Within-parent and globally unique child codes give the same results.
- **Effect names.** `g.covcomps` and `g.boot_tables` are keyed by effect name, spelled as in
  `r(effects)` (as written in the equation, or in alphabetical order for effects generated
  from a residual-only equation); the Stata matrices are numbered `r(emcp1)`,
  `r(emcp2)`, ... in the order of `r(effects)`, and bootstrap tables are named with `#` and
  `|` replaced by `_`. In Python the name keeps the `#` and `|` (`"i#p"`, `"i|p"`), and
  `g.effects.index(effect) + 1` gives the Stata number.
- **Missing outcomes.** `missing="listwise"` (default) or `"pairwise"`, as Stata's
  `missing()`, applied before levels and balance are determined; the count of excluded rows is
  in `g.n_dropped`.

## `mvgstudy` stored results: `GStudyResult`

| Stata | Python |
|---|---|
| `r(emcp`*i*`)` (k x k, *i*th effect in `r(effects)` order) | `g.covcomps[effect]` (DataFrame, outcomes x outcomes) |
| `r(P)` | `g.P` (DataFrame, effects x effects) |
| `r(df)` | `g.df` (Series indexed by effect) |
| `r(cp_solved)` | `g.cp_solved` (bool) |
| `r(N)`, `r(npsd)` | `g.n_obs`, `g.npsd` |
| `r(missing)`, `r(method)` | `g.missing`, `g.method` |
| `r(n_pair)`, `r(pair_method)` | `g.n_pair`, `g.pair_method` (DataFrames, outcomes x outcomes) |
| `r(df_outcome)` | `g.df_outcome` (DataFrame, effects x outcomes; `None` under listwise) |
| `r(varlist)` | `g.outcomes` |
| `r(effects)` | `g.effects` (same order) |
| `r(emcp_table_`*eff*`)` | `g.boot_tables[effect]` or `g.bootstrap_table(effect)` (rows `v_w`; columns `estimate se ci_lo ci_hi`) |
| facet levels from `levelsof` | `g.facets`, `g.facet_levels` |
| unbalanced note, excluded rows | `g.balanced`, `g.n_dropped`, `g.notes` |
| `mvgstudy` display of `emcp`*i* matrices | `print(g)` |
| (not stored) | `g.reps`, `g.ci_level`, `g.bootunit`, `g.seed`, `g.variances()` |

## `mvdstudy` stored results: `DStudyResult`

| Stata | Python |
|---|---|
| `r(`*varname*`)` | `d.projections[varname]` (columns: facet sizes, `Error`, `True`, `Rel.`) |
| `r(composite)` | `d.projections["composite"]` |
| `r(dboot_`*varname*`)` | `d.boot_tables[varname]` |
| `r(dboot_composite)` | `d.boot_tables["composite"]` |
| `matlist` display | `print(d)` |

## `mvcrr` stored results: `CRRResult`

| Stata | Python | Stata | Python |
|---|---|---|---|
| `r(crr)` | `c.crr` | `r(crr_zc)` | `c.crr_zc` |
| `r(dbeta)` | `c.dbeta` | `r(beta)` | `c.beta` |
| `r(Abar)` | `c.Abar` | `r(Jbar)` | `c.Jbar` |
| `r(lambda)` | `c.lambda_` | `r(lambda_zc)` | `c.lambda_zc` |
| `r(erho2)` | `c.erho2` | `r(erho2_cov)` | `c.erho2_cov` |
| `r(erho2_dcfpl)` | `c.erho2_dcfpl` | `r(erho2_dcfp)` (single-replication mode) | `c.erho2_dcfp` |
| `r(sigmae)` | `c.sigmae` | `r(mupi)` | `c.mupi` |
| `r(trunc)` | `c.trunc` | `r(ub)` | `c.ub` |
| `r(psdfix)` | `c.psdfix` | `r(d_eps)` | `c.d_eps` |
| `r(var_obj_zc)` | `c.var_obj_zc` | `r(var_obj_orth)` | `c.var_obj_cov` |
| `r(err_zc)` | `c.err_zc` | `r(err_orth)` | `c.err_cov` |
| `r(n_obj)` | `c.n_obj` | `r(pwmeans)` | `c.pwmeans` |
| `r(rho_lp)`, `r(nl)` (single-replication mode) | `c.rho_lp`, `c.nl` | `r(object)` | `c.object` |
| `r(nfacet)` | `c.nfacet` (dict) | `r(fix)` | `c.fix` (dict) |
| `r(avar)`, `r(jvar)`, `r(pvar)` | `c.avar`, `c.jvar`, `c.pvar` | `r(components)` | `c.components` |
| `r(covcomps)` | `c.covcomps` | `r(errors)` | `c.errors` |
| `r(sampvar)` | `c.sampvar` | `r(crr_table)` | `c.table` (9 x 4) |

All scalar results are also in the dict `c.values` (with the keys `"lambda"`, `"var_obj_orth"`
and `"err_orth"` for `lambda_`, `var_obj_cov` and `err_cov`). `print(c)` reproduces the
displayed panel and tables.

## Examples side by side

```python
import mvgstudy as mvg

df = mvg.load_example("mvgstudyexampledata")

# mvgstudy (x1 x2 = p i h p#i p#h i#h p#i#h)
g = mvg.gstudy(df, "x1 x2 = p i h p#i p#h i#h p#i#h")

# mvdstudy, object(p) errortype(relative) facetnum(4 6)   [matrix rel = r(x1)]
# (raters h up to 4, items i up to 6)
rel = g.dstudy(object="p", errortype="relative", facetnum=[4, 6]).projections["x1"]

# mvdstudy, object(p) errortype(relative) facetnum(8) fix(i 6)
fixed = g.dstudy(object="p", errortype="relative", facetnum=[8], fix={"i": 6})
print(fixed.projections["x1"].shape)
```

```text
(8, 4)
```

The order of `facetnum` is the alphabetical order of the facets, with the object and any fixed
facets removed (here `h`, then `i`). The Stata help text of earlier versions describes the order
as the order of the equation; sizes for items and raters in the equation `p i h ...` therefore
have to be given as `[raters, items]` in both implementations.
