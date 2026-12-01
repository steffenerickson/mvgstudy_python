# mvgstudy

Multivariate generalizability theory in Python: G-studies (balanced and unbalanced,
crossed and nested designs, any number of outcomes), D-studies (relative and absolute error,
fixed facets, composite scores) with BCa bootstrap intervals, and projected
construct-relevant reliability for classifier-based measurement.

```
pip install git+https://github.com/steffenerickson/mvgstudy_python
```

Python 3.10 or later; depends on `numpy`, `scipy` and `pandas`.

## Example

```python
import mvgstudy as mvg

df = mvg.load_example("mvgstudyexampledata")        # 50 persons x 6 items x 4 raters, 2 outcomes
g = mvg.gstudy(df, "x1 x2 = p#i#h")                 # variance and covariance components
print(g.covcomps["p"].round(3))                     # person component, outcomes x outcomes

d = g.dstudy(object="p", errortype="relative", current=True)   # D-study at the observed sizes
print(d.projections["x1"].round(3))

gb = mvg.gstudy(df, "x1 x2 = p#i#h", bootstrap=True, reps=200, seed=42)   # BCa intervals
print(gb.boot_tables["p"].round(2))

c = mvg.gstudy(mvg.load_example("mvcrrexampledata"), "Ahat Jhat pihat = p l|p").crr(
    object="p", nfacet={"l": 4})                    # construct-relevant reliability
print(round(c.crr, 3))
```

`print(g)`, `print(d)` and `print(c)` show Stata-style tables of the results.

## What it does

| Function | Purpose |
|---|---|
| `mvg.gstudy(data, equation, ...)` | variance and covariance components for any crossed/nested design; balanced designs by the SSCP method of moments, unbalanced designs by the analogous TP-terms method (Henderson's Method 1; Brennan, 2001); rows with missing outcomes are excluded listwise (counted) or used pairwise (`missing="pairwise"`); optional bootstrap with BCa intervals |
| `g.dstudy(object=..., ...)` | projected generalizability (relative) or dependability (absolute) coefficients at observed or proposed facet sizes; fixed facets; composite scores; propagated bootstrap intervals |
| `g.crr(object=..., ...)` | projected construct-relevant reliability panel (CRR_zc, delta_beta, CRR, Jbar, Abar) for classifier measurement designs (Erickson & Wong, 2026) |
| `mvg.load_example(name)` | the three simulated example datasets |

Results are immutable objects; a D-study or CRR call never changes the G-study.

## Documentation

The Sphinx documentation (quickstart, G-study, D-study, construct-relevant reliability,
bootstrap, API reference, and a page for Stata users) is in `docs/`. Build it from a clone with

```
git clone https://github.com/steffenerickson/mvgstudy_python
cd mvgstudy_python
pip install -e ".[docs]"
sphinx-build -b html docs docs/_build/html
```

`help(mvg.gstudy)`, `help(mvg.dstudy)` and `help(mvg.crr)` show the same text.

This package ports the Stata package
[steffenerickson/mvgstudy](https://github.com/steffenerickson/mvgstudy) (version 1.6.0) and gives
the same results. If you know the Stata commands, see `docs/stata_mapping.md` for the mapping of
commands, options and stored results to the Python API.

## References

Brennan, R. L. (2001). *Generalizability theory*. Springer.

Erickson, S., & Wong, V. C. (2026). Reliable measurement of teachers' instructional practices
with LLM classifiers. Working paper, University of Virginia.

Li, G., Michaelides, M. P., & Haertel, E. (2023). Bootstrap confidence intervals for
generalizability theory variance components. *PLOS ONE*, 18(7), e0288069.

## License

MIT.
