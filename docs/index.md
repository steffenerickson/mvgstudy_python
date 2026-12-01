# mvgstudy

Multivariate generalizability theory in Python. `mvgstudy` estimates variance and
covariance components for multifaceted measurement designs, projects reliability for
alternative designs, and computes the construct-relevant reliability of classifier-based
measurements.

- **G-study** ({func}`mvgstudy.gstudy`): variance and covariance components for any
  combination of crossed and nested facets, univariate or multivariate outcomes, balanced
  or unbalanced designs, with missing outcomes excluded listwise (counted) or used pairwise
  (Brennan, 2001).
- **D-study** ({func}`mvgstudy.dstudy`): projected generalizability (relative error) and
  dependability (absolute error) coefficients at the observed or any proposed facet sizes,
  with fixed facets and composite scores.
- **Construct-relevant reliability** ({func}`mvgstudy.crr`): the reporting panel CRR_zc,
  delta_beta, CRR, Jbar, Abar for classifier measurement designs (Erickson & Wong, 2026).
- **Bootstrap**: cluster-level resampling with bias-corrected accelerated (BCa) confidence
  intervals for every component, and their propagation to D-study and CRR quantities
  (Li et al., 2023).

```
pip install git+https://github.com/steffenerickson/mvgstudy_python
```

Requires Python 3.10 or later; depends on `numpy`, `scipy` and `pandas`.

```python
import mvgstudy as mvg

df = mvg.load_example("mvgstudyexampledata")
g = mvg.gstudy(df, "x1 x2 = p#i#h")                     # G-study
d = g.dstudy(object="p", errortype="relative", current=True)   # D-study
print(d.projections["x1"].round(3))
```

```{toctree}
:maxdepth: 2
:caption: User guide

quickstart
gstudy
dstudy
mvcrr
bootstrap
```

```{toctree}
:maxdepth: 1
:caption: Reference

api
stata_mapping
```

## References

Brennan, R. L. (2001). *Generalizability theory*. Springer.
<https://doi.org/10.1007/978-1-4757-3456-0>

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. CRC Press.

Erickson, S., & Wong, V. C. (2026). Reliable measurement of teachers' instructional
practices with LLM classifiers. Working paper, University of Virginia.
<https://steffenerickson.github.io/chapters/ch2/>

Li, G., Michaelides, M. P., & Haertel, E. (2023). Bootstrap confidence intervals for
generalizability theory variance components. *PLOS ONE*, 18(7), e0288069.
