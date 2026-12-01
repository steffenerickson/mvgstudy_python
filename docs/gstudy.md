# G-study

{func}`mvgstudy.gstudy` estimates variance and covariance components for multifaceted
generalizability designs, following Brennan (2001). It supports any combination of crossed
and nested facets, univariate and multivariate outcomes, balanced and unbalanced designs,
and data with missing outcome values.

```python
import mvgstudy as mvg

df = mvg.load_example("mvgstudyexampledata")      # 50 persons x 6 items x 4 raters
g = mvg.gstudy(df, "x1 x2 = p#i#h")
```

## Input data

`data` is a `pandas.DataFrame` in long form: one row per observation, one column for each
facet named in the equation (numeric codes), one column per outcome. The facets
together must identify one row per cell of the design; duplicate cells, missing facet
values and missing columns raise {class}`mvgstudy.DesignError` before any estimation.

To estimate on a subset, filter the data frame first:

```python
g_h1 = mvg.gstudy(df[df["h"] == 1], "x1 x2 = p#i")   # persons x items, first rater only
print(g_h1.facet_levels)
```

```text
{'i': 6, 'p': 50}
```

## The equation

`"y1 y2 = termlist"`: the outcome columns, an equals sign with a space on each side, and
the effects of the design.

- Variables are treated as categorical facets.
- `a#b` is the crossing of facets `a` and `b`.
- `a|b` means `a` is nested within `b`.
- The last (longest) effect is the residual and must contain every facet.

### Termlist expansion

For fully crossed or purely nested designs only the residual term needs to be written; the
complete list of effects is derived. With a full multi-term list, nothing is changed.

Fully crossed (the residual contains `#` only): all 2^n - 1 non-empty subsets of the n
facets.

| Shorthand | Expands to |
|---|---|
| `p#i` | `p i p#i` |
| `p#i#h` | `p i h p#i p#h i#h p#i#h` |

Purely nested (a single facet before `|`): the nesting suffix is expanded recursively, then
the nested-facet term is appended.

| Shorthand | Expands to |
|---|---|
| `p\|i` | `i p\|i` |
| `p\|i\|h` | `h i\|h p\|i\|h` |
| `p\|i#h` | `i h i#h p\|i#h` |

When `#` appears before the first `|` (for example `p#i|h`) the shorthand is ambiguous: the
same string could stand for at least two different designs. {func}`mvgstudy.gstudy` raises
`ValueError` and asks for the full list of effects.

### Effect names

Results are keyed by effect. Effects written out in the equation keep their spelling
(`"p#i"`, `"i|p"`); effects generated from a residual-only equation (`"x1 = p#i"`) have the
facets of a crossed effect in alphabetical order (`"i#p"`). `g.effects` lists the names in
the order used everywhere (result tables, `g.P`, `g.df`), as Stata's `r(effects)`.

```python
g2 = mvg.gstudy(df[df["h"] == 1], "x1 = p#i")
print(g2.effects)
```

```text
['p', 'i', 'i#p']
```

## Designs

The following designs of Brennan (2001, App. B) are covered by the package tests. The last
effect in each list is the residual.

| Design | Effects |
|---|---|
| p x i | `p i p#i` |
| i:p | `p i\|p` |
| p x i x h | `p i h p#i p#h i#h p#i#h` |
| p x (i:h) | `p h i\|h p#h p#i\|h` |
| (i:p) x h | `p h i\|p p#h h#i\|p` |
| i:(p x h) | `p h p#h i\|p#h` |
| (i x h):p | `p i\|p h\|p h#i\|p` |
| i:h:p | `p h\|p i\|h\|p` |

Nested child levels may be coded 1 to n within each parent, or be unique across the whole
data set; the results do not depend on the coding. For a nested facet with unequal numbers of
children, D-studies at the observed sizes use the largest number per parent (see
{doc}`dstudy`).

```python
nested = mvg.gstudy(df[df["h"] == 1], "x1 x2 = i|p")    # items nested in persons
print(nested.effects, nested.balanced)
print(nested.covcomps["i|p"].round(3))
```

```text
['p', 'i|p'] True
       x1     x2
x1  2.533  0.961
x2  0.961  2.110
```

## Estimation methods

**Balanced designs.** Every cell has the same number of observations. The components come
from the method of moments applied to the sums of squares and cross-products (SSCP) of a
multivariate analysis of variance (Brennan, 2001, Ch. 9). The coefficients that relate the
expected mean cross-products to the components are returned as `g.P`.

**Unbalanced designs.** When cell sizes differ, the analogous TP-terms method (Henderson's
Method 1; Brennan, 2001, Sec. 11.1.2) is used automatically; no action is needed. For each
effect the TP term is the count-weighted sum of squares and cross-products of its cell means
about the grand mean. A coefficient matrix K is built from the cell counts, and the linear
system that relates the expected TP terms to the components is solved directly. No
harmonic-mean approximation is made. The estimator is unbiased and consistent, with higher
sampling variance than in a balanced design. The estimates are invariant to adding a
constant to an outcome, and they equal the balanced-design estimates when the design happens
to be balanced.

Version 0.1.0 used cross-product (CP) terms (Brennan, 2001, Sec. 11.1.3) here. Both are
unbiased; in simulations the TP terms were never meaningfully less precise and reduced the
standard deviation of interaction and residual components by up to 65%, so estimates for
unbalanced data differ from those of 0.1.0. Balanced results are unchanged.

```python
import numpy as np

unbalanced = df.drop(df.sample(120, random_state=3).index)      # about 10% of rows removed
gu = mvg.gstudy(unbalanced, "x1 x2 = p#i#h")
print(gu.balanced, gu.cp_solved)
print(gu.covcomps["p"].round(3))

shifted = unbalanced.assign(x1=unbalanced["x1"] + 100)           # a constant shift
gs = mvg.gstudy(shifted, "x1 x2 = p#i#h")
print(np.allclose(gu.covcomps["p"], gs.covcomps["p"]))
```

```text
False True
       x1     x2
x1  1.436  0.490
x2  0.490  0.685
True
```

**Rank-deficient systems.** With extreme imbalance or sparse cells, K can be rank-deficient.
The harmonic-mean approximation is then used, a `RuntimeWarning` is issued, `g.cp_solved` is
`False`, and an effect whose degrees of freedom are not positive is reported as missing
rather than as a spurious number. Such results may be biased relative to the exact solution.

**Negative components.** Estimates of near-zero components can be negative, especially in
unbalanced designs. They are reported as estimated, and a note says so (Brennan, 2001,
Ch. 3).

## Missing outcome values

By default (`missing="listwise"`) a row with a missing value in any outcome is excluded
before anything else is computed, so facet levels, balance and degrees of freedom refer to
the rows that remain. Nothing is dropped silently: `g.n_dropped` counts the excluded rows,
the printed result says so, and a facet level left without rows is not counted.

```python
holes = df.copy()
holes.loc[[3, 10], "x1"] = float("nan")
gm = mvg.gstudy(holes, "x1 x2 = p#i#h")
print(gm.n_obs, gm.n_dropped, gm.balanced)
```

```text
1198 2 False
```

Dropping rows from a balanced grid makes the design unbalanced, so the TP-terms method is
used.

With `missing="pairwise"` only rows on which every outcome is missing are excluded. Each
variance is estimated from the rows where its outcome is observed, and each covariance from
the rows of its two outcomes. Outcomes observed on exactly the same rows are estimated
together as above (balance is decided for each such group). The covariance of two outcomes
observed on different rows uses cross-pattern CP terms (Brennan, 2001, Sec. 11.1.3): for
each effect, over the cells observed for both outcomes, the products of the two outcomes'
cell means about their means. If that system is rank-deficient, the listwise estimator on the
rows where both outcomes are observed is used; if the two outcomes are never observed on the
same row, an error is raised. When outcomes are missing independently, pairwise estimation
uses much more of the data than listwise deletion.

```python
gp = mvg.gstudy(holes, "x1 x2 = p#i#h", missing="pairwise")
print(gp.n_obs, gp.method)
print(gp.pair_method)
print(gp.n_pair)
```

```text
1200 pairwise
     x1   x2
x1  1.0  2.0
x2  2.0  0.0
        x1      x2
x1  1198.0  1198.0
x2  1198.0  1200.0
```

`g.pair_method` records the method of every element: 0 SSCP (balanced), 1 TP terms,
2 cross-pattern CP terms, 3 the listwise estimator on the jointly observed rows (fallback),
4 the harmonic-mean approximation. `g.n_pair` gives the rows behind each element. Component
matrices assembled element by element need not be positive semidefinite; `g.npsd` counts
those that are not, and a note says so. `g.df`, `g.P` and `g.facet_levels` describe all
rows with at least one outcome; `g.df_outcome` gives each outcome's degrees of freedom. On
complete data, or when all outcomes are observed on the same rows, the two rules give the
same result.

## The result

`mvgstudy.gstudy` returns an immutable {class}`mvgstudy.GStudyResult`.

| Attribute | Content |
|---|---|
| `covcomps[effect]` | covariance-component matrix, outcomes x outcomes, one per effect |
| `variances()` | all variance components (diagonals), effects x outcomes |
| `P` | coefficient matrix of the balanced (SSCP) path, effects x effects |
| `df` | degrees of freedom of each effect |
| `outcomes`, `effects`, `facets` | names; `facets` is sorted alphabetically |
| `facet_levels` | number of levels of each facet in the data used |
| `balanced`, `cp_solved` | design and method flags |
| `missing`, `method` | missing-data rule; `"anova"`, `"TP"`, `"harmonic"` or `"pairwise"` |
| `pair_method`, `n_pair` | method code and number of rows of each element, outcomes x outcomes |
| `npsd` | number of component matrices that are not positive semidefinite |
| `df_outcome` | with `missing="pairwise"`: degrees of freedom on each outcome's rows |
| `n_obs`, `n_dropped` | rows used, rows excluded for a missing outcome |
| `notes` | notes produced during estimation |
| `boot_tables[effect]` | with `bootstrap=True`: BCa summary of each effect, see {doc}`bootstrap` |

`print(g)` lays out the component matrices of all effects, notes, and the bootstrap tables.
Follow-up analyses are methods of the result: `g.dstudy(...)` and `g.crr(...)`. They return
new objects and never change `g`, so any number of D-studies can be run from one G-study.

## Known limitations

- With extreme imbalance or very sparse cells K may be rank-deficient (see above).
- Replicated observations within a cell (several rows with the same facet levels) are not
  accepted; aggregate them first, or add a facet that identifies them.
- A facet that does not appear in the equation cannot be ignored if it makes rows
  non-unique: average over it or condition on it first.

## References

Brennan, R. L. (2001). *Generalizability theory*. Springer.
<https://doi.org/10.1007/978-1-4757-3456-0>
