# Bootstrap intervals

`gstudy(..., bootstrap=True)` adds bootstrap standard errors and bias-corrected accelerated
(BCa) confidence intervals for every variance and covariance component. The replicates are
kept on the result, so `dstudy(..., bootstrap=True)` and `crr(..., bootstrap=True)` can
propagate them to D-study and CRR quantities without further resampling. Bootstrapping is
strictly opt-in: without it the result carries no bootstrap quantities.

```python
import mvgstudy as mvg

df = mvg.load_example("mvgstudyexampledata")
g = mvg.gstudy(df, "x1 x2 = p#i#h", bootstrap=True, reps=200, seed=42, ci_level=95)
print(g.boot_tables["p"].round(2))
```

```text
       estimate    se  ci_lo  ci_hi
x1_x1      1.41  0.25   1.00   2.04
x1_x2      0.47  0.19   0.14   0.89
x2_x1      0.47  0.19   0.14   0.89
x2_x2      0.71  0.17   0.44   1.09
```

## Options

| Argument | Meaning |
|---|---|
| `bootstrap` | switch the bootstrap on |
| `reps` | number of replications; default 1000. 200 to 500 are enough for standard errors; 1000 or more are recommended for stable interval endpoints |
| `ci_level` | confidence level of the BCa intervals, in percent; default 95; strictly between 1 and 99 |
| `seed` | seed of the random number generator; same seed, same result. Without it results vary from run to run |
| `bootunit` | facet or facets to resample; default the first facet of the first (shortest) effect, by convention the object of measurement |

The settings used are stored on the result: `g.reps`, `g.ci_level`, `g.bootunit`, `g.seed`.

## Output

`g.boot_tables[effect]` (or `g.bootstrap_table(effect)`) is a data frame with one row per
pair of outcomes and columns `estimate`, `se`, `ci_lo`, `ci_hi`. Rows are named `v_w` for
every pair of outcomes, so a two-outcome design has four rows (`x1_x1`, `x1_x2`, `x2_x1`,
`x2_x2`); the diagonal rows are the variance components, the off-diagonals the covariances.
Tables are keyed by effect name (`"i#p"`, `"i|p"`).

`print(g)` shows a "Bootstrap Summary" table for each effect after the component matrices.

## Cluster-level resampling

For each replicate, the levels of each `bootunit` facet are sampled with replacement. All rows
that belong to a sampled level are selected, and the level labels are re-indexed
sequentially. For balanced designs this preserves the cell structure, so the fast SSCP method
is used for every replicate. For unbalanced designs the TP-terms method is used. Each
replicate is estimated with the G-study's `missing` rule. A replicate that needs a fallback
estimator the original estimate did not (a rank-deficient system), or that cannot be
estimated at all (for example, under `missing="pairwise"`, when an outcome is absent from
it), is skipped; their number is reported in `g.notes`. An element that is not estimable in
the original data is reported as missing in the bootstrap tables.

### The resampling unit

The choice of unit follows the taxonomy of Li et al. (2023). Several facets are resampled
simultaneously over the Cartesian product of their levels. For a p x i design:

| `bootunit` | Resamples | Keeps fixed |
|---|---|---|
| `"p"` | persons | items, residual |
| `"i"` | items | persons, residual |
| `["p", "i"]` | persons and items | residual |
| `["p", "i", "h"]` (p x i x h) | all three facets | none |

```python
g_pi = mvg.gstudy(df, "x1 x2 = p#i#h", bootstrap=True, reps=100, seed=1, bootunit=["p", "i"])
print(g_pi.bootunit)
```

```text
['p', 'i']
```

### Nested facets

When a single `bootunit` facet is nested in other facets (for example `i` in `"p i|p"`),
child levels are resampled independently within each combination of parent levels (a
within-group cluster bootstrap), and a note records it.

```python
d1 = df[df["h"] == 1]
g_n = mvg.gstudy(d1, "x1 = p i|p", bootstrap=True, reps=100, seed=1, bootunit="i")
print(g_n.notes)
```

```text
('i is nested within p; using within-group cluster bootstrap.',)
```

## BCa intervals

Intervals are bias-corrected accelerated (BCa) intervals (Efron & Tibshirani, 1993, Ch. 14).
The bias-correction term z0 is the normal quantile of the proportion of bootstrap replicates
below the point estimate, counting replicates equal to it as half. The acceleration term is
estimated from a leave-one-cluster-out jackknife over the resampled units. BCa intervals are
preferred to percentile intervals because they correct for bias and skewness, which are
common for near-zero variance component estimates.

### Jackknife size warning

If the jackknife has fewer than 10 leave-out units, for example `bootunit="h"` in a design
with 4 raters, a `RuntimeWarning` says the acceleration estimates are unreliable, and the
message is added to `g.notes`. When the units are lessons indexed by a few values, this almost
always means the nesting direction in the equation is reversed: `a|b` means `a` is nested
*within* `b`, so lessons within persons is `l|p`, not `p|l`.

## Propagation to the D-study

`g.dstudy(..., bootstrap=True)` replays each stored replicate through the D-study projection
and computes BCa intervals for three quantities:

1. the error variance: `var_delta` (relative) or `var_Delta` (absolute);
2. the universe-score variance `var_tau`;
3. the coefficient: `erho2` (relative) or `phi` (absolute).

The acceleration comes from the jackknife samples stored by the G-study; no resampling is
done at the D-study stage. `ci_level` is independent of the level used in the G-study.

```python
d = g.dstudy(object="p", current=True, bootstrap=True, ci_level=90)
print(d.boot_tables["x1"].round(2))
```

```text
           estimate    se  ci_lo  ci_hi
var_delta      0.13  0.01   0.12   0.15
var_tau        1.41  0.25   1.04   1.90
erho2          0.91  0.02   0.88   0.94
```

In current mode each table has three rows. In sweep mode the three quantities repeat for each
projected design: `r1_var_delta`, `r1_var_tau`, `r1_erho2`, `r2_var_delta`, and so on, where
`r1` is the first row of the projection table.

```python
d_sweep = g.dstudy(object="p", facetnum=[2, 2], bootstrap=True)
print(list(d_sweep.boot_tables["x1"].index)[:3], len(d_sweep.boot_tables["x1"]))
```

```text
['r1_var_delta', 'r1_var_tau', 'r1_erho2'] 12
```

### Truncation of negative components

Inside each bootstrap and jackknife replicate, negative variance components (error or object
of measurement) are truncated at zero before the D-study ratios are formed, so the replicate
coefficients stay within [0, 1]. Point estimates are never truncated. When any truncation
occurs, a note on `d.notes` gives the total number of truncated components across replicates.
A large count relative to the number of replicates signals a weakly identified design; check
the nesting direction of the equation and the jackknife-size warning above.

With `fix`, the same fixed-facet augmentation is applied to each replicate's components.

## Propagation to CRR

`g.crr(..., bootstrap=True)` passes the stored replicates, both the covariance-component
matrices and the per-replicate outcome means, through the same computation as the point
estimate, and returns BCa intervals for the whole panel in `c.table`. See {doc}`mvcrr`.

## Run time

The run time grows with `reps` and with the number of clusters in the resampled facet, because
the jackknife has one leave-out unit per cluster. Use a few hundred replications while
exploring and increase `reps` for the reported analysis.

## References

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. CRC Press.

Li, G., Michaelides, M. P., & Haertel, E. (2023). Bootstrap confidence intervals for
generalizability theory variance components. *PLOS ONE*, 18(7), e0288069.
