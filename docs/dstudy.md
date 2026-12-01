# D-study

{func}`mvgstudy.dstudy` (also `g.dstudy(...)`) projects reliability coefficients under a
proposed measurement design, using the variance and covariance components of a G-study. It
returns the generalizability coefficient (relative error) or dependability coefficient
(absolute error), together with the error and universe-score variances (Brennan, 2001,
Ch. 3 and 4).

```python
import mvgstudy as mvg

df = mvg.load_example("mvgstudyexampledata")
g = mvg.gstudy(df, "x1 x2 = p#i#h")
```

The G-study result is not changed by a D-study, so any number of D-studies can be run from
it (relative then absolute, several sweeps, with and without fixed facets).

The equation passed to {func}`mvgstudy.gstudy` must contain the interaction or residual
term of the design (`p#i`, not only `p i`); the G-study enforces this, and the error
variances of the D-study depend on it.

## Arguments

| Argument | Meaning |
|---|---|
| `object` | the object of measurement: the facet whose variance is the numerator of the coefficient (required) |
| `errortype` | `"relative"` (default) or `"absolute"` |
| `current` | project at the observed G-study sample sizes |
| `facetnum` | project over all sizes 1 to n of each non-object facet |
| `weights` | one weight per outcome: adds a composite projection |
| `fix` | `{facet: n}`: treat facets as fixed |
| `bootstrap`, `ci_level` | propagate the G-study bootstrap, see {doc}`bootstrap` |

Exactly one of `current` and `facetnum` is required.

### Relative and absolute error

With `errortype="relative"`, error is made of the components of effects that involve the
object (each divided by the number of conditions it is averaged over), and the coefficient is
the generalizability coefficient E rho^2. With `errortype="absolute"`, every component other
than the object's own contributes to error, and the coefficient is the dependability
coefficient Phi.

```python
rel = g.dstudy(object="p", errortype="relative", current=True)
ab = g.dstudy(object="p", errortype="absolute", current=True)
print(rel.projections["x2"].round(3))
print(ab.projections["x2"].round(3))
```

```text
     h    i  Error   True   Rel.
0  4.0  6.0  0.154  0.709  0.822
     h    i  Error   True   Rel.
0  4.0  6.0  0.306  0.709  0.699
```

## Projection tables

`d.projections[name]` is a data frame with one column per projected facet (its number of
conditions), followed by

- `Error`: the error variance (delta for relative error, Delta for absolute error);
- `True`: the universe-score variance;
- `Rel.`: the coefficient, `True / (True + Error)`.

`name` is each outcome; with `weights` there is also `"composite"`. Rows are design points.
Only facets that enter the error variance get a column.

### Current mode

`current=True` uses the observed sample sizes as the single design point; there is one row
per outcome. After `gstudy(..., missing="pairwise")` these are the levels of all rows with at
least one outcome observed.

For a nested facet with unequal numbers of levels per parent, `current` uses the *largest*
number of levels per parent. With tasks containing 4, 5 and 7 items, it reports E rho^2 as
if every task had 7 items. To project at the mean observed number of items, use sweep mode
and pass the mean explicitly.

### Sweep mode

`facetnum` gives, for each facet other than the object (and other than fixed facets), the
largest number of conditions to project; the table has one row for every combination of sizes
from 1 to that number. The order of `facetnum` is the alphabetical order of the facets with
the object and the fixed facets removed. For the example data the facets are `h`, `i`, `p`;
with object `p`, `facetnum=[4, 6]` projects raters 1 to 4 and items 1 to 6, 24 rows. A single
value (`facetnum=[4]`) is used for every facet.

```python
sweep = g.dstudy(object="p", errortype="relative", facetnum=[4, 6]).projections["x1"]
print(sweep.shape)
print(sweep.query("h == 4 and i == 6").round(3))
```

```text
(24, 5)
      h    i  Error   True   Rel.
23  4.0  6.0  0.132  1.408  0.914
```

## Composite scores

`weights` is a sequence with one weight per outcome, in outcome order. The result then has a
single `"composite"` table for the weighted composite (as in Stata, no per-outcome tables;
run a second D-study without `weights` for those). It is not applicable to a single outcome.

```python
comp = g.dstudy(object="p", current=True, weights=[0.6, 0.4])
print(sorted(comp.projections))
print(comp.projections["composite"].round(3))
```

```text
['composite']
     h    i  Error   True   Rel.
0  4.0  6.0  0.092  0.845  0.901
```

## Fixed facets

When a researcher commits to a specific set of items (for example a fixed test form), the
items are not sampled from a universe. `fix={"i": 6}` implements the fixed-facet D-study of
Brennan (2001, Ch. 4): a fixed facet's components augment the remaining effects instead of
contributing to error. Several facets can be fixed: `fix={"i": 5, "h": 3}`.

**Augmentation rule.** For every effect that contains fixed facets:

1. the divisor is the product of the fixed sizes of the fixed facets it contains;
2. the target effect is the effect with the fixed-facet terms removed;
3. if the target is empty (the effect consists only of fixed facets), the component is
   discarded as a constant that is the same for all objects;
4. otherwise the component divided by the divisor is added to the target effect, and the
   original effect leaves the design.

For a p x i x h design with object `p` and items fixed at n_i levels:

| Absorbed effect | Contributes to | Amount |
|---|---|---|
| `i` | discarded | fixed constant |
| `p#i` | `p` (universe score) | sigma^2_pi / n_i |
| `i#h` | `h` | sigma^2_ih / n_i |
| `p#i#h` | `p#h` | sigma^2_pih / n_i |

The active design becomes p x h, and

- sigma^2(tau) = sigma^2_p + sigma^2_pi / n_i,
- sigma^2(delta) = (sigma^2_ph + sigma^2_pih / n_i) / n_h,
- E rho^2 = sigma^2(tau) / (sigma^2(tau) + sigma^2(delta)).

Fixing a facet never lowers E rho^2 relative to treating it as random at the same sizes,
because its sampling variance leaves the error term. `facetnum` then sweeps only the
remaining random facets. A nested effect that contains a fixed facet is removed without
augmentation, and a note on `d.notes` says so.

```python
fixed = g.dstudy(object="p", errortype="relative", facetnum=[8], fix={"i": 6})
print(fixed.projections["x1"].round(3).iloc[[0, 3, 7]])
```

```text
     h  Error   True   Rel.
0  1.0  0.296  1.466  0.832
3  4.0  0.074  1.466  0.952
7  8.0  0.037  1.466  0.975
```

The row with 4 raters (E rho^2 = 0.952) compares with the fully random design at the same
sizes, 4 raters and 6 items, as follows:

```python
rand = g.dstudy(object="p", errortype="relative", facetnum=[4, 6]).projections["x1"]
print(rand.query("h == 4 and i == 6").round(3))
```

```text
      h    i  Error   True   Rel.
23  4.0  6.0  0.132  1.408  0.914
```

Fixing items raises E rho^2 from 0.914 to 0.952.

## Bootstrap

With a bootstrapped G-study, `bootstrap=True` replays every stored replicate through the
D-study and returns BCa intervals for the error variance, the universe-score variance and the
coefficient in `d.boot_tables[name]`. See {doc}`bootstrap` for the details, including the
truncation of negative components inside replicates. With `weights`, `d.boot_tables`
contains the table of the composite only (key `"composite"`).

```python
gb = mvg.gstudy(df, "x1 x2 = p#i#h", bootstrap=True, reps=200, seed=42)
db = gb.dstudy(object="p", errortype="absolute", current=True, bootstrap=True, ci_level=90)
print(db.boot_tables["x1"].round(2))
```

```text
           estimate    se  ci_lo  ci_hi
var_Delta      0.37  0.02   0.35   0.41
var_tau        1.41  0.25   1.04   1.90
phi            0.79  0.03   0.73   0.83
```

## The result

{class}`mvgstudy.DStudyResult` holds `projections`, `object`, `errortype`, `mode`
(`"current"` or `"sweep"`), `fix`, `weights`, `boot_tables`, `ci_level` and `notes`.
`print(d)` shows the projection tables and the bootstrap summaries.

## References

Brennan, R. L. (2001). *Generalizability theory*. Springer.
<https://doi.org/10.1007/978-1-4757-3456-0>
