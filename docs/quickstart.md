# Quickstart

A multivariate G-study, a D-study from it, and construct-relevant reliability, in five
steps. Every code block on this page runs as written.

## 1. Load data

The package ships three simulated example datasets. `mvgstudyexampledata` has 50 persons
(`p`), 6 items (`i`) and 4 raters (`h`), measured on two outcomes (`x1`, `x2`) in a fully
crossed p x i x h design: 1,200 rows, one per cell.

```python
import mvgstudy as mvg

df = mvg.load_example("mvgstudyexampledata")
print(df.head(3))
```

```text
   p  i  h        x1        x2
0  1  1  1 -0.941122 -0.324735
1  1  1  2  1.403139 -0.439450
2  1  1  3  0.982190  0.475424
```

The data are in *long* form: one row per observation, one column per facet, one column per
outcome.

## 2. Estimate the components

```python
g = mvg.gstudy(df, "x1 x2 = p#i#h")
print(g.balanced)
print(g.effects)
print(g.covcomps["p"].round(3))
```

```text
True
['p', 'i', 'h', 'i#p', 'h#p', 'h#i', 'h#i#p']
       x1     x2
x1  1.408  0.467
x2  0.467  0.709
```

The equation is `outcomes = effects`. For a fully crossed design only the highest-order
term is needed: `p#i#h` stands for `p i h p#i p#h i#h p#i#h`. Crossed effects are stored
with their facets in alphabetical order, so `p#i` is `g.covcomps["i#p"]`. The diagonal of
each matrix holds variance components, the off-diagonals covariance components.

`print(g)` shows every component matrix:

```python
text = str(g)
print(text.splitlines()[0])
```

```text
Multivariate G-study: balanced design (SSCP method of moments)
```

```text
  outcomes:      x1 x2
  effects:       p i h i#p h#p h#i h#i#p
  facet levels:  h=4, i=6, p=50
  observations:  1200

p Component
----+--------------------
    |        x1        x2
----+--------------------
x1  |  1.408487  0.467254
x2  |  0.467254  0.708873
----+--------------------
...
```

For a single outcome write one name before the equals sign, and `g.variances()` gives all
variance components in one table:

```python
g1 = mvg.gstudy(df, "x1 = p#i#h")
print(g1.variances().round(3))
```

```text
          x1
p      1.408
i      1.029
h      0.276
i#p    0.348
h#p    0.199
h#i    0.062
h#i#p  0.580
```

## 3. Project reliability (D-study)

```python
d = g.dstudy(object="p", errortype="relative", current=True)
print(d)
```

```text
D-study: object p, relative error (generalizability coefficient, E rho^2)
  design points: observed sample sizes
  columns: facet sample sizes, Error (error variance), True (universe-score variance), Rel. (coefficient)

x1
-----+----------------------------------
row  |  h  i     Error      True    Rel.
-----+----------------------------------
1    |  4  6  0.131863  1.408487  0.9144
-----+----------------------------------

x2
-----+----------------------------------
row  |  h  i     Error      True    Rel.
-----+----------------------------------
1    |  4  6  0.153984  0.708873  0.8215
-----+----------------------------------
```

`Rel.` is the generalizability coefficient E rho^2 (with `errortype="absolute"` it is the
dependability coefficient Phi). To see how reliability grows with the number of items and
raters, sweep (`facetnum` gives the largest size of each facet other than the object, in alphabetical facet order: raters `h` up to 4, items `i` up to 6):

```python
d = g.dstudy(object="p", errortype="relative", facetnum=[4, 6])
sweep = d.projections["x1"]
print(sweep.shape)
print(sweep.query("h == 2 and i == 6").round(3))
```

```text
(24, 5)
      h    i  Error   True   Rel.
11  2.0  6.0  0.206  1.408  0.873
```

## 4. Add bootstrap intervals

```python
gb = mvg.gstudy(df, "x1 x2 = p#i#h", bootstrap=True, reps=200, seed=42)
print(gb.boot_tables["p"].round(2))
db = gb.dstudy(object="p", current=True, bootstrap=True)
print(db.boot_tables["x1"].round(2))
```

```text
       estimate    se  ci_lo  ci_hi
x1_x1      1.41  0.25   1.00   2.04
x1_x2      0.47  0.19   0.14   0.89
x2_x1      0.47  0.19   0.14   0.89
x2_x2      0.71  0.17   0.44   1.09
           estimate    se  ci_lo  ci_hi
var_delta      0.13  0.01   0.11   0.16
var_tau        1.41  0.25   1.00   2.04
erho2          0.91  0.02   0.87   0.94
```

The intervals are BCa intervals; see {doc}`bootstrap`.

## 5. Construct-relevant reliability

For classifier-based measurements, a G-study of the cell-level intercept, separation and
prevalence estimates feeds {func}`mvgstudy.crr`:

```python
cdf = mvg.load_example("mvcrrexampledata")
gc = mvg.gstudy(cdf, "Ahat Jhat pihat = p l|p")
c = gc.crr(object="p", nfacet={"l": 4})
print(round(c.crr, 3), round(c.crr_zc, 3))
```

```text
0.238 0.262
```

See {doc}`mvcrr` for the five-member reporting panel.

## What to read next

- {doc}`gstudy` for the equation syntax, design types and results.
- {doc}`dstudy` for relative and absolute error, composites and fixed facets.
- {doc}`mvcrr` for the CRR panel and its interpretation.
- {doc}`bootstrap` for the resampling unit, BCa intervals and their propagation.
