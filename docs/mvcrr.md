# Construct-relevant reliability

{func}`mvgstudy.crr` (also `g.crr(...)`) computes the *projected construct-relevant
reliability* of a measurement in which an automated classifier scores each cell of a design
(for example each lesson of each teacher). It follows Erickson and Wong (2026).

```python
import mvgstudy as mvg

df = mvg.load_example("mvcrrexampledata")      # 1,000 persons x 20 lessons
g = mvg.gstudy(df, "Ahat Jhat pihat = p l|p")
c = g.crr(object="p", nfacet={"l": 4})
```

## What it needs

A G-study with *exactly three outcomes* on any crossed or nested design whose object of
measurement is a main effect, for example

- `"Ahat Jhat pihat = p l|p"` (lessons nested in persons),
- `"Ahat Jhat pihat = p l r p#l p#r l#r p#l#r"` (persons x lessons x raters),
- `"Ahat Jhat pihat = p"` (single-replication mode, below).

For each cell, `Ahat` is the estimated negative-class (false-positive) intercept, `Jhat` the
estimated class separation and `pihat` the estimated prevalence, computed upstream from
gold-labelled utterances. By default the first, second and third outcome play these roles;
`avar=`, `jvar=` and `pvar=` name them explicitly.

## The quantity

CRR is the product

> CRR = lambda x Erho2_DCF:O

of lambda, the share of the object's observed score variance that is driven by true
prevalence, and the generalizability coefficient under differential classifier functioning
(DCF) at every effect of the design, evaluated at the D-study sizes you give.

The observed cell score is q = A + J pi. Every effect e carries a 3 x 3 covariance-component
matrix Sigma_e over (A, J, pi), estimated by the G-study. The variance of q at effect e is

> V(e) = w' Sigma_e w + S(e),  w = (1, mu_pi, Jbar)',

where S(e) is the second-order term that collects products of a J component and a pi
component whose facets combine to e. The object effect O supplies the signal and the lambda
penalty. Every other effect that contains the object supplies error V(e)/d(e), where d(e) is
the product of the D-study sizes of the random facets in e; the realization variance
sigma^2_eps is divided by the product of all random non-object facet sizes. Then

> lambda = num_pi / V(O),  Erho2_DCF:O = V(O) / (V(O) + sum_e V(e)/d(e) + sigma^2_eps/d(eps)).

Two definitions of the signal num_pi are reported side by side:

- the **zero-covariance** definition num_pi = Jbar^2 sigma^2_pi, which ignores the
  off-diagonals of every Sigma_e (`crr_zc`, `lambda_zc`, `erho2`);
- the **covariance-inclusive** definition num_pi = beta^2 sigma^2_pi, with
  beta = Jbar + (sigma_api + mu_pi sigma_jpi) / sigma^2_pi taken from the object-level
  covariances (the orthogonal, or regression, decomposition). Under it
  lambda = corr(tau, pi)^2 exactly, and CRR is the projected squared correlation of the
  D-study score with true prevalence. This is the estimand and is simply called `crr`.

## D-study sizes

`nfacet` gives the size of every random non-object facet as a dict, for example
`{"l": 4}` or `{"l": 4, "r": 2}`; `current=True` uses the observed number of levels instead.
Exactly one of the two is required, unless every non-object facet is fixed.

```python
c4 = g.crr(object="p", nfacet={"l": 4})
c_now = g.crr(object="p", current=True)
print(c4.nfacet, c_now.nfacet)
print(round(c4.crr, 3), round(c_now.crr, 3))
```

```text
{'l': 4.0} {'l': 20.0}
0.238 0.271
```

## The reporting panel

No single coefficient is reliable on its own, so the result always carries a five-member
panel, shown in this reading order: rank, check, estimate, companions.

| Member | Attribute | Role |
|---|---|---|
| CRR_zc | `c.crr_zc` | **Ranking statistic**: zero-covariance. Magnitude-aware (its signal is Jbar^2 sigma^2_pi, so a classifier with no separation cannot pass), stable at small samples, exact when delta_beta is zero; otherwise computed under a stated no-saturation assumption, an upper-bound-flavoured screen. |
| delta_beta | `c.dbeta` | **Assumption check**: beta - Jbar, signed, in Jbar units. Near zero: the two definitions coincide and CRR_zc is exact. Negative (saturation, for example a classifier that separates worse at high prevalence): CRR_zc is optimistic. Positive: lambda borrows population-specific alignment that will not transport. Unbiased but noisy at small samples: a sign pattern across configurations is informative, a single value is not. |
| CRR | `c.crr` | **Point estimate** of the estimand, covariance-inclusive. Nearly unbiased at realistic signal, biased upward only where the true value is near zero. Unsafe as a ranking statistic alone: large anti-tracking DCF can shrink V(O) toward zero and push a near-useless classifier's corr(tau, pi)^2 high. |
| Jbar | `c.Jbar` | **Separation companion**. A floor on Jbar guards the correlation-type members against that cancellation pathology. |
| Abar | `c.Abar` | **Intercept companion**: required reading whenever absolute prevalence, rather than relative standing, is the reported quantity (Abar cancels from every ratio but biases absolute prevalence directly). |

```python
print([round(float(v), 3) for v in (c4.crr_zc, c4.dbeta, c4.crr, c4.Jbar, c4.Abar)])
```

```text
[0.262, -0.034, 0.238, 0.552, 0.151]
```

**Selection guidance.** Rank on CRR_zc against the floor set by your use, require the Jbar
floor, inspect delta_beta for the survivors (a large negative value flags a configuration
as failing the assumption its CRR_zc rests on), and require that CRR also clear the floor for
the selected set. Among configurations with similar CRR_zc, prefer the one with delta_beta
closest to zero: it is the better instrument, the one whose reported reliability means what
it says in any population, not only in the validation sample.

Companions are also stored: `lambda_` (corr(tau, pi)^2; `lambda` is a Python keyword, so the
attribute carries an underscore and the entry of `c.values` is `"lambda"`), `lambda_zc`,
`beta`, `erho2` and `erho2_cov` (the two Erho2_DCF:O values), `mupi`, and the per-effect
tables `components`, `covcomps` and `errors`. Aliases for the covariance-inclusive totals:
`var_obj_cov` and `err_cov`.

`print(c)` shows the panel and these tables:

```text
Projected Construct-Relevant Reliability (DCF at every effect containing p)

------------------------------------------------------------------------
  CRR_zc  (ranking statistic; zero-covariance)  =    0.2616
  delta_beta (alignment check; beta - J-bar)    =   -0.0338
  CRR     (covariance-inclusive)                =    0.2383
  J-bar   (mean class separation)               =    0.5518
  A-bar   (mean false-positive intercept)       =    0.1507
------------------------------------------------------------------------
  lambda_zc                                     =    0.3057
  ...
```

## Which effects enter, and how

`Ahat` and `Jhat` are classifier-functioning parameters by construction, so all of their
variance at every effect is DCF. Where it enters is determined by the design and by two things
you specify:

- `object`: A and J components at the object effect (after `fix` augmentation) enter the
  lambda penalty: contamination that no further sampling averages away.
- the random or fixed status of every other facet (`nfacet` versus `fix`): A and J components
  at random generalization effects enter the error term, divided by that effect's D-study
  divisor, and shrink as sampling increases.

Following the relative-error convention of {func}`mvgstudy.dstudy`, only effects that contain
the object facet contribute error; main effects and interactions of the other facets alone
shift every object equally and do not affect relative standing. Their components still matter
through the second-order terms: the product of a J component at effect e1 and a pi component
at effect e2 varies over the union of their facets and is assigned to that union effect. The
design's effects must therefore be a complete decomposition (every union of two effects is
itself an effect); otherwise {func}`mvgstudy.crr` raises `ValueError`.

## fix() and the penalty

The lambda penalty and the facet-error term both lower CRR, but differently: the penalty
caps lambda permanently, while facet error is divided by the D-study sizes and washes out as
sampling grows. The partition between them is not a per-effect switch; it follows from the
universe of generalization you declare. With persons x lessons x raters and `object="p"`:

- **lessons random** (`nfacet={"l": 4, "r": 2}`): the A and J components at `p#l`, `p#r` and
  `p#l#r` sit in the error term, divided by n_L, n_R and n_L x n_R. Only the `p` components
  enter the penalty. Right when lessons are sampled occasions from a broader universe.
- **lessons fixed** (`fix={"l": 4}, nfacet={"r": 2}`): the augmentation folds the
  lesson-indexed components upward; `p#l` joins `p` (and so the penalty), `p#l#r` joins
  `p#r`. Right when the universe *is* those particular lessons.

A user who wants lesson-to-lesson DCF to count against lambda expresses that as a statement
about the universe (`fix`), never as a per-effect designation; there is deliberately no option
to move individual components between the two blocks. `fix` applies the mixed-design
augmentation of Brennan (2001, Ch. 4) exactly as {func}`mvgstudy.dstudy` does, before anything
is computed.

```python
plr = mvg.load_example("mvcrrexampledata_plr")      # 200 persons x 6 lessons x 3 raters
gp = mvg.gstudy(plr, "Ahat Jhat pihat = p l r p#l p#r l#r p#l#r")
random_l = gp.crr(object="p", nfacet={"l": 4, "r": 2})
fixed_l = gp.crr(object="p", nfacet={"r": 2}, fix={"l": 4})
print(round(random_l.crr_zc, 3), round(fixed_l.crr_zc, 3))
print(list(random_l.components.index), list(fixed_l.components.index))
```

```text
0.256 0.294
['p', 'p#l', 'p#r', 'p#l#r'] ['p', 'p#r']
```

(Rows of `components`, `covcomps` and `errors` are the effect names as written in the
G-study equation; Stata's row names write `_` for `#` and `|`.)

## Realization error and double counting

Components estimated from per-cell `Ahat`, `Jhat` and `pihat` already carry within-cell
(utterance-sampling) error, so the estimated components *absorb* the noise that the formula's
separate sigma^2_eps term represents. Supplying a nonzero sigma^2_eps on top of raw
components counts that noise twice.

`crr` therefore defaults to sigma^2_eps = 0: the noise travels inside the estimated
components. Both live in the same error block, so the total error budget is approximately
preserved; the residual distortion is slightly conservative (it lowers CRR), which is the
safe direction for a selection criterion.

If you have *disattenuated* your per-cell estimates upstream, supply `sigmae=` directly, or
the closed form through `nu0=`, `nu1=` and `nutt=`:

> sigma^2_eps = [ mu_pi nu1 + (1 - mu_pi) nu0 + mu_pi (1 - mu_pi) Jbar^2 ] / nutt,

with `nu0` and `nu1` the pooled within-class score variances (nonnegative) and `nutt` the
planned utterances per cell (positive). sigma^2_eps is divided by d(eps), the product of the
D-study sizes of all random non-object facets. Specifying either signals that the components
are noise-free, and a note to that effect is added. The resolved value and its divisor are
always available as `c.sigmae` and `c.d_eps`.

```python
cs = g.crr(object="p", nfacet={"l": 4}, nu0=0.01, nu1=0.02, nutt=150)
print(round(cs.sigmae, 6), cs.d_eps)
```

```text
0.000257 4.0
```

## Means: pwmeans

By default Abar, Jbar and mu_pi are observation-weighted grand means over all rows.
`pwmeans=True` uses *person-weighted* means: the mean over objects of within-object means. The
two are identical for balanced designs; under unbalance the default weights objects by the
number of rows they contribute. The option propagates through `bootstrap`; when combined, the
object must be the first facet of the first effect. The definition in use is stored as
`c.pwmeans` and shown in the printed output.

After `gstudy(..., missing="pairwise")`, every mean uses the rows on which that outcome is
observed (with `pwmeans`, the within-object means of that outcome, averaged over the objects
with at least one observation of it). On complete data this is the same as above.

## Truncation and small samples

Negative variance-component estimates are truncated at zero (with a note). On the
zero-covariance path only the diagonal is truncated. On the covariance-inclusive path the
whole row and column of a truncated component are zeroed, and the matrix is repaired to
positive semidefinite by eigenvalue clipping; the number of repaired matrices is `c.psdfix`.
If truncation removes both object-level DCF components, lambda_zc = 1 by construction and
CRR_zc is an *upper bound*, not an estimate (`c.ub` is 1).

With fewer than 50 objects a warning is added to `c.notes` and to the printed output. In
simulation (12 and 50 objects, reference cell with mu_pi = .20, sigma_pi = .07,
Jbar = .55, CRR_zc = .55), CRR is nearly unbiased at realistic signal (-.02 to -.04 at 12
objects, within .01 at 50; upward only where the truth is near zero) with a sampling SD of
about .15 at 12 objects; the repair to positive semidefinite fires in a sizeable share of
replicates; and delta_beta is unbiased but weakly powered (SD about .2 at 12 objects). Point
estimates at validation-sample sizes are screening values; the bootstrap interval is the
reportable inference.

```python
small = mvg.gstudy(df[df["p"] <= 12], "Ahat Jhat pihat = p l|p").crr(object="p", nfacet={"l": 4})
print(len(small.notes), small.notes[0].startswith("Warning: only 12 objects"))
```

```text
1 True
```

## Bootstrap

`bootstrap=True` returns BCa confidence intervals for every member of the panel and its
companions, in the 9 x 4 table `c.table`. It requires a G-study fitted with `bootstrap=True`:
the stored G-study replicates (the covariance-component matrices and the per-replicate outcome
means) are passed through the same computation, re-applying `fix` per replicate, so no
additional resampling is done and the option adds essentially no run time.

```python
gb = mvg.gstudy(df[df["p"] <= 200], "Ahat Jhat pihat = p l|p", bootstrap=True, reps=200,
                seed=90210)
cb = gb.crr(object="p", nfacet={"l": 4}, bootstrap=True, ci_level=95)
print(cb.table.round(3))
```

```text
           estimate     se  ci_lo  ci_hi
crr_zc        0.248  0.026  0.196  0.298
dbeta         0.046  0.058 -0.080  0.152
crr           0.279  0.049  0.189  0.374
Jbar          0.552  0.004  0.543  0.563
Abar          0.153  0.003  0.145  0.159
lambda_zc     0.293  0.031  0.226  0.358
lambda        0.329  0.056  0.220  0.429
erho2_zc      0.845  0.010  0.826  0.868
erho2_cov     0.849  0.014  0.827  0.875
```

(The first 200 persons are used here to keep the example fast.)

## Single-replication mode

When the G-study has the one-effect design `"A J prev = object"` (one row per object of
measurement, no lesson replication, for example a validation subsample in which all of a
teacher's coded utterances are pooled into one set), the lesson-within-object components
cannot be estimated and `crr` switches to single-replication mode. It computes the
person-only criterion of Erickson and Wong (2026), CRR = lambda x Erho2_DCF:P, with the full
panel.

The across-object covariance matrix of the three outcomes is *disattenuated* by subtracting
the mean per-object sampling covariance matrix: nu0^2 mean(1/n0) for the intercept,
nu1^2 mean(1/n1) + nu0^2 mean(1/n0) for the separation, -nu0^2 mean(1/n0) for their
covariance, and the binomial mean(pi (1 - pi) / n) for the prevalence (the prevalence
covariances are structurally zero). The result is stored as `c.sampvar`. The lesson side
enters as D-study parameters: `nl` planned lessons and sigma^2_pi_LP = `rho_lp` x sigma^2_pi
(default `rho_lp=1`, the value used in Erickson and Wong, 2026), with lesson-level DCF
components 0. sigma^2_eps comes from the `nu0`, `nu1`, `nutt` closed form, which is
*required*; `sigmae` is not allowed, and there is no double-counting concern because no
lesson-level components are estimated.

Required in this mode: `nl`, `nu0`, `nu1`, `nutt`, and `n0var`, `n1var`: the per-object
counts of gold-negative and gold-positive utterances, as column names of the data frame the
G-study was fitted to (or arrays with one value per row of the G-study's estimation sample,
`g.n_obs` values). `bootstrap` and `fix` are not available, and `pwmeans` is ignored (with a
note) because there is one row per object. The coefficient is also stored as `c.erho2_dcfp`.
After `missing="pairwise"`, each disattenuation term is averaged over the objects that enter
that element: those with A observed for Var(A), with J for Var(J), with prevalence for
Var(pi), and with both A and J for Cov(A, J).

```python
one = df.groupby("p", as_index=False)[["Ahat", "Jhat", "pihat"]].mean()
one["n0"], one["n1"] = 100, 50                       # gold utterance counts per person
gs = mvg.gstudy(one, "Ahat Jhat pihat = p")
cr = gs.crr(object="p", nl=4, nu0=0.01, nu1=0.02, nutt=150, n0var="n0", n1var="n1")
print(cr.single_replication, cr.nl, cr.rho_lp)
```

```text
True 4.0 1.0
```

## Known limitations

- An object confounded with another effect (for example a person nested in a group,
  `"p|g"`) is not supported: `object` must be a main effect.
- Single-replication mode has no bootstrap (propagating the disattenuation through resampled
  objects would need per-replicate count data) and no `fix`.
- The second-order terms assume within-effect normality; under skewed prevalence the error
  is about .01 in simulation.

## References

Brennan, R. L. (2001). *Generalizability theory*. Springer.

Erickson, S., & Wong, V. C. (2026). Reliable measurement of teachers' instructional practices
with LLM classifiers. Working paper, University of Virginia.
<https://steffenerickson.github.io/chapters/ch2/> CRR, the DCF-extended generalizability
coefficients and the covariance-inclusive derivation are defined there.

Li, G., Michaelides, M. P., & Haertel, E. (2023). Bootstrap confidence intervals for
generalizability theory variance components. *PLOS ONE*, 18(7), e0288069.
