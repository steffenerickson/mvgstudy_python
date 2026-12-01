# Changelog

## 0.1.0 (unreleased)

First release. Ports Stata `mvgstudy` 1.5.2 (`ported_from_stata = "1.5.2"`), including the
corrections made in Stata 1.5.2 during the port (STATA_FIXES.md S1-S41), among them:

- Unbalanced designs: centred CP terms (estimates invariant to adding a constant to the
  outcomes; balanced results unchanged) (S1); effects with df <= 0 are reported as not
  estimable (S2); an effect with a single cell (e.g. a one-level facet) no longer stops
  Stata with r(3200) (S39).
- Nested facets: results do not depend on whether child IDs are coded within parent or
  globally unique (S3).
- Input checks: rows with a missing outcome are excluded before levels and balance are
  determined (S4); missing facet values (416), non-numeric facets (109) and repeated cells
  (459) are errors (S5-S7); `=` may be written without spaces, malformed termlists are
  errors (S8).
- D-study: `fix()` matches effects by facet set and is applied to bootstrap replicates;
  `facetnum()` sizes are matched by facet name; object names that prefix facet names are
  handled (S10-S13); a missing (non-estimable) error component makes Error and the
  coefficients missing (S37).
- Bootstrap: jackknife units match the resampled units, BCa z0 counts ties as half,
  balanced replicates of unbalanced designs are kept, crossed facets are not treated as
  nested, missing replicate values are counted and reported (S23-S34); skipped jackknife
  replicates are reported (S40); a facet repeated in `bootunit` is an error (S41).
- mvcrr: `pwmeans` with `fix()` groups by the object column; single-replication counts
  are read from the estimation sample (S26, S27).

Python API:

- Exceptions: every invalid input raises a subclass of `mvgstudy.MvgstudyError` (a
  `ValueError`): `EquationError`, `DesignError` or `OptionError`; messages use the Python
  argument names and `rc` holds the Stata return code.
- `dstudy(fix=...)` and `crr(fix=..., nfacet=...)` accept a dict, a string (`"i 4"`) or a
  flat sequence.
- `CRRResult` has `ci_level` and `reps`; CRR tables are labelled with the effect names as
  written (`"l|p"`, `"p#l"`).
- Notes on results are normalised (one sentence per note, no `Note:` lead).
- Bootstrap of unbalanced designs about 5x faster (cell grouping without sorting).

Python-only differences: a facet that is both nested and crossed with its parent is rejected
(Stata 1.5.2 accepts it).
