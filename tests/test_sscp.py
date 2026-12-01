"""Unit and property tests for the balanced SSCP path (``_sscp``, ``_sscp_nested``).

No expected numbers are typed in: every check compares two independent computations or
an invariance of the estimator.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from mvgstudy._engine import Engine
from mvgstudy._sscp import _luinv
from test_design import _cache_cellmeans as _cache_cellmeans_pandas

RTOL = 1e-10

# design name -> (facets in canonical order, effects in Stata order, levels)
DESIGNS = {
    "pxi": (["i", "p"], ["p", "i", "p#i"], {"p": 6, "i": 4}),
    "pxixh": (["h", "i", "p"], ["p", "i", "h", "p#i", "p#h", "i#h", "p#i#h"],
              {"p": 5, "i": 3, "h": 2}),
    "i:p": (["i", "p"], ["p", "i|p"], {"p": 6, "i": 3}),
    "pxi:h": (["h", "i", "p"], ["p", "h", "i|h", "p#h", "p#i|h"], {"p": 5, "h": 3, "i": 2}),
    "pxh_i:pxh": (["h", "i", "p"], ["p", "h", "p#h", "i|p#h"], {"p": 4, "h": 3, "i": 2}),
}


def _grid(levels: dict[str, int], facets: list[str]) -> np.ndarray:
    """Fully crossed grid of 1-based codes (nested facets reuse codes within parents,
    which is how a balanced nested design looks to the engine)."""
    return np.array(list(itertools.product(*[range(1, levels[f] + 1) for f in facets])),
                    dtype=float)


def _fit(Y, Z, facets, effects, *, run=True):
    e = Engine()
    e.quiet_ = 1
    fl = [len(np.unique(Z[:, j])) for j in range(Z.shape[1])]
    e.init_inputs_direct(Y, Z, effects, facets, [f"y{k}" for k in range(Y.shape[1])], fl)
    if run:
        e.mvgstudy_main_routine()
    return e


def _data(name, k=2, seed=0):
    facets, effects, levels = DESIGNS[name]
    Z = _grid(levels, facets)
    rng = np.random.default_rng(seed)
    Y = rng.normal(size=(Z.shape[0], k)) @ np.array([[1.0, 0.4, 0.1], [0.0, 1.0, 0.3],
                                                     [0.0, 0.0, 1.0]])[:k, :k]
    Y = Y + 10.0
    return Y, Z, facets, effects


def _comps(e):
    return [e.covcomps[f"emcp{i + 1}"] for i in range(len(e.effects))]


# ---------------------------------------------------------------------------------------
# properties of the estimator
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("name", list(DESIGNS))
def test_scaling_outcome_scales_components(name):
    Y, Z, facets, effects = _data(name, k=3, seed=1)
    c = np.array([2.0, -3.0, 0.5])
    a = _comps(_fit(Y, Z, facets, effects))
    b = _comps(_fit(Y * c, Z, facets, effects))
    for ca, cb in zip(a, b, strict=True):
        np.testing.assert_allclose(cb, ca * np.outer(c, c), rtol=RTOL, atol=1e-12)


@pytest.mark.parametrize("name", list(DESIGNS))
def test_row_permutation_invariance(name):
    Y, Z, facets, effects = _data(name, seed=2)
    perm = np.random.default_rng(3).permutation(Y.shape[0])
    a = _comps(_fit(Y, Z, facets, effects))
    b = _comps(_fit(Y[perm], Z[perm], facets, effects))
    for ca, cb in zip(a, b, strict=True):
        np.testing.assert_allclose(cb, ca, rtol=RTOL, atol=1e-12)


@pytest.mark.parametrize("name", list(DESIGNS))
def test_location_shift_invariance_and_symmetry(name):
    Y, Z, facets, effects = _data(name, seed=4)
    a = _comps(_fit(Y, Z, facets, effects))
    b = _comps(_fit(Y - 10.0, Z, facets, effects))
    for ca, cb in zip(a, b, strict=True):
        np.testing.assert_allclose(cb, ca, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(ca, ca.T, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", list(DESIGNS))
def test_relabelled_facet_codes_invariance(name):
    """Facet values with gaps / arbitrary order are re-coded to ranks by the engine."""
    Y, Z, facets, effects = _data(name, seed=5)
    Z2 = Z * 7.0 + 100.0
    a = _comps(_fit(Y, Z, facets, effects))
    b = _comps(_fit(Y, Z2, facets, effects))
    for ca, cb in zip(a, b, strict=True):
        np.testing.assert_allclose(cb, ca, rtol=RTOL, atol=1e-12)


@pytest.mark.parametrize("name", list(DESIGNS))
def test_unbalanced_branch_on_balanced_data_matches(name):
    """``get_sscp_all`` with ``is_bal == 0`` (direct, cell-size weighted, residual computed
    directly and keyed lookups) equals the balanced branch (residual by subtraction)."""
    Y, Z, facets, effects = _data(name, seed=6)
    e_bal = _fit(Y, Z, facets, effects)
    e_unb = _fit(Y, Z, facets, effects, run=False)
    e_unb.is_bal = 0
    e_unb.get_sscp_all()
    for key, s in e_bal.sscplist.items():
        np.testing.assert_allclose(e_unb.sscplist[key], s, rtol=1e-8, atol=1e-9)


def test_sscp_sum_equals_total_sscp():
    Y, Z, facets, effects = _data("pxixh", k=3, seed=7)
    e = _fit(Y, Z, facets, effects, run=False)
    e.is_bal = 0  # direct computation of every effect, residual included
    e.get_sscp_all()
    tot = sum(e.sscplist[str(i + 1)] for i in range(len(effects)))
    Yc = Y - Y.mean(axis=0)
    np.testing.assert_allclose(tot, Yc.T @ Yc, rtol=1e-10)


# ---------------------------------------------------------------------------------------
# independent ANOVA computations (pandas groupby, no reshapes)
# ---------------------------------------------------------------------------------------
def _ss_main(df, facet, ycols):
    g = df.groupby(facet)[ycols]
    dev = g.mean().to_numpy() - df[ycols].mean().to_numpy()
    n = g.size().to_numpy()[:, None]
    return (dev * n).T @ dev


def test_crossed_pxi_against_groupby_anova():
    Y, Z, facets, effects = _data("pxi", seed=8)
    e = _fit(Y, Z, facets, effects)
    df = pd.DataFrame(np.column_stack([Z, Y]), columns=["i", "p", "y0", "y1"])
    ycols = ["y0", "y1"]
    np.testing.assert_allclose(e.sscplist["1"], _ss_main(df, "p", ycols), rtol=1e-10)
    np.testing.assert_allclose(e.sscplist["2"], _ss_main(df, "i", ycols), rtol=1e-10)
    # interaction residual: y - ybar_p - ybar_i + ybar
    r = (df[ycols].to_numpy()
         - df.groupby("p")[ycols].transform("mean").to_numpy()
         - df.groupby("i")[ycols].transform("mean").to_numpy()
         + df[ycols].mean().to_numpy())
    np.testing.assert_allclose(e.sscplist["3"], r.T @ r, rtol=1e-9)
    n_p, n_i = 6, 4
    np.testing.assert_array_equal(e.df, [n_p - 1, n_i - 1, (n_p - 1) * (n_i - 1)])
    # closed-form EMS solution for p x i: sigma2(p) = (MSp - MSpi) / n_i, etc.
    ms = [e.sscplist[str(j + 1)] / e.df[j] for j in range(3)]
    np.testing.assert_allclose(e.covcomps["emcp1"], (ms[0] - ms[2]) / n_i, rtol=1e-9)
    np.testing.assert_allclose(e.covcomps["emcp2"], (ms[1] - ms[2]) / n_p, rtol=1e-9)
    np.testing.assert_allclose(e.covcomps["emcp3"], ms[2], rtol=1e-12)


def test_nested_i_in_p_against_groupby_anova():
    Y, Z, facets, effects = _data("i:p", seed=9)
    e = _fit(Y, Z, facets, effects)
    df = pd.DataFrame(np.column_stack([Z, Y]), columns=["i", "p", "y0", "y1"])
    ycols = ["y0", "y1"]
    r = df[ycols].to_numpy() - df.groupby("p")[ycols].transform("mean").to_numpy()
    np.testing.assert_allclose(e.sscplist["2"], r.T @ r, rtol=1e-10)
    np.testing.assert_array_equal(e.df, [6 - 1, 6 * (3 - 1)])
    ms = [e.sscplist[str(j + 1)] / e.df[j] for j in range(2)]
    np.testing.assert_allclose(e.covcomps["emcp1"], (ms[0] - ms[1]) / 3, rtol=1e-9)


# ---------------------------------------------------------------------------------------
# building blocks
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("key", ["", "p", "i", "i#p", "p#i", "h#p", "h#i#p"])
def test_cache_cellmeans_matches_groupby_port(key):
    Y, Z, facets, effects = _data("pxixh", seed=10)
    Zp = Z[np.random.default_rng(1).permutation(Z.shape[0])]
    a, b = Engine(), Engine()
    for e in (a, b):
        e.Y_data, e.Z_data, e.facets = Y, Zp, facets
    a._cache_cellmeans(key)
    _cache_cellmeans_pandas(b, key)
    np.testing.assert_allclose(np.asarray(a.cmcache[key]), np.asarray(b.cmcache[key]),
                               rtol=1e-12)
    np.testing.assert_array_equal(a.szcache[key], b.szcache[key])


def test_luinv_regular_matches_numpy():
    A = np.random.default_rng(0).normal(size=(5, 5)) + 5 * np.eye(5)
    np.testing.assert_allclose(_luinv(A), np.linalg.inv(A), rtol=1e-12)


@pytest.mark.parametrize("A", [
    np.array([[1.0, 2.0], [2.0, 4.0]]),        # exactly singular
    np.array([[1.0, 0.0], [0.0, 0.0]]),
    np.array([[1.0, 2.0], [0.0, np.nan]]),     # missing value
    # below Mata's relative pivot tolerance 1e-13 * trace(|U|)/n (probed in Stata 19)
    np.array([[1.0, 0.0], [0.0, 4.9e-14]]),
])
def test_luinv_singular_is_all_missing(A):
    assert np.isnan(_luinv(A)).all()


def test_luinv_just_above_tolerance_is_inverted():
    A = np.array([[1.0, 0.0], [0.0, 5.1e-14]])
    np.testing.assert_allclose(_luinv(A), np.diag(1 / np.diag(A)), rtol=1e-12)


def test_singular_P_gives_missing_components():
    Y, Z, facets, effects = _data("pxi", seed=11)
    e = _fit(Y, Z, facets, effects)
    e.P = np.zeros_like(e.P)
    e.emcpmatrixprocedure()
    for c in _comps(e):
        assert np.isnan(c).all()


def test_zero_df_gives_missing_mscp():
    Y, Z, facets, effects = _data("pxi", seed=12)
    e = _fit(Y, Z, facets, effects)
    e.df = np.array([0.0, e.df[1], e.df[2]])
    e.get_mscplist()
    assert np.isnan(e.mscplist["1"]).all()
    assert np.isfinite(e.mscplist["2"]).all()


def test_emcp_block_order_detects_transposition():
    """compsstacked is a vertical stack of k x k blocks in effect order; emcp_i must be
    sum_j inv(P)[i, j] MSCP_j (a row/column-order mixup would use inv(P)[j, i])."""
    Y, Z, facets, effects = _data("pxixh", k=3, seed=13)
    e = _fit(Y, Z, facets, effects)
    inv_p = np.linalg.inv(e.P)
    for i in range(len(effects)):
        want = sum(inv_p[i, j] * e.mscplist[str(j + 1)] for j in range(len(effects)))
        np.testing.assert_allclose(e.covcomps[f"emcp{i + 1}"], want, rtol=1e-10, atol=1e-12)
