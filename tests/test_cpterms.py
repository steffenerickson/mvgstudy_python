"""Unit and property tests for the unbalanced CP-terms engine (``mvgstudy._cpterms``).

No expected numbers are typed in: the centred-CP coefficients K* (S1, 1.5.2; see
STATA_FIXES_F3.md) are checked against an independent group-count computation, and the CP
solution against the SSCP/EMS path, the Stata fixtures, or itself under invariances.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from conftest import RTOL_SOLVE, assert_close, fixture_params, load_fixtures
from _harness import compare_gstudy, gstudy_equation, run_gstudy_engine
from mvgstudy import _cpterms
from mvgstudy._design import DesignError, prepare_input
from mvgstudy._engine import Engine
from mvgstudy._parse import parse_design


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def _engine(Y, Z, effects, facets, varlist=None):
    """Engine loaded with data but no estimation run (Z: 1-based sequential codes)."""
    e = Engine()
    e.quiet_ = 1
    e.Y_data = np.asarray(Y, dtype=float).reshape(len(Z), -1)
    e.Z_data = np.asarray(Z, dtype=float)
    e.effects = list(effects)
    e.facets = list(facets)
    e.varlist = list(varlist or [f"y{j}" for j in range(e.Y_data.shape[1])])
    e.facetlevels = np.array([len(np.unique(e.Z_data[:, j])) for j in range(len(facets))],
                             dtype=float)
    e.cmcache, e.szcache = {}, {}
    return e


def _run_cp(e):
    """The CP-terms steps of ``init_inputs_direct`` run unconditionally (forces the
    unbalanced path, also on balanced data)."""
    e.filter_missing_values()
    e.get_df_unbalanced()
    e.cp_solved = 0
    e.get_cp_all()
    e.get_cp_coefficients()
    e.solve_cp_system()
    return e


def _engine_from_fixture(fx, call_id="g"):
    design = parse_design(gstudy_equation(fx.call(call_id).cmd))
    prep = prepare_input(fx.data(), design)
    return _engine(prep.Y, prep.Z, design.effects, design.facets, prep.outcomes)


def _p_x_i(cells, seed=0):
    """p x i data with one observation per listed (p, i) cell."""
    rng = np.random.default_rng(seed)
    Z = np.array(cells, dtype=float)
    return _engine(rng.normal(size=(len(Z), 2)), Z, ["p", "i", "p#i"], ["i", "p"])


def _ref_k(Z, facets, beta, alpha):
    """Independent K*[beta, alpha] from pandas group counts:
    sum_(b,a) (n_ba/n_b)^2 - (1/n_beta) sum_a (sum_b n_ba/n_b)^2 over the observed cells
    (b, a) of flat(beta) U flat(alpha)."""
    df = pd.DataFrame(Z, columns=facets)
    fb = sorted(set(beta.replace("|", "#").split("#")))
    fa = sorted(set(alpha.replace("|", "#").split("#")))
    fba = sorted(set(fb) | set(fa))
    cells = df.groupby(fba).size().rename("nba").reset_index()
    cells = cells.join(df.groupby(fb).size().rename("nb"), on=fb)
    cells["r"] = cells["nba"] / cells["nb"]
    n_beta = df.groupby(fb).ngroups
    S = cells.groupby(fa)["r"].sum().to_numpy(float)
    return float((cells["r"] ** 2).sum() - (S**2).sum() / n_beta)


def _loop_kcoef_beta_alpha(e, beta, alpha):
    """Literal (unvectorized) loop over the observed (beta, alpha) cells of the cell cache."""
    flat_a, flat_b = e._flat_facets(alpha), e._flat_facets(beta)
    gamma = e._setdiff(flat_a, flat_b)
    bg_key = e._canonical_key(flat_b + gamma)
    e._cache_cellmeans(bg_key)
    E = np.atleast_2d(e.cmcache[bg_key])
    sz = np.ravel(e.szcache[bg_key])
    bcols = e._find_facet_cols_in_key(flat_b, bg_key)
    acols = e._find_facet_cols_in_key(flat_a, bg_key)
    nb: dict[tuple, float] = {}
    for r in range(E.shape[0]):
        kb = tuple(E[r, c] for c in bcols)
        nb[kb] = nb.get(kb, 0.0) + sz[r]
    first, S = 0.0, {}
    for r in range(E.shape[0]):
        ratio = sz[r] / nb[tuple(E[r, c] for c in bcols)]
        first += ratio**2
        ka = tuple(E[r, c] for c in acols)
        S[ka] = S.get(ka, 0.0) + ratio
    return first - sum(v**2 for v in S.values()) / len(nb)


_UNBAL = [f for f in load_fixtures("gstudy")
          if f.meta.get("balanced") is False and f.call("g").rc == 0]
_BAL = [f for f in load_fixtures("gstudy")
        if f.meta.get("balanced") is True and f.call("g").rc == 0]


# --------------------------------------------------------------------------------------
# key and token helpers
# --------------------------------------------------------------------------------------
def test_flat_helpers():
    e = Engine()
    e.facets = ["h", "i", "p"]
    assert e._flat_key("i|p#h") == "h#i#p"
    assert e._flat_key("p#i") == "i#p"
    assert e._flat_facets("p#i|h") == ["h", "i", "p"]
    assert e._flat_facets("i|p#i") == ["i", "p"]
    assert e._setdiff(["h", "i", "p"], ["p", "h"]) == ["i"]
    assert e._setdiff(["p"], []) == ["p"]
    assert e._find_facet_cols_in_key(["i", "p"], "h#i#p") == [1, 2]
    assert e._find_facet_cols_in_key(["p"], "h#i") == [-1]


def test_prefix_facets_are_tokens():
    e = Engine()
    e.facets = ["p", "pr"]
    assert e._flat_key("pr") == "pr"
    assert e._setdiff(e._flat_facets("p#pr"), e._flat_facets("pr")) == ["p"]


def test_means_only():
    e = _p_x_i([(1, 1), (1, 2), (2, 1)])
    e._cache_cellmeans("i#p")
    assert e._get_means_only("i#p").shape == (3, 2)
    e._cache_cellmeans("")
    assert_close(e._get_means_only(""), e.Y_data.mean(axis=0, keepdims=True))


# --------------------------------------------------------------------------------------
# K coefficients
# --------------------------------------------------------------------------------------
_CELL_SETS = [
    # incomplete p x i layouts (one observation per listed cell)
    [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2)],
    [(1, 1), (1, 2), (2, 2), (2, 3), (3, 1), (3, 3), (3, 2)],
    [(i, p) for i in range(1, 4) for p in range(1, 5)],  # complete 3 x 4
]


@pytest.mark.parametrize("cells", _CELL_SETS)
def test_kcoef_two_facet(cells):
    e = _p_x_i(cells)
    _run_cp(e)
    Z = e.Z_data
    eff = e.effects
    assert e.K_mat.shape == (len(eff), len(eff))  # no mu row/column (S1)
    for i, b in enumerate(eff):
        for j, a in enumerate(eff):
            assert e.K_mat[i, j] == pytest.approx(_ref_k(Z, e.facets, b, a), rel=1e-12,
                                                  abs=1e-14)


def test_kcoef_balanced_closed_form():
    """Balanced p x i (n_p x n_i): E CP*(p) = (n_p - 1)(Sigma_p + Sigma_pi / n_i)."""
    cells = [(i, p) for i in range(1, 4) for p in range(1, 6)]
    e = _p_x_i(cells)
    _run_cp(e)
    n_i, n_p = 3, 5
    k_p, k_i, k_pi = (e.effects.index(x) for x in ("p", "i", "p#i"))
    K = e.K_mat
    assert K[k_p, k_p] == pytest.approx(n_p - 1)
    assert K[k_p, k_i] == pytest.approx(0, abs=1e-14)
    assert K[k_p, k_pi] == pytest.approx((n_p - 1) / n_i)
    assert K[k_i, k_i] == pytest.approx(n_i - 1)
    assert K[k_i, k_pi] == pytest.approx((n_i - 1) / n_p)
    assert K[k_pi, k_pi] == pytest.approx(n_p * n_i - 1)
    assert K[k_pi, k_p] == pytest.approx((n_p - 1) * n_i)


@pytest.mark.parametrize("fx", _UNBAL[::7], ids=[f.id for f in _UNBAL[::7]])
def test_kcoef_vectorized_equals_loop(fx):
    """The vectorized K[beta, alpha] reproduces the Mata loop bit for bit, and matches the
    independent group-count reference."""
    e = _engine_from_fixture(fx)
    for b, a in itertools.product(e.effects, e.effects):
        got = e._kcoef_beta_alpha(b, a)
        scale = max(1.0, abs(got))
        assert got == pytest.approx(_loop_kcoef_beta_alpha(e, b, a), abs=1e-11 * scale), (b, a)
        assert got == pytest.approx(_ref_k(e.Z_data, e.facets, b, a), abs=1e-11 * scale)


# --------------------------------------------------------------------------------------
# df
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("fx", _BAL[::5], ids=[f.id for f in _BAL[::5]])
def test_df_unbalanced_formula_on_balanced_data(fx):
    """The Moebius df on observed cells equals the balanced closed form on balanced data."""
    ref = run_gstudy_engine(fx)
    e = _engine_from_fixture(fx)
    e.get_df_unbalanced()
    assert_close(e.df, np.ravel(ref.df), rtol=0, atol=0, what=fx.id)


# --------------------------------------------------------------------------------------
# solve: CP path vs SSCP path, invariances
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("fx", _BAL, ids=[f.id for f in _BAL])
def test_balanced_cp_path_equals_sscp_path(fx):
    """Balanced data pushed through the CP-terms path give the ANOVA (SSCP/EMS) estimates."""
    ref = run_gstudy_engine(fx)
    e = _run_cp(_engine_from_fixture(fx))
    assert e.cp_solved == 1
    scale = max(np.abs(ref.covcomps[k]).max() for k in ref.covcomps)
    for i in range(1, len(e.effects) + 1):
        assert_close(e.covcomps[f"emcp{i}"], ref.covcomps[f"emcp{i}"], rtol=RTOL_SOLVE,
                     atol=1e-9 * scale, what=f"{fx.id} emcp{i}")


@pytest.mark.parametrize("fx", _UNBAL[::9], ids=[f.id for f in _UNBAL[::9]])
def test_row_order_and_scale_invariance(fx):
    base = _run_cp(_engine_from_fixture(fx))
    rng = np.random.default_rng(1)
    perm = rng.permutation(base.Z_data.shape[0])
    e0 = _engine_from_fixture(fx)
    e1 = _run_cp(_engine(e0.Y_data[perm] * 3.0, e0.Z_data[perm], e0.effects, e0.facets))
    assert_close(e1.df, base.df, rtol=0, atol=0)
    scale = max(np.abs(v).max() for v in base.covcomps.values())
    for k, v in base.covcomps.items():
        assert_close(e1.covcomps[k], 9.0 * v, rtol=1e-9, atol=1e-12 * scale, what=k)


def test_cp_stack_is_row_major():
    """A non-symmetric layout check: emcp<i>[v, vp] comes from CP[v, vp] (k = 3)."""
    cells = [(1, 1), (1, 2), (2, 1), (2, 2), (2, 3), (3, 3), (3, 1)]
    rng = np.random.default_rng(5)
    Z = np.array(cells, dtype=float)
    e = _run_cp(_engine(rng.normal(size=(len(Z), 3)), Z, ["p", "i", "p#i"], ["i", "p"]))
    Kinv = np.linalg.inv(e.K_mat)
    for i, eff in enumerate(e.effects, start=1):
        want = sum(Kinv[i - 1, j] * e.cpcache[b] for j, b in enumerate(e.effects))
        assert_close(e.covcomps[f"emcp{i}"], want, rtol=1e-9, atol=1e-12, what=eff)


# --------------------------------------------------------------------------------------
# Mata numerics: rank() and luinv()
# --------------------------------------------------------------------------------------
def test_mata_rank_matches_svd_rule():
    rng = np.random.default_rng(3)
    for n in (2, 4, 7):
        A = rng.normal(size=(n, n))
        assert _cpterms._mata_rank(A) == n
        B = A.copy()
        B[:, -1] = 2.0 * B[:, 0]
        assert _cpterms._mata_rank(B) == n - 1
        assert _cpterms._mata_rank(B) == np.linalg.matrix_rank(B)
    assert _cpterms._mata_rank(np.zeros((3, 3))) == 0


@pytest.mark.filterwarnings("ignore::scipy.linalg.LinAlgWarning")
def test_mata_luinv():
    rng = np.random.default_rng(4)
    A = rng.normal(size=(5, 5))
    assert_close(_cpterms._mata_luinv(A), np.linalg.inv(A), rtol=1e-10, atol=1e-12)
    S = np.ones((3, 3))
    assert np.isnan(_cpterms._mata_luinv(S)).all()


def test_rank_deficient_branch():
    """Two observed cells: K is singular, nothing is stored, a note names the effects."""
    e = _p_x_i([(1, 1), (2, 2)] * 1)
    e.quiet_ = 0
    _run_cp(e)
    assert e.cp_solved == 0
    assert e.covcomps == {}
    assert any("rank-deficient" in n and "p#i" in n for n in e.notes)
    e2 = _p_x_i([(1, 1), (2, 2)])
    e2.quiet_ = 1
    _run_cp(e2)
    assert e2.cp_solved == 0 and e2.notes == []


# --------------------------------------------------------------------------------------
# gap fixtures (G-study calls only)
# --------------------------------------------------------------------------------------
def _gap(prefix):
    return [f for f in load_fixtures("gap") if f.id.startswith(prefix)]


@fixture_params("gap", lambda f: f.id.startswith(("gap2", "gap3", "gap4", "gap5b")))
def test_gap_unbalanced_gstudy(fx):
    cid = fx.calls[0].id
    eng = run_gstudy_engine(fx, cid)
    assert eng.cp_solved == 1
    compare_gstudy(eng, fx, cid)


@pytest.mark.parametrize("fx", _gap("gap5a"), ids=[f.id for f in _gap("gap5a")])
def test_gap5a_duplicate_cells_rejected(fx):
    """gap5a has replicate observations per cell: Stata 1.5.2 exits 459 (S7), as does
    the Python front door.  The rank-deficient fallback itself is covered by the v152
    fixtures (S2)."""
    assert fx.call("g").rc == 459
    design = parse_design(gstudy_equation(fx.call("g").cmd))
    with pytest.raises(DesignError) as ei:
        prepare_input(fx.data(), design)
    assert ei.value.rc == 459


def test_translation_invariance_unbalanced():
    """S1: centred CP terms make the estimates invariant to y -> y + c."""
    fx = _UNBAL[0]
    base = _run_cp(_engine_from_fixture(fx))
    e0 = _engine_from_fixture(fx)
    scale = max(np.abs(v).max() for v in base.covcomps.values())
    for c in (1.0, 100.0, 1e4):
        e1 = _run_cp(_engine(e0.Y_data + c, e0.Z_data, e0.effects, e0.facets))
        for k, v in base.covcomps.items():
            assert_close(e1.covcomps[k], v, rtol=1e-8, atol=1e-10 * scale, what=f"{k} c={c}")
