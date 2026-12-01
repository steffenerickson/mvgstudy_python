"""Parity on the Stata 1.5.2 behaviour fixtures (``baselines/out/v152``, 06_export_v152.do).

Each fixture exercises one or more of the 1.5.2 corrections (STATA_FIXES.md S1-S36).
D-study calls are replayed by ``test_dstudy.py`` / ``test_fixed_facets.py`` and mvcrr calls
by ``test_mvcrr.py`` (both include this family); this file covers

* every non-bootstrap ``mvgstudy`` call: all r() objects, or the same return code;
* every bootstrap ``mvgstudy`` call and the ``mvdstudy ... bootstrap`` calls after it,
  reproduced exactly from Stata's uniform stream (64-bit Mersenne Twister, ``set seed``):
  estimates, SEs and BCa limits of every table.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
from _dstudy_replay import parse_dstudy_cmd
from _harness import compare_gstudy, gstudy_equation, gstudy_sample, run_gstudy_engine
from conftest import ATOL, RTOL, RTOL_SOLVE, load_fixtures
from test_bootstrap import resampler
from test_mvcrr import _MT64

from mvgstudy._bootstrap import run_dstudy_bootstrap_api, run_gstudy_bootstrap
from mvgstudy._design import prepare_input
from mvgstudy._dstudy import run_dstudy
from mvgstudy._engine import Engine
from mvgstudy._parse import parse_design

pytestmark = pytest.mark.filterwarnings("ignore:Warning. BCa jackknife:RuntimeWarning")

FIXTURES = load_fixtures("v152")


def _gcalls(boot: bool):
    out = []
    for fx in FIXTURES:
        for c in fx.calls:
            if c.cmd.startswith("mvgstudy") and (("bootstrap" in c.cmd) == boot):
                out.append((fx, c))
    return out


G_CALLS = _gcalls(boot=False)
B_CALLS = [(fx, c) for fx, c in _gcalls(boot=True) if c.rc == 0]


# data.csv does not carry Stata storage types: columns that were strings in Stata
_STRING_COLS = {"v03b_string_facet": ["ps"]}


def _cid(case):
    return f"{case[0].id}::{case[1].id}"


def test_family_present():
    assert len(FIXTURES) >= 30
    assert len(G_CALLS) >= 30 and len(B_CALLS) >= 7


# --------------------------------------------------------------------------------------
# G-study calls
# --------------------------------------------------------------------------------------
@pytest.mark.parametrize("case", G_CALLS, ids=[_cid(x) for x in G_CALLS])
def test_gstudy_call(case):
    fx, c = case
    if c.rc == 0:
        eng = run_gstudy_engine(fx, c.id)
        compare_gstudy(eng, fx, c.id)
        if "have df <= 0 and are not estimable" in c.stdout():  # S2
            assert any("not estimable" in n for n in eng.notes), eng.notes
    elif fx.id in _STRING_COLS:
        df = fx.data().astype({col: str for col in _STRING_COLS[fx.id]})
        with pytest.raises(ValueError) as ei:
            prepare_input(df, parse_design(gstudy_equation(c.cmd)))
        assert getattr(ei.value, "rc", None) == c.rc, (c.rc, type(ei.value), ei.value)
    else:
        with pytest.raises(ValueError) as ei:
            run_gstudy_engine(fx, c.id)
        assert getattr(ei.value, "rc", None) == c.rc, (c.rc, type(ei.value), ei.value)


# --------------------------------------------------------------------------------------
# bootstrap, exact from Stata's stream
# --------------------------------------------------------------------------------------
def _opt(cmd: str, name: str):
    m = re.search(rf"\b{name}\(([^)]*)\)", cmd)
    return m.group(1).strip() if m else None


def table_name(eff: str, i: int) -> str:
    """r() name of an effect's bootstrap table (index form beyond 32 characters, S19)."""
    name = "emcp_table_" + eff.replace("#", "_").replace("|", "_")
    return name if len(name) <= 32 else f"emcp_table_{i}"


def _fit(df, eq: str) -> Engine:
    des = parse_design(eq)
    prep = prepare_input(df, des)
    eng = Engine()
    eng.quiet_ = 0
    eng.init_inputs_direct(prep.Y, prep.Z, des.effects, des.facets, prep.outcomes,
                           prep.facetlevels)
    eng.mvgstudy_main_routine()
    return eng


def _compare(got, want, tol, what):
    assert list(got.index) == list(want.index), (what, list(got.index), list(want.index))
    assert list(got.columns) == list(want.columns), (what, list(got.columns))
    w = want.to_numpy()
    np.testing.assert_allclose(got.to_numpy(), w, rtol=tol,
                               atol=ATOL * max(1.0, np.nanmax(np.abs(w), initial=0)),
                               equal_nan=True, err_msg=what)


@pytest.mark.parametrize("case", B_CALLS, ids=[_cid(x) for x in B_CALLS])
def test_bootstrap_exact(case):
    fx, c = case
    eng = _fit(gstudy_sample(c.cmd, fx.data()), gstudy_equation(c.cmd))
    reps, seed = int(_opt(c.cmd, "reps")), int(_opt(c.cmd, "seed"))
    bu_opt = _opt(c.cmd, "bootunit")
    bu = bu_opt.split() if bu_opt else [eng.effects[0].replace("|", " ").replace("#", " ")
                                        .split()[0]]
    res = resampler(eng, bu)
    ns = np.concatenate([np.full(n, n) for n in res.block_sizes]).astype(float)
    u = _MT64(seed).uniforms(reps * len(ns)).reshape(reps, len(ns))
    idx = (np.ceil(u * ns) - 1).astype(np.int64)
    cl = float(_opt(c.cmd, "ci_level") or 95)
    out = run_gstudy_bootstrap(eng, reps=reps, ci_level=cl, seed=None, bootunit=bu_opt and bu,
                               indices=idx)
    tol = RTOL_SOLVE if int(c.scalars().get("cp_solved", 0)) else RTOL
    want_names = sorted(p.stem for p in c.path.glob("emcp_table_*.csv"))
    got_names = sorted(table_name(e, i) for i, e in enumerate(eng.effects, start=1))
    assert got_names == want_names
    for i, eff in enumerate(eng.effects, start=1):
        _compare(out["boot_tables"][eff], c.matrix(table_name(eff, i)), tol,
                 f"{fx.id}::{c.id} {eff}")
    # mvdstudy bootstrap calls that follow this G-study bootstrap (until the next mvgstudy)
    after = fx.calls[fx.calls.index(c) + 1:]
    for d in after:
        if d.cmd.startswith("mvgstudy"):
            break
        if not (d.cmd.startswith("mvdstudy") and "bootstrap" in d.cmd) or d.rc != 0:
            continue
        kw = parse_dstudy_cmd(d.cmd, d.extra.get("inputs"))
        de = run_dstudy(eng, **kw)
        tabs = run_dstudy_bootstrap_api(de["engine"], errortype=kw["errortype"],
                                        ci_level=float(_opt(d.cmd, "ci_level") or 95))
        names = sorted(p.stem for p in d.path.glob("dboot_*.csv"))
        assert sorted(f"dboot_{v}" for v in tabs) == names, (d.id, names)
        for v, t in tabs.items():
            _compare(t, d.matrix(f"dboot_{v}"), tol, f"{fx.id}::{d.id} {v}")
