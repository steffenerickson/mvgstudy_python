"""0.2.0 behaviour (Stata 1.6.0): TP terms, ``missing="pairwise"``, removed mvcrr results.

Part 1 replays every call of the Stata 1.6.0 fixtures in ``baselines/out/v16``
(07_export_v16.do) in order and compares every r() object: G-studies (including the new
``N``, ``npsd``, ``missing``, ``method``, ``n_pair``, ``pair_method``, ``df_outcome``),
bootstraps reproduced exactly from Stata's uniform stream, D-studies and CRR calls; calls
that fail in Stata must raise the same ``rc``.  Part 2 tests the public API.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import pandas as pd
import pytest
from _dstudy_replay import parse_dstudy_cmd
from _harness import fit_engine, gstudy_equation, gstudy_missing, gstudy_sample
from conftest import ATOL, RTOL, RTOL_SOLVE, load_fixtures
from test_bootstrap import resampler
from test_mvcrr import DEPRECATED, _MT64, parse_mvcrr_cmd

import mvgstudy as mvg
from mvgstudy._bootstrap import run_dstudy_bootstrap_api, run_gstudy_bootstrap
from mvgstudy._crr import run_crr
from mvgstudy._dstudy import run_dstudy
from mvgstudy._errors import MvgstudyError

pytestmark = pytest.mark.filterwarnings("ignore::RuntimeWarning")

FIXTURES = load_fixtures("v16")


def _opt(cmd: str, name: str):
    m = re.search(rf"\b{name}\(([^)]*)\)", cmd)
    return m.group(1).strip() if m else None


def _boot_name(eff: str, i: int) -> str:
    name = "emcp_table_" + eff.replace("#", "_").replace("|", "_")
    return name if len(name) <= 32 else f"emcp_table_{i}"


# --------------------------------------------------------------------------------------
# Part 1: replay of the v16 fixtures
# --------------------------------------------------------------------------------------
def _fit(fx, call):
    eng = fit_engine(gstudy_sample(call.cmd, fx.data()), gstudy_equation(call.cmd),
                     gstudy_missing(call.cmd))
    obj = {f"emcp{i}": np.asarray(eng.covcomps[f"emcp{i}"], float)
           for i in range(1, len(eng.effects) + 1)}
    obj.update(P=np.asarray(eng.P, float), df=np.asarray(eng.df, float).reshape(-1, 1),
               cp_solved=float(eng.cp_solved), effects=" ".join(eng.effects),
               varlist=" ".join(eng.varlist), N=float(eng.Y_data.shape[0]),
               npsd=float(eng.npsd), missing=eng.missing_rule, method=eng.method_,
               n_pair=np.asarray(eng.n_pair, float),
               pair_method=np.asarray(eng.pair_method, float))
    if eng.missing_rule == "pairwise":
        obj["df_outcome"] = np.asarray(eng.df_outcome, float)
    if "bootstrap" in call.cmd:
        reps, seed = int(_opt(call.cmd, "reps")), int(_opt(call.cmd, "seed"))
        bu_opt = _opt(call.cmd, "bootunit")
        bu = bu_opt.split() if bu_opt else [
            eng.effects[0].replace("|", " ").replace("#", " ").split()[0]]
        res = resampler(eng, bu)
        ns = np.concatenate([np.full(n, n) for n in res.block_sizes]).astype(float)
        u = _MT64(seed).uniforms(reps * len(ns)).reshape(reps, len(ns))
        idx = (np.ceil(u * ns) - 1).astype(np.int64)
        out = run_gstudy_bootstrap(eng, reps=reps, ci_level=95, seed=None,
                                   bootunit=bu_opt and bu, indices=idx)
        for i, eff in enumerate(eng.effects, start=1):
            obj[_boot_name(eff, i)] = out["boot_tables"][eff]
    return eng, obj


def _dstudy(eng, call):
    kw = parse_dstudy_cmd(call.cmd, call.extra.get("inputs"))
    res = run_dstudy(eng, **kw)
    obj = {name: np.asarray(m, float) for name, m in res["projections"].items()}
    if "bootstrap" in call.cmd:
        tabs = run_dstudy_bootstrap_api(res["engine"], errortype=kw["errortype"],
                                        ci_level=95)
        obj.update({f"dboot_{v}": t for v, t in tabs.items()})
    return obj


def _crr(eng, data, call):
    res = run_crr(eng, data=data, **parse_mvcrr_cmd(call.cmd))
    obj: dict = dict(res["values"])
    obj["object"] = res["object"]
    obj["avar"], obj["jvar"], obj["pvar"] = res["avar"], res["jvar"], res["pvar"]
    obj["nfacet"] = " ".join(f"{f} {n:g}" for f, n in res["nfacet"].items())
    if res["fix"]:
        obj["fix"] = " ".join(f"{f} {n}" for f, n in res["fix"].items())
    for name in ("components", "covcomps", "errors", "sampvar"):
        if res.get(name) is not None:
            obj[name] = res[name]
    if res.get("table") is not None:
        obj["crr_table"] = res["table"]
    return obj


def _equal(got, want, rtol) -> bool:
    if isinstance(want, str):
        return str(got).split() == want.split()
    g = got.to_numpy(dtype=float) if hasattr(got, "to_numpy") else np.asarray(
        np.nan if got is None else got, float)
    w = want.to_numpy(dtype=float) if hasattr(want, "to_numpy") else np.asarray(
        np.nan if want is None else want, float)
    if g.shape != w.shape or not np.array_equal(np.isnan(g), np.isnan(w)):
        return False
    fin = np.isfinite(w)
    scale = max(1.0, float(np.abs(w[fin]).max())) if fin.any() else 1.0
    return bool(fin.sum() == 0 or np.abs(g[fin] - w[fin]).max() / scale <= max(rtol, ATOL))


def _stata(call) -> dict:
    out: dict = {p.stem: call.matrix(p.stem) for p in call.path.glob("*.csv")}
    out.update({k: v for k, v in call.scalars().items() if k not in DEPRECATED})
    out.update(call.macros())
    return out


@pytest.mark.parametrize("fx", FIXTURES, ids=[f.id for f in FIXTURES])
def test_replay_v16(fx):
    eng = data = None
    rtol = RTOL
    for call in fx.calls:
        kind = call.cmd.split(",")[0].split()[0]
        try:
            if kind == "mvgstudy":
                new, obj = _fit(fx, call)
            elif kind == "mvdstudy":
                obj = _dstudy(eng, call)
            else:
                obj = _crr(eng, data, call)
            err = None
        except (MvgstudyError, ValueError) as exc:
            err = exc
        if call.rc != 0:
            assert err is not None and getattr(err, "rc", None) == call.rc, \
                (fx.id, call.id, call.rc, err)
            continue
        assert err is None, (fx.id, call.id, err)
        if kind == "mvgstudy":
            eng, data = new, gstudy_sample(call.cmd, fx.data())
            rtol = RTOL_SOLVE if int(call.scalars().get("cp_solved", 0)) else RTOL
        want = _stata(call)
        assert set(want) == set(obj), (fx.id, call.id, set(want) ^ set(obj))
        bad = [k for k in want if not _equal(obj[k], want[k], rtol)]
        assert not bad, (fx.id, call.id, bad)


def test_v16_family_present():
    assert len(FIXTURES) >= 19
    calls = [c for f in FIXTURES for c in f.calls]
    assert any("missing(pairwise)" in c.cmd and "bootstrap" in c.cmd for c in calls)
    assert any(c.cmd.startswith("mvcrr") and "n0var" in c.cmd for c in calls)


# --------------------------------------------------------------------------------------
# Part 2: public API
# --------------------------------------------------------------------------------------
EQ = "x1 x2 = p#i#h"


@pytest.fixture(scope="module")
def df():
    return mvg.load_example("mvgstudyexampledata")


def _with_missing(df, seed=1, rate=0.2):
    rng = np.random.default_rng(seed)
    d = df.copy()
    d.loc[rng.random(len(d)) < rate, "x1"] = np.nan
    d.loc[rng.random(len(d)) < rate, "x2"] = np.nan
    return d


def test_missing_option_validated(df):
    with pytest.raises(mvg.MvgstudyError) as ei:
        mvg.gstudy(df, EQ, missing="available")
    assert ei.value.rc == 198


def test_listwise_is_default_and_fields(df):
    g = mvg.gstudy(df, EQ)
    assert g.missing == "listwise" and g.method == "anova" and g.df_outcome is None
    assert (g.pair_method.to_numpy() == 0).all()
    assert (g.n_pair.to_numpy() == len(df)).all()


def test_pairwise_equals_listwise_on_complete_data(df):
    a = mvg.gstudy(df, EQ)
    b = mvg.gstudy(df, EQ, missing="pairwise")
    assert any("pairwise equals listwise" in n for n in b.notes)
    for e in a.effects:
        np.testing.assert_allclose(b.covcomps[e], a.covcomps[e], rtol=1e-12, atol=1e-14)
    d = df.copy()
    d.loc[[0, 1], ["x1", "x2"]] = np.nan          # rows with every outcome missing
    c = mvg.gstudy(d, EQ, missing="pairwise")
    assert c.n_obs == len(df) - 2 and c.n_dropped == 2
    assert c.method == "TP"


def test_pairwise_result_fields(df):
    d = _with_missing(df)
    g = mvg.gstudy(d, EQ, missing="pairwise")
    assert g.method == "pairwise" and not g.balanced and g.cp_solved
    pm = g.pair_method.to_numpy()
    assert pm[0, 0] == 1 and pm[1, 1] == 1 and pm[0, 1] == 2
    npair = g.n_pair.to_numpy()
    assert npair[0, 0] == d["x1"].notna().sum()
    assert npair[0, 1] == (d["x1"].notna() & d["x2"].notna()).sum()
    assert list(g.df_outcome.columns) == ["x1", "x2"]
    assert list(g.df_outcome.index) == g.effects


def test_pairwise_shift_invariant(df):
    d = _with_missing(df, seed=3)
    a = mvg.gstudy(d, EQ, missing="pairwise")
    s = d.copy()
    s["x1"] = s["x1"] + 1e4
    s["x2"] = s["x2"] - 500.0
    b = mvg.gstudy(s, EQ, missing="pairwise")
    for e in a.effects:
        np.testing.assert_allclose(b.covcomps[e], a.covcomps[e], rtol=1e-7, atol=1e-9)


def test_pairwise_errors():
    rows = [(p, i) for p in range(1, 11) for i in range(1, 5)]
    d = pd.DataFrame(rows, columns=["p", "i"])
    rng = np.random.default_rng(9)
    d["x1"] = np.where(d["i"] <= 2, rng.normal(size=len(d)), np.nan)
    d["x2"] = np.where(d["i"] >= 3, rng.normal(size=len(d)), np.nan)
    d["x3"] = np.nan
    with pytest.raises(mvg.MvgstudyError) as ei:
        mvg.gstudy(d, "x1 x3 = p i p#i", missing="pairwise")
    assert ei.value.rc == 2000
    with pytest.raises(mvg.MvgstudyError) as ei:
        mvg.gstudy(d, "x1 x2 = p i p#i", missing="pairwise")
    assert ei.value.rc == 2000 and "never observed on the same row" in str(ei.value)


def test_pairwise_bootstrap_skips_replicates_without_an_outcome():
    rows = [(p, i) for p in range(1, 21) for i in range(1, 11)]
    d = pd.DataFrame(rows, columns=["p", "i"])
    rng = np.random.default_rng(5)
    d["x1"] = rng.normal(size=len(d)) + d["p"] / 10
    d["x3"] = np.where(d["p"] <= 2, rng.normal(size=len(d)), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = mvg.gstudy(d, "x1 x3 = p i p#i", missing="pairwise", bootstrap=True, reps=30,
                       seed=12)
    assert any("bootstrap reps needed a fallback" in n for n in g.notes)
    assert g.boot_tables["p"].shape == (4, 4)


def test_crr_pairwise_means_per_outcome():
    d = mvg.load_example("mvcrrexampledata")
    d = d[(d.p <= 120) & (d.l <= 6)].copy()
    rng = np.random.default_rng(2)
    d.loc[rng.random(len(d)) < 0.2, "Ahat"] = np.nan
    g = mvg.gstudy(d, "Ahat Jhat pihat = p l|p", missing="pairwise")
    c = g.crr(object="p", nfacet={"l": 4})
    assert c.values["Abar"] == pytest.approx(d["Ahat"].mean(), rel=1e-12)
    assert "crr_orth" not in c.values and "lambda_orth" not in c.values


def test_dstudy_bootstrap_valid_when_an_element_is_not_estimable():
    """Review finding (Stata 1.6.0 T15): x1 observed for one person only, so its components
    are not estimable on its rows; replicates must still be valid for x2 (validity comes from
    the stored means row, not emcp1[0])."""
    rows = [(p, i) for p in range(1, 31) for i in range(1, 9)]
    d = pd.DataFrame(rows, columns=["p", "i"])
    rng = np.random.default_rng(15)
    d["x2"] = rng.normal(size=len(d)) + d["p"] / 10 + d["i"] / 5
    d["x1"] = np.where(d["p"] == 1, rng.normal(size=len(d)), np.nan)
    g = mvg.gstudy(d, "x1 x2 = p i p#i", missing="pairwise", bootstrap=True, reps=40, seed=1,
                   bootunit="i")
    assert np.isfinite(g.boot_tables["p"].loc["x2_x2", "se"])
    assert not any("as few as 0 of 0" in n for n in g.notes)
    dd = g.dstudy(object="p", current=True, bootstrap=True)
    t = dd.boot_tables["x2"]
    assert np.isfinite(t["se"].to_numpy()).all() and np.isfinite(t["ci_lo"].to_numpy()).all()


def test_print_names_the_method(df):
    d = df.copy()
    d.loc[[3, 10], "x1"] = np.nan
    assert "analogous TP terms" in str(mvg.gstudy(d, EQ))
    text = str(mvg.gstudy(d, EQ, missing="pairwise"))
    assert "pairwise" in text and "pair_method" in text and "every outcome missing" not in text
    d.loc[[5], ["x1", "x2"]] = np.nan
    assert "(1 excluded: every outcome missing)" in str(mvg.gstudy(d, EQ, missing="pairwise"))
