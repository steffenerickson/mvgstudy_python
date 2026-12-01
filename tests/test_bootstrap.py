"""Bootstrap of G-study components and its D-study propagation.

Three layers (PLAN.md §3, RNG):

1. Exact, RNG-free (``tests/data/bootstrap_exact``, written by
   ``scratch/p9/p9_bootstrap_exact.do`` against Stata 1.5.2, commit 11c146b):
   * ``hand_*``: a replicate data set built by hand in Stata (joinby) from a fixed vector of
     draws, estimated with plain ``mvgstudy``; Python's replicate for the same draws must
     match.
   * ``stream_*``: a real Stata ``mvgstudy, bootstrap seed(s)`` (+ ``mvdstudy, bootstrap``)
     and the uniform stream ``runiform()`` yields after ``set seed s``.  Draws
     ``ceil(u n) - 1`` reproduce the whole Stata bootstrap, BCa tables included.
2. Structure on every bootstrap fixture (small reps): table names, row and column labels,
   point estimates, validation errors, reproducibility, the ``indices`` hook, and that the
   G-study estimates are untouched.
3. Distributional (``-m slow``): B = 2000 against Stata's B = 2000 fixtures.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _dstudy_replay import parse_dstudy_cmd, snapshot_equal
from _harness import gstudy_equation
from conftest import ATOL, RTOL, RTOL_SOLVE, load_fixtures, read_stata_matrix

import mvgstudy as mvg
from mvgstudy._bootstrap import (
    _jgrp,
    _Resampler,
    run_dstudy_bootstrap_api,
    run_gstudy_bootstrap,
)
from mvgstudy._design import prepare_input
from mvgstudy._dstudy import StataRcError, run_dstudy
from mvgstudy._engine import Engine
from mvgstudy._parse import parse_design

EXACT = Path(__file__).parent / "data" / "bootstrap_exact"
TOL_EXACT = 1e-8

pytestmark = pytest.mark.filterwarnings("ignore:Warning. BCa jackknife:RuntimeWarning")


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------
def fit(df: pd.DataFrame, equation: str) -> Engine:
    des = parse_design(equation)
    prep = prepare_input(df, des)
    eng = Engine()
    eng.quiet_ = 0
    eng.init_inputs_direct(prep.Y, prep.Z, des.effects, des.facets, prep.outcomes,
                           prep.facetlevels)
    eng.mvgstudy_main_routine()
    return eng


def table_name(eff: str) -> str:
    return "emcp_table_" + eff.replace("#", "_").replace("|", "_")


def boot_opts(cmd: str) -> dict:
    def opt(name):
        m = re.search(rf"\b{name}\(([^)]*)\)", cmd)
        return m.group(1).strip() if m else None
    out = {"reps": int(opt("reps") or 1000), "ci_level": float(opt("ci_level") or 95),
           "seed": int(opt("seed")) if opt("seed") else None, "bootunit": opt("bootunit")}
    return out


def resampler(eng: Engine, bootunit: list[str]) -> _Resampler:
    parents = eng._nesting_parents(bootunit[0], eng.effects) if len(bootunit) == 1 else []
    return _Resampler(eng.Z_data, [eng.facets.index(f) for f in bootunit], bool(parents),
                      [eng.facets.index(p) for p in parents])


def stata_draws(u: np.ndarray, block_sizes: list[int], reps: int) -> np.ndarray:
    """Mata draws position ceil(u * n) (1-based) per uniform; returned 0-based."""
    ns = np.concatenate([np.full(n, n) for n in block_sizes]).astype(float)
    U = u.reshape(reps, len(ns))
    return (np.ceil(U * ns) - 1).astype(np.int64)


def tie_alternatives(eng, boot_col, jack_col, theta, ci_alpha):
    """BCa limits for every resolution of replicates tied with theta up to rounding.

    A replicate that resamples every cluster once reproduces the original data in another
    row order; its estimate equals theta to ~1 ulp.  Since 1.5.2 (S25) such ties count one
    half in z0, so the alternatives normally coincide; kept as a guard for values near the
    1e-12 tie tolerance."""
    bc = boot_col[~np.isnan(boot_col)]
    jc = jack_col[~np.isnan(jack_col)]
    a = eng.bca_acceleration(jc, _jgrp(eng, jack_col))
    tie = np.flatnonzero(np.abs(bc - theta) <= 1e-12 * max(1.0, abs(theta)))
    alts = []
    for side in itertools.product((-1, 1), repeat=len(tie)):
        b2 = bc.copy()
        for t, s in zip(tie, side, strict=True):
            b2[t] = theta if s > 0 else np.nextafter(theta, -np.inf)
        alts.append(tuple(eng.bca_ci(b2, theta, a, ci_alpha)))
    return alts


# --------------------------------------------------------------------------------------
# 1a. hand-built replicates
# --------------------------------------------------------------------------------------
HAND = sorted(p for p in EXACT.glob("hand_*") if (p / "case.json").exists())
STREAM = sorted(p for p in EXACT.glob("stream_*") if (p / "case.json").exists())


@pytest.mark.parametrize("case", HAND, ids=[p.name for p in HAND])
def test_resampling_scheme_matches_hand_built_replicate(case):
    meta = json.loads((case / "case.json").read_text())
    eng = fit(pd.read_csv(case / "data.csv"), meta["equation"])
    idx = pd.read_csv(case / "indices.csv")["idx0"].to_numpy()[None, :]
    run_gstudy_bootstrap(eng, reps=1, ci_level=95, seed=None, bootunit=meta["bootunit"],
                         indices=idx)
    g_mac = json.loads((case / "g" / "macros.json").read_text())
    assert eng.effects == g_mac["effects"].split()
    for i in range(1, len(eng.effects) + 1):
        want = read_stata_matrix(case / "g" / f"emcp{i}.csv").to_numpy().reshape(-1)
        got = eng.boot_store[f"emcp{i}"][0]
        np.testing.assert_allclose(got, want, rtol=TOL_EXACT, atol=ATOL,
                                   err_msg=f"{case.name} emcp{i}")


# --------------------------------------------------------------------------------------
# 1b. full Stata bootstrap reproduced from its uniform stream
# --------------------------------------------------------------------------------------
def _stream_run(case):
    meta = json.loads((case / "case.json").read_text())
    eng = fit(pd.read_csv(case / "data.csv"), meta["equation"])
    bu = meta["bootunit"].split()
    res = resampler(eng, bu)
    assert res.n_draws == meta["ndraws"]
    u = pd.read_csv(case / "uniforms.csv")["u"].to_numpy()
    idx = stata_draws(u, res.block_sizes, meta["reps"])
    out = run_gstudy_bootstrap(eng, reps=meta["reps"], ci_level=95, seed=None, bootunit=bu,
                               indices=idx)
    return meta, eng, out


def _compare_table(got: pd.DataFrame, want: pd.DataFrame, alts=None, what=""):
    assert list(got.index) == list(want.index), what
    assert list(got.columns) == list(want.columns), what
    g, w = got.to_numpy(), want.to_numpy()
    np.testing.assert_allclose(g[:, :2], w[:, :2], rtol=TOL_EXACT, atol=ATOL, err_msg=what)
    for r in range(g.shape[0]):
        if np.allclose(g[r, 2:], w[r, 2:], rtol=TOL_EXACT, atol=ATOL):
            continue
        ok = alts is not None and any(np.allclose(a, w[r, 2:], rtol=TOL_EXACT, atol=ATOL)
                                      for a in alts[r])
        assert ok, f"{what} row {got.index[r]}: {g[r, 2:]} vs Stata {w[r, 2:]}"


@pytest.mark.parametrize("case", STREAM, ids=[p.name for p in STREAM])
def test_stata_bootstrap_reproduced_from_uniform_stream(case):
    meta, eng, out = _stream_run(case)
    ci_alpha = 0.05
    k = len(eng.varlist)
    for i, eff in enumerate(eng.effects, start=1):
        want = read_stata_matrix(case / "g" / f"{table_name(eff)}.csv")
        theta = np.asarray(eng.covcomps[f"emcp{i}"]).reshape(-1)
        alts = [tie_alternatives(eng, eng.boot_store[f"emcp{i}"][:, q],
                                 eng.jack_store[f"emcp{i}"][:, q], theta[q], ci_alpha)
                for q in range(k * k)]
        _compare_table(out["boot_tables"][eff], want, alts, what=f"{case.name} {eff}")
    for n, dcmd in enumerate([c for c in meta["dcalls"].split(";") if c], start=1):
        kw = parse_dstudy_cmd("mvdstudy, " + dcmd, None)
        d = run_dstudy(eng, **kw)
        tabs = run_dstudy_bootstrap_api(d["engine"], errortype=kw["errortype"], ci_level=95)
        for v, t in tabs.items():
            _compare_table(t, read_stata_matrix(case / f"d{n}" / f"dboot_{v}.csv"),
                           what=f"{case.name} d{n} {v}")


def test_stream_cases_present():
    assert len(HAND) >= 7 and len(STREAM) >= 6


# --------------------------------------------------------------------------------------
# 2. structure on every bootstrap fixture
# --------------------------------------------------------------------------------------
def _boot_fixtures():
    out = []
    for fam in ("bootstrap", "gap", "examples"):
        for fx in load_fixtures(fam):
            if any(c.cmd.startswith("mvgstudy") and "bootstrap" in c.cmd for c in fx.calls):
                out.append(fx)
    return out


BOOT_FX = _boot_fixtures()


def _replay_structure(fx, reps_override=None):
    """Replay the fixture's calls in order with small reps; return per-call comparisons."""
    data = fx.data()
    eng = None
    checked = 0
    for c in fx.calls:
        if c.cmd.startswith("mvgstudy"):
            eq = gstudy_equation(c.cmd)
            if "bootstrap" not in c.cmd:
                eng = fit(data, eq)
                continue
            o = boot_opts(c.cmd)
            if c.rc != 0:
                e2 = fit(data, eq)
                with pytest.raises(StataRcError):
                    run_gstudy_bootstrap(e2, reps=o["reps"], ci_level=o["ci_level"],
                                         seed=o["seed"], bootunit=o["bootunit"])
                continue
            eng = fit(data, eq)
            out = run_gstudy_bootstrap(eng, reps=reps_override or o["reps"],
                                       ci_level=o["ci_level"], seed=o["seed"] or 1,
                                       bootunit=o["bootunit"])
            names = sorted(p.stem for p in c.path.glob("emcp_table_*.csv"))
            assert sorted(table_name(e) for e in eng.effects) == names, (fx.id, c.id)
            sca = c.scalars()
            rtol = RTOL_SOLVE if int(sca.get("cp_solved", 0)) else RTOL
            for eff, t in out["boot_tables"].items():
                want = c.matrix(table_name(eff))
                assert list(t.index) == list(want.index)
                assert list(t.columns) == list(want.columns)
                np.testing.assert_allclose(t["estimate"], want["estimate"], rtol=rtol,
                                           atol=ATOL, err_msg=f"{fx.id} {c.id} {eff}")
            checked += 1
        elif c.cmd.startswith("mvdstudy") and "bootstrap" in c.cmd:
            kw = parse_dstudy_cmd(c.cmd, c.extra.get("inputs"))
            ci = re.search(r"ci_level\(([^)]*)\)", c.cmd)
            cl = float(ci.group(1)) if ci else 95
            if c.rc != 0:
                with pytest.raises(ValueError):
                    d = run_dstudy(eng, **kw)
                    run_dstudy_bootstrap_api(d["engine"], errortype=kw["errortype"],
                                             ci_level=cl)
                continue
            d = run_dstudy(eng, **kw)
            tabs = run_dstudy_bootstrap_api(d["engine"], errortype=kw["errortype"],
                                            ci_level=cl)
            names = sorted(p.stem for p in c.path.glob("dboot_*.csv"))
            assert sorted(f"dboot_{v}" for v in tabs) == names
            for v, t in tabs.items():
                want = c.matrix(f"dboot_{v}")
                assert list(t.index) == list(want.index)
                assert list(t.columns) == list(want.columns)
                np.testing.assert_allclose(t["estimate"], want["estimate"], rtol=RTOL,
                                           atol=ATOL, err_msg=f"{fx.id} {c.id} {v}")
            checked += 1
    return checked


@pytest.mark.parametrize("fx", BOOT_FX, ids=[f.id for f in BOOT_FX])
def test_tables_have_stata_shape(fx):
    if not (fx.path / fx.calls[0].id).is_dir() and fx.calls[0].rc == 0:
        pytest.skip(f"{fx.id}: Stata export incomplete")
    assert _replay_structure(fx, reps_override=25) >= 1


GAP_BOOT = [f for f in load_fixtures("gap")
            if f.id.startswith(("gap2", "gap3", "gap5b"))]


@pytest.mark.parametrize("fx", GAP_BOOT, ids=[f.id for f in GAP_BOOT])
def test_gap_bootstrap_assertions(fx):
    """gap2 (rank-deficient K in some replicates), gap3 (nested bootunit, unbalanced),
    gap5b: what test_gap*.do asserts -- every table returned, no missing SE, CIs ordered."""
    c = fx.calls[0]
    o = boot_opts(c.cmd)
    eng = fit(fx.data(), gstudy_equation(c.cmd))
    out = run_gstudy_bootstrap(eng, reps=o["reps"], ci_level=o["ci_level"], seed=o["seed"],
                               bootunit=o["bootunit"])
    assert sorted(table_name(e) for e in out["boot_tables"]) == sorted(
        p.stem for p in c.path.glob("emcp_table_*.csv"))
    for eff, t in out["boot_tables"].items():
        assert np.isfinite(t["se"]).all(), eff
        lo, hi = t["ci_lo"].to_numpy(), t["ci_hi"].to_numpy()
        both = np.isfinite(lo) & np.isfinite(hi)
        assert (lo[both] <= hi[both]).all(), eff
    if fx.id.startswith("gap3"):  # nested path and CP path in the same run
        assert not eng.is_bal
        assert any("nested within" in n for n in eng.notes)


def _d1():
    fx = next(f for f in load_fixtures("bootstrap") if f.id.startswith("D1_bal"))
    return fx, fit(fx.data(), gstudy_equation(fx.calls[0].cmd))


def test_point_estimates_unchanged():
    _, eng = _d1()
    before = eng.copy()
    run_gstudy_bootstrap(eng, reps=15, ci_level=95, seed=3, bootunit=None)
    for name in ("covcomps", "P", "df", "Y_data", "Z_data", "effects", "facets",
                 "facetlevels", "varlist", "is_bal", "cp_solved", "quiet_"):
        assert snapshot_equal(getattr(eng, name), getattr(before, name)), name


def test_seed_reproducible_and_seed_matters():
    _, eng = _d1()
    a = run_gstudy_bootstrap(eng.copy(), reps=20, ci_level=95, seed=11, bootunit="p")
    b = run_gstudy_bootstrap(eng.copy(), reps=20, ci_level=95, seed=11, bootunit="p")
    c = run_gstudy_bootstrap(eng.copy(), reps=20, ci_level=95, seed=12, bootunit="p")
    for eff in a["boot_tables"]:
        pd.testing.assert_frame_equal(a["boot_tables"][eff], b["boot_tables"][eff])
    assert not a["boot_tables"]["p"].equals(c["boot_tables"]["p"])
    assert a["bootunit"] == ["p"] and a["reps"] == 20 and a["seed"] == 11
    assert set(a) == {"boot_tables", "reps", "ci_level", "bootunit", "seed"}


def test_indices_hook():
    _, eng = _d1()
    res = resampler(eng, ["p"])
    n = res.n_draws
    ident = np.tile(np.arange(n), (3, 1))  # every cluster once -> the original data
    run_gstudy_bootstrap(eng, reps=3, ci_level=95, seed=None, bootunit="p", indices=ident)
    for i in range(1, len(eng.effects) + 1):
        np.testing.assert_allclose(eng.boot_store[f"emcp{i}"],
                                   np.tile(eng.covcomps[f"emcp{i}"].reshape(-1), (3, 1)),
                                   rtol=1e-12, atol=1e-14)
    with pytest.raises(ValueError):
        run_gstudy_bootstrap(eng, reps=2, ci_level=95, seed=None, bootunit="p", indices=ident)
    bad = ident.copy()
    bad[0, 0] = n
    with pytest.raises(ValueError):
        run_gstudy_bootstrap(eng, reps=3, ci_level=95, seed=None, bootunit="p", indices=bad)


def test_default_bootunit_and_store_shapes():
    _, eng = _d1()
    out = run_gstudy_bootstrap(eng, reps=7, ci_level=90, seed=1, bootunit=None)
    assert out["bootunit"] == [eng.effects[0].replace("|", " ").replace("#", " ").split()[0]]
    k = len(eng.varlist)
    n_p = int(eng.facetlevels[eng.facets.index("p")])
    for i in range(1, len(eng.effects) + 1):
        assert eng.boot_store[f"emcp{i}"].shape == (7, k * k)
        assert eng.jack_store[f"emcp{i}"].shape == (n_p, k * k)
    assert eng.boot_means.shape == (7, k) and eng.jack_pwmeans.shape == (n_p, k)
    assert eng.boot_B == 7 and eng.boot_ci_alpha == pytest.approx(0.10)


@pytest.mark.parametrize("kw", [dict(reps=0), dict(ci_level=0), dict(ci_level=100),
                                dict(bootunit="zz"), dict(bootunit="p zz")])
def test_validation(kw):
    _, eng = _d1()
    args = dict(reps=5, ci_level=95, seed=1, bootunit=None) | kw
    with pytest.raises(StataRcError) as exc:
        run_gstudy_bootstrap(eng, **args)
    assert exc.value.rc == 198


def test_dstudy_bootstrap_requires_gstudy_bootstrap():
    _, eng = _d1()
    d = run_dstudy(eng, object="p", errortype="relative", current=True)
    with pytest.raises(StataRcError):
        run_dstudy_bootstrap_api(d["engine"], errortype="relative", ci_level=95)


def test_dstudy_sweep_row_labels_and_truncation_note():
    _, eng = _d1()
    run_gstudy_bootstrap(eng, reps=30, ci_level=95, seed=5, bootunit=None)
    d = run_dstudy(eng, object="p", errortype="absolute", facetnum=[3])
    tabs = run_dstudy_bootstrap_api(d["engine"], errortype="absolute", ci_level=95)
    assert list(tabs["x1"].index) == [f"r{r}_{q}" for r in (1, 2, 3)
                                      for q in ("var_Delta", "var_tau", "phi")]
    # point estimates are the (untruncated) projections
    pr = d["projections"]["x1"]
    np.testing.assert_allclose(tabs["x1"]["estimate"].to_numpy(),
                               pr[:, -3:].reshape(-1), rtol=1e-14)
    assert d["engine"].ds_trunc_ == 0


def test_dstudy_bootstrap_with_fix_applies_augmentation():
    """fix(): each replicate's components are augmented like the point estimate (Stata
    1.5.2 behaviour; 1.5.1 mis-mapped them).  Check against a D-study run directly on each
    replicate's G-study components."""
    fx = next(f for f in load_fixtures("bootstrap") if f.id.startswith("D5_bal"))
    eng = fit(fx.data(), gstudy_equation(fx.calls[0].cmd))
    run_gstudy_bootstrap(eng, reps=12, ci_level=95, seed=9, bootunit=None)
    d = run_dstudy(eng, object="p", errortype="relative", current=True, fix={"h": 2})
    tabs = run_dstudy_bootstrap_api(d["engine"], errortype="relative", ci_level=95)
    k = len(eng.varlist)
    reps = []
    for b in range(12):
        e2 = eng.copy()
        for i in range(1, len(eng.effects) + 1):
            e2.covcomps[f"emcp{i}"] = eng.boot_store[f"emcp{i}"][b].reshape(k, k)
        e2.ds_trunc_ = 1  # replicate truncation, as inside the D-study bootstrap
        r = run_dstudy(e2, object="p", errortype="relative", current=True, fix={"h": 2})
        reps.append(r["projections"]["x1"][0, -3:])
    reps = np.array(reps)
    np.testing.assert_allclose(tabs["x1"]["se"].to_numpy(), reps.std(axis=0, ddof=1),
                               rtol=1e-10)


def test_public_api_roundtrip():
    fx, _ = _d1()
    g = mvg.gstudy(fx.data(), gstudy_equation(fx.calls[0].cmd), bootstrap=True, reps=20,
                   seed=4)
    assert set(g.boot_tables) == set(g.effects)
    d = g.dstudy("p", "relative", current=True, bootstrap=True)
    assert list(d.boot_tables["x1"].index) == ["var_delta", "var_tau", "erho2"]
    g2 = mvg.gstudy(fx.data(), gstudy_equation(fx.calls[0].cmd), bootstrap=True, reps=20,
                    seed=4)
    pd.testing.assert_frame_equal(g.boot_tables["p"], g2.boot_tables["p"])


# --------------------------------------------------------------------------------------
# 3. distributional (slow)
# --------------------------------------------------------------------------------------
B_SLOW = 2000
SEED_SLOW = 20261120
DIST_FX = [f for f in load_fixtures("bootstrap")
           if f.calls and (f.path / f.calls[0].id / "scalars.json").exists()
           and "mvgstudy" in f.calls[0].cmd]


def _sd_mcse(x: np.ndarray) -> float:
    """Monte Carlo SE of a bootstrap SD from B replicates: sd * sqrt((kurt - 1) / (4B))."""
    x = x[~np.isnan(x)]
    c = x - x.mean()
    m2 = np.mean(c ** 2)
    if m2 == 0:
        return 0.0
    kurt = np.mean(c ** 4) / m2 ** 2
    return math.sqrt(m2) * math.sqrt(max(kurt - 1, 0) / (4 * x.shape[0]))


def distributional_report(fx, *, B=B_SLOW, seed=SEED_SLOW):
    """z-scores of Python vs Stata: SE (4 MC SE band) and BCa limits (2 bootstrap SE band)."""
    c = fx.calls[0]
    o = boot_opts(c.cmd)
    eng = fit(fx.data(), gstudy_equation(c.cmd))
    out = run_gstudy_bootstrap(eng, reps=B, ci_level=o["ci_level"], seed=seed,
                               bootunit=o["bootunit"])
    rows = []
    rtol = RTOL_SOLVE if int(c.scalars().get("cp_solved", 0)) else RTOL

    def compare(label, got, want, reps_mat):
        np.testing.assert_allclose(got["estimate"], want["estimate"], rtol=rtol, atol=ATOL,
                                   err_msg=label)
        for q, rn in enumerate(got.index):
            se_mc = math.sqrt(2) * _sd_mcse(reps_mat[:, q])
            gse, wse = got["se"].iloc[q], want["se"].iloc[q]
            z_se = (gse - wse) / se_mc if se_mc > 0 else 0.0
            z_lo = (got["ci_lo"].iloc[q] - want["ci_lo"].iloc[q]) / wse if wse > 0 else 0.0
            z_hi = (got["ci_hi"].iloc[q] - want["ci_hi"].iloc[q]) / wse if wse > 0 else 0.0
            rows.append((label, rn, z_se, z_lo, z_hi))

    for i, eff in enumerate(eng.effects, start=1):
        compare(f"{fx.id} {eff}", out["boot_tables"][eff], c.matrix(table_name(eff)),
                eng.boot_store[f"emcp{i}"])
    for dc in fx.calls[1:]:
        if not dc.cmd.startswith("mvdstudy") or dc.rc != 0:
            continue
        kw = parse_dstudy_cmd(dc.cmd, dc.extra.get("inputs"))
        d = run_dstudy(eng, **kw)
        de = d["engine"]
        tabs = run_dstudy_bootstrap_api(de, errortype=kw["errortype"], ci_level=95)
        for v, t in tabs.items():
            # replicate values for the MC SE: recompute from the replicate stores
            raw = _dstudy_replicates(de, v)
            compare(f"{fx.id} {dc.id} {v}", t, dc.matrix(f"dboot_{v}"), raw)
    return rows


def _dstudy_replicates(de, v):
    """Per-replicate D-study quantities (n_rep x 3 n_rows), as run_dstudy_bootstrap forms
    them (no fix() here)."""
    k = len(de.varlist)
    m = len(de.effects)
    saved = {key: val for key, val in de.covcomps.items()}
    out = []
    de.ds_trunc_ = 1
    for b in range(int(de.boot_B)):
        if np.isnan(de.boot_store["emcp1"][b, 0]):
            continue
        for ei in range(1, m + 1):
            de.covcomps[f"emcp{ei}"] = de.boot_store[f"emcp{ei}"][b].reshape(k, k)
        de.mvdstudy_main_routine()
        pr = de.projections[v]
        out.append(pr[:, -3:].reshape(-1))
    de.ds_trunc_ = 0
    de.covcomps.update(saved)
    de.mvdstudy_main_routine()
    return np.array(out)


@pytest.mark.slow
@pytest.mark.parametrize("fx", DIST_FX, ids=[f.id for f in DIST_FX])
def test_distribution_matches_stata(fx):
    rows = distributional_report(fx)
    bad_se = [r for r in rows if abs(r[2]) > 4]
    bad_ci = [r for r in rows if abs(r[3]) > 2 or abs(r[4]) > 2]
    assert not bad_se, bad_se
    assert not bad_ci, bad_ci
