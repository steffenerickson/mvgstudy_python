"""mvcrr (projected construct-relevant reliability) against the Stata 1.5.2 baselines.

Every (fixture, mvcrr call) of ``baselines/out/mvcrr`` is replayed in order on one G-study
engine (``run_gstudy_engine``) and every non-deprecated r() object is compared.

Bootstrap fixtures are reproduced exactly: Stata 19's default RNG is the 64-bit Mersenne
Twister seeded by ``init_genrand64(seed)``; ``runiform()`` is its output scaled to [0, 1)
(to within 1 ulp; only ``ceil(u n)`` matters).  The G-study bootstrap therefore gets the
draws ``ceil(u n) - 1`` through the ``indices`` hook (as in ``test_bootstrap.py``), and
``r(crr_table)`` (estimates, SEs and BCa limits) is compared at the point-estimate
tolerance.

Error metric (``MAXERR``): relative error for scalars; for matrices the largest absolute
difference over the largest absolute entry, because the exported matrices carry about 12
significant digits for entries below 1e-4 (e.g. ``8.45726822565e-05``).

Not compared (deprecated, not ported; PLAN.md §0.4): ``r(crr_orth)``, ``r(lambda_orth)``,
``r(erho2_orth)`` (aliases of ``crr``, ``lambda``, ``erho2_cov``), and ``r(crr_bc)``,
``r(lambda_bc)``, ``r(varC)`` (never exported).  ``nl()`` is accepted in single-replication
mode only; standard-mode ``nl()`` calls are expected errors in the fixtures and stay errors.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from _harness import gstudy_sample, run_gstudy_engine
from mvgstudy._errors import OptionError
from conftest import ATOL, RTOL, RTOL_SOLVE, load_fixtures

from mvgstudy._bootstrap import _Resampler, run_gstudy_bootstrap
from mvgstudy._crr import run_crr
from mvgstudy._dstudy import StataRcError

pytestmark = pytest.mark.filterwarnings("ignore:Warning. BCa jackknife:RuntimeWarning")

DEPRECATED = {"crr_orth", "lambda_orth", "erho2_orth", "crr_bc", "lambda_bc", "varC"}
FIXTURES = load_fixtures("mvcrr") + [
    f for f in load_fixtures("v152") if any(c.cmd.startswith("mvcrr") for c in f.calls)]
P9_STREAMS = Path(__file__).parent / "data" / "bootstrap_exact"


# --------------------------------------------------------------------------------------
# Stata's mt64 uniform stream
# --------------------------------------------------------------------------------------
class _MT64:
    """MT19937-64 (Matsumoto & Nishimura reference ``init_genrand64`` / ``genrand64_int64``)."""

    _M64 = (1 << 64) - 1

    def __init__(self, seed: int) -> None:
        mt = [0] * 312
        mt[0] = seed & self._M64
        for i in range(1, 312):
            mt[i] = (6364136223846793005 * (mt[i - 1] ^ (mt[i - 1] >> 62)) + i) & self._M64
        self.mt, self.mti = mt, 312

    def next64(self) -> int:
        if self.mti >= 312:
            mt = self.mt
            for i in range(312):
                x = (mt[i] & 0xFFFFFFFF80000000) | (mt[(i + 1) % 312] & 0x7FFFFFFF)
                mt[i] = mt[(i + 156) % 312] ^ (x >> 1) ^ (0xB5026F5AA96619E9 if x & 1 else 0)
            self.mti = 0
        x = self.mt[self.mti]
        self.mti += 1
        x ^= (x >> 29) & 0x5555555555555555
        x ^= (x << 17) & 0x71D67FFFEDA60000
        x ^= (x << 37) & 0xFFF7EEE000000000
        x ^= x >> 43
        return x

    def uniforms(self, n: int) -> np.ndarray:
        return np.array([(self.next64() >> 11) * 2.0 ** -53 for _ in range(n)])


def stata_draws(seed: int, block_sizes: list[int], reps: int) -> np.ndarray:
    ns = np.concatenate([np.full(n, n) for n in block_sizes]).astype(float)
    u = _MT64(seed).uniforms(reps * len(ns)).reshape(reps, len(ns))
    return (np.ceil(u * ns) - 1).astype(np.int64)


P9 = sorted(p for p in P9_STREAMS.glob("stream_*") if (p / "case.json").exists())


@pytest.mark.parametrize("case", P9, ids=[p.name for p in P9])
def test_mt64_reproduces_stata_runiform(case):
    """The generator matches the uniform streams exported from Stata in P9."""
    meta = json.loads((case / "case.json").read_text())
    u = pd.read_csv(case / "uniforms.csv")["u"].to_numpy()
    got = _MT64(meta["seed"]).uniforms(u.shape[0])
    np.testing.assert_allclose(got, u, rtol=0, atol=3e-16)
    for n in (2, 3, 7, 12, 30, 60, 1000):  # the draws a bootstrap would use
        assert (np.ceil(got * n) == np.ceil(u * n)).all()


# --------------------------------------------------------------------------------------
# command parsing
# --------------------------------------------------------------------------------------
def _opt(cmd: str, name: str):
    m = re.search(rf"\b{name}\(([^)]*)\)", cmd)
    return m.group(1).strip() if m else None


def _flag(cmd: str, name: str) -> bool:
    return re.search(rf"(?<![\w(]){name}(?![\w(])", cmd.split(",", 1)[1]) is not None


def parse_mvcrr_cmd(cmd: str) -> dict:
    assert cmd.startswith("mvcrr,"), cmd
    kw: dict = {"object": _opt(cmd, "object")}
    for name in ("nfacet", "fix", "avar", "jvar", "pvar", "nu0", "nu1", "nutt", "sigmae",
                 "n0var", "n1var", "rho_lp"):
        v = _opt(cmd, name)
        if v is not None:
            kw[name] = v
    nl = _opt(cmd, "nl")
    if nl is not None:
        kw["nl"] = int(nl)
    ci = _opt(cmd, "ci_level")
    if ci is not None:
        kw["ci_level"] = float(ci)
    for flag in ("current", "pwmeans", "bootstrap"):
        if _flag(cmd, flag):
            kw[flag] = True
    # 1.6.0: biascorrect was removed (Stata: unknown option, rc 198; Python crr() has no
    # such argument)
    if _flag(cmd, "biascorrect"):
        raise OptionError(198, "option biascorrect not allowed (removed in 1.6.0)")
    return kw


def test_parse_mvcrr_cmd():
    kw = parse_mvcrr_cmd("mvcrr, object(p) nfacet(i 4 h 3) fix(i 5) current pwmeans "
                         "bootstrap ci_level(90) nl(4) rho_lp(1)")
    assert kw == {"object": "p", "nfacet": "i 4 h 3", "fix": "i 5", "current": True,
                  "pwmeans": True, "bootstrap": True, "ci_level": 90.0, "nl": 4,
                  "rho_lp": "1"}


# --------------------------------------------------------------------------------------
# replay
# --------------------------------------------------------------------------------------
def _relerr(got, want) -> float:
    """Largest absolute difference over the largest absolute entry (matrices)."""
    g = np.asarray(got, dtype=float)
    w = np.asarray(want, dtype=float)
    fin = np.isfinite(w) & np.isfinite(g)
    if not fin.any():
        return 0.0
    scale = float(np.abs(w[fin]).max())
    return float(np.abs(g[fin] - w[fin]).max()) / scale if scale > 0 else 0.0


def _gstudy(fx, call):
    eng = run_gstudy_engine(fx, call.id)
    if "bootstrap" not in call.cmd:
        return eng
    reps = int(_opt(call.cmd, "reps"))
    seed = int(_opt(call.cmd, "seed"))
    assert _opt(call.cmd, "bootunit") is None
    bu = [eng.effects[0].replace("|", " ").replace("#", " ").split()[0]]
    parents = eng._nesting_parents(bu[0], eng.effects)
    res = _Resampler(eng.Z_data, [eng.facets.index(bu[0])], bool(parents),
                     [eng.facets.index(p) for p in parents])
    idx = stata_draws(seed, res.block_sizes, reps)
    run_gstudy_bootstrap(eng, reps=reps, ci_level=95, seed=None, bootunit=bu, indices=idx)
    return eng


def _compare_frame(got: pd.DataFrame | None, want: pd.DataFrame, tol, what) -> float:
    assert got is not None, f"{what}: missing"
    # Python keeps the real effect names; Stata rownames write "_" for "#" and "|"
    got_idx = [str(x).replace("#", "_").replace("|", "_") for x in got.index]
    assert got_idx == list(want.index), (what, list(got.index), list(want.index))
    assert list(got.columns) == list(want.columns), (what, list(got.columns))
    w = want.to_numpy()
    np.testing.assert_allclose(got.to_numpy(), w, rtol=tol,
                               atol=ATOL * max(1e-3, np.nanmax(np.abs(w), initial=0)),
                               equal_nan=True, err_msg=what)
    return _relerr(got.to_numpy(), w)


def _compare_table(res, want: pd.DataFrame, tol, what) -> float:
    """r(crr_table): estimate and se at tol; BCa limits exact up to a tie with theta."""
    got = res["table"]
    assert got is not None and list(got.index) == list(want.index), what
    assert list(got.columns) == list(want.columns), what
    g, w = got.to_numpy(), want.to_numpy()
    np.testing.assert_allclose(g[:, :2], w[:, :2], rtol=tol, atol=ATOL, err_msg=what)
    for r in range(g.shape[0]):
        if np.allclose(g[r, 2:], w[r, 2:], rtol=tol, atol=ATOL):
            continue
        pytest.fail(f"{what} row {got.index[r]}: {g[r, 2:]} vs Stata {w[r, 2:]}")
    return _relerr(g, w)


def _close(a: float, b: float, tol: float) -> bool:
    if b is None:
        return a is None or math.isnan(a)
    return math.isclose(a, b, rel_tol=tol, abs_tol=ATOL * 1e-2)


MAXERR: dict[str, float] = {}


def _check_call(fx, call, res, tol) -> float:
    what = f"{fx.id}/{call.id}"
    sca, mac = call.scalars(), call.macros()
    worst = 0.0
    want_names = {k for k in sca if k not in DEPRECATED}
    assert set(res["values"]) == want_names, (what, set(res["values"]) ^ want_names)
    for k in want_names:
        got, want = res["values"][k], sca[k]
        # d_eps: S16 computes d(eps) as an exact product; Stata 1.5.1 returns
        # strofreal(exp(sum(ln n))) (%9.0g), equal to the product in every fixture here,
        # and differences in the quantities divided by it are at most ~1 ulp.
        assert _close(got, want, tol), f"{what} r({k}): {got!r} vs Stata {want!r}"
        if want is not None and want != 0:
            worst = max(worst, abs(got - want) / abs(want))
    # macros
    assert res["object"] == mac["object"]
    assert (res["avar"], res["jvar"], res["pvar"]) == (mac["avar"], mac["jvar"], mac["pvar"])
    nf = " ".join(f"{f} {n:g}" for f, n in res["nfacet"].items())
    assert nf == mac.get("nfacet", ""), (what, nf, mac.get("nfacet"))
    fx_str = " ".join(f"{f} {n}" for f, n in res["fix"].items())
    assert fx_str == " ".join(mac.get("fix", "").split()), (what, fx_str)
    # matrices
    names = set(call.matrix_names())
    for nm, key in (("components", "components"), ("covcomps", "covcomps"),
                    ("errors", "errors"), ("sampvar", "sampvar")):
        if nm in names:
            worst = max(worst, _compare_frame(res[key], call.matrix(nm), tol, f"{what} {nm}"))
        else:
            assert res[key] is None, f"{what}: Python returns {nm}, Stata does not"
    if "crr_table" in names:
        worst = max(worst, _compare_table(res, call.matrix("crr_table"), tol,
                                          f"{what} crr_table"))
    else:
        assert res["table"] is None
    assert res["single_replication"] == ("sampvar" in names)
    return worst


@pytest.mark.parametrize("fx", FIXTURES, ids=[f.id for f in FIXTURES])
def test_mvcrr_replay(fx):
    data = fx.data()
    eng = None
    tol = RTOL
    n_checked = 0
    for call in fx.calls:
        if call.cmd.startswith("mvgstudy"):
            if call.rc != 0:
                continue
            eng = _gstudy(fx, call)
            data = gstudy_sample(call.cmd, fx.data())
            tol = RTOL_SOLVE if int(call.scalars().get("cp_solved", 0)) else RTOL
            continue
        if call.cmd.startswith("mata") and "drop c" in call.cmd:
            eng = None
            continue
        assert call.cmd.startswith("mvcrr"), call.cmd
        kw = parse_mvcrr_cmd(call.cmd)
        before = None if eng is None else eng.copy()
        if call.rc != 0:
            with pytest.raises(StataRcError) as ei:
                run_crr(eng, data=data, **kw)
            assert ei.value.rc == call.rc, (fx.id, call.id, ei.value)
        else:
            res = run_crr(eng, data=data, **kw)
            err = _check_call(fx, call, res, tol)
            MAXERR[f"{fx.id}/{call.id}"] = err
        n_checked += 1
        if before is not None:  # the G-study engine is never mutated
            assert eng.effects == before.effects and eng.facets == before.facets
            for key, v in before.covcomps.items():
                assert np.array_equal(eng.covcomps[key], v)
            assert eng.aug_w is None or eng.aug_w.size == 0
    assert n_checked >= 1


def test_fixture_family_present():
    assert len(FIXTURES) >= 20


# --------------------------------------------------------------------------------------
# corrections of Stata behaviour (STATA_FIXES.md) and API checks
# --------------------------------------------------------------------------------------
def _fx(fid):
    return next(f for f in FIXTURES if f.id == fid)


def test_s16_d_eps_exact_product():
    fx = _fx("t15_fix_augmentation")
    eng = run_gstudy_engine(fx, "g")
    res = run_crr(eng, object="p", nfacet={"i": 7, "h": 3}, sigmae=0.01)
    assert res["values"]["d_eps"] == 21.0
    assert res["values"]["err_zc"] == pytest.approx(
        0.01 / 21 + float(res["errors"]["err_zc"].sum()), rel=1e-13)


def test_s13_fix_target_matched_by_facet_set():
    """A design spelled with inconsistent token orders gives the same CRR under fix()."""
    fx = _fx("t15_fix_augmentation")
    data = fx.data()
    from mvgstudy._design import prepare_input
    from mvgstudy._engine import Engine
    from mvgstudy._parse import parse_design

    def fit(eq):
        des = parse_design(eq)
        prep = prepare_input(data, des)
        e = Engine()
        e.init_inputs_direct(prep.Y, prep.Z, des.effects, des.facets, prep.outcomes,
                             prep.facetlevels)
        e.mvgstudy_main_routine()
        return e

    a = run_crr(fit("Ahat Jhat pihat = p i h p#i p#h i#h p#i#h"), object="p",
                nfacet={"h": 3}, fix={"i": 5})
    b = run_crr(fit("Ahat Jhat pihat = p i h p#i h#p i#h p#i#h"), object="p",
                nfacet={"h": 3}, fix={"i": 5})
    for k, v in a["values"].items():
        assert b["values"][k] == pytest.approx(v, rel=1e-10, abs=1e-14), k
    assert list(b["components"].index) == ["p", "h#p"]  # spelling as written
    with pytest.raises(StataRcError) as ei:
        run_crr(fit("Ahat Jhat pihat = p i h p#i p#h i#h p#i#h"), object="p",
                nfacet={"h": 3}, fix="i 5 i 6")
    assert ei.value.rc == 198


def test_s26_pwmeans_with_fix_uses_object_column():
    """pwmeans under fix() groups by the object's data column (Stata 1.5.1 used the
    position in the reduced facet list, here facet i)."""
    fx = _fx("t15_fix_augmentation")
    data = fx.data()
    rng = np.random.default_rng(5)
    drop = rng.choice(len(data), size=40, replace=False)
    sub = data.drop(index=data.index[drop]).reset_index(drop=True)
    from mvgstudy._design import prepare_input
    from mvgstudy._engine import Engine
    from mvgstudy._parse import parse_design
    des = parse_design("Ahat Jhat pihat = p i h p#i p#h i#h p#i#h")
    prep = prepare_input(sub, des)
    eng = Engine()
    eng.init_inputs_direct(prep.Y, prep.Z, des.effects, des.facets, prep.outcomes,
                           prep.facetlevels)
    eng.mvgstudy_main_routine()
    res = run_crr(eng, object="p", nfacet={"h": 3}, fix={"i": 5}, pwmeans=True)
    pcol = eng.facets.index("p")
    want = eng._pw_means(eng.Y_data, eng.Z_data[:, pcol])
    assert res["values"]["Abar"] == pytest.approx(want[0], rel=1e-13)
    assert res["values"]["mupi"] == pytest.approx(want[2], rel=1e-13)


def test_api_forms_and_no_mutation():
    fx = _fx("t15_fix_augmentation")
    eng = run_gstudy_engine(fx, "g")
    snap = eng.copy()
    a = run_crr(eng, object="p", nfacet="i 4 h 3")
    b = run_crr(eng, object="p", nfacet={"i": 4, "h": 3})
    c = run_crr(eng, object="p", nfacet=["h", 3, "i", 4])
    assert a["values"] == b["values"] == c["values"]
    assert a["nfacet"] == {"h": 3.0, "i": 4.0}
    assert eng.effects == snap.effects and eng.aug_w is None
    with pytest.raises(StataRcError) as ei:
        run_crr(None, object="p")
    assert ei.value.rc == 301


def test_single_replication_needs_matching_rows():
    fx = _fx("t09_single_replication")
    eng = run_gstudy_engine(fx, "g")
    data = fx.data()
    kw = dict(object="tid", nl=4, nu0=.01, nu1=.02, nutt=150, n0var="n0", n1var="n1")
    with pytest.raises(StataRcError) as ei:
        run_crr(eng, data=data.iloc[:-1], **kw)
    assert ei.value.rc == 198
    with pytest.raises(StataRcError) as ei:
        run_crr(eng, data=data, **{**kw, "n0var": "nope"})
    assert ei.value.rc == 111
    arr = run_crr(eng, **{**kw, "n0var": data["n0"].to_numpy(),
                          "n1var": data["n1"].to_numpy()})
    col = run_crr(eng, data=data, **kw)
    assert arr["values"] == col["values"]
    with pytest.raises(StataRcError):
        run_crr(eng, object="tid", nu0=.01, nu1=.02, nutt=150, n0var="n0", n1var="n1",
                data=data)  # nl missing
