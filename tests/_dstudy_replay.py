"""Shared replay helpers for the D-study / fixed-facet baseline tests."""

from __future__ import annotations

import re
from functools import lru_cache

import numpy as np
import pytest

from _harness import run_gstudy_engine
from conftest import ATOL, RTOL, RTOL_SOLVE, Fixture, load_fixtures
from mvgstudy._design import DesignError
from mvgstudy._dstudy import run_dstudy

FAMILIES = ("dstudy", "gap", "examples", "v152")


def _opt(cmd: str, name: str) -> str | None:
    m = re.search(rf"\b{name}\(([^)]*)\)", cmd)
    return m.group(1).strip() if m else None


def parse_dstudy_cmd(cmd: str, inputs: dict | None) -> dict:
    """Translate an ``mvdstudy`` command string into ``run_dstudy`` keyword arguments."""
    assert cmd.startswith("mvdstudy"), cmd
    opts = cmd.split(",", 1)[1] if "," in cmd else ""
    kw: dict = {"object": _opt(opts, "object"), "errortype": _opt(opts, "errortype"),
                "current": bool(re.search(r"\bcurrent\b", opts))}
    fnum = _opt(opts, "facetnum")
    kw["facetnum"] = ([int(float(x)) if float(x).is_integer() else float(x)
                       for x in fnum.split()] if fnum is not None else None)
    cw = _opt(opts, "compositeweights")
    if cw is not None:
        # Stata matrix names resolve through the call's recorded inputs; a name that was
        # never defined is passed through as a string (run_dstudy rejects it, rc 198)
        kw["weights"] = np.array(inputs[cw], dtype=float) if inputs and cw in inputs else cw
    kw["fix"] = _opt(opts, "fix")
    return kw


def dstudy_fixtures() -> list[Fixture]:
    out = []
    for fam in FAMILIES:
        for fx in load_fixtures(fam):
            if any(c.cmd.startswith("mvdstudy") for c in fx.calls):
                out.append(fx)
    return out


@lru_cache(maxsize=None)
def gstudy_engine(fx_id: str):
    fx = next(f for f in dstudy_fixtures() if f.id == fx_id)
    return run_gstudy_engine(fx)


def replay_cases(select) -> list:
    """(fixture, call) pairs for which ``select(call, kwargs)`` is true; skips bootstrap."""
    cases = []
    for fx in dstudy_fixtures():
        for c in fx.calls:
            if not c.cmd.startswith("mvdstudy") or "bootstrap" in c.cmd:
                continue
            if select(c, parse_dstudy_cmd(c.cmd, c.extra.get("inputs"))):
                cases.append((fx, c))
    return cases


def case_id(case) -> str:
    fx, c = case
    return f"{fx.id}::{c.id}"


def snapshot_equal(a, b) -> bool:
    """Deep structural equality (NaN-aware) of two engine states."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return (isinstance(a, np.ndarray) and isinstance(b, np.ndarray)
                and a.shape == b.shape and a.dtype == b.dtype
                and bool(np.array_equal(a, b, equal_nan=a.dtype.kind == "f")))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(snapshot_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(snapshot_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:
        return True
    return type(a) is type(b) and a == b if not hasattr(a, "__dict__") else \
        snapshot_equal(vars(a), vars(b))


def replay(fx: Fixture, c):
    """Run one call; return (result_or_None, error_or_None, maxabs, maxrel)."""
    try:
        eng = gstudy_engine(fx.id)
    except DesignError as exc:  # G-study input rejected by the (other agent's) design validation
        pytest.skip(f"{fx.id}: G-study engine cannot be built: {exc}")
    before = eng.copy()
    kw = parse_dstudy_cmd(c.cmd, c.extra.get("inputs"))
    err = res = None
    maxabs = maxrel = 0.0
    try:
        res = run_dstudy(eng, **kw)
    except ValueError as exc:  # StataRcError subclasses ValueError
        err = exc
    assert snapshot_equal(vars(eng), vars(before)), f"{fx.id}::{c.id}: G-study Engine mutated"
    if res is not None and c.rc == 0:
        sca = fx.call("g").scalars()
        rtol = RTOL_SOLVE if int(sca.get("cp_solved", 0)) else RTOL
        names = sorted(p.stem for p in c.path.glob("*.csv"))
        assert sorted(res["projections"]) == names, (sorted(res["projections"]), names)
        for name in names:
            want = c.matrix(name)
            got = res["projections"][name]
            assert list(want.columns) == res["colnames"], (list(want.columns), res["colnames"])
            assert got.shape == want.shape, (name, got.shape, want.shape)
            w = want.to_numpy()
            np.testing.assert_allclose(got, w, rtol=rtol, atol=ATOL * max(1.0, np.abs(w).max()),
                                       equal_nan=True, err_msg=f"{fx.id}::{c.id}::{name}")
            d = np.abs(got - w)
            maxabs = max(maxabs, float(np.nanmax(d)))
            with np.errstate(divide="ignore", invalid="ignore"):
                r = d / np.abs(w)
            r = r[np.isfinite(r)]
            if r.size:
                maxrel = max(maxrel, float(r.max()))
    return res, err, maxabs, maxrel
