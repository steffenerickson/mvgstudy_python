"""Replay Stata calls from a baseline fixture on the Python engine (orchestrator-owned)."""

from __future__ import annotations

import operator
import re

import numpy as np
import pandas as pd

from conftest import RTOL, RTOL_SOLVE, ATOL, Fixture, assert_close
from mvgstudy._design import prepare_input
from mvgstudy._engine import Engine
from mvgstudy._errors import DesignError, OptionError
from mvgstudy._parse import parse_design

_GCMD = re.compile(r"^mvgstudy\s*\((?P<eq>[^)]*)\)\s*(?P<rest>.*)$")


_IF = re.compile(r"^if\s+(?P<var>\w+)\s*(?P<op><=|>=|==|!=|<|>)\s*(?P<val>[-+\d.eE]+)\s*(?:,.*)?$")
_OPS = {"<=": operator.le, ">=": operator.ge, "==": operator.eq, "!=": operator.ne,
        "<": operator.lt, ">": operator.gt}


def gstudy_equation(cmd: str) -> str:
    m = _GCMD.match(cmd.strip())
    if not m:
        raise ValueError(f"not an mvgstudy call: {cmd}")
    rest = m.group("rest").strip()
    if rest and not rest.startswith(",") and not _IF.match(rest):
        raise NotImplementedError(f"if/in form not supported by harness: {cmd}")
    return m.group("eq")


def gstudy_sample(cmd: str, df: pd.DataFrame) -> pd.DataFrame:
    """Apply a simple ``if <var> <op> <number>`` of an mvgstudy call (else return df)."""
    m = _GCMD.match(cmd.strip())
    rest = m.group("rest").strip() if m else ""
    mi = _IF.match(rest)
    if not mi:
        return df
    keep = _OPS[mi.group("op")](df[mi.group("var")], float(mi.group("val")))
    return df.loc[keep].reset_index(drop=True)


def gstudy_missing(cmd: str) -> str:
    """The missing() rule of an mvgstudy call (Stata abbreviations accepted)."""
    m = re.search(r"\bmiss(?:i|in|ing)?\(\s*([a-z]+)\s*\)", cmd)
    if not m:
        return "listwise"
    v = m.group(1)
    if "listwise".startswith(v):
        return "listwise"
    if "pairwise".startswith(v):
        return "pairwise"
    raise OptionError(198, f"missing() must be listwise or pairwise: {cmd}")


def fit_engine(df: pd.DataFrame, equation: str, missing: str = "listwise") -> Engine:
    """Fit a G-study engine as gstudy() does (raises like the API on err_rc)."""
    design = parse_design(equation)
    prep = prepare_input(df, design, missing=missing)
    eng = Engine()
    eng.quiet_ = 0
    eng.missing_rule = missing
    eng.init_inputs_direct(prep.Y, prep.Z, design.effects, design.facets, prep.outcomes,
                           prep.facetlevels)
    eng.mvgstudy_main_routine()
    if eng.err_rc:
        raise DesignError(eng.err_msg, rc=int(eng.err_rc))
    return eng


def run_gstudy_engine(fx: Fixture, call_id: str = "g") -> Engine:
    call = fx.call(call_id)
    return fit_engine(gstudy_sample(call.cmd, fx.data()), gstudy_equation(call.cmd),
                      gstudy_missing(call.cmd))


def compare_gstudy(eng: Engine, fx: Fixture, call_id: str = "g", rtol: float | None = None):
    """Compare every r() object of an mvgstudy call. Returns {name: max rel err}."""
    call = fx.call(call_id)
    mac, sca = call.macros(), call.scalars()
    errs: dict[str, float] = {}
    assert eng.effects == mac["effects"].split(), (eng.effects, mac["effects"])
    assert eng.varlist == mac["varlist"].split()
    assert int(eng.cp_solved) == int(sca["cp_solved"]), "cp_solved"
    tol = rtol if rtol is not None else (RTOL_SOLVE if int(sca["cp_solved"]) else RTOL)
    for i, _eff in enumerate(eng.effects, start=1):
        want = call.matrix(f"emcp{i}").to_numpy()
        got = np.asarray(eng.covcomps[f"emcp{i}"], dtype=float)
        assert_close(got, want, rtol=tol, atol=ATOL * max(1.0, np.abs(want).max()),
                     what=f"{fx.id} emcp{i}")
        errs[f"emcp{i}"] = _relerr(got, want)
    for name, got in (("P", eng.P), ("df", np.asarray(eng.df, dtype=float).reshape(-1, 1))):
        want = call.matrix(name).to_numpy()
        assert_close(np.asarray(got, dtype=float), want, rtol=RTOL, atol=ATOL,
                     what=f"{fx.id} {name}")
        errs[name] = _relerr(got, want)
    return errs


def _relerr(got, want) -> float:
    g = np.asarray(got, dtype=float)
    w = np.asarray(want, dtype=float)
    d = np.abs(g - w) / np.maximum(np.abs(w), 1e-300)
    d = d[np.isfinite(d)]
    return float(d.max()) if d.size else 0.0
