"""Fixture manifest loader for the Stata baselines (format: baselines/FORMAT.md).

Fixtures are read from ``tests/baselines`` (trimmed set shipped with the package) or, when the
environment variable ``MVG_BASELINES`` points at the full Box export, from there.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# ---- tolerances (PLAN.md §3): the only place they are defined ----
RTOL = 1e-8
ATOL = 1e-10
RTOL_SOLVE = 1e-6  # Stata solves a linear system with a fallback

_HERE = Path(__file__).parent
_DEFAULT_FULL = _HERE.parent.parent / "baselines" / "out"


def baseline_root() -> Path:
    env = os.environ.get("MVG_BASELINES")
    if env:
        return Path(env)
    if _DEFAULT_FULL.is_dir():  # development tree in Box
        return _DEFAULT_FULL
    return _HERE / "baselines"


@dataclass
class Call:
    id: str
    cmd: str
    rc: int
    path: Path
    extra: dict = field(default_factory=dict)

    def scalars(self) -> dict:
        p = self.path / "scalars.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def macros(self) -> dict:
        p = self.path / "macros.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def matrix_names(self) -> list[str]:
        return sorted(p.stem for p in self.path.glob("*.csv"))

    def matrix(self, name: str) -> pd.DataFrame:
        return read_stata_matrix(self.path / f"{name}.csv")

    def stdout(self) -> str:
        p = self.path / "stdout.txt"
        return p.read_text(errors="replace") if p.exists() else ""


@dataclass
class Fixture:
    path: Path
    meta: dict

    @property
    def id(self) -> str:
        return self.meta["fixture_id"]

    @property
    def family(self) -> str:
        return self.meta["family"]

    @property
    def calls(self) -> list[Call]:
        out = []
        for c in self.meta.get("calls", []):
            extra = {k: v for k, v in c.items() if k not in ("id", "cmd", "rc")}
            out.append(Call(c["id"], c["cmd"], int(c.get("rc", 0)), self.path / c["id"], extra))
        return out

    def call(self, call_id: str) -> Call:
        for c in self.calls:
            if c.id == call_id:
                return c
        raise KeyError(call_id)

    def data(self) -> pd.DataFrame:
        p = self.path / "data.csv"
        want = self.meta.get("data_sha256")
        if not p.exists() and want:
            # trimmed set (dev/trim_baselines.py): each data set stored once as _data/<sha>.csv
            p = self.path.parent.parent / "_data" / f"{want}.csv"
        if want:
            got = hashlib.sha256(p.read_bytes()).hexdigest()
            if got != want:
                raise AssertionError(f"{self.id}: data.csv hash {got[:12]} != meta {want[:12]}")
        return pd.read_csv(p)


def read_stata_matrix(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, dtype={0: str})
    df.index = df.index.astype(str)
    return df.astype(float)


def load_fixtures(family: str | None = None) -> list[Fixture]:
    root = baseline_root()
    if not root.is_dir():
        return []
    fams = [root / family] if family else sorted(p for p in root.iterdir() if p.is_dir())
    out = []
    for fam in fams:
        if not fam.is_dir():
            continue
        for d in sorted(fam.iterdir()):
            m = d / "meta.json"
            if m.exists():
                out.append(Fixture(d, json.loads(m.read_text())))
    return out


def fixture_params(family: str, predicate=None):
    """``pytest.mark.parametrize`` arguments over a fixture family."""
    fx = [f for f in load_fixtures(family) if predicate is None or predicate(f)]
    return pytest.mark.parametrize("fx", fx, ids=[f.id for f in fx])


def assert_close(actual, expected, *, rtol=RTOL, atol=ATOL, what=""):
    a = np.asarray(actual, dtype=float)
    e = np.asarray(expected, dtype=float)
    assert a.shape == e.shape, f"{what}: shape {a.shape} != {e.shape}"
    np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, equal_nan=True, err_msg=what)
