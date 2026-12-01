"""D-study replay against the Stata baselines (dstudy, gap, examples families)."""

from __future__ import annotations

import numpy as np
import pytest

from _dstudy_replay import case_id, parse_dstudy_cmd, replay, replay_cases
from mvgstudy._dstudy import StataRcError, extract_bracket_numbers, rowwise_nonzero_product

# Known Stata defects not reproduced (port-bug policy: fixed in Stata first); none at present
_STATA_DEFECTS: dict[str, str] = {}
CASES = [
    pytest.param(x, marks=pytest.mark.xfail(reason=_STATA_DEFECTS[case_id(x)], strict=True))
    if case_id(x) in _STATA_DEFECTS else x
    for x in replay_cases(lambda c, kw: not kw["fix"])
]


@pytest.mark.parametrize("case", CASES, ids=[
    case_id(x.values[0]) if hasattr(x, "values") else case_id(x) for x in CASES])
def test_replay(case):
    fx, c = case
    res, err, _, _ = replay(fx, c)
    if c.rc == 0:
        assert err is None, f"{case_id(case)}: unexpected {err!r}"
        assert res is not None
    else:
        assert err is not None, f"{case_id(case)}: Stata rc={c.rc} but Python succeeded"
        assert isinstance(err, StataRcError) and err.rc == c.rc, (c.rc, err)


def test_cases_found():
    assert len(CASES) > 100


def test_parse_cmd():
    kw = parse_dstudy_cmd(
        "mvdstudy, object(p) errortype(relative) facetnum(4 3) compositeweights(w)",
        {"w": [[0.5], [0.5]]})
    assert kw["facetnum"] == [4, 3] and not kw["current"] and kw["weights"].shape == (2, 1)


def test_extract_bracket_numbers():
    out = extract_bracket_numbers(None, "i[3] h[12] p[1] ")
    assert out.tolist() == [3.0, 12.0, 1.0]
    assert extract_bracket_numbers(None, "").size == 0


def test_rowwise_nonzero_product():
    X = np.array([[2.0, 0.0, 3.0], [0.0, 0.0, 0.0], [4.0, 5.0, 0.0]])
    assert rowwise_nonzero_product(None, X).ravel().tolist() == [6.0, 1.0, 20.0]
