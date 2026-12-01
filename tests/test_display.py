"""Snapshot tests of the printed form of the result objects (example data only)."""

from __future__ import annotations

from pathlib import Path

import pytest
from _snapshot_cases import CASES

SNAP = Path(__file__).parent / "data" / "snapshots"


@pytest.mark.parametrize("name", sorted(CASES))
def test_snapshot(name):
    obj = CASES[name]()
    expected = (SNAP / f"{name}.txt").read_text()
    assert str(obj) + "\n" == expected
    assert repr(obj) == str(obj)


def test_no_internal_references_in_output():
    import re
    for name, fn in CASES.items():
        text = str(fn())
        assert not re.search(r"mata|\.ado|\.sthlp|rc 198", text, re.I), name


def test_missing_values_print_as_dot():
    from mvgstudy._display import _num
    assert _num(float("nan"), 4) == "."
    assert _num(0.5, 4) == "0.5000"


def test_table_columns_align():
    text = str(CASES["gstudy_balanced"]())
    lines = [ln for ln in text.splitlines() if "|" in ln]
    assert len({ln.index("|") for ln in lines}) <= 2   # the bar sits in one column per table
    assert "p Component" in text and "h#i#p Component" in text


def test_notes_and_counts_are_shown():
    text = str(CASES["gstudy_missing_unbalanced"]())
    assert "3 excluded: missing outcome" in text
    assert "(note: unbalanced design detected" in text
    assert "Note:" not in text


def test_bootstrap_headers():
    g = str(CASES["gstudy_bootstrap"]())
    assert "Bootstrap: B=50, boot-p, 95% BCa CIs, seed 42" in g
    assert "Bootstrap Summary: p Component (95% BCa CI)" in g
    d = str(CASES["dstudy_bootstrap"]())
    assert "Bootstrap D-study: x1 (90% BCa CI)" in d
    c = str(CASES["crr_bootstrap"]())
    assert "Bootstrap Summary: CRR panel" in c


def test_crr_small_sample_warning_is_shown():
    assert "Warning: only 12 objects" in str(CASES["crr_small_sample"]())
