"""Parity: unbalanced G-study fixtures (CP-terms path) against Stata r()."""

from conftest import fixture_params
from _harness import compare_gstudy, run_gstudy_engine


def _unbal(f):
    return f.meta.get("balanced") is False and f.call("g").rc == 0


@fixture_params("gstudy", _unbal)
def test_unbalanced_parity(fx):
    compare_gstudy(run_gstudy_engine(fx), fx)
