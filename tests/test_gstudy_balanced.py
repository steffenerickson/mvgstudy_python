"""Parity: balanced G-study fixtures (SSCP path) against Stata r()."""

from conftest import fixture_params
from _harness import compare_gstudy, run_gstudy_engine


def _bal(f):
    return f.meta.get("balanced") is True and f.call("g").rc == 0


@fixture_params("gstudy", _bal)
def test_balanced_parity(fx):
    compare_gstudy(run_gstudy_engine(fx), fx)
