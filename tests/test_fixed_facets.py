"""fix() D-study replay (dstudy/gap/examples) and unit checks of apply/restore_fixed_facets."""

from __future__ import annotations

import numpy as np
import pytest

from _dstudy_replay import case_id, gstudy_engine, replay, replay_cases, snapshot_equal
from mvgstudy._dstudy import StataRcError, run_dstudy

CASES = replay_cases(lambda c, kw: bool(kw["fix"]))


@pytest.mark.parametrize("case", CASES, ids=[case_id(x) for x in CASES])
def test_replay_fix(case):
    fx, c = case
    res, err, _, _ = replay(fx, c)
    if c.rc == 0:
        assert err is None, f"{case_id(case)}: unexpected {err!r}"
    else:
        assert isinstance(err, StataRcError) and err.rc == c.rc, (c.rc, err)


def test_cases_found():
    assert len(CASES) >= 30
    assert any(fx.id.startswith("gap1") for fx, _ in CASES)


def _fix_case(fid_prefix: str):
    for fx, c in CASES:
        if fx.id.startswith(fid_prefix) and c.rc == 0:
            return fx, c
    raise AssertionError(fid_prefix)


def test_apply_restore_roundtrip_and_aug_w():
    fx, c = _fix_case("D1_bal")  # effects p i p#i ; fix(i 5)
    eng = gstudy_engine(fx.id)
    e = eng.copy()
    e.apply_fixed_facets("p", ["i"], np.array([5.0]))
    assert e.effects == ["p", "p#i"][:1] or "i" not in e.effects
    m = len(eng.effects)
    assert e.aug_w.shape == (m, len(e.effects))
    # the augmented p#i residual absorbs nothing extra; p gets p#i/5
    k = eng.effects.index("p#i")
    j = e.effects.index("p")
    np.testing.assert_allclose(
        e.covcomps[f"emcp{j + 1}"],
        eng.covcomps["emcp1"] + eng.covcomps[f"emcp{k + 1}"] / 5.0)
    assert e.aug_w[k, j] == pytest.approx(1 / 5)
    assert e.facets == [f for f in eng.facets if f != "i"]
    e.restore_fixed_facets()
    assert e.effects == eng.effects and e.facets == eng.facets
    assert snapshot_equal(e.covcomps, eng.covcomps)
    assert e.aug_w.shape == (0, 0)


def test_input_engine_unchanged_by_fix():
    fx, c = _fix_case("gap1")
    eng = gstudy_engine(fx.id)
    before = eng.copy()
    run_dstudy(eng, object="p", errortype="relative", current=True, fix="i 6 h 4")
    assert snapshot_equal(vars(eng), vars(before))


@pytest.mark.parametrize("fix,msg", [("p 5", "object"), ("zz 5", "not found"),
                                     ("i", "map facet names to integers"), ("i 0", "positive"),
                                     ("i 2.5", "positive"), ("i x", "positive")])
def test_fix_errors(fix, msg):
    fx, _ = _fix_case("D1_bal")
    with pytest.raises(StataRcError, match=msg) as ei:
        run_dstudy(gstudy_engine(fx.id), object="p", errortype="relative", current=True, fix=fix)
    assert ei.value.rc == 198


def _v07c_engine():
    from _dstudy_replay import gstudy_engine
    return gstudy_engine("v07c_fix_token_order")


def test_fix_string_equals_dict():
    from mvgstudy._dstudy import run_dstudy
    eng = _v07c_engine()
    a = run_dstudy(eng, object="p", errortype="relative", current=True, fix="h 2")
    b = run_dstudy(eng, object="p", errortype="relative", current=True, fix={"h": 2})
    for k in a["projections"]:
        np.testing.assert_array_equal(a["projections"][k], b["projections"][k])


def test_fix_errors_leave_gstudy_unchanged_and_messages():
    from mvgstudy._dstudy import StataRcError, run_dstudy
    eng = _v07c_engine()
    before = (list(eng.effects), list(eng.facets), np.array(eng.facetlevels).copy())
    for kw, msg in [({"fix": "h 2 h 3"}, "more than once"),
                    ({"fix": "h abc"}, "positive integers"),
                    ({"fix": "h 2", "facetnum": [1, 2, 3], "current": False},
                     "has 3 value(s); expected 1 or")]:
        args = {"object": "p", "errortype": "relative", "current": True} | kw
        with pytest.raises(StataRcError) as ei:
            run_dstudy(eng, **args)
        assert ei.value.rc == 198 and msg in str(ei.value)
    assert before[0] == eng.effects and before[1] == eng.facets
    np.testing.assert_array_equal(before[2], eng.facetlevels)


def test_truncation_ignores_rounding_noise():
    from types import SimpleNamespace

    from mvgstudy._dstudy import errorprojections
    s = SimpleNamespace(ds_trunc_=1, ds_ntrunc_=0, uniqueffects=[], objmeasurevariance=1.0,
                        errorvariances=np.array([-1e-15, 1e-15, -0.5]), objmeasurement="p",
                        observe_only=0)
    errorprojections(s)
    assert s.ds_ntrunc_ == 1
    assert s.errorvariances.tolist() == [-1e-15, 1e-15, 0.0]
