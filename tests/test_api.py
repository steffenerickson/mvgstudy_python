"""Public API behaviour: exceptions, argument forms and messages, result fields."""

from __future__ import annotations

import re
import warnings

import numpy as np
import pytest

import mvgstudy as mvg

EQ = "x1 x2 = p i h p#i p#h i#h p#i#h"


@pytest.fixture(scope="module")
def df():
    return mvg.load_example()


@pytest.fixture(scope="module")
def g(df):
    return mvg.gstudy(df, EQ)


@pytest.fixture(scope="module")
def gp():
    plr = mvg.load_example("mvcrrexampledata_plr")
    return mvg.gstudy(plr, "Ahat Jhat pihat = p l r p#l p#r l#r p#l#r")


def test_exception_hierarchy():
    for cls in (mvg.DesignError, mvg.EquationError, mvg.OptionError):
        assert issubclass(cls, mvg.MvgstudyError)
    assert issubclass(mvg.MvgstudyError, ValueError)


@pytest.mark.parametrize("call, cls, rc", [
    (lambda g, gp, df: g.dstudy("p"), mvg.OptionError, 198),
    (lambda g, gp, df: g.dstudy("p", facetnum=[0, 2]), mvg.OptionError, 125),
    (lambda g, gp, df: g.dstudy("p", current=True, weights=[1, 2, 3]), mvg.OptionError, 198),
    (lambda g, gp, df: g.dstudy("p", current=True, fix=4), mvg.OptionError, 198),
    (lambda g, gp, df: g.dstudy("q", current=True), mvg.OptionError, 198),
    (lambda g, gp, df: gp.crr(object="p", nfacet=4), mvg.OptionError, 198),
    (lambda g, gp, df: g.crr(object="p", current=True), mvg.OptionError, 198),
    (lambda g, gp, df: mvg.gstudy(df, EQ, bootstrap=True, reps=0), mvg.OptionError, 198),
    (lambda g, gp, df: mvg.gstudy(df, EQ, bootstrap=True, reps="a"), mvg.OptionError, 198),
    (lambda g, gp, df: mvg.gstudy(df, EQ, bootstrap=True, seed="x"), mvg.OptionError, 7),
    (lambda g, gp, df: mvg.gstudy(df, EQ, bootstrap=True, ci_level=95.5, reps=2),
     mvg.OptionError, 198),
    (lambda g, gp, df: mvg.gstudy(df, "x1 x2 = p i h p#i p#h p#i#h#"), mvg.EquationError, 198),
    (lambda g, gp, df: mvg.gstudy(df, "x1 = p q p#q"), mvg.DesignError, 111),
    (lambda g, gp, df: mvg.load_example("nope"), mvg.OptionError, 198),
])
def test_errors_are_public_with_rc_and_python_wording(g, gp, df, call, cls, rc):
    with pytest.raises(cls) as ei:
        call(g, gp, df)
    assert ei.value.rc == rc
    msg = str(ei.value)
    # no Stata command prefixes, option parentheses or Stata-only vocabulary
    assert not re.search(r"\b(mvgstudy|mvdstudy|mvcrr):", msg), msg
    assert not re.search(r"\b\w+\(\)", msg), msg
    assert not re.search(r"conformability|compositeweights|\brc\b", msg), msg


def test_fix_accepts_string_dict_and_sequence(g):
    a = g.dstudy("p", current=True, fix={"i": 4})
    b = g.dstudy("p", current=True, fix="i 4")
    c = g.dstudy("p", current=True, fix=["i", 4])
    assert a.fix == b.fix == c.fix == {"i": 4}
    for x in (b, c):
        np.testing.assert_allclose(x.projections["x1"].to_numpy(),
                                   a.projections["x1"].to_numpy())


def test_crr_effect_names_and_bootstrap_fields():
    df = mvg.load_example("mvcrrexampledata")
    gb = mvg.gstudy(df[df["p"] <= 60], "Ahat Jhat pihat = p l|p", bootstrap=True, reps=20,
                    seed=1)
    c = gb.crr(object="p", nfacet={"l": 4})
    assert list(c.components.index) == ["p", "l|p"]
    assert c.ci_level is None and c.reps is None
    cb = gb.crr(object="p", nfacet={"l": 4}, bootstrap=True, ci_level=90)
    assert cb.ci_level == 90 and cb.reps == 20
    assert "90% BCa CI, B=20" in str(cb)


def test_df_nonpositive_design_runs_and_notes(df):
    """S2 through the public API: no ContractError, no numpy warnings, one note."""
    d = df[(df.p <= 2) & (df.i <= 2) & (df.h == 1)].iloc[[0, 3]]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        gg = mvg.gstudy(d, "x1 = p i p#i")
    assert all(issubclass(x.category, RuntimeWarning) and "rank-deficient" in str(x.message)
               for x in w), [str(x.message) for x in w]
    assert np.isnan(gg.covcomps["p#i"].to_numpy()).all()
    est = [n for n in gg.notes if "not estimable" in n]
    assert len(est) == 1 and "components set to missing" in est[0]


def test_notes_are_normalised(df):
    d = df.copy()
    d.loc[[3, 10], "x1"] = np.nan
    gg = mvg.gstudy(d, EQ)
    assert all(not n.lower().startswith("note:") and "  " not in n for n in gg.notes)
    assert any(n.startswith("unbalanced design detected") and "TP terms" in n
               for n in gg.notes)


def test_empty_bootstrap_replicate_is_a_clean_error():
    """review_p13 F2: a replicate with no rows (bootunit levels that never co-occur) raises
    MvgstudyError rc 3301, as Stata exits r(3301), not a raw numpy error."""
    from pathlib import Path

    import pandas as pd
    d = pd.read_csv(Path(__file__).parent / "data" / "review_n3_unbal.csv")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(mvg.MvgstudyError) as ei:
            mvg.gstudy(d, "x1 x2 = p r h|r i|h|r p#r p#h|r p#i|h|r", bootstrap=True, reps=20,
                       seed=43, bootunit="r h")
    assert ei.value.rc == 3301


def test_skipped_jackknife_reps_are_reported():
    """S40: skipped jackknife reps are reported in a note.  Since 0.2.0 (TP terms) the
    review_n3 jackknife reps are no longer rank-deficient (Stata 1.6.0 moved its S40 test the
    same way), so the note is checked on the S28 data: 5 persons, 6 rows of p x i; leaving
    out person 1 leaves a rank-deficient TP system (1 of 5 jackknife reps skipped).  The
    jackknife is deterministic, so the seed does not matter."""
    import pandas as pd
    d = pd.DataFrame({"p": [1, 1, 2, 3, 4, 5], "i": [1, 2, 1, 2, 1, 2],
                      "x1": [0.5, -0.2, 1.1, 0.3, 1.9, 1.2],
                      "x2": [0.1, 0.7, -0.4, 0.2, 0.9, -1.0]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gg = mvg.gstudy(d, "x1 x2 = p i p#i", bootstrap=True, reps=40, seed=28, bootunit="p")
    assert any("1 of 5 jackknife reps needed a fallback estimator (rank-deficient system) or "
               "could not be estimated and were skipped" in n for n in gg.notes), gg.notes


def test_facetnum_non_integer_rc126(g):
    """review_p13 F3: Stata facetnum(2.5 ...) exits r(126); 0 or negative r(125)."""
    with pytest.raises(mvg.OptionError) as ei:
        g.dstudy("p", facetnum=[2.5, 3])
    assert ei.value.rc == 126
    with pytest.raises(mvg.OptionError) as ei:
        g.dstudy("p", facetnum=[0, 3])
    assert ei.value.rc == 125


def test_cp_solved_effect_with_nonpositive_df_is_not_a_contract_error():
    """/code-review: sparse p x i where the residual's observed-cell df is <= 0 but the
    CP-terms system is solved: Stata returns finite components (rc 0); so does Python."""
    import pandas as pd
    rows, rng = [], np.random.default_rng(0)
    for p, items in zip([1, 2, 3], [[1, 2], [1], [2, 3]], strict=True):
        rows += [(p, i, rng.normal()) for i in items]
    d = pd.DataFrame(rows, columns=["p", "i", "y"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gg = mvg.gstudy(d, "y = p#i")
    assert gg.cp_solved and gg.df["i#p"] <= 0
    assert np.isfinite(gg.covcomps["i#p"].to_numpy()).all()


def test_composite_with_non_psd_components_is_not_a_contract_error(df):
    """/code-review: a composite Rel. outside [0, 1] (w'Sigma w < 0) is reported, not raised."""
    sub = df[(df.p <= 8) & (df.i <= 3) & (df.h == 1)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gg = mvg.gstudy(sub, "x1 x2 = p i p#i")
        gg.dstudy("p", current=True, weights=[0.5, 0.5])  # must not raise


def test_bootunit_forms(df):
    with pytest.raises(mvg.OptionError, match=r"bootunit\(\) names a facet more than once") as ei:
        mvg.gstudy(df, EQ, bootstrap=True, reps=2, seed=1, bootunit=["p", "p"])
    assert ei.value.rc == 198  # S41, as Stata 1.5.2
    gg = mvg.gstudy(df, EQ, bootstrap=True, reps=2, seed=1, bootunit=[])
    assert gg.bootunit == ["p"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(mvg.MvgstudyError) as ei:  # Stata r(3301)
            mvg.gstudy(df[df.h == 1], "x1 = p#i#h", bootstrap=True, reps=5,
                       bootunit=["p", "h"])
    assert ei.value.rc == 3301


def test_facetnum_zero_d_array(g):
    a = g.dstudy("p", facetnum=np.array([4, 6]))
    b = g.dstudy("p", facetnum=[4, 6])
    np.testing.assert_allclose(a.projections["x1"].to_numpy(), b.projections["x1"].to_numpy())
    one = mvg.gstudy(mvg.load_example()[lambda x: x.h == 1], "x1 = p i p#i")
    c = one.dstudy("p", facetnum=np.array(4))
    d = one.dstudy("p", facetnum=4)
    np.testing.assert_allclose(c.projections["x1"].to_numpy(), d.projections["x1"].to_numpy())
