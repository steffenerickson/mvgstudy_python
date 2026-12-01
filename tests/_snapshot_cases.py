"""Cases whose printed form is stored under ``tests/data/snapshots``.

Used by ``test_display.py`` (asserts equality) and ``_make_snapshots.py`` (writes the files).
The cases use the shipped example data only.
"""

from __future__ import annotations

import mvgstudy as mvg


def _eq_all():
    return "x1 x2 = p#i#h"


def case_gstudy_balanced():
    return mvg.gstudy(mvg.load_example("mvgstudyexampledata"), _eq_all())


def case_gstudy_univariate_nested():
    df = mvg.load_example("mvgstudyexampledata")
    return mvg.gstudy(df[df["h"] == 1], "x1 = i|p")


def case_gstudy_missing_unbalanced():
    df = mvg.load_example("mvgstudyexampledata").copy()
    df.loc[[3, 10, 500], "x1"] = float("nan")
    return mvg.gstudy(df, _eq_all())


def case_gstudy_bootstrap():
    df = mvg.load_example("mvgstudyexampledata")
    return mvg.gstudy(df[df["h"] == 1], "x1 x2 = p#i", bootstrap=True, reps=50, seed=42)


def case_dstudy_current():
    return case_gstudy_balanced().dstudy(object="p", errortype="relative", current=True)


def case_dstudy_sweep_composite():
    return case_gstudy_balanced().dstudy(object="p", errortype="absolute", facetnum=[3, 2],
                                         weights=[0.6, 0.4])


def case_dstudy_fixed():
    return case_gstudy_balanced().dstudy(object="p", facetnum=[4], fix={"i": 6})


def case_dstudy_bootstrap():
    df = mvg.load_example("mvgstudyexampledata")
    g = mvg.gstudy(df[df["h"] == 1], "x1 x2 = p#i", bootstrap=True, reps=50, seed=42)
    return g.dstudy(object="p", facetnum=[2], bootstrap=True, ci_level=90)


def _crr_gstudy():
    return mvg.gstudy(mvg.load_example("mvcrrexampledata"), "Ahat Jhat pihat = p l|p")


def case_crr_standard():
    return _crr_gstudy().crr(object="p", nfacet={"l": 4})


def case_crr_realization_variance():
    return _crr_gstudy().crr(object="p", nfacet={"l": 4}, nu0=0.01, nu1=0.02, nutt=150)


def case_crr_crossed_fixed():
    plr = mvg.load_example("mvcrrexampledata_plr")
    g = mvg.gstudy(plr, "Ahat Jhat pihat = p l r p#l p#r l#r p#l#r")
    return g.crr(object="p", nfacet={"r": 2}, fix={"l": 4})


def case_crr_single_replication():
    df = mvg.load_example("mvcrrexampledata")
    one = df.groupby("p", as_index=False)[["Ahat", "Jhat", "pihat"]].mean()
    one["n0"], one["n1"] = 100, 50
    g = mvg.gstudy(one, "Ahat Jhat pihat = p")
    return g.crr(object="p", nl=4, nu0=0.01, nu1=0.02, nutt=150, n0var="n0", n1var="n1")


def case_crr_bootstrap():
    df = mvg.load_example("mvcrrexampledata")
    g = mvg.gstudy(df[df["p"] <= 200], "Ahat Jhat pihat = p l|p", bootstrap=True, reps=50,
                   seed=90210)
    return g.crr(object="p", nfacet={"l": 4}, bootstrap=True)


def case_crr_small_sample():
    df = mvg.load_example("mvcrrexampledata")
    return mvg.gstudy(df[df["p"] <= 12], "Ahat Jhat pihat = p l|p").crr(
        object="p", nfacet={"l": 4})


CASES = {
    name[len("case_"):]: fn for name, fn in sorted(globals().items())
    if name.startswith("case_") and callable(fn)
}
