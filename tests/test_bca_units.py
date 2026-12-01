"""BCa formula on fixed replicate vectors (no RNG): Mata ``bca_acceleration`` / ``bca_ci``.

Oracle: ``baselines/out/bca_units`` (05_export_bca_units.do).  Edge cases below follow the
Mata 1.5.2 code (``bca_acceleration``, ``bca_ci``, ``_mvg_bca_prop_less``) branch by branch;
their expected values are derived from the stated rule, not typed-in numbers.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import pytest
from conftest import fixture_params, read_stata_matrix
from scipy.stats import norm

from mvgstudy._engine import Engine

RTOL_BCA = 1e-10


@pytest.fixture(scope="module")
def eng():
    return Engine()


@fixture_params("bca_units")
def test_bca_units_match_stata(fx, eng):
    theta = pd.read_csv(fx.path / "theta_hat.csv").to_numpy(dtype=float)[0]
    boot = pd.read_csv(fx.path / "boot.csv").to_numpy(dtype=float)
    jack = pd.read_csv(fx.path / "jack.csv").to_numpy(dtype=float)
    alpha = json.loads((fx.path / "alpha.json").read_text())["alpha"]
    acc_want = read_stata_matrix(fx.path / "acc.csv").to_numpy()[0]
    ci_want = read_stata_matrix(fx.path / "ci.csv").to_numpy()
    k = theta.shape[0]
    acc = np.array([eng.bca_acceleration(jack[:, j]) for j in range(k)])
    ci = np.vstack([eng.bca_ci(boot[:, j], theta[j], acc[j], alpha) for j in range(k)])
    np.testing.assert_allclose(acc, acc_want, rtol=RTOL_BCA, atol=0, err_msg=f"{fx.id} acc")
    np.testing.assert_allclose(ci, ci_want, rtol=RTOL_BCA, atol=0, err_msg=f"{fx.id} ci")


# ---- acceleration edge cases (mata:2077, 2081) -----------------------------------------
def test_acceleration_fewer_than_two_values(eng):
    assert eng.bca_acceleration(np.array([])) == 0
    assert eng.bca_acceleration(np.array([3.0])) == 0


def test_acceleration_zero_spread(eng):
    assert eng.bca_acceleration(np.full(7, 2.5)) == 0


def test_acceleration_formula(eng):
    j = np.array([0.1, 0.4, 0.2, 1.3, 0.0])
    d = j.mean() - j
    assert eng.bca_acceleration(j) == pytest.approx((d ** 3).sum() / (6 * (d ** 2).sum() ** 1.5),
                                                    rel=1e-14)


# ---- grouped acceleration (1.5.2, S34) ----------------------------------------------
def test_acceleration_grouped_centres_within_groups(eng):
    j = np.array([0.1, 0.4, 0.2, 1.3, 0.0, 2.2, 2.9])
    g = np.array([1, 1, 1, 2, 2, 2, 2])
    d = np.concatenate([j[:3].mean() - j[:3], j[3:].mean() - j[3:]])
    assert eng.bca_acceleration(j, g) == pytest.approx(
        (d ** 3).sum() / (6 * (d ** 2).sum() ** 1.5), rel=1e-14)
    # one group, or a group vector of the wrong length, is the ungrouped formula
    assert eng.bca_acceleration(j, np.ones(7)) == eng.bca_acceleration(j)
    assert eng.bca_acceleration(j, np.ones(3)) == eng.bca_acceleration(j)


# ---- bca_ci edge cases ---------------------------------------------------------------
def _prop(boot, theta):
    """1.5.2 (S25): ties within 1e-12 relative count one half; missing theta -> all ties."""
    if math.isnan(theta):
        return 0.5
    tie = np.abs(boot - theta) <= 1e-12 * abs(theta)
    return (np.sum((boot < theta) & ~tie) + 0.5 * np.sum(tie)) / len(boot)


def _expected(boot, theta, a, alpha):
    """Independent restatement of the Mata 1.5.2 rule (for edge-case checks)."""
    B = len(boot)
    s = np.sort(boot)
    p = np.clip(_prop(boot, theta), 1 / (2 * B), 1 - 1 / (2 * B))
    z0 = norm.ppf(p)
    zs = (norm.ppf(alpha / 2), norm.ppf(1 - alpha / 2))
    if any(1 - a * (z0 + z) <= 0 for z in zs):  # S32: percentile interval
        out = [alpha / 2, 1 - alpha / 2]
    else:
        out = [norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))) for z in zs]
    out = [0.001 if (math.isnan(al) or al <= 0) else (0.999 if al >= 1 else al) for al in out]
    return s[max(1, math.floor(out[0] * B)) - 1], s[min(B, math.ceil(out[1] * B)) - 1]


def test_ci_empty(eng):
    assert np.isnan(eng.bca_ci(np.array([]), 0.0, 0.0, 0.05)).all()


@pytest.mark.parametrize("theta", [-10.0, 10.0])  # all replicates above / below theta
def test_ci_z0_clamped(eng, theta):
    boot = np.linspace(-1, 1, 40)
    got = eng.bca_ci(boot, theta, 0.0, 0.05)
    assert tuple(got) == _expected(boot, theta, 0.0, 0.05)
    if theta > 0:  # prop = 1 - 1/(2B): z0 large, both limits at the top
        assert got[1] == boot.max()
    else:
        assert got[0] == boot.min()


def test_ci_ties_count_half(eng):
    # S25: replicates equal to theta (within 1e-12 relative) count one half
    boot = np.array([1.0] * 10 + [2.0] * 10 + [0.5] * 3)
    theta = 1.0
    assert tuple(eng.bca_ci(boot, theta, 0.0, 0.05)) == _expected(boot, theta, 0.0, 0.05)
    from mvgstudy._bootstrap import bca_prop_less
    assert bca_prop_less(boot, theta) == pytest.approx((3 + 5) / 23, rel=1e-15)
    # a value 1 ulp below theta is a tie, not "below"
    assert bca_prop_less(np.array([np.nextafter(1.0, 0), 2.0]), 1.0) == 0.25


def test_ci_missing_theta_is_all_ties(eng):
    # Mata: abs(x - .) <= . is true, so every replicate is a tie -> prop = 0.5
    boot = np.linspace(0, 1, 30)
    assert tuple(eng.bca_ci(boot, np.nan, 0.0, 0.05)) == _expected(boot, np.nan, 0.0, 0.05)


@pytest.mark.parametrize("a_shift", [0.05, 0.5])
def test_ci_unstable_adjustment_falls_back_to_percentile(a_shift):
    # S32: 1 - a(z0 + z) <= 0 at either end -> percentile interval, counted in bca_nfb_
    e = Engine()
    boot = np.linspace(0, 1, 101)
    theta = 0.5  # one tie: prop = 50.5/101
    z0 = norm.ppf(_prop(boot, theta))
    zhi = norm.ppf(0.975)
    a = 1 / (z0 + zhi) + a_shift  # 1 - a(z0 + z_hi) < 0
    lo, hi = e.bca_ci(boot, theta, a, 0.05)
    assert (lo, hi) == _expected(boot, theta, a, 0.05)
    s = np.sort(boot)
    assert (lo, hi) == (s[max(1, math.floor(0.025 * 101)) - 1],
                        s[min(101, math.ceil(0.975 * 101)) - 1])
    assert lo <= hi and e.bca_nfb_ == 1


def test_ci_order_statistics_no_interpolation(eng):
    boot = np.arange(1.0, 21.0)
    lo, hi = eng.bca_ci(boot, 10.5, 0.0, 0.10)
    assert lo in boot and hi in boot
    assert (lo, hi) == _expected(boot, 10.5, 0.0, 0.10)
