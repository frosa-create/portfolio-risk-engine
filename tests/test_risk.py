import numpy as np
import pandas as pd
import pytest

from src import risk


def test_kupiec_accepts_correct_rate_and_rejects_wrong_rate():
    _, p_ok = risk.kupiec_pof(10, 1000, 0.99)
    _, p_bad = risk.kupiec_pof(40, 1000, 0.99)
    assert p_ok > 0.05 > p_bad


def test_kupiec_handles_zero_breaches():
    lr, p = risk.kupiec_pof(0, 500, 0.99)
    assert np.isfinite(lr) and 0 <= p <= 1


def test_var_normal_value():
    v = risk.var_normal(pd.Series([4.0]), 0.99)
    assert v.iloc[0] == pytest.approx(2 * 2.3263478740, rel=1e-6)


def test_historical_var_waits_for_a_full_window():
    r = pd.Series(np.random.default_rng(0).standard_normal(100))
    v = risk.var_historical(r, alpha=0.99, window=20)
    assert v.iloc[:20].isna().all() and not np.isnan(v.iloc[20])


def test_backtest_counts_breaches():
    r = pd.Series([-5.0, 1.0, 1.0, 1.0])
    t = risk.backtest_table(r, pd.DataFrame({"m": [2.0] * 4}), alpha=0.99)
    assert t.loc["m", "breaches"] == 1


def test_fhs_has_no_lookahead():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.standard_normal(1500))
    f = pd.Series(1.0, index=r.index)
    r2 = r.copy()
    r2.iloc[-1] = -50.0                                    # shock the very last day
    a = risk.var_filtered_hs(r, f, 0.99, window=500, min_periods=300)
    b = risk.var_filtered_hs(r2, f, 0.99, window=500, min_periods=300)
    pd.testing.assert_series_equal(a, b)                   # no VaR may depend on that day


def test_fhs_matches_the_empirical_quantile_when_vol_is_constant():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.standard_normal(3000))
    v = risk.var_filtered_hs(r, pd.Series(1.0, index=r.index), 0.99, window=1000, min_periods=500)
    assert v.dropna().mean() == pytest.approx(2.33, abs=0.25)