import numpy as np
import pandas as pd
import pytest

from src import data, models


def _r(n=1200, seed=0):
    return data.log_returns(data.synthetic_prices(n_days=n, n_assets=1, seed=seed)).iloc[:, 0]


def test_rolling_forecast_uses_only_the_past():
    r = pd.Series([1.0, 2.0, 3.0, 4.0])
    f = models.rolling_var_forecast(r, window=2)
    assert f.iloc[:2].isna().all()
    assert f.iloc[2] == pytest.approx((1**2 + 2**2) / 2)   # forecast for day 2 = mean of r0^2, r1^2


def test_ewma_first_forecast_is_previous_squared_return():
    r = pd.Series([3.0, 1.0, 2.0])
    f = models.ewma_var_forecast(r, lam=0.94)
    assert np.isnan(f.iloc[0])
    assert f.iloc[1] == pytest.approx(9.0)


def test_ewma_has_no_lookahead():
    r = _r()
    r2 = r.copy()
    r2.iloc[-1] = 50.0                     # shock the very last day
    a, b = models.ewma_var_forecast(r), models.ewma_var_forecast(r2)
    pd.testing.assert_series_equal(a.iloc[:-1], b.iloc[:-1])   # earlier forecasts must not change


def test_rolling_has_no_lookahead():
    r = _r()
    r2 = r.copy()
    r2.iloc[-1] = 50.0
    a, b = models.rolling_var_forecast(r), models.rolling_var_forecast(r2)
    pd.testing.assert_series_equal(a.iloc[:-1], b.iloc[:-1])


def test_garch_walk_forward_has_no_lookahead():
    r = _r(900)
    k = dict(min_train=500, refit_every=50)
    m = 500 + 4 * 50                      # truncate exactly at a refit boundary
    full = models.garch_var_forecast(r, **k)
    trunc = models.garch_var_forecast(r.iloc[:m], **k)
    np.testing.assert_allclose(full.iloc[:m].dropna(), trunc.iloc[:m].dropna(), rtol=1e-6)


def test_gbm_walk_forward_has_no_lookahead():
    r = _r(900)
    k = dict(min_train=500, refit_every=50)
    m = 500 + 4 * 50
    full = models.gbm_var_forecast(r, **k)
    trunc = models.gbm_var_forecast(r.iloc[:m], **k)
    np.testing.assert_allclose(full.iloc[:m].dropna(), trunc.iloc[:m].dropna(), rtol=1e-6)
