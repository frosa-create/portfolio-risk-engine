""" Value-at-risk estimators and backtests. VaR is reported as a positive % loss."""
import numpy as np
import pandas as pd
from scipy.special import xlog1py, xlogy
from scipy.stats import chi2, norm


def var_historical(r: pd.Series, alpha: float = 0.99, window: int = 250) -> pd.Series:
    """Rolling historical-simulation VaR, using only data before day t."""
    return -r.rolling(window).quantile(1 - alpha).shift(1)


def var_normal(var_forecast: pd.Series, alpha: float = 0.99) -> pd.Series:
    """Parametric VaR from a variance forecast, zero-mean normal."""
    return norm.ppf(alpha) * np.sqrt(var_forecast)


def kupiec_pof(n_breaches: int, n_obs: int, alpha: float):
    """Kupiec proportion-of-failures test. HO: breach rate == 1 - alpha"""
    p, x, n = 1 - alpha, n_breaches, n_obs
    phat = x / n
    ll_null = xlogy(x, p) + xlog1py(n - x, -p)    #log-likelihood if the true rate is p
    ll_alt = xlogy(x, phat) + xlog1py(n -x, -phat) #log-likelihood at the observed rate
    lr = float(-2 * (ll_null - ll_alt))
    return lr, float(chi2.sf(lr, df=1))


def backtest_table(r: pd.Series, var_df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Breach counts and Kupiec test per method, on dates where all methods have a VaR"""
    V = var_df.dropna()
    ret = r.loc[V.index]
    rows = {}
    for m in V.columns:
        x = int((ret < -V[m]).sum())
        lr, pval = kupiec_pof(x, len(V), alpha)
        rows[m] = {
            "n_obs": len(V),
            "breaches": x,
            "breach_rate": x / len(V),
            "expected_rate": 1 - alpha,
            "kupiec_lr": lr,
            "kupiec_pvalue": pval,
            "avg_var": float(V[m].mean()),
        }
    return pd.DataFrame(rows).T.rename_axis("method")


def var_filtered_hs(
    r: pd.Series,
    var_forecast: pd.Series,
    alpha: float = 0.99,
    window: int = 750,
    min_periods: int = 500,
) -> pd.Series:
    """Filtered historical simulation.

    Standardise returns by the volatility forecast made for each day, take the empirical
    (1-alpha) quantile of those standardised returns over the past `window` days, and rescale
    it by today's volatility forecast. Captures fat tails without assuming normality.
    """
    z = r / np.sqrt(var_forecast)                                   # standardised returns
    q = z.rolling(window, min_periods=min_periods).quantile(1 - alpha).shift(1)   # past data only
    return -q * np.sqrt(var_forecast)