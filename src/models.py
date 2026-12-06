"""One-step-ahead variance forecasts.

Each function returns a Series aligned with the returns, where the value at date t is the 
forecast of r_t^2 made using information up to t-1 ONLY.
Returns are in percent, so variances are in %^2 (volatility = sqrt(variance)).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor


def rolling_var_forecast(r: pd.Series, window: int = 21) -> pd.Series:
    """Baseline 1: average squared return over the last 'window' days."""
    return (r**2).rolling(window).mean().shift(1)


def ewma_var_forecast(r: pd.Series, lam: float = 0.94) -> pd.Series:
    """Baseline 2 (RiskMetrics): var_t = lam * var_{t-1} + (1 - lam) * r_{t-1}^2."""
    return (r**2).ewm(alpha=1 - lam, adjust=False).mean().shift(1)


def garch_var_forecast(r: pd.Series, min_train: int = 750, refit_every: int = 21) -> pd.Series:
    """Walk-forward GARCH(1,1): refit on an expanding window every `refit_every` days.

    Between refits the parameters are frozen and the variance recursion runs forward,
    so each forecast only uses past returns (no look-ahead).
    """
    from arch import arch_model

    out = pd.Series(np.nan, index=r.index)
    for start in range(min_train, len(r), refit_every):
        end = min(start + refit_every, len(r))

        # 1) Estimate parameters on PAST data only
        res = arch_model(r.iloc[:start], mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fit(disp="off")

        # 2) Freeze those parameters and run the recursion through the next block
        fixed = arch_model(r.iloc[:end], mean="Zero", vol="GARCH", p=1, q=1, rescale=False).fix(res.params)

        # conditional_volatility[i] is the vol for day i computed from returns up to i-1
        out.iloc[start:end] = np.asarray(fixed.conditional_volatility)[start:end] ** 2
    return out


def make_features(r: pd.Series) -> pd.DataFrame:
    """Features for day t built only from data up to t-1 (hence the shift at the end)."""
    r2 = r**2
    X = pd.DataFrame(
        {
            "r_lag": r,
            "absr_lag": r.abs(),
            "r2_lag": r2,
            "var5": r2.rolling(5).mean(),
            "var21": r2.rolling(21).mean(),
            "var63": r2.rolling(63).mean(),
            "neg_share5": (r < 0).astype(float).rolling(5).mean(),
        }
    )
    return X.shift(1)


def gbm_var_forecast(r: pd.Series, min_train: int = 750, refit_every: int = 63) -> pd.Series:
    """Walk-forward gradient boosting predicting the squared return from lagged features."""
    X, y = make_features(r), r**2
    out = pd.Series(np.nan, index=r.index)
    for start in range(min_train, len(r), refit_every):
        end = min(start + refit_every, len(r))
        Xtr = X.iloc[:start].dropna()          # rolling windows leave NaNs at the start
        model = HistGradientBoostingRegressor(
            loss="poisson", max_depth=3, learning_rate=0.05, max_iter=100, random_state=0
        )
        model.fit(Xtr, y.loc[Xtr.index])
        out.iloc[start:end] = np.clip(model.predict(X.iloc[start:end]), 1e-4, None)  # variance must be > 0
    return out
