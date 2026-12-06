"""Forecast evaluation. The squared return is used as the (noisy but unbiased) variance proxy."""
import numpy as np
import pandas as pd


def qlike(forecast, proxy) -> float:
    """QLIKE loss: mean( ln(f) + proxy / f ). Lower is better."""
    f = np.clip(np.asarray(forecast, dtype=float), 1e-8, None)   # avoid log(0)
    return float(np.mean(np.log(f) + np.asarray(proxy) / f))


def rmse(forecast, proxy) -> float:
    """Root mean squared error in variance units."""
    return float(np.sqrt(np.mean((np.asarray(forecast) - np.asarray(proxy)) ** 2)))


def mae_vol(forecast, proxy) -> float:
    """Mean absolute error in VOLATILITY units (compares sqrt of both)."""
    return float(np.mean(np.abs(np.sqrt(np.asarray(forecast)) - np.sqrt(np.asarray(proxy)))))


def compare(forecasts: dict, r: pd.Series) -> pd.DataFrame:
    """Score all models on the SAME out-of-sample dates (where every model has a forecast)."""
    F = pd.DataFrame(forecasts).dropna()          # keep only dates all models cover
    proxy = (r**2).loc[F.index]
    rows = {
        name: {
            "qlike": qlike(F[name], proxy),
            "rmse": rmse(F[name], proxy),
            "mae_vol": mae_vol(F[name], proxy),
            "n_obs": len(F),
        }
        for name in F.columns
    }
    return pd.DataFrame(rows).T.rename_axis("model")