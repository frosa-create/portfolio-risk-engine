"""One-step-ahead variance forecasts.

Each function returns a Series aligned with the returns, where the value at date t is the 
forecast of r_t^2 made using information up to t-1 ONLY.
Returns are in percent, so variances are in %^2 (volatility = sqrt(variance)).
"""
import numpy as np
import pandas as pd


def rolling_var_forecast(r: pd.Series, window: int = 21) -> pd.Series:
    """Baseline 1: average squared return over the last 'window' days."""
    return (r**2).rolling(window).mean().shift(1)


def ewma_var_forecast(r: pd.Series, lam: float = 0.94) -> pd.Series:
    """Baseline 2 (RiskMetrics): var_t = lam * var_{t-1} + (1 - lam) * r_{t-1}^2."""
    return (r**2).ewm(alpha=1 - lam, adjust=False).mean().shift(1)
