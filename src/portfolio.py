"""Portfolio construction (log returns are weighted directly, a standard daily approximation)."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize



def equal_weight_returns(rets: pd.DataFrame) -> pd.Series:
    """Average return accross assets each day."""
    return rets.mean(axis=1).rename("equal_weight")



def min_variance_weights(cov: np.ndarray) -> np.ndarray:
    """Long-only weights that minimise w' C w, with weights summing to 1."""
    n = cov.shape[0]
    res = minimize(
        lambda w: w @ cov @ w,         # portfolio variance
        np.ones(n) / n,                # start from equal weights
        jac=lambda w: 2 * cov @ w,     # gradient, helps the optimizer
        bounds=[(0, 1)] * n,           # long-only
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        method="SLSQP",
    )
    return res.x


def rolling_min_variance_returns(
    rets: pd.DataFrame, lookback: int = 252, rebalance_every: int = 21
) -> pd.Series:
    """Estimate weights on the PREVIOUS `lookback` days, hold them for the next block."""
    blocks = []
    for i in range(lookback, len(rets), rebalance_every):
        past = rets.iloc[i - lookback : i]           # strictly before day i
        w = min_variance_weights(past.cov().values)
        future_block = rets.iloc[i : i + rebalance_every]
        blocks.append(future_block @ w)              # daily portfolio returns for the block
    return pd.concat(blocks).rename("min_variance")