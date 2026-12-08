""" Data ingestion: download, cache and transform prices."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml



def download_prices(tickers, start, end=None, cache="data/raw/prices.csv", refresh=False):
    """Download adjusted close prices with yfinance and cache them to CSV."""
    cache = Path(cache)
    if cache.exists() and not refresh:
        return pd.read_csv(cache, index_col=0, parse_dates=True)

    
    import yfinance as yf

    df = yf.download(
        tickers, start=start, end=end,
        auto_adjust=True, progress=False,
        threads=False,  # avoids the 'database is locked' error
    )["Close"]
    missing = [t for t in tickers if t not in df.columns or df[t].isna().all()]
    if missing:
        print(f"WARNING: no data for {missing}")
    df = df.reindex(columns=tickers).dropna(axis=1, how="all")
    df = df.reindex(columns=tickers).dropna(axis=1, how="all") # drop tickers that failed 
    # different exchanges have different holidays: forward-fill gaps, then drop leftovers.
    df = df.dropna(how="all").ffill().dropna()

    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache)
    return df


def load_prices(cache="data/raw/prices.csv)"):
    return pd.read_csv(cache, index_col=0, parse_dates = True)


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Daily log returns in PERCENT: 100 * ln(P_t / P_{t-1})."""
    return (100 * np.log(prices).diff()).dropna()


def synthetic_prices(n_days=3000, n_assets=6, seed=42) -> pd.DataFrame:
    """Simulated GARCH(1,1) prices with a common factor. Used by tests, so no internet is needed."""
    rng = np.random.default_rng(seed)
    omega, alpha, beta = 0.02, 0.08, 0.90
    var = np.full(n_assets, omega / (1 - alpha - beta))
    rets = np.zeros((n_days, n_assets))
    for t in range(n_days):
        z = np.sqrt(0.25) * rng.standard_normal() + np.sqrt(0.75) * rng.standard_normal(n_assets)
        rets[t] = np.sqrt(var) * z
        var = omega + alpha * rets[t] ** 2 + beta * var
    idx = pd.bdate_range("2012-01-02", periods=n_days)
    cols = [f"ASSET_{i + 1}" for i in range(n_assets)]
    return pd.DataFrame(100 * np.exp(np.cumsum(rets / 100, axis=0)), index=idx, columns=cols)


if __name__ == "__main__":
    p = yaml.safe_load(open("params.yaml"))["data"]
    df = download_prices(p["tickers"], p["start"], end=p.get("end"), cache=p["cache"], refresh=True)
    print(f"Saved {df.shape[0]} rows x {df.shape[1]} assets to {p['cache']}")
