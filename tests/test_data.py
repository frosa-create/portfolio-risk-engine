import numpy as np
import pandas as pd
import pytest

from src.data import log_returns, synthetic_prices


def test_log_returns_are_in_percent():
    r = log_returns(pd.DataFrame({"A": [100.0, 110.0, 121.0]}))
    assert len(r) == 2
    assert r["A"].iloc[0] == pytest.approx(100 * np.log(1.1))


def test_synthetic_prices_are_finite_and_positive():
    p = synthetic_prices(n_days=2000, n_assets=2)
    assert np.isfinite(p.to_numpy()).all()
    assert (p > 0).all().all()