import numpy as np
import pandas as pd
import pytest

from src.data import log_returns


def test_log_returns_are_in_percent():
    r = log_returns(pd.DataFrame({"A": [100.0, 110.0, 121.0]}))
    assert len(r) == 2
    assert r["A"].iloc[0] == pytest.approx(100 * np.log(1.1))