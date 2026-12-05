import numpy as np
import pandas as pd
import pytest

from src import portfolio


def test_equal_weight_is_the_cross_sectional_mean():
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    assert portfolio.equal_weight_returns(df).tolist() == [2.0, 3.0]


def test_min_variance_weights_prefer_low_vol_assets():
    w = portfolio.min_variance_weights(np.diag([1.0, 4.0, 9.0]))
    assert w.sum() == pytest.approx(1.0)
    assert w.argmax() == 0
    assert (w >= -1e-9).all()