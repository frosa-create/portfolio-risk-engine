import numpy as np
import pandas as pd

from src import evaluate


def test_qlike_prefers_true_variance():
    rng = np.random.default_rng(1)
    proxy = rng.standard_normal(5000) ** 2 * 4.0           # true variance is 4
    assert evaluate.qlike(np.full(5000, 4.0), proxy) < evaluate.qlike(np.full(5000, 1.0), proxy)


def test_compare_scores_all_models_on_same_dates():
    r = pd.Series(np.random.default_rng(0).standard_normal(50))
    f = {"a": pd.Series(1.0, index=r.index), "b": pd.Series(1.0, index=r.index)}
    f["b"].iloc[:10] = np.nan                               # model b starts later
    t = evaluate.compare(f, r)
    assert t.loc["a", "n_obs"] == t.loc["b", "n_obs"] == 40
    assert {"qlike", "rmse", "mae_vol"} <= set(t.columns)