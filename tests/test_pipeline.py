import pandas as pd
import yaml

from src import run_pipeline


def test_pipeline_runs_end_to_end(tmp_path):
    params = yaml.safe_load(open("params.yaml"))
    params["models"].update(min_train=300, refit_every=63, gbm_refit_every=126)
    params_file = tmp_path / "params.yaml"
    params_file.write_text(yaml.safe_dump(params))

    out = tmp_path / "results"
    run_pipeline.main(str(params_file), synthetic=True, out=str(out))

    for f in ["vol_metrics_assets.csv", "vol_metrics_portfolio.csv", "var_backtest.csv",
              "var_series_equal_weight.csv", "var_series_min_variance.csv",
              "figures/vol_forecasts.png", "figures/var_backtest.png"]:
        assert (out / f).exists(), f
    bt = pd.read_csv(out / "var_backtest.csv")
    assert {"historical", "normal_garch", "fhs_garch"} <= set(bt["method"])