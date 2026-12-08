"""End-to-end pipeline: returns -> vol forecasts -> evaluation -> VaR -> backtest -> figures."""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from . import data, evaluate, models, portfolio, risk


def build_forecasts(r: pd.Series, m: dict) -> dict:
    """All four variance forecasts for one return series."""
    return {
        "rolling": models.rolling_var_forecast(r, m["rolling_window"]),
        "ewma": models.ewma_var_forecast(r, m["ewma_lambda"]),
        "garch": models.garch_var_forecast(r, m["min_train"], m["refit_every"]),
        "gbm": models.gbm_var_forecast(r, m["min_train"], m["gbm_refit_every"]),
    }


def var_methods(r: pd.Series, fc: dict, alpha: float, hist_window: int) -> pd.DataFrame:
    """Historical VaR plus normal and filtered-historical-simulation VaR for every model."""
    df = pd.DataFrame({"historical": risk.var_historical(r, alpha, hist_window)})
    for name, f in fc.items():
        df[f"normal_{name}"] = risk.var_normal(f, alpha)
        df[f"fhs_{name}"] = risk.var_filtered_hs(r, f, alpha)
    return df


def plot_vol(r, forecasts, path, last_n=500):
    F = pd.DataFrame(forecasts).dropna().tail(last_n)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(r.loc[F.index].abs(), color="lightgray", label="|return|")
    for c in F.columns:
        ax.plot(F[c] ** 0.5, label=c, lw=1.2)
    ax.set_title("Forecast daily volatility (%) vs absolute returns")
    ax.legend(ncol=5)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_var(r, var_df, method, alpha, path, last_n=500):
    V = var_df.dropna().tail(last_n)
    ret = r.loc[V.index]
    breach = ret < -V[method]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(ret, color="gray", lw=0.8, label="return")
    ax.plot(-V[method], color="C3", lw=1.2, label=f"-VaR {int(alpha * 100)}% ({method})")
    ax.scatter(ret.index[breach], ret[breach], color="black", zorder=3, s=18, label=f"breaches ({int(breach.sum())})")
    ax.set_title("Portfolio returns vs VaR (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(params_path="params.yaml", synthetic=False, out="results"):
    p = yaml.safe_load(open(params_path))
    out = Path(out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    if synthetic:
        prices = data.synthetic_prices(n_days=2000, n_assets=4)
    else:
        prices = data.load_prices(p["data"]["cache"])
    rets = data.log_returns(prices)
    m, rk, pf = p["models"], p["risk"], p["portfolio"]

    # 1) Per-asset volatility model comparison
    tabs = []
    for asset in rets.columns:
        t = evaluate.compare(build_forecasts(rets[asset], m), rets[asset]).reset_index()
        t.insert(0, "asset", asset)
        tabs.append(t)
    pd.concat(tabs).to_csv(out / "vol_metrics_assets.csv", index=False)

    # 2) Portfolio-level volatility and VaR
    ports = {
        "equal_weight": portfolio.equal_weight_returns(rets),
        "min_variance": portfolio.rolling_min_variance_returns(rets, pf["lookback"], pf["rebalance_every"]),
    }
    vol_rows, bt_rows = [], []
    for pname, r in ports.items():
        fc = build_forecasts(r, m)
        t = evaluate.compare(fc, r).reset_index()
        t.insert(0, "portfolio", pname)
        vol_rows.append(t)

        series = pd.DataFrame({"return": r})
        for alpha in rk["alphas"]:
            tag = int(round(alpha * 100))
            var_df = var_methods(r, fc, alpha, rk["hist_window"])
            bt = risk.backtest_table(r, var_df, alpha).reset_index()
            bt.insert(0, "alpha", alpha)
            bt.insert(0, "portfolio", pname)
            bt_rows.append(bt)
            for c in var_df.columns:
                series[f"{c}_{tag}"] = var_df[c]
            if pname == "equal_weight" and alpha == max(rk["alphas"]):
                plot_var(r, var_df, "fhs_garch", alpha, out / "figures" / "var_backtest.png")
        series.to_csv(out / f"var_series_{pname}.csv")
        if pname == "equal_weight":
            plot_vol(r, fc, out / "figures" / "vol_forecasts.png")

    pd.concat(vol_rows).to_csv(out / "vol_metrics_portfolio.csv", index=False)
    pd.concat(bt_rows).to_csv(out / "var_backtest.csv", index=False)
    print("Done. Results written to", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--synthetic", action="store_true", help="use simulated data (offline test)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    main(a.params, a.synthetic, a.out)