"""Dashboard: streamlit run app/streamlit_app.py  (run `python -m src.run_pipeline` first)."""
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"

st.set_page_config(page_title="Portfolio Risk Engine", layout="wide")
st.title("Portfolio Risk & Volatility Forecasting")
st.caption("Walk-forward volatility models and Value-at-Risk backtests on a multi-asset portfolio.")

if not (R / "var_backtest.csv").exists():
    st.warning("No results found. Run `python -m src.run_pipeline` first.")
    st.stop()

bt = pd.read_csv(R / "var_backtest.csv")
vol_port = pd.read_csv(R / "vol_metrics_portfolio.csv")
vol_assets = pd.read_csv(R / "vol_metrics_assets.csv")
bt["calibrated"] = bt["kupiec_pvalue"] >= 0.05
bt["breach_vs_target"] = bt["breach_rate"] / bt["expected_rate"]    # 1.0 = perfectly calibrated
top_alpha = bt["alpha"].max()

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Volatility models", "VaR backtest", "Explore VaR series"])

with tab1:
    sub = bt[(bt["portfolio"] == "equal_weight") & (bt["alpha"] == top_alpha)]
    target = 1 - top_alpha
    normal = sub[sub["method"].str.startswith("normal_")]
    fhs = sub[sub["method"].str.startswith("fhs_")]
    st.subheader(f"Equal-weight portfolio, {top_alpha:.0%} VaR (target breach rate {target:.1%})")
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Normal VaR: avg breach rate",
        f"{normal['breach_rate'].mean():.2%}",
        f"{normal['breach_rate'].mean() - target:+.2%} vs target",
        delta_color="inverse",
    )
    c2.metric(
        "FHS VaR: avg breach rate",
        f"{fhs['breach_rate'].mean():.2%}",
        f"{fhs['breach_rate'].mean() - target:+.2%} vs target",
        delta_color="inverse",
    )
    c3.metric("Methods passing the Kupiec test", f"{int(sub['calibrated'].sum())} of {len(sub)}")
    st.write(
        "Normal-distribution VaR underestimates tail risk because real returns have fat tails. "
        "Rescaling the empirical tail of standardised returns (filtered historical simulation, FHS) "
        "fixes the calibration."
    )

with tab2:
    st.subheader("Portfolio-level forecast accuracy (lower is better)")
    st.dataframe(vol_port.round(4))
    st.subheader("Per-asset forecast accuracy")
    st.dataframe(vol_assets.round(4))
    fig_path = R / "figures" / "vol_forecasts.png"
    if fig_path.exists():
        st.image(str(fig_path), caption="Equal-weight portfolio, last 500 days")

with tab3:
    c1, c2 = st.columns(2)
    pname = c1.selectbox("Portfolio", sorted(bt["portfolio"].unique()), key="bt_portfolio")
    alpha = c2.selectbox("Confidence level", sorted(bt["alpha"].unique()), key="bt_alpha")
    view = bt[(bt["portfolio"] == pname) & (bt["alpha"] == alpha)].copy()
    show = view[["method", "n_obs", "breaches", "breach_rate", "breach_vs_target", "kupiec_pvalue", "calibrated", "avg_var"]]
    st.dataframe(show.round(4))
    st.caption(
        f"Target breach rate is {1 - alpha:.1%}. Kupiec p-value below 0.05 means the breach rate "
        "is statistically different from the target (calibrated = False)."
    )
    st.subheader("Breach rate relative to target (1.0 = perfectly calibrated)")
    st.bar_chart(view.set_index("method")["breach_vs_target"])
    fig_path = R / "figures" / "var_backtest.png"
    if fig_path.exists():
        st.image(
            str(fig_path),
            caption=f"Example: {top_alpha:.0%} VaR (FHS + GARCH), equal-weight portfolio, last 500 days. Black dots are breaches.",
        )

with tab4:
    pname2 = st.selectbox("Portfolio", ["equal_weight", "min_variance"], key="ex_portfolio")
    s = pd.read_csv(R / f"var_series_{pname2}.csv", index_col=0, parse_dates=True)
    options = [c for c in s.columns if c != "return"]
    default = [c for c in ("normal_garch_99", "fhs_garch_99") if c in options]
    chosen = st.multiselect("VaR series", options, default=default)
    chart = pd.DataFrame({"return": s["return"]})
    for c in chosen:
        chart[f"-{c}"] = -s[c]
    st.line_chart(chart.dropna().tail(750))