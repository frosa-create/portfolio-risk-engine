# Portfolio Risk & Volatility Forecasting Engine

A walk-forward volatility forecasting and Value-at-Risk (VaR) backtesting pipeline for an 8-asset portfolio. It compares four volatility models, builds two portfolios, and tests whether the resulting VaR estimates are statistically calibrated.

**Headline result:** standard normal-distribution VaR failed backtesting (2.0–2.5% breaches vs a 1% target, Kupiec p < 0.0001) because returns have fat tails. Filtered historical simulation fixed it: GARCH(1,1) + FHS produced **1.00% breaches (Kupiec p = 0.99)** on ~10 years of out-of-sample data.

![SPY daily returns showing volatility clustering](docs/spy_returns.png)

**Live Demo:** [Streamlit Dashboard]
https://frosa-portfolio-risk-engine.streamlit.app/

## Why this problem
Prices are close to unpredictable, but **volatility clusters**: calm periods and turbulent periods come in streaks (see the plot above). That makes risk forecastable, and risk forecasts drive position sizing, margin and capital requirements.

## Data
Daily adjusted closes from Yahoo Finance (`yfinance`), January 2012 to December 2026: SPY, QQQ, TLT, GLD, AAPL, MSFT, JPM and IWDA.AS (an EU equity ETF). Returns are daily log returns in percent. Mixed exchange calendars are forward-filled, which creates a few zero-return days.

## Method
1. **Volatility models** forecasting next-day variance, each using only data up to the previous day:
   rolling 21-day variance, EWMA (λ = 0.94), GARCH(1,1), and gradient boosting (Poisson loss, lagged volatility features).
2. **Walk-forward validation:** the first forecast comes after 750 trading days; GARCH is refit every 21 days and gradient boosting every 63 days on an expanding window. Between refits, parameters are frozen and the variance recursion runs forward.
3. **Evaluation:** QLIKE (primary; robust to the noisy squared-return proxy), RMSE and MAE on volatility. All models are scored on identical dates.
4. **Portfolios:** equal-weight, and long-only minimum-variance re-estimated monthly on the trailing 252 days.
5. **VaR methods** at 95% and 99%: rolling historical simulation, normal VaR from each model, and filtered historical simulation (FHS) from each model.
6. **Backtesting:** breach counts and the Kupiec proportion-of-failures test.

## Results
![Dashboard](docs/dashboard_overview.png)
![Dashboard](docs/dashboard_backtest.png)

### Volatility forecast accuracy (SPY, 3,104 out-of-sample days)
| Model | QLIKE ↓ | QLIKE excl. COVID window ↓ | RMSE ↓ |
|---|---|---|---|
| Rolling 21-day | 0.878 | 0.799 | 4.61 |
| EWMA (λ=0.94) | 0.805 | 0.721 | 4.46 |
| **GARCH(1,1)** | **0.740** | 0.661 | **4.17** |
| Gradient boosting | 0.832 | **0.659** | 4.90 |

GARCH had the lowest QLIKE overall (16% lower than the rolling baseline) and the best RMSE. Gradient boosting essentially tied GARCH in calm periods (0.659 vs 0.661, a difference too small to call) but was worse over the full sample, which includes the 2020 crash.

![Forecast volatility vs absolute returns](docs/vol_forecasts.png)

### 99% VaR backtest, equal-weight portfolio (2,604 out-of-sample days; target breach rate 1%)
| Method | Breaches | Breach rate | Kupiec p-value | Avg VaR (%) |
|---|---|---|---|---|
| Historical simulation | 46 | 1.77% | 0.0004 | 2.33 |
| Normal + rolling | 66 | 2.53% | <0.0001 | 1.81 |
| Normal + EWMA | 62 | 2.38% | <0.0001 | 1.85 |
| Normal + GARCH | 53 | 2.04% | <0.0001 | 1.81 |
| Normal + GBM | 65 | 2.50% | <0.0001 | 1.77 |
| FHS + rolling | 29 | 1.11% | 0.567 | 2.51 |
| FHS + EWMA | 29 | 1.11% | 0.567 | 2.47 |
| **FHS + GARCH** | **26** | **1.00%** | **0.994** | 2.35 |
| FHS + GBM | 29 | 1.11% | 0.567 | 2.43 |

Every normal-distribution variant and plain historical simulation was rejected; every FHS variant passed. GARCH + FHS was the best-calibrated and also had the lowest average VaR among the FHS methods.

![Returns vs 99% VaR with breaches](docs/var_backtest.png)

At 95%, the normal assumption mostly held (breach rates of 5.1%–5.8%), confirming that the failure is specific to the far tail. For the minimum-variance portfolio at 99%, normal VaR and historical simulation were again rejected, while FHS passed with breach rates of 1.23%–1.40% (p = 0.06–0.27) and about 40% lower average VaR than equal-weight.

### Why normal VaR failed
Standardised GARCH residuals have excess kurtosis of 2.06, and their empirical 1% quantile is −2.99 standard deviations versus −2.33 under a normal distribution.

## Issues found and fixed along the way
- **Gradient boosting produced negative variance forecasts** under the default squared-error loss, which inflated QLIKE to 128. Switching to Poisson loss (strictly positive predictions) brought it to 0.83.
- **A typo in the synthetic test-data generator** made simulated variance explode, so some tests were silently running on NaN data. The pipeline smoke test exposed it. I added a finiteness test and configured pytest to treat numerical warnings as errors.
- **yfinance's parallel downloads** intermittently dropped a ticker with a "database is locked" error; fixed with `threads=False` and a warning for missing tickers.

## Testing
Tests include look-ahead checks for every forecasting model: each test alters future data and verifies that no past forecast changes. There is also an end-to-end pipeline smoke test on simulated data.

## Limitations and next steps
- Squared daily returns are a noisy variance proxy; intraday realised variance would be better.
- The Kupiec test checks the breach *rate* only, not whether breaches cluster; a Christoffersen independence test would complete the picture.
- Model differences were not tested for statistical significance (a Diebold-Mariano test would).
- GARCH(1,1) is symmetric; GJR-GARCH or EGARCH could capture the leverage effect.
- Minimum-variance FHS slightly under-covers at 99%; a longer calibration window or a Student-t variant may help.
- No transaction costs; portfolio returns are weighted log returns (a standard daily approximation).

## Reproducibility
- **DVC** versions the pipeline: `dvc repro` reruns data download and the full pipeline only when code or `params.yaml` change (`dvc dag` shows the stages). The data end date is pinned in `params.yaml`.
- **Docker:** `docker build -t vol-risk-engine . && docker run --rm -p 8501:8501 vol-risk-engine` serves the dashboard.
- Prices come from Yahoo Finance via `yfinance` and are not redistributed in this repo. Results reflect data through 4 December 2026.

## Quick start
```bash
git clone <this-repo> && cd <this-repo>
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m src.data             # download prices -> data/raw/prices.csv
python -m src.run_pipeline     # writes results/
streamlit run app/streamlit_app.py
python -m pytest -q
```
Offline smoke test with simulated data: `python -m src.run_pipeline --synthetic`.


- **Docker:** `docker build -t vol-risk-engine . && docker run --rm -p 8501:8501 vol-risk-engine` serves the dashboard from the committed results.

## Project structure
```
src/data.py          download, cache, returns, synthetic data
src/models.py        rolling, EWMA, GARCH, gradient-boosting forecasts
src/evaluate.py      QLIKE / RMSE / MAE and fair model comparison
src/portfolio.py     equal-weight and rolling min-variance portfolios
src/risk.py          historical, normal and FHS VaR; Kupiec test; backtest
src/run_pipeline.py  runs everything, writes results/
app/streamlit_app.py dashboard
tests/               unit tests, look-ahead tests, pipeline smoke test
params.yaml          tickers and hyperparameters
```

## Tech stack
Python, pandas, NumPy, SciPy, scikit-learn, `arch`, matplotlib, Streamlit, pytest.