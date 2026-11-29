# Gate P1.4E — Read-Only Architecture and Research-Design Review

**Milestone:** Gate P1.4E  
**Status:** Complete (READ-ONLY Review)  
**Date:** 2026-10-25  
**Scope:** Architecture, Target Alignment, Feature Timing, Methodology Audit, and Strategic Roadmapping  
**Author:** Quant RAG Copilot Architecture Review Team  

---

## 1. Executive Summary & Core Recommendation

Following the empirical evaluation of multi-horizon baselines ([Gate P1.4](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/data/staging/baselines_5y/baseline_metrics_p1_4.json)), adaptive regularization and feature group ablations ([Gate P1.4C](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/data/staging/experiments_p1_4c/experiments_p1_4c_metrics.json)), and directional classification ([Gate P1.4D](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/data/staging/experiments_p1_4d/experiments_p1_4d_metrics.json)), this read-only architectural review synthesizes the empirical evidence to determine the next defensible research direction.

### Key Empirical Findings:
1. **Zero-Drift Dominance in Point Forecasting (Gate P1.4):** Across all evaluated horizons (1-day, 3-day, and 5-day), the driftless baseline ($\hat{y} = 0.0$) achieved the lowest Root Mean Squared Error (RMSE = $0.01759$, $0.03067$, and $0.03885$) and Mean Absolute Error across all 750 Tier 2 development sessions. Momentum Lag and fixed Ridge regression were statistically significantly worse than Zero Drift ($p < 0.05$ via Diebold-Mariano). HistGradientBoosting tied with Zero Drift in MSE ($p > 0.20$) but failed to demonstrate statistically significant outperformance.
2. **Extreme Shrinkage Required (Gate P1.4C / E1):** In nested chronological cross-validation, Adaptive Ridge selected the maximum regularizer ($\alpha = 10,000$) in **58.5% of 1d folds** (439/750) and **56.1% of 3d folds** (421/750). Shrinking predictions by over 90% toward zero reduced prediction variance ($\text{std} = 0.00141$ vs $0.00312$) and significantly improved MSE over fixed Ridge ($p = 0.0007$), but still could not outperform the zero benchmark ($p = 0.0897$).
3. **Negative Linear Correlation in Curated Features (Gate P1.4C / E2):** The curated 6-feature Group D reduced prediction standard deviation to $0.00126$, but exhibited **strongly negative linear Information Coefficients** with forward returns: $\text{linear IC} = -0.1809$ (1d), $-0.2041$ (3d), and $-0.1919$ (5d). Univariate analysis confirmed that short-term price momentum features (`aapl_return_5d` $r = -0.105$, `aapl_spread_sma20` $r = -0.102$) were negatively correlated with forward returns due to intraday and multi-day mean reversion.
4. **Underperformance in Directional Classification (Gate P1.4D / E4):** In direct directional classification, both Logistic Regression and HistGradientBoosting produced higher Brier Scores and higher Log Loss than the naive training-fold base rate across all three horizons. Logistic Regression achieved an out-of-sample ROC AUC of only $0.4531$ (1d), $0.4539$ (3d), and $0.4565$ (5d), reflecting inverted discrimination caused by negative momentum correlation. Murphy Brier decomposition showed that probability calibration penalties (Reliability = $0.00115$ to $0.01870$) exceeded discriminative Resolution ($0.00055$ to $0.00576$) by 2x to 5x.

### Executive Recommendation:
> **DO NOT AUTHORIZE GATE P1.5 (ALLOCATION & CONVICTION THRESHOLD OPTIMIZATION).**  
> Running threshold optimization or portfolio allocation experiments on the current single-stock directional predictions would constitute pure data snooping and noise-fitting. Grid-searching thresholds over predictions with negative linear IC and sub-0.50 AUC will merely overfit historical sample-path noise (the exact structural failure observed in Gates D8–D9).  
> 
> **RECOMMENDED PIVOT:**  
> Authorize **Rank 1 (Target Reformulation to Executable Excess Return)** as a strictly isolated developmental test to isolate idiosyncratic company alpha from market beta, alongside **Rank 2 (Read-Only Decile Tail-Conviction Diagnostic)** to verify whether extreme signals possess tradeable edge. If both fail pre-declared criteria, execute **Rank 3 (Formal Termination of Single-Stock Directional Forecasting Track)** and pivot research resources to volatility regime modeling or cross-sectional ranking.

---

## 2. Pre-Review Integrity and Verification Audit

Before initiating the review, complete environment isolation and data integrity checks were executed:

### Git State & Isolation
- **Repository Root:** `D:/Stock Price Prediction ML/quant-rag-copilot`
- **Branch:** `main`
- **Commit HEAD:** `fdb75d16d0223f9a0133df5652b93970d956404f`
- **Working Tree Porcelain Status (`git status --porcelain=v1`):**
  - ` M reports/baseline_validation_metrics.json` (Protected baseline report, tracked pre-existing modification)
  - ` M src/build_pipeline.py` (Tracked pre-existing modification)
  - ` M src/data_ingestion/news_sentiment.py` (Tracked pre-existing modification)
  - ` M src/models/baseline_forecasting.py` (Tracked pre-existing modification)
  - ` M tests/test_data_integrity.py` (Tracked pre-existing modification)
  - `?? src/models/backtest_engine.py` (Untracked pre-existing backtest implementation)
  - `?? tests/test_backtest_integrity.py` (Untracked pre-existing test suite)
  *All five tracked modifications and two untracked files from earlier milestones remain preserved bitwise with zero git alterations.*

### Security & Protected File Controls
- **`.env` Protection:** Verified untouched (size = 56 bytes, last modified timestamp preserved). File was not read, printed, copied, or exposed.
- **Protected Report Hash:** `reports/baseline_validation_metrics.json` verified hash-only:
  `22239122762a8dee521edec62005d71183850f017989bbe081c348e319f2156d` (contents unopened).
- **Tier 3 Holdout Status:** Strictly sealed. Zero Tier 3 rows (`2025-08-11` to `2026-10-19`, 300 sessions) were loaded, transformed, evaluated, or inspected.

### Verified Bitwise Input Hashes:
| Artifact Category | Relative File Path | Verified SHA-256 Hash |
| :--- | :--- | :--- |
| **Canonical Market** | `data/raw/market_raw.parquet` | `cf3ffaddc05fc46ab57279b4787825c0893fa8a3201e99d6f8e8e7b409e3b5e9` |
| **Canonical Features** | `data/processed/market_features.parquet` | `9fdd9e31a96753ee8b2a5de7bdef29d080059eb057e4e280e6897c1e9377bc8f` |
| **Canonical Preds** | `data/processed/forecast_predictions.parquet` | `92113986579eb72adf3cd15019dea72f245ba21da4276362684910b986bcb17f` |
| **P1.2 Staged Market** | `data/staging/market_5y/aapl_5y_raw.parquet` | `cf7853239c2e4c5bf5580276b866ba847bf845fe228a2635d6a353eebb8a3c0a` |
| **P1.2 Staged Market** | `data/staging/market_5y/spy_5y_raw.parquet` | `25f63ad3314ee9521ab48c2a1049d2f3f410d82914e69709f9104ebb0b16c040` |
| **P1.2 Staged Market** | `data/staging/market_5y/qqq_5y_raw.parquet` | `4d67560c893381a3d70c43044e1fa77605d93e2804141a4a660801eb14d15f38` |
| **P1.2 Staged Market** | `data/staging/market_5y/vix_5y_raw.parquet` | `ad4ad76c92c234b1a1d71ea4b46cfd25ffaea5b0ad4aab494dc9cc1ecea9c781` |
| **P1.3 Staged Features**| `data/staging/features_5y/market_features_5y.parquet` | `998b0d9368bdd805e1c2cc134cc6346074580c519fc01b5fc5f9b04da319d88e` |
| **P1.3 Staged Masks** | `data/staging/features_5y/partition_masks.parquet` | `cef5c96d637f148fc0b8e4c08911fd7894aaed7ae7e1af1700830e3346f04dbc` |
| **P1.4 Baselines 1d** | `data/staging/baselines_5y/predictions_1d.parquet` | `d5c394c07ed85ffa70c417e3dfc7225fcecae60ac9e48d6bf8b068366ac44a3a` |
| **P1.4 Baselines 3d** | `data/staging/baselines_5y/predictions_3d.parquet` | `ba2a41fccbc876af89f2ef327971e8f744feca0c4bd6e97c50e20bc85c3bdf8e` |
| **P1.4 Baselines 5d** | `data/staging/baselines_5y/predictions_5d.parquet` | `9050a336554324c91b6c0afa0eb6d74f0a7c4f2992a92e9b6e9875eb2effea16` |
| **P1.4 Metrics** | `data/staging/baselines_5y/baseline_metrics_p1_4.json` | `7b15f5c3d03b5d2c8a7b2fbd60f3a55dd65af449124c811eb82e3b462286fd8b` |
| **P1.4C Preds 1d** | `data/staging/experiments_p1_4c/predictions_exp_p1_4c_1d.parquet`| `0628c22b28cbbf9ed0771f56c94f29ef89d584f6c48c9e2167c1af58cd1cfc72` |
| **P1.4C Metrics** | `data/staging/experiments_p1_4c/experiments_p1_4c_metrics.json` | `d078ddcfda45435eb1ecd513b9bea3c3561377346fce71188a7c89b85b0b84a0` |
| **P1.4D Preds 1d** | `data/staging/experiments_p1_4d/predictions_e4_1d.parquet` | `d5b398d7179baf44edf1056bb87b77fd41b4fe77a33de7818e9e3605142147a5` |
| **P1.4D Metrics** | `data/staging/experiments_p1_4d/experiments_p1_4d_metrics.json` | `912e3bcf265f12bde36008c067486dbb5cf24d7e7df59cd29fed1850d29a510e` |

---

## 3. Review Task 1: Target and Decision Alignment Audit

### 3.1 Formal Target Definitions & Horizon Analysis
In the current architecture, targets are constructed in [`feature_transforms.py:L106-115`](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/src/features/feature_transforms.py#L106-L115) and [`build_staged_features_5y.py:L148-155`](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/scratch/build_staged_features_5y.py#L148-L155):
- **1-Day Forward Return:** $R_{t \to t+1} = \frac{\text{Close}_{t+1}}{\text{Close}_t} - 1.0$
- **3-Day Forward Return:** $R_{t \to t+3} = \frac{\text{Close}_{t+3}}{\text{Close}_t} - 1.0$
- **5-Day Forward Return:** $R_{t \to t+5} = \frac{\text{Close}_{t+5}}{\text{Close}_t} - 1.0$
- **Binary Directional Target:** $Y_{t \to t+h} = \mathbb{I}(R_{t \to t+h} > 0.0)$

### 3.2 Decision Timestamps vs Real-World Execution Latency
- **Decision Timestamp:** Features at session $t$ incorporate market prices up to session $t$ close (16:00:00 ET) and news articles published up to 16:00:00 ET ([`news_sentiment.py:L120-140`](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/src/data_ingestion/news_sentiment.py#L120-L140)).
- **Execution Mismatch:** As formally documented in [`backtest_engine.py:L8-28`](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/src/models/backtest_engine.py#L8-L28), an automated quantitative strategy **cannot execute at $\text{Close}_t$**. Market-on-Close (MOC) order cutoff times (typically 15:50:00 ET or 15:58:00 ET) and compute latency require order transmission after session close. Actual physical trade execution occurs at subsequent market open: **$\text{Open}_{t+1}$**.
- **Overnight Gap Disconnect:**
  The realized return between decision time $t$ and exit time $t+1$ decomposes as:
  $$1 + R_{t \to t+1} = \left( \frac{\text{Open}_{t+1}}{\text{Close}_t} \right) \times \left( \frac{\text{Close}_{t+1}}{\text{Open}_{t+1}} \right) \implies R_{\text{Close} \to \text{Close}} \approx R_{\text{overnight}} + R_{\text{intraday}}$$
  An empirical decomposition of AAPL returns across the 750 Tier 2 development sessions reveals:
  - Total Close-to-Close Return Variance: $\sigma^2_{\text{cc}} = 0.000310$ ($\sigma = 1.761\%$)
  - Overnight Gap Return Variance: $\sigma^2_{\text{overnight}} = 0.000133$ ($\sigma = 1.151\%$, **43.0% of total variance**)
  - Intraday Execution Return Variance: $\sigma^2_{\text{intraday}} = 0.000222$ ($\sigma = 1.490\%$)
  - **Overnight vs Intraday Correlation:** $\text{Corr}(R_{\text{overnight}}, R_{\text{intraday}}) = -0.1299$
  
  **Architectural Implication:** 43% of the target's variance is driven by overnight gap risk (earnings announcements, Asian/European market movements, macroeconomic prints) that **an algorithm executing at $\text{Open}_{t+1}$ cannot trade**. Furthermore, overnight gaps negatively correlate with intraday returns (mean reversion after opening gaps). Training models on $R_{\text{Close} \to \text{Close}}$ forces them to forecast unexecutable gap noise that conflicts with tradeable intraday movement.

### 3.3 Single-Stock Raw Drift vs Market Beta Contamination
Over the 750 Tier 2 development sessions:
- AAPL daily return correlation with the S&P 500 (SPY): **$r = 0.754$** ($R^2 = 56.9\%$).
- AAPL market beta: **$\beta_{\text{SPY}} = 1.220$**.
- More than half of AAPL's daily price variance is broad systemic market drift.
- Single-stock technical indicators (RSI, moving average spreads) and company-specific FinBERT sentiment are attempting to predict a return series dominated by macro beta. Unless the model predicts broad macroeconomic factor flows, forecasting raw AAPL return is dominated by market noise.

### 3.4 Alternative Candidate Research Targets (Without Testing)
To align the statistical learning target with the investment decision, three alternative targets are identified for future research:
1. **Executable Intraday Return ($R_{\text{exec}}$):**
   $$R_{\text{exec}, t+1} = \frac{\text{Close}_{t+1} - \text{Open}_{t+1}}{\text{Open}_{t+1}}$$
   *Rationale:* Perfectly aligns with execution at $\text{Open}_{t+1}$ and exit at $\text{Close}_{t+1}$, stripping out unexecutable overnight gap variance.
2. **Beta-Neutral Excess Return ($R_{\text{idiosyncratic}}$):**
   $$R_{\text{excess}, t+1} = R_{\text{AAPL}, t+1} - \beta_{\text{train}} \cdot R_{\text{SPY}, t+1}$$
   *Rationale:* Strips out the 57% broad market variance, isolating the true stock-specific alpha that news sentiment and idiosyncratic technicals are hypothesized to predict.
3. **Cross-Sectional Relative Return ($R_{\text{spread}}$):**
   $$R_{\text{spread}, t+1} = R_{\text{AAPL}, t+1} - R_{\text{QQQ}, t+1}$$
   *Rationale:* Formulates the problem as a dollar-neutral pairs/hedged trade against tech sector peers, eliminating tech sector beta.

---

## 4. Review Task 2: Data and Feature Audit

### 4.1 Temporal Integrity & Leakage Verification
- **Purging Logic:** Inspected [`walkforward_baselines.py:L220-226`](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/data/staging/baselines_5y/walkforward_baselines.py#L220-L226). For horizon $h$ at decision time $t$, the training window strictly terminates at index $t - h$. Because forward target $R_{i \to i+h}$ is realized at session $i + h$, the latest training sample $i = t - h$ realizes its label at index $(t - h) + h = t$. There is **zero overlap** between training targets and out-of-sample forward labels.
- **Embargo Separation:** The embargo boundary in [`partition_masks.parquet`](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/data/staging/features_5y/partition_masks.parquet) spans exactly 5 trading sessions (indices 1150 to 1154). Tier 2 development ends at index 1149; Tier 3 holdout begins at index 1155. The 5-session embargo matches the maximum horizon ($h=5$), ensuring zero target spillover from Tier 2 into Tier 3.
- **Scaler Isolation:** Feature standardizers (`StandardScaler`) are instantiated and fit strictly on training samples $[199, t - h]$ inside the walk-forward loop ([`walkforward_baselines.py:L232-234`](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/data/staging/baselines_5y/walkforward_baselines.py#L232-L234)). Zero out-of-sample feature scaling leakage exists.

### 4.2 Verified Empirical Anomaly: Short-Term Mean Reversion in Group D
Univariate correlation analysis across the 750 Tier 2 sessions explains the failure of the Curated Group D feature set:
| Feature Name | Theoretical Intent | Pearson $r$ with $R_{t+1}$ | Pearson $r$ with $R_{t+3}$ | Pearson $r$ with $R_{t+5}$ |
| :--- | :--- | :---: | :---: | :---: |
| `aapl_return_5d` | Momentum Persistence | **$-0.0525$** | **$-0.1048$** | **$-0.1132$** |
| `aapl_spread_sma20` | Trend Following | **$-0.0495$** | **$-0.1018$** | **$-0.1186$** |
| `rel_strength_aapl_qqq_21d` | Sector Outperformance | **$-0.0506$** | **$-0.0737$** | **$-0.0888$** |
| `aapl_norm_hl_range` | Volatility / Dispersion | $+0.0159$ | $+0.0676$ | $+0.0707$ |
| `vix_spread_sma20` | Volatility Spike | $+0.0066$ | $+0.0425$ | $+0.0486$ |
| `spy_spread_sma200` | Macro Secular Trend | $-0.0090$ | $-0.0172$ | $-0.0117$ |

**Diagnostic Fact:** In large-cap equities (AAPL) over 2021–2025, daily returns exhibited **mean reversion**, not momentum. When short-term returns and moving average spreads were positive, forward returns tended to be negative. Linear models fit with positive momentum weights generated predictions that systematically inverted out-of-sample forward returns, producing negative linear IC ($-0.18$ to $-0.20$) and negative classification AUC ($0.45$).

### 4.3 FinBERT Sentiment Sparsity & Structural Limitation
- In the canonical dataset (`market_features.parquet`), FinBERT sentiment was available for only 34 of 451 sessions (7.5% coverage; 417 sessions were NaN).
- As established in the Gate P1.4 audit, HistGradientBoosting tree splits on sentiment features were exactly **zero** across all 251 walk-forward folds because $92.5\%$ missingness diluted the signal below tree splitting thresholds (`min_samples_leaf=10`).
- Consequently, sentiment was excluded from the 5-year staged dataset. Any future sentiment research requires continuous high-coverage news ingestion (e.g., daily cross-sectional news feeds) rather than sporadic headline filtering.

### 4.4 Data Timing & Alignment Nuances
- **CBOE VIX Closing Alignment:** CBOE equity option trading for VIX settles at 16:15:00 ET, whereas NYSE/NASDAQ equity sessions close at 16:00:00 ET. In `build_staged_features_5y.py`, `vix["Close"]` uses daily CBOE close. While minimal for daily models, this represents a potential 15-minute look-forward nuance relative to 16:00 ET equity close.
- **News Ingestion Latency:** Articles published up to 15:59:59 ET are assigned to session $t$. In live production, NLP scraping, FinBERT inference, and feature generation require a non-zero computational pipeline buffer. A real-world production cutoff would require 15:30:00 ET.

---

## 5. Review Task 3: Evaluation Methodology & Inconsistency Audit

### 5.1 Walk-Forward & Statistical Rigor
- **Folds:** 750 expanding-window chronological walk-forward iterations in Tier 2 (from index 400 to 1149).
- **Statistical Testing:** Diebold-Mariano tests with Newey-West Heteroskedasticity and Autocorrelation Consistent (HAC) standard errors with lag $L = h - 1$ ([`walkforward_baselines.py:L116-127`](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/data/staging/baselines_5y/walkforward_baselines.py#L116-L127)).
- **Multiple Testing Correction:** Holm-Bonferroni step-down procedure applied to control the Family-Wise Error Rate (FWER) across candidate model comparisons.
- **Probability Scoring:** Murphy (1973) Brier score decomposition:
  $$\text{Brier Score} = \text{Reliability} - \text{Resolution} + \text{Uncertainty}$$

### 5.2 Flagged Numerical & Methodological Inconsistency in Prior Reports
In reviewing the Gate P1.4 baseline metrics report ([`baseline_metrics_p1_4.json`](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/data/staging/baselines_5y/baseline_metrics_p1_4.json)), an important reporting convention was flagged:

```python
# walkforward_baselines.py:L283-285
binary_da_hits = (y_true > 0.0) == (y_pred > 0.0)
binary_da = float(np.mean(binary_da_hits))
```

- For the `zero_drift` baseline, $\hat{y} = 0.0$ for all sessions.
- Therefore, `(y_pred > 0.0)` evaluates to `False` on **100% of sessions**.
- Consequently, `binary_da_hits` evaluates whether `(y_true > 0.0) == False`, which simply measures the proportion of sessions where **$y_{\text{true}} \le 0.0$**.
- Because AAPL had positive drift (53.6% of sessions had positive return), exactly $100\% - 53.6\% = 46.4\%$ had non-positive return.
- `baseline_metrics_p1_4.json` reported `directional_accuracy_binary: 0.464` for Zero Drift.
- **Methodological Flag:** Labeling this metric as "Directional Accuracy" for a zero-prediction baseline is misleading. Zero Drift takes no directional stance; its strict directional accuracy is $0.0\%$ (it makes zero correct positive or negative calls), and its half-credit accuracy is $50.0\%$. In future reports, directional accuracy should be reported with explicit zero-prediction handling (either strictly excluded or half-credited) to prevent confusing the complement of base-rate market drift with predictive skill.

---

## 6. Review Task 4: Forecasting Skill versus Strategy Performance

### 6.1 Theoretical Foundations of the Disconnect
In quantitative finance, forecasting skill and trading strategy performance measure fundamentally distinct properties:

```
[Point Prediction (MSE / MAE)]
       │
       ▼
[Probability Calibration (Brier / Log Loss)]
       │
       ▼
[Ordinal Ranking & Quantile Dispersion (Rank IC)]
       │
       ▼
[Conviction Tail Filtering (Decile Spread)]
       │
       ▼
[Net Strategy Performance (Sharpe / CAGR / Drawdown net of Costs & Turnover)]
```

1. **Point Prediction (MSE):** Minimizes squared prediction error across all 750 trading sessions. In financial returns, the daily signal-to-noise ratio is approximately $0.02$. On 85% to 90% of trading days, price movement is pure noise. As mathematically established in the Gate P1.4B diagnostic:
   $$\Delta \text{MSE} \approx \text{Var}(\hat{y}) - 2 \cdot \text{Cov}(y, \hat{y})$$
   When covariance is zero, any non-zero prediction variance directly inflates MSE. Point regression penalizes the model for having high conviction unless that conviction is accurate across every single day.
2. **Probability Calibration:** Evaluates whether $P(\text{Up}) = 0.60$ results in positive return exactly 60% of the time. E4 demonstrated that even when non-linear trees attempt to classify, probability calibration suffers severe reliability penalties due to extreme noise.
3. **Ordinal Ranking & Tail Conviction:** A profitable trading strategy **does not require predicting all 750 days**. It requires ordinal ranking skill: identifying the 10% to 15% of sessions with extreme conviction where conditional expectation exceeds round-trip transaction costs (e.g. 10 bps broker fee + slippage).
4. **Net Strategy Performance:** Incorporates execution timing, cash allocation, position sizing, borrow costs, and portfolio turnover. A model with 51% overall directional accuracy can generate positive Sharpe if its winning trades are larger than its losing trades and turnover is controlled. Conversely, a model with 55% directional accuracy can lose money if turnover is high and transaction costs consume 15 bps per round trip.

### 6.2 Assessment of Gate P1.5 Risk
- **The Question:** Would authorizing Gate P1.5 (Conviction Thresholding and Allocation Optimization) answer a meaningful scientific question now?
- **The Answer:** **No. Gate P1.5 would risk tuning noise.**
- **The Rationale:** 
  In Gate D8, threshold optimization was performed on a small 150-session development window. The optimizer selected an aggressive conviction threshold that appeared to generate an annualized Sharpe ratio of 1.4. In Gate D9 out-of-sample testing (100 sessions), performance collapsed to negative returns and massive underperformance against buy-and-hold.
  Given that:
  - Curated Group D features have **negative linear IC** ($-0.18$ to $-0.20$),
  - Logistic Regression has **sub-0.50 AUC** ($0.453$),
  - Adaptive Ridge selected $\alpha = 10,000$ in 58% of folds,
  Any threshold grid search over $|\hat{y}| > \tau$ will simply search for thresholds that happen to align with idiosyncratic historical sample paths in Tier 2. It would represent pure parameter optimization over noise. Gate P1.5 must remain deferred until a statistically significant positive ranking signal or tail conviction is established.

---

## 7. Review Task 5: Ranked Next Steps & Go/No-Go Criteria

Three mutually exclusive next research directions are ranked below by expected information gain, required engineering effort, and risk of overfitting:

### Rank 1: Target Reformulation to Executable Excess Return (Alpha Isolation)
*Primary Research Track — Expected Information Gain: HIGH | Effort: LOW | Overfitting Risk: LOW*

- **Hypothesis:** Single-stock AAPL directional forecasting fails because the current target ($R_{\text{Close} \to \text{Close}}$) forces models to predict unexecutable overnight gap noise (43% of variance) and broad market beta (57% of variance). Reformulating the target to:
  1. **Executable Horizon:** $R_{\text{exec}} = \frac{\text{Close}_{t+1} - \text{Open}_{t+1}}{\text{Open}_{t+1}}$ (or $\text{Open}_{t+2}/\text{Open}_{t+1} - 1$), and
  2. **Beta-Neutral Excess Return:** $R_{\text{excess}} = R_{\text{AAPL}} - \beta_{\text{SPY}} \cdot R_{\text{SPY}}$,
  will strip out systemic market noise and align the statistical objective with tradeable idiosyncratic alpha.
- **Evidence Needed:**
  - Variance decomposition of $R_{\text{excess}}$ and $R_{\text{exec}}$ across Tier 2 development.
  - Linear and Rank IC of technical and cross-asset features against $R_{\text{excess}}$ to verify if feature correlations flip from negative to positive.
  - Expanding-window walk-forward baseline evaluation (Zero Drift vs Ridge) on the reformulated target strictly within Tier 2 development.
- **Cost / Complexity:** Minimal. Uses existing staged market datasets (`aapl_5y_raw`, `spy_5y_raw`). Zero new external data ingestion required.
- **Explicit Go/No-Go Criteria:**
  - **GO (Pass):** Baseline models on $R_{\text{excess}}$ achieve a statistically significant positive Linear IC ($p < 0.05$) and non-negative $R^2_{\text{vs\_zero}}$ ($R^2 \ge 0.0$) in Tier 2 development walk-forward evaluation.
  - **NO-GO (Fail):** If baseline models continue to yield negative linear IC or significantly worse MSE than Zero Drift ($p < 0.05$), definitively terminate single-stock time-series forecasting.

---

### Rank 2: Read-Only Decile Tail-Conviction Diagnostic (Diagnostic on Existing Predictions)
*Diagnostic Track — Expected Information Gain: MEDIUM | Effort: VERY LOW | Overfitting Risk: ZERO*

- **Hypothesis:** While continuous point predictions fail across all 750 sessions due to noise dominance in the middle 80% of days, extreme model predictions (the top and bottom 10% conviction tails from Gate P1.4 `hgb` 3d and Gate P1.4D classification probabilities) may exhibit non-linear conditional edge that exceeds transaction frictions.
- **Evidence Needed:**
  - Decile bucket analysis of existing out-of-sample predictions (`predictions_1d.parquet`, `predictions_3d.parquet`, `predictions_e4_1d.parquet`).
  - Calculate conditional forward return, hit rate, and sample size for Deciles 1 through 10.
  - Monotonicity test: Test whether realized forward return monotonically increases from Decile 1 (strongest negative forecast) to Decile 10 (strongest positive forecast).
- **Cost / Complexity:** Very low. Pure read-only evaluation script on existing staging predictions. Zero model training, zero parameter tuning, zero risk of overfitting.
- **Explicit Go/No-Go Criteria:**
  - **GO (Pass):** Decile 10 exhibits statistically significant positive forward return ($t > 2.0$) and Decile 1 exhibits negative forward return ($t < -2.0$), yielding a top-minus-bottom decile spread exceeding 20 bps per session (sufficient to cover 10 bps round-trip transaction costs).
  - **NO-GO (Fail):** If decile returns are non-monotonic, flat, or inverse (consistent with negative IC), confirm that tail conviction does NOT exist in the current predictions, ruling out threshold-based trading strategies.

---

### Rank 3: Formal Termination / Strategic Pivot of Single-Stock Directional Track
*Strategic Pivot Track — Expected Information Gain: HIGH (Strategic Clarity) | Effort: MINIMAL | Overfitting Risk: ZERO*

- **Hypothesis:** Single-stock daily directional price forecasting of an ultra-liquid mega-cap equity (AAPL) using daily technicals is fundamentally unviable due to market micro-efficiency. Continued attempts to forecast AAPL daily direction will result in repeated out-of-sample failures. The Quant RAG Copilot codebase should be formally pivoted to domains where quantitative predictability is mathematically well-established:
  1. **Volatility Regime Forecasting:** Predicting realized volatility / VIX spikes (where volatility clustering and ARCH/GARCH persistence provide high signal-to-noise ratios) for risk-managed position sizing.
  2. **Cross-Sectional Ranking:** Ingesting a universe of 50–100 stocks and ranking them cross-sectionally, where market beta cancels out and relative sentiment signals have proven predictive power.
  3. **Pure Financial NLP / RAG Intelligence:** Repurposing the system as an interactive quantitative copilot for earnings call analysis, SEC filing extraction, and sentiment synthesis without directional price betting.
- **Evidence Needed:**
  - Formal closure of Gates P1.1–P1.4D.
  - Verification that Rank 1 and Rank 2 fail to clear their Go criteria.
- **Cost / Complexity:** Zero incremental modeling cost. Prevents hundreds of hours of fruitless parameter tuning.
- **Explicit Go/No-Go Criteria:**
  - **GO (Execute Pivot):** If Rank 1 or Rank 2 fails to produce positive predictive edge, immediately freeze and seal all directional forecasting models, archive Tier 2/Tier 3 datasets, and pivot research architecture to Volatility Regime Modeling or Cross-Sectional Ranking.
  - **NO-GO (Continue Directional):** Authorized only if Rank 1 clears its Go criterion with mathematically irrefutable evidence.

---

## 8. Summary Comparison of Research Options

| Criterion | Rank 1: Target Reformulation (Excess Return) | Rank 2: Read-Only Tail Diagnostic | Rank 3: Strategic Pivot (Volatility / Cross-Sectional) |
| :--- | :--- | :--- | :--- |
| **Primary Hypothesis** | Removing beta & overnight noise exposes idiosyncratic alpha | Extreme predictions hold non-linear tail edge | Single-stock daily directional forecasting is inefficient |
| **Primary Target** | $R_{\text{AAPL}} - \beta \cdot R_{\text{SPY}}$ & Intraday $R_{\text{exec}}$ | Decile buckets of existing predictions | Realized Volatility / Cross-Sectional Rank |
| **Engineering Effort** | Low (Target calculation in staging) | Very Low (Read-only analysis script) | Medium (Architecture reconfiguration) |
| **Overfitting Risk** | Low (Pre-declared hypothesis) | Zero (Read-only diagnostic on frozen preds) | Zero (Strategic pivot) |
| **Expected Info Gain** | High (Definitive test of single-stock alpha) | Medium (Validates or rules out thresholds) | Very High (Prevents ongoing negative iterations) |
| **Clear Kill Condition**| Negative Linear IC / worse MSE than Zero Drift | Non-monotonic or flat decile spread | Activated if Rank 1 and Rank 2 fail |

---

## 9. Post-Review Integrity Verification & Artifact Hashes

Following completion of the review and creation of this report:
1. **Repository Root:** Confirmed `D:\Stock Price Prediction ML\quant-rag-copilot`.
2. **Git Status:** Exactly five pre-existing modified tracked files and two untracked files remain intact. Zero code or canonical data files were modified.
3. **Protected Report Hash:** `reports/baseline_validation_metrics.json` verified hash-only:
   `22239122762a8dee521edec62005d71183850f017989bbe081c348e319f2156d`.
4. **Environment File:** `.env` remains completely untouched (size: 56 bytes, unopened).
5. **Tier 3 Holdout Status:** Strictly sealed. Zero Tier 3 evaluations performed.
6. **New Deliverable Artifact:**
   - Path: `data/staging/research_review_p1_4e/research_review_report.md`

---
*Awaiting explicit user authorization before implementing or executing any proposed next step.*
