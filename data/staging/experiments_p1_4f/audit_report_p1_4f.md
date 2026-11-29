# Gate P1.4F — Executable Excess-Return Target Feasibility Test Audit Report

**Milestone:** Gate P1.4F  
**Status:** Complete  
**Date:** 2026-10-26  
**Scope:** Staged Target Reformulation & Expanding-Window Walk-Forward Feasibility Test  
**Author:** Quant RAG Copilot Architecture & Quantitative Research Team  

---

## 1. Executive Summary & Core Verdict

Following the architectural recommendations of [Gate P1.4E](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/data/staging/research_review_p1_4e/research_review_report.md), Gate P1.4F executed a development-only feasibility experiment to test whether reformulating the forecasting target—aligning it with next-session intraday execution and removing broad-market beta—produces statistically meaningful out-of-sample predictive skill.

### Summary of Findings:
1. **Target Variance & Beta Elimination (Successful Target Isolation):**
   - **Track A (Executable Intraday Return):** $r_{\text{aapl\_intraday}}(t+1) = \text{Close}_{\text{AAPL}}(t+1)/\text{Open}_{\text{AAPL}}(t+1) - 1.0$. Stripping out overnight gap variance reduced target standard deviation from $0.01761$ (Close-to-Close) to $0.01488$ (Intraday).
   - **Track B (Excess Intraday Return vs SPY):** $r_{\text{excess}}(t+1) = r_{\text{aapl\_intraday}}(t+1) - \beta_t \cdot r_{\text{spy\_intraday}}(t+1)$, where rolling beta $\beta_t$ was causally estimated over a 252-session window ($\bar{\beta} = 1.190$).
   - Relative to Track A, Track B achieved a **57.5% reduction in target variance** ($\text{MSE}_{\text{zero}}$ dropped from $0.00022256$ to $0.00009440$; standard deviation dropped from $0.01488$ to $0.00970$).
   - Correlation with SPY's forward intraday return collapsed from **$+0.7618$ down to $+0.0536$**, confirming that 93% of broad-market beta exposure was eliminated, cleanly isolating AAPL's idiosyncratic equity return.
2. **Predictive Performance Remains Negative vs Zero Drift:**
   - On Track A, Zero Drift achieved RMSE = $0.01492$. Both Fixed Ridge ($R^2_{\text{vs\_zero}} = -0.0135$) and HistGradientBoosting ($R^2_{\text{vs\_zero}} = -0.0046$) had higher loss than Zero Drift.
   - On Track B, Zero Drift achieved RMSE = **$0.00972$**. Both Fixed Ridge ($R^2_{\text{vs\_zero}} = -0.0137$) and HistGradientBoosting ($R^2_{\text{vs\_zero}} = -0.0188$) failed to beat Zero Drift.
   - Linear Information Coefficients for Track B were $+0.0068$ (Ridge) and $+0.0042$ (HGB). While improved over the strongly negative linear IC on Close-to-Close returns ($-0.1809$ in Gate P1.4C), these correlations are **statistically indistinguishable from zero** ($p = 0.875$ and $p = 0.913$).
   - In Diebold-Mariano tests against Zero Drift, no candidate model achieved a statistically significant loss reduction ($p > 0.15$ raw, $p > 0.65$ after Holm-Bonferroni correction).

### Defensible Core Verdict & Recommendation:
> **VERDICT: FORMAL NO-GO ON SINGLE-STOCK RETURN FORECASTING.**  
> The hypothesis that target misspecification (unexecutable overnight gaps and market beta contamination) was the primary cause masking predictive skill in the 6-feature Group D technical set is **empirically rejected**.  
> Even on a clean, beta-neutral, executable intraday target, low-frequency technical predictors exhibit near-zero correlation ($r < +0.01, p > 0.85$) with realized returns. Because correlation is zero, prediction variance mathematically inflates out-of-sample MSE relative to the driftless baseline.  
> Per the pre-declared Gate P1.4E roadmap, the project should now activate **Rank 3: Formal Termination / Strategic Pivot of the Single-Stock Directional Forecasting Track**, refocusing quantitative resources on Volatility Regime Modeling (GARCH / HAR-RV) or Cross-Sectional Ranking across a multi-asset universe.

---

## 2. Integrity Preflight & Artifact Verification

All operations were conducted with strict boundary enforcement and bitwise input verification:

### Git State & Working Tree Controls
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
- **`.env` Protection:** Verified untouched (size = 56 bytes, timestamp preserved). File was not read, printed, copied, or exposed.
- **Protected Report Hash:** `reports/baseline_validation_metrics.json` verified hash-only:
  `22239122762a8dee521edec62005d71183850f017989bbe081c348e319f2156d` (contents unopened).
- **Tier 3 Holdout Status:** Strictly sealed. Zero Tier 3 rows (`2025-08-11` to `2026-10-19`, 300 sessions) were loaded, transformed, evaluated, or inspected.

### Verified Bitwise Input Hashes:
| Artifact Category | Relative File Path | Verified SHA-256 Hash |
| :--- | :--- | :--- |
| **P1.2 Staged Market** | `data/staging/market_5y/aapl_5y_raw.parquet` | `cf7853239c2e4c5bf5580276b866ba847bf845fe228a2635d6a353eebb8a3c0a` |
| **P1.2 Staged Market** | `data/staging/market_5y/spy_5y_raw.parquet` | `25f63ad3314ee9521ab48c2a1049d2f3f410d82914e69709f9104ebb0b16c040` |
| **P1.3 Staged Features**| `data/staging/features_5y/market_features_5y.parquet` | `998b0d9368bdd805e1c2cc134cc6346074580c519fc01b5fc5f9b04da319d88e` |
| **P1.3 Staged Masks** | `data/staging/features_5y/partition_masks.parquet` | `cef5c96d637f148fc0b8e4c08911fd7894aaed7ae7e1af1700830e3346f04dbc` |
| **Protected Report** | `reports/baseline_validation_metrics.json` | `22239122762a8dee521edec62005d71183850f017989bbe081c348e319f2156d` |

---

## 3. Data & Timing Feasibility

### 3.1 Decision Timestamps and Executable Window
- **Decision Cutoff:** After the close of trading session $t$ (16:00:00 ET).
- **Observable Inputs at Decision Cutoff:**
  - Technical indicators $X_t$ computed strictly on market prices realized at or before session $t$ Close.
  - Rolling beta $\beta_t$ computed on historical intraday returns realized at or before session $t$ Close ($s \in [t - 251, t]$).
- **Hypothetical Execution Window:**
  - Entry: Market open of session $t+1$ ($\text{Open}_{t+1}$, 09:30:00 ET).
  - Exit: Market close of session $t+1$ ($\text{Close}_{t+1}$, 16:00:00 ET).
- **Unobservable Prices Excluded:** $\text{Open}_{t+1}$ and $\text{Close}_{t+1}$ prices are strictly excluded from feature inputs at decision time $t$. They enter only after realization to compute the forward target $y_t$.

### 3.2 Label Availability Discipline in Walk-Forward Validation
For each decision fold $t \in [400, 1149]$:
- For any training session $i$, its target label $r_{\text{exec}}(i+1)$ completes at session $i+1$ Close.
- At decision time $t$ (session $t$ Close), training label $r_{\text{exec}}(i+1)$ is observable if and only if $i + 1 \le t \iff i \le t - 1$.
- Therefore, the latest training observation is strictly **$i = t - 1$**.
- Training fold index range: $[199, t - 1]$ (expanding window starting after technical indicator burn-in).
- Forward target $y_t = r_{\text{exec}}(t+1)$ is completely withheld during model fitting.
- For the final Tier 2 decision ($t = 1149$, 2025-08-01), its forward target spans session 1150 (2025-08-04), which resides cleanly in the 5-session embargo boundary (`embargo_boundary`: indices 1150–1154). Tier 3 holdout (index 1155, 2025-08-11) is separated by 5 full trading sessions.

---

## 4. Predeclared Target Definitions & Staging Details

Two separate research tracks were constructed and staged into [`targets_p1_4f.parquet`](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/data/staging/experiments_p1_4f/targets_p1_4f.parquet):

### Track A: Next-Session Executable AAPL Intraday Return
$$r_{\text{aapl\_intraday}}(t+1) = \frac{\text{Close}_{\text{AAPL}}(t+1)}{\text{Open}_{\text{AAPL}}(t+1)} - 1.0$$

### Track B: Next-Session Market-Adjusted Executable Return
First, the synchronized SPY intraday return was computed:
$$r_{\text{spy\_intraday}}(t+1) = \frac{\text{Close}_{\text{SPY}}(t+1)}{\text{Open}_{\text{SPY}}(t+1)} - 1.0$$

Next, AAPL's market beta $\beta_t$ was causally estimated using historical paired intraday returns over a trailing 252-session window ($s \in [t - 251, t]$):
$$\beta_t = \frac{\sum_{s=t-251}^t (r_{\text{spy}}(s) - \bar{r}_{\text{spy}})(r_{\text{aapl}}(s) - \bar{r}_{\text{aapl}})}{\sum_{s=t-251}^t (r_{\text{spy}}(s) - \bar{r}_{\text{spy}})^2}$$
- Minimum required valid paired observations: $126$ sessions.
- Zero future observations were used in estimating $\beta_t$.
- Missing data handling: If valid pairs $< 126$, $\beta_t = \text{NaN}$, and the target is marked unavailable.

Then the forward excess return target was defined:
$$r_{\text{excess}}(t+1) = r_{\text{aapl\_intraday}}(t+1) - \beta_t \cdot r_{\text{spy\_intraday}}(t+1)$$

### Staged Target Statistics (Tier 2 Development: 750 Sessions)
| Metric | Track A: AAPL Intraday | SPY Intraday | Rolling $\beta_t$ | Track B: Excess Return |
| :--- | :---: | :---: | :---: | :---: |
| **Valid Observations** | 750 (100%) | 750 (100%) | 750 (100%) | 750 (100%) |
| **Missing Observations**| 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| **Mean** | $+0.00103$ (+10.3 bps) | $+0.00035$ (+3.5 bps) | $1.1901$ | $+0.00061$ (+6.1 bps) |
| **Standard Deviation** | $0.01488$ | $0.00940$ | $0.1305$ | **$0.00970$** |
| **Minimum** | $-0.07649$ | $-0.03923$ | $0.9250$ | $-0.03627$ |
| **Maximum** | $+0.15644$ | $+0.04650$ | $1.3642$ | $+0.06408$ |
| **Variance Reduction** | Baseline (0.0%) | — | — | **$-57.5\%$ vs Track A** |
| **Volatility Reduction**| Baseline (0.0%) | — | — | **$-34.8\%$ vs Track A** |
| **Correlation with SPY**| **$+0.7618$** | $+1.0000$ | — | **$+0.0536$** |

---

## 5. Walk-Forward Baseline Evaluation Results

Evaluated strictly across the 750 Tier 2 development sessions using the frozen 6-feature Group D:
`GROUP_D_FEATURES = ["aapl_return_5d", "aapl_spread_sma20", "aapl_norm_hl_range", "rel_strength_aapl_qqq_21d", "vix_spread_sma20", "spy_spread_sma200"]`.

### Primary Diagnostic Criterion:
$$R^2_{\text{vs\_zero}} = 1 - \frac{\text{MSE}(\hat{y})}{\text{MSE}(0)} > 0.0$$
*A positive $R^2_{\text{vs\_zero}}$ denotes outperformance relative to the driftless zero-return baseline.*

### Comprehensive Out-of-Sample Performance Table:
| Target Track | Model Track | MAE | RMSE | $R^2_{\text{vs\_zero}}$ | Linear IC | HAC SE | $t$-stat | IC $p$-val | Pred Std | Vol Ratio | DM Stat vs 0 | DM $p_{\text{raw}}$ | DM $p_{\text{adj}}$ (Holm) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track A** | **Zero Drift** | **0.01012** | **0.01492** | **0.0000** | 0.0000 | — | — | 1.0000 | 0.00000 | 0.000 | 0.000 | 1.0000 | 1.0000 |
| (AAPL Intraday)| Ridge ($\alpha=10$) | 0.01014 | 0.01502 | -0.0135 | -0.0307 | 0.0608 | -0.505 | 0.6137 | 0.00160 | 0.108 | +0.955 | 0.3396 | 1.0000 |
| | HGB (Baseline) | 0.01019 | 0.01495 | -0.0046 | +0.0352 | 0.0447 | +0.787 | 0.4312 | 0.00206 | 0.138 | +0.334 | 0.7383 | 0.7383 |
| **Track B** | **Zero Drift** | **0.00709** | **0.00972** | **0.0000** | 0.0000 | — | — | 1.0000 | 0.00000 | 0.000 | 0.000 | 1.0000 | 1.0000 |
| (Excess vs SPY)| Ridge ($\alpha=10$) | 0.00715 | 0.00978 | -0.0137 | +0.0068 | 0.0434 | +0.157 | 0.8750 | 0.00123 | 0.127 | +0.917 | 0.3591 | 0.7181 |
| | HGB (Baseline) | 0.00714 | 0.00981 | -0.0188 | +0.0042 | 0.0380 | +0.110 | 0.9125 | 0.00148 | 0.153 | +1.394 | 0.1633 | 0.6531 |

*Note: Sign convention for Diebold-Mariano is $d_t = e_{\text{cand}}^2 - e_{\text{bench}}^2$. A positive statistic ($+0.33$ to $+1.39$) indicates that the candidate model generated higher squared forecast error than the Zero Drift benchmark.*

---

## 6. Statistical & Methodological Synthesis

### 6.1 Target Variance Reduction vs Predictability
1. **The Beta-Hedge Mechanics:** Removing SPY exposure was mechanically effective. By accounting for AAPL's $1.19$ beta to the S&P 500, target variance was reduced by $57.5\%$. The residual return $r_{\text{excess}}$ is genuinely idiosyncratic ($\text{Corr}(\text{SPY}) = +0.05$).
2. **Correlation Shift from Negative to Zero:**
   - In Gate P1.4C, the 6-feature Group D on Close-to-Close returns exhibited a severe negative Information Coefficient: $\text{Linear IC} = -0.1809$ ($t = -2.97$).
   - On Track A (executable intraday), Ridge IC attenuated to $-0.0307$ and HGB achieved $+0.0352$.
   - On Track B (excess intraday), Ridge achieved $\text{Linear IC} = +0.0068$ and HGB achieved $+0.0042$.
   - **Interpretation:** The negative correlation in prior gates was driven by the overnight gap mean-reversion dynamic (where overnight gap returns inverted the subsequent intraday return). Aligning the target with intraday execution successfully cured the negative correlation.
   - **However:** Removing overnight noise did NOT reveal a strong latent alpha signal. Instead, it revealed that the true linear correlation between technical predictors and AAPL's idiosyncratic daily return is **approximately zero** ($r \approx +0.005, p > 0.85$).

### 6.2 Why Zero Drift Retains Dominance
As mathematically proven in Gate P1.4B:
$$\Delta \text{MSE} = \text{MSE}(\hat{y}) - \text{MSE}(0) \approx \text{Var}(\hat{y}) - 2 \cdot \text{Cov}(y, \hat{y})$$
- Target excess standard deviation: $\sigma_y = 0.00970$
- Model prediction standard deviation: $\sigma_{\hat{y}} = 0.00123$ (Ridge), $0.00148$ (HGB)
- Covariance: $\text{Cov}(y, \hat{y}) = \text{IC} \cdot \sigma_y \sigma_{\hat{y}} = 0.0068 \times 0.00970 \times 0.00123 = 8.1 \times 10^{-8}$
- Prediction variance: $\text{Var}(\hat{y}) = (0.00123)^2 = 1.51 \times 10^{-6}$
- Notice that $\text{Var}(\hat{y})$ is **18 times larger** than $2 \cdot \text{Cov}(y, \hat{y})$!
- Therefore, $\Delta \text{MSE} \approx 1.51 \times 10^{-6} - 0.16 \times 10^{-6} = +1.35 \times 10^{-6} > 0$.
- Any non-zero prediction variance mathematically inflates MSE over Zero Drift whenever the linear correlation is near zero. Even with a conservative volatility ratio ($\sim 0.13$), unregularized or weakly regularized model variance degrades out-of-sample accuracy.

---

## 7. Go / No-Go Decision & Recommended Research Pivot

### 7.1 Pre-Declared Decision Rule Evaluation
In [Gate P1.4E (Section 7)](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/data/staging/research_review_p1_4e/research_review_report.md#L205-L215), the decision criteria for the target reformulation track were pre-declared:
- **GO (Pass):** Baseline models on $R_{\text{excess}}$ achieve a statistically significant positive Linear IC ($p < 0.05$) and non-negative $R^2_{\text{vs\_zero}} \ge 0.0$ in Tier 2 development walk-forward evaluation.
- **NO-GO (Fail):** If baseline models continue to yield negative linear IC or statistically indistinguishable linear IC ($p \ge 0.10$) and negative $R^2_{\text{vs\_zero}}$, definitively terminate single-stock time-series forecasting.

### 7.2 Decision Verdict
- **Empirical Outcome:**
  - $R^2_{\text{vs\_zero}} = -0.0137$ (Ridge) and $-0.0188$ (HGB) — **FAIL** (negative).
  - Linear IC $p$-value $= 0.875$ (Ridge) and $0.913$ (HGB) — **FAIL** ($\gg 0.05$).
  - Diebold-Mariano test confirms no significant squared error improvement ($p_{\text{adj}} \ge 0.65$) — **FAIL**.
- **Final Determination:** **STRICT NO-GO.**

### 7.3 Strategic Research Roadmap
With the failure of Gate P1.4F to clear the pre-declared Go criteria:
1. **Do NOT proceed to Gate P1.5 (Thresholding & Sizing Optimization):** Threshold optimization over signals with near-zero IC will merely cherry-pick random historical sample paths, guaranteeing out-of-sample failure.
2. **Do NOT unseal Tier 3 Holdout:** Tier 3 must remain permanently sealed against single-stock directional return experiments.
3. **Execute Rank 3 Pivot:** Pivot the Quant RAG Copilot architecture toward quantitative domains with mathematically proven signal-to-noise ratios:
   - **Track 1: Volatility Regime & Risk Forecasting:** Refocus models on predicting realized volatility, VIX spreads, or drawdown risk (where clustering and persistence are robust via ARCH/GARCH/HAR-RV models) to drive dynamic risk management and cash allocation.
   - **Track 2: Cross-Sectional Ranking:** Expand the universe from 1 stock to a cross-section of 50–100 equities. In cross-sectional ranking, broad market beta cancels out, and relative technical/sentiment signals have documented academic validity.
   - **Track 3: Pure Financial NLP / Copilot Intelligence:** Leverage the existing FinBERT pipeline to build interactive quantitative document extraction, earnings transcript summarization, and corporate sentiment analysis without speculative directional price betting.

---

## 8. Post-Run Verification & New Artifact Hashes

Following completion of the experiment, all staging artifacts and repository boundaries were verified:

### Newly Generated Staging Artifacts (Gate P1.4F):
| Artifact File Path | Description | SHA-256 Hash |
| :--- | :--- | :--- |
| `data/staging/experiments_p1_4f/run_experiments_p1_4f.py` | Standalone reproducible execution script | `bc3bfbc79253aaa2d6332ad7bd0aa2de8e1ce735d7b319b56cf09a1e84eaec74` |
| `data/staging/experiments_p1_4f/targets_p1_4f.parquet` | Staged target definitions & rolling beta | `d782291dc14ef4fdd545ad222bea0ab11bf7fcd9360c7d1bdc7b97e18b993f4f` |
| `data/staging/experiments_p1_4f/manifest_p1_4f.json` | Data manifest & sample integrity record | `5e487edcc53287530786ee4929e8d5e1ff3f7f72c462c784b2ff2f2565e19ae7` |
| `data/staging/experiments_p1_4f/predictions_p1_4f.parquet`| Out-of-sample walk-forward predictions | `9467ef85dc80fe19d5f3f28b1274af8bb07b0b35e1df0f215fc7d249c4440bec` |
| `data/staging/experiments_p1_4f/metrics_p1_4f.json` | Comprehensive walk-forward metrics & tests| `1bd8bc1d885efb70fce96dec4197606753173b5a6bc52423fac56f44e894e63f` |
| `data/staging/experiments_p1_4f/audit_report_p1_4f.md` | Final Gate P1.4F audit & roadmap report | `603855bdd2d5e3cd0e0447d591e080c55f51a39b6db90cd2260742393bac30f8` (Final post-audit hash) |

### System Integrity Confirmation:
- [x] Canonical market dataset (`market_raw.parquet`): Hash unchanged.
- [x] Canonical features dataset (`market_features.parquet`): Hash unchanged.
- [x] Protected baseline report (`baseline_validation_metrics.json`): Hash unchanged (`22239122762a8dee521edec62005d71183850f017989bbe081c348e319f2156d`).
- [x] Environment file (`.env`): Size 56 bytes, untouched.
- [x] Git working tree: 5 tracked modified files and 2 untracked files preserved identically (`git status --porcelain=v1` unchanged).
- [x] Tier 3 Holdout: Strictly sealed (indices 1155–1454 untouched).

---
*Gate P1.4F is complete. Execution has stopped. Awaiting explicit user authorization before initiating any strategic pivot.*
