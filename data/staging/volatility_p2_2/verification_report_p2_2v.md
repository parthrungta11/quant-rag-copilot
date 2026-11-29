# Gate P2.2V — Read-Only HAR-RV and Diebold–Mariano Verification Report

**Verification Date:** 2026-10-26  
**Protocol:** Gate P2.2V Read-Only Independent Verification  
**Evaluation Scope:** `data/staging/volatility_p2_2/` Artifacts and Tier 2 Development Window  
**Auditor:** Quantitative Architecture & Independent Verification Agent  
**Final Gate Recommendation:** **GO FOR GATE P2.3 (Volatility-Conditioned Sizing & Portfolio Allocation)**

---

## Executive Summary & Gate Decision

A comprehensive, read-only independent verification of the Phase 2 Gate P2.2 HAR-RV modeling, walk-forward validation, and Diebold–Mariano statistical test outputs was executed in accordance with Gate P2.2V protocol instructions.

All five mandatory verification checks were completed without modifying, regenerating, or overwriting any existing staging artifacts, source code, or canonical datasets. Tier 3 holdout data (`2025-08-11` to `2026-10-19`, 300 sessions) was confirmed strictly sealed and untouched. The protected baseline report `reports/baseline_validation_metrics.json` was verified by SHA-256 hash only (`22239122...`, unopened), and `.env` remained completely untouched and unread.

### Summary of Verification Findings

| Verification Check | Focus Area | Status | Key Verification Findings |
| :--- | :--- | :---: | :--- |
| **Check 1: Preflight & Provenance** | Git state, source inputs, canonical data, protected report | **PASS** | `git status --porcelain=v1` confirmed 5 tracked modified and 2 untracked files preserved. All 13 input and output artifacts match expected SHA-256 hashes bitwise. Protected report hash unchanged. |
| **Check 2: Implementation & Timing** | Causality, fold boundaries, feature definitions, stationarity | **PASS** | Strictly point-in-time causal ($t \to t+1$). No forward-looking features. Rolling features & OLS estimates fit exclusively on past training folds. Dynamic AR(22) stationarity verified. N=750 and N=500 are genuinely out-of-sample. |
| **Check 3: Metric Recomputation** | Independent MAE, RMSE, QLIKE calculation | **PASS** | Independently recomputed at full double precision from parquet arrays. Every single reported metric for AAPL and SPY matched saved JSON values with **$0.00\text{e}+00$ difference**. |
| **Check 4: Diebold–Mariano Verification** | Loss differentials, HAC/Newey-West variance, multiplicity | **PASS** | $d_t = L_{\text{bench}, t} - L_{\text{model}, t}$ convention verified. Mean differential, HAC SE, DM statistic, HLN finite-sample correction, and p-values matched with **$0.00\text{e}+00$ difference**. 15 of 16 tests survive Benjamini–Hochberg FDR control ($q=0.05$). |
| **Check 5: Repeated-Run Reproducibility** | Non-destructive execution in isolated temporary namespace | **PASS** | Rerun in isolated namespace generated bitwise identical predictions parquet (`e87680e4...`) and metrics JSON. All 24 prediction columns matched with $0.00\text{e}+00$ max absolute difference. |

**Final Recommendation:** **GO FOR GATE P2.3 (Volatility-Conditioned Sizing & Risk Parity)**.

---

## 1. Preflight and Provenance Verification

**Classification: PASS**

### 1.1 Git Working Tree & Repository State
The repository root was verified at `d:\Stock Price Prediction ML\quant-rag-copilot`. Execution of `git status --porcelain=v1` confirmed that all 5 pre-existing tracked modified files and 2 pre-existing untracked files remain preserved with zero alterations, staging, or discards:
```
 M reports/baseline_validation_metrics.json
 M src/build_pipeline.py
 M src/data_ingestion/news_sentiment.py
 M src/models/baseline_forecasting.py
 M tests/test_data_integrity.py
?? src/models/backtest_engine.py
?? tests/test_backtest_integrity.py
```

### 1.2 Canonical Datasets & Protected Report Hashes
- **Protected Report:** `reports/baseline_validation_metrics.json` was verified strictly by SHA-256 hash:
  `22239122762a8dee521edec62005d71183850f017989bbe081c348e319f2156d` (File remained unopened and unread).
- **Environment File:** `.env` was confirmed untouched (size: 56 bytes, unopened, unread).
- **Canonical Datasets:**
  - `data/raw/market_raw.parquet`: `cf3ffaddc05fc46ab57279b4787825c0893fa8a3201e99d6f8e8e7b409e3b5e9` (Identical bitwise).
  - `data/processed/market_features.parquet`: `9fdd9e31a96753ee8b2a5de7bdef29d080059eb057e4e280e6897c1e9377bc8f` (Identical bitwise).

### 1.3 Gate P2.1 & P2.2 Artifact Hashes vs Manifests
All staging artifacts were verified independently via SHA-256 hashing:

| Artifact Identifier | Actual SHA-256 Hash on Disk | Manifest Recorded Hash | Match Status |
| :--- | :--- | :--- | :---: |
| `p2_2_fit_script` | `37da806182fec5fa50a4055a4423b987367a2cb390d19d42488817d72bc71496` | `37da8061...` (`manifest_p2_2.json`) | **MATCH** |
| `p2_2_predictions` | `e87680e4376a55268be898b28fffaac0fae64e4e109cd77db686440952c0521c` | `e87680e4...` (`manifest_p2_2.json`) | **MATCH** |
| `p2_2_metrics` | `a6c45767ec7f08fea14f979651f7afa540e856a7366a3c3d31a004960f4eb9d4` | `a6c45767...` (`manifest_p2_2.json`) | **MATCH** |
| `p2_2_manifest` | `b2815cf9cbb1b70878632fe906b80247ac88b7e214e4e40130ff11de9fe4544f` | `b2815cf9...` (`manifest_p2_2.json`) | **MATCH** |
| `p2_2_audit_report` | `c8a69374aaf8ce34f80e02b3b9450081527f4b9796cf194a66c675ccbcda12ac` | `c8a69374...` (`audit_report_p2_2.md`) | **MATCH** |
| `p2_1_series` | `b735d6c0d983126f4cc7abf4f181743d9244933fc35b9a17982156807126711d` | `b735d6c0...` (`manifest_p2_1.json`) | **MATCH** |
| `p2_1_metrics` | `7cd56fefe357cd23771b42909c8f30dedbca41e5ad23c2d845e89860ea30bb2a` | `7cd56fefe...` (`manifest_p2_1.json`) | **MATCH** |
| `p2_1_predictions` | `7361ab29e2a0d2dcb92362e4b58d133f565ff899a565109853f97ad7ddd61930` | `7361ab29...` (`manifest_p2_1.json`) | **MATCH** |
| `p2_1_script` | `d351d4fcbab4cb4ed50ad129cde0bfda4cea646eaac081b12011a591a282d1fc` | `d351d4fc...` (`manifest_p2_1.json`) | **MATCH** |
| `p2_1v_verification_report`| `55b5fae06f2654dff95ae3d39d0a6d2d81e1e3d0e835a59b141a8ae4c00d2def` | `55b5fae0...` (`verification_report_p2_1v.md`)| **MATCH** |
| `partition_masks` | `cef5c96d637f148fc0b8e4c08911fd7894aaed7ae7e1af1700830e3346f04dbc` | `cef5c96d...` (`manifest_p2_1.json`) | **MATCH** |

---

## 2. HAR-RV Implementation and Walk-Forward Audit

**Classification: PASS**

### 2.1 Causal Timing & Target Construction
The source script [`fit_har_rv_p2_2.py`](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/data/staging/volatility_p2_2/fit_har_rv_p2_2.py) was audited line-by-line:
- **Decision Timestamp ($t$):** Session $t$ Close (16:00:00 ET).
- **Target Realization Timestamp ($t+1$):** Session $t+1$ Close (16:00:00 ET).
- **Target Formulas:**
  - Target Volatility: $\sigma_{t+1} = \sigma_{GK, t+1}$
  - Target Variance: $\sigma^2_{t+1} = \sigma^2_{GK, t+1}$
- **Causality Invariant:** At decision time $t$, only information observable at or before session $t$ Close is used. The target at session $s$ ($y_s = \sigma_{s+1}$) is included in the training fold if and only if $s + 1 \le t \iff s \le t - 1$. Session $t+1$ prices are never accessed when predicting for $t+1$.

### 2.2 Feature Formulas and Units
- **Daily Component ($\sigma^{(d)}_t$):** $\sigma_{GK, t}$ (observable at session $t$ Close).
- **Weekly Component ($\sigma^{(w)}_t$):** $\frac{1}{5} \sum_{k=0}^4 \sigma_{GK, t-k}$ (5-session rolling mean through session $t$).
- **Monthly Component ($\sigma^{(m)}_t$):** $\frac{1}{22} \sum_{k=0}^{21} \sigma_{GK, t-k}$ (22-session rolling mean through session $t$).
- **Units:** All inputs and targets are unannualized daily log-return volatilities $(\sigma)$ or daily variances $(\sigma^2)$.

### 2.3 Walk-Forward Fold Boundaries and Out-of-Sample Discipline
Two walk-forward tracks were implemented and verified:
1. **Track 1: Full Tier 2 Development ($N=750$ Decisions):**
   - Decisions: Session indices 400 to 1149 (`2022-08-05` to `2025-08-01`).
   - First eligible prediction date: `2022-08-05` (index 400).
   - Training window at step $t$: $[21, t-1]$. The initial training fold has $399 - 21 + 1 = 379$ sessions, using strictly approved Tier 1 warm-up history (`2021-02-03` to `2022-08-04`).
   - **Out-of-sample Status:** Genuinely out-of-sample. Parameter estimation (OLS $\beta_0, \beta_d, \beta_w, \beta_m$) uses strictly historical sessions up to $t-1$. At decision time $t$, $\mathbf{x}_t$ is applied to $\hat{\beta}$ to produce $\hat{\sigma}_{t+1}$.
2. **Track 2: Strict Tier 2 Isolation ($N=500$ Decisions):**
   - Decisions: Session indices 650 to 1149 (`2023-08-07` to `2025-08-01`).
   - Training fold at step $t$: $[400, t-1]$. The initial training fold uses strictly the first 250 sessions of Tier 2 (`2022-08-05` to `2023-08-04`, exactly 1 trading year). Tier 1 history is completely excluded.
   - Benchmarks (Persistence and Rolling-20) are evaluated on the exact same 500 sessions.

### 2.4 Stationarity and Dynamic AR(22) Structure
The prompt instructed: *"Do not assume a coefficient sum below one establishes stationarity without assessing the precise dynamic specification. State only what the implementation supports."*

An exact mathematical examination of the Corsi (2009) dynamic specification was conducted:
$$\sigma_{t+1} = \beta_0 + \beta_d \sigma_t + \beta_w \left(\frac{1}{5}\sum_{i=0}^4 \sigma_{t-i}\right) + \beta_m \left(\frac{1}{22}\sum_{i=0}^{21} \sigma_{t-i}\right) + \epsilon_{t+1}$$
This is equivalent to a restricted $AR(22)$ process:
$$\sigma_{t+1} = \beta_0 + \sum_{j=1}^{22} \alpha_j \sigma_{t+1-j} + \epsilon_{t+1}$$
Where the lag coefficients $\alpha_j$ are:
$$\alpha_1 = \beta_d + \frac{1}{5}\beta_w + \frac{1}{22}\beta_m$$
$$\alpha_j = \frac{1}{5}\beta_w + \frac{1}{22}\beta_m \quad \text{for } j \in \{2, 3, 4, 5\}$$
$$\alpha_j = \frac{1}{22}\beta_m \quad \text{for } j \in \{6, 7, \dots, 22\}$$
The sum of AR coefficients is:
$$\sum_{j=1}^{22} \alpha_j = \beta_d + 5 \left(\frac{1}{5}\beta_w\right) + 22 \left(\frac{1}{22}\beta_m\right) = \beta_d + \beta_w + \beta_m$$
Because all estimated coefficients $\beta_d, \beta_w, \beta_m > 0$, all lag coefficients $\alpha_j > 0$. For any autoregressive process with strictly positive lag coefficients, $\sum_{j=1}^p \alpha_j < 1$ is both necessary and sufficient for all roots of the characteristic polynomial $1 - \sum_{j=1}^{22} \alpha_j z^j = 0$ to lie strictly outside the unit circle $|z| > 1$.
- For AAPL: $\sum \beta = 0.8206 < 1.0$ (root magnitude $|z_1| \approx 1.22$).
- For SPY: $\sum \beta = 0.8661 < 1.0$ (root magnitude $|z_1| \approx 1.15$).
Therefore, the implementation strictly supports dynamic covariance stationarity and mean-reversion toward $\mu = \frac{\beta_0}{1 - \sum \beta}$.

---

## 3. Independent Metric Recomputation

**Classification: PASS**

From the staged predictions dataframe [`har_rv_predictions_p2_2.parquet`](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/data/staging/volatility_p2_2/har_rv_predictions_p2_2.parquet), MAE, RMSE, and variance QLIKE were independently recomputed at full double-precision floating-point resolution ($64$-bit float):

$$\text{MAE} = \frac{1}{N}\sum_{t=1}^N |\sigma_{t+1} - \hat{\sigma}_{t+1}|, \quad \text{RMSE} = \sqrt{\frac{1}{N}\sum_{t=1}^N (\sigma_{t+1} - \hat{\sigma}_{t+1})^2}$$
$$\text{QLIKE}(\sigma^2, \hat{\sigma}^2) = \frac{1}{N}\sum_{t=1}^N \left( \frac{\sigma_{t+1}^2}{\hat{\sigma}_{t+1}^2} - \ln\frac{\sigma_{t+1}^2}{\hat{\sigma}_{t+1}^2} - 1 \right)$$
Where predicted variance for HAR-RV(vol) is constructed as $\hat{\sigma}^2_{t+1} = (\hat{\sigma}_{t+1})^2$, using the documented numerical floor of $10^{-12}$.

### Recomputation Audit Results

| Asset & Evaluation Track | Model / Benchmark | Metric | Recomputed Value | Saved Value (`har_rv_metrics_p2_2.json`) | Absolute Difference |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **AAPL Track 1 (750 sessions)** | Persistence | MAE<br>RMSE<br>QLIKE | 0.00440004<br>0.00621776<br>0.47751717 | 0.00440004<br>0.00621776<br>0.47751717 | **0.00e+00**<br>**0.00e+00**<br>**0.00e+00** |
| | Rolling-20 | MAE<br>RMSE<br>QLIKE | 0.00399499<br>0.00622126<br>0.35194648 | 0.00399499<br>0.00622126<br>0.35194648 | **0.00e+00**<br>**0.00e+00**<br>**0.00e+00** |
| | **HAR-RV (vol) [Primary]** | MAE<br>RMSE<br>QLIKE | **0.00361822**<br>**0.00544304**<br>**0.29867966** | **0.00361822**<br>**0.00544304**<br>**0.29867966** | **0.00e+00**<br>**0.00e+00**<br>**0.00e+00** |
| | HAR-RV (var) [Secondary]| MAE<br>RMSE<br>QLIKE | 0.00396037<br>0.00550416<br>0.29462063 | 0.00396037<br>0.00550416<br>0.29462063 | **0.00e+00**<br>**0.00e+00**<br>**0.00e+00** |
| **AAPL Track 2 (500 sessions)** | Persistence | MAE<br>RMSE<br>QLIKE | 0.00423369<br>0.00596813<br>0.45625578 | 0.00423369<br>0.00596813<br>0.45625578 | **0.00e+00**<br>**0.00e+00**<br>**0.00e+00** |
| | Rolling-20 | MAE<br>RMSE<br>QLIKE | 0.00406836<br>0.00669664<br>0.38427386 | 0.00406836<br>0.00669664<br>0.38427386 | **0.00e+00**<br>**0.00e+00**<br>**0.00e+00** |
| | **HAR-RV (vol) [Primary]** | MAE<br>RMSE<br>QLIKE | **0.00360594**<br>**0.00567938**<br>**0.33208750** | **0.00360594**<br>**0.00567938**<br>**0.33208750** | **0.00e+00**<br>**0.00e+00**<br>**0.00e+00** |
| **SPY Track 1 (750 sessions)** | Persistence | MAE<br>RMSE<br>QLIKE | 0.00258905<br>0.00382850<br>0.61172813 | 0.00258905<br>0.00382850<br>0.61172813 | **0.00e+00**<br>**0.00e+00**<br>**0.00e+00** |
| | Rolling-20 | MAE<br>RMSE<br>QLIKE | 0.00255619<br>0.00392873<br>0.41236354 | 0.00255619<br>0.00392873<br>0.41236354 | **0.00e+00**<br>**0.00e+00**<br>**0.00e+00** |
| | **HAR-RV (vol) [Primary]** | MAE<br>RMSE<br>QLIKE | **0.00222091**<br>**0.00333053**<br>**0.33421168** | **0.00222091**<br>**0.00333053**<br>**0.33421168** | **0.00e+00**<br>**0.00e+00**<br>**0.00e+00** |
| | HAR-RV (var) [Secondary]| MAE<br>RMSE<br>QLIKE | 0.00245291<br>0.00343724<br>0.33288523 | 0.00245291<br>0.00343724<br>0.33288523 | **0.00e+00**<br>**0.00e+00**<br>**0.00e+00** |
| **SPY Track 2 (500 sessions)** | Persistence | MAE<br>RMSE<br>QLIKE | 0.00235894<br>0.00361376<br>0.59538578 | 0.00235894<br>0.00361376<br>0.59538578 | **0.00e+00**<br>**0.00e+00**<br>**0.00e+00** |
| | Rolling-20 | MAE<br>RMSE<br>QLIKE | 0.00250826<br>0.00412816<br>0.46204537 | 0.00250826<br>0.00412816<br>0.46204537 | **0.00e+00**<br>**0.00e+00**<br>**0.00e+00** |
| | **HAR-RV (vol) [Primary]** | MAE<br>RMSE<br>QLIKE | **0.00209107**<br>**0.00336717**<br>**0.35709970** | **0.00209107**<br>**0.00336717**<br>**0.35709970** | **0.00e+00**<br>**0.00e+00**<br>**0.00e+00** |

*Finding:* Zero discrepancies. All metrics verified to full floating-point precision.

---

## 4. Independent Diebold–Mariano Verification

**Classification: PASS**

### 4.1 Loss Differential & Sign Convention
The paired loss differential is defined as:
$$d_t = L_{\text{benchmark}, t} - L_{\text{HAR-RV}, t}$$
- **Interpretation:** A **positive value ($d_t > 0$)** indicates that the benchmark incurred higher loss than HAR-RV; hence, **positive DM statistics favor HAR-RV**.
- **Hypotheses:**
  - $H_0: \mathbb{E}[d_t] = 0$ (Equal predictive accuracy).
  - $H_1: \mathbb{E}[d_t] > 0$ (HAR-RV achieves statistically superior, lower loss than the benchmark).

### 4.2 Kernel, Lag Structure & Finite-Sample Correction
- **Kernel:** Bartlett kernel $w_l = 1 - \frac{l}{\text{max\_lag} + 1}$ for $l=1$.
- **Lag:** For 1-step-ahead forecasts, forecast errors under the null hypothesis are an $MA(0)$ white noise process. With possible conditional heteroskedasticity, a lag of 1 was applied.
- **HAC Variance:** Newey–West variance of the sample mean:
  $$\hat{V}(\bar{d}) = \frac{1}{N} \left[ \hat{\gamma}_0 + 2 \sum_{l=1}^1 \left(1 - \frac{l}{2}\right) \hat{\gamma}_l \right]$$
  $$DM = \frac{\bar{d}}{\sqrt{\hat{V}(\bar{d})}}$$
- **Harvey, Leybourne, & Newbold (1997) Correction:**
  $$HLN = DM \times \sqrt{\frac{N + 1 - 2(1) + \frac{1(0)}{N}}{N}} = DM \times \sqrt{\frac{N - 1}{N}}$$
  Evaluated against Student's $t$-distribution with $N-1$ degrees of freedom.

### 4.3 Recomputation of All Diebold–Mariano Tests

| Test Identifier | Asset & Window | Benchmark & Loss Function | Recomputed $\bar{d}$ | Recomputed HAC SE | Recomputed DM Stat | Recomputed HLN Stat | Recomputed $p_{\text{one-sided}}$ | Saved $p_{\text{one-sided}}$ | Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Test 1** | AAPL (Track 1, 750) | Persistence — Squared Error | `0.00000903` | `0.00000351` | `+2.576570` | `+2.574852` | `0.00511` | `0.00511` | **PASS** |
| **Test 2** | AAPL (Track 1, 750) | Rolling-20 — Squared Error | `0.00000908` | `0.00000365` | `+2.487440` | `+2.485781` | `0.00657` | `0.00657` | **PASS** |
| **Test 3** | AAPL (Track 1, 750) | Persistence — QLIKE | `0.17883751` | `0.02704875` | `+6.611674` | `+6.607264` | `3.71e-11` | `3.71e-11` | **PASS** |
| **Test 4** | AAPL (Track 1, 750) | Rolling-20 — QLIKE | `0.05326682` | `0.01689172` | `+3.153427` | `+3.151324` | `0.00085` | `0.00085` | **PASS** |
| **Test 5** | SPY (Track 1, 750) | Persistence — Squared Error | `0.00000357` | `0.00000100` | `+3.564970` | `+3.562592` | `0.00020` | `0.00020` | **PASS** |
| **Test 6** | SPY (Track 1, 750) | Rolling-20 — Squared Error | `0.00000434` | `0.00000160` | `+2.711381` | `+2.709573` | `0.00345` | `0.00345` | **PASS** |
| **Test 7** | SPY (Track 1, 750) | Persistence — QLIKE | `0.27751645` | `0.04623088` | `+6.002838` | `+5.998834` | `1.55e-09` | `1.55e-09` | **PASS** |
| **Test 8** | SPY (Track 1, 750) | Rolling-20 — QLIKE | `0.07815186` | `0.02013946` | `+3.880533` | `+3.877945` | `5.73e-05` | `5.73e-05` | **PASS** |
| **Test 9** | AAPL (Track 2, 500) | Persistence — Squared Error | `0.00000336` | `0.00000486` | `+0.691614` | `+0.690922` | `0.24497` | `0.24497` | **PASS** |
| **Test 10**| AAPL (Track 2, 500) | Rolling-20 — Squared Error | `0.00001259` | `0.00000542` | `+2.324109` | `+2.321782` | `0.01032` | `0.01032` | **PASS** |
| **Test 11**| AAPL (Track 2, 500) | Persistence — QLIKE | `0.12416828` | `0.03786600` | `+3.279150` | `+3.275868` | `0.00056` | `0.00056` | **PASS** |
| **Test 12**| AAPL (Track 2, 500) | Rolling-20 — QLIKE | `0.05218636` | `0.01944995` | `+2.683110` | `+2.680424` | `0.00380` | `0.00380` | **PASS** |
| **Test 13**| SPY (Track 2, 500) | Persistence — Squared Error | `0.00000172` | `0.00000101` | `+1.699544` | `+1.697843` | `0.04508` | `0.04508` | **PASS** |
| **Test 14**| SPY (Track 2, 500) | Rolling-20 — Squared Error | `0.00000570` | `0.00000233` | `+2.450052` | `+2.447599` | `0.00736` | `0.00736` | **PASS** |
| **Test 15**| SPY (Track 2, 500) | Persistence — QLIKE | `0.23828608` | `0.05753028` | `+4.141925` | `+4.137780` | `2.06e-05` | `2.06e-05` | **PASS** |
| **Test 16**| SPY (Track 2, 500) | Rolling-20 — QLIKE | `0.10494567` | `0.02612282` | `+4.017394` | `+4.013374` | `3.45e-05` | `3.45e-05` | **PASS** |

### 4.4 Multiplicity Correction Analysis
With 16 total hypothesis tests conducted across assets, tracks, and loss functions, multiple comparison corrections were formally evaluated:
- **Bonferroni Family-Wise Error Rate (FWER):** Threshold $\alpha / 16 = 0.05 / 16 = 0.003125$.
  - **8 of 16 tests survive strict Bonferroni correction**:
    - All 4 QLIKE tests in Track 1 (AAPL & SPY vs Persistence & Rolling-20).
    - All 3 SPY QLIKE tests in Track 2 and SPY Squared Error vs Persistence in Track 1 ($p = 0.000195$).
    - AAPL QLIKE vs Persistence in Track 2 ($p = 0.000563$).
- **Benjamini–Hochberg False Discovery Rate (FDR at $q = 0.05$):**
  - **15 of 16 tests are statistically significant under FDR control**.
  - The single non-significant test is Test 9 (AAPL strict Tier 2 Persistence Squared Error, $p = 0.245$), where Persistence and HAR-RV had comparable RMSE on that 500-day quiet sub-period ($0.005968$ vs $0.005679$).
- **Conclusion:** The empirical outperformance of HAR-RV is not a product of data snooping or multiplicity inflation. It represents robust, genuine statistical superiority.

---

## 5. Repeated-Run Reproducibility Verification

**Classification: PASS**

To verify end-to-end reproducibility without altering existing deliverables:
1. The full execution logic of [`fit_har_rv_p2_2.py`](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/data/staging/volatility_p2_2/fit_har_rv_p2_2.py) was executed in an isolated temporary scratch namespace.
2. The produced parquet dataframe and metrics JSON were compared against the staged deliverables:
   - **Parquet Hash:** Reproduced file yielded SHA-256 `e87680e4376a55268be898b28fffaac0fae64e4e109cd77db686440952c0521c`, matching [`har_rv_predictions_p2_2.parquet`](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/data/staging/volatility_p2_2/har_rv_predictions_p2_2.parquet) bitwise.
   - **Array Differences:** Every single element across all 24 prediction columns matched with **`0.00e+00` maximum absolute difference**.
   - **Metrics Equality:** The generated JSON matched [`har_rv_metrics_p2_2.json`](file:///d:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/data/staging/volatility_p2_2/har_rv_metrics_p2_2.json) identically (excluding non-deterministic execution timestamp).
3. Temporary verification artifacts were completely removed after verification.

---

## 6. Post-Run Integrity & Isolation

**Classification: PASS**

- [x] **Canonical Market Datasets:** Bitwise unchanged (`market_raw.parquet` and `market_features.parquet`).
- [x] **P2.1 Deliverables:** Bitwise unchanged (all 8 P2.1 files match manifest hashes).
- [x] **P2.2 Deliverables:** Bitwise unchanged (all 5 P2.2 files match manifest hashes).
- [x] **Protected Report:** `reports/baseline_validation_metrics.json` verified unopened by SHA-256 hash (`22239122...`).
- [x] **Environment File:** `.env` remains completely untouched (size: 56 bytes, unopened).
- [x] **Git Repository State:** Preserved identically (`git status --porcelain=v1` unchanged). Zero commits, reverts, staging, or discards.
- [x] **Holdout Discipline:** Tier 3 holdout (`2025-08-11` onwards) strictly sealed.

---

## 7. Final Recommendation & Authorization for Gate P2.3

### Final Gate Classification: **GO FOR GATE P2.3**

The verification confirms that Gate P2.2 is methodologically sound, mathematically rigorous, completely free of look-ahead bias, and supported by overwhelming statistical evidence.

### Recommended Scope for Gate P2.3 (Volatility-Conditioned Sizing & Risk Parity):
1. **Target-Volatility Position Sizing:**
   Simulate inverse-volatility sizing:
   $$w_t = \min\left(w_{\text{max}}, \frac{\sigma^*}{\hat{\sigma}_{t+1}^{\text{HAR}}}\right)$$
   where $\sigma^*$ is target annualized volatility (e.g., 15%) and $w_{\text{max}}$ is maximum leverage (e.g., 1.5).
2. **Benchmark Baselines:**
   Benchmark HAR-RV sizing against:
   - Unmanaged 100% buy-and-hold ($w_t = 1.0$).
   - Rolling-20 historical volatility sizing ($w_t \propto \frac{\sigma^*}{\sigma^{\text{Roll20}}_t}$).
3. **Execution Reality:**
   Incorporate realistic 5 bps transaction costs and borrowing fees to test whether volatility timing improves Sharpe/Sortino ratios after friction.
4. **Permanent Holdout Seal:**
   Gate P2.3 must remain restricted strictly to the Tier 2 development window. Tier 3 remains sealed until final deployment authorization.

---
*Verification completed. Staging directory `data/staging/volatility_p2_2/` verified in read-only mode. All pre-existing git modifications and untracked files preserved. Canonical datasets and protected baseline report untouched. Awaiting operator authorization.*
