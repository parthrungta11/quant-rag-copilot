# Gate P2.5 — Frozen Holdout Evaluation Protocol

**Protocol Date:** October 26, 2026  
**Author:** Quantitative Verification Agent (Antigravity IDE)  
**Target Evaluation:** Single-Pass Evaluation on Tier 3 Holdout  
**Protocol Status:** **LOCKED & FROZEN BEFORE HOLDOUT ACCESS**  
**Holdout Data Partition:** Tier 3 (`2025-08-11` through `2026-10-19`, 300 sessions)  
**Machine-Readable Companion:** [`holdout_protocol_p2_5.json`](file:///D:/Stock%20Price%20Prediction%20ML/quant-rag-copilot/data/staging/volatility_p2_5/holdout_protocol_p2_5.json)

---

## 1. Protocol Objective & Pre-Commitment Mandate

The objective of Gate P2.5 is to conduct **exactly one unblinded evaluation** of the frozen champion strategy on the previously sealed Tier 3 holdout dataset.

To ensure scientific validity and eliminate data-snooping bias:
1. **This protocol is frozen and recorded cryptographically prior to executing any evaluation code on Tier 3.**
2. **Zero Model Refitting:** The HAR-RV volatility forecasting model is strictly frozen using parameters estimated exclusively on Tier 1 and Tier 2 historical data (up to `2025-08-01`). No model training, coefficient updating, or predictor recalibration is permitted on Tier 3.
3. **Zero Parameter Search:** All thresholds ($\delta = 0.05$), risk targets ($\sigma_{\text{target}} = 15\%$), and execution conventions are frozen. No post-hoc parameter adjustments will be permitted.
4. **Single Pass:** The evaluation is executed once. If an execution or data-alignment anomaly arises, it must be documented as an error rather than patched to rerun the holdout.

---

## 2. Frozen Champion Strategy Specification

### 2.1 Strategy Identifier: `har_rv_vol_targeted_15pct_band_5pct`
- **Asset Universe:** AAPL, SPY, and Cash ($r_f = 0.0\%$).
- **Investment Mandate:** Long-only equity risk-parity allocation with dynamic volatility targeting and cash buffering. Zero leverage, zero shorting ($w_i \ge 0$, $\sum w_i \le 1.0$, $w_{\text{cash}} \ge 0$).

### 2.2 Frozen HAR-RV Predictive Model
The forward Garman–Klass volatility forecast $\widehat{RV}_{t+1}$ for asset $i \in \{\text{AAPL}, \text{SPY}\}$ at session $t$ Close is given by:
$$\widehat{RV}_{i, t+1} = \max\left(10^{-6}, \, \beta_{0, i} + \beta_{d, i} RV_{d, i}(t) + \beta_{w, i} RV_{w, i}(t) + \beta_{m, i} RV_{m, i}(t)\right)$$

Where features observable at session $t$ Close are:
- Daily: $RV_{d, i}(t) = GK_{i, t}$
- Weekly: $RV_{w, i}(t) = \frac{1}{5} \sum_{k=0}^4 GK_{i, t-k}$
- Monthly: $RV_{m, i}(t) = \frac{1}{22} \sum_{k=0}^{21} GK_{i, t-k}$

**Frozen Model Coefficients (Fit strictly on 1,128 sessions up to 2025-08-01):**

| Asset | Intercept ($\beta_0$) | Daily ($\beta_d$) | Weekly ($\beta_w$) | Monthly ($\beta_m$) | Total Persistence ($\sum \beta$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **AAPL** | 0.00228272 | 0.37046807 | 0.23541147 | 0.21527055 | **0.8234** (Stationary) |
| **SPY** | 0.00102513 | 0.35365755 | 0.35510532 | 0.14943880 | **0.8592** (Stationary) |

### 2.3 Equal-Risk-Contribution Relative Weights
$$w_{\text{AAPL}, t}^{\text{ERC}} = \frac{1 / \widehat{RV}_{\text{AAPL}, t+1}}{1 / \widehat{RV}_{\text{AAPL}, t+1} + 1 / \widehat{RV}_{\text{SPY}, t+1}}, \quad w_{\text{SPY}, t}^{\text{ERC}} = 1.0 - w_{\text{AAPL}, t}^{\text{ERC}}$$

### 2.4 Volatility Targeting & Leverage Ceiling
- **Target Risk:** $\sigma_{\text{target}} = 15.0\%$ annualized ($\sigma_{\text{target, daily}} = 0.15 / \sqrt{252} \approx 0.00944911$).
- **Correlation Input:** 63-day rolling return correlation $\hat{\rho}_{63, t} = \text{Corr}(R_{\text{AAPL}}, R_{\text{SPY}})_{[t-62, t]}$.
- **Forecasted Portfolio Volatility:**
  $$\hat{\sigma}_{p, t} = \sqrt{(w_{\text{AAPL}, t}^{\text{ERC}})^2 \widehat{RV}_{\text{AAPL}, t+1}^2 + (w_{\text{SPY}, t}^{\text{ERC}})^2 \widehat{RV}_{\text{SPY}, t+1}^2 + 2 w_{\text{AAPL}, t}^{\text{ERC}} w_{\text{SPY}, t}^{\text{ERC}} \hat{\rho}_{63, t} \widehat{RV}_{\text{AAPL}, t+1} \widehat{RV}_{\text{SPY}, t+1}}$$
- **Leverage Ceiling Scalar:**
  $$L_t = \min\left(1.0, \, \frac{\sigma_{\text{target, daily}}}{\hat{\sigma}_{p, t}}\right)$$
- **Target Holdings:**
  $$w_{\text{AAPL}, t}^* = L_t \times w_{\text{AAPL}, t}^{\text{ERC}}, \quad w_{\text{SPY}, t}^* = L_t \times w_{\text{SPY}, t}^{\text{ERC}}, \quad w_{\text{cash}, t}^* = 1.0 - L_t$$

### 2.5 Absolute 5% No-Trade Band & Full Reset Trigger
At session $t$ Close, post-drift pre-trade weights are:
$$w_{i, t-1}^{\text{drift}} = \frac{w_{i, t-1} (1 + R_{i, t-1})}{1 + R_{p, t-1}^{\text{gross}}} \quad (w_{i, -1}^{\text{drift}} = 0.0 \text{ at } t=0)$$
The maximum risky deviation is:
$$\Delta_t = \max\left(|w_{\text{AAPL}, t}^* - w_{\text{AAPL}, t-1}^{\text{drift}}|, \, |w_{\text{SPY}, t}^* - w_{\text{SPY}, t-1}^{\text{drift}}|\right)$$
- **If $\Delta_t > 0.05$ (Trigger Breach):** Full rebalance to target.
  $$w_{i, t} = w_{i, t}^*, \quad TO_t = \sum_{i \in \{\text{AAPL}, \text{SPY}\}} |w_{i, t}^* - w_{i, t-1}^{\text{drift}}|, \quad \text{Cost}_t = 0.0005 \times TO_t$$
- **If $\Delta_t \le 0.05$ (No-Trade):** Hold drifted weights.
  $$w_{i, t} = w_{i, t-1}^{\text{drift}}, \quad TO_t = 0.0, \quad \text{Cost}_t = 0.0$$

---

## 3. Frozen Benchmark Control Strategies

To isolate and validate performance, the champion is evaluated alongside four predeclared controls:

1. **Unconstrained Daily HAR-RV VT Control (`har_rv_vol_targeted_15pct_daily_control`):**  
   Identical HAR-RV 15% volatility targeting with $\delta = 0.0$ (rebalances daily without threshold dampening). Evaluates whether Band 5% succeeds in eliminating churn without harming risk control.
2. **SPY Buy-and-Hold (`buy_and_hold_spy`):**  
   100% SPY market benchmark ($w_{\text{SPY}} = 1.0$, $w_{\text{AAPL}} = 0.0$, initial trade only). Evaluates broad-market equity capture.
3. **AAPL Buy-and-Hold (`buy_and_hold_aapl`):**  
   100% AAPL single-stock benchmark ($w_{\text{AAPL}} = 1.0$, $w_{\text{SPY}} = 0.0$, initial trade only). Context baseline.
4. **Equal-Weighted Benchmark (`equal_weight_50_50`):**  
   50% AAPL / 50% SPY daily-rebalanced equity benchmark. Evaluates active volatility sizing against static multi-asset diversification.

---

## 4. Evaluation Conventions & Boundaries

1. **Temporal Horizon:** Tier 3 Holdout (`2025-08-11` to `2026-10-19`, 300 calendar trading sessions).
   - Realized Return Sessions ($N=299$): Sessions from `2025-08-11` to `2026-10-16` possess realized Close-to-Close returns $R_{t+1}$.
   - Final Session (`2026-10-19`): Forms weights at 16:00:00 ET, but $R_{T+1}$ is unrealized (final forward state).
2. **Decision Cutoff:** Session $t$ Close (16:00:00 ET).
3. **Return Interval:** Close $t$ to Close $t+1$.
4. **Transaction Cost:** 5 basis points ($c = 0.0005$) applied to two-way turnover $TO_t = \sum |w_i - w_i^{\text{drift}}|$.
5. **Annualization:** 252 days/year, sample standard deviation ($ddof = 1$), $r_f = 0.0\%$.

---

## 5. Predeclared Evaluation Hypotheses & Decision Rules

| Comparison | Target Benchmark | Predeclared Research Hypothesis | Success Threshold |
| :--- | :--- | :--- | :--- |
| **Primary 1** | Daily Control | Band 5% dampens turnover while preserving risk protection. | $\text{Turnover Reduction} \ge 30\%$, $\text{Cost Drag Reduction} \ge 20 \text{ bps}$, and $\text{Max Drawdown within } 2.0\%$ of control. |
| **Primary 2** | SPY Buy-and-Hold | Volatility targeting cushions downside risk. | Max Drawdown strictly less than SPY Max Drawdown; higher Sharpe/Sortino. |
| **Primary 3** | 50/50 Equal-Weight | Dynamic sizing outperforms naive static diversification. | Lower Max Drawdown and superior risk-adjusted Sharpe/Sortino. |

**Classification Criteria:**
- **SUPPORTS:** Champion satisfies Primary 1 and beats either Primary 2 or 3 on risk-adjusted metrics.
- **INCONCLUSIVE:** Champion dampens turnover but exhibits statistical parity with naive controls due to low holdout volatility.
- **DOES NOT SUPPORT:** Champion fails to dampen turnover, suffers severe drawdown degradation, or underperforms cash.

---

## 6. Preflight Hash Commitment

This protocol is frozen and cryptographically hashed prior to holdout execution:
- Machine-Readable: `data/staging/volatility_p2_5/holdout_protocol_p2_5.json`
- Human-Readable: `data/staging/volatility_p2_5/holdout_protocol_p2_5.md`
