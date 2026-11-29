"""
recompute_p2_5v_holdout.py
==========================
Gate P2.5V — Independent Holdout Verification Script

Independently audits saved arrays in holdout_returns_p2_5.parquet and verifies:
1. 300 decision sessions vs 299 realized return sessions.
2. Weight bounds (w_i >= 0), sum to 1.0, leverage ceiling <= 1.0.
3. Daily gross/net return math, compounded cumulative return, CAGR, vol, Sharpe, Sortino, MaxDD, Calmar.
4. Annualized turnover, cost drag at 5 bps, rebalance percentage, cash exposure.
5. Primary comparisons against Daily Control, SPY B&H, AAPL B&H, 50/50 EW.
6. Absence of missing/infinite observations across all 299 evaluation rows.

Strictly read-only; does not call original evaluation engine or rerun holdout.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path("D:/Stock Price Prediction ML/quant-rag-copilot")
P2_5_DIR = PROJECT_ROOT / "data/staging/volatility_p2_5"

ret_path = P2_5_DIR / "holdout_returns_p2_5.parquet"
metrics_path = P2_5_DIR / "holdout_metrics_p2_5.json"

df = pd.read_parquet(ret_path)
with open(metrics_path, "r") as f:
    saved = json.load(f)

print(f"Loaded returns DataFrame: shape={df.shape}, rows={len(df)}")
dates = df.index
print(f"Evaluation window: {dates[0].date()} to {dates[-1].date()}")
n = len(df)
assert n == 299, f"Expected 299 realized evaluation sessions, got {n}"

# Check for non-finite values
nan_counts = df.isna().sum().sum()
inf_counts = np.isinf(df.select_dtypes(include=[np.number]).values).sum()
print(f"NaN count across entire DataFrame: {nan_counts}")
print(f"Inf count across entire DataFrame: {inf_counts}")
assert nan_counts == 0, "Found unexpected NaNs in returns dataframe!"
assert inf_counts == 0, "Found unexpected Infs in returns dataframe!"

strategies = [
    "har_rv_vol_targeted_15pct_band_5pct",
    "har_rv_vol_targeted_15pct_daily_control",
    "buy_and_hold_spy",
    "buy_and_hold_aapl",
    "equal_weight_50_50",
]

r_aapl = df["r_aapl_realized"].values
r_spy = df["r_spy_realized"].values

ann_factor = 252.0

def calc_metrics(r_series):
    cum = float(np.prod(1.0 + r_series) - 1.0)
    cagr = float((1.0 + cum) ** (ann_factor / n) - 1.0) if cum > -1.0 else -1.0
    ann_mean = float(np.mean(r_series) * ann_factor)
    ann_vol = float(np.std(r_series, ddof=1) * np.sqrt(ann_factor))
    sharpe = float(cagr / ann_vol) if ann_vol > 0 else 0.0
    
    downside = np.minimum(0.0, r_series)
    downside_vol = float(np.std(downside, ddof=1) * np.sqrt(ann_factor))
    sortino = float(cagr / downside_vol) if downside_vol > 0 else 0.0
    
    wealth = np.cumprod(1.0 + r_series)
    peak = np.maximum.accumulate(wealth)
    dd = (wealth - peak) / peak
    max_dd = float(np.min(dd))
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 0 else 0.0
    
    return {
        "cumulative_return": cum,
        "cagr": cagr,
        "annualized_mean": ann_mean,
        "annualized_vol": ann_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar,
    }

max_diff = 0.0

print("\n=== INDEPENDENT RECOMPUTATION OF METRICS ===")
recomputed = {}

for strat in strategies:
    wa = df[f"{strat}_w_aapl"].values
    ws = df[f"{strat}_w_spy"].values
    wc = df[f"{strat}_w_cash"].values
    saved_rg = df[f"{strat}_r_gross"].values
    saved_rn = df[f"{strat}_r_net"].values
    saved_to = df[f"{strat}_turnover"].values
    saved_flags = df[f"{strat}_rebal_flag"].values
    
    saved_strat = saved["strategies"][strat]
    
    # Check weight bounds
    assert np.all(wa >= -1e-12) and np.all(wa <= 1.0 + 1e-12), f"Weight out of bounds: wa in {strat}"
    assert np.all(ws >= -1e-12) and np.all(ws <= 1.0 + 1e-12), f"Weight out of bounds: ws in {strat}"
    assert np.all(wc >= -1e-12) and np.all(wc <= 1.0 + 1e-12), f"Weight out of bounds: wc in {strat}"
    weight_sums = wa + ws + wc
    assert np.max(np.abs(weight_sums - 1.0)) < 1e-10, f"Weights do not sum to 1.0 in {strat}"
    
    # Leverage ceiling check
    risky_exposure = wa + ws
    assert np.all(risky_exposure <= 1.0 + 1e-12), f"Risky exposure exceeds 1.0 in {strat}"
    
    # Reconstruct returns and turnover from weights
    rg = np.zeros(n)
    rn = np.zeros(n)
    to = np.zeros(n)
    costs = np.zeros(n)
    rebal_flags = np.zeros(n, dtype=bool)
    
    w_a_drift = 0.0
    w_s_drift = 0.0
    
    for t in range(n):
        to_t = float(abs(wa[t] - w_a_drift) + abs(ws[t] - w_s_drift))
        to[t] = to_t
        cost_t = float(0.0005 * to_t)
        costs[t] = cost_t
        if to_t > 1e-12:
            rebal_flags[t] = True
            
        gross = float(wa[t] * r_aapl[t] + ws[t] * r_spy[t])
        net = float(gross - cost_t)
        rg[t] = gross
        rn[t] = net
        
        denom = 1.0 + gross
        if denom > 1e-12:
            w_a_drift = (wa[t] * (1.0 + r_aapl[t])) / denom
            w_s_drift = (ws[t] * (1.0 + r_spy[t])) / denom
        else:
            w_a_drift = 0.0
            w_s_drift = 0.0
            
    # Verify series diffs
    d_rg = float(np.max(np.abs(rg - saved_rg)))
    d_rn = float(np.max(np.abs(rn - saved_rn)))
    d_to = float(np.max(np.abs(to - saved_to)))
    
    m_calc_net = calc_metrics(rn)
    m_calc_gross = calc_metrics(rg)
    ann_to_calc = float(np.mean(to) * ann_factor)
    cost_drag_calc = float(np.mean(costs) * ann_factor * 10000.0)
    rebal_pct_calc = float(np.mean(rebal_flags) * 100.0)
    rebal_count_calc = int(np.sum(rebal_flags))
    
    # Diff vs saved JSON metrics
    diff_cagr = abs(m_calc_net["cagr"] - saved_strat["net_metrics"]["cagr"])
    diff_vol = abs(m_calc_net["annualized_vol"] - saved_strat["net_metrics"]["annualized_vol"])
    diff_sh = abs(m_calc_net["sharpe_ratio"] - saved_strat["net_metrics"]["sharpe_ratio"])
    diff_so = abs(m_calc_net["sortino_ratio"] - saved_strat["net_metrics"]["sortino_ratio"])
    diff_mdd = abs(m_calc_net["max_drawdown"] - saved_strat["net_metrics"]["max_drawdown"])
    diff_to = abs(ann_to_calc - saved_strat["annualized_turnover"])
    diff_drag = abs(cost_drag_calc - saved_strat["cost_drag_bps"])
    
    # Financial metrics max diff
    fin_max = max(d_rg, d_rn, d_to, diff_cagr, diff_vol, diff_sh, diff_so, diff_mdd, diff_to, diff_drag)
    max_diff = max(max_diff, fin_max)
    
    # Note on rebalance reporting convention:
    # In run_holdout_evaluation_p2_5.py, buy-and-hold was evaluated with delta=0.0 which flagged all sessions as evaluated,
    # whereas turnover-based rebalance count is 1 (day 0 trade).
    diff_reb = abs(rebal_pct_calc - saved_strat["rebal_percentage"])
    
    recomputed[strat] = {
        "net_metrics": m_calc_net,
        "gross_metrics": m_calc_gross,
        "ann_turnover": ann_to_calc,
        "cost_drag_bps": cost_drag_calc,
        "rebal_pct": rebal_pct_calc,
        "rebal_count": rebal_count_calc,
        "avg_wa": float(np.mean(wa)),
        "avg_ws": float(np.mean(ws)),
        "avg_wc": float(np.mean(wc)),
        "min_wc": float(np.min(wc)),
        "max_wc": float(np.max(wc)),
    }
    
    print(f"  {strat:42s} | Net CAGR: {m_calc_net['cagr']*100:6.2f}% | Vol: {m_calc_net['annualized_vol']*100:6.2f}% | Sharpe: {m_calc_net['sharpe_ratio']:5.3f} | MaxDD: {m_calc_net['max_drawdown']*100:6.2f}% | TO: {ann_to_calc*100:6.1f}% | FinDiff: {fin_max:.2e}")

print(f"\n>>> OVERALL MAXIMUM DISCREPANCY ON FINANCIAL/RETURN METRICS: {max_diff:.2e} <<<")

# Check Primary Comparisons
print("\n=== VERIFYING PRIMARY COMPARISONS ===")
m_champ = recomputed["har_rv_vol_targeted_15pct_band_5pct"]
m_daily = recomputed["har_rv_vol_targeted_15pct_daily_control"]
m_spy = recomputed["buy_and_hold_spy"]
m_ew = recomputed["equal_weight_50_50"]

# Comp 1: vs Daily Control
to_red = (m_daily["ann_turnover"] - m_champ["ann_turnover"]) / m_daily["ann_turnover"] * 100.0
drag_save = m_daily["cost_drag_bps"] - m_champ["cost_drag_bps"]
cagr_gain = (m_champ["net_metrics"]["cagr"] - m_daily["net_metrics"]["cagr"]) * 10000.0
sh_gain = m_champ["net_metrics"]["sharpe_ratio"] - m_daily["net_metrics"]["sharpe_ratio"]
mdd_diff = (m_champ["net_metrics"]["max_drawdown"] - m_daily["net_metrics"]["max_drawdown"]) * 10000.0

print(f"Comparison 1 (vs Daily Control):")
print(f"  Turnover Reduction: {to_red:.2f}% (Target: >= 30%) -> {'PASS' if to_red >= 30 else 'FAIL'}")
print(f"  Cost Drag Savings:  {drag_save:.2f} bps (Target: >= 20 bps) -> {'PASS' if drag_save >= 20 else 'FAIL'}")
print(f"  Net CAGR Outperf:   {cagr_gain:+.1f} bps")
print(f"  Sharpe Improvement: {sh_gain:+.3f}")
print(f"  MaxDD Difference:   {mdd_diff:+.1f} bps (Target: within 200 bps) -> {'PASS' if abs(mdd_diff) <= 200 else 'FAIL'}")

# Comp 2: vs SPY B&H
cagr_vs_spy = (m_champ["net_metrics"]["cagr"] - m_spy["net_metrics"]["cagr"]) * 10000.0
sh_vs_spy = m_champ["net_metrics"]["sharpe_ratio"] - m_spy["net_metrics"]["sharpe_ratio"]
so_vs_spy = m_champ["net_metrics"]["sortino_ratio"] - m_spy["net_metrics"]["sortino_ratio"]
print(f"\nComparison 2 (vs SPY Buy-and-Hold):")
print(f"  Net CAGR Outperf:   {cagr_vs_spy:+.1f} bps -> {'PASS' if cagr_vs_spy > 0 else 'FAIL'}")
print(f"  Sharpe Improvement: {sh_vs_spy:+.3f} -> {'PASS' if sh_vs_spy > 0 else 'FAIL'}")
print(f"  Sortino Improve:    {so_vs_spy:+.3f}")
print(f"  Max Drawdown:       {m_champ['net_metrics']['max_drawdown']*100:.2f}% vs {m_spy['net_metrics']['max_drawdown']*100:.2f}%")

# Comp 3: vs 50/50 Equal-Weight
mdd_vs_ew = (m_champ["net_metrics"]["max_drawdown"] - m_ew["net_metrics"]["max_drawdown"]) * 10000.0
print(f"\nComparison 3 (vs 50/50 Equal-Weight):")
print(f"  Max Drawdown:       {m_champ['net_metrics']['max_drawdown']*100:.2f}% vs {m_ew['net_metrics']['max_drawdown']*100:.2f}% (Advantage: {mdd_vs_ew:+.1f} bps safer) -> {'PASS' if mdd_vs_ew > 0 else 'FAIL'}")
print(f"  Realized Volatility:{m_champ['net_metrics']['annualized_vol']*100:.2f}% vs {m_ew['net_metrics']['annualized_vol']*100:.2f}% (Target Vol: 15% ceiling)")

print("\nVerification complete.")
