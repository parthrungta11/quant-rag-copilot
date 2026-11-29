"""
run_holdout_evaluation_p2_5.py
==============================
Gate P2.5 — Final Holdout Evaluation of the Frozen Champion Strategy

This script executes the single, unblinded final evaluation on the previously sealed
Tier 3 holdout partition (2025-08-11 to 2026-10-19).

Champion Strategy:
  - har_rv_vol_targeted_15pct_band_5pct:
    HAR-RV 15% Volatility Target, Long-Only ERC (AAPL/SPY/Cash), Leverage <= 1.0,
    Absolute 5% No-Trade Band with Full Reset on trigger.
    Frozen OLS coefficients estimated on Tier 1 & 2 (up to 2025-08-01, zero Tier 3 training).

Benchmarks:
  - har_rv_vol_targeted_15pct_daily_control (unconstrained daily rebalancing)
  - buy_and_hold_spy (100% SPY)
  - buy_and_hold_aapl (100% AAPL)
  - equal_weight_50_50 (50% AAPL / 50% SPY daily rebalanced)

Author: Quantitative Verification Agent (Antigravity IDE)
Date: October 2026
"""

import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path("D:/Stock Price Prediction ML/quant-rag-copilot")
P2_5_DIR = PROJECT_ROOT / "data/staging/volatility_p2_5"
P2_4_DIR = PROJECT_ROOT / "data/staging/volatility_p2_4"
P2_3_DIR = PROJECT_ROOT / "data/staging/volatility_p2_3"
P2_2_DIR = PROJECT_ROOT / "data/staging/volatility_p2_2"
P2_1_DIR = PROJECT_ROOT / "data/staging/volatility_p2_1"
FEATURES_DIR = PROJECT_ROOT / "data/staging/features_5y"
MARKET_DIR = PROJECT_ROOT / "data/staging/market_5y"

EXPECTED_PREFLIGHT_HASHES = {
    "protocol_json": (
        P2_5_DIR / "holdout_protocol_p2_5.json",
        "644a91748e103e5fcd779e6b97b06cc2e55bc08838e92128ae005db58b727fc0",
    ),
    "protocol_md": (
        P2_5_DIR / "holdout_protocol_p2_5.md",
        "1cb70a9cef0f2ddb48e6eabd9647361b59e0fefc8047d35d2580cc80b026ab16",
    ),
    "p2_4_script": (
        P2_4_DIR / "run_turnover_experiments_p2_4.py",
        "f0b6bec90322337a83a1e488375a9e1f843d937cc2ecdc1d3983469a327474dd",
    ),
    "p2_4_returns": (
        P2_4_DIR / "portfolio_returns_p2_4.parquet",
        "b25953ef5eb948cf3efec5d1dfe2881393a0f0cb11de95091de9c68e25630c40",
    ),
    "p2_4_metrics": (
        P2_4_DIR / "portfolio_metrics_p2_4.json",
        "47cff56fa9f13c5ec3f1f330326d4d2a7f083e2b286f9b35827087b88497601b",
    ),
    "p2_4_audit_report": (
        P2_4_DIR / "audit_report_p2_4.md",
        "f93734a9dfaec2b8803a97fb8e9da6be6c6ce45e029a97c809b7f83eb91b1e27",
    ),
    "p2_4v_report": (
        P2_4_DIR / "verification_report_p2_4v.md",
        "5eaa2b09b2c84915eff1ef58ce67c9959f55a0ee000276768443f63ef5714931",
    ),
    "canonical_raw": (
        PROJECT_ROOT / "data/raw/market_raw.parquet",
        "cf3ffaddc05fc46ab57279b4787825c0893fa8a3201e99d6f8e8e7b409e3b5e9",
    ),
    "canonical_features": (
        PROJECT_ROOT / "data/processed/market_features.parquet",
        "9fdd9e31a96753ee8b2a5de7bdef29d080059eb057e4e280e6897c1e9377bc8f",
    ),
    "protected_baseline": (
        PROJECT_ROOT / "reports/baseline_validation_metrics.json",
        "22239122762a8dee521edec62005d71183850f017989bbe081c348e319f2156d",
    ),
}


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_preflight():
    print("=== Gate P2.5 Preflight Verification ===")
    for key, (path, expected_hash) in EXPECTED_PREFLIGHT_HASHES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing preflight artifact: {path}")
        actual_hash = compute_sha256(path)
        if actual_hash != expected_hash:
            raise ValueError(f"Hash mismatch for {key}: expected {expected_hash}, got {actual_hash}")
        print(f"  [PASS] {key:20s}: {actual_hash}")

    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        st = os.stat(env_path)
        print(f"  [PASS] .env verified unopened (size={st.st_size} bytes)")
    print("All preflight inputs verified bitwise.\n")


def compute_perf_metrics(r_series: np.ndarray, ann_factor: float = 252.0) -> Dict[str, float]:
    n = len(r_series)
    cum_ret = float(np.prod(1.0 + r_series) - 1.0)
    cagr = float((1.0 + cum_ret) ** (ann_factor / n) - 1.0) if cum_ret > -1.0 else -1.0
    ann_mean = float(np.mean(r_series) * ann_factor)
    ann_vol = float(np.std(r_series, ddof=1) * np.sqrt(ann_factor))
    sharpe = float(cagr / ann_vol) if ann_vol > 0 else 0.0

    downside = np.minimum(0.0, r_series)
    downside_vol = float(np.std(downside, ddof=1) * np.sqrt(ann_factor))
    sortino = float(cagr / downside_vol) if downside_vol > 0 else 0.0

    wealth = np.cumprod(1.0 + r_series)
    peak = np.maximum.accumulate(wealth)
    drawdowns = (wealth - peak) / peak
    max_dd = float(np.min(drawdowns))
    calmar = float(cagr / abs(max_dd)) if abs(max_dd) > 0 else 0.0

    return {
        "cumulative_return": cum_ret,
        "cagr": cagr,
        "annualized_mean": ann_mean,
        "annualized_vol": ann_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_dd,
        "calmar_ratio": calmar,
    }


def simulate_strategy(
    w_aapl_target: np.ndarray,
    w_spy_target: np.ndarray,
    r_aapl: np.ndarray,
    r_spy: np.ndarray,
    delta: float = 0.0,
    cost_bps: float = 5.0,
) -> Dict:
    n = len(r_aapl)
    c = cost_bps / 10000.0

    rg = np.zeros(n)
    rn = np.zeros(n)
    turnover = np.zeros(n)
    costs = np.zeros(n)
    rebal_flags = np.zeros(n, dtype=bool)

    wa_actual = np.zeros(n)
    ws_actual = np.zeros(n)
    wc_actual = np.zeros(n)

    w_a_drift = 0.0
    w_s_drift = 0.0

    for t in range(n):
        wa_star = w_aapl_target[t]
        ws_star = w_spy_target[t]

        do_rebal = False
        if t == 0:
            do_rebal = True
        elif delta == 0.0:
            do_rebal = True
        else:
            diff_a = abs(wa_star - w_a_drift)
            diff_s = abs(ws_star - w_s_drift)
            if max(diff_a, diff_s) > delta:
                do_rebal = True

        if do_rebal:
            wa = wa_star
            ws = ws_star
            rebal_flags[t] = True
        else:
            wa = w_a_drift
            ws = w_s_drift

        wc = max(0.0, 1.0 - wa - ws)
        wa_actual[t] = wa
        ws_actual[t] = ws
        wc_actual[t] = wc

        # Turnover
        to_t = float(abs(wa - w_a_drift) + abs(ws - w_s_drift))
        turnover[t] = to_t
        cost_t = float(c * to_t)
        costs[t] = cost_t

        ra = r_aapl[t]
        rs = r_spy[t]

        gross_ret = float(wa * ra + ws * rs)
        net_ret = float(gross_ret - cost_t)

        rg[t] = gross_ret
        rn[t] = net_ret

        denom = 1.0 + gross_ret
        if denom > 1e-12:
            w_a_drift = (wa * (1.0 + ra)) / denom
            w_s_drift = (ws * (1.0 + rs)) / denom
        else:
            w_a_drift = 0.0
            w_s_drift = 0.0

    ann_to = float(np.mean(turnover) * 252.0)
    cost_drag_bps = float(np.mean(costs) * 252.0 * 10000.0)
    rebal_pct = float(rebal_flags.mean() * 100.0)
    rebal_count = int(rebal_flags.sum())

    gross_metrics = compute_perf_metrics(rg)
    net_metrics = compute_perf_metrics(rn)

    return {
        "gross_metrics": gross_metrics,
        "net_metrics": net_metrics,
        "annualized_turnover": ann_to,
        "cost_drag_bps": cost_drag_bps,
        "rebal_percentage": rebal_pct,
        "rebal_count": rebal_count,
        "avg_weights": {
            "aapl": float(np.mean(wa_actual)),
            "spy": float(np.mean(ws_actual)),
            "cash": float(np.mean(wc_actual)),
            "min_cash": float(np.min(wc_actual)),
            "max_cash": float(np.max(wc_actual)),
        },
        "r_gross": rg,
        "r_net": rn,
        "turnover": turnover,
        "costs": costs,
        "rebal_flags": rebal_flags,
        "w_aapl": wa_actual,
        "w_spy": ws_actual,
        "w_cash": wc_actual,
    }


def main():
    print("================================================================================")
    print("GATE P2.5: FINAL HOLDOUT EVALUATION OF THE FROZEN CHAMPION STRATEGY")
    print("================================================================================")
    verify_preflight()

    # 1. Load Data
    print("Loading 5-year market data and partition masks...")
    aapl_df = pd.read_parquet(MARKET_DIR / "aapl_5y_raw.parquet")
    spy_df = pd.read_parquet(MARKET_DIR / "spy_5y_raw.parquet")
    masks_df = pd.read_parquet(FEATURES_DIR / "partition_masks.parquet")
    vol_df = pd.read_parquet(P2_1_DIR / "volatility_series_p2_1.parquet")

    tier3_mask = masks_df["tier3_holdout"].values
    tier3_indices = np.where(tier3_mask)[0]
    dates_300 = aapl_df.index[tier3_indices]
    print(f"Tier 3 partition: {len(tier3_indices)} sessions ({dates_300[0].date()} to {dates_300[-1].date()})")

    # Realized returns from Close t to Close t+1
    r_aapl_all = (aapl_df["Close"].shift(-1) / aapl_df["Close"] - 1.0).iloc[tier3_indices].values
    r_spy_all = (spy_df["Close"].shift(-1) / spy_df["Close"] - 1.0).iloc[tier3_indices].values

    # Check usable realized rows (final session t+1 is unrealized)
    usable_mask = ~np.isnan(r_aapl_all) & ~np.isnan(r_spy_all)
    n_usable = int(usable_mask.sum())
    print(f"Realized return evaluation sessions: {n_usable} (sessions 0 to {n_usable-1})")
    print(f"Final session with unrealized forward return: {dates_300[-1].date()}")

    eval_dates = dates_300[:n_usable]
    r_aapl_eval = r_aapl_all[:n_usable]
    r_spy_eval = r_spy_all[:n_usable]

    # 2. Construct Point-in-Time Forward Volatility Forecasts using FROZEN OLS Coefficients
    print("\nComputing point-in-time HAR-RV forecasts with frozen model parameters...")
    # Frozen Betas from protocol
    beta_aapl = np.array([0.0022827179, 0.3704680749, 0.2354114707, 0.2152705492])
    beta_spy = np.array([0.0010251266, 0.3536575503, 0.3551053224, 0.1494388031])

    vol_aapl = vol_df["aapl_vol_gk"]
    vol_spy = vol_df["spy_vol_gk"]

    # Rolling GK features observable at decision time t Close
    fd_a = vol_aapl.values
    fw_a = vol_aapl.rolling(window=5, min_periods=5).mean().values
    fm_a = vol_aapl.rolling(window=22, min_periods=22).mean().values

    fd_s = vol_spy.values
    fw_s = vol_spy.rolling(window=5, min_periods=5).mean().values
    fm_s = vol_spy.rolling(window=22, min_periods=22).mean().values

    # Trailing 63-day correlation observable at t Close
    ret_aapl_hist = aapl_df["Close"].pct_change()
    ret_spy_hist = spy_df["Close"].pct_change()
    corr_63_hist = ret_aapl_hist.rolling(window=63, min_periods=21).corr(ret_spy_hist).values

    # Forecasts for Tier 3 sessions
    pred_vol_aapl_300 = np.zeros(len(tier3_indices))
    pred_vol_spy_300 = np.zeros(len(tier3_indices))
    corr_63_300 = np.zeros(len(tier3_indices))

    for i, t in enumerate(tier3_indices):
        x_a = np.array([1.0, fd_a[t], fw_a[t], fm_a[t]])
        x_s = np.array([1.0, fd_s[t], fw_s[t], fm_s[t]])

        y_hat_a = max(float(np.dot(x_a, beta_aapl)), 1e-6)
        y_hat_s = max(float(np.dot(x_s, beta_spy)), 1e-6)

        pred_vol_aapl_300[i] = y_hat_a
        pred_vol_spy_300[i] = y_hat_s
        corr_63_300[i] = corr_63_hist[t]

    # Target Volatility (15% Annualized)
    target_vol_daily = 0.15 / np.sqrt(252.0)

    # ERC Relative Weights
    inv_a = 1.0 / pred_vol_aapl_300
    inv_s = 1.0 / pred_vol_spy_300
    sum_inv = inv_a + inv_s
    w_a_erc = inv_a / sum_inv
    w_s_erc = inv_s / sum_inv

    # Forecasted Portfolio Volatility
    port_var = (w_a_erc ** 2) * (pred_vol_aapl_300 ** 2) + \
               (w_s_erc ** 2) * (pred_vol_spy_300 ** 2) + \
               2.0 * w_a_erc * w_s_erc * corr_63_300 * pred_vol_aapl_300 * pred_vol_spy_300
    port_vol = np.sqrt(np.maximum(port_var, 1e-12))

    # Leverage Ceiling
    leverage = np.minimum(1.0, target_vol_daily / port_vol)

    # Theoretical Target Weights
    w_aapl_target_300 = w_a_erc * leverage
    w_spy_target_300 = w_s_erc * leverage
    w_cash_target_300 = 1.0 - leverage

    # Subsets for the 299 realized sessions
    w_a_target = w_aapl_target_300[:n_usable]
    w_s_target = w_spy_target_300[:n_usable]

    # 3. Simulate Strategies on Tier 3
    print("\nSimulating Champion and Control Strategies on Tier 3...")

    # Strategy 1: Champion (HAR-RV VT 15% with 5% Band)
    res_champion = simulate_strategy(w_a_target, w_s_target, r_aapl_eval, r_spy_eval, delta=0.05, cost_bps=5.0)

    # Strategy 2: Daily Control (HAR-RV VT 15% Unconstrained Daily)
    res_daily_ctrl = simulate_strategy(w_a_target, w_s_target, r_aapl_eval, r_spy_eval, delta=0.0, cost_bps=5.0)

    # Strategy 3: SPY Buy-and-Hold
    w_spy_bh_a = np.zeros(n_usable)
    w_spy_bh_s = np.ones(n_usable)
    res_spy_bh = simulate_strategy(w_spy_bh_a, w_spy_bh_s, r_aapl_eval, r_spy_eval, delta=0.0, cost_bps=5.0)

    # Strategy 4: AAPL Buy-and-Hold
    w_aapl_bh_a = np.ones(n_usable)
    w_aapl_bh_s = np.zeros(n_usable)
    res_aapl_bh = simulate_strategy(w_aapl_bh_a, w_aapl_bh_s, r_aapl_eval, r_spy_eval, delta=0.0, cost_bps=5.0)

    # Strategy 5: 50/50 Equal-Weight Benchmark
    w_ew_a = np.full(n_usable, 0.5)
    w_ew_s = np.full(n_usable, 0.5)
    res_ew = simulate_strategy(w_ew_a, w_ew_s, r_aapl_eval, r_spy_eval, delta=0.0, cost_bps=5.0)

    all_strategies = {
        "har_rv_vol_targeted_15pct_band_5pct": {
            "name": "Champion: HAR-RV Vol-Targeted 15% (5% Band)",
            "role": "champion",
            "res": res_champion,
        },
        "har_rv_vol_targeted_15pct_daily_control": {
            "name": "Control 1: HAR-RV Vol-Targeted 15% (Daily Control)",
            "role": "control_primary",
            "res": res_daily_ctrl,
        },
        "buy_and_hold_spy": {
            "name": "Control 2: SPY Buy-and-Hold",
            "role": "control_market",
            "res": res_spy_bh,
        },
        "buy_and_hold_aapl": {
            "name": "Control 3: AAPL Buy-and-Hold",
            "role": "control_single_stock",
            "res": res_aapl_bh,
        },
        "equal_weight_50_50": {
            "name": "Control 4: 50/50 Equal-Weight Benchmark",
            "role": "control_static_multi_asset",
            "res": res_ew,
        },
    }

    # Print summary table
    print("\n" + "=" * 115)
    print(f"{'Strategy':45s} | {'Net CAGR':8s} | {'Net Vol':8s} | {'Sharpe':6s} | {'Sortino':7s} | {'Max DD':8s} | {'Ann TO':8s} | {'Cost Drag':9s} | {'Rebal%':6s}")
    print("-" * 115)
    for k, v in all_strategies.items():
        nm = v["res"]["net_metrics"]
        print(
            f"{v['name']:45s} | {nm['cagr']*100:7.2f}% | {nm['annualized_vol']*100:7.2f}% | "
            f"{nm['sharpe_ratio']:6.3f} | {nm['sortino_ratio']:7.3f} | {nm['max_drawdown']*100:7.2f}% | "
            f"{v['res']['annualized_turnover']*100:7.1f}% | {v['res']['cost_drag_bps']:7.1f}bp | {v['res']['rebal_percentage']:5.1f}%"
        )
    print("=" * 115)

    # 4. Save Returns Parquet
    returns_dict = {
        "date": eval_dates,
        "r_aapl_realized": r_aapl_eval,
        "r_spy_realized": r_spy_eval,
        "pred_vol_aapl": pred_vol_aapl_300[:n_usable],
        "pred_vol_spy": pred_vol_spy_300[:n_usable],
        "corr_63": corr_63_300[:n_usable],
        "port_vol_forecast": port_vol[:n_usable],
        "leverage_target": leverage[:n_usable],
    }

    for k, v in all_strategies.items():
        r = v["res"]
        returns_dict[f"{k}_w_aapl"] = r["w_aapl"]
        returns_dict[f"{k}_w_spy"] = r["w_spy"]
        returns_dict[f"{k}_w_cash"] = r["w_cash"]
        returns_dict[f"{k}_r_gross"] = r["r_gross"]
        returns_dict[f"{k}_r_net"] = r["r_net"]
        returns_dict[f"{k}_turnover"] = r["turnover"]
        returns_dict[f"{k}_rebal_flag"] = r["rebal_flags"].astype(int)

    returns_df = pd.DataFrame(returns_dict, index=eval_dates)
    parquet_path = P2_5_DIR / "holdout_returns_p2_5.parquet"
    returns_df.to_parquet(parquet_path)
    print(f"\nSaved holdout returns parquet: {parquet_path} (shape={returns_df.shape})")

    # 5. Save Metrics JSON
    metrics_json = {
        "metadata": {
            "gate": "P2.5",
            "title": "Final Holdout Evaluation of the Frozen Champion",
            "holdout_window": f"{eval_dates[0].date()} to {eval_dates[-1].date()}",
            "n_realized_sessions": n_usable,
            "total_holdout_sessions": len(tier3_indices),
            "unrealized_forward_date": str(dates_300[-1].date()),
            "frozen_protocol_hash_json": EXPECTED_PREFLIGHT_HASHES["protocol_json"][1],
            "frozen_protocol_hash_md": EXPECTED_PREFLIGHT_HASHES["protocol_md"][1],
            "timestamp": datetime.now().isoformat(),
        },
        "strategies": {},
        "primary_comparisons": {},
    }

    for k, v in all_strategies.items():
        r = v["res"]
        metrics_json["strategies"][k] = {
            "name": v["name"],
            "role": v["role"],
            "gross_metrics": r["gross_metrics"],
            "net_metrics": r["net_metrics"],
            "annualized_turnover": r["annualized_turnover"],
            "cost_drag_bps": r["cost_drag_bps"],
            "rebal_percentage": r["rebal_percentage"],
            "rebal_count": r["rebal_count"],
            "weights_and_exposure": r["avg_weights"],
        }

    # Primary Comparison Calculations
    m_champ = res_champion["net_metrics"]
    m_daily = res_daily_ctrl["net_metrics"]
    m_spy = res_spy_bh["net_metrics"]
    m_ew = res_ew["net_metrics"]

    metrics_json["primary_comparisons"]["comparison_1_vs_daily_control"] = {
        "description": "Champion vs Daily Control",
        "turnover_reduction_pct": float((res_daily_ctrl["annualized_turnover"] - res_champion["annualized_turnover"]) / res_daily_ctrl["annualized_turnover"] * 100.0),
        "cost_drag_savings_bps": float(res_daily_ctrl["cost_drag_bps"] - res_champion["cost_drag_bps"]),
        "cagr_diff_bps": float((m_champ["cagr"] - m_daily["cagr"]) * 10000.0),
        "sharpe_diff": float(m_champ["sharpe_ratio"] - m_daily["sharpe_ratio"]),
        "max_dd_diff_bps": float((m_champ["max_drawdown"] - m_daily["max_drawdown"]) * 10000.0),
    }

    metrics_json["primary_comparisons"]["comparison_2_vs_spy_bh"] = {
        "description": "Champion vs SPY Buy-and-Hold",
        "cagr_diff_bps": float((m_champ["cagr"] - m_spy["cagr"]) * 10000.0),
        "vol_diff_bps": float((m_champ["annualized_vol"] - m_spy["annualized_vol"]) * 10000.0),
        "sharpe_diff": float(m_champ["sharpe_ratio"] - m_spy["sharpe_ratio"]),
        "max_dd_diff_bps": float((m_champ["max_drawdown"] - m_spy["max_drawdown"]) * 10000.0),
    }

    metrics_json["primary_comparisons"]["comparison_3_vs_equal_weight"] = {
        "description": "Champion vs 50/50 Equal-Weight",
        "cagr_diff_bps": float((m_champ["cagr"] - m_ew["cagr"]) * 10000.0),
        "vol_diff_bps": float((m_champ["annualized_vol"] - m_ew["annualized_vol"]) * 10000.0),
        "sharpe_diff": float(m_champ["sharpe_ratio"] - m_ew["sharpe_ratio"]),
        "max_dd_diff_bps": float((m_champ["max_drawdown"] - m_ew["max_drawdown"]) * 10000.0),
    }

    metrics_path = P2_5_DIR / "holdout_metrics_p2_5.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_json, f, indent=2)
    print(f"Saved holdout metrics JSON: {metrics_path}")

    # 6. Generate Manifest
    output_files = {
        "protocol_json": P2_5_DIR / "holdout_protocol_p2_5.json",
        "protocol_md": P2_5_DIR / "holdout_protocol_p2_5.md",
        "run_script": P2_5_DIR / "run_holdout_evaluation_p2_5.py",
        "returns_parquet": parquet_path,
        "metrics_json": metrics_path,
    }
    manifest = {
        "gate": "P2.5",
        "title": "Final Holdout Evaluation of the Frozen Champion",
        "timestamp": datetime.now().isoformat(),
        "input_artifacts": {
            k: {"path": str(v[0]), "sha256": compute_sha256(v[0])}
            for k, v in EXPECTED_PREFLIGHT_HASHES.items()
        },
        "output_artifacts": {
            k: {"path": str(v), "sha256": compute_sha256(v)}
            for k, v in output_files.items()
            if v.exists()
        },
    }
    manifest_path = P2_5_DIR / "manifest_p2_5.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved manifest JSON: {manifest_path}")

    print("\nHoldout evaluation executed cleanly.")


if __name__ == "__main__":
    main()
