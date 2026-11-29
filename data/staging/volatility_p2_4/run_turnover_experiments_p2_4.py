"""
run_turnover_experiments_p2_4.py
================================
Gate P2.4 — Turnover Dampening & Execution Feasibility

This script conducts controlled portfolio turnover dampening experiments across Tier 2 (750 sessions:
2022-08-05 to 2025-08-01).

Experiments:
  1. Daily rebalancing with absolute no-trade bands (delta in {0.01, 0.02, 0.05}).
  2. Weekly rebalancing on Wednesday Close and Friday Close.
  3. Unconstrained daily rebalancing as baseline controls.
  4. Multi-tier cost sensitivity analysis (2, 5, 10, and 15 bps).
  5. Macro regime analysis (Regime 1: Bear Rate Hike, Regime 2: AI Expansion Bull, Regime 3: Rate Plateau/Yen Shock).

Author: Antigravity IDE (Quantitative Verification & Research Agent)
Date: October 2026
"""

import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Paths
PROJECT_ROOT = Path("D:/Stock Price Prediction ML/quant-rag-copilot")
P2_3_DIR = PROJECT_ROOT / "data/staging/volatility_p2_3"
P2_2_DIR = PROJECT_ROOT / "data/staging/volatility_p2_2"
P2_1_DIR = PROJECT_ROOT / "data/staging/volatility_p2_1"
P1_4F_DIR = PROJECT_ROOT / "data/staging/target_p1_4f"
OUTPUT_DIR = PROJECT_ROOT / "data/staging/volatility_p2_4"

EXPECTED_INPUT_HASHES = {
    "p2_3v_report": (
        P2_3_DIR / "verification_report_p2_3v.md",
        "dca12cc08693d0da1b7526a250a5a634a8406bd2ed2cc7481f1388ddce7ff80b",
    ),
    "p2_3_returns": (
        P2_3_DIR / "portfolio_returns_p2_3.parquet",
        "ed4d802f701be7b34922308ddf511c8accafa2af7c29868d2703c55f3128f72f",
    ),
    "p2_3_metrics": (
        P2_3_DIR / "portfolio_metrics_p2_3.json",
        "f0422c332d8f4fa307b78b7bf90ec936a564df212261e0b5e18976793360b504",
    ),
    "p2_3_manifest": (
        P2_3_DIR / "manifest_p2_3.json",
        "bf8bc91b6dae694725c0dfd4c83afaa496e04a9a1dbff5b227f6f49a7f07f488",
    ),
    "p2_3_audit_report": (
        P2_3_DIR / "audit_report_p2_3.md",
        "fb07c3cae24f9532d85b1b66dae0d9425e255673f147f5ede901b9e4bbbcdae2",
    ),
    "p2_3_script": (
        P2_3_DIR / "run_portfolio_simulation_p2_3.py",
        "4b097d45746790cb3b1f7c84c17643c9e1e83ad759e8429965c0711c6c1b5c45",
    ),
    "p2_2_predictions": (
        P2_2_DIR / "har_rv_predictions_p2_2.parquet",
        "e87680e4376a55268be898b28fffaac0fae64e4e109cd77db686440952c0521c",
    ),
    "p2_2_metrics": (
        P2_2_DIR / "har_rv_metrics_p2_2.json",
        "a6c45767ec7f08fea14f979651f7afa540e856a7366a3c3d31a004960f4eb9d4",
    ),
    "p2_2_manifest": (
        P2_2_DIR / "manifest_p2_2.json",
        "b2815cf9cbb1b70878632fe906b80247ac88b7e214e4e40130ff11de9fe4544f",
    ),
    "p2_1_series": (
        P2_1_DIR / "volatility_series_p2_1.parquet",
        "b735d6c0d983126f4cc7abf4f181743d9244933fc35b9a17982156807126711d",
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
    return h.hexdigest()


def verify_preflight() -> None:
    print("=== Gate P2.4 Preflight Verification ===")
    for key, (path, expected_hash) in EXPECTED_INPUT_HASHES.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing required input artifact: {path}")
        actual_hash = compute_sha256(path)
        if actual_hash != expected_hash:
            raise ValueError(f"Hash mismatch for {key}: expected {expected_hash}, got {actual_hash}")
        print(f"  [PASS] {key:20s}: {actual_hash}")

    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        st = os.stat(env_path)
        print(f"  [PASS] .env verified unopened (size: {st.st_size} bytes)")
    print("Preflight verification passed successfully.\n")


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


def simulate_strategy_with_dampening(
    w_aapl_target: np.ndarray,
    w_spy_target: np.ndarray,
    r_aapl: np.ndarray,
    r_spy: np.ndarray,
    dates: pd.DatetimeIndex,
    mode: str = "daily",
    delta: float = 0.0,
    cost_bps: float = 5.0,
    wednesday_rebal_mask: np.ndarray = None,
    friday_rebal_mask: np.ndarray = None,
) -> Dict:
    n = len(w_aapl_target)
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
        elif mode == "daily":
            if delta == 0.0:
                do_rebal = True
            else:
                diff_a = abs(wa_star - w_a_drift)
                diff_s = abs(ws_star - w_s_drift)
                if max(diff_a, diff_s) > delta:
                    do_rebal = True
        elif mode == "weekly_wed":
            if wednesday_rebal_mask[t]:
                do_rebal = True
        elif mode == "weekly_fri":
            if friday_rebal_mask[t]:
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

        # Two-way turnover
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
        "avg_w_aapl": float(np.mean(wa_actual)),
        "avg_w_spy": float(np.mean(ws_actual)),
        "avg_w_cash": float(np.mean(wc_actual)),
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
    print("GATE P2.4 — TURNOVER DAMPENING & EXECUTION FEASIBILITY SIMULATION")
    print("================================================================================")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    verify_preflight()

    # 1. Load Data
    p2_3_returns_path = P2_3_DIR / "portfolio_returns_p2_3.parquet"
    df_p2_3 = pd.read_parquet(p2_3_returns_path)
    n = len(df_p2_3)
    dates = df_p2_3.index
    print(f"Loaded P2.3 returns: shape={df_p2_3.shape}, date range: {dates[0].date()} to {dates[-1].date()}")
    assert n == 750, f"Expected 750 Tier 2 sessions, got {n}"

    r_aapl = df_p2_3["r_aapl_realized"].values
    r_spy = df_p2_3["r_spy_realized"].values

    # Determine weekly rebalancing schedules
    # Group sessions by (year, isocalendar week)
    week_groups = {}
    for i, d in enumerate(dates):
        yw = (d.year, d.isocalendar().week)
        if yw not in week_groups:
            week_groups[yw] = []
        week_groups[yw].append(i)

    # Weekly Wednesday: Wednesday Close if present, else next session in week
    wednesday_rebal = np.zeros(n, dtype=bool)
    for yw, idxs in week_groups.items():
        chosen = None
        for idx in idxs:
            if dates[idx].weekday() == 2:  # Wednesday
                chosen = idx
                break
        if chosen is None:
            for idx in idxs:
                if dates[idx].weekday() > 2:
                    chosen = idx
                    break
        if chosen is None:
            chosen = idxs[0]
        wednesday_rebal[chosen] = True

    # Weekly Friday: Last session of the week (normally Friday, or Thursday if holiday)
    friday_rebal = np.zeros(n, dtype=bool)
    for yw, idxs in week_groups.items():
        friday_rebal[idxs[-1]] = True

    print(f"Wednesday rebalance schedule: {wednesday_rebal.sum()} sessions across 157 weeks")
    print(f"Friday rebalance schedule:    {friday_rebal.sum()} sessions across 157 weeks")

    # Define Active Strategies to test dampening
    active_strategies = {
        "har_rv_vol_targeted_15pct": {
            "name": "HAR-RV Volatility-Targeted 15%",
            "w_aapl": df_p2_3["har_rv_vol_targeted_15pct_w_aapl"].values,
            "w_spy": df_p2_3["har_rv_vol_targeted_15pct_w_spy"].values,
        },
        "rolling20_vol_targeted_15pct": {
            "name": "Rolling-20 Volatility-Targeted 15%",
            "w_aapl": df_p2_3["rolling20_vol_targeted_15pct_w_aapl"].values,
            "w_spy": df_p2_3["rolling20_vol_targeted_15pct_w_spy"].values,
        },
        "har_rv_inverse_vol": {
            "name": "HAR-RV Inverse-Volatility (ERC)",
            "w_aapl": df_p2_3["har_rv_inverse_vol_w_aapl"].values,
            "w_spy": df_p2_3["har_rv_inverse_vol_w_spy"].values,
        },
        "rolling20_inverse_vol": {
            "name": "Rolling-20 Inverse-Volatility (ERC)",
            "w_aapl": df_p2_3["rolling20_inverse_vol_w_aapl"].values,
            "w_spy": df_p2_3["rolling20_inverse_vol_w_spy"].values,
        },
        "equal_weight_50_50": {
            "name": "Equal-Weighted Benchmark (50/50)",
            "w_aapl": df_p2_3["equal_weight_50_50_w_aapl"].values,
            "w_spy": df_p2_3["equal_weight_50_50_w_spy"].values,
        },
    }

    # Predeclared Dampening Variants
    variants = [
        ("control_daily", "Control: Daily Unconstrained", "daily", 0.0),
        ("band_1pct", "Daily Rebalance: 1% No-Trade Band", "daily", 0.01),
        ("band_2pct", "Daily Rebalance: 2% No-Trade Band", "daily", 0.02),
        ("band_5pct", "Daily Rebalance: 5% No-Trade Band", "daily", 0.05),
        ("weekly_wed", "Weekly Rebalance: Wednesday Close", "weekly_wed", 0.0),
        ("weekly_fri", "Weekly Rebalance: Friday Close", "weekly_fri", 0.0),
    ]

    cost_tiers_bps = [2.0, 5.0, 10.0, 15.0]

    regimes = {
        "regime_1_bear_rate_hike": {
            "label": "Regime 1: Bear Rate Hike (2022-08-05 to 2022-12-30)",
            "mask": np.asarray(dates <= "2022-12-30"),
        },
        "regime_2_ai_bull_expansion": {
            "label": "Regime 2: AI Bull Expansion (2023-01-03 to 2024-03-28)",
            "mask": np.asarray((dates >= "2023-01-03") & (dates <= "2024-03-28")),
        },
        "regime_3_rate_plateau_yen_shock": {
            "label": "Regime 3: Rate Plateau & Yen Shock (2024-04-01 to 2025-08-01)",
            "mask": np.asarray(dates >= "2024-04-01"),
        },
    }

    # Data structures for output
    returns_output_dict = {
        "date": dates,
        "r_aapl_realized": r_aapl,
        "r_spy_realized": r_spy,
    }

    results_json = {
        "metadata": {
            "gate": "P2.4",
            "title": "Turnover Dampening & Execution Feasibility",
            "evaluation_period": f"{dates[0].date()} to {dates[-1].date()}",
            "n_sessions": n,
            "baseline_fee_bps": 5.0,
            "cost_tiers_bps": cost_tiers_bps,
            "timestamp": datetime.now().isoformat(),
        },
        "experiments": {},
    }

    print("\n=== RUNNING EXPERIMENTS & COST SENSITIVITY ===")
    for strat_key, strat_info in active_strategies.items():
        print(f"\n--- Strategy: {strat_info['name']} ---")
        wa_target = strat_info["w_aapl"]
        ws_target = strat_info["w_spy"]

        results_json["experiments"][strat_key] = {
            "name": strat_info["name"],
            "variants": {},
        }

        for var_key, var_name, mode, delta in variants:
            # Baseline simulation at 5 bps
            sim_res = simulate_strategy_with_dampening(
                wa_target,
                ws_target,
                r_aapl,
                r_spy,
                dates,
                mode=mode,
                delta=delta,
                cost_bps=5.0,
                wednesday_rebal_mask=wednesday_rebal,
                friday_rebal_mask=friday_rebal,
            )

            # Store return series in parquet
            col_prefix = f"{strat_key}_{var_key}"
            returns_output_dict[f"{col_prefix}_w_aapl"] = sim_res["w_aapl"]
            returns_output_dict[f"{col_prefix}_w_spy"] = sim_res["w_spy"]
            returns_output_dict[f"{col_prefix}_w_cash"] = sim_res["w_cash"]
            returns_output_dict[f"{col_prefix}_r_gross"] = sim_res["r_gross"]
            returns_output_dict[f"{col_prefix}_r_net_5bps"] = sim_res["r_net"]
            returns_output_dict[f"{col_prefix}_turnover"] = sim_res["turnover"]
            returns_output_dict[f"{col_prefix}_rebal_flag"] = sim_res["rebal_flags"].astype(int)

            # Cost sensitivity
            cost_sensitivity = {}
            for c in cost_tiers_bps:
                c_res = simulate_strategy_with_dampening(
                    wa_target,
                    ws_target,
                    r_aapl,
                    r_spy,
                    dates,
                    mode=mode,
                    delta=delta,
                    cost_bps=c,
                    wednesday_rebal_mask=wednesday_rebal,
                    friday_rebal_mask=friday_rebal,
                )
                cost_sensitivity[f"{c:.0f}bps"] = {
                    "net_cagr": c_res["net_metrics"]["cagr"],
                    "net_vol": c_res["net_metrics"]["annualized_vol"],
                    "net_sharpe": c_res["net_metrics"]["sharpe_ratio"],
                    "net_max_dd": c_res["net_metrics"]["max_drawdown"],
                    "cost_drag_bps": c_res["cost_drag_bps"],
                }

            # Regime performance at 5 bps
            regime_perf = {}
            for r_key, r_info in regimes.items():
                r_mask = r_info["mask"]
                sub_rn = sim_res["r_net"][r_mask]
                sub_rg = sim_res["r_gross"][r_mask]
                sub_to = sim_res["turnover"][r_mask]
                sub_rebal = sim_res["rebal_flags"][r_mask]

                sub_net_cum = float(np.prod(1.0 + sub_rn) - 1.0)
                sub_gross_cum = float(np.prod(1.0 + sub_rg) - 1.0)
                sub_vol = float(np.std(sub_rn, ddof=1) * np.sqrt(252.0))
                wealth = np.cumprod(1.0 + sub_rn)
                sub_mdd = float(np.min((wealth - np.maximum.accumulate(wealth)) / np.maximum.accumulate(wealth)))

                regime_perf[r_key] = {
                    "n_sessions": int(r_mask.sum()),
                    "net_cum_return": sub_net_cum,
                    "gross_cum_return": sub_gross_cum,
                    "annualized_vol": sub_vol,
                    "max_drawdown": sub_mdd,
                    "annualized_turnover": float(np.mean(sub_to) * 252.0),
                    "rebal_percentage": float(sub_rebal.mean() * 100.0),
                }

            results_json["experiments"][strat_key]["variants"][var_key] = {
                "name": var_name,
                "mode": mode,
                "delta": delta,
                "full_period_5bps": {
                    "gross": sim_res["gross_metrics"],
                    "net": sim_res["net_metrics"],
                    "annualized_turnover": sim_res["annualized_turnover"],
                    "cost_drag_bps": sim_res["cost_drag_bps"],
                    "rebal_percentage": sim_res["rebal_percentage"],
                    "rebal_count": sim_res["rebal_count"],
                    "avg_weights": {
                        "aapl": sim_res["avg_w_aapl"],
                        "spy": sim_res["avg_w_spy"],
                        "cash": sim_res["avg_w_cash"],
                    },
                },
                "cost_sensitivity": cost_sensitivity,
                "regime_performance": regime_perf,
            }

            net_m = sim_res["net_metrics"]
            print(
                f"  {var_name:32s} | Net CAGR: {net_m['cagr']*100:6.2f}% | "
                f"Net Vol: {net_m['annualized_vol']*100:6.2f}% | Sharpe: {net_m['sharpe_ratio']:5.3f} | "
                f"MaxDD: {net_m['max_drawdown']*100:6.2f}% | Ann TO: {sim_res['annualized_turnover']*100:6.1f}% | "
                f"Rebal: {sim_res['rebal_percentage']:5.1f}%"
            )

    # 2. Save Returns Parquet
    df_returns_out = pd.DataFrame(returns_output_dict, index=dates)
    parquet_path = OUTPUT_DIR / "portfolio_returns_p2_4.parquet"
    df_returns_out.to_parquet(parquet_path)
    print(f"\nSaved returns parquet: {parquet_path} (shape: {df_returns_out.shape})")

    # 3. Save Metrics JSON
    json_path = OUTPUT_DIR / "portfolio_metrics_p2_4.json"
    with open(json_path, "w") as f:
        json.dump(results_json, f, indent=2)
    print(f"Saved metrics JSON: {json_path}")

    # 4. Generate Manifest
    output_files = {
        "run_script": OUTPUT_DIR / "run_turnover_experiments_p2_4.py",
        "returns_parquet": parquet_path,
        "metrics_json": json_path,
    }
    manifest = {
        "gate": "P2.4",
        "title": "Turnover Dampening & Execution Feasibility",
        "timestamp": datetime.now().isoformat(),
        "input_artifacts": {
            k: {"path": str(v[0]), "sha256": compute_sha256(v[0])}
            for k, v in EXPECTED_INPUT_HASHES.items()
        },
        "output_artifacts": {
            k: {"path": str(v), "sha256": compute_sha256(v)}
            for k, v in output_files.items()
            if v.exists()
        },
    }
    manifest_path = OUTPUT_DIR / "manifest_p2_4.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved manifest JSON: {manifest_path}")

    print("\nGate P2.4 Simulation Completed Successfully!")


if __name__ == "__main__":
    main()
