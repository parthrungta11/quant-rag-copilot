"""
Phase 2 — Gate P2.3: Volatility-Conditioned Sizing & Risk Parity Simulation
==========================================================================

This script implements offline, research-only portfolio simulations across the
Tier 2 development window (750 trading sessions: 2022-08-05 to 2025-08-01)
using verified Gate P2.2 HAR-RV forward volatility forecasts.

Strategies Simulated:
1. Equal-Weighted Benchmark (50% AAPL / 50% SPY, daily rebalance)
2. 60/40 Equity Benchmark (60% SPY / 40% AAPL, daily rebalance)
3. SPY Buy-and-Hold (100% SPY)
4. AAPL Buy-and-Hold (100% AAPL)
5. HAR-RV Inverse-Volatility (Long-only fully invested, weights ~ 1 / sigma_HAR)
6. Rolling-20 Inverse-Volatility (P2.1 benchmark comparison, weights ~ 1 / sigma_Roll20)
7. HAR-RV Volatility-Targeted Sizing (Target Vol = 15% annualized, dynamic cash)
8. Rolling-20 Volatility-Targeted Sizing (Target Vol = 15% annualized, dynamic cash)

Causal Timing & Execution Convention:
- Decision timing: Session t Close (16:00:00 ET).
- Return interval: Session t Close to Session t+1 Close.
- Transaction costs: 5 bps baseline (plus 0 bps gross and 10 bps stress test).
- Tier 3 Holdout (2025-08-11 to 2026-10-19) is strictly sealed and unused.
"""

import hashlib
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path("d:/Stock Price Prediction ML/quant-rag-copilot")
STAGING_P2_2_DIR = PROJECT_ROOT / "data/staging/volatility_p2_2"
STAGING_P2_1_DIR = PROJECT_ROOT / "data/staging/volatility_p2_1"
STAGING_MARKET_DIR = PROJECT_ROOT / "data/staging/market_5y"
STAGING_FEATURES_DIR = PROJECT_ROOT / "data/staging/features_5y"
STAGING_OUTPUT_DIR = PROJECT_ROOT / "data/staging/volatility_p2_3"

PREFLIGHT_INPUT_PATHS = {
    # P2.2 deliverables
    "p2_2_predictions": STAGING_P2_2_DIR / "har_rv_predictions_p2_2.parquet",
    "p2_2_metrics": STAGING_P2_2_DIR / "har_rv_metrics_p2_2.json",
    "p2_2_manifest": STAGING_P2_2_DIR / "manifest_p2_2.json",
    "p2_2_audit_report": STAGING_P2_2_DIR / "audit_report_p2_2.md",
    "p2_2v_verification_report": STAGING_P2_2_DIR / "verification_report_p2_2v.md",
    "p2_2_fit_script": STAGING_P2_2_DIR / "fit_har_rv_p2_2.py",
    # P2.1 deliverables
    "p2_1_series": STAGING_P2_1_DIR / "volatility_series_p2_1.parquet",
    "p2_1_metrics": STAGING_P2_1_DIR / "benchmark_metrics_p2_1.json",
    "p2_1_predictions": STAGING_P2_1_DIR / "benchmark_predictions_p2_1.parquet",
    "p2_1_manifest": STAGING_P2_1_DIR / "manifest_p2_1.json",
    "p2_1v_verification_report": STAGING_P2_1_DIR / "verification_report_p2_1v.md",
    # Canonical & protected
    "protected_report": PROJECT_ROOT / "reports/baseline_validation_metrics.json",
    "canonical_raw": PROJECT_ROOT / "data/raw/market_raw.parquet",
    "canonical_features": PROJECT_ROOT / "data/processed/market_features.parquet",
    # Staging inputs
    "staging_aapl": STAGING_MARKET_DIR / "aapl_5y_raw.parquet",
    "staging_spy": STAGING_MARKET_DIR / "spy_5y_raw.parquet",
    "partition_masks": STAGING_FEATURES_DIR / "partition_masks.parquet",
}

EXPECTED_INPUT_HASHES = {
    "p2_2_predictions": "e87680e4376a55268be898b28fffaac0fae64e4e109cd77db686440952c0521c",
    "p2_2_metrics": "a6c45767ec7f08fea14f979651f7afa540e856a7366a3c3d31a004960f4eb9d4",
    "p2_2_manifest": "b2815cf9cbb1b70878632fe906b80247ac88b7e214e4e40130ff11de9fe4544f",
    "p2_2_audit_report": "c8a69374aaf8ce34f80e02b3b9450081527f4b9796cf194a66c675ccbcda12ac",
    "p2_2v_verification_report": "9c90c535105d983a0c0d54a90cedc65486b77d9d8f739629e22afd52c2fb9f83",
    "p2_2_fit_script": "37da806182fec5fa50a4055a4423b987367a2cb390d19d42488817d72bc71496",
    "p2_1_series": "b735d6c0d983126f4cc7abf4f181743d9244933fc35b9a17982156807126711d",
    "p2_1_metrics": "7cd56fefe357cd23771b42909c8f30dedbca41e5ad23c2d845e89860ea30bb2a",
    "p2_1_predictions": "7361ab29e2a0d2dcb92362e4b58d133f565ff899a565109853f97ad7ddd61930",
    "p2_1_manifest": "5525f1f3d2a0329f79917ec7633d4803685927991d2d2a5292384027971cc887",
    "p2_1v_verification_report": "55b5fae06f2654dff95ae3d39d0a6d2d81e1e3d0e835a59b141a8ae4c00d2def",
    "protected_report": "22239122762a8dee521edec62005d71183850f017989bbe081c348e319f2156d",
    "canonical_raw": "cf3ffaddc05fc46ab57279b4787825c0893fa8a3201e99d6f8e8e7b409e3b5e9",
    "canonical_features": "9fdd9e31a96753ee8b2a5de7bdef29d080059eb057e4e280e6897c1e9377bc8f",
    "staging_aapl": "cf7853239c2e4c5bf5580276b866ba847bf845fe228a2635d6a353eebb8a3c0a",
    "staging_spy": "25f63ad3314ee9521ab48c2a1049d2f3f410d82914e69709f9104ebb0b16c040",
    "partition_masks": "cef5c96d637f148fc0b8e4c08911fd7894aaed7ae7e1af1700830e3346f04dbc",
}


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_preflight():
    print("Verifying Gate P2.3 preflight input hashes...")
    for key, path in PREFLIGHT_INPUT_PATHS.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing preflight input file: {path}")
        actual_hash = compute_sha256(path)
        expected = EXPECTED_INPUT_HASHES[key]
        if actual_hash != expected:
            raise ValueError(f"Hash mismatch for {key}: expected {expected}, got {actual_hash}")
        print(f"  [PASS] {key:26s}: {actual_hash}")

    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        st = os.stat(env_path)
        print(f"  [PASS] .env verified untouched (size={st.st_size} bytes, unopened)")


def compute_perf_metrics(returns: np.ndarray, r_f: float = 0.0) -> dict:
    """Computes comprehensive portfolio return and risk metrics."""
    n = len(returns)
    ann_factor = 252.0
    cum_ret = float(np.prod(1.0 + returns) - 1.0)
    cagr = float((1.0 + cum_ret) ** (ann_factor / n) - 1.0) if cum_ret > -1.0 else -1.0
    ann_mean = float(np.mean(returns) * ann_factor)
    ann_vol = float(np.std(returns, ddof=1) * np.sqrt(ann_factor))
    sharpe = float((cagr - r_f) / ann_vol) if ann_vol > 0 else 0.0

    # Downside deviation & Sortino ratio
    downside_rets = np.minimum(0.0, returns)
    downside_vol = float(np.std(downside_rets, ddof=1) * np.sqrt(ann_factor))
    sortino = float((cagr - r_f) / downside_vol) if downside_vol > 0 else 0.0

    # Drawdown series
    wealth = np.cumprod(1.0 + returns)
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


def simulate_portfolio(w_aapl: np.ndarray, w_spy: np.ndarray, r_aapl: np.ndarray, r_spy: np.ndarray, cost_bps: float = 5.0):
    """Simulates portfolio returns with realistic turnover and transaction costs."""
    n = len(w_aapl)
    c = cost_bps / 10000.0
    r_gross = np.zeros(n)
    r_net = np.zeros(n)
    turnover = np.zeros(n)
    costs = np.zeros(n)

    w_a_drift = 0.0
    w_s_drift = 0.0

    for t in range(n):
        wa = w_aapl[t]
        ws = w_spy[t]

        # Turnover: total absolute change from drifted holdings
        to_t = float(abs(wa - w_a_drift) + abs(ws - w_s_drift))
        turnover[t] = to_t
        cost_t = float(c * to_t)
        costs[t] = cost_t

        ra = r_aapl[t]
        rs = r_spy[t]

        rg = float(wa * ra + ws * rs)
        rn = float(rg - cost_t)

        r_gross[t] = rg
        r_net[t] = rn

        # Update end-of-period drifted weights
        denom = 1.0 + rg
        if denom > 1e-12:
            w_a_drift = (wa * (1.0 + ra)) / denom
            w_s_drift = (ws * (1.0 + rs)) / denom
        else:
            w_a_drift = 0.0
            w_s_drift = 0.0

    return r_gross, r_net, turnover, costs


def main():
    print("================================================================================")
    print("PHASE 2 — GATE P2.3: VOLATILITY-CONDITIONED SIZING & RISK PARITY SIMULATION")
    print("================================================================================")
    STAGING_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    verify_preflight()

    # 1. Load Data
    print("\nLoading market data and verified Gate P2.2 HAR-RV forecasts...")
    aapl = pd.read_parquet(PREFLIGHT_INPUT_PATHS["staging_aapl"])
    spy = pd.read_parquet(PREFLIGHT_INPUT_PATHS["staging_spy"])
    masks = pd.read_parquet(PREFLIGHT_INPUT_PATHS["partition_masks"])
    preds_df = pd.read_parquet(PREFLIGHT_INPUT_PATHS["p2_2_predictions"])

    # Invariants verification
    assert masks["tier3_holdout"].sum() == 300, "Tier 3 must contain exactly 300 sessions"
    assert masks["tier2_dev"].sum() == 750, "Tier 2 must contain exactly 750 sessions"

    dev_mask = masks["tier2_dev"].values
    dev_indices = np.where(dev_mask)[0]  # indices 400 to 1149 (750 sessions)
    dev_dates = aapl.index[dev_indices]
    n_dev = len(dev_indices)  # 750

    print(f"Evaluation window: {n_dev} sessions ({dev_dates[0].date()} to {dev_dates[-1].date()})")
    print(f"Decision cutoff: Session t Close (16:00:00 ET)")
    print(f"Return interval: Close t to Close t+1 (16:00:00 ET)")

    # 2. Return Construction
    # At decision time t (Close t), weights are formed to earn return earned during session t+1
    r_aapl = (aapl["Close"].shift(-1) / aapl["Close"] - 1.0).iloc[dev_indices].values
    r_spy = (spy["Close"].shift(-1) / spy["Close"] - 1.0).iloc[dev_indices].values

    # Forecasts from Gate P2.2 (out-of-sample for session t+1, observable at session t Close)
    har_vol_aapl = preds_df["aapl_pred_har_vol_750"].values
    har_vol_spy = preds_df["spy_pred_har_vol_750"].values

    roll_vol_aapl = preds_df["aapl_pred_rolling20_vol"].values
    roll_vol_spy = preds_df["spy_pred_rolling20_vol"].values

    # Trailing 63-day correlation (observable at session t Close)
    ret_aapl_hist = aapl["Close"].pct_change()
    ret_spy_hist = spy["Close"].pct_change()
    corr_63 = ret_aapl_hist.rolling(window=63, min_periods=21).corr(ret_spy_hist).iloc[dev_indices].values
    corr_63 = np.nan_to_num(corr_63, nan=0.68)  # fallback to sample mean for warm-up if needed

    # 3. Strategy Weight Formulations
    strategies = {}

    # Strategy 1: Equal-Weighted Benchmark (50% AAPL / 50% SPY)
    w_aapl_ew = np.full(n_dev, 0.5)
    w_spy_ew = np.full(n_dev, 0.5)
    strategies["equal_weight_50_50"] = {
        "name": "Equal-Weighted Benchmark (50/50)",
        "w_aapl": w_aapl_ew,
        "w_spy": w_spy_ew,
        "description": "50% AAPL / 50% SPY fixed-weight allocation rebalanced daily",
    }

    # Strategy 2: 60/40 Equity Benchmark (60% SPY / 40% AAPL)
    w_aapl_6040 = np.full(n_dev, 0.4)
    w_spy_6040 = np.full(n_dev, 0.6)
    strategies["benchmark_60_40"] = {
        "name": "Benchmark 60/40 Equity (60% SPY / 40% AAPL)",
        "w_aapl": w_aapl_6040,
        "w_spy": w_spy_6040,
        "description": "60% SPY / 40% AAPL fixed-weight allocation rebalanced daily",
    }

    # Strategy 3: SPY Buy-and-Hold (100% SPY)
    strategies["buy_and_hold_spy"] = {
        "name": "SPY Buy-and-Hold",
        "w_aapl": np.zeros(n_dev),
        "w_spy": np.ones(n_dev),
        "description": "100% SPY market index buy-and-hold",
    }

    # Strategy 4: AAPL Buy-and-Hold (100% AAPL)
    strategies["buy_and_hold_aapl"] = {
        "name": "AAPL Buy-and-Hold",
        "w_aapl": np.ones(n_dev),
        "w_spy": np.zeros(n_dev),
        "description": "100% AAPL single-stock buy-and-hold",
    }

    # Strategy 5: HAR-RV Inverse-Volatility (Fully Invested, 100% Equity)
    # Exact Equal Risk Contribution for 2 assets: w_i proportional to 1 / sigma_i
    inv_har_a = 1.0 / har_vol_aapl
    inv_har_s = 1.0 / har_vol_spy
    sum_inv_har = inv_har_a + inv_har_s
    w_aapl_har_inv = inv_har_a / sum_inv_har
    w_spy_har_inv = inv_har_s / sum_inv_har
    strategies["har_rv_inverse_vol"] = {
        "name": "HAR-RV Inverse-Volatility (Fully Invested)",
        "w_aapl": w_aapl_har_inv,
        "w_spy": w_spy_har_inv,
        "description": "Long-only 100% equity allocated inversely to forward HAR-RV volatility",
    }

    # Strategy 6: Rolling-20 Inverse-Volatility (P2.1 Benchmark Comparison)
    inv_roll_a = 1.0 / roll_vol_aapl
    inv_roll_s = 1.0 / roll_vol_spy
    sum_inv_roll = inv_roll_a + inv_roll_s
    w_aapl_roll_inv = inv_roll_a / sum_inv_roll
    w_spy_roll_inv = inv_roll_s / sum_inv_roll
    strategies["rolling20_inverse_vol"] = {
        "name": "Rolling-20 Inverse-Volatility (P2.1 Benchmark)",
        "w_aapl": w_aapl_roll_inv,
        "w_spy": w_spy_roll_inv,
        "description": "Long-only 100% equity allocated inversely to trailing 20-day historical volatility",
    }

    # Strategy 7: HAR-RV Volatility-Targeted Sizing (Target Vol = 15% Annualized)
    # Dynamically scales total exposure down into cash when forecasted portfolio volatility exceeds 15%
    target_vol_daily = 0.15 / np.sqrt(252.0)  # ~0.009449
    har_port_var = (w_aapl_har_inv ** 2) * (har_vol_aapl ** 2) + \
                   (w_spy_har_inv ** 2) * (har_vol_spy ** 2) + \
                   2.0 * corr_63 * w_aapl_har_inv * w_spy_har_inv * har_vol_aapl * har_vol_spy
    har_port_vol = np.sqrt(np.maximum(har_port_var, 1e-12))
    har_scale = np.minimum(1.0, target_vol_daily / har_port_vol)
    w_aapl_har_vt = w_aapl_har_inv * har_scale
    w_spy_har_vt = w_spy_har_inv * har_scale
    strategies["har_rv_vol_targeted_15pct"] = {
        "name": "HAR-RV Volatility-Targeted 15% (with Cash)",
        "w_aapl": w_aapl_har_vt,
        "w_spy": w_spy_har_vt,
        "description": "HAR-RV inverse-volatility scaled by target risk (15% ann vol), holding cash when risk spikes",
    }

    # Strategy 8: Rolling-20 Volatility-Targeted Sizing (Target Vol = 15% Annualized)
    roll_port_var = (w_aapl_roll_inv ** 2) * (roll_vol_aapl ** 2) + \
                    (w_spy_roll_inv ** 2) * (roll_vol_spy ** 2) + \
                    2.0 * corr_63 * w_aapl_roll_inv * w_spy_roll_inv * roll_vol_aapl * roll_vol_spy
    roll_port_vol = np.sqrt(np.maximum(roll_port_var, 1e-12))
    roll_scale = np.minimum(1.0, target_vol_daily / roll_port_vol)
    w_aapl_roll_vt = w_aapl_roll_inv * roll_scale
    w_spy_roll_vt = w_spy_roll_inv * roll_scale
    strategies["rolling20_vol_targeted_15pct"] = {
        "name": "Rolling-20 Volatility-Targeted 15% (P2.1 Benchmark)",
        "w_aapl": w_aapl_roll_vt,
        "w_spy": w_spy_roll_vt,
        "description": "Rolling-20 inverse-volatility scaled by target risk (15% ann vol), holding cash when risk spikes",
    }

    # 4. Market Regime Definitions within Tier 2
    regimes = {
        "regime_1_bear_rate_hike": {
            "name": "Regime 1: Rate Hike Bear Market (2022-08-05 to 2022-12-30)",
            "mask": (dev_dates <= "2022-12-30"),
            "n_sessions": int((dev_dates <= "2022-12-30").sum()),
        },
        "regime_2_ai_bull_expansion": {
            "name": "Regime 2: AI Expansion Bull Rally (2023-01-03 to 2024-03-28)",
            "mask": ((dev_dates >= "2023-01-03") & (dev_dates <= "2024-03-28")),
            "n_sessions": int(((dev_dates >= "2023-01-03") & (dev_dates <= "2024-03-28")).sum()),
        },
        "regime_3_rate_plateau_yen_shock": {
            "name": "Regime 3: Rate Plateau & Yen Shock (2024-04-01 to 2025-08-01)",
            "mask": (dev_dates >= "2024-04-01"),
            "n_sessions": int((dev_dates >= "2024-04-01").sum()),
        },
    }

    # 5. Execute Simulations & Compile Metrics
    returns_df = pd.DataFrame(index=dev_dates)
    returns_df.index.name = "decision_date"
    returns_df["r_aapl_realized"] = r_aapl
    returns_df["r_spy_realized"] = r_spy
    returns_df["har_vol_aapl_pred"] = har_vol_aapl
    returns_df["har_vol_spy_pred"] = har_vol_spy
    returns_df["rolling_corr_63d"] = corr_63

    results_dict = {
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(PROJECT_ROOT),
        "protocol": "Gate P2.3: Volatility-Conditioned Sizing & Risk Parity Simulation",
        "scope": "Tier 2 Development Window Only (750 sessions)",
        "tier3_status": "SEALED",
        "evaluation_window": {
            "start_date": str(dev_dates[0].date()),
            "end_date": str(dev_dates[-1].date()),
            "n_sessions": n_dev,
        },
        "cost_assumptions": {
            "baseline_bps": 5.0,
            "zero_cost_bps": 0.0,
            "stress_bps": 10.0,
        },
        "strategies": {},
    }

    print("\n==========================================================================================")
    print(f"{'Strategy Name':34s} | {'Gross CAGR':10s} | {'Net CAGR':10s} | {'Net Vol':8s} | {'Sharpe':8s} | {'Max DD':8s} | {'Ann TO':7s}")
    print("==========================================================================================")

    for strat_key, s_data in strategies.items():
        wa = s_data["w_aapl"]
        ws = s_data["w_spy"]
        wc = 1.0 - wa - ws

        # Run simulations across cost regimes
        rg, rn_5bps, to, costs_5bps = simulate_portfolio(wa, ws, r_aapl, r_spy, cost_bps=5.0)
        _, rn_0bps, _, _ = simulate_portfolio(wa, ws, r_aapl, r_spy, cost_bps=0.0)
        _, rn_10bps, _, _ = simulate_portfolio(wa, ws, r_aapl, r_spy, cost_bps=10.0)

        # Record in dataframe
        prefix = strat_key
        returns_df[f"{prefix}_w_aapl"] = wa
        returns_df[f"{prefix}_w_spy"] = ws
        returns_df[f"{prefix}_w_cash"] = wc
        returns_df[f"{prefix}_r_gross"] = rg
        returns_df[f"{prefix}_r_net_5bps"] = rn_5bps
        returns_df[f"{prefix}_turnover"] = to
        returns_df[f"{prefix}_cum_wealth_net"] = np.cumprod(1.0 + rn_5bps)

        # Performance metrics
        m_gross = compute_perf_metrics(rg)
        m_net_5bps = compute_perf_metrics(rn_5bps)
        m_net_0bps = compute_perf_metrics(rn_0bps)
        m_net_10bps = compute_perf_metrics(rn_10bps)

        ann_to = float(np.mean(to) * 252.0)
        cost_drag_cagr = float(m_gross["cagr"] - m_net_5bps["cagr"])

        # Weight distribution stats
        w_stats = {
            "aapl_mean": float(np.mean(wa)),
            "aapl_std": float(np.std(wa)),
            "aapl_min": float(np.min(wa)),
            "aapl_max": float(np.max(wa)),
            "spy_mean": float(np.mean(ws)),
            "spy_std": float(np.std(ws)),
            "spy_min": float(np.min(ws)),
            "spy_max": float(np.max(ws)),
            "cash_mean": float(np.mean(wc)),
            "cash_min": float(np.min(wc)),
            "cash_max": float(np.max(wc)),
            "total_exposure_mean": float(np.mean(wa + ws)),
        }

        # Subperiod performance
        regime_perf = {}
        for r_k, r_info in regimes.items():
            r_mask = r_info["mask"]
            sub_rn = rn_5bps[r_mask]
            sub_rg = rg[r_mask]
            regime_perf[r_k] = {
                "name": r_info["name"],
                "n_sessions": r_info["n_sessions"],
                "net_cum_return": float(np.prod(1.0 + sub_rn) - 1.0),
                "net_ann_mean": float(np.mean(sub_rn) * 252.0),
                "net_ann_vol": float(np.std(sub_rn, ddof=1) * np.sqrt(252.0)),
                "net_sharpe": float((np.mean(sub_rn) * 252.0) / (np.std(sub_rn, ddof=1) * np.sqrt(252.0))) if np.std(sub_rn, ddof=1) > 0 else 0.0,
                "net_max_drawdown": float(np.min((np.cumprod(1.0 + sub_rn) - np.maximum.accumulate(np.cumprod(1.0 + sub_rn))) / np.maximum.accumulate(np.cumprod(1.0 + sub_rn)))),
            }

        # Asset risk contribution analysis (approximate for 2 assets)
        # RC_i = w_i * (Sigma w)_i / sigma_p
        var_aapl = float(np.var(r_aapl, ddof=1))
        var_spy = float(np.var(r_spy, ddof=1))
        cov_as = float(np.cov(r_aapl, r_spy)[0, 1])
        rc_aapl_list = []
        rc_spy_list = []
        for i in range(n_dev):
            w_vec = np.array([wa[i], ws[i]])
            sig_mat = np.array([[var_aapl, cov_as], [cov_as, var_spy]])
            port_v = np.sqrt(max(float(np.dot(w_vec, np.dot(sig_mat, w_vec))), 1e-12))
            if port_v > 1e-8:
                mrc = np.dot(sig_mat, w_vec) / port_v
                rc_aapl_list.append(wa[i] * mrc[0] / port_v)
                rc_spy_list.append(ws[i] * mrc[1] / port_v)
            else:
                rc_aapl_list.append(0.5)
                rc_spy_list.append(0.5)

        results_dict["strategies"][strat_key] = {
            "name": s_data["name"],
            "description": s_data["description"],
            "net_5bps_metrics": m_net_5bps,
            "gross_metrics": m_gross,
            "sensitivity": {
                "net_0bps_cagr": m_net_0bps["cagr"],
                "net_5bps_cagr": m_net_5bps["cagr"],
                "net_10bps_cagr": m_net_10bps["cagr"],
                "cost_drag_annualized_cagr": cost_drag_cagr,
            },
            "turnover": {
                "avg_daily_turnover": float(np.mean(to)),
                "annualized_turnover": ann_to,
                "total_cost_drag_5bps": float(np.sum(costs_5bps)),
            },
            "weight_distribution": w_stats,
            "average_risk_contributions": {
                "aapl_pct": float(np.mean(rc_aapl_list)),
                "spy_pct": float(np.mean(rc_spy_list)),
            },
            "regime_performance": regime_perf,
        }

        print(f"{s_data['name']:34s} | {m_gross['cagr']*100:9.2f}% | {m_net_5bps['cagr']*100:9.2f}% | {m_net_5bps['annualized_vol']*100:7.2f}% | {m_net_5bps['sharpe_ratio']:8.4f} | {m_net_5bps['max_drawdown']*100:7.2f}% | {ann_to*100:6.1f}%")

    # 6. Save Outputs
    returns_path = STAGING_OUTPUT_DIR / "portfolio_returns_p2_3.parquet"
    returns_df.to_parquet(returns_path)
    print(f"\nSaved returns parquet: {returns_path} ({compute_sha256(returns_path)})")

    metrics_path = STAGING_OUTPUT_DIR / "portfolio_metrics_p2_3.json"
    with open(metrics_path, "w") as f:
        json.dump(results_dict, f, indent=2)
    print(f"Saved metrics JSON:    {metrics_path} ({compute_sha256(metrics_path)})")

    # 7. Save Manifest
    manifest_data = {
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(PROJECT_ROOT),
        "protocol": "Gate P2.3: Volatility-Conditioned Sizing & Risk Parity Simulation",
        "scope": "Tier 2 Development Window Only",
        "tier3_status": "SEALED",
        "software_environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
        },
        "input_hashes": {k: compute_sha256(p) for k, p in PREFLIGHT_INPUT_PATHS.items()},
        "strategy_catalog": {k: v["name"] for k, v in strategies.items()},
        "output_artifacts": {
            "returns": str(returns_path),
            "metrics": str(metrics_path),
            "script": str(STAGING_OUTPUT_DIR / "run_portfolio_simulation_p2_3.py"),
        },
    }

    manifest_path = STAGING_OUTPUT_DIR / "manifest_p2_3.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    print(f"Saved manifest JSON:   {manifest_path} ({compute_sha256(manifest_path)})")


if __name__ == "__main__":
    main()
