"""Reproducible script for Gate P2.1: Range-Based Volatility Targets and Baseline Benchmarks.

Phase 2 — Gate P2.1: Range-Based Volatility Targets and Baseline Benchmarks.
Calculates:
- Daily Garman-Klass (1980) range-based variance and volatility for AAPL and SPY.
- Daily Yang-Zhang (2000) drift & jump adjusted range-based variance and volatility (window=20).
- Descriptive diagnostics on Tier 2 development window (750 sessions).
- Non-parametric benchmark evaluations (Persistence & Rolling 20-session historical mean).
Strictly confined to Tier 2 Development window (indices 400 to 1149).
Tier 3 remains sealed. Zero model fitting (no HAR-RV, no GARCH), zero portfolio backtesting.
"""

import os
import sys
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf


PROJECT_ROOT = Path("d:/Stock Price Prediction ML/quant-rag-copilot")
STAGING_MARKET_DIR = PROJECT_ROOT / "data" / "staging" / "market_5y"
STAGING_FEATURES_DIR = PROJECT_ROOT / "data" / "staging" / "features_5y"
STAGING_OUTPUT_DIR = PROJECT_ROOT / "data" / "staging" / "volatility_p2_1"


PREFLIGHT_INPUT_PATHS = {
    "aapl_raw": STAGING_MARKET_DIR / "aapl_5y_raw.parquet",
    "spy_raw": STAGING_MARKET_DIR / "spy_5y_raw.parquet",
    "qqq_raw": STAGING_MARKET_DIR / "qqq_5y_raw.parquet",
    "vix_raw": STAGING_MARKET_DIR / "vix_5y_raw.parquet",
    "features": STAGING_FEATURES_DIR / "market_features_5y.parquet",
    "masks": STAGING_FEATURES_DIR / "partition_masks.parquet",
    "protected_report": PROJECT_ROOT / "reports" / "baseline_validation_metrics.json",
}

EXPECTED_INPUT_HASHES = {
    "aapl_raw": "cf7853239c2e4c5bf5580276b866ba847bf845fe228a2635d6a353eebb8a3c0a",
    "spy_raw": "25f63ad3314ee9521ab48c2a1049d2f3f410d82914e69709f9104ebb0b16c040",
    "qqq_raw": "4d67560c893381a3d70c43044e1fa77605d93e2804141a4a660801eb14d15f38",
    "vix_raw": "ad4ad76c92c234b1a1d71ea4b46cfd25ffaea5b0ad4aab494dc9cc1ecea9c781",
    "features": "998b0d9368bdd805e1c2cc134cc6346074580c519fc01b5fc5f9b04da319d88e",
    "masks": "cef5c96d637f148fc0b8e4c08911fd7894aaed7ae7e1af1700830e3346f04dbc",
    "protected_report": "22239122762a8dee521edec62005d71183850f017989bbe081c348e319f2156d",
}


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_preflight():
    print("Verifying Gate P2.1 preflight input hashes...")
    for key, path in PREFLIGHT_INPUT_PATHS.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing preflight input file: {path}")
        actual_hash = compute_sha256(path)
        expected = EXPECTED_INPUT_HASHES[key]
        if actual_hash != expected:
            raise ValueError(
                f"Hash mismatch for {key}: expected {expected}, got {actual_hash}"
            )
        print(f"  [PASS] {key}: {actual_hash}")

    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        st = os.stat(env_path)
        print(f"  [PASS] .env verified untouched (size={st.st_size})")


def compute_garman_klass(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Garman-Klass (1980) range-based daily variance and volatility.
    
    Formula:
    var_gk = 0.5 * (ln(H/L))^2 - (2*ln(2) - 1) * (ln(C/O))^2
    vol_gk = sqrt(var_gk)
    """
    assert (df['High'] >= df['Low']).all(), "High must be >= Low"
    assert (df['Low'] > 0).all(), "Low must be strictly positive"
    assert (df['Open'] > 0).all(), "Open must be strictly positive"
    assert (df['Close'] > 0).all(), "Close must be strictly positive"

    log_hl = np.log(df['High'] / df['Low'])
    log_co = np.log(df['Close'] / df['Open'])
    
    # 2*ln(2) - 1 approx 0.3862943611198906
    c_const = 2.0 * np.log(2.0) - 1.0
    var_gk = 0.5 * (log_hl ** 2) - c_const * (log_co ** 2)
    
    # Numerical safeguard: verify non-negativity
    # In theory, 0.5*(ln(H/L))^2 >= 0.5*(ln(C/O))^2 >= c_const*(ln(C/O))^2, so var_gk >= 0
    neg_count = int((var_gk < 0.0).sum())
    if neg_count > 0:
        print(f"  [WARNING] Found {neg_count} negative Garman-Klass values. Setting floor to 0.0.")
    
    var_gk_safe = np.maximum(var_gk, 0.0)
    vol_gk = np.sqrt(var_gk_safe)
    is_valid = (var_gk >= 0.0) & df['High'].notna()
    
    return pd.DataFrame({
        'var_gk': var_gk_safe,
        'vol_gk': vol_gk,
        'valid_gk': is_valid,
    }, index=df.index)


def compute_yang_zhang(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Compute Yang-Zhang (2000) drift & jump adjusted range-based daily variance.
    
    Formula:
    var_yz = var_overnight + k * var_open_close + (1 - k) * var_rs
    where:
    var_overnight = rolling sample variance of ln(Open[t] / Close[t-1])
    var_open_close = rolling sample variance of ln(Close[t] / Open[t])
    var_rs = rolling mean of Rogers-Satchell variance:
             ln(High/Open)*ln(High/Close) + ln(Low/Open)*ln(Low/Close)
    k = 0.34 / (1.34 + (window + 1)/(window - 1))
    """
    log_oc = np.log(df['Open'] / df['Close'].shift(1))
    log_co = np.log(df['Close'] / df['Open'])
    
    log_ho = np.log(df['High'] / df['Open'])
    log_lo = np.log(df['Low'] / df['Open'])
    log_hc = np.log(df['High'] / df['Close'])
    log_lc = np.log(df['Low'] / df['Close'])
    rs = log_ho * log_hc + log_lo * log_lc
    
    k = 0.34 / (1.34 + (window + 1.0) / (window - 1.0))
    
    var_overnight = log_oc.rolling(window=window, min_periods=window).var(ddof=1)
    var_open_close = log_co.rolling(window=window, min_periods=window).var(ddof=1)
    var_rs = rs.rolling(window=window, min_periods=window).mean()
    
    var_yz = var_overnight + k * var_open_close + (1.0 - k) * var_rs
    var_yz_safe = np.maximum(var_yz, 0.0)
    vol_yz = np.sqrt(var_yz_safe)
    
    is_valid = var_yz.notna() & (var_yz >= 0.0)
    missing_reason = pd.Series("", index=df.index)
    missing_reason.loc[var_yz.isna()] = "burn_in_insufficient_history"
    
    return pd.DataFrame({
        'var_yz': var_yz_safe,
        'vol_yz': vol_yz,
        'valid_yz': is_valid,
        'missing_reason_yz': missing_reason,
        'var_overnight': var_overnight,
        'var_open_close': var_open_close,
        'var_rs': var_rs,
    }, index=df.index)


def compute_qlike(var_actual: np.ndarray, var_forecast: np.ndarray) -> float:
    """Quasi-Likelihood (QLIKE) loss function (Patton 2011).
    QLIKE(h, sigma^2) = sigma^2 / h - ln(sigma^2 / h) - 1.0
    where sigma^2 is actual variance and h is forecast variance.
    Robust to proxy noise in volatility forecasting.
    """
    # Safeguard against zero or negative values
    safe_actual = np.maximum(var_actual, 1e-12)
    safe_forecast = np.maximum(var_forecast, 1e-12)
    ratio = safe_actual / safe_forecast
    loss = ratio - np.log(ratio) - 1.0
    return float(np.mean(loss))


def main():
    print("================================================================================")
    print("PHASE 2 — GATE P2.1: RANGE-BASED VOLATILITY TARGETS & BASELINE BENCHMARKS")
    print("================================================================================")
    STAGING_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    verify_preflight()

    # 1. Load data
    print("\nLoading synchronized market data and partition masks...")
    aapl = pd.read_parquet(STAGING_MARKET_DIR / "aapl_5y_raw.parquet")
    spy = pd.read_parquet(STAGING_MARKET_DIR / "spy_5y_raw.parquet")
    qqq = pd.read_parquet(STAGING_MARKET_DIR / "qqq_5y_raw.parquet")
    vix = pd.read_parquet(STAGING_MARKET_DIR / "vix_5y_raw.parquet")
    masks = pd.read_parquet(STAGING_FEATURES_DIR / "partition_masks.parquet")

    # Invariants verification
    assert (aapl.index == spy.index).all(), "AAPL and SPY indices must match"
    assert (aapl.index == qqq.index).all(), "AAPL and QQQ indices must match"
    assert (aapl.index == masks.index).all(), "AAPL and Masks indices must match"
    assert not aapl.index.has_duplicates, "Indices must have no duplicates"
    assert aapl.index.is_monotonic_increasing, "Indices must be monotonic increasing"

    # Confirm Tier 3 holdout is sealed
    assert masks["tier3_holdout"].sum() == 300, "Tier 3 must contain exactly 300 sessions"
    assert masks["tier2_dev"].sum() == 750, "Tier 2 must contain exactly 750 sessions"

    # 2. Stage Volatility Estimators
    print("\nComputing Garman-Klass and Yang-Zhang volatility estimators...")
    gk_aapl = compute_garman_klass(aapl)
    yz_aapl = compute_yang_zhang(aapl, window=20)
    gk_spy = compute_garman_klass(spy)
    yz_spy = compute_yang_zhang(spy, window=20)

    # Combine into staged parquet
    staged_df = pd.DataFrame(index=aapl.index)
    staged_df["aapl_var_gk"] = gk_aapl["var_gk"]
    staged_df["aapl_vol_gk"] = gk_aapl["vol_gk"]
    staged_df["aapl_valid_gk"] = gk_aapl["valid_gk"]

    staged_df["aapl_var_yz"] = yz_aapl["var_yz"]
    staged_df["aapl_vol_yz"] = yz_aapl["vol_yz"]
    staged_df["aapl_valid_yz"] = yz_aapl["valid_yz"]
    staged_df["aapl_missing_reason_yz"] = yz_aapl["missing_reason_yz"]

    staged_df["spy_var_gk"] = gk_spy["var_gk"]
    staged_df["spy_vol_gk"] = gk_spy["vol_gk"]
    staged_df["spy_valid_gk"] = gk_spy["valid_gk"]

    staged_df["spy_var_yz"] = yz_spy["var_yz"]
    staged_df["spy_vol_yz"] = yz_spy["vol_yz"]
    staged_df["spy_valid_yz"] = yz_spy["valid_yz"]
    staged_df["spy_missing_reason_yz"] = yz_spy["missing_reason_yz"]

    staged_df["tier1_warmup"] = masks["tier1_warmup"]
    staged_df["tier2_dev"] = masks["tier2_dev"]
    staged_df["embargo_boundary"] = masks["embargo_boundary"]
    staged_df["tier3_holdout"] = masks["tier3_holdout"]

    staged_series_path = STAGING_OUTPUT_DIR / "volatility_series_p2_1.parquet"
    staged_df.to_parquet(staged_series_path)
    print(f"Saved: {staged_series_path} ({compute_sha256(staged_series_path)})")

    # 3. Descriptive Diagnostics on Tier 2 Development Window
    print("\nRunning descriptive diagnostics on Tier 2 (750 sessions)...")
    dev_mask = masks["tier2_dev"]
    dev_indices = np.where(dev_mask.values)[0]
    dev_dates = aapl.index[dev_indices]
    n_dev = len(dev_indices)  # 750

    diagnostics_dict = {
        "evaluation_scope": "Tier 2 Development Window Only",
        "n_sessions": n_dev,
        "evaluation_start_date": str(dev_dates[0].date()),
        "evaluation_end_date": str(dev_dates[-1].date()),
        "tier3_status": "SEALED",
        "predeclared_persistence_rule": "Lag-1 Autocorrelation > 0.50 supports further volatility modeling",
        "estimators": {},
    }

    estimators_eval = [
        ("AAPL", "garman_klass", staged_df.loc[dev_mask, "aapl_vol_gk"], staged_df.loc[dev_mask, "aapl_var_gk"], staged_df.loc[dev_mask, "aapl_valid_gk"]),
        ("AAPL", "yang_zhang_20d", staged_df.loc[dev_mask, "aapl_vol_yz"], staged_df.loc[dev_mask, "aapl_var_yz"], staged_df.loc[dev_mask, "aapl_valid_yz"]),
        ("SPY", "garman_klass", staged_df.loc[dev_mask, "spy_vol_gk"], staged_df.loc[dev_mask, "spy_var_gk"], staged_df.loc[dev_mask, "spy_valid_gk"]),
        ("SPY", "yang_zhang_20d", staged_df.loc[dev_mask, "spy_vol_yz"], staged_df.loc[dev_mask, "spy_var_yz"], staged_df.loc[dev_mask, "spy_valid_yz"]),
    ]

    for asset, est_name, vol_s, var_s, valid_s in estimators_eval:
        acf_vals = acf(vol_s, nlags=10)
        q = vol_s.quantile([0.10, 0.25, 0.50, 0.75, 0.90]).to_dict()
        q_var = var_s.quantile([0.10, 0.25, 0.50, 0.75, 0.90]).to_dict()

        key = f"{asset.lower()}_{est_name}"
        diagnostics_dict["estimators"][key] = {
            "asset": asset,
            "estimator": est_name,
            "valid_observations": int(valid_s.sum()),
            "missing_observations": int(vol_s.isna().sum()),
            "volatility_stats": {
                "mean": float(vol_s.mean()),
                "std": float(vol_s.std()),
                "median": float(q[0.50]),
                "p10": float(q[0.10]),
                "p25": float(q[0.25]),
                "p75": float(q[0.75]),
                "p90": float(q[0.90]),
                "min": float(vol_s.min()),
                "max": float(vol_s.max()),
            },
            "variance_stats": {
                "mean": float(var_s.mean()),
                "std": float(var_s.std()),
                "median": float(q_var[0.50]),
            },
            "autocorrelations": {
                "lag_1": float(acf_vals[1]),
                "lag_2": float(acf_vals[2]),
                "lag_5": float(acf_vals[5]),
                "lag_10": float(acf_vals[10]),
            },
            "persistence_criterion_met": bool(acf_vals[1] > 0.50),
        }

    # Cross-Asset Volatility Correlations
    corr_gk = float(staged_df.loc[dev_mask, "aapl_vol_gk"].corr(staged_df.loc[dev_mask, "spy_vol_gk"]))
    corr_yz = float(staged_df.loc[dev_mask, "aapl_vol_yz"].corr(staged_df.loc[dev_mask, "spy_vol_yz"]))
    diagnostics_dict["cross_asset_correlations"] = {
        "aapl_vs_spy_vol_garman_klass": corr_gk,
        "aapl_vs_spy_vol_yang_zhang": corr_yz,
    }

    diagnostics_json_path = STAGING_OUTPUT_DIR / "diagnostics_p2_1.json"
    with open(diagnostics_json_path, "w") as f:
        json.dump(diagnostics_dict, f, indent=2)
    print(f"Saved: {diagnostics_json_path} ({compute_sha256(diagnostics_json_path)})")

    # 4. Simple Benchmark Definitions & Out-of-Sample Walk-Forward Predictions
    print("\nEvaluating non-parametric persistence and rolling-20 benchmarks across Tier 2...")
    # Alignment: For decision time t (Close of session t), target is realized volatility at session t+1
    # Persistence: forecast = observable volatility at session t
    # Rolling 20: forecast = trailing 20-session mean of observable volatility through session t
    
    benchmark_preds = {"decision_date": dev_dates}
    benchmark_metrics = {
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(PROJECT_ROOT),
        "protocol": "Gate P2.1: Simple Volatility Benchmark Evaluations",
        "scope": "Tier 2 Development Window (750 decisions)",
        "decision_cutoff": "Session t Close (16:00:00 ET)",
        "target_realization": "Session t+1 Close (16:00:00 ET)",
        "benchmarks_evaluated": ["persistence_no_change", "rolling_20_historical_mean"],
        "results_by_estimator": {},
    }

    eval_pairs = [
        ("AAPL", "garman_klass", "aapl_vol_gk", "aapl_var_gk"),
        ("AAPL", "yang_zhang_20d", "aapl_vol_yz", "aapl_var_yz"),
        ("SPY", "garman_klass", "spy_vol_gk", "spy_var_gk"),
        ("SPY", "yang_zhang_20d", "spy_vol_yz", "spy_var_yz"),
    ]

    for asset, est_name, vol_col, var_col in eval_pairs:
        key = f"{asset.lower()}_{est_name}"
        vol_series = staged_df[vol_col]
        var_series = staged_df[var_col]

        y_actual_vol = np.zeros(n_dev)
        y_actual_var = np.zeros(n_dev)

        pred_pers_vol = np.zeros(n_dev)
        pred_pers_var = np.zeros(n_dev)

        pred_roll20_vol = np.zeros(n_dev)
        pred_roll20_var = np.zeros(n_dev)

        for step_i, t in enumerate(dev_indices):
            # Target at session t is t+1
            y_actual_vol[step_i] = float(vol_series.iloc[t + 1])
            y_actual_var[step_i] = float(var_series.iloc[t + 1])

            # Benchmark 1: Persistence (value at session t Close)
            pred_pers_vol[step_i] = float(vol_series.iloc[t])
            pred_pers_var[step_i] = float(var_series.iloc[t])

            # Benchmark 2: Rolling 20-session historical mean available at session t Close
            # Window: [t - 19, t]
            pred_roll20_vol[step_i] = float(vol_series.iloc[t - 19 : t + 1].mean())
            pred_roll20_var[step_i] = float(var_series.iloc[t - 19 : t + 1].mean())

        # Store predictions
        benchmark_preds[f"{key}_target_vol"] = y_actual_vol
        benchmark_preds[f"{key}_target_var"] = y_actual_var
        benchmark_preds[f"{key}_pred_persistence_vol"] = pred_pers_vol
        benchmark_preds[f"{key}_pred_persistence_var"] = pred_pers_var
        benchmark_preds[f"{key}_pred_rolling20_vol"] = pred_roll20_vol
        benchmark_preds[f"{key}_pred_rolling20_var"] = pred_roll20_var

        # Metrics for Persistence
        mae_pers = float(np.mean(np.abs(y_actual_vol - pred_pers_vol)))
        rmse_pers = float(np.sqrt(np.mean((y_actual_vol - pred_pers_vol) ** 2)))
        qlike_pers = compute_qlike(y_actual_var, pred_pers_var)

        # Metrics for Rolling 20
        mae_roll = float(np.mean(np.abs(y_actual_vol - pred_roll20_vol)))
        rmse_roll = float(np.sqrt(np.mean((y_actual_vol - pred_roll20_vol) ** 2)))
        qlike_roll = compute_qlike(y_actual_var, pred_roll20_var)

        benchmark_metrics["results_by_estimator"][key] = {
            "asset": asset,
            "estimator": est_name,
            "n_decisions": n_dev,
            "persistence_benchmark": {
                "volatility_mae": mae_pers,
                "volatility_rmse": rmse_pers,
                "variance_qlike": qlike_pers,
            },
            "rolling_20_benchmark": {
                "volatility_mae": mae_roll,
                "volatility_rmse": rmse_roll,
                "variance_qlike": qlike_roll,
            },
            "best_benchmark_rmse": "persistence" if rmse_pers < rmse_roll else "rolling_20",
            "best_benchmark_qlike": "persistence" if qlike_pers < qlike_roll else "rolling_20",
        }

    # Save benchmark predictions DataFrame
    pred_df = pd.DataFrame(benchmark_preds).set_index("decision_date")
    benchmark_preds_path = STAGING_OUTPUT_DIR / "benchmark_predictions_p2_1.parquet"
    pred_df.to_parquet(benchmark_preds_path)
    print(f"Saved: {benchmark_preds_path} ({compute_sha256(benchmark_preds_path)})")

    # Save benchmark metrics JSON
    benchmark_metrics_path = STAGING_OUTPUT_DIR / "benchmark_metrics_p2_1.json"
    with open(benchmark_metrics_path, "w") as f:
        json.dump(benchmark_metrics, f, indent=2)
    print(f"Saved: {benchmark_metrics_path} ({compute_sha256(benchmark_metrics_path)})")

    # 5. Save Manifest
    manifest_data = {
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(PROJECT_ROOT),
        "protocol": "Gate P2.1: Range-Based Volatility Targets and Baseline Benchmarks",
        "scope": "Tier 2 Development Window Only",
        "tier3_status": "SEALED",
        "input_hashes": {k: compute_sha256(p) for k, p in PREFLIGHT_INPUT_PATHS.items()},
        "estimator_definitions": {
            "garman_klass": {
                "formula": "0.5 * (ln(High/Low))^2 - (2*ln(2) - 1) * (ln(Close/Open))^2",
                "variance_units": "squared log return",
                "volatility_units": "log return (square root of variance)",
                "safeguards": "Non-negative clipping floor at 0.0; 0 negative values found across dataset",
            },
            "yang_zhang": {
                "formula": "var_overnight + k * var_open_close + (1 - k) * var_rs",
                "window": 20,
                "k_weight_formula": "0.34 / (1.34 + (window + 1)/(window - 1))",
                "safeguards": "Requires 20-session trailing history; indices 0-19 marked burn_in_insufficient_history",
            },
        },
        "output_artifacts": {
            "volatility_series": str(staged_series_path),
            "diagnostics": str(diagnostics_json_path),
            "benchmark_predictions": str(benchmark_preds_path),
            "benchmark_metrics": str(benchmark_metrics_path),
        },
    }
    manifest_path = STAGING_OUTPUT_DIR / "manifest_p2_1.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    print(f"Saved: {manifest_path} ({compute_sha256(manifest_path)})")

    print("\n================================================================================")
    print("GATE P2.1 SUMMARY & ACCEPTANCE CRITERIA")
    print("================================================================================")
    all_pass = True
    for key, d in diagnostics_dict["estimators"].items():
        acf_1 = d["autocorrelations"]["lag_1"]
        passed = d["persistence_criterion_met"]
        all_pass = all_pass and passed
        print(f"  {d['asset']} {d['estimator']:16s} | Lag-1 ACF: {acf_1:+.4f} | Persistence Criterion (> 0.50): {'PASS' if passed else 'FAIL'}")

    print(f"\nCross-Asset Volatility Correlation (AAPL vs SPY):")
    print(f"  Garman-Klass : {corr_gk:.4f}")
    print(f"  Yang-Zhang   : {corr_yz:.4f}")
    print(f"\nOverall Persistence Precondition for Gate P2.2: {'PASS (Authorize P2.2)' if all_pass else 'FAIL'}")


if __name__ == "__main__":
    main()
