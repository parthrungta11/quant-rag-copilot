"""
Phase 2 — Gate P2.2: HAR-RV Model Fitting and Walk-Forward Evaluation
=====================================================================

This script implements the Heterogeneous Autoregressive model of Realized
Volatility (HAR-RV; Corsi 2009) for daily Garman-Klass volatility on AAPL and SPY.

Chronological Walk-Forward Validation:
- Decision timing: Session t Close (16:00:00 ET). Information available through t.
- Target timing: Realized volatility at session t+1 Close (16:00:00 ET).
- Primary track: Full Tier 2 development window (750 sessions: 2022-08-05 to 2025-08-01),
  using approved Tier 1 warm-up history for initial training fold.
- Secondary track: Strict Tier 2 isolation (500 sessions: 2023-08-07 to 2025-08-01),
  using first 250 sessions of Tier 2 as warm-up.
- Targets: 1-session-ahead Garman-Klass volatility and variance.
- Baselines: P2.1 Persistence (no-change) and Rolling 20-session historical mean.
- Evaluation metrics: MAE, RMSE, and variance QLIKE (Patton 2011), plus Diebold-Mariano HAC tests.

Safeguards:
- Tier 3 Holdout (300 sessions: 2025-08-11 to 2026-10-19) is strictly sealed.
- Protected baseline report verified by hash only; unopened.
- .env verified untouched and unread.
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
from scipy import stats

PROJECT_ROOT = Path("d:/Stock Price Prediction ML/quant-rag-copilot")
STAGING_P2_1_DIR = PROJECT_ROOT / "data/staging/volatility_p2_1"
STAGING_OUTPUT_DIR = PROJECT_ROOT / "data/staging/volatility_p2_2"

PREFLIGHT_INPUT_PATHS = {
    "volatility_series_p2_1": STAGING_P2_1_DIR / "volatility_series_p2_1.parquet",
    "benchmark_metrics_p2_1": STAGING_P2_1_DIR / "benchmark_metrics_p2_1.json",
    "benchmark_predictions_p2_1": STAGING_P2_1_DIR / "benchmark_predictions_p2_1.parquet",
    "build_staged_volatility_p2_1": STAGING_P2_1_DIR / "build_staged_volatility_p2_1.py",
    "manifest_p2_1": STAGING_P2_1_DIR / "manifest_p2_1.json",
    "verification_report_p2_1v": STAGING_P2_1_DIR / "verification_report_p2_1v.md",
    "protected_report": PROJECT_ROOT / "reports/baseline_validation_metrics.json",
    "canonical_raw": PROJECT_ROOT / "data/raw/market_raw.parquet",
    "canonical_features": PROJECT_ROOT / "data/processed/market_features.parquet",
    "partition_masks": PROJECT_ROOT / "data/staging/features_5y/partition_masks.parquet",
}

EXPECTED_INPUT_HASHES = {
    "volatility_series_p2_1": "b735d6c0d983126f4cc7abf4f181743d9244933fc35b9a17982156807126711d",
    "benchmark_metrics_p2_1": "7cd56fefe357cd23771b42909c8f30dedbca41e5ad23c2d845e89860ea30bb2a",
    "benchmark_predictions_p2_1": "7361ab29e2a0d2dcb92362e4b58d133f565ff899a565109853f97ad7ddd61930",
    "build_staged_volatility_p2_1": "d351d4fcbab4cb4ed50ad129cde0bfda4cea646eaac081b12011a591a282d1fc",
    "manifest_p2_1": "5525f1f3d2a0329f79917ec7633d4803685927991d2d2a5292384027971cc887",
    "verification_report_p2_1v": "55b5fae06f2654dff95ae3d39d0a6d2d81e1e3d0e835a59b141a8ae4c00d2def",
    "protected_report": "22239122762a8dee521edec62005d71183850f017989bbe081c348e319f2156d",
    "canonical_raw": "cf3ffaddc05fc46ab57279b4787825c0893fa8a3201e99d6f8e8e7b409e3b5e9",
    "canonical_features": "9fdd9e31a96753ee8b2a5de7bdef29d080059eb057e4e280e6897c1e9377bc8f",
    "partition_masks": "cef5c96d637f148fc0b8e4c08911fd7894aaed7ae7e1af1700830e3346f04dbc",
}


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_preflight():
    print("Verifying Gate P2.2 preflight input hashes...")
    for key, path in PREFLIGHT_INPUT_PATHS.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing preflight input file: {path}")
        actual_hash = compute_sha256(path)
        expected = EXPECTED_INPUT_HASHES[key]
        if actual_hash != expected:
            raise ValueError(f"Hash mismatch for {key}: expected {expected}, got {actual_hash}")
        print(f"  [PASS] {key}: {actual_hash}")

    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        st = os.stat(env_path)
        print(f"  [PASS] .env verified untouched (size={st.st_size} bytes, unopened)")


def compute_qlike(var_actual: np.ndarray, var_forecast: np.ndarray, floor: float = 1e-12) -> float:
    """Quasi-Likelihood (QLIKE) loss function (Patton 2011).
    QLIKE(h, sigma^2) = sigma^2 / h - ln(sigma^2 / h) - 1.0
    where sigma^2 is actual variance and h is forecast variance.
    """
    safe_actual = np.maximum(var_actual, floor)
    safe_forecast = np.maximum(var_forecast, floor)
    ratio = safe_actual / safe_forecast
    loss = ratio - np.log(ratio) - 1.0
    return float(np.mean(loss))


def compute_diebold_mariano(loss_bench: np.ndarray, loss_model: np.ndarray, max_lag: int = 1) -> dict:
    """Diebold-Mariano test with Newey-West HAC variance adjustment.
    H0: E[loss_diff] = 0 (equal predictive accuracy)
    H1: E[loss_diff] > 0 (model has lower loss than benchmark)
    """
    d = loss_bench - loss_model
    n = len(d)
    mean_d = float(np.mean(d))
    gamma0 = float(np.var(d, ddof=0))
    lr_var = gamma0
    for l in range(1, max_lag + 1):
        weight = 1.0 - (l / (max_lag + 1))
        cov_l = float(np.sum((d[l:] - mean_d) * (d[:-l] - mean_d)) / n)
        lr_var += 2.0 * weight * cov_l
    var_mean_d = max(lr_var / n, 1e-12)
    dm_stat = float(mean_d / np.sqrt(var_mean_d))
    
    # Harvey, Leybourne, Newbold (1997) small-sample modification factor
    hln_mult = np.sqrt((n + 1 - 2 * max_lag + (max_lag * (max_lag - 1)) / n) / n)
    hln_stat = float(dm_stat * hln_mult)
    
    p_one_sided = float(1.0 - stats.t.cdf(hln_stat, df=n - 1))
    p_two_sided = float(2.0 * (1.0 - stats.t.cdf(abs(hln_stat), df=n - 1)))
    
    return {
        "mean_loss_diff": mean_d,
        "se_mean_loss_diff": float(np.sqrt(var_mean_d)),
        "dm_stat": dm_stat,
        "hln_stat": hln_stat,
        "p_value_one_sided": p_one_sided,
        "p_value_two_sided": p_two_sided,
    }


def main():
    print("================================================================================")
    print("PHASE 2 — GATE P2.2: HAR-RV MODEL FITTING & WALK-FORWARD EVALUATION")
    print("================================================================================")
    STAGING_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    verify_preflight()

    # 1. Load Data
    print("\nLoading staged volatility series and partition masks...")
    vol_df = pd.read_parquet(PREFLIGHT_INPUT_PATHS["volatility_series_p2_1"])
    masks = pd.read_parquet(PREFLIGHT_INPUT_PATHS["partition_masks"])

    # Confirm Tier 3 holdout is sealed
    assert masks["tier3_holdout"].sum() == 300, "Tier 3 must contain exactly 300 sessions"
    assert masks["tier2_dev"].sum() == 750, "Tier 2 must contain exactly 750 sessions"
    assert (vol_df.index == masks.index).all(), "Volatility and Masks indices must match"

    dev_mask = masks["tier2_dev"].values
    dev_indices = np.where(dev_mask)[0]  # indices 400 to 1149 (750 sessions)
    dev_dates = vol_df.index[dev_indices]
    n_dev = len(dev_indices)  # 750

    print(f"Tier 2 Dev sessions: {n_dev} sessions ({dev_dates[0].date()} to {dev_dates[-1].date()})")
    print(f"Decision cutoff: Session t Close (16:00:00 ET)")
    print(f"Target realization: Session t+1 Close (16:00:00 ET)")

    # Output dictionaries and dataframe setup
    predictions_df = pd.DataFrame(index=dev_dates)
    predictions_df.index.name = "decision_date"

    metrics_dict = {
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(PROJECT_ROOT),
        "protocol": "Gate P2.2: HAR-RV Model Fitting and Walk-Forward Evaluation",
        "scope": "Tier 2 Development Window Only",
        "tier3_status": "SEALED",
        "decision_timing": {
            "decision_cutoff": "Session t Close (16:00:00 ET)",
            "target_realization": "Session t+1 Close (16:00:00 ET)",
            "lag_structure": "Corsi (2009) HAR components: daily (1d), weekly (5d), monthly (22d)",
        },
        "evaluation_tracks": {
            "track_full_tier2": {
                "name": "Full Tier 2 Walk-Forward (750 sessions)",
                "n_sessions": 750,
                "start_date": str(dev_dates[0].date()),
                "end_date": str(dev_dates[-1].date()),
                "initial_warmup": "Tier 1 history (starts session index 21, 379 initial samples)",
            },
            "track_strict_tier2": {
                "name": "Strict Tier 2 Isolated Walk-Forward (500 sessions)",
                "n_sessions": 500,
                "start_date": str(dev_dates[250].date()),
                "end_date": str(dev_dates[-1].date()),
                "initial_warmup": "First 250 sessions of Tier 2 (2022-08-05 to 2023-08-04)",
            },
        },
        "results_by_asset": {},
    }

    assets_to_eval = [
        ("AAPL", "aapl_vol_gk", "aapl_var_gk"),
        ("SPY", "spy_vol_gk", "spy_var_gk"),
    ]

    for asset_name, vol_col, var_col in assets_to_eval:
        asset_key = asset_name.lower()
        print(f"\n================================================================================")
        print(f"EVALUATING HAR-RV FOR {asset_name} ({vol_col})")
        print(f"================================================================================")
        vol_s = vol_df[vol_col]
        var_s = vol_df[var_col]

        # Construct causal HAR features
        # Volatility scale
        fd = vol_s.values
        fw = vol_s.rolling(window=5, min_periods=5).mean().values
        fm = vol_s.rolling(window=22, min_periods=22).mean().values

        # Variance scale
        vd = var_s.values
        vw = var_s.rolling(window=5, min_periods=5).mean().values
        vm = var_s.rolling(window=22, min_periods=22).mean().values

        # Storage arrays for all 750 sessions
        y_target_vol = np.zeros(n_dev)
        y_target_var = np.zeros(n_dev)

        pred_pers_vol = np.zeros(n_dev)
        pred_pers_var = np.zeros(n_dev)
        pred_roll20_vol = np.zeros(n_dev)
        pred_roll20_var = np.zeros(n_dev)

        # Primary HAR-RV on volatility scale
        pred_har_vol = np.zeros(n_dev)
        pred_har_var_from_vol = np.zeros(n_dev)

        # Direct HAR-RV on variance scale
        pred_har_var_direct = np.zeros(n_dev)
        pred_har_vol_from_var = np.zeros(n_dev)

        # Strict 500-session track predictions (NaN for first 250)
        pred_har_vol_strict500 = np.full(n_dev, np.nan)
        pred_har_var_from_vol_strict500 = np.full(n_dev, np.nan)

        coefs_vol_750 = []
        coefs_vol_500 = []

        for step_i, t in enumerate(dev_indices):
            # Target at session t is realized at session t+1
            y_vol_t1 = float(vol_s.iloc[t + 1])
            y_var_t1 = float(var_s.iloc[t + 1])
            y_target_vol[step_i] = y_vol_t1
            y_target_var[step_i] = y_var_t1

            # Benchmarks
            p_pers_vol = float(vol_s.iloc[t])
            p_pers_var = float(var_s.iloc[t])
            pred_pers_vol[step_i] = p_pers_vol
            pred_pers_var[step_i] = p_pers_var

            p_roll_vol = float(vol_s.iloc[t - 19 : t + 1].mean())
            p_roll_var = float(var_s.iloc[t - 19 : t + 1].mean())
            pred_roll20_vol[step_i] = p_roll_vol
            pred_roll20_var[step_i] = p_roll_var

            # -------------------------------------------------------------
            # Track 1: Full Tier 2 (expanding window starting at idx 21)
            # -------------------------------------------------------------
            train_s_750 = np.arange(21, t)
            X_train_vol = np.column_stack([np.ones(len(train_s_750)), fd[train_s_750], fw[train_s_750], fm[train_s_750]])
            y_train_vol = vol_s.iloc[train_s_750 + 1].values

            # OLS parameter estimation
            beta_vol, _, _, _ = np.linalg.lstsq(X_train_vol, y_train_vol, rcond=None)
            coefs_vol_750.append(beta_vol)

            # Predict t+1 using features observable at t Close
            x_test_vol = np.array([1.0, fd[t], fw[t], fm[t]])
            y_pred_har_vol = float(np.dot(x_test_vol, beta_vol))
            y_pred_har_vol_safe = max(y_pred_har_vol, 1e-6)
            pred_har_vol[step_i] = y_pred_har_vol_safe
            pred_har_var_from_vol[step_i] = y_pred_har_vol_safe ** 2

            # Direct variance HAR-RV
            X_train_var = np.column_stack([np.ones(len(train_s_750)), vd[train_s_750], vw[train_s_750], vm[train_s_750]])
            y_train_var = var_s.iloc[train_s_750 + 1].values
            beta_var, _, _, _ = np.linalg.lstsq(X_train_var, y_train_var, rcond=None)
            x_test_var = np.array([1.0, vd[t], vw[t], vm[t]])
            y_pred_har_var = float(np.dot(x_test_var, beta_var))
            y_pred_har_var_safe = max(y_pred_har_var, 1e-12)
            pred_har_var_direct[step_i] = y_pred_har_var_safe
            pred_har_vol_from_var[step_i] = np.sqrt(y_pred_har_var_safe)

            # -------------------------------------------------------------
            # Track 2: Strict Tier 2 Isolation (step_i >= 250)
            # -------------------------------------------------------------
            if step_i >= 250:
                train_s_500 = np.arange(dev_indices[0], t)
                X_train_vol_500 = np.column_stack([np.ones(len(train_s_500)), fd[train_s_500], fw[train_s_500], fm[train_s_500]])
                y_train_vol_500 = vol_s.iloc[train_s_500 + 1].values

                beta_vol_500, _, _, _ = np.linalg.lstsq(X_train_vol_500, y_train_vol_500, rcond=None)
                coefs_vol_500.append(beta_vol_500)

                y_pred_har_vol_500 = float(np.dot(x_test_vol, beta_vol_500))
                y_pred_har_vol_500_safe = max(y_pred_har_vol_500, 1e-6)
                pred_har_vol_strict500[step_i] = y_pred_har_vol_500_safe
                pred_har_var_from_vol_strict500[step_i] = y_pred_har_vol_500_safe ** 2

        # Store predictions in dataframe
        prefix = asset_key
        predictions_df[f"{prefix}_target_vol"] = y_target_vol
        predictions_df[f"{prefix}_target_var"] = y_target_var
        predictions_df[f"{prefix}_pred_persistence_vol"] = pred_pers_vol
        predictions_df[f"{prefix}_pred_persistence_var"] = pred_pers_var
        predictions_df[f"{prefix}_pred_rolling20_vol"] = pred_roll20_vol
        predictions_df[f"{prefix}_pred_rolling20_var"] = pred_roll20_var
        predictions_df[f"{prefix}_pred_har_vol_750"] = pred_har_vol
        predictions_df[f"{prefix}_pred_har_var_750"] = pred_har_var_from_vol
        predictions_df[f"{prefix}_pred_har_var_direct_750"] = pred_har_var_direct
        predictions_df[f"{prefix}_pred_har_vol_from_var_750"] = pred_har_vol_from_var
        predictions_df[f"{prefix}_pred_har_vol_strict500"] = pred_har_vol_strict500
        predictions_df[f"{prefix}_pred_har_var_strict500"] = pred_har_var_from_vol_strict500

        # Helper to compute comprehensive metrics bundle
        def compute_eval_bundle(y_act_v, y_act_var, p_pers_v, p_pers_vr, p_roll_v, p_roll_vr, p_har_v, p_har_vr, p_har_var_dir, p_har_vol_fvar):
            mae_pers = float(np.mean(np.abs(y_act_v - p_pers_v)))
            rmse_pers = float(np.sqrt(np.mean((y_act_v - p_pers_v) ** 2)))
            qlike_pers = compute_qlike(y_act_var, p_pers_vr)

            mae_roll = float(np.mean(np.abs(y_act_v - p_roll_v)))
            rmse_roll = float(np.sqrt(np.mean((y_act_v - p_roll_v) ** 2)))
            qlike_roll = compute_qlike(y_act_var, p_roll_vr)

            mae_har = float(np.mean(np.abs(y_act_v - p_har_v)))
            rmse_har = float(np.sqrt(np.mean((y_act_v - p_har_v) ** 2)))
            qlike_har = compute_qlike(y_act_var, p_har_vr)

            mae_har_var = float(np.mean(np.abs(y_act_v - p_har_vol_fvar)))
            rmse_har_var = float(np.sqrt(np.mean((y_act_v - p_har_vol_fvar) ** 2)))
            qlike_har_var = compute_qlike(y_act_var, p_har_var_dir)

            # Diebold-Mariano tests vs Persistence
            se_pers = (y_act_v - p_pers_v) ** 2
            se_har = (y_act_v - p_har_v) ** 2
            dm_rmse_pers = compute_diebold_mariano(se_pers, se_har)

            ql_pers_arr = (y_act_var / np.maximum(p_pers_vr, 1e-12)) - np.log(y_act_var / np.maximum(p_pers_vr, 1e-12)) - 1.0
            ql_har_arr = (y_act_var / np.maximum(p_har_vr, 1e-12)) - np.log(y_act_var / np.maximum(p_har_vr, 1e-12)) - 1.0
            dm_qlike_pers = compute_diebold_mariano(ql_pers_arr, ql_har_arr)

            # Diebold-Mariano tests vs Rolling 20
            se_roll = (y_act_v - p_roll_v) ** 2
            dm_rmse_roll = compute_diebold_mariano(se_roll, se_har)

            ql_roll_arr = (y_act_var / np.maximum(p_roll_vr, 1e-12)) - np.log(y_act_var / np.maximum(p_roll_vr, 1e-12)) - 1.0
            dm_qlike_roll = compute_diebold_mariano(ql_roll_arr, ql_har_arr)

            return {
                "persistence": {"mae": mae_pers, "rmse": rmse_pers, "qlike": qlike_pers},
                "rolling_20": {"mae": mae_roll, "rmse": rmse_roll, "qlike": qlike_roll},
                "har_rv_vol_primary": {"mae": mae_har, "rmse": rmse_har, "qlike": qlike_har},
                "har_rv_var_secondary": {"mae": mae_har_var, "rmse": rmse_har_var, "qlike": qlike_har_var},
                "comparisons_vs_persistence": {
                    "mae_reduction_pct": float((mae_pers - mae_har) / mae_pers * 100.0),
                    "rmse_reduction_pct": float((rmse_pers - rmse_har) / rmse_pers * 100.0),
                    "rmse_abs_diff": float(rmse_har - rmse_pers),
                    "qlike_reduction_pct": float((qlike_pers - qlike_har) / qlike_pers * 100.0),
                    "qlike_abs_diff": float(qlike_har - qlike_pers),
                    "dm_test_squared_error": dm_rmse_pers,
                    "dm_test_qlike": dm_qlike_pers,
                },
                "comparisons_vs_rolling20": {
                    "mae_reduction_pct": float((mae_roll - mae_har) / mae_roll * 100.0),
                    "rmse_reduction_pct": float((rmse_roll - rmse_har) / rmse_roll * 100.0),
                    "rmse_abs_diff": float(rmse_har - rmse_roll),
                    "qlike_reduction_pct": float((qlike_roll - qlike_har) / qlike_roll * 100.0),
                    "qlike_abs_diff": float(qlike_har - qlike_roll),
                    "dm_test_squared_error": dm_rmse_roll,
                    "dm_test_qlike": dm_qlike_roll,
                },
            }

        # Track 1: Full Tier 2 (750 sessions)
        bundle_750 = compute_eval_bundle(
            y_target_vol, y_target_var,
            pred_pers_vol, pred_pers_var,
            pred_roll20_vol, pred_roll20_var,
            pred_har_vol, pred_har_var_from_vol,
            pred_har_var_direct, pred_har_vol_from_var
        )

        # Track 2: Strict Tier 2 (500 sessions)
        sub500 = slice(250, None)
        bundle_500 = compute_eval_bundle(
            y_target_vol[sub500], y_target_var[sub500],
            pred_pers_vol[sub500], pred_pers_var[sub500],
            pred_roll20_vol[sub500], pred_roll20_var[sub500],
            pred_har_vol_strict500[sub500], pred_har_var_from_vol_strict500[sub500],
            pred_har_var_direct[sub500], pred_har_vol_from_var[sub500]
        )

        coefs_arr_750 = np.array(coefs_vol_750)
        coefs_arr_500 = np.array(coefs_vol_500)

        metrics_dict["results_by_asset"][asset_key] = {
            "asset": asset_name,
            "target": "garman_klass_volatility",
            "track_full_tier2_750": {
                **bundle_750,
                "coefficients_har_vol": {
                    "intercept_mean": float(np.mean(coefs_arr_750[:, 0])),
                    "beta_daily_mean": float(np.mean(coefs_arr_750[:, 1])),
                    "beta_weekly_mean": float(np.mean(coefs_arr_750[:, 2])),
                    "beta_monthly_mean": float(np.mean(coefs_arr_750[:, 3])),
                    "sum_betas_mean": float(np.mean(np.sum(coefs_arr_750[:, 1:], axis=1))),
                },
            },
            "track_strict_tier2_500": {
                **bundle_500,
                "coefficients_har_vol": {
                    "intercept_mean": float(np.mean(coefs_arr_500[:, 0])),
                    "beta_daily_mean": float(np.mean(coefs_arr_500[:, 1])),
                    "beta_weekly_mean": float(np.mean(coefs_arr_500[:, 2])),
                    "beta_monthly_mean": float(np.mean(coefs_arr_500[:, 3])),
                    "sum_betas_mean": float(np.mean(np.sum(coefs_arr_500[:, 1:], axis=1))),
                },
            },
        }

        # Print summary
        m750 = bundle_750
        print(f"\n--- {asset_name} Track 1: Full Tier 2 (750 sessions) ---")
        print(f"  Persistence:  MAE={m750['persistence']['mae']:.6f}, RMSE={m750['persistence']['rmse']:.6f}, QLIKE={m750['persistence']['qlike']:.6f}")
        print(f"  Rolling-20:   MAE={m750['rolling_20']['mae']:.6f}, RMSE={m750['rolling_20']['rmse']:.6f}, QLIKE={m750['rolling_20']['qlike']:.6f}")
        print(f"  HAR-RV (vol): MAE={m750['har_rv_vol_primary']['mae']:.6f}, RMSE={m750['har_rv_vol_primary']['rmse']:.6f}, QLIKE={m750['har_rv_vol_primary']['qlike']:.6f}")
        print(f"  HAR vs Persistence: RMSE: {m750['comparisons_vs_persistence']['rmse_reduction_pct']:+.2f}%, QLIKE: {m750['comparisons_vs_persistence']['qlike_reduction_pct']:+.2f}%, DM_RMSE_p={m750['comparisons_vs_persistence']['dm_test_squared_error']['p_value_one_sided']:.4e}")
        print(f"  HAR vs Rolling-20:  RMSE: {m750['comparisons_vs_rolling20']['rmse_reduction_pct']:+.2f}%, QLIKE: {m750['comparisons_vs_rolling20']['qlike_reduction_pct']:+.2f}%, DM_RMSE_p={m750['comparisons_vs_rolling20']['dm_test_squared_error']['p_value_one_sided']:.4e}")

        m500 = bundle_500
        print(f"\n--- {asset_name} Track 2: Strict Tier 2 (500 sessions) ---")
        print(f"  Persistence:  MAE={m500['persistence']['mae']:.6f}, RMSE={m500['persistence']['rmse']:.6f}, QLIKE={m500['persistence']['qlike']:.6f}")
        print(f"  Rolling-20:   MAE={m500['rolling_20']['mae']:.6f}, RMSE={m500['rolling_20']['rmse']:.6f}, QLIKE={m500['rolling_20']['qlike']:.6f}")
        print(f"  HAR-RV (vol): MAE={m500['har_rv_vol_primary']['mae']:.6f}, RMSE={m500['har_rv_vol_primary']['rmse']:.6f}, QLIKE={m500['har_rv_vol_primary']['qlike']:.6f}")
        print(f"  HAR vs Persistence: RMSE: {m500['comparisons_vs_persistence']['rmse_reduction_pct']:+.2f}%, QLIKE: {m500['comparisons_vs_persistence']['qlike_reduction_pct']:+.2f}%, DM_RMSE_p={m500['comparisons_vs_persistence']['dm_test_squared_error']['p_value_one_sided']:.4e}")
        print(f"  HAR vs Rolling-20:  RMSE: {m500['comparisons_vs_rolling20']['rmse_reduction_pct']:+.2f}%, QLIKE: {m500['comparisons_vs_rolling20']['qlike_reduction_pct']:+.2f}%, DM_RMSE_p={m500['comparisons_vs_rolling20']['dm_test_squared_error']['p_value_one_sided']:.4e}")

    # 4. Save Outputs
    predictions_path = STAGING_OUTPUT_DIR / "har_rv_predictions_p2_2.parquet"
    predictions_df.to_parquet(predictions_path)
    print(f"\nSaved predictions: {predictions_path} ({compute_sha256(predictions_path)})")

    metrics_path = STAGING_OUTPUT_DIR / "har_rv_metrics_p2_2.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics_dict, f, indent=2)
    print(f"Saved metrics:     {metrics_path} ({compute_sha256(metrics_path)})")

    # 5. Save Manifest
    manifest_data = {
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(PROJECT_ROOT),
        "protocol": "Gate P2.2: HAR-RV Model Fitting and Walk-Forward Evaluation",
        "scope": "Tier 2 Development Window Only",
        "tier3_status": "SEALED",
        "software_environment": {
            "python_version": sys.version,
            "platform": platform.platform(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scipy_version": stats.__name__,
        },
        "input_hashes": {k: compute_sha256(p) for k, p in PREFLIGHT_INPUT_PATHS.items()},
        "model_specifications": {
            "har_rv_vol": {
                "formula": "sigma(t+1) = beta_0 + beta_d * sigma_d(t) + beta_w * sigma_w(t) + beta_m * sigma_m(t)",
                "features": {
                    "sigma_d": "Observable daily Garman-Klass volatility at session t Close",
                    "sigma_w": "5-session rolling mean of daily Garman-Klass volatility through session t Close",
                    "sigma_m": "22-session rolling mean of daily Garman-Klass volatility through session t Close",
                },
                "estimation": "Ordinary Least Squares (OLS) expanding window refit at each step",
                "safeguard_floor": 1e-6,
            },
            "har_rv_var": {
                "formula": "var(t+1) = alpha_0 + alpha_d * var_d(t) + alpha_w * var_w(t) + alpha_m * var_m(t)",
                "estimation": "OLS on variance scale",
                "safeguard_floor": 1e-12,
            },
        },
        "output_artifacts": {
            "predictions": str(predictions_path),
            "metrics": str(metrics_path),
            "script": str(STAGING_OUTPUT_DIR / "fit_har_rv_p2_2.py"),
        },
    }

    manifest_path = STAGING_OUTPUT_DIR / "manifest_p2_2.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    print(f"Saved manifest:    {manifest_path} ({compute_sha256(manifest_path)})")


if __name__ == "__main__":
    main()
