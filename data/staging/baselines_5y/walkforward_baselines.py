"""Walk-Forward Multi-Horizon Baseline Model Evaluation for Quant RAG Copilot.

Phase 1 — Gate P1.4: Development-Only Multi-Horizon Baselines.
Evaluates Zero Drift, Momentum Lag, Ridge, and HistGradientBoosting across
1-day, 3-day, and 5-day forward return horizons strictly on Tier 2 Development.
Enforces horizon-aware purging, expanding training windows, HAC statistical
tests, and strict isolation of Tier 3 Sealed Holdout.
"""

import os
import sys
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor


PROJECT_ROOT = Path("d:/Stock Price Prediction ML/quant-rag-copilot")
STAGING_MARKET_DIR = PROJECT_ROOT / "data" / "staging" / "market_5y"
STAGING_FEATURES_DIR = PROJECT_ROOT / "data" / "staging" / "features_5y"
STAGING_BASELINES_DIR = PROJECT_ROOT / "data" / "staging" / "baselines_5y"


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


def verify_inputs():
    print("Verifying Gate P1.4 preflight input hashes...")
    checks = {
        "aapl_raw": STAGING_MARKET_DIR / "aapl_5y_raw.parquet",
        "spy_raw": STAGING_MARKET_DIR / "spy_5y_raw.parquet",
        "qqq_raw": STAGING_MARKET_DIR / "qqq_5y_raw.parquet",
        "vix_raw": STAGING_MARKET_DIR / "vix_5y_raw.parquet",
        "features": STAGING_FEATURES_DIR / "market_features_5y.parquet",
        "masks": STAGING_FEATURES_DIR / "partition_masks.parquet",
        "protected_report": PROJECT_ROOT / "reports" / "baseline_validation_metrics.json",
    }
    for key, path in checks.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing preflight input file: {path}")
        actual_hash = compute_sha256(path)
        expected = EXPECTED_INPUT_HASHES[key]
        if actual_hash != expected:
            raise ValueError(
                f"Hash mismatch for {key}: expected {expected}, got {actual_hash}"
            )
        print(f"  [PASS] {key}: {actual_hash}")


def compute_hac_se(series: np.ndarray, max_lag: int) -> float:
    """Compute Newey-West (HAC) standard error for the mean of a stationary time series."""
    n = len(series)
    d_mean = np.mean(series)
    d_centered = series - d_mean
    gamma0 = float(np.var(series, ddof=0))
    lr_var = gamma0
    for l in range(1, max_lag + 1):
        weight = 1.0 - (l / (max_lag + 1))
        gamma_l = float(np.sum(d_centered[l:] * d_centered[:-l]) / n)
        lr_var += 2.0 * weight * gamma_l
    lr_var = max(lr_var, 1e-12)
    return float(np.sqrt(lr_var / n))


def compute_diebold_mariano(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_bench: np.ndarray,
    horizon: int,
) -> dict:
    """Diebold-Mariano test with Newey-West HAC variance under squared-error loss."""
    e_model = (y_true - y_pred) ** 2
    e_bench = (y_true - y_bench) ** 2
    d = e_model - e_bench  # negative means model is better (lower error)
    mean_d = float(np.mean(d))
    se_d = compute_hac_se(d, max_lag=max(horizon - 1, 1))
    dm_stat = float(mean_d / se_d) if se_d > 0 else 0.0
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(dm_stat))))
    return {
        "mean_loss_differential": mean_d,
        "hac_standard_error": se_d,
        "dm_statistic": dm_stat,
        "p_value": p_val,
        "model_significantly_better_at_5pct": bool(dm_stat < -1.96 and p_val < 0.05),
        "model_significantly_worse_at_5pct": bool(dm_stat > 1.96 and p_val < 0.05),
    }


def compute_ic_with_hac(y_true: np.ndarray, y_pred: np.ndarray, horizon: int) -> dict:
    """Compute Pearson Linear IC and Spearman Rank IC with HAC standard error."""
    if np.all(y_pred == 0.0) or np.std(y_pred) < 1e-12:
        return {
            "linear_ic": 0.0,
            "linear_ic_hac_se": 0.0,
            "linear_ic_t_stat": 0.0,
            "linear_ic_p_val": 1.0,
            "rank_ic": 0.0,
            "rank_ic_p_val": 1.0,
        }

    # Linear IC
    y_std = np.std(y_true)
    p_std = np.std(y_pred)
    if y_std < 1e-12 or p_std < 1e-12:
        return {"linear_ic": 0.0, "linear_ic_p_val": 1.0, "rank_ic": 0.0, "rank_ic_p_val": 1.0}

    y_norm = (y_true - np.mean(y_true)) / y_std
    p_norm = (y_pred - np.mean(y_pred)) / p_std
    ic = float(np.mean(y_norm * p_norm))

    # HAC SE for correlation cross-product
    cross = y_norm * p_norm
    se_ic = compute_hac_se(cross, max_lag=max(horizon - 1, 1))
    t_stat = float(ic / se_ic) if se_ic > 0 else 0.0
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(t_stat))))

    # Rank IC
    rank_ic, rank_p = stats.spearmanr(y_true, y_pred)
    return {
        "linear_ic": ic,
        "linear_ic_hac_se": se_ic,
        "linear_ic_t_stat": t_stat,
        "linear_ic_p_val": p_val,
        "rank_ic": float(rank_ic) if not np.isnan(rank_ic) else 0.0,
        "rank_ic_p_val": float(rank_p) if not np.isnan(rank_p) else 1.0,
    }


def run_walk_forward_evaluation():
    features_df = pd.read_parquet(STAGING_FEATURES_DIR / "market_features_5y.parquet")
    masks_df = pd.read_parquet(STAGING_FEATURES_DIR / "partition_masks.parquet")
    aapl_raw = pd.read_parquet(STAGING_MARKET_DIR / "aapl_5y_raw.parquet")

    # Invariants verification
    assert (features_df.index == masks_df.index).all(), "Index mismatch between features and masks"
    assert (features_df.index == aapl_raw.index).all(), "Index mismatch between features and raw AAPL"

    # Strict isolation: Confirm Tier 3 holdout is sealed
    assert masks_df["tier3_holdout"].sum() == 300, "Tier 3 must contain exactly 300 sessions"
    assert masks_df["tier2_dev"].sum() == 750, "Tier 2 must contain exactly 750 sessions"

    # Identify predictor columns
    predictor_cols = [c for c in features_df.columns if not c.startswith("target_")]
    assert len(predictor_cols) == 28, f"Expected 28 predictors, got {len(predictor_cols)}"

    # Add backward 3-day return for Momentum Lag (strictly backward-looking, available at close t)
    aapl_ret_3d_lag = aapl_raw["Close"].pct_change(3)

    # Tier 2 index range
    dev_indices = np.where(masks_df["tier2_dev"].values)[0]
    dev_start_idx = int(dev_indices[0])   # 400
    dev_end_idx = int(dev_indices[-1])    # 1149
    n_dev_steps = len(dev_indices)        # 750

    print(f"Tier 2 Evaluation Window: index {dev_start_idx} to {dev_end_idx} ({n_dev_steps} steps)")
    print(f"Start date: {features_df.index[dev_start_idx].date()}, End date: {features_df.index[dev_end_idx].date()}")

    horizons = [1, 3, 5]
    models = ["zero_drift", "momentum_lag", "ridge", "hgb"]

    results_by_horizon = {}
    predictions_dfs = {}

    for h in horizons:
        target_col = f"target_return_{h}d"
        print(f"\n=======================================================")
        print(f"Running Walk-Forward Evaluation for Horizon h = {h} ({target_col})")
        print(f"Purge logic: latest training fold index is t - {h}")
        print(f"=======================================================")

        # Initialize prediction arrays
        preds = {
            "target_actual": np.zeros(n_dev_steps, dtype=float),
            "zero_drift": np.zeros(n_dev_steps, dtype=float),
            "momentum_lag": np.zeros(n_dev_steps, dtype=float),
            "ridge": np.zeros(n_dev_steps, dtype=float),
            "hgb": np.zeros(n_dev_steps, dtype=float),
        }

        # Step-by-step expanding window
        for step_i, t in enumerate(dev_indices):
            decision_date = features_df.index[t]
            y_actual = float(features_df.iloc[t][target_col])
            preds["target_actual"][step_i] = y_actual

            # 1. Zero Drift: predict 0.0
            preds["zero_drift"][step_i] = 0.0

            # 2. Momentum Lag: strictly backward-looking return realized at decision time t
            if h == 1:
                preds["momentum_lag"][step_i] = float(features_df.iloc[t]["aapl_return_1d"])
            elif h == 3:
                preds["momentum_lag"][step_i] = float(aapl_ret_3d_lag.iloc[t])
            elif h == 5:
                preds["momentum_lag"][step_i] = float(features_df.iloc[t]["aapl_return_5d"])

            # 3. Training fold construction with horizon-aware purging:
            # Training samples: from index 199 (post feature burn-in) up to t - h
            train_end_idx = t - h
            train_start_idx = 199
            assert train_end_idx >= train_start_idx, f"Training window negative at step {step_i}, t={t}"

            X_train = features_df.iloc[train_start_idx : train_end_idx + 1][predictor_cols].values
            y_train = features_df.iloc[train_start_idx : train_end_idx + 1][target_col].values

            # Validation sample at decision time t
            X_val = features_df.iloc[t : t + 1][predictor_cols].values

            # Fit Ridge
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)
            ridge_model = Ridge(alpha=10.0, random_state=42)
            ridge_model.fit(X_train_scaled, y_train)
            preds["ridge"][step_i] = float(ridge_model.predict(X_val_scaled)[0])

            # Fit HistGradientBoosting
            hgb_model = HistGradientBoostingRegressor(
                max_depth=3,
                min_samples_leaf=15,
                learning_rate=0.03,
                max_iter=50,
                l2_regularization=1.0,
                random_state=42,
            )
            hgb_model.fit(X_train, y_train)
            preds["hgb"][step_i] = float(hgb_model.predict(X_val)[0])

            if (step_i + 1) % 150 == 0 or step_i == n_dev_steps - 1:
                print(f"  Step {step_i + 1:3d}/{n_dev_steps} ({decision_date.date()}) | Train N: {len(y_train):3d} | Actual: {y_actual:+.4f} | Ridge: {preds['ridge'][step_i]:+.4f} | HGB: {preds['hgb'][step_i]:+.4f}")

        # Build DataFrame of predictions
        dev_dates = features_df.index[dev_indices]
        pred_df = pd.DataFrame(preds, index=dev_dates)
        pred_df.index.name = "decision_date"
        predictions_dfs[f"h{h}"] = pred_df

        # Compute Metrics across models
        horizon_metrics = {
            "horizon_days": h,
            "target_column": target_col,
            "n_decisions": n_dev_steps,
            "evaluation_start_date": str(dev_dates[0].date()),
            "evaluation_end_date": str(dev_dates[-1].date()),
            "models": {},
        }

        y_true = preds["target_actual"]
        y_zero = preds["zero_drift"]

        for m in models:
            y_pred = preds[m]
            mae = float(np.mean(np.abs(y_true - y_pred)))
            rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

            # Directional accuracy conventions:
            # 1. Strict Sign Match: sign(y) == sign(y_hat) and y_hat != 0
            strict_da_hits = (np.sign(y_true) == np.sign(y_pred)) & (y_pred != 0.0)
            strict_da = float(np.mean(strict_da_hits))

            # 2. Binary DA: I(y > 0) == I(y_hat > 0)
            binary_da_hits = (y_true > 0.0) == (y_pred > 0.0)
            binary_da = float(np.mean(binary_da_hits))

            # 3. Half-Credit DA: If y_hat == 0, count 0.5 (neutral); else strict sign match
            half_credit_hits = np.where(
                y_pred == 0.0,
                0.5,
                (np.sign(y_true) == np.sign(y_pred)).astype(float),
            )
            half_credit_da = float(np.mean(half_credit_hits))

            # IC with HAC
            ic_stats = compute_ic_with_hac(y_true, y_pred, horizon=h)

            # Diebold-Mariano vs Zero Drift
            dm_stats = compute_diebold_mariano(y_true, y_pred, y_zero, horizon=h)

            horizon_metrics["models"][m] = {
                "mae": mae,
                "rmse": rmse,
                "directional_accuracy_strict": strict_da,
                "directional_accuracy_binary": binary_da,
                "directional_accuracy_half_credit": half_credit_da,
                "linear_ic": ic_stats["linear_ic"],
                "linear_ic_hac_se": ic_stats["linear_ic_hac_se"],
                "linear_ic_t_stat": ic_stats["linear_ic_t_stat"],
                "linear_ic_p_val": ic_stats["linear_ic_p_val"],
                "rank_ic": ic_stats["rank_ic"],
                "rank_ic_p_val": ic_stats["rank_ic_p_val"],
                "diebold_mariano_vs_zero": dm_stats,
                "pred_mean": float(np.mean(y_pred)),
                "pred_std": float(np.std(y_pred)),
                "pred_min": float(np.min(y_pred)),
                "pred_max": float(np.max(y_pred)),
            }

        results_by_horizon[f"h{h}"] = horizon_metrics

    # Save artifacts
    STAGING_BASELINES_DIR.mkdir(parents=True, exist_ok=True)

    for h in horizons:
        parquet_path = STAGING_BASELINES_DIR / f"predictions_{h}d.parquet"
        predictions_dfs[f"h{h}"].to_parquet(parquet_path)
        print(f"Saved: {parquet_path} ({compute_sha256(parquet_path)})")

    metrics_json_path = STAGING_BASELINES_DIR / "baseline_metrics_p1_4.json"
    manifest_output = {
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(PROJECT_ROOT),
        "protocol": "Three-Tier Validation Protocol — Phase 1 Gate P1.4",
        "evaluation_scope": "Tier 2 Development Only (750 sessions: 2022-08-05 to 2025-08-01)",
        "tier3_status": "SEALED AND UNTOUCHED (Zero holdout evaluation performed)",
        "input_hashes": {
            "features_parquet": compute_sha256(STAGING_FEATURES_DIR / "market_features_5y.parquet"),
            "masks_parquet": compute_sha256(STAGING_FEATURES_DIR / "partition_masks.parquet"),
            "protected_report": compute_sha256(PROJECT_ROOT / "reports" / "baseline_validation_metrics.json"),
        },
        "model_configurations": {
            "zero_drift": "Predicts 0.0 unconditionally (driftless random walk)",
            "momentum_lag": "Predicts the strictly backward-looking return of the same horizon realized at decision close t",
            "ridge": "Ridge(alpha=10.0, random_state=42) on StandardScaler(X_train)",
            "hgb": "HistGradientBoostingRegressor(max_depth=3, min_samples_leaf=15, learning_rate=0.03, max_iter=50, l2_regularization=1.0, random_state=42)",
        },
        "results_by_horizon": results_by_horizon,
    }

    with open(metrics_json_path, "w") as f:
        json.dump(manifest_output, f, indent=2)

    print(f"Saved: {metrics_json_path} ({compute_sha256(metrics_json_path)})")


if __name__ == "__main__":
    verify_inputs()
    run_walk_forward_evaluation()
