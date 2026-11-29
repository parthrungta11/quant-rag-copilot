"""Execution of E1 (Adaptive Ridge) and E2 (Feature-Group Ablations).

Phase 1 — Gate P1.4C: Execute E1 and E2 Only.
Evaluates:
- E1: Adaptive Ridge with nested chronological cross-validation across alpha grid.
- E2: Predeclared feature-group ablations (Groups A, B, C, D) with fixed alpha=10.
Strictly confined to Tier 2 Development window (750 sessions).
Tier 3 remains sealed. Zero backtesting or threshold tuning.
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


PROJECT_ROOT = Path("d:/Stock Price Prediction ML/quant-rag-copilot")
STAGING_MARKET_DIR = PROJECT_ROOT / "data" / "staging" / "market_5y"
STAGING_FEATURES_DIR = PROJECT_ROOT / "data" / "staging" / "features_5y"
STAGING_BASELINES_DIR = PROJECT_ROOT / "data" / "staging" / "baselines_5y"
STAGING_EXP_DIR = PROJECT_ROOT / "data" / "staging" / "experiments_p1_4c"


PREFLIGHT_INPUT_PATHS = {
    "aapl_raw": STAGING_MARKET_DIR / "aapl_5y_raw.parquet",
    "spy_raw": STAGING_MARKET_DIR / "spy_5y_raw.parquet",
    "qqq_raw": STAGING_MARKET_DIR / "qqq_5y_raw.parquet",
    "vix_raw": STAGING_MARKET_DIR / "vix_5y_raw.parquet",
    "features": STAGING_FEATURES_DIR / "market_features_5y.parquet",
    "masks": STAGING_FEATURES_DIR / "partition_masks.parquet",
    "p14_pred_1d": STAGING_BASELINES_DIR / "predictions_1d.parquet",
    "p14_pred_3d": STAGING_BASELINES_DIR / "predictions_3d.parquet",
    "p14_pred_5d": STAGING_BASELINES_DIR / "predictions_5d.parquet",
    "protected_report": PROJECT_ROOT / "reports" / "baseline_validation_metrics.json",
}

EXPECTED_INPUT_HASHES = {
    "aapl_raw": "cf7853239c2e4c5bf5580276b866ba847bf845fe228a2635d6a353eebb8a3c0a",
    "spy_raw": "25f63ad3314ee9521ab48c2a1049d2f3f410d82914e69709f9104ebb0b16c040",
    "qqq_raw": "4d67560c893381a3d70c43044e1fa77605d93e2804141a4a660801eb14d15f38",
    "vix_raw": "ad4ad76c92c234b1a1d71ea4b46cfd25ffaea5b0ad4aab494dc9cc1ecea9c781",
    "features": "998b0d9368bdd805e1c2cc134cc6346074580c519fc01b5fc5f9b04da319d88e",
    "masks": "cef5c96d637f148fc0b8e4c08911fd7894aaed7ae7e1af1700830e3346f04dbc",
    "p14_pred_1d": "d5c394c07ed85ffa70c417e3dfc7225fcecae60ac9e48d6bf8b068366ac44a3a",
    "p14_pred_3d": "ba2a41fccbc876af89f2ef327971e8f744feca0c4bd6e97c50e20bc85c3bdf8e",
    "p14_pred_5d": "9050a336554324c91b6c0afa0eb6d74f0a7c4f2992a92e9b6e9875eb2effea16",
    "protected_report": "22239122762a8dee521edec62005d71183850f017989bbe081c348e319f2156d",
}


FEATURE_GROUPS = {
    "group_a": [
        "aapl_return_1d", "aapl_return_5d", "aapl_return_21d",
        "aapl_norm_hl_range", "aapl_spread_sma20", "aapl_spread_sma50",
        "aapl_spread_sma200", "aapl_volatility_20", "aapl_volatility_60",
        "aapl_rsi_14", "aapl_trailing_vol_ratio_20"
    ],
    "group_b": [
        "aapl_return_1d", "aapl_return_5d", "aapl_return_21d",
        "aapl_norm_hl_range", "aapl_spread_sma20", "aapl_spread_sma50",
        "aapl_spread_sma200", "aapl_volatility_20", "aapl_volatility_60",
        "aapl_rsi_14", "aapl_trailing_vol_ratio_20",
        "spy_return_1d", "spy_return_5d", "spy_return_21d",
        "spy_spread_sma20", "spy_spread_sma50", "spy_spread_sma200",
        "spy_volatility_20", "qqq_return_1d", "qqq_return_5d",
        "qqq_return_21d", "qqq_spread_sma50",
        "rel_strength_aapl_qqq_21d", "rel_strength_qqq_spy_21d"
    ],
    "group_c": [
        "aapl_return_1d", "aapl_return_5d", "aapl_return_21d",
        "aapl_norm_hl_range", "aapl_spread_sma20", "aapl_spread_sma50",
        "aapl_spread_sma200", "aapl_volatility_20", "aapl_volatility_60",
        "aapl_rsi_14", "aapl_trailing_vol_ratio_20",
        "vix_level", "vix_spread_sma20", "vix_change_5d", "vix_change_21d",
        "spy_spread_sma200"
    ],
    "group_d": [
        "aapl_return_5d", "aapl_spread_sma20", "aapl_norm_hl_range",
        "rel_strength_aapl_qqq_21d", "vix_spread_sma20", "spy_spread_sma200"
    ],
}


ALPHA_GRID = [10.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0]


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_preflight():
    print("Verifying Gate P1.4C preflight inputs...")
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


def compute_hac_se(series: np.ndarray, max_lag: int) -> float:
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
    y_candidate: np.ndarray,
    y_benchmark: np.ndarray,
    horizon: int,
) -> dict:
    """Diebold-Mariano test under squared error loss.
    d_t = e_candidate^2 - e_benchmark^2
    Sign convention: d_t < 0 means candidate has LOWER squared error (better).
    """
    e_cand = (y_true - y_candidate) ** 2
    e_bench = (y_true - y_benchmark) ** 2
    d = e_cand - e_bench
    mean_d = float(np.mean(d))
    se_d = compute_hac_se(d, max_lag=max(horizon - 1, 1))
    dm_stat = float(mean_d / se_d) if se_d > 0 else 0.0
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(dm_stat))))
    return {
        "mean_loss_differential": mean_d,
        "hac_standard_error": se_d,
        "dm_statistic": dm_stat,
        "p_value": p_val,
        "candidate_better_significant_at_5pct": bool(dm_stat < -1.96 and p_val < 0.05),
        "candidate_worse_significant_at_5pct": bool(dm_stat > 1.96 and p_val < 0.05),
    }


def compute_ic_with_hac(y_true: np.ndarray, y_pred: np.ndarray, horizon: int) -> dict:
    if np.all(y_pred == 0.0) or np.std(y_pred) < 1e-12:
        return {
            "linear_ic": 0.0,
            "linear_ic_hac_se": 0.0,
            "linear_ic_t_stat": 0.0,
            "linear_ic_p_val": 1.0,
            "rank_ic": 0.0,
            "rank_ic_p_val": 1.0,
        }

    y_std = np.std(y_true)
    p_std = np.std(y_pred)
    if y_std < 1e-12 or p_std < 1e-12:
        return {"linear_ic": 0.0, "linear_ic_p_val": 1.0, "rank_ic": 0.0, "rank_ic_p_val": 1.0}

    y_norm = (y_true - np.mean(y_true)) / y_std
    p_norm = (y_pred - np.mean(y_pred)) / p_std
    ic = float(np.mean(y_norm * p_norm))

    cross = y_norm * p_norm
    se_ic = compute_hac_se(cross, max_lag=max(horizon - 1, 1))
    t_stat = float(ic / se_ic) if se_ic > 0 else 0.0
    p_val = float(2.0 * (1.0 - stats.norm.cdf(abs(t_stat))))

    rank_ic, rank_p = stats.spearmanr(y_true, y_pred)
    return {
        "linear_ic": ic,
        "linear_ic_hac_se": se_ic,
        "linear_ic_t_stat": t_stat,
        "linear_ic_p_val": p_val,
        "rank_ic": float(rank_ic) if not np.isnan(rank_ic) else 0.0,
        "rank_ic_p_val": float(rank_p) if not np.isnan(rank_p) else 1.0,
    }


def apply_holm_bonferroni(p_values: list) -> list:
    """Holm-Bonferroni step-down adjusted p-values."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj_p = min(1.0, p * (m - rank))
        running_max = max(running_max, adj_p)
        adjusted[orig_idx] = running_max
    return adjusted


def run_experiments():
    features_df = pd.read_parquet(STAGING_FEATURES_DIR / "market_features_5y.parquet")
    masks_df = pd.read_parquet(STAGING_FEATURES_DIR / "partition_masks.parquet")

    # Invariants verification
    assert (features_df.index == masks_df.index).all()
    assert masks_df["tier3_holdout"].sum() == 300
    assert masks_df["tier2_dev"].sum() == 750

    dev_indices = np.where(masks_df["tier2_dev"].values)[0]
    dev_dates = features_df.index[dev_indices]
    n_dev_steps = len(dev_indices)  # 750

    all_28_cols = [c for c in features_df.columns if not c.startswith("target_")]
    assert len(all_28_cols) == 28

    horizons = [1, 3, 5]
    results_by_horizon = {}

    STAGING_EXP_DIR.mkdir(parents=True, exist_ok=True)

    for h in horizons:
        target_col = f"target_return_{h}d"
        parquet_path = STAGING_EXP_DIR / f"predictions_exp_p1_4c_{h}d.parquet"

        # Check if already computed cleanly
        if parquet_path.exists() and len(pd.read_parquet(parquet_path)) == n_dev_steps:
            print(f"\nLoading existing verified predictions for Horizon h = {h} ({parquet_path.name})...")
            df_preds = pd.read_parquet(parquet_path)
            y_true = df_preds["target_actual"].values
            y_zero = df_preds["zero_drift"].values
            y_ridge_base = df_preds["ridge_baseline_28"].values
            e1_preds = df_preds["e1_ridge_adaptive"].values
            e1_selected_alphas = df_preds["e1_selected_alpha"].tolist()
            e2_preds = {
                "group_a": df_preds["e2_group_a_aapl_tech"].values,
                "group_b": df_preds["e2_group_b_market_tech"].values,
                "group_c": df_preds["e2_group_c_vol_regime"].values,
                "group_d": df_preds["e2_group_d_curated_core"].values,
            }
        else:
            print(f"\n=================================================================")
            print(f"Running Experiments E1 & E2 for Horizon h = {h} ({target_col})")
            print(f"=================================================================")

            p14_df = pd.read_parquet(STAGING_BASELINES_DIR / f"predictions_{h}d.parquet")
            assert (p14_df.index == dev_dates).all()
            y_true = p14_df["target_actual"].values
            y_zero = p14_df["zero_drift"].values
            y_ridge_base = p14_df["ridge"].values

            e1_preds = np.zeros(n_dev_steps, dtype=float)
            e1_selected_alphas = []
            e2_preds = {
                "group_a": np.zeros(n_dev_steps, dtype=float),
                "group_b": np.zeros(n_dev_steps, dtype=float),
                "group_c": np.zeros(n_dev_steps, dtype=float),
                "group_d": np.zeros(n_dev_steps, dtype=float),
            }

            for step_i, t in enumerate(dev_indices):
                train_start_idx = 199
                train_end_idx = t - h
                outer_len = train_end_idx - train_start_idx + 1

                # E1: Nested CV
                n_inner_train = int(0.70 * outer_len)
                inner_train_end = train_start_idx + n_inner_train - 1
                inner_val_start = inner_train_end + h

                X_in_train = features_df.iloc[train_start_idx : inner_train_end + 1][all_28_cols].values
                y_in_train = features_df.iloc[train_start_idx : inner_train_end + 1][target_col].values

                X_in_val = features_df.iloc[inner_val_start : train_end_idx + 1][all_28_cols].values
                y_in_val = features_df.iloc[inner_val_start : train_end_idx + 1][target_col].values

                scaler_inner = StandardScaler()
                X_in_train_scaled = scaler_inner.fit_transform(X_in_train)
                X_in_val_scaled = scaler_inner.transform(X_in_val)

                best_alpha = None
                best_inner_rmse = float("inf")

                for alpha in ALPHA_GRID:
                    model_in = Ridge(alpha=alpha, random_state=42)
                    model_in.fit(X_in_train_scaled, y_in_train)
                    pred_val = model_in.predict(X_in_val_scaled)
                    rmse_val = float(np.sqrt(np.mean((y_in_val - pred_val) ** 2)))

                    if rmse_val < best_inner_rmse - 1e-10:
                        best_inner_rmse = rmse_val
                        best_alpha = alpha
                    elif abs(rmse_val - best_inner_rmse) <= 1e-10:
                        if best_alpha is None or alpha > best_alpha:
                            best_alpha = alpha

                e1_selected_alphas.append(float(best_alpha))

                # Refit on outer fold
                X_outer_train = features_df.iloc[train_start_idx : train_end_idx + 1][all_28_cols].values
                y_outer_train = features_df.iloc[train_start_idx : train_end_idx + 1][target_col].values
                X_val_sample = features_df.iloc[t : t + 1][all_28_cols].values

                scaler_outer = StandardScaler()
                X_outer_train_scaled = scaler_outer.fit_transform(X_outer_train)
                X_val_sample_scaled = scaler_outer.transform(X_val_sample)

                ridge_adaptive = Ridge(alpha=best_alpha, random_state=42)
                ridge_adaptive.fit(X_outer_train_scaled, y_outer_train)
                e1_preds[step_i] = float(ridge_adaptive.predict(X_val_sample_scaled)[0])

                # E2: Ablations
                for grp_name, grp_cols in FEATURE_GROUPS.items():
                    X_grp_train = features_df.iloc[train_start_idx : train_end_idx + 1][grp_cols].values
                    X_grp_val = features_df.iloc[t : t + 1][grp_cols].values

                    scaler_grp = StandardScaler()
                    X_grp_train_scaled = scaler_grp.fit_transform(X_grp_train)
                    X_grp_val_scaled = scaler_grp.transform(X_grp_val)

                    ridge_grp = Ridge(alpha=10.0, random_state=42)
                    ridge_grp.fit(X_grp_train_scaled, y_outer_train)
                    e2_preds[grp_name][step_i] = float(ridge_grp.predict(X_grp_val_scaled)[0])

            # Save predictions
            pred_dict = {
                "target_actual": y_true,
                "zero_drift": y_zero,
                "ridge_baseline_28": y_ridge_base,
                "e1_ridge_adaptive": e1_preds,
                "e1_selected_alpha": np.array(e1_selected_alphas, dtype=float),
                "e2_group_a_aapl_tech": e2_preds["group_a"],
                "e2_group_b_market_tech": e2_preds["group_b"],
                "e2_group_c_vol_regime": e2_preds["group_c"],
                "e2_group_d_curated_core": e2_preds["group_d"],
            }
            df_preds = pd.DataFrame(pred_dict, index=dev_dates)
            df_preds.index.name = "decision_date"
            df_preds.to_parquet(parquet_path)
            print(f"Saved: {parquet_path} ({compute_sha256(parquet_path)})")

        # Metric evaluations across all candidate models
        candidates = {
            "zero_drift": y_zero,
            "ridge_baseline_28": y_ridge_base,
            "e1_ridge_adaptive": e1_preds,
            "e2_group_a_aapl_tech": e2_preds["group_a"],
            "e2_group_b_market_tech": e2_preds["group_b"],
            "e2_group_c_vol_regime": e2_preds["group_c"],
            "e2_group_d_curated_core": e2_preds["group_d"],
        }

        horizon_eval = {
            "horizon_days": h,
            "target_column": target_col,
            "n_decisions": n_dev_steps,
            "target_mean": float(np.mean(y_true)),
            "target_std": float(np.std(y_true)),
            "models": {},
        }

        raw_dm_pvals = []
        model_names_for_mtest = []

        for m_name, y_hat in candidates.items():
            mae = float(np.mean(np.abs(y_true - y_hat)))
            rmse = float(np.sqrt(np.mean((y_true - y_hat) ** 2)))
            pred_mean = float(np.mean(y_hat))
            pred_std = float(np.std(y_hat))
            bias = pred_mean - float(np.mean(y_true))
            vol_ratio = pred_std / float(np.std(y_true)) if float(np.std(y_true)) > 0 else 0.0

            da_binary = float(np.mean((y_true > 0.0) == (y_hat > 0.0)))
            da_strict = float(np.mean((np.sign(y_true) == np.sign(y_hat)) & (y_hat != 0.0)))

            ic_res = compute_ic_with_hac(y_true, y_hat, horizon=h)
            dm_vs_zero = compute_diebold_mariano(y_true, y_hat, y_zero, horizon=h)
            dm_vs_ridge_base = compute_diebold_mariano(y_true, y_hat, y_ridge_base, horizon=h)

            m_metrics = {
                "mae": mae,
                "rmse": rmse,
                "pred_mean": pred_mean,
                "pred_std": pred_std,
                "pred_bias": bias,
                "volatility_ratio": vol_ratio,
                "directional_accuracy_binary": da_binary,
                "directional_accuracy_strict": da_strict,
                "linear_ic": ic_res["linear_ic"],
                "linear_ic_hac_se": ic_res["linear_ic_hac_se"],
                "linear_ic_t_stat": ic_res["linear_ic_t_stat"],
                "linear_ic_p_val": ic_res["linear_ic_p_val"],
                "rank_ic": ic_res["rank_ic"],
                "rank_ic_p_val": ic_res["rank_ic_p_val"],
                "diebold_mariano_vs_zero": dm_vs_zero,
                "diebold_mariano_vs_ridge_base": dm_vs_ridge_base,
            }
            horizon_eval["models"][m_name] = m_metrics

            if m_name not in ["zero_drift", "ridge_baseline_28"]:
                model_names_for_mtest.append(m_name)
                raw_dm_pvals.append(dm_vs_zero["p_value"])

        adj_dm_pvals = apply_holm_bonferroni(raw_dm_pvals)
        for idx, m_name in enumerate(model_names_for_mtest):
            horizon_eval["models"][m_name]["diebold_mariano_vs_zero"]["p_value_holm_bonferroni"] = adj_dm_pvals[idx]

        alpha_counts = pd.Series(e1_selected_alphas).value_counts().to_dict()
        horizon_eval["e1_alpha_distribution"] = {
            str(k): int(v) for k, v in sorted(alpha_counts.items(), key=lambda x: float(x[0]))
        }

        results_by_horizon[f"h{h}"] = horizon_eval

    metrics_json_path = STAGING_EXP_DIR / "experiments_p1_4c_metrics.json"
    manifest_data = {
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(PROJECT_ROOT),
        "protocol": "Phase 1 Gate P1.4C — E1 & E2 Development Experiments",
        "scope": "Tier 2 Development Only (750 sessions: 2022-08-05 to 2025-08-01)",
        "tier3_status": "SEALED AND UNTOUCHED",
        "input_hashes": {k: compute_sha256(v) for k, v in PREFLIGHT_INPUT_PATHS.items()},
        "feature_groups": {k: v for k, v in FEATURE_GROUPS.items()},
        "alpha_grid": ALPHA_GRID,
        "results_by_horizon": results_by_horizon,
    }

    with open(metrics_json_path, "w") as f:
        json.dump(manifest_data, f, indent=2)

    print(f"\nSaved: {metrics_json_path} ({compute_sha256(metrics_json_path)})")


if __name__ == "__main__":
    verify_preflight()
    run_experiments()
