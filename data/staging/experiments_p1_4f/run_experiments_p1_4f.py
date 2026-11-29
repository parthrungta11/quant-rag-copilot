"""Execution script for Gate P1.4F: Executable Excess-Return Target Feasibility Test.

Phase 1 — Gate P1.4F: Target Reformulation Feasibility Experiment.
Evaluates:
- Track A: Next-session executable AAPL intraday return: r_aapl_intraday(t+1) = Close_AAPL(t+1)/Open_AAPL(t+1) - 1
- Track B: Next-session market-adjusted executable return: r_excess(t+1) = r_aapl_intraday(t+1) - beta_t * r_spy_intraday(t+1)
  where beta_t is estimated from synchronized historical intraday returns using a rolling 252-session window (min 126).
Strictly confined to Tier 2 Development window (750 sessions, indices 400 to 1149).
Tier 3 remains sealed. Zero backtesting, threshold tuning, or portfolio allocation.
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
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path("d:/Stock Price Prediction ML/quant-rag-copilot")
STAGING_MARKET_DIR = PROJECT_ROOT / "data" / "staging" / "market_5y"
STAGING_FEATURES_DIR = PROJECT_ROOT / "data" / "staging" / "features_5y"
STAGING_OUTPUT_DIR = PROJECT_ROOT / "data" / "staging" / "experiments_p1_4f"


PREFLIGHT_INPUT_PATHS = {
    "aapl_raw": STAGING_MARKET_DIR / "aapl_5y_raw.parquet",
    "spy_raw": STAGING_MARKET_DIR / "spy_5y_raw.parquet",
    "features": STAGING_FEATURES_DIR / "market_features_5y.parquet",
    "masks": STAGING_FEATURES_DIR / "partition_masks.parquet",
    "protected_report": PROJECT_ROOT / "reports" / "baseline_validation_metrics.json",
}

EXPECTED_INPUT_HASHES = {
    "aapl_raw": "cf7853239c2e4c5bf5580276b866ba847bf845fe228a2635d6a353eebb8a3c0a",
    "spy_raw": "25f63ad3314ee9521ab48c2a1049d2f3f410d82914e69709f9104ebb0b16c040",
    "features": "998b0d9368bdd805e1c2cc134cc6346074580c519fc01b5fc5f9b04da319d88e",
    "masks": "cef5c96d637f148fc0b8e4c08911fd7894aaed7ae7e1af1700830e3346f04dbc",
    "protected_report": "22239122762a8dee521edec62005d71183850f017989bbe081c348e319f2156d",
}

# Predeclared Curated Group D Features
GROUP_D_FEATURES = [
    "aapl_return_5d",
    "aapl_spread_sma20",
    "aapl_norm_hl_range",
    "rel_strength_aapl_qqq_21d",
    "vix_spread_sma20",
    "spy_spread_sma200",
]


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_preflight():
    print("Verifying Gate P1.4F preflight input hashes...")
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

    # Check .env exists but do not read
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        st = os.stat(env_path)
        print(f"  [PASS] .env verified untouched (size={st.st_size})")


def compute_hac_se(series: np.ndarray, max_lag: int = 1) -> float:
    """Newey-West HAC standard error with Bartlett kernel."""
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
    max_lag: int = 1,
) -> dict:
    """Diebold-Mariano test under squared error loss.
    d_t = e_candidate^2 - e_benchmark^2
    Sign convention: d_t < 0 means candidate has LOWER squared error (better).
    """
    e_cand = (y_true - y_candidate) ** 2
    e_bench = (y_true - y_benchmark) ** 2
    d = e_cand - e_bench
    mean_d = float(np.mean(d))
    se_d = compute_hac_se(d, max_lag=max_lag)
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


def compute_ic_with_hac(y_true: np.ndarray, y_pred: np.ndarray, max_lag: int = 1) -> dict:
    """Compute Pearson Linear IC and Spearman Rank IC with Newey-West HAC standard error."""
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
    se_ic = compute_hac_se(cross, max_lag=max_lag)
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


def main():
    print("================================================================================")
    print("PHASE 1 — GATE P1.4F: EXECUTABLE EXCESS-RETURN TARGET FEASIBILITY EXPERIMENT")
    print("================================================================================")
    STAGING_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    verify_preflight()

    # 1. Load data
    print("\nLoading synchronized market data and partition masks...")
    aapl = pd.read_parquet(STAGING_MARKET_DIR / "aapl_5y_raw.parquet")
    spy = pd.read_parquet(STAGING_MARKET_DIR / "spy_5y_raw.parquet")
    masks = pd.read_parquet(STAGING_FEATURES_DIR / "partition_masks.parquet")
    features = pd.read_parquet(STAGING_FEATURES_DIR / "market_features_5y.parquet")

    # Invariants verification
    assert (aapl.index == spy.index).all(), "AAPL and SPY indices must be identical"
    assert (aapl.index == masks.index).all(), "AAPL and Masks indices must be identical"
    assert (aapl.index == features.index).all(), "AAPL and Features indices must be identical"
    assert not aapl.index.has_duplicates, "Indices must have no duplicates"
    assert aapl.index.is_monotonic_increasing, "Indices must be monotonic increasing"

    # Confirm Tier 3 holdout is sealed
    assert masks["tier3_holdout"].sum() == 300, "Tier 3 must contain exactly 300 sessions"
    assert masks["tier2_dev"].sum() == 750, "Tier 2 must contain exactly 750 sessions"

    # 2. Target Construction
    print("\nConstructing executable intraday returns and rolling beta...")
    # Observable intraday return at session s: Close[s]/Open[s] - 1
    r_aapl_intra = aapl["Close"] / aapl["Open"] - 1.0
    r_spy_intra = spy["Close"] / spy["Open"] - 1.0

    # Rolling beta: window=252, min_periods=126
    # Uses ONLY historical returns observable at or before decision at session t Close
    # beta_t = Cov(r_aapl, r_spy) / Var(r_spy) over trailing 252 sessions [t - 251, t]
    cov_series = r_aapl_intra.rolling(window=252, min_periods=126).cov(r_spy_intra)
    var_series = r_spy_intra.rolling(window=252, min_periods=126).var()
    beta_series = cov_series / var_series

    # Targets associated with decision row t:
    # Track A: r_aapl_intraday(t+1) = Close_AAPL(t+1) / Open_AAPL(t+1) - 1
    target_track_a = r_aapl_intra.shift(-1)

    # Track B: r_excess(t+1) = r_aapl_intraday(t+1) - beta_t * r_spy_intraday(t+1)
    target_track_b = r_aapl_intra.shift(-1) - (beta_series * r_spy_intra.shift(-1))

    # Save staged targets
    staged_targets_df = pd.DataFrame(index=aapl.index)
    staged_targets_df["r_aapl_intraday_target"] = target_track_a
    staged_targets_df["r_spy_intraday_target"] = r_spy_intra.shift(-1)
    staged_targets_df["rolling_beta_t"] = beta_series
    staged_targets_df["r_excess_target"] = target_track_b
    staged_targets_df["tier1_warmup"] = masks["tier1_warmup"]
    staged_targets_df["tier2_dev"] = masks["tier2_dev"]
    staged_targets_df["embargo_boundary"] = masks["embargo_boundary"]
    staged_targets_df["tier3_holdout"] = masks["tier3_holdout"]

    targets_parquet_path = STAGING_OUTPUT_DIR / "targets_p1_4f.parquet"
    staged_targets_df.to_parquet(targets_parquet_path)
    print(f"Saved: {targets_parquet_path} ({compute_sha256(targets_parquet_path)})")

    # Tier 2 dev indices
    dev_indices = np.where(masks["tier2_dev"].values)[0]
    dev_dates = aapl.index[dev_indices]
    n_dev = len(dev_indices)  # 750

    dev_y_a = target_track_a.iloc[dev_indices]
    dev_y_b = target_track_b.iloc[dev_indices]
    dev_beta = beta_series.iloc[dev_indices]

    # Save manifest
    manifest_data = {
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(PROJECT_ROOT),
        "protocol": "Gate P1.4F: Executable Excess-Return Feasibility",
        "scope": "Tier 2 Development Window Only",
        "tier3_status": "SEALED",
        "decision_timing": {
            "decision_cutoff": "Session t Close (16:00:00 ET)",
            "hypothetical_entry": "Session t+1 Open (09:30:00 ET)",
            "hypothetical_exit": "Session t+1 Close (16:00:00 ET)",
            "unobservable_prices_excluded_from_features": "Session t+1 Open and Close",
        },
        "target_tracks": {
            "track_a": {
                "name": "r_aapl_intraday(t+1)",
                "formula": "Close_AAPL(t+1) / Open_AAPL(t+1) - 1.0",
                "valid_observations": int(dev_y_a.notna().sum()),
                "missing_observations": int(dev_y_a.isna().sum()),
                "mean": float(dev_y_a.mean()),
                "std": float(dev_y_a.std()),
                "min": float(dev_y_a.min()),
                "max": float(dev_y_a.max()),
            },
            "track_b": {
                "name": "r_excess(t+1)",
                "formula": "r_aapl_intraday(t+1) - beta_t * r_spy_intraday(t+1)",
                "beta_estimation": "OLS slope on historical intraday returns, rolling 252-session window, min 126 observations",
                "beta_summary_tier2": {
                    "mean": float(dev_beta.mean()),
                    "std": float(dev_beta.std()),
                    "min": float(dev_beta.min()),
                    "max": float(dev_beta.max()),
                    "missing": int(dev_beta.isna().sum()),
                },
                "valid_observations": int(dev_y_b.notna().sum()),
                "missing_observations": int(dev_y_b.isna().sum()),
                "mean": float(dev_y_b.mean()),
                "std": float(dev_y_b.std()),
                "min": float(dev_y_b.min()),
                "max": float(dev_y_b.max()),
                "variance_reduction_vs_track_a": float(1.0 - (dev_y_b.var() / dev_y_a.var())),
                "volatility_reduction_vs_track_a": float(1.0 - (dev_y_b.std() / dev_y_a.std())),
            },
        },
    }
    manifest_path = STAGING_OUTPUT_DIR / "manifest_p1_4f.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest_data, f, indent=2)
    print(f"Saved: {manifest_path} ({compute_sha256(manifest_path)})")

    # 3. Walk-Forward Evaluation
    targets_dict = {
        "track_a": target_track_a,
        "track_b": target_track_b,
    }

    models_evaluated = ["zero_drift", "ridge", "hgb"]
    all_predictions = {"decision_date": dev_dates}
    results_by_track = {}

    for track_key, target_series in targets_dict.items():
        track_title = "Track A (AAPL Intraday Return)" if track_key == "track_a" else "Track B (Excess Intraday Return vs SPY)"
        print(f"\n================================================================================")
        print(f"WALK-FORWARD EVALUATION: {track_title.upper()}")
        print(f"================================================================================")

        preds = {
            "actual": np.zeros(n_dev, dtype=float),
            "zero_drift": np.zeros(n_dev, dtype=float),
            "ridge": np.zeros(n_dev, dtype=float),
            "hgb": np.zeros(n_dev, dtype=float),
        }

        for step_i, t in enumerate(dev_indices):
            y_actual = float(target_series.iloc[t])
            preds["actual"][step_i] = y_actual
            preds["zero_drift"][step_i] = 0.0

            # Training fold: [199, t - 1]
            # At decision time t (Close of session t), training session i's target r_exec(i+1)
            # is observable if i + 1 <= t <=> i <= t - 1.
            train_start = 199
            train_end = t - 1
            assert train_end >= train_start, f"Negative training window at step {step_i}"

            X_train = features.iloc[train_start : train_end + 1][GROUP_D_FEATURES].values
            y_train = target_series.iloc[train_start : train_end + 1].values

            X_val = features.iloc[t : t + 1][GROUP_D_FEATURES].values

            # Fixed Ridge (alpha=10.0, StandardScaler fit on train fold only)
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_val_s = scaler.transform(X_val)
            ridge_model = Ridge(alpha=10.0, random_state=42)
            ridge_model.fit(X_train_s, y_train)
            preds["ridge"][step_i] = float(ridge_model.predict(X_val_s)[0])

            # HistGradientBoosting (baseline params, fit on train fold only)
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

            if (step_i + 1) % 150 == 0 or step_i == n_dev - 1:
                print(f"  Step {step_i + 1:3d}/{n_dev} ({dev_dates[step_i].date()}) | Train N: {len(y_train):3d} | Actual: {y_actual:+.4f} | Ridge: {preds['ridge'][step_i]:+.4f} | HGB: {preds['hgb'][step_i]:+.4f}")

        # Store predictions
        all_predictions[f"{track_key}_actual"] = preds["actual"]
        all_predictions[f"{track_key}_zero_drift"] = preds["zero_drift"]
        all_predictions[f"{track_key}_ridge"] = preds["ridge"]
        all_predictions[f"{track_key}_hgb"] = preds["hgb"]

        # Compute Metrics
        y_true = preds["actual"]
        mse_zero = float(np.mean(y_true ** 2))
        rmse_zero = float(np.sqrt(mse_zero))
        mae_zero = float(np.mean(np.abs(y_true)))

        track_metrics = {
            "target_track": track_key,
            "target_name": track_title,
            "n_observations": n_dev,
            "missing_targets": 0,
            "target_mean": float(np.mean(y_true)),
            "target_std": float(np.std(y_true)),
            "target_mse_zero": mse_zero,
            "target_rmse_zero": rmse_zero,
            "models": {},
        }

        # Calculate metrics for each model
        for m in models_evaluated:
            y_pred = preds[m]
            mae = float(np.mean(np.abs(y_true - y_pred)))
            mse = float(np.mean((y_true - y_pred) ** 2))
            rmse = float(np.sqrt(mse))
            r2_vs_zero = float(1.0 - (mse / mse_zero))

            ic_stats = compute_ic_with_hac(y_true, y_pred, max_lag=1)
            dm_stats = compute_diebold_mariano(y_true, y_pred, preds["zero_drift"], max_lag=1)

            pred_mean = float(np.mean(y_pred))
            pred_std = float(np.std(y_pred))
            vol_ratio = float(pred_std / np.std(y_true)) if np.std(y_true) > 0 else 0.0

            track_metrics["models"][m] = {
                "mae": mae,
                "mse": mse,
                "rmse": rmse,
                "r2_vs_zero": r2_vs_zero,
                "linear_ic": ic_stats["linear_ic"],
                "linear_ic_hac_se": ic_stats["linear_ic_hac_se"],
                "linear_ic_t_stat": ic_stats["linear_ic_t_stat"],
                "linear_ic_p_val": ic_stats["linear_ic_p_val"],
                "rank_ic": ic_stats["rank_ic"],
                "rank_ic_p_val": ic_stats["rank_ic_p_val"],
                "diebold_mariano_vs_zero": dm_stats,
                "pred_mean": pred_mean,
                "pred_std": pred_std,
                "volatility_ratio": vol_ratio,
            }

        results_by_track[track_key] = track_metrics

    # Save Predictions DataFrame
    pred_df = pd.DataFrame(all_predictions).set_index("decision_date")
    predictions_parquet_path = STAGING_OUTPUT_DIR / "predictions_p1_4f.parquet"
    pred_df.to_parquet(predictions_parquet_path)
    print(f"\nSaved: {predictions_parquet_path} ({compute_sha256(predictions_parquet_path)})")

    # Compute Holm-Bonferroni correction across the 4 candidate model comparisons vs Zero Drift:
    # (Ridge Track A, HGB Track A, Ridge Track B, HGB Track B)
    dm_comparisons = [
        ("track_a", "ridge", results_by_track["track_a"]["models"]["ridge"]["diebold_mariano_vs_zero"]["p_value"]),
        ("track_a", "hgb", results_by_track["track_a"]["models"]["hgb"]["diebold_mariano_vs_zero"]["p_value"]),
        ("track_b", "ridge", results_by_track["track_b"]["models"]["ridge"]["diebold_mariano_vs_zero"]["p_value"]),
        ("track_b", "hgb", results_by_track["track_b"]["models"]["hgb"]["diebold_mariano_vs_zero"]["p_value"]),
    ]
    # Sort ascending by p-value
    dm_sorted = sorted(dm_comparisons, key=lambda x: x[2])
    m_comparisons = len(dm_sorted)
    for rank_idx, (t_k, m_k, p_raw) in enumerate(dm_sorted):
        multiplier = m_comparisons - rank_idx
        p_adj = min(float(p_raw * multiplier), 1.0)
        results_by_track[t_k]["models"][m_k]["diebold_mariano_vs_zero"]["p_value_holm_bonferroni"] = p_adj

    # Save Metrics JSON
    metrics_output = {
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(PROJECT_ROOT),
        "protocol": "Gate P1.4F: Executable Excess-Return Target Feasibility Test",
        "scope": "Tier 2 Development Window (750 sessions)",
        "tier3_status": "SEALED",
        "input_hashes": {k: compute_sha256(p) for k, p in PREFLIGHT_INPUT_PATHS.items()},
        "primary_diagnostic_rule": "R2_vs_zero > 0.0 indicates outperformance relative to zero baseline",
        "results_by_track": results_by_track,
    }
    metrics_json_path = STAGING_OUTPUT_DIR / "metrics_p1_4f.json"
    with open(metrics_json_path, "w") as f:
        json.dump(metrics_output, f, indent=2)
    print(f"Saved: {metrics_json_path} ({compute_sha256(metrics_json_path)})")

    print("\n================================================================================")
    print("GATE P1.4F WALK-FORWARD RESULTS SUMMARY")
    print("================================================================================")
    for t_k in ["track_a", "track_b"]:
        res = results_by_track[t_k]
        print(f"\n--- {res['target_name'].upper()} ---")
        print(f"Target: Mean={res['target_mean']:+.5f}, Std={res['target_std']:.5f}, Baseline RMSE={res['target_rmse_zero']:.5f}")
        for m_k in models_evaluated:
            m_res = res["models"][m_k]
            dm = m_res["diebold_mariano_vs_zero"]
            dm_str = f"DM={dm['dm_statistic']:.3f}, p_raw={dm['p_value']:.4f}, p_adj={dm.get('p_value_holm_bonferroni', 1.0):.4f}" if m_k != "zero_drift" else "Benchmark"
            print(f"  {m_k:12s} | RMSE: {m_res['rmse']:.5f} | R2_zero: {m_res['r2_vs_zero']:+.4f} | Linear IC: {m_res['linear_ic']:+.4f} (p={m_res['linear_ic_p_val']:.4f}) | {dm_str}")

    print("\nPreflight & execution completed successfully. Zero modifications to canonical data.")


if __name__ == "__main__":
    main()
