"""Execution of Experiment E4: Direct Directional Classification on Curated Group D Features.

Phase 1 — Gate P1.4D: Directional Classification Experiment (E4 Only).
Evaluates Logistic Regression and HistGradientBoostingClassifier on 1d, 3d, 5d
horizons strictly across the 750-session Tier 2 Development window.
Primary Metric: Brier Score evaluated against fold-local naive base rate.
Statistical Testing: Diebold-Mariano test with Newey-West HAC variance (L = h - 1)
and Holm-Bonferroni multiple-comparison correction across the 6 comparisons.
Tier 3 remains sealed. Zero live trading, threshold tuning, or backtests.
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
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    brier_score_loss,
    log_loss,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    accuracy_score,
)


PROJECT_ROOT = Path("d:/Stock Price Prediction ML/quant-rag-copilot")
STAGING_MARKET_DIR = PROJECT_ROOT / "data" / "staging" / "market_5y"
STAGING_FEATURES_DIR = PROJECT_ROOT / "data" / "staging" / "features_5y"
STAGING_BASELINES_DIR = PROJECT_ROOT / "data" / "staging" / "baselines_5y"
STAGING_E4_DIR = PROJECT_ROOT / "data" / "staging" / "experiments_p1_4d"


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


# Predeclared Curated Group D Features (exact 6 features)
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
    print("Verifying Gate P1.4D preflight input hashes...")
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


def compute_diebold_mariano_brier(
    y_true: np.ndarray,
    p_candidate: np.ndarray,
    p_benchmark: np.ndarray,
    horizon: int,
) -> dict:
    """Diebold-Mariano test under Brier loss (quadratic scoring rule).
    d_t = (p_candidate - y_true)^2 - (p_benchmark - y_true)^2
    Sign convention: d_t < 0 means candidate has LOWER Brier score (better).
    """
    loss_cand = (p_candidate - y_true) ** 2
    loss_bench = (p_benchmark - y_true) ** 2
    d = loss_cand - loss_bench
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


def compute_murphy_brier_decomposition(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 5) -> dict:
    """Murphy (1973) Brier Score Decomposition:
    BS = Reliability - Resolution + Uncertainty
    """
    n = len(y_true)
    base_rate = float(np.mean(y_true))
    uncertainty = base_rate * (1.0 - base_rate)

    # Bin probabilities
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(p_pred, bin_edges, right=True)
    # Clip bin_ids to 1..n_bins
    bin_ids = np.clip(bin_ids, 1, n_bins)

    reliability = 0.0
    resolution = 0.0
    bins_info = []

    for b in range(1, n_bins + 1):
        mask = bin_ids == b
        count_k = int(np.sum(mask))
        if count_k > 0:
            p_k = float(np.mean(p_pred[mask]))
            y_k = float(np.mean(y_true[mask]))
            reliability += (count_k / n) * ((p_k - y_k) ** 2)
            resolution += (count_k / n) * ((y_k - base_rate) ** 2)
            bins_info.append({
                "bin_index": b,
                "bin_range": f"[{bin_edges[b-1]:.2f}, {bin_edges[b]:.2f}]",
                "count": count_k,
                "mean_pred_prob": p_k,
                "observed_event_rate": y_k,
            })
        else:
            bins_info.append({
                "bin_index": b,
                "bin_range": f"[{bin_edges[b-1]:.2f}, {bin_edges[b]:.2f}]",
                "count": 0,
                "mean_pred_prob": None,
                "observed_event_rate": None,
            })

    total_bs = float(np.mean((p_pred - y_true) ** 2))
    return {
        "brier_score_total": total_bs,
        "reliability": float(reliability),
        "resolution": float(resolution),
        "uncertainty": float(uncertainty),
        "decomposition_identity_check": float(reliability - resolution + uncertainty),
        "bins": bins_info,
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


def run_e4_classification():
    features_df = pd.read_parquet(STAGING_FEATURES_DIR / "market_features_5y.parquet")
    masks_df = pd.read_parquet(STAGING_FEATURES_DIR / "partition_masks.parquet")

    # Invariants verification
    assert (features_df.index == masks_df.index).all()
    assert masks_df["tier3_holdout"].sum() == 300
    assert masks_df["tier2_dev"].sum() == 750

    dev_indices = np.where(masks_df["tier2_dev"].values)[0]
    dev_dates = features_df.index[dev_indices]
    n_dev_steps = len(dev_indices)  # 750

    # Verify Group D presence
    for col in GROUP_D_FEATURES:
        assert col in features_df.columns, f"Missing feature in schema: {col}"

    horizons = [1, 3, 5]
    results_by_horizon = {}
    all_primary_dm_pvals = []  # for 6-comparison Holm-Bonferroni
    all_comparison_keys = []

    STAGING_E4_DIR.mkdir(parents=True, exist_ok=True)

    for h in horizons:
        target_ret_col = f"target_return_{h}d"
        print(f"\n=================================================================")
        print(f"Running Experiment E4 (Directional Classification) for Horizon h = {h}")
        print(f"Features: Group D ({len(GROUP_D_FEATURES)} features)")
        print(f"=================================================================")

        # Construct binary directional classification label: 1 if R > 0 else 0
        raw_forward_returns = features_df[target_ret_col].values
        # Create full series of classification labels (NaN where target is NaN)
        class_labels_all = np.where(np.isnan(raw_forward_returns), np.nan, (raw_forward_returns > 0.0).astype(float))

        # True labels across Tier 2
        y_true_class = class_labels_all[dev_indices]
        assert not np.isnan(y_true_class).any(), f"Tier 2 class labels contain NaNs for h={h}"

        # Initialize containers for out-of-sample probabilities
        p_logistic = np.zeros(n_dev_steps, dtype=float)
        p_hgb = np.zeros(n_dev_steps, dtype=float)
        p_naive = np.zeros(n_dev_steps, dtype=float)
        p_unbiased = np.full(n_dev_steps, 0.50, dtype=float)

        # Walk-forward loop over 750 Tier 2 decisions
        for step_i, t in enumerate(dev_indices):
            decision_date = features_df.index[t]

            # Eligible training range: from index 199 up to t - h
            train_start_idx = 199
            train_end_idx = t - h
            outer_len = train_end_idx - train_start_idx + 1
            assert outer_len >= 100, f"Training window insufficient at step {step_i}, t={t}"

            X_train = features_df.iloc[train_start_idx : train_end_idx + 1][GROUP_D_FEATURES].values
            y_train = class_labels_all[train_start_idx : train_end_idx + 1]

            # Validation feature vector for decision session t
            X_val = features_df.iloc[t : t + 1][GROUP_D_FEATURES].values

            # Baseline A: Fold-local Naive Class Probability (training positive fraction)
            p_naive[step_i] = float(np.mean(y_train))

            # 1. Logistic Regression (L2 penalty, C=1.0, fold-only standardization)
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_val_scaled = scaler.transform(X_val)

            log_reg = LogisticRegression(
                penalty="l2",
                C=1.0,
                solver="lbfgs",
                max_iter=1000,
                random_state=42,
            )
            log_reg.fit(X_train_scaled, y_train)
            # predict_proba returns [P(y=0), P(y=1)]
            p_logistic[step_i] = float(log_reg.predict_proba(X_val_scaled)[0, 1])

            # 2. HistGradientBoostingClassifier (fixed parameters, no hyperparameter tuning)
            hgb_clf = HistGradientBoostingClassifier(
                max_depth=3,
                min_samples_leaf=15,
                learning_rate=0.03,
                max_iter=50,
                l2_regularization=1.0,
                random_state=42,
            )
            hgb_clf.fit(X_train, y_train)
            p_hgb[step_i] = float(hgb_clf.predict_proba(X_val)[0, 1])

            if (step_i + 1) % 250 == 0 or step_i == n_dev_steps - 1:
                print(f"  Step {step_i + 1:3d}/{n_dev_steps} ({decision_date.date()}) | Train N: {outer_len:3d} | PosFrac: {p_naive[step_i]:.3f} | P(LogReg): {p_logistic[step_i]:.3f} | P(HGB): {p_hgb[step_i]:.3f} | True: {int(y_true_class[step_i])}")

        # Save out-of-sample predictions Parquet for this horizon
        df_preds = pd.DataFrame(
            {
                "target_return": raw_forward_returns[dev_indices],
                "y_class_actual": y_true_class,
                "p_naive_base_rate": p_naive,
                "p_constant_half": p_unbiased,
                "p_logistic_regression": p_logistic,
                "p_hist_gradient_boosting": p_hgb,
            },
            index=dev_dates,
        )
        df_preds.index.name = "decision_date"
        parquet_path = STAGING_E4_DIR / f"predictions_e4_{h}d.parquet"
        df_preds.to_parquet(parquet_path)
        print(f"Saved: {parquet_path} ({compute_sha256(parquet_path)})")

        # Metric evaluations
        models_dict = {
            "naive_base_rate": p_naive,
            "constant_half": p_unbiased,
            "logistic_regression": p_logistic,
            "hist_gradient_boosting": p_hgb,
        }

        horizon_eval = {
            "horizon_days": h,
            "n_decisions": n_dev_steps,
            "positive_class_count": int(np.sum(y_true_class == 1.0)),
            "negative_class_count": int(np.sum(y_true_class == 0.0)),
            "positive_class_prevalence": float(np.mean(y_true_class)),
            "models": {},
        }

        for m_name, p_preds in models_dict.items():
            # Proper scoring rules
            bs = float(brier_score_loss(y_true_class, p_preds))
            # Clip probabilities for stable log loss
            p_clipped = np.clip(p_preds, 1e-15, 1.0 - 1e-15)
            ll = float(log_loss(y_true_class, p_clipped))

            # ROC-AUC (where probabilities vary)
            if np.std(p_preds) > 1e-12:
                auc = float(roc_auc_score(y_true_class, p_preds))
            else:
                auc = 0.50

            # Descriptive threshold-based metrics at fixed 0.5 threshold
            y_pred_binary = (p_preds >= 0.5).astype(float)
            cm = confusion_matrix(y_true_class, y_pred_binary, labels=[0, 1])
            tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
            acc = float(accuracy_score(y_true_class, y_pred_binary))
            bal_acc = float(balanced_accuracy_score(y_true_class, y_pred_binary))
            prec = float(precision_score(y_true_class, y_pred_binary, zero_division=0))
            rec = float(recall_score(y_true_class, y_pred_binary, zero_division=0))

            # Murphy Brier decomposition
            murphy = compute_murphy_brier_decomposition(y_true_class, p_preds, n_bins=5)

            # Diebold-Mariano comparisons vs Naive Base Rate (Primary) and Constant 0.5 (Secondary)
            dm_vs_naive = compute_diebold_mariano_brier(y_true_class, p_preds, p_naive, horizon=h)
            dm_vs_half = compute_diebold_mariano_brier(y_true_class, p_preds, p_unbiased, horizon=h)

            m_metrics = {
                "brier_score": bs,
                "log_loss": ll,
                "roc_auc": auc,
                "prob_mean": float(np.mean(p_preds)),
                "prob_std": float(np.std(p_preds)),
                "prob_min": float(np.min(p_preds)),
                "prob_max": float(np.max(p_preds)),
                "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
                "directional_accuracy_fixed_05": acc,
                "balanced_accuracy": bal_acc,
                "precision": prec,
                "recall": rec,
                "diebold_mariano_vs_naive_base_rate": dm_vs_naive,
                "diebold_mariano_vs_constant_half": dm_vs_half,
                "murphy_brier_decomposition": murphy,
            }

            horizon_eval["models"][m_name] = m_metrics

            # Collect primary comparisons for Holm-Bonferroni correction (2 models per horizon)
            if m_name in ["logistic_regression", "hist_gradient_boosting"]:
                comp_key = (h, m_name)
                all_comparison_keys.append(comp_key)
                all_primary_dm_pvals.append(dm_vs_naive["p_value"])

        results_by_horizon[f"h{h}"] = horizon_eval

    # Global Holm-Bonferroni correction across the 6 primary comparisons (2 models x 3 horizons)
    adj_primary_pvals = apply_holm_bonferroni(all_primary_dm_pvals)
    for idx, (h, m_name) in enumerate(all_comparison_keys):
        results_by_horizon[f"h{h}"]["models"][m_name]["diebold_mariano_vs_naive_base_rate"]["p_value_holm_bonferroni"] = adj_primary_pvals[idx]

    # Save summary JSON
    metrics_json_path = STAGING_E4_DIR / "experiments_p1_4d_metrics.json"
    manifest_data = {
        "execution_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "repository_root": str(PROJECT_ROOT),
        "protocol": "Phase 1 Gate P1.4D — Directional Classification Experiment (E4 Only)",
        "scope": "Tier 2 Development Only (750 sessions: 2022-08-05 to 2025-08-01)",
        "tier3_status": "SEALED AND UNTOUCHED",
        "input_hashes": {k: compute_sha256(v) for k, v in PREFLIGHT_INPUT_PATHS.items()},
        "features_used": GROUP_D_FEATURES,
        "models_evaluated": {
            "naive_base_rate": "Fold-local empirical positive prevalence from [199, t-h]",
            "constant_half": "Unconditional 0.50 probability",
            "logistic_regression": "LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', random_state=42) on StandardScaler(X_train)",
            "hist_gradient_boosting": "HistGradientBoostingClassifier(max_depth=3, min_samples_leaf=15, learning_rate=0.03, max_iter=50, l2_regularization=1.0, random_state=42)",
        },
        "results_by_horizon": results_by_horizon,
    }

    with open(metrics_json_path, "w") as f:
        json.dump(manifest_data, f, indent=2)

    print(f"\nSaved: {metrics_json_path} ({compute_sha256(metrics_json_path)})")


if __name__ == "__main__":
    verify_preflight()
    run_e4_classification()
