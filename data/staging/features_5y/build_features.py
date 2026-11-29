"""Reproducible Feature Engineering and Partition Construction for Phase 1 (5-Year Staging).

Gate P1.3: Staged Feature Engineering and Partition Freeze.
Enforces zero temporal leakage, causal backward-looking predictors,
purging/embargo boundary separation, and sealed holdout isolation.
"""

import os
import sys
import json
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import pandas_ta as ta
from statsmodels.tsa.stattools import adfuller, kpss


PROJECT_ROOT = Path("d:/Stock Price Prediction ML/quant-rag-copilot")
STAGING_MARKET_DIR = PROJECT_ROOT / "data" / "staging" / "market_5y"
STAGING_FEATURES_DIR = PROJECT_ROOT / "data" / "staging" / "features_5y"


EXPECTED_INPUT_HASHES = {
    "aapl": "cf7853239c2e4c5bf5580276b866ba847bf845fe228a2635d6a353eebb8a3c0a",
    "spy": "25f63ad3314ee9521ab48c2a1049d2f3f410d82914e69709f9104ebb0b16c040",
    "qqq": "4d67560c893381a3d70c43044e1fa77605d93e2804141a4a660801eb14d15f38",
    "vix": "ad4ad76c92c234b1a1d71ea4b46cfd25ffaea5b0ad4aab494dc9cc1ecea9c781",
}


def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().lower()


def verify_inputs():
    print("Verifying Gate P1.2 staging input files...")
    files = {
        "aapl": STAGING_MARKET_DIR / "aapl_5y_raw.parquet",
        "spy": STAGING_MARKET_DIR / "spy_5y_raw.parquet",
        "qqq": STAGING_MARKET_DIR / "qqq_5y_raw.parquet",
        "vix": STAGING_MARKET_DIR / "vix_5y_raw.parquet",
    }
    for key, path in files.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing staging input file: {path}")
        actual_hash = compute_sha256(path)
        expected = EXPECTED_INPUT_HASHES[key]
        if actual_hash != expected:
            raise ValueError(
                f"Hash mismatch for {key}: expected {expected}, got {actual_hash}"
            )
        print(f"  [PASS] {key.upper()}: {actual_hash}")


def build_staged_features():
    # 1. Load staging data
    aapl = pd.read_parquet(STAGING_MARKET_DIR / "aapl_5y_raw.parquet")
    spy = pd.read_parquet(STAGING_MARKET_DIR / "spy_5y_raw.parquet")
    qqq = pd.read_parquet(STAGING_MARKET_DIR / "qqq_5y_raw.parquet")
    vix = pd.read_parquet(STAGING_MARKET_DIR / "vix_5y_raw.parquet")

    # Invariants check
    assert aapl.index.is_monotonic_increasing, "AAPL index must be monotonic increasing"
    assert not aapl.index.has_duplicates, "AAPL index has duplicate timestamps"
    assert (aapl.index == spy.index).all(), "AAPL and SPY indices must be identical"
    assert (aapl.index == qqq.index).all(), "AAPL and QQQ indices must be identical"

    # Align VIX to primary equity calendar (drops non-equity CBOE holiday sessions)
    vix_aligned = vix.reindex(aapl.index)
    assert vix_aligned.isnull().sum().sum() == 0, "Aligned VIX contains null values"

    df = pd.DataFrame(index=aapl.index)

    # ---------------------------------------------------------
    # Feature Category 1: AAPL Multi-Scale Returns & Technicals
    # ---------------------------------------------------------
    df["aapl_return_1d"] = aapl["Close"].pct_change(1)
    df["aapl_return_5d"] = aapl["Close"].pct_change(5)
    df["aapl_return_21d"] = aapl["Close"].pct_change(21)
    df["aapl_norm_hl_range"] = (aapl["High"] - aapl["Low"]) / aapl["Close"]

    sma20_aapl = aapl["Close"].rolling(window=20).mean()
    sma50_aapl = aapl["Close"].rolling(window=50).mean()
    sma200_aapl = aapl["Close"].rolling(window=200).mean()

    df["aapl_spread_sma20"] = (aapl["Close"] - sma20_aapl) / sma20_aapl
    df["aapl_spread_sma50"] = (aapl["Close"] - sma50_aapl) / sma50_aapl
    df["aapl_spread_sma200"] = (aapl["Close"] - sma200_aapl) / sma200_aapl

    df["aapl_volatility_20"] = df["aapl_return_1d"].rolling(window=20).std()
    df["aapl_volatility_60"] = df["aapl_return_1d"].rolling(window=60).std()

    rsi14 = ta.rsi(aapl["Close"], length=14)
    df["aapl_rsi_14"] = rsi14 / 100.0

    vol_sma20_aapl = aapl["Volume"].rolling(window=20).mean()
    df["aapl_trailing_vol_ratio_20"] = aapl["Volume"] / vol_sma20_aapl

    # ---------------------------------------------------------
    # Feature Category 2: SPY Broad Market Momentum & Trend
    # ---------------------------------------------------------
    df["spy_return_1d"] = spy["Close"].pct_change(1)
    df["spy_return_5d"] = spy["Close"].pct_change(5)
    df["spy_return_21d"] = spy["Close"].pct_change(21)

    sma20_spy = spy["Close"].rolling(window=20).mean()
    sma50_spy = spy["Close"].rolling(window=50).mean()
    sma200_spy = spy["Close"].rolling(window=200).mean()

    df["spy_spread_sma20"] = (spy["Close"] - sma20_spy) / sma20_spy
    df["spy_spread_sma50"] = (spy["Close"] - sma50_spy) / sma50_spy
    df["spy_spread_sma200"] = (spy["Close"] - sma200_spy) / sma200_spy
    df["spy_volatility_20"] = df["spy_return_1d"].rolling(window=20).std()

    # ---------------------------------------------------------
    # Feature Category 3: QQQ Relative Strength & Tech Sector
    # ---------------------------------------------------------
    df["qqq_return_1d"] = qqq["Close"].pct_change(1)
    df["qqq_return_5d"] = qqq["Close"].pct_change(5)
    df["qqq_return_21d"] = qqq["Close"].pct_change(21)

    sma50_qqq = qqq["Close"].rolling(window=50).mean()
    df["qqq_spread_sma50"] = (qqq["Close"] - sma50_qqq) / sma50_qqq

    df["rel_strength_aapl_qqq_21d"] = df["aapl_return_21d"] - df["qqq_return_21d"]
    df["rel_strength_qqq_spy_21d"] = df["qqq_return_21d"] - df["spy_return_21d"]

    # ---------------------------------------------------------
    # Feature Category 4: VIX Volatility Regime & Changes
    # ---------------------------------------------------------
    df["vix_level"] = vix_aligned["Close"] / 100.0
    sma20_vix = vix_aligned["Close"].rolling(window=20).mean()
    df["vix_spread_sma20"] = (vix_aligned["Close"] - sma20_vix) / sma20_vix
    df["vix_change_5d"] = vix_aligned["Close"].pct_change(5)
    df["vix_change_21d"] = vix_aligned["Close"].pct_change(21)

    feature_columns = list(df.columns)

    # ---------------------------------------------------------
    # Target Construction (Multi-Horizon Forward Returns)
    # ---------------------------------------------------------
    df["target_return_1d"] = aapl["Close"].shift(-1) / aapl["Close"] - 1.0
    df["target_return_3d"] = aapl["Close"].shift(-3) / aapl["Close"] - 1.0
    df["target_return_5d"] = aapl["Close"].shift(-5) / aapl["Close"] - 1.0

    target_dir_1d = pd.Series(np.nan, index=df.index, dtype=float)
    valid_mask = df["target_return_1d"].notna()
    target_dir_1d.loc[valid_mask] = (df.loc[valid_mask, "target_return_1d"] > 0.0).astype(float)
    df["target_direction_1d"] = target_dir_1d

    target_columns = ["target_return_1d", "target_return_3d", "target_return_5d", "target_direction_1d"]

    # ---------------------------------------------------------
    # Construct Partition Masks
    # ---------------------------------------------------------
    # Tier 1 (Warmup): Indices 0 to 399 (400 sessions)
    # Tier 2 (Dev): Indices 400 to 1149 (750 sessions)
    # Embargo Boundary: Indices 1150 to 1154 (5 sessions)
    # Tier 3 (Holdout): Indices 1155 to 1454 (300 sessions)
    total_len = len(df)
    assert total_len == 1455, f"Expected 1455 sessions, got {total_len}"

    masks = pd.DataFrame(index=df.index)
    masks["tier1_warmup"] = False
    masks["tier2_dev"] = False
    masks["embargo_boundary"] = False
    masks["tier3_holdout"] = False
    masks["tier3_sealed"] = False

    masks.iloc[0:400, masks.columns.get_loc("tier1_warmup")] = True
    masks.iloc[400:1150, masks.columns.get_loc("tier2_dev")] = True
    masks.iloc[1150:1155, masks.columns.get_loc("embargo_boundary")] = True
    masks.iloc[1155:1455, masks.columns.get_loc("tier3_holdout")] = True
    # Tier 3 is strictly sealed: holdout flag permanently set
    masks["tier3_sealed"] = masks["tier3_holdout"].copy()

    # Integrity verification on masks
    active_sum = masks["tier1_warmup"].astype(int) + masks["tier2_dev"].astype(int) + masks["embargo_boundary"].astype(int) + masks["tier3_holdout"].astype(int)
    assert (active_sum == 1).all(), "Every session must belong to exactly one partition"

    return df, masks, feature_columns, target_columns


def run_statistical_audits(df: pd.DataFrame, masks: pd.DataFrame, feature_columns: list):
    print("\nRunning Read-Only Statistical Audits...")
    audit_results = {}

    # 1. Missingness & Effective Sample Sizes
    missingness = {}
    for col in feature_columns:
        total_missing = int(df[col].isnull().sum())
        missing_t1 = int(df.loc[masks["tier1_warmup"], col].isnull().sum())
        missing_t2 = int(df.loc[masks["tier2_dev"], col].isnull().sum())
        missing_t3 = int(df.loc[masks["tier3_holdout"], col].isnull().sum())
        missingness[col] = {
            "total_nulls": total_missing,
            "tier1_nulls": missing_t1,
            "tier2_nulls": missing_t2,
            "tier3_nulls": missing_t3,
            "effective_sample_size_total": int(df[col].notna().sum()),
            "effective_sample_size_dev": int(df.loc[masks["tier2_dev"], col].notna().sum()),
        }
    audit_results["missingness"] = missingness

    # 2. Variance & Near-Constant Check
    variances = {}
    constant_columns = []
    for col in feature_columns:
        valid_series = df[col].dropna()
        var_val = float(valid_series.var())
        std_val = float(valid_series.std())
        variances[col] = {
            "variance": var_val,
            "std": std_val,
            "min": float(valid_series.min()),
            "max": float(valid_series.max()),
            "mean": float(valid_series.mean()),
        }
        if var_val < 1e-8:
            constant_columns.append(col)
    audit_results["variances"] = variances
    audit_results["constant_columns"] = constant_columns
    assert len(constant_columns) == 0, f"Constant features detected: {constant_columns}"

    # 3. Descriptive Stationarity Diagnostics (ADF & KPSS) on Development Tier
    # Using Tier 2 (Development) valid observations to prevent look-ahead into Tier 3
    stationarity = {}
    print("Computing ADF and KPSS tests on Tier 2 Development partition...")
    dev_mask = masks["tier2_dev"]
    for col in feature_columns:
        series_dev = df.loc[dev_mask, col].dropna()
        # ADF Test
        adf_stat, adf_p, adf_lags, adf_nobs, adf_crit, _ = adfuller(series_dev, autolag="AIC")
        # KPSS Test
        try:
            kpss_stat, kpss_p, kpss_lags, kpss_crit = kpss(series_dev, regression="c", nlags="auto")
        except Exception as e:
            kpss_stat, kpss_p, kpss_crit = np.nan, np.nan, {}

        stationarity[col] = {
            "adf_statistic": float(adf_stat),
            "adf_pvalue": float(adf_p),
            "adf_used_lag": int(adf_lags),
            "adf_critical_values": {k: float(v) for k, v in adf_crit.items()},
            "adf_reject_unit_root_at_5pct": bool(adf_p < 0.05),
            "kpss_statistic": float(kpss_stat) if not np.isnan(kpss_stat) else None,
            "kpss_pvalue": float(kpss_p) if not np.isnan(kpss_p) else None,
            "kpss_fail_reject_stationarity_at_5pct": bool(kpss_p >= 0.05) if not np.isnan(kpss_p) else None,
        }
    audit_results["stationarity"] = stationarity

    # 4. Correlation Matrix on Tier 2 Development Predictors
    corr_matrix = df.loc[dev_mask, feature_columns].corr()
    audit_results["correlation_warning"] = (
        "WARNING: Correlation is purely descriptive cross-sectional co-movement "
        "and must NOT be interpreted as evidence of predictive efficacy or target causation."
    )
    # Find highest pairwise correlations
    high_corrs = []
    for i in range(len(feature_columns)):
        for j in range(i + 1, len(feature_columns)):
            c1, c2 = feature_columns[i], feature_columns[j]
            val = float(corr_matrix.loc[c1, c2])
            if abs(val) > 0.85:
                high_corrs.append({"feature_1": c1, "feature_2": c2, "correlation": val})
    audit_results["high_pairwise_correlations_gt_085"] = sorted(
        high_corrs, key=lambda x: abs(x["correlation"]), reverse=True
    )

    return audit_results


def main():
    verify_inputs()

    STAGING_FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    df, masks, feature_columns, target_columns = build_staged_features()

    audit_results = run_statistical_audits(df, masks, feature_columns)

    # Save Parquet files
    features_parquet = STAGING_FEATURES_DIR / "market_features_5y.parquet"
    masks_parquet = STAGING_FEATURES_DIR / "partition_masks.parquet"
    manifest_json = STAGING_FEATURES_DIR / "features_manifest.json"

    df.to_parquet(features_parquet)
    masks.to_parquet(masks_parquet)

    # Define partition summary
    partition_summary = {
        "tier1_warmup": {
            "description": "Initial feature warm-up and technical indicator history.",
            "row_count": 400,
            "start_decision_date": "2021-01-04",
            "end_decision_date": "2022-08-04",
            "start_index": 0,
            "end_index": 399,
            "target_horizon_accommodated": "Allows 200-session moving averages to fully stabilize.",
        },
        "tier2_dev": {
            "description": "Chronological development window for walk-forward validation and strategy testing.",
            "row_count": 750,
            "start_decision_date": "2022-08-05",
            "end_decision_date": "2025-08-01",
            "start_index": 400,
            "end_index": 1149,
            "execution_window": "2022-08-08 to 2025-08-04 (next-session Open/Close)",
        },
        "embargo_boundary": {
            "description": "Purging and settlement separation between Tier 2 development and Tier 3 holdout.",
            "row_count": 5,
            "start_date": "2025-08-04",
            "end_date": "2025-08-08",
            "start_index": 1150,
            "end_index": 1154,
            "rationale": "5 sessions perfectly covers maximum 5-session forward return realization and trade settlement for the final Tier 2 decision (2025-08-01).",
        },
        "tier3_holdout": {
            "description": "Sealed out-of-sample holdout partition reserved for single final evaluation.",
            "row_count": 300,
            "start_decision_date": "2025-08-11",
            "end_decision_date": "2026-10-19",
            "start_index": 1155,
            "end_index": 1454,
            "status": "SEALED. No tuning, feature selection, or exploratory backtesting permitted.",
        },
    }

    manifest_data = {
        "manifest_generation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_hashes": {
            k: compute_sha256(STAGING_MARKET_DIR / f"{k}_5y_raw.parquet")
            for k in ["aapl", "spy", "qqq", "vix"]
        },
        "staged_files": {
            "features_parquet": str(features_parquet.relative_to(PROJECT_ROOT)),
            "features_sha256": compute_sha256(features_parquet),
            "masks_parquet": str(masks_parquet.relative_to(PROJECT_ROOT)),
            "masks_sha256": compute_sha256(masks_parquet),
        },
        "feature_definitions": {
            "count": len(feature_columns),
            "columns": feature_columns,
            "categories": {
                "aapl_technicals": [c for c in feature_columns if c.startswith("aapl_") or c.startswith("rel_strength_aapl")],
                "spy_technicals": [c for c in feature_columns if c.startswith("spy_")],
                "qqq_technicals": [c for c in feature_columns if c.startswith("qqq_") or c.startswith("rel_strength_qqq")],
                "vix_regime": [c for c in feature_columns if c.startswith("vix_")],
            },
        },
        "target_definitions": {
            "count": len(target_columns),
            "columns": target_columns,
            "horizons": ["1-day close-to-close", "3-day close-to-close", "5-day close-to-close", "1-day binary direction"],
        },
        "partition_summary": partition_summary,
        "statistical_audits": audit_results,
    }

    with open(manifest_json, "w") as f:
        json.dump(manifest_data, f, indent=2)

    manifest_sha256 = compute_sha256(manifest_json)
    print(f"\nSuccessfully generated Gate P1.3 staged features and partition masks:")
    print(f"  Features Parquet: {features_parquet} ({compute_sha256(features_parquet)})")
    print(f"  Masks Parquet:    {masks_parquet} ({compute_sha256(masks_parquet)})")
    print(f"  Manifest JSON:    {manifest_json} ({manifest_sha256})")


if __name__ == "__main__":
    main()
