"""Reusable leak-free stock direction prediction helper (near-future & far-future).

Supports:
- Offline Tier 1-2 historical evaluation & back-check (`use_live_data=False`, <= 2025-08-10)
- Optional live latest market inference via `yfinance` (`use_live_data=True`)
- Expanding-window Ridge + HistGradientBoostingClassifier ensemble with strict zero look-ahead
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("direction_predictor")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGING_MARKET_5Y_DIR = PROJECT_ROOT / "data" / "staging" / "market_5y"
PROCESSED_MARKET_FILE = PROJECT_ROOT / "data" / "processed" / "market_features.parquet"
FILING_FACTORS_FILE = PROJECT_ROOT / "data" / "processed" / "filing_factors.parquet"

TIER2_MAX_DATE_STR = "2025-08-10"
TIER2_MAX_TS = pd.Timestamp(TIER2_MAX_DATE_STR)

OFFLINE_TICKERS = ("AAPL", "SPY", "QQQ")
LIVE_TICKERS = ("AAPL", "MSFT", "NVDA", "SPY", "QQQ")
NEAR_HORIZONS = (1, 3, 5)
FAR_HORIZONS = (20, 60)
SUPPORTED_HORIZONS = NEAR_HORIZONS + FAR_HORIZONS

TECH_FEATURE_COLS = [
    "daily_return",
    "lag_return_1d",
    "lag_return_2d",
    "lag_return_5d",
    "momentum_20d",
    "momentum_60d",
    "sma20_ratio",
    "sma50_ratio",
    "volatility_20",
    "rsi_14",
]

RAG_FEATURE_COLS = [
    "rag_supply_chain_risk",
    "rag_regulatory_risk",
    "rag_margin_liquidity_pressure",
    "rag_demand_guidance_uncertainty",
    "rag_risk_drift",
    "rag_filing_active",
]

ALL_FEATURE_COLS = TECH_FEATURE_COLS + RAG_FEATURE_COLS


def _compute_rsi_14(close: pd.Series) -> pd.Series:
    """Compute Wilder 14-period RSI scaled to [0, 100] strictly backward-looking."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss is 0 and avg_gain > 0, RSI is 100; when both 0, 50
    both_zero = (avg_gain == 0.0) & (avg_loss == 0.0)
    only_loss_zero = (avg_loss == 0.0) & (avg_gain > 0.0)
    rsi = rsi.where(~only_loss_zero, 100.0).where(~both_zero, 50.0)
    return rsi.astype(float)


def _normalize_datetime_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    idx = pd.to_datetime(out.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    out.index = idx.normalize()
    out.index.name = "Date"
    return out.sort_index()


def _resolve_currency(ticker: str, use_live_data: bool) -> tuple[str, str]:
    """Resolve ISO currency code and symbol for US and Indian equity tickers."""
    t_upper = ticker.strip().upper()
    if t_upper.endswith((".NS", ".BO")) or t_upper in {"^NSEI", "^BSESN"}:
        return "INR", "₹"
    if use_live_data:
        try:
            import yfinance as yf

            info_currency = yf.Ticker(t_upper).fast_info.get("currency")
            if isinstance(info_currency, str) and info_currency.strip().upper() == "INR":
                return "INR", "₹"
        except Exception:
            pass
    return "USD", "$"


def _load_offline_market_df(ticker: str) -> pd.DataFrame:
    """Load Tier 1-2 bounded OHLCV data strictly <= 2025-08-10."""
    t_upper = ticker.strip().upper()
    if t_upper not in OFFLINE_TICKERS:
        raise ValueError(
            f"Ticker '{t_upper}' not available in offline Tier 1-2 datasets. "
            f"Choose from {OFFLINE_TICKERS} or enable Live Market Data."
        )

    staging_file = STAGING_MARKET_5Y_DIR / f"{t_upper.lower()}_5y_raw.parquet"
    if staging_file.exists():
        raw_df = pd.read_parquet(staging_file)
    elif t_upper == "AAPL" and PROCESSED_MARKET_FILE.exists():
        raw_df = pd.read_parquet(PROCESSED_MARKET_FILE)
    else:
        raise FileNotFoundError(f"Offline market data not found for {t_upper}: {staging_file}")

    df = _normalize_datetime_index(raw_df)
    # Strict Tier 1-2 boundary: never load or access Tier 3 holdout sessions (>= 2025-08-11)
    df = df.loc[df.index <= TIER2_MAX_TS].copy()
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])


def _load_live_market_df(ticker: str) -> pd.DataFrame:
    """Fetch recent 3y daily OHLCV via yfinance for any valid stock ticker."""
    import yfinance as yf

    t_upper = ticker.strip().upper()
    if not t_upper:
        raise ValueError("Ticker symbol cannot be empty.")

    try:
        data = yf.download(
            t_upper,
            period="3y",
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Live yfinance download failed for '{t_upper}': {exc}"
        ) from exc

    if data is None or data.empty:
        raise RuntimeError(
            f"No live market data returned from yfinance for '{t_upper}'. "
            "Check the ticker symbol (e.g., AAPL, TSLA, RELIANCE.NS) or network connection."
        )

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.loc[:, ~data.columns.duplicated()].copy()

    if "Close" not in data.columns:
        raise RuntimeError(
            f"Live yfinance response for '{t_upper}' is missing required 'Close' column."
        )

    df = _normalize_datetime_index(data)
    required_cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]
    df = df[required_cols].dropna(subset=["Close"])
    if df.empty:
        raise RuntimeError(f"Live yfinance data for '{t_upper}' contains no valid closing prices.")
    return df


def _load_filing_factors_for_ticker(
    ticker: str,
    *,
    filing_factors_df: pd.DataFrame | None = None,
    max_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Load causal filing factors for ticker (AAPL only on disk; zero-filled otherwise)."""
    t_upper = ticker.strip().upper()
    if filing_factors_df is not None:
        ff = _normalize_datetime_index(filing_factors_df)
    elif t_upper == "AAPL" and FILING_FACTORS_FILE.exists():
        ff = _normalize_datetime_index(pd.read_parquet(FILING_FACTORS_FILE))
    else:
        return pd.DataFrame(columns=RAG_FEATURE_COLS)

    if max_date is not None:
        ff = ff.loc[ff.index <= max_date]
    available = [c for c in RAG_FEATURE_COLS if c in ff.columns]
    return ff[available].copy()


def build_direction_feature_frame(
    market_df: pd.DataFrame,
    filing_factors_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Construct backward-looking technical features merged causally with filing factors."""
    df = _normalize_datetime_index(market_df)
    if df.index.has_duplicates:
        df = df.loc[~df.index.duplicated(keep="last")]

    close = df["Close"].astype(float)
    feats = pd.DataFrame(index=df.index)
    feats["Close"] = close
    feats["daily_return"] = close.pct_change(1)
    feats["lag_return_1d"] = feats["daily_return"].shift(1)
    feats["lag_return_2d"] = close.pct_change(2)
    feats["lag_return_5d"] = close.pct_change(5)
    feats["momentum_20d"] = close.pct_change(20)
    feats["momentum_60d"] = close.pct_change(60)

    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    feats["sma20_ratio"] = (close - sma20) / sma20.replace(0.0, np.nan)
    feats["sma50_ratio"] = (close - sma50) / sma50.replace(0.0, np.nan)
    feats["volatility_20"] = feats["daily_return"].rolling(20).std()
    raw_rsi = _compute_rsi_14(close)
    feats["raw_rsi_14"] = raw_rsi
    feats["rsi_14"] = raw_rsi / 100.0

    if filing_factors_df is not None and not filing_factors_df.empty:
        ff = _normalize_datetime_index(filing_factors_df)
        ff = ff.loc[~ff.index.duplicated(keep="last")]
        for col in RAG_FEATURE_COLS:
            if col in ff.columns:
                feats[col] = ff[col].reindex(feats.index).fillna(0.0).astype(float)
            else:
                feats[col] = 0.0
    else:
        for col in RAG_FEATURE_COLS:
            feats[col] = 0.0

    return feats


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


def _fit_and_predict_single(
    X_train: np.ndarray,
    y_ret_train: np.ndarray,
    y_up_train: np.ndarray,
    X_target: np.ndarray,
    *,
    horizon_days: int,
    vol_20: float,
    mom_20: float,
    mom_60: float,
    rag_drift: float,
    rag_margin: float,
    rag_active: float,
    hgb_model: HistGradientBoostingClassifier | None = None,
) -> tuple[str, float, float, HistGradientBoostingClassifier | None]:
    """Fit Ridge (+ optional HGB) on training data and predict direction, UP prob, expected return."""
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_train)
    X_tg_scaled = scaler.transform(X_target)

    ridge = Ridge(alpha=10.0)
    ridge.fit(X_tr_scaled, y_ret_train)
    ridge_ret = float(ridge.predict(X_tg_scaled)[0])

    safe_vol = max(float(vol_20) if np.isfinite(vol_20) else 0.015, 1e-4)
    sigma_h = safe_vol * math.sqrt(float(horizon_days))
    ridge_prob = _sigmoid(ridge_ret / max(sigma_h, 1e-4))

    unique_classes = np.unique(y_up_train)
    if len(unique_classes) < 2:
        hgb_prob = float(unique_classes[0])
        trained_hgb = None
    else:
        if hgb_model is None:
            trained_hgb = HistGradientBoostingClassifier(
                max_depth=3,
                min_samples_leaf=10,
                learning_rate=0.05,
                max_iter=50,
                l2_regularization=1.0,
                random_state=42,
            )
            trained_hgb.fit(X_train, y_up_train)
        else:
            trained_hgb = hgb_model
        classes = list(trained_hgb.classes_)
        up_idx = classes.index(1) if 1 in classes else 0
        hgb_prob = float(trained_hgb.predict_proba(X_target)[0, up_idx])

    if horizon_days in NEAR_HORIZONS:
        up_prob = float(np.clip(0.5 * hgb_prob + 0.5 * ridge_prob, 0.01, 0.99))
        implied_ret = (up_prob - 0.5) * 1.2 * sigma_h
        blended_ret = 0.5 * ridge_ret + 0.5 * implied_ret
    else:
        # Far-future (20d, 60d): blend expanding ensemble with multi-week momentum & filing risk drift
        mom_signal = 0.5 * float(mom_20) + 0.5 * float(mom_60)
        risk_penalty = (
            (0.10 * float(rag_drift) + 0.05 * float(rag_margin))
            if float(rag_active) > 0.5
            else 0.0
        )
        mom_score = (mom_signal / max(sigma_h, 1e-4)) - risk_penalty
        mom_prob = _sigmoid(mom_score)
        up_prob = float(np.clip(0.50 * hgb_prob + 0.25 * ridge_prob + 0.25 * mom_prob, 0.01, 0.99))
        structural_ret = 0.25 * mom_signal - 0.5 * risk_penalty * sigma_h
        implied_ret = (up_prob - 0.5) * 1.2 * sigma_h
        blended_ret = 0.4 * ridge_ret + 0.3 * structural_ret + 0.3 * implied_ret

    direction = "UP" if up_prob >= 0.5 else "DOWN"
    # Guarantee expected return sign agrees with predicted direction
    if (direction == "UP" and blended_ret < 0.0) or (direction == "DOWN" and blended_ret > 0.0):
        blended_ret = implied_ret
    expected_ret = float(np.clip(blended_ret, -3.0 * sigma_h, 3.0 * sigma_h))
    return direction, up_prob, expected_ret, trained_hgb


def _compute_rolling_oos_hit_rate(
    feats_df: pd.DataFrame,
    feature_cols: list[str],
    t_pos: int,
    horizon_days: int,
    *,
    window_eval: int = 60,
    min_train: int = 80,
) -> float | None:
    """Compute leak-free rolling OOS directional accuracy over up to 60 realized sessions <= t_pos."""
    close = feats_df["Close"].to_numpy(dtype=float)
    X_all = feats_df[feature_cols].to_numpy(dtype=float)
    valid_feat = np.all(np.isfinite(X_all), axis=1)

    last_realized_i = t_pos - horizon_days
    if last_realized_i < min_train:
        return None

    start_i = max(min_train, last_realized_i - window_eval + 1)
    hits: list[int] = []
    cached_hgb: HistGradientBoostingClassifier | None = None

    for idx_step, i in enumerate(range(start_i, last_realized_i + 1)):
        if not valid_feat[i]:
            continue
        # Only training rows j whose target j + h <= i (zero future leakage relative to session i)
        train_end = i - horizon_days
        if train_end < 30:
            continue

        j_indices = np.arange(0, train_end + 1)
        j_valid = j_indices[valid_feat[j_indices]]
        if len(j_valid) < 30:
            continue

        y_ret_tr = close[j_valid + horizon_days] / close[j_valid] - 1.0
        y_up_tr = (y_ret_tr > 0.0).astype(int)
        X_tr = X_all[j_valid]
        X_tg = X_all[i : i + 1]

        # Refit HGB every 10 sessions for responsiveness while keeping UI interactive
        refresh_hgb = None if (idx_step % 10 == 0 or cached_hgb is None) else cached_hgb
        row = feats_df.iloc[i]
        pred_dir, _, _, cached_hgb = _fit_and_predict_single(
            X_tr,
            y_ret_tr,
            y_up_tr,
            X_tg,
            horizon_days=horizon_days,
            vol_20=float(row["volatility_20"]),
            mom_20=float(row["momentum_20d"]),
            mom_60=float(row["momentum_60d"]),
            rag_drift=float(row["rag_risk_drift"]),
            rag_margin=float(row["rag_margin_liquidity_pressure"]),
            rag_active=float(row["rag_filing_active"]),
            hgb_model=refresh_hgb,
        )
        actual_ret = close[i + horizon_days] / close[i] - 1.0
        actual_dir = "UP" if actual_ret > 0.0 else "DOWN"
        hits.append(int(pred_dir == actual_dir))

    if not hits:
        return None
    return round(float(np.mean(hits) * 100.0), 2)


def predict_stock_direction(
    ticker: str,
    horizon_days: int,
    as_of_date: str | None = None,
    use_live_data: bool = False,
    *,
    market_df: pd.DataFrame | None = None,
    filing_factors_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Predict near-future (1d, 3d, 5d) or far-future (20d, 60d) stock direction cleanly."""
    if int(horizon_days) not in SUPPORTED_HORIZONS:
        raise ValueError(f"Unsupported horizon_days={horizon_days}. Choose from {SUPPORTED_HORIZONS}.")
    horizon_days = int(horizon_days)
    t_upper = ticker.strip().upper()

    if market_df is not None:
        mkt = _normalize_datetime_index(market_df)
        if not use_live_data:
            mkt = mkt.loc[mkt.index <= TIER2_MAX_TS].copy()
        ff_max = mkt.index.max() if not mkt.empty else None
        ff = _load_filing_factors_for_ticker(t_upper, filing_factors_df=filing_factors_df, max_date=ff_max)
    elif use_live_data:
        mkt = _load_live_market_df(t_upper)
        ff = _load_filing_factors_for_ticker(t_upper, filing_factors_df=filing_factors_df, max_date=mkt.index.max())
    else:
        mkt = _load_offline_market_df(t_upper)
        ff = _load_filing_factors_for_ticker(t_upper, filing_factors_df=filing_factors_df, max_date=TIER2_MAX_TS)

    feats_df = build_direction_feature_frame(mkt, ff)
    if feats_df.empty:
        raise ValueError(f"No market rows available for {t_upper}.")

    if use_live_data:
        t_pos = len(feats_df) - 1
        cutoff_ts = feats_df.index[t_pos]
    else:
        req_ts = pd.Timestamp(as_of_date) if as_of_date else TIER2_MAX_TS
        if req_ts > TIER2_MAX_TS:
            req_ts = TIER2_MAX_TS
        eligible = np.where(feats_df.index <= req_ts)[0]
        if len(eligible) == 0:
            raise ValueError(f"No market sessions on or before cutoff {req_ts.strftime('%Y-%m-%d')}.")
        t_pos = int(eligible[-1])
        cutoff_ts = feats_df.index[t_pos]

    X_all = feats_df[ALL_FEATURE_COLS].to_numpy(dtype=float)
    valid_mask = np.all(np.isfinite(X_all), axis=1)
    if not valid_mask[t_pos]:
        raise ValueError(
            f"Insufficient warm-up history at session {cutoff_ts.strftime('%Y-%m-%d')} "
            "(need at least 60 prior sessions for technical indicators)."
        )

    # Zero look-ahead training rule: only rows i where i + horizon_days <= t_pos
    max_train_idx = t_pos - horizon_days
    if max_train_idx < 30:
        raise ValueError(
            f"Insufficient historical training rows before {cutoff_ts.strftime('%Y-%m-%d')} "
            f"for horizon={horizon_days}d."
        )

    close = feats_df["Close"].to_numpy(dtype=float)
    train_indices = np.arange(0, max_train_idx + 1)
    train_indices = train_indices[valid_mask[train_indices]]
    if len(train_indices) < 25:
        raise ValueError("Insufficient valid non-NaN training samples for model fitting.")

    y_ret_train = close[train_indices + horizon_days] / close[train_indices] - 1.0
    y_up_train = (y_ret_train > 0.0).astype(int)
    X_train = X_all[train_indices]
    X_target = X_all[t_pos : t_pos + 1]

    target_row = feats_df.iloc[t_pos]
    current_close = float(target_row["Close"])
    vol_20 = float(target_row["volatility_20"])
    ann_vol = vol_20 * math.sqrt(252.0)
    sigma_h = ann_vol * math.sqrt(float(horizon_days) / 252.0)

    direction, up_prob, expected_ret, _ = _fit_and_predict_single(
        X_train,
        y_ret_train,
        y_up_train,
        X_target,
        horizon_days=horizon_days,
        vol_20=vol_20,
        mom_20=float(target_row["momentum_20d"]),
        mom_60=float(target_row["momentum_60d"]),
        rag_drift=float(target_row["rag_risk_drift"]),
        rag_margin=float(target_row["rag_margin_liquidity_pressure"]),
        rag_active=float(target_row["rag_filing_active"]),
    )

    expected_price_target = current_close * (1.0 + expected_ret)
    band_low = current_close * (1.0 + expected_ret - sigma_h)
    band_high = current_close * (1.0 + expected_ret + sigma_h)

    # Historical verification (strictly when offline Tier 1-2 has realized target <= 2025-08-10)
    actual_return_pct: float | None = None
    actual_direction: str | None = None
    actual_exit_date: str | None = None
    actual_exit_close: float | None = None
    prediction_correct: bool | None = None

    if not use_live_data and (t_pos + horizon_days) < len(feats_df):
        exit_idx = t_pos + horizon_days
        actual_exit_close = float(close[exit_idx])
        actual_ret = actual_exit_close / current_close - 1.0
        actual_return_pct = round(actual_ret * 100.0, 3)
        actual_direction = "UP" if actual_ret > 0.0 else "DOWN"
        actual_exit_date = feats_df.index[exit_idx].strftime("%Y-%m-%d")
        prediction_correct = bool(direction == actual_direction)

    rolling_hit_rate = _compute_rolling_oos_hit_rate(
        feats_df,
        ALL_FEATURE_COLS,
        t_pos=t_pos,
        horizon_days=horizon_days,
    )

    # Recent 90 sessions up to t_pos (zero future leakage) for charting
    hist_start = max(0, t_pos - 89)
    history_slice = feats_df.iloc[hist_start : t_pos + 1][["Close"]].copy()
    currency, currency_symbol = _resolve_currency(t_upper, use_live_data=use_live_data)

    return {
        "ticker": t_upper,
        "currency": currency,
        "currency_symbol": currency_symbol,
        "horizon_days": horizon_days,
        "horizon_regime": "Near-Future" if horizon_days in NEAR_HORIZONS else "Far-Future",
        "mode": "Live Market Data" if use_live_data else "Historical Back-Check (Tier 1-2)",
        "as_of_date": cutoff_ts.strftime("%Y-%m-%d"),
        "train_samples": int(len(train_indices)),
        "max_train_target_date": feats_df.index[int(train_indices[-1]) + horizon_days].strftime("%Y-%m-%d"),
        "current_close": round(current_close, 2),
        "direction": direction,
        "up_probability": round(up_prob, 4),
        "up_probability_pct": round(up_prob * 100.0, 2),
        "predicted_return_pct": round(expected_ret * 100.0, 3),
        "expected_return_pct": round(expected_ret * 100.0, 3),
        "expected_price_target": round(expected_price_target, 2),
        "volatility_band_low": round(band_low, 2),
        "volatility_band_high": round(band_high, 2),
        "expected_price_range": (round(band_low, 2), round(band_high, 2)),
        "annualized_volatility_pct": round(ann_vol * 100.0, 2),
        "actual_return_pct": actual_return_pct,
        "actual_direction": actual_direction,
        "actual_exit_date": actual_exit_date,
        "actual_exit_close": round(actual_exit_close, 2) if actual_exit_close is not None else None,
        "prediction_correct": prediction_correct,
        "rolling_60d_hit_rate_pct": rolling_hit_rate,
        "features": {
            "Daily Return (%)": round(float(target_row["daily_return"]) * 100.0, 3),
            "5d Momentum (%)": round(float(target_row["lag_return_5d"]) * 100.0, 3),
            "20d Momentum (%)": round(float(target_row["momentum_20d"]) * 100.0, 3),
            "60d Momentum (%)": round(float(target_row["momentum_60d"]) * 100.0, 3),
            "Close vs SMA-20 (%)": round(float(target_row["sma20_ratio"]) * 100.0, 3),
            "Close vs SMA-50 (%)": round(float(target_row["sma50_ratio"]) * 100.0, 3),
            "20d Ann. Volatility (%)": round(ann_vol * 100.0, 2),
            "RSI (14)": round(float(target_row["raw_rsi_14"]), 2),
            "RAG Risk Drift": round(float(target_row["rag_risk_drift"]), 4),
            "RAG Margin/Liquidity": round(float(target_row["rag_margin_liquidity_pressure"]), 4),
            "RAG Supply Chain Risk": round(float(target_row["rag_supply_chain_risk"]), 4),
            "RAG Filing Active": int(target_row["rag_filing_active"]),
        },
        "history_close_df": history_slice,
    }
