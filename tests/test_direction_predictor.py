"""Offline unit tests for src/models/direction_predictor.py.

Strictly uses synthetic in-memory OHLCV and filing-factor data with zero
network calls and zero production file reads or writes.
"""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.models.direction_predictor import predict_stock_direction


def _make_synthetic_market_and_factors(
    start: str = "2023-01-02",
    n_sessions: int = 320,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_sessions, name="Date")

    returns = rng.normal(loc=0.0005, scale=0.012, size=n_sessions)
    close = 150.0 * np.cumprod(1.0 + returns)
    open_px = close * (1.0 + rng.normal(0.0, 0.003, size=n_sessions))
    high = np.maximum(open_px, close) * (1.0 + rng.uniform(0.001, 0.01, size=n_sessions))
    low = np.minimum(open_px, close) * (1.0 - rng.uniform(0.001, 0.01, size=n_sessions))
    volume = rng.integers(30_000_000, 80_000_000, size=n_sessions).astype(float)

    market_df = pd.DataFrame(
        {"Open": open_px, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )

    factors_df = pd.DataFrame(
        {
            "rag_supply_chain_risk": np.where(np.arange(n_sessions) >= 120, 0.62, 0.0),
            "rag_regulatory_risk": np.where(np.arange(n_sessions) >= 120, 0.54, 0.0),
            "rag_margin_liquidity_pressure": np.where(np.arange(n_sessions) >= 120, 0.48, 0.0),
            "rag_demand_guidance_uncertainty": np.where(np.arange(n_sessions) >= 120, 0.51, 0.0),
            "rag_risk_drift": np.where(np.arange(n_sessions) >= 180, 0.14, 0.0),
            "rag_filing_active": np.where(np.arange(n_sessions) >= 120, 1, 0),
        },
        index=dates,
    )
    return market_df, factors_df


class TestDirectionPredictor(unittest.TestCase):
    """Offline checks for near/far horizons and zero look-ahead guarantees."""

    def test_near_and_far_horizons_return_valid_predictions(self) -> None:
        market_df, factors_df = _make_synthetic_market_and_factors(n_sessions=360)
        cutoff = market_df.index[260].strftime("%Y-%m-%d")

        for horizon in (1, 5, 20, 60):
            res = predict_stock_direction(
                ticker="AAPL",
                horizon_days=horizon,
                as_of_date=cutoff,
                use_live_data=False,
                market_df=market_df,
                filing_factors_df=factors_df,
            )
            self.assertIn(res["direction"], ("UP", "DOWN"))
            self.assertGreaterEqual(res["up_probability"], 0.0)
            self.assertLessEqual(res["up_probability"], 1.0)
            self.assertGreaterEqual(res["up_probability_pct"], 0.0)
            self.assertLessEqual(res["up_probability_pct"], 100.0)
            self.assertLessEqual(res["volatility_band_low"], res["expected_price_target"])
            self.assertLessEqual(res["expected_price_target"], res["volatility_band_high"])
            if res["direction"] == "UP":
                self.assertGreaterEqual(res["expected_return_pct"], 0.0)
            else:
                self.assertLessEqual(res["expected_return_pct"], 0.0)
            self.assertLessEqual(res["max_train_target_date"], res["as_of_date"])
            self.assertIn(res["actual_direction"], ("UP", "DOWN"))
            self.assertIsInstance(res["prediction_correct"], bool)

    def test_zero_lookahead_future_mutation_invariance(self) -> None:
        market_df, factors_df = _make_synthetic_market_and_factors(n_sessions=340, seed=99)
        cutoff_idx = 240
        cutoff_str = market_df.index[cutoff_idx].strftime("%Y-%m-%d")

        mutated_market = market_df.copy()
        # Aggressively alter all prices strictly after cutoff_date
        mutated_market.iloc[cutoff_idx + 1 :, mutated_market.columns.get_loc("Close")] *= 2.5
        mutated_market.iloc[cutoff_idx + 1 :, mutated_market.columns.get_loc("High")] *= 2.5

        for horizon in (5, 20):
            base_res = predict_stock_direction(
                ticker="AAPL",
                horizon_days=horizon,
                as_of_date=cutoff_str,
                use_live_data=False,
                market_df=market_df,
                filing_factors_df=factors_df,
            )
            mutated_res = predict_stock_direction(
                ticker="AAPL",
                horizon_days=horizon,
                as_of_date=cutoff_str,
                use_live_data=False,
                market_df=mutated_market,
                filing_factors_df=factors_df,
            )

            self.assertLessEqual(base_res["max_train_target_date"], cutoff_str)
            self.assertEqual(base_res["direction"], mutated_res["direction"])
            self.assertEqual(base_res["up_probability"], mutated_res["up_probability"])
            self.assertEqual(base_res["expected_return_pct"], mutated_res["expected_return_pct"])
            self.assertEqual(base_res["rolling_60d_hit_rate_pct"], mutated_res["rolling_60d_hit_rate_pct"])

    def test_offline_mode_enforces_tier2_cutoff_boundary(self) -> None:
        # Synthetic series crossing into Tier 3 (> 2025-08-10)
        market_df, factors_df = _make_synthetic_market_and_factors(
            start="2024-06-03",
            n_sessions=360,
            seed=7,
        )
        res = predict_stock_direction(
            ticker="AAPL",
            horizon_days=5,
            as_of_date="2025-12-31",
            use_live_data=False,
            market_df=market_df,
            filing_factors_df=factors_df,
        )
        self.assertLessEqual(res["as_of_date"], "2025-08-10")
        self.assertIsNone(res["actual_return_pct"])
        self.assertIsNone(res["actual_direction"])

    def test_live_mode_handles_multiindex_custom_ticker_beyond_2025(self) -> None:
        from unittest.mock import patch

        market_df, _ = _make_synthetic_market_and_factors(
            start="2024-01-02",
            n_sessions=600,
            seed=123,
        )
        # Convert to MultiIndex like newer yfinance returns
        multi_df = market_df.copy()
        multi_df.columns = pd.MultiIndex.from_tuples([(c, "TSLA") for c in multi_df.columns])

        with patch("yfinance.download", return_value=multi_df):
            res = predict_stock_direction(
                ticker="TSLA",
                horizon_days=5,
                use_live_data=True,
            )

        self.assertEqual(res["ticker"], "TSLA")
        self.assertGreater(res["as_of_date"], "2025-08-10")
        self.assertIn(res["direction"], ("UP", "DOWN"))
        self.assertEqual(res["features"]["RAG Filing Active"], 0)

    def test_currency_detection_indian_vs_us_tickers(self) -> None:
        from unittest.mock import patch

        market_df, _ = _make_synthetic_market_and_factors(
            start="2024-01-02",
            n_sessions=360,
            seed=55,
        )
        with patch("yfinance.download", return_value=market_df):
            inr_res = predict_stock_direction(
                ticker="RELIANCE.NS",
                horizon_days=5,
                use_live_data=True,
            )
            usd_res = predict_stock_direction(
                ticker="AAPL",
                horizon_days=5,
                use_live_data=True,
            )

        self.assertEqual(inr_res["currency"], "INR")
        self.assertEqual(inr_res["currency_symbol"], "₹")
        self.assertEqual(usd_res["currency"], "USD")
        self.assertEqual(usd_res["currency_symbol"], "$")


if __name__ == "__main__":
    unittest.main()
