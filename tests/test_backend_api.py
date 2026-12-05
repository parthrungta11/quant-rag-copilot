"""Offline FastAPI integration tests for the isolated backend_api package.

Uses FastAPI TestClient (with lifespan) and deterministic offline mocks for
live yfinance and BGE embeddings; never modifies src/, data/, or reports/.
"""

from __future__ import annotations

import hashlib
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from backend_api.main import app
from src.rag.vector_store import chunk_filings_df


class _MockEmbedder:
    """Deterministic 384-dim bag-of-words embedder for fast offline API tests."""

    def __init__(self, vector_size: int = 384) -> None:
        self.vector_size = vector_size

    def _embed_one(self, text: str) -> list[float]:
        vec = [0.0] * self.vector_size
        tokens = [tok.strip(".,;:!?()[]{}\"'").lower() for tok in text.split()]
        tokens = [t for t in tokens if t]
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.vector_size
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed_one(text)


def _make_mock_live_df() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    dates = pd.bdate_range("2024-01-02", periods=620, name="Date")
    close = 200.0 * np.cumprod(1.0 + rng.normal(0.0004, 0.012, size=len(dates)))
    df = pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.01,
            "Low": close * 0.99,
            "Close": close,
            "Volume": np.full(len(dates), 45_000_000.0),
        },
        index=dates,
    )
    df.columns = pd.MultiIndex.from_tuples([(c, "TSLA") for c in df.columns])
    return df


class TestBackendAPI(unittest.TestCase):
    """Test all backend_api routes and Tier 2 / Tier 3 isolation guards."""

    def _run_with_temp_copilot(self):
        tmpdir = tempfile.TemporaryDirectory()
        db_dir = Path(tmpdir.name) / "qdrant_api_test"
        synthetic_filings = pd.DataFrame(
            [
                {
                    "ticker": "AAPL",
                    "accession_number": "0000320193-24-000123",
                    "form_type": "10-K",
                    "filing_date": "2024-11-01",
                    "report_date": "2024-09-28",
                    "actionable_session_date": "2024-11-01",
                    "section": "Item 1A. Risk Factors",
                    "text": "Supply chain concentration and foreign exchange headwinds affect margins.",
                },
                {
                    "ticker": "AAPL",
                    "accession_number": "0000320193-25-000045",
                    "form_type": "10-Q",
                    "filing_date": "2025-05-02",
                    "report_date": "2025-03-29",
                    "actionable_session_date": "2025-05-02",
                    "section": "Item 1A. Risk Factors",
                    "text": "Regulatory antitrust investigations may result in significant fines.",
                },
            ]
        )
        chunks = chunk_filings_df(synthetic_filings)
        return tmpdir, db_dir, chunks

    def test_health_and_copilot_endpoints(self) -> None:
        tmpdir, db_dir, chunks = self._run_with_temp_copilot()
        try:
            with patch("backend_api.main.LocalBGEEmbedder", _MockEmbedder), patch(
                "backend_api.main.DEFAULT_QDRANT_PATH", db_dir
            ):
                with TestClient(app) as client:
                    app.state.copilot.vector_store.upsert_chunks(chunks)

                    health = client.get("/api/health")
                    self.assertEqual(health.status_code, 200)
                    h_body = health.json()
                    self.assertEqual(h_body["status"], "ok")
                    self.assertEqual(h_body["tier2_cutoff_date"], "2025-08-10")
                    self.assertEqual(h_body["qdrant_points"], len(chunks))

                    # Valid point-in-time query
                    ask_ok = client.post(
                        "/api/copilot/ask",
                        json={
                            "query": "What supply chain risks are disclosed?",
                            "as_of_date": "2024-11-15",
                            "ticker": "AAPL",
                            "top_k": 3,
                        },
                    )
                    self.assertEqual(ask_ok.status_code, 200)
                    ask_data = ask_ok.json()
                    self.assertEqual(ask_data["num_citations"], 1)
                    self.assertEqual(ask_data["citations"][0]["actionable_session_date"], "2024-11-01")
                    self.assertIn("Supply chain", ask_data["answer"])

                    # Tier 3 date (> 2025-08-10) must be rejected with HTTP 422
                    ask_blocked = client.post(
                        "/api/copilot/ask",
                        json={
                            "query": "Future risks",
                            "as_of_date": "2025-08-11",
                            "ticker": "AAPL",
                            "top_k": 3,
                        },
                    )
                    self.assertEqual(ask_blocked.status_code, 422)
        finally:
            tmpdir.cleanup()

    def test_predict_endpoint_mocked_live_and_historical(self) -> None:
        tmpdir, db_dir, _ = self._run_with_temp_copilot()
        try:
            with patch("backend_api.main.LocalBGEEmbedder", _MockEmbedder), patch(
                "backend_api.main.DEFAULT_QDRANT_PATH", db_dir
            ):
                with TestClient(app) as client:
                    # 1. Mocked live yfinance prediction
                    with patch("yfinance.download", return_value=_make_mock_live_df()):
                        live_resp = client.post(
                            "/api/predict",
                            json={"ticker": "TSLA", "horizon_days": 5, "use_live_data": True},
                        )
                    self.assertEqual(live_resp.status_code, 200)
                    live_data = live_resp.json()
                    self.assertEqual(live_data["ticker"], "TSLA")
                    self.assertIn(live_data["direction"], ("UP", "DOWN"))
                    self.assertGreater(live_data["as_of_date"], "2025-08-10")
                    self.assertGreater(len(live_data["price_series"]), 20)

                    # 2. Offline Tier 1-2 historical back-check
                    hist_resp = client.post(
                        "/api/predict",
                        json={
                            "ticker": "AAPL",
                            "horizon_days": 5,
                            "use_live_data": False,
                            "as_of_date": "2025-05-01",
                        },
                    )
                    self.assertEqual(hist_resp.status_code, 200)
                    hist_data = hist_resp.json()
                    self.assertEqual(hist_data["as_of_date"], "2025-05-01")
                    self.assertIn(hist_data["actual_direction"], ("UP", "DOWN"))

                    # 3. Invalid horizon -> HTTP 400
                    bad_resp = client.post(
                        "/api/predict",
                        json={"ticker": "AAPL", "horizon_days": 99, "use_live_data": False},
                    )
                    self.assertEqual(bad_resp.status_code, 400)
        finally:
            tmpdir.cleanup()

    def test_factors_and_research_endpoints(self) -> None:
        tmpdir, db_dir, _ = self._run_with_temp_copilot()
        try:
            with patch("backend_api.main.LocalBGEEmbedder", _MockEmbedder), patch(
                "backend_api.main.DEFAULT_QDRANT_PATH", db_dir
            ):
                with TestClient(app) as client:
                    fac_resp = client.get("/api/factors/AAPL")
                    self.assertEqual(fac_resp.status_code, 200)
                    fac_data = fac_resp.json()
                    self.assertEqual(fac_data["ticker"], "AAPL")
                    self.assertGreater(fac_data["active_sessions"], 0)
                    self.assertLessEqual(fac_data["date_range"]["end"], "2025-08-10")
                    self.assertGreater(len(fac_data["transitions"]), 0)

                    fac_404 = client.get("/api/factors/UNKNOWN")
                    self.assertEqual(fac_404.status_code, 404)

                    res_default = client.get("/api/research/summary")
                    self.assertEqual(res_default.status_code, 200)
                    r1 = res_default.json()
                    self.assertFalse(r1["holdout_included"])
                    self.assertIsNone(r1["phase2_holdout"])
                    self.assertIn("full_walk_forward_window", r1["phase1_baseline"])

                    res_holdout = client.get("/api/research/summary?include_holdout=true")
                    self.assertEqual(res_holdout.status_code, 200)
                    r2 = res_holdout.json()
                    self.assertTrue(r2["holdout_included"])
                    self.assertIsNotNone(r2["phase2_holdout"])
        finally:
            tmpdir.cleanup()


if __name__ == "__main__":
    unittest.main()
