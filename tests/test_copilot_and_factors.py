"""Offline unit tests for QuantFilingCopilot (Stage 3) and filing factor extraction (Stage 4).

Uses synthetic filings/chunks, deterministic mock embeddings, and temporary
local directories with zero network calls or model downloads.
"""

from __future__ import annotations

import hashlib
import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.features.filing_factors import FACTOR_COLUMNS, build_session_filing_factors
from src.rag.copilot import QuantFilingCopilot
from src.rag.vector_store import FilingVectorStore, chunk_filings_df


class _MockEmbedder:
    """Deterministic offline 384-dim bag-of-words hash embedder."""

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


def _sample_filings_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ticker": "AAPL",
                "accession_number": "0000320193-24-000101",
                "form_type": "10-K",
                "filing_date": "2024-11-01",
                "report_date": "2024-09-28",
                "actionable_session_date": "2024-11-01",
                "section": "Item 1A. Risk Factors",
                "text": (
                    "Supply chain disruption and component shortage risks could impact gross margin "
                    "and foreign exchange headwinds."
                ),
            },
            {
                "ticker": "AAPL",
                "accession_number": "0000320193-25-000202",
                "form_type": "10-Q",
                "filing_date": "2025-01-31",
                "report_date": "2024-12-28",
                "actionable_session_date": "2025-01-31",
                "section": "Item 1A. Risk Factors",
                "text": (
                    "Future 2025 antitrust litigation and regulatory investigation fines could "
                    "affect operating results."
                ),
            },
        ]
    )


class TestQuantFilingCopilot(unittest.TestCase):
    """Test temporal Q&A filtering, citation formatting, and custom synthesizer hook."""

    def test_copilot_respects_as_of_date_and_formats_citations(self) -> None:
        """Copilot excludes future filings and formats inline citations with form, date, section."""
        chunks = chunk_filings_df(_sample_filings_df())
        embedder = _MockEmbedder()

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "qdrant_copilot"
            with FilingVectorStore(db_path=db_path, embedder=embedder) as store:
                store.upsert_chunks(chunks)
                copilot = QuantFilingCopilot(vector_store=store)
                resp = copilot.ask(
                    query="supply chain and antitrust risks",
                    as_of_date="2024-11-15",
                    ticker="AAPL",
                    top_k=5,
                )

        self.assertEqual(resp["as_of_date"], "2024-11-15")
        self.assertEqual(resp["ticker"], "AAPL")
        self.assertEqual(resp["num_citations"], 1)
        cit = resp["citations"][0]
        self.assertEqual(cit["form_type"], "10-K")
        self.assertEqual(cit["filing_date"], "2024-11-01")
        self.assertEqual(cit["actionable_session_date"], "2024-11-01")
        self.assertEqual(cit["section"], "Item 1A. Risk Factors")
        self.assertIn("[10-K | 2024-11-01 | Item 1A. Risk Factors]", resp["answer"])
        self.assertNotIn("Future 2025", resp["answer"])

    def test_copilot_custom_synthesizer_hook(self) -> None:
        """Custom LLM synthesizer hook receives only filtered citations <= as_of_date."""
        chunks = chunk_filings_df(_sample_filings_df())
        embedder = _MockEmbedder()
        captured: dict = {}

        def mock_llm_synthesizer(query: str, citations: list[dict]) -> str:
            captured["query"] = query
            captured["citations"] = citations
            return f"SYNTH({len(citations)}): " + "; ".join(c["filing_date"] for c in citations)

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "qdrant_hook"
            with FilingVectorStore(db_path=db_path, embedder=embedder) as store:
                store.upsert_chunks(chunks)
                copilot = QuantFilingCopilot(vector_store=store)
                resp = copilot.ask(
                    query="What are the risks?",
                    as_of_date="2024-12-01",
                    ticker="AAPL",
                    synthesizer=mock_llm_synthesizer,
                )

        self.assertEqual(resp["answer"], "SYNTH(1): 2024-11-01")
        self.assertEqual(len(captured["citations"]), 1)
        self.assertTrue(
            all(c["actionable_session_date"] <= "2024-12-01" for c in captured["citations"])
        )


class TestFilingFactorExtractor(unittest.TestCase):
    """Test point-in-time session alignment and Item 1A risk drift calculation."""

    def test_filing_factors_strict_no_lookahead(self) -> None:
        """Sessions before 2024-11-01 must stay inactive with 0.0 factors; active from 2024-11-01."""
        filings_df = pd.DataFrame(
            [
                {
                    "ticker": "AAPL",
                    "accession_number": "0000320193-24-000101",
                    "form_type": "10-K",
                    "filing_date": "2024-11-01",
                    "report_date": "2024-09-28",
                    "actionable_session_date": "2024-11-01",
                    "section": "Item 1A. Risk Factors",
                    "text": (
                        "Supply chain disruption component shortage and gross margin compression "
                        "foreign exchange headwinds."
                    ),
                },
                {
                    "ticker": "AAPL",
                    "accession_number": "0000320193-24-000999",
                    "form_type": "8-K",
                    "filing_date": "2024-11-06",
                    "report_date": "2024-11-06",
                    "actionable_session_date": "2024-11-07",
                    "section": "Item 8.01. Other Events",
                    "text": "Antitrust litigation regulatory investigation fines compliance proceedings.",
                },
            ]
        )
        chunks_df = pd.DataFrame(chunk_filings_df(filings_df))
        trading_dates = pd.bdate_range("2024-10-29", "2024-11-08")
        embedder = _MockEmbedder()

        factors = build_session_filing_factors(
            filings_df,
            chunks_df,
            embedder,
            trading_dates,
        )

        # Pre-filing sessions: 2024-10-29, 2024-10-30, 2024-10-31 -> strictly inactive and 0.0
        pre = factors.loc["2024-10-29":"2024-10-31"]
        self.assertTrue((pre["rag_filing_active"] == 0).all())
        self.assertTrue((pre["rag_days_since_filing"] == 0).all())
        for col in FACTOR_COLUMNS:
            self.assertTrue((pre[col] == 0.0).all(), f"Expected 0.0 in {col} prior to filing")

        # Actionable date 2024-11-01 onward until 2024-11-06 -> 10-K active
        nov1 = factors.loc[pd.Timestamp("2024-11-01")]
        self.assertEqual(nov1["rag_filing_active"], 1)
        self.assertEqual(nov1["rag_days_since_filing"], 0)
        self.assertEqual(nov1["active_accession_number"], "0000320193-24-000101")
        self.assertGreater(nov1["rag_supply_chain_risk"], 0.0)

        nov6 = factors.loc[pd.Timestamp("2024-11-06")]
        self.assertEqual(nov6["active_accession_number"], "0000320193-24-000101")
        self.assertEqual(nov6["rag_days_since_filing"], 3)

        # 2024-11-07 onward -> switches to 8-K
        nov7 = factors.loc[pd.Timestamp("2024-11-07")]
        self.assertEqual(nov7["active_accession_number"], "0000320193-24-000999")
        self.assertEqual(nov7["rag_days_since_filing"], 0)
        self.assertGreater(nov7["rag_regulatory_risk"], nov6["rag_regulatory_risk"])

    def test_risk_drift_computation(self) -> None:
        """Identical Item 1A text produces 0.0 drift; altered text produces positive drift > 0."""
        base_risk = (
            "Supply chain concentration manufacturing vendor risk and component shortages "
            "affect product availability."
        )
        altered_risk = (
            "Antitrust litigation regulatory investigation fines cybersecurity breach "
            "and macroeconomic demand weakness."
        )
        filings_df = pd.DataFrame(
            [
                {
                    "ticker": "AAPL",
                    "accession_number": "0000320193-22-000001",
                    "form_type": "10-K",
                    "filing_date": "2022-10-28",
                    "report_date": "2022-09-24",
                    "actionable_session_date": "2022-10-28",
                    "section": "Item 1A. Risk Factors",
                    "text": base_risk,
                },
                {
                    "ticker": "AAPL",
                    "accession_number": "0000320193-23-000002",
                    "form_type": "10-K",
                    "filing_date": "2023-11-03",
                    "report_date": "2023-09-30",
                    "actionable_session_date": "2023-11-03",
                    "section": "Item 1A. Risk Factors",
                    "text": base_risk,
                },
                {
                    "ticker": "AAPL",
                    "accession_number": "0000320193-24-000003",
                    "form_type": "10-K",
                    "filing_date": "2024-11-01",
                    "report_date": "2024-09-28",
                    "actionable_session_date": "2024-11-01",
                    "section": "Item 1A. Risk Factors",
                    "text": altered_risk,
                },
            ]
        )
        chunks_df = pd.DataFrame(chunk_filings_df(filings_df))
        trading_dates = pd.DatetimeIndex(["2022-10-28", "2023-11-03", "2024-11-01"])
        factors = build_session_filing_factors(
            filings_df,
            chunks_df,
            _MockEmbedder(),
            trading_dates,
        )

        # First 10-K: no prior 10-K -> drift 0.0, rag_has_prior_filing == 0
        row_2022 = factors.loc[pd.Timestamp("2022-10-28")]
        self.assertEqual(row_2022["rag_has_prior_filing"], 0)
        self.assertEqual(row_2022["rag_risk_drift"], 0.0)

        # Second 10-K with identical Item 1A -> rag_has_prior_filing == 1, drift == 0.0
        row_2023 = factors.loc[pd.Timestamp("2023-11-03")]
        self.assertEqual(row_2023["rag_has_prior_filing"], 1)
        self.assertAlmostEqual(row_2023["rag_risk_drift"], 0.0, places=10)

        # Third 10-K with altered Item 1A -> positive drift > 0
        row_2024 = factors.loc[pd.Timestamp("2024-11-01")]
        self.assertEqual(row_2024["rag_has_prior_filing"], 1)
        self.assertGreater(row_2024["rag_risk_drift"], 0.0)


if __name__ == "__main__":
    unittest.main()
