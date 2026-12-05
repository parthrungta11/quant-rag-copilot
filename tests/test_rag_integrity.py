"""Offline unit tests for SEC EDGAR ingestion, section chunking, and Qdrant retrieval.

All tests run strictly offline using synthetic HTML, deterministic mock embeddings,
and temporary local directories (zero network calls, zero model downloads).
"""

from __future__ import annotations

import hashlib
import math
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data_ingestion.sec_loader import align_filing_to_session, parse_filing_html
from src.rag.vector_store import (
    FilingVectorStore,
    chunk_filings_df,
    chunk_section_text,
)


class DeterministicMockEmbedder:
    """Offline deterministic 384-dim bag-of-words hash embedder for unit tests."""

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


class TestSECLoaderAndAlignment(unittest.TestCase):
    """Test SEC HTML cleaning, section splitting, and strict market-session alignment."""

    def test_parse_filing_html_extracts_sections(self) -> None:
        """HTML parser strips scripts, styles, tables, hidden XBRL, entities, and splits items."""
        synthetic_html = """
        <html>
          <head>
            <style>.hidden { color: red; }</style>
            <script>var secretTracker = 123;</script>
          </head>
          <body>
            <ix:hidden><div style="display: none">HIDDEN_XBRL_TEXT</div></ix:hidden>
            <div style="display:none">HIDDEN_STYLE_TEXT</div>
            <p>Table of Contents</p>
            <p>Item 1A. Risk Factors ... 4</p>
            <p>Item 7. MD&amp;A ... 12</p>

            <h2>Item 1A. Risk Factors</h2>
            <p>Supply chain disruptions &amp; component shortages may reduce gross margins.</p>
            <table>
              <tr><th>Year</th><th>Revenue</th></tr>
              <tr><td>2024</td><td>$391,035</td></tr>
            </table>

            <h2>Item 7. Management's Discussion and Analysis</h2>
            <p>Services revenue expanded steadily while hardware margins remained resilient.</p>
          </body>
        </html>
        """
        sections = parse_filing_html(synthetic_html, form_type="10-K")
        section_map = {s["section"]: s["text"] for s in sections}

        self.assertIn("Item 1A. Risk Factors", section_map)
        self.assertIn("Item 7. MD&A", section_map)

        risk_text = section_map["Item 1A. Risk Factors"]
        mda_text = section_map["Item 7. MD&A"]

        self.assertIn("Supply chain disruptions & component shortages", risk_text)
        self.assertIn("Services revenue expanded steadily", mda_text)

        # Stripped artifacts must not leak into any section text
        combined = "\n".join(section_map.values())
        self.assertNotIn("secretTracker", combined)
        self.assertNotIn(".hidden", combined)
        self.assertNotIn("HIDDEN_XBRL_TEXT", combined)
        self.assertNotIn("HIDDEN_STYLE_TEXT", combined)
        self.assertNotIn("391,035", combined)
        self.assertNotIn("&amp;", combined)

    def test_align_filing_to_session_no_lookahead(self) -> None:
        """Alignment enforces 16:00 ET cutoff, weekends, and market holidays."""
        # May 2024 calendar including Memorial Day holiday (2024-05-27 Monday)
        raw_days = pd.bdate_range("2024-05-20", "2024-05-31")
        trading_dates = raw_days[raw_days != pd.Timestamp("2024-05-27")]

        # 1. Pre-market 08:30 ET on trading day (Tue 2024-05-21) -> same day
        aligned_pre = align_filing_to_session(
            "2024-05-21T08:30:00-04:00", "2024-05-21", trading_dates
        )
        self.assertEqual(aligned_pre, pd.Timestamp("2024-05-21"))

        # 2. Post-close 16:05 ET on trading day (Tue 2024-05-21) -> next trading day (Wed 2024-05-22)
        aligned_post = align_filing_to_session(
            "2024-05-21T16:05:00-04:00", "2024-05-21", trading_dates
        )
        self.assertEqual(aligned_post, pd.Timestamp("2024-05-22"))

        # 3. Exactly 16:00 ET on Thu 2024-05-23 -> next trading day (Fri 2024-05-24)
        aligned_close = align_filing_to_session(
            "2024-05-23T16:00:00-04:00", "2024-05-23", trading_dates
        )
        self.assertEqual(aligned_close, pd.Timestamp("2024-05-24"))

        # 4. Friday evening (2024-05-24 18:15 ET) before Memorial Day -> Tuesday 2024-05-28
        aligned_holiday = align_filing_to_session(
            "2024-05-24T18:15:00-04:00", "2024-05-24", trading_dates
        )
        self.assertEqual(aligned_holiday, pd.Timestamp("2024-05-28"))

        # 5. Saturday filing -> Tuesday 2024-05-28 (skipping Sunday & Memorial Day)
        aligned_weekend = align_filing_to_session(
            "2024-05-25T11:00:00-04:00", "2024-05-25", trading_dates
        )
        self.assertEqual(aligned_weekend, pd.Timestamp("2024-05-28"))


class TestChunkerAndQdrantStore(unittest.TestCase):
    """Test deterministic chunking, overlap, temporal filtering, and idempotent upserts."""

    def test_chunker_determinism_and_overlap(self) -> None:
        """Chunker produces deterministic chunk_ids and preserves word overlap across chunks."""
        sentences = [
            f"Sentence number {i} discusses quarterly gross margin drivers and supply chain resilience in detail."
            for i in range(1, 26)
        ]
        long_text = " ".join(sentences)

        chunks_a = chunk_section_text(long_text, chunk_words=100, overlap_words=25)
        chunks_b = chunk_section_text(long_text, chunk_words=100, overlap_words=25)
        self.assertEqual(chunks_a, chunks_b)
        self.assertGreater(len(chunks_a), 2)

        # Adjacent chunks must share overlapping trailing/leading words
        tail_words = chunks_a[0].split()[-15:]
        self.assertTrue(any(w in chunks_a[1].split()[:30] for w in tail_words))

        df = pd.DataFrame(
            [
                {
                    "ticker": "AAPL",
                    "accession_number": "0000320193-24-000123",
                    "form_type": "10-K",
                    "filing_date": "2024-11-01",
                    "report_date": "2024-09-28",
                    "actionable_session_date": "2024-11-01",
                    "section": "Item 1A. Risk Factors",
                    "text": long_text,
                }
            ]
        )
        meta_a = chunk_filings_df(df, chunk_words=100, overlap_words=25)
        meta_b = chunk_filings_df(df, chunk_words=100, overlap_words=25)
        self.assertEqual([c["chunk_id"] for c in meta_a], [c["chunk_id"] for c in meta_b])
        self.assertEqual(meta_a[0]["chunk_index"], 0)
        self.assertEqual(meta_a[0]["actionable_session_date"], "2024-11-01")

    def _make_synthetic_chunks(self) -> list[dict]:
        df = pd.DataFrame(
            [
                {
                    "ticker": "AAPL",
                    "accession_number": "0000320193-23-000001",
                    "form_type": "10-Q",
                    "filing_date": "2023-05-01",
                    "report_date": "2023-04-01",
                    "actionable_session_date": "2023-05-01",
                    "section": "Item 2. MD&A",
                    "text": "Gross margin improved due to cost savings and favorable product mix.",
                },
                {
                    "ticker": "AAPL",
                    "accession_number": "0000320193-24-000002",
                    "form_type": "10-Q",
                    "filing_date": "2024-02-01",
                    "report_date": "2023-12-30",
                    "actionable_session_date": "2024-02-01",
                    "section": "Item 1A. Risk Factors",
                    "text": "Supply chain concentration and gross margin risks remain elevated.",
                },
                {
                    "ticker": "AAPL",
                    "accession_number": "0000320193-25-000003",
                    "form_type": "10-Q",
                    "filing_date": "2025-01-15",
                    "report_date": "2024-12-28",
                    "actionable_session_date": "2025-01-15",
                    "section": "Item 1A. Risk Factors",
                    "text": "Future 2025 supply chain and gross margin risk disclosure.",
                },
            ]
        )
        return chunk_filings_df(df)

    def test_qdrant_temporal_filter_blocks_future_filings(self) -> None:
        """Querying as_of_date=2024-06-01 returns only <= 2024-06-01 filings and blocks 2025."""
        chunks = self._make_synthetic_chunks()
        embedder = DeterministicMockEmbedder()

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "qdrant_test"
            with FilingVectorStore(db_path=db_path, embedder=embedder) as store:
                store.upsert_chunks(chunks)
                hits = store.search(
                    "supply chain gross margin risks",
                    as_of_date="2024-06-01",
                    ticker="AAPL",
                    top_k=5,
                )

        hit_dates = {h["actionable_session_date"] for h in hits}
        self.assertEqual(hit_dates, {"2023-05-01", "2024-02-01"})
        self.assertNotIn("2025-01-15", hit_dates)
        for h in hits:
            self.assertLessEqual(h["actionable_session_date"], "2024-06-01")
            self.assertNotIn("Future 2025", h["text"])

    def test_qdrant_upsert_idempotency(self) -> None:
        """Upserting the exact same chunks twice keeps point count unchanged."""
        chunks = self._make_synthetic_chunks()
        embedder = DeterministicMockEmbedder()

        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "qdrant_idempotent"
            with FilingVectorStore(db_path=db_path, embedder=embedder) as store:
                store.upsert_chunks(chunks)
                count_first = store.count()
                store.upsert_chunks(chunks)
                count_second = store.count()

        self.assertEqual(count_first, len(chunks))
        self.assertEqual(count_second, count_first)

    def test_qdrant_lock_falls_back_to_in_memory(self) -> None:
        """When local Qdrant storage is locked, FilingVectorStore falls back to :memory:."""
        from unittest.mock import patch
        from qdrant_client import QdrantClient
        from src.rag.vector_store import FilingVectorStore

        embedder = DeterministicMockEmbedder()
        real_qdrant_client = QdrantClient

        def fake_qdrant_client(*args, **kwargs):
            if "path" in kwargs:
                raise RuntimeError(
                    "Storage folder data/qdrant_db is already accessed by another instance of Qdrant client."
                )
            return real_qdrant_client(*args, **kwargs)

        with tempfile.TemporaryDirectory() as tmpdir:
            with patch("src.rag.vector_store.QdrantClient", side_effect=fake_qdrant_client), patch(
                "src.rag.vector_store.DEFAULT_SEC_FILINGS_DIR", Path(tmpdir)
            ):
                # Write minimal synthetic AAPL_filings.parquet into tmpdir
                pd.DataFrame(
                    [
                        {
                            "ticker": "AAPL",
                            "accession_number": "0000320193-24-000099",
                            "form_type": "10-K",
                            "filing_date": "2024-11-01",
                            "report_date": "2024-09-28",
                            "actionable_session_date": "2024-11-01",
                            "section": "Item 1A. Risk Factors",
                            "text": "Supply chain concentration and gross margin risks.",
                        }
                    ]
                ).to_parquet(Path(tmpdir) / "AAPL_filings.parquet", index=False)

                with FilingVectorStore(db_path=Path(tmpdir) / "locked_db", embedder=embedder) as store:
                    self.assertTrue(store.is_in_memory_fallback)
                    self.assertEqual(store.count(), 1)
                    hits = store.search("supply chain", as_of_date="2024-11-15", ticker="AAPL", top_k=3)
                    self.assertEqual(len(hits), 1)


if __name__ == "__main__":
    unittest.main()
