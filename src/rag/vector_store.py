"""Section-aware SEC filing chunker, local BGE embedder, and Qdrant vector store.

Provides:
1. Overlapping sentence-preserving section chunking with deterministic SHA-256 IDs.
2. Local HuggingFace BGE-small-en-v1.5 embedder (384-dim, mean pooling, L2 normalized).
3. Persistent embedded Qdrant vector store enforcing mandatory point-in-time
   temporal filtering (``actionable_session_date <= as_of_date``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import logging
import re
import uuid
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
import torch
from qdrant_client import QdrantClient, models
from transformers import AutoModel, AutoTokenizer

logger = logging.getLogger("rag.vector_store")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEC_FILINGS_DIR = PROJECT_ROOT / "data" / "raw" / "sec_filings"
DEFAULT_QDRANT_PATH = PROJECT_ROOT / "data" / "qdrant_db"
DEFAULT_COLLECTION_NAME = "sec_filings"
DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_VECTOR_SIZE = 384

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'“])")


class EmbedderProtocol(Protocol):
    """Minimal embedding interface supporting dependency injection in tests."""

    vector_size: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


class LocalBGEEmbedder:
    """Lightweight mean-pooled HuggingFace embedder using BAAI/bge-small-en-v1.5."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        device: str | None = None,
        batch_size: int = 32,
        max_length: int = 512,
    ) -> None:
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size
        self.max_length = max_length
        self.vector_size = DEFAULT_VECTOR_SIZE
        self._tokenizer: Any = None
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._tokenizer is not None and self._model is not None:
            return
        logger.info("Loading local embedding model %s on %s...", self.model_name, self.device)
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name)
        except OSError:
            logger.info("Falling back to local_files_only=True for %s.", self.model_name)
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
            self._model = AutoModel.from_pretrained(self.model_name, local_files_only=True)
        self._model.to(self.device)
        self._model.eval()
        hidden_size = getattr(self._model.config, "hidden_size", DEFAULT_VECTOR_SIZE)
        self.vector_size = int(hidden_size)

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        self._ensure_loaded()
        vectors: list[list[float]] = []

        with torch.no_grad():
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                encoded = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {k: v.to(self.device) for k, v in encoded.items()}
                outputs = self._model(**encoded)
                mask = encoded["attention_mask"].unsqueeze(-1).expand(outputs.last_hidden_state.size()).float()
                summed = torch.sum(outputs.last_hidden_state * mask, dim=1)
                counts = torch.clamp(mask.sum(dim=1), min=1e-9)
                pooled = summed / counts
                normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.extend(normalized.cpu().tolist())

        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunk texts into L2-normalized vectors."""
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query into an L2-normalized vector."""
        vecs = self._encode([text])
        return vecs[0] if vecs else [0.0] * self.vector_size


def _split_sentences(text: str) -> list[str]:
    """Split normalized section text into sentence units while keeping paragraph breaks."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.split(cleaned) if p.strip()]
    return parts if parts else [cleaned]


def _word_count(text: str) -> int:
    return len(text.split())


def compute_chunk_id(
    ticker: str,
    accession_number: str,
    section: str,
    chunk_index: int,
) -> str:
    """Compute deterministic SHA-256 identifier for a filing section chunk."""
    raw = f"{ticker.upper()}|{accession_number}|{section}|{chunk_index}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def chunk_section_text(
    text: str,
    *,
    chunk_words: int = 450,
    overlap_words: int = 75,
) -> list[str]:
    """Split section text into overlapping chunks preserving sentence boundaries."""
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive.")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("overlap_words must be in [0, chunk_words).")

    sentences = _split_sentences(text)
    if not sentences:
        return []

    # Break any oversized single sentence into word slices so chunks respect chunk_words
    units: list[str] = []
    for sent in sentences:
        words = sent.split()
        if len(words) <= chunk_words:
            units.append(sent)
        else:
            step = max(1, chunk_words - overlap_words)
            for idx in range(0, len(words), step):
                slice_text = " ".join(words[idx : idx + chunk_words])
                units.append(slice_text)
                if idx + chunk_words >= len(words):
                    break

    chunks: list[str] = []
    start_idx = 0
    n_units = len(units)

    while start_idx < n_units:
        end_idx = start_idx
        current_words = 0
        while end_idx < n_units:
            unit_words = _word_count(units[end_idx])
            if current_words > 0 and current_words + unit_words > chunk_words:
                break
            current_words += unit_words
            end_idx += 1

        chunks.append(" ".join(units[start_idx:end_idx]))
        if end_idx >= n_units:
            break

        # Carry trailing units up to overlap_words into the next chunk while ensuring progress
        overlap_accum = 0
        next_start = end_idx
        while next_start > start_idx + 1:
            candidate_words = _word_count(units[next_start - 1])
            if overlap_accum + candidate_words > overlap_words and overlap_accum > 0:
                break
            if overlap_accum + candidate_words > overlap_words and next_start == end_idx:
                break
            overlap_accum += candidate_words
            next_start -= 1

        start_idx = max(start_idx + 1, next_start)

    return chunks


def chunk_filings_df(
    filings_df: pd.DataFrame,
    *,
    chunk_words: int = 450,
    overlap_words: int = 75,
) -> list[dict[str, Any]]:
    """Convert parsed SEC filing section records into chunk dicts with metadata."""
    if filings_df.empty:
        return []

    chunks: list[dict[str, Any]] = []
    for _, row in filings_df.iterrows():
        actionable_date = row.get("actionable_session_date")
        if actionable_date is None or pd.isna(actionable_date) or not str(actionable_date).strip():
            logger.warning(
                "Skipping filing %s section '%s' without actionable_session_date.",
                row.get("accession_number"),
                row.get("section"),
            )
            continue

        ticker = str(row["ticker"]).upper()
        accession = str(row["accession_number"])
        section = str(row["section"])
        text_chunks = chunk_section_text(
            str(row["text"]),
            chunk_words=chunk_words,
            overlap_words=overlap_words,
        )

        for idx, chunk_text in enumerate(text_chunks):
            chunk_id = compute_chunk_id(ticker, accession, section, idx)
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "accession_number": accession,
                    "ticker": ticker,
                    "form_type": str(row["form_type"]).upper(),
                    "filing_date": str(row["filing_date"]),
                    "report_date": str(row.get("report_date", "")),
                    "actionable_session_date": str(actionable_date)[:10],
                    "section": section,
                    "chunk_index": idx,
                    "text": chunk_text,
                }
            )

    return chunks


class FilingVectorStore:
    """Persistent local Qdrant vector store with mandatory point-in-time filtering."""

    def __init__(
        self,
        db_path: Path | str = DEFAULT_QDRANT_PATH,
        *,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        embedder: EmbedderProtocol | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self.collection_name = collection_name
        self.embedder: EmbedderProtocol = embedder or LocalBGEEmbedder()

        self.is_in_memory_fallback = False

        if client is not None:
            self.client = client
            self._owns_client = False
            self._ensure_collection()
        else:
            self.db_path.mkdir(parents=True, exist_ok=True)
            try:
                self.client = QdrantClient(path=str(self.db_path))
                self._owns_client = True
                self._ensure_collection()
            except (RuntimeError, BlockingIOError) as exc:
                msg = str(exc).lower()
                if "already accessed by another instance" not in msg and not isinstance(exc, BlockingIOError):
                    raise
                logger.warning(
                    "Local Qdrant storage at %s is locked (%s); falling back to :memory: index.",
                    self.db_path,
                    exc,
                )
                self.client = QdrantClient(":memory:")
                self._owns_client = True
                self.is_in_memory_fallback = True
                self._ensure_collection()
                self._populate_in_memory_fallback()

    def _populate_in_memory_fallback(self) -> None:
        """Populate in-memory fallback collection from AAPL_filings.parquet if present."""
        fallback_parquet = DEFAULT_SEC_FILINGS_DIR / "AAPL_filings.parquet"
        if not fallback_parquet.exists():
            logger.warning("Fallback filings parquet not found at %s.", fallback_parquet)
            return
        filings_df = pd.read_parquet(fallback_parquet)
        chunks = chunk_filings_df(filings_df)
        if chunks:
            upserted = self.upsert_chunks(chunks)
            logger.info("Populated :memory: Qdrant fallback with %d chunks from %s.", upserted, fallback_parquet)

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=models.VectorParams(
                    size=int(self.embedder.vector_size),
                    distance=models.Distance.COSINE,
                ),
            )

    @staticmethod
    def _point_uuid(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_OID, chunk_id))

    def close(self) -> None:
        """Close underlying Qdrant client handle."""
        if self._owns_client and hasattr(self.client, "close"):
            self.client.close()

    def __enter__(self) -> FilingVectorStore:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def count(self) -> int:
        """Return exact number of indexed points in the collection."""
        return int(self.client.count(collection_name=self.collection_name, exact=True).count)

    def upsert_chunks(
        self,
        chunks: list[dict[str, Any]],
        *,
        batch_size: int = 64,
    ) -> int:
        """Embed and idempotently upsert chunks into Qdrant."""
        if not chunks:
            return 0

        texts = [c["text"] for c in chunks]
        vectors = self.embedder.embed_documents(texts)

        points: list[models.PointStruct] = []
        for chunk, vector in zip(chunks, vectors):
            payload = {
                "chunk_id": chunk["chunk_id"],
                "ticker": str(chunk["ticker"]).upper(),
                "form_type": str(chunk["form_type"]).upper(),
                "filing_date": str(chunk["filing_date"]),
                "report_date": str(chunk.get("report_date", "")),
                "actionable_session_date": str(chunk["actionable_session_date"])[:10],
                "section": str(chunk["section"]),
                "chunk_index": int(chunk["chunk_index"]),
                "text": str(chunk["text"]),
            }
            points.append(
                models.PointStruct(
                    id=self._point_uuid(chunk["chunk_id"]),
                    vector=vector,
                    payload=payload,
                )
            )

        for start in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[start : start + batch_size],
            )
        return len(points)

    def search(
        self,
        query: str,
        as_of_date: str,
        *,
        ticker: str | None = None,
        form_types: list[str] | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Query filings strictly respecting actionable_session_date <= as_of_date."""
        if not as_of_date or not str(as_of_date).strip():
            raise ValueError("as_of_date is mandatory for temporal point-in-time retrieval.")
        cutoff_date = dt.date.fromisoformat(str(as_of_date).strip()[:10])

        must_conditions: list[models.Condition] = [
            models.FieldCondition(
                key="actionable_session_date",
                range=models.DatetimeRange(lte=cutoff_date),
            )
        ]
        if ticker:
            must_conditions.append(
                models.FieldCondition(
                    key="ticker",
                    match=models.MatchValue(value=ticker.strip().upper()),
                )
            )
        if form_types:
            must_conditions.append(
                models.FieldCondition(
                    key="form_type",
                    match=models.MatchAny(any=[f.strip().upper() for f in form_types]),
                )
            )

        query_vec = self.embedder.embed_query(query)
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            query_filter=models.Filter(must=must_conditions),
            limit=top_k,
            with_payload=True,
        )

        results: list[dict[str, Any]] = []
        for point in response.points:
            payload = dict(point.payload or {})
            payload["score"] = float(point.score)
            results.append(payload)
        return results


def build_ticker_index(
    ticker: str,
    *,
    filings_dir: Path = DEFAULT_SEC_FILINGS_DIR,
    db_path: Path = DEFAULT_QDRANT_PATH,
    embedder: EmbedderProtocol | None = None,
) -> dict[str, int]:
    """Load parsed SEC filings Parquet for a ticker, chunk, and index into Qdrant."""
    ticker_upper = ticker.strip().upper()
    parquet_path = filings_dir / f"{ticker_upper}_filings.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parsed SEC filings not found: {parquet_path}")

    filings_df = pd.read_parquet(parquet_path)
    chunks = chunk_filings_df(filings_df)
    with FilingVectorStore(db_path=db_path, embedder=embedder) as store:
        upserted = store.upsert_chunks(chunks)
        total_points = store.count()

    n_filings = int(filings_df["accession_number"].nunique()) if not filings_df.empty else 0
    return {
        "filings": n_filings,
        "sections": len(filings_df),
        "chunks_upserted": upserted,
        "total_points": total_points,
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    parser = argparse.ArgumentParser(description="Quant RAG Copilot: SEC Filing Vector Store")
    parser.add_argument("--ticker", type=str, default="AAPL", help="Ticker symbol to index or filter")
    parser.add_argument("--build", action="store_true", help="Build/update Qdrant index from parsed filings Parquet")
    parser.add_argument("--query", type=str, default=None, help="Run a point-in-time search query")
    parser.add_argument("--as-of", type=str, default="2024-11-15", help="As-of date YYYY-MM-DD for search")
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to return")
    args = parser.parse_args()

    if args.build:
        stats = build_ticker_index(args.ticker)
        print(
            f"Indexed {stats['filings']} filings, {stats['sections']} sections, "
            f"{stats['chunks_upserted']} chunks (total Qdrant points: {stats['total_points']})."
        )

    if args.query:
        with FilingVectorStore() as store:
            hits = store.search(
                args.query,
                as_of_date=args.as_of,
                ticker=args.ticker,
                top_k=args.top_k,
            )
        print(f"Found {len(hits)} hit(s) as of {args.as_of}:")
        for idx, hit in enumerate(hits, start=1):
            snippet = hit["text"][:220].replace("\n", " ")
            print(
                f"  [{idx}] score={hit['score']:.4f} | {hit['form_type']} | "
                f"actionable={hit['actionable_session_date']} | {hit['section']} | {snippet}..."
            )


if __name__ == "__main__":
    main()
