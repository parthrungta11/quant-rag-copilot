"""Temporal point-in-time SEC filing Q&A copilot with strict citation provenance.

Wraps ``FilingVectorStore`` to guarantee that retrieved evidence respects
``actionable_session_date <= as_of_date``, producing deterministic extractive
syntheses (or delegating to an optional custom LLM synthesizer hook).
"""

from __future__ import annotations

import argparse
import logging
import re
from pathlib import Path
from typing import Any, Callable

from src.rag.vector_store import (
    DEFAULT_QDRANT_PATH,
    EmbedderProtocol,
    FilingVectorStore,
)

logger = logging.getLogger("rag.copilot")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"'“])")


def _build_excerpt(text: str, max_chars: int = 320) -> str:
    """Trim chunk text cleanly to a readable excerpt on a word boundary."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return f"{clipped}..."


def _extract_key_sentences(text: str, query: str, max_sentences: int = 2) -> str:
    """Select the most query-relevant sentences from a chunk deterministically."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if len(s.strip()) > 20]
    if not sentences:
        return _build_excerpt(cleaned, max_chars=300)

    query_terms = {
        tok.strip(".,;:!?()[]{}\"'").lower()
        for tok in query.split()
        if len(tok.strip(".,;:!?()[]{}\"'")) > 2
    }

    scored: list[tuple[int, int, str]] = []
    for idx, sent in enumerate(sentences):
        sent_lower = sent.lower()
        overlap = sum(1 for term in query_terms if term in sent_lower)
        scored.append((overlap, -idx, sent))

    scored.sort(reverse=True)
    chosen_indices = sorted(
        sentences.index(item[2]) for item in scored[:max_sentences]
    )
    selected = " ".join(sentences[i] for i in chosen_indices)
    return _build_excerpt(selected, max_chars=360)


def _default_extractive_synthesizer(
    query: str,
    citations: list[dict[str, Any]],
) -> str:
    """Synthesize a deterministic extractive answer grouped by filing and section."""
    if not citations:
        return f"No actionable SEC filing disclosures found for query: '{query}'."

    groups: list[tuple[tuple[str, str, str], list[dict[str, Any]]]] = []
    group_map: dict[tuple[str, str, str], list[dict[str, Any]]] = {}

    for cit in citations:
        key = (
            str(cit["form_type"]),
            str(cit["filing_date"]),
            str(cit["section"]),
        )
        if key not in group_map:
            group_map[key] = []
            groups.append((key, group_map[key]))
        group_map[key].append(cit)

    lines = [f"Key SEC filing findings for \"{query}\" (point-in-time verified):"]
    for (form_type, filing_date, section), items in groups:
        tag = f"[{form_type} | {filing_date} | {section}]"
        combined_text = " ".join(str(it["excerpt"]).rstrip(".") for it in items)
        summary = _extract_key_sentences(combined_text, query, max_sentences=2)
        lines.append(f"- {tag} {summary}")

    return "\n".join(lines)


class QuantFilingCopilot:
    """Point-in-time SEC filing Q&A copilot backed by FilingVectorStore."""

    def __init__(
        self,
        vector_store: FilingVectorStore | None = None,
        *,
        db_path: Path | str = DEFAULT_QDRANT_PATH,
        embedder: EmbedderProtocol | None = None,
        synthesizer: Callable[[str, list[dict[str, Any]]], str] | None = None,
    ) -> None:
        if vector_store is not None:
            self.vector_store = vector_store
            self._owns_store = False
        else:
            self.vector_store = FilingVectorStore(db_path=db_path, embedder=embedder)
            self._owns_store = True
        self.synthesizer = synthesizer

    def close(self) -> None:
        """Close owned vector store client handle."""
        if self._owns_store:
            self.vector_store.close()

    def __enter__(self) -> QuantFilingCopilot:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def ask(
        self,
        query: str,
        as_of_date: str,
        ticker: str | None = None,
        form_types: list[str] | None = None,
        top_k: int = 5,
        synthesizer: Callable[[str, list[dict[str, Any]]], str] | None = None,
    ) -> dict[str, Any]:
        """Answer a financial research query strictly using filings actionable <= as_of_date."""
        hits = self.vector_store.search(
            query=query,
            as_of_date=as_of_date,
            ticker=ticker,
            form_types=form_types,
            top_k=top_k,
        )

        citations: list[dict[str, Any]] = []
        for rank, hit in enumerate(hits, start=1):
            citations.append(
                {
                    "rank": rank,
                    "ticker": hit.get("ticker", ticker),
                    "form_type": hit["form_type"],
                    "filing_date": hit["filing_date"],
                    "actionable_session_date": hit["actionable_session_date"],
                    "section": hit["section"],
                    "score": float(hit["score"]),
                    "excerpt": _build_excerpt(str(hit["text"])),
                }
            )

        active_synthesizer = synthesizer or self.synthesizer or _default_extractive_synthesizer
        answer = active_synthesizer(query, citations)

        return {
            "query": query,
            "as_of_date": str(as_of_date)[:10],
            "ticker": ticker.upper() if ticker else None,
            "num_citations": len(citations),
            "citations": citations,
            "answer": answer,
        }


def _format_cli_output(response: dict[str, Any]) -> str:
    """Format copilot answer and numbered citation table for terminal stdout."""
    lines = [
        "=" * 88,
        f"Quant Filing Copilot | Ticker: {response['ticker'] or 'ALL'} | As-Of: {response['as_of_date']}",
        "=" * 88,
        "",
        response["answer"],
        "",
        f"Citations ({response['num_citations']}):",
        "-" * 88,
        f"{'#':<3} {'Form':<6} {'Filed':<11} {'Actionable':<11} {'Score':<7} {'Section'}",
        "-" * 88,
    ]
    for c in response["citations"]:
        lines.append(
            f"{c['rank']:<3} {c['form_type']:<6} {c['filing_date']:<11} "
            f"{c['actionable_session_date']:<11} {c['score']:<7.4f} {c['section']}"
        )
        lines.append(f"    Excerpt: {c['excerpt']}")
    lines.append("=" * 88)
    return "\n".join(lines)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    parser = argparse.ArgumentParser(description="Quant RAG Copilot: Temporal Filing Q&A")
    parser.add_argument("--ticker", type=str, default="AAPL", help="Ticker symbol filter (default: AAPL)")
    parser.add_argument("--as-of", type=str, required=True, help="Point-in-time cutoff date YYYY-MM-DD")
    parser.add_argument("--query", type=str, required=True, help="Research question to ask")
    parser.add_argument("--top-k", type=int, default=5, help="Number of citations to retrieve (default: 5)")
    parser.add_argument("--forms", nargs="+", default=None, help="Optional form type filter (e.g. 10-K 10-Q)")
    args = parser.parse_args()

    with QuantFilingCopilot() as copilot:
        result = copilot.ask(
            query=args.query,
            as_of_date=args.as_of,
            ticker=args.ticker,
            form_types=args.forms,
            top_k=args.top_k,
        )
    print(_format_cli_output(result))


if __name__ == "__main__":
    main()
