"""Leak-free quarterly/annual SEC filing factor extractor and trading-session aligner.

Computes deterministic fundamental risk factors from SEC filing chunks:
1. Semantic cosine similarity (with lexical risk-density fallback) against four
   anchored risk themes:
   - ``rag_supply_chain_risk``
   - ``rag_regulatory_risk``
   - ``rag_margin_liquidity_pressure``
   - ``rag_demand_guidance_uncertainty``
2. ``rag_risk_drift``: cosine distance (``1 - cosine_similarity``) between the
   mean Item 1A Risk Factors embedding (or full filing if Item 1A is absent) of
   the current filing and the immediately preceding filing of the same form type.
3. Strict point-in-time session alignment (``session_date >= actionable_session_date``):
   - Sessions strictly prior to the first filing's ``actionable_session_date`` have
     ``rag_filing_active = 0``, ``rag_days_since_filing = 0``, ``rag_has_prior_filing = 0``,
     and ``0.0`` for all continuous factor columns (zero backward leakage).
   - Once a filing becomes actionable, its factors forward-fill across subsequent
     trading sessions until a newer filing becomes actionable.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data_ingestion.sec_loader import (
    DEFAULT_END_DATE,
    DEFAULT_START_DATE,
    SEC_FILINGS_DIR,
    build_us_trading_calendar,
)
from src.rag.vector_store import (
    EmbedderProtocol,
    LocalBGEEmbedder,
    chunk_filings_df,
)

logger = logging.getLogger("features.filing_factors")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
DEFAULT_OUTPUT_FILE = PROCESSED_DATA_DIR / "filing_factors.parquet"

ANCHOR_QUERIES: dict[str, str] = {
    "rag_supply_chain_risk": (
        "supply chain disruption component shortage manufacturing concentration vendor risk"
    ),
    "rag_regulatory_risk": (
        "antitrust litigation regulatory investigation fines compliance legal proceedings"
    ),
    "rag_margin_liquidity_pressure": (
        "gross margin compression foreign exchange headwinds cost inflation liquidity debt"
    ),
    "rag_demand_guidance_uncertainty": (
        "macroeconomic slowdown consumer demand weakness revenue uncertainty"
    ),
}

FACTOR_COLUMNS: list[str] = list(ANCHOR_QUERIES.keys()) + ["rag_risk_drift"]

_FORM_PRIORITY: dict[str, int] = {"10-K": 3, "10-Q": 2, "8-K": 1}


def _normalize_vec(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return np.zeros_like(vec, dtype=float)
    return (vec / norm).astype(float)


def _lexical_risk_density(texts: list[str], anchor_query: str) -> float:
    """Compute fallback lexical keyword hit density per 1,000 words clipped to [0, 1]."""
    combined = " ".join(texts).lower()
    words = combined.split()
    if not words:
        return 0.0
    terms = {tok.strip().lower() for tok in anchor_query.split() if len(tok.strip()) > 3}
    hits = sum(combined.count(term) for term in terms)
    density = (hits / max(len(words), 1)) * 100.0
    return float(min(1.0, density / 5.0))


def _compute_filing_level_factors(
    filings_df: pd.DataFrame,
    chunks_df: pd.DataFrame,
    embedder: EmbedderProtocol | None,
) -> pd.DataFrame:
    """Compute per-filing factor scores and same-form Item 1A risk drift."""
    if filings_df.empty:
        return pd.DataFrame()

    # Deduplicate filing metadata by accession_number
    meta_cols = [
        c
        for c in [
            "ticker",
            "accession_number",
            "form_type",
            "filing_date",
            "report_date",
            "acceptance_datetime",
            "actionable_session_date",
        ]
        if c in filings_df.columns
    ]
    filing_meta = (
        filings_df[meta_cols]
        .dropna(subset=["actionable_session_date"])
        .drop_duplicates(subset=["accession_number"])
        .copy()
    )
    if filing_meta.empty:
        return pd.DataFrame()

    filing_meta["actionable_session_date"] = filing_meta["actionable_session_date"].astype(str).str[:10]
    filing_meta["_form_priority"] = filing_meta["form_type"].astype(str).str.upper().map(
        lambda f: _FORM_PRIORITY.get(f, 0)
    )
    filing_meta = filing_meta.sort_values(
        by=["actionable_session_date", "filing_date", "_form_priority", "accession_number"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)

    # Embed anchor queries and all chunks once in batch
    anchor_vecs: dict[str, np.ndarray] = {}
    if embedder is not None:
        anchor_names = list(ANCHOR_QUERIES.keys())
        raw_anchor_vecs = embedder.embed_documents([ANCHOR_QUERIES[k] for k in anchor_names])
        for name, vec in zip(anchor_names, raw_anchor_vecs):
            anchor_vecs[name] = _normalize_vec(np.asarray(vec, dtype=float))

    chunk_texts = chunks_df["text"].astype(str).tolist() if not chunks_df.empty else []
    chunk_vecs_matrix = np.empty((0, 0), dtype=float)
    if embedder is not None and chunk_texts:
        raw_chunk_vecs = embedder.embed_documents(chunk_texts)
        chunk_vecs_matrix = np.asarray(raw_chunk_vecs, dtype=float)
        norms = np.linalg.norm(chunk_vecs_matrix, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        chunk_vecs_matrix = chunk_vecs_matrix / norms

    prior_risk_vec_by_form: dict[str, np.ndarray] = {}
    filing_records: list[dict[str, Any]] = []

    for _, f_row in filing_meta.iterrows():
        acc = str(f_row["accession_number"])
        form_type = str(f_row["form_type"]).upper()
        if not chunks_df.empty and "accession_number" in chunks_df.columns:
            sub_mask = (chunks_df["accession_number"].astype(str) == acc).values
        elif not chunks_df.empty:
            sub_mask = (
                (chunks_df["form_type"].astype(str).str.upper() == form_type)
                & (chunks_df["filing_date"].astype(str) == str(f_row["filing_date"]))
                & (chunks_df["actionable_session_date"].astype(str) == str(f_row["actionable_session_date"]))
            ).values
        else:
            sub_mask = np.array([], dtype=bool)
        sub_chunks = chunks_df.loc[sub_mask] if sub_mask.any() else pd.DataFrame()

        if sub_chunks.empty:
            # Fallback to raw parsed section text if no chunks exist
            raw_sec = filings_df[filings_df["accession_number"].astype(str) == acc]
            texts = raw_sec["text"].astype(str).tolist()
            sub_vecs = (
                np.asarray(embedder.embed_documents(texts), dtype=float)
                if (embedder is not None and texts)
                else np.empty((0, 0), dtype=float)
            )
            if sub_vecs.size > 0:
                nrm = np.linalg.norm(sub_vecs, axis=1, keepdims=True)
                sub_vecs = sub_vecs / np.where(nrm > 1e-12, nrm, 1.0)
            risk_texts = raw_sec[
                raw_sec["section"].astype(str).str.contains("Item 1A", case=False, na=False)
            ]["text"].astype(str).tolist()
            risk_vecs = (
                np.asarray(embedder.embed_documents(risk_texts), dtype=float)
                if (embedder is not None and risk_texts)
                else sub_vecs
            )
            if risk_vecs.size > 0:
                nrm_r = np.linalg.norm(risk_vecs, axis=1, keepdims=True)
                risk_vecs = risk_vecs / np.where(nrm_r > 1e-12, nrm_r, 1.0)
        else:
            texts = sub_chunks["text"].astype(str).tolist()
            sub_vecs = chunk_vecs_matrix[sub_mask] if chunk_vecs_matrix.size > 0 else np.empty((0, 0), dtype=float)
            item1a_mask = sub_chunks["section"].astype(str).str.contains("Item 1A", case=False, na=False).values
            risk_vecs = sub_vecs[item1a_mask] if (sub_vecs.size > 0 and item1a_mask.any()) else sub_vecs

        record: dict[str, Any] = {
            "ticker": str(f_row["ticker"]).upper(),
            "accession_number": acc,
            "form_type": form_type,
            "filing_date": str(f_row["filing_date"]),
            "actionable_session_date": str(f_row["actionable_session_date"])[:10],
            "_form_priority": int(f_row["_form_priority"]),
        }

        # 1. Domain anchor similarities (top-3 chunk mean to avoid length dilution)
        for factor_name, anchor_query in ANCHOR_QUERIES.items():
            if sub_vecs.size > 0 and factor_name in anchor_vecs and np.linalg.norm(anchor_vecs[factor_name]) > 1e-12:
                sims = np.dot(sub_vecs, anchor_vecs[factor_name])
                top_k = min(3, len(sims))
                top_sims = np.sort(sims)[-top_k:]
                record[factor_name] = float(np.mean(top_sims))
            else:
                record[factor_name] = _lexical_risk_density(texts, anchor_query)

        # 2. Item 1A Risk Drift vs immediately preceding filing of the same form_type
        if risk_vecs.size > 0:
            mean_risk_vec = _normalize_vec(np.mean(risk_vecs, axis=0))
            if form_type in prior_risk_vec_by_form and np.linalg.norm(mean_risk_vec) > 1e-12:
                cos_sim = float(np.dot(mean_risk_vec, prior_risk_vec_by_form[form_type]))
                cos_sim = float(np.clip(cos_sim, -1.0, 1.0))
                drift = 1.0 - cos_sim
                record["rag_risk_drift"] = 0.0 if abs(drift) < 1e-12 else float(drift)
                record["rag_has_prior_filing"] = 1
            else:
                record["rag_risk_drift"] = 0.0
                record["rag_has_prior_filing"] = 0

            if np.linalg.norm(mean_risk_vec) > 1e-12:
                prior_risk_vec_by_form[form_type] = mean_risk_vec
        else:
            record["rag_risk_drift"] = 0.0
            record["rag_has_prior_filing"] = 0

        filing_records.append(record)

    return pd.DataFrame(filing_records)


def build_session_filing_factors(
    filings_df: pd.DataFrame,
    chunks_df: pd.DataFrame | list[dict[str, Any]],
    embedder: EmbedderProtocol | None,
    trading_dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Align filing-level RAG risk factors onto trading sessions with zero look-ahead bias.

    Pre-filing sessions strictly receive ``rag_filing_active = 0``,
    ``rag_days_since_filing = 0``, ``rag_has_prior_filing = 0``, and ``0.0``
    across all factor scores.
    """
    norm_dates = pd.DatetimeIndex(
        sorted(set(pd.to_datetime(trading_dates).tz_localize(None).normalize())),
        name="Date",
    )
    if len(norm_dates) == 0:
        return pd.DataFrame()

    chunks_frame = (
        chunks_df.copy()
        if isinstance(chunks_df, pd.DataFrame)
        else pd.DataFrame(chunks_df)
    )

    filing_factors = _compute_filing_level_factors(filings_df, chunks_frame, embedder)

    default_ticker = (
        str(filings_df["ticker"].iloc[0]).upper()
        if (not filings_df.empty and "ticker" in filings_df.columns)
        else ""
    )

    # Map each actionable_session_date -> winning filing (periodic forms beat 8-K on same date)
    by_date: dict[pd.Timestamp, dict[str, Any]] = {}
    if not filing_factors.empty:
        max_session = norm_dates[-1]
        for _, row in filing_factors.iterrows():
            act_ts = pd.Timestamp(row["actionable_session_date"])
            if act_ts > max_session:
                continue
            existing = by_date.get(act_ts)
            if existing is None or int(row["_form_priority"]) >= int(existing["_form_priority"]):
                by_date[act_ts] = row.to_dict()

    session_rows: list[dict[str, Any]] = []
    active_filing: dict[str, Any] | None = None
    days_since = 0

    for session_ts in norm_dates:
        if session_ts in by_date:
            active_filing = by_date[session_ts]
            days_since = 0
        elif active_filing is not None:
            days_since += 1

        if active_filing is None:
            session_rows.append(
                {
                    "ticker": default_ticker,
                    "active_accession_number": "",
                    "active_form_type": "",
                    "active_filing_date": "",
                    "active_actionable_date": "",
                    "rag_supply_chain_risk": 0.0,
                    "rag_regulatory_risk": 0.0,
                    "rag_margin_liquidity_pressure": 0.0,
                    "rag_demand_guidance_uncertainty": 0.0,
                    "rag_risk_drift": 0.0,
                    "rag_has_prior_filing": 0,
                    "rag_filing_active": 0,
                    "rag_days_since_filing": 0,
                }
            )
        else:
            session_rows.append(
                {
                    "ticker": active_filing["ticker"],
                    "active_accession_number": active_filing["accession_number"],
                    "active_form_type": active_filing["form_type"],
                    "active_filing_date": active_filing["filing_date"],
                    "active_actionable_date": active_filing["actionable_session_date"],
                    "rag_supply_chain_risk": float(active_filing["rag_supply_chain_risk"]),
                    "rag_regulatory_risk": float(active_filing["rag_regulatory_risk"]),
                    "rag_margin_liquidity_pressure": float(active_filing["rag_margin_liquidity_pressure"]),
                    "rag_demand_guidance_uncertainty": float(active_filing["rag_demand_guidance_uncertainty"]),
                    "rag_risk_drift": float(active_filing["rag_risk_drift"]),
                    "rag_has_prior_filing": int(active_filing["rag_has_prior_filing"]),
                    "rag_filing_active": 1,
                    "rag_days_since_filing": int(days_since),
                }
            )

    return pd.DataFrame(session_rows, index=norm_dates)


def generate_filing_factors_for_ticker(
    ticker: str,
    *,
    start_date: str = DEFAULT_START_DATE,
    end_date: str = DEFAULT_END_DATE,
    filings_dir: Path = SEC_FILINGS_DIR,
    output_path: Path = DEFAULT_OUTPUT_FILE,
    embedder: EmbedderProtocol | None = None,
) -> pd.DataFrame:
    """Load parsed SEC filings for a ticker, compute session factors, and write Parquet."""
    ticker_upper = ticker.strip().upper()
    parquet_path = filings_dir / f"{ticker_upper}_filings.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Parsed SEC filings not found: {parquet_path}")

    filings_df = pd.read_parquet(parquet_path)
    if not filings_df.empty and end_date:
        filings_df = filings_df[
            filings_df["actionable_session_date"].notna()
            & (filings_df["actionable_session_date"].astype(str).str[:10] <= end_date)
        ].copy()

    chunks_list = chunk_filings_df(filings_df)
    chunks_df = pd.DataFrame(chunks_list)
    trading_dates = build_us_trading_calendar(start_date=start_date, end_date=end_date)

    active_embedder = embedder or LocalBGEEmbedder()
    factors_df = build_session_filing_factors(
        filings_df,
        chunks_df,
        active_embedder,
        trading_dates,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    factors_df.to_parquet(output_path)
    logger.info(
        "Saved %d session rows of filing factors (%d active) to %s",
        len(factors_df),
        int((factors_df["rag_filing_active"] == 1).sum()) if not factors_df.empty else 0,
        output_path,
    )
    return factors_df


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    )
    parser = argparse.ArgumentParser(description="Quant RAG Copilot: Leak-Free SEC Filing Factor Extractor")
    parser.add_argument("--ticker", type=str, default="AAPL", help="Ticker symbol (default: AAPL)")
    parser.add_argument("--start-date", type=str, default=DEFAULT_START_DATE, help="Session calendar start date")
    parser.add_argument("--end-date", type=str, default=DEFAULT_END_DATE, help="Max actionable date / calendar end")
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_FILE), help="Output Parquet path")
    args = parser.parse_args()

    df = generate_filing_factors_for_ticker(
        args.ticker,
        start_date=args.start_date,
        end_date=args.end_date,
        output_path=Path(args.output),
    )
    active_count = int((df["rag_filing_active"] == 1).sum()) if not df.empty else 0
    print(
        f"Generated filing factors for {args.ticker.upper()}: "
        f"shape={df.shape}, active_sessions={active_count}/{len(df)}."
    )


if __name__ == "__main__":
    main()
