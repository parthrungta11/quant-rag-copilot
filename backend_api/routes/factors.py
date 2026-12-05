"""Leak-free SEC filing risk factor & drift endpoint (Tier 1-2 bounded)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import APIRouter, HTTPException

from backend_api.schemas import (
    FactorPoint,
    FactorsResponse,
    FilingTransition,
    MarketOverlapPoint,
)

router = APIRouter(tags=["factors"])

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FILING_FACTORS_PATH = PROJECT_ROOT / "data" / "processed" / "filing_factors.parquet"
MARKET_FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "market_features.parquet"
TIER2_END_TS = pd.Timestamp("2025-08-10")


@router.get("/factors/{ticker}", response_model=FactorsResponse)
def get_filing_factors(ticker: str) -> FactorsResponse:
    """Return Tier 1-2 bounded active SEC filing risk factors and market volatility overlap."""
    t_upper = ticker.strip().upper()
    if not FILING_FACTORS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="filing_factors.parquet not found. Populate Stage 4 filing factors first.",
        )

    factors_df = pd.read_parquet(FILING_FACTORS_PATH)
    factors_df.index = pd.to_datetime(factors_df.index).tz_localize(None)
    factors_df = factors_df.loc[factors_df.index <= TIER2_END_TS].sort_index()

    if "ticker" in factors_df.columns:
        non_empty_tickers = set(factors_df["ticker"].astype(str).str.upper()) - {""}
        if non_empty_tickers and t_upper not in non_empty_tickers:
            raise HTTPException(
                status_code=404,
                detail=f"No SEC filing factors found for ticker '{t_upper}'. Available: {sorted(non_empty_tickers)}.",
            )

    active_df = factors_df[factors_df["rag_filing_active"] == 1].copy()
    if active_df.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No active filing sessions found for '{t_upper}' within Tier 1-2.",
        )

    latest = active_df.iloc[-1]
    latest_kpis = {
        "active_sessions": int(len(active_df)),
        "total_tier12_sessions": int(len(factors_df)),
        "latest_form_type": str(latest["active_form_type"]),
        "latest_actionable_date": str(latest["active_actionable_date"]),
        "latest_risk_drift": round(float(latest["rag_risk_drift"]), 4),
        "supply_chain_risk": round(float(latest["rag_supply_chain_risk"]), 4),
        "regulatory_risk": round(float(latest["rag_regulatory_risk"]), 4),
        "margin_liquidity_pressure": round(float(latest["rag_margin_liquidity_pressure"]), 4),
        "demand_guidance_uncertainty": round(float(latest["rag_demand_guidance_uncertainty"]), 4),
    }

    active_series = [
        FactorPoint(
            date=idx.strftime("%Y-%m-%d"),
            active_form_type=str(row["active_form_type"]),
            active_filing_date=str(row["active_filing_date"]),
            active_actionable_date=str(row["active_actionable_date"]),
            rag_supply_chain_risk=round(float(row["rag_supply_chain_risk"]), 4),
            rag_regulatory_risk=round(float(row["rag_regulatory_risk"]), 4),
            rag_margin_liquidity_pressure=round(float(row["rag_margin_liquidity_pressure"]), 4),
            rag_demand_guidance_uncertainty=round(float(row["rag_demand_guidance_uncertainty"]), 4),
            rag_risk_drift=round(float(row["rag_risk_drift"]), 4),
            rag_days_since_filing=int(row["rag_days_since_filing"]),
        )
        for idx, row in active_df.iterrows()
    ]

    market_overlap: list[MarketOverlapPoint] = []
    if MARKET_FEATURES_PATH.exists():
        mkt_df = pd.read_parquet(MARKET_FEATURES_PATH)
        mkt_df.index = pd.to_datetime(mkt_df.index).tz_localize(None)
        mkt_df = mkt_df.loc[mkt_df.index <= TIER2_END_TS].sort_index()
        factor_cols = [
            "rag_risk_drift",
            "rag_supply_chain_risk",
            "rag_regulatory_risk",
            "rag_margin_liquidity_pressure",
            "rag_demand_guidance_uncertainty",
        ]
        joined = mkt_df[["Close", "Volatility_20"]].join(active_df[factor_cols], how="inner")
        for idx, row in joined.iterrows():
            market_overlap.append(
                MarketOverlapPoint(
                    date=idx.strftime("%Y-%m-%d"),
                    close=round(float(row["Close"]), 2),
                    volatility_20=round(float(row["Volatility_20"]), 6),
                    rag_risk_drift=round(float(row["rag_risk_drift"]), 4),
                    rag_supply_chain_risk=round(float(row["rag_supply_chain_risk"]), 4),
                    rag_regulatory_risk=round(float(row["rag_regulatory_risk"]), 4),
                    rag_margin_liquidity_pressure=round(float(row["rag_margin_liquidity_pressure"]), 4),
                    rag_demand_guidance_uncertainty=round(float(row["rag_demand_guidance_uncertainty"]), 4),
                )
            )

    transitions_df = active_df.drop_duplicates(subset=["active_actionable_date", "active_form_type"])
    transitions = [
        FilingTransition(
            form_type=str(row["active_form_type"]),
            filing_date=str(row["active_filing_date"]),
            actionable_session_date=str(row["active_actionable_date"]),
            rag_risk_drift=round(float(row["rag_risk_drift"]), 4),
            rag_supply_chain_risk=round(float(row["rag_supply_chain_risk"]), 4),
            rag_regulatory_risk=round(float(row["rag_regulatory_risk"]), 4),
            rag_margin_liquidity_pressure=round(float(row["rag_margin_liquidity_pressure"]), 4),
            rag_demand_guidance_uncertainty=round(float(row["rag_demand_guidance_uncertainty"]), 4),
        )
        for _, row in transitions_df.iterrows()
    ]

    return FactorsResponse(
        ticker=t_upper,
        date_range={
            "start": active_df.index.min().strftime("%Y-%m-%d"),
            "end": active_df.index.max().strftime("%Y-%m-%d"),
        },
        total_tier12_sessions=int(len(factors_df)),
        active_sessions=int(len(active_df)),
        latest_kpis=latest_kpis,
        active_series=active_series,
        market_overlap=market_overlap,
        transitions=transitions,
    )
