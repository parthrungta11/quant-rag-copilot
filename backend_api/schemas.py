"""Pydantic v2 request and response schemas for the Quant RAG Copilot REST API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    tier2_cutoff_date: str
    qdrant_in_memory_fallback: bool
    qdrant_points: int | None = None


class PredictRequest(BaseModel):
    ticker: str = Field(..., min_length=1, description="Stock ticker symbol, e.g. AAPL, TSLA, RELIANCE.NS")
    horizon_days: int = Field(default=5, description="Forecast horizon in trading sessions (1, 3, 5, 20, or 60)")
    use_live_data: bool = Field(default=True, description="Fetch latest 3y OHLCV via yfinance when True")
    as_of_date: str | None = Field(default=None, description="Cutoff YYYY-MM-DD for Tier 1-2 back-check mode")


class PricePoint(BaseModel):
    date: str
    close: float | None = None
    target_price: float | None = None
    upper_band: float | None = None
    lower_band: float | None = None


class PredictResponse(BaseModel):
    ticker: str
    currency: str = "USD"
    currency_symbol: str = "$"
    horizon_days: int
    horizon_regime: str
    mode: str
    as_of_date: str
    train_samples: int
    max_train_target_date: str
    current_close: float
    direction: str
    up_probability: float
    up_probability_pct: float
    predicted_return_pct: float
    expected_return_pct: float
    expected_price_target: float
    volatility_band_low: float
    volatility_band_high: float
    expected_price_range: list[float]
    annualized_volatility_pct: float
    actual_return_pct: float | None = None
    actual_direction: str | None = None
    actual_exit_date: str | None = None
    actual_exit_close: float | None = None
    prediction_correct: bool | None = None
    rolling_60d_hit_rate_pct: float | None = None
    features: dict[str, float | int]
    price_series: list[PricePoint]


class CopilotAskRequest(BaseModel):
    query: str = Field(..., min_length=1, description="Research question for SEC filings")
    as_of_date: str = Field(default="2024-11-15", description="Point-in-time cutoff date <= 2025-08-10")
    ticker: str = Field(default="AAPL", min_length=1)
    form_types: list[str] | None = Field(default=None, description="Optional SEC form filter (10-K, 10-Q, 8-K)")
    top_k: int = Field(default=5, ge=1, le=20)


class CitationItem(BaseModel):
    rank: int
    ticker: str
    form_type: str
    filing_date: str
    actionable_session_date: str
    section: str
    score: float
    excerpt: str


class CopilotAskResponse(BaseModel):
    query: str
    as_of_date: str
    ticker: str | None
    num_citations: int
    citations: list[CitationItem]
    answer: str


class FactorPoint(BaseModel):
    date: str
    active_form_type: str
    active_filing_date: str
    active_actionable_date: str
    rag_supply_chain_risk: float
    rag_regulatory_risk: float
    rag_margin_liquidity_pressure: float
    rag_demand_guidance_uncertainty: float
    rag_risk_drift: float
    rag_days_since_filing: int


class MarketOverlapPoint(BaseModel):
    date: str
    close: float
    volatility_20: float
    rag_risk_drift: float
    rag_supply_chain_risk: float
    rag_regulatory_risk: float
    rag_margin_liquidity_pressure: float
    rag_demand_guidance_uncertainty: float


class FilingTransition(BaseModel):
    form_type: str
    filing_date: str
    actionable_session_date: str
    rag_risk_drift: float
    rag_supply_chain_risk: float
    rag_regulatory_risk: float
    rag_margin_liquidity_pressure: float
    rag_demand_guidance_uncertainty: float


class FactorsResponse(BaseModel):
    ticker: str
    date_range: dict[str, str]
    total_tier12_sessions: int
    active_sessions: int
    latest_kpis: dict[str, Any]
    active_series: list[FactorPoint]
    market_overlap: list[MarketOverlapPoint]
    transitions: list[FilingTransition]


class ResearchSummaryResponse(BaseModel):
    chronological_split: list[dict[str, Any]]
    phase1_baseline: dict[str, Any]
    phase2_har_rv: dict[str, Any]
    phase2_portfolio: dict[str, Any]
    holdout_included: bool
    phase2_holdout: dict[str, Any] | None = None
