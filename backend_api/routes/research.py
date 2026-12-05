"""Read-only research validation & volatility sizing summary endpoint."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Query

from backend_api.schemas import ResearchSummaryResponse

router = APIRouter(tags=["research"])

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BASELINE_METRICS_PATH = PROJECT_ROOT / "reports" / "baseline_validation_metrics.json"
HAR_RV_METRICS_PATH = PROJECT_ROOT / "data" / "staging" / "volatility_p2_2" / "har_rv_metrics_p2_2.json"
PORTFOLIO_METRICS_PATH = PROJECT_ROOT / "data" / "staging" / "volatility_p2_4" / "portfolio_metrics_p2_4.json"
HOLDOUT_METRICS_PATH = PROJECT_ROOT / "data" / "staging" / "volatility_p2_5" / "holdout_metrics_p2_5.json"


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@router.get("/research/summary", response_model=ResearchSummaryResponse)
def get_research_summary(
    include_holdout: bool = Query(default=False, description="Opt-in to include frozen P2.5 Tier 3 holdout summary"),
) -> ResearchSummaryResponse:
    """Return read-only Phase 1 baseline, Phase 2 HAR-RV, and P2.4 portfolio summary metrics."""
    chronological_split = [
        {"partition": "Tier 1 — Warm-Up History", "indices": "0 - 399", "sessions": 400, "role": "Initial rolling estimators & OLS warm-up"},
        {"partition": "Tier 2 — Development Window", "indices": "400 - 1,149", "sessions": 750, "role": "Walk-forward selection, HAR-RV & P2.4 band calibration"},
        {"partition": "Embargo Boundary", "indices": "1,150 - 1,154", "sessions": 5, "role": "Strict 5-session purge gap separating dev from holdout"},
        {"partition": "Tier 3 — Sealed Holdout", "indices": "1,155 - 1,454", "sessions": 300, "role": "Single-shot unblinded evaluation (299 realized + 1 unrealized)"},
    ]

    phase1_baseline = _read_json(BASELINE_METRICS_PATH)
    phase2_har_rv = _read_json(HAR_RV_METRICS_PATH)
    phase2_portfolio = _read_json(PORTFOLIO_METRICS_PATH)
    phase2_holdout = _read_json(HOLDOUT_METRICS_PATH) if include_holdout else None

    return ResearchSummaryResponse(
        chronological_split=chronological_split,
        phase1_baseline=phase1_baseline,
        phase2_har_rv=phase2_har_rv,
        phase2_portfolio=phase2_portfolio,
        holdout_included=bool(include_holdout and phase2_holdout),
        phase2_holdout=phase2_holdout,
    )
