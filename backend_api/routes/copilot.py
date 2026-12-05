"""Point-in-time SEC filing RAG copilot endpoint."""

from __future__ import annotations

import datetime as dt

from fastapi import APIRouter, HTTPException, Request

from backend_api.schemas import CopilotAskRequest, CopilotAskResponse

router = APIRouter(tags=["copilot"])

TIER2_MAX_DATE = dt.date(2025, 8, 10)


@router.post("/copilot/ask", response_model=CopilotAskResponse)
def ask_copilot(payload: CopilotAskRequest, request: Request) -> CopilotAskResponse:
    """Query SEC disclosures strictly bounded to actionable_session_date <= as_of_date <= 2025-08-10."""
    try:
        parsed_cutoff = dt.date.fromisoformat(payload.as_of_date.strip()[:10])
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid as_of_date '{payload.as_of_date}'. Expected YYYY-MM-DD.",
        ) from exc

    if parsed_cutoff > TIER2_MAX_DATE:
        raise HTTPException(
            status_code=422,
            detail=(
                f"as_of_date '{parsed_cutoff.isoformat()}' exceeds Tier 2 boundary "
                f"'{TIER2_MAX_DATE.isoformat()}'. Tier 3 holdout dates are strictly blocked."
            ),
        )

    copilot = getattr(request.app.state, "copilot", None)
    if copilot is None:
        raise HTTPException(status_code=503, detail="QuantFilingCopilot is not initialized.")

    try:
        result = copilot.ask(
            query=payload.query.strip(),
            as_of_date=parsed_cutoff.isoformat(),
            ticker=payload.ticker.strip().upper(),
            form_types=payload.form_types,
            top_k=payload.top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return CopilotAskResponse(**result)
