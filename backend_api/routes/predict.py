"""Direction prediction endpoint delegating to src.models.direction_predictor."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, HTTPException

from backend_api.schemas import PredictRequest, PredictResponse, PricePoint
from src.models.direction_predictor import predict_stock_direction

router = APIRouter(tags=["prediction"])


@router.post("/predict", response_model=PredictResponse)
def predict_direction(payload: PredictRequest) -> PredictResponse:
    """Run leak-free expanding-window stock direction inference."""
    try:
        res = predict_stock_direction(
            ticker=payload.ticker,
            horizon_days=payload.horizon_days,
            as_of_date=payload.as_of_date,
            use_live_data=payload.use_live_data,
        )
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    hist_df = res["history_close_df"]
    last_dt = hist_df.index[-1]
    proj_dt = last_dt + pd.tseries.offsets.BDay(res["horizon_days"])
    low_px, high_px = res["expected_price_range"]

    price_series: list[PricePoint] = []
    for idx, row in hist_df.iterrows():
        dt_str = idx.strftime("%Y-%m-%d")
        is_last = idx == last_dt
        price_series.append(
            PricePoint(
                date=dt_str,
                close=round(float(row["Close"]), 2),
                target_price=res["current_close"] if is_last else None,
                upper_band=res["current_close"] if is_last else None,
                lower_band=res["current_close"] if is_last else None,
            )
        )

    price_series.append(
        PricePoint(
            date=proj_dt.strftime("%Y-%m-%d"),
            close=None,
            target_price=res["expected_price_target"],
            upper_band=high_px,
            lower_band=low_px,
        )
    )

    return PredictResponse(
        ticker=res["ticker"],
        currency=res.get("currency", "USD"),
        currency_symbol=res.get("currency_symbol", "$"),
        horizon_days=res["horizon_days"],
        horizon_regime=res["horizon_regime"],
        mode=res["mode"],
        as_of_date=res["as_of_date"],
        train_samples=res["train_samples"],
        max_train_target_date=res["max_train_target_date"],
        current_close=res["current_close"],
        direction=res["direction"],
        up_probability=res["up_probability"],
        up_probability_pct=res["up_probability_pct"],
        predicted_return_pct=res["predicted_return_pct"],
        expected_return_pct=res["expected_return_pct"],
        expected_price_target=res["expected_price_target"],
        volatility_band_low=res["volatility_band_low"],
        volatility_band_high=res["volatility_band_high"],
        expected_price_range=[low_px, high_px],
        annualized_volatility_pct=res["annualized_volatility_pct"],
        actual_return_pct=res["actual_return_pct"],
        actual_direction=res["actual_direction"],
        actual_exit_date=res["actual_exit_date"],
        actual_exit_close=res["actual_exit_close"],
        prediction_correct=res["prediction_correct"],
        rolling_60d_hit_rate_pct=res["rolling_60d_hit_rate_pct"],
        features=res["features"],
        price_series=price_series,
    )
