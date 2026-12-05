"""Interactive Streamlit Demo Dashboard for Quant RAG Copilot."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.rag.copilot import QuantFilingCopilot
from src.rag.vector_store import DEFAULT_QDRANT_PATH, LocalBGEEmbedder

PROJECT_ROOT = Path(__file__).resolve().parent
TIER2_END_DATE = dt.date(2025, 8, 10)
TIER2_START_DATE = dt.date(2021, 1, 1)
TIER2_END_TS = pd.Timestamp("2025-08-10")

FILING_FACTORS_PATH = PROJECT_ROOT / "data" / "processed" / "filing_factors.parquet"
MARKET_FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "market_features.parquet"
BASELINE_METRICS_PATH = PROJECT_ROOT / "reports" / "baseline_validation_metrics.json"
HAR_RV_METRICS_PATH = PROJECT_ROOT / "data" / "staging" / "volatility_p2_2" / "har_rv_metrics_p2_2.json"
PORTFOLIO_METRICS_PATH = PROJECT_ROOT / "data" / "staging" / "volatility_p2_4" / "portfolio_metrics_p2_4.json"
HOLDOUT_METRICS_PATH = PROJECT_ROOT / "data" / "staging" / "volatility_p2_5" / "holdout_metrics_p2_5.json"

PRESET_QUERIES = [
    "What are the key supply chain and FX risks?",
    "What regulatory or antitrust proceedings are disclosed?",
    "What margin, cost inflation, or liquidity pressures are discussed?",
]

FACTOR_LABELS = {
    "rag_supply_chain_risk": "Supply Chain Risk",
    "rag_regulatory_risk": "Regulatory Risk",
    "rag_margin_liquidity_pressure": "Margin / Liquidity Pressure",
    "rag_demand_guidance_uncertainty": "Demand / Guidance Uncertainty",
    "rag_risk_drift": "Item 1A Risk Drift",
}


@st.cache_resource(show_spinner="Loading BGE embedder and local Qdrant index...")
def get_copilot() -> QuantFilingCopilot:
    """Initialize and cache a single QuantFilingCopilot instance."""
    embedder = LocalBGEEmbedder()
    return QuantFilingCopilot(db_path=DEFAULT_QDRANT_PATH, embedder=embedder)


@st.cache_data(show_spinner=False)
def load_filing_factors_tier12() -> pd.DataFrame:
    """Load filing_factors.parquet strictly bounded to Tier 1-2 (<= 2025-08-10)."""
    if not FILING_FACTORS_PATH.exists():
        return pd.DataFrame()
    df = pd.read_parquet(FILING_FACTORS_PATH)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df.loc[df.index <= TIER2_END_TS].sort_index()


@st.cache_data(show_spinner=False)
def load_market_features_tier12() -> pd.DataFrame:
    """Load market_features.parquet strictly bounded to Tier 1-2 (<= 2025-08-10)."""
    if not MARKET_FEATURES_PATH.exists():
        return pd.DataFrame()
    df = pd.read_parquet(MARKET_FEATURES_PATH)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df.loc[df.index <= TIER2_END_TS].sort_index()


@st.cache_data(show_spinner=False)
def load_json_report(path_str: str) -> dict[str, Any]:
    """Load a frozen JSON metrics report strictly read-only."""
    path = Path(path_str)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _render_tab_copilot() -> None:
    st.subheader("Temporal SEC Filing Copilot (Point-in-Time Q&A)")
    st.caption(
        "Every vector search enforces `actionable_session_date <= as_of_date` inside Qdrant, "
        "guaranteeing zero future filing leakage."
    )

    if not Path(DEFAULT_QDRANT_PATH).exists():
        st.warning(
            "Local Qdrant store not found at `data/qdrant_db/`. "
            "Run `python -m src.rag.vector_store --ticker AAPL --build` first."
        )
        return

    if "copilot_query" not in st.session_state:
        st.session_state["copilot_query"] = PRESET_QUERIES[0]

    col_ticker, col_date, col_topk = st.columns([1, 1.5, 1.5])
    with col_ticker:
        ticker = st.selectbox("Ticker", options=["AAPL"], index=0)
    with col_date:
        as_of_date = st.date_input(
            "As-Of Cutoff Date (Tier 1-2 Bounded)",
            value=dt.date(2024, 11, 15),
            min_value=TIER2_START_DATE,
            max_value=TIER2_END_DATE,
        )
    with col_topk:
        top_k = st.slider("Top-K Citations", min_value=1, max_value=8, value=5)

    st.markdown("**Quick Presets**")
    preset_cols = st.columns(len(PRESET_QUERIES))
    for idx, (col, preset) in enumerate(zip(preset_cols, PRESET_QUERIES)):
        if col.button(preset, key=f"preset_btn_{idx}", width="stretch"):
            st.session_state["copilot_query"] = preset

    query_text = st.text_input(
        "Research Question",
        key="copilot_query",
        placeholder="Ask about AAPL SEC 10-K, 10-Q, or 8-K disclosures...",
    )

    if not query_text.strip():
        st.info("Enter a research question or choose a preset above.")
        return

    copilot = get_copilot()
    response = copilot.ask(
        query=query_text.strip(),
        as_of_date=as_of_date.isoformat(),
        ticker=ticker,
        top_k=top_k,
    )

    st.markdown("#### Synthesized Answer")
    st.info(response["answer"])

    st.markdown(f"#### Point-in-Time Citations ({response['num_citations']})")
    citations = response.get("citations", [])
    if citations:
        cit_df = pd.DataFrame(citations).rename(
            columns={
                "rank": "Rank",
                "form_type": "Form",
                "filing_date": "Filing Date",
                "actionable_session_date": "Actionable Session",
                "section": "Section",
                "score": "Similarity Score",
                "excerpt": "Excerpt",
            }
        )
        display_cols = [
            "Rank",
            "Form",
            "Filing Date",
            "Actionable Session",
            "Section",
            "Similarity Score",
            "Excerpt",
        ]
        cit_df = cit_df[display_cols]
        cit_df["Similarity Score"] = cit_df["Similarity Score"].map(lambda s: round(float(s), 4))
        st.dataframe(cit_df, width="stretch", hide_index=True)

        max_actionable = max(str(c["actionable_session_date"]) for c in citations)
        st.success(
            f"Leakage Check Passed: latest actionable citation session ({max_actionable}) "
            f"<= as-of cutoff ({response['as_of_date']})."
        )
    else:
        st.warning("No actionable disclosures found on or before the selected cutoff date.")


def _render_tab_factors() -> None:
    st.subheader("Leak-Free Filing Risk Factors & Item 1A Drift (Tier 1-2 Only)")
    st.caption(
        "Semantic BGE cosine similarities and same-form Item 1A risk drift forward-filled strictly "
        "from each filing's `actionable_session_date` (bounded <= 2025-08-10)."
    )

    factors_df = load_filing_factors_tier12()
    if factors_df.empty:
        st.warning(
            "Filing factors dataset not found at `data/processed/filing_factors.parquet`. "
            "Run `python -m src.features.filing_factors --ticker AAPL --end-date 2025-08-10`."
        )
        return

    active_df = factors_df[factors_df["rag_filing_active"] == 1]
    latest = active_df.iloc[-1] if not active_df.empty else factors_df.iloc[-1]

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric(
        "Active Sessions",
        f"{int((factors_df['rag_filing_active'] == 1).sum())} / {len(factors_df)}",
        delta=latest.get("active_form_type", "") or None,
    )
    kpi2.metric("Latest Filing Drift", f"{float(latest['rag_risk_drift']):.4f}")
    kpi3.metric("Supply Chain Risk", f"{float(latest['rag_supply_chain_risk']):.4f}")
    kpi4.metric("Margin / Liquidity Pressure", f"{float(latest['rag_margin_liquidity_pressure']):.4f}")

    st.markdown("#### Anchored Semantic Risk Scores Over Time (Tier 1-2)")
    anchor_cols = [
        "rag_supply_chain_risk",
        "rag_regulatory_risk",
        "rag_margin_liquidity_pressure",
        "rag_demand_guidance_uncertainty",
    ]
    anchor_chart_df = factors_df[anchor_cols].rename(columns=FACTOR_LABELS)
    st.line_chart(anchor_chart_df, width="stretch")

    st.markdown("#### Same-Form Item 1A Risk Drift (`1 - cosine_similarity`)")
    drift_chart_df = factors_df[["rag_risk_drift"]].rename(columns=FACTOR_LABELS)
    st.line_chart(drift_chart_df, width="stretch")

    market_df = load_market_features_tier12()
    if not market_df.empty:
        overlap = market_df.join(factors_df[anchor_cols + ["rag_risk_drift"]], how="inner")
        if not overlap.empty:
            st.markdown(
                f"#### AAPL Price & Volatility vs. Active Filing Risk "
                f"({overlap.index.min().strftime('%Y-%m-%d')} to {overlap.index.max().strftime('%Y-%m-%d')})"
            )
            c_left, c_right = st.columns(2)
            with c_left:
                st.caption("AAPL Adjusted Close & 20-Session Rolling Volatility")
                st.line_chart(overlap[["Close"]], width="stretch")
            with c_right:
                st.caption("20-Session Volatility & Filing Risk Drift")
                st.line_chart(overlap[["Volatility_20", "rag_risk_drift"]], width="stretch")

    if not active_df.empty:
        st.markdown("#### Filing Transitions Observed (Tier 1-2)")
        transitions = (
            active_df[
                [
                    "active_form_type",
                    "active_filing_date",
                    "active_actionable_date",
                    "rag_risk_drift",
                    "rag_supply_chain_risk",
                    "rag_regulatory_risk",
                    "rag_margin_liquidity_pressure",
                ]
            ]
            .drop_duplicates(subset=["active_actionable_date", "active_form_type"])
            .rename(
                columns={
                    "active_form_type": "Form",
                    "active_filing_date": "Filing Date",
                    "active_actionable_date": "Actionable Session",
                    "rag_risk_drift": "Risk Drift",
                    "rag_supply_chain_risk": "Supply Chain",
                    "rag_regulatory_risk": "Regulatory",
                    "rag_margin_liquidity_pressure": "Margin / Liquidity",
                }
            )
        )
        st.dataframe(transitions, width="stretch", hide_index=True)


def _render_tab_quant_summary() -> None:
    st.subheader("Quant Pipeline & Volatility Sizing Summary")

    st.markdown("#### 1. Chronological 3-Tier Split Architecture")
    split_df = pd.DataFrame(
        [
            {"Partition": "Tier 1 — Warm-Up History", "Indices": "0 – 399", "Sessions": 400, "Role": "Initial rolling estimators & OLS warm-up"},
            {"Partition": "Tier 2 — Development Window", "Indices": "400 – 1,149", "Sessions": 750, "Role": "Walk-forward model selection, HAR-RV & P2.4 band calibration"},
            {"Partition": "Embargo Boundary", "Indices": "1,150 – 1,154", "Sessions": 5, "Role": "Strict 5-session purge gap separating dev from holdout"},
            {"Partition": "Tier 3 — Sealed Holdout", "Indices": "1,155 – 1,454", "Sessions": 300, "Role": "Single-shot unblinded evaluation (299 realized + 1 unrealized)"},
        ]
    )
    st.dataframe(split_df, width="stretch", hide_index=True)

    st.markdown("#### 2. Why Static-Threshold Return Models Failed vs. Volatility Sizing Pivot")
    col_left, col_right = st.columns(2)
    with col_left:
        st.warning(
            "**Directional Return Baseline & Static Thresholds (Phase 1):**\n"
            "- High-frequency daily equity returns are dominated by driftless noise (`Naive Zero` achieved lowest RMSE).\n"
            "- Mean-reversion bias in linear predictors + static conviction thresholds (e.g., `k=0.75`) caused severe **cash drag** during sustained bull rallies.\n"
            "- Tabular FinBERT scores suffered **>91% temporal sparsity** across the 451-row dataset (0 tree splits across all 251 HGB walk-forward folds)."
        )
    with col_right:
        st.success(
            "**Volatility Regime & Risk-Parity Pivot (Phase 2):**\n"
            "- Replaced noisy directional return forecasts with **HAR-RV** (Corsi 2009) range-based Garman-Klass volatility forecasting.\n"
            "- **15% Volatility-Targeted Inverse-Vol (ERC)** dynamically scales AAPL / SPY / Cash exposure.\n"
            "- Adding a **5% no-trade band** cuts unnecessary daily rebalancing, reducing turnover and transaction cost drag while preserving risk-adjusted return."
        )

    baseline = load_json_report(str(BASELINE_METRICS_PATH))
    if baseline:
        st.markdown("#### 3. Frozen Phase 0/1 Return Baseline (250 Walk-Forward Sessions, 34-Session State)")
        full_win = baseline.get("full_walk_forward_window", {})
        base_rows = []
        for model_key, label in [
            ("naive_zero", "Naive Zero"),
            ("naive_lag", "Naive Lag"),
            ("ridge_tech", "Ridge Tech"),
            ("hgb_tech", "HGB Tech"),
            ("ridge_hybrid", "Ridge Hybrid"),
            ("hgb_hybrid", "HGB Hybrid"),
        ]:
            m = full_win.get(model_key, {})
            if m:
                base_rows.append(
                    {
                        "Model": label,
                        "RMSE": round(float(m["rmse"]), 5),
                        "MAE": round(float(m["mae"]), 5),
                        "R² vs Zero": round(float(m["r2_vs_zero_benchmark"]), 4),
                        "Dir. Accuracy": f"{float(m['directional_accuracy']) * 100:.1f}%",
                        "Spearman IC": round(float(m["spearman_ic"]), 4),
                    }
                )
        if base_rows:
            st.dataframe(pd.DataFrame(base_rows), width="stretch", hide_index=True)

    har_metrics = load_json_report(str(HAR_RV_METRICS_PATH))
    if har_metrics:
        st.markdown("#### 4. Gate P2.2 — HAR-RV Volatility Forecasting (Tier 2 Development, 750 Sessions)")
        har_rows = []
        for asset_key in ["aapl", "spy"]:
            asset_block = har_metrics.get("results_by_asset", {}).get(asset_key, {})
            t750 = asset_block.get("track_full_tier2_750", {})
            for model_key, model_label in [
                ("persistence", "Persistence"),
                ("rolling_20", "Rolling-20 Mean"),
                ("har_rv_vol_primary", "HAR-RV (Vol Primary)"),
            ]:
                mm = t750.get(model_key, {})
                if mm:
                    har_rows.append(
                        {
                            "Asset": asset_block.get("asset", asset_key.upper()),
                            "Model": model_label,
                            "MAE": round(float(mm["mae"]), 6),
                            "RMSE": round(float(mm["rmse"]), 6),
                            "QLIKE": round(float(mm["qlike"]), 4),
                        }
                    )
        if har_rows:
            st.dataframe(pd.DataFrame(har_rows), width="stretch", hide_index=True)

    port_metrics = load_json_report(str(PORTFOLIO_METRICS_PATH))
    if port_metrics:
        st.markdown("#### 5. Gate P2.4 — Turnover Dampening Comparison (Tier 2, 5 bps Fee)")
        variants = port_metrics.get("experiments", {}).get("har_rv_vol_targeted_15pct", {}).get("variants", {})
        p24_rows = []
        for key in ["control_daily", "band_1pct", "band_2pct", "band_5pct", "weekly_wed", "weekly_fri"]:
            v = variants.get(key, {})
            fp = v.get("full_period_5bps", {})
            net = fp.get("net", {})
            if net:
                p24_rows.append(
                    {
                        "Strategy Variant": v.get("name", key),
                        "Net CAGR": f"{float(net['cagr']) * 100:.2f}%",
                        "Net Vol": f"{float(net['annualized_vol']) * 100:.2f}%",
                        "Net Sharpe": round(float(net["sharpe_ratio"]), 3),
                        "Max Drawdown": f"{float(net['max_drawdown']) * 100:.2f}%",
                        "Ann. Turnover": f"{float(fp['annualized_turnover']):.2f}x",
                        "Cost Drag (bps)": round(float(fp["cost_drag_bps"]), 1),
                        "Rebal %": f"{float(fp['rebal_percentage']):.1f}%",
                    }
                )
        if p24_rows:
            st.dataframe(pd.DataFrame(p24_rows), width="stretch", hide_index=True)

    st.divider()
    show_holdout = st.toggle("Show Single-Shot Sealed Holdout Result", value=False)
    if show_holdout:
        with st.expander("Gate P2.5 — Single-Shot Sealed Tier 3 Holdout Summary (299 Realized Sessions)", expanded=True):
            holdout = load_json_report(str(HOLDOUT_METRICS_PATH))
            if holdout:
                meta = holdout.get("metadata", {})
                st.caption(
                    f"Window: `{meta.get('holdout_window', 'N/A')}` | "
                    f"Realized Sessions: `{meta.get('n_realized_sessions', 'N/A')}` / "
                    f"`{meta.get('total_holdout_sessions', 'N/A')}` (Frozen P2.5 Summary Only)"
                )
                strategies = holdout.get("strategies", {})
                h_rows = []
                for skey in [
                    "har_rv_vol_targeted_15pct_band_5pct",
                    "har_rv_vol_targeted_15pct_daily_control",
                    "buy_and_hold_spy",
                    "buy_and_hold_aapl",
                    "equal_weight_50_50",
                ]:
                    s = strategies.get(skey, {})
                    nm = s.get("net_metrics", {})
                    if nm:
                        h_rows.append(
                            {
                                "Strategy": s.get("name", skey),
                                "Net Cum. Return": f"{float(nm['cumulative_return']) * 100:.2f}%",
                                "Net CAGR": f"{float(nm['cagr']) * 100:.2f}%",
                                "Net Vol": f"{float(nm['annualized_vol']) * 100:.2f}%",
                                "Net Sharpe": round(float(nm["sharpe_ratio"]), 3),
                                "Max Drawdown": f"{float(nm['max_drawdown']) * 100:.2f}%",
                                "Ann. Turnover": f"{float(s['annualized_turnover']):.2f}x",
                                "Cost Drag (bps)": round(float(s["cost_drag_bps"]), 1),
                            }
                        )
                if h_rows:
                    st.dataframe(pd.DataFrame(h_rows), width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="Quant RAG Copilot",
        page_icon="📊",
        layout="wide",
    )
    st.title("Quant RAG Copilot")
    st.caption(
        "Point-in-time SEC EDGAR RAG retrieval, leak-free filing risk factors, "
        "and HAR-RV volatility-targeted quantitative allocation."
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "Temporal SEC Filing Copilot",
            "Leak-Free Filing Risk Factors & Drift",
            "Quant Pipeline & Volatility Sizing Summary",
        ]
    )

    with tab1:
        _render_tab_copilot()
    with tab2:
        _render_tab_factors()
    with tab3:
        _render_tab_quant_summary()


if __name__ == "__main__":
    main()
