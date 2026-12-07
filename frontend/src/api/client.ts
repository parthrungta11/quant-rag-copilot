export interface HealthResponse {
  status: string;
  tier2_cutoff_date: string;
  qdrant_in_memory_fallback: boolean;
  qdrant_points: number | null;
}

export interface PredictRequest {
  ticker: string;
  horizon_days: number;
  use_live_data: boolean;
  as_of_date?: string | null;
}

export interface PricePoint {
  date: string;
  close: number | null;
  target_price: number | null;
  upper_band: number | null;
  lower_band: number | null;
}

export interface PredictResponse {
  ticker: string;
  currency: string;
  currency_symbol: string;
  horizon_days: intLike;
  horizon_regime: string;
  mode: string;
  as_of_date: string;
  train_samples: number;
  max_train_target_date: string;
  current_close: number;
  direction: 'UP' | 'DOWN' | string;
  up_probability: number;
  up_probability_pct: number;
  predicted_return_pct: number;
  expected_return_pct: number;
  expected_price_target: number;
  volatility_band_low: number;
  volatility_band_high: number;
  expected_price_range: number[];
  annualized_volatility_pct: number;
  actual_return_pct: number | null;
  actual_direction: string | null;
  actual_exit_date: string | null;
  actual_exit_close: number | null;
  prediction_correct: boolean | null;
  rolling_60d_hit_rate_pct: number | null;
  features: Record<string, number>;
  price_series: PricePoint[];
}

type intLike = number;

export interface CopilotAskRequest {
  query: string;
  as_of_date: string;
  ticker: string;
  form_types?: string[] | null;
  top_k: number;
}

export interface CitationItem {
  rank: number;
  ticker: string;
  form_type: string;
  filing_date: string;
  actionable_session_date: string;
  section: string;
  score: number;
  excerpt: string;
}

export interface CopilotAskResponse {
  query: string;
  as_of_date: string;
  ticker: string | null;
  num_citations: number;
  citations: CitationItem[];
  answer: string;
}

export interface FactorPoint {
  date: string;
  active_form_type: string;
  active_filing_date: string;
  active_actionable_date: string;
  rag_supply_chain_risk: number;
  rag_regulatory_risk: number;
  rag_margin_liquidity_pressure: number;
  rag_demand_guidance_uncertainty: number;
  rag_risk_drift: number;
  rag_days_since_filing: number;
}

export interface MarketOverlapPoint {
  date: string;
  close: number;
  volatility_20: number;
  rag_risk_drift: number;
  rag_supply_chain_risk: number;
  rag_regulatory_risk: number;
  rag_margin_liquidity_pressure: number;
  rag_demand_guidance_uncertainty: number;
}

export interface FilingTransition {
  form_type: string;
  filing_date: string;
  actionable_session_date: string;
  rag_risk_drift: number;
  rag_supply_chain_risk: number;
  rag_regulatory_risk: number;
  rag_margin_liquidity_pressure: number;
  rag_demand_guidance_uncertainty: number;
}

export interface FactorsResponse {
  ticker: string;
  date_range: { start: string; end: string };
  total_tier12_sessions: number;
  active_sessions: number;
  latest_kpis: {
    active_sessions: number;
    total_tier12_sessions: number;
    latest_form_type: string;
    latest_actionable_date: string;
    latest_risk_drift: number;
    supply_chain_risk: number;
    regulatory_risk: number;
    margin_liquidity_pressure: number;
    demand_guidance_uncertainty: number;
  };
  active_series: FactorPoint[];
  market_overlap: MarketOverlapPoint[];
  transitions: FilingTransition[];
}

export interface SplitPartition {
  partition: string;
  indices: string;
  sessions: number;
  role: string;
}

export interface ResearchSummaryResponse {
  chronological_split: SplitPartition[];
  phase1_baseline: Record<string, unknown>;
  phase2_har_rv: Record<string, unknown>;
  phase2_portfolio: Record<string, unknown>;
  holdout_included: boolean;
  phase2_holdout: Record<string, unknown> | null;
}

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: {
      'Content-Type': 'application/json',
      ...(options?.headers ?? {}),
    },
    ...options,
  });

  if (!res.ok) {
    let detail = `HTTP ${res.status} ${res.statusText}`;
    try {
      const errBody = (await res.json()) as { detail?: unknown };
      if (typeof errBody.detail === 'string') {
        detail = errBody.detail;
      } else if (errBody.detail !== undefined) {
        detail = JSON.stringify(errBody.detail);
      }
    } catch {
      // ignore non-JSON body
    }
    throw new Error(detail);
  }

  return (await res.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>('/api/health');
}

export function postPredict(payload: PredictRequest): Promise<PredictResponse> {
  return requestJson<PredictResponse>('/api/predict', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function postCopilotAsk(payload: CopilotAskRequest): Promise<CopilotAskResponse> {
  return requestJson<CopilotAskResponse>('/api/copilot/ask', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function fetchFilingFactors(ticker: string): Promise<FactorsResponse> {
  return requestJson<FactorsResponse>(`/api/factors/${encodeURIComponent(ticker)}`);
}

export function fetchResearchSummary(includeHoldout: boolean): Promise<ResearchSummaryResponse> {
  return requestJson<ResearchSummaryResponse>(
    `/api/research/summary?include_holdout=${includeHoldout ? 'true' : 'false'}`,
  );
}
