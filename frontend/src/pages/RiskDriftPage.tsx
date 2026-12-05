import { useEffect, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Loader2 } from 'lucide-react';
import { fetchFilingFactors } from '../api/client';
import type { FactorsResponse } from '../api/client';

export function RiskDriftPage() {
  const [data, setData] = useState<FactorsResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    setLoading(true);
    fetchFilingFactors('AAPL')
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : 'Failed to load filing factors');
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  if (loading) {
    return (
      <div className="flex items-center gap-2 text-sm text-slate-400 py-12">
        <Loader2 className="h-4 w-4 animate-spin" />
        Loading Tier 1–2 filing risk factors...
      </div>
    );
  }

  if (error) {
    return (
      <div className="rounded-xl bg-rose-500/10 border border-rose-500/40 px-4 py-3 text-sm text-rose-300">
        {error}
      </div>
    );
  }

  if (!data) return null;

  const kpis = data.latest_kpis;

  return (
    <div className="space-y-6">
      <section className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-white">
            Leak-Free Filing Risk Factors & Item 1A Drift ({data.ticker})
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Active filing sessions only ({data.date_range.start} to {data.date_range.end}, bounded &lt;= 2025-08-10).
          </p>
        </div>
        <span className="text-xs px-3 py-1 rounded-full bg-slate-800 border border-slate-700 text-slate-300 tabular-nums">
          Active Sessions: {data.active_sessions} / {data.total_tier12_sessions}
        </span>
      </section>

      {/* KPI Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        <div className="rounded-xl bg-[#111827] border border-slate-800 p-5">
          <div className="text-xs text-slate-400">Latest Actionable Filing</div>
          <div className="mt-2 text-2xl font-bold text-white">{kpis.latest_form_type}</div>
          <div className="mt-1 text-xs text-slate-400 tabular-nums">
            Effective {kpis.latest_actionable_date}
          </div>
        </div>

        <div className="rounded-xl bg-[#111827] border border-slate-800 p-5">
          <div className="text-xs text-slate-400">Item 1A Risk Drift</div>
          <div className="mt-2 text-2xl font-bold text-amber-300 tabular-nums">
            {kpis.latest_risk_drift.toFixed(4)}
          </div>
          <div className="mt-1 text-xs text-slate-400">1 - cosine_similarity vs prior</div>
        </div>

        <div className="rounded-xl bg-[#111827] border border-slate-800 p-5">
          <div className="text-xs text-slate-400">Supply Chain Risk</div>
          <div className="mt-2 text-2xl font-bold text-sky-300 tabular-nums">
            {kpis.supply_chain_risk.toFixed(4)}
          </div>
          <div className="mt-1 text-xs text-slate-400">Top-3 BGE anchor similarity</div>
        </div>

        <div className="rounded-xl bg-[#111827] border border-slate-800 p-5">
          <div className="text-xs text-slate-400">Margin / Liquidity Pressure</div>
          <div className="mt-2 text-2xl font-bold text-emerald-300 tabular-nums">
            {kpis.margin_liquidity_pressure.toFixed(4)}
          </div>
          <div className="mt-1 text-xs text-slate-400">Regulatory: {kpis.regulatory_risk.toFixed(4)}</div>
        </div>
      </section>

      {/* Charts */}
      <section className="grid grid-cols-1 xl:grid-cols-2 gap-6">
        <div className="rounded-xl bg-[#111827] border border-slate-800 p-5">
          <h3 className="text-sm font-semibold text-white mb-1">
            Anchored Semantic Risk Factors (Active Sessions)
          </h3>
          <p className="text-xs text-slate-400 mb-4">
            Causal forward-fill strictly from each filing&apos;s actionable session date
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.active_series} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis dataKey="date" tick={{ fill: '#94a3b8', fontSize: 11 }} minTickGap={22} />
                <YAxis domain={['auto', 'auto']} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0B0F19',
                    borderColor: '#334155',
                    borderRadius: '0.5rem',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Line
                  type="stepAfter"
                  dataKey="rag_supply_chain_risk"
                  stroke="#38bdf8"
                  strokeWidth={2}
                  dot={false}
                  name="Supply Chain"
                />
                <Line
                  type="stepAfter"
                  dataKey="rag_regulatory_risk"
                  stroke="#f59e0b"
                  strokeWidth={2}
                  dot={false}
                  name="Regulatory"
                />
                <Line
                  type="stepAfter"
                  dataKey="rag_margin_liquidity_pressure"
                  stroke="#34d399"
                  strokeWidth={2}
                  dot={false}
                  name="Margin / Liquidity"
                />
                <Line
                  type="stepAfter"
                  dataKey="rag_demand_guidance_uncertainty"
                  stroke="#c084fc"
                  strokeWidth={2}
                  dot={false}
                  name="Demand / Guidance"
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl bg-[#111827] border border-slate-800 p-5">
          <h3 className="text-sm font-semibold text-white mb-1">
            Same-Form Item 1A Risk Drift & AAPL Close Overlap
          </h3>
          <p className="text-xs text-slate-400 mb-4">
            Cosine distance vs prior same-form filing alongside Tier 2 AAPL price
          </p>
          <div className="h-72 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.market_overlap} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                <XAxis dataKey="date" tick={{ fill: '#94a3b8', fontSize: 11 }} minTickGap={22} />
                <YAxis yAxisId="left" domain={['auto', 'auto']} tick={{ fill: '#94a3b8', fontSize: 11 }} />
                <YAxis
                  yAxisId="right"
                  orientation="right"
                  domain={['auto', 'auto']}
                  tick={{ fill: '#fbbf24', fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0B0F19',
                    borderColor: '#334155',
                    borderRadius: '0.5rem',
                    fontSize: '12px',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Line
                  yAxisId="left"
                  type="monotone"
                  dataKey="close"
                  stroke="#e2e8f0"
                  strokeWidth={2}
                  dot={false}
                  name="AAPL Close ($)"
                />
                <Line
                  yAxisId="right"
                  type="stepAfter"
                  dataKey="rag_risk_drift"
                  stroke="#fbbf24"
                  strokeWidth={2}
                  dot={false}
                  name="Item 1A Risk Drift"
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </section>

      {/* Filing Transitions Table */}
      <section className="rounded-xl bg-[#111827] border border-slate-800 p-5">
        <h3 className="text-sm font-semibold text-white mb-3">
          Filing Transitions Observed (Tier 1–2)
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400 text-left">
                <th className="py-2 pr-4">Form</th>
                <th className="py-2 pr-4">Filing Date</th>
                <th className="py-2 pr-4">Actionable Session</th>
                <th className="py-2 pr-4 text-right">Risk Drift</th>
                <th className="py-2 pr-4 text-right">Supply Chain</th>
                <th className="py-2 pr-4 text-right">Regulatory</th>
                <th className="py-2 pr-4 text-right">Margin / Liq.</th>
                <th className="py-2 text-right">Demand / Guid.</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 tabular-nums">
              {data.transitions.map((t) => (
                <tr key={`${t.actionable_session_date}-${t.form_type}`}>
                  <td className="py-2.5 pr-4 font-semibold text-sky-300">{t.form_type}</td>
                  <td className="py-2.5 pr-4 text-slate-300">{t.filing_date}</td>
                  <td className="py-2.5 pr-4 text-emerald-400">{t.actionable_session_date}</td>
                  <td className="py-2.5 pr-4 text-right text-amber-300">{t.rag_risk_drift.toFixed(4)}</td>
                  <td className="py-2.5 pr-4 text-right text-slate-200">{t.rag_supply_chain_risk.toFixed(4)}</td>
                  <td className="py-2.5 pr-4 text-right text-slate-200">{t.rag_regulatory_risk.toFixed(4)}</td>
                  <td className="py-2.5 pr-4 text-right text-slate-200">
                    {t.rag_margin_liquidity_pressure.toFixed(4)}
                  </td>
                  <td className="py-2.5 text-right text-slate-200">
                    {t.rag_demand_guidance_uncertainty.toFixed(4)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
