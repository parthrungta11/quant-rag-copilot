import { useCallback, useEffect, useMemo, useState } from 'react';
import { CheckCircle2, FileText, Loader2, Search, ShieldAlert } from 'lucide-react';
import { postCopilotAsk } from '../api/client';
import type { CopilotAskResponse } from '../api/client';

const PRESET_QUERIES = [
  'What are the key supply chain and FX risks?',
  'What regulatory or antitrust proceedings are disclosed?',
  'What margin, cost inflation, or liquidity pressures are discussed?',
];

export function CopilotPage() {
  const [ticker] = useState<string>('AAPL');
  const [asOfDate, setAsOfDate] = useState<string>('2024-11-15');
  const [topK, setTopK] = useState<number>(5);
  const [query, setQuery] = useState<string>(PRESET_QUERIES[0]);

  const [data, setData] = useState<CopilotAskResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const submitQuery = useCallback(
    async (qText: string, cutoff: string, k: number) => {
      if (!qText.trim()) return;
      setLoading(true);
      setError(null);
      try {
        const resp = await postCopilotAsk({
          query: qText.trim(),
          as_of_date: cutoff,
          ticker,
          top_k: k,
        });
        setData(resp);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Copilot query failed');
      } finally {
        setLoading(false);
      }
    },
    [ticker],
  );

  useEffect(() => {
    void submitQuery(PRESET_QUERIES[0], '2024-11-15', 5);
  }, [submitQuery]);

  const maxActionable = useMemo(() => {
    if (!data || data.citations.length === 0) return null;
    return data.citations.reduce(
      (maxDate, c) => (c.actionable_session_date > maxDate ? c.actionable_session_date : maxDate),
      data.citations[0].actionable_session_date,
    );
  }, [data]);

  const leakageOk = Boolean(data && maxActionable && maxActionable <= data.as_of_date);

  return (
    <div className="space-y-6">
      {/* Sticky Controls */}
      <section className="sticky top-0 z-10 rounded-xl bg-[#111827]/95 backdrop-blur border border-slate-800 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-semibold text-white">Temporal SEC Filing Copilot</h2>
            <p className="text-xs text-slate-400">
              Enforces `actionable_session_date &lt;= as_of_date &lt;= 2025-08-10` in Qdrant to guarantee zero future leakage.
            </p>
          </div>
          <span className="text-xs px-2.5 py-1 rounded-md bg-slate-800 text-slate-300 border border-slate-700 font-medium">
            Ticker: {ticker} (SEC EDGAR 10-K / 10-Q / 8-K)
          </span>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-12 gap-3 items-end">
          <div className="md:col-span-3 space-y-1">
            <label className="block text-xs text-slate-400 font-medium">
              As-Of Cutoff Date (2021–2025-08-10)
            </label>
            <input
              type="date"
              value={asOfDate}
              min="2021-01-01"
              max="2025-08-10"
              onChange={(e) => setAsOfDate(e.target.value)}
              className="w-full rounded-lg bg-[#0B0F19] border border-slate-800 px-3 py-2 text-sm text-white focus:outline-none focus:border-sky-500"
            />
          </div>

          <div className="md:col-span-2 space-y-1">
            <label className="block text-xs text-slate-400 font-medium">
              Top-K Citations ({topK})
            </label>
            <input
              type="range"
              min={1}
              max={8}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-full accent-sky-400"
            />
          </div>

          <div className="md:col-span-5 space-y-1">
            <label className="block text-xs text-slate-400 font-medium">Research Question</label>
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') void submitQuery(query, asOfDate, topK);
              }}
              placeholder="Ask about AAPL SEC filings..."
              className="w-full rounded-lg bg-[#0B0F19] border border-slate-800 px-3 py-2 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-sky-500"
            />
          </div>

          <div className="md:col-span-2">
            <button
              type="button"
              disabled={loading}
              onClick={() => void submitQuery(query, asOfDate, topK)}
              className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-sky-500 hover:bg-sky-400 disabled:opacity-60 text-slate-950 font-semibold text-sm px-4 py-2 cursor-pointer"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Search className="h-4 w-4" />}
              Ask
            </button>
          </div>
        </div>

        <div className="flex flex-wrap gap-2">
          {PRESET_QUERIES.map((preset) => (
            <button
              key={preset}
              type="button"
              onClick={() => {
                setQuery(preset);
                void submitQuery(preset, asOfDate, topK);
              }}
              className="text-xs px-3 py-1.5 rounded-lg bg-[#0B0F19] border border-slate-800 text-slate-300 hover:border-sky-500/60 hover:text-white transition-colors cursor-pointer"
            >
              {preset}
            </button>
          ))}
        </div>
      </section>

      {error && (
        <div className="rounded-xl bg-rose-500/10 border border-rose-500/40 px-4 py-3 text-sm text-rose-300 flex items-center gap-2">
          <ShieldAlert className="h-4 w-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {data && (
        <>
          {/* Synthesized Answer + Leakage Proof */}
          <section className="rounded-xl bg-[#111827] border border-slate-800 p-5 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-sm font-semibold text-white">Synthesized Filing Evidence</h3>
              {leakageOk ? (
                <span className="inline-flex items-center gap-1.5 text-xs px-2.5 py-1 rounded-full bg-emerald-500/15 border border-emerald-500/40 text-emerald-300 tabular-nums">
                  <CheckCircle2 className="h-3.5 w-3.5" />
                  Zero Leakage Verified: max actionable ({maxActionable}) &lt;= cutoff ({data.as_of_date})
                </span>
              ) : (
                <span className="text-xs text-slate-400">No citations found on or before {data.as_of_date}</span>
              )}
            </div>
            <pre className="whitespace-pre-wrap font-sans text-sm text-slate-200 leading-relaxed bg-[#0B0F19] border border-slate-800 rounded-lg p-4">
              {data.answer}
            </pre>
          </section>

          {/* Citation Cards */}
          <section className="space-y-3">
            <h3 className="text-sm font-semibold text-slate-300">
              Retrieved Citations ({data.num_citations})
            </h3>
            <div className="grid grid-cols-1 gap-3">
              {data.citations.map((cit) => (
                <div
                  key={`${cit.rank}-${cit.filing_date}-${cit.section}`}
                  className="rounded-xl bg-[#111827] border border-slate-800 p-4 space-y-2"
                >
                  <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="px-2 py-0.5 rounded bg-sky-500/20 text-sky-300 font-semibold tabular-nums">
                        #{cit.rank}
                      </span>
                      <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-slate-800 text-white font-medium">
                        <FileText className="h-3 w-3 text-slate-400" />
                        {cit.form_type}
                      </span>
                      <span className="text-slate-300 font-medium">{cit.section}</span>
                    </div>
                    <div className="flex flex-wrap items-center gap-3 text-slate-400 tabular-nums">
                      <span>Filed: {cit.filing_date}</span>
                      <span className="text-emerald-400">Actionable: {cit.actionable_session_date}</span>
                      <span className="text-sky-300 font-semibold">
                        Score: {cit.score.toFixed(4)}
                      </span>
                    </div>
                  </div>
                  <p className="text-xs text-slate-300 leading-relaxed">{cit.excerpt}</p>
                </div>
              ))}
            </div>
          </section>
        </>
      )}
    </div>
  );
}
