import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  ArrowDownRight,
  ArrowUpRight,
  CheckCircle2,
  Loader2,
  Play,
  XCircle,
} from 'lucide-react';
import { postPredict } from '../api/client';
import type { PredictResponse } from '../api/client';

const QUICK_TICKERS_LIVE = ['AAPL', 'MSFT', 'NVDA', 'SPY', 'QQQ'];
const QUICK_TICKERS_OFFLINE = ['AAPL', 'SPY', 'QQQ'];

const HORIZONS = [
  { label: '1D', days: 1, tag: 'Near' },
  { label: '3D', days: 3, tag: 'Near' },
  { label: '5D', days: 5, tag: 'Near' },
  { label: '20D', days: 20, tag: 'Far (1M)' },
  { label: '60D', days: 60, tag: 'Far (1Q)' },
];

export function PredictorPage() {
  const [useLiveData, setUseLiveData] = useState<boolean>(true);
  const [ticker, setTicker] = useState<string>('AAPL');
  const [customInput, setCustomInput] = useState<string>('');
  const [horizonDays, setHorizonDays] = useState<number>(5);
  const [asOfDate, setAsOfDate] = useState<string>('2025-05-01');

  const [data, setData] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const effectiveTicker = useMemo(() => {
    const trimmed = customInput.trim().toUpperCase();
    return useLiveData && trimmed ? trimmed : ticker;
  }, [customInput, ticker, useLiveData]);

  const runPrediction = useCallback(
    async (
      targetTicker: string,
      targetHorizon: number,
      targetLive: boolean,
      targetAsOf: string,
    ) => {
      setLoading(true);
      setError(null);
      try {
        const resp = await postPredict({
          ticker: targetTicker,
          horizon_days: targetHorizon,
          use_live_data: targetLive,
          as_of_date: targetLive ? null : targetAsOf,
        });
        setData(resp);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Prediction request failed');
      } finally {
        setLoading(false);
      }
    },
    [],
  );

  useEffect(() => {
    void runPrediction('AAPL', 5, true, '2025-05-01');
  }, [runPrediction]);

  const handleModeSwitch = (live: boolean) => {
    setUseLiveData(live);
    const nextTicker = !live && !QUICK_TICKERS_OFFLINE.includes(ticker) ? 'AAPL' : ticker;
    if (!live) {
      setCustomInput('');
      setTicker(nextTicker);
    }
    void runPrediction(nextTicker, horizonDays, live, asOfDate);
  };

  const handleQuickTicker = (sym: string) => {
    setCustomInput('');
    setTicker(sym);
    void runPrediction(sym, horizonDays, useLiveData, asOfDate);
  };

  const handleHorizonSelect = (days: number) => {
    setHorizonDays(days);
    void runPrediction(effectiveTicker, days, useLiveData, asOfDate);
  };

  const chartData = useMemo(() => {
    if (!data) return [];
    return data.price_series.map((p) => ({
      ...p,
      bandRange:
        p.lower_band !== null && p.upper_band !== null ? [p.lower_band, p.upper_band] : undefined,
    }));
  }, [data]);

  const isUp = data?.direction === 'UP';
  const currencySymbol = data?.currency_symbol || '$';
  const callConfidence = data
    ? isUp
      ? data.up_probability_pct
      : Number((100 - data.up_probability_pct).toFixed(2))
    : 0;

  return (
    <div className="space-y-6">
      {/* Control Panel */}
      <section className="rounded-xl bg-[#111827] border border-slate-800 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-lg font-semibold text-white">Stock Direction Predictor</h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Expanding-window Ridge + HistGradientBoostingClassifier with strict zero look-ahead (`Date + h &lt;= as_of_date`).
            </p>
          </div>

          <div className="inline-flex rounded-lg bg-[#0B0F19] p-1 border border-slate-800">
            <button
              type="button"
              onClick={() => handleModeSwitch(true)}
              className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors cursor-pointer ${
                useLiveData ? 'bg-sky-500 text-slate-950' : 'text-slate-400 hover:text-white'
              }`}
            >
              Live Market (Latest Data)
            </button>
            <button
              type="button"
              onClick={() => handleModeSwitch(false)}
              className={`px-3 py-1.5 rounded-md text-xs font-medium transition-colors cursor-pointer ${
                !useLiveData ? 'bg-amber-400 text-slate-950' : 'text-slate-400 hover:text-white'
              }`}
            >
              Historical Back-Check (Tier 1–2)
            </button>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-end">
          {/* Quick-pick tickers & custom input */}
          <div className="md:col-span-5 space-y-2">
            <label className="block text-xs font-medium text-slate-400">
              {useLiveData ? 'Quick-Pick or Any Custom Symbol' : 'Offline Tier 1–2 Symbol'}
            </label>
            <div className="flex flex-wrap gap-1.5">
              {(useLiveData ? QUICK_TICKERS_LIVE : QUICK_TICKERS_OFFLINE).map((sym) => {
                const active = effectiveTicker === sym;
                return (
                  <button
                    key={sym}
                    type="button"
                    onClick={() => handleQuickTicker(sym)}
                    className={`px-2.5 py-1.5 rounded-md text-xs font-semibold border transition-colors cursor-pointer ${
                      active
                        ? 'bg-sky-500/20 border-sky-500/60 text-sky-300'
                        : 'bg-[#0B0F19] border-slate-800 text-slate-300 hover:border-slate-700'
                    }`}
                  >
                    {sym}
                  </button>
                );
              })}
            </div>
            {useLiveData && (
              <input
                type="text"
                value={customInput}
                onChange={(e) => setCustomInput(e.target.value)}
                placeholder="Custom ticker (e.g., TSLA, RELIANCE.NS, TCS.NS)"
                className="w-full rounded-lg bg-[#0B0F19] border border-slate-800 px-3 py-2 text-sm text-white placeholder-slate-500 focus:outline-none focus:border-sky-500"
              />
            )}
          </div>

          {/* Horizon Selector */}
          <div className="md:col-span-4 space-y-2">
            <label className="block text-xs font-medium text-slate-400">Forecast Horizon</label>
            <div className="grid grid-cols-5 gap-1.5">
              {HORIZONS.map((h) => {
                const active = horizonDays === h.days;
                return (
                  <button
                    key={h.days}
                    type="button"
                    onClick={() => handleHorizonSelect(h.days)}
                    className={`py-2 px-1 rounded-lg border text-center transition-colors cursor-pointer ${
                      active
                        ? 'bg-sky-500/20 border-sky-500/60 text-white'
                        : 'bg-[#0B0F19] border-slate-800 text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    <div className="text-xs font-semibold">{h.label}</div>
                    <div className="text-[10px] text-slate-500">{h.tag}</div>
                  </button>
                );
              })}
            </div>
          </div>

          {/* Cutoff + Run */}
          <div className="md:col-span-3 flex gap-2 items-end">
            {!useLiveData && (
              <div className="flex-1 space-y-1.5">
                <label className="block text-xs font-medium text-slate-400">Cutoff Date</label>
                <input
                  type="date"
                  value={asOfDate}
                  min="2022-01-01"
                  max="2025-08-05"
                  onChange={(e) => setAsOfDate(e.target.value)}
                  className="w-full rounded-lg bg-[#0B0F19] border border-slate-800 px-2.5 py-2 text-xs text-white focus:outline-none focus:border-sky-500"
                />
              </div>
            )}
            <button
              type="button"
              disabled={loading}
              onClick={() => void runPrediction(effectiveTicker, horizonDays, useLiveData, asOfDate)}
              className="flex-1 inline-flex items-center justify-center gap-2 rounded-lg bg-sky-500 hover:bg-sky-400 disabled:opacity-60 text-slate-950 font-semibold text-sm px-4 py-2 transition-colors cursor-pointer"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
              Run Prediction
            </button>
          </div>
        </div>
      </section>

      {error && (
        <div className="rounded-xl bg-rose-500/10 border border-rose-500/40 px-4 py-3 text-sm text-rose-300">
          {error}
        </div>
      )}

      {data && (
        <>
          {/* Hero KPI Cards */}
          <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
            <div className="rounded-xl bg-[#111827] border border-slate-800 p-5">
              <div className="text-xs text-slate-400">
                Predicted Direction ({data.ticker} · {data.horizon_days}D)
              </div>
              <div className="mt-2 flex items-center gap-2">
                <span
                  className={`text-2xl font-bold tracking-tight inline-flex items-center gap-1.5 ${
                    isUp ? 'text-emerald-400' : 'text-rose-400'
                  }`}
                >
                  {isUp ? 'UP ▲' : 'DOWN ▼'}
                  {isUp ? (
                    <ArrowUpRight className="h-6 w-6" />
                  ) : (
                    <ArrowDownRight className="h-6 w-6" />
                  )}
                </span>
              </div>
              <div className="mt-1.5 text-xs text-slate-400 tabular-nums">
                {data.horizon_regime} · As-Of {data.as_of_date}
              </div>
            </div>

            <div className="rounded-xl bg-[#111827] border border-slate-800 p-5">
              <div className="text-xs text-slate-400">Directional Confidence</div>
              <div className="mt-2 text-2xl font-bold text-white tabular-nums">
                {callConfidence.toFixed(1)}%
              </div>
              <div className="mt-1.5 text-xs text-slate-400 tabular-nums">
                UP Probability: {data.up_probability_pct.toFixed(2)}% ({data.train_samples} samples)
              </div>
            </div>

            <div className="rounded-xl bg-[#111827] border border-slate-800 p-5">
              <div className="text-xs text-slate-400">Expected Return & Price Target</div>
              <div
                className={`mt-2 text-2xl font-bold tabular-nums ${
                  data.expected_return_pct >= 0 ? 'text-emerald-400' : 'text-rose-400'
                }`}
              >
                {data.expected_return_pct >= 0 ? '+' : ''}
                {data.expected_return_pct.toFixed(2)}%
              </div>
              <div className="mt-1.5 text-xs text-slate-400 tabular-nums">
                Target {currencySymbol}
                {data.expected_price_target.toFixed(2)} (Close {currencySymbol}
                {data.current_close.toFixed(2)})
              </div>
            </div>

            <div className="rounded-xl bg-[#111827] border border-slate-800 p-5">
              <div className="text-xs text-slate-400">±1σ Volatility Range</div>
              <div className="mt-2 text-2xl font-bold text-sky-300 tabular-nums">
                {currencySymbol}
                {data.volatility_band_low.toFixed(2)} – {currencySymbol}
                {data.volatility_band_high.toFixed(2)}
              </div>
              <div className="mt-1.5 text-xs text-slate-400 tabular-nums">
                Ann. Realized Vol: {data.annualized_volatility_pct.toFixed(1)}%
              </div>
            </div>
          </section>

          {/* Historical Back-Check Verification Banner */}
          {!useLiveData && (
            <section className="rounded-xl bg-[#111827] border border-slate-800 p-4 flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-3">
                {data.prediction_correct === true ? (
                  <CheckCircle2 className="h-6 w-6 text-emerald-400 shrink-0" />
                ) : data.prediction_correct === false ? (
                  <XCircle className="h-6 w-6 text-rose-400 shrink-0" />
                ) : null}
                <div>
                  <div className="text-sm font-semibold text-white">
                    {data.actual_return_pct !== null
                      ? `Actual ${data.horizon_days}D Outcome (${data.actual_exit_date}): ${data.actual_direction} (${
                          data.actual_return_pct >= 0 ? '+' : ''
                        }${data.actual_return_pct.toFixed(2)}%)`
                      : `Exit extends beyond Tier 2 cutoff (2025-08-10); Tier 3 holdout remains sealed`}
                  </div>
                  <div className="text-xs text-slate-400 tabular-nums">
                    {data.actual_exit_close !== null
                      ? `Exit Close: ${currencySymbol}${data.actual_exit_close.toFixed(2)} · Max Training Target <= ${data.max_train_target_date}`
                      : `Max Training Target <= ${data.max_train_target_date}`}
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-3">
                {data.prediction_correct !== null && (
                  <span
                    className={`px-3 py-1 rounded-full text-xs font-semibold border ${
                      data.prediction_correct
                        ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300'
                        : 'bg-rose-500/15 border-rose-500/40 text-rose-300'
                    }`}
                  >
                    {data.prediction_correct ? 'HIT ✓' : 'MISS ✗'}
                  </span>
                )}
                <span className="px-3 py-1 rounded-full text-xs font-medium bg-slate-800 border border-slate-700 text-slate-200 tabular-nums">
                  60-Session Rolling Hit Rate:{' '}
                  {data.rolling_60d_hit_rate_pct !== null
                    ? `${data.rolling_60d_hit_rate_pct.toFixed(1)}%`
                    : 'N/A'}
                </span>
              </div>
            </section>
          )}

          {/* Chart & Feature Drivers */}
          <section className="grid grid-cols-1 xl:grid-cols-12 gap-6">
            <div className="xl:col-span-7 rounded-xl bg-[#111827] border border-slate-800 p-5">
              <div className="flex items-center justify-between mb-4">
                <div>
                  <h3 className="text-sm font-semibold text-white">
                    {data.ticker} Price History & {data.horizon_days}D ±1σ Confidence Cone
                  </h3>
                  <p className="text-xs text-slate-400">
                    90-session close trajectory anchored to forecast target & ±1σ band
                  </p>
                </div>
              </div>
              <div className="h-80 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ComposedChart data={chartData} margin={{ top: 10, right: 16, bottom: 0, left: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1f2937" />
                    <XAxis dataKey="date" tick={{ fill: '#94a3b8', fontSize: 11 }} minTickGap={24} />
                    <YAxis
                      domain={['auto', 'auto']}
                      tick={{ fill: '#94a3b8', fontSize: 11 }}
                      tickFormatter={(v: number) => `${currencySymbol}${v.toFixed(0)}`}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#0B0F19',
                        borderColor: '#334155',
                        borderRadius: '0.5rem',
                        fontSize: '12px',
                      }}
                      formatter={(value) =>
                        typeof value === 'number' ? `${currencySymbol}${value.toFixed(2)}` : ''
                      }
                    />
                    <Area
                      type="monotone"
                      dataKey="upper_band"
                      stroke="#38bdf8"
                      strokeDasharray="4 4"
                      fill="#38bdf8"
                      fillOpacity={0.12}
                      name="Upper Band (+1σ)"
                      connectNulls
                    />
                    <Area
                      type="monotone"
                      dataKey="lower_band"
                      stroke="#38bdf8"
                      strokeDasharray="4 4"
                      fill="#0B0F19"
                      fillOpacity={0.05}
                      name="Lower Band (-1σ)"
                      connectNulls
                    />
                    <Line
                      type="monotone"
                      dataKey="close"
                      stroke="#e2e8f0"
                      strokeWidth={2}
                      dot={false}
                      name="Historical Close"
                    />
                    <Line
                      type="monotone"
                      dataKey="target_price"
                      stroke={isUp ? '#34d399' : '#fb7185'}
                      strokeWidth={2.5}
                      dot={{ r: 4 }}
                      name="Target Price"
                      connectNulls
                    />
                  </ComposedChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="xl:col-span-5 rounded-xl bg-[#111827] border border-slate-800 p-5">
              <h3 className="text-sm font-semibold text-white mb-1">
                Technical & SEC Filing Drivers
              </h3>
              <p className="text-xs text-slate-400 mb-3">
                Stationary predictors evaluated strictly at {data.as_of_date}
              </p>
              <div className="overflow-x-auto">
                <table className="w-full text-xs">
                  <thead>
                    <tr className="border-b border-slate-800 text-slate-400 text-left">
                      <th className="py-2 font-medium">Feature</th>
                      <th className="py-2 font-medium text-right">Value</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-800/60 tabular-nums">
                    {Object.entries(data.features).map(([k, v]) => (
                      <tr key={k}>
                        <td className="py-2 text-slate-300">{k}</td>
                        <td className="py-2 text-right font-medium text-white">{v}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
