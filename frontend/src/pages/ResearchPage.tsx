import { useCallback, useEffect, useState } from 'react';
import { BarChart3, Lock, Loader2, ShieldCheck } from 'lucide-react';
import { fetchResearchSummary } from '../api/client';
import type { ResearchSummaryResponse } from '../api/client';

interface BaselineMetricRow {
  rmse: number;
  mae: number;
  r2_vs_zero_benchmark: number;
  directional_accuracy: number;
  spearman_ic: number;
}

interface HarMetricRow {
  mae: number;
  rmse: number;
  qlike: number;
}

interface PortfolioVariant {
  name: string;
  full_period_5bps?: {
    net?: {
      cagr: number;
      annualized_vol: number;
      sharpe_ratio: number;
      max_drawdown: number;
    };
    annualized_turnover: number;
    cost_drag_bps: number;
    rebal_percentage: number;
  };
}

interface HoldoutStrategy {
  name: string;
  net_metrics?: {
    cumulative_return: number;
    cagr: number;
    annualized_vol: number;
    sharpe_ratio: number;
    max_drawdown: number;
  };
  annualized_turnover: number;
  cost_drag_bps: number;
}

export function ResearchPage() {
  const [includeHoldout, setIncludeHoldout] = useState<boolean>(false);
  const [data, setData] = useState<ResearchSummaryResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  const loadSummary = useCallback(async (withHoldout: boolean) => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetchResearchSummary(withHoldout);
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load research summary');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadSummary(false);
  }, [loadSummary]);

  const handleHoldoutToggle = (checked: boolean) => {
    setIncludeHoldout(checked);
    void loadSummary(checked);
  };

  if (loading && !data) {
    return (
      <div className="flex items-center gap-2 text-sm text-slate-400 py-12">
        <Loader2 className="h-4 w-4 animate-spin" />
        Loading Phase 1–2 validation reports...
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

  const fullWindow = (data.phase1_baseline?.full_walk_forward_window ?? {}) as Record<
    string,
    BaselineMetricRow
  >;
  const harAssets = (data.phase2_har_rv?.results_by_asset ?? {}) as Record<
    string,
    { asset?: string; track_full_tier2_750?: Record<string, HarMetricRow> }
  >;
  const p24Variants = (
    (
      (data.phase2_portfolio?.experiments as Record<string, unknown> | undefined)
        ?.har_rv_vol_targeted_15pct as Record<string, unknown> | undefined
    )?.variants ?? {}
  ) as Record<string, PortfolioVariant>;

  const holdoutStrategies = (data.phase2_holdout?.strategies ?? {}) as Record<string, HoldoutStrategy>;
  const holdoutMeta = (data.phase2_holdout?.metadata ?? {}) as {
    holdout_window?: string;
    n_realized_sessions?: number;
    total_holdout_sessions?: number;
  };

  return (
    <div className="space-y-6">
      {/* Architecture & Post-Mortem */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="rounded-xl bg-[#111827] border border-amber-500/30 p-5 space-y-2">
          <h3 className="text-sm font-semibold text-amber-300">
            Phase 1 Post-Mortem: Why Return Thresholds Failed
          </h3>
          <ul className="text-xs text-slate-300 space-y-1.5 list-disc pl-4">
            <li>High-frequency daily equity returns are dominated by driftless noise (`Naive Zero` achieved lowest RMSE).</li>
            <li>Mean-reversion bias in linear predictors + static thresholds (`k = 0.75`) caused severe cash drag during rallies.</li>
            <li>Tabular FinBERT scores suffered &gt;91% temporal sparsity across 451 sessions (0 splits across all 251 HGB folds).</li>
          </ul>
        </div>
        <div className="rounded-xl bg-[#111827] border border-emerald-500/30 p-5 space-y-2">
          <h3 className="text-sm font-semibold text-emerald-300">
            Phase 2 Pivot: HAR-RV & 15% Vol-Targeting + 5% Band
          </h3>
          <ul className="text-xs text-slate-300 space-y-1.5 list-disc pl-4">
            <li>Replaced directional return forecasts with Corsi (2009) HAR-RV range-based Garman-Klass volatility forecasting.</li>
            <li>15% Volatility-Targeted Equal-Risk-Contribution (AAPL / SPY / Cash) dynamically adjusts risk exposure.</li>
            <li>Adding a 5% no-trade band cuts turnover and fee drag while improving net Sharpe in Tier 2.</li>
          </ul>
        </div>
      </section>

      {/* 3-Tier Split */}
      <section className="rounded-xl bg-[#111827] border border-slate-800 p-5">
        <h3 className="text-sm font-semibold text-white mb-3 flex items-center gap-2">
          <BarChart3 className="h-4 w-4 text-sky-400" />
          Chronological 3-Tier Partition Architecture
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400 text-left">
                <th className="py-2 pr-4">Partition</th>
                <th className="py-2 pr-4">Indices</th>
                <th className="py-2 pr-4 text-right">Sessions</th>
                <th className="py-2">Role</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 tabular-nums">
              {data.chronological_split.map((row) => (
                <tr key={row.partition}>
                  <td className="py-2.5 pr-4 font-medium text-white">{row.partition}</td>
                  <td className="py-2.5 pr-4 text-slate-300">{row.indices}</td>
                  <td className="py-2.5 pr-4 text-right text-sky-300 font-semibold">{row.sessions}</td>
                  <td className="py-2.5 text-slate-400">{row.role}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Phase 1 Baseline Table */}
      <section className="rounded-xl bg-[#111827] border border-slate-800 p-5">
        <h3 className="text-sm font-semibold text-white mb-3">
          Frozen Phase 1 Walk-Forward Return Baselines (250 Sessions)
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="border-b border-slate-800 text-slate-400 text-left">
                <th className="py-2 pr-4">Model</th>
                <th className="py-2 pr-4 text-right">RMSE</th>
                <th className="py-2 pr-4 text-right">MAE</th>
                <th className="py-2 pr-4 text-right">R² vs Zero</th>
                <th className="py-2 pr-4 text-right">Dir. Accuracy</th>
                <th className="py-2 text-right">Spearman IC</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/60 tabular-nums">
              {[
                ['naive_zero', 'Naive Zero'],
                ['naive_lag', 'Naive Lag'],
                ['ridge_tech', 'Ridge Tech'],
                ['hgb_tech', 'HGB Tech'],
                ['ridge_hybrid', 'Ridge Hybrid'],
                ['hgb_hybrid', 'HGB Hybrid'],
              ].map(([key, label]) => {
                const m = fullWindow[key];
                if (!m) return null;
                return (
                  <tr key={key}>
                    <td className="py-2 pr-4 font-medium text-white">{label}</td>
                    <td className="py-2 pr-4 text-right text-slate-200">{m.rmse.toFixed(5)}</td>
                    <td className="py-2 pr-4 text-right text-slate-200">{m.mae.toFixed(5)}</td>
                    <td className="py-2 pr-4 text-right text-slate-300">{m.r2_vs_zero_benchmark.toFixed(4)}</td>
                    <td className="py-2 pr-4 text-right text-sky-300">
                      {(m.directional_accuracy * 100).toFixed(1)}%
                    </td>
                    <td className="py-2 text-right text-slate-300">{m.spearman_ic.toFixed(4)}</td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Gate P2.2 & Gate P2.4 */}
      <section className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <div className="xl:col-span-5 rounded-xl bg-[#111827] border border-slate-800 p-5">
          <h3 className="text-sm font-semibold text-white mb-3">
            Gate P2.2 — HAR-RV Volatility (Tier 2, 750 Sessions)
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400 text-left">
                  <th className="py-2 pr-3">Asset</th>
                  <th className="py-2 pr-3">Model</th>
                  <th className="py-2 pr-3 text-right">RMSE</th>
                  <th className="py-2 text-right">QLIKE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 tabular-nums">
                {['aapl', 'spy'].flatMap((ak) => {
                  const block = harAssets[ak];
                  const track = block?.track_full_tier2_750 ?? {};
                  return [
                    ['persistence', 'Persistence'],
                    ['rolling_20', 'Rolling-20'],
                    ['har_rv_vol_primary', 'HAR-RV Vol'],
                  ].map(([mk, ml]) => {
                    const row = track[mk];
                    if (!row) return null;
                    return (
                      <tr key={`${ak}-${mk}`}>
                        <td className="py-2 pr-3 font-semibold text-slate-200">
                          {block?.asset ?? ak.toUpperCase()}
                        </td>
                        <td className="py-2 pr-3 text-slate-300">{ml}</td>
                        <td className="py-2 pr-3 text-right text-slate-200">{row.rmse.toFixed(5)}</td>
                        <td className="py-2 text-right text-emerald-300">{row.qlike.toFixed(4)}</td>
                      </tr>
                    );
                  });
                })}
              </tbody>
            </table>
          </div>
        </div>

        <div className="xl:col-span-7 rounded-xl bg-[#111827] border border-slate-800 p-5">
          <h3 className="text-sm font-semibold text-white mb-3">
            Gate P2.4 — Turnover Dampening Comparison (Tier 2, 5 bps Fee)
          </h3>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400 text-left">
                  <th className="py-2 pr-3">Strategy Variant</th>
                  <th className="py-2 pr-3 text-right">Net CAGR</th>
                  <th className="py-2 pr-3 text-right">Net Sharpe</th>
                  <th className="py-2 pr-3 text-right">Max DD</th>
                  <th className="py-2 pr-3 text-right">Turnover</th>
                  <th className="py-2 text-right">Cost Drag</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 tabular-nums">
                {['control_daily', 'band_1pct', 'band_2pct', 'band_5pct', 'weekly_wed', 'weekly_fri'].map(
                  (vk) => {
                    const v = p24Variants[vk];
                    const fp = v?.full_period_5bps;
                    const net = fp?.net;
                    if (!fp || !net) return null;
                    const isChampion = vk === 'band_5pct';
                    return (
                      <tr key={vk} className={isChampion ? 'bg-emerald-500/10' : ''}>
                        <td className="py-2 pr-3 font-medium text-white">{v.name}</td>
                        <td className="py-2 pr-3 text-right text-slate-200">
                          {(net.cagr * 100).toFixed(2)}%
                        </td>
                        <td className="py-2 pr-3 text-right font-semibold text-emerald-300">
                          {net.sharpe_ratio.toFixed(3)}
                        </td>
                        <td className="py-2 pr-3 text-right text-rose-300">
                          {(net.max_drawdown * 100).toFixed(2)}%
                        </td>
                        <td className="py-2 pr-3 text-right text-slate-300">
                          {fp.annualized_turnover.toFixed(2)}x
                        </td>
                        <td className="py-2 text-right text-slate-300">
                          {fp.cost_drag_bps.toFixed(1)} bps
                        </td>
                      </tr>
                    );
                  },
                )}
              </tbody>
            </table>
          </div>
        </div>
      </section>

      {/* Opt-In Gate P2.5 Holdout Toggle */}
      <section className="rounded-xl bg-[#111827] border border-slate-800 p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-2.5">
            <Lock className="h-4 w-4 text-amber-400" />
            <div>
              <h3 className="text-sm font-semibold text-white">
                Gate P2.5 — Single-Shot Sealed Holdout Result
              </h3>
              <p className="text-xs text-slate-400">
                Opt-in read-only summary (`include_holdout=true`). Zero Tier 3 parquet rows accessed.
              </p>
            </div>
          </div>

          <label className="inline-flex items-center gap-2.5 cursor-pointer text-xs font-medium text-slate-200">
            <input
              type="checkbox"
              checked={includeHoldout}
              onChange={(e) => handleHoldoutToggle(e.target.checked)}
              className="h-4 w-4 accent-amber-400 rounded"
            />
            Show Single-Shot Sealed Holdout Result
          </label>
        </div>

        {includeHoldout && data.holdout_included && data.phase2_holdout && (
          <div className="space-y-3 pt-2 border-t border-slate-800">
            <div className="inline-flex items-center gap-1.5 text-xs text-emerald-300">
              <ShieldCheck className="h-4 w-4" />
              Window: {holdoutMeta.holdout_window} ({holdoutMeta.n_realized_sessions}/
              {holdoutMeta.total_holdout_sessions} realized sessions)
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs">
                <thead>
                  <tr className="border-b border-slate-800 text-slate-400 text-left">
                    <th className="py-2 pr-3">Strategy</th>
                    <th className="py-2 pr-3 text-right">Net Cum. Return</th>
                    <th className="py-2 pr-3 text-right">Net CAGR</th>
                    <th className="py-2 pr-3 text-right">Net Vol</th>
                    <th className="py-2 pr-3 text-right">Net Sharpe</th>
                    <th className="py-2 pr-3 text-right">Max DD</th>
                    <th className="py-2 text-right">Cost Drag</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 tabular-nums">
                  {[
                    'har_rv_vol_targeted_15pct_band_5pct',
                    'har_rv_vol_targeted_15pct_daily_control',
                    'buy_and_hold_spy',
                    'buy_and_hold_aapl',
                    'equal_weight_50_50',
                  ].map((sk) => {
                    const s = holdoutStrategies[sk];
                    const nm = s?.net_metrics;
                    if (!s || !nm) return null;
                    return (
                      <tr
                        key={sk}
                        className={sk === 'har_rv_vol_targeted_15pct_band_5pct' ? 'bg-emerald-500/10' : ''}
                      >
                        <td className="py-2 pr-3 font-medium text-white">{s.name}</td>
                        <td className="py-2 pr-3 text-right text-slate-200">
                          {(nm.cumulative_return * 100).toFixed(2)}%
                        </td>
                        <td className="py-2 pr-3 text-right text-slate-200">
                          {(nm.cagr * 100).toFixed(2)}%
                        </td>
                        <td className="py-2 pr-3 text-right text-slate-300">
                          {(nm.annualized_vol * 100).toFixed(2)}%
                        </td>
                        <td className="py-2 pr-3 text-right font-semibold text-emerald-300">
                          {nm.sharpe_ratio.toFixed(3)}
                        </td>
                        <td className="py-2 pr-3 text-right text-rose-300">
                          {(nm.max_drawdown * 100).toFixed(2)}%
                        </td>
                        <td className="py-2 text-right text-slate-300">
                          {s.cost_drag_bps.toFixed(1)} bps
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
