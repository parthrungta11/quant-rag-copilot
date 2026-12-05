import {
  Activity,
  BarChart3,
  FileSearch,
  Lock,
  ShieldCheck,
  TrendingUp,
} from 'lucide-react';
import type { ReactNode } from 'react';
import type { HealthResponse } from '../api/client';

export type NavTab = 'predictor' | 'copilot' | 'drift' | 'research';

interface LayoutProps {
  activeTab: NavTab;
  onTabChange: (tab: NavTab) => void;
  health: HealthResponse | null;
  healthError: string | null;
  children: ReactNode;
}

const NAV_ITEMS: { id: NavTab; label: string; subtitle: string; icon: typeof TrendingUp }[] = [
  {
    id: 'predictor',
    label: 'Direction Predictor',
    subtitle: 'Near & Far UP/DOWN',
    icon: TrendingUp,
  },
  {
    id: 'copilot',
    label: 'SEC Filing Copilot',
    subtitle: 'Point-in-Time RAG',
    icon: FileSearch,
  },
  {
    id: 'drift',
    label: 'Risk Factors & Drift',
    subtitle: 'Item 1A Embeddings',
    icon: Activity,
  },
  {
    id: 'research',
    label: 'Quant & HAR-RV',
    subtitle: 'Phases 1–2 Validation',
    icon: BarChart3,
  },
];

export function Layout({
  activeTab,
  onTabChange,
  health,
  healthError,
  children,
}: LayoutProps) {
  const isOnline = health?.status === 'ok';

  return (
    <div className="min-h-screen bg-[#0B0F19] text-slate-100 flex flex-col lg:flex-row">
      {/* Sidebar */}
      <aside className="w-full lg:w-72 shrink-0 bg-[#111827] border-b lg:border-b-0 lg:border-r border-slate-800/80 flex flex-col">
        <div className="px-6 py-5 border-b border-slate-800/80">
          <div className="flex items-center gap-2.5">
            <div className="h-9 w-9 rounded-lg bg-emerald-500/15 border border-emerald-500/30 flex items-center justify-center text-emerald-400">
              <TrendingUp className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-white">
                Quant RAG Copilot
              </h1>
              <p className="text-xs text-slate-400">Institutional ML Terminal</p>
            </div>
          </div>
        </div>

        <nav className="p-3 flex lg:flex-col gap-1.5 overflow-x-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onTabChange(item.id)}
                className={`flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-left transition-colors shrink-0 lg:shrink cursor-pointer ${
                  active
                    ? 'bg-sky-500/15 border border-sky-500/40 text-white'
                    : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/60 border border-transparent'
                }`}
              >
                <Icon className={`h-4 w-4 shrink-0 ${active ? 'text-sky-400' : 'text-slate-400'}`} />
                <div className="min-w-0">
                  <div className="text-sm font-medium leading-tight">{item.label}</div>
                  <div className="text-[11px] text-slate-500 leading-tight mt-0.5">{item.subtitle}</div>
                </div>
              </button>
            );
          })}
        </nav>

        <div className="hidden lg:block mt-auto p-4 border-t border-slate-800/80 space-y-2.5 text-xs">
          <div className="rounded-lg bg-[#0B0F19] border border-slate-800 p-3 space-y-1.5">
            <div className="flex items-center justify-between">
              <span className="text-slate-400">Backend API</span>
              {isOnline ? (
                <span className="inline-flex items-center gap-1.5 text-emerald-400 font-medium">
                  <span className="h-2 w-2 rounded-full bg-emerald-400 animate-pulse" />
                  Online
                </span>
              ) : (
                <span className="inline-flex items-center gap-1.5 text-rose-400 font-medium">
                  <span className="h-2 w-2 rounded-full bg-rose-400" />
                  Offline
                </span>
              )}
            </div>
            {health && (
              <div className="flex items-center justify-between text-slate-500 tabular-nums">
                <span>Qdrant Vectors</span>
                <span className="text-slate-300">
                  {health.qdrant_points ?? '—'} {health.qdrant_in_memory_fallback ? '(:mem)' : ''}
                </span>
              </div>
            )}
            {healthError && (
              <p className="text-[11px] text-rose-400 break-words">{healthError}</p>
            )}
          </div>
          <div className="flex items-center gap-2 text-slate-500 px-1">
            <Lock className="h-3.5 w-3.5 text-amber-400 shrink-0" />
            <span>Tier 3 Holdout Sealed (&gt; 2025-08-10)</span>
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <div className="flex-1 min-w-0 flex flex-col">
        <header className="h-14 border-b border-slate-800/80 bg-[#0B0F19]/90 backdrop-blur px-6 flex items-center justify-between gap-4">
          <div className="text-sm text-slate-300 font-medium truncate">
            {NAV_ITEMS.find((i) => i.id === activeTab)?.label}
          </div>
          <div className="flex items-center gap-3 text-xs">
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-slate-800/80 border border-slate-700/70 text-slate-300 tabular-nums">
              <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
              Tier 2 Cutoff: {health?.tier2_cutoff_date ?? '2025-08-10'}
            </span>
            <span
              className={`lg:hidden inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full border ${
                isOnline
                  ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-400'
                  : 'bg-rose-500/10 border-rose-500/30 text-rose-400'
              }`}
            >
              {isOnline ? 'API OK' : 'API Down'}
            </span>
          </div>
        </header>

        <main className="flex-1 p-5 lg:p-8 max-w-7xl w-full mx-auto">{children}</main>
      </div>
    </div>
  );
}
