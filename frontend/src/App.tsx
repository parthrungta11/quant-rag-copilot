import { useEffect, useState } from 'react';
import { fetchHealth } from './api/client';
import type { HealthResponse } from './api/client';
import { Layout } from './components/Layout';
import type { NavTab } from './components/Layout';
import { CopilotPage } from './pages/CopilotPage';
import { PredictorPage } from './pages/PredictorPage';
import { ResearchPage } from './pages/ResearchPage';
import { RiskDriftPage } from './pages/RiskDriftPage';

export function App() {
  const [activeTab, setActiveTab] = useState<NavTab>('predictor');
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchHealth()
      .then((res) => {
        if (active) {
          setHealth(res);
          setHealthError(null);
        }
      })
      .catch((err) => {
        if (active) {
          setHealthError(err instanceof Error ? err.message : 'Backend unavailable');
        }
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <Layout
      activeTab={activeTab}
      onTabChange={setActiveTab}
      health={health}
      healthError={healthError}
    >
      {activeTab === 'predictor' && <PredictorPage />}
      {activeTab === 'copilot' && <CopilotPage />}
      {activeTab === 'drift' && <RiskDriftPage />}
      {activeTab === 'research' && <ResearchPage />}
    </Layout>
  );
}

export default App;
