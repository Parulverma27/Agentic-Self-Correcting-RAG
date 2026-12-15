import React, { useState, useEffect } from 'react';
import Sidebar from './components/Sidebar';
import Header from './components/Header';
import AcademicBanner from './components/AcademicBanner';
import { checkBackendHealth } from './services/api';

import DashboardView from './views/DashboardView';
import DocQAView from './views/DocQAView';
import StrategiesView from './views/StrategiesView';
import ResultsView from './views/ResultsView';
import EvaluationView from './views/EvaluationView';

const TAB_ALIASES = {
  overview: 'overview',
  dashboard: 'overview',
  playground: 'playground',
  docqa: 'playground',
  demo: 'playground',
  documents: 'playground',
  strategies: 'strategies',
  benchmarks: 'benchmarks',
  results: 'benchmarks',
  datasets: 'benchmarks',
  reports: 'benchmarks',
  evaluation: 'evaluation'
};

export default function App() {
  const resolveTab = (raw) => {
    const clean = (raw || '').replace(/^#\/?/, '').trim().toLowerCase();
    return TAB_ALIASES[clean] || 'overview';
  };

  const [activeTab, setActiveTab] = useState(() =>
    typeof window !== 'undefined' ? resolveTab(window.location.hash) : 'overview'
  );
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);
  const [backendOnline, setBackendOnline] = useState(false);
  const [playgroundStrategy, setPlaygroundStrategy] = useState('cross_encoder');

  useEffect(() => {
    checkBackendHealth().then((res) => {
      setBackendOnline(Boolean(res && res.status === 'healthy'));
    });

    const handleHashChange = () => {
      setActiveTab(resolveTab(window.location.hash));
    };
    window.addEventListener('hashchange', handleHashChange);
    return () => window.removeEventListener('hashchange', handleHashChange);
  }, []);

  const handleTabChange = (tab) => {
    const normalized = TAB_ALIASES[tab] || 'overview';
    setActiveTab(normalized);
    if (typeof window !== 'undefined') {
      window.location.hash = `#/${normalized}`;
    }
  };

  const handleTryStrategy = (strategyId) => {
    setPlaygroundStrategy(strategyId);
    handleTabChange('playground');
  };

  const renderActiveView = () => {
    switch (activeTab) {
      case 'overview':
        return <DashboardView onNavigate={handleTabChange} />;
      case 'playground':
        return <DocQAView initialStrategy={playgroundStrategy} />;
      case 'strategies':
        return <StrategiesView onTryStrategy={handleTryStrategy} onNavigate={handleTabChange} />;
      case 'benchmarks':
        return <ResultsView />;
      case 'evaluation':
        return <EvaluationView onComplete={() => handleTabChange('benchmarks')} />;
      default:
        return <DashboardView onNavigate={handleTabChange} />;
    }
  };

  return (
    <div className="app-layout">
      {/* Mobile Sidebar Backdrop */}
      <div
        className={`sidebar-backdrop ${isSidebarOpen ? 'open' : ''}`}
        onClick={() => setIsSidebarOpen(false)}
        aria-hidden="true"
      />

      {/* Sidebar Navigation */}
      <Sidebar
        activeTab={activeTab}
        setActiveTab={handleTabChange}
        isOpen={isSidebarOpen}
        onClose={() => setIsSidebarOpen(false)}
      />

      {/* Main Workspace */}
      <div className="main-wrapper">
        <Header
          activeTab={activeTab}
          backendOnline={backendOnline}
          onMenuClick={() => setIsSidebarOpen(true)}
        />

        <main className="content-area">
          {renderActiveView()}

          {/* Academic Banner Footer */}
          <AcademicBanner />
        </main>
      </div>
    </div>
  );
}
