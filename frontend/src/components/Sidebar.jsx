import React from 'react';
import {
  LayoutDashboard,
  Play,
  SlidersHorizontal,
  BarChart3,
  FlaskConical,
  GraduationCap,
  Cpu,
  X
} from 'lucide-react';

const NAV_ITEMS = [
  {
    id: 'overview',
    label: 'Overview',
    subtitle: 'Pipeline & key findings',
    icon: LayoutDashboard
  },
  {
    id: 'playground',
    label: 'Live Playground',
    subtitle: 'Doc Q&A & strategy compare',
    icon: Play
  },
  {
    id: 'strategies',
    label: 'Strategies',
    subtitle: 'How the 6 graders work',
    icon: SlidersHorizontal
  },
  {
    id: 'benchmarks',
    label: 'Benchmarks & Audit',
    subtitle: 'Results, retries & gold data',
    icon: BarChart3
  },
  {
    id: 'evaluation',
    label: 'Run Evaluation',
    subtitle: 'Live backend benchmark',
    icon: Cpu
  }
];

export default function Sidebar({ activeTab, setActiveTab, isOpen = false, onClose }) {
  return (
    <aside className={`sidebar ${isOpen ? 'open' : ''}`}>
      <div>
        {/* Brand Logo Header */}
        <div className="sidebar-logo-area">
          <div className="logo-icon-box">
            <FlaskConical size={20} strokeWidth={2.4} />
          </div>
          <div>
            <div className="logo-text-title">RAGLab</div>
            <div className="logo-text-subtitle">Corrective RAG Benchmark</div>
          </div>
          {onClose && (
            <button
              type="button"
              className="sidebar-close-btn"
              onClick={onClose}
              aria-label="Close navigation menu"
            >
              <X size={18} />
            </button>
          )}
        </div>

        {/* Navigation List */}
        <nav className="sidebar-nav" aria-label="Main navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                id={`nav-${item.id}`}
                type="button"
                className={`sidebar-nav-item ${isActive ? 'active' : ''}`}
                style={{ alignItems: 'flex-start', paddingTop: '11px', paddingBottom: '11px' }}
                onClick={() => {
                  setActiveTab(item.id);
                  if (onClose) onClose();
                }}
              >
                <Icon size={17} strokeWidth={isActive ? 2.2 : 1.9} style={{ marginTop: '2px', flexShrink: 0 }} />
                <div style={{ display: 'flex', flexDirection: 'column', textAlign: 'left', lineHeight: 1.25 }}>
                  <span>{item.label}</span>
                  <span
                    style={{
                      fontSize: '11px',
                      fontWeight: 400,
                      color: isActive ? 'rgba(255,255,255,0.78)' : '#64748b',
                      marginTop: '2px'
                    }}
                  >
                    {item.subtitle}
                  </span>
                </div>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Project Card at Bottom */}
      <div className="sidebar-project-card">
        <div className="sidebar-project-label">
          <GraduationCap size={14} />
          <span>Empirical Study</span>
        </div>
        <p className="sidebar-project-desc">
          Controlled evaluation of relevance-grading strategies, self-correction retries, and NLI faithfulness in CRAG.
        </p>
      </div>
    </aside>
  );
}
