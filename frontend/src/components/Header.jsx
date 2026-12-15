import React from 'react';
import { Menu, ExternalLink } from 'lucide-react';

const PAGE_META = {
  overview: { label: 'Overview', subtitle: 'Pipeline & verified key findings' },
  playground: { label: 'Live Playground', subtitle: 'Document Q&A & side-by-side strategy compare' },
  strategies: { label: 'Strategies', subtitle: 'How the 6 relevance graders work' },
  benchmarks: { label: 'Benchmarks & Audit', subtitle: 'Audited results, retry honesty & gold dataset' },
  evaluation: { label: 'Run Evaluation', subtitle: 'Live FastAPI benchmark runner' }
};

export default function Header({ activeTab, backendOnline, onMenuClick }) {
  const current = PAGE_META[activeTab] || PAGE_META.overview;

  return (
    <header className="top-header">
      <div className="header-left-group">
        {onMenuClick && (
          <button
            type="button"
            className="mobile-menu-btn"
            onClick={onMenuClick}
            aria-label="Open navigation menu"
          >
            <Menu size={20} />
          </button>
        )}
        <div style={{ minWidth: 0 }}>
          <div
            style={{
              fontSize: '15px',
              fontWeight: 700,
              color: '#0f172a',
              whiteSpace: 'nowrap',
              overflow: 'hidden',
              textOverflow: 'ellipsis'
            }}
          >
            {current.label}
          </div>
          <div
            className="profile-info"
            style={{ fontSize: '11.5px', color: '#64748b', lineHeight: 1.2 }}
          >
            {current.subtitle}
          </div>
        </div>
      </div>

      {/* Right Status & Repo Link */}
      <div className="header-actions" style={{ gap: '10px' }}>
        <div
          title={
            backendOnline
              ? 'Connected to live FastAPI + FAISS + Ollama backend'
              : 'Static frontend running with verified in-browser fallback'
          }
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '7px',
            padding: '6px 12px',
            borderRadius: '9999px',
            fontSize: '12px',
            fontWeight: 600,
            border: backendOnline ? '1px solid #a7f3d0' : '1px solid #e2e8f0',
            background: backendOnline ? '#ecfdf5' : '#f8fafc',
            color: backendOnline ? '#065f46' : '#475569',
            whiteSpace: 'nowrap'
          }}
        >
          <span
            style={{
              width: '7px',
              height: '7px',
              borderRadius: '50%',
              backgroundColor: backendOnline ? '#10b981' : '#f59e0b'
            }}
          />
          <span>{backendOnline ? 'API Connected' : 'Demo Mode'}</span>
        </div>

        <a
          href="https://github.com/Parulverma27/Agentic-Self-Correcting-RAG"
          target="_blank"
          rel="noopener noreferrer"
          className="header-icon-btn"
          style={{
            width: 'auto',
            padding: '0 12px',
            gap: '6px',
            textDecoration: 'none',
            fontSize: '12.5px',
            fontWeight: 600,
            color: '#334155'
          }}
          title="View GitHub Repository"
        >
          <span>GitHub</span>
          <ExternalLink size={14} />
        </a>
      </div>
    </header>
  );
}
