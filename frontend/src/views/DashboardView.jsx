import React from 'react';
import {
  Layers,
  Cpu,
  Database,
  Zap,
  ArrowRight,
  Play,
  BarChart3,
  SlidersHorizontal,
  Search,
  ShieldCheck,
  CheckCircle2,
  AlertTriangle
} from 'lucide-react';
import { initialStats, auditedDefaultResults } from '../data/mockData';

const PIPELINE_STEPS = [
  {
    num: '01',
    title: 'Retrieve Top-k Chunks',
    desc: 'FAISS dense search (all-MiniLM-L6-v2) pulls candidate passages from HotpotQA or Legal corpora.',
    icon: Search,
    color: '#2563eb',
    bg: '#eff6ff'
  },
  {
    num: '02',
    title: 'Grade Relevance',
    desc: 'A pluggable grader (Cross-Encoder, Hybrid Cascade, Cosine, LLM, or CRAG-NLI) scores each chunk.',
    icon: SlidersHorizontal,
    color: '#7c3aed',
    bg: '#f3e8ff'
  },
  {
    num: '03',
    title: 'Abstain or Proceed',
    desc: 'If no chunk passes grading, safely abstain to prevent hallucination instead of guessing.',
    icon: ShieldCheck,
    color: '#059669',
    bg: '#ecfdf5'
  },
  {
    num: '04',
    title: 'Grounded Generation',
    desc: 'Generate a cited answer from accepted chunks only, with DeBERTa-v3 NLI faithfulness checks.',
    icon: CheckCircle2,
    color: '#d97706',
    bg: '#fffbeb'
  }
];

export default function DashboardView({ onNavigate }) {
  return (
    <div className="dashboard-view">
      {/* Hero Banner */}
      <div className="hero-banner">
        <div className="hero-left" style={{ maxWidth: '100%' }}>
          <span
            style={{
              display: 'inline-block',
              fontSize: '11.5px',
              fontWeight: 700,
              textTransform: 'uppercase',
              letterSpacing: '0.06em',
              color: '#4338ca',
              background: 'rgba(255,255,255,0.75)',
              border: '1px solid #c7d2fe',
              padding: '4px 10px',
              borderRadius: '9999px',
              marginBottom: '12px'
            }}
          >
            Empirical Corrective RAG Benchmark • 100% Local & Reproducible
          </span>
          <h1 className="hero-title">
            Which Relevance Grader Actually Works in Corrective RAG?
          </h1>
          <p className="hero-desc" style={{ maxWidth: '720px' }}>
            Standard RAG trusts retrieval blindly. RAGLab isolates the relevance-grading layer across{' '}
            <strong>6 interchangeable strategies</strong>, audits whether iterative retries actually rescue
            failures, and validates faithfulness with pretrained DeBERTa NLI — backed by paired McNemar
            tests and 95% bootstrap confidence intervals.
          </p>
          <div className="toolbar-wrap">
            <button
              id="hero-start-eval-btn"
              type="button"
              className="hero-btn"
              onClick={() => onNavigate('playground')}
            >
              <Play size={16} />
              <span>Open Live Playground</span>
            </button>
            <button
              type="button"
              className="btn-primary"
              style={{
                background: '#ffffff',
                color: '#1e293b',
                border: '1px solid #cbd5e1'
              }}
              onClick={() => onNavigate('benchmarks')}
            >
              <BarChart3 size={16} />
              <span>View Audited Benchmarks</span>
            </button>
          </div>
        </div>
      </div>

      {/* 4-Step How It Works Strip */}
      <div className="card-panel" style={{ marginBottom: '24px' }}>
        <div className="card-header-row" style={{ marginBottom: '14px' }}>
          <div>
            <h3 className="card-heading">How Corrective RAG Works (4-Step Pipeline)</h3>
            <p style={{ fontSize: '12.5px', color: '#64748b', marginTop: '2px' }}>
              Every strategy shares the exact same retriever and generator — only Step 2 changes.
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('strategies')}
            style={{
              background: 'none',
              border: 'none',
              color: '#2563eb',
              fontSize: '12.5px',
              fontWeight: 600,
              cursor: 'pointer',
              display: 'inline-flex',
              alignItems: 'center',
              gap: '4px'
            }}
          >
            <span>Compare all 6 strategies</span>
            <ArrowRight size={14} />
          </button>
        </div>

        <div className="stats-grid-4" style={{ marginBottom: 0 }}>
          {PIPELINE_STEPS.map((step) => {
            const Icon = step.icon;
            return (
              <div
                key={step.num}
                style={{
                  background: '#f8fafc',
                  border: '1px solid #e2e8f0',
                  borderRadius: '12px',
                  padding: '16px'
                }}
              >
                <div style={{ display: 'flex', alignItems: 'center', gap: '10px', marginBottom: '8px' }}>
                  <div
                    style={{
                      width: '34px',
                      height: '34px',
                      borderRadius: '9px',
                      background: step.bg,
                      color: step.color,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      flexShrink: 0
                    }}
                  >
                    <Icon size={17} />
                  </div>
                  <span style={{ fontSize: '11px', fontWeight: 800, color: '#94a3b8' }}>STEP {step.num}</span>
                </div>
                <div style={{ fontSize: '13.5px', fontWeight: 700, color: '#0f172a', marginBottom: '4px' }}>
                  {step.title}
                </div>
                <p style={{ fontSize: '12px', color: '#64748b', lineHeight: 1.5 }}>{step.desc}</p>
              </div>
            );
          })}
        </div>
      </div>

      {/* 4 Audited KPI Cards */}
      <div className="stats-grid-4">
        <div className="stat-card" id="stat-card-domains">
          <div className="stat-icon-wrapper" style={{ backgroundColor: '#f3e8ff', color: '#7c3aed' }}>
            <Layers size={22} strokeWidth={2.2} />
          </div>
          <div className="stat-info">
            <span className="stat-label">Domains & Corpora</span>
            <span className="stat-value">{initialStats.domains}</span>
            <span className="stat-subtext">{initialStats.domainsText}</span>
          </div>
        </div>

        <div className="stat-card" id="stat-card-strategies">
          <div className="stat-icon-wrapper" style={{ backgroundColor: '#eff6ff', color: '#2563eb' }}>
            <Cpu size={22} strokeWidth={2.2} />
          </div>
          <div className="stat-info">
            <span className="stat-label">Grading Baselines</span>
            <span className="stat-value">{initialStats.strategies}</span>
            <span className="stat-subtext">{initialStats.strategiesText}</span>
          </div>
        </div>

        <div className="stat-card" id="stat-card-queries">
          <div className="stat-icon-wrapper" style={{ backgroundColor: '#ecfdf5', color: '#059669' }}>
            <Database size={22} strokeWidth={2.2} />
          </div>
          <div className="stat-info">
            <span className="stat-label">Audited Hard Queries</span>
            <span className="stat-value">{initialStats.queries}</span>
            <span className="stat-subtext">{initialStats.queriesText}</span>
          </div>
        </div>

        <div className="stat-card" id="stat-card-completed">
          <div className="stat-icon-wrapper" style={{ backgroundColor: '#fffbeb', color: '#d97706' }}>
            <Zap size={22} strokeWidth={2.2} />
          </div>
          <div className="stat-info">
            <span className="stat-label">Best Grader Speed</span>
            <span className="stat-value">{initialStats.completed}</span>
            <span className="stat-subtext">{initialStats.completedText}</span>
          </div>
        </div>
      </div>

      {/* Dashboard 2-Column Split: Untouched64 Table + 3 Honest Findings */}
      <div className="dashboard-grid">
        <div className="card-panel" id="recent-results-panel">
          <div className="card-header-row">
            <div>
              <h3 className="card-heading">Untouched 64-Query Audit Results (Default Config)</h3>
              <p style={{ fontSize: '12px', color: '#64748b', marginTop: '2px' }}>
                One-time evaluation with zero tuning leakage (max_retries=0, 2,060-chunk hard corpus)
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('benchmarks')}
              style={{
                background: 'none',
                border: 'none',
                color: '#2563eb',
                fontSize: '12.5px',
                fontWeight: 600,
                cursor: 'pointer'
              }}
            >
              Full audit →
            </button>
          </div>

          <div className="table-scroll-wrap">
            <table className="custom-table" id="recent-results-table">
              <thead>
                <tr>
                  <th>Strategy</th>
                  <th>Overall Corr</th>
                  <th>Abstention F1</th>
                  <th>Latency</th>
                  <th>LLM Calls</th>
                </tr>
              </thead>
              <tbody>
                {auditedDefaultResults.untouched64.map((row) => (
                  <tr key={row.strategy}>
                    <td style={{ fontWeight: 600, color: '#0f172a' }}>{row.strategy}</td>
                    <td className="mono-num" style={{ fontWeight: 700, color: '#059669' }}>
                      {row.corr.toFixed(1)}%
                    </td>
                    <td className="mono-num">{row.absF1.toFixed(1)}%</td>
                    <td className="mono-num" style={{ color: '#2563eb' }}>{row.latency}</td>
                    <td className="mono-num">{row.llmCalls}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* 3 Honest Key Takeaways */}
        <div className="card-panel" style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
          <h3 className="card-heading">3 Verified Findings</h3>

          <div style={{ padding: '12px 14px', borderRadius: '10px', background: '#ecfdf5', border: '1px solid #a7f3d0' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontWeight: 700, fontSize: '13px', color: '#065f46', marginBottom: '4px' }}>
              <CheckCircle2 size={16} />
              <span>Cross-Encoder Beats Tuned Cosine</span>
            </div>
            <p style={{ fontSize: '12px', color: '#047857', lineHeight: 1.5 }}>
              <strong>73.4% vs 48.4%</strong> on untouched64 (McNemar p = 0.0037) in <strong>59.7 ms</strong> at{' '}
              <strong>0 LLM calls</strong>. Hybrid Cascade tied (p = 1.00) while running 13× slower.
            </p>
          </div>

          <div style={{ padding: '12px 14px', borderRadius: '10px', background: '#fffbeb', border: '1px solid #fde68a' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontWeight: 700, fontSize: '13px', color: '#92400e', marginBottom: '4px' }}>
              <AlertTriangle size={16} />
              <span>Static Retries Rescued 0 / 16 Failures</span>
            </div>
            <p style={{ fontSize: '12px', color: '#b45309', lineHeight: 1.5 }}>
              Enabling retries only added +71–245 ms latency (p &lt; 0.0001). Default is now{' '}
              <code>max_retries=0</code>; single-pass grading &amp; abstention does the real work.
            </p>
          </div>

          <div style={{ padding: '12px 14px', borderRadius: '10px', background: '#eff6ff', border: '1px solid #bfdbfe' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontWeight: 700, fontSize: '13px', color: '#1e40af', marginBottom: '4px' }}>
              <ShieldCheck size={16} />
              <span>Lexical Overlap Fails → DeBERTa NLI</span>
            </div>
            <p style={{ fontSize: '12px', color: '#1d4ed8', lineHeight: 1.5 }}>
              Lexical faithfulness had chance-level agreement (<strong>κ = −0.036</strong>, 54% raw) vs. an
              independent judge on 50 answers, motivating our pretrained DeBERTa-v3 NLI verifier.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
