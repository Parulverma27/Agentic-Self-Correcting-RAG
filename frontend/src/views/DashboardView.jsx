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
  AlertTriangle,
  XCircle,
  FlaskConical
} from 'lucide-react';
import { initialStats, auditedDefaultResults } from '../data/mockData';

const PIPELINE_STEPS = [
  {
    num: '01',
    title: 'Search Your Documents',
    desc: 'Your question is matched against uploaded files or benchmark datasets using FAISS vector search to pull the top candidate paragraphs.',
    icon: Search,
    color: '#2563eb',
    bg: '#eff6ff'
  },
  {
    num: '02',
    title: 'Check Each Paragraph',
    desc: 'A pluggable relevance grader (Cross-Encoder, Cosine Cutoff, LLM Judge, Cascade, or CRAG-NLI) scores whether each paragraph actually answers the question.',
    icon: SlidersHorizontal,
    color: '#7c3aed',
    bg: '#f3e8ff'
  },
  {
    num: '03',
    title: 'Keep Proof or Abstain',
    desc: 'Irrelevant paragraphs are dropped. If no solid evidence remains, the system refuses to guess (abstains) instead of inventing an answer.',
    icon: ShieldCheck,
    color: '#059669',
    bg: '#ecfdf5'
  },
  {
    num: '04',
    title: 'Generate Cited Answer',
    desc: 'An answer is written strictly from the verified passages with [1], [2] source citations and checked for faithfulness via DeBERTa-v3 NLI.',
    icon: CheckCircle2,
    color: '#d97706',
    bg: '#fffbeb'
  }
];

const APP_TOUR = [
  {
    tab: 'playground',
    title: 'Live Playground',
    desc: 'Upload your own PDF, DOCX, or TXT file (or pick a built-in dataset), ask a question, and compare grader answers and speed side by side.',
    cta: 'Open Playground',
    icon: Play,
    color: '#2563eb',
    bg: '#eff6ff'
  },
  {
    tab: 'strategies',
    title: '6 Grading Strategies',
    desc: 'Understand how each relevance grader works — from sub-millisecond cosine cutoffs to Cross-Encoders, Hybrid Cascade, and LLM judges.',
    cta: 'Explore Strategies',
    icon: SlidersHorizontal,
    color: '#7c3aed',
    bg: '#f3e8ff'
  },
  {
    tab: 'benchmarks',
    title: 'Benchmarks & Audit',
    desc: 'Inspect our leakage-free accuracy tables, McNemar statistical significance tests, retry rescue audit, and gold relevance dataset.',
    cta: 'View Benchmarks',
    icon: BarChart3,
    color: '#059669',
    bg: '#ecfdf5'
  },
  {
    tab: 'evaluation',
    title: 'Run Live Evaluation',
    desc: 'Trigger a fresh end-to-end benchmark run against the FastAPI backend across HotpotQA and Legal Contract corpora.',
    cta: 'Run Evaluation',
    icon: FlaskConical,
    color: '#d97706',
    bg: '#fffbeb'
  }
];

export default function DashboardView({ onNavigate }) {
  return (
    <div className="dashboard-view">
      {/* Section 1: Plain-English Hero Banner */}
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
              background: 'rgba(255,255,255,0.82)',
              border: '1px solid #c7d2fe',
              padding: '4px 12px',
              borderRadius: '9999px',
              marginBottom: '12px'
            }}
          >
            Document Q&amp;A &amp; Corrective RAG Benchmark
          </span>
          <h1 className="hero-title">
            Stop AI Hallucinations Before Answer Generation
          </h1>
          <p className="hero-desc" style={{ maxWidth: '760px' }}>
            <strong>RAGLab</strong> is a verifiable Document Q&amp;A workbench and research benchmark for{' '}
            <strong>Corrective RAG</strong> — an AI pipeline that checks whether retrieved passages actually
            answer your question <em>before</em> generating a response. Upload any PDF, DOCX, or TXT file to
            test <strong>6 relevance-grading methods</strong> side by side, or explore our statistically
            audited study across <strong>HotpotQA</strong> and <strong>Legal Contracts</strong>.
          </p>
          <div className="toolbar-wrap">
            <button
              id="hero-start-eval-btn"
              type="button"
              className="hero-btn"
              onClick={() => onNavigate('playground')}
            >
              <Play size={16} />
              <span>Try Live Playground</span>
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
              <span>Explore Benchmark Results</span>
            </button>
          </div>
        </div>
      </div>

      {/* Section 2: Problem vs. Solution (Concrete Side-by-Side Example) */}
      <div className="card-panel" style={{ marginBottom: '24px' }}>
        <div style={{ marginBottom: '16px' }}>
          <h3 className="card-heading">Why Does This Project Matter? (Standard RAG vs. Corrective RAG)</h3>
          <p style={{ fontSize: '13px', color: '#64748b', marginTop: '3px' }}>
            Standard RAG systems blindly trust whatever search returns. Adding a relevance-grading gate stops wrong answers before the AI starts writing.
          </p>
        </div>

        <div className="grid-2" style={{ gap: '16px' }}>
          {/* Standard RAG Problem */}
          <div
            style={{
              background: '#fef2f2',
              border: '1px solid #fecaca',
              borderRadius: '12px',
              padding: '18px'
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: '#991b1b', fontWeight: 700, fontSize: '14px', marginBottom: '10px' }}>
              <XCircle size={18} />
              <span>Standard RAG (The Problem)</span>
            </div>
            <div style={{ fontSize: '12.5px', color: '#7f1d1d', display: 'flex', flexDirection: 'column', gap: '8px', lineHeight: 1.55 }}>
              <div>
                <strong>User asks:</strong> &ldquo;What is the refund policy for annual enterprise plans?&rdquo;{' '}
                <em>(not mentioned in the uploaded contract)</em>
              </div>
              <div>
                <strong>What happens:</strong> Vector search still returns a loosely related billing paragraph and hands it straight to the LLM.
              </div>
              <div style={{ background: 'rgba(255,255,255,0.75)', border: '1px solid #fca5a5', borderRadius: '8px', padding: '10px 12px', color: '#991b1b' }}>
                <strong>Result:</strong> The AI confidently invents a fake 30-day refund policy (<strong>Hallucination</strong>).
              </div>
            </div>
          </div>

          {/* Corrective RAG Solution */}
          <div
            style={{
              background: '#ecfdf5',
              border: '1px solid #a7f3d0',
              borderRadius: '12px',
              padding: '18px'
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', color: '#065f46', fontWeight: 700, fontSize: '14px', marginBottom: '10px' }}>
              <CheckCircle2 size={18} />
              <span>Corrective RAG — RAGLab (Our Solution)</span>
            </div>
            <div style={{ fontSize: '12.5px', color: '#064e3b', display: 'flex', flexDirection: 'column', gap: '8px', lineHeight: 1.55 }}>
              <div>
                <strong>Same question:</strong> &ldquo;What is the refund policy for annual enterprise plans?&rdquo;
              </div>
              <div>
                <strong>Step 2 Grader checks the passage:</strong> Our Cross-Encoder scores the billing chunk <strong>0.14 (Irrelevant)</strong> and filters it out.
              </div>
              <div style={{ background: 'rgba(255,255,255,0.8)', border: '1px solid #6ee7b7', borderRadius: '8px', padding: '10px 12px', color: '#065f46' }}>
                <strong>Result:</strong> RAGLab safely <strong>abstains</strong> instead of guessing — or returns a <strong>[1] cited answer</strong> when verified proof exists.
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Section 3: 4-Step How It Works Strip */}
      <div className="card-panel" style={{ marginBottom: '24px' }}>
        <div className="card-header-row" style={{ marginBottom: '14px' }}>
          <div>
            <h3 className="card-heading">How Corrective RAG Works (4-Step Pipeline)</h3>
            <p style={{ fontSize: '12.5px', color: '#64748b', marginTop: '2px' }}>
              Every strategy uses the exact same retriever and generator — only Step 2 (the relevance grader) changes so comparisons are fair.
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

      {/* Section 4: What You Can Do in RAGLab (4 Interactive Guide Cards) */}
      <div style={{ marginBottom: '24px' }}>
        <div style={{ marginBottom: '12px' }}>
          <h3 className="card-heading">What You Can Do in RAGLab</h3>
          <p style={{ fontSize: '12.5px', color: '#64748b', marginTop: '2px' }}>
            Click any workspace below to test your own documents or inspect the research data.
          </p>
        </div>
        <div className="stats-grid-4" style={{ marginBottom: 0 }}>
          {APP_TOUR.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.tab}
                type="button"
                className="overview-guide-card"
                onClick={() => onNavigate(item.tab)}
              >
                <div>
                  <div
                    style={{
                      width: '38px',
                      height: '38px',
                      borderRadius: '10px',
                      background: item.bg,
                      color: item.color,
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      marginBottom: '12px'
                    }}
                  >
                    <Icon size={19} />
                  </div>
                  <div style={{ fontSize: '14px', fontWeight: 700, color: '#0f172a', marginBottom: '6px' }}>
                    {item.title}
                  </div>
                  <p style={{ fontSize: '12px', color: '#64748b', lineHeight: 1.55 }}>{item.desc}</p>
                </div>
                <div
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: '4px',
                    fontSize: '12.5px',
                    fontWeight: 700,
                    color: item.color
                  }}
                >
                  <span>{item.cta}</span>
                  <ArrowRight size={14} />
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* Section 5: 4 Audited KPI Cards */}
      <div className="stats-grid-4">
        <div className="stat-card" id="stat-card-domains">
          <div className="stat-icon-wrapper" style={{ backgroundColor: '#f3e8ff', color: '#7c3aed' }}>
            <Layers size={22} strokeWidth={2.2} />
          </div>
          <div className="stat-info">
            <span className="stat-label">Document Domains</span>
            <span className="stat-value">{initialStats.domains}</span>
            <span className="stat-subtext">{initialStats.domainsText}</span>
          </div>
        </div>

        <div className="stat-card" id="stat-card-strategies">
          <div className="stat-icon-wrapper" style={{ backgroundColor: '#eff6ff', color: '#2563eb' }}>
            <Cpu size={22} strokeWidth={2.2} />
          </div>
          <div className="stat-info">
            <span className="stat-label">Grading Strategies</span>
            <span className="stat-value">{initialStats.strategies}</span>
            <span className="stat-subtext">{initialStats.strategiesText}</span>
          </div>
        </div>

        <div className="stat-card" id="stat-card-queries">
          <div className="stat-icon-wrapper" style={{ backgroundColor: '#ecfdf5', color: '#059669' }}>
            <Database size={22} strokeWidth={2.2} />
          </div>
          <div className="stat-info">
            <span className="stat-label">Test Queries Audited</span>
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

      {/* Dashboard 2-Column Split: Untouched64 Table + 3 Verified Findings */}
      <div className="dashboard-grid">
        <div className="card-panel" id="recent-results-panel">
          <div className="card-header-row">
            <div>
              <h3 className="card-heading">Blind Test Results (64 Unseen Queries)</h3>
              <p style={{ fontSize: '12px', color: '#64748b', marginTop: '2px' }}>
                Evaluated once on unseen questions (2,060-chunk hard corpus, zero threshold tuning leakage)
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
                  <th>Answer Accuracy</th>
                  <th>Abstention F1</th>
                  <th>Speed</th>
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

        {/* 3 Verified Findings in Plain English */}
        <div className="card-panel" style={{ display: 'flex', flexDirection: 'column', gap: '14px' }}>
          <h3 className="card-heading">3 Verified Research Findings</h3>

          <div style={{ padding: '12px 14px', borderRadius: '10px', background: '#ecfdf5', border: '1px solid #a7f3d0' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontWeight: 700, fontSize: '13px', color: '#065f46', marginBottom: '4px' }}>
              <CheckCircle2 size={16} />
              <span>Small Cross-Encoder Wins on Accuracy &amp; Cost</span>
            </div>
            <p style={{ fontSize: '12px', color: '#047857', lineHeight: 1.5 }}>
              Scored <strong>73.4% vs 48.4%</strong> against tuned Cosine Cutoff (McNemar p = 0.0037) in{' '}
              <strong>59.7 ms</strong> with <strong>0 LLM calls</strong>, tying Hybrid Cascade while running 13× faster.
            </p>
          </div>

          <div style={{ padding: '12px 14px', borderRadius: '10px', background: '#fffbeb', border: '1px solid #fde68a' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontWeight: 700, fontSize: '13px', color: '#92400e', marginBottom: '4px' }}>
              <AlertTriangle size={16} />
              <span>Automatic Retries Rescued 0 / 16 Failures</span>
            </div>
            <p style={{ fontSize: '12px', color: '#b45309', lineHeight: 1.5 }}>
              Retrying failed searches with query rewrites added +71–245 ms latency (p &lt; 0.0001) without fixing a single failure — proving single-pass grading &amp; abstention does the real work.
            </p>
          </div>

          <div style={{ padding: '12px 14px', borderRadius: '10px', background: '#eff6ff', border: '1px solid #bfdbfe' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', fontWeight: 700, fontSize: '13px', color: '#1e40af', marginBottom: '4px' }}>
              <ShieldCheck size={16} />
              <span>Word-Overlap Faithfulness Fails → DeBERTa NLI</span>
            </div>
            <p style={{ fontSize: '12px', color: '#1d4ed8', lineHeight: 1.5 }}>
              Simple word-overlap checks missed <strong>16 / 20</strong> hallucinations (κ = −0.036, 54% raw agreement vs. judge), so RAGLab uses a pretrained <strong>DeBERTa-v3 NLI</strong> verifier instead.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}
