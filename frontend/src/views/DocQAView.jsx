import React, { useState, useRef, useEffect } from 'react';
import {
  UploadCloud,
  Send,
  Sparkles,
  Box,
  Target,
  CheckCircle2,
  Clock,
  BarChart3,
  Loader2,
  Copy,
  Check,
  AlertCircle,
  ThumbsUp,
  ThumbsDown,
  FileText,
  Columns3,
  X,
  HelpCircle,
  ArrowRight,
  ArrowLeft
} from 'lucide-react';
import {
  compareDocQA,
  uploadCustomDoc,
  uploadWorkspaceFile,
  listWorkspaceDocuments,
  submitAnswerFeedback
} from '../services/api';

const PRESET_SOURCES = [
  {
    id: 'report',
    label: 'Built-in Report',
    docName: 'RAGLab_Audit_Report.docx',
    chunks: 9,
    samples: [
      'What is the core problem statement and RAG weakness?',
      'Which grading strategy performs best on latency and accuracy?',
      'Why does single-pass Cross-Encoder outperform cosine cutoff?'
    ]
  },
  {
    id: 'hotpotqa',
    label: 'HotpotQA',
    docName: 'HotpotQA Multi-Hop Corpus',
    chunks: 30,
    samples: [
      'Who commissioned the Roman Colosseum and under which emperor was it completed?',
      'What electromechanical machine did Alan Turing devise at Bletchley Park?',
      'Which two Oxford scientists purified penicillin in 1940?'
    ]
  },
  {
    id: 'legal',
    label: 'Legal Contracts',
    docName: 'Commercial MSA & GDPR Clauses',
    chunks: 30,
    samples: [
      'What is the maximum aggregate cumulative liability cap under Section 8.1?',
      'Within how many hours must the Data Processor report a confirmed Security Incident?',
      'What state law governs the agreement under Section 11.4?'
    ]
  }
];

const GRADERS = [
  {
    id: 'cross_encoder',
    name: 'Cross-Encoder (MiniLM)',
    badge: 'Recommended',
    desc: '59.7 ms avg • 0 LLM calls',
    color: '#7c3aed',
    darkColor: '#6d28d9',
    bg: '#f5f3ff',
    border: '#ddd6fe',
    icon: Box
  },
  {
    id: 'llm',
    name: 'LLM Judge (qwen2.5:3b)',
    badge: 'Slow / Strict',
    desc: '17.32 s avg • 5.66 LLM calls',
    color: '#059669',
    darkColor: '#047857',
    bg: '#ecfdf5',
    border: '#a7f3d0',
    icon: Sparkles
  },
  {
    id: 'similarity_threshold',
    name: 'Cosine Cutoff (τ = 0.45)',
    badge: 'Baseline',
    desc: '0.5 ms avg • 0 LLM calls',
    color: '#2563eb',
    darkColor: '#1d4ed8',
    bg: '#eff6ff',
    border: '#bfdbfe',
    icon: Target
  }
];

const INITIAL_RESULTS = {
  cross_encoder: {
    final_answer:
      'Standard RAG pipelines trust retrieval blindly: when retrieved passages are noisy or irrelevant, the model still generates fluent, ungrounded answers. Corrective RAG adds a relevance-grading gate before generation so irrelevant chunks are filtered out and unanswerable queries safely abstain.',
    used_chunks: [
      {
        chunk_id: 'rep_chunk_002',
        domain: 'report',
        text: 'Problem Statement: A known weakness of standard RAG pipelines is that they trust retrieval blindly: if the retrieved passages are irrelevant or incomplete, the model still generates a fluent, confident answer that may not be grounded in any real evidence.',
        metadata: { section: '1. Introduction', page: 1 },
        similarity_score: 0.94
      }
    ],
    grading_results: [
      { chunk_id: 'rep_chunk_002', strategy: 'cross_encoder', is_relevant: true, score: 0.93, latency_ms: 58.2, llm_calls_made: 0 }
    ],
    total_latency_ms: 59.7,
    grading_latency_ms: 58.2,
    total_llm_calls: 0,
    graded_relevant_count: 2,
    retrieved_chunks_count: 4
  },
  llm: {
    final_answer:
      'Standard RAG trusts top-k retrieval without verification, leading to hallucinations when distractors are retrieved. Corrective RAG introduces an LLM relevance judge to verify passages prior to answer synthesis.',
    used_chunks: [
      {
        chunk_id: 'rep_chunk_002',
        domain: 'report',
        text: 'Problem Statement: A known weakness of standard RAG pipelines is that they trust retrieval blindly: if the retrieved passages are irrelevant or incomplete, the model still generates a fluent, confident answer that may not be grounded in any real evidence.',
        metadata: { section: '1. Introduction', page: 1 },
        similarity_score: 0.94
      }
    ],
    grading_results: [
      { chunk_id: 'rep_chunk_002', strategy: 'llm', is_relevant: true, score: 0.90, latency_ms: 3060.0, llm_calls_made: 1 }
    ],
    total_latency_ms: 17318.6,
    grading_latency_ms: 17318.0,
    total_llm_calls: 5.66,
    graded_relevant_count: 2,
    retrieved_chunks_count: 4
  },
  similarity_threshold: {
    final_answer:
      'Standard RAG blind retrieval causes hallucinations. Cosine Cutoff filters retrieved chunks by vector similarity against a scalar threshold (τ = 0.45), though it struggles to abstain on unanswerable queries.',
    used_chunks: [
      {
        chunk_id: 'rep_chunk_002',
        domain: 'report',
        text: 'Problem Statement: A known weakness of standard RAG pipelines is that they trust retrieval blindly: if the retrieved passages are irrelevant or incomplete, the model still generates a fluent, confident answer that may not be grounded in any real evidence.',
        metadata: { section: '1. Introduction', page: 1 },
        similarity_score: 0.94
      }
    ],
    grading_results: [
      { chunk_id: 'rep_chunk_002', strategy: 'similarity_threshold', is_relevant: true, score: 0.88, latency_ms: 0.4, llm_calls_made: 0 }
    ],
    total_latency_ms: 0.5,
    grading_latency_ms: 0.4,
    total_llm_calls: 0,
    graded_relevant_count: 1,
    retrieved_chunks_count: 4
  }
};

const TOUR_STORAGE_KEY = 'raglab_playground_tour_done';

function renderFormattedText(text) {
  if (!text) return null;
  const parts = String(text).split(/(\*\*[^*]+\*\*)/g);
  return parts.map((part, idx) => {
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return (
        <strong key={idx} style={{ color: '#0f172a', fontWeight: 700 }}>
          {part.slice(2, -2)}
        </strong>
      );
    }
    return <React.Fragment key={idx}>{part}</React.Fragment>;
  });
}

const TOUR_STEPS = [
  {
    stepLabel: 'Step 1 of 3',
    title: 'Pick or Upload a Document',
    desc: 'Upload any PDF, DOCX, TXT, or MD file (up to 20 MB), paste raw text, or click one of the 3 built-in datasets (Report, HotpotQA, or Legal Contracts).'
  },
  {
    stepLabel: 'Step 2 of 3',
    title: 'Choose a Relevance Grader',
    desc: 'Select which grading strategy checks retrieved passages before answering. Cross-Encoder (MiniLM) is recommended — fast and 0 grading LLM calls.'
  },
  {
    stepLabel: 'Step 3 of 3',
    title: 'Ask & Compare Side by Side',
    desc: 'Type your own question (or click a sample chip) and click Ask. Then switch between Answer & Sources, Speed Chart, and Side-by-Side to compare all 3 graders.'
  }
];

export default function DocQAView({ initialStrategy = 'cross_encoder' }) {
  const fileInputRef = useRef(null);
  const queryInputRef = useRef(null);
  const step1Ref = useRef(null);
  const step2Ref = useRef(null);
  const step3Ref = useRef(null);

  const [tourStep, setTourStep] = useState(() => {
    if (typeof window === 'undefined') return null;
    try {
      return window.localStorage.getItem(TOUR_STORAGE_KEY) ? null : 0;
    } catch {
      return 0;
    }
  });

  const [docDomain, setDocDomain] = useState('report');
  const [activeDoc, setActiveDoc] = useState(PRESET_SOURCES[0].docName);
  const [docChunksCount, setDocChunksCount] = useState(PRESET_SOURCES[0].chunks);

  const [selectedStrategy, setSelectedStrategy] = useState(initialStrategy);
  const [query, setQuery] = useState('');
  const [resultTab, setResultTab] = useState('answer'); // 'answer' | 'speed' | 'compare'
  const [metricMode, setMetricMode] = useState('total'); // 'total' | 'grading'
  const [chartScale, setChartScale] = useState('log'); // 'log' | 'linear'

  const [showPasteBox, setShowPasteBox] = useState(false);
  const [pasteTitle, setPasteTitle] = useState('');
  const [pasteText, setPasteText] = useState('');

  const [isLoading, setIsLoading] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [statusBanner, setStatusBanner] = useState(null);
  const [copied, setCopied] = useState(false);
  const [feedbackGiven, setFeedbackGiven] = useState(null);

  const [allStrategyResults, setAllStrategyResults] = useState(null);

  useEffect(() => {
    let active = true;
    listWorkspaceDocuments('custom_doc').then((res) => {
      if (!active || !res || !Array.isArray(res.documents) || res.documents.length === 0) return;
      const latest = res.documents[0];
      const totalChunks = res.documents.reduce((acc, d) => acc + (d.chunk_count || 0), 0);
      setDocDomain('custom_doc');
      setActiveDoc(latest.filename || 'Uploaded Document');
      setDocChunksCount(totalChunks || latest.chunk_count || 1);
    });
    return () => {
      active = false;
    };
  }, []);

  const closeTour = () => {
    setTourStep(null);
    try {
      window.localStorage.setItem(TOUR_STORAGE_KEY, '1');
    } catch {
      // ignore storage errors
    }
  };

  useEffect(() => {
    if (tourStep === null) return undefined;
    const refs = [step1Ref, step2Ref, step3Ref];
    refs[tourStep]?.current?.scrollIntoView({ behavior: 'smooth', block: 'center' });

    const onKeyDown = (e) => {
      if (e.key === 'Escape') {
        setTourStep(null);
        try {
          window.localStorage.setItem(TOUR_STORAGE_KEY, '1');
        } catch {
          // ignore
        }
      } else if (e.key === 'ArrowRight') {
        setTourStep((prev) => {
          if (prev === null) return null;
          if (prev >= TOUR_STEPS.length - 1) {
            try {
              window.localStorage.setItem(TOUR_STORAGE_KEY, '1');
            } catch {
              // ignore
            }
            return null;
          }
          return prev + 1;
        });
      } else if (e.key === 'ArrowLeft') {
        setTourStep((prev) => (prev !== null && prev > 0 ? prev - 1 : prev));
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [tourStep]);

  const activePreset =
    docDomain === 'custom_doc'
      ? {
          id: 'custom_doc',
          label: activeDoc,
          docName: activeDoc,
          chunks: docChunksCount,
          samples: [
            'Give me a concise summary of this document',
            'What are the key skills, methods, or findings mentioned?',
            'What is the weather forecast in Paris today?'
          ]
        }
      : PRESET_SOURCES.find((p) => p.id === docDomain) || PRESET_SOURCES[0];
  const currentResult = allStrategyResults
    ? allStrategyResults[selectedStrategy] || allStrategyResults.cross_encoder
    : null;

  const handleSelectPreset = (preset) => {
    setDocDomain(preset.id);
    setActiveDoc(preset.docName);
    setDocChunksCount(preset.chunks);
    setQuery('');
    setAllStrategyResults(null);
    setStatusBanner(null);
    queryInputRef.current?.focus();
  };

  const handleAsk = async (qText = query, domainOverride = docDomain) => {
    if (!qText.trim()) return;
    setIsLoading(true);
    setFeedbackGiven(null);
    try {
      const res = await compareDocQA(qText, domainOverride, 4);
      if (res && res.results) {
        setAllStrategyResults(res.results);
      }
    } finally {
      setIsLoading(false);
    }
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setIsUploading(true);
    setStatusBanner(null);
    try {
      const res = await uploadWorkspaceFile(file, 'custom_doc');
      if (res && res.status === 'success') {
        const count = res.document?.chunk_count || res.chunks_indexed || 1;
        setActiveDoc(file.name);
        setDocDomain('custom_doc');
        setDocChunksCount(count);
        setAllStrategyResults(null);
        setStatusBanner({
          type: 'success',
          msg: `Indexed "${file.name}" (${count} chunks). Type a question on the right to test it.`
        });
        setQuery('');
        queryInputRef.current?.focus();
      } else {
        setStatusBanner({
          type: 'error',
          msg: res?.detail || 'Upload failed. Supported formats: PDF, DOCX, TXT, MD (max 20 MB).'
        });
      }
    } catch {
      setStatusBanner({ type: 'error', msg: 'Could not read or index the selected file.' });
    } finally {
      setIsUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  const handlePasteSubmit = async () => {
    if (!pasteText.trim()) return;
    setIsUploading(true);
    setStatusBanner(null);
    const title = pasteTitle.trim() || 'Pasted_Notes.txt';
    try {
      const res = await uploadCustomDoc(title, pasteText, 'custom_doc');
      if (res && res.status === 'success') {
        const count = res.chunks_indexed || 1;
        setActiveDoc(title);
        setDocDomain('custom_doc');
        setDocChunksCount(count);
        setAllStrategyResults(null);
        setShowPasteBox(false);
        setPasteTitle('');
        setPasteText('');
        setStatusBanner({
          type: 'success',
          msg: `Indexed "${title}" (${count} chunks). Ask any question on the right.`
        });
      }
    } finally {
      setIsUploading(false);
    }
  };

  const handleCopy = () => {
    navigator.clipboard?.writeText(currentResult?.final_answer || '');
    setCopied(true);
    setTimeout(() => setCopied(false), 1800);
  };

  const metrics = GRADERS.map((g) => {
    const r = allStrategyResults?.[g.id] || INITIAL_RESULTS[g.id];
    return {
      ...g,
      totalLatency: +(r?.total_latency_ms ?? 0).toFixed(1),
      gradingLatency: +(r?.grading_latency_ms ?? 0).toFixed(1),
      llmCalls: r?.total_llm_calls ?? 0,
      relevantCount: r?.graded_relevant_count ?? 0,
      totalChunks: r?.retrieved_chunks_count ?? 4
    };
  });

  const maxMetricValue = Math.max(
    ...metrics.map((m) => (metricMode === 'total' ? m.totalLatency : m.gradingLatency)),
    10
  );

  return (
    <div className="docqa-view">
      {/* Compact Page Intro */}
      <div className="section-header" style={{ marginBottom: '18px', display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: '12px', flexWrap: 'wrap' }}>
        <div>
          <h2 className="section-title">Live Playground</h2>
          <p className="section-subtitle">
            Follow the 3 simple steps below: pick or upload a document on the left, choose a grader, and ask a question on the right.
          </p>
        </div>
        <button
          type="button"
          onClick={() => setTourStep(0)}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '6px',
            background: '#ffffff',
            border: '1px solid #cbd5e1',
            borderRadius: '9px',
            padding: '7px 12px',
            fontSize: '12.5px',
            fontWeight: 600,
            color: '#334155',
            cursor: 'pointer'
          }}
        >
          <HelpCircle size={15} color="#2563eb" />
          <span>Guided Tour</span>
        </button>
      </div>

      {statusBanner && (
        <div
          style={{
            padding: '11px 16px',
            borderRadius: '10px',
            marginBottom: '16px',
            display: 'flex',
            alignItems: 'center',
            gap: '10px',
            fontSize: '13px',
            background: statusBanner.type === 'error' ? '#fef2f2' : '#ecfdf5',
            border: statusBanner.type === 'error' ? '1px solid #fecaca' : '1px solid #a7f3d0',
            color: statusBanner.type === 'error' ? '#991b1b' : '#065f46'
          }}
        >
          {statusBanner.type === 'error' ? <AlertCircle size={16} /> : <CheckCircle2 size={16} />}
          <span>{statusBanner.msg}</span>
        </div>
      )}

      {/* 2-Column Guided Workspace: Left Setup (Steps 1 & 2) | Right Ask & Results (Step 3) */}
      <div className="grid-split-35-65">
        {/* LEFT COLUMN: Steps 1 & 2 */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '18px', minWidth: 0 }}>
          {/* STEP 1: Document Source & Inline Upload */}
          <div
            ref={step1Ref}
            className={`card-panel ${tourStep === 0 ? 'tour-highlight' : ''}`}
            style={{ padding: '18px' }}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '12px' }}>
              <span style={{ fontSize: '11.5px', fontWeight: 800, textTransform: 'uppercase', letterSpacing: '0.05em', color: '#2563eb' }}>
                Step 1 • Document Source
              </span>
              <span style={{ fontSize: '11px', color: '#64748b' }}>
                {docChunksCount} chunks active
              </span>
            </div>

            {/* Inline Drag & Drop Upload Box */}
            <input
              ref={fileInputRef}
              type="file"
              accept=".pdf,.docx,.txt,.md"
              style={{ display: 'none' }}
              onChange={handleFileUpload}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={isUploading}
              style={{
                width: '100%',
                border: '1.5px dashed #93c5fd',
                background: '#f8fafc',
                borderRadius: '11px',
                padding: '16px 12px',
                cursor: 'pointer',
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                gap: '6px',
                marginBottom: '12px',
                transition: 'all 0.15s ease'
              }}
            >
              {isUploading ? (
                <Loader2 size={22} color="#2563eb" className="animate-spin" />
              ) : (
                <UploadCloud size={22} color="#2563eb" />
              )}
              <span style={{ fontSize: '13px', fontWeight: 700, color: '#0f172a' }}>
                {isUploading ? 'Indexing document...' : 'Upload PDF, DOCX, TXT, or MD'}
              </span>
              <span style={{ fontSize: '11px', color: '#64748b' }}>
                Click to browse (max 20 MB)
              </span>
            </button>

            {/* Active Document Indicator */}
            <div
              style={{
                display: 'flex',
                alignItems: 'center',
                gap: '8px',
                padding: '8px 10px',
                borderRadius: '8px',
                background: '#ecfdf5',
                border: '1px solid #a7f3d0',
                fontSize: '12px',
                color: '#065f46',
                marginBottom: '12px'
              }}
            >
              <FileText size={14} style={{ flexShrink: 0 }} />
              <span style={{ fontWeight: 600, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                {activeDoc}
              </span>
            </div>

            {/* 1-Click Built-in Datasets */}
            <div style={{ fontSize: '11px', fontWeight: 600, color: '#64748b', marginBottom: '6px' }}>
              Or test a built-in dataset:
            </div>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', marginBottom: '10px' }}>
              {PRESET_SOURCES.map((p) => {
                const active = docDomain === p.id;
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => handleSelectPreset(p)}
                    style={{
                      padding: '5px 10px',
                      borderRadius: '9999px',
                      fontSize: '11.5px',
                      fontWeight: 600,
                      cursor: 'pointer',
                      border: active ? '1px solid #2563eb' : '1px solid #e2e8f0',
                      background: active ? '#eff6ff' : '#ffffff',
                      color: active ? '#2563eb' : '#475569'
                    }}
                  >
                    {p.label}
                  </button>
                );
              })}
            </div>

            {/* Optional Paste Raw Text Toggle */}
            <button
              type="button"
              onClick={() => setShowPasteBox((v) => !v)}
              style={{
                background: 'none',
                border: 'none',
                padding: 0,
                fontSize: '12px',
                fontWeight: 600,
                color: '#2563eb',
                cursor: 'pointer'
              }}
            >
              {showPasteBox ? 'Hide paste text box' : '+ Paste raw text instead'}
            </button>

            {showPasteBox && (
              <div style={{ marginTop: '10px', display: 'flex', flexDirection: 'column', gap: '8px' }}>
                <input
                  type="text"
                  className="form-control"
                  style={{ padding: '8px 10px', fontSize: '12.5px' }}
                  placeholder="Document name (e.g. Contract_Notes.txt)"
                  value={pasteTitle}
                  onChange={(e) => setPasteTitle(e.target.value)}
                />
                <textarea
                  className="form-control"
                  rows={4}
                  style={{ padding: '8px 10px', fontSize: '12.5px', resize: 'vertical' }}
                  placeholder="Paste paragraphs here..."
                  value={pasteText}
                  onChange={(e) => setPasteText(e.target.value)}
                />
                <button
                  type="button"
                  className="btn-primary"
                  style={{ padding: '8px 12px', fontSize: '12.5px' }}
                  disabled={!pasteText.trim() || isUploading}
                  onClick={handlePasteSubmit}
                >
                  Index Pasted Text
                </button>
              </div>
            )}
          </div>

          {/* STEP 2: Relevance Grader Selector */}
          <div
            ref={step2Ref}
            className={`card-panel ${tourStep === 1 ? 'tour-highlight' : ''}`}
            style={{ padding: '18px' }}
          >
            <div style={{ fontSize: '11.5px', fontWeight: 800, textTransform: 'uppercase', letterSpacing: '0.05em', color: '#2563eb', marginBottom: '10px' }}>
              Step 2 • Relevance Grader
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: '8px' }}>
              {GRADERS.map((g) => {
                const Icon = g.icon;
                const active = selectedStrategy === g.id;
                return (
                  <button
                    key={g.id}
                    type="button"
                    onClick={() => setSelectedStrategy(g.id)}
                    style={{
                      display: 'flex',
                      alignItems: 'flex-start',
                      gap: '10px',
                      padding: '10px 12px',
                      borderRadius: '10px',
                      border: active ? `1.5px solid ${g.color}` : '1px solid #e2e8f0',
                      background: active ? g.bg : '#ffffff',
                      cursor: 'pointer',
                      textAlign: 'left',
                      transition: 'all 0.15s ease'
                    }}
                  >
                    <div style={{ color: g.color, marginTop: '2px', flexShrink: 0 }}>
                      <Icon size={16} />
                    </div>
                    <div style={{ flex: 1, minWidth: 0 }}>
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '6px' }}>
                        <span style={{ fontSize: '13px', fontWeight: 700, color: '#0f172a' }}>{g.name}</span>
                        <span
                          style={{
                            fontSize: '10px',
                            fontWeight: 700,
                            padding: '2px 7px',
                            borderRadius: '9999px',
                            background: '#ffffff',
                            color: g.darkColor,
                            border: `1px solid ${g.border}`,
                            whiteSpace: 'nowrap'
                          }}
                        >
                          {g.badge}
                        </span>
                      </div>
                      <div style={{ fontSize: '11.5px', color: '#64748b', marginTop: '2px' }}>{g.desc}</div>
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        </div>

        {/* RIGHT COLUMN: Step 3 (Ask + Tabbed Results) */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '18px', minWidth: 0 }}>
          {/* STEP 3: Ask Question Box */}
          <div
            ref={step3Ref}
            className={`card-panel ${tourStep === 2 ? 'tour-highlight' : ''}`}
            style={{ padding: '18px 20px' }}
          >
            <div style={{ fontSize: '11.5px', fontWeight: 800, textTransform: 'uppercase', letterSpacing: '0.05em', color: '#2563eb', marginBottom: '10px' }}>
              Step 3 • Ask a Question
            </div>

            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleAsk(query);
              }}
            >
              <div className="responsive-input-row" style={{ marginBottom: '10px' }}>
                <div style={{ position: 'relative', flex: 1, minWidth: 0, display: 'flex', alignItems: 'center' }}>
                  <input
                    ref={queryInputRef}
                    id="docqa-query-input"
                    type="text"
                    className="form-control"
                    style={{
                      width: '100%',
                      minWidth: 0,
                      padding: query ? '11px 38px 11px 14px' : '11px 14px',
                      fontSize: '14px',
                      borderRadius: '10px'
                    }}
                    placeholder={`Ask a question about ${activeDoc}...`}
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                  />
                  {query && (
                    <button
                      type="button"
                      aria-label="Clear question"
                      title="Clear question"
                      onClick={() => {
                        setQuery('');
                        queryInputRef.current?.focus();
                      }}
                      style={{
                        position: 'absolute',
                        right: '10px',
                        width: '24px',
                        height: '24px',
                        borderRadius: '9999px',
                        border: 'none',
                        background: '#e2e8f0',
                        color: '#475569',
                        display: 'inline-flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                        cursor: 'pointer',
                        padding: 0
                      }}
                    >
                      <X size={13} strokeWidth={2.5} />
                    </button>
                  )}
                </div>
                <button
                  id="btn-docqa-submit"
                  type="submit"
                  className="btn-primary"
                  style={{ padding: '11px 22px', borderRadius: '10px' }}
                  disabled={isLoading || !query.trim()}
                >
                  {isLoading ? <Loader2 size={16} className="animate-spin" /> : <Send size={15} />}
                  <span>{isLoading ? 'Running...' : 'Ask'}</span>
                </button>
              </div>
            </form>

            {/* Quick Example Chips */}
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '6px', alignItems: 'center' }}>
              <span style={{ fontSize: '11px', color: '#94a3b8', fontWeight: 600 }}>Try:</span>
              {activePreset.samples.map((s, idx) => (
                <button
                  key={idx}
                  type="button"
                  onClick={() => {
                    setQuery(s);
                    handleAsk(s);
                  }}
                  style={{
                    background: '#f8fafc',
                    border: '1px solid #e2e8f0',
                    borderRadius: '9999px',
                    padding: '4px 10px',
                    fontSize: '11.5px',
                    color: '#334155',
                    cursor: 'pointer'
                  }}
                >
                  {s.length > 56 ? `${s.slice(0, 56)}...` : s}
                </button>
              ))}
            </div>
          </div>

          {/* TABBED RESULT WORKSPACE */}
          <div className="card-panel" style={{ padding: '18px 20px' }}>
            {!allStrategyResults || !currentResult ? (
              <div
                style={{
                  textAlign: 'center',
                  padding: '44px 20px',
                  color: '#64748b'
                }}
              >
                <div
                  style={{
                    width: '44px',
                    height: '44px',
                    borderRadius: '12px',
                    background: '#eff6ff',
                    color: '#2563eb',
                    display: 'inline-flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    marginBottom: '12px'
                  }}
                >
                  <Send size={20} />
                </div>
                <div style={{ fontSize: '15px', fontWeight: 700, color: '#0f172a', marginBottom: '6px' }}>
                  Ready to test {activeDoc}
                </div>
                <p style={{ fontSize: '13px', maxWidth: '440px', margin: '0 auto', lineHeight: 1.55 }}>
                  Type a question above or click any sample prompt to run all 3 relevance graders side by side and inspect cited evidence and latency.
                </p>
              </div>
            ) : (
              <>
            {/* Result Tabs Header */}
            <div className="toolbar-wrap" style={{ justifyContent: 'space-between', marginBottom: '16px', paddingBottom: '12px', borderBottom: '1px solid #e2e8f0' }}>
              <div style={{ display: 'inline-flex', background: '#f1f5f9', padding: '4px', borderRadius: '9px', gap: '4px', flexWrap: 'wrap' }}>
                {[
                  { id: 'answer', label: 'Answer & Sources', icon: CheckCircle2 },
                  { id: 'speed', label: 'Speed Chart', icon: BarChart3 },
                  { id: 'compare', label: 'Side-by-Side', icon: Columns3 }
                ].map((t) => {
                  const Icon = t.icon;
                  const active = resultTab === t.id;
                  return (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => setResultTab(t.id)}
                      style={{
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '6px',
                        padding: '7px 12px',
                        borderRadius: '7px',
                        border: 'none',
                        fontSize: '12px',
                        fontWeight: 600,
                        cursor: 'pointer',
                        background: active ? '#ffffff' : 'transparent',
                        color: active ? '#2563eb' : '#64748b',
                        boxShadow: active ? '0 1px 3px rgba(0,0,0,0.08)' : 'none'
                      }}
                    >
                      <Icon size={14} />
                      <span>{t.label}</span>
                    </button>
                  );
                })}
              </div>

              {resultTab === 'answer' && (
                <button
                  type="button"
                  onClick={handleCopy}
                  style={{
                    display: 'inline-flex',
                    alignItems: 'center',
                    gap: '5px',
                    background: '#f8fafc',
                    border: '1px solid #e2e8f0',
                    borderRadius: '7px',
                    padding: '6px 10px',
                    fontSize: '11.5px',
                    color: '#475569',
                    cursor: 'pointer'
                  }}
                >
                  {copied ? <Check size={13} color="#059669" /> : <Copy size={13} />}
                  <span>{copied ? 'Copied' : 'Copy'}</span>
                </button>
              )}
            </div>

            {/* TAB 1: Answer & Supporting Sources */}
            {resultTab === 'answer' && (
              <div>
                <div
                  style={{
                    background: '#f8fafc',
                    border: '1px solid #e2e8f0',
                    borderRadius: '10px',
                    padding: '16px',
                    fontSize: '13.5px',
                    lineHeight: 1.65,
                    color: '#0f172a',
                    whiteSpace: 'pre-line',
                    marginBottom: '14px'
                  }}
                >
                  {renderFormattedText(currentResult.final_answer)}
                </div>

                {/* Metrics & Thumbs Feedback Row */}
                <div
                  className="toolbar-wrap"
                  style={{
                    justifyContent: 'space-between',
                    fontSize: '12px',
                    color: '#64748b',
                    paddingBottom: '16px',
                    marginBottom: '16px',
                    borderBottom: '1px solid #f1f5f9'
                  }}
                >
                  <div style={{ display: 'flex', gap: '14px', flexWrap: 'wrap' }}>
                    <span>
                      Response: <strong style={{ color: '#0f172a' }}>{currentResult.total_latency_ms ?? 59.7} ms</strong>
                    </span>
                    <span>
                      LLM Calls: <strong style={{ color: '#0f172a' }}>{currentResult.total_llm_calls ?? 0}</strong>
                    </span>
                    <span>
                      Chunks Kept: <strong style={{ color: '#0f172a' }}>{currentResult.used_chunks?.length || 0}</strong>
                    </span>
                  </div>

                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                    {(currentResult.used_chunks?.length || 0) > 0 ? (
                      <span className="badge-pill badge-relevant" style={{ fontSize: '11px', display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                        <CheckCircle2 size={12} />
                        <span>Grounded</span>
                      </span>
                    ) : (
                      <span
                        className="badge-pill"
                        style={{
                          fontSize: '11px',
                          display: 'inline-flex',
                          alignItems: 'center',
                          gap: '4px',
                          background: '#fffbeb',
                          color: '#b45309',
                          border: '1px solid #fde68a'
                        }}
                      >
                        <AlertCircle size={12} />
                        <span>Abstained</span>
                      </span>
                    )}
                    <button
                      type="button"
                      title="Mark answer helpful"
                      onClick={async () => {
                        setFeedbackGiven('up');
                        await submitAnswerFeedback({ query, answer: currentResult.final_answer, strategy: selectedStrategy, rating: 'up' });
                      }}
                      style={{
                        border: feedbackGiven === 'up' ? '1px solid #059669' : '1px solid #e2e8f0',
                        background: feedbackGiven === 'up' ? '#ecfdf5' : '#ffffff',
                        color: feedbackGiven === 'up' ? '#059669' : '#64748b',
                        borderRadius: '6px',
                        padding: '4px 8px',
                        cursor: 'pointer',
                        display: 'inline-flex',
                        alignItems: 'center'
                      }}
                    >
                      <ThumbsUp size={13} />
                    </button>
                    <button
                      type="button"
                      title="Report hallucination or wrong citation"
                      onClick={async () => {
                        setFeedbackGiven('down');
                        await submitAnswerFeedback({ query, answer: currentResult.final_answer, strategy: selectedStrategy, rating: 'down' });
                      }}
                      style={{
                        border: feedbackGiven === 'down' ? '1px solid #dc2626' : '1px solid #e2e8f0',
                        background: feedbackGiven === 'down' ? '#fef2f2' : '#ffffff',
                        color: feedbackGiven === 'down' ? '#dc2626' : '#64748b',
                        borderRadius: '6px',
                        padding: '4px 8px',
                        cursor: 'pointer',
                        display: 'inline-flex',
                        alignItems: 'center'
                      }}
                    >
                      <ThumbsDown size={13} />
                    </button>
                  </div>
                </div>

                {/* Supporting Passages */}
                <div>
                  <div style={{ fontSize: '12px', fontWeight: 700, color: '#334155', marginBottom: '10px' }}>
                    Supporting Passages ({currentResult.used_chunks?.length || 0})
                  </div>
                  {currentResult.used_chunks && currentResult.used_chunks.length > 0 ? (
                    <div style={{ display: 'flex', flexDirection: 'column', gap: '10px' }}>
                      {currentResult.used_chunks.map((c, i) => (
                        <div
                          key={c.chunk_id || i}
                          style={{
                            border: '1px solid #e2e8f0',
                            borderLeft: '3px solid #059669',
                            borderRadius: '8px',
                            padding: '11px 14px',
                            background: '#ffffff'
                          }}
                        >
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: '8px', marginBottom: '5px', flexWrap: 'wrap' }}>
                            <span style={{ fontSize: '11.5px', fontWeight: 700, color: '#0f172a' }}>
                              [{i + 1}] {c.metadata?.section || c.metadata?.title || c.chunk_id}
                              {c.metadata?.page ? ` • p.${c.metadata.page}` : ''}
                            </span>
                            <span className="mono-num" style={{ fontSize: '11px', color: '#059669', fontWeight: 600 }}>
                              score: {(c.similarity_score ?? 0.9).toFixed(2)}
                            </span>
                          </div>
                          <p style={{ fontSize: '12.5px', color: '#475569', lineHeight: 1.55 }}>{c.text}</p>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <div style={{ padding: '14px', borderRadius: '8px', background: '#fffbeb', border: '1px solid #fde68a', fontSize: '12.5px', color: '#92400e' }}>
                      No chunks passed the relevance threshold — answer safely withheld to avoid hallucination.
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* TAB 2: Clean Responsive Horizontal Speed Chart */}
            {resultTab === 'speed' && (
              <div>
                <div className="toolbar-wrap" style={{ justifyContent: 'space-between', marginBottom: '14px' }}>
                  <div style={{ display: 'inline-flex', background: '#f1f5f9', padding: '3px', borderRadius: '8px', gap: '4px' }}>
                    <button
                      type="button"
                      onClick={() => setMetricMode('total')}
                      style={{
                        background: metricMode === 'total' ? '#2563eb' : 'transparent',
                        color: metricMode === 'total' ? '#ffffff' : '#475569',
                        border: 'none',
                        padding: '5px 10px',
                        borderRadius: '6px',
                        fontSize: '11.5px',
                        fontWeight: 600,
                        cursor: 'pointer',
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '5px'
                      }}
                    >
                      <Clock size={12} />
                      <span>Total Response</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setMetricMode('grading')}
                      style={{
                        background: metricMode === 'grading' ? '#2563eb' : 'transparent',
                        color: metricMode === 'grading' ? '#ffffff' : '#475569',
                        border: 'none',
                        padding: '5px 10px',
                        borderRadius: '6px',
                        fontSize: '11.5px',
                        fontWeight: 600,
                        cursor: 'pointer',
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '5px'
                      }}
                    >
                      <Target size={12} />
                      <span>Grading Only</span>
                    </button>
                  </div>

                  <div style={{ display: 'inline-flex', background: '#f1f5f9', padding: '3px', borderRadius: '8px', gap: '4px' }}>
                    <button
                      type="button"
                      onClick={() => setChartScale('log')}
                      style={{
                        background: chartScale === 'log' ? '#0f172a' : 'transparent',
                        color: chartScale === 'log' ? '#ffffff' : '#475569',
                        border: 'none',
                        padding: '5px 10px',
                        borderRadius: '6px',
                        fontSize: '11.5px',
                        fontWeight: 600,
                        cursor: 'pointer'
                      }}
                    >
                      Log Scale
                    </button>
                    <button
                      type="button"
                      onClick={() => setChartScale('linear')}
                      style={{
                        background: chartScale === 'linear' ? '#0f172a' : 'transparent',
                        color: chartScale === 'linear' ? '#ffffff' : '#475569',
                        border: 'none',
                        padding: '5px 10px',
                        borderRadius: '6px',
                        fontSize: '11.5px',
                        fontWeight: 600,
                        cursor: 'pointer'
                      }}
                    >
                      Linear
                    </button>
                  </div>
                </div>

                <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
                  {(() => {
                    const llmRef = Math.max(
                      1,
                      metricMode === 'total'
                        ? (metrics.find((x) => x.id === 'llm')?.totalLatency || maxMetricValue)
                        : (metrics.find((x) => x.id === 'llm')?.gradingLatency || maxMetricValue)
                    );
                    const logMax = Math.log10(Math.max(maxMetricValue, 10) + 1);
                    const sorted = [...metrics].sort((a, b) =>
                      (metricMode === 'total' ? a.totalLatency - b.totalLatency : a.gradingLatency - b.gradingLatency)
                    );

                    return sorted.map((m) => {
                      const val = metricMode === 'total' ? m.totalLatency : m.gradingLatency;
                      const pct =
                        chartScale === 'log'
                          ? Math.max(6, Math.min(100, (Math.log10(Math.max(val, 0.1) + 1) / logMax) * 100))
                          : Math.max(2.5, Math.min(100, (val / maxMetricValue) * 100));
                      const isSel = selectedStrategy === m.id;
                      const speedup = val > 0 && val < llmRef ? llmRef / val : null;
                      const labelVal =
                        val >= 1000
                          ? `${val.toLocaleString(undefined, { maximumFractionDigits: 1 })} ms (${(val / 1000).toFixed(2)} s)`
                          : `${val.toFixed(1)} ms`;

                      return (
                        <div
                          key={m.id}
                          onClick={() => setSelectedStrategy(m.id)}
                          style={{
                            border: isSel ? `1.5px solid ${m.color}` : '1px solid #e2e8f0',
                            borderRadius: '10px',
                            padding: '12px 14px',
                            background: '#ffffff',
                            cursor: 'pointer'
                          }}
                        >
                          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: '8px', marginBottom: '8px' }}>
                            <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                              <span style={{ width: '9px', height: '9px', borderRadius: '3px', background: m.color }} />
                              <span style={{ fontSize: '13px', fontWeight: 700, color: '#0f172a' }}>{m.name}</span>
                              {speedup && speedup >= 1.5 && (
                                <span style={{ fontSize: '10.5px', fontWeight: 600, padding: '2px 7px', borderRadius: '9999px', background: '#f1f5f9', color: '#475569' }}>
                                  {speedup >= 100 ? `${Math.round(speedup)}×` : `${speedup.toFixed(1)}×`} faster than LLM
                                </span>
                              )}
                            </div>
                            <span className="mono-num" style={{ fontSize: '13px', fontWeight: 800, color: '#0f172a' }}>
                              {labelVal}
                            </span>
                          </div>
                          <div style={{ width: '100%', height: '10px', background: '#f1f5f9', borderRadius: '9999px', overflow: 'hidden' }}>
                            <div
                              style={{
                                width: `${pct}%`,
                                height: '100%',
                                borderRadius: '9999px',
                                background: `linear-gradient(90deg, ${m.color}, ${m.darkColor})`,
                                transition: 'width 0.3s ease'
                              }}
                            />
                          </div>
                        </div>
                      );
                    });
                  })()}
                </div>
              </div>
            )}

            {/* TAB 3: Side-by-Side Comparison */}
            {resultTab === 'compare' && (
              <div className="grid-3">
                {GRADERS.map((g) => {
                  const res = allStrategyResults[g.id] || INITIAL_RESULTS[g.id];
                  return (
                    <div
                      key={g.id}
                      style={{
                        border: '1px solid #e2e8f0',
                        borderTop: `3px solid ${g.color}`,
                        borderRadius: '10px',
                        padding: '14px',
                        background: '#ffffff',
                        display: 'flex',
                        flexDirection: 'column',
                        justifyContent: 'space-between',
                        gap: '10px'
                      }}
                    >
                      <div>
                        <div style={{ fontSize: '13px', fontWeight: 700, color: '#0f172a', marginBottom: '6px' }}>{g.name}</div>
                        <p style={{ fontSize: '12px', color: '#475569', lineHeight: 1.55, whiteSpace: 'pre-line' }}>
                          {renderFormattedText(res.final_answer)}
                        </p>
                      </div>
                      <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '11px', color: '#64748b', paddingTop: '8px', borderTop: '1px solid #f1f5f9' }}>
                        <span className="mono-num">{res.total_latency_ms} ms</span>
                        <span className="mono-num">{res.total_llm_calls} LLM calls</span>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
              </>
            )}
          </div>
        </div>
      </div>

      {/* 3-Step Interactive Spotlight Walkthrough */}
      {tourStep !== null && (
        <>
          <div className="tour-backdrop" onClick={closeTour} aria-hidden="true" />
          <div className="tour-popover" role="dialog" aria-modal="true" aria-label={TOUR_STEPS[tourStep].title}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '10px' }}>
              <span
                style={{
                  fontSize: '11px',
                  fontWeight: 800,
                  textTransform: 'uppercase',
                  letterSpacing: '0.06em',
                  color: '#2563eb',
                  background: '#eff6ff',
                  border: '1px solid #bfdbfe',
                  padding: '3px 9px',
                  borderRadius: '9999px'
                }}
              >
                {TOUR_STEPS[tourStep].stepLabel}
              </span>
              <button
                type="button"
                aria-label="Close guided tour"
                onClick={closeTour}
                style={{
                  background: 'transparent',
                  border: 'none',
                  color: '#94a3b8',
                  cursor: 'pointer',
                  padding: '2px',
                  display: 'inline-flex'
                }}
              >
                <X size={16} />
              </button>
            </div>

            <h3 style={{ fontSize: '16px', fontWeight: 800, color: '#0f172a', marginBottom: '6px' }}>
              {TOUR_STEPS[tourStep].title}
            </h3>
            <p style={{ fontSize: '13px', color: '#475569', lineHeight: 1.55, marginBottom: '16px' }}>
              {TOUR_STEPS[tourStep].desc}
            </p>

            {/* Progress Dots + Navigation */}
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '10px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                {TOUR_STEPS.map((_, idx) => (
                  <span
                    key={idx}
                    style={{
                      width: idx === tourStep ? '18px' : '7px',
                      height: '7px',
                      borderRadius: '9999px',
                      background: idx === tourStep ? '#2563eb' : '#cbd5e1',
                      transition: 'all 0.2s ease'
                    }}
                  />
                ))}
              </div>

              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                {tourStep === 0 ? (
                  <button
                    type="button"
                    onClick={closeTour}
                    style={{
                      background: 'transparent',
                      border: 'none',
                      color: '#64748b',
                      fontSize: '12.5px',
                      fontWeight: 600,
                      cursor: 'pointer',
                      padding: '6px 8px'
                    }}
                  >
                    Skip
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => setTourStep((prev) => Math.max(0, prev - 1))}
                    style={{
                      display: 'inline-flex',
                      alignItems: 'center',
                      gap: '4px',
                      background: '#f1f5f9',
                      border: '1px solid #e2e8f0',
                      borderRadius: '8px',
                      color: '#334155',
                      fontSize: '12.5px',
                      fontWeight: 600,
                      cursor: 'pointer',
                      padding: '7px 11px'
                    }}
                  >
                    <ArrowLeft size={14} />
                    <span>Back</span>
                  </button>
                )}

                {tourStep < TOUR_STEPS.length - 1 ? (
                  <button
                    type="button"
                    className="btn-primary"
                    style={{ padding: '7px 14px', fontSize: '12.5px', borderRadius: '8px' }}
                    onClick={() => setTourStep((prev) => prev + 1)}
                  >
                    <span>Next</span>
                    <ArrowRight size={14} />
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn-primary"
                    style={{ padding: '7px 14px', fontSize: '12.5px', borderRadius: '8px' }}
                    onClick={closeTour}
                  >
                    <span>Got it, Start Testing</span>
                  </button>
                )}
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
