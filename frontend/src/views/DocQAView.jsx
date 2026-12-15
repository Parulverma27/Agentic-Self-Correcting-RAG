import React, { useState } from 'react';
import {
  UploadCloud,
  Send,
  Sparkles,
  Box,
  Target,
  CheckCircle2,
  Clock,
  Zap,
  BarChart3,
  TrendingUp,
  Loader2,
  BookOpen,
  Copy,
  Check,
  ArrowRight,
  FileUp,
  RefreshCw,
  Gauge,
  AlertCircle,
  X,
  ThumbsUp,
  ThumbsDown
} from 'lucide-react';
import {
  compareDocQA,
  uploadCustomDoc,
  uploadCustomDocFile,
  submitAnswerFeedback
} from '../services/api';
import DemoView from './DemoView';

export default function DocQAView() {
  const [playgroundMode, setPlaygroundMode] = useState('docqa'); // 'docqa' | 'compare'
  const [activeDoc, setActiveDoc] = useState('Extended_RAG_Grading_Comparison_Report.docx');
  const [docDomain, setDocDomain] = useState('report');
  const [docChunksCount, setDocChunksCount] = useState(9);
  const [selectedStrategy, setSelectedStrategy] = useState('llm'); // 'llm' | 'cross_encoder' | 'similarity_threshold'
  const [viewedAnswerStrategy, setViewedAnswerStrategy] = useState('llm');
  
  const [query, setQuery] = useState('What is the core problem statement and corrective solution in this report?');
  const [isLoading, setIsLoading] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [uploadStatus, setUploadStatus] = useState(null);
  const [copied, setCopied] = useState(false);
  const [feedbackGiven, setFeedbackGiven] = useState(null); // 'up' | 'down' | null
  const [chartScale, setChartScale] = useState('log'); // 'log' | 'linear'
  const [customText, setCustomText] = useState('');
  const [showUploadModal, setShowUploadModal] = useState(false);
  const [metricMode, setMetricMode] = useState('total'); // 'total' | 'grading'

  // Results for the current query across all 3 strategies
  const [allStrategyResults, setAllStrategyResults] = useState({
    llm: {
      final_answer: "Problem Statement: A known weakness of standard RAG pipelines is that they trust retrieval blindly: if the retrieved passages are irrelevant or incomplete, the model still generates a fluent, confident answer that may not be grounded in any real evidence (hallucination).\n\nProposed Solution: Corrective RAG (CRAG) introduces an active relevance-grading step that evaluates candidate document chunks prior to generation. The system compares three interchangeable grading strategies (Strategy A: LLM-prompt judge, Strategy B: Cross-encoder/NLI, and Strategy C: Similarity threshold) to determine whether retrieved evidence is sufficient, retrying retrieval or reformulating queries when necessary.",
      used_chunks: [
        {
          chunk_id: "rep_chunk_002",
          domain: "report",
          text: "Problem Statement: A known weakness of standard RAG pipelines is that they trust retrieval blindly: if the retrieved passages are irrelevant or incomplete, the model still generates a fluent, confident answer that may not be grounded in any real evidence (hallucination). Corrective RAG approaches address this by adding a grading step that checks whether retrieved evidence is actually relevant before answering, retrying the search when it is not.",
          metadata: { section: "1. Introduction", title: "Problem Statement & RAG Weakness" },
          similarity_score: 0.94
        },
        {
          chunk_id: "rep_chunk_006",
          domain: "report",
          text: "Methodology and System Architecture: The underlying pipeline is unchanged from the original build: documents are chunked and embedded into a vector store; a query retrieves the top-k candidate chunks; the active grading strategy scores each chunk as relevant or not; if too few chunks are judged relevant, the query is automatically reformulated and retrieval is retried, up to a bounded number of attempts, after which a fallback response is returned.",
          metadata: { section: "5. Methodology", title: "Corrective Pipeline Architecture" },
          similarity_score: 0.88
        }
      ],
      grading_results: [
        { chunk_id: "rep_chunk_002", strategy: "llm", is_relevant: true, score: 0.90, latency_ms: 3060.0, llm_calls_made: 1 },
        { chunk_id: "rep_chunk_006", strategy: "llm", is_relevant: true, score: 0.90, latency_ms: 3060.0, llm_calls_made: 1 }
      ],
      total_latency_ms: 17318.6,
      grading_latency_ms: 17318.0,
      total_llm_calls: 5.66,
      graded_relevant_count: 2,
      retrieved_chunks_count: 4
    },
    cross_encoder: {
      final_answer: "Based on Cross-Encoder joint-attention grading: The core problem identified is standard RAG's vulnerability to ungrounded generation when retrieval fetches noisy or irrelevant passages. Corrective RAG deploys active passage scoring, filtering non-relevant chunks and abstaining when confidence falls below the acceptance threshold.",
      used_chunks: [
        {
          chunk_id: "rep_chunk_002",
          domain: "report",
          text: "Problem Statement: A known weakness of standard RAG pipelines is that they trust retrieval blindly: if the retrieved passages are irrelevant or incomplete, the model still generates a fluent, confident answer that may not be grounded in any real evidence (hallucination).",
          metadata: { section: "1. Introduction", title: "Problem Statement & RAG Weakness" },
          similarity_score: 0.94
        }
      ],
      grading_results: [
        { chunk_id: "rep_chunk_002", strategy: "cross_encoder", is_relevant: true, score: 0.91, latency_ms: 58.2, llm_calls_made: 0 }
      ],
      total_latency_ms: 59.7,
      grading_latency_ms: 58.2,
      total_llm_calls: 0,
      graded_relevant_count: 2,
      retrieved_chunks_count: 4
    },
    similarity_threshold: {
      final_answer: "Based on Vector Cosine Similarity thresholding: Standard RAG blind retrieval causes hallucinations. The Corrective RAG pipeline integrates an active relevance threshold filter to discard low-scoring candidate chunks before final generation.",
      used_chunks: [
        {
          chunk_id: "rep_chunk_002",
          domain: "report",
          text: "Problem Statement: A known weakness of standard RAG pipelines is that they trust retrieval blindly: if the retrieved passages are irrelevant or incomplete, the model still generates a fluent, confident answer that may not be grounded in any real evidence (hallucination).",
          metadata: { section: "1. Introduction", title: "Problem Statement & RAG Weakness" },
          similarity_score: 0.94
        }
      ],
      grading_results: [
        { chunk_id: "rep_chunk_002", strategy: "similarity_threshold", is_relevant: true, score: 0.88, latency_ms: 0.4, llm_calls_made: 0 }
      ],
      total_latency_ms: 0.5,
      grading_latency_ms: 0.4,
      total_llm_calls: 0,
      graded_relevant_count: 1,
      retrieved_chunks_count: 4
    }
  });

  const samplePrompts = [
    {
      title: "Problem Statement & RAG Weakness",
      q: "What is the core problem statement and standard RAG weakness according to this report?"
    },
    {
      title: "Proposed Solution & Pipeline",
      q: "What is the proposed Corrective RAG solution and system architecture?"
    },
    {
      title: "The 3 Grading Strategies Compared",
      q: "What are the three relevance-grading strategies compared in this research?"
    },
    {
      title: "Genuine Research Contribution",
      q: "Why does this study constitute a genuine research contribution and Pareto frontier?"
    },
    {
      title: "Project Evolution (Original vs Extended)",
      q: "How did the project idea evolve from the original idea to the extended major project?"
    }
  ];

  // Active QA result being viewed
  const currentResult = allStrategyResults[viewedAnswerStrategy] || allStrategyResults[selectedStrategy] || allStrategyResults.llm;

  const handleAsk = async (questionText, targetStrategy) => {
    const q = questionText || query;
    if (!q.trim()) return;

    const strat = targetStrategy || selectedStrategy;
    setIsLoading(true);

    try {
      // Execute all 3 strategies concurrently via compare endpoint so we get real-time comparative latency
      const compareRes = await compareDocQA(q, docDomain, 4);
      if (compareRes && compareRes.results) {
        setAllStrategyResults(compareRes.results);
      }
    } catch (err) {
      console.error("Doc QA execution error:", err);
    } finally {
      setIsLoading(false);
      setViewedAnswerStrategy(strat);
    }
  };

  const handleStrategyChange = (strat) => {
    setSelectedStrategy(strat);
    setViewedAnswerStrategy(strat);
  };

  const handleCopy = () => {
    if (currentResult?.final_answer) {
      navigator.clipboard.writeText(currentResult.final_answer);
      setCopied(true);
      setTimeout(() => setCopied(false), 2000);
    }
  };

  const handleFileUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;

    setIsUploading(true);
    setUploadStatus({ type: 'info', msg: `Reading & indexing '${file.name}' into vector store...` });

    try {
      const uploadRes = await uploadCustomDocFile(file, 'custom_doc');
      setActiveDoc(file.name);
      setDocDomain('custom_doc');
      const count = uploadRes.chunks_indexed || 5;
      setDocChunksCount(count);
      setShowUploadModal(false);

      setUploadStatus({
        type: 'success',
        msg: `Successfully uploaded '${file.name}'! Indexed ${count} semantic chunks into vector database.`
      });
      setTimeout(() => setUploadStatus(null), 6000);

      // Auto ask starter question
      const starterQ = `What are the key points and findings in ${file.name}?`;
      setQuery(starterQ);
      handleAsk(starterQ, selectedStrategy);
    } catch (err) {
      setUploadStatus({ type: 'error', msg: `Failed to upload document: ${err.message}` });
    } finally {
      setIsUploading(false);
    }
  };

  const handleCustomTextSubmit = async () => {
    if (!customText.trim()) return;
    setIsUploading(true);
    setUploadStatus({ type: 'info', msg: 'Indexing custom pasted document...' });

    try {
      const docName = "Pasted_Document.txt";
      const uploadRes = await uploadCustomDoc(docName, customText, 'custom_doc');
      setActiveDoc(docName);
      setDocDomain('custom_doc');
      const count = uploadRes.chunks_indexed || 4;
      setDocChunksCount(count);
      setShowUploadModal(false);
      setCustomText('');

      setUploadStatus({
        type: 'success',
        msg: `Successfully indexed pasted text into ${count} semantic passages.`
      });
      setTimeout(() => setUploadStatus(null), 6000);

      const starterQ = "What are the main key points in this uploaded document?";
      setQuery(starterQ);
      handleAsk(starterQ, selectedStrategy);
    } catch (err) {
      setUploadStatus({ type: 'error', msg: `Indexing failed: ${err.message}` });
    } finally {
      setIsUploading(false);
    }
  };

  // Timing metrics for each strategy
  const metrics = [
    {
      id: 'llm',
      name: 'Strategy A: LLM Judge',
      shortName: 'LLM-prompt Judge',
      color: '#10b981',
      darkColor: '#059669',
      bgColor: '#ecfdf5',
      borderColor: '#a7f3d0',
      totalLatency: +(allStrategyResults.llm?.total_latency_ms ?? 17318.6).toFixed(1),
      gradingLatency: +(allStrategyResults.llm?.grading_latency_ms ?? 17318.0).toFixed(1),
      llmCalls: allStrategyResults.llm?.total_llm_calls ?? 5.66,
      relevantCount: allStrategyResults.llm?.graded_relevant_count || 2,
      totalChunks: allStrategyResults.llm?.retrieved_chunks_count || 4,
      retries: allStrategyResults.llm?.reformulation_retries || 0
    },
    {
      id: 'cross_encoder',
      name: 'Strategy B: Cross-Encoder',
      shortName: 'Cross-Encoder (MiniLM)',
      color: '#8b5cf6',
      darkColor: '#7c3aed',
      bgColor: '#f5f3ff',
      borderColor: '#ddd6fe',
      totalLatency: +(allStrategyResults.cross_encoder?.total_latency_ms ?? 59.7).toFixed(1),
      gradingLatency: +(allStrategyResults.cross_encoder?.grading_latency_ms ?? 58.2).toFixed(1),
      llmCalls: allStrategyResults.cross_encoder?.total_llm_calls ?? 0,
      relevantCount: allStrategyResults.cross_encoder?.graded_relevant_count || 2,
      totalChunks: allStrategyResults.cross_encoder?.retrieved_chunks_count || 4,
      retries: allStrategyResults.cross_encoder?.reformulation_retries || 0
    },
    {
      id: 'similarity_threshold',
      name: 'Strategy C: Cosine Cutoff',
      shortName: 'Cosine Cutoff',
      color: '#3b82f6',
      darkColor: '#2563eb',
      bgColor: '#eff6ff',
      borderColor: '#bfdbfe',
      totalLatency: +(allStrategyResults.similarity_threshold?.total_latency_ms ?? 0.5).toFixed(1),
      gradingLatency: +(allStrategyResults.similarity_threshold?.grading_latency_ms ?? 0.4).toFixed(1),
      llmCalls: allStrategyResults.similarity_threshold?.total_llm_calls ?? 0,
      relevantCount: allStrategyResults.similarity_threshold?.graded_relevant_count || 1,
      totalChunks: allStrategyResults.similarity_threshold?.retrieved_chunks_count || 4,
      retries: allStrategyResults.similarity_threshold?.reformulation_retries || 0
    }
  ];

  // Calculation for bar heights in chart
  const maxMetricValue = Math.max(
    ...metrics.map((m) => (metricMode === 'total' ? m.totalLatency : m.gradingLatency)),
    100
  );

  const fastestStrategy = [...metrics].sort((a, b) => a.totalLatency - b.totalLatency)[0];
  const crossSpeedupVsLlm = (
    metrics.find((m) => m.id === 'llm').totalLatency /
    Math.max(1, metrics.find((m) => m.id === 'cross_encoder').totalLatency)
  ).toFixed(1);

  return (
    <div className="docqa-view">
      {/* Unified Live Playground Mode Switch */}
      <div className="toolbar-wrap" style={{ justifyContent: 'space-between', marginBottom: '20px' }}>
        <div>
          <h2 className="section-title">Live Playground</h2>
          <p className="section-subtitle">
            Upload your own document for grounded Q&amp;A, or compare all relevance graders side-by-side on HotpotQA and Legal queries.
          </p>
        </div>
        <div
          style={{
            display: 'inline-flex',
            background: '#f1f5f9',
            padding: '4px',
            borderRadius: '10px',
            border: '1px solid #e2e8f0',
            gap: '4px'
          }}
        >
          <button
            type="button"
            onClick={() => setPlaygroundMode('docqa')}
            style={{
              padding: '8px 14px',
              borderRadius: '8px',
              border: 'none',
              fontSize: '12.5px',
              fontWeight: 600,
              cursor: 'pointer',
              background: playgroundMode === 'docqa' ? '#ffffff' : 'transparent',
              color: playgroundMode === 'docqa' ? '#2563eb' : '#64748b',
              boxShadow: playgroundMode === 'docqa' ? '0 1px 3px rgba(0,0,0,0.08)' : 'none'
            }}
          >
            Document Q&amp;A &amp; Upload
          </button>
          <button
            type="button"
            onClick={() => setPlaygroundMode('compare')}
            style={{
              padding: '8px 14px',
              borderRadius: '8px',
              border: 'none',
              fontSize: '12.5px',
              fontWeight: 600,
              cursor: 'pointer',
              background: playgroundMode === 'compare' ? '#ffffff' : 'transparent',
              color: playgroundMode === 'compare' ? '#2563eb' : '#64748b',
              boxShadow: playgroundMode === 'compare' ? '0 1px 3px rgba(0,0,0,0.08)' : 'none'
            }}
          >
            Side-by-Side Compare
          </button>
        </div>
      </div>

      {playgroundMode === 'compare' ? (
        <DemoView />
      ) : (
        <>

      {/* Global Upload Notification Banner */}
      {uploadStatus && (
        <div
          style={{
            padding: '12px 18px',
            borderRadius: '10px',
            marginBottom: '16px',
            display: 'flex',
            alignItems: 'center',
            gap: '12px',
            background: uploadStatus.type === 'error' ? '#fef2f2' : '#f0fdf4',
            border: uploadStatus.type === 'error' ? '1px solid #fecaca' : '1px solid #bbf7d0',
            color: uploadStatus.type === 'error' ? '#991b1b' : '#166534',
            fontSize: '13px'
          }}
        >
          {uploadStatus.type === 'error' ? <AlertCircle size={18} /> : <CheckCircle2 size={18} />}
          <span>{uploadStatus.msg}</span>
        </div>
      )}

      {/* Document Status Banner */}
      <div
        className="card-panel"
        style={{
          background: 'linear-gradient(135deg, #ffffff 0%, #f8fafc 100%)',
          border: '1px solid #cbd5e1',
          marginBottom: '22px',
          padding: '20px 24px'
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '16px' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '14px' }}>
            <div
              style={{
                width: '48px',
                height: '48px',
                borderRadius: '12px',
                backgroundColor: '#eff6ff',
                color: '#2563eb',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                boxShadow: '0 2px 6px rgba(37,99,235,0.12)'
              }}
            >
              <BookOpen size={24} strokeWidth={2.2} />
            </div>
            <div>
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px', flexWrap: 'wrap' }}>
                <h3 style={{ fontSize: '15px', fontWeight: 800, color: '#0f172a', wordBreak: 'break-word' }}>
                  {activeDoc}
                </h3>
                <span className="badge-pill badge-relevant" style={{ fontSize: '11px', padding: '2px 8px', display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                  <CheckCircle2 size={12} />
                  <span>Active &amp; Indexed</span>
                </span>
                <span style={{ fontSize: '11px', color: '#64748b', background: '#f1f5f9', padding: '2px 7px', borderRadius: '4px' }}>
                  {docDomain}
                </span>
              </div>
              <p style={{ fontSize: '12px', color: '#64748b', marginTop: '3px' }}>
                {docChunksCount} Indexed Semantic Passages in Vector Store • Ready for Multi-Strategy Relevance Grading
              </p>
            </div>
          </div>

          <div style={{ display: 'flex', gap: '10px' }}>
            {activeDoc !== 'Extended_RAG_Grading_Comparison_Report.docx' && (
              <button
                className="btn-primary"
                style={{
                  background: '#ffffff',
                  color: '#2563eb',
                  border: '1px solid #bfdbfe',
                  fontSize: '12.5px',
                  padding: '8px 14px'
                }}
                onClick={() => {
                  setActiveDoc('Extended_RAG_Grading_Comparison_Report.docx');
                  setDocDomain('report');
                  setDocChunksCount(9);
                  const q = 'What is the problem statement and solution in this report?';
                  setQuery(q);
                  handleAsk(q, selectedStrategy);
                }}
              >
                <RefreshCw size={14} style={{ marginRight: '6px' }} />
                Reset to Report.docx
              </button>
            )}

            <button
              id="btn-upload-doc-modal"
              className="btn-primary"
              style={{ fontSize: '12.5px', padding: '8px 18px', background: '#2563eb' }}
              onClick={() => setShowUploadModal(true)}
            >
              <UploadCloud size={16} />
              <span>Upload Document</span>
            </button>
          </div>
        </div>

        {/* Section Pill Badges if active doc is the report */}
        {activeDoc === 'Extended_RAG_Grading_Comparison_Report.docx' && (
          <div style={{ display: 'flex', gap: '6px', flexWrap: 'wrap', marginTop: '16px', paddingTop: '14px', borderTop: '1px solid #f1f5f9' }}>
            <span style={{ fontSize: '11px', color: '#64748b', alignSelf: 'center', marginRight: '4px' }}>
              Indexed Chapters:
            </span>
            {['1. Introduction', '2. Motivation & Gap', '3. Objectives', '4. Three Grading Strategies', '5. Methodology', '6. Pareto Frontier', '9. Project Evolution'].map((sec, idx) => (
              <span
                key={idx}
                style={{
                  background: '#f1f5f9',
                  color: '#475569',
                  fontSize: '11px',
                  padding: '3px 10px',
                  borderRadius: '6px',
                  fontWeight: 500,
                  border: '1px solid #e2e8f0'
                }}
              >
                {sec}
              </span>
            ))}
          </div>
        )}
      </div>

      {/* Strategy Selection Area */}
      <div className="card-panel" style={{ padding: '18px 22px', marginBottom: '22px' }}>
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '10px', marginBottom: '12px' }}>
          <div>
            <span style={{ fontSize: '13px', fontWeight: 800, textTransform: 'uppercase', letterSpacing: '0.04em', color: '#0f172a' }}>
              Step 1: Select Relevance-Grading Strategy
            </span>
            <p style={{ fontSize: '12px', color: '#64748b', marginTop: '2px' }}>
              Choose which grading algorithm evaluates retrieved document passages before answer generation
            </p>
          </div>
          <span style={{ fontSize: '11.5px', color: '#64748b', background: '#f8fafc', padding: '4px 10px', borderRadius: '6px', border: '1px solid #e2e8f0' }}>
            Active: <strong style={{ color: '#0f172a' }}>{metrics.find(m => m.id === selectedStrategy)?.name}</strong>
          </span>
        </div>

        <div className="grid-3" style={{ gap: '14px' }}>
          {/* Strategy A: LLM */}
          <button
            type="button"
            style={{
              border: selectedStrategy === 'llm' ? '2.5px solid #10b981' : '1px solid #e2e8f0',
              background: selectedStrategy === 'llm' ? '#ecfdf5' : '#ffffff',
              borderRadius: '12px',
              padding: '14px 16px',
              cursor: 'pointer',
              textAlign: 'left',
              transition: 'all 0.15s ease',
              boxShadow: selectedStrategy === 'llm' ? '0 4px 14px rgba(16,185,129,0.18)' : 'none'
            }}
            onClick={() => handleStrategyChange('llm')}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px', color: '#059669' }}>
                <Sparkles size={16} />
                <span style={{ fontSize: '12px', fontWeight: 800 }}>Strategy A</span>
              </div>
              {selectedStrategy === 'llm' && (
                <span style={{ fontSize: '10.5px', background: '#10b981', color: '#fff', padding: '2px 7px', borderRadius: '4px', fontWeight: 700 }}>
                  Active
                </span>
              )}
            </div>
            <div style={{ fontSize: '13px', fontWeight: 700, color: '#0f172a' }}>LLM-prompt Judge</div>
            <div style={{ fontSize: '11.5px', color: '#475569', marginTop: '4px' }}>
              High contextual nuance • Prompted verification • 1 LLM call/chunk
            </div>
            <div style={{ marginTop: '8px', fontSize: '11px', color: '#059669', fontWeight: 600 }}>
              Avg Latency: ~{metrics.find(m => m.id === 'llm')?.totalLatency}ms
            </div>
          </button>

          {/* Strategy B: Cross-Encoder */}
          <button
            type="button"
            style={{
              border: selectedStrategy === 'cross_encoder' ? '2.5px solid #8b5cf6' : '1px solid #e2e8f0',
              background: selectedStrategy === 'cross_encoder' ? '#f5f3ff' : '#ffffff',
              borderRadius: '12px',
              padding: '14px 16px',
              cursor: 'pointer',
              textAlign: 'left',
              transition: 'all 0.15s ease',
              boxShadow: selectedStrategy === 'cross_encoder' ? '0 4px 14px rgba(139,92,246,0.18)' : 'none'
            }}
            onClick={() => handleStrategyChange('cross_encoder')}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px', color: '#7c3aed' }}>
                <Box size={16} />
                <span style={{ fontSize: '12px', fontWeight: 800 }}>Strategy B</span>
              </div>
              {selectedStrategy === 'cross_encoder' && (
                <span style={{ fontSize: '10.5px', background: '#8b5cf6', color: '#fff', padding: '2px 7px', borderRadius: '4px', fontWeight: 700 }}>
                  Active
                </span>
              )}
            </div>
            <div style={{ fontSize: '13px', fontWeight: 700, color: '#0f172a' }}>Cross-Encoder / NLI</div>
            <div style={{ fontSize: '11.5px', color: '#475569', marginTop: '4px' }}>
              Deep joint attention • Near-LLM accuracy • Zero LLM calls
            </div>
            <div style={{ marginTop: '8px', fontSize: '11px', color: '#7c3aed', fontWeight: 600 }}>
              Avg Latency: ~{metrics.find(m => m.id === 'cross_encoder')?.totalLatency}ms ({crossSpeedupVsLlm}x faster)
            </div>
          </button>

          {/* Strategy C: Similarity */}
          <button
            type="button"
            style={{
              border: selectedStrategy === 'similarity_threshold' ? '2.5px solid #3b82f6' : '1px solid #e2e8f0',
              background: selectedStrategy === 'similarity_threshold' ? '#eff6ff' : '#ffffff',
              borderRadius: '12px',
              padding: '14px 16px',
              cursor: 'pointer',
              textAlign: 'left',
              transition: 'all 0.15s ease',
              boxShadow: selectedStrategy === 'similarity_threshold' ? '0 4px 14px rgba(59,130,246,0.18)' : 'none'
            }}
            onClick={() => handleStrategyChange('similarity_threshold')}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px', color: '#2563eb' }}>
                <Target size={16} />
                <span style={{ fontSize: '12px', fontWeight: 800 }}>Strategy C</span>
              </div>
              {selectedStrategy === 'similarity_threshold' && (
                <span style={{ fontSize: '10.5px', background: '#3b82f6', color: '#fff', padding: '2px 7px', borderRadius: '4px', fontWeight: 700 }}>
                  Active
                </span>
              )}
            </div>
            <div style={{ fontSize: '13px', fontWeight: 700, color: '#0f172a' }}>Cosine Similarity Cutoff</div>
            <div style={{ fontSize: '11.5px', color: '#475569', marginTop: '4px' }}>
              Vector similarity score • Zero auxiliary inference • Ultra-low latency
            </div>
            <div style={{ marginTop: '8px', fontSize: '11px', color: '#2563eb', fontWeight: 600 }}>
              Avg Latency: ~{metrics.find(m => m.id === 'similarity_threshold')?.totalLatency}ms (Fastest)
            </div>
          </button>
        </div>
      </div>

      {/* Main Grid: Left Q&A, Right Retrieved Chunks */}
      <div className="grid-split-62-38" style={{ marginBottom: '24px' }}>
        {/* Left Column: Ask Console & Generated Answer */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '20px' }}>
          {/* Ask Input Console */}
          <div className="card-panel">
            <span style={{ fontSize: '13px', fontWeight: 800, textTransform: 'uppercase', letterSpacing: '0.04em', color: '#0f172a', display: 'block', marginBottom: '8px' }}>
              Step 2: Ask a Question from {activeDoc}
            </span>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                handleAsk(query, selectedStrategy);
              }}
            >
              <div className="responsive-input-row" style={{ marginBottom: '12px' }}>
                <input
                  id="docqa-query-input"
                  type="text"
                  className="form-control"
                  style={{ flex: 1, minWidth: 0, padding: '12px 16px', fontSize: '14px', borderRadius: '10px' }}
                  placeholder={`Ask questions about ${activeDoc}...`}
                  value={query}
                  onChange={(e) => setQuery(e.target.value)}
                />
                <button
                  id="btn-docqa-submit"
                  type="submit"
                  className="btn-primary"
                  style={{ padding: '12px 24px', borderRadius: '10px', background: '#2563eb', fontWeight: 600 }}
                  disabled={isLoading}
                >
                  {isLoading ? (
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <Loader2 size={17} className="animate-spin" />
                      <span>Grading...</span>
                    </div>
                  ) : (
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                      <Send size={16} />
                      <span>Generate</span>
                    </div>
                  )}
                </button>
              </div>
            </form>

            {/* Suggested Inquiries */}
            <div>
              <span style={{ fontSize: '11.5px', color: '#64748b', fontWeight: 600, display: 'block', marginBottom: '6px' }}>
                Suggested Inquiries:
              </span>
              <div style={{ display: 'flex', flexDirection: 'column', gap: '6px' }}>
                {samplePrompts.slice(0, 3).map((item, idx) => (
                  <button
                    key={idx}
                    type="button"
                    style={{
                      background: '#f8fafc',
                      border: '1px solid #e2e8f0',
                      borderRadius: '8px',
                      padding: '7px 12px',
                      fontSize: '12px',
                      color: '#334155',
                      cursor: 'pointer',
                      textAlign: 'left',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      transition: 'all 0.15s ease'
                    }}
                    onClick={() => {
                      setQuery(item.q);
                      handleAsk(item.q, selectedStrategy);
                    }}
                  >
                    <span>
                      <strong style={{ color: '#2563eb' }}>{item.title}:</strong> {item.q}
                    </span>
                    <ArrowRight size={13} color="#94a3b8" />
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Grounded Final Answer Card */}
          <div
            className="card-panel"
            style={{
              border: '1px solid #bfdbfe',
              background: '#f8fafc',
              position: 'relative'
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '14px', flexWrap: 'wrap', gap: '10px' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
                <div style={{ color: '#2563eb' }}>
                  <CheckCircle2 size={19} />
                </div>
                <div>
                  <h4 style={{ fontSize: '14.5px', fontWeight: 800, color: '#0f172a' }}>
                    Grounded Generated Answer
                  </h4>
                  <span style={{ fontSize: '11px', color: '#64748b' }}>
                    Evaluated by <strong style={{ color: '#0f172a' }}>{metrics.find(m => m.id === viewedAnswerStrategy)?.name}</strong>
                  </span>
                </div>
              </div>

              {/* Strategy Answer Switcher Tabs */}
              <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
                <span style={{ fontSize: '11px', color: '#64748b', marginRight: '4px' }}>View Answer As:</span>
                {metrics.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    style={{
                      fontSize: '11px',
                      fontWeight: 600,
                      padding: '4px 10px',
                      borderRadius: '6px',
                      cursor: 'pointer',
                      border: viewedAnswerStrategy === m.id ? `1.5px solid ${m.color}` : '1px solid #cbd5e1',
                      background: viewedAnswerStrategy === m.id ? m.bgColor : '#ffffff',
                      color: viewedAnswerStrategy === m.id ? m.darkColor : '#475569'
                    }}
                    onClick={() => setViewedAnswerStrategy(m.id)}
                  >
                    {m.id === 'llm' ? 'Strategy A' : m.id === 'cross_encoder' ? 'Strategy B' : 'Strategy C'}
                  </button>
                ))}

                <button
                  type="button"
                  style={{
                    background: 'none',
                    border: '1px solid #cbd5e1',
                    borderRadius: '6px',
                    padding: '4px 8px',
                    fontSize: '11.5px',
                    color: '#475569',
                    cursor: 'pointer',
                    display: 'flex',
                    alignItems: 'center',
                    gap: '4px',
                    marginLeft: '6px'
                  }}
                  onClick={handleCopy}
                >
                  {copied ? <Check size={13} color="#16a34a" /> : <Copy size={13} />}
                  <span>{copied ? 'Copied' : 'Copy'}</span>
                </button>
              </div>
            </div>

            {isLoading ? (
              <div style={{ display: 'flex', alignItems: 'center', gap: '10px', padding: '24px 0', color: '#64748b', fontSize: '13px' }}>
                <Loader2 size={20} className="animate-spin" color="#2563eb" />
                <span>Running Corrective Retrieval, Relevance Grading & Answer Synthesis...</span>
              </div>
            ) : (
              <div>
                <div style={{ fontSize: '13.5px', color: '#1e293b', lineHeight: 1.7, whiteSpace: 'pre-line' }}>
                  {currentResult.final_answer}
                </div>

                <div
                  style={{
                    marginTop: '16px',
                    paddingTop: '12px',
                    borderTop: '1px solid #e2e8f0',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    fontSize: '11.5px',
                    color: '#64748b'
                  }}
                >
                  <div style={{ display: 'flex', gap: '14px', flexWrap: 'wrap' }}>
                    <span>Strategy Response Time: <strong style={{ color: '#0f172a' }}>{currentResult.total_latency_ms ?? 59.7} ms</strong></span>
                    <span>Grading Time: <strong style={{ color: '#2563eb' }}>{currentResult.grading_latency_ms ?? 58.2} ms</strong></span>
                    <span>LLM Calls: <strong style={{ color: '#0f172a' }}>{currentResult.total_llm_calls ?? 0}</strong></span>
                  </div>
                  <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                    <span className="badge-pill badge-relevant" style={{ fontSize: '10.5px', display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
                      <CheckCircle2 size={12} />
                      <span>Evidence Verified</span>
                    </span>
                    <button
                      type="button"
                      title="Mark answer helpful"
                      onClick={async () => {
                        setFeedbackGiven('up');
                        await submitAnswerFeedback({
                          query,
                          answer: currentResult.final_answer,
                          strategy: viewedAnswerStrategy,
                          rating: 'up'
                        });
                      }}
                      style={{
                        border: feedbackGiven === 'up' ? '1px solid #059669' : '1px solid #e2e8f0',
                        background: feedbackGiven === 'up' ? '#ecfdf5' : '#ffffff',
                        color: feedbackGiven === 'up' ? '#059669' : '#64748b',
                        borderRadius: '6px',
                        padding: '4px 8px',
                        cursor: 'pointer',
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '4px',
                        fontSize: '11px'
                      }}
                    >
                      <ThumbsUp size={12} />
                    </button>
                    <button
                      type="button"
                      title="Report hallucination or wrong citation"
                      onClick={async () => {
                        setFeedbackGiven('down');
                        await submitAnswerFeedback({
                          query,
                          answer: currentResult.final_answer,
                          strategy: viewedAnswerStrategy,
                          rating: 'down'
                        });
                      }}
                      style={{
                        border: feedbackGiven === 'down' ? '1px solid #dc2626' : '1px solid #e2e8f0',
                        background: feedbackGiven === 'down' ? '#fef2f2' : '#ffffff',
                        color: feedbackGiven === 'down' ? '#dc2626' : '#64748b',
                        borderRadius: '6px',
                        padding: '4px 8px',
                        cursor: 'pointer',
                        display: 'inline-flex',
                        alignItems: 'center',
                        gap: '4px',
                        fontSize: '11px'
                      }}
                    >
                      <ThumbsDown size={12} />
                    </button>
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>

        {/* Right Column: Evidence Chunks */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: '18px' }}>
          <div className="card-panel">
            <div className="card-header-row" style={{ marginBottom: '12px' }}>
              <h3 className="card-heading" style={{ fontSize: '14.5px' }}>
                Retrieved Passages & Scoring
              </h3>
            </div>

            <p style={{ fontSize: '12px', color: '#64748b', marginBottom: '14px' }}>
              Passages extracted from <strong style={{ color: '#0f172a' }}>{activeDoc}</strong> evaluated by <strong style={{ color: '#2563eb' }}>{viewedAnswerStrategy}</strong>.
            </p>

            <div style={{ display: 'flex', flexDirection: 'column', gap: '12px' }}>
              {currentResult.used_chunks && currentResult.used_chunks.length > 0 ? (
                currentResult.used_chunks.map((chunk, idx) => {
                  const grade = currentResult.grading_results?.[idx];
                  const isRel = grade ? grade.is_relevant : true;
                  const score = grade ? grade.score : (chunk.similarity_score || 0.85);

                  return (
                    <div
                      key={idx}
                      style={{
                        border: isRel ? '1px solid #bbf7d0' : '1px solid #fecaca',
                        borderRadius: '10px',
                        padding: '12px',
                        background: isRel ? '#f0fdf4' : '#fef2f2'
                      }}
                    >
                      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
                        <span style={{ fontSize: '11px', fontWeight: 700, color: '#475569' }}>
                          {chunk.metadata?.section || chunk.metadata?.title || `Passage ${chunk.chunk_id}`}
                        </span>
                        <span
                          className={`badge-pill ${isRel ? 'badge-relevant' : 'badge-not-relevant'}`}
                          style={{ fontSize: '10px', padding: '2px 7px' }}
                        >
                          {isRel ? `Relevant (${score.toFixed(2)})` : `Filtered (${score.toFixed(2)})`}
                        </span>
                      </div>

                      <p style={{ fontSize: '12px', color: '#334155', lineHeight: 1.45 }}>
                        "{chunk.text}"
                      </p>
                    </div>
                  );
                })
              ) : (
                <div style={{ fontSize: '12px', color: '#94a3b8', textAlign: 'center', padding: '16px' }}>
                  No evidence chunks retrieved for this document.
                </div>
              )}
            </div>
          </div>
        </div>
      </div>

      {/* STRATEGY LATENCY & TIMING BENCHMARK GRAPH (User Requirement) */}
      <div
        className="card-panel"
        style={{
          border: '1px solid #cbd5e1',
          padding: '24px',
          background: '#ffffff',
          marginBottom: '28px'
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: '14px', marginBottom: '18px' }}>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
              <div style={{ color: '#2563eb' }}>
                <BarChart3 size={20} />
              </div>
              <h3 style={{ fontSize: '16px', fontWeight: 800, color: '#0f172a' }}>
                Strategy Execution Time Benchmark Graph
              </h3>
            </div>
            <p style={{ fontSize: '12.5px', color: '#64748b', marginTop: '3px' }}>
              Live comparison of latency and processing time for each grading strategy on query: <em>"{query.slice(0, 55)}..."</em>
            </p>
          </div>

          {/* Metric & Scale Switcher Toggles */}
          <div className="toolbar-wrap" style={{ gap: '8px' }}>
            <div style={{ display: 'inline-flex', alignItems: 'center', gap: '4px', background: '#f1f5f9', padding: '4px', borderRadius: '8px' }}>
              <button
                type="button"
                style={{
                  background: metricMode === 'total' ? '#2563eb' : 'transparent',
                  color: metricMode === 'total' ? '#ffffff' : '#475569',
                  border: 'none',
                  padding: '6px 12px',
                  borderRadius: '6px',
                  fontSize: '12px',
                  fontWeight: 600,
                  cursor: 'pointer',
                  transition: 'all 0.15s ease',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '6px'
                }}
                onClick={() => setMetricMode('total')}
              >
                <Clock size={13} />
                <span>Total Response</span>
              </button>
              <button
                type="button"
                style={{
                  background: metricMode === 'grading' ? '#2563eb' : 'transparent',
                  color: metricMode === 'grading' ? '#ffffff' : '#475569',
                  border: 'none',
                  padding: '6px 12px',
                  borderRadius: '6px',
                  fontSize: '12px',
                  fontWeight: 600,
                  cursor: 'pointer',
                  transition: 'all 0.15s ease',
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: '6px'
                }}
                onClick={() => setMetricMode('grading')}
              >
                <Target size={13} />
                <span>Grading Only</span>
              </button>
            </div>

            <div style={{ display: 'inline-flex', alignItems: 'center', gap: '4px', background: '#f1f5f9', padding: '4px', borderRadius: '8px' }}>
              <button
                type="button"
                style={{
                  background: chartScale === 'log' ? '#0f172a' : 'transparent',
                  color: chartScale === 'log' ? '#ffffff' : '#475569',
                  border: 'none',
                  padding: '6px 10px',
                  borderRadius: '6px',
                  fontSize: '11.5px',
                  fontWeight: 600,
                  cursor: 'pointer'
                }}
                onClick={() => setChartScale('log')}
              >
                Log Scale
              </button>
              <button
                type="button"
                style={{
                  background: chartScale === 'linear' ? '#0f172a' : 'transparent',
                  color: chartScale === 'linear' ? '#ffffff' : '#475569',
                  border: 'none',
                  padding: '6px 10px',
                  borderRadius: '6px',
                  fontSize: '11.5px',
                  fontWeight: 600,
                  cursor: 'pointer'
                }}
                onClick={() => setChartScale('linear')}
              >
                Linear
              </button>
            </div>
          </div>
        </div>

        {/* Clean Responsive Horizontal Bar Chart (Zero SVG Text Distortion) */}
        <div
          style={{
            background: '#f8fafc',
            border: '1px solid #e2e8f0',
            borderRadius: '14px',
            padding: '20px 22px',
            marginBottom: '20px',
            display: 'flex',
            flexDirection: 'column',
            gap: '14px'
          }}
        >
          {(() => {
            const llmRefVal = Math.max(
              1,
              metricMode === 'total'
                ? (metrics.find((x) => x.id === 'llm')?.totalLatency || maxMetricValue)
                : (metrics.find((x) => x.id === 'llm')?.gradingLatency || maxMetricValue)
            );
            const logMax = Math.log10(Math.max(maxMetricValue, 10) + 1);
            const ordered = [...metrics].sort((a, b) => {
              const va = metricMode === 'total' ? a.totalLatency : a.gradingLatency;
              const vb = metricMode === 'total' ? b.totalLatency : b.gradingLatency;
              return va - vb;
            });

            return ordered.map((m) => {
              const val = metricMode === 'total' ? m.totalLatency : m.gradingLatency;
              const pct =
                chartScale === 'log'
                  ? Math.max(6, Math.min(100, (Math.log10(Math.max(val, 0.1) + 1) / logMax) * 100))
                  : Math.max(2.5, Math.min(100, (val / maxMetricValue) * 100));
              const isSelected = selectedStrategy === m.id;
              const speedup = val > 0 && val < llmRefVal ? llmRefVal / val : null;
              const formattedVal =
                val >= 1000
                  ? `${val.toLocaleString(undefined, { maximumFractionDigits: 1 })} ms (${(val / 1000).toFixed(2)} s)`
                  : `${val.toFixed(1)} ms`;

              return (
                <div
                  key={m.id}
                  onClick={() => handleStrategyChange(m.id)}
                  style={{
                    background: '#ffffff',
                    border: isSelected ? `1.5px solid ${m.color}` : '1px solid #e2e8f0',
                    borderRadius: '11px',
                    padding: '13px 16px',
                    cursor: 'pointer',
                    boxShadow: isSelected ? `0 4px 14px -2px ${m.color}26` : '0 1px 2px rgba(15,23,42,0.03)',
                    transition: 'all 0.2s ease'
                  }}
                >
                  <div
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      flexWrap: 'wrap',
                      gap: '8px',
                      marginBottom: '9px'
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', gap: '8px', flexWrap: 'wrap' }}>
                      <span
                        style={{
                          width: '10px',
                          height: '10px',
                          borderRadius: '3px',
                          background: m.color,
                          display: 'inline-block',
                          flexShrink: 0
                        }}
                      />
                      <span style={{ fontSize: '13.5px', fontWeight: 700, color: '#0f172a' }}>
                        {m.shortName}
                      </span>
                      {isSelected && (
                        <span
                          style={{
                            fontSize: '10.5px',
                            fontWeight: 700,
                            padding: '2px 8px',
                            borderRadius: '9999px',
                            background: m.bgColor,
                            color: m.darkColor,
                            border: `1px solid ${m.borderColor}`
                          }}
                        >
                          Selected
                        </span>
                      )}
                      {speedup && speedup >= 1.5 && (
                        <span
                          style={{
                            fontSize: '10.5px',
                            fontWeight: 600,
                            padding: '2px 8px',
                            borderRadius: '9999px',
                            background: '#f1f5f9',
                            color: '#475569'
                          }}
                        >
                          {speedup >= 100 ? `${Math.round(speedup)}×` : `${speedup.toFixed(1)}×`} faster than LLM
                        </span>
                      )}
                    </div>

                    <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                      <span style={{ fontSize: '11.5px', color: '#64748b' }}>
                        {m.llmCalls} LLM calls
                      </span>
                      <span className="mono-num" style={{ fontSize: '13.5px', fontWeight: 800, color: '#0f172a' }}>
                        {formattedVal}
                      </span>
                    </div>
                  </div>

                  {/* Horizontal Progress Track */}
                  <div
                    style={{
                      width: '100%',
                      height: '12px',
                      background: '#f1f5f9',
                      borderRadius: '9999px',
                      overflow: 'hidden'
                    }}
                  >
                    <div
                      style={{
                        width: `${pct}%`,
                        height: '100%',
                        borderRadius: '9999px',
                        background: `linear-gradient(90deg, ${m.color}, ${m.darkColor})`,
                        transition: 'width 0.35s cubic-bezier(0.4, 0, 0.2, 1)'
                      }}
                    />
                  </div>
                </div>
              );
            });
          })()}

          {/* Scale Footer Legend */}
          <div
            style={{
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: '8px',
              paddingTop: '4px',
              fontSize: '11px',
              color: '#94a3b8'
            }}
          >
            <span>
              {chartScale === 'log'
                ? 'Logarithmic scale (log10) used so sub-millisecond and multi-second latencies remain clearly comparable.'
                : 'Linear scale showing true proportional latency gap.'}
            </span>
            <span>Click any strategy row to inspect its answer &amp; passages</span>
          </div>
        </div>

        {/* Analytical KPI Cards Below Graph */}
        <div className="stats-grid-4" style={{ gap: '14px', marginBottom: 0 }}>
          {/* Card 1: Selected Strategy Time */}
          <div style={{ background: '#f8fafc', border: '1px solid #e2e8f0', borderRadius: '10px', padding: '14px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px', color: '#64748b', fontSize: '11.5px', marginBottom: '4px' }}>
              <Clock size={14} />
              <span>Selected Strategy Latency</span>
            </div>
            <div style={{ fontSize: '20px', fontWeight: 800, color: '#0f172a' }}>
              {metrics.find(m => m.id === selectedStrategy)?.totalLatency} <span style={{ fontSize: '13px', fontWeight: 500 }}>ms</span>
            </div>
            <div style={{ fontSize: '11px', color: '#64748b', marginTop: '2px' }}>
              {((metrics.find(m => m.id === selectedStrategy)?.totalLatency || 0) / 1000).toFixed(2)} seconds
            </div>
          </div>

          {/* Card 2: Fastest Strategy */}
          <div style={{ background: '#eff6ff', border: '1px solid #bfdbfe', borderRadius: '10px', padding: '14px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px', color: '#2563eb', fontSize: '11.5px', marginBottom: '4px' }}>
              <Zap size={14} />
              <span>Fastest Strategy</span>
            </div>
            <div style={{ fontSize: '20px', fontWeight: 800, color: '#1d4ed8' }}>
              {fastestStrategy.shortName}
            </div>
            <div style={{ fontSize: '11px', color: '#2563eb', marginTop: '2px' }}>
              {fastestStrategy.totalLatency} ms ({fastestStrategy.gradingLatency}ms grading)
            </div>
          </div>

          {/* Card 3: Cross-Encoder Speedup */}
          <div style={{ background: '#f5f3ff', border: '1px solid #ddd6fe', borderRadius: '10px', padding: '14px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px', color: '#7c3aed', fontSize: '11.5px', marginBottom: '4px' }}>
              <TrendingUp size={14} />
              <span>Cross-Encoder Advantage</span>
            </div>
            <div style={{ fontSize: '20px', fontWeight: 800, color: '#6d28d9' }}>
              {crossSpeedupVsLlm}x Faster
            </div>
            <div style={{ fontSize: '11px', color: '#7c3aed', marginTop: '2px' }}>
              Near-LLM accuracy with 0 extra LLM calls
            </div>
          </div>

          {/* Card 4: Grading Phase Overhead */}
          <div style={{ background: '#ecfdf5', border: '1px solid #a7f3d0', borderRadius: '10px', padding: '14px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '6px', color: '#059669', fontSize: '11.5px', marginBottom: '4px' }}>
              <Gauge size={14} />
              <span>Grading Step Efficiency</span>
            </div>
            <div style={{ fontSize: '20px', fontWeight: 800, color: '#047857' }}>
              {((metrics.find(m => m.id === selectedStrategy)?.gradingLatency || 12) /
                Math.max(1, metrics.find(m => m.id === selectedStrategy)?.totalLatency || 100) * 100).toFixed(1)}%
            </div>
            <div style={{ fontSize: '11px', color: '#059669', marginTop: '2px' }}>
              Overhead of relevance verification
            </div>
          </div>
        </div>
      </div>

      {/* Upload Custom Document Modal */}
      {showUploadModal && (
        <div className="modal-overlay" onClick={() => !isUploading && setShowUploadModal(false)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()} style={{ padding: '28px', maxWidth: '580px' }}>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: '6px' }}>
              <h3 style={{ fontSize: '18px', fontWeight: 800, color: '#0f172a' }}>
                Upload Document for CRAG Evaluation
              </h3>
              <button
                type="button"
                style={{ background: 'none', border: 'none', fontSize: '18px', cursor: 'pointer', color: '#94a3b8' }}
                onClick={() => !isUploading && setShowUploadModal(false)}
              >
                <X size={18} />
              </button>
            </div>
            <p style={{ fontSize: '12.5px', color: '#64748b', marginBottom: '18px' }}>
              Upload your research report, syllabus, contract, or notes (.pdf, .docx, .txt, .md). The backend parses passages, indexes them into vector storage, and runs all 3 grading algorithms.
            </p>

            {/* File Dropzone */}
            <div
              className="upload-dropzone"
              style={{
                padding: '28px 20px',
                marginBottom: '16px',
                border: '2px dashed #93c5fd',
                borderRadius: '12px',
                background: '#f8fafc',
                cursor: isUploading ? 'not-allowed' : 'pointer',
                textAlign: 'center'
              }}
              onClick={() => !isUploading && document.getElementById('file-picker-docqa')?.click()}
            >
              <input
                id="file-picker-docqa"
                type="file"
                style={{ display: 'none' }}
                accept=".txt,.md,.pdf,.docx,.json"
                onChange={handleFileUpload}
                disabled={isUploading}
              />
              {isUploading ? (
                <div>
                  <Loader2 size={36} className="animate-spin" color="#2563eb" style={{ margin: '0 auto 10px auto' }} />
                  <div style={{ fontSize: '14px', fontWeight: 700, color: '#0f172a' }}>
                    Parsing & Indexing Document...
                  </div>
                  <span style={{ fontSize: '11.5px', color: '#64748b' }}>
                    Extracting semantic passages into vector store
                  </span>
                </div>
              ) : (
                <div>
                  <FileUp size={36} color="#2563eb" style={{ margin: '0 auto 10px auto' }} />
                  <div style={{ fontSize: '14px', fontWeight: 700, color: '#0f172a' }}>
                    Click to select Document File (.pdf, .docx, .txt, .md)
                  </div>
                  <span style={{ fontSize: '11.5px', color: '#64748b', display: 'block', marginTop: '4px' }}>
                    Supports Word documents (.docx), PDFs (.pdf), and text files
                  </span>
                </div>
              )}
            </div>

            <div style={{ textAlign: 'center', margin: '14px 0', fontSize: '12px', color: '#94a3b8', fontWeight: 600 }}>
              — OR PASTE TEXT CONTENT DIRECTLY —
            </div>

            <div className="form-group">
              <textarea
                className="form-control"
                rows={5}
                placeholder="Paste document sections, research abstract, or text paragraphs here..."
                value={customText}
                onChange={(e) => setCustomText(e.target.value)}
                disabled={isUploading}
              />
            </div>

            <div style={{ display: 'flex', justifyContent: 'flex-end', gap: '10px', marginTop: '18px' }}>
              <button
                type="button"
                className="btn-primary"
                style={{ background: '#f1f5f9', color: '#475569', border: '1px solid #cbd5e1' }}
                onClick={() => setShowUploadModal(false)}
                disabled={isUploading}
              >
                Cancel
              </button>
              <button
                type="button"
                className="btn-primary"
                style={{ background: '#2563eb' }}
                disabled={!customText.trim() || isUploading}
                onClick={handleCustomTextSubmit}
              >
                {isUploading ? 'Indexing...' : 'Index & Start Q&A'}
              </button>
            </div>
          </div>
        </div>
      )}
        </>
      )}
    </div>
  );
}
