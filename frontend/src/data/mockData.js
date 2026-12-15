// Baseline & Fallback Data Store for RAGLab Comparative Evaluation
// Live views fetch real evaluation metrics from GET /api/eval/latest and GET /api/dataset/gold

export const initialStats = {
  domains: 2,
  domainsText: "HotpotQA & Legal (2,060 hard + 4,732 public chunks)",
  strategies: 6,
  strategiesText: "Cross-Encoder | Hybrid | Cosine | LLM | Plain | NLI",
  queries: "160",
  queriesText: "96 test + 64 untouched audit (+ 530 public)",
  completed: "59.7 ms",
  completedText: "Cross-Encoder avg latency (0 LLM calls)"
};

export const auditedDefaultResults = {
  test96: [
    { strategy: "Cross-Encoder (MiniLM-L-6-v2)", corr: 75.0, ci: "[66.7, 83.3]", multiHop: 58.3, absF1: 86.4, latency: "59.5 ms", llmCalls: "0.00", verdict: "Recommended (p=0.0003 vs tuned cosine)" },
    { strategy: "Hybrid Cascade", corr: 78.1, ci: "[69.8, 85.4]", multiHop: 58.3, absF1: 89.4, latency: "640.2 ms", llmCalls: "0.17", verdict: "Not sig vs CE (p=0.25)" },
    { strategy: "Cosine Cutoff (default τ=0.45)", corr: 63.5, ci: "[54.2, 72.9]", multiHop: 66.7, absF1: 40.0, latency: "0.4 ms", llmCalls: "0.00", verdict: "Baseline (p=0.0127 vs CE)" },
    { strategy: "Cosine Cutoff (dev24-tuned τ=0.65)", corr: 53.1, ci: "[42.7, 62.5]", multiHop: 20.8, absF1: 61.1, latency: "0.4 ms", llmCalls: "0.00", verdict: "Collapses multi-hop (p=0.0003 vs CE)" },
    { strategy: "LLM Judge (qwen2.5:3b)", corr: 49.0, ci: "[38.5, 58.3]", multiHop: 4.2, absF1: 50.0, latency: "17,318.6 ms", llmCalls: "5.66", verdict: "3B over-rejects valid passages" }
  ],
  untouched64: [
    { strategy: "Cross-Encoder (MiniLM-L-6-v2)", corr: 73.4, ci: "[62.5, 82.8]", multiHop: 56.3, absF1: 73.3, latency: "59.7 ms", llmCalls: "0.00", verdict: "Recommended (p=0.0037 vs tuned cosine)" },
    { strategy: "Hybrid Cascade", corr: 73.4, ci: "[62.5, 84.4]", multiHop: 56.3, absF1: 77.4, latency: "774.7 ms", llmCalls: "0.19", verdict: "Tied with CE (p=1.00), 13× slower" },
    { strategy: "Cosine Cutoff (default τ=0.45)", corr: 62.5, ci: "[51.6, 73.5]", multiHop: 62.5, absF1: 45.5, latency: "0.5 ms", llmCalls: "0.00", verdict: "Baseline (p=0.0391 vs CE)" },
    { strategy: "Cosine Cutoff (dev24-tuned τ=0.65)", corr: 48.4, ci: "[35.9, 60.9]", multiHop: 6.3, absF1: 55.6, latency: "0.4 ms", llmCalls: "0.00", verdict: "Collapses multi-hop (p=0.0037 vs CE)" }
  ]
};

export const retryHonestyData = [
  { split: "test96 (N=96)", strategy: "Hybrid Cascade", corrOff: "81.3%", corrOn: "81.3%", rescued: "0 / 8 (0.0%)", latDelta: "+90.2 ms (p<0.0001)" },
  { split: "test96 (N=96)", strategy: "Cross-Encoder", corrOff: "78.1%", corrOn: "78.1%", rescued: "0 / 8 (0.0%)", latDelta: "+71.5 ms (p<0.0001)" },
  { split: "test96 (N=96)", strategy: "Cosine Cutoff", corrOff: "64.6%", corrOn: "60.4%", rescued: "0 / 7 (0.0%)", latDelta: "+8.0 ms (AbsF1 dropped)" },
  { split: "untouched64 (N=64)", strategy: "Hybrid Cascade", corrOff: "75.0%", corrOn: "75.0%", rescued: "0 / 8 (0.0%)", latDelta: "+245.0 ms (p<0.0001)" },
  { split: "untouched64 (N=64)", strategy: "Cross-Encoder", corrOff: "75.0%", corrOn: "75.0%", rescued: "0 / 7 (0.0%)", latDelta: "+92.8 ms (p<0.0001)" },
  { split: "untouched64 (N=64)", strategy: "Cosine Cutoff", corrOff: "67.2%", corrOn: "60.9%", rescued: "0 / 6 (0.0%)", latDelta: "+21.3 ms (AbsF1 dropped)" }
];

export const faithfulnessAuditData = {
  nTotal: 50,
  nNonAbstention: 41,
  rawAgreement: "27 / 50 (54.0%)",
  nonAbstentionAgreement: "18 / 41 (43.9%)",
  cohensKappa: "-0.0360",
  lexicalSupportedRate: "78.0%",
  judgeSupportedRate: "60.0%",
  missedHallucinations: "16 / 20 (80%)",
  status: "Lexical gate marked experimental, unvalidated — DeBERTa-v3 NLI verifier added"
};

export const recentResultsData = [
  { strategy: "Hybrid Cascade (Proposed Strategy D)", domain: "HotpotQA", gradingF1: 88.2, em: 96.7, f1: 48.4, latency: "0.75s" },
  { strategy: "Cross-encoder (ms-marco-MiniLM)", domain: "HotpotQA", gradingF1: 87.0, em: 96.7, f1: 47.5, latency: "0.10s" },
  { strategy: "Similarity threshold (MiniLM-L6)", domain: "HotpotQA", gradingF1: 80.0, em: 93.3, f1: 39.0, latency: "0.01s" },
  { strategy: "LLM-prompt judge (qwen2.5:3b)", domain: "HotpotQA", gradingF1: 78.6, em: 73.3, f1: 44.5, latency: "14.60s" },
  { strategy: "Hybrid Cascade (Proposed Strategy D)", domain: "Legal", gradingF1: 84.5, em: 96.7, f1: 35.8, latency: "1.26s" },
  { strategy: "Cross-encoder (ms-marco-MiniLM)", domain: "Legal", gradingF1: 84.5, em: 96.7, f1: 34.2, latency: "0.12s" },
  { strategy: "Similarity threshold (MiniLM-L6)", domain: "Legal", gradingF1: 76.9, em: 96.7, f1: 26.1, latency: "0.01s" },
  { strategy: "LLM-prompt judge (qwen2.5:3b)", domain: "Legal", gradingF1: 63.6, em: 46.7, f1: 30.2, latency: "18.99s" }
];

export const uploadedDocuments = [
  { id: 1, name: "HotpotQA_Corpus_30_Passages.json", size: "18.4 KB", domain: "HotpotQA", date: "Nov 2026" },
  { id: 2, name: "Legal_Contracts_GDPR_30_Clauses.json", size: "22.1 KB", domain: "Legal", date: "Nov 2026" },
  { id: 3, name: "gold_benchmark_120_pairs.json", size: "54.6 KB", domain: "Both Domains", date: "Nov 2026" },
  { id: 4, name: "Extended_RAG_Grading_Report_Corpus.json", size: "12.8 KB", domain: "Report", date: "Nov 2026" }
];

export const datasetInfoList = [
  {
    id: "hotpotqa",
    name: "HotpotQA",
    category: "General Knowledge / Multi-Hop",
    description: "Multi-hop encyclopedia passages covering history, science, astronomy, biology, and geography with paired distractor passages.",
    docs: 30,
    questions: 30,
    goldPairs: 60,
    domain: "HotpotQA",
    color: "#3b82f6"
  },
  {
    id: "legal",
    name: "Legal Contracts & Statutes",
    category: "Dense Legal Text",
    description: "Commercial Master Services Agreements, SaaS SLAs, IP indemnification clauses, and EU GDPR statutory provisions with cross-clause lexical distractors.",
    docs: 30,
    questions: 30,
    goldPairs: 60,
    domain: "Legal",
    color: "#8b5cf6"
  }
];

export const gradingStrategies = [
  {
    id: "cross_encoder",
    code: "Recommended",
    name: "Cross-Encoder (ms-marco-MiniLM)",
    theme: "purple",
    badgeBg: "#ecfdf5",
    badgeBorder: "#a7f3d0",
    badgeColor: "#059669",
    btnColor: "#7c3aed",
    features: [
      { text: "Joint query–passage cross-attention; 0 LLM calls", positive: true },
      { text: "73.4% on untouched64 (p=0.0037 vs tuned cosine) in 59.7 ms", positive: true },
      { text: "Batched PyTorch inference cut latency by 14.4% (p<0.0001)", positive: true }
    ],
    threshold: 0.50,
    model: "cross-encoder/ms-marco-MiniLM-L-6-v2",
    latencyDesc: "59.7 ms avg (0 LLM calls)"
  },
  {
    id: "hybrid_cascade",
    code: "Strategy D",
    name: "Uncertainty-Gated Hybrid Cascade",
    theme: "purple",
    badgeBg: "#fef3c7",
    badgeBorder: "#fde68a",
    badgeColor: "#d97706",
    btnColor: "#d97706",
    features: [
      { text: "Cosine gate (<0.30) + Cross-Encoder band + selective LLM escalation", positive: true },
      { text: "Highest Abstention F1 (89.4% test96, 77.4% untouched64)", positive: true },
      { text: "Not statistically better than Cross-Encoder (p=0.25–1.00) & 13× slower", positive: false }
    ],
    threshold: 0.50,
    model: "Cosine + MiniLM-L-6-v2 + Selective qwen2.5:3b",
    latencyDesc: "640–775 ms avg (0.17–0.19 LLM calls/q)"
  },
  {
    id: "similarity_threshold",
    code: "Baseline",
    name: "Dense Cosine Cutoff",
    theme: "blue",
    badgeBg: "#eff6ff",
    badgeBorder: "#bfdbfe",
    badgeColor: "#2563eb",
    btnColor: "#2563eb",
    features: [
      { text: "Thresholds raw all-MiniLM-L6-v2 FAISS cosine similarity (<1 ms)", positive: true },
      { text: "At τ=0.45 misses unanswerables (AbsF1 40–45%)", positive: false },
      { text: "At dev-tuned τ=0.65 collapses multi-hop correctness to 6.3–20.8%", positive: false }
    ],
    threshold: 0.45,
    model: "all-MiniLM-L6-v2 + FAISS",
    latencyDesc: "0.4–0.5 ms avg (0 LLM calls)"
  },
  {
    id: "llm",
    code: "Strategy A",
    name: "LLM-Prompt Judge (3B / 7B)",
    theme: "green",
    badgeBg: "#fef2f2",
    badgeBorder: "#fecaca",
    badgeColor: "#dc2626",
    btnColor: "#059669",
    features: [
      { text: "Prompts local Ollama (qwen2.5:3b / 7b) with zero-shot or 2-shot prompt", positive: true },
      { text: "Chunk pooling cut 3B latency 41.0% (29.4s → 17.3s, p<0.0001)", positive: true },
      { text: "3B judge over-rejects valid dense legal & multi-hop passages (49.0% corr)", positive: false }
    ],
    threshold: 0.50,
    model: "Ollama (qwen2.5:3b / qwen2.5:7b)",
    latencyDesc: "17.3 s avg on CPU (5.66 LLM calls/q)"
  },
  {
    id: "crag_nli",
    code: "Public Baseline",
    name: "CRAG-NLI Evaluator (DeBERTa-v3)",
    theme: "purple",
    badgeBg: "#f3e8ff",
    badgeBorder: "#d8b4fe",
    badgeColor: "#7c3aed",
    btnColor: "#7c3aed",
    features: [
      { text: "Reproduces Yan et al. (2024) pretrained NLI relevance scoring", positive: true },
      { text: "Batched cross-encoder/nli-deberta-v3-small inference (0 LLM calls)", positive: true },
      { text: "Requires dev-split threshold calibration for interrogative QA", positive: false }
    ],
    threshold: 0.50,
    model: "cross-encoder/nli-deberta-v3-small",
    latencyDesc: "Batched CPU / GPU (0 LLM calls)"
  },
  {
    id: "plain_rag",
    code: "No-Grader Control",
    name: "Plain RAG (No Grading)",
    theme: "blue",
    badgeBg: "#f1f5f9",
    badgeBorder: "#cbd5e1",
    badgeColor: "#475569",
    btnColor: "#475569",
    features: [
      { text: "Passes all top-k retrieved chunks directly to generation (0 ms)", positive: true },
      { text: "Never abstains on unanswerable queries (0% abstention recall)", positive: false },
      { text: "Control baseline isolating what relevance grading actually contributes", positive: true }
    ],
    threshold: 0.0,
    model: "Direct FAISS Top-k",
    latencyDesc: "0.0 ms grading overhead"
  }
];

export const initialGoldLabels = [
  {
    id: "gold_hp_001",
    query: "Who commissioned the Roman Colosseum and under which emperor was it completed in AD 80?",
    chunk: "hp_chunk_001",
    relevance: true,
    domain: "HotpotQA",
    text: "The Roman Colosseum, originally named the Flavian Amphitheatre, was commissioned by Emperor Vespasian in AD 72 and completed under his successor Titus in AD 80."
  },
  {
    id: "gold_hp_002",
    query: "Who commissioned the Roman Colosseum and under which emperor was it completed in AD 80?",
    chunk: "hp_chunk_002",
    relevance: false,
    domain: "HotpotQA",
    text: "Vespasian ruled as Roman emperor from AD 69 to AD 79. As the fourth and final ruler in the Year of the Four Emperors, he founded the Flavian dynasty."
  },
  {
    id: "gold_leg_001",
    query: "What is the maximum aggregate cumulative liability cap under Section 8.1 of the Agreement?",
    chunk: "leg_chunk_001",
    relevance: true,
    domain: "Legal",
    text: "Section 8.1 (Limitation of Liability Cap): In no event shall either party's aggregate cumulative liability arising out of or related to this Agreement exceed the total subscription fees actually paid by Customer to Vendor hereunder in the twelve (12) months immediately preceding the event."
  },
  {
    id: "gold_leg_002",
    query: "What is the maximum aggregate cumulative liability cap under Section 8.1 of the Agreement?",
    chunk: "leg_chunk_024",
    relevance: false,
    domain: "Legal",
    text: "Section 8.3 (Super-Cap Exceptions to Liability Limitation): The liability cap in Section 8.1 shall not apply to indemnification obligations under Section 9.3, breaches of confidentiality under Section 4.3, or gross negligence."
  }
];

export const comparisonMetrics = {
  bestAccuracy: { strategy: "Cross-Encoder (untouched64)", value: "73.4%", badge: "green" },
  lowestLatency: { strategy: "Cosine Cutoff (default)", value: "0.5 ms", badge: "purple" },
  highestF1: { strategy: "Hybrid Cascade (AbsF1)", value: "89.4%", badge: "blue" },
  lowestCost: { strategy: "Cross-Encoder & Cosine", value: "0.00 LLM calls", badge: "orange" }
};

export const emComparisonData = [
  { strategy: "Cross-Encoder (MiniLM)", hotpotqa: 75.0, legal: 73.4 },
  { strategy: "Hybrid Cascade", hotpotqa: 78.1, legal: 73.4 },
  { strategy: "Cosine Cutoff (τ=0.45)", hotpotqa: 63.5, legal: 62.5 },
  { strategy: "Cosine Tuned (τ=0.65)", hotpotqa: 53.1, legal: 48.4 }
];

export const latencyComparisonData = [
  { strategy: "LLM Judge (3B)", hotpotqa: 17.32, legal: 17.32 },
  { strategy: "Hybrid Cascade", hotpotqa: 0.64, legal: 0.77 },
  { strategy: "Cross-Encoder (MiniLM)", hotpotqa: 0.06, legal: 0.06 },
  { strategy: "Cosine Cutoff", hotpotqa: 0.001, legal: 0.001 }
];

export const keyFindings = [
  "Cross-Encoder (ms-marco-MiniLM-L-6-v2) achieved 75.0% on test96 and 73.4% on untouched64 in 59.7 ms with 0 LLM calls, significantly beating both default (p=0.0391) and dev24-tuned cosine cutoffs (48.4%, p=0.0037).",
  "Hybrid Cascade tied Cross-Encoder on untouched64 (73.4%, McNemar p=1.00) while running 13× slower (774.7 ms vs. 59.7 ms).",
  "Static query-reformulation retries rescued 0 / 16 failed queries across test96 and untouched64 while adding +71.5 to +245.0 ms (p<0.0001), so max_retries now defaults to 0.",
  "Independent faithfulness validation on 50 live Ollama answers showed only 54.0% raw agreement (Cohen's κ = -0.036) for lexical token overlap, driving our upgrade to DeBERTa-v3 NLI verification."
];

export const demoSampleQueries = [
  "Who commissioned the Roman Colosseum and under which emperor was it completed in AD 80?",
  "What electromechanical machine did Alan Turing devise at Bletchley Park to decipher Enigma messages?",
  "What is the maximum aggregate cumulative liability cap under Section 8.1 of the Agreement?",
  "Within how many hours must the Data Processor notify the Data Controller of a confirmed Security Incident under Section 7.4?"
];

export const demoPresetResponses = {
  "Who commissioned the Roman Colosseum and under which emperor was it completed in AD 80?": {
    llm: { relevant: "1/4", latency: "17.32s (avg)", result: "The Roman Colosseum, originally named the Flavian Amphitheatre, was commissioned by Emperor Vespasian in AD 72 and completed under his successor Titus in AD 80." },
    cross_encoder: { relevant: "1/4", latency: "59.7ms (avg)", result: "The Roman Colosseum, originally named the Flavian Amphitheatre, was commissioned by Emperor Vespasian in AD 72 and completed under his successor Titus in AD 80." },
    similarity_threshold: { relevant: "2/4", latency: "0.5ms (avg)", result: "The Roman Colosseum was commissioned by Emperor Vespasian in AD 72 and completed under Titus in AD 80. Vespasian ruled as Roman emperor from AD 69 to AD 79." },
    finalAnswer: "The Roman Colosseum (Flavian Amphitheatre) was commissioned by Emperor Vespasian in AD 72 and completed under Titus in AD 80.",
    evidenceBadge: "Grounded in retrieved domain corpus (audited benchmark reference)"
  }
};
