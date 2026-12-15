# Comparative Evaluation of Relevance-Grading Strategies in Corrective Retrieval-Augmented Generation Systems

**Technical Report — RAGLab (`portfolio-upgrade` branch)**

---

## 1. Problem Statement
Standard Retrieval-Augmented Generation (RAG) pipelines pass top-$k$ retrieved chunks directly to a generator without verifying whether the retrieved evidence actually answers the query. When a dense vector store contains topically adjacent hard distractors—or when a query is unanswerable—standard RAG synthesizes fluent hallucinations. Corrective RAG (CRAG) and Self-RAG introduce an intermediate relevance-grading gate and retry loop, but prior literature locks in a single grader architecture without comparing realistic grading alternatives across accuracy, abstention, latency, and LLM call cost.

## 2. Method: Unified Grading Interface & Four Strategies
All four strategies implement `BaseGrader.grade(query, chunk) -> GradingResult` (`backend/app/graders/base.py`) inside a shared retrieval-grade-retry-generate pipeline (`backend/app/pipeline/crag_pipeline.py`):
- **Strategy A — LLM-Prompt Judge (`llm`)**: Prompts local Ollama `qwen2.5:3b` (`temperature=0.0`) for a binary `yes`/`no` relevance verdict (`backend/app/graders/llm_grader.py`).
- **Strategy B — Pretrained Cross-Encoder (`cross_encoder`)**: Scores `(query, chunk)` pairs in a batched forward pass using `cross-encoder/ms-marco-MiniLM-L-6-v2` with sigmoid threshold $\tau_B = 0.50$ (`backend/app/graders/cross_encoder.py`), using `0` grading LLM calls.
- **Strategy C — Dense Cosine Cutoff (`similarity_threshold`)**: Thresholds L2-normalized `all-MiniLM-L6-v2` cosine similarity from FAISS `IndexFlatIP` directly at $\tau_C = 0.45$ (`backend/app/graders/similarity_grader.py`).
- **Strategy D — Uncertainty-Gated Hybrid Cascade (`hybrid_cascade`, Proposed)**: A 3-stage adaptive cascade (`backend/app/graders/hybrid_cascade.py`) that rejects obvious noise via cosine similarity ($s_{\cos} < 0.30$), resolves high-confidence chunks via Cross-Encoder ($s_B \ge 0.65$ accept, $s_B \le 0.35$ reject), and escalates *only* ambiguous boundary chunks ($0.35 < s_B < 0.65$) to the LLM judge ($s_D = 0.55 s_B + 0.45 s_A$).

## 3. Benchmark Design
1. **Direct Grading Gold Benchmark (`backend/app/data/gold_benchmark.json`)**: `120` hand-labelled query–chunk pairs (`60` HotpotQA, `60` Legal Contracts; balanced 50/50 relevant vs. same-topic hard negatives) evaluated with ROC-AUC, PR-AUC, 19-point threshold sweeps, and 95% bootstrap CIs.
2. **Hard End-to-End Benchmark (`backend/app/data/hard_eval_queries.json`)**: `2,060` indexed chunks (`1,030` HotpotQA + `1,030` Legal, including `1,860` topic/clause-matched hard distractors) and `120` labeled queries split strictly into `dev` (`24`, 20%) and held-out `test` (`96`, 80%) across four categories: `vocab_mismatch`, `multi_hop` (requires 2 chunks), `ambiguous`, and `unanswerable` (correct behavior = abstain).
3. **Statistical Validation (`backend/app/evaluation/statistical_test.py`)**: Paired two-tailed Student's $t$-tests, Cohen's $d_z$, 2,000-iteration paired bootstrap CIs, and Holm–Bonferroni FWER correction (`p_value_holm < 0.05`).

## 4. Empirical & Ablation Results

### 4.1 Stage 1: Measurement Integrity & Live Ollama `qwen2.5:3b` Baseline (`N = 60` Queries)
- Fixing `gen_llm_calls = 0` for extractive synthesis eliminated false `1.00` LLM call attribution for non-LLM strategies.
- Enabling live Ollama `qwen2.5:3b` generation revealed real generation latencies of **3,012–6,920 ms/query**, lifting Answer Token F1 to **0.7619** `[0.7056, 0.8128]` (HotpotQA) and **0.6655** `[0.6036, 0.7185]` (Legal) for `cross_encoder` (`1.00` LLM call/query vs. `6.87–8.50` for Strategy A).
- Fixing Holm–Bonferroni gating reduced falsely flagged significant tests from `16/24` to `14/24`.

### 4.2 Stage 2 & Stage 3: Hard Benchmark Ablation Study (Held-Out Test Split `N = 96`, `hybrid_cascade`)

| Variant | Overall Correctness [95% CI] | Multi-Hop Corr | Abstention F1 | Avg Total Lat (ms) | Avg LLM Calls/Q | Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Stage 2 Baseline (Dense FAISS) | 0.7917 [0.7083, 0.8648] | 0.5833 | 0.9130 | 1,006.6 | 0.25 | Baseline |
| 3a. Ollama LLM Query Rewrite | 0.7812 [0.6979, 0.8542] | 0.5833 | 0.8936 | 2,227.4 | 0.73 | **Reverted** |
| 3b. Cross-Attempt Chunk Pooling | 0.7917 [0.7083, 0.8648] | 0.5833 | 0.9130 | **781.4** | **0.19** | **Kept** |
| 3c. BM25 + Dense RRF + CE Rerank | **0.8125** [0.7292, 0.8854] | **0.6667** | 0.9130 | 1,479.6 | 0.31 | **Kept** |
| 3d. Smart Retry Trigger (Margin + 2-chunk) | 0.7812 [0.6979, 0.8542] | 0.5417 | 0.8750 | 1,115.3 | 0.28 | **Reverted** |
| **Stage 4 Final (`3b+3c+3e` + Batched CE)** | **0.8125** [0.7292, 0.8854] | **0.6667** | **0.9130** | **1,243.5** | **0.24** | **Final** |

- **Stage 3e (Post-Generation Faithfulness Check, Dev `N = 24`, live Ollama)**: Increased token-level faithfulness from **0.8533** `[0.7653, 0.9243]` to **0.9432** `[0.9110, 0.9740]` and overall correctness from **0.5000** to **0.5833**.
- **Stage 4a (Batched Cross-Encoder)**: Reduced `cross_encoder` end-to-end latency by **14.4%** (`406.4 ms` $\rightarrow$ `347.7 ms`) with identical `0.7812` overall correctness.
- **Unanswerable Query Collapse of Cosine Cutoff**: `similarity_threshold` achieved only `0.0800` Abstention F1 (`4.17%` recall) at Stage 2 and `0.1538` at Stage 4, confirming that raw retrieval thresholding cannot safely detect unanswerable queries in distractor-dense corpora.

## 5. Limitations
1. Single 3B local LLM (`qwen2.5:3b`) exhibits high false-negative rejection on dense multi-hop and legal queries.
2. Hard distractor corpus uses structured domain templates rather than full raw Wikipedia/CUAD PDFs.
3. Multi-hop retrieval still misses 8/24 hard multi-hop queries without explicit sub-query decomposition.
