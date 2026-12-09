# Final Engineering & Evaluation Report — RAGLab (`portfolio-upgrade`)

> **Branch**: `portfolio-upgrade` | **Test Suite**: `20 passed, 0 failed` (`pytest -v`) | **Paid API Calls**: `0` (100% local Ollama `qwen2.5:3b`, `sentence-transformers`, `faiss-cpu`).
> Every metric below is taken verbatim from raw run outputs saved in `reports/raw/`.

---

## 1. Stage-by-Stage Before / After Summary

### Stage 0 $\rightarrow$ Stage 1: Measurement Integrity (`commit 5c0accd`)
*Goal: Fix dishonest LLM call counting, measure real Ollama generation latency, fix Holm–Bonferroni gating, add 95% bootstrap CIs, and expand unit tests.*

| Metric (60-Query Gold Study, 2 Domains) | Stage 0 (Before) | Stage 1 Extractive (Honest Counts) | Stage 1 Live Ollama (`qwen2.5:3b`) |
| :--- | :---: | :---: | :---: |
| `cross_encoder` LLM Calls / Query | `1.00` *(inflated)* | **`0.00`** *(honest)* | `1.00` *(real Ollama call)* |
| `similarity_threshold` LLM Calls / Query | `1.00` *(inflated)* | **`0.00`** *(honest)* | `1.00` *(real Ollama call)* |
| `cross_encoder` Avg Gen Latency (HP / Legal) | `0.18 ms / 0.25 ms` | `0.18 ms / 0.23 ms` | **`5,060.4 ms / 6,562.2 ms`** |
| `cross_encoder` Answer Token F1 (HP / Legal) | `0.4749 / 0.3419` | `0.4749 / 0.3419` | **`0.7619` [0.706, 0.813] / `0.6655` [0.604, 0.719]** |
| Holm–Bonferroni Significant Tests | `16 / 24` *(unadjusted bug)* | `16 / 24` | **`14 / 24`** *(true `p_holm < 0.05`)* |
| Unit & Integration Tests | `15 passed` | `19 passed` | `19 passed` |

### Stage 2: Hard Benchmark Baseline (`commit d31fdc0`)
*Goal: Build a 2,060-chunk hard distractor corpus (`1,030`/domain) and 120-query 4-category hard eval set (`24` dev / `96` held-out test) where retrieval failures and unanswerable queries actually occur.*

| Strategy (Held-Out Test `N = 96`) | Overall Corr [95% CI] | Multi-Hop Corr (n=24) | Abstention F1 (n=24) | Attempt-1 Failures (of 72) | Retries / Rescued | Avg Total Lat (ms) | Avg LLM Calls/Q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hybrid_cascade` | **0.7917** [0.7083, 0.8648] | 0.5833 | **0.9130** | 9 (12.5%) | 23 / 1 (11.1%) | 1,006.6 | 0.25 |
| `cross_encoder` | 0.7500 [0.6667, 0.8333] | 0.5833 | 0.8636 | 9 (12.5%) | 20 / 0 (0.0%) | 194.7 | 0.00 |
| `similarity_threshold` | 0.5833 [0.4893, 0.6771] | 0.6667 | **0.0800** | 6 (8.3%) | 6 / 0 (0.0%) | 0.8 | 0.00 |
| `llm` (`qwen2.5:3b`) | 0.4896 [0.3854, 0.5833] | 0.0417 | 0.5000 | 49 (68.1%) | 73 / 0 (0.0%) | 29,363.9 | 10.04 |

### Stage 3: Correction Loop Ablation Study (`commit de1c526`)
*Goal: Test 5 improvements one at a time on held-out `N = 96` (and live Ollama dev `N = 24` for 3e); keep only what improves metrics.*

| Ablation | Target Metric Change (`hybrid_cascade`) | Latency / Cost Impact | Status | Why |
| :--- | :--- | :--- | :---: | :--- |
| **3a. Ollama LLM Query Rewrite** | OverallCorr `0.7917` $\rightarrow$ `0.7812` (-1.05%), Rescued `1` $\rightarrow$ `0` | Lat `1,006.6` $\rightarrow$ `2,227.4 ms`, LLM `0.25` $\rightarrow$ `0.73` | **REVERTED** | Hurt accuracy & Abstention F1 while doubling latency and tripling LLM calls. |
| **3b. Cross-Attempt Chunk Pooling** | OverallCorr `0.7917` $\rightarrow$ `0.7917` (preserved) | `hybrid_cascade` Lat `-22.4%`, LLM `-24%`; `llm` Lat `-41%`, LLM `-43.6%` | **KEPT** | Eliminated redundant re-grading across retry attempts with zero accuracy loss. |
| **3c. BM25 + Dense RRF + CE Rerank** | OverallCorr `0.7917` $\rightarrow$ **`0.8125`** (+2.08%), Multi-Hop `0.5833` $\rightarrow$ **`0.6667`** (+8.34%) | Att-1 Fail `9` $\rightarrow$ `8`; `cross_encoder` OverallCorr `0.7500` $\rightarrow$ **`0.7812`** (+3.12%) | **KEPT** | Clear accuracy & multi-hop recall win across all strategies. |
| **3d. Smart Retry Trigger (Margin + 2-chunk)** | OverallCorr `0.7917` $\rightarrow$ `0.7812` (-1.05%), AbsF1 `0.9130` $\rightarrow$ `0.8750` | Retries `23` $\rightarrow$ `29`, Lat `1,006.6` $\rightarrow$ `1,115.3 ms` | **REVERTED** | Extra retries degraded precision/abstention without rescuing multi-hop misses. |
| **3e. Post-Gen Faithfulness Gate (Live Ollama)** | Faithfulness `0.8533` $\rightarrow$ **`0.9432`** (+8.99%), OverallCorr `0.5000` $\rightarrow$ **`0.5833`** (+8.33%) | `0` extra LLM calls (`0.79` $\rightarrow$ `0.79`), Lat `6,078` $\rightarrow$ `6,006 ms` | **KEPT** | Caught unsupported `qwen2.5:3b` generations and raised faithfulness + correctness. |

### Stage 4: Engineering Cleanup (`commit 6810e2e`)
*Goal: Batched Cross-Encoder inference, Python logging, atomic JSON cache writes, env-driven config.*

| Strategy (Held-Out `N = 96`) | Stage 3 Overall Corr | Stage 4 Overall Corr | Stage 3 Avg Total Lat (ms) | Stage 4 Avg Total Lat (ms) | Improvement |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `hybrid_cascade` | 0.8125 | **0.8125** | 1,252.9 | **1,243.45** | -0.8% latency, crash-safe atomic caches |
| `cross_encoder` | 0.7812 | **0.7812** | 406.4 | **347.72** | **-14.4% latency** via batched `model.predict()` |
| `similarity_threshold` | 0.6042 | **0.6042** | 203.0 | 206.94 | Within timing noise |

### Stage 5: Portfolio Packaging (Final Commit)
- Added `backend/Dockerfile` and root `docker-compose.yml` (Ollama + FastAPI backend + Vite frontend).
- Added `.github/workflows/backend-tests.yml` (automated `pytest -v` on push/PR).
- Rewrote `README.md` with Mermaid architecture diagram, verified before/after tables with 95% CIs, quickstart, and limitations.
- Restored and updated `docs/Research_Paper_Draft.md` as a concise technical report.
- Created `reports/resume_bullets.md` (5 verified bullets + 10 honest interview Q&As) and `reports/final_report.md`.

---

## 2. Remaining Limitations
1. **3B Local LLM Judge Ceiling**: `qwen2.5:3b` achieves high precision (`100%` on Legal) and `100%` abstention recall, but suffers severe false-negative rejections (`46.7%` recall on Legal gold pairs, `4.17%` correctness on hard multi-hop queries). Testing an 8B–14B quantized judge or few-shot calibrated prompt is the clearest next experiment.
2. **Multi-Hop Sub-Query Decomposition**: Even with Hybrid BM25+RRF+Rerank (`66.7%` multi-hop correctness), 8/24 hard multi-hop queries still miss one hop because single-string retrieval struggles when two hops live in distant passages. Explicit sub-query decomposition (2 parallel atomic queries) is needed to push multi-hop correctness above 85%.
3. **Corpus Provenance**: The 1,860 added hard distractors are structured, topic/clause-matched templates rather than raw external PDFs/Wikipedia dumps.
4. **In-Memory FAISS Index**: Uploaded custom documents do not survive container restarts; production deployment should swap `VectorStore` to disk-persisted FAISS or Qdrant/pgvector.
5. **Lexical Faithfulness Proxy**: The Stage 3e faithfulness check uses content-token overlap against accepted chunks; upgrading to an NLI entailment model (e.g., `DeBERTa-v3-small`) would catch subtle numerical or negation hallucinations.
