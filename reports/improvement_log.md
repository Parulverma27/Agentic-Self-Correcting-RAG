# Improvement Log — Agentic Self-Correcting RAG (`RAGLab`)

> Branch: `portfolio-upgrade` | All metrics below are taken verbatim from executed runs saved under `reports/raw/`. No numbers are invented or rounded up.

---

## Stage 1: Measurement Integrity

### Changes Implemented
1. **Honest LLM Call Accounting (`backend/app/pipeline/generation.py`)**: `generate_answer_timed()` now returns `gen_llm_calls = 0` when deterministic extractive synthesis or fallback abstention is used, and `1` only when local Ollama (`qwen2.5:3b`) is actually invoked (or served from real cached Ollama generations in `ollama_gen_cache.json`).
2. **Env-Driven Live Ollama Generation Flag (`backend/app/config.py`)**: Added `USE_LIVE_OLLAMA_GENERATION` (default `false`; set `USE_LIVE_OLLAMA_GENERATION=true` to run live Ollama `qwen2.5:3b` answer generation).
3. **Holm–Bonferroni Significance Fix (`backend/app/evaluation/statistical_test.py`)**: `apply_holm_bonferroni()` now sets `statistically_significant = bool(p_value_holm < alpha)` instead of using unadjusted `p_value`, and appends the adjusted `p_holm` summary to `interpretation`.
4. **95% Bootstrap Confidence Intervals (`backend/app/evaluation/metrics.py`, `backend/app/schemas.py`)**: Added `metric_ci_95` to `StrategyMetrics` covering every direct classification metric (500-iteration bootstrap) and every per-query downstream metric (2,000-iteration percentile bootstrap).
5. **Unit Tests (`backend/tests/test_graders.py`, `backend/tests/test_evaluation.py`)**: Added tests for `hybrid_cascade`, `compute_roc_pr_auc`, `compute_threshold_sweep`, `apply_holm_bonferroni` (adjusted `p_holm` gating), and `gen_llm_calls == 0` for extractive synthesis. **Test Result**: `19 passed, 0 failed` (`pytest -v`).

### Raw Outputs Saved
- Before (Stage 0 baseline): `reports/raw/stage0_baseline.json`
- After (Stage 1 extractive, honest 0-call accounting): `reports/raw/stage1_extractive.json`
- After (Stage 1 live Ollama `qwen2.5:3b` generation): `reports/raw/stage1_live_ollama.json`

### Before / After Comparison Table (Stage 0 vs. Stage 1)

| Domain | Strategy | Stage 0 Ans F1 (Extractive) | Stage 1 Extractive LLM Calls/Q | Stage 1 Live Ollama Ans F1 [95% CI] | Stage 0 Gen Lat (ms) | Stage 1 Live Ollama Gen Lat (ms) [95% CI] | Stage 1 Live Total Lat (ms) | Stage 1 Live LLM Calls/Q |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hotpotqa` | `llm` | 0.4450 | 6.13 *(was 6.87)* | **0.5781** [0.4541, 0.6917] | 0.13 | 3,823.68 [2,784.80, 5,000.43] | 18,414.75 | 6.87 |
| `hotpotqa` | `cross_encoder` | 0.4749 | **0.00** *(was 1.00)* | **0.7619** [0.7056, 0.8128] | 0.18 | 5,060.35 [4,735.66, 5,380.60] | 5,179.38 | 1.00 |
| `hotpotqa` | `similarity_threshold` | 0.3895 | **0.00** *(was 1.00)* | **0.7698** [0.7186, 0.8173] | 0.14 | 5,399.20 [5,057.81, 5,733.09] | 5,400.51 | 1.00 |
| `hotpotqa` | `hybrid_cascade` | 0.4838 | **0.23** *(was 1.23)* | **0.7558** [0.7030, 0.8063] | 0.19 | 4,991.19 [4,676.87, 5,303.06] | 5,743.77 | 1.23 |
| `legal` | `llm` | 0.3018 | 8.00 *(was 8.50)* | **0.3448** [0.2431, 0.4525] | 0.08 | 3,012.48 [1,947.78, 4,171.13] | 21,978.45 | 8.50 |
| `legal` | `cross_encoder` | 0.3419 | **0.00** *(was 1.00)* | **0.6655** [0.6036, 0.7185] | 0.25 | 6,562.15 [6,075.42, 7,074.74] | 6,704.14 | 1.00 |
| `legal` | `similarity_threshold` | 0.2612 | **0.00** *(was 1.00)* | **0.6783** [0.6183, 0.7327] | 0.28 | 6,920.16 [6,373.50, 7,464.85] | 6,923.46 | 1.00 |
| `legal` | `hybrid_cascade` | 0.3578 | **0.47** *(was 1.47)* | **0.6656** [0.6076, 0.7149] | 0.24 | 6,412.20 [5,864.46, 6,991.71] | 7,684.01 | 1.47 |

- **Direct Grading F1 [95% CI]** (unchanged by generation mode, now with CIs):
  - `hotpotqa`: `llm` 0.7857 [0.6512, 0.8889], `cross_encoder` 0.8696 [0.7730, 0.9467], `similarity_threshold` 0.8000 [0.6977, 0.8932], `hybrid_cascade` 0.8824 [0.7863, 0.9571].
  - `legal`: `llm` 0.6364 [0.4592, 0.7912], `cross_encoder` 0.8451 [0.7424, 0.9231], `similarity_threshold` 0.7692 [0.6475, 0.8742], `hybrid_cascade` 0.8451 [0.7424, 0.9231].
- **Holm–Bonferroni Significant Pairwise Tests**: `16/24` (Stage 0 unadjusted bug) -> **`14/24`** (Stage 1 live Ollama with true `p_value_holm < 0.05` gating).
- **Key Honest Finding**: With live `qwen2.5:3b` generation, `similarity_threshold` (`0.7698` HP / `0.6783` Legal) slightly edges out `cross_encoder` (`0.7619` / `0.6655`) on the old 100-chunk benchmark because the gold chunk is always retrieved on Attempt 1 (`0%` retry rate) and `qwen2.5:3b` ignores distractor chunks when the gold chunk is present. This directly motivates **Stage 2** (a hard 1,000+ chunk/domain benchmark with vocabulary mismatch, multi-hop, ambiguous, and unanswerable queries).

---

## Stage 2: Hard Benchmark Where Self-Correction Can Be Measured

### Changes Implemented
1. **2,060-Chunk Hard Distractor Corpus (`backend/app/data/build_hard_benchmark.py`, `hard_corpus_hotpotqa.json`, `hard_corpus_legal.json`)**:
   - Expanded from `100` chunks/domain (`200` total) to **`1,030` chunks/domain (`2,060` total)** by adding `930` topic-matched encyclopedic hard distractors (`hotpotqa`) and `930` industry/jurisdiction clause-matched hard distractors (`legal`).
2. **120-Query Hard Evaluation Set with Held-Out Split (`backend/app/data/hard_eval_queries.json`)**:
   - `60` `hotpotqa` + `60` `legal` queries across 4 labeled categories (`15`/category/domain): `vocab_mismatch`, `multi_hop` (requires 2 distinct chunks), `ambiguous`, and `unanswerable` (correct behavior = abstain).
   - Strict `dev` (`24` queries, 20%) / `test` (`96` held-out queries, 80%) split so no held-out query is used for threshold tuning.
3. **End-to-End Per-Category Evaluator (`backend/app/evaluation/hard_eval.py`)**:
   - Measures overall correctness, answer token F1, answer correctness, faithfulness to retrieved chunks, abstention precision/recall/F1, Attempt-1 failure rate, and retry rescue rate, all with 95% bootstrap confidence intervals.
4. **Unit Tests (`backend/tests/test_evaluation.py`)**: Added `test_hard_benchmark_dataset_and_faithfulness`. **Test Result**: `20 passed, 0 failed` (`pytest -v`).

### Raw Output Saved
- Stage 2 Hard Baseline (held-out `test` split, `N = 96`, `2,060` chunks): `reports/raw/stage2_hard_baseline.json`

### Stage 2 Hard Benchmark Baseline — Overall (Held-Out Test Split, `N = 96`: 72 Answerable + 24 Unanswerable)

| Strategy | Overall Correctness [95% CI] | Answer Token F1 [95% CI] | Answer Correctness (n=72) | Faithfulness | Abstention P / R / F1 (n=24) | Attempt-1 Failures (of 72) | Retries Triggered | Retry Rescues (Rescue Rate) | Avg Total Lat (ms) | Avg LLM Calls/Q |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hybrid_cascade` | **0.7917** [0.7083, 0.8648] | **0.3213** [0.2834, 0.3586] | **0.7639** | 1.0000 | **0.9545 / 0.8750 / 0.9130** | 9 / 72 (12.50%) | 23 | **1 / 9 (11.11%)** | 1,006.6 | 0.25 |
| `cross_encoder` | 0.7500 [0.6667, 0.8333] | 0.3098 [0.2725, 0.3477] | 0.7361 | 1.0000 | 0.9500 / 0.7917 / 0.8636 | 9 / 72 (12.50%) | 20 | 0 / 9 (0.00%) | 194.7 | 0.00 |
| `similarity_threshold` | 0.5833 [0.4893, 0.6771] | 0.2410 [0.2107, 0.2723] | **0.7639** | 1.0000 | 1.0000 / 0.0417 / 0.0800 | 6 / 72 (8.33%) | 6 | 0 / 6 (0.00%) | 0.8 | 0.00 |
| `llm` (`qwen2.5:3b`) | 0.4896 [0.3854, 0.5833] | 0.1580 [0.1030, 0.2155] | 0.3194 | 1.0000 | 0.3333 / 1.0000 / 0.5000 | 49 / 72 (68.06%) | 73 | 0 / 49 (0.00%) | 29,363.9 | 10.04 |

### Stage 2 Per-Category Breakdown (Held-Out Test Split, 24 Queries per Category)

| Strategy | Category | Overall Correctness | Answer Token F1 | Abstention Recall | Attempt-1 Failures | Retries Triggered | Rescued |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hybrid_cascade` | `vocab_mismatch` | 0.8750 | 0.3730 | — | 0 | 0 | 0 |
| `hybrid_cascade` | `multi_hop` | 0.5833 | 0.3000 | — | **7** | **0** | 0 |
| `hybrid_cascade` | `ambiguous` | 0.8333 | 0.2908 | — | 2 | 2 | **1** |
| `hybrid_cascade` | `unanswerable` | **0.8750** | — | **0.8750** | — | 21 | — |
| `cross_encoder` | `vocab_mismatch` | 0.8750 | 0.3646 | — | 0 | 0 | 0 |
| `cross_encoder` | `multi_hop` | 0.5833 | 0.2988 | — | **7** | **0** | 0 |
| `cross_encoder` | `ambiguous` | 0.7500 | 0.2662 | — | 2 | 1 | 0 |
| `cross_encoder` | `unanswerable` | 0.7917 | — | 0.7917 | — | 19 | — |
| `similarity_threshold` | `vocab_mismatch` | 0.8333 | 0.2423 | — | 0 | 0 | 0 |
| `similarity_threshold` | `multi_hop` | 0.6667 | 0.2262 | — | **5** | **0** | 0 |
| `similarity_threshold` | `ambiguous` | 0.7917 | 0.2545 | — | 1 | 0 | 0 |
| `similarity_threshold` | `unanswerable` | **0.0417** | — | **0.0417** | — | 6 | — |
| `llm` (`qwen2.5:3b`) | `vocab_mismatch` | 0.3750 | 0.2085 | — | 14 | 14 | 0 |
| `llm` (`qwen2.5:3b`) | `multi_hop` | 0.0417 | 0.0246 | — | 24 | 24 | 0 |
| `llm` (`qwen2.5:3b`) | `ambiguous` | 0.5417 | 0.2409 | — | 11 | 11 | 0 |
| `llm` (`qwen2.5:3b`) | `unanswerable` | 1.0000 | — | 1.0000 | — | 24 | — |

### Key Baseline Diagnostics Exposed by Stage 2 (Targets for Stage 3 Ablations)
1. **Cosine Similarity Collapse on Unanswerable Queries**: `similarity_threshold` achieves only **4.17% abstention recall** (`1/24`, Abstention F1 = `0.0800`) on the 2,060-chunk distractor corpus because same-topic distractors easily pass `τ = 0.45`.
2. **Multi-Hop Retry Blindspot**: On `multi_hop` (`n = 24`), `cross_encoder` and `hybrid_cascade` miss the 2nd required chunk on **7/24 queries** (`29.2%` Attempt-1 failure), yet **0 retries are triggered** because `MIN_RELEVANT_CHUNKS = 1` exits the loop as soon as 1 hop is accepted.
3. **Near-Zero Retry Rescue Rate (`0%`–`11.1%`)**: Even when retries fire, the current loop overwrites previous chunks instead of pooling them across attempts and uses static keyword appending instead of LLM query rewriting.
4. **3B LLM Judge Over-Abstention**: `llm` (`qwen2.5:3b`) achieves `100%` abstention recall on `unanswerable` queries, but fails on `49/72` (`68.1%`) answerable queries (including `24/24` multi-hop queries) at `29.4 s/query` and `10.04` LLM calls/query.
