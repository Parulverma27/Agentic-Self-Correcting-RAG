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
