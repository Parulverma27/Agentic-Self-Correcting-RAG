# Final Engineering & Evaluation Audit Report — RAGLab

> **Branch**: `eval-audit` | **Paid API Calls**: `0` (100% local Ollama `qwen2.5:3b`, `sentence-transformers`, `faiss-cpu`).
> Every number below comes verbatim from raw run outputs saved in `reports/raw/` (including `audit_stage3_significance.json`, `audit_retries_*_test96.json`, `audit_faithfulness_50.json`, and `audit_untouched64_eval.json`).

---

## 1. Data Leakage Audit (Stage 3 Keep/Revert Decisions)

During the Stage 3 ablation study, **the 96-query `test` split of `hard_eval_queries.json` was directly used to make keep/revert decisions** for four of the five ablations. That constitutes **test-set leakage (model selection on the test split)**, so metrics on `test96` cannot be treated as an unbiased estimate of generalization.

| Stage 3 Ablation | Raw File | Query Set Used for Decision | Decision | Leakage Status |
| :--- | :--- | :--- | :---: | :--- |
| **3a. Ollama LLM Query Rewrite** | `stage3a_llm_rewrite.json` | `hard_eval_queries.json` (`split="test"`, `N = 96`) | Reverted | **Leaked** (`test96` used for decision) |
| **3b. Cross-Attempt Chunk Pooling** | `stage3b_chunk_pooling.json` | `hard_eval_queries.json` (`split="test"`, `N = 96`) | Kept | **Leaked** (`test96` used for decision) |
| **3c. BM25 + Dense RRF + CE Rerank** | `stage3c_hybrid_rrf_rerank.json` | `hard_eval_queries.json` (`split="test"`, `N = 96`) | Kept | **Leaked** (`test96` used for decision) |
| **3d. Smart Retry Trigger** | `stage3d_smart_retry.json` | `hard_eval_queries.json` (`split="test"`, `N = 96`) | Reverted | **Leaked** (`test96` used for decision) |
| **3e. Post-Gen Faithfulness Gate** | `stage3e_live_dev_*.json` | `hard_eval_queries.json` (`split="dev"`, `N = 24`, live Ollama) | Kept | No test leakage, but **small `n = 24`** & circular lexical metric |
| **Stage 3 Combined Winners** | `stage3_combined_winners.json` | `hard_eval_queries.json` (`split="test"`, `N = 96`) | Reported | **Leaked** (same `test96` used to pick 3b & 3c) |

To obtain an unbiased comparison, we generated a **brand-new untouched 64-query test set** (`backend/app/data/untouched_eval_queries.json`, deterministic `seed=20261209`, 16 queries per category across both domains, verified zero string overlap with `hard_eval_queries.json`) *after* all pipeline flags were frozen, and ran the Stage 2 baseline and Final pipeline **once** on it (Section 3).

---

## 2. Paired Significance Audit of Stage 3 & Stage 4 Ablations

All comparisons below use **paired per-query tests** (`audit_stage3_significance.json`): **exact two-sided McNemar's test** on discordant correctness pairs (`b` = improved, `c` = regressed) and **paired bootstrap (`B = 10,000`) 95% CIs on the difference** (`candidate - baseline`).

| Ablation & Strategy (Split, `N`) | Overall Correctness Diff [95% CI] (`b/c`, McNemar `p`) | Multi-Hop Diff (`b/c`, McNemar `p`) | Total Latency Diff ms [95% CI] (`p_boot`) | LLM Calls Diff [95% CI] (`p_boot`) | Audit Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **3a. LLM Query Rewrite** — `hybrid_cascade` (`test96`) | `-0.0104` [-0.0312, 0.0000] (`0/1`, `p=1.000`) | `0.0000` (`0/0`, `p=1.000`) | **`+1,220.82`** [+738.2, +1,754.0] (`p=0.0000`) | **`+0.4792`** [+0.3125, +0.6562] (`p=0.0000`) | **supported** *(revert justified: significant latency & cost regression, no accuracy gain)* |
| **3b. Chunk Pooling** — `hybrid_cascade` (`test96`) | `0.0000` [0.0, 0.0] (`0/0`, `p=1.000`) | `0.0000` (`0/0`, `p=1.000`) | **`-225.21`** [-455.5, -57.2] (`p=0.0000`) | **`-0.0625`** [-0.1354, -0.0104] (`p=0.0324`) | **supported** *(significant latency & LLM-call reduction, 0 accuracy loss)* |
| **3b. Chunk Pooling** — `cross_encoder` (`test96`) | `0.0000` [0.0, 0.0] (`0/0`, `p=1.000`) | `0.0000` (`0/0`, `p=1.000`) | **`-65.19`** [-82.6, -48.9] (`p=0.0000`) | `0.0000` (`p=1.000`) | **supported** *(significant latency reduction, 0 accuracy loss)* |
| **3c. Hybrid BM25+RRF+Rerank** — `hybrid_cascade` (`test96`) | `+0.0208` [0.0, +0.0521] (`2/0`, `p=0.500`) | `+0.0833` (`2/0`, `p=0.500`) | **`+473.05`** [+200.6, +779.2] (`p=0.0002`) | `+0.0625` [-0.0208, +0.1562] (`p=0.1936`) | **not significant** *(accuracy gain `p=0.50` on `2/0` pairs; latency significantly worse)* |
| **3c. Hybrid BM25+RRF+Rerank** — `cross_encoder` (`test96`) | `+0.0312` [0.0, +0.0729] (`3/0`, `p=0.250`) | `+0.0833` (`2/0`, `p=0.500`) | **`+236.09`** [+204.1, +269.7] (`p=0.0000`) | `0.0000` (`p=1.000`) | **not significant** *(accuracy gain `p=0.25` on `3/0` pairs; latency significantly worse)* |
| **3d. Smart Retry Trigger** — `hybrid_cascade` (`test96`) | `-0.0104` [-0.0312, 0.0] (`0/1`, `p=1.000`) | `-0.0417` (`0/1`, `p=1.000`) | **`+108.73`** [+4.1, +276.0] (`p=0.0146`) | `+0.0312` [0.0, +0.0833] (`p=0.2722`) | **not significant** *(accuracy `p=1.00`; revert supported by significant `+108.7 ms` latency)* |
| **3e. Faithfulness Gate** — `hybrid_cascade` (`dev24`, live) | `+0.0833` [0.0, +0.2083] (`2/0`, `p=0.500`) | `0.0000` (`0/0`, `p=1.000`) | `-72.95` [-102.8, -45.0] (`p=0.0000`) | `0.0000` (`p=1.000`) | **inconclusive (n too small)** *(`n=24`, `p=0.50` on correctness; lexical faithfulness `+0.0900`, `p=0.024` is circular — see §5)* |
| **Stage 3 Winners vs Base** — `llm` (`test96`) | `0.0000` [0.0, 0.0] (`0/0`, `p=1.000`) | `0.0000` (`0/0`, `p=1.000`) | **`-12,045.26`** [-13,709.6, -10,359.4] (`p=0.0000`) | **`-4.3854`** [-4.958, -3.802] (`p=0.0000`) | **supported** *(chunk pooling cuts LLM-judge latency `-41.0%` and calls `-43.7%`)* |
| **Stage 4 Batched CE vs Stage 3** — `cross_encoder` (`test96`) | `0.0000` [0.0, 0.0] (`0/0`, `p=1.000`) | `0.0000` (`0/0`, `p=1.000`) | **`-58.63`** [-66.1, -51.5] (`p=0.0000`) | `0.0000` (`p=1.000`) | **supported** *(`-14.4%` latency via batched PyTorch inference, 0 accuracy change)* |
| **Stage 4 Batched CE vs Stage 3** — `hybrid_cascade` (`test96`) | `0.0000` [0.0, 0.0] (`0/0`, `p=1.000`) | `0.0000` (`0/0`, `p=1.000`) | `-9.48` [-22.5, +4.5] (`p=0.1686`) | `0.0000` (`p=1.000`) | **not significant** *(LLM escalation dominates latency variance)* |

---

## 3. One-Time Evaluation on the Untouched 64-Query Test Set (`seed=20261209`)

Evaluated **once** (`reports/raw/audit_untouched64_eval.json`) with zero tuning on `untouched_eval_queries.json` (`N = 64`: 16 `vocab_mismatch`, 16 `multi_hop`, 16 `ambiguous`, 16 `unanswerable`).

| Strategy (`untouched64`, `N = 64`) | Stage 2 Baseline Corr [95% CI] | Final Pipeline Corr [95% CI] | Paired Diff (`Final - Base`) (`b/c`, McNemar `p`) | Multi-Hop (`Base -> Final`, `n=16`) | Abstention F1 (`Base -> Final`, `n=16`) | Avg Lat ms (`Base -> Final`) | Verdict (`Final vs Base`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`hybrid_cascade`** | `0.7344` [0.625, 0.844] | `0.7500` [0.641, 0.859] | `+0.0156` [0.0, +0.047] (`1/0`, `p=1.000`) | `0.5625 -> 0.6250` (`p=1.000`) | `0.7742 -> 0.7742` | `1,377.1 -> 1,495.5` (`p=0.679`) | **not significant** |
| **`cross_encoder`** | `0.7344` [0.625, 0.828] | `0.7500` [0.641, 0.844] | `+0.0156` [0.0, +0.047] (`1/0`, `p=1.000`) | `0.5625 -> 0.6250` (`p=1.000`) | `0.7333 -> 0.7333` | `122.4 -> 333.1` (`p=0.000`) | **not significant** *(accuracy); latency significantly higher* |
| **`similarity_threshold`** | `0.5469` [0.422, 0.672] | `0.6094` [0.484, 0.719] | `+0.0625` [+0.016, +0.125] (`4/0`, `p=0.125`) | `0.6250 -> 0.7500` (`p=0.500`) | `0.0000 -> 0.1111` | `1.4 -> 193.7` (`p=0.000`) | **not significant** |

### Cross-Strategy Comparisons (What *Is* Statistically Supported)
While Stage 3's retrieval changes (`3c`) did not produce a statistically significant accuracy jump over Stage 2, the **core grading-strategy finding holds on both test sets**:
- **`cross_encoder` vs `similarity_threshold`**:
  - `test96` (`N = 96`): `0.7812` vs `0.6042` (`diff = +0.1771`, `95% CI [+0.0833, +0.2708]`, McNemar `p = 0.000488`, `b=20/c=3`) — **supported**.
  - `untouched64` (`N = 64`): `0.7500` vs `0.6094` (`diff = +0.1406`, `95% CI [+0.0469, +0.2500]`, McNemar `p = 0.0225`, `b=11/c=2`) — **supported**.
- **`hybrid_cascade` vs `similarity_threshold`**:
  - `test96` (`N = 96`): `0.8125` vs `0.6042` (`diff = +0.2083`, `95% CI [+0.1146, +0.3021]`, McNemar `p = 0.000088`, `b=23/c=3`) — **supported**.
  - `untouched64` (`N = 64`): `0.7500` vs `0.6094` (`diff = +0.1406`, `95% CI [+0.0312, +0.2500]`, McNemar `p = 0.0352`, `b=12/c=3`) — **supported**.
- **`hybrid_cascade` vs `cross_encoder`**:
  - `test96`: `0.8125` vs `0.7812` (`diff = +0.0312`, `95% CI [0.0, +0.0729]`, McNemar `p = 0.2500`, `b=3/c=0`) — **not significant**.
  - `untouched64`: `0.7500` vs `0.7500` (`diff = 0.0000`, `95% CI [-0.0469, +0.0469]`, McNemar `p = 1.0000`, `b=1/c=1`) — **not significant** (and `cross_encoder` is `4.5×` faster at `0` LLM calls).

---

## 4. Self-Correction Honesty: Retry Rescue Rate & `max_retries=0` Ablation

To isolate what the retry/reformulation loop itself contributes versus single-pass grading + abstention, we ran the final pipeline with **`max_retries=0`** (retries disabled) vs **`max_retries=2`** (enabled) on both `test96` (`audit_retries_*_test96.json`) and `untouched64` (`audit_untouched64_eval.json`):

| Dataset & Strategy | `max_retries=0` Corr | `max_retries=2` Corr | Paired Diff (`On - Off`) (`b/c`, McNemar `p`) | Att-1 Failures | Retries Triggered | **Retry Rescued (Rate)** | Latency Diff ms (`On - Off`, `p_boot`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test96` — `hybrid_cascade`** | `0.8125` | `0.8125` | `0.0000` (`0/0`, `p=1.000`) | `8` | `22` | **`0 / 8 (0.0%)`** | **`+90.2`** (`p=0.0000`) |
| **`test96` — `cross_encoder`** | `0.7812` | `0.7812` | `0.0000` (`0/0`, `p=1.000`) | `8` | `20` | **`0 / 8 (0.0%)`** | **`+71.5`** (`p=0.0000`) |
| **`test96` — `similarity_threshold`** | `0.6458` | `0.6042` | `-0.0417` (`0/4`, `p=0.125`) | `7` | `6` | **`0 / 7 (0.0%)`** | `+8.0` (`p=0.2280`) |
| **`untouched64` — `hybrid_cascade`** | `0.7500` | `0.7500` | `0.0000` (`0/0`, `p=1.000`) | `8` | `15` | **`0 / 8 (0.0%)`** | **`+245.0`** (`p=0.0000`) |
| **`untouched64` — `cross_encoder`** | `0.7500` | `0.7500` | `0.0000` (`0/0`, `p=1.000`) | `7` | `14` | **`0 / 7 (0.0%)`** | **`+92.8`** (`p=0.0000`) |
| **`untouched64` — `similarity_threshold`** | `0.6719` | `0.6094` | `-0.0625` (`0/4`, `p=0.125`) | `6` | `6` | **`0 / 6 (0.0%)`** | **`+21.3`** (`p=0.0032`) |

**Honest takeaway**: In the final pipeline, **the retry/reformulation loop rescued `0` failed queries across both test sets (`0/8` on `test96`, `0/8` on `untouched64`)** while significantly increasing latency (`+71.5` to `+245.0 ms`, `p < 0.0001`). For `similarity_threshold`, retries actually degraded Abstention F1 (`0.4000 -> 0.1538` on `test96`; `0.4545 -> 0.1111` on `untouched64`) by pulling in false-positive distractors on unanswerable queries. The system's empirical benefit comes from **single-pass relevance grading and abstention**, not from iterative query reformulation.

---

## 5. Independent Faithfulness Validation (`N = 50` Live Ollama Answers)

Because Stage 3e's faithfulness gate (`FAITHFULNESS_MIN_SCORE = 0.70`) and the evaluator's `compute_faithfulness()` used the same lexical token-overlap formula, we audited **50 live `qwen2.5:3b` answers** (`24` dev + `26` test queries, `41` non-abstention + `9` abstention, lexical gate OFF) against an independent **Ollama `qwen2.5:3b` LLM-as-a-Judge faithfulness verifier** (`reports/raw/audit_faithfulness_50.json`):

| Metric (`N = 50` answers, `41` non-abstention) | Value |
| :--- | :---: |
| **Raw Agreement (all 50)** | **`27 / 50` (`54.0%`)** |
| **Non-Abstention Agreement (41 generated answers)** | **`18 / 41` (`43.9%`)** |
| **Cohen's Kappa ($\kappa$)** | **`-0.0360`** *(chance-level agreement)* |
| **Lexical Gate Supported Rate (`>= 0.70`)** | `78.0%` (`39 / 50`) |
| **Independent Judge Supported Rate** | `60.0%` (`30 / 50`) |
| **Hallucination Confusion (`TP` / `TN` / `FP` / `FN`)** | `TP = 4`, `TN = 23`, `FP = 7`, **`FN = 16`** |

**Honest takeaway**: The lexical overlap proxy **missed 16 of 20 (`80%`)** answers flagged as unsupported by the LLM judge (`FN = 16`) while falsely flagging `7` judge-supported paraphrases (`FP = 7`). Lexical token overlap is **not a reliable proxy for factual faithfulness**, and Stage 3e's `+0.090` lexical faithfulness gain on `dev24` must be treated as an **inconclusive, circularly measured artifact** rather than verified hallucination reduction.

---

## 6. Earlier Stage Summary (Stage 0 $\rightarrow$ Stage 1 Measurement Integrity)
- **Honest LLM call counts (`5c0accd`)**: Fixed extractive synthesis reporting `0` LLM calls instead of `1`; verified real live Ollama `qwen2.5:3b` generation latency (`3,012–6,920 ms/query` on the 60-query gold study, `stage1_live_ollama.json`).
- **Holm–Bonferroni fix (`5c0accd`)**: Fixed `apply_holm_bonferroni()` to gate significance on `p_value_holm < 0.05` (reducing reported significant pairs on the 60-query gold study from `16/24` to `14/24`).

---

## 7. Threats to Validity

1. **Synthetic Hard Distractors**: Of the 2,060 indexed chunks, 1,860 are template-generated topic/clause-matched distractors rather than raw external corpora (e.g., full Wikipedia dumps or public CUAD PDFs). Performance on naturally noisy OCR/web documents may differ.
2. **Small Sample Sizes (`n = 24` dev, `n = 64` untouched, `n = 96` test)**: At `N = 64–96`, McNemar's test lacks power to detect small accuracy shifts (`+1.5%` to `+3.1%`), which is why Stage 3c (`b=2/c=0` on `test96`, `b=1/c=0` on `untouched64`) and `hybrid_cascade` vs `cross_encoder` are not statistically significant.
3. **3B Local Judge Ceiling & Self-Evaluation Bias**: `qwen2.5:3b` is a small 3-billion-parameter model that is overly conservative as a relevance grader (`46.7%` recall on Legal gold pairs, `4.17%` on hard multi-hop queries). In §5, the same 3B model family served as the independent faithfulness judge; a stronger external NLI model (e.g., `DeBERTa-v3-large-mnli`) or human annotation would provide a cleaner gold standard.
4. **Same-Author Benchmark**: Both the base 60 passages, the 1,860 hard distractors, and the 120 + 64 evaluation queries were authored within this project rather than drawn from an independent third-party benchmark.
5. **Stage 3 Test-Set Leakage**: Stage 3a–3d keep/revert choices were made using `test96`. Only `untouched64` (`§3`) is completely free of selection bias.
6. **Extractive Default in Hard Benchmark Runs**: To keep multi-strategy CPU evaluations feasible, `test96` and `untouched64` runs used deterministic extractive synthesis (`USE_LIVE_OLLAMA_GENERATION=false`), isolating retrieval + grading + abstention rather than end-to-end generative fluency.
