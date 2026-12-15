# Final Engineering & Evaluation Audit Report — RAGLab

> **Branch**: `eval-audit` | **Default Config**: `ENABLE_HYBRID_RRF_RERANK=false`, `MAX_REFORMULATION_RETRIES=0`, `ENABLE_CHUNK_POOLING=true`, `ENABLE_FAITHFULNESS_CHECK=true` *(experimental, unvalidated)* | **Paid API Calls**: `0` (100% local Ollama `qwen2.5:3b`, `sentence-transformers`, `faiss-cpu`).
> Every number below comes verbatim from raw run outputs saved in `reports/raw/`.

---

## 1. Data Leakage Audit (Stage 3 Keep/Revert Decisions)

During the Stage 3 ablation study, **the 96-query `test` split of `hard_eval_queries.json` was directly used to make keep/revert decisions** for four of the five ablations. That constitutes **test-set leakage (model selection on the test split)**, so `test96` metrics cannot be treated as an unbiased estimate of generalization.

| Stage 3 Ablation | Raw File | Query Set Used for Decision | Stage 3 Decision | Leakage Status |
| :--- | :--- | :--- | :---: | :--- |
| **3a. Ollama LLM Query Rewrite** | `stage3a_llm_rewrite.json` | `hard_eval_queries.json` (`split="test"`, `N = 96`) | Reverted | **Leaked** (`test96` used for decision) |
| **3b. Cross-Attempt Chunk Pooling** | `stage3b_chunk_pooling.json` | `hard_eval_queries.json` (`split="test"`, `N = 96`) | Kept | **Leaked** (`test96` used for decision) |
| **3c. BM25 + Dense RRF + CE Rerank** | `stage3c_hybrid_rrf_rerank.json` | `hard_eval_queries.json` (`split="test"`, `N = 96`) | Kept -> **Now default OFF** | **Leaked** (`test96` used for decision) |
| **3d. Smart Retry Trigger** | `stage3d_smart_retry.json` | `hard_eval_queries.json` (`split="test"`, `N = 96`) | Reverted | **Leaked** (`test96` used for decision) |
| **3e. Post-Gen Faithfulness Gate** | `stage3e_live_dev_*.json` | `hard_eval_queries.json` (`split="dev"`, `N = 24`, live Ollama) | Kept (**experimental, unvalidated**) | No test leakage, but **small `n = 24`** & circular lexical metric |

To obtain an unbiased comparison, we generated a **brand-new untouched 64-query test set** (`backend/app/data/untouched_eval_queries.json`, `seed=20261209`, 16 queries per category across both domains, verified zero string overlap with `hard_eval_queries.json`) *after* all architecture decisions were frozen.

---

## 2. Paired Significance Audit of Stage 3 & Stage 4 Ablations

All comparisons below use **paired per-query tests** (`audit_stage3_significance.json`): **exact two-sided McNemar's test** on discordant correctness pairs (`b` = improved, `c` = regressed) and **paired bootstrap (`B = 10,000`) 95% CIs on the difference** (`candidate - baseline`).

| Ablation & Strategy (Split, `N`) | Overall Correctness Diff [95% CI] (`b/c`, McNemar `p`) | Multi-Hop Diff (`b/c`, McNemar `p`) | Total Latency Diff ms [95% CI] (`p_boot`) | LLM Calls Diff [95% CI] (`p_boot`) | Audit Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **3a. LLM Query Rewrite** — `hybrid_cascade` (`test96`) | `-0.0104` [-0.0312, 0.0000] (`0/1`, `p=1.000`) | `0.0000` (`0/0`, `p=1.000`) | **`+1,220.82`** [+738.2, +1,754.0] (`p=0.0000`) | **`+0.4792`** [+0.3125, +0.6562] (`p=0.0000`) | **supported** *(revert justified: significant latency & cost regression, no accuracy gain)* |
| **3b. Chunk Pooling** — `hybrid_cascade` (`test96`) | `0.0000` [0.0, 0.0] (`0/0`, `p=1.000`) | `0.0000` (`0/0`, `p=1.000`) | **`-225.21`** [-455.5, -57.2] (`p=0.0000`) | **`-0.0625`** [-0.1354, -0.0104] (`p=0.0324`) | **supported** *(significant latency & LLM-call reduction, 0 accuracy loss)* |
| **3b. Chunk Pooling** — `cross_encoder` (`test96`) | `0.0000` [0.0, 0.0] (`0/0`, `p=1.000`) | `0.0000` (`0/0`, `p=1.000`) | **`-65.19`** [-82.6, -48.9] (`p=0.0000`) | `0.0000` (`p=1.000`) | **supported** *(significant latency reduction, 0 accuracy loss)* |
| **3c. Hybrid BM25+RRF+Rerank** — `hybrid_cascade` (`test96`) | `+0.0208` [0.0, +0.0521] (`2/0`, `p=0.500`) | `+0.0833` (`2/0`, `p=0.500`) | **`+473.05`** [+200.6, +779.2] (`p=0.0002`) | `+0.0625` [-0.0208, +0.1562] (`p=0.1936`) | **inconclusive: no significant accuracy gain, significant latency cost** *(now default OFF via `ENABLE_HYBRID_RRF_RERANK`)* |
| **3c. Hybrid BM25+RRF+Rerank** — `cross_encoder` (`test96`) | `+0.0312` [0.0, +0.0729] (`3/0`, `p=0.250`) | `+0.0833` (`2/0`, `p=0.500`) | **`+236.09`** [+204.1, +269.7] (`p=0.0000`) | `0.0000` (`p=1.000`) | **inconclusive: no significant accuracy gain, significant latency cost** *(now default OFF)* |
| **3d. Smart Retry Trigger** — `hybrid_cascade` (`test96`) | `-0.0104` [-0.0312, 0.0] (`0/1`, `p=1.000`) | `-0.0417` (`0/1`, `p=1.000`) | **`+108.73`** [+4.1, +276.0] (`p=0.0146`) | `+0.0312` [0.0, +0.0833] (`p=0.2722`) | **not significant** *(accuracy `p=1.00`; revert supported by significant `+108.7 ms` latency)* |
| **3e. Faithfulness Gate** — `hybrid_cascade` (`dev24`, live) | `+0.0833` [0.0, +0.2083] (`2/0`, `p=0.500`) | `0.0000` (`0/0`, `p=1.000`) | `-72.95` [-102.8, -45.0] (`p=0.0000`) | `0.0000` (`p=1.000`) | **experimental, unvalidated / inconclusive (n too small)** *(`n=24`, `p=0.50` on correctness; circular lexical metric — see §5)* |
| **Stage 3 Winners vs Base** — `llm` (`test96`) | `0.0000` [0.0, 0.0] (`0/0`, `p=1.000`) | `0.0000` (`0/0`, `p=1.000`) | **`-12,045.26`** [-13,709.6, -10,359.4] (`p=0.0000`) | **`-4.3854`** [-4.958, -3.802] (`p=0.0000`) | **supported** *(chunk pooling cuts LLM-judge latency `-41.0%` and calls `-43.7%`)* |
| **Stage 4 Batched CE vs Stage 3** — `cross_encoder` (`test96`) | `0.0000` [0.0, 0.0] (`0/0`, `p=1.000`) | `0.0000` (`0/0`, `p=1.000`) | **`-58.63`** [-66.1, -51.5] (`p=0.0000`) | `0.0000` (`p=1.000`) | **supported** *(`-14.4%` latency via batched PyTorch inference, 0 accuracy change)* |
| **Stage 4 Batched CE vs Stage 3** — `hybrid_cascade` (`test96`) | `0.0000` [0.0, 0.0] (`0/0`, `p=1.000`) | `0.0000` (`0/0`, `p=1.000`) | `-9.48` [-22.5, +4.5] (`p=0.1686`) | `0.0000` (`p=1.000`) | **not significant** *(LLM escalation dominates latency variance)* |

---

## 3. Final Default-Config Evaluation (`ENABLE_HYBRID_RRF_RERANK=false`, `MAX_REFORMULATION_RETRIES=0`) & `dev24`-Tuned Similarity Threshold

### 3.1 Tuning `similarity_threshold` on `dev24` Only (`dev24_similarity_threshold_sweep.json`)
Sweeping $\tau \in [0.35, 0.80]$ on `dev24` (`N = 24`) under the default config selected **$\tau = 0.65$** (`OverallCorr = 0.5833`, `AnsCorr = 0.4444`, `AbsF1 = 0.6316`, `P = 0.4615`, `R = 1.0000`), compared to default $\tau = 0.45$ (`OverallCorr = 0.4583`, `AnsCorr = 0.6111`, `AbsF1 = 0.0000`).

### 3.2 Default Config Results on `test96` (`N = 96`) and `untouched64` (`N = 64`)
Saved in `reports/raw/final_default_eval_test96_and_untouched64.json` (run **once** on `untouched64` for the default config):

| Split & Strategy (Default Config) | Overall Corr [95% CI] | Multi-Hop Corr | Abstention F1 (P / R) | Avg Total Lat (ms) | Avg LLM Calls/Q |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`test96` — `cross_encoder`** | **`0.7500`** [0.667, 0.833] | `0.5833` | `0.8636` (`0.950 / 0.792`) | **`59.5`** | **`0.00`** |
| **`test96` — `hybrid_cascade`** | `0.7812` [0.698, 0.854] | `0.5833` | `0.8936` (`0.913 / 0.875`) | `640.2` | `0.17` |
| **`test96` — `similarity_threshold` (default $\tau=0.45$)** | `0.6354` [0.542, 0.729] | `0.6667` | `0.4000` (`1.000 / 0.250`) | `0.4` | `0.00` |
| **`test96` — `similarity_threshold` (`dev24`-tuned $\tau=0.65$)** | `0.5312` [0.427, 0.625] | `0.2083` | `0.6111` (`0.458 / 0.917`) | `0.4` | `0.00` |
| **`untouched64` — `cross_encoder`** | **`0.7344`** [0.625, 0.828] | `0.5625` | `0.7333` (`0.786 / 0.688`) | **`59.7`** | **`0.00`** |
| **`untouched64` — `hybrid_cascade`** | `0.7344` [0.625, 0.844] | `0.5625` | `0.7742` (`0.800 / 0.750`) | `774.7` | `0.19` |
| **`untouched64` — `similarity_threshold` (default $\tau=0.45$)** | `0.6250` [0.516, 0.735] | `0.6250` | `0.4545` (`0.833 / 0.313`) | `0.5` | `0.00` |
| **`untouched64` — `similarity_threshold` (`dev24`-tuned $\tau=0.65$)** | `0.4844` [0.359, 0.609] | `0.0625` | `0.5556` (`0.395 / 0.938`) | `0.4` | `0.00` |

### 3.3 Does the Cross-Encoder vs. Similarity Gap Survive Threshold Tuning?
**Yes — decisively on both test sets:**
- **`cross_encoder` vs `similarity_threshold` (`dev24`-tuned $\tau = 0.65$)**:
  - `test96`: `0.7500` vs `0.5312` (`diff = +0.2188`, `95% CI [+0.1042, +0.3333]`, McNemar **`p = 0.000324`**, `b=27/c=6`) — **supported**.
  - `untouched64`: `0.7344` vs `0.4844` (`diff = +0.2500`, `95% CI [+0.0938, +0.4062]`, McNemar **`p = 0.003719`**, `b=22/c=6`) — **supported**.
- **`cross_encoder` vs `similarity_threshold` (default $\tau = 0.45$)**:
  - `test96`: `0.7500` vs `0.6354` (`diff = +0.1146`, `95% CI [+0.0312, +0.1979]`, McNemar **`p = 0.0127`**, `b=14/c=3`) — **supported**.
  - `untouched64`: `0.7344` vs `0.6250` (`diff = +0.1094`, `95% CI [+0.0312, +0.2031]`, McNemar **`p = 0.0391`**, `b=8/c=1`) — **supported**.
- **`hybrid_cascade` vs `cross_encoder`**:
  - `test96`: `0.7812` vs `0.7500` (`diff = +0.0312`, `95% CI [0.0, +0.0729]`, McNemar `p = 0.2500`, `b=3/c=0`) — **not significant**.
  - `untouched64`: `0.7344` vs `0.7344` (`diff = 0.0000`, `95% CI [-0.0469, +0.0469]`, McNemar `p = 1.0000`, `b=1/c=1`) — **not significant**.

Raising the dense cosine cutoff to $\tau = 0.65$ improves abstention recall (`91.7–93.8%`) but collapses multi-hop answer recall (`6.25–20.8%`), confirming that a bi-encoder scalar cutoff cannot separate answerable hard queries from unanswerable distractors.

---

## 4. Self-Correction Honesty: Retry Rescue Rate & `max_retries=0` Ablation

To measure what the iterative retry/reformulation loop itself contributes versus single-pass grading + abstention, we ran **`max_retries=0`** vs **`max_retries=2`** on both `test96` (`audit_retries_*_test96.json`) and `untouched64` (`audit_untouched64_eval.json`):

| Dataset & Strategy | `max_retries=0` Corr | `max_retries=2` Corr | Paired Diff (`On - Off`) (`b/c`, McNemar `p`) | Att-1 Failures | Retries Triggered | **Retry Rescued (Rate)** | Latency Diff ms (`On - Off`, `p_boot`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`test96` — `hybrid_cascade`** | `0.8125` | `0.8125` | `0.0000` (`0/0`, `p=1.000`) | `8` | `22` | **`0 / 8 (0.0%)`** | **`+90.2`** (`p=0.0000`) |
| **`test96` — `cross_encoder`** | `0.7812` | `0.7812` | `0.0000` (`0/0`, `p=1.000`) | `8` | `20` | **`0 / 8 (0.0%)`** | **`+71.5`** (`p=0.0000`) |
| **`test96` — `similarity_threshold`** | `0.6458` | `0.6042` | `-0.0417` (`0/4`, `p=0.125`) | `7` | `6` | **`0 / 7 (0.0%)`** | `+8.0` (`p=0.2280`) |
| **`untouched64` — `hybrid_cascade`** | `0.7500` | `0.7500` | `0.0000` (`0/0`, `p=1.000`) | `8` | `15` | **`0 / 8 (0.0%)`** | **`+245.0`** (`p=0.0000`) |
| **`untouched64` — `cross_encoder`** | `0.7500` | `0.7500` | `0.0000` (`0/0`, `p=1.000`) | `7` | `14` | **`0 / 7 (0.0%)`** | **`+92.8`** (`p=0.0000`) |
| **`untouched64` — `similarity_threshold`** | `0.6719` | `0.6094` | `-0.0625` (`0/4`, `p=0.125`) | `6` | `6` | **`0 / 6 (0.0%)`** | **`+21.3`** (`p=0.0032`) |

**Honest takeaway**: Across both test sets, **the retry loop rescued `0 / 16` (`0.0%`) failed queries with static reformulation** (`0/8` on `test96`, `0/8` on `untouched64`) while significantly increasing latency (`+71.5` to `+245.0 ms`, `p < 0.0001`). Accordingly, `MAX_REFORMULATION_RETRIES` now defaults to **`0`** (configurable via env). The system's empirical benefit comes from **single-pass Cross-Encoder relevance grading and abstention**, not from iterative self-correction retries.

---

## 5. Independent Faithfulness Validation (`N = 50`, Gate Marked **Experimental, Unvalidated**)

Auditing **50 live `qwen2.5:3b` answers** (`41` non-abstention + `9` abstention, lexical gate OFF) against an independent **Ollama `qwen2.5:3b` LLM-as-a-Judge faithfulness verifier** (`reports/raw/audit_faithfulness_50.json`):

| Metric (`N = 50` answers, `41` non-abstention) | Value |
| :--- | :---: |
| **Raw Agreement (all 50)** | **`27 / 50` (`54.0%`)** |
| **Non-Abstention Agreement (41 generated answers)** | **`18 / 41` (`43.9%`)** |
| **Cohen's Kappa ($\kappa$)** | **`-0.0360`** *(chance-level agreement)* |
| **Lexical Gate Supported Rate (`>= 0.70`)** | `78.0%` (`39 / 50`) |
| **Independent Judge Supported Rate** | `60.0%` (`30 / 50`) |
| **Hallucination Confusion (`TP` / `TN` / `FP` / `FN`)** | `TP = 4`, `TN = 23`, `FP = 7`, **`FN = 16`** |

- The lexical gate is marked **`experimental, unvalidated`** in `config.py`, `crag_pipeline.py`, `README.md`, and this report.
- All 50 answers (question, retrieved chunks, answer, lexical score, lexical verdict, LLM-judge verdict & reason) have been exported to **`reports/faithfulness_labeling.csv`** with an empty `human_label` column. Once labeled, run `python backend/app/evaluation/score_faithfulness_human.py` to compute agreement and Cohen's $\kappa$ of both methods against human labels.

---

## 6. Stage 0 $\rightarrow$ Stage 1 Measurement Integrity Summary
- **Honest LLM call counts (`5c0accd`)**: Extractive synthesis logs `0` LLM calls; live Ollama `qwen2.5:3b` generation latency measured at `3,012–6,920 ms/query` on the 60-query gold study (`stage1_live_ollama.json`).
- **Holm–Bonferroni fix (`5c0accd`)**: Fixed `apply_holm_bonferroni()` to gate on `p_value_holm < 0.05` (reducing reported significant pairs on the 60-query gold study from `16/24` to `14/24`).

---

## 7. Threats to Validity

1. **Synthetic Hard Distractors**: 1,860 of 2,060 chunks are template-generated topic/clause-matched distractors rather than raw external corpora (e.g., full Wikipedia dumps or public CUAD PDFs).
2. **Small Sample Sizes (`n = 24` dev, `n = 64` untouched, `n = 96` test)**: At `N = 64–96`, McNemar's test lacks power to detect small accuracy shifts (`1–3%`), and `dev24` (`n = 24`) is small for threshold tuning and faithfulness evaluation.
3. **3B Local Judge Ceiling & Self-Evaluation Bias**: `qwen2.5:3b` is overly conservative as a relevance grader (`46.7%` Legal gold recall, `4.17%` hard multi-hop) and also served as the independent faithfulness judge in §5; human labels (`reports/faithfulness_labeling.csv`) or a pretrained NLI model (`DeBERTa-v3-large-mnli`) will give a cleaner gold standard.
4. **Same-Author Benchmark**: Base passages, hard distractors, and evaluation queries were all authored within this project rather than drawn from an independent third-party benchmark.
5. **Stage 3 Test-Set Leakage**: Stage 3a–3d keep/revert choices were originally made on `test96`; only `untouched64` (§3) is free of selection bias.
6. **Extractive Default in Hard Benchmark Runs**: Multi-strategy CPU evaluations used deterministic extractive synthesis (`USE_LIVE_OLLAMA_GENERATION=false`), isolating retrieval + grading + abstention rather than end-to-end generative fluency.
