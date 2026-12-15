# RAGLab — Comparative Evaluation of Relevance-Grading Strategies in Corrective RAG

**RAGLab** is an empirical benchmark and full-stack Corrective Retrieval-Augmented Generation (CRAG) system that isolates the relevance-grading layer as a controlled variable across four interchangeable strategies—an autoregressive LLM judge (`Ollama qwen2.5:3b`), a pretrained joint-attention Cross-Encoder (`ms-marco-MiniLM-L-6-v2`), a zero-cost dense cosine cutoff (`all-MiniLM-L6-v2`), and a 3-stage **Uncertainty-Gated Hybrid Cascade**—evaluated over a **2,060-chunk hard distractor corpus** (`1,030` HotpotQA + `1,030` Legal Contracts), a **120-pair gold relevance benchmark**, a **120-query hard eval set** (`24` dev / `96` test), and an **untouched 64-query audit test set** (`seed=20261209`) using exact McNemar's tests, 95% paired bootstrap CIs, and Holm–Bonferroni correction.

---

## System Architecture

```mermaid
flowchart LR
    Q["User Query q"] --> RET["Dense FAISS Retrieval\n(all-MiniLM-L6-v2)\n[Optional env flag: BM25+RRF+Rerank, default OFF]"]
    RET --> GRADE{"Pluggable Grader\nA: LLM Judge (qwen2.5:3b)\nB: Cross-Encoder (MiniLM-L-6-v2)\nC: Cosine Cutoff (τ=0.45)\nD: Hybrid Cascade"}
    GRADE --> POOL["Chunk Pool\n(Deduplicated by chunk_id)"]
    POOL --> CHK{"Sufficient Evidence?\n(|R| >= 1)"}
    CHK -->|"No & retries < max_retries (default 0)"| REW["Optional Query Reformulation\n(Static Domain Expansion)"]
    REW --> RET
    CHK -->|"No & exhausted"| ABS["Safe Abstention\n[Fallback Response]"]
    CHK -->|"Yes"| GEN["Grounded Generation\n(Live Ollama qwen2.5:3b\nor Extractive Synthesis)"]
    GEN --> FAITH{"Post-Gen Faithfulness Gate\n(EXPERIMENTAL, UNVALIDATED)"}
    FAITH --> OUT["Grounded Answer +\nChunk Attribution"]
```

> **Note on Retries (Default `MAX_REFORMULATION_RETRIES=0`)**: In our `max_retries=0` vs. `max_retries=2` ablation across both `test96` and `untouched64`, **the retry loop rescued `0/16` failures with static reformulation** (`0/8` on `test96`, `0/8` on `untouched64`) while adding `+71.5` to `+245.0 ms` latency (`p < 0.0001`). Retries therefore default to `0` (configurable via `MAX_REFORMULATION_RETRIES`).
>
> **Note on Faithfulness Gate**: The post-generation lexical faithfulness gate (`ENABLE_FAITHFULNESS_CHECK`) is **experimental, unvalidated** (`54.0%` raw agreement, Cohen's $\kappa = -0.036$ against an independent Ollama judge on 50 answers; human labeling sheet exported to [`reports/faithfulness_labeling.csv`](reports/faithfulness_labeling.csv)).

---

## Key Verified Results (Default Config: `ENABLE_HYBRID_RRF_RERANK=false`, `MAX_REFORMULATION_RETRIES=0`)

All numbers below come verbatim from executed runs saved in [`reports/raw/`](reports/raw/) (`final_default_eval_test96_and_untouched64.json`, `dev24_similarity_threshold_sweep.json`, `audit_stage3_significance.json`).

### 1. Grading Strategy Comparison (2,060-Chunk Hard Corpus)

| Strategy (Default Config) | `test96` Overall Corr [95% CI] | `untouched64` Overall Corr [95% CI] *(one-time run)* | `untouched64` Abstention F1 (`n=16`) | `untouched64` Avg Lat (ms) | `untouched64` Avg LLM Calls/Q | vs `cross_encoder` (McNemar `p` on `test96` / `untouched64`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strategy B: Cross-Encoder (`MiniLM-L-6-v2`)** | **`0.7500`** [0.667, 0.833] | **`0.7344`** [0.625, 0.828] | `0.7333` | **`59.7`** *(batched)* | **`0.00`** | *Reference* |
| **Strategy D: Hybrid Cascade** | `0.7812` [0.698, 0.854] | `0.7344` [0.625, 0.844] | `0.7742` | `774.7` | `0.19` | **Not significant** (`p = 0.250` / `p = 1.000`) |
| **Strategy C: Cosine Cutoff (default $\tau=0.45$)** | `0.6354` [0.542, 0.729] | `0.6250` [0.516, 0.735] | `0.4545` | `0.5` | `0.00` | **Cross-Encoder wins** (`p = 0.0127` / `p = 0.0391`) |
| **Strategy C: Cosine Cutoff (`dev24`-tuned $\tau=0.65$)** | `0.5312` [0.427, 0.625] | `0.4844` [0.359, 0.609] | `0.5556` | `0.4` | `0.00` | **Cross-Encoder wins** (`p = 0.0003` / `p = 0.0037`) |
| **Strategy A: LLM Judge (`qwen2.5:3b`)** | `0.4896` [0.385, 0.583] *(Stage 3)* | *(not re-run)* | *(0.500 on `test96`)* | `17,318.6` *(`test96`)* | `5.66` *(`test96`)* | Lower accuracy than Cosine Cutoff |

- **Gap survives threshold tuning**: Tuning `SIMILARITY_THRESHOLD` on `dev24` alone selected $\tau = 0.65$ (raising abstention recall to `91.7–93.8%` but collapsing multi-hop correctness to `6.25–20.8%`). `cross_encoder` significantly outperformed both default ($\tau = 0.45$) and tuned ($\tau = 0.65$) cosine cutoffs on both `test96` and `untouched64`.
- **Hybrid Cascade vs. Cross-Encoder**: No statistically significant accuracy difference on either split (`test96`: `p = 0.25`; `untouched64`: `0.7344` vs `0.7344`, `p = 1.00`), while `cross_encoder` runs `13×` faster (`59.7 ms` vs `774.7 ms`) at `0` LLM calls.

### 2. Ablation Summary (Paired Significance)
- **Supported (Latency / Cost)**:
  - **Cross-Attempt Chunk Pooling (3b)**: Cut latency `-225.2 ms` (`p < 0.0001`) on `hybrid_cascade`, `-65.2 ms` (`p < 0.0001`) on `cross_encoder`, and `-12,045.3 ms` / `-4.39` LLM calls (`p < 0.0001`) on `llm` with zero accuracy loss.
  - **Batched Cross-Encoder Inference (Stage 4)**: Cut `cross_encoder` latency `-58.6 ms` (`-14.4%`, `p < 0.0001`).
  - **Reverting LLM Query Rewrite (3a)**: Justified by significant latency (`+1,220.8 ms`, `p < 0.0001`) and LLM-call (`+0.48`, `p < 0.0001`) regressions with no accuracy gain (`p = 1.00`).
- **Inconclusive / Disabled by Default**:
  - **BM25 + Dense RRF + CE Rerank (3c)** (`ENABLE_HYBRID_RRF_RERANK=false` by default): **inconclusive — no significant accuracy gain** (`test96`: `p = 0.50` / `0.25`; `untouched64`: `p = 1.00`), **significant latency cost** (`+210` to `+473 ms`, `p <= 0.0002`).
  - **Static Retry Loop** (`MAX_REFORMULATION_RETRIES=0` by default): rescued **`0/16`** failures across `test96` and `untouched64` while adding `+71.5` to `+245.0 ms` (`p < 0.0001`).
  - **Post-Gen Faithfulness Gate (3e)**: **experimental, unvalidated** (`dev24` `n = 24`, correctness `p = 0.50`; `54.0%` raw agreement, $\kappa = -0.036$ vs Ollama judge on 50 answers).

See [`reports/final_report.md`](reports/final_report.md) for the complete leakage disclosure, paired significance tables, and threats to validity.

---

## Quickstart

### Option 1: One-Command Docker Compose (Backend + Frontend + Ollama)
```bash
docker compose up --build
```
- Frontend UI: `http://localhost:5173`
- Backend Swagger Docs: `http://localhost:8000/docs`
- Pull the local LLM once: `docker exec -it raglab-ollama ollama pull qwen2.5:3b`

### Option 2: Local Development
```bash
# Backend (port 8000)
cd backend
pip install -r requirements.txt
python run.py

# Run test suite (20 unit & integration tests)
cd backend
pytest -v

# Frontend (port 5173)
cd frontend
npm install
npm run dev
```

---

## Threats to Validity & What I'd Do Next
1. **Synthetic Hard Distractors**: 1,860 of 2,060 chunks are template-generated topic/clause-matched distractors rather than raw external PDFs/Wikipedia dumps.
2. **Small Evaluation `n`**: `N = 64` (untouched) and `N = 96` (test) have limited statistical power for small deltas (`1–3%`), and `dev24` (`n = 24`) is underpowered for threshold tuning and faithfulness gating.
3. **3B Local Judge Ceiling**: `qwen2.5:3b` suffers heavy false-negative rejections (`46.7%` Legal recall) and was also used as the independent faithfulness judge; next step is human labeling (`reports/faithfulness_labeling.csv`) and evaluating a pretrained NLI model (`DeBERTa-v3-large-mnli`) or 8B–14B judge.
4. **Same-Author Benchmark**: Passages, distractors, and queries were authored within this project; evaluating on public third-party datasets (raw CUAD, full HotpotQA) is the next step.
5. **Multi-Hop Retrieval & Persistence**: Replace static reformulation with explicit multi-hop sub-query decomposition, and persist FAISS indices to disk or Qdrant/pgvector.
