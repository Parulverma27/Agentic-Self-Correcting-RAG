# RAGLab — Comparative Evaluation of Relevance-Grading Strategies in Corrective RAG

**RAGLab** is an empirical benchmark and full-stack Corrective Retrieval-Augmented Generation (CRAG) system that isolates the relevance-grading layer as a controlled variable across four interchangeable strategies—an autoregressive LLM judge (`Ollama qwen2.5:3b`), a pretrained joint-attention Cross-Encoder (`ms-marco-MiniLM-L-6-v2`), a zero-cost dense cosine cutoff (`all-MiniLM-L6-v2`), and a 3-stage **Uncertainty-Gated Hybrid Cascade**—evaluated over a **2,060-chunk hard distractor corpus** (`1,030` HotpotQA + `1,030` Legal Contracts), a **120-pair gold relevance benchmark**, a **120-query hard eval set** (`24` dev / `96` test), and an **untouched 64-query audit test set** (`seed=20261209`) using paired McNemar's tests, 95% paired bootstrap CIs, and Holm–Bonferroni correction.

---

## System Architecture

```mermaid
flowchart LR
    Q["User Query q"] --> RET["Hybrid Retrieval\nFAISS Dense (all-MiniLM-L6-v2)\n+ Okapi BM25 + RRF\n+ Cross-Encoder Rerank"]
    RET --> GRADE{"Pluggable Grader\nA: LLM Judge (qwen2.5:3b)\nB: Cross-Encoder (MiniLM-L-6-v2)\nC: Cosine Cutoff (τ=0.45)\nD: Hybrid Cascade"}
    GRADE --> POOL["Cross-Attempt Chunk Pool\n(Deduplicated by chunk_id)"]
    POOL --> CHK{"Sufficient Evidence?\n(|R| >= 1)"}
    CHK -->|"No & retries < max_retries"| REW["Query Reformulation\n(Domain Bridge Expansion)"]
    REW --> RET
    CHK -->|"No & exhausted"| ABS["Safe Abstention\n[Fallback Response]"]
    CHK -->|"Yes"| GEN["Grounded Generation\n(Live Ollama qwen2.5:3b\nor Extractive Synthesis)"]
    GEN --> FAITH{"Post-Gen Faithfulness\n(Lexical Gate >= 0.70)"}
    FAITH -->|"Yes"| OUT["Grounded Answer +\nChunk Attribution"]
    FAITH -->|"No"| REGEN["Regenerate Grounded\nor Abstain"]
    REGEN --> OUT
```

---

## Key Verified Results (Audited with Paired Significance)

All numbers below come verbatim from executed runs in [`reports/raw/`](reports/raw/). Note: `test96` was used during Stage 3 ablation selection; `untouched64` (`seed=20261209`) was generated afterward and evaluated **once**.

### 1. Grading Strategy Comparison (Final Pipeline, 2,060-Chunk Hard Corpus)

| Strategy | `test96` Overall Corr [95% CI] *(used in Stage 3)* | `untouched64` Overall Corr [95% CI] *(one-time audit)* | `untouched64` Abstention F1 (`n=16`) | `untouched64` Avg Lat (ms) | `untouched64` Avg LLM Calls/Q | vs Cosine Cutoff (McNemar `p` on `test96` / `untouched64`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strategy B: Cross-Encoder (`MiniLM-L-6-v2`)** | `0.7812` [0.698, 0.865] | **`0.7500`** [0.641, 0.844] | `0.7333` | **`333.1`** *(batched)* | **`0.00`** | **Supported** (`p = 0.0005` / `p = 0.0225`) |
| **Strategy D: Hybrid Cascade** | `0.8125` [0.729, 0.885] | **`0.7500`** [0.641, 0.859] | **`0.7742`** | `1,495.5` | `0.27` | **Supported** (`p = 0.00009` / `p = 0.0352`) |
| **Strategy C: Cosine Cutoff ($\tau=0.45$)** | `0.6042` [0.510, 0.698] | `0.6094` [0.484, 0.719] | `0.1111` | `193.7` | `0.00` | *Baseline* |
| **Strategy A: LLM Judge (`qwen2.5:3b`)** | `0.4896` [0.385, 0.583] | *(not re-run)* | *(0.500 on `test96`)* | `17,318.6` *(`test96`)* | `5.66` *(`test96`)* | Lower accuracy than Cosine Cutoff |

- **Cross-Encoder vs. Hybrid Cascade**: The accuracy difference between `hybrid_cascade` and `cross_encoder` is **not statistically significant** on either `test96` (`+3.1%`, McNemar `p = 0.25`) or `untouched64` (`0.0%`, McNemar `p = 1.00`), while `cross_encoder` runs `4.5×` faster at `0` LLM calls.

### 2. What the Self-Correction & Engineering Ablations Actually Showed
- **Supported (Statistically Significant)**:
  - **Cross-Attempt Chunk Pooling (3b)**: Cut latency by `-225.2 ms` (`p < 0.0001`) on `hybrid_cascade`, `-65.2 ms` (`p < 0.0001`) on `cross_encoder`, and `-12,045.3 ms` / `-4.39` LLM calls (`p < 0.0001`) on `llm` with zero accuracy change.
  - **Batched Cross-Encoder Inference (Stage 4)**: Cut `cross_encoder` latency by `-58.6 ms` (`-14.4%`, `p < 0.0001`).
  - **Reverting LLM Query Rewrite (3a)**: Justified by significant latency (`+1,220.8 ms`, `p < 0.0001`) and LLM-call (`+0.48`, `p < 0.0001`) regressions with no accuracy benefit (`p = 1.00`).
- **Not Significant / Zero Rescue**:
  - **Hybrid BM25 + RRF + Rerank (3c)**: Directional `+2.1%` (`test96`, `p = 0.50`) and `+1.6%` (`untouched64`, `p = 1.00`) accuracy shifts were **not statistically significant**, while significantly increasing retrieval latency.
  - **Retry Loop (`max_retries=0` vs `max_retries=2`)**: Retries rescued **`0 / 8` (`0.0%`)** failed queries on `test96` and **`0 / 8` (`0.0%`)** on `untouched64`, adding `+71.5` to `+245.0 ms` (`p < 0.0001`). The system's gain comes from **single-pass grading + abstention**, not iterative reformulation.
- **Inconclusive**:
  - **Post-Gen Lexical Faithfulness Gate (3e)**: Tested on `dev24` (`n = 24`, correctness `p = 0.50`). Independent validation of 50 live `qwen2.5:3b` answers against an Ollama faithfulness judge showed only **`54.0%` (`27/50`)** raw agreement (`43.9%` on non-abstentions, Cohen's $\kappa = -0.036$, `16/20` hallucinations missed by lexical overlap).

See [`reports/final_report.md`](reports/final_report.md) for the complete paired significance audit, data leakage disclosure, and raw tables.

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
2. **Small Evaluation `n`**: `N = 64` (untouched) and `N = 96` (test) have limited statistical power for small deltas (`1–3%`), and `dev24` (`n = 24`) is underpowered for faithfulness gating.
3. **3B Local Judge Ceiling**: `qwen2.5:3b` suffers heavy false-negative rejections (`46.7%` Legal recall) and was also used as the independent faithfulness judge; next step is evaluating an 8B–14B judge or pretrained NLI entailment model (`DeBERTa-v3-large-mnli`).
4. **Same-Author Benchmark**: Passages, distractors, and queries were authored within this project; evaluating on public third-party datasets (raw CUAD, full HotpotQA) is the next step.
5. **Retry Loop & Persistence**: Replace static synonym reformulation with explicit multi-hop sub-query decomposition, and persist FAISS indices to disk or Qdrant/pgvector.
