# RAGLab — Comparative Evaluation of Relevance-Grading Strategies in Corrective RAG

**RAGLab** is an empirical benchmark and full-stack Corrective Retrieval-Augmented Generation (CRAG) system that isolates the relevance-grading layer as a controlled variable across four interchangeable strategies—an autoregressive LLM judge (`Ollama qwen2.5:3b`), a pretrained joint-attention Cross-Encoder (`ms-marco-MiniLM-L-6-v2`), a zero-cost dense cosine cutoff (`all-MiniLM-L6-v2`), and a proposed 3-stage **Uncertainty-Gated Hybrid Cascade**—evaluated over a **2,060-chunk hard distractor corpus** (`1,030` HotpotQA + `1,030` Legal Contracts), a **120-pair hand-labelled gold relevance benchmark**, and a **120-query 4-category hard evaluation suite** (`vocab_mismatch`, `multi_hop`, `ambiguous`, and `unanswerable`) with 95% bootstrap confidence intervals and Holm–Bonferroni multiple-testing correction.

---

## System Architecture

```mermaid
flowchart LR
    Q["User Query q"] --> RET["Hybrid Retrieval\nFAISS Dense (all-MiniLM-L6-v2)\n+ Okapi BM25 + RRF\n+ Cross-Encoder Rerank"]
    RET --> GRADE{"Pluggable Grader\nA: LLM Judge (qwen2.5:3b)\nB: Cross-Encoder (MiniLM-L-6-v2)\nC: Cosine Cutoff (τ=0.45)\nD: Hybrid Cascade (Proposed)"}
    GRADE --> POOL["Cross-Attempt Chunk Pool\n(Deduplicated by chunk_id)"]
    POOL --> CHK{"Sufficient Evidence?\n(|R| >= 1)"}
    CHK -->|"No & retries < 2"| REW["Query Reformulation\n(Domain Bridge Expansion)"]
    REW --> RET
    CHK -->|"No & exhausted"| ABS["Safe Abstention\n[Fallback Response]"]
    CHK -->|"Yes"| GEN["Grounded Generation\n(Live Ollama qwen2.5:3b\nor Extractive Synthesis)"]
    GEN --> FAITH{"Post-Gen Faithfulness\n(score >= 0.70?)"}
    FAITH -->|"Yes"| OUT["Grounded Answer +\nChunk Attribution"]
    FAITH -->|"No"| REGEN["Regenerate Grounded\nor Abstain"]
    REGEN --> OUT
```

---

## Key Verified Results (Before / After Across Stages)

All numbers below come verbatim from executed runs saved in [`reports/raw/`](reports/raw/) with 95% bootstrap confidence intervals.

### 1. Hard Benchmark (2,060 Chunks, Held-Out Test Split `N = 96`: 72 Answerable + 24 Unanswerable)

| Strategy | Stage 2 Baseline Overall Corr [95% CI] | Stage 4 Final Overall Corr [95% CI] | Multi-Hop Corr (Stage 2 -> 4) | Abstention F1 (n=24) | Stage 2 -> 4 Avg Total Lat (ms) | Avg LLM Calls / Query |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Strategy D: Hybrid Cascade (Proposed)** | 0.7917 [0.7083, 0.8648] | **0.8125** [0.7292, 0.8854] | 0.5833 -> **0.6667** | **0.9130** | 1,006.6 -> 1,243.5 | **0.24** |
| **Strategy B: Cross-Encoder (`MiniLM-L-6-v2`)** | 0.7500 [0.6667, 0.8333] | **0.7812** [0.6979, 0.8646] | 0.5833 -> **0.6667** | 0.8636 | 194.7 -> **347.7** *(batched)* | **0.00** |
| **Strategy C: Cosine Cutoff ($\tau=0.45$)** | 0.5833 [0.4893, 0.6771] | 0.6042 [0.5104, 0.6979] | 0.6667 -> 0.6667 | **0.0800 -> 0.1538** | 0.8 -> 206.9 | 0.00 |
| **Strategy A: LLM Judge (`qwen2.5:3b`)** | 0.4896 [0.3854, 0.5833] | 0.4896 [0.3854, 0.5833] | 0.0417 -> 0.0417 | 0.5000 | 29,363.9 -> **17,318.6** (-41%) | 10.04 -> **5.66** |

### 2. Live Ollama `qwen2.5:3b` Generation & Post-Generation Faithfulness Gate
- **Stage 1 Live Ollama Baseline (`N = 60` queries, 2 domains)**: Real `qwen2.5:3b` generation latency measured at **3,012–6,920 ms/query**; `cross_encoder` achieved **0.7619** `[0.7056, 0.8128]` Answer Token F1 on HotpotQA and **0.6655** `[0.6036, 0.7185]` on Legal (`1.00` LLM call/query vs. `6.87–8.50` for Strategy A).
- **Stage 3e Faithfulness Gate (`N = 24` dev split, live Ollama)**: Raised faithfulness from **0.8533** `[0.7653, 0.9243]` to **0.9432** `[0.9110, 0.9740]` (+8.99%) and overall correctness from **0.5000** to **0.5833** (+8.33%) with zero extra LLM calls.

For full ablation details (including reverted changes `3a` LLM query rewrite and `3d` smart retry trigger), see [`docs/Research_Paper_Draft.md`](docs/Research_Paper_Draft.md), [`reports/improvement_log.md`](reports/improvement_log.md), and [`reports/final_report.md`](reports/final_report.md).

---

## Quickstart

### Option 1: One-Command Docker Compose (Backend + Frontend + Ollama)
```bash
docker compose up --build
```
- Frontend UI: `http://localhost:5173`
- Backend Swagger Docs: `http://localhost:8000/docs`
- Pull the local LLM inside the Ollama container once: `docker exec -it raglab-ollama ollama pull qwen2.5:3b`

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

## Limitations and What I'd Do Next
1. **Small Local LLM Judge (`qwen2.5:3b`)**: The 3B model is overly conservative on dense legal clauses (`46.7%` recall on gold pairs, `0.0417` on hard multi-hop queries). Next step: benchmark 8B–14B quantized judges (e.g., `qwen2.5:14b`, `llama3.1:8b`) with few-shot calibrated prompts.
2. **Low Retry Rescue Rate on Hard Multi-Hop Queries**: Hybrid BM25+RRF+Rerank lifted multi-hop correctness from `58.3%` to `66.7%` on Attempt 1, but iterative query rewriting did not reliably rescue the remaining missed second hops. Next step: explicit multi-hop sub-query decomposition (splitting a 2-hop question into two parallel atomic retrievals before grading).
3. **Synthetic Hard Distractors**: While the 1,860 added distractors are topic- and clause-matched to prevent trivial lexical shortcuts, evaluating on raw public CUAD PDFs and full Wikipedia HotpotQA dumps would strengthen external validity.
4. **In-Memory Vector Store**: FAISS indices rebuild on startup and uploaded documents do not persist across restarts. Next step: persist FAISS + metadata to disk or Qdrant/pgvector.
