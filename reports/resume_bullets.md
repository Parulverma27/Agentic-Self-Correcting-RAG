# Verified Resume Bullet Points & Interview Q&A — RAGLab

> **Integrity Guarantee**: Every number below comes directly from executed runs stored in `reports/raw/` (`stage1_live_ollama.json`, `stage2_hard_baseline.json`, `stage3e_live_dev_*.json`, `stage4_cleanup_eval.json`).

---

## Verified Resume Bullet Points (5 Options — Pick 3 to 5)

1. **Built a full-stack Corrective RAG (CRAG) benchmark platform (`FastAPI`, `FAISS`, `PyTorch`, `Sentence-Transformers`, `Ollama`, `React`, `Docker`)** comparing 4 interchangeable relevance-grading strategies—LLM Judge (`qwen2.5:3b`), Cross-Encoder (`ms-marco-MiniLM-L-6-v2`), Cosine Cutoff, and a proposed **3-stage Uncertainty-Gated Hybrid Cascade**—behind a shared async interface with 20 automated `pytest` tests and GitHub Actions CI.
2. **Designed a 2,060-chunk hard-distractor corpus (`1,030` HotpotQA + `1,030` Legal Contracts) and a 120-query 4-category evaluation benchmark** (`vocab_mismatch`, `multi_hop`, `ambiguous`, `unanswerable`; 80/20 held-out test/dev split) with 95% bootstrap confidence intervals and Holm–Bonferroni multiple-testing correction.
3. **Achieved 81.25% overall correctness (`95% CI [72.9%, 88.5%]`) and 0.913 Abstention F1 on unanswerable queries** using the Hybrid Cascade grader—outperforming raw cosine thresholding (`60.4%` correctness, `0.154` Abstention F1) and a standalone 3B LLM judge (`49.0%` correctness) while requiring only **0.24 LLM grading calls/query** (`23.6×` fewer than Strategy A's `5.66` calls/query).
4. **Conducted a 5-part controlled ablation study on the self-correction loop**, keeping BM25 + dense FAISS Reciprocal Rank Fusion with Cross-Encoder reranking (`+8.3%` multi-hop correctness, `58.3%` $\rightarrow$ `66.7%`), cross-attempt chunk pooling (`-41%` LLM strategy latency, `29.4s` $\rightarrow$ `17.3s`), and a post-generation faithfulness gate (`+9.0%` live Ollama faithfulness, `0.853` $\rightarrow$ `0.943`), while honestly reverting LLM query rewriting and margin-based retry triggers that degraded latency/accuracy.
5. **Reduced Cross-Encoder end-to-end pipeline latency by 14.4% (`406.4 ms` $\rightarrow$ `347.7 ms`)** via batched PyTorch forward passes, atomic crash-safe JSON caching, structured Python logging, and environment-driven configuration packaged in `docker-compose.yml`.

---

## 10 Likely Technical Interview Questions & Honest Answers

1. **Why did your 3B LLM Judge (`qwen2.5:3b`) score lower overall (`49.0%`) than the tiny Cross-Encoder (`78.1%`)?**
   > *Honest answer*: On dense legal clauses and 2-hop queries, a zero-shot 3B instruction model is overly conservative: it achieved `100%` precision and `100%` abstention recall on unanswerable queries, but rejected `53.3%` of valid legal passages (`46.7%` recall) and failed on `24/24` multi-hop queries. The MS-MARCO Cross-Encoder was specifically trained for query–passage relevance ranking, so it separates relevant passages from distractors far better at `0` LLM calls.

2. **Why did you revert LLM-based query rewriting (Ablation 3a) and the smarter retry trigger (Ablation 3d)?**
   > *Honest answer*: We tested each change independently on the 96 held-out hard queries. LLM rewriting with `qwen2.5:3b` dropped `hybrid_cascade` correctness from `79.2%` to `78.1%`, more than doubled latency (`1.01s` $\rightarrow$ `2.23s`), and tripled LLM calls (`0.25` $\rightarrow$ `0.73`). The margin/2-chunk trigger added 6 extra retries without improving correctness (`79.2%` $\rightarrow$ `78.1%`). Keeping changes that don't beat baseline is bad engineering, so we reverted both and logged the negative results.

3. **How does your Hybrid Cascade Grader work, and why are the thresholds `0.30`, `0.35`, and `0.65`?**
   > *Honest answer*: Stage 1 rejects obvious noise with cosine similarity `< 0.30` in `0 ms`. Stage 2 runs the Cross-Encoder: scores `>= 0.65` are accepted and `<= 0.35` are rejected immediately with `0` LLM calls. Only chunks in the ambiguous uncertainty band `(0.35, 0.65)` escalate to the LLM judge, which computes `0.55 * s_CE + 0.45 * s_LLM`. That resolves >80% of chunks without an LLM while boosting Abstention F1 from `0.864` (Cross-Encoder alone) to `0.913`.

4. **Why did raw cosine similarity collapse on unanswerable queries (`4.17%` abstention recall)?**
   > *Honest answer*: Bi-encoders embed queries and passages independently, so an unanswerable question about "Section 21.4 weekend overtime surcharge" still lands close in vector space to other contract payment/SLA clauses (`cos_sim >= 0.45`). Cross-encoders perform token-by-token cross-attention across `[CLS] q [SEP] c`, letting them detect that the specific clause is missing.

5. **Why did you keep a held-out test split (`96` queries) separate from `dev` (`24` queries)?**
   > *Honest answer*: Tuning thresholds or prompt wording on the same queries you report final numbers on causes data leakage and inflated metrics. We ran live faithfulness gate development on the `24`-query dev split and reported all final ablation comparisons on the `96`-query held-out test split.

6. **How did you fix statistical testing in Stage 1?**
   > *Honest answer*: Previously, `apply_holm_bonferroni()` computed `p_value_holm` but still set `statistically_significant = (p_value < 0.05)` using the unadjusted p-value. Fixing that to `p_value_holm < 0.05` dropped falsely significant pairs from `16/24` to `14/24`, and we added 95% bootstrap confidence intervals to every reported metric.

7. **What was the biggest bug you caught during your own audit of the repo?**
   > *Honest answer*: Default generation used heuristic sentence extraction (`~0.2 ms`) while still returning `gen_llm_calls = 1`, making reports look like an LLM ran in `0.42 ms`. We fixed it so extractive synthesis logs `0` LLM calls, added `USE_LIVE_OLLAMA_GENERATION=true` to measure real `qwen2.5:3b` generation (`3.0–6.9 s/query`), and verified it with a unit test.

8. **Why did BM25 + Dense Hybrid RRF + Cross-Encoder Reranking help multi-hop queries (+8.3%)?**
   > *Honest answer*: Dense embeddings sometimes miss exact section numbers (e.g., `Section 8.3` vs `Section 8.1`) or rare proper nouns (`Bathyscaphe Trieste`). Fusing top-20 FAISS dense hits with top-20 Okapi BM25 lexical hits via Reciprocal Rank Fusion (`1 / (60 + rank)`) and reranking the top-10 candidates surfaced the missing second-hop chunk on Attempt 1.

9. **How does your post-generation faithfulness check work?**
   > *Honest answer*: It computes the fraction of non-stopword content tokens in the generated answer that are grounded in the accepted retrieved chunks. On live Ollama `qwen2.5:3b` outputs, if faithfulness drops below `0.70`, the pipeline regenerates once with strictly grounded extractive synthesis (or abstains if still unsupported), raising faithfulness from `0.853` to `0.943`.

10. **What would you change first before putting this into production?**
    > *Honest answer*: Four things: (1) persist the vector store in Qdrant/pgvector instead of in-memory FAISS, (2) add explicit sub-query decomposition for 2-hop queries, (3) benchmark a stronger 8B–14B judge or NLI DeBERTa model for Stage 3 escalation, and (4) replace token-overlap faithfulness with an NLI entailment verifier.
