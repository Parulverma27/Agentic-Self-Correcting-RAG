# Verified Resume Bullet Points & Interview Q&A — RAGLab

> **Integrity Guarantee**: Every number and claim below is directly verified against raw outputs in `reports/raw/` (`stage1_live_ollama.json`, `audit_stage3_significance.json`, `audit_retries_*_test96.json`, `audit_faithfulness_50.json`, `audit_untouched64_eval.json`) and matches the paired statistical significance audit.

---

## Verified Resume Bullet Points (5 Options — Pick 3 to 5)

1. **Built a full-stack Corrective RAG (CRAG) benchmark platform (`FastAPI`, `FAISS`, `PyTorch`, `Sentence-Transformers`, `Ollama`, `React`, `Docker`)** comparing 4 interchangeable relevance-grading strategies—LLM Judge (`qwen2.5:3b`), Cross-Encoder (`ms-marco-MiniLM-L-6-v2`), Cosine Cutoff, and a 3-stage **Hybrid Cascade**—behind a shared async interface with 20 automated `pytest` tests and GitHub Actions CI.
2. **Constructed a 2,060-chunk hard-distractor evaluation corpus (`1,030` HotpotQA + `1,030` Legal Contracts) and an untouched 64-query audit test set** across 4 failure categories (`vocab_mismatch`, `multi_hop`, `ambiguous`, `unanswerable`), applying exact McNemar's tests, paired bootstrap 95% CIs, and Holm–Bonferroni correction.
3. **Demonstrated statistically significant accuracy and abstention gains for Cross-Encoder grading over raw cosine thresholding** on both the 96-query test set (`78.1%` vs. `60.4%`, McNemar `p = 0.0005`) and an untouched 64-query test set (`75.0%` vs. `60.9%`, `p = 0.0225`; Abstention F1 `0.733` vs. `0.111`) at **0 LLM calls/query** and `333 ms` average latency.
4. **Engineered statistically significant latency and cost optimizations via cross-attempt chunk pooling and batched PyTorch Cross-Encoder inference**, cutting standalone LLM-judge latency by **41.0%** (`29.4 s` $\rightarrow$ `17.3 s`, `p < 0.0001`) and LLM calls by **43.7%** (`10.04` $\rightarrow$ `5.66`), and reducing Cross-Encoder end-to-end latency by **14.4%** (`406.4 ms` $\rightarrow$ `347.7 ms`, `p < 0.0001`) with zero accuracy loss.
5. **Audited self-correction and faithfulness assumptions rigorously**, showing via a `max_retries=0` vs. `2` ablation that static query-reformulation retries rescued **`0/8` (`0%`)** failed queries while adding `+71.5–245.0 ms` latency, and validating a lexical faithfulness gate against an independent LLM judge on 50 answers (finding only `54.0%` raw agreement, Cohen's $\kappa = -0.036$, and documenting why NLI verification is required).

---

## 10 Likely Technical Interview Questions & Honest Answers

1. **What was your strongest statistically significant finding?**
   > *Honest answer*: Pretrained Cross-Encoder grading (`ms-marco-MiniLM-L-6-v2`) significantly outperformed raw dense cosine thresholding on both `test96` (`78.1%` vs `60.4%`, McNemar `p = 0.0005`) and an untouched 64-query set (`75.0%` vs `60.9%`, `p = 0.0225`), driven primarily by abstaining on unanswerable queries (`0.733` vs `0.111` Abstention F1 on `untouched64`) with `0` LLM calls.

2. **Did your proposed Hybrid Cascade actually beat the standalone Cross-Encoder?**
   > *Honest answer*: No — not with statistical significance. It was `+3.1%` higher on `test96` (`81.25%` vs `78.12%`, McNemar `p = 0.25`, only `3/0` discordant pairs) and tied at `75.0%` on `untouched64` (`p = 1.00`, `1/1`), while running `4.5×` slower (`1,495 ms` vs `333 ms`). In practice, standalone Cross-Encoder is the stronger cost/latency choice here.

3. **Did the self-correction retry loop actually rescue failed queries?**
   > *Honest answer*: No. Running a `max_retries=0` vs `max_retries=2` ablation showed `0/8` (`0.0%`) retry rescues on both `test96` and `untouched64` for `hybrid_cascade` and `cross_encoder`, while adding `+71.5` to `+245.0 ms` (`p < 0.0001`). On `similarity_threshold`, retries actually hurt Abstention F1 (`0.455 -> 0.111` on `untouched64`). The real value came from single-pass grading and abstention, not static query reformulation.

4. **Why did you audit for data leakage and build a second untouched test set?**
   > *Honest answer*: Our initial Stage 3 ablations (`3a–3d`) were evaluated on the 96-query `test` split to make keep/revert decisions, which creates test-set leakage. We explicitly documented that, froze the pipeline, built a brand-new 64-query test set (`seed=20261209`, zero string overlap), and ran the baseline and final pipeline on it once.

5. **Why was Hybrid BM25 + RRF + Rerank (3c) marked "not significant" even though it was kept in Stage 3?**
   > *Honest answer*: Paired McNemar testing showed only `2/0` discordant improvements on `test96` (`p = 0.50`) and `1/0` on `untouched64` (`p = 1.00`), while adding significant retrieval latency (`+210` to `+473 ms`, `p < 0.001`). Directional improvements on 1–2 queries aren't statistically supported at `N = 64–96`.

6. **What happened when you validated your lexical faithfulness gate against an independent judge?**
   > *Honest answer*: On 50 live `qwen2.5:3b` answers (`41` non-abstentions), the lexical overlap gate (`>= 0.70`) agreed with an independent Ollama faithfulness judge on only `27/50` (`54.0%`, `18/41 = 43.9%` on non-abstentions, Cohen's $\kappa = -0.036$), missing `16/20` judge-flagged hallucinations. That proved lexical overlap is an unreliable faithfulness proxy.

7. **Why did the 3B LLM Judge (`qwen2.5:3b`) perform so poorly (`49.0%` on `test96`)?**
   > *Honest answer*: Zero-shot 3B models are overly conservative on dense legal clauses and multi-hop evidence: `qwen2.5:3b` achieved `100%` precision on Legal gold pairs but rejected `53.3%` of valid passages (`46.7%` recall) and failed on `23/24` hard multi-hop queries.

8. **Which optimizations *were* statistically supported?**
   > *Honest answer*: Cross-attempt chunk pooling (`-41.0%` latency and `-43.7%` LLM calls on `llm`, `-225.2 ms` on `hybrid_cascade`, `p < 0.0001`), batched PyTorch Cross-Encoder inference (`-14.4%` latency, `-58.6 ms`, `p < 0.0001`), and reverting LLM query rewriting (which added `+1,220.8 ms` and `+0.48` LLM calls, `p < 0.0001`, with `p = 1.00` on accuracy).

9. **What measurement bugs did you catch and fix in Stage 1?**
   > *Honest answer*: Two major ones: (1) heuristic extractive synthesis was logging `gen_llm_calls = 1`, making reports look like an LLM ran in `0.2 ms` (real local `qwen2.5:3b` generation takes `3.0–6.9 s/query`), and (2) `apply_holm_bonferroni()` computed `p_value_holm` but still gated significance on unadjusted `p < 0.05` (fixing it dropped significant gold-study pairs from `16/24` to `14/24`).

10. **What are the biggest threats to validity and what would you do next?**
    > *Honest answer*: Four main threats: synthetic template distractors, small sample sizes (`N = 64–96`), a 3B local judge, and a same-author benchmark. Next steps would be evaluating on raw public datasets (CUAD, full HotpotQA), replacing static reformulation with 2-hop sub-query decomposition, and using a pretrained NLI entailment model (`DeBERTa-v3-large-mnli`) for faithfulness verification.
