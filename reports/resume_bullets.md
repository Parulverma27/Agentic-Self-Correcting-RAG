# Verified Resume Bullet Points & Interview Q&A — RAGLab

> **Integrity Guarantee**: Every number and claim below is directly verified against raw outputs in `reports/raw/` (`final_default_eval_test96_and_untouched64.json`, `dev24_similarity_threshold_sweep.json`, `audit_stage3_significance.json`, `audit_retries_*_test96.json`, `audit_faithfulness_50.json`, `audit_untouched64_eval.json`) and matches the paired significance tables. No claim is made that self-correction retries improved accuracy.

---

## Verified Resume Bullet Points (5 Options — Pick 3 to 5)

1. **Built a full-stack Corrective RAG (CRAG) benchmark platform (`FastAPI`, `FAISS`, `PyTorch`, `Sentence-Transformers`, `Ollama`, `React`, `Docker`)** comparing 4 interchangeable relevance-grading strategies—LLM Judge (`qwen2.5:3b`), Cross-Encoder (`ms-marco-MiniLM-L-6-v2`), Cosine Cutoff, and a 3-stage **Hybrid Cascade**—behind a shared async interface with 20 automated `pytest` tests and GitHub Actions CI.
2. **Constructed a 2,060-chunk hard-distractor evaluation corpus (`1,030` HotpotQA + `1,030` Legal Contracts) and an untouched 64-query audit test set** across 4 failure categories (`vocab_mismatch`, `multi_hop`, `ambiguous`, `unanswerable`), applying exact McNemar's tests, paired bootstrap 95% CIs, and Holm–Bonferroni correction.
3. **Demonstrated statistically significant accuracy and abstention gains for Cross-Encoder grading over both default ($\tau=0.45$) and `dev`-tuned ($\tau=0.65$) cosine cutoffs** on `test96` (`75.0%` vs `63.5%`, `p = 0.0127`; vs tuned `53.1%`, `p = 0.0003`) and an untouched 64-query set (`73.4%` vs `62.5%`, `p = 0.0391`; vs tuned `48.4%`, `p = 0.0037`) at **0 LLM calls/query** and **`59.7 ms`** average latency.
4. **Engineered statistically significant latency and cost optimizations via cross-attempt chunk pooling and batched PyTorch Cross-Encoder inference**, cutting standalone LLM-judge latency by **41.0%** (`29.4 s` $\rightarrow$ `17.3 s`, `p < 0.0001`) and LLM calls by **43.7%** (`10.04` $\rightarrow$ `5.66`), and reducing Cross-Encoder end-to-end latency by **14.4%** (`406.4 ms` $\rightarrow$ `347.7 ms`, `p < 0.0001`) with zero accuracy loss.
5. **Conducted an adversarial evaluation audit that caught and corrected three common RAG pitfalls**: (a) disabled static-reformulation retries by default after a `max_retries=0` vs `2` ablation showed **`0/16` (`0%`)** rescued failures and `+71.5–245.0 ms` latency cost, (b) disabled BM25+RRF+rerank by default after paired testing showed no significant accuracy gain (`p >= 0.25`) with `+210–473 ms` latency overhead, and (c) flagged a lexical faithfulness gate as experimental after finding `54.0%` raw agreement ($\kappa = -0.036$) vs an independent LLM judge on 50 answers.

---

## 10 Likely Technical Interview Questions & Honest Answers

1. **What was your strongest statistically significant finding?**
   > *Honest answer*: Single-pass pretrained Cross-Encoder grading (`ms-marco-MiniLM-L-6-v2`) significantly outperformed raw dense cosine thresholding on both `test96` and an untouched 64-query set—even after tuning the cosine cutoff on `dev24` ($\tau=0.65$): `75.0%` vs `53.1%` (`p = 0.0003`) on `test96` and `73.4%` vs `48.4%` (`p = 0.0037`) on `untouched64`, running in `59.7 ms` at `0` LLM calls.

2. **Did tuning the cosine similarity threshold close the gap with the Cross-Encoder?**
   > *Honest answer*: No — it widened it. Tuning $\tau$ on `dev24` selected $\tau = 0.65$, which boosted abstention recall (`91.7–93.8%`) but collapsed multi-hop correctness to `6.25–20.8%`. A scalar bi-encoder similarity cutoff cannot separate hard answerable queries from unanswerable distractors.

3. **Did your proposed Hybrid Cascade beat the standalone Cross-Encoder?**
   > *Honest answer*: Not with statistical significance. On the default config, it was `+3.1%` on `test96` (`78.1%` vs `75.0%`, McNemar `p = 0.25`, `3/0` discordant pairs) and tied at `73.4%` on `untouched64` (`p = 1.00`, `1/1`), while running `13×` slower (`774.7 ms` vs `59.7 ms`). Standalone Cross-Encoder is the stronger production choice here.

4. **Why is `MAX_REFORMULATION_RETRIES=0` the default in a "Corrective RAG" repo?**
   > *Honest answer*: Because our `max_retries=0` vs `2` ablation proved that static query-reformulation retries rescued **`0/16` (`0%`)** failed queries across `test96` and `untouched64` while adding `+71.5` to `+245.0 ms` (`p < 0.0001`). Keeping a non-working loop enabled by default would be dishonest engineering; the real benefit came from single-pass relevance grading and abstention.

5. **Why did you make BM25 + Dense RRF + Cross-Encoder Rerank (3c) default OFF?**
   > *Honest answer*: Paired McNemar testing showed it was inconclusive—no statistically significant accuracy gain (`p = 0.50` / `0.25` on `test96`, `p = 1.00` on `untouched64`)—while imposing a significant latency penalty (`+210` to `+473 ms`, `p <= 0.0002`). Keeping it behind `ENABLE_HYBRID_RRF_RERANK=false` preserves reproducibility without hurting default latency.

6. **Why did you audit for data leakage and build an untouched 64-query test set?**
   > *Honest answer*: Stage 3a–3d keep/revert decisions were originally made on `test96`, causing test-set leakage. We disclosed that explicitly, froze all pipeline choices, built a fresh 64-query test set (`seed=20261209`, zero string overlap), and ran the default config on it once.

7. **Why is your post-generation faithfulness gate marked "experimental, unvalidated"?**
   > *Honest answer*: On 50 live `qwen2.5:3b` answers, the lexical overlap gate (`>= 0.70`) agreed with an independent Ollama faithfulness judge on only `27/50` (`54.0%`, `18/41 = 43.9%` on non-abstentions, Cohen's $\kappa = -0.036$), missing `16/20` judge-flagged hallucinations. We exported all 50 answers to `reports/faithfulness_labeling.csv` for human annotation before making any faithfulness claims.

8. **Which optimizations *were* statistically supported?**
   > *Honest answer*: Cross-attempt chunk pooling (`-41.0%` latency and `-43.7%` LLM calls on `llm`, `-225.2 ms` on `hybrid_cascade`, `p < 0.0001`), batched PyTorch Cross-Encoder inference (`-14.4%` latency, `-58.6 ms`, `p < 0.0001`), and reverting LLM query rewriting (`+1,220.8 ms` and `+0.48` LLM calls with `p = 1.00` on accuracy).

9. **What measurement bugs did you catch and fix in Stage 1?**
   > *Honest answer*: Heuristic extractive synthesis was logging `gen_llm_calls = 1` (masking real `3.0–6.9 s` local Ollama latency), and `apply_holm_bonferroni()` computed `p_value_holm` but still gated significance on unadjusted `p < 0.05` (fixing it dropped significant gold-study pairs from `16/24` to `14/24`).

10. **What are the biggest threats to validity and what would you do next?**
    > *Honest answer*: Synthetic template distractors, small `n` (`64–96`), a 3B local judge, and a same-author benchmark. Next steps: evaluate on raw public datasets (CUAD, full HotpotQA), finish human labeling of `faithfulness_labeling.csv` and test an NLI entailment model (`DeBERTa-v3-large-mnli`), and replace static reformulation with 2-hop sub-query decomposition.
