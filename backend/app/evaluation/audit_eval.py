"""
Evaluation Audit Script (Branch: eval-audit).
Performs:
  1. Paired McNemar exact test & paired bootstrap 95% CIs on differences for all Stage 3/4 ablations.
  2. Retry-off (max_retries=0) vs Retry-on (max_retries=2) ablation of the final pipeline on test (N=96).
  3. Independent faithfulness validation (Ollama qwen2.5:3b judge vs lexical overlap proxy) on 50 answers.
  4. Single final run of Stage 2 baseline vs Final pipeline (and Final w/ max_retries=0) on the
     untouched 64-query test set (untouched_eval_queries.json).
"""
import asyncio
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from app.config import settings
from app.data.loader import load_hard_corpora, load_hard_eval_queries
from app.evaluation.hard_eval import (
    _extract_attempt1_relevant_ids,
    _summarize_records,
    compute_faithfulness,
    is_abstention,
)
from app.evaluation.metrics import compute_exact_match, compute_token_f1
from app.pipeline.crag_pipeline import CRAGPipeline

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RAW_DIR = os.path.join(REPO_ROOT, "reports", "raw")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def exact_mcnemar(b_improved: int, c_regressed: int) -> float:
    """
    Exact two-sided McNemar test using the binomial distribution on discordant pairs (b, c).
    b_improved: baseline wrong (0), candidate right (1)
    c_regressed: baseline right (1), candidate wrong (0)
    """
    n = b_improved + c_regressed
    if n == 0:
        return 1.0
    k = min(b_improved, c_regressed)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, round(2.0 * tail, 6))


def paired_bootstrap_diff(
    base_vals: List[float],
    cand_vals: List[float],
    n_resamples: int = 10000,
    seed: int = 42,
    decimals: int = 4,
) -> Dict[str, Any]:
    """
    Computes mean difference (cand - base), 95% paired bootstrap CI on the difference,
    and two-sided paired bootstrap p-value.
    """
    assert len(base_vals) == len(cand_vals) and len(base_vals) > 0
    n = len(base_vals)
    diffs = [c - b for b, c in zip(base_vals, cand_vals)]
    obs_diff = sum(diffs) / n

    rng = random.Random(seed)
    boot_means: List[float] = []
    for _ in range(n_resamples):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boot_means.append(s / n)

    boot_means.sort()
    lo = boot_means[int(0.025 * n_resamples)]
    hi = boot_means[int(0.975 * n_resamples)]

    # Two-sided bootstrap p-value against H0: diff = 0
    if obs_diff == 0.0:
        p_boot = 1.0
    else:
        ge = sum(1 for x in boot_means if x >= 0.0) / n_resamples
        le = sum(1 for x in boot_means if x <= 0.0) / n_resamples
        p_boot = min(1.0, 2.0 * min(ge, le))

    return {
        "n": n,
        "base_mean": round(sum(base_vals) / n, decimals),
        "cand_mean": round(sum(cand_vals) / n, decimals),
        "diff": round(obs_diff, decimals),
        "ci95": [round(lo, decimals), round(hi, decimals)],
        "p_value_bootstrap": round(p_boot, 6),
    }


def _overall_corr_vec(records: List[Dict[str, Any]]) -> List[float]:
    return [
        (1.0 if r["abstained"] else 0.0) if r["is_unanswerable"] else float(r["answer_correct"])
        for r in records
    ]


def compare_record_lists(
    base_recs: List[Dict[str, Any]],
    cand_recs: List[Dict[str, Any]],
    label: str,
) -> Dict[str, Any]:
    """Aligns per-query records by query_id and computes McNemar + paired bootstrap diffs."""
    base_map = {r["query_id"]: r for r in base_recs}
    cand_map = {r["query_id"]: r for r in cand_recs}
    common_ids = [r["query_id"] for r in base_recs if r["query_id"] in cand_map]
    b_aligned = [base_map[qid] for qid in common_ids]
    c_aligned = [cand_map[qid] for qid in common_ids]

    b_corr = _overall_corr_vec(b_aligned)
    c_corr = _overall_corr_vec(c_aligned)
    b_imp = sum(1 for b, c in zip(b_corr, c_corr) if b < 0.5 and c >= 0.5)
    c_reg = sum(1 for b, c in zip(b_corr, c_corr) if b >= 0.5 and c < 0.5)

    # Multi-hop subset
    mh_b = [r for r in b_aligned if r["category"] == "multi_hop"]
    mh_c = [r for r in c_aligned if r["category"] == "multi_hop"]
    mh_b_corr = _overall_corr_vec(mh_b)
    mh_c_corr = _overall_corr_vec(mh_c)
    mh_imp = sum(1 for b, c in zip(mh_b_corr, mh_c_corr) if b < 0.5 and c >= 0.5)
    mh_reg = sum(1 for b, c in zip(mh_b_corr, mh_c_corr) if b >= 0.5 and c < 0.5)

    # Answerable token F1
    ans_b = [float(r["answer_f1"]) for r in b_aligned if not r["is_unanswerable"]]
    ans_c = [float(r["answer_f1"]) for r in c_aligned if not r["is_unanswerable"]]

    out: Dict[str, Any] = {
        "label": label,
        "n": len(common_ids),
        "overall_correctness": {
            **paired_bootstrap_diff(b_corr, c_corr, decimals=4),
            "discordant_improved": b_imp,
            "discordant_regressed": c_reg,
            "mcnemar_p": exact_mcnemar(b_imp, c_reg),
        },
        "multi_hop_correctness": (
            {
                **paired_bootstrap_diff(mh_b_corr, mh_c_corr, decimals=4),
                "discordant_improved": mh_imp,
                "discordant_regressed": mh_reg,
                "mcnemar_p": exact_mcnemar(mh_imp, mh_reg),
            }
            if mh_b
            else None
        ),
        "answer_token_f1": paired_bootstrap_diff(ans_b, ans_c, decimals=4) if ans_b else None,
        "faithfulness": paired_bootstrap_diff(
            [float(r["faithfulness"]) for r in b_aligned],
            [float(r["faithfulness"]) for r in c_aligned],
            decimals=4,
        ),
        "total_latency_ms": paired_bootstrap_diff(
            [float(r["total_latency_ms"]) for r in b_aligned],
            [float(r["total_latency_ms"]) for r in c_aligned],
            decimals=2,
        ),
        "llm_calls": paired_bootstrap_diff(
            [float(r["llm_calls"]) for r in b_aligned],
            [float(r["llm_calls"]) for r in c_aligned],
            decimals=4,
        ),
    }
    return out


def run_stage3_significance_audit() -> Dict[str, Any]:
    base = json.load(open(os.path.join(RAW_DIR, "stage2_hard_baseline.json"), encoding="utf-8"))
    s3a = json.load(open(os.path.join(RAW_DIR, "stage3a_llm_rewrite.json"), encoding="utf-8"))
    s3b = json.load(open(os.path.join(RAW_DIR, "stage3b_chunk_pooling.json"), encoding="utf-8"))
    s3c = json.load(open(os.path.join(RAW_DIR, "stage3c_hybrid_rrf_rerank.json"), encoding="utf-8"))
    s3d = json.load(open(os.path.join(RAW_DIR, "stage3d_smart_retry.json"), encoding="utf-8"))
    s3bd = json.load(open(os.path.join(RAW_DIR, "stage3bd_pool_plus_smart.json"), encoding="utf-8"))
    s3w = json.load(open(os.path.join(RAW_DIR, "stage3_combined_winners.json"), encoding="utf-8"))
    s4 = json.load(open(os.path.join(RAW_DIR, "stage4_cleanup_eval.json"), encoding="utf-8"))
    s3e_no = json.load(open(os.path.join(RAW_DIR, "stage3e_live_dev_no_faith.json"), encoding="utf-8"))
    s3e_yes = json.load(open(os.path.join(RAW_DIR, "stage3e_live_dev_with_faith.json"), encoding="utf-8"))

    comparisons = [
        ("3a_llm_rewrite_vs_base (hybrid_cascade, test96)", base["strategies"]["hybrid_cascade"]["per_query"], s3a["strategies"]["hybrid_cascade"]["per_query"]),
        ("3b_chunk_pooling_vs_base (hybrid_cascade, test96)", base["strategies"]["hybrid_cascade"]["per_query"], s3b["strategies"]["hybrid_cascade"]["per_query"]),
        ("3b_chunk_pooling_vs_base (cross_encoder, test96)", base["strategies"]["cross_encoder"]["per_query"], s3b["strategies"]["cross_encoder"]["per_query"]),
        ("3c_hybrid_rrf_rerank_vs_base (hybrid_cascade, test96)", base["strategies"]["hybrid_cascade"]["per_query"], s3c["strategies"]["hybrid_cascade"]["per_query"]),
        ("3c_hybrid_rrf_rerank_vs_base (cross_encoder, test96)", base["strategies"]["cross_encoder"]["per_query"], s3c["strategies"]["cross_encoder"]["per_query"]),
        ("3d_smart_retry_vs_base (hybrid_cascade, test96)", base["strategies"]["hybrid_cascade"]["per_query"], s3d["strategies"]["hybrid_cascade"]["per_query"]),
        ("3bd_pool_plus_smart_vs_base (hybrid_cascade, test96)", base["strategies"]["hybrid_cascade"]["per_query"], s3bd["strategies"]["hybrid_cascade"]["per_query"]),
        ("3e_faithfulness_gate_vs_no_faith (hybrid_cascade, dev24_live)", s3e_no["strategies"]["hybrid_cascade"]["per_query"], s3e_yes["strategies"]["hybrid_cascade"]["per_query"]),
        ("stage3_winners_vs_base (hybrid_cascade, test96)", base["strategies"]["hybrid_cascade"]["per_query"], s3w["strategies"]["hybrid_cascade"]["per_query"]),
        ("stage3_winners_vs_base (cross_encoder, test96)", base["strategies"]["cross_encoder"]["per_query"], s3w["strategies"]["cross_encoder"]["per_query"]),
        ("stage3_winners_vs_base (llm, test96)", base["strategies"]["llm"]["per_query"], s3w["strategies"]["llm"]["per_query"]),
        ("stage4_batched_ce_vs_stage3 (cross_encoder, test96)", s3w["strategies"]["cross_encoder"]["per_query"], s4["strategies"]["cross_encoder"]["per_query"]),
        ("stage4_batched_ce_vs_stage3 (hybrid_cascade, test96)", s3w["strategies"]["hybrid_cascade"]["per_query"], s4["strategies"]["hybrid_cascade"]["per_query"]),
    ]

    results = {}
    for name, b_recs, c_recs in comparisons:
        results[name] = compare_record_lists(b_recs, c_recs, name)

    out_path = os.path.join(RAW_DIR, "audit_stage3_significance.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


async def run_eval_on_queries(
    queries: List[Dict[str, Any]],
    strategies: List[str],
    max_retries: int,
    enable_pooling: bool,
    enable_rrf_rerank: bool,
    enable_faith_check: bool,
    enable_live_ollama: bool = False,
    split_label: str = "test",
    save_answers: bool = False,
) -> Dict[str, Any]:
    load_hard_corpora()

    # Temporarily apply config flags (restored in finally)
    orig = (
        settings.ENABLE_CHUNK_POOLING,
        settings.ENABLE_HYBRID_RRF_RERANK,
        settings.ENABLE_FAITHFULNESS_CHECK,
        settings.USE_LIVE_OLLAMA_GENERATION,
        settings.ENABLE_LLM_QUERY_REWRITE,
        settings.ENABLE_SMART_RETRY_TRIGGER,
    )
    settings.ENABLE_CHUNK_POOLING = enable_pooling
    settings.ENABLE_HYBRID_RRF_RERANK = enable_rrf_rerank
    settings.ENABLE_FAITHFULNESS_CHECK = enable_faith_check
    settings.USE_LIVE_OLLAMA_GENERATION = enable_live_ollama
    settings.ENABLE_LLM_QUERY_REWRITE = False
    settings.ENABLE_SMART_RETRY_TRIGGER = False

    pipe = CRAGPipeline(top_k=settings.TOP_K, max_retries=max_retries)
    results_by_strategy: Dict[str, Any] = {}

    try:
        for strat in strategies:
            records: List[Dict[str, Any]] = []
            for q in queries:
                resp = await pipe.execute(
                    query=q["query"],
                    domain=q["domain"],
                    strategy=strat,
                )
                used_ids = [c.chunk_id for c in resp.used_chunks]
                used_texts = [c.text for c in resp.used_chunks]
                req_ids = q["required_chunk_ids"]
                is_unans = bool(q["is_unanswerable"])
                abstained = is_abstention(resp.final_answer)

                att1_rel_ids = _extract_attempt1_relevant_ids(resp.pipeline_trace)
                if not is_unans:
                    att1_has_all_req = all(rid in att1_rel_ids for rid in req_ids)
                    final_has_all_req = all(rid in used_ids for rid in req_ids)
                    attempt1_failed = (len(att1_rel_ids) == 0) or (not att1_has_all_req)
                    retry_rescued = bool(attempt1_failed and resp.reformulation_retries > 0 and final_has_all_req)
                    ans_f1 = 0.0 if abstained else compute_token_f1(resp.final_answer, q["ground_truth_answer"])
                    ans_corr = 0.0 if abstained else compute_exact_match(resp.final_answer, q["ground_truth_answer"])
                else:
                    attempt1_failed = False
                    retry_rescued = False
                    ans_f1 = 0.0
                    ans_corr = 0.0

                faith = compute_faithfulness(resp.final_answer, used_texts)
                rec = {
                    "query_id": q["query_id"],
                    "domain": q["domain"],
                    "category": q["category"],
                    "split": split_label,
                    "is_unanswerable": is_unans,
                    "required_chunk_ids": req_ids,
                    "attempt1_relevant_ids": att1_rel_ids,
                    "final_used_ids": used_ids,
                    "abstained": abstained,
                    "answer_f1": round(ans_f1, 4),
                    "answer_correct": round(ans_corr, 4),
                    "faithfulness": faith,
                    "attempt1_failed": attempt1_failed,
                    "retries": resp.reformulation_retries,
                    "retry_rescued": retry_rescued,
                    "grading_latency_ms": resp.grading_latency_ms,
                    "generation_latency_ms": resp.generation_latency_ms,
                    "total_latency_ms": resp.total_latency_ms,
                    "llm_calls": resp.total_llm_calls,
                }
                if save_answers:
                    rec["query"] = q["query"]
                    rec["final_answer"] = resp.final_answer
                    rec["used_texts"] = used_texts
                records.append(rec)

            by_category = {}
            for cat in ["vocab_mismatch", "multi_hop", "ambiguous", "unanswerable"]:
                cat_recs = [r for r in records if r["category"] == cat]
                if cat_recs:
                    by_category[cat] = _summarize_records(cat_recs)
            by_domain = {}
            for dom in ["hotpotqa", "legal"]:
                dom_recs = [r for r in records if r["domain"] == dom]
                if dom_recs:
                    by_domain[dom] = _summarize_records(dom_recs)

            results_by_strategy[strat] = {
                "overall": _summarize_records(records),
                "by_category": by_category,
                "by_domain": by_domain,
                "per_query": records,
            }
    finally:
        (
            settings.ENABLE_CHUNK_POOLING,
            settings.ENABLE_HYBRID_RRF_RERANK,
            settings.ENABLE_FAITHFULNESS_CHECK,
            settings.USE_LIVE_OLLAMA_GENERATION,
            settings.ENABLE_LLM_QUERY_REWRITE,
            settings.ENABLE_SMART_RETRY_TRIGGER,
        ) = orig

    return {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "split": split_label,
        "total_queries": len(queries),
        "config": {
            "max_retries": max_retries,
            "enable_pooling": enable_pooling,
            "enable_rrf_rerank": enable_rrf_rerank,
            "enable_faith_check": enable_faith_check,
            "enable_live_ollama": enable_live_ollama,
        },
        "strategies": results_by_strategy,
    }


async def run_retry_ablation_test96() -> Dict[str, Any]:
    queries = load_hard_eval_queries(split="test")
    strategies = ["hybrid_cascade", "cross_encoder", "similarity_threshold"]

    res_off = await run_eval_on_queries(
        queries=queries,
        strategies=strategies,
        max_retries=0,
        enable_pooling=True,
        enable_rrf_rerank=True,
        enable_faith_check=True,
        split_label="test",
    )
    with open(os.path.join(RAW_DIR, "audit_retries_off_test96.json"), "w", encoding="utf-8") as f:
        json.dump(res_off, f, indent=2)

    res_on = await run_eval_on_queries(
        queries=queries,
        strategies=strategies,
        max_retries=2,
        enable_pooling=True,
        enable_rrf_rerank=True,
        enable_faith_check=True,
        split_label="test",
    )
    with open(os.path.join(RAW_DIR, "audit_retries_on_test96.json"), "w", encoding="utf-8") as f:
        json.dump(res_on, f, indent=2)

    diffs = {}
    for strat in strategies:
        diffs[strat] = compare_record_lists(
            res_off["strategies"][strat]["per_query"],
            res_on["strategies"][strat]["per_query"],
            f"retries_on_vs_off ({strat}, test96)",
        )
    with open(os.path.join(RAW_DIR, "audit_retries_diff_test96.json"), "w", encoding="utf-8") as f:
        json.dump(diffs, f, indent=2)
    return {"off": res_off, "on": res_on, "diffs": diffs}


def _ollama_judge_faithfulness(query: str, answer: str, chunks: List[str]) -> Tuple[int, str]:
    """
    Independent LLM-as-a-Judge faithfulness verifier via local Ollama (qwen2.5:3b).
    Returns (1 if faithful/supported else 0, raw_reason).
    """
    if is_abstention(answer):
        return 1, "EXPLICIT_ABSTENTION"
    if not chunks:
        return 0, "NO_CONTEXT_CHUNKS"
    ctx = "\n\n".join(f"[Chunk {i+1}]: {c}" for i, c in enumerate(chunks))
    prompt = (
        "You are a strict factual faithfulness auditor. Determine whether EVERY factual claim in the Answer "
        "is directly supported by the provided Context chunks without hallucination or unsupported extrapolation.\n"
        f"Question: {query}\n"
        f"Context:\n{ctx}\n\n"
        f"Answer: {answer}\n\n"
        "Respond with strictly one word on the first line: SUPPORTED or UNSUPPORTED, followed by a brief 1-sentence reason."
    )
    payload = json.dumps({
        "model": settings.OLLAMA_LLM_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": 64},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{settings.OLLAMA_BASE_URL}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45.0) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        text = data.get("response", "").strip()
    first_line = text.splitlines()[0].strip().upper() if text else ""
    if "UNSUPPORTED" in first_line:
        return 0, text
    if "SUPPORTED" in first_line:
        return 1, text
    # Fallback parse
    return (0 if "unsupported" in text.lower() else 1), text


async def run_faithfulness_validation_50() -> Dict[str, Any]:
    """
    Generates 50 live Ollama (qwen2.5:3b) answers on the hard_eval_queries.json
    (24 dev + first 26 test queries, stratified across categories) with the lexical gate OFF
    so we observe both faithful and unfaithful generations, then compares:
      - Lexical faithfulness proxy (threshold >= 0.45, same threshold as Stage 3e gate)
      - Independent Ollama LLM-as-a-Judge faithfulness verifier (SUPPORTED vs UNSUPPORTED)
    Reports exact agreement, Cohen's kappa, precision/recall/F1 of lexical proxy vs judge,
    and confusion matrix.
    """
    all_q = load_hard_eval_queries(split=None)
    # Take 24 dev + 26 test (6-7 per category) = 50 queries
    dev_q = [q for q in all_q if q["split"] == "dev"]
    test_q = [q for q in all_q if q["split"] == "test"]
    sample_50 = dev_q + test_q[:26]
    assert len(sample_50) == 50

    res = await run_eval_on_queries(
        queries=sample_50,
        strategies=["hybrid_cascade"],
        max_retries=2,
        enable_pooling=True,
        enable_rrf_rerank=True,
        enable_faith_check=False,  # capture raw LLM generations before lexical gating
        enable_live_ollama=True,
        split_label="faithfulness_50",
        save_answers=True,
    )
    recs = res["strategies"]["hybrid_cascade"]["per_query"]
    lex_thresh = settings.FAITHFULNESS_MIN_SCORE

    items = []
    tp = tn = fp = fn = 0  # positive = UNFAITHFUL (0) so we test if lexical proxy catches hallucinations
    agree = 0
    for r in recs:
        lex_score = float(r["faithfulness"])
        lex_supported = 1 if (r["abstained"] or lex_score >= lex_thresh) else 0
        judge_supported, judge_reason = _ollama_judge_faithfulness(
            r["query"], r["final_answer"], r["used_texts"]
        )
        if lex_supported == judge_supported:
            agree += 1
        # Positive class = UNSUPPORTED (hallucination detection)
        if judge_supported == 0 and lex_supported == 0:
            tp += 1
        elif judge_supported == 1 and lex_supported == 1:
            tn += 1
        elif judge_supported == 1 and lex_supported == 0:
            fp += 1
        elif judge_supported == 0 and lex_supported == 1:
            fn += 1

        items.append({
            "query_id": r["query_id"],
            "category": r["category"],
            "abstained": r["abstained"],
            "lexical_score": lex_score,
            "lexical_supported": lex_supported,
            "judge_supported": judge_supported,
            "agree": (lex_supported == judge_supported),
            "judge_reason": judge_reason[:240],
        })

    n = len(items)
    p_o = agree / n
    p_lex_1 = sum(x["lexical_supported"] for x in items) / n
    p_jdg_1 = sum(x["judge_supported"] for x in items) / n
    p_e = p_lex_1 * p_jdg_1 + (1 - p_lex_1) * (1 - p_jdg_1)
    kappa = (p_o - p_e) / (1 - p_e) if (1 - p_e) > 1e-9 else 0.0

    # Non-abstention subset (where faithfulness actually matters)
    non_abs = [x for x in items if not x["abstained"]]
    na_n = len(non_abs)
    na_agree = sum(1 for x in non_abs if x["agree"])

    summary = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "n_total": n,
        "n_non_abstention": na_n,
        "lexical_threshold": lex_thresh,
        "judge_model": settings.OLLAMA_LLM_MODEL,
        "raw_agreement": round(p_o, 4),
        "raw_agreement_count": f"{agree}/{n}",
        "non_abstention_agreement": round(na_agree / max(1, na_n), 4),
        "non_abstention_agreement_count": f"{na_agree}/{na_n}",
        "cohens_kappa": round(kappa, 4),
        "lexical_supported_rate": round(p_lex_1, 4),
        "judge_supported_rate": round(p_jdg_1, 4),
        "hallucination_detection_confusion": {
            "tp_both_unsupported": tp,
            "tn_both_supported": tn,
            "fp_lex_flags_judge_ok": fp,
            "fn_lex_misses_judge_unsupported": fn,
        },
        "items": items,
    }
    out_path = os.path.join(RAW_DIR, "audit_faithfulness_50.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


async def run_untouched_final_eval() -> Dict[str, Any]:
    """
    Runs ONCE on the untouched 64-query test set (untouched_eval_queries.json):
      1. Stage 2 Baseline (pooling=False, rrf_rerank=False, faith=False, max_retries=2)
      2. Final Pipeline (pooling=True, rrf_rerank=True, faith=True, max_retries=2)
      3. Final Pipeline w/ Retries Disabled (pooling=True, rrf_rerank=True, faith=True, max_retries=0)
    """
    queries = json.load(open(os.path.join(DATA_DIR, "untouched_eval_queries.json"), encoding="utf-8"))
    strategies = ["hybrid_cascade", "cross_encoder", "similarity_threshold"]

    base = await run_eval_on_queries(
        queries=queries,
        strategies=strategies,
        max_retries=2,
        enable_pooling=False,
        enable_rrf_rerank=False,
        enable_faith_check=False,
        split_label="untouched_test",
    )
    final_on = await run_eval_on_queries(
        queries=queries,
        strategies=strategies,
        max_retries=2,
        enable_pooling=True,
        enable_rrf_rerank=True,
        enable_faith_check=True,
        split_label="untouched_test",
    )
    final_off = await run_eval_on_queries(
        queries=queries,
        strategies=strategies,
        max_retries=0,
        enable_pooling=True,
        enable_rrf_rerank=True,
        enable_faith_check=True,
        split_label="untouched_test",
    )

    diffs_vs_base = {}
    diffs_retries = {}
    for strat in strategies:
        diffs_vs_base[strat] = compare_record_lists(
            base["strategies"][strat]["per_query"],
            final_on["strategies"][strat]["per_query"],
            f"untouched_final_vs_stage2base ({strat}, N=64)",
        )
        diffs_retries[strat] = compare_record_lists(
            final_off["strategies"][strat]["per_query"],
            final_on["strategies"][strat]["per_query"],
            f"untouched_retries_on_vs_off ({strat}, N=64)",
        )

    out = {
        "stage2_baseline": base,
        "final_pipeline": final_on,
        "final_retries_off": final_off,
        "paired_final_vs_baseline": diffs_vs_base,
        "paired_retries_on_vs_off": diffs_retries,
    }
    out_path = os.path.join(RAW_DIR, "audit_untouched64_eval.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "sig"
    if mode == "sig":
        res = run_stage3_significance_audit()
        for k, v in res.items():
            oc = v["overall_correctness"]
            lat = v["total_latency_ms"]
            llm = v["llm_calls"]
            mh = v["multi_hop_correctness"]
            print(
                f"{k}\n"
                f"  OverallCorr: {oc['base_mean']:.4f} -> {oc['cand_mean']:.4f} "
                f"(diff={oc['diff']:+.4f}, CI={oc['ci95']}, McNemar p={oc['mcnemar_p']:.4f}, b={oc['discordant_improved']}/c={oc['discordant_regressed']})\n"
                f"  MultiHop:    {mh['base_mean']:.4f} -> {mh['cand_mean']:.4f} "
                f"(diff={mh['diff']:+.4f}, CI={mh['ci95']}, McNemar p={mh['mcnemar_p']:.4f}, b={mh['discordant_improved']}/c={mh['discordant_regressed']})\n"
                f"  Latency(ms): {lat['base_mean']:.2f} -> {lat['cand_mean']:.2f} "
                f"(diff={lat['diff']:+.2f}, CI={lat['ci95']}, p_boot={lat['p_value_bootstrap']:.4f})\n"
                f"  LLM Calls:   {llm['base_mean']:.4f} -> {llm['cand_mean']:.4f} "
                f"(diff={llm['diff']:+.4f}, CI={llm['ci95']}, p_boot={llm['p_value_bootstrap']:.4f})"
            )
    elif mode == "retry":
        res = asyncio.run(run_retry_ablation_test96())
        for strat, d in res["diffs"].items():
            oc = d["overall_correctness"]
            lat = d["total_latency_ms"]
            on_ov = res["on"]["strategies"][strat]["overall"]
            off_ov = res["off"]["strategies"][strat]["overall"]
            print(
                f"{strat} (test96): OFF={off_ov['overall_correctness']:.4f} -> ON={on_ov['overall_correctness']:.4f} "
                f"(diff={oc['diff']:+.4f}, CI={oc['ci95']}, McNemar p={oc['mcnemar_p']:.4f}, b={oc['discordant_improved']}/c={oc['discordant_regressed']}) | "
                f"AbsF1: {off_ov['abstention_f1']:.4f} -> {on_ov['abstention_f1']:.4f} | "
                f"Att1Fail={on_ov['attempt1_fail_count']}, Retries={on_ov['retry_triggered_count']}, Rescued={on_ov['retry_rescued_count']} ({on_ov['retry_rescue_rate']:.4f}) | "
                f"Lat: {lat['base_mean']:.1f} -> {lat['cand_mean']:.1f} ms (diff={lat['diff']:+.1f}, p={lat['p_value_bootstrap']:.4f})"
            )
    elif mode == "faith":
        res = asyncio.run(run_faithfulness_validation_50())
        print(json.dumps({k: v for k, v in res.items() if k != "items"}, indent=2))
    elif mode == "untouched":
        res = asyncio.run(run_untouched_final_eval())
        for strat in ["hybrid_cascade", "cross_encoder", "similarity_threshold"]:
            b_ov = res["stage2_baseline"]["strategies"][strat]["overall"]
            f_ov = res["final_pipeline"]["strategies"][strat]["overall"]
            r_ov = res["final_retries_off"]["strategies"][strat]["overall"]
            db = res["paired_final_vs_baseline"][strat]
            dr = res["paired_retries_on_vs_off"][strat]
            print(
                f"=== {strat} (UNTOUCHED N=64) ===\n"
                f"  Stage2 Base:  OverallCorr={b_ov['overall_correctness']:.4f} {b_ov['overall_correctness_ci95']}, "
                f"MultiHop={res['stage2_baseline']['strategies'][strat]['by_category']['multi_hop']['overall_correctness']:.4f}, "
                f"AbsF1={b_ov['abstention_f1']:.4f}, Att1Fail={b_ov['attempt1_fail_count']}, Rescued={b_ov['retry_rescued_count']} ({b_ov['retry_rescue_rate']:.4f}), Lat={b_ov['avg_total_latency_ms']}ms\n"
                f"  Final (On):   OverallCorr={f_ov['overall_correctness']:.4f} {f_ov['overall_correctness_ci95']}, "
                f"MultiHop={res['final_pipeline']['strategies'][strat]['by_category']['multi_hop']['overall_correctness']:.4f}, "
                f"AbsF1={f_ov['abstention_f1']:.4f}, Att1Fail={f_ov['attempt1_fail_count']}, Rescued={f_ov['retry_rescued_count']} ({f_ov['retry_rescue_rate']:.4f}), Lat={f_ov['avg_total_latency_ms']}ms\n"
                f"  Final (Off):  OverallCorr={r_ov['overall_correctness']:.4f} {r_ov['overall_correctness_ci95']}, "
                f"AbsF1={r_ov['abstention_f1']:.4f}, Lat={r_ov['avg_total_latency_ms']}ms\n"
                f"  Paired Final vs Base: diff={db['overall_correctness']['diff']:+.4f} CI={db['overall_correctness']['ci95']} McNemar p={db['overall_correctness']['mcnemar_p']:.4f} (b={db['overall_correctness']['discordant_improved']}/c={db['overall_correctness']['discordant_regressed']})\n"
                f"  Paired Retry On vs Off: diff={dr['overall_correctness']['diff']:+.4f} CI={dr['overall_correctness']['ci95']} McNemar p={dr['overall_correctness']['mcnemar_p']:.4f} (b={dr['overall_correctness']['discordant_improved']}/c={dr['overall_correctness']['discordant_regressed']})"
            )
