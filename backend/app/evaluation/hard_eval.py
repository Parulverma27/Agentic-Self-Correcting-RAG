"""
Stage 2+ Hard Benchmark Evaluator.
Evaluates the Corrective RAG pipeline on the 1,030-chunk/domain hard distractor corpus
and the 120-query hard eval set (96 held-out test queries + 24 dev queries) across:
  - vocab_mismatch
  - multi_hop (requires 2 chunks)
  - ambiguous
  - unanswerable (correct behavior = abstain)

Computes per-category and overall metrics with 95% bootstrap CIs:
  - Answer correctness (Token F1, Containment / Key-fact correctness)
  - Faithfulness to retrieved chunks (grounded content-token support ratio)
  - Abstention Precision / Recall / F1
  - Attempt-1 failure rate & Retry rescue rate
  - Decomposed latencies (retrieval, grading, generation, total) and LLM call count
"""
from datetime import datetime, timezone
import re
from typing import Any, Dict, List, Optional
from app.schemas import StrategyType
from app.data.loader import load_hard_corpora, load_hard_eval_queries
from app.pipeline.crag_pipeline import crag_pipeline
from app.evaluation.metrics import (
    compute_token_f1,
    compute_exact_match,
    compute_bootstrap_ci,
    compute_classification_metrics
)

_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "been",
    "have", "has", "had", "not", "but", "what", "when", "where", "which", "who", "how",
    "does", "did", "can", "may", "shall", "will", "would", "should", "could", "into",
    "under", "over", "after", "before", "between", "through", "during", "about", "than",
    "their", "there", "these", "those", "also", "only", "such", "more", "most", "other",
    "any", "all", "each", "either", "neither", "both", "its", "his", "her", "our", "your"
}

_ABSTENTION_MARKERS = (
    "[fallback response]",
    "cannot be answered",
    "not provided in the context",
    "not mentioned in the context",
    "does not contain",
    "no information",
    "grounded answer withheld",
    "insufficient evidence",
    "not specified in the provided",
    "unable to answer",
)


def is_abstention(answer: str) -> bool:
    low = (answer or "").strip().lower()
    if not low:
        return True
    return any(m in low for m in _ABSTENTION_MARKERS)


def compute_faithfulness(answer: str, used_chunk_texts: List[str]) -> float:
    """
    Measures token-level groundedness of the generated answer against the accepted retrieved chunks.
    Returns 1.0 on explicit abstention (no unsupported claim made), 0.0 if a non-abstention answer
    has no supporting chunks, else the fraction of non-stopword content tokens in `answer` supported
    by `used_chunk_texts`.
    """
    if is_abstention(answer):
        return 1.0
    if not used_chunk_texts:
        return 0.0
    ans_tokens = [
        t for t in re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", answer.lower())
        if t not in _STOPWORDS
    ]
    if not ans_tokens:
        return 1.0
    ctx_tokens = set(re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", " ".join(used_chunk_texts).lower()))
    supported = sum(1 for t in ans_tokens if t in ctx_tokens)
    return round(supported / len(ans_tokens), 4)


def _extract_attempt1_relevant_ids(pipeline_trace: List[Any]) -> List[str]:
    for step in pipeline_trace:
        if step.step == "Grading Phase 1":
            g_res = step.details.get("grading_results", [])
            return [r["chunk_id"] for r in g_res if r.get("is_relevant")]
    return []


def _summarize_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"count": 0}

    ans_recs = [r for r in records if not r["is_unanswerable"]]
    unans_recs = [r for r in records if r["is_unanswerable"]]

    # Answerable quality
    ans_f1s = [r["answer_f1"] for r in ans_recs]
    ans_corrs = [r["answer_correct"] for r in ans_recs]

    # Overall correctness (answer_correct for answerable, abstained for unanswerable)
    overall_corrs = [
        (1.0 if r["abstained"] else 0.0) if r["is_unanswerable"] else r["answer_correct"]
        for r in records
    ]
    faiths = [r["faithfulness"] for r in records]

    # Abstention classification (positive class = unanswerable)
    y_true_abs = [bool(r["is_unanswerable"]) for r in records]
    y_pred_abs = [bool(r["abstained"]) for r in records]
    abs_cls = compute_classification_metrics(y_true_abs, y_pred_abs)

    # Attempt-1 failures & retry rescue (on answerable queries)
    att1_fails = [1.0 if r["attempt1_failed"] else 0.0 for r in ans_recs]
    att1_fail_recs = [r for r in ans_recs if r["attempt1_failed"]]
    rescued_flags = [1.0 if r["retry_rescued"] else 0.0 for r in att1_fail_recs]
    retry_flags = [1.0 if r["retries"] > 0 else 0.0 for r in records]

    tot_lats = [r["total_latency_ms"] for r in records]
    gen_lats = [r["generation_latency_ms"] for r in records]
    grade_lats = [r["grading_latency_ms"] for r in records]
    llm_calls = [float(r["llm_calls"]) for r in records]

    return {
        "count": n,
        "answerable_count": len(ans_recs),
        "unanswerable_count": len(unans_recs),
        "overall_correctness": round(sum(overall_corrs) / n, 4),
        "overall_correctness_ci95": compute_bootstrap_ci(overall_corrs),
        "answer_token_f1": round(sum(ans_f1s) / max(1, len(ans_f1s)), 4) if ans_f1s else None,
        "answer_token_f1_ci95": compute_bootstrap_ci(ans_f1s) if ans_f1s else None,
        "answer_correctness": round(sum(ans_corrs) / max(1, len(ans_corrs)), 4) if ans_corrs else None,
        "answer_correctness_ci95": compute_bootstrap_ci(ans_corrs) if ans_corrs else None,
        "faithfulness": round(sum(faiths) / n, 4),
        "faithfulness_ci95": compute_bootstrap_ci(faiths),
        "abstention_precision": abs_cls["precision"],
        "abstention_recall": abs_cls["recall"],
        "abstention_f1": abs_cls["f1_score"],
        "attempt1_fail_count": len(att1_fail_recs),
        "attempt1_fail_rate": round(sum(att1_fails) / max(1, len(att1_fails)), 4) if ans_recs else None,
        "retry_triggered_count": sum(1 for r in records if r["retries"] > 0),
        "retry_rate": round(sum(retry_flags) / n, 4),
        "retry_rescued_count": sum(1 for r in att1_fail_recs if r["retry_rescued"]),
        "retry_rescue_rate": round(sum(rescued_flags) / max(1, len(rescued_flags)), 4) if att1_fail_recs else 0.0,
        "avg_grading_latency_ms": round(sum(grade_lats) / n, 2),
        "avg_generation_latency_ms": round(sum(gen_lats) / n, 2),
        "avg_total_latency_ms": round(sum(tot_lats) / n, 2),
        "avg_total_latency_ci95": compute_bootstrap_ci(tot_lats, decimals=2),
        "avg_llm_calls": round(sum(llm_calls) / n, 2),
        "avg_llm_calls_ci95": compute_bootstrap_ci(llm_calls, decimals=2),
    }


async def run_hard_benchmark(
    strategies: Optional[List[StrategyType]] = None,
    split: str = "test",
    domains: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Runs the hard 1,030-chunk/domain benchmark on the specified split ('test' = 96 held-out queries,
    'dev' = 24 queries, or None = all 120 queries).
    """
    load_hard_corpora()
    queries = load_hard_eval_queries(split=split)
    if domains:
        queries = [q for q in queries if q["domain"] in domains]
    if strategies is None:
        strategies = ["llm", "cross_encoder", "similarity_threshold", "hybrid_cascade"]

    results_by_strategy: Dict[str, Any] = {}

    for strat in strategies:
        records: List[Dict[str, Any]] = []
        for q in queries:
            resp = await crag_pipeline.execute(
                query=q["query"],
                domain=q["domain"],
                strategy=strat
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
                att1_has_all_req = False
                final_has_all_req = False
                attempt1_failed = False
                retry_rescued = False
                ans_f1 = 0.0
                ans_corr = 0.0

            faith = compute_faithfulness(resp.final_answer, used_texts)
            records.append({
                "query_id": q["query_id"],
                "domain": q["domain"],
                "category": q["category"],
                "split": q["split"],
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
            })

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

    return {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "split": split or "all",
        "total_queries": len(queries),
        "corpus_sizes": {"hotpotqa": 1030, "legal": 1030},
        "strategies": results_by_strategy,
    }
