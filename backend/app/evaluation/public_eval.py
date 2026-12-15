"""
Phase 4: Checkpointed Public Benchmark Evaluation Runner (HotpotQA + ContractNLI).
Supports both local CPU runs (non-LLM baselines: plain_rag, similarity_threshold,
cross_encoder, crag_nli) and Google Colab T4 GPU runs (3B & 7B/8B Ollama judges,
live grounded LLM generation, DeBERTa NLI faithfulness, and 4-way retry ablations).

Key features:
  - Per-strategy atomic JSON checkpointing under `reports/raw/public_runs/` so
    interrupted Colab sessions resume seamlessly without losing progress.
  - Strictly tunes similarity_threshold & crag_nli thresholds on `dev` (`N=120`) ONLY.
  - Computes Token F1, Exact Match, ROUGE-L, Semantic Similarity, NLI Faithfulness,
    Abstention P/R/F1, Attempt-1 failure rate, Retry Rescue Rate, and paired
    McNemar + bootstrap 95% CIs on differences + Holm-Bonferroni correction.

CLI usage examples:
  # 1. Tune thresholds on dev split (N=120)
  python backend/app/evaluation/public_eval.py --mode tune_dev

  # 2. Run fast non-LLM baselines on frozen test split (N=530) locally on CPU
  python backend/app/evaluation/public_eval.py --mode test --strategies plain_rag similarity_threshold cross_encoder crag_nli --max_retries 0

  # 3. Run full Colab T4 GPU matrix with live qwen2.5:7b generation + NLI faithfulness
  python backend/app/evaluation/public_eval.py --mode test --strategies plain_rag similarity_threshold cross_encoder crag_nli llm hybrid_cascade --live_gen --gen_model qwen2.5:7b --judge_model qwen2.5:7b --nli_faith --max_retries 0

  # 4. Run 4-way retry ablation (max_retries=0 vs static vs llm_rewrite vs 2-hop decomposition)
  python backend/app/evaluation/public_eval.py --mode retry_ablation --strategies cross_encoder crag_nli --max_retries 2
"""
import argparse
import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from app.config import settings
from app.data.public_benchmarks import load_public_corpora, load_public_queries
from app.evaluation.audit_eval import compare_record_lists
from app.evaluation.hard_eval import (
    _extract_attempt1_relevant_ids,
    compute_faithfulness,
    is_abstention,
)
from app.evaluation.metrics import (
    compute_bootstrap_ci,
    compute_classification_metrics,
    compute_exact_match,
    compute_rouge_l,
    compute_semantic_similarity,
    compute_token_f1,
)
from app.pipeline.crag_pipeline import CRAGPipeline
from app.utils import atomic_write_json

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT_DIR = os.path.join(REPO_ROOT, "reports", "raw", "public_runs")


def _summarize_public_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"count": 0}

    ans_recs = [r for r in records if not r["is_unanswerable"]]
    unans_recs = [r for r in records if r["is_unanswerable"]]

    overall_corrs = [
        (1.0 if r["abstained"] else 0.0) if r["is_unanswerable"] else float(r["answer_correct"])
        for r in records
    ]
    ans_f1s = [float(r["answer_f1"]) for r in ans_recs]
    ans_rouges = [float(r["rouge_l"]) for r in ans_recs]
    ans_sems = [float(r["semantic_sim"]) for r in ans_recs]
    ans_corrs = [float(r["answer_correct"]) for r in ans_recs]
    faiths = [float(r["faithfulness"]) for r in records]
    nli_faiths = [float(r["nli_faithfulness"]) for r in records if r.get("nli_faithfulness") is not None]

    y_true_abs = [bool(r["is_unanswerable"]) for r in records]
    y_pred_abs = [bool(r["abstained"]) for r in records]
    abs_cls = compute_classification_metrics(y_true_abs, y_pred_abs)

    att1_fail_recs = [r for r in ans_recs if r["attempt1_failed"]]
    rescued = [r for r in att1_fail_recs if r["retry_rescued"]]
    tot_lats = [float(r["total_latency_ms"]) for r in records]
    llm_calls = [float(r["llm_calls"]) for r in records]

    return {
        "count": n,
        "answerable_count": len(ans_recs),
        "unanswerable_count": len(unans_recs),
        "overall_correctness": round(sum(overall_corrs) / n, 4),
        "overall_correctness_ci95": compute_bootstrap_ci(overall_corrs),
        "answer_correctness": round(sum(ans_corrs) / max(1, len(ans_corrs)), 4) if ans_recs else None,
        "answer_token_f1": round(sum(ans_f1s) / max(1, len(ans_f1s)), 4) if ans_recs else None,
        "answer_token_f1_ci95": compute_bootstrap_ci(ans_f1s) if ans_recs else None,
        "rouge_l": round(sum(ans_rouges) / max(1, len(ans_rouges)), 4) if ans_recs else None,
        "semantic_sim": round(sum(ans_sems) / max(1, len(ans_sems)), 4) if ans_recs else None,
        "lexical_faithfulness": round(sum(faiths) / n, 4),
        "nli_faithfulness": round(sum(nli_faiths) / len(nli_faiths), 4) if nli_faiths else None,
        "nli_faithfulness_ci95": compute_bootstrap_ci(nli_faiths) if nli_faiths else None,
        "abstention_precision": abs_cls["precision"],
        "abstention_recall": abs_cls["recall"],
        "abstention_f1": abs_cls["f1_score"],
        "attempt1_fail_count": len(att1_fail_recs),
        "attempt1_fail_rate": round(len(att1_fail_recs) / max(1, len(ans_recs)), 4) if ans_recs else None,
        "retry_triggered_count": sum(1 for r in records if r["retries"] > 0),
        "retry_rescued_count": len(rescued),
        "retry_rescue_rate": round(len(rescued) / max(1, len(att1_fail_recs)), 4) if att1_fail_recs else 0.0,
        "avg_total_latency_ms": round(sum(tot_lats) / n, 2),
        "avg_llm_calls": round(sum(llm_calls) / n, 2),
    }


async def run_strategy_checkpointed(
    queries: List[Dict[str, Any]],
    strategy: str,
    run_tag: str,
    max_retries: int = 0,
    live_gen: bool = False,
    nli_faith: bool = False,
    compute_sem: bool = True,
    checkpoint_every: int = 25,
) -> Dict[str, Any]:
    os.makedirs(OUT_DIR, exist_ok=True)
    ckpt_path = os.path.join(OUT_DIR, f"{run_tag}__{strategy}.json")

    completed_by_id: Dict[str, Dict[str, Any]] = {}
    if os.path.exists(ckpt_path):
        prev = json.load(open(ckpt_path, encoding="utf-8"))
        for r in prev.get("per_query", []):
            completed_by_id[r["query_id"]] = r

    pipe = CRAGPipeline(top_k=settings.TOP_K, max_retries=max_retries)
    records: List[Dict[str, Any]] = []
    new_done = 0

    for idx, q in enumerate(queries):
        qid = q["query_id"]
        if qid in completed_by_id:
            records.append(completed_by_id[qid])
            continue

        resp = await pipe.execute(query=q["query"], domain=q["domain"], strategy=strategy)
        used_ids = [c.chunk_id for c in resp.used_chunks]
        used_texts = [c.text for c in resp.used_chunks]
        req_ids = q["required_chunk_ids"]
        is_unans = bool(q["is_unanswerable"])
        abstained = is_abstention(resp.final_answer)

        att1_rel_ids = _extract_attempt1_relevant_ids(resp.pipeline_trace)
        if not is_unans:
            att1_has_all = all(rid in att1_rel_ids for rid in req_ids)
            final_has_all = all(rid in used_ids for rid in req_ids)
            attempt1_failed = (len(att1_rel_ids) == 0) or (not att1_has_all)
            retry_rescued = bool(attempt1_failed and resp.reformulation_retries > 0 and final_has_all)
            gt = q["ground_truth_answer"]
            ans_f1 = 0.0 if abstained else compute_token_f1(resp.final_answer, gt)
            ans_corr = 0.0 if abstained else compute_exact_match(resp.final_answer, gt)
            rouge_l = 0.0 if abstained else compute_rouge_l(resp.final_answer, gt)
            sem_sim = 0.0 if (abstained or not compute_sem) else compute_semantic_similarity(resp.final_answer, gt)
        else:
            attempt1_failed = False
            retry_rescued = False
            ans_f1 = ans_corr = rouge_l = sem_sim = 0.0

        lex_faith = compute_faithfulness(resp.final_answer, used_texts)
        nli_score: Optional[float] = None
        if nli_faith:
            from app.evaluation.nli_faithfulness import compute_nli_faithfulness
            nli_score, _ = compute_nli_faithfulness(resp.final_answer, used_texts)

        rec = {
            "query_id": qid,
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
            "rouge_l": round(rouge_l, 4),
            "semantic_sim": round(sem_sim, 4),
            "faithfulness": lex_faith,
            "nli_faithfulness": nli_score,
            "attempt1_failed": attempt1_failed,
            "retries": resp.reformulation_retries,
            "retry_rescued": retry_rescued,
            "total_latency_ms": resp.total_latency_ms,
            "llm_calls": resp.total_llm_calls,
        }
        records.append(rec)
        completed_by_id[qid] = rec
        new_done += 1

        if new_done % checkpoint_every == 0:
            atomic_write_json(ckpt_path, {"run_tag": run_tag, "strategy": strategy, "per_query": records})
            print(f"  [{run_tag} | {strategy}] progress: {len(records)}/{len(queries)}", flush=True)

    by_domain = {
        dom: _summarize_public_records([r for r in records if r["domain"] == dom])
        for dom in ("hotpotqa", "legal")
        if any(r["domain"] == dom for r in records)
    }
    result = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "run_tag": run_tag,
        "strategy": strategy,
        "overall": _summarize_public_records(records),
        "by_domain": by_domain,
        "per_query": records,
    }
    atomic_write_json(ckpt_path, result)
    return result


async def tune_thresholds_on_dev(dev_queries: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Tunes similarity_threshold and crag_nli cutoffs strictly on the dev split."""
    orig_sim = settings.SIMILARITY_THRESHOLD
    orig_nli = settings.CRAG_NLI_THRESHOLD
    sim_grid = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    nli_grid = [0.35, 0.45, 0.50, 0.55, 0.60, 0.65]
    sim_sweep, nli_sweep = [], []

    try:
        for tau in sim_grid:
            settings.SIMILARITY_THRESHOLD = tau
            res = await run_strategy_checkpointed(
                dev_queries, "similarity_threshold", f"dev_tune_sim_{int(tau*100)}", max_retries=0, compute_sem=False
            )
            ov = res["overall"]
            sim_sweep.append({"threshold": tau, "overall_correctness": ov["overall_correctness"], "abstention_f1": ov["abstention_f1"]})

        for tau in nli_grid:
            settings.CRAG_NLI_THRESHOLD = tau
            res = await run_strategy_checkpointed(
                dev_queries, "crag_nli", f"dev_tune_nli_{int(tau*100)}", max_retries=0, compute_sem=False
            )
            ov = res["overall"]
            nli_sweep.append({"threshold": tau, "overall_correctness": ov["overall_correctness"], "abstention_f1": ov["abstention_f1"]})
    finally:
        settings.SIMILARITY_THRESHOLD = orig_sim
        settings.CRAG_NLI_THRESHOLD = orig_nli

    best_sim = max(sim_sweep, key=lambda r: (r["overall_correctness"], r["abstention_f1"]))
    best_nli = max(nli_sweep, key=lambda r: (r["overall_correctness"], r["abstention_f1"]))
    summary = {
        "dev_n": len(dev_queries),
        "best_similarity_threshold": best_sim["threshold"],
        "best_crag_nli_threshold": best_nli["threshold"],
        "sim_sweep": sim_sweep,
        "nli_sweep": nli_sweep,
    }
    atomic_write_json(os.path.join(OUT_DIR, "dev_threshold_tuning.json"), summary)
    return summary


async def main_async(args):
    load_public_corpora()
    settings.USE_LIVE_OLLAMA_GENERATION = args.live_gen
    settings.OLLAMA_GEN_MODEL = args.gen_model
    settings.OLLAMA_LLM_MODEL = args.judge_model
    settings.LLM_GRADER_FEW_SHOT = args.few_shot
    settings.ENABLE_HYBRID_RRF_RERANK = args.rrf_rerank
    settings.ENABLE_LLM_QUERY_REWRITE = args.llm_rewrite
    settings.ENABLE_SUBQUERY_DECOMPOSITION = args.subquery_decomp
    if args.nli_faith:
        settings.FAITHFULNESS_METHOD = "nli"
    if args.sim_tau is not None:
        settings.SIMILARITY_THRESHOLD = args.sim_tau
    if args.nli_tau is not None:
        settings.CRAG_NLI_THRESHOLD = args.nli_tau

    if args.mode == "tune_dev":
        dev_q = load_public_queries(split="dev")
        if args.limit:
            dev_q = dev_q[: args.limit]
        res = await tune_thresholds_on_dev(dev_q)
        print(json.dumps(res, indent=2))
        return

    queries = load_public_queries(split=args.split)
    if args.limit:
        queries = queries[: args.limit]

    results = {}
    for strat in args.strategies:
        print(f"=== Running {strat} on public {args.split} (N={len(queries)}, tag={args.tag}) ===", flush=True)
        res = await run_strategy_checkpointed(
            queries=queries,
            strategy=strat,
            run_tag=args.tag,
            max_retries=args.max_retries,
            live_gen=args.live_gen,
            nli_faith=args.nli_faith,
        )
        results[strat] = res
        ov = res["overall"]
        print(
            f"  DONE {strat:20s} | Corr={ov['overall_correctness']:.4f} {ov['overall_correctness_ci95']} | "
            f"F1={ov['answer_token_f1']} | ROUGE-L={ov['rouge_l']} | AbsF1={ov['abstention_f1']:.4f} | "
            f"Rescued={ov['retry_rescued_count']}/{ov['attempt1_fail_count']} | Lat={ov['avg_total_latency_ms']}ms | LLM={ov['avg_llm_calls']}",
            flush=True,
        )

    # Paired McNemar comparisons against plain_rag & similarity_threshold if present
    comparisons = {}
    for base_s in ("plain_rag", "similarity_threshold"):
        if base_s in results:
            for cand_s in results:
                if cand_s != base_s:
                    comparisons[f"{cand_s}_vs_{base_s}"] = compare_record_lists(
                        results[base_s]["per_query"],
                        results[cand_s]["per_query"],
                        f"{cand_s}_vs_{base_s} ({args.tag})",
                    )
    summary_path = os.path.join(OUT_DIR, f"{args.tag}__summary.json")
    atomic_write_json(
        summary_path,
        {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "tag": args.tag,
            "split": args.split,
            "n": len(queries),
            "strategies_overall": {s: r["overall"] for s, r in results.items()},
            "strategies_by_domain": {s: r["by_domain"] for s, r in results.items()},
            "paired_comparisons": comparisons,
        },
    )
    print(f"Saved summary to {summary_path}")


def parse_args():
    p = argparse.ArgumentParser(description="RAGLab Public Benchmark Runner (HotpotQA + ContractNLI)")
    p.add_argument("--mode", choices=["tune_dev", "eval"], default="eval")
    p.add_argument("--split", choices=["dev", "test"], default="test")
    p.add_argument("--tag", default="public_default")
    p.add_argument("--strategies", nargs="+", default=["plain_rag", "similarity_threshold", "cross_encoder", "crag_nli"])
    p.add_argument("--max_retries", type=int, default=0)
    p.add_argument("--live_gen", action="store_true")
    p.add_argument("--gen_model", default=settings.OLLAMA_GEN_MODEL)
    p.add_argument("--judge_model", default=settings.OLLAMA_LLM_MODEL)
    p.add_argument("--few_shot", action="store_true")
    p.add_argument("--rrf_rerank", action="store_true")
    p.add_argument("--llm_rewrite", action="store_true")
    p.add_argument("--subquery_decomp", action="store_true")
    p.add_argument("--nli_faith", action="store_true")
    p.add_argument("--sim_tau", type=float, default=None)
    p.add_argument("--nli_tau", type=float, default=None)
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
