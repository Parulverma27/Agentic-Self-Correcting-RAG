"""
Final Cleanup Evaluation & Faithfulness Export Script.
1. Tunes SIMILARITY_THRESHOLD on dev24 ONLY (default config: rrf_rerank=False, max_retries=0).
2. Runs the default config (rrf_rerank=False, max_retries=0, pooling=True, faith=True)
   ONCE on test96 and ONCE on untouched64 for:
     - cross_encoder
     - hybrid_cascade
     - similarity_threshold (default 0.45)
     - similarity_threshold (dev24-tuned tau)
   Computes exact McNemar's test + paired bootstrap 95% CIs on differences.
3. Exports the 50 faithfulness answers from audit_faithfulness_50.json (with exact question,
   retrieved chunks, answer, lexical score, LLM-judge verdict, and empty human_label) to
   reports/faithfulness_labeling.csv.
"""
import asyncio
import csv
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from app.config import settings
from app.data.loader import load_hard_corpora, load_hard_eval_queries
from app.evaluation.audit_eval import compare_record_lists, run_eval_on_queries
from app.graders import get_grader

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RAW_DIR = os.path.join(REPO_ROOT, "reports", "raw")
REPORTS_DIR = os.path.join(REPO_ROOT, "reports")
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


async def tune_similarity_on_dev24() -> Dict[str, Any]:
    dev_queries = load_hard_eval_queries(split="dev")
    orig_tau = settings.SIMILARITY_THRESHOLD
    grid = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    sweep = []
    try:
        for tau in grid:
            settings.SIMILARITY_THRESHOLD = tau
            res = await run_eval_on_queries(
                queries=dev_queries,
                strategies=["similarity_threshold"],
                max_retries=0,
                enable_pooling=True,
                enable_rrf_rerank=False,
                enable_faith_check=True,
                split_label="dev",
            )
            ov = res["strategies"]["similarity_threshold"]["overall"]
            sweep.append({
                "threshold": tau,
                "overall_correctness": ov["overall_correctness"],
                "answer_correctness": ov["answer_correctness"],
                "abstention_precision": ov["abstention_precision"],
                "abstention_recall": ov["abstention_recall"],
                "abstention_f1": ov["abstention_f1"],
            })
    finally:
        settings.SIMILARITY_THRESHOLD = orig_tau

    # Select best threshold on dev24 by overall_correctness, tie-break by abstention_f1
    best = max(sweep, key=lambda r: (r["overall_correctness"], r["abstention_f1"]))
    out = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "split": "dev",
        "n": len(dev_queries),
        "config": {"max_retries": 0, "enable_rrf_rerank": False},
        "best_threshold": best["threshold"],
        "best_dev_metrics": best,
        "sweep": sweep,
    }
    with open(os.path.join(RAW_DIR, "dev24_similarity_threshold_sweep.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


async def run_default_config_eval(tuned_tau: float) -> Dict[str, Any]:
    test96 = load_hard_eval_queries(split="test")
    untouched64 = json.load(open(os.path.join(DATA_DIR, "untouched_eval_queries.json"), encoding="utf-8"))
    sim_grader = get_grader("similarity_threshold")
    orig_tau = sim_grader.threshold

    out: Dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "default_config": {
            "max_retries": 0,
            "enable_pooling": True,
            "enable_rrf_rerank": False,
            "enable_faith_check": True,
            "default_similarity_threshold": orig_tau,
            "dev_tuned_similarity_threshold": tuned_tau,
        },
        "splits": {},
    }

    try:
        for split_name, queries in [("test96", test96), ("untouched64", untouched64)]:
            # 1. Default strategies (with default similarity_threshold=0.45)
            sim_grader.threshold = orig_tau
            res_def = await run_eval_on_queries(
                queries=queries,
                strategies=["cross_encoder", "hybrid_cascade", "similarity_threshold"],
                max_retries=0,
                enable_pooling=True,
                enable_rrf_rerank=False,
                enable_faith_check=True,
                split_label=split_name,
            )

            # 2. Dev-tuned similarity_threshold
            sim_grader.threshold = tuned_tau
            res_tuned = await run_eval_on_queries(
                queries=queries,
                strategies=["similarity_threshold"],
                max_retries=0,
                enable_pooling=True,
                enable_rrf_rerank=False,
                enable_faith_check=True,
                split_label=split_name,
            )

            strats = dict(res_def["strategies"])
            strats["similarity_threshold_tuned"] = res_tuned["strategies"]["similarity_threshold"]

            comparisons = {
                "cross_encoder_vs_sim_default": compare_record_lists(
                    strats["similarity_threshold"]["per_query"],
                    strats["cross_encoder"]["per_query"],
                    f"cross_encoder_vs_sim_default({orig_tau}) [{split_name}]",
                ),
                "cross_encoder_vs_sim_tuned": compare_record_lists(
                    strats["similarity_threshold_tuned"]["per_query"],
                    strats["cross_encoder"]["per_query"],
                    f"cross_encoder_vs_sim_tuned({tuned_tau}) [{split_name}]",
                ),
                "hybrid_cascade_vs_sim_tuned": compare_record_lists(
                    strats["similarity_threshold_tuned"]["per_query"],
                    strats["hybrid_cascade"]["per_query"],
                    f"hybrid_cascade_vs_sim_tuned({tuned_tau}) [{split_name}]",
                ),
                "hybrid_cascade_vs_cross_encoder": compare_record_lists(
                    strats["cross_encoder"]["per_query"],
                    strats["hybrid_cascade"]["per_query"],
                    f"hybrid_cascade_vs_cross_encoder [{split_name}]",
                ),
            }

            out["splits"][split_name] = {
                "n": len(queries),
                "strategies": strats,
                "comparisons": comparisons,
            }
    finally:
        sim_grader.threshold = orig_tau

    with open(os.path.join(RAW_DIR, "final_default_eval_test96_and_untouched64.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    return out


async def export_faithfulness_50_csv() -> str:
    """
    Replays the exact 50-query faithfulness sample using the cached live Ollama responses
    (zero new Ollama generation calls) and joins with audit_faithfulness_50.json verdicts
    to produce reports/faithfulness_labeling.csv with an empty human_label column.
    """
    audit = json.load(open(os.path.join(RAW_DIR, "audit_faithfulness_50.json"), encoding="utf-8"))
    judge_by_qid = {it["query_id"]: it for it in audit["items"]}

    all_q = load_hard_eval_queries(split=None)
    dev_q = [q for q in all_q if q["split"] == "dev"]
    test_q = [q for q in all_q if q["split"] == "test"]
    sample_50 = dev_q + test_q[:26]

    # Exact same pipeline flags as audit_faithfulness_50.json so cache hits 100%
    res = await run_eval_on_queries(
        queries=sample_50,
        strategies=["hybrid_cascade"],
        max_retries=2,
        enable_pooling=True,
        enable_rrf_rerank=True,
        enable_faith_check=False,
        enable_live_ollama=True,
        split_label="faithfulness_50",
        save_answers=True,
    )
    recs = res["strategies"]["hybrid_cascade"]["per_query"]

    csv_path = os.path.join(REPORTS_DIR, "faithfulness_labeling.csv")
    fieldnames = [
        "query_id",
        "domain",
        "category",
        "question",
        "retrieved_chunks",
        "answer",
        "lexical_score",
        "lexical_verdict",
        "llm_judge_verdict",
        "llm_judge_reason",
        "human_label",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in recs:
            j = judge_by_qid[r["query_id"]]
            chunks_str = " ||| ".join(
                f"[{cid}] {txt}" for cid, txt in zip(r["final_used_ids"], r["used_texts"])
            ) if r["used_texts"] else "[NO CHUNKS RETRIEVED / ABSTAINED]"
            writer.writerow({
                "query_id": r["query_id"],
                "domain": r["domain"],
                "category": r["category"],
                "question": r["query"],
                "retrieved_chunks": chunks_str,
                "answer": r["final_answer"],
                "lexical_score": j["lexical_score"],
                "lexical_verdict": "SUPPORTED" if j["lexical_supported"] == 1 else "UNSUPPORTED",
                "llm_judge_verdict": "SUPPORTED" if j["judge_supported"] == 1 else "UNSUPPORTED",
                "llm_judge_reason": j["judge_reason"],
                "human_label": "",
            })
    return csv_path


async def main():
    load_hard_corpora()

    print("=== 1. Tuning similarity_threshold on dev24 ONLY ===")
    dev_res = await tune_similarity_on_dev24()
    for row in dev_res["sweep"]:
        print(
            f"  tau={row['threshold']:.2f} | OverallCorr={row['overall_correctness']:.4f} | "
            f"AnsCorr={row['answer_correctness']:.4f} | AbsF1={row['abstention_f1']:.4f} "
            f"(P={row['abstention_precision']:.4f}, R={row['abstention_recall']:.4f})"
        )
    tuned_tau = dev_res["best_threshold"]
    print(f"--> Selected dev24 best_threshold = {tuned_tau:.2f}\n")

    print("=== 2. Default Config (rrf_rerank=False, max_retries=0) on test96 & untouched64 ===")
    eval_res = await run_default_config_eval(tuned_tau)
    for split_name, sp in eval_res["splits"].items():
        print(f"\n--- {split_name} (N={sp['n']}) ---")
        for sname in ["cross_encoder", "hybrid_cascade", "similarity_threshold", "similarity_threshold_tuned"]:
            ov = sp["strategies"][sname]["overall"]
            mh = sp["strategies"][sname]["by_category"]["multi_hop"]["overall_correctness"]
            print(
                f"  {sname:28s}: Corr={ov['overall_correctness']:.4f} {ov['overall_correctness_ci95']} | "
                f"MH={mh:.4f} | AbsF1={ov['abstention_f1']:.4f} (P={ov['abstention_precision']:.4f}, R={ov['abstention_recall']:.4f}) | "
                f"Lat={ov['avg_total_latency_ms']}ms | LLM={ov['avg_llm_calls']}"
            )
        for cname, cmp_res in sp["comparisons"].items():
            oc = cmp_res["overall_correctness"]
            print(
                f"  McNemar {cname:32s}: {oc['base_mean']:.4f} -> {oc['cand_mean']:.4f} "
                f"(diff={oc['diff']:+.4f}, CI={oc['ci95']}, p={oc['mcnemar_p']:.6f}, b={oc['discordant_improved']}/c={oc['discordant_regressed']})"
            )

    print("\n=== 3. Exporting reports/faithfulness_labeling.csv ===")
    csv_path = await export_faithfulness_50_csv()
    print(f"Exported 50 rows to {csv_path}")


async def update_tuned_similarity_only() -> None:
    load_hard_corpora()
    dev_res = await tune_similarity_on_dev24()
    print("=== 1. REAL dev24 similarity_threshold sweep ===")
    for row in dev_res["sweep"]:
        print(
            f"  tau={row['threshold']:.2f} | OverallCorr={row['overall_correctness']:.4f} | "
            f"AnsCorr={row['answer_correctness']:.4f} | AbsF1={row['abstention_f1']:.4f} "
            f"(P={row['abstention_precision']:.4f}, R={row['abstention_recall']:.4f})"
        )
    best_tau = dev_res["best_threshold"]
    print(f"--> Selected dev24 best_threshold = {best_tau:.2f}\n")

    eval_path = os.path.join(RAW_DIR, "final_default_eval_test96_and_untouched64.json")
    ev = json.load(open(eval_path, encoding="utf-8"))
    ev["default_config"]["dev_tuned_similarity_threshold"] = best_tau
    test96 = load_hard_eval_queries(split="test")
    untouched64 = json.load(open(os.path.join(DATA_DIR, "untouched_eval_queries.json"), encoding="utf-8"))
    orig_tau = settings.SIMILARITY_THRESHOLD
    try:
        settings.SIMILARITY_THRESHOLD = best_tau
        for split_name, qs in [("test96", test96), ("untouched64", untouched64)]:
            r_tuned = await run_eval_on_queries(qs, ["similarity_threshold"], 0, True, False, True, split_label=split_name)
            sp = ev["splits"][split_name]
            sp["strategies"]["similarity_threshold_tuned"] = r_tuned["strategies"]["similarity_threshold"]
            ov = sp["strategies"]["similarity_threshold_tuned"]["overall"]
            mh = sp["strategies"]["similarity_threshold_tuned"]["by_category"]["multi_hop"]["overall_correctness"]
            sp["comparisons"]["cross_encoder_vs_sim_tuned"] = compare_record_lists(
                sp["strategies"]["similarity_threshold_tuned"]["per_query"],
                sp["strategies"]["cross_encoder"]["per_query"],
                f"cross_encoder_vs_sim_tuned({best_tau}) [{split_name}]",
            )
            sp["comparisons"]["hybrid_cascade_vs_sim_tuned"] = compare_record_lists(
                sp["strategies"]["similarity_threshold_tuned"]["per_query"],
                sp["strategies"]["hybrid_cascade"]["per_query"],
                f"hybrid_cascade_vs_sim_tuned({best_tau}) [{split_name}]",
            )
            ce_cmp = sp["comparisons"]["cross_encoder_vs_sim_tuned"]["overall_correctness"]
            hc_cmp = sp["comparisons"]["hybrid_cascade_vs_sim_tuned"]["overall_correctness"]
            print(
                f"[{split_name}] sim_tuned({best_tau:.2f}): Corr={ov['overall_correctness']:.4f} {ov['overall_correctness_ci95']} "
                f"| MH={mh:.4f} | AbsF1={ov['abstention_f1']:.4f} (P={ov['abstention_precision']:.4f}, R={ov['abstention_recall']:.4f})"
            )
            print(
                f"[{split_name}] McNemar CE vs sim_tuned: {ce_cmp['base_mean']:.4f} -> {ce_cmp['cand_mean']:.4f} "
                f"(diff={ce_cmp['diff']:+.4f}, CI={ce_cmp['ci95']}, p={ce_cmp['mcnemar_p']:.6f}, b={ce_cmp['discordant_improved']}/c={ce_cmp['discordant_regressed']})"
            )
            print(
                f"[{split_name}] McNemar HC vs sim_tuned: {hc_cmp['base_mean']:.4f} -> {hc_cmp['cand_mean']:.4f} "
                f"(diff={hc_cmp['diff']:+.4f}, CI={hc_cmp['ci95']}, p={hc_cmp['mcnemar_p']:.6f}, b={hc_cmp['discordant_improved']}/c={hc_cmp['discordant_regressed']})"
            )
    finally:
        settings.SIMILARITY_THRESHOLD = orig_tau

    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(ev, f, indent=2)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "tune_only":
        asyncio.run(update_tuned_similarity_only())
    else:
        asyncio.run(main())
