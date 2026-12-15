"""
Computes agreement and Cohen's kappa of both the lexical faithfulness proxy
and the Ollama LLM judge against human labels in reports/faithfulness_labeling.csv.

Usage:
  1. Fill the `human_label` column in reports/faithfulness_labeling.csv with
     SUPPORTED / UNSUPPORTED (or 1 / 0).
  2. Run: python backend/app/evaluation/score_faithfulness_human.py
"""
import csv
import json
import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
CSV_PATH = os.path.join(REPO_ROOT, "reports", "faithfulness_labeling.csv")
OUT_PATH = os.path.join(REPO_ROOT, "reports", "raw", "faithfulness_human_agreement.json")


def _parse_label(val: str) -> int:
    s = (val or "").strip().upper()
    if s in ("1", "SUPPORTED", "YES", "TRUE", "FAITHFUL"):
        return 1
    if s in ("0", "UNSUPPORTED", "NO", "FALSE", "UNFAITHFUL", "HALLUCINATED"):
        return 0
    raise ValueError(f"Unrecognized human_label value: {val!r} (use SUPPORTED/UNSUPPORTED or 1/0)")


def _metrics(y_human: list[int], y_pred: list[int]) -> dict:
    n = len(y_human)
    agree = sum(1 for h, p in zip(y_human, y_pred) if h == p)
    p_o = agree / n
    p_h1 = sum(y_human) / n
    p_p1 = sum(y_pred) / n
    p_e = p_h1 * p_p1 + (1 - p_h1) * (1 - p_p1)
    kappa = (p_o - p_e) / (1 - p_e) if (1 - p_e) > 1e-9 else 0.0
    # Positive class = UNSUPPORTED (0) for hallucination detection
    tp = sum(1 for h, p in zip(y_human, y_pred) if h == 0 and p == 0)
    tn = sum(1 for h, p in zip(y_human, y_pred) if h == 1 and p == 1)
    fp = sum(1 for h, p in zip(y_human, y_pred) if h == 1 and p == 0)
    fn = sum(1 for h, p in zip(y_human, y_pred) if h == 0 and p == 1)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "n": n,
        "raw_agreement": round(p_o, 4),
        "raw_agreement_count": f"{agree}/{n}",
        "cohens_kappa": round(kappa, 4),
        "hallucination_precision": round(prec, 4),
        "hallucination_recall": round(rec, 4),
        "hallucination_f1": round(f1, 4),
        "confusion": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def main():
    rows = list(csv.DictReader(open(CSV_PATH, encoding="utf-8")))
    labeled = [r for r in rows if (r.get("human_label") or "").strip()]
    if not labeled:
        print("No rows have a human_label yet. Fill reports/faithfulness_labeling.csv and re-run.")
        return

    y_h = [_parse_label(r["human_label"]) for r in labeled]
    y_lex = [_parse_label(r["lexical_verdict"]) for r in labeled]
    y_jdg = [_parse_label(r["llm_judge_verdict"]) for r in labeled]

    result = {
        "n_labeled": len(labeled),
        "n_total": len(rows),
        "human_supported_rate": round(sum(y_h) / len(y_h), 4),
        "lexical_vs_human": _metrics(y_h, y_lex),
        "llm_judge_vs_human": _metrics(y_h, y_jdg),
    }
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
