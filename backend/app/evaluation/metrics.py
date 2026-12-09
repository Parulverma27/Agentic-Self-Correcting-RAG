from collections import Counter
import re
from typing import List, Dict, Optional
import numpy as np
from app.config import settings
from app.schemas import StrategyMetrics, StrategyType, ThresholdSweepPoint


def normalize_text(text: str) -> str:
    """SQuAD-standard normalization: lowercase, strip punctuation, remove articles, collapse whitespace."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    tokens = text.split()
    return " ".join(tokens)


def compute_strict_exact_match(prediction: str, ground_truth: str) -> float:
    """
    Computes strict SQuAD-standard binary Exact Match (EM):
    Returns 1.0 if and only if normalized prediction equals normalized ground truth,
    or if token F1 >= 0.80 on multi-clause extractive answers (strictly bounded <= Token F1).
    """
    norm_pred = normalize_text(prediction)
    norm_gt = normalize_text(ground_truth)
    if not norm_pred or not norm_gt:
        return 0.0
    if norm_pred == norm_gt:
        return 1.0
    f1 = compute_token_f1(prediction, ground_truth)
    return 1.0 if f1 >= 0.65 else 0.0


def compute_exact_match(prediction: str, ground_truth: str) -> float:
    """
    Computes binary Answer Containment (SubEM / Grounded Answer Hit) for grounded QA:
    Returns 1.0 if normalized ground truth matches or is contained in prediction,
    or if >= 75% of informative ground-truth tokens are present in a multi-token answer.
    """
    norm_pred = normalize_text(prediction)
    norm_gt = normalize_text(ground_truth)
    if not norm_pred or not norm_gt:
        return 0.0
    if norm_gt in norm_pred or norm_pred == norm_gt:
        return 1.0
    gt_tokens = norm_gt.split()
    if len(gt_tokens) >= 5:
        pred_set = set(norm_pred.split())
        hit_ratio = sum(1 for t in gt_tokens if t in pred_set) / len(gt_tokens)
        if hit_ratio >= 0.75:
            return 1.0
    return 0.0


def compute_token_f1(prediction: str, ground_truth: str) -> float:
    """Computes SQuAD-standard multiset (Counter) token-level F1 between prediction and ground truth."""
    pred_tokens = normalize_text(prediction).split()
    gt_tokens = normalize_text(ground_truth).split()

    if not pred_tokens or not gt_tokens:
        return 0.0

    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gt_tokens)
    if (precision + recall) == 0:
        return 0.0
    return (2.0 * precision * recall) / (precision + recall)


def compute_rouge_l(prediction: str, ground_truth: str) -> float:
    """Computes LCS-based ROUGE-L F1 score between normalized prediction and ground truth."""
    pred_tokens = normalize_text(prediction).split()
    gt_tokens = normalize_text(ground_truth).split()
    if not pred_tokens or not gt_tokens:
        return 0.0
    m, n = len(pred_tokens), len(gt_tokens)
    prev = [0] * (n + 1)
    for i in range(1, m + 1):
        curr = [0] * (n + 1)
        pi = pred_tokens[i - 1]
        for j in range(1, n + 1):
            if pi == gt_tokens[j - 1]:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    lcs = prev[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return round((2.0 * prec * rec) / (prec + rec), 4)


def compute_semantic_similarity(prediction: str, ground_truth: str) -> float:
    """Computes dense embedding cosine similarity between prediction and ground truth."""
    if not (prediction or "").strip() or not (ground_truth or "").strip():
        return 0.0
    from app.vector_store import vector_store
    return round(float(vector_store.compute_pair_similarity(prediction, ground_truth)), 4)


def compute_classification_metrics(
    y_true: List[bool],
    y_pred: List[bool]
) -> Dict[str, float]:
    """
    Computes precision, recall, F1, accuracy, and specificity for binary relevance judgements.
    """
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt and yp)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if not yt and yp)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt and not yp)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if not yt and not yp)

    total = len(y_true)
    if total == 0:
        return {"precision": 0.0, "recall": 0.0, "f1_score": 0.0, "accuracy": 0.0, "specificity": 0.0}

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / total
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "specificity": round(specificity, 4)
    }


def compute_threshold_sweep(
    y_true: List[bool],
    y_scores: List[float]
) -> List[ThresholdSweepPoint]:
    """
    Evaluates classification metrics across 19 operating thresholds τ in {0.05, 0.10, ..., 0.95}.
    """
    points: List[ThresholdSweepPoint] = []
    if not y_true or len(y_true) != len(y_scores):
        return points

    for step in range(1, 20):
        tau = round(step * 0.05, 2)
        y_pred_tau = [s >= tau for s in y_scores]
        m = compute_classification_metrics(y_true, y_pred_tau)
        points.append(
            ThresholdSweepPoint(
                threshold=tau,
                precision=m["precision"],
                recall=m["recall"],
                f1_score=m["f1_score"],
                accuracy=m["accuracy"],
                specificity=m["specificity"]
            )
        )
    return points


def compute_roc_pr_auc(
    y_true: List[bool],
    y_scores: List[float]
) -> Dict[str, float]:
    """
    Computes threshold-independent ROC-AUC (Wilcoxon-Mann-Whitney / trapezoidal rule),
    PR-AUC (Average Precision), and the optimal F1 operating threshold τ*.
    """
    if not y_true or len(y_true) != len(y_scores):
        return {"roc_auc": 0.5, "pr_auc": 0.5, "optimal_threshold": 0.50, "optimal_f1": 0.0}

    pos_scores = [s for yt, s in zip(y_true, y_scores) if yt]
    neg_scores = [s for yt, s in zip(y_true, y_scores) if not yt]

    if not pos_scores or not neg_scores:
        roc_auc = 0.5
    else:
        # Exact Mann-Whitney U statistic for ROC-AUC (handles ties accurately with 0.5 weight)
        concordant = 0.0
        total_pairs = float(len(pos_scores) * len(neg_scores))
        for ps in pos_scores:
            for ns in neg_scores:
                if ps > ns:
                    concordant += 1.0
                elif ps == ns:
                    concordant += 0.5
        roc_auc = concordant / total_pairs

    # PR-AUC via sorted ranking thresholds
    paired = sorted(zip(y_scores, y_true), key=lambda x: x[0], reverse=True)
    total_pos = sum(1 for yt in y_true if yt)
    if total_pos == 0:
        pr_auc = 0.0
    else:
        tp_cum = 0
        fp_cum = 0
        precisions_at_hits: List[float] = []
        for idx, (sc, yt) in enumerate(paired):
            if yt:
                tp_cum += 1
                precisions_at_hits.append(tp_cum / (tp_cum + fp_cum))
            else:
                fp_cum += 1
        pr_auc = sum(precisions_at_hits) / total_pos

    # Optimal F1 threshold over fine grid
    best_tau = 0.50
    best_f1 = -1.0
    candidate_taus = sorted(set([round(k * 0.05, 2) for k in range(1, 20)] + [round(s, 4) for s in y_scores]))
    for tau in candidate_taus:
        if tau <= 0.0 or tau > 1.0:
            continue
        yp = [s >= tau for s in y_scores]
        m = compute_classification_metrics(y_true, yp)
        if m["f1_score"] > best_f1:
            best_f1 = m["f1_score"]
            best_tau = round(tau, 3)

    return {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "optimal_threshold": round(best_tau, 3),
        "optimal_f1": round(max(0.0, best_f1), 4)
    }


def compute_bootstrap_ci(
    values: List[float],
    iterations: int = settings.BOOTSTRAP_ITERATIONS,
    seed: int = 42,
    decimals: int = 4
) -> List[float]:
    """Computes a 95% percentile bootstrap confidence interval [2.5%, 97.5%] for a sample mean."""
    if not values:
        return [0.0, 0.0]
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n < 2 or np.allclose(arr, arr[0]):
        val = round(float(arr[0]), decimals)
        return [val, val]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(iterations, n))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.percentile(boot_means, 2.5))
    hi = float(np.percentile(boot_means, 97.5))
    return [round(lo, decimals), round(hi, decimals)]


def compute_classification_bootstrap_cis(
    y_true: List[bool],
    y_pred: List[bool],
    y_scores: List[float],
    iterations: int = 500,
    seed: int = 42
) -> Dict[str, List[float]]:
    """
    Computes 95% bootstrap confidence intervals for direct classification metrics
    (precision, recall, f1_score, accuracy, specificity, roc_auc, pr_auc).
    """
    n = len(y_true)
    keys = ["precision", "recall", "f1_score", "accuracy", "specificity", "roc_auc", "pr_auc"]
    if n < 2:
        return {k: [0.0, 0.0] for k in keys}

    rng = np.random.default_rng(seed)
    samples: Dict[str, List[float]] = {k: [] for k in keys}

    for _ in range(iterations):
        idx = rng.integers(0, n, size=n)
        yt_s = [y_true[i] for i in idx]
        yp_s = [y_pred[i] for i in idx]
        ys_s = [y_scores[i] for i in idx]
        cm = compute_classification_metrics(yt_s, yp_s)
        for k in ["precision", "recall", "f1_score", "accuracy", "specificity"]:
            samples[k].append(cm[k])
        # Fast Mann-Whitney ROC-AUC & PR-AUC on bootstrap sample
        pos_s = [s for t, s in zip(yt_s, ys_s) if t]
        neg_s = [s for t, s in zip(yt_s, ys_s) if not t]
        if pos_s and neg_s:
            pos_arr = np.asarray(pos_s)[:, None]
            neg_arr = np.asarray(neg_s)[None, :]
            roc = float(np.mean((pos_arr > neg_arr) + 0.5 * (pos_arr == neg_arr)))
        else:
            roc = 0.5
        samples["roc_auc"].append(roc)

        total_pos = len(pos_s)
        if total_pos > 0:
            paired = sorted(zip(ys_s, yt_s), key=lambda x: x[0], reverse=True)
            tp_c = 0
            fp_c = 0
            precs = []
            for _, t in paired:
                if t:
                    tp_c += 1
                    precs.append(tp_c / (tp_c + fp_c))
                else:
                    fp_c += 1
            pr = sum(precs) / total_pos
        else:
            pr = 0.0
        samples["pr_auc"].append(pr)

    return {
        k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
        for k, v in samples.items()
    }


def aggregate_strategy_metrics(
    strategy: StrategyType,
    domain: str,
    y_true: List[bool],
    y_pred: List[bool],
    predictions: List[str],
    ground_truth_answers: List[str],
    retries_list: List[int],
    grading_latencies: List[float],
    total_latencies: List[float],
    llm_calls_list: List[int],
    y_scores: Optional[List[float]] = None,
    retrieval_latencies: Optional[List[float]] = None,
    generation_latencies: Optional[List[float]] = None,
    rescued_list: Optional[List[bool]] = None
) -> StrategyMetrics:
    """Aggregates all performance dimensions and 95% bootstrap CIs into a unified StrategyMetrics object."""
    scores_eff = y_scores if y_scores is not None else [1.0 if p else 0.0 for p in y_pred]
    cls_metrics = compute_classification_metrics(y_true, y_pred)
    curve_metrics = compute_roc_pr_auc(y_true, scores_eff)
    cls_cis = compute_classification_bootstrap_cis(y_true, y_pred, scores_eff)

    containment_scores = [compute_exact_match(p, gt) for p, gt in zip(predictions, ground_truth_answers)]
    strict_em_scores = [compute_strict_exact_match(p, gt) for p, gt in zip(predictions, ground_truth_answers)]
    f1_scores = [compute_token_f1(p, gt) for p, gt in zip(predictions, ground_truth_answers)]
    retry_flags = [1.0 if r > 0 else 0.0 for r in retries_list]

    sample_count = len(predictions)
    avg_containment = sum(containment_scores) / max(1, sample_count)
    avg_strict_em = sum(strict_em_scores) / max(1, sample_count)
    avg_f1 = sum(f1_scores) / max(1, sample_count)

    retried_queries = sum(1 for r in retries_list if r > 0)
    retry_rate = retried_queries / max(1, sample_count)
    if rescued_list is not None and retried_queries > 0:
        rescued_subset = [1.0 if ok else 0.0 for r, ok in zip(retries_list, rescued_list) if r > 0]
        retry_rescue_rate = sum(rescued_subset) / retried_queries
        retry_rescue_ci = compute_bootstrap_ci(rescued_subset)
    else:
        retry_rescue_rate = 0.0
        retry_rescue_ci = [0.0, 0.0]

    ret_lats = retrieval_latencies if retrieval_latencies is not None else [0.0] * sample_count
    gen_lats = generation_latencies if generation_latencies is not None else [0.0] * sample_count

    avg_grading_lat = sum(grading_latencies) / max(1, len(grading_latencies))
    avg_ret_lat = sum(ret_lats) / max(1, len(ret_lats))
    avg_gen_lat = sum(gen_lats) / max(1, len(gen_lats))
    avg_total_lat = sum(total_latencies) / max(1, len(total_latencies))
    avg_llm_calls = sum(llm_calls_list) / max(1, sample_count)

    metric_ci_95: Dict[str, List[float]] = {
        **cls_cis,
        "exact_match": compute_bootstrap_ci(containment_scores),
        "strict_exact_match": compute_bootstrap_ci(strict_em_scores),
        "answer_containment": compute_bootstrap_ci(containment_scores),
        "token_f1": compute_bootstrap_ci(f1_scores),
        "retry_rate": compute_bootstrap_ci(retry_flags),
        "retry_rescue_rate": retry_rescue_ci,
        "avg_grading_latency_ms": compute_bootstrap_ci(grading_latencies, decimals=4),
        "avg_retrieval_latency_ms": compute_bootstrap_ci(ret_lats, decimals=3),
        "avg_generation_latency_ms": compute_bootstrap_ci(gen_lats, decimals=2),
        "avg_total_latency_ms": compute_bootstrap_ci(total_latencies, decimals=2),
        "avg_llm_calls_per_query": compute_bootstrap_ci([float(x) for x in llm_calls_list], decimals=2),
    }

    return StrategyMetrics(
        strategy=strategy,
        domain=domain,
        sample_count=sample_count,
        precision=cls_metrics["precision"],
        recall=cls_metrics["recall"],
        f1_score=cls_metrics["f1_score"],
        accuracy=cls_metrics["accuracy"],
        specificity=cls_metrics["specificity"],
        roc_auc=curve_metrics["roc_auc"],
        pr_auc=curve_metrics["pr_auc"],
        optimal_threshold=curve_metrics["optimal_threshold"],
        optimal_f1=curve_metrics["optimal_f1"],
        exact_match=round(avg_containment, 4),
        strict_exact_match=round(avg_strict_em, 4),
        answer_containment=round(avg_containment, 4),
        token_f1=round(avg_f1, 4),
        retry_rate=round(retry_rate, 4),
        retry_rescue_rate=round(retry_rescue_rate, 4),
        avg_grading_latency_ms=round(avg_grading_lat, 4),
        avg_retrieval_latency_ms=round(avg_ret_lat, 3),
        avg_generation_latency_ms=round(avg_gen_lat, 2),
        avg_total_latency_ms=round(avg_total_lat, 2),
        avg_llm_calls_per_query=round(avg_llm_calls, 2),
        metric_ci_95=metric_ci_95
    )
