import pytest
from app.data.loader import load_initial_corpora, load_gold_benchmark
from app.vector_store import vector_store
from app.evaluation.metrics import (
    compute_exact_match,
    compute_token_f1,
    compute_classification_metrics,
    compute_roc_pr_auc,
    compute_threshold_sweep,
    compute_bootstrap_ci
)
from app.evaluation.statistical_test import perform_paired_ttest, apply_holm_bonferroni
from app.evaluation.evaluator import evaluation_engine
from app.pipeline.generation import generator
from app.schemas import StatisticalComparison, DocumentChunk


@pytest.fixture(autouse=True)
def setup_vector_store():
    load_initial_corpora()


def test_metrics_computations():
    # Exact match test
    assert compute_exact_match("Bletchley Park", "bletchley park") == 1.0
    assert compute_exact_match("Bletchley Park in England", "Bletchley Park") == 1.0
    assert compute_exact_match("London", "Bletchley Park") == 0.0

    # Token F1 test
    f1 = compute_token_f1("Emperor Vespasian in AD 72", "Vespasian AD 72")
    assert f1 > 0.60

    # Classification metrics test
    y_true = [True, True, False, False]
    y_pred = [True, False, False, True]
    cls_m = compute_classification_metrics(y_true, y_pred)
    assert cls_m["accuracy"] == 0.50
    assert cls_m["precision"] == 0.50
    assert cls_m["recall"] == 0.50


def test_paired_ttest_and_bootstrap():
    vals_a = [0.85, 0.90, 0.88, 0.92, 0.87, 0.91, 0.89, 0.86]
    vals_b = [0.55, 0.60, 0.58, 0.62, 0.57, 0.59, 0.56, 0.54]
    res = perform_paired_ttest("llm", "similarity_threshold", "Answer F1", vals_a, vals_b)
    assert res.statistically_significant is True
    assert res.p_value < 0.01
    assert res.bootstrap_p_value is not None and res.bootstrap_p_value < 0.05
    assert res.cohens_d is not None and res.cohens_d > 1.0
    assert res.difference > 0

    adjusted = apply_holm_bonferroni([res])
    assert adjusted[0].p_value_holm == res.p_value


def test_gold_benchmark_size_and_no_label_leakage():
    items = load_gold_benchmark()
    assert len(items) >= 100
    sims = [vector_store.compute_pair_similarity(it.query, it.chunk_text) for it in items[:10]]
    # Verify similarity scores come from real embeddings, not hardcoded 0.62 / 0.35 constants
    assert len(set(round(s, 4) for s in sims)) >= 5


@pytest.mark.asyncio
async def test_full_evaluation_study():
    # Run on 1 domain x 2 fast local strategies
    report = await evaluation_engine.run_full_study(
        domains=["hotpotqa"],
        strategies=["cross_encoder", "similarity_threshold"]
    )
    assert len(report.matrix) == 2
    assert len(report.statistical_significance) > 0
    assert report.summary_findings != ""
    for m in report.matrix:
        assert "f1_score" in m.metric_ci_95
        assert "token_f1" in m.metric_ci_95
        assert len(m.metric_ci_95["token_f1"]) == 2
        assert m.metric_ci_95["token_f1"][0] <= m.metric_ci_95["token_f1"][1]


def test_holm_bonferroni_uses_adjusted_p_value():
    # Two tests: first has raw p=0.03 (p_holm = 0.06 >= 0.05 -> NOT significant),
    # second has raw p=0.04 (p_holm = max(0.06, 0.04) = 0.06 >= 0.05 -> NOT significant).
    c1 = StatisticalComparison(
        strategy_a="llm", strategy_b="cross_encoder", metric_name="F1 (hp)",
        mean_a=0.5, mean_b=0.6, difference=-0.1, t_statistic=-2.2,
        p_value=0.03, p_value_holm=0.03, statistically_significant=True,
        confidence_interval_95=[-0.2, -0.01], interpretation="raw sig"
    )
    c2 = StatisticalComparison(
        strategy_a="llm", strategy_b="similarity_threshold", metric_name="F1 (leg)",
        mean_a=0.5, mean_b=0.58, difference=-0.08, t_statistic=-2.1,
        p_value=0.04, p_value_holm=0.04, statistically_significant=True,
        confidence_interval_95=[-0.15, -0.01], interpretation="raw sig"
    )
    adjusted = apply_holm_bonferroni([c1, c2], alpha=0.05)
    assert adjusted[0].p_value_holm == 0.06
    assert adjusted[0].statistically_significant is False
    assert adjusted[1].p_value_holm == 0.06
    assert adjusted[1].statistically_significant is False
    assert "p_holm=0.06000" in adjusted[0].interpretation

    # Now include a strongly significant test p=0.005 (p_holm = 0.01 < 0.05 -> significant)
    c3 = StatisticalComparison(
        strategy_a="cross_encoder", strategy_b="similarity_threshold", metric_name="F1 (leg)",
        mean_a=0.6, mean_b=0.45, difference=0.15, t_statistic=3.5,
        p_value=0.005, p_value_holm=0.005, statistically_significant=True,
        confidence_interval_95=[0.06, 0.24], interpretation="raw sig"
    )
    adjusted2 = apply_holm_bonferroni([c3, c2], alpha=0.05)
    assert adjusted2[0].p_value_holm == 0.01
    assert adjusted2[0].statistically_significant is True
    assert adjusted2[1].p_value_holm == 0.04
    assert adjusted2[1].statistically_significant is True


def test_roc_pr_auc_and_threshold_sweep():
    y_true = [True, True, True, False, False, False]
    perfect_scores = [0.95, 0.88, 0.72, 0.30, 0.20, 0.10]
    curves = compute_roc_pr_auc(y_true, perfect_scores)
    assert curves["roc_auc"] == 1.0
    assert curves["pr_auc"] == 1.0
    assert curves["optimal_f1"] == 1.0

    sweep = compute_threshold_sweep(y_true, perfect_scores)
    assert len(sweep) == 19
    assert sweep[0].threshold == 0.05
    assert sweep[-1].threshold == 0.95
    mid = next(p for p in sweep if p.threshold == 0.50)
    assert mid.f1_score == 1.0 and mid.precision == 1.0 and mid.recall == 1.0

    ci = compute_bootstrap_ci([0.2, 0.4, 0.6, 0.8, 1.0])
    assert len(ci) == 2 and ci[0] < ci[1]


@pytest.mark.asyncio
async def test_extractive_generation_counts_zero_llm_calls():
    chunk = DocumentChunk(
        chunk_id="c1", domain="hotpotqa",
        text="The Roman Colosseum was commissioned by Emperor Vespasian in AD 72."
    )
    ans, calls, lat = await generator.generate_answer_timed(
        query="Who commissioned the Roman Colosseum?",
        relevant_chunks=[chunk],
        domain="hotpotqa",
        use_live_ollama=False
    )
    assert "Vespasian" in ans
    assert calls == 0
    assert lat >= 0.0


def test_hard_benchmark_dataset_and_faithfulness():
    from app.data.loader import load_hard_eval_queries
    from app.evaluation.hard_eval import compute_faithfulness, is_abstention

    all_q = load_hard_eval_queries()
    test_q = load_hard_eval_queries(split="test")
    dev_q = load_hard_eval_queries(split="dev")
    assert len(all_q) == 120
    assert len(test_q) == 96
    assert len(dev_q) == 24
    cats = {q["category"] for q in all_q}
    assert cats == {"vocab_mismatch", "multi_hop", "ambiguous", "unanswerable"}

    assert is_abstention("[Fallback Response] Grounded answer withheld.") is True
    assert compute_faithfulness("[Fallback Response] withheld.", []) == 1.0
    assert compute_faithfulness("Emperor Vespasian commissioned the Colosseum.", ["The Roman Colosseum was commissioned by Emperor Vespasian in AD 72."]) >= 0.9
    assert compute_faithfulness("Quantum teleportation occurred in Mars.", ["The Roman Colosseum was commissioned by Emperor Vespasian in AD 72."]) < 0.3
