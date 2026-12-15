from app.schemas import DocumentChunk
from app.pipeline.generation import build_grounded_prompt
from app.evaluation.metrics import compute_rouge_l, compute_semantic_similarity
from app.evaluation.nli_faithfulness import compute_nli_faithfulness


def test_build_grounded_prompt_citations_and_budget():
    chunks = [
        DocumentChunk(chunk_id="c1", domain="hotpotqa", text="A" * 200),
        DocumentChunk(chunk_id="c2", domain="hotpotqa", text="B" * 200),
    ]
    p_cited = build_grounded_prompt("What is A?", chunks, domain="hotpotqa", style="grounded_cited", max_context_chars=260)
    assert "[Chunk 1 | c1]" in p_cited
    assert "[Chunk 2 | c2]" not in p_cited  # truncated by max_context_chars budget
    assert "[Fallback Response]" in p_cited

    p_std = build_grounded_prompt("What is A?", chunks, domain="hotpotqa", style="standard", max_context_chars=1000)
    assert "[Chunk 1 | c1]" in p_std and "[Chunk 2 | c2]" in p_std


def test_rouge_l_and_semantic_similarity():
    assert compute_rouge_l("The Eiffel Tower is in Paris.", "The Eiffel Tower is in Paris.") == 1.0
    assert 0.4 < compute_rouge_l("Eiffel Tower is located in Paris France", "The Eiffel Tower is in Paris") < 1.0
    assert compute_rouge_l("", "Paris") == 0.0

    sim_same = compute_semantic_similarity("Marie Curie won two Nobel Prizes.", "Marie Curie received two Nobel Prizes.")
    sim_diff = compute_semantic_similarity("Marie Curie won two Nobel Prizes.", "The contract governs Delaware courts.")
    assert sim_same > 0.75
    assert sim_same > sim_diff + 0.3


def test_nli_faithfulness_distinguishes_entailed_vs_contradicted():
    context = [
        "Section 8.1: Aggregate cumulative liability is capped at total subscription fees paid in the preceding twelve (12) months."
    ]
    entailed = "Liability is capped at the subscription fees paid during the preceding 12 months."
    contradicted = "Liability is completely unlimited with no financial cap of any kind."
    abstention = "[Fallback Response] Insufficient evidence in the provided context."

    score_ent, det_ent = compute_nli_faithfulness(entailed, context)
    score_con, det_con = compute_nli_faithfulness(contradicted, context)
    score_abs, _ = compute_nli_faithfulness(abstention, context)

    assert score_abs == 1.0
    assert score_ent > 0.70, f"Expected high NLI entailment, got {score_ent} ({det_ent})"
    assert score_con < 0.20, f"Expected low NLI entailment on contradiction, got {score_con} ({det_con})"
    assert det_con["max_contradiction"] > 0.70
