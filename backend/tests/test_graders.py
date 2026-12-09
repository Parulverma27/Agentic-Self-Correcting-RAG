import pytest
from app.schemas import DocumentChunk
from app.graders import get_grader, LLMGrader, CrossEncoderGrader, SimilarityThresholdGrader, HybridCascadeGrader

@pytest.mark.asyncio
async def test_llm_grader_relevance():
    grader = get_grader("llm")
    assert isinstance(grader, LLMGrader)

    # This chunk explicitly contains key terms from the query for the proxy fallback scorer
    relevant_chunk = DocumentChunk(
        chunk_id="test_01",
        domain="hotpotqa",
        text="Alan Turing worked at Bletchley Park during World War II, where he cracked Enigma coded messages with the team."
    )
    result = await grader.grade("Where did Alan Turing work to crack Enigma codes?", relevant_chunk)
    assert result.strategy == "llm"
    assert result.is_relevant is True
    assert result.score > 0.50
    assert result.llm_calls_made == 1
    assert result.latency_ms > 0

    irrelevant_chunk = DocumentChunk(
        chunk_id="test_02",
        domain="hotpotqa",
        text="The Great Barrier Reef is the world's largest coral reef system composed of over 2,900 individual reefs in Australia."
    )
    res_irr = await grader.grade("Where did Alan Turing work to crack Enigma codes?", irrelevant_chunk)
    assert res_irr.is_relevant is False
    assert res_irr.score < 0.50
    assert res_irr.llm_calls_made == 1

@pytest.mark.asyncio
async def test_cross_encoder_grader():
    grader = get_grader("cross_encoder")
    assert isinstance(grader, CrossEncoderGrader)

    chunk = DocumentChunk(
        chunk_id="test_leg_01",
        domain="legal",
        text="Section 8.1: In no event shall either party's aggregate liability exceed the total fees paid in the preceding 12 months."
    )
    result = await grader.grade("What is the aggregate liability cap in the contract?", chunk)
    assert result.strategy == "cross_encoder"
    assert result.is_relevant is True
    assert result.llm_calls_made == 0  # Zero LLM calls for cross-encoder
    assert result.latency_ms > 0

@pytest.mark.asyncio
async def test_similarity_threshold_grader():
    grader = get_grader("similarity_threshold")
    assert isinstance(grader, SimilarityThresholdGrader)

    high_sim_chunk = DocumentChunk(
        chunk_id="test_sim_01",
        domain="hotpotqa",
        text="Mount Everest is Earth's highest peak.",
        similarity_score=0.78
    )
    res_high = await grader.grade("What is Earth's highest peak?", high_sim_chunk)
    assert res_high.is_relevant is True
    assert res_high.llm_calls_made == 0

    low_sim_chunk = DocumentChunk(
        chunk_id="test_sim_02",
        domain="hotpotqa",
        text="Unrelated text about baking.",
        similarity_score=0.25
    )
    res_low = await grader.grade("What is Earth's highest peak?", low_sim_chunk)
    assert res_low.is_relevant is False
    assert res_low.llm_calls_made == 0


@pytest.mark.asyncio
async def test_hybrid_cascade_grader_stages():
    grader = get_grader("hybrid_cascade")
    assert isinstance(grader, HybridCascadeGrader)

    # Stage 1: Cosine pre-filter reject (< 0.30) -> 0 LLM calls
    stage1_chunk = DocumentChunk(
        chunk_id="test_hc_01",
        domain="hotpotqa",
        text="Completely unrelated text about baking sourdough bread.",
        similarity_score=0.12
    )
    res_s1 = await grader.grade("What is the maximum aggregate liability cap?", stage1_chunk)
    assert res_s1.strategy == "hybrid_cascade"
    assert res_s1.is_relevant is False
    assert res_s1.llm_calls_made == 0
    assert "Stage 1" in (res_s1.reasoning or "")

    # Stage 2: High-confidence Cross-Encoder accept (>= 0.65) -> 0 LLM calls
    stage2_accept = DocumentChunk(
        chunk_id="test_hc_02",
        domain="legal",
        text="Section 8.1 (Limitation of Liability Cap): Aggregate cumulative liability shall not exceed the total subscription fees paid in the preceding twelve (12) months.",
        similarity_score=0.82
    )
    res_s2_acc = await grader.grade("What is the maximum aggregate cumulative liability cap under Section 8.1?", stage2_accept)
    assert res_s2_acc.is_relevant is True
    assert res_s2_acc.llm_calls_made == 0
    assert "Stage 2" in (res_s2_acc.reasoning or "")

    # Stage 2: Low-confidence Cross-Encoder reject (<= 0.35) -> 0 LLM calls
    stage2_reject = DocumentChunk(
        chunk_id="test_hc_03",
        domain="hotpotqa",
        text="Mount Everest is located in the Himalayas on the border between Nepal and China.",
        similarity_score=0.42
    )
    res_s2_rej = await grader.grade("Who discovered penicillin in 1928?", stage2_reject)
    assert res_s2_rej.is_relevant is False
    assert res_s2_rej.llm_calls_made == 0
    assert "Stage 2" in (res_s2_rej.reasoning or "")
