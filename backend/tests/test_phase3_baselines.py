import asyncio
from app.schemas import DocumentChunk
from app.graders import get_grader
from app.graders.llm_grader import LLMGrader
from app.pipeline.generation import generator


def test_plain_rag_accepts_all_chunks_zero_cost():
    grader = get_grader("plain_rag")
    chunks = [
        DocumentChunk(chunk_id="c1", domain="hotpotqa", text="Unrelated text.", similarity_score=0.12),
        DocumentChunk(chunk_id="c2", domain="hotpotqa", text="Relevant text.", similarity_score=0.88),
    ]
    res = asyncio.run(grader.grade_batch("What is X?", chunks))
    assert len(res) == 2
    assert all(r.is_relevant for r in res)
    assert sum(r.llm_calls_made for r in res) == 0


def test_crag_nli_grader_separates_relevant_vs_contradicted():
    grader = get_grader("crag_nli")
    chunks = [
        DocumentChunk(
            chunk_id="c_rel",
            domain="legal",
            text="Receiving Party shall not reverse engineer any Confidential Information.",
        ),
        DocumentChunk(
            chunk_id="c_con",
            domain="legal",
            text="Receiving Party is explicitly permitted to reverse engineer all Confidential Information without restriction.",
        ),
    ]
    q = "Receiving Party shall not reverse engineer Confidential Information."
    res = asyncio.run(grader.grade_batch(q, chunks))
    assert res[0].score > res[1].score + 0.30
    assert res[0].is_relevant is True
    assert res[0].llm_calls_made == 0


def test_llm_grader_few_shot_prompt_format():
    g = LLMGrader()
    p_fs = g._build_prompt("Who built X?", "Y built X.", few_shot=True)
    p_zs = g._build_prompt("Who built X?", "Y built X.", few_shot=False)
    assert "Example 1:" in p_fs and "Example 2:" in p_fs
    assert "Example 1:" not in p_zs


def test_subquery_decomposition_rule_split():
    subs, calls = asyncio.run(
        generator.decompose_subqueries(
            "Where was the director of Titanic born, and on what date did RMS Titanic sink?",
            domain="hotpotqa",
            use_llm=False,
        )
    )
    assert calls == 0
    assert len(subs) == 2
    assert "Titanic" in subs[0] and "sink" in subs[1]
