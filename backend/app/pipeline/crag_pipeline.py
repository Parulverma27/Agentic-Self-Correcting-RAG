import re
import time
from typing import Dict, List, Optional
from app.config import settings
from app.schemas import (
    DocumentChunk,
    GradingResult,
    PipelineResponse,
    PipelineTraceStep,
    StrategyType,
    DomainType
)
from app.vector_store import vector_store
from app.graders import get_grader, BaseGrader
from app.pipeline.generation import generator


def _is_multihop_query(query: str) -> bool:
    """Heuristic detector for 2-hop / multi-clause queries that require >= 2 distinct evidence chunks."""
    q_low = query.lower()
    if any(cue in q_low for cue in (" and what ", " and who ", " and where ", " and when ", " and how ", " and which ", " versus ", " vs ")):
        return True
    # Two distinct section references (e.g. "Section 8.1 ... Section 8.3")
    if len(re.findall(r"section\s+\d+\.\d+", q_low)) >= 2:
        return True
    return False


class CRAGPipeline:
    """
    Corrective Retrieval-Augmented Generation (CRAG) Pipeline.
    Supports pluggable grading strategies behind BaseGrader:
      - 'llm': Strategy A (LLM Prompt Judge via Ollama qwen2.5:3b)
      - 'cross_encoder': Strategy B (Pretrained Cross-Encoder ms-marco-MiniLM-L-6-v2)
      - 'similarity_threshold': Strategy C (Dense Cosine Similarity Threshold)
      - 'hybrid_cascade': Strategy D (Uncertainty-Gated Hybrid Cascade Grader)
    """
    def __init__(self, top_k: int = settings.TOP_K, max_retries: int = settings.MAX_REFORMULATION_RETRIES):
        self.top_k = top_k
        self.max_retries = max_retries
        self.min_relevant = settings.MIN_RELEVANT_CHUNKS

    async def execute(
        self,
        query: str,
        domain: DomainType = "hotpotqa",
        strategy: StrategyType = "llm",
        top_k: Optional[int] = None
    ) -> PipelineResponse:
        start_time = time.perf_counter()
        if not vector_store.chunks:
            from app.data.loader import load_initial_corpora
            load_initial_corpora()
        k = top_k or self.top_k
        grader: BaseGrader = get_grader(strategy)
        if domain == "custom_doc":
            ws_len = len(vector_store.chunks.get("custom_doc", []))
            k = max(k, min(ws_len, 10)) if ws_len > 0 else max(k, 8)

        # Stage 3d: Smarter sufficiency requirement (2 chunks for multi-hop queries)
        required_chunks = (
            2 if (settings.ENABLE_SMART_RETRY_TRIGGER and _is_multihop_query(query))
            else self.min_relevant
        )

        trace: List[PipelineTraceStep] = []
        total_llm_calls = 0
        total_grading_latency = 0.0
        total_retrieval_latency = 0.0
        reformulated_queries: List[str] = []
        retries_count = 0

        current_query = query
        sub_queries_pending: List[str] = []
        all_retrieved_chunks: List[DocumentChunk] = []
        all_grading_results: List[GradingResult] = []
        relevant_chunks: List[DocumentChunk] = []

        # Stage 3b: Pooled deduplicated relevant chunks across attempts (chunk_id -> (score, chunk))
        pooled_relevant: Dict[str, tuple[float, DocumentChunk]] = {}
        seen_grading_by_id: Dict[str, GradingResult] = {}

        # -----------------------------------------------------------------
        # Core Pipeline Loop: Retrieve -> Grade -> Check Sufficiency -> Retry
        # -----------------------------------------------------------------
        for attempt in range(self.max_retries + 1):
            trace.append(PipelineTraceStep(
                step=f"Retrieval Attempt {attempt + 1}",
                details={
                    "query_used": current_query,
                    "attempt_number": attempt + 1,
                    "domain": domain,
                    "top_k": k
                }
            ))

            # Step 1: Retrieval (supports parallel 2-hop sub-query retrieval on retries when enabled)
            t_ret0 = time.perf_counter()
            active_queries = sub_queries_pending if sub_queries_pending else [current_query]
            sub_queries_pending = []
            merged_by_id: Dict[str, DocumentChunk] = {}
            per_q_k = max(2, k // len(active_queries)) if len(active_queries) > 1 else k
            for aq in active_queries:
                if settings.ENABLE_HYBRID_RRF_RERANK:
                    hits = vector_store.retrieve_hybrid_rrf_rerank(query=aq, domain=domain, top_k=per_q_k)
                else:
                    hits = vector_store.retrieve(query=aq, domain=domain, top_k=per_q_k)
                for h in hits:
                    prev_h = merged_by_id.get(h.chunk_id)
                    if prev_h is None or (h.similarity_score or 0.0) > (prev_h.similarity_score or 0.0):
                        merged_by_id[h.chunk_id] = h
            candidate_chunks = list(merged_by_id.values())[:k]
            ret_ms = (time.perf_counter() - t_ret0) * 1000.0
            total_retrieval_latency += ret_ms
            all_retrieved_chunks = candidate_chunks

            # Step 2: Relevance Grading (skip re-grading already-graded chunks when pooling is enabled)
            if settings.ENABLE_CHUNK_POOLING:
                new_chunks = [c for c in candidate_chunks if c.chunk_id not in seen_grading_by_id]
                new_results = await grader.grade_batch(query=query, chunks=new_chunks) if new_chunks else []
                for c, r in zip(new_chunks, new_results):
                    seen_grading_by_id[c.chunk_id] = r
                grading_results = [seen_grading_by_id[c.chunk_id] for c in candidate_chunks]
                attempt_grading_latency = sum(r.latency_ms for r in new_results)
                total_llm_calls += sum(r.llm_calls_made for r in new_results)
            else:
                grading_results = await grader.grade_batch(query=query, chunks=candidate_chunks)
                attempt_grading_latency = sum(r.latency_ms for r in grading_results)
                total_llm_calls += sum(r.llm_calls_made for r in grading_results)

            all_grading_results = grading_results
            total_grading_latency += attempt_grading_latency

            graded_relevant: List[DocumentChunk] = [
                c for c, res in zip(candidate_chunks, grading_results) if res.is_relevant
            ]

            if settings.ENABLE_CHUNK_POOLING:
                for c, res in zip(candidate_chunks, grading_results):
                    if res.is_relevant:
                        prev = pooled_relevant.get(c.chunk_id)
                        if prev is None or res.score > prev[0]:
                            pooled_relevant[c.chunk_id] = (res.score, c)
                relevant_chunks = [
                    c for _, c in sorted(pooled_relevant.values(), key=lambda x: x[0], reverse=True)
                ]
            else:
                relevant_chunks = graded_relevant

            # For user-uploaded documents (custom_doc), broad overview/summary queries
            # naturally score lower (~0.25-0.45) on MS-MARCO cross-encoders than narrow
            # factoid queries. Keep top matching passages on custom_doc without touching
            # audited benchmark domains (hotpotqa/legal).
            if domain == "custom_doc" and not relevant_chunks and candidate_chunks and grading_results:
                q_low = query.lower()
                is_summary_q = any(
                    kw in q_low
                    for kw in ("summary", "summarize", "summarise", "overview", "about", "highlights", "key points", "profile")
                )
                scored_pairs = sorted(
                    zip(candidate_chunks, grading_results),
                    key=lambda x: x[1].score,
                    reverse=True,
                )
                if is_summary_q:
                    # Whole-document summary queries ("summarize this document") have no domain
                    # keywords so MS-MARCO scores them ~0.00; pass the opening/top chunks directly.
                    doc_chunks = vector_store.chunks.get("custom_doc", [])
                    relevant_chunks = doc_chunks[:3] if doc_chunks else [c for c, _ in scored_pairs[:3]]
                elif scored_pairs[0][1].score >= 0.25:
                    relevant_chunks = [c for c, r in scored_pairs if r.score >= 0.25]

            trace.append(PipelineTraceStep(
                step=f"Grading Phase {attempt + 1}",
                details={
                    "strategy": strategy,
                    "total_chunks_graded": len(candidate_chunks),
                    "relevant_count": len(relevant_chunks),
                    "grading_results": [r.model_dump() for r in grading_results]
                }
            ))

            # Step 3: Check sufficiency condition (including Stage 3d score margin check)
            has_enough = len(relevant_chunks) >= required_chunks
            low_margin = False
            if settings.ENABLE_SMART_RETRY_TRIGGER and has_enough and grading_results:
                top_score = max(r.score for r in grading_results)
                if (top_score - grader.threshold) < settings.RETRY_SCORE_MARGIN:
                    low_margin = True

            if has_enough and not low_margin:
                break

            # If insufficient evidence and retries remain, trigger correction loop
            if attempt < self.max_retries:
                retries_count += 1
                if settings.ENABLE_SUBQUERY_DECOMPOSITION:
                    subs, decomp_calls = await generator.decompose_subqueries(
                        original_query=query,
                        domain=domain,
                        found_chunks=relevant_chunks if settings.ENABLE_CHUNK_POOLING else None,
                        use_llm=settings.ENABLE_LLM_QUERY_REWRITE,
                    )
                    total_llm_calls += decomp_calls
                    sub_queries_pending = subs
                    new_query = " | ".join(subs)
                else:
                    new_query, reform_llm_calls = await generator.reformulate_query(
                        original_query=query,
                        attempt=retries_count,
                        domain=domain,
                        found_chunks=relevant_chunks if settings.ENABLE_CHUNK_POOLING else None
                    )
                    total_llm_calls += reform_llm_calls
                reformulated_queries.append(new_query)
                current_query = new_query

                trace.append(PipelineTraceStep(
                    step=f"Query Reformulation {retries_count}",
                    details={
                        "reason": f"Relevant chunks={len(relevant_chunks)} (required={required_chunks}, low_margin={low_margin})",
                        "reformulated_query": new_query
                    }
                ))

        # -----------------------------------------------------------------
        # Step 4: Downstream Generation (+ Stage 3e Faithfulness Gate — EXPERIMENTAL, UNVALIDATED)
        # -----------------------------------------------------------------
        final_answer, gen_llm_calls, gen_latency_ms = await generator.generate_answer_timed(
            query=query,
            relevant_chunks=relevant_chunks,
            domain=domain
        )
        total_llm_calls += gen_llm_calls

        # Post-generation faithfulness gate:
        # - 'lexical': EXPERIMENTAL, UNVALIDATED (kappa=-0.036 vs LLM judge) — skip
        #   overwriting live cloud LLM answers since paraphrasing fails lexical overlap.
        # - 'nli': pretrained DeBERTa NLI entailment verifier (Phase 2)
        cloud_active = settings.LLM_PROVIDER == "openai_compatible" and bool(settings.LLM_API_KEY)
        run_faith_gate = (
            settings.ENABLE_FAITHFULNESS_CHECK
            and relevant_chunks
            and (settings.FAITHFULNESS_METHOD == "nli" or not cloud_active)
        )
        if run_faith_gate:
            from app.evaluation.hard_eval import compute_faithfulness, is_abstention
            chunk_texts = [c.text for c in relevant_chunks]
            if settings.FAITHFULNESS_METHOD == "nli":
                from app.evaluation.nli_faithfulness import compute_nli_faithfulness
                faith, _ = compute_nli_faithfulness(final_answer, chunk_texts)
                gate_label = "nli_deberta"
            else:
                faith = compute_faithfulness(final_answer, chunk_texts)
                gate_label = "experimental, unvalidated (lexical)"
            if not is_abstention(final_answer) and faith < settings.FAITHFULNESS_MIN_SCORE:
                # Regenerate once with strictly grounded extractive synthesis; abstain if still unsupported
                regen_answer, regen_calls, regen_lat = await generator.generate_answer_timed(
                    query=query,
                    relevant_chunks=relevant_chunks,
                    domain=domain,
                    use_live_ollama=False
                )
                total_llm_calls += regen_calls
                gen_latency_ms += regen_lat
                if settings.FAITHFULNESS_METHOD == "nli":
                    from app.evaluation.nli_faithfulness import compute_nli_faithfulness
                    regen_faith, _ = compute_nli_faithfulness(regen_answer, chunk_texts)
                else:
                    regen_faith = compute_faithfulness(regen_answer, chunk_texts)
                if regen_faith >= settings.FAITHFULNESS_MIN_SCORE:
                    final_answer = regen_answer
                else:
                    final_answer = (
                        f"[Fallback Response] Generated answer failed post-generation faithfulness verification "
                        f"(score={faith:.2f} < {settings.FAITHFULNESS_MIN_SCORE:.2f}); withheld to avoid hallucination."
                    )
                trace.append(PipelineTraceStep(
                    step=f"Post-Generation Faithfulness Check ({gate_label})",
                    details={"method": settings.FAITHFULNESS_METHOD, "status": gate_label, "initial_faithfulness": faith, "regen_faithfulness": regen_faith}
                ))

        wall_ms = (time.perf_counter() - start_time) * 1000.0
        total_latency_ms = max(wall_ms, total_retrieval_latency + total_grading_latency + gen_latency_ms)

        trace.append(PipelineTraceStep(
            step="Final Generation",
            details={
                "relevant_chunks_used": [c.chunk_id for c in relevant_chunks],
                "final_answer": final_answer,
                "generation_llm_calls": gen_llm_calls,
                "generation_latency_ms": round(gen_latency_ms, 3)
            }
        ))

        return PipelineResponse(
            query=query,
            domain=domain,
            strategy=strategy,
            retrieved_chunks_count=len(all_retrieved_chunks),
            graded_relevant_count=len(relevant_chunks),
            reformulation_retries=retries_count,
            reformulated_queries=reformulated_queries,
            final_answer=final_answer,
            used_chunks=relevant_chunks,
            grading_results=all_grading_results,
            total_latency_ms=round(total_latency_ms, 2),
            grading_latency_ms=round(total_grading_latency, 2),
            retrieval_latency_ms=round(total_retrieval_latency, 3),
            generation_latency_ms=round(gen_latency_ms, 3),
            total_llm_calls=total_llm_calls,
            pipeline_trace=trace
        )


crag_pipeline = CRAGPipeline()
