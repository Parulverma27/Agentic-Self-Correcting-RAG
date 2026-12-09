"""
Baseline 3: CRAG-Style Pretrained NLI Relevance Evaluator (Yan et al., 2024).
Uses a pretrained DeBERTa NLI cross-encoder (`cross-encoder/nli-deberta-v3-small`)
with batched inference to score query-chunk relevance without any LLM calls:
  relevance_score = P(entailment) + 0.5 * P(neutral)
  (equivalently, high when the passage supports or partially addresses the query,
   and low when it contradicts or is unrelated).
"""
import time
from typing import List

from app.config import settings
from app.graders.base import BaseGrader
from app.schemas import DocumentChunk, GradingResult


class CRAGNLIGrader(BaseGrader):
    def __init__(self, threshold: float | None = None):
        super().__init__(
            name="crag_nli",
            threshold=settings.CRAG_NLI_THRESHOLD if threshold is None else threshold,
        )

    def _score_from_logits(self, logits) -> tuple[float, float, float]:
        from app.evaluation import nli_faithfulness as nf
        probs = nf._softmax([float(x) for x in logits])
        p_ent = probs[nf._entailment_idx]
        p_con = probs[nf._contradiction_idx]
        p_neu = max(0.0, 1.0 - p_ent - p_con)
        # CRAG-style continuous relevance score in [0, 1]
        score = min(1.0, max(0.0, p_ent + 0.5 * p_neu))
        return score, p_ent, p_con

    async def grade(self, query: str, chunk: DocumentChunk) -> GradingResult:
        res = await self.grade_batch(query, [chunk])
        return res[0]

    async def grade_batch(self, query: str, chunks: List[DocumentChunk]) -> List[GradingResult]:
        if not chunks:
            return []
        from app.evaluation.nli_faithfulness import _get_nli_model
        t0 = time.perf_counter()
        model = _get_nli_model()
        pairs = [(c.text[:1500], query) for c in chunks]
        raw_logits = model.predict(pairs)
        per_chunk_ms = ((time.perf_counter() - t0) * 1000.0) / len(chunks)

        results: List[GradingResult] = []
        for chunk, logits in zip(chunks, raw_logits):
            score, p_ent, p_con = self._score_from_logits(logits)
            is_rel = score >= self.threshold
            band = "Correct" if score >= 0.65 else ("Ambiguous" if score >= 0.35 else "Incorrect")
            results.append(
                GradingResult(
                    chunk_id=chunk.chunk_id,
                    strategy="crag_nli",
                    is_relevant=is_rel,
                    score=round(score, 4),
                    latency_ms=round(per_chunk_ms, 2),
                    llm_calls_made=0,
                    used_fallback=False,
                    reasoning=(
                        f"CRAG-NLI ({band}): score={score:.3f} "
                        f"(P_ent={p_ent:.2f}, P_con={p_con:.2f}, tau={self.threshold:.2f})."
                    ),
                )
            )
        return results
