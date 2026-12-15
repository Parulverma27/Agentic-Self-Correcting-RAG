"""
Baseline 0: Plain RAG (No Relevance Grading, No Abstention).
Passes all retrieved top-k chunks directly to generation at 0 ms and 0 LLM calls.
"""
from typing import List
from app.schemas import DocumentChunk, GradingResult
from app.graders.base import BaseGrader


class PlainRAGGrader(BaseGrader):
    def __init__(self):
        super().__init__(name="plain_rag", threshold=0.0)

    async def grade(self, query: str, chunk: DocumentChunk) -> GradingResult:
        score = float(chunk.similarity_score) if chunk.similarity_score is not None else 1.0
        return GradingResult(
            chunk_id=chunk.chunk_id,
            strategy="plain_rag",
            is_relevant=True,
            score=round(min(1.0, max(0.0, score)), 4),
            latency_ms=0.0,
            llm_calls_made=0,
            used_fallback=False,
            reasoning="Plain RAG baseline: all retrieved chunks accepted without grading."
        )

    async def grade_batch(self, query: str, chunks: List[DocumentChunk]) -> List[GradingResult]:
        return [await self.grade(query, c) for c in chunks]
