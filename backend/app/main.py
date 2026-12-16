import asyncio
import io
import json
import os
import re
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, Query, Body, File, UploadFile, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.schemas import (
    DocumentChunk,
    QueryRequest,
    CompareQueryRequest,
    DocQARequest,
    DocUploadRequest,
    PipelineResponse,
    SideBySideComparisonResponse,
    EvaluationReport,
    GoldBenchmarkItem,
    StrategyType,
    DomainType
)
from app.vector_store import vector_store
from app.pipeline.crag_pipeline import crag_pipeline
from app.pipeline.llm_client import active_provider_info, stream_prompt_tokens
from app.pipeline.generation import build_grounded_prompt, generator
from app.evaluation.evaluator import evaluation_engine
from app.data.loader import load_initial_corpora, load_gold_benchmark
from app.data.doc_parser import extract_pages_from_bytes, chunk_pages_recursive
from app.storage.workspace_store import workspace_store
from app.graders import get_grader

_MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
_ALLOWED_UPLOAD_EXTS = {"pdf", "docx", "txt", "md"}
_RATE_LIMIT_PER_MIN = int(os.getenv("RATE_LIMIT_PER_MIN", "60"))
_rate_buckets: Dict[str, deque] = defaultdict(deque)


def _check_rate_limit(request: Request) -> None:
    client_host = request.client.host if request.client else "local"
    if client_host in ("testclient", "127.0.0.1", "localhost"):
        return
    now = time.time()
    q = _rate_buckets[client_host]
    while q and (now - q[0]) > 60.0:
        q.popleft()
    if len(q) >= _RATE_LIMIT_PER_MIN:
        raise HTTPException(status_code=429, detail="Rate limit exceeded. Please try again in a minute.")
    q.append(now)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize corpora and hydrate persisted workspace documents on startup
    load_initial_corpora()
    workspace_store.hydrate_vector_store()
    yield

app = FastAPI(
    title=settings.PROJECT_NAME,
    version=settings.VERSION,
    description="Backend API for Comparative Evaluation of Relevance-Grading Strategies in CRAG Systems.",
    lifespan=lifespan
)

# Enable CORS for frontend dashboard and local tools
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ALLOW_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/health")
async def health_check():
    """Health check endpoint providing service status and system info."""
    return {
        "status": "healthy",
        "project": settings.PROJECT_NAME,
        "version": settings.VERSION,
        "domains_indexed": list(vector_store.chunks.keys()),
        "strategies_available": ["llm", "cross_encoder", "similarity_threshold", "hybrid_cascade", "plain_rag", "crag_nli"],
        "llm_provider": active_provider_info(),
        "persisted_documents": len(workspace_store.list_documents())
    }

@app.get("/api/domains")
async def get_domains():
    """Lists available domains, chunk counts, and metadata."""
    domains_info = {}
    for d, chunks in vector_store.chunks.items():
        domains_info[d] = {
            "chunk_count": len(chunks),
            "sample_chunk_ids": [c.chunk_id for c in chunks[:3]],
            "description": (
                "General Knowledge / Multi-hop questions" if d == "hotpotqa" 
                else "Specialized Dense Legal & Contractual Text"
            )
        }
    return {"domains": domains_info}

@app.get("/api/graders")
async def get_graders():
    """Lists the 3 interchangeable relevance grading strategies under comparison."""
    return {
        "strategies": [
            {
                "id": "llm",
                "name": "Strategy A: LLM-Prompt Judge",
                "description": "General-purpose LLM prompted with query and candidate chunk to assess relevance.",
                "cost_profile": "High (1 LLM call per graded candidate chunk)",
                "latency_profile": "Medium-High (~30-65ms simulated or local Ollama)",
                "threshold": settings.LLM_GRADER_THRESHOLD
            },
            {
                "id": "cross_encoder",
                "name": "Strategy B: Cross-Encoder / NLI Model",
                "description": "Specialized pair classification scoring joint query-passage cross-attention directly.",
                "cost_profile": "Zero LLM calls (runs locally / purpose-built model)",
                "latency_profile": "Low (~8-15ms)",
                "threshold": settings.CROSS_ENCODER_THRESHOLD
            },
            {
                "id": "similarity_threshold",
                "name": "Strategy C: Raw Similarity Threshold",
                "description": "Baseline comparing raw vector retrieval cosine similarity against threshold directly.",
                "cost_profile": "Zero LLM calls, Zero auxiliary inference",
                "latency_profile": "Negligible (<1ms)",
                "threshold": settings.SIMILARITY_THRESHOLD
            },
            {
                "id": "hybrid_cascade",
                "name": "Strategy D: Uncertainty-Gated Hybrid Cascade",
                "description": "3-stage cascade: cosine pre-filter, Cross-Encoder confidence band, and selective LLM escalation only on uncertain chunks.",
                "cost_profile": "Low (~0.17-0.25 LLM calls/query)",
                "latency_profile": "Medium (~640-775ms avg)",
                "threshold": settings.CROSS_ENCODER_THRESHOLD
            }
        ]
    }

@app.post("/api/crag/query", response_model=PipelineResponse)
async def execute_crag_query(request: QueryRequest):
    """
    Executes a single query through the Corrective RAG pipeline using the selected grading strategy.
    Returns complete step-by-step trace including retrieval, grading scores, retry/reformulation, and final answer.
    """
    if request.domain not in vector_store.chunks:
        raise HTTPException(status_code=400, detail=f"Domain '{request.domain}' is not indexed.")
    
    response = await crag_pipeline.execute(
        query=request.query,
        domain=request.domain,
        strategy=request.strategy,
        top_k=request.top_k
    )
    return response

@app.post("/api/crag/compare-live", response_model=SideBySideComparisonResponse)
async def compare_query_live(request: CompareQueryRequest):
    """
    Executes the exact same query across all 3 grading strategies concurrently.
    Used for live viva demonstration side-by-side comparison.
    """
    if request.domain not in vector_store.chunks:
        raise HTTPException(status_code=400, detail=f"Domain '{request.domain}' is not indexed.")
    
    strategies: List[StrategyType] = ["llm", "cross_encoder", "similarity_threshold", "hybrid_cascade"]
    results: Dict[StrategyType, PipelineResponse] = {}

    for strat in strategies:
        resp = await crag_pipeline.execute(
            query=request.query,
            domain=request.domain,
            strategy=strat,
            top_k=request.top_k
        )
        results[strat] = resp

    return SideBySideComparisonResponse(
        query=request.query,
        domain=request.domain,
        results=results
    )

@app.post("/api/eval/run", response_model=EvaluationReport)
async def run_evaluation(
    domains: List[str] = Body(default=["hotpotqa", "legal"]),
    strategies: List[StrategyType] = Body(default=["llm", "cross_encoder", "similarity_threshold", "hybrid_cascade"])
):
    """
    Runs the controlled comparative evaluation study across specified domains and grading strategies.
    Computes grading precision/recall/F1, answer EM/F1, latency, retry rate, LLM calls,
    and performs paired Student's t-test statistical significance tests.
    """
    for d in domains:
        if d not in vector_store.chunks:
            raise HTTPException(status_code=400, detail=f"Domain '{d}' is not indexed.")
            
    report = await evaluation_engine.run_full_study(
        domains=domains,
        strategies=strategies
    )
    return report

@app.get("/api/dataset/gold", response_model=List[GoldBenchmarkItem])
async def get_gold_dataset(domain: Optional[str] = Query(None)):
    """Returns the curated hand-labelled gold relevance dataset."""
    items = load_gold_benchmark()
    if domain:
        items = [i for i in items if i.domain == domain]
    return items

@app.post("/api/dataset/gold")
async def add_gold_sample(item: GoldBenchmarkItem):
    """Adds a new hand-labelled query-chunk pair to the benchmark dataset."""
    evaluation_engine.benchmark_items.append(item)
    return {"status": "success", "message": "Gold sample registered successfully.", "item": item}

def chunk_text_content(text: str, doc_name: str, domain: str) -> List[DocumentChunk]:
    """Helper to split document text into semantic chunks for vector retrieval."""
    raw_paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not raw_paras or len(raw_paras) == 1:
        raw_paras = [p.strip() for p in text.split("\n") if len(p.strip()) > 20]
    if not raw_paras:
        raw_paras = [text.strip()]

    refined_chunks = []
    for p in raw_paras:
        if len(p) > 700:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", p) if s.strip()]
            curr = ""
            for s in sentences:
                if len(curr) + len(s) > 500:
                    if curr:
                        refined_chunks.append(curr)
                    curr = s
                else:
                    curr = (curr + " " + s).strip()
            if curr:
                refined_chunks.append(curr)
        else:
            if len(p) > 15:
                refined_chunks.append(p)

    if not refined_chunks:
        refined_chunks = [text[:800]]

    chunks = []
    for idx, p in enumerate(refined_chunks):
        chunk = DocumentChunk(
            chunk_id=f"usr_chunk_{idx + 1:03d}",
            domain=domain,
            text=p,
            metadata={"source": doc_name, "chunk_index": idx + 1, "title": f"Passage {idx + 1}"}
        )
        chunks.append(chunk)
    return chunks

@app.post("/api/doc-qa/query")
async def execute_doc_qa(request: DocQARequest):
    """
    Executes a Corrective RAG query against a specific document collection.
    Returns grounded answers, relevant evidence chunks, and relevance-grading decisions.
    """
    domain = request.domain
    if domain not in vector_store.chunks:
        domain = "report" if "report" in vector_store.chunks else list(vector_store.chunks.keys())[0]

    response = await crag_pipeline.execute(
        query=request.query,
        domain=domain,
        strategy=request.strategy,
        top_k=request.top_k
    )
    return response

@app.post("/api/doc-qa/compare")
async def compare_doc_qa_strategies(request: DocQARequest):
    """
    Executes the query across all 3 grading strategies concurrently on the document.
    Returns detailed traces and metrics for response time graphs and strategy comparison.
    """
    domain = request.domain
    if domain not in vector_store.chunks:
        domain = "report" if "report" in vector_store.chunks else list(vector_store.chunks.keys())[0]

    strategies: List[StrategyType] = ["llm", "cross_encoder", "similarity_threshold", "hybrid_cascade"]
    responses = await asyncio.gather(
        *(
            crag_pipeline.execute(
                query=request.query,
                domain=domain,
                strategy=strat,
                top_k=request.top_k,
            )
            for strat in strategies
        )
    )
    results: Dict[StrategyType, PipelineResponse] = dict(zip(strategies, responses))

    comparison_metrics = [
        {
            "strategy": "llm",
            "name": "Strategy A: LLM Judge",
            "total_latency_ms": results["llm"].total_latency_ms,
            "grading_latency_ms": results["llm"].grading_latency_ms,
            "retries": results["llm"].reformulation_retries,
            "relevant_count": results["llm"].graded_relevant_count,
            "total_chunks": results["llm"].retrieved_chunks_count,
            "llm_calls": results["llm"].total_llm_calls,
            "final_answer": results["llm"].final_answer,
            "is_grounded": results["llm"].graded_relevant_count > 0
        },
        {
            "strategy": "cross_encoder",
            "name": "Strategy B: Cross-Encoder",
            "total_latency_ms": results["cross_encoder"].total_latency_ms,
            "grading_latency_ms": results["cross_encoder"].grading_latency_ms,
            "retries": results["cross_encoder"].reformulation_retries,
            "relevant_count": results["cross_encoder"].graded_relevant_count,
            "total_chunks": results["cross_encoder"].retrieved_chunks_count,
            "llm_calls": results["cross_encoder"].total_llm_calls,
            "final_answer": results["cross_encoder"].final_answer,
            "is_grounded": results["cross_encoder"].graded_relevant_count > 0
        },
        {
            "strategy": "similarity_threshold",
            "name": "Strategy C: Cosine Similarity",
            "total_latency_ms": results["similarity_threshold"].total_latency_ms,
            "grading_latency_ms": results["similarity_threshold"].grading_latency_ms,
            "retries": results["similarity_threshold"].reformulation_retries,
            "relevant_count": results["similarity_threshold"].graded_relevant_count,
            "total_chunks": results["similarity_threshold"].retrieved_chunks_count,
            "llm_calls": results["similarity_threshold"].total_llm_calls,
            "final_answer": results["similarity_threshold"].final_answer,
            "is_grounded": results["similarity_threshold"].graded_relevant_count > 0
        }
    ]

    return {
        "query": request.query,
        "domain": domain,
        "results": results,
        "comparison_metrics": comparison_metrics
    }

@app.post("/api/doc-qa/upload")
async def upload_custom_document(request: DocUploadRequest):
    """Uploads and indexes raw document text into the vector store."""
    domain = request.domain or "custom_doc"
    chunks = chunk_text_content(request.doc_text, request.doc_name, domain)

    vector_store.chunks[domain] = []
    vector_store.add_chunks(domain, chunks)

    return {
        "status": "success",
        "domain": domain,
        "doc_name": request.doc_name,
        "chunks_indexed": len(chunks),
        "message": f"Document '{request.doc_name}' indexed with {len(chunks)} chunks."
    }

@app.post("/api/doc-qa/upload-file")
async def upload_document_file(
    file: UploadFile = File(...),
    domain: str = Form("custom_doc")
):
    """Uploads and indexes binary or text document file (.pdf, .docx, .txt, .md)."""
    filename = file.filename or "uploaded_document.txt"
    ext = filename.lower().split(".")[-1]
    content_bytes = await file.read()
    text = ""

    try:
        if ext == "pdf":
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(content_bytes))
            pages_text = []
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    pages_text.append(t)
            text = "\n\n".join(pages_text)

        elif ext == "docx":
            import docx
            doc = docx.Document(io.BytesIO(content_bytes))
            text = "\n\n".join([p.text for p in doc.paragraphs if p.text.strip()])

        else:
            try:
                text = content_bytes.decode("utf-8")
            except UnicodeDecodeError:
                text = content_bytes.decode("latin-1", errors="ignore")

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to extract text from '{filename}': {str(e)}")

    if not text.strip():
        raise HTTPException(status_code=400, detail=f"No readable text could be extracted from '{filename}'.")

    chunks = chunk_text_content(text, filename, domain)
    vector_store.chunks[domain] = []
    vector_store.add_chunks(domain, chunks)

    return {
        "status": "success",
        "domain": domain,
        "doc_name": filename,
        "chunks_indexed": len(chunks),
        "message": f"Document '{filename}' indexed with {len(chunks)} chunks."
    }


# =========================================================================
# Phase 2–4: Persistent Workspaces, SSE Streaming, History & Feedback APIs
# =========================================================================

class StreamQueryRequest(BaseModel):
    query: str
    domain: str = "custom_doc"
    strategy: StrategyType = "cross_encoder"
    top_k: int = Field(default=4, ge=1, le=12)
    include_nli: bool = False


class FeedbackRequest(BaseModel):
    query: str
    answer: str
    strategy: str = "cross_encoder"
    rating: str = Field(..., pattern="^(up|down)$")
    reason: str = ""
    history_id: Optional[int] = None


@app.get("/api/workspaces/documents")
async def list_workspace_documents(workspace: Optional[str] = Query(None)):
    """Lists all persisted user-uploaded documents across workspaces."""
    return {"documents": workspace_store.list_documents(workspace=workspace)}


@app.post("/api/workspaces/upload")
async def upload_workspace_document(
    request: Request,
    file: UploadFile = File(...),
    workspace: str = Form("custom_doc"),
):
    """
    Page-aware PDF/DOCX/TXT/MD upload persisted to SQLite + FAISS.
    Enforces 20 MB size cap and allowed file extension guardrails.
    """
    _check_rate_limit(request)
    filename = (file.filename or "document.txt").strip()
    ext = (filename.rsplit(".", 1)[-1] if "." in filename else "").lower()
    if ext not in _ALLOWED_UPLOAD_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '.{ext}'. Allowed: {', '.join(sorted(_ALLOWED_UPLOAD_EXTS))}.",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 20 MB upload limit.")

    pages = extract_pages_from_bytes(filename, raw_bytes)
    if not pages:
        raise HTTPException(status_code=400, detail=f"No readable text found in '{filename}'.")

    chunks = chunk_pages_recursive(filename=filename, workspace=workspace, pages=pages)
    if not chunks:
        raise HTTPException(status_code=400, detail=f"Document '{filename}' produced zero indexable chunks.")

    # In single-document Playground mode (custom_doc), replace prior uploads cleanly
    # so stale/duplicate chunks from earlier files do not mix with the new upload.
    if workspace == "custom_doc":
        for existing in workspace_store.list_documents(workspace="custom_doc"):
            workspace_store.delete_document(existing["doc_id"])

    doc_meta = workspace_store.save_document(
        workspace=workspace,
        filename=filename,
        chunks=chunks,
        page_count=len(pages),
        size_bytes=len(raw_bytes),
    )
    all_ws_chunks = workspace_store.load_workspace_chunks(workspace)
    vector_store.set_chunks(workspace, all_ws_chunks)

    return {
        "status": "success",
        "document": doc_meta,
        "workspace_total_chunks": len(all_ws_chunks),
    }


@app.delete("/api/workspaces/documents/{doc_id}")
async def delete_workspace_document(doc_id: str):
    """Deletes a persisted document and rebuilds its workspace FAISS index."""
    ws = workspace_store.delete_document(doc_id)
    if ws is None:
        raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
    remaining = workspace_store.load_workspace_chunks(ws)
    vector_store.set_chunks(ws, remaining)
    return {"status": "deleted", "doc_id": doc_id, "workspace": ws, "remaining_chunks": len(remaining)}


@app.post("/api/crag/query/stream")
async def stream_crag_query(request: Request, body: StreamQueryRequest):
    """
    Real-time Server-Sent Events (SSE) endpoint streaming pipeline stages
    (retrieving -> grading -> generating), live answer tokens, and final
    citations + optional DeBERTa-v3 NLI faithfulness score.
    """
    _check_rate_limit(request)
    if body.domain not in vector_store.chunks or not vector_store.chunks[body.domain]:
        raise HTTPException(status_code=400, detail=f"Workspace/domain '{body.domain}' has no indexed documents.")

    async def event_generator():
        t0 = time.perf_counter()

        def _sse(event: str, data: dict) -> str:
            return f"event: {event}\ndata: {json.dumps(data)}\n\n"

        yield _sse("stage", {"step": "retrieving", "domain": body.domain, "top_k": body.top_k})
        candidates = vector_store.retrieve(query=body.query, domain=body.domain, top_k=body.top_k)

        yield _sse("stage", {"step": "grading", "strategy": body.strategy, "candidates": len(candidates)})
        grader = get_grader(body.strategy)
        grading_results = await grader.grade_batch(query=body.query, chunks=candidates)
        relevant = [c for c, g in zip(candidates, grading_results) if g.is_relevant]
        llm_calls = sum(g.llm_calls_made for g in grading_results)

        yield _sse(
            "stage",
            {
                "step": "generating",
                "relevant_count": len(relevant),
                "used_chunks": [c.model_dump() for c in relevant],
                "grading_results": [g.model_dump() for g in grading_results],
            },
        )

        abstained = False
        final_tokens: List[str] = []
        if not relevant:
            abstained = True
            fallback = (
                f"[Fallback Response] No verified relevant evidence was found in '{body.domain}' "
                f"(strategy={body.strategy}). Grounded answer withheld to avoid hallucination."
            )
            final_tokens.append(fallback)
            yield _sse("token", {"delta": fallback})
        else:
            cloud_active = settings.LLM_PROVIDER == "openai_compatible" and bool(settings.LLM_API_KEY)
            if settings.USE_LIVE_OLLAMA_GENERATION or cloud_active:
                prompt = build_grounded_prompt(
                    query=body.query,
                    relevant_chunks=relevant,
                    domain=body.domain,
                    style=settings.GENERATION_PROMPT_STYLE,
                    max_context_chars=settings.GENERATION_MAX_CONTEXT_CHARS,
                )
                async for tok in stream_prompt_tokens(prompt):
                    final_tokens.append(tok)
                    yield _sse("token", {"delta": tok})
                if final_tokens:
                    llm_calls += 1

            if not final_tokens:
                # Deterministic grounded synthesis fallback streamed cleanly
                ans_text = generator._extractive_synthesis(body.query, relevant)
                words = ans_text.split(" ")
                for i in range(0, len(words), 6):
                    delta = (" " if i > 0 else "") + " ".join(words[i : i + 6])
                    final_tokens.append(delta)
                    yield _sse("token", {"delta": delta})

        final_answer = "".join(final_tokens).strip()
        nli_score: Optional[float] = None
        if body.include_nli:
            from app.evaluation.nli_faithfulness import compute_nli_faithfulness
            nli_score, _ = compute_nli_faithfulness(final_answer, [c.text for c in relevant])

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        hid = workspace_store.log_query(
            workspace=body.domain,
            query=body.query,
            strategy=body.strategy,
            answer=final_answer,
            latency_ms=elapsed_ms,
            llm_calls=llm_calls,
            abstained=abstained,
            nli_faithfulness=nli_score,
        )

        yield _sse(
            "done",
            {
                "history_id": hid,
                "final_answer": final_answer,
                "abstained": abstained,
                "nli_faithfulness": nli_score,
                "latency_ms": elapsed_ms,
                "llm_calls": llm_calls,
                "used_chunks": [c.model_dump() for c in relevant],
                "grading_results": [g.model_dump() for g in grading_results],
            },
        )

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/history")
async def get_query_history(limit: int = Query(30, ge=1, le=200), workspace: Optional[str] = Query(None)):
    """Returns recent persisted Q&A history."""
    return {"history": workspace_store.get_history(limit=limit, workspace=workspace)}


@app.post("/api/feedback")
async def submit_feedback(body: FeedbackRequest):
    """Records thumbs-up/down user feedback for continuous hallucination evaluation."""
    return workspace_store.save_feedback(
        query=body.query,
        answer=body.answer,
        strategy=body.strategy,
        rating=body.rating,
        reason=body.reason,
        history_id=body.history_id,
    )


@app.get("/api/feedback")
async def get_feedback_list(limit: int = Query(50, ge=1, le=200)):
    """Lists recent user feedback items."""
    return {"feedback": workspace_store.list_feedback(limit=limit)}


