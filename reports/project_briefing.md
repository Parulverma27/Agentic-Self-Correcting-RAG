# Project Briefing: Agentic Self-Correcting RAG (`RAGLab`)

> **Scope & Verification Note**: This briefing was produced via read-only inspection of the repository at `d:\Projects\Agentic-Self-Correcting-RAG` (commit `d8cb16d`). Every claim cites verified file paths and line numbers. Where something is absent from the repository, it is marked **not found**. No paid API calls were made.

---

## 1. OVERVIEW

### Purpose, Users, and Question Types
- **What it does**: An empirical comparative study and interactive full-stack web platform (**RAGLab**) that evaluates four interchangeable relevance-grading strategies inside a Corrective Retrieval-Augmented Generation (CRAG) pipeline (`README.md:1-15`, `backend/app/pipeline/crag_pipeline.py:17-24`, `backend/app/main.py:90-132`). The system holds document indexing, dense vector retrieval, corrective retry orchestration, and grounded answer generation constant while swapping the relevance grader (`llm`, `cross_encoder`, `similarity_threshold`, `hybrid_cascade`).
- **Who uses it**: Built as a B.Tech CSE (AI/ML) final-year major project for researchers/students/evaluators running live side-by-side query demos, editing gold-standard relevance labels, and inspecting statistical comparisons (`README.md:3-5`, `frontend/src/App.jsx:27-52`).
- **Question types answered**:
  1. Multi-hop general-knowledge factual questions (HotpotQA-style encyclopedic passages covering history, science, geography, biology, astronomy, economics, medicine, and computer science) (`backend/app/data/loader.py:7-189`, `backend/app/data/gold_benchmark.json`).
  2. Dense corporate contract and regulatory compliance questions (Master Services Agreements, SaaS SLAs, NDAs, DPAs, EU GDPR Article 17, indemnification, liability caps, escrow, audit rights) (`backend/app/data/loader.py:191-373`).
  3. Questions about the project report itself (`report` domain) or user-uploaded custom plain-text documents (`custom_doc` domain) via Document Q&A (`backend/app/data/loader.py:375-431`, `backend/app/main.py:234-284`).

### Languages, Frameworks, and Key Libraries
- **Backend** (`backend/requirements.txt:1-10`; verified runtime: Python `3.13.5` on `win32`):
  - `fastapi>=0.110.0` (REST API framework)
  - `uvicorn>=0.28.0` (ASGI server)
  - `pydantic>=2.6.0` (data validation & schemas)
  - `numpy>=1.26.0` (vector operations & bootstrap resampling)
  - `scipy>=1.12.0` (`scipy.stats.ttest_rel`, `t.ppf` in `backend/app/evaluation/statistical_test.py:1-90`)
  - `httpx>=0.27.0` (async HTTP client for local Ollama calls and FastAPI test client)
  - `sentence-transformers>=2.7.0` (bi-encoder `all-MiniLM-L6-v2` and cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`)
  - `faiss-cpu>=1.8.0` (`faiss.IndexFlatIP` vector index)
  - `pytest>=8.0.0` and `anyio>=4.0.0` (test suite; `pytest-8.3.4`, `anyio-4.14.1` installed locally)
  - `pyproject.toml`: **not found**.
- **Frontend** (`frontend/package.json:1-24`):
  - JavaScript (ES Modules, `"type": "module"`) + React `^19.2.8`, `react-dom` `^19.2.8`
  - `vite` `^5.4.21`, `@vitejs/plugin-react` `^4.7.0`
  - `lucide-react` `^1.57.0` (UI icons)
  - `oxlint` `^1.81.0` (linter), `@types/react` `^19.2.18`, `@types/react-dom` `^19.2.7`
  - TypeScript config (`tsconfig.json`): **not found** (all frontend source files are `.js`/`.jsx`).

### Repository Tree (Top 3 Levels)
```text
Agentic-Self-Correcting-RAG/
├── .gitignore
├── README.md
├── backend/
│   ├── pytest.ini
│   ├── requirements.txt
│   ├── run.py
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── main.py
│   │   ├── schemas.py
│   │   ├── vector_store.py
│   │   ├── data/
│   │   │   ├── __init__.py
│   │   │   ├── distractor_corpus.py
│   │   │   ├── gold_benchmark.json
│   │   │   ├── latest_evaluation.json
│   │   │   ├── loader.py
│   │   │   └── ollama_llm_cache.json
│   │   ├── evaluation/
│   │   │   ├── __init__.py
│   │   │   ├── evaluator.py
│   │   │   ├── metrics.py
│   │   │   └── statistical_test.py
│   │   ├── graders/
│   │   │   ├── __init__.py
│   │   │   ├── base.py
│   │   │   ├── cross_encoder.py
│   │   │   ├── hybrid_cascade.py
│   │   │   ├── llm_grader.py
│   │   │   └── similarity_grader.py
│   │   └── pipeline/
│   │       ├── __init__.py
│   │       ├── crag_pipeline.py
│   │       └── generation.py
│   └── tests/
│       ├── __init__.py
│       ├── conftest.py
│       ├── test_api.py
│       ├── test_crag_pipeline.py
│       ├── test_evaluation.py
│       └── test_graders.py
└── frontend/
    ├── .gitignore
    ├── .oxlintrc.json
    ├── index.html
    ├── package.json
    ├── package-lock.json
    ├── vite.config.js
    ├── public/assets/
    └── src/
        ├── App.css
        ├── App.jsx
        ├── index.css
        ├── main.jsx
        ├── components/ (AcademicBanner.jsx, Header.jsx, Sidebar.jsx)
        ├── data/ (mockData.js)
        ├── services/ (api.js)
        └── views/ (AnalyticsView, DashboardView, DemoView, DocQAView, DocumentsView, EvaluationView, GoldLabelsView, ReportsView, ResultsView, SettingsView, StrategiesView)
```

### Entry Points to Run
- **Backend API**: `python backend/run.py` (`backend/run.py:1-5`, starts Uvicorn on `http://127.0.0.1:8000` with `reload=True`, targeting `app.main:app`). FastAPI `lifespan` calls `load_initial_corpora()` at startup (`backend/app/main.py:25-28`).
- **Frontend Web App**: `cd frontend && npm run dev` (`frontend/package.json:7`, Vite dev server on port `5173`, proxying `/api` to `http://localhost:8000` per `frontend/vite.config.js:8-14`). Production build: `npm run build`; lint: `npm run lint` (`frontend/package.json:8-9`).
- **Tests**: `cd backend && pytest -v` (`backend/pytest.ini:1-5`, `README.md:98-99`).

---

## 2. DATA

### Source Documents
All built-in corpora are **English**, hardcoded as Python lists of `DocumentChunk` objects in `backend/app/data/loader.py` and `backend/app/data/distractor_corpus.py`, plus dynamic plain-text uploads via `POST /api/doc-qa/upload` (`backend/app/main.py:250-284`).

| Corpus Group | Source File & Lines | Count (Chunks) | Total Text Size (Chars) | Avg Chars/Chunk |
| :--- | :--- | :---: | :---: | :---: |
| `hotpotqa` (base) | `backend/app/data/loader.py:8-189` | 30 | 7,407 | 246.9 |
| `hotpotqa` (distractors) | `backend/app/data/distractor_corpus.py:4-81` | 70 | 11,574 | 165.3 |
| `legal` (base) | `backend/app/data/loader.py:192-373` | 30 | 10,139 | 338.0 |
| `legal` (distractors) | `backend/app/data/distractor_corpus.py:84-161` | 70 | 17,816 | 254.5 |
| `report` | `backend/app/data/loader.py:376-431` | 9 | 4,921 | 546.8 |
| **Total Indexed Built-In** | Loaded in `load_initial_corpora()` (`loader.py:434-439`) | **209** | **51,857** | **248.1** |

- **Additional Data Files on Disk**:
  - `backend/app/data/gold_benchmark.json` (92,559 bytes): 120 hand-labelled query–chunk pairs (60 `hotpotqa`: 30 relevant / 30 irrelevant; 60 `legal`: 30 relevant / 30 irrelevant; 60 unique queries), loaded by `load_gold_benchmark()` (`backend/app/data/loader.py:441-449`).
  - `backend/app/data/ollama_llm_cache.json` (78,111 bytes): 441 cached `(model, query, passage)` judgements from local Ollama `qwen2.5:3b` (`backend/app/graders/llm_grader.py:12-44`).
  - `backend/app/data/latest_evaluation.json` (55,144 bytes): persisted full 4-strategy × 2-domain evaluation report (`backend/app/evaluation/evaluator.py:20, 234-250`).
  - `backend/app/data/ollama_gen_cache.json`: referenced in `backend/app/pipeline/generation.py:10`, currently **not found** on disk (generation cache is only populated when `use_live_ollama=True`).

### Chunking
- **Built-in corpora**: Pre-chunked manually into 1–3 sentence passages; no automated chunker or overlap splitter is applied to built-in data (`backend/app/data/loader.py:8-431`).
- **Uploaded custom documents (`POST /api/doc-qa/upload`, `backend/app/main.py:250-275`)**:
  - **Method**: Splits `request.doc_text` on double newlines (`"\n\n"`) keeping paragraphs with `len(p.strip()) > 30` (`main.py:255`); falls back to single newline (`"\n"`) with `len > 20` (`main.py:256-257`), or whole text as 1 chunk (`main.py:258-259`).
  - **Chunk size / overlap**: No fixed token/character chunk size or overlap in code (**not found**).
  - **Metadata kept**: `DocumentChunk` stores `chunk_id`, `text`, `domain`, `metadata` dict (`{"title", "source"}` for HotpotQA, `{"clause_type", "source"}` for Legal, `{"section", "title"}` for Report, `{"source": doc_name, "chunk_index": idx + 1}` for uploads), and optional `similarity_score` (`backend/app/schemas.py:8-13`, `main.py:267-273`).

### Document Samples (First 300 Characters of 3 Different Docs)
1. **`hp_chunk_001` (`hotpotqa`, `backend/app/data/loader.py:9-14`)**:
   > `The Roman Colosseum, originally named the Flavian Amphitheatre, was commissioned by Emperor Vespasian in AD 72 and completed under his successor Titus in AD 80. Situated east of the Roman Forum, it could hold an estimated 50,000 to 80,000 spectators.`
2. **`leg_chunk_001` (`legal`, `backend/app/data/loader.py:193-198`)**:
   > `Section 8.1 (Limitation of Liability Cap): In no event shall either party's aggregate cumulative liability arising out of or related to this Agreement exceed the total subscription fees actually paid by Customer to Vendor hereunder in the twelve (12) months immediately preceding the event giving ris`
3. **`rep_chunk_002` (`report`, `backend/app/data/loader.py:383-388`)**:
   > `Problem Statement: A known weakness of standard RAG pipelines is that they trust retrieval blindly: if the retrieved passages are irrelevant or incomplete, the model still generates a fluent, confident answer that may not be grounded in any real evidence (hallucination). Corrective RAG approaches ad`

---

## 3. RETRIEVAL

- **Embedding model & dimensions**: `all-MiniLM-L6-v2` via `sentence_transformers.SentenceTransformer` (`backend/app/config.py:25`, `backend/app/vector_store.py:17-33`). Produces L2-normalized `float32` vectors (`normalize_embeddings=True`, `vector_store.py:66-71`). Dimension is inferred dynamically from `dense_mat.shape[1]` (`vector_store.py:128`; `384` for `all-MiniLM-L6-v2`). Loads with `local_files_only=True` first, then falls back to network download (`vector_store.py:26-29`), and if `sentence_transformers` fails to load, falls back to an in-memory TF-IDF matrix (`vector_store.py:134-194`).
- **Vector store / index & storage location**: In-memory per-domain `faiss.IndexFlatIP(dim)` (exact inner product on L2-normalized vectors = cosine similarity) stored on the global singleton `vector_store` (`backend/app/vector_store.py:45-52, 127-131, 276`). **Not persisted to disk**; rebuilt in memory on server startup via `load_initial_corpora()` (`backend/app/main.py:25-28`). If `faiss` is not installed, falls back to `numpy.dot` (`vector_store.py:228-239`).
- **Top-k, filters, hybrid search, reranker**:
  - **Top-k**: Default `TOP_K = 4` (`backend/app/config.py:11`, `backend/app/vector_store.py:196`), overridable per API request (`backend/app/schemas.py:54, 59, 65`).
  - **Filters**: Domain-partitioned indices (`self.chunks[domain]`, `self.faiss_indices[domain]`); metadata filtering is **not found**.
  - **Hybrid search (BM25 + dense)**: **No** (dense-only when `SentenceTransformer` is available; TF-IDF is only an offline fallback in `vector_store.py:241-266`).
  - **Reranker**: **No separate reranker** prior to grading, though Strategy B (`cross-encoder/ms-marco-MiniLM-L-6-v2`) and Strategy D (`hybrid_cascade`) use a cross-encoder as a binary relevance grader/filter (`backend/app/graders/cross_encoder.py:13-29`, `backend/app/graders/hybrid_cascade.py:10-35`).
- **Query preprocessing / rewriting**:
  - Initial retrieval uses raw query text (`vector_store.retrieve(query=current_query, ...)` at `crag_pipeline.py:70`).
  - On corrective retries, `ResponseGenerator.reformulate_query()` strips stop-words and appends domain-specific bridge terms from `_SEMANTIC_SYNONYM_MAP` or fallback keyword lists (`backend/app/pipeline/generation.py:44-119`).

### Actual Retrieval Function (`backend/app/vector_store.py:196-266`)
```python
    def retrieve(self, query: str, domain: str, top_k: int = 4) -> List[DocumentChunk]:
        """
        Cosine similarity top-k retrieval using dense SentenceTransformer embeddings + FAISS.
        Returns DocumentChunk objects with .similarity_score populated from real cosine similarity.
        """
        domain_chunks = self.chunks.get(domain, [])
        if not domain_chunks or domain not in self.chunk_vectors:
            return []

        num_chunks = len(domain_chunks)
        k = min(top_k, num_chunks)

        q_dense = self._encode_texts_dense([query])
        if q_dense is not None:
            if domain in self.faiss_indices and faiss is not None:
                scores, indices = self.faiss_indices[domain].search(q_dense, k)
                results: List[DocumentChunk] = []
                for score, idx in zip(scores[0], indices[0]):
                    if idx < 0 or idx >= num_chunks:
                        continue
                    c = domain_chunks[int(idx)]
                    results.append(
                        DocumentChunk(
                            chunk_id=c.chunk_id,
                            text=c.text,
                            domain=c.domain,
                            metadata=c.metadata,
                            similarity_score=float(np.clip(score, 0.0, 1.0))
                        )
                    )
                return results

            sim_scores = np.clip(np.dot(self.chunk_vectors[domain], q_dense[0]), 0.0, 1.0)
            top_indices = np.argsort(sim_scores)[::-1][:k]
            return [
                DocumentChunk(
                    chunk_id=domain_chunks[idx].chunk_id,
                    text=domain_chunks[idx].text,
                    domain=domain_chunks[idx].domain,
                    metadata=domain_chunks[idx].metadata,
                    similarity_score=float(sim_scores[idx])
                )
                for idx in top_indices
            ]

        # TF-IDF fallback
        q_vec = self._embed_query_tfidf(query, domain)
        if q_vec is None:
            return [
                DocumentChunk(
                    chunk_id=c.chunk_id,
                    text=c.text,
                    domain=c.domain,
                    metadata=c.metadata,
                    similarity_score=0.0
                )
                for c in domain_chunks[:k]
            ]

        sim_scores = np.clip(np.dot(self.chunk_vectors[domain], q_vec), 0.0, 1.0)
        top_indices = np.argsort(sim_scores)[::-1][:k]
        return [
            DocumentChunk(
                chunk_id=domain_chunks[idx].chunk_id,
                text=domain_chunks[idx].text,
                domain=domain_chunks[idx].domain,
                metadata=domain_chunks[idx].metadata,
                similarity_score=float(sim_scores[idx])
            )
            for idx in top_indices
        ]
```

---

## 4. GENERATION

- **LLM(s) configured**: Local **Ollama** (`OLLAMA_LLM_MODEL = "qwen2.5:3b"`, `OLLAMA_BASE_URL = "http://localhost:11434"`, `backend/app/config.py:23-24`).
  - **Parameters when Ollama is called for generation** (`backend/app/pipeline/generation.py:196-206`): `temperature: 0.0`, `num_predict: 60` (max tokens), `num_ctx: 512`, `stream: False`, `keep_alive: "15m"`.
  - **CRITICAL BEHAVIOR**: `generate_answer_timed()` defaults to `use_live_ollama: bool = False` (`backend/app/pipeline/generation.py:166`), and `CRAGPipeline.execute()` does **not** pass `use_live_ollama=True` (`backend/app/pipeline/crag_pipeline.py:129-133`). Therefore, **in default execution and benchmark runs, answer generation does NOT call Ollama** — it runs `_extractive_synthesis()` (a deterministic lexical-overlap sentence extractor at `generation.py:121-150`) while still returning `gen_llm_calls = 1` (`generation.py:219`).
- **Prompt Templates**:
  - **System prompt**: **not found** (Ollama `/api/generate` is called with a single combined `prompt` string, no separate system message).
  - **User generation prompt** (`backend/app/pipeline/generation.py:184-192`, only executed when `use_live_ollama=True`):
    ```python
    context = "\n\n".join([f"[{c.chunk_id}]: {c.text}" for c in relevant_chunks])
    prompt = (
        "Answer the question concisely using ONLY the provided context.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer:"
    )
    ```
  - **Fallback response when `relevant_chunks` is empty** (`backend/app/pipeline/generation.py:173-178`):
    ```python
    fallback = (
        f"[Fallback Response] Retrieval and grading could not find verified relevant evidence "
        f"in the {domain} knowledge base after maximum retries. Grounded answer withheld to avoid hallucination."
    )
    ```
- **Context-window handling**: Explicit context truncation/budgeting is **not found**. All chunks in `relevant_chunks` (at most `top_k = 4` chunks) are joined verbatim (`generation.py:185`), and Ollama's `num_ctx` is hardcoded to `512` tokens (`generation.py:203`), meaning longer contexts would be silently truncated by Ollama if `use_live_ollama=True`.

---

## 5. SELF-CORRECTION LOOP

### Step-by-Step Description (`backend/app/pipeline/crag_pipeline.py:30-166`)
1. **Initialization** (`crag_pipeline.py:37-54`): Loads corpora if `vector_store.chunks` is empty, resolves `k = top_k or self.top_k` (default `4`), instantiates the selected grader via `get_grader(strategy)`, and sets `current_query = query`, `retries_count = 0`.
2. **Bounded Attempt Loop** (`for attempt in range(self.max_retries + 1):`, `crag_pipeline.py:59`, where `MAX_REFORMULATION_RETRIES = 2` -> **max 3 retrieval attempts**):
   - **Step 1 — Retrieve** (`crag_pipeline.py:70-74`): Calls `vector_store.retrieve(query=current_query, domain=domain, top_k=k)` and accumulates `total_retrieval_latency`.
   - **Step 2 — Grade** (`crag_pipeline.py:76-88`): Calls `await grader.grade_batch(query=query, chunks=candidate_chunks)` — notably always grading against the **original `query`** (not `current_query`) to prevent relevance drift. Filters `graded_relevant = [c for c, res in zip(candidate_chunks, grading_results) if res.is_relevant]`. Accumulates `total_grading_latency` and `total_llm_calls`.
   - **Step 3 — Sufficiency Check** (`crag_pipeline.py:101-102`): If `len(relevant_chunks) >= self.min_relevant` (`MIN_RELEVANT_CHUNKS = 1`, `config.py:18`), **breaks out of loop immediately**.
   - **Step 4 — Correction / Reformulation** (`crag_pipeline.py:105-123`): If `len(relevant_chunks) < 1` and `attempt < self.max_retries`, increments `retries_count`, calls `await generator.reformulate_query(original_query=query, attempt=retries_count, domain=domain)`, sets `current_query = new_query`, and loops to the next attempt.
3. **Final Generation / Fallback** (`crag_pipeline.py:128-140`): Calls `generator.generate_answer_timed(query=query, relevant_chunks=relevant_chunks, domain=domain)`. If all 3 attempts yielded 0 relevant chunks, returns the hardcoded `[Fallback Response]` string with `gen_llm_calls = 0` (`generation.py:172-178`).

### Mermaid Flow Diagram
```mermaid
flowchart TD
    START(["User Query q, Domain d, Strategy s"]) --> INIT["attempt = 0, current_query = q\nmax_retries = 2 (max 3 attempts)"]
    INIT --> RET["Step 1: Dense FAISS Retrieval\ncandidate_chunks = retrieve(current_query, d, top_k=4)"]
    RET --> GRADE["Step 2: Active Grader (A / B / C / D)\ngrade_batch(query=q, chunks=candidate_chunks)"]
    GRADE --> FILT["Filter relevant_chunks\nwhere res.is_relevant == True"]
    FILT --> SUFF{"len(relevant_chunks) >= 1?"}
    SUFF -->|"Yes"| GEN["Step 4: Grounded Synthesis\ngenerate_answer_timed(q, relevant_chunks)"]
    SUFF -->|"No"| MAXR{"attempt < max_retries (2)?"}
    MAXR -->|"Yes"| REFORM["Step 3: Reformulate Query (0 LLM calls)\ncurrent_query = reformulate_query(q, attempt, d)"]
    REFORM --> NEXT["attempt += 1"]
    NEXT --> RET
    MAXR -->|"No (Exhausted)"| FALLBACK["Return Hardcoded Fallback Abstention\n(0 generation LLM calls)"]
    GEN --> OUT(["Return PipelineResponse + Trace + Latencies"])
    FALLBACK --> OUT
```

### Triggers, Thresholds, and Grader Strategies
- **Trigger**: `len(relevant_chunks) < settings.MIN_RELEVANT_CHUNKS` (`1` chunk, `backend/app/config.py:18`, `crag_pipeline.py:101`).
- **Four interchangeable graders** (all implement `BaseGrader` in `backend/app/graders/base.py:5-31`):
  1. **Strategy A (`llm`, `backend/app/graders/llm_grader.py:47-179`)**: Checks `ollama_llm_cache.json` first (`lines 97-112`); on cache miss, calls Ollama `qwen2.5:3b` (`temperature=0.0`, `num_predict=4`, `num_ctx=512`, `lines 120-137`). Parses first token `startswith("yes")` (`line 145`), assigning `score = 0.90` (yes) or `0.10` (no) (`line 146`). On connection error, falls back to `_fallback_semantic_judge()` (unigram keyword overlap ratio * 0.85 vs. `threshold=0.50`, `lines 69-94, 167-179`).
  2. **Strategy B (`cross_encoder`, `backend/app/graders/cross_encoder.py:37-120`)**: Runs `cross-encoder/ms-marco-MiniLM-L-6-v2` on `(query, chunk.text)`, applies clamped sigmoid `1 / (1 + exp(-x))` (`lines 32-34, 65-66`), relevant if `score >= 0.50` (`CROSS_ENCODER_THRESHOLD`, `config.py:13`). Falls back to unigram/bigram overlap sigmoid if model unavailable (`lines 46-57`).
  3. **Strategy C (`similarity_threshold`, `backend/app/graders/similarity_grader.py:8-40`)**: Checks `chunk.similarity_score >= 0.45` (`SIMILARITY_THRESHOLD`, `config.py:12`) with 0 LLM calls.
  4. **Strategy D (`hybrid_cascade`, `backend/app/graders/hybrid_cascade.py:10-112`)**:
     - Stage 1: If `cos_sim < 0.30` (`CASCADE_COSINE_MIN`, `config.py:15`) -> immediate reject (`0` LLM calls).
     - Stage 2: Runs `CrossEncoderGrader`; if `s_B >= 0.65` (`CASCADE_CE_HIGH`) -> immediate accept; if `s_B <= 0.35` (`CASCADE_CE_LOW`) -> immediate reject (`0` LLM calls).
     - Stage 3: Only if `0.35 < s_B < 0.65`, escalates to `LLMGrader` and computes `ensemble_score = 0.55 * s_B + 0.45 * s_A`, relevant if `>= 0.50` (`lines 91-106`).
- **What the correction does**: Only rewrites the query via lexical synonym/bridge injection (`generation.py:86-119`) and re-retrieves from the same in-memory FAISS index. **No web search fallback**, **no LLM-based query rewriting**, and **no answer regeneration/critique step** after generation.
- **Stopping criteria**: Breaks when `len(relevant_chunks) >= 1` OR after `max_retries + 1` = **3 total attempts** (`crag_pipeline.py:59, 101-105`).

### Actual Grader Prompt (`backend/app/graders/llm_grader.py:59-67`)
```python
    def _build_prompt(self, query: str, passage: str) -> str:
        return (
            "You are judging whether a retrieved document passage contains information "
            "that helps answer a user question.\n\n"
            f"Question: {query}\n\n"
            f"Passage: {passage}\n\n"
            "Does this passage contain relevant evidence to help answer the question? "
            "Answer with ONLY one word: yes or no."
        )
```

### Actual Loop Code (`backend/app/pipeline/crag_pipeline.py:59-135`)
```python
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

            # Step 1: Retrieval from Dense Vector Store (using current/reformulated query)
            t_ret0 = time.perf_counter()
            candidate_chunks = vector_store.retrieve(query=current_query, domain=domain, top_k=k)
            ret_ms = (time.perf_counter() - t_ret0) * 1000.0
            total_retrieval_latency += ret_ms
            all_retrieved_chunks = candidate_chunks

            # Step 2: Relevance Grading via pluggable strategy
            # Always grade candidate chunks against the original user question to prevent relevance drift
            grading_results = await grader.grade_batch(query=query, chunks=candidate_chunks)
            all_grading_results = grading_results

            attempt_grading_latency = sum(r.latency_ms for r in grading_results)
            total_grading_latency += attempt_grading_latency
            total_llm_calls += sum(r.llm_calls_made for r in grading_results)

            # Filter relevant chunks
            graded_relevant: List[DocumentChunk] = [
                c for c, res in zip(candidate_chunks, grading_results) if res.is_relevant
            ]
            relevant_chunks = graded_relevant

            trace.append(PipelineTraceStep(
                step=f"Grading Phase {attempt + 1}",
                details={
                    "strategy": strategy,
                    "total_chunks_graded": len(candidate_chunks),
                    "relevant_count": len(graded_relevant),
                    "grading_results": [r.model_dump() for r in grading_results]
                }
            ))

            # Step 3: Check if sufficiency condition is met
            if len(relevant_chunks) >= self.min_relevant:
                break

            # If insufficient evidence and retries remain, trigger correction loop
            if attempt < self.max_retries:
                retries_count += 1
                new_query, reform_llm_calls = await generator.reformulate_query(
                    original_query=query,
                    attempt=retries_count,
                    domain=domain
                )
                total_llm_calls += reform_llm_calls
                reformulated_queries.append(new_query)
                current_query = new_query

                trace.append(PipelineTraceStep(
                    step=f"Query Reformulation {retries_count}",
                    details={
                        "reason": f"Only {len(graded_relevant)} relevant chunks found (minimum required: {self.min_relevant})",
                        "reformulated_query": new_query
                    }
                ))
```

### Known Limitations Visible in the Loop Code
1. **0% Retry Rescue Rate in Practice**: In `latest_evaluation.json`, `retry_rescue_rate` is `0.0` across every strategy and domain. Because `reformulate_query()` uses a static dictionary (`_SEMANTIC_SYNONYM_MAP`) and `all-MiniLM-L6-v2` already surfaces the gold chunk on Attempt 1, retries are only ever triggered by Strategy A (`llm`) falsely rejecting valid chunks — and re-retrieving similar chunks yields the same rejection.
2. **Same Model for Judge and Generator**: Both `LLMGrader` and `ResponseGenerator` share `settings.OLLAMA_LLM_MODEL` (`qwen2.5:3b`, `config.py:24`, `llm_grader.py:57`, `generation.py:84`).
3. **No Post-Generation Hallucination/Faithfulness Check**: Once `relevant_chunks` passes grading, generation runs once with no answer-level critique or regeneration loop.
4. **No Duplicate Chunk Deduplication Across Attempts**: `all_retrieved_chunks` and `all_grading_results` are overwritten on each attempt (`crag_pipeline.py:74, 79`), so prior attempts' chunks are discarded rather than pooled, and if `reformulate_query` returns the same top-k chunks, the LLM grader re-grades them (hitting cache if previously seen).
5. **Infinite Loop Risk**: Protected by `range(self.max_retries + 1)` (`crag_pipeline.py:59`), so infinite loops cannot occur unless `MAX_REFORMULATION_RETRIES` is misconfigured to an unbounded value.

---

## 6. EXISTING EVALUATION

### Datasets, Benchmarks, and Test Files
- **Gold Benchmark**: `backend/app/data/gold_benchmark.json` — 120 hand-labelled `(query, chunk_text, ground_truth_relevance, ground_truth_answer)` items (60 `hotpotqa`, 60 `legal`; 30 positive + 30 negative per domain; 60 unique queries).
- **Evaluation Engine**: `backend/app/evaluation/evaluator.py` (evaluates direct grading accuracy + 19-point threshold sweeps + ROC-AUC/PR-AUC + end-to-end CRAG pipeline + paired `ttest_rel`, 2,000-iteration bootstrap, Cohen's `d_z`, and Holm–Bonferroni correction).
- **Notebooks**: **not found**.
- **Test Files** (`backend/tests/`):
  - `backend/tests/conftest.py` (custom `pytest_pyfunc_call` asyncio runner)
  - `backend/tests/test_api.py` (6 API endpoint tests)
  - `backend/tests/test_crag_pipeline.py` (2 end-to-end pipeline tests)
  - `backend/tests/test_evaluation.py` (4 metrics, paired t-test/bootstrap, gold-benchmark leakage, and study tests)
  - `backend/tests/test_graders.py` (3 grader unit tests — note: no dedicated unit test for `hybrid_cascade` yet)

### Recorded Metrics (`backend/app/data/latest_evaluation.json`, timestamp `2026-11-23 14:46:05 UTC`, `total_gold_pairs = 120`, 24 statistical tests, 8 threshold sweep curves)

| Domain | Strategy | Prec | Rec | Grade F1 | Acc | Spec | ROC-AUC | PR-AUC | Ans Token F1 | Strict EM | Cont EM | Retry Rate | Grade Lat (ms) | Total Lat (ms) | LLM Calls/Q |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hotpotqa` | `llm` | 0.8462 | 0.7333 | 0.7857 | 0.8000 | 0.8667 | 0.8000 | 0.7523 | 0.4450 | 0.2000 | 0.7333 | 0.2667 | 1924.19 | 14602.34 | 6.87 |
| `hotpotqa` | `cross_encoder` | 0.7692 | 1.0000 | 0.8696 | 0.8500 | 0.7000 | 1.0000 | 1.0000 | 0.4749 | 0.1000 | 0.9667 | 0.0000 | 30.34 | 100.26 | 1.00 |
| `hotpotqa` | `similarity_threshold` | 0.6667 | 1.0000 | 0.8000 | 0.7500 | 0.5000 | 0.9811 | 0.9773 | 0.3895 | 0.0667 | 0.9333 | 0.0000 | 0.0006 | 0.42 | 1.00 |
| `hotpotqa` | `hybrid_cascade` | 0.7895 | 1.0000 | 0.8824 | 0.8667 | 0.7333 | 1.0000 | 1.0000 | 0.4838 | 0.1000 | 0.9667 | 0.0000 | 92.62 | 745.49 | 1.23 |
| `legal` | `llm` | 1.0000 | 0.4667 | 0.6364 | 0.7333 | 1.0000 | 0.7333 | 0.8325 | 0.3018 | 0.0667 | 0.4667 | 0.5000 | 1822.74 | 18993.72 | 8.50 |
| `legal` | `cross_encoder` | 0.7317 | 1.0000 | 0.8451 | 0.8167 | 0.6333 | 1.0000 | 1.0000 | 0.3419 | 0.0000 | 0.9667 | 0.0000 | 31.52 | 119.22 | 1.00 |
| `legal` | `similarity_threshold` | 0.6250 | 1.0000 | 0.7692 | 0.7000 | 0.4000 | 0.9844 | 0.9827 | 0.2612 | 0.0000 | 0.9667 | 0.0000 | 0.0006 | 0.64 | 1.00 |
| `legal` | `hybrid_cascade` | 0.7317 | 1.0000 | 0.8451 | 0.8167 | 0.6333 | 1.0000 | 1.0000 | 0.3578 | 0.0000 | 0.9667 | 0.0000 | 121.60 | 1256.80 | 1.47 |

- **Selected Paired Statistical Tests on Answer Token F1** (`latest_evaluation.json`):
  - `cross_encoder` vs `similarity_threshold` (`hotpotqa`): `diff = +0.0853`, `t = 3.1574`, `p = 0.0037`, `p_holm = 0.0333`, `boot_p = 0.0`, `d = 0.5765` (significant).
  - `hybrid_cascade` vs `similarity_threshold` (`hotpotqa`): `diff = +0.0943`, `t = 3.5059`, `p = 0.0015`, `p_holm = 0.015`, `boot_p = 0.0`, `d = 0.6401` (significant).
  - `cross_encoder` vs `similarity_threshold` (`legal`): `diff = +0.0807`, `t = 3.7403`, `p = 0.00081`, `p_holm = 0.00891`, `boot_p = 0.0`, `d = 0.6829` (significant).
  - `hybrid_cascade` vs `similarity_threshold` (`legal`): `diff = +0.0966`, `t = 4.1816`, `p = 0.00024`, `p_holm = 0.00288`, `boot_p = 0.0`, `d = 0.7635` (significant).

### Test Execution Result
- **Command**: `cd backend && pytest -v` (free, local, zero paid API calls).
- **Result**: **15 passed, 0 failed** (2 deprecation warnings from `starlette` / `dateutil`) in `64.47s`.

---

## 7. CONFIG AND OPERATIONS

### Config Files and Environment Variables
- **Config files**: `backend/app/config.py`, `backend/pytest.ini`, `backend/requirements.txt`, `frontend/package.json`, `frontend/vite.config.js`, `frontend/.oxlintrc.json`, `.gitignore`, `frontend/.gitignore`. (`.env` files: **not found**.)
- **Environment variables (names only; no secrets found in repo)**:
  - `OLLAMA_BASE_URL` (default `http://localhost:11434`, `backend/app/config.py:23`)
  - `OLLAMA_LLM_MODEL` (default `qwen2.5:3b`, `backend/app/config.py:24`)
  - `EMBEDDING_MODEL` (default `all-MiniLM-L6-v2`, `backend/app/config.py:25`)
  - `CROSS_ENCODER_MODEL` (default `cross-encoder/ms-marco-MiniLM-L-6-v2`, `backend/app/config.py:26`)
  - `VITE_API_BASE_URL` (default `''`, `frontend/src/services/api.js:4`)

### Hardcoded Values That Should Be Configurable
- CORS `allow_origins=["*"]` (`backend/app/main.py:40`).
- Ollama timeouts (`connect=1.0, read=25.0` in `llm_grader.py:119`; `read=20.0` in `generation.py:194`), `num_predict=4`/`60`, `num_ctx=512`, `keep_alive="15m"` (`llm_grader.py:127-132`, `generation.py:202-203`).
- LLM score mapping (`0.90` / `0.10`, `llm_grader.py:146`) and Hybrid Cascade ensemble weights (`0.55 * s_b + 0.45 * s_a`, `hybrid_cascade.py:94`).
- `use_live_ollama=False` default in `ResponseGenerator.generate_answer_timed()` (`generation.py:166`).
- Bootstrap random seed `seed=42` (`statistical_test.py:12`) and Uvicorn host/port `127.0.0.1:8000` (`backend/run.py:5`).
- `TOP_K`, thresholds, `MIN_RELEVANT_CHUNKS`, `MAX_REFORMULATION_RETRIES`, and `BOOTSTRAP_ITERATIONS` are Pydantic defaults in `config.py:11-20` with no `os.getenv()` binding.

### Logging, Tracing, Caching, Async/Batching, Error Handling
- **Logging / Observability**: Python `logging` / OpenTelemetry / structured logs: **not found** (only one `print()` in `backend/run.py:4`). Per-request execution traces are returned in JSON via `PipelineResponse.pipeline_trace` (`crag_pipeline.py:44-160`).
- **Caching**:
  - Embedding vector cache in RAM: `VectorStore._text_vec_cache` (`vector_store.py:51, 63-74`).
  - Persistent disk JSON cache for LLM grader: `backend/app/data/ollama_llm_cache.json` keyed by SHA-256 of `model||query||passage` (`llm_grader.py:12-44, 97-112, 148-154`).
  - Persistent disk JSON cache for LLM generator: `ollama_gen_cache.json` (`generation.py:10-42`), unused while `use_live_ollama=False`.
- **Async / Batching**: Endpoints and `grade()`/`grade_batch()` are `async def`, but `grade_batch()` iterates **sequentially** (`for chunk in chunks: await self.grade(...)` in `base.py:27-30`, `cross_encoder.py:99-102`, `hybrid_cascade.py:108-111`) instead of batching PyTorch inference or using `asyncio.gather()`.
- **Error Handling & Retries**: Silent `except Exception: pass` on cache load/save (`llm_grader.py:25-26, 38-39`, `generation.py:24-25, 36-37`, `evaluator.py:252-253`). HTTP/model failures fall back silently to lexical overlap scorers (`llm_grader.py:138-139, 167`, `cross_encoder.py:27-29, 68-69`, `vector_store.py:31-33, 241`). No HTTP retry/backoff library for Ollama calls.

---

## 8. GIT HISTORY

### Last 20 Commits (Repo Has 5 Total Commits)
| Hash | Date | Message |
| :--- | :--- | :--- |
| `d8cb16d` | 2026-11-23 | Add Strategy D Hybrid Cascade Grader, ROC-AUC/PR-AUC threshold sweeps, and 200-chunk expanded corpus |
| `add58df` | 2026-11-15 | Implement full comparative evaluation of relevance-grading strategies across HotpotQA and Legal domains |
| `b8ae371` | 2026-11-10 | Combine antigravity web app into main and remove Streamlit/extra files |
| `61533a3` | 2026-10-14 | Update Agentic Self-Correcting RAG project |
| `f983e48` | 2026-10-02 | Initial commit: Self-Correcting Agentic RAG implementation and comparison study |

### Open TODOs / FIXMEs
- **not found** (0 matches for `TODO`, `FIXME`, `XXX`, or `HACK` across all `.py`, `.js`, `.jsx`, `.md` files).

### Documentation (`README.md`)
- `README.md` (`lines 1-109`) describes the 3-strategy study (pre-`d8cb16d`) and links to `docs/Research_Paper_Draft.md` (`README.md:45, 82`), which was deleted in commit `d8cb16d` (broken link).

---

## 9. GAPS AND OBSERVATIONS

1. **Answer Generation Reports 1 LLM Call Without Calling an LLM**: `generate_answer_timed()` defaults to `use_live_ollama=False` (`generation.py:166`), running heuristic sentence extraction in `~0.1–0.3 ms` while returning `gen_llm_calls = 1` (`generation.py:219`). This causes `latest_evaluation.json` to report `avg_total_latency_ms = 0.42 ms` alongside `avg_llm_calls_per_query = 1.0` for `similarity_threshold`.
2. **Holm–Bonferroni Flag Bug**: `apply_holm_bonferroni()` (`backend/app/evaluation/statistical_test.py:140-147`) computes `comp.p_value_holm`, but line `146` still sets `comp.statistically_significant = bool(comp.p_value < alpha)` using the **unadjusted** `p_value` instead of `p_value_holm`, and does not append the adjusted p-value note claimed in its docstring (`line 134`).
3. **Stale `README.md` & Broken Doc Link**: `README.md` still documents 3 strategies and 60 chunks (before Strategy D and the 200-chunk corpus in `d8cb16d`) and references deleted `docs/Research_Paper_Draft.md`.
4. **In-Memory Non-Persistent Vector Store & Synchronous Disk Writes**: Uploaded documents (`POST /api/doc-qa/upload`) are lost on server restart. `save_llm_cache()` writes the entire JSON cache synchronously on every uncached LLM call (`llm_grader.py:154`), risking corruption under concurrent requests.
5. **Frontend Strategy D UI Coverage**: `frontend/src/data/mockData.js` and `frontend/src/services/api.js` were updated for Strategy D (`hybrid_cascade`), but `frontend/src/App.jsx:23` still says `"All 3 relevance-grading models initialized"`, and `StrategiesView.jsx:53-57` / `StrategiesView.jsx:65` still reference "three strategies" and have no dedicated icon case for `hybrid_cascade`.
6. **Test Coverage Gap**: `backend/tests/test_graders.py` and `backend/tests/test_crag_pipeline.py` do not yet test `hybrid_cascade` directly or `compute_roc_pr_auc()` / `compute_threshold_sweep()`.
7. **Could Not Determine Without Runtime/Owner Input**:
   - Whether a live Ollama server with `qwen2.5:3b` is expected to be running in deployment (Vercel hosts only the static Vite frontend; no backend deployment config such as `Dockerfile`, `render.yaml`, or `Procfile` was found).
   - Whether `frontend/src/views/ResultsView.jsx` and `DemoView.jsx` render all 4 strategies cleanly without layout overflow (not visually rendered in this read-only audit).

---

## 10. QUESTIONS FOR THE OWNER

1. **Primary Goal**: Is this repo intended primarily as a finished academic viva demo, or are you actively preparing it for peer-reviewed publication / production deployment?
2. **Live LLM Generation vs. Extractive Synthesis**: Should `use_live_ollama=True` be enabled by default (with cached real generation latencies in `ollama_gen_cache.json`) so downstream answers and latencies reflect actual LLM generation rather than heuristic sentence extraction?
3. **Backend Hosting & Latency/Cost Budget**: Do you plan to deploy the FastAPI + FAISS + Cross-Encoder backend (e.g., on Hugging Face Spaces / Docker / Render), and what are your target latency (ms/query) and per-query LLM call limits?
4. **Error Cost Asymmetry**: For your target use case (especially Legal contracts), which failure hurts more — **false positives** (admitting irrelevant clauses that risk hallucinated legal advice) or **false negatives** (over-rejecting valid clauses and returning `[Fallback Response]`)?
5. **Statistical Strictness**: Should `statistically_significant` in `statistical_test.py:146` be gated strictly on `p_value_holm < 0.05` (family-wise error control) rather than raw `p_value < 0.05`?
6. **Corpus Expansion & Real Retry Testing**: Do you want to add harder vocabulary-mismatch / multi-hop queries where Attempt 1 actually misses the gold chunk so the corrective retry loop's `retry_rescue_rate` can be measured above `0.0%`?
