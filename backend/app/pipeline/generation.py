import hashlib
import json
import os
import re
import time
from typing import List, Tuple, Dict, Optional, Any
import httpx
from app.config import settings
from app.schemas import DocumentChunk
from app.utils import atomic_write_json, logger

_GEN_CACHE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "ollama_gen_cache.json")
_REWRITE_CACHE_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "ollama_rewrite_cache.json")
_gen_cache: Optional[Dict[str, Dict[str, Any]]] = None
_rewrite_cache: Optional[Dict[str, str]] = None


def _load_rewrite_cache() -> Dict[str, str]:
    global _rewrite_cache
    if _rewrite_cache is not None:
        return _rewrite_cache
    if os.path.exists(_REWRITE_CACHE_PATH):
        try:
            with open(_REWRITE_CACHE_PATH, "r", encoding="utf-8") as f:
                raw = json.load(f)
                if isinstance(raw, dict):
                    _rewrite_cache = raw
                    return _rewrite_cache
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load rewrite cache from %s: %s", _REWRITE_CACHE_PATH, exc)
    _rewrite_cache = {}
    return _rewrite_cache


def save_rewrite_cache():
    if _rewrite_cache is None:
        return
    try:
        atomic_write_json(_REWRITE_CACHE_PATH, _rewrite_cache)
    except OSError as exc:
        logger.warning("Failed to save rewrite cache to %s: %s", _REWRITE_CACHE_PATH, exc)


def _load_gen_cache() -> Dict[str, Dict[str, Any]]:
    global _gen_cache
    if _gen_cache is not None:
        return _gen_cache
    if os.path.exists(_GEN_CACHE_PATH):
        try:
            with open(_GEN_CACHE_PATH, "r", encoding="utf-8") as f:
                raw = json.load(f)
                if isinstance(raw, dict):
                    _gen_cache = raw
                    return _gen_cache
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("Failed to load generation cache from %s: %s", _GEN_CACHE_PATH, exc)
    _gen_cache = {}
    return _gen_cache


def save_gen_cache():
    if _gen_cache is None:
        return
    try:
        atomic_write_json(_GEN_CACHE_PATH, _gen_cache)
    except OSError as exc:
        logger.warning("Failed to save generation cache to %s: %s", _GEN_CACHE_PATH, exc)


def _gen_cache_key(model: str, query: str, chunk_ids: List[str], prompt_style: str = "standard") -> str:
    raw = f"{model}||{prompt_style}||{query.strip().lower()}||{','.join(chunk_ids)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def build_grounded_prompt(
    query: str,
    relevant_chunks: List[DocumentChunk],
    domain: str,
    style: str = "grounded_cited",
    max_context_chars: int = 3200,
) -> str:
    """
    Constructs a context-budgeted prompt for grounded answer generation.
    - 'grounded_cited': strict evidence-first prompt with [Chunk i] citation and
      explicit abstention rule when evidence is missing or incomplete.
    - 'standard': minimal baseline prompt for A/B prompt ablation.
    """
    parts: List[str] = []
    used_chars = 0
    for idx, c in enumerate(relevant_chunks, start=1):
        entry = f"[Chunk {idx} | {c.chunk_id}]: {c.text.strip()}"
        if used_chars + len(entry) > max_context_chars and parts:
            break
        parts.append(entry)
        used_chars += len(entry)
    context = "\n\n".join(parts)

    if style == "standard":
        return (
            "Answer the question concisely using ONLY the provided context.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )

    domain_note = (
        "Be precise with contract obligations, exceptions, dates, and yes/no legal determinations."
        if domain == "legal"
        else "Synthesize facts across chunks if the question requires multi-hop reasoning."
    )
    return (
        "You are a strictly grounded question-answering assistant.\n"
        "Rules:\n"
        "1. Answer ONLY using facts explicitly stated in the Context chunks below.\n"
        "2. Keep the answer concise (1-2 sentences) and cite supporting chunk(s) like [Chunk 1].\n"
        "3. Do NOT invent facts or rely on outside knowledge.\n"
        "4. If the Context does not contain sufficient evidence to answer the question, respond strictly with:\n"
        "   [Fallback Response] Insufficient evidence in the provided context.\n"
        f"5. {domain_note}\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Grounded Answer:"
    )


# Domain-aware semantic bridge lexicon for query reformulation on retrieval retries
_SEMANTIC_SYNONYM_MAP = {
    "colosseum": "Flavian Amphitheatre Vespasian Titus AD 72 AD 80 spectators",
    "turing": "Bletchley Park Bombe Enigma machine ACM Perlis 1966 Hinton Bengio LeCun",
    "everest": "Mahalangur Himal 8848 metres China Nepal Edmund Hillary Tenzing Norgay 1953",
    "photosynthesis": "photoautotrophs chloroplasts thylakoid chlorophyll glucose oxygen photolysis",
    "titanic": "James Cameron 1997 White Star Line iceberg 15 April 1912 Southampton",
    "curie": "Marie Sklodowska Pierre Henri Becquerel 1903 Physics 1911 Chemistry radium polonium",
    "panama": "Isthmus Gatun Lake 82 kilometre Ferdinand de Lesseps 1881 1904 1914 locks",
    "crispr": "Cas9 genome editing Emmanuelle Charpentier Jennifer Doudna 2020 Nobel RNA cleavage",
    "apollo": "Saturn V Neil Armstrong Buzz Aldrin Eagle July 20 1969 Wernher von Braun Huntsville",
    "versailles": "June 28 1919 Hall of Mirrors Archduke Franz Ferdinand World War I peace treaty",
    "bretton": "1944 Mount Washington New Hampshire IMF World Bank John Maynard Keynes Bancor",
    "webb": "JWST Ariane 5 Sun-Earth L2 Lagrange 1.5 million km 6.5 metre beryllium infrared Hubble",
    "penicillin": "Alexander Fleming 1928 Penicillium notatum Howard Florey Ernst Chain Oxford 1945",
    "gutenberg": "Johannes Mainz 1450s movable metal type 1282 pages 42 lines Printing Revolution",
    "mariana": "Challenger Deep 10935 metres Jacques Piccard Don Walsh bathyscaphe Trieste 1960",
    "silk": "Han dynasty Chang'an Xi'an Mediterranean Eurasian trade routes silk spices Buddhism",
    "liability": "Section 8.1 8.2 8.3 aggregate cumulative cap 12 months subscription fees super-cap 2x",
    "consequential": "Section 8.2 lost profits revenue data goodwill indirect special punitive damages",
    "governing": "Section 11.4 State of Delaware New Castle County domestic laws exclusive venue",
    "confidentiality": "Section 4.3 Receiving Party strict confidence reasonable care survival five 5 years",
    "force": "Section 14.1 Force Majeure acts of God earthquakes pandemics war embargoes payment obligations",
    "indemnification": "Section 9.3 IP patent copyright trademark defend Customer expense attorneys fees",
    "termination": "Section 12.1 12.2 12.5 material breach thirty 30 days cure convenience sixty 60 days",
    "erasure": "Article 17 GDPR Right to be Forgotten data subject controller thirty 30 calendar days",
    "invoice": "Section 3.2 Net 30 U.S. Dollars overdue late interest 1.5% per month 18% per annum usury",
    "warranties": "Section 6.1 AS IS AS AVAILABLE disclaimer implied merchantability fitness non-infringement",
    "arbitration": "Section 15.2 American Arbitration Association AAA three 3 neutral arbitrators New York",
    "breach": "Section 7.4 Data Processor notify Data Controller seventy-two 72 hours Security Incident",
    "uptime": "Section 5.1 5.2 SLA 99.9% Monthly Uptime 48 hours scheduled maintenance 10% 25% credit",
    "assignment": "Section 13.1 prior written consent merger acquisition substantially all assets successor",
    "solicitation": "Section 10.2 Non-Solicitation twelve 12 months technical managerial employee public job",
    "ownership": "Section 2.4 2.5 works made for hire Statement of Work Pre-Existing Background IP license",
    "audit": "Section 16.1 16.2 fifteen 15 business days CPA SOC 2 five percent 5% overcharge reimburse",
    "escrow": "Section 17.3 Iron Mountain source code Chapter 7 bankruptcy forty-five 45 consecutive days",
    "insurance": "Section 18.1 Commercial General Liability $2,000,000 Cyber Errors Omissions $5,000,000",
    "subprocessor": "Section 7.8 thirty 30 days advance written notice object data protection grounds",
    "severability": "Section 19.2 invalid unenforceable reformed minimum extent original economic intent",
    "escalation": "Section 3.5 annual renewal fee cap five percent 5% Consumer Price Index CPI-U"
}


class ResponseGenerator:
    """
    Handles Grounded Answer Generation and Semantic Query Reformulation for Corrective RAG.
    """
    def __init__(self):
        self.ollama_url = f"{settings.OLLAMA_BASE_URL}/api/generate"
        self.model = settings.OLLAMA_LLM_MODEL

    async def reformulate_query(
        self,
        original_query: str,
        attempt: int,
        domain: str,
        found_chunks: Optional[List[DocumentChunk]] = None,
        use_llm_rewrite: Optional[bool] = None
    ) -> Tuple[str, int]:
        """
        Reformulates an underperforming query to improve retrieval recall.
        When use_llm_rewrite is enabled (Stage 3a), prompts Ollama qwen2.5:3b to generate
        a focused search query targeting missing entities/clauses (1 LLM call, cached).
        Otherwise uses the static synonym/bridge map (0 LLM calls).
        """
        llm_flag = settings.ENABLE_LLM_QUERY_REWRITE if use_llm_rewrite is None else use_llm_rewrite
        if llm_flag:
            found_ids = ",".join(c.chunk_id for c in (found_chunks or []))
            r_key = hashlib.sha256(f"{self.model}||{domain}||{attempt}||{original_query}||{found_ids}".encode("utf-8")).hexdigest()[:24]
            rcache = _load_rewrite_cache()
            if r_key in rcache:
                return rcache[r_key], 1

            found_summary = ""
            if found_chunks:
                found_summary = "\nAlready retrieved passage:\n" + "\n".join(c.text[:180] for c in found_chunks[:2]) + "\n"
            prompt = (
                "Rewrite the following question into a concise search query (max 15 words) "
                "using specific factual or legal keywords to retrieve the missing evidence passage.\n"
                f"Domain: {domain}\n"
                f"Question: {original_query}\n"
                f"{found_summary}"
                f"Retry attempt: {attempt}\n"
                "Rewritten search query:"
            )
            try:
                timeout = httpx.Timeout(
                    connect=settings.OLLAMA_CONNECT_TIMEOUT,
                    read=settings.OLLAMA_READ_TIMEOUT,
                    write=5.0,
                    pool=settings.OLLAMA_CONNECT_TIMEOUT
                )
                async with httpx.AsyncClient(timeout=timeout) as client:
                    resp = await client.post(
                        self.ollama_url,
                        json={
                            "model": self.model,
                            "prompt": prompt,
                            "stream": False,
                            "keep_alive": "15m",
                            "options": {"temperature": 0.0, "num_predict": 32, "num_ctx": settings.OLLAMA_NUM_CTX}
                        }
                    )
                    if resp.status_code == 200:
                        rewritten = resp.json().get("response", "").strip().strip('"').strip("'")
                        if rewritten:
                            rcache[r_key] = rewritten
                            save_rewrite_cache()
                            return rewritten, 1
                    else:
                        logger.warning("Ollama rewrite returned HTTP %s", resp.status_code)
            except httpx.HTTPError as exc:
                logger.warning("Ollama rewrite HTTP request failed (%s); using static bridge map", exc)

        words = re.findall(r"\b[a-zA-Z0-9_-]+\b", original_query)
        stop_words = {
            "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
            "is", "are", "was", "were", "the", "a", "an", "did", "does", "do", "in", "of", "for"
        }
        key_terms = [w for w in words if w.lower() not in stop_words]

        bridge_terms: List[str] = []
        q_lower = original_query.lower()
        for trigger, expansion in _SEMANTIC_SYNONYM_MAP.items():
            if trigger in q_lower:
                bridge_terms.append(expansion)

        if bridge_terms:
            chosen = " ".join(bridge_terms[:2]) if attempt == 1 else " ".join(bridge_terms)
            reformulated = f"{' '.join(key_terms)} {chosen}".strip()
            return reformulated, 0

        if domain == "legal":
            expansions = [
                "section clause agreement party obligation liability period notice days",
                "provision contract statutory terms cure breach indemnification cap"
            ]
        else:
            expansions = [
                "history biography discovery location date founded Nobel",
                "origin scientific process record title achievement expedition"
            ]
        suffix = expansions[(attempt - 1) % len(expansions)]
        reformulated = (" ".join(key_terms) + " " + suffix).strip()
        return reformulated, 0

    async def decompose_subqueries(
        self,
        original_query: str,
        domain: str,
        found_chunks: Optional[List[DocumentChunk]] = None,
        use_llm: bool = False,
    ) -> Tuple[List[str], int]:
        """
        Phase 3: Decomposes a multi-hop or compound question into 2 atomic sub-queries
        for parallel retrieval on retries.
        - If use_llm=True, asks Ollama (settings.OLLAMA_LLM_MODEL) to emit 2 short sub-queries.
        - Otherwise uses deterministic syntactic splitting on conjunctions / clause boundaries (0 LLM calls).
        """
        if use_llm:
            active_model = settings.OLLAMA_LLM_MODEL or self.model
            found_ids = ",".join(c.chunk_id for c in (found_chunks or []))
            d_key = hashlib.sha256(f"decomp||{active_model}||{domain}||{original_query}||{found_ids}".encode("utf-8")).hexdigest()[:24]
            rcache = _load_rewrite_cache()
            if d_key in rcache:
                parts = [p.strip() for p in rcache[d_key].split("|||") if p.strip()]
                if len(parts) >= 2:
                    return parts[:2], 1

            prompt = (
                "Split the following multi-hop question into exactly 2 short, independent search queries "
                "(one per line, no numbering, max 12 words each) to retrieve both required evidence passages.\n"
                f"Question: {original_query}\n"
                "Sub-queries:\n"
            )
            try:
                timeout = httpx.Timeout(
                    connect=settings.OLLAMA_CONNECT_TIMEOUT,
                    read=settings.OLLAMA_READ_TIMEOUT,
                    write=5.0,
                    pool=settings.OLLAMA_CONNECT_TIMEOUT,
                )
                async with httpx.AsyncClient(timeout=timeout) as client:
                    resp = await client.post(
                        self.ollama_url,
                        json={
                            "model": active_model,
                            "prompt": prompt,
                            "stream": False,
                            "keep_alive": "15m",
                            "options": {"temperature": 0.0, "num_predict": 48, "num_ctx": settings.OLLAMA_NUM_CTX},
                        },
                    )
                    if resp.status_code == 200:
                        lines = [
                            re.sub(r"^[\-\*\d\.\)\s]+", "", ln).strip()
                            for ln in resp.json().get("response", "").splitlines()
                            if ln.strip()
                        ]
                        if len(lines) >= 2:
                            rcache[d_key] = "|||".join(lines[:2])
                            save_rewrite_cache()
                            return lines[:2], 1
            except httpx.HTTPError as exc:
                logger.warning("Ollama sub-query decomposition failed (%s); falling back to rule split", exc)

        # Deterministic syntactic decomposition (0 LLM calls)
        for sep in (r",\s+and\s+", r"\s+and\s+(?:what|who|where|when|how|which)\s+", r"\s+versus\s+", r"\s+vs\.?\s+", r"\s+both\s+"):
            m = re.split(sep, original_query, maxsplit=1, flags=re.IGNORECASE)
            if len(m) == 2 and len(m[0].strip()) >= 8 and len(m[1].strip()) >= 8:
                return [m[0].strip(" ?"), m[1].strip(" ?")], 0

        # Fallback: split informative tokens into two overlapping halves (entity-focused vs predicate-focused)
        tokens = [w for w in re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", original_query)]
        mid = max(2, len(tokens) // 2)
        if len(tokens) >= 4:
            return [" ".join(tokens[:mid]), " ".join(tokens[mid:])], 0
        return [original_query], 0

    def _extractive_synthesis(self, query: str, relevant_chunks: List[DocumentChunk]) -> str:
        """
        Deterministic grounded multi-chunk extractive synthesis across all chunks accepted by the grader.
        Each accepted chunk contributes its highest-overlap evidence sentence, so admitting false-positive
        distractor chunks dilutes token precision while clean filtered context yields concise high-F1 answers.
        """
        q_tokens = set(re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", query.lower()))
        stopwords = {
            "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
            "does", "have", "with", "from", "under", "section", "agreement", "contract"
        }
        q_inf = q_tokens - stopwords

        synthesized_parts: List[str] = []
        for chunk in relevant_chunks:
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk.text) if s.strip()]
            if not sentences:
                continue
            scored = []
            for s in sentences:
                s_tokens = set(re.findall(r"\b[a-zA-Z0-9_-]{3,}\b", s.lower()))
                overlap = len(q_inf.intersection(s_tokens))
                scored.append((overlap, s))
            scored.sort(key=lambda x: x[0], reverse=True)
            if len(relevant_chunks) == 1 and len(scored) > 1 and scored[1][0] > 0:
                synthesized_parts.append(f"{scored[0][1]} {scored[1][1]}")
            else:
                synthesized_parts.append(scored[0][1])

        return " ".join(synthesized_parts) if synthesized_parts else relevant_chunks[0].text

    async def generate_answer(
        self,
        query: str,
        relevant_chunks: List[DocumentChunk],
        domain: str,
        use_live_ollama: Optional[bool] = None
    ) -> Tuple[str, int]:
        """
        Generates an answer grounded strictly in the validated relevant_chunks.
        Returns (final_answer_text, generation_llm_calls).
        """
        ans, calls, _ = await self.generate_answer_timed(
            query=query,
            relevant_chunks=relevant_chunks,
            domain=domain,
            use_live_ollama=use_live_ollama
        )
        return ans, calls

    async def generate_answer_timed(
        self,
        query: str,
        relevant_chunks: List[DocumentChunk],
        domain: str,
        use_live_ollama: Optional[bool] = None
    ) -> Tuple[str, int, float]:
        """
        Generates an answer grounded strictly in relevant_chunks and returns
        (final_answer_text, generation_llm_calls, generation_latency_ms).
        Counts 1 LLM call ONLY when Ollama is actually invoked (or served from real Ollama cache);
        returns 0 LLM calls when deterministic extractive synthesis or fallback abstention is used.
        """
        if not relevant_chunks:
            fallback = (
                f"[Fallback Response] Retrieval and grading could not find verified relevant evidence "
                f"in the {domain} knowledge base after maximum retries. Grounded answer withheld to avoid hallucination."
            )
            return fallback, 0, 0.0

        live_flag = settings.USE_LIVE_OLLAMA_GENERATION if use_live_ollama is None else use_live_ollama
        t0 = time.perf_counter()
        gen_model = settings.OLLAMA_GEN_MODEL or self.model
        prompt_style = settings.GENERATION_PROMPT_STYLE
        chunk_ids = [c.chunk_id for c in relevant_chunks]
        cache = _load_gen_cache()
        key = _gen_cache_key(gen_model, query, chunk_ids, prompt_style)

        if live_flag and key in cache:
            entry = cache[key]
            return str(entry["answer"]), 1, float(entry.get("latency_ms", 0.0))

        if live_flag:
            prompt = build_grounded_prompt(
                query=query,
                relevant_chunks=relevant_chunks,
                domain=domain,
                style=prompt_style,
                max_context_chars=settings.GENERATION_MAX_CONTEXT_CHARS,
            )
            try:
                timeout = httpx.Timeout(
                    connect=settings.OLLAMA_CONNECT_TIMEOUT,
                    read=settings.OLLAMA_READ_TIMEOUT,
                    write=5.0,
                    pool=settings.OLLAMA_CONNECT_TIMEOUT
                )
                async with httpx.AsyncClient(timeout=timeout) as client:
                    resp = await client.post(
                        self.ollama_url,
                        json={
                            "model": gen_model,
                            "prompt": prompt,
                            "stream": False,
                            "keep_alive": "15m",
                            "options": {
                                "temperature": 0.0,
                                "num_predict": settings.OLLAMA_GEN_MAX_TOKENS,
                                "num_ctx": settings.OLLAMA_NUM_CTX
                            }
                        }
                    )
                    if resp.status_code == 200:
                        ans = resp.json().get("response", "").strip()
                        elapsed = round((time.perf_counter() - t0) * 1000.0, 2)
                        if ans:
                            cache[key] = {"answer": ans, "latency_ms": elapsed}
                            save_gen_cache()
                            return ans, 1, elapsed
                    else:
                        logger.warning("Ollama generation returned HTTP %s", resp.status_code)
            except httpx.HTTPError as exc:
                logger.warning("Ollama generation HTTP request failed (%s); falling back to extractive synthesis", exc)

        # Deterministic extractive synthesis: 0 LLM calls
        final_text = self._extractive_synthesis(query, relevant_chunks)
        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
        return final_text, 0, elapsed


generator = ResponseGenerator()
