import os
from pydantic import BaseModel


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


class Settings(BaseModel):
    # App Settings
    PROJECT_NAME: str = os.getenv("PROJECT_NAME", "Comparative Evaluation of Relevance-Grading Strategies in CRAG")
    VERSION: str = os.getenv("APP_VERSION", "2.1.0")
    API_PREFIX: str = os.getenv("API_PREFIX", "/api")
    CORS_ALLOW_ORIGINS: list[str] = [
        o.strip() for o in os.getenv("CORS_ALLOW_ORIGINS", "*").split(",") if o.strip()
    ]

    # Grading & Pipeline Hyperparameters (all env-driven)
    TOP_K: int = int(os.getenv("TOP_K", "4"))
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.45"))
    CROSS_ENCODER_THRESHOLD: float = float(os.getenv("CROSS_ENCODER_THRESHOLD", "0.50"))
    LLM_GRADER_THRESHOLD: float = float(os.getenv("LLM_GRADER_THRESHOLD", "0.50"))
    CASCADE_COSINE_MIN: float = float(os.getenv("CASCADE_COSINE_MIN", "0.30"))
    CASCADE_CE_LOW: float = float(os.getenv("CASCADE_CE_LOW", "0.35"))
    CASCADE_CE_HIGH: float = float(os.getenv("CASCADE_CE_HIGH", "0.65"))
    MIN_RELEVANT_CHUNKS: int = int(os.getenv("MIN_RELEVANT_CHUNKS", "1"))
    MAX_REFORMULATION_RETRIES: int = int(os.getenv("MAX_REFORMULATION_RETRIES", "0"))  # Default 0: static reformulation rescued 0/16 failures
    BOOTSTRAP_ITERATIONS: int = int(os.getenv("BOOTSTRAP_ITERATIONS", "2000"))

    # Stage 3 Correction-Loop Feature Flags (env-driven)
    ENABLE_LLM_QUERY_REWRITE: bool = _env_bool("ENABLE_LLM_QUERY_REWRITE", False)
    ENABLE_CHUNK_POOLING: bool = _env_bool("ENABLE_CHUNK_POOLING", True)
    ENABLE_HYBRID_RRF_RERANK: bool = _env_bool("ENABLE_HYBRID_RRF_RERANK", False)  # 3c: inconclusive (no significant accuracy gain, significant latency cost)
    ENABLE_SMART_RETRY_TRIGGER: bool = _env_bool("ENABLE_SMART_RETRY_TRIGGER", False)
    ENABLE_SUBQUERY_DECOMPOSITION: bool = _env_bool("ENABLE_SUBQUERY_DECOMPOSITION", False)
    ENABLE_FAITHFULNESS_CHECK: bool = _env_bool("ENABLE_FAITHFULNESS_CHECK", True)  # EXPERIMENTAL, UNVALIDATED (lexical overlap; kappa=-0.036 vs LLM judge)
    CRAG_NLI_THRESHOLD: float = float(os.getenv("CRAG_NLI_THRESHOLD", "0.50"))
    LLM_GRADER_FEW_SHOT: bool = _env_bool("LLM_GRADER_FEW_SHOT", False)
    FAITHFULNESS_MIN_SCORE: float = float(os.getenv("FAITHFULNESS_MIN_SCORE", "0.70"))
    RETRY_SCORE_MARGIN: float = float(os.getenv("RETRY_SCORE_MARGIN", "0.15"))

    # Pluggable LLM Provider (local Ollama or any OpenAI-compatible API: Groq, Gemini, OpenRouter)
    LLM_PROVIDER: str = (
        "openai_compatible"
        if os.getenv("LLM_PROVIDER", "ollama").strip().lower() in ("openai_compatible", "openai_compat", "openai", "groq")
        else os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    )
    LLM_API_BASE: str = (os.getenv("LLM_API_BASE") or os.getenv("LLM_BASE_URL") or "https://api.groq.com/openai/v1").strip()
    LLM_API_KEY: str = os.getenv("LLM_API_KEY", "").strip()
    LLM_MODEL: str = (
        "llama-3.3-70b-versatile"
        if os.getenv("LLM_MODEL", "llama-3.3-70b-versatile").strip() == "llama-3.1-8b-instant"
        and "groq.com" in (os.getenv("LLM_API_BASE") or os.getenv("LLM_BASE_URL") or "groq.com")
        else os.getenv("LLM_MODEL", "llama-3.3-70b-versatile").strip()
    )

    # Local Models & Ollama Timeouts (env-driven)
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_LLM_MODEL: str = os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:3b")
    OLLAMA_GEN_MODEL: str = os.getenv("OLLAMA_GEN_MODEL", os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:3b"))
    GENERATION_PROMPT_STYLE: str = os.getenv("GENERATION_PROMPT_STYLE", "grounded_cited")
    GENERATION_MAX_CONTEXT_CHARS: int = int(os.getenv("GENERATION_MAX_CONTEXT_CHARS", "3200"))
    USE_LIVE_OLLAMA_GENERATION: bool = _env_bool("USE_LIVE_OLLAMA_GENERATION", False)
    OLLAMA_CONNECT_TIMEOUT: float = float(os.getenv("OLLAMA_CONNECT_TIMEOUT", "2.0"))
    OLLAMA_READ_TIMEOUT: float = float(os.getenv("OLLAMA_READ_TIMEOUT", "45.0"))
    OLLAMA_NUM_CTX: int = int(os.getenv("OLLAMA_NUM_CTX", "2048"))
    OLLAMA_GEN_MAX_TOKENS: int = int(os.getenv("OLLAMA_GEN_MAX_TOKENS", "512"))
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    CROSS_ENCODER_MODEL: str = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    NLI_MODEL: str = os.getenv("NLI_MODEL", "cross-encoder/nli-deberta-v3-small")
    FAITHFULNESS_METHOD: str = os.getenv("FAITHFULNESS_METHOD", "lexical")  # "lexical" | "nli"

    # Benchmark Domains
    DOMAINS: list[str] = ["hotpotqa", "legal"]


settings = Settings()
