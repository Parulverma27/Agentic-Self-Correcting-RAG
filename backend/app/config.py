import os
from pydantic import BaseModel

class Settings(BaseModel):
    # App Settings
    PROJECT_NAME: str = "Comparative Evaluation of Relevance-Grading Strategies in CRAG"
    VERSION: str = "2.0.0"
    API_PREFIX: str = "/api"

    # Grading & Pipeline Hyperparameters
    TOP_K: int = 4
    SIMILARITY_THRESHOLD: float = 0.45
    CROSS_ENCODER_THRESHOLD: float = 0.50
    LLM_GRADER_THRESHOLD: float = 0.50
    CASCADE_COSINE_MIN: float = 0.30
    CASCADE_CE_LOW: float = 0.35
    CASCADE_CE_HIGH: float = 0.65
    MIN_RELEVANT_CHUNKS: int = 1
    MAX_REFORMULATION_RETRIES: int = 2
    BOOTSTRAP_ITERATIONS: int = 2000

    # Stage 3 Correction-Loop Feature Flags (winners enabled by default; non-helpers reverted/disabled)
    ENABLE_LLM_QUERY_REWRITE: bool = os.getenv("ENABLE_LLM_QUERY_REWRITE", "false").lower() in ("1", "true", "yes")
    ENABLE_CHUNK_POOLING: bool = os.getenv("ENABLE_CHUNK_POOLING", "true").lower() in ("1", "true", "yes")
    ENABLE_HYBRID_RRF_RERANK: bool = os.getenv("ENABLE_HYBRID_RRF_RERANK", "true").lower() in ("1", "true", "yes")
    ENABLE_SMART_RETRY_TRIGGER: bool = os.getenv("ENABLE_SMART_RETRY_TRIGGER", "false").lower() in ("1", "true", "yes")
    ENABLE_FAITHFULNESS_CHECK: bool = os.getenv("ENABLE_FAITHFULNESS_CHECK", "true").lower() in ("1", "true", "yes")
    FAITHFULNESS_MIN_SCORE: float = float(os.getenv("FAITHFULNESS_MIN_SCORE", "0.70"))
    RETRY_SCORE_MARGIN: float = float(os.getenv("RETRY_SCORE_MARGIN", "0.15"))

    # Local Models (Ollama + SentenceTransformers / CrossEncoder)
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_LLM_MODEL: str = os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:3b")
    USE_LIVE_OLLAMA_GENERATION: bool = os.getenv("USE_LIVE_OLLAMA_GENERATION", "false").lower() in ("1", "true", "yes")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
    CROSS_ENCODER_MODEL: str = os.getenv("CROSS_ENCODER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")

    # Benchmark Domains
    DOMAINS: list[str] = ["hotpotqa", "legal"]

settings = Settings()
