from app.config import settings
from app.pipeline.llm_client import _build_ollama_request, _build_openai_request, active_provider_info


def test_pluggable_llm_request_builders():
    orig_provider, orig_key, orig_base, orig_model = (
        settings.LLM_PROVIDER,
        settings.LLM_API_KEY,
        settings.LLM_API_BASE,
        settings.LLM_MODEL,
    )
    try:
        settings.LLM_PROVIDER = "openai_compatible"
        settings.LLM_API_BASE = "https://api.groq.com/openai/v1/"
        settings.LLM_API_KEY = "test-key-123"
        settings.LLM_MODEL = "llama-3.1-8b-instant"

        info = active_provider_info()
        assert info["provider"] == "openai_compatible"
        assert info["model"] == "llama-3.1-8b-instant"

        url, headers, body = _build_openai_request("Hello", max_tokens=64, stream=True)
        assert url == "https://api.groq.com/openai/v1/chat/completions"
        assert headers["Authorization"] == "Bearer test-key-123"
        assert body["stream"] is True
        assert body["messages"][0]["content"] == "Hello"

        o_url, _, o_body = _build_ollama_request("Hello", "qwen2.5:3b", max_tokens=64, stream=False)
        assert o_url.endswith("/api/generate")
        assert o_body["model"] == "qwen2.5:3b"
    finally:
        settings.LLM_PROVIDER = orig_provider
        settings.LLM_API_KEY = orig_key
        settings.LLM_API_BASE = orig_base
        settings.LLM_MODEL = orig_model
