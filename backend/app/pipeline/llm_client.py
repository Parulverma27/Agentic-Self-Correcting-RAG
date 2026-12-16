"""
Pluggable Async LLM Client for RAGLab.
Supports:
  1. Local Ollama (`LLM_PROVIDER=ollama`, `/api/generate`)
  2. Any OpenAI-compatible Chat Completions API (`LLM_PROVIDER=openai_compatible`,
     e.g., Groq free tier, Gemini OpenAI endpoint, OpenRouter, Together, vLLM)
Provides both non-streaming `complete()` and async token generator `stream_tokens()`.
"""
import json
from typing import AsyncGenerator, Optional, Tuple
import httpx

from app.config import settings
from app.utils import logger

_last_provider_diag: dict = {"status": None, "error": None}


def active_provider_info() -> dict:
    if settings.LLM_PROVIDER == "openai_compatible" and settings.LLM_API_KEY:
        return {
            "provider": "openai_compatible",
            "model": settings.LLM_MODEL,
            "api_base": settings.LLM_API_BASE,
            "configured": True,
            "last_status": _last_provider_diag["status"],
            "last_error": _last_provider_diag["error"],
        }
    return {
        "provider": "ollama",
        "model": settings.OLLAMA_GEN_MODEL,
        "api_base": settings.OLLAMA_BASE_URL,
        "configured": True,
        "last_status": _last_provider_diag["status"],
        "last_error": _last_provider_diag["error"],
    }


def _build_openai_request(prompt: str, max_tokens: int, stream: bool) -> Tuple[str, dict, dict]:
    url = f"{settings.LLM_API_BASE.rstrip('/')}/chat/completions"
    headers = {
        "Authorization": f"Bearer {settings.LLM_API_KEY.strip()}",
        "Content-Type": "application/json",
        "User-Agent": "RAGLab/2.1",
    }
    body = {
        "model": settings.LLM_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    return url, headers, body


def _build_ollama_request(prompt: str, model: str, max_tokens: int, stream: bool) -> Tuple[str, dict, dict]:
    url = f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/generate"
    headers = {"Content-Type": "application/json"}
    body = {
        "model": model,
        "prompt": prompt,
        "stream": stream,
        "keep_alive": "15m",
        "options": {
            "temperature": 0.0,
            "num_predict": max_tokens,
            "num_ctx": settings.OLLAMA_NUM_CTX,
        },
    }
    return url, headers, body


async def complete_prompt(
    prompt: str,
    max_tokens: Optional[int] = None,
    model_override: Optional[str] = None,
) -> Optional[str]:
    """Executes a single non-streaming LLM completion against the active provider."""
    max_tok = max_tokens or settings.OLLAMA_GEN_MAX_TOKENS
    use_openai = settings.LLM_PROVIDER == "openai_compatible" and bool(settings.LLM_API_KEY)
    connect_t = 10.0 if use_openai else settings.OLLAMA_CONNECT_TIMEOUT
    timeout = httpx.Timeout(
        connect=connect_t,
        read=settings.OLLAMA_READ_TIMEOUT,
        write=10.0,
        pool=connect_t,
    )
    if use_openai:
        url, headers, body = _build_openai_request(prompt, max_tok, stream=False)
    else:
        url, headers, body = _build_ollama_request(
            prompt, model_override or settings.OLLAMA_GEN_MODEL, max_tok, stream=False
        )

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, headers=headers, json=body)
            # If a deprecated Groq model ID returns 404 model_not_found, fall back to active non-reasoning Groq model
            if use_openai and resp.status_code == 404 and "groq.com" in url:
                for fallback_model in ("llama-3.3-70b-versatile", "openai/gpt-oss-120b"):
                    if body.get("model") != fallback_model:
                        body["model"] = fallback_model
                        if "gpt-oss" in fallback_model:
                            body["max_tokens"] = max(body.get("max_tokens", 512), 1024)
                        resp = await client.post(url, headers=headers, json=body)
                        if resp.status_code == 200:
                            break
            _last_provider_diag["status"] = resp.status_code
            if resp.status_code != 200:
                _last_provider_diag["error"] = f"HTTP {resp.status_code}: {resp.text[:160]}"
                logger.warning("LLM provider (%s) returned HTTP %s: %s", settings.LLM_PROVIDER, resp.status_code, resp.text[:300])
                return None
            _last_provider_diag["error"] = None
            data = resp.json()
            if use_openai:
                choices = data.get("choices") or []
                if choices:
                    content = (choices[0].get("message", {}).get("content") or "").strip()
                    # If a reasoning model exhausted max_tokens on thinking and returned empty content, retry with llama-3.3-70b-versatile
                    if not content and "groq.com" in url and body.get("model") != "llama-3.3-70b-versatile":
                        body["model"] = "llama-3.3-70b-versatile"
                        retry_resp = await client.post(url, headers=headers, json=body)
                        if retry_resp.status_code == 200:
                            retry_choices = retry_resp.json().get("choices") or []
                            if retry_choices:
                                content = (retry_choices[0].get("message", {}).get("content") or "").strip()
                    return content or None
                return None
            return (data.get("response") or "").strip()
    except httpx.HTTPError as exc:
        _last_provider_diag["status"] = "network_error"
        _last_provider_diag["error"] = str(exc)[:160]
        logger.warning("LLM provider (%s) request failed: %s", settings.LLM_PROVIDER, exc)
        return None


async def stream_prompt_tokens(
    prompt: str,
    max_tokens: Optional[int] = None,
    model_override: Optional[str] = None,
) -> AsyncGenerator[str, None]:
    """Streams generated text deltas from Ollama or an OpenAI-compatible API."""
    max_tok = max_tokens or settings.OLLAMA_GEN_MAX_TOKENS
    use_openai = settings.LLM_PROVIDER == "openai_compatible" and bool(settings.LLM_API_KEY)
    connect_t = 10.0 if use_openai else settings.OLLAMA_CONNECT_TIMEOUT
    timeout = httpx.Timeout(
        connect=connect_t,
        read=settings.OLLAMA_READ_TIMEOUT,
        write=10.0,
        pool=connect_t,
    )
    if use_openai:
        url, headers, body = _build_openai_request(prompt, max_tok, stream=True)
    else:
        url, headers, body = _build_ollama_request(
            prompt, model_override or settings.OLLAMA_GEN_MODEL, max_tok, stream=True
        )

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream("POST", url, headers=headers, json=body) as resp:
                if resp.status_code != 200:
                    return
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    if use_openai:
                        if not line.startswith("data:"):
                            continue
                        payload = line[5:].strip()
                        if payload == "[DONE]":
                            break
                        try:
                            chunk = json.loads(payload)
                            delta = (chunk.get("choices") or [{}])[0].get("delta", {}).get("content")
                            if delta:
                                yield delta
                        except json.JSONDecodeError:
                            continue
                    else:
                        try:
                            chunk = json.loads(line)
                            tok = chunk.get("response")
                            if tok:
                                yield tok
                            if chunk.get("done"):
                                break
                        except json.JSONDecodeError:
                            continue
    except httpx.HTTPError as exc:
        logger.warning("LLM stream (%s) failed: %s", settings.LLM_PROVIDER, exc)
