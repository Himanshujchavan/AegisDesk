"""Configured chat model factories with optional providers and transient retries."""

from __future__ import annotations

import asyncio
import random
from typing import Any

from langchain_core.runnables import Runnable

from app.config import Settings, get_settings

TRANSIENT_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}
TRANSIENT_ERROR_MARKERS = (
    "rate limit",
    "temporarily unavailable",
    "resource exhausted",
    "timed out",
    "timeout",
    "connection reset",
)


def _status_code(error: Exception) -> int | None:
    status = getattr(error, "status_code", None)
    if status is None:
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def is_transient_llm_error(error: Exception) -> bool:
    """Return whether an exception looks safe to retry as a transient failure."""
    status = _status_code(error)
    if status in TRANSIENT_STATUS_CODES:
        return True
    message = str(error).casefold()
    return any(marker in message for marker in TRANSIENT_ERROR_MARKERS)


async def ainvoke_with_retry(
    runnable: Runnable[Any, Any],
    input: Any,
    *,
    max_attempts: int = 4,
    base_delay: float = 0.5,
    max_delay: float = 8.0,
) -> Any:
    """Retry transient model failures with capped exponential full jitter."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least one.")

    for attempt in range(max_attempts):
        try:
            return await runnable.ainvoke(input)
        except Exception as error:
            if attempt + 1 == max_attempts or not is_transient_llm_error(error):
                raise
            ceiling = min(max_delay, base_delay * (2**attempt))
            await asyncio.sleep(random.uniform(0, ceiling))

    raise RuntimeError("LLM retry loop exited unexpectedly.")


def _require_model_name(value: str, setting_name: str) -> str:
    model_name = value.strip()
    if not model_name:
        raise ValueError(f"{setting_name} must be set in the environment.")
    return model_name


def _build_gemini(model_name: str, settings: Settings) -> Any:
    if not settings.google_api_key.strip():
        raise ValueError("GOOGLE_API_KEY is required to build the Gemini model.")
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=settings.google_api_key,
        temperature=0,
        max_retries=0,
    )


def _build_groq(model_name: str, settings: Settings) -> Any:
    if not settings.groq_api_key.strip():
        raise ValueError("GROQ_API_KEY is required to build the Groq model.")
    from langchain_groq import ChatGroq

    return ChatGroq(
        model=model_name,
        api_key=settings.groq_api_key,
        temperature=0,
        max_retries=0,
    )


def _build_ollama(model_name: str, settings: Settings) -> Any:
    if not settings.ollama_base_url.strip():
        raise ValueError("OLLAMA_BASE_URL is required to build the Ollama model.")
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=model_name,
        base_url=settings.ollama_base_url,
        temperature=0,
    )


def _provider_models(
    settings: Settings,
    *,
    primary_setting: str,
) -> Any:
    """Build the configured primary provider and only explicitly enabled fallbacks."""
    model_name = settings.agent_model if primary_setting == "AGENT_MODEL" else settings.guard_model
    if settings.google_api_key.strip():
        primary = _build_gemini(
            _require_model_name(model_name, primary_setting),
            settings,
        )
        fallbacks: list[Any] = []
        if settings.groq_api_key.strip():
            fallbacks.append(
                _build_groq(_require_model_name(settings.groq_model, "GROQ_MODEL"), settings)
            )
        if settings.ollama_base_url.strip():
            fallbacks.append(
                _build_ollama(
                    _require_model_name(settings.ollama_model, "OLLAMA_MODEL"),
                    settings,
                )
            )
    elif settings.groq_api_key.strip():
        primary = _build_groq(
            _require_model_name(settings.groq_model, "GROQ_MODEL"),
            settings,
        )
        fallbacks = []
        if settings.ollama_base_url.strip():
            fallbacks.append(
                _build_ollama(
                    _require_model_name(settings.ollama_model, "OLLAMA_MODEL"),
                    settings,
                )
            )
    elif settings.ollama_base_url.strip():
        primary = _build_ollama(
            _require_model_name(settings.ollama_model, "OLLAMA_MODEL"),
            settings,
        )
        fallbacks = []
    else:
        settings.require_llm_config()
        raise ValueError("No configured LLM provider is available.")
    return primary.with_fallbacks(fallbacks) if fallbacks else primary


def create_agent_model(settings: Settings | None = None) -> Any:
    """Create the configured agent chat model."""
    resolved = settings or get_settings()
    return _provider_models(
        resolved,
        primary_setting="AGENT_MODEL",
    )


def create_guard_model(settings: Settings | None = None) -> Any:
    """Create the separately configured input-classifier model."""
    resolved = settings or get_settings()
    return _provider_models(
        resolved,
        primary_setting="GUARD_MODEL",
    )
