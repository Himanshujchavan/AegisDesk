"""Configured chat model factories with optional providers and transient retries."""

from __future__ import annotations

import asyncio
import random
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.runnables import Runnable

from app.config import Settings, get_settings

TRANSIENT_STATUS_CODES = {408, 425, 429, 500, 502, 503, 504}
TRANSIENT_ERROR_MARKERS = (
    "rate limit",
    "ratelimit",
    "temporarily unavailable",
    "resource exhausted",
    "resource_exhausted",
    "unavailable",
    "overloaded",
    "quota",
    "deadline exceeded",
    "timed out",
    "timeout",
    "connection reset",
    "429",
    "503",
)


def _status_code(error: Exception) -> int | None:
    status = getattr(error, "status_code", None)
    if status is None:
        status = getattr(error, "code", None)  # google-genai ClientError/ServerError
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
    max_attempts: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 20.0,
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

    options: dict[str, Any] = {}
    if not model_name.startswith("gemini-3"):  # Gemini 3.x ignores temperature and warns
        options["temperature"] = 0
    return ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=settings.google_api_key,
        max_retries=0,
        **options,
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


def compose_with_fallbacks(
    models: list[Any],
    configure: Callable[[Any], Any] | None = None,
) -> Any:
    """Configure each concrete chat model first, then attach fallbacks.

    ``bind_tools`` / ``with_structured_output`` are provider methods; the generic
    fallback wrapper does not reliably expose them, so they run before wrapping.
    """
    if not models:
        raise ValueError("At least one chat model is required.")
    configured = [configure(model) if configure else model for model in models]
    primary, *fallbacks = configured
    return primary.with_fallbacks(fallbacks) if fallbacks else primary


def _provider_chain(settings: Settings, *, primary_setting: str) -> list[Any]:
    """Return [primary, *explicitly enabled fallbacks] as concrete chat models."""
    model_name = settings.agent_model if primary_setting == "AGENT_MODEL" else settings.guard_model
    chain: list[Any] = []
    if settings.google_api_key.strip():
        chain.append(_build_gemini(_require_model_name(model_name, primary_setting), settings))
    if settings.groq_api_key.strip():
        chain.append(_build_groq(_require_model_name(settings.groq_model, "GROQ_MODEL"), settings))
    if settings.ollama_base_url.strip():
        chain.append(
            _build_ollama(_require_model_name(settings.ollama_model, "OLLAMA_MODEL"), settings)
        )
    if not chain:
        settings.require_llm_config()
        raise ValueError("No configured LLM provider is available.")
    return chain


def create_agent_model(
    settings: Settings | None = None,
    *,
    tools: Sequence[Any] | None = None,
) -> Any:
    """Create the agent chat model; tools are bound per provider before fallbacks."""
    resolved = settings or get_settings()
    bound = list(tools) if tools else None
    return compose_with_fallbacks(
        _provider_chain(resolved, primary_setting="AGENT_MODEL"),
        (lambda model: model.bind_tools(bound)) if bound else None,
    )


def create_guard_model(
    settings: Settings | None = None,
    *,
    schema: type | None = None,
) -> Any:
    """Create the separately configured classifier model (optionally structured)."""
    resolved = settings or get_settings()
    return compose_with_fallbacks(
        _provider_chain(resolved, primary_setting="GUARD_MODEL"),
        (lambda model: model.with_structured_output(schema)) if schema is not None else None,
    )
