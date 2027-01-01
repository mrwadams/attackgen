"""Unified LLM interface. All providers routed through LiteLLM.

Public entrypoints: `call_llm(config, messages) -> str` returns the full text,
and `call_llm_stream(config, messages) -> Iterator[str]` yields chunks as they
arrive (used by the scenario pages and the Assistant chat).

Provider-specific quirks (Gemini safety, Anthropic max_tokens, OpenAI reasoning
models, Custom api_base) are handled in `_build_litellm_kwargs` and driven off
the registry in `core/models.py`, not by name-matching at the call site.

LangSmith tracing wraps both `call_llm` and `call_llm_stream` via `@traceable`
when a `Client` is available; each stashes the active run id in
`st.session_state['run_id']` so the existing feedback widget on each page
continues to work without changes.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterator

# Silence LiteLLM's import-time WARNINGs about optional AWS deps (Bedrock /
# SageMaker pre-load) — we don't use them, and they fire before
# `litellm.suppress_debug_info = True` would take effect.
logging.getLogger("LiteLLM").setLevel(logging.ERROR)

# In its default DEV mode LiteLLM calls load_dotenv() at import, which finds the
# repo's .env when the venv sits inside the repo. That would let a
# LANGCHAIN_API_KEY in .env turn on tracing below, depending on where the venv
# lives. PRODUCTION skips that load, so .env is read only where AttackGen loads
# it (the Setup sidebar and mcp_server.py).
os.environ.setdefault("LITELLM_MODE", "PRODUCTION")

import litellm  # noqa: E402  (logger setup above must run first)
import streamlit as st  # noqa: E402

from core.models import (  # noqa: E402
    get_litellm_prefix,
    get_model,
    get_provider,
)
from core.response import Reasoning, clean_model_response  # noqa: E402
from core.schemas import LLMConfig  # noqa: E402

# Suppress LiteLLM's verbose logging
litellm.suppress_debug_info = True


# Gemini safety settings — allow security-related content generation
GEMINI_SAFETY_SETTINGS = [
    {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
    {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
]


# ---------------------------------------------------------------------------
# LangSmith setup — optional, resolved lazily. Kept for the feedback widget.
# ---------------------------------------------------------------------------

try:
    from langsmith import Client
    from langsmith.run_helpers import traceable
except Exception:
    Client = None  # type: ignore[assignment]
    traceable = None  # type: ignore[assignment]

_langsmith_clients: dict[str, Client] = {}


def _get_langsmith_api_key() -> str | None:
    """Resolve the LangSmith API key from the environment or Streamlit secrets.

    Checks ``os.getenv("LANGCHAIN_API_KEY")`` first (supporting headless/MCP
    callers with a shell env var), then falls back to
    ``st.secrets["LANGCHAIN_API_KEY"]`` so a key stored only in
    ``.streamlit/secrets.toml`` enables tracing even when ``core.llm`` is
    imported before Streamlit lazily parses ``secrets.toml``.
    """
    api_key = os.getenv("LANGCHAIN_API_KEY")
    if api_key:
        return api_key
    try:
        secret = st.secrets["LANGCHAIN_API_KEY"]
        return str(secret) if secret else None
    except Exception:
        return None


def _get_langsmith_client() -> Client | None:
    """Return a cached LangSmith ``Client`` when tracing is configured, else ``None``."""
    if Client is None or traceable is None:
        return None
    api_key = _get_langsmith_api_key()
    if not api_key:
        return None
    cached = _langsmith_clients.get(api_key)
    if cached is not None:
        return cached
    os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
    os.environ.setdefault("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
    os.environ.setdefault("LANGCHAIN_PROJECT", "AttackGen")
    try:
        client = Client(api_key=api_key)
    except Exception:
        return None
    _langsmith_clients.clear()
    _langsmith_clients[api_key] = client
    return client


# ---------------------------------------------------------------------------
# LiteLLM kwargs assembly
# ---------------------------------------------------------------------------


# Default per-request timeouts in seconds:
# - Cloud providers get 10 minutes to accommodate frontier reasoning models.
# - Custom (Ollama, LM Studio, local/self-hosted) endpoints get 30 minutes
#   because local inference routinely takes much longer.
# Either can be overridden (or disabled with `0`/`none`/`off`) via
# `ATTACKGEN_LLM_TIMEOUT` or `LLMConfig.timeout`.
DEFAULT_LLM_TIMEOUT = 600.0
DEFAULT_CUSTOM_LLM_TIMEOUT = 1800.0

_DISABLE_TIMEOUT_VALUES = frozenset({"0", "none", "off", "false", "disable", "disabled"})


def _default_timeout_for(config: LLMConfig) -> float:
    return (
        DEFAULT_CUSTOM_LLM_TIMEOUT
        if config.provider == "Custom"
        else DEFAULT_LLM_TIMEOUT
    )


def _resolve_timeout(config: LLMConfig) -> float | None:
    """Resolve the LiteLLM request timeout in seconds, or ``None`` when disabled.

    Precedence:
    1. Explicit ``config.timeout`` (``<= 0`` disables the timeout).
    2. ``ATTACKGEN_LLM_TIMEOUT`` env var (``0``/``none``/``off``/``false``/
       ``disabled`` disables the timeout; a positive float overrides it).
    3. Provider default: ``DEFAULT_CUSTOM_LLM_TIMEOUT`` (1800s) for ``Custom``
       endpoints, ``DEFAULT_LLM_TIMEOUT`` (600s) for cloud providers.
    """
    if config.timeout is not None:
        return float(config.timeout) if config.timeout > 0 else None
    raw = os.getenv("ATTACKGEN_LLM_TIMEOUT")
    if raw is not None and raw.strip():
        normalised = raw.strip().lower()
        if normalised in _DISABLE_TIMEOUT_VALUES:
            return None
        try:
            parsed = float(normalised)
        except ValueError:
            parsed = -1.0
        if parsed == 0:
            return None
        if parsed > 0:
            return parsed
    return _default_timeout_for(config)


def _accepts_temperature(config: LLMConfig) -> bool:
    """Whether this model accepts a custom sampling temperature.

    A growing number of frontier models reject any value but their default and
    return a 400 rather than ignoring it — OpenAI's whole gpt-5.x reasoning
    family, and Anthropic's Claude 4.7 and later. So this is opt-out per model
    via ``ModelInfo.supports_temperature``, with two provider-level rules:

    - **OpenAI**: every current chat model is a reasoning model, so refuse at the
      provider level. That also covers a newly-added OpenAI model before anyone
      remembers to flag it.
    - **Unknown model** (the Custom provider, or a model not in the registry):
      send it. Local endpoints such as Ollama and LM Studio expect a
      temperature, and we cannot know what an arbitrary endpoint supports.

    When adding an Anthropic model, set ``supports_temperature=False`` unless
    you have verified the model accepts one.
    """
    if config.provider == "OpenAI API":
        return False
    model_info = get_model(config.provider, config.model_name)
    return model_info.supports_temperature if model_info else True


def _build_litellm_kwargs(config: LLMConfig) -> dict:
    provider = get_provider(config.provider)
    prefix = get_litellm_prefix(config.provider)
    model = prefix + config.model_name

    # OpenAI's chat models use max_completion_tokens instead of the deprecated
    # max_tokens — a property of the provider, so route on it directly.
    is_openai = config.provider == "OpenAI API"

    kwargs: dict = {
        "model": model,
        # Retry transient errors (429s, timeouts, 5xx). LiteLLM defers to the
        # provider SDK, which uses exponential backoff and respects Retry-After.
        "num_retries": 3,
    }

    timeout = _resolve_timeout(config)
    if timeout is not None:
        kwargs["timeout"] = timeout

    # Only send temperature to models that accept a custom value.
    if _accepts_temperature(config):
        kwargs["temperature"] = config.temperature

    if config.api_key:
        kwargs["api_key"] = config.api_key

    if config.api_base:
        kwargs["api_base"] = config.api_base

    if is_openai:
        if config.max_tokens:
            kwargs["max_completion_tokens"] = config.max_tokens
    elif config.provider == "Anthropic API":
        # Anthropic requires max_tokens; default generously for full scenarios.
        kwargs["max_tokens"] = config.max_tokens or 16000
    elif config.max_tokens:
        kwargs["max_tokens"] = config.max_tokens

    if config.provider == "Google AI API":
        kwargs["safety_settings"] = GEMINI_SAFETY_SETTINGS

    if provider and provider.provider_key == "Custom":
        # Force the OpenAI-compatible path explicitly. LiteLLM's model-string
        # auto-detection misroutes when the user-typed model name contains a
        # slash (e.g. "qwen/qwen3-32b"), interpreting the part before the slash
        # as the provider. Setting custom_llm_provider bypasses that, and we
        # pass the bare model name so the endpoint receives it unchanged.
        kwargs["model"] = config.model_name
        kwargs["custom_llm_provider"] = "openai"
        # litellm needs an api_key even when the endpoint doesn't require one.
        kwargs.setdefault("api_key", "not-required")

    return kwargs


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------


def _stash_run_id(run_id) -> None:
    """Publish the LangSmith run id into session state for the feedback widget.

    Wrapped in a try/except so headless callers (the MCP server, tests) that hit
    the traced path without a Streamlit ``ScriptRunContext`` don't crash — off
    Streamlit there's no feedback widget to feed, so silently skipping is correct.
    """
    try:
        st.session_state["run_id"] = str(run_id)
    except Exception:
        # No Streamlit ScriptRunContext off the UI (MCP server, tests): there's
        # no feedback widget to feed, so dropping the run id is the correct no-op.
        pass


def _raw_call(config: LLMConfig, messages: list[dict]) -> str:
    kwargs = _build_litellm_kwargs(config)
    response = litellm.completion(messages=messages, **kwargs)
    choices = getattr(response, "choices", None) or []
    if not choices:
        return ""
    message = getattr(choices[0], "message", None)
    if message is None:
        return ""
    raw_content = getattr(message, "content", None)
    content = raw_content if isinstance(raw_content, str) else ""
    reasoning = getattr(message, "reasoning_content", None)
    if isinstance(reasoning, str) and reasoning.strip():
        thinking, _ = clean_model_response(content)
        if thinking is None:
            # Tags inside the reasoning would end the wrapper early and push
            # the rest of the reasoning into the reply.
            reasoning = re.sub(r"</?think>", "", reasoning)
            return f"<think>\n{reasoning}\n</think>\n{content}"
    return content


def _raw_stream(config: LLMConfig, messages: list[dict]) -> Iterator[str]:
    kwargs = _build_litellm_kwargs(config)
    stream = litellm.completion(messages=messages, stream=True, **kwargs)
    try:
        for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0], "delta", None)
            if delta is None:
                continue
            reasoning = getattr(delta, "reasoning_content", None)
            if isinstance(reasoning, str) and reasoning:
                yield Reasoning(reasoning)
            content = getattr(delta, "content", None)
            if isinstance(content, str) and content:
                yield content
    finally:
        close = getattr(stream, "close", None)
        if callable(close):
            close()


def call_llm(config: LLMConfig, messages: list[dict]) -> str:
    """Generate a single text response from any supported provider.

    Returns the assistant's content as a plain string. When a provider returns
    reasoning via LiteLLM's normalised ``message.reasoning_content`` (and the
    content holds no non-empty inline ``<think>`` block), it is prepended
    in a ``<think>...</think>`` block so :func:`core.response.clean_model_response`
    surfaces it uniformly. Raises on transport errors after LiteLLM has
    exhausted its retries — callers handle that with a try/except + st.error,
    the same pattern the old per-provider wrappers used.
    """
    client = _get_langsmith_client()
    if client is not None and traceable is not None:
        @traceable(
            run_type="llm",
            name=config.trace_name,
            tags=list(config.trace_tags),
            client=client,
        )
        def _traced(messages: list[dict], *, run_tree) -> str:
            content = _raw_call(config, messages)
            _stash_run_id(run_tree.id)
            return content

        return _traced(messages)

    return _raw_call(config, messages)


def call_llm_stream(config: LLMConfig, messages: list[dict]) -> Iterator[str]:
    """Stream text deltas from any supported provider.

    Yields raw assistant content as it arrives. Reasoning that a provider
    reports via LiteLLM's normalised ``delta.reasoning_content`` is yielded as
    :class:`core.response.Reasoning` chunks, so
    :func:`core.response.stream_filter_thinking` suppresses it live and
    :func:`core.response.clean_stream_response` extracts it afterwards. The run_id is published into session_state at the start so
    the LangSmith feedback widget can pick it up even if the user clicks
    thumbs-up mid-stream.
    """
    client = _get_langsmith_client()
    if client is not None and traceable is not None:
        @traceable(
            run_type="llm",
            name=config.trace_name,
            tags=list(config.trace_tags),
            client=client,
        )
        def _traced(messages: list[dict], *, run_tree) -> Iterator[str]:
            _stash_run_id(run_tree.id)
            yield from _raw_stream(config, messages)

        return _traced(messages)

    return _raw_stream(config, messages)
