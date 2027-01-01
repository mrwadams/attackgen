"""Tests for `core.llm._build_litellm_kwargs` and `call_llm`."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import core.llm as llm_module
from core.response import (
    Reasoning,
    clean_model_response,
    clean_stream_response,
    stream_filter_thinking,
)
from core.schemas import LLMConfig

_build_litellm_kwargs = llm_module._build_litellm_kwargs
call_llm = llm_module.call_llm
GEMINI_SAFETY_SETTINGS = llm_module.GEMINI_SAFETY_SETTINGS


def test_kwargs_always_set_num_retries_to_three() -> None:
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")
    kwargs = _build_litellm_kwargs(config)
    assert kwargs["num_retries"] == 3


def test_kwargs_set_cloud_default_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ATTACKGEN_LLM_TIMEOUT", raising=False)
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")
    kwargs = _build_litellm_kwargs(config)
    assert kwargs["timeout"] == llm_module.DEFAULT_LLM_TIMEOUT == 600.0


def test_kwargs_set_longer_default_timeout_for_custom_local_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("ATTACKGEN_LLM_TIMEOUT", raising=False)
    config = LLMConfig(
        provider="Custom",
        model_name="qwen3:32b",
        api_base="http://127.0.0.1:11434/v1",
    )
    kwargs = _build_litellm_kwargs(config)
    assert kwargs["timeout"] == llm_module.DEFAULT_CUSTOM_LLM_TIMEOUT == 1800.0


def test_kwargs_respect_explicit_config_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ATTACKGEN_LLM_TIMEOUT", "90")
    config = LLMConfig(
        provider="OpenAI API", model_name="gpt-5.5", api_key="k", timeout=45.0
    )
    assert _build_litellm_kwargs(config)["timeout"] == 45.0


def test_kwargs_config_timeout_zero_disables_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ATTACKGEN_LLM_TIMEOUT", "90")
    config = LLMConfig(
        provider="Custom",
        model_name="qwen3:32b",
        api_base="http://127.0.0.1:11434/v1",
        timeout=0,
    )
    assert "timeout" not in _build_litellm_kwargs(config)


@pytest.mark.parametrize(
    "env_value, expected",
    [
        ("120", 120.0),
        ("45.5", 45.5),
        ("-10", llm_module.DEFAULT_LLM_TIMEOUT),
        ("not-a-number", llm_module.DEFAULT_LLM_TIMEOUT),
    ],
)
def test_kwargs_timeout_env_override(
    monkeypatch: pytest.MonkeyPatch, env_value: str, expected: float
) -> None:
    monkeypatch.setenv("ATTACKGEN_LLM_TIMEOUT", env_value)
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")
    assert _build_litellm_kwargs(config)["timeout"] == expected


@pytest.mark.parametrize(
    "env_value", ["0", "0.0", "none", "NONE", "off", "false", "disable", "disabled"]
)
def test_kwargs_timeout_env_can_disable_timeout(
    monkeypatch: pytest.MonkeyPatch, env_value: str
) -> None:
    monkeypatch.setenv("ATTACKGEN_LLM_TIMEOUT", env_value)
    config = LLMConfig(
        provider="Custom",
        model_name="qwen3:32b",
        api_base="http://127.0.0.1:11434/v1",
    )
    assert "timeout" not in _build_litellm_kwargs(config)


def test_tenacity_is_installed_for_litellms_retry_path() -> None:
    """`num_retries=3` above sends every failed call through litellm's retry
    helper, which imports tenacity lazily and turns a missing install into
    "tenacity import failed please run `pip install tenacity`" — replacing the
    provider's real error with a bogus instruction. litellm does not declare
    tenacity, and Streamlit declared it through 1.61 and dropped it in 1.62, so
    `pyproject.toml` names it and this pins that it is actually resolvable.
    """
    assert importlib.util.find_spec("tenacity") is not None, (
        "tenacity is missing: litellm's retry path will mask every provider "
        "error. It is listed in pyproject.toml — check the resolve."
    )


def test_openai_provider_uses_max_completion_tokens() -> None:
    """Routing is keyed off the OpenAI provider, not a per-model flag: every
    current OpenAI chat model takes max_completion_tokens, not max_tokens."""
    config = LLMConfig(
        provider="OpenAI API",
        model_name="gpt-5.5",
        api_key="k",
        max_tokens=4096,
    )
    kwargs = _build_litellm_kwargs(config)
    assert kwargs["max_completion_tokens"] == 4096
    assert "max_tokens" not in kwargs
    # OpenAI keeps the empty litellm_prefix, so the model string is bare.
    assert kwargs["model"] == "gpt-5.5"


def test_openai_provider_without_max_tokens_omits_completion_tokens() -> None:
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")
    kwargs = _build_litellm_kwargs(config)
    assert "max_completion_tokens" not in kwargs
    assert "max_tokens" not in kwargs


def test_openai_provider_omits_temperature() -> None:
    """gpt-5.x reject any temperature but the default (1), so we must not send
    one — otherwise litellm raises BadRequestError (regression: v0.13). The
    whole OpenAI family is the reasoning family, so we gate on the provider."""
    config = LLMConfig(
        provider="OpenAI API", model_name="gpt-5.5", api_key="k", temperature=0.7
    )
    kwargs = _build_litellm_kwargs(config)
    assert "temperature" not in kwargs


def test_models_that_reject_temperature_omit_it() -> None:
    """Claude 4.7 and later return `temperature is deprecated for this model`
    as a 400, exactly like the gpt-5.x family. Gated per model rather than per
    provider, because Haiku 4.5 on the same provider still accepts one."""
    config = LLMConfig(
        provider="Anthropic API",
        model_name="claude-sonnet-5",
        api_key="k",
        temperature=0.7,
    )
    assert "temperature" not in _build_litellm_kwargs(config)


def test_models_that_accept_temperature_still_send_it() -> None:
    config = LLMConfig(
        provider="Anthropic API",
        model_name="claude-haiku-4-5-20251001",
        api_key="k",
        temperature=0.7,
    )
    assert _build_litellm_kwargs(config)["temperature"] == 0.7


def test_unregistered_model_sends_temperature() -> None:
    """A local endpoint's model isn't in the registry; Ollama and LM Studio
    both expect a temperature, so the unknown case must not suppress it."""
    config = LLMConfig(
        provider="Custom",
        model_name="some-local-model",
        api_base="http://127.0.0.1:1234/v1",
        temperature=0.7,
    )
    assert _build_litellm_kwargs(config)["temperature"] == 0.7


def test_every_registered_anthropic_model_matches_reality() -> None:
    """Pins the flags against what the API actually accepted when probed on
    2026-08-07, plus Anthropic's documented removal of the sampling parameters
    from Claude 4.7 onwards — every model in the registry above Haiku 4.5
    returns a 400 for a custom temperature.

    The expectation is an allow-list of the models *verified* to accept a
    temperature, so the test fails in the unsafe direction: `supports_temperature`
    defaults to True, and an entry added without checking the flag is absent from
    `accepts`, trips this assertion, and never reaches a user as a 400 at
    generation time. Listing the rejecting models instead would let exactly that
    entry pass."""
    from core.models import get_models_for_provider

    accepts = {"claude-haiku-4-5-20251001"}
    for model in get_models_for_provider("Anthropic API"):
        expected = model.model_id in accepts
        assert model.supports_temperature is expected, model.model_id


def test_anthropic_defaults_max_tokens_to_16000_when_unset() -> None:
    config = LLMConfig(
        provider="Anthropic API", model_name="claude-sonnet-5", api_key="k"
    )
    kwargs = _build_litellm_kwargs(config)
    assert kwargs["max_tokens"] == 16000
    assert kwargs["model"] == "anthropic/claude-sonnet-5"


def test_anthropic_respects_explicit_max_tokens() -> None:
    config = LLMConfig(
        provider="Anthropic API",
        model_name="claude-sonnet-5",
        api_key="k",
        max_tokens=8000,
    )
    kwargs = _build_litellm_kwargs(config)
    assert kwargs["max_tokens"] == 8000


def test_google_ai_attaches_safety_settings() -> None:
    config = LLMConfig(
        provider="Google AI API", model_name="gemini-3.1-pro-preview", api_key="k"
    )
    kwargs = _build_litellm_kwargs(config)
    assert kwargs["safety_settings"] == GEMINI_SAFETY_SETTINGS
    assert kwargs["model"] == "gemini/gemini-3.1-pro-preview"


def test_custom_provider_strips_prefix_and_forces_openai_routing() -> None:
    config = LLMConfig(
        provider="Custom",
        model_name="my-local-model",
        api_base="http://127.0.0.1:1234/v1",
    )
    kwargs = _build_litellm_kwargs(config)
    # Bare model name — no openai/ prefix even though the provider has one.
    assert kwargs["model"] == "my-local-model"
    assert kwargs["custom_llm_provider"] == "openai"
    assert kwargs["api_base"] == "http://127.0.0.1:1234/v1"
    # Falls back to a placeholder when none provided.
    assert kwargs["api_key"] == "not-required"


def test_custom_provider_with_slash_in_model_name_regression() -> None:
    """Regression test: LiteLLM's auto-detection misroutes "qwen/qwen3-32b"
    by reading "qwen" as a provider. Setting custom_llm_provider="openai" and
    sending the bare model name bypasses that. Fixed in commit 479d578."""
    config = LLMConfig(
        provider="Custom",
        model_name="qwen/qwen3-32b",
        api_base="http://127.0.0.1:1234/v1",
        api_key="actual-key",
    )
    kwargs = _build_litellm_kwargs(config)
    assert kwargs["model"] == "qwen/qwen3-32b"
    assert kwargs["custom_llm_provider"] == "openai"
    # User-provided key wins over the "not-required" fallback.
    assert kwargs["api_key"] == "actual-key"


@pytest.fixture
def disable_langsmith(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force the LangSmith-bypass path so call_llm hits _raw_call directly."""
    monkeypatch.setattr(llm_module, "_get_langsmith_client", lambda: None)


def test_call_llm_returns_completion_content(
    disable_langsmith, mock_litellm_completion
) -> None:
    mock_litellm_completion.content = "hello world"
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")

    result = call_llm(config, [{"role": "user", "content": "hi"}])

    assert result == "hello world"
    assert len(mock_litellm_completion.calls) == 1


def test_call_llm_handles_empty_choices(
    disable_langsmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    monkeypatch.setattr(litellm, "completion", lambda **_k: SimpleNamespace(choices=[]))
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")

    assert call_llm(config, [{"role": "user", "content": "hi"}]) == ""


def test_call_llm_stream_skips_empty_choices_and_closes_stream(
    disable_langsmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    """OpenAI-compatible providers frequently emit trailing usage/metadata chunks
    with `choices=[]`; streaming must skip them rather than raising IndexError,
    and close the underlying stream when the caller exits early."""
    import litellm

    closed = False

    class _FakeStream:
        def __init__(self) -> None:
            self._items = iter(
                [
                    SimpleNamespace(choices=[]),
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="hello "))]
                    ),
                    SimpleNamespace(choices=[SimpleNamespace(delta=None)]),
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="world"))]
                    ),
                    SimpleNamespace(choices=[]),
                ]
            )

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._items)

        def close(self) -> None:
            nonlocal closed
            closed = True

    monkeypatch.setattr(litellm, "completion", lambda **_k: _FakeStream())
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")

    chunks = list(llm_module.call_llm_stream(config, [{"role": "user", "content": "hi"}]))

    assert chunks == ["hello ", "world"]
    assert closed is True


def test_call_llm_stream_closes_underlying_stream_on_early_exit(
    disable_langsmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    closed = False

    class _FakeStream:
        def __init__(self) -> None:
            self._items = iter(
                [
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="first"))]
                    ),
                    SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="second"))]
                    ),
                ]
            )

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._items)

        def close(self) -> None:
            nonlocal closed
            closed = True

    monkeypatch.setattr(litellm, "completion", lambda **_k: _FakeStream())
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")

    gen = llm_module.call_llm_stream(config, [{"role": "user", "content": "hi"}])
    assert next(gen) == "first"
    gen.close()

    assert closed is True


def test_call_llm_passes_built_kwargs_to_litellm(
    disable_langsmith, mock_litellm_completion
) -> None:
    config = LLMConfig(
        provider="Anthropic API", model_name="claude-sonnet-5", api_key="k"
    )
    messages = [{"role": "user", "content": "hi"}]

    call_llm(config, messages)

    _args, kwargs = mock_litellm_completion.calls[0]
    assert kwargs["messages"] == messages
    assert kwargs["model"] == "anthropic/claude-sonnet-5"
    assert kwargs["max_tokens"] == 16000
    assert kwargs["api_key"] == "k"
    assert kwargs["num_retries"] == 3


def test_stash_run_id_swallows_missing_streamlit_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Headless callers hit the traced path without a Streamlit ScriptRunContext.

    Writing to ``st.session_state`` then raises; ``_stash_run_id`` must swallow it
    so an MCP-server generate call doesn't crash when LANGCHAIN_API_KEY is set.
    """
    class _Exploding:
        def __setitem__(self, key, value):
            raise RuntimeError("no ScriptRunContext")

    monkeypatch.setattr(llm_module.st, "session_state", _Exploding())
    # Must not raise.
    llm_module._stash_run_id("some-run-id")


def test_langchain_key_in_dotenv_does_not_turn_on_tracing(tmp_path) -> None:
    """LiteLLM's DEV mode calls load_dotenv() at import, and under `python -c`
    that searches the cwd. Importing core.llm from a cwd whose .env sets
    LANGCHAIN_API_KEY must still leave tracing off, because core.llm defaults
    LITELLM_MODE to PRODUCTION before importing LiteLLM."""
    (tmp_path / ".env").write_text("LANGCHAIN_API_KEY=dotenv-langsmith-key\n")
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"LANGCHAIN_API_KEY", "LANGCHAIN_TRACING_V2", "LITELLM_MODE"}
    }
    env["PYTHONPATH"] = str(Path(llm_module.__file__).parent.parent)
    # Isolate HOME so a developer's ~/.streamlit/secrets.toml cannot bleed in.
    env["HOME"] = str(tmp_path)
    probe = (
        "import json, os, core.llm; "
        "print(json.dumps([core.llm._get_langsmith_client() is None, "
        "os.getenv('LANGCHAIN_API_KEY'), os.getenv('LANGCHAIN_TRACING_V2'), "
        "os.getenv('LITELLM_MODE')]))"
    )

    out = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip().splitlines()[-1]

    tracing_off, key, tracing_env, mode = json.loads(out)
    assert tracing_off
    assert key is None
    assert tracing_env is None
    assert mode == "PRODUCTION"


def test_langsmith_client_resolves_lazily_from_streamlit_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression guard: when LANGCHAIN_API_KEY is only in .streamlit/secrets.toml
    (not os.environ at import time), _get_langsmith_client resolves it lazily
    from st.secrets and caches the resulting Client."""
    created_keys: list[str] = []

    class _FakeClient:
        def __init__(self, *, api_key: str) -> None:
            created_keys.append(api_key)
            self.api_key = api_key

    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    monkeypatch.setattr(llm_module, "_langsmith_clients", {})
    monkeypatch.setattr(llm_module, "Client", _FakeClient)
    monkeypatch.setattr(llm_module.st, "secrets", {"LANGCHAIN_API_KEY": "ls-secret-key"})

    first = llm_module._get_langsmith_client()
    second = llm_module._get_langsmith_client()

    assert first is not None
    assert first is second
    assert created_keys == ["ls-secret-key"]
    assert os.getenv("LANGCHAIN_TRACING_V2") == "true"


def test_langsmith_client_returns_none_without_enabling_tracing_when_unconfigured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    monkeypatch.setattr(llm_module, "_langsmith_clients", {})
    monkeypatch.setattr(llm_module.st, "secrets", {})

    assert llm_module._get_langsmith_client() is None
    assert os.getenv("LANGCHAIN_TRACING_V2") is None


# ---------------------------------------------------------------------------
# LiteLLM normalised reasoning_content extraction (non-streaming & streaming)
# ---------------------------------------------------------------------------


def test_call_llm_wraps_reasoning_content_for_clean_model_response(
    disable_langsmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    reasoning_content="step 1\nstep 2",
                    content="# Scenario\n\nBody.",
                )
            )
        ]
    )
    monkeypatch.setattr(litellm, "completion", lambda **_k: response)
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")

    raw = call_llm(config, [{"role": "user", "content": "hi"}])
    assert raw == "<think>\nstep 1\nstep 2\n</think>\n# Scenario\n\nBody."

    thinking, cleaned = clean_model_response(raw)
    assert thinking == "step 1\nstep 2"
    assert cleaned == "# Scenario\n\nBody."


def test_call_llm_does_not_duplicate_inline_think_tags(
    disable_langsmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    reasoning_content="duplicated reasoning",
                    content="<think>inline reasoning</think>\n# Scenario",
                )
            )
        ]
    )
    monkeypatch.setattr(litellm, "completion", lambda **_k: response)
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")

    raw = call_llm(config, [{"role": "user", "content": "hi"}])
    assert raw == "<think>inline reasoning</think>\n# Scenario"


def test_call_llm_ignores_empty_or_non_string_reasoning_content(
    disable_langsmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")
    for reasoning in (None, "", "   \n ", MagicMock()):
        msg = MagicMock()
        msg.content = "plain answer"
        msg.reasoning_content = reasoning
        monkeypatch.setattr(
            litellm,
            "completion",
            lambda _m=msg, **_k: SimpleNamespace(choices=[SimpleNamespace(message=_m)]),
        )
        assert call_llm(config, [{"role": "user", "content": "hi"}]) == "plain answer"


def test_call_llm_handles_reasoning_only_without_content(
    disable_langsmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    reasoning_content="ran out of tokens while thinking",
                    content=None,
                )
            )
        ]
    )
    monkeypatch.setattr(litellm, "completion", lambda **_k: response)
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")

    raw = call_llm(config, [{"role": "user", "content": "hi"}])
    thinking, cleaned = clean_model_response(raw)
    assert thinking == "ran out of tokens while thinking"
    assert cleaned == ""


def test_call_llm_stream_wraps_reasoning_content_and_filters_live(
    disable_langsmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    chunks_in = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(reasoning_content="first ", content="")
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(reasoning_content="thought", content=None)
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(reasoning_content=None, content="# Scenario\n")
                )
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    delta=SimpleNamespace(reasoning_content=None, content="Body.")
                )
            ]
        ),
    ]
    monkeypatch.setattr(litellm, "completion", lambda **_k: iter(chunks_in))
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")

    raw_chunks = list(
        llm_module.call_llm_stream(config, [{"role": "user", "content": "hi"}])
    )
    assert raw_chunks == ["first ", "thought", "# Scenario\n", "Body."]
    assert [isinstance(c, Reasoning) for c in raw_chunks] == [True, True, False, False]

    visible = "".join(stream_filter_thinking(raw_chunks))
    assert visible == "# Scenario\nBody."

    thinking, cleaned = clean_stream_response(raw_chunks)
    assert thinking == "first thought"
    assert cleaned == "# Scenario\nBody."


def test_call_llm_stream_handles_interleaved_reasoning_blocks(
    disable_langsmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    chunks_in = [
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content="plan 1"))]
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Part 1."))]
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content="plan 2"))]
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="Part 2."))]
        ),
    ]
    monkeypatch.setattr(litellm, "completion", lambda **_k: iter(chunks_in))
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")

    raw_chunks = list(
        llm_module.call_llm_stream(config, [{"role": "user", "content": "hi"}])
    )
    visible = "".join(stream_filter_thinking(raw_chunks))
    assert "plan 1" not in visible
    assert "plan 2" not in visible
    assert "Part 1." in visible and "Part 2." in visible

    thinking, cleaned = clean_stream_response(raw_chunks)
    assert thinking == "plan 1\n\nplan 2"
    assert cleaned == "Part 1.Part 2."


def test_call_llm_stream_closes_think_block_when_only_reasoning_arrives(
    disable_langsmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    chunks_in = [
        SimpleNamespace(
            choices=[
                SimpleNamespace(delta=SimpleNamespace(reasoning_content="only "))
            ]
        ),
        SimpleNamespace(
            choices=[
                SimpleNamespace(delta=SimpleNamespace(reasoning_content="thinking"))
            ]
        ),
    ]
    monkeypatch.setattr(litellm, "completion", lambda **_k: iter(chunks_in))
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")

    raw_chunks = list(
        llm_module.call_llm_stream(config, [{"role": "user", "content": "hi"}])
    )
    assert raw_chunks == ["only ", "thinking"]
    assert "".join(stream_filter_thinking(raw_chunks)) == ""
    thinking, cleaned = clean_stream_response(raw_chunks)
    assert thinking == "only thinking"
    assert cleaned == ""


def test_call_llm_stream_ignores_non_string_reasoning_and_handles_early_close(
    disable_langsmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    closed = False

    class _FakeStream:
        def __init__(self) -> None:
            mock_delta = MagicMock()
            mock_delta.reasoning_content = MagicMock()
            mock_delta.content = "visible"
            self._items = iter(
                [
                    SimpleNamespace(choices=[SimpleNamespace(delta=mock_delta)]),
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(reasoning_content="mid-thought")
                            )
                        ]
                    ),
                    SimpleNamespace(
                        choices=[
                            SimpleNamespace(
                                delta=SimpleNamespace(reasoning_content="never read")
                            )
                        ]
                    ),
                ]
            )

        def __iter__(self):
            return self

        def __next__(self):
            return next(self._items)

        def close(self) -> None:
            nonlocal closed
            closed = True

    monkeypatch.setattr(litellm, "completion", lambda **_k: _FakeStream())
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")

    gen = llm_module.call_llm_stream(config, [{"role": "user", "content": "hi"}])
    assert next(gen) == "visible"
    chunk = next(gen)
    assert chunk == "mid-thought" and isinstance(chunk, Reasoning)
    gen.close()

    assert closed is True


def _stream_of(*deltas: dict) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(**d))])
        for d in deltas
    ]


def test_call_llm_stream_reasoning_mid_reply_leaves_markdown_intact(
    disable_langsmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    chunks_in = _stream_of(
        {"content": "# Title\n\n## Scen"},
        {"reasoning_content": "RC-INTERLEAVED"},
        {"content": "ario Title & Overview\n\n| a | b"},
        {"reasoning_content": "RC-TABLE"},
        {"content": " |\n|---|---|\n| 1 | 2 |"},
    )
    monkeypatch.setattr(litellm, "completion", lambda **_k: iter(chunks_in))
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")

    raw_chunks = list(
        llm_module.call_llm_stream(config, [{"role": "user", "content": "hi"}])
    )
    expected = "# Title\n\n## Scenario Title & Overview\n\n| a | b |\n|---|---|\n| 1 | 2 |"
    assert "".join(stream_filter_thinking(raw_chunks)) == expected
    thinking, cleaned = clean_stream_response(raw_chunks)
    assert cleaned == expected
    assert thinking == "RC-INTERLEAVED\n\nRC-TABLE"


def test_call_llm_stream_prefers_inline_think_over_reasoning_content(
    disable_langsmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    reply = "<think>INLINE reasoning</think>Body."
    monkeypatch.setattr(
        litellm,
        "completion",
        lambda **_k: iter(
            _stream_of({"reasoning_content": "RC-DUPLICATE"}, {"content": reply})
        ),
    )
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")

    raw_chunks = list(
        llm_module.call_llm_stream(config, [{"role": "user", "content": "hi"}])
    )
    assert clean_stream_response(raw_chunks) == ("INLINE reasoning", "Body.")

    # The non-streaming path resolves the same response the same way.
    message = SimpleNamespace(content=reply, reasoning_content="RC-DUPLICATE")
    monkeypatch.setattr(
        litellm,
        "completion",
        lambda **_k: SimpleNamespace(choices=[SimpleNamespace(message=message)]),
    )
    raw = call_llm(config, [{"role": "user", "content": "hi"}])
    assert clean_model_response(raw) == ("INLINE reasoning", "Body.")


def test_call_llm_keeps_reasoning_when_content_only_mentions_the_tag(
    disable_langsmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    message = SimpleNamespace(
        content="Models wrap reasoning in a <think> tag.", reasoning_content="RC"
    )
    monkeypatch.setattr(
        litellm,
        "completion",
        lambda **_k: SimpleNamespace(choices=[SimpleNamespace(message=message)]),
    )
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")

    thinking, cleaned = clean_model_response(
        call_llm(config, [{"role": "user", "content": "hi"}])
    )
    assert thinking == "RC"
    assert cleaned == "Models wrap reasoning in a <think> tag."


def test_call_llm_keeps_think_tags_in_reasoning_out_of_the_reply(
    disable_langsmith, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    message = SimpleNamespace(
        content="# Body", reasoning_content="Never emit </think> in the reply."
    )
    monkeypatch.setattr(
        litellm,
        "completion",
        lambda **_k: SimpleNamespace(choices=[SimpleNamespace(message=message)]),
    )
    config = LLMConfig(provider="OpenAI API", model_name="gpt-5.5", api_key="k")

    thinking, cleaned = clean_model_response(
        call_llm(config, [{"role": "user", "content": "hi"}])
    )
    assert cleaned == "# Body"
    assert thinking == "Never emit  in the reply."
