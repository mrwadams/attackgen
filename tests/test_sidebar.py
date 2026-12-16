"""State-contract tests for the shared Setup sidebar."""

from __future__ import annotations

from contextlib import nullcontext

import litellm
import pytest
import streamlit as st

import core.sidebar as sidebar_module

INDUSTRIES = sidebar_module.INDUSTRIES
get_setup_state = sidebar_module.get_setup_state
is_valid_api_base = sidebar_module.is_valid_api_base
render_setup_sidebar = sidebar_module.render_setup_sidebar


def test_persisted_selections_and_environment_credential_are_complete() -> None:
    state = {
        "chosen_model_provider": "Anthropic API",
        "llm_model_name": "claude-sonnet-5",
        "matrix": "ICS",
        "industry": "Energy / Utilities",
        "company_size": "Large (201-1,000 employees)",
    }
    env = {"ANTHROPIC_API_KEY": "env-secret"}

    setup = get_setup_state(state, env)

    assert setup.complete is True
    assert setup.blockers == ()
    assert setup.api_key == "env-secret"


def test_missing_required_fields_report_every_blocker_without_model_call(
    monkeypatch,
) -> None:
    model_calls: list[None] = []

    def fail_if_called(*_args, **_kwargs):
        model_calls.append(None)
        raise AssertionError("setup validation must not invoke a model")

    monkeypatch.setattr(litellm, "completion", fail_if_called)

    setup = get_setup_state({"chosen_model_provider": "OpenAI API"}, {})

    assert setup.complete is False
    assert setup.blockers == (
        "Enter your OpenAI API key in the Setup sidebar.",
        "Select or enter a model in the Setup sidebar.",
        "Select a MITRE framework in the Setup sidebar.",
        "Select your company's industry in the Setup sidebar.",
        "Select your company's size in the Setup sidebar.",
    )
    assert model_calls == []


def test_custom_provider_requires_endpoint_and_model_but_not_api_key() -> None:
    setup = get_setup_state(
        {
            "chosen_model_provider": "Custom",
            "matrix": "Enterprise",
            "industry": "Technology / IT",
            "company_size": "Small (1-50 employees)",
        },
        {},
    )

    assert setup.blockers == (
        "Enter a base URL in the Setup sidebar.",
        "Select or enter a model in the Setup sidebar.",
    )


def test_industries_offer_wholesale_distribution_and_industrial_supply_separately() -> None:
    assert "Wholesale Distribution" in INDUSTRIES
    assert "Industrial Supply" in INDUSTRIES
    assert "Wholesale Distribution and Industrial Supply" not in INDUSTRIES


@pytest.mark.parametrize(
    "url, expected",
    [
        ("http://127.0.0.1:1234/v1", True),
        ("https://api.example.com/v1", True),
        ("http://localhost:11434/v1", True),
        ("ftp://example.com/v1", False),
        ("file:///etc/passwd", False),
        ("javascript:alert(1)", False),
        ("not-a-url", False),
        ("https://", False),
        ("", False),
    ],
)
def test_is_valid_api_base(url: str, expected: bool) -> None:
    assert is_valid_api_base(url) is expected


def test_custom_provider_rejects_invalid_api_base_scheme() -> None:
    setup = get_setup_state(
        {
            "chosen_model_provider": "Custom",
            "llm_api_base": "file:///etc/passwd",
            "llm_model_name": "llama3.1",
            "matrix": "Enterprise",
            "industry": "Technology / IT",
            "company_size": "Small (1-50 employees)",
        },
        {},
    )

    assert setup.complete is False
    assert setup.blockers == (
        "Enter a valid http:// or https:// base URL in the Setup sidebar.",
    )


def test_render_setup_sidebar_never_exposes_custom_env_api_key_in_text_input(
    fake_session_state, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression guard: CUSTOM_API_KEY from .env must not be passed as `value=` to
    `st.text_input`, which would transmit the server secret to the browser DOM."""
    fake_session_state["chosen_model_provider"] = "Custom"
    monkeypatch.setenv("CUSTOM_API_KEY", "super-secret-custom-key")
    monkeypatch.setattr(sidebar_module, "load_dotenv", lambda: None)
    monkeypatch.setattr(sidebar_module, "restore_from_query_params", lambda: None)
    monkeypatch.setattr(sidebar_module, "sync_to_query_params", lambda: None)
    monkeypatch.setattr(st, "sidebar", nullcontext())
    monkeypatch.setattr(st, "markdown", lambda *_a, **_k: None)

    success_messages: list[str] = []
    text_input_calls: list[dict] = []

    monkeypatch.setattr(st, "success", success_messages.append)
    monkeypatch.setattr(
        st,
        "selectbox",
        lambda label, options, index=0, **_k: options[index] if index is not None else None,
    )
    monkeypatch.setattr(st, "radio", lambda _label, options, index=0, **_k: options[index])

    def _fake_text_input(label, value="", **kwargs):
        text_input_calls.append({"label": label, "value": value, **kwargs})
        return value

    monkeypatch.setattr(st, "text_input", _fake_text_input)

    setup = render_setup_sidebar()

    assert setup.api_key == "super-secret-custom-key"
    assert fake_session_state["llm_api_key"] == "super-secret-custom-key"
    assert "API key loaded from .env" in success_messages
    assert all(
        "super-secret-custom-key" not in str(call["value"]) for call in text_input_calls
    )
