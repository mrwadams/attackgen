"""Page-level tests for the AttackGen Assistant page, driven by Streamlit's AppTest.

Each editing target is driven end to end: its panels, chat, apply and
downloads. The model calls are replaced, so no assertion depends on wording a
model would choose.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import NamedTuple

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from core.detections import DefenseCompanion
from core.request import ScenarioRequest
from core.result import HANDOFF_KEY, Original, Result
from core.routes import ASSISTANT_PAGE, WELCOME_PAGE
from core.schemas import MODEL_KEY, PROVIDER_KEY
from core.sidebar import COMPANY_SIZES

_PAGE = str(Path(__file__).resolve().parent.parent / ASSISTANT_PAGE.path)
_RESULT_KEY = "threat_group_result"

_SCENARIO = "# APT29 Scenario\n\nBody."
_NARRATIVE = "## Detection walkthrough\n\nWatch the logs."
_SCENARIO_FILE = "AttackGen_APT29_Enterprise_20260908-093000.md"
_DEFENSE_FILE = "AttackGen_APT29_Enterprise_20260908-093000_detection.md"


def _page(monkeypatch: pytest.MonkeyPatch, *, narrative: bool = True) -> AppTest:
    """The Assistant page after a threat-group generation, with setup complete."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    # AppTest runs this page alone, so links to its sibling pages cannot resolve.
    monkeypatch.setattr(st, "page_link", lambda *_a, **_k: None)
    at = AppTest.from_file(_PAGE, default_timeout=60)
    at.session_state[PROVIDER_KEY] = "OpenAI API"
    at.session_state[MODEL_KEY] = "gpt-5.5"
    at.session_state["matrix"] = "Enterprise"
    at.session_state["industry"] = "Finance / Banking"
    at.session_state["company_size"] = COMPANY_SIZES[1]

    at.session_state[_RESULT_KEY] = Result(
        page_id="threat_group",
        text=_SCENARIO,
        filename=_SCENARIO_FILE,
        request=ScenarioRequest(captured_at="2026-09-08T09:30:00+00:00"),
        defense=(
            DefenseCompanion(
                deterministic_md="## Reference\n\nT1566",
                title="APT29",
                filename=_DEFENSE_FILE,
                narrative_md=_NARRATIVE,
            )
            if narrative
            else None
        ),
    )
    at.session_state[HANDOFF_KEY] = "threat_group"
    at.run()
    assert not at.exception
    return at


def _pick(at: AppTest, label: str) -> None:
    next(r for r in at.radio if r.label == "Editing:").set_value(label).run()
    assert not at.exception


def _download_labels(at: AppTest) -> list[str]:
    return [d.proto.label for d in at.get("download_button")]


def _chat_text(at: AppTest) -> str:
    return "\n".join(m.value for msg in at.chat_message for m in msg.markdown)


class TargetCase(NamedTuple):
    label: str
    panels: list[str]
    downloads: list[str]
    prompt: str  # a phrase of the target's system prompt
    note: str  # the chat note after a successful apply
    text_after_apply: str
    narrative_after_apply: str


TARGET_CASES = [
    TargetCase(
        label="Scenario",
        panels=["Generated Scenario"],
        downloads=["Download Scenario"],
        prompt="helps users update and ask questions about their incident response scenario",
        note="✅ Applied changes to the scenario.",
        text_after_apply="# Revised scenario",
        narrative_after_apply=_NARRATIVE,
    ),
    TargetCase(
        label="Detection & Response",
        panels=["Detection & Response Narrative"],
        downloads=["Download Detection & Response"],
        prompt="helps users refine the purple-team Detection & Response narrative",
        note="✅ Applied changes to the Detection & Response narrative.",
        text_after_apply=_SCENARIO,
        narrative_after_apply="## Revised narrative",
    ),
    TargetCase(
        label="Scenario + Detection & Response",
        panels=["Generated Scenario", "Detection & Response Narrative"],
        downloads=["Download Scenario", "Download Detection & Response"],
        prompt="helps users refine an incident response scenario and its accompanying",
        note="✅ Applied changes to the scenario and the Detection & Response narrative.",
        text_after_apply="# Revised scenario",
        narrative_after_apply="## Revised narrative",
    ),
]


@pytest.mark.parametrize("case", TARGET_CASES, ids=lambda c: c.label)
def test_each_target_shows_its_panels_and_downloads(monkeypatch, case):
    at = _page(monkeypatch)
    _pick(at, case.label)

    assert [e.label for e in at.expander] == case.panels
    assert _download_labels(at) == case.downloads


@pytest.mark.parametrize("case", TARGET_CASES, ids=lambda c: c.label)
def test_each_target_chats_then_applies_and_stashes_the_original(monkeypatch, case):
    sent: list[list[dict[str, str]]] = []

    def _stream(_config, messages):
        sent.append(messages)
        yield "Sure, shortened."

    def _call_llm(_config, messages):
        content = messages[1]["content"]
        if content.startswith("Here is the current incident response scenario"):
            return "# Revised scenario"
        return "## Revised narrative"

    monkeypatch.setattr("core.assistant.call_llm_stream", _stream)
    monkeypatch.setattr("core.assistant.call_llm", _call_llm)

    at = _page(monkeypatch)
    _pick(at, case.label)
    at.chat_input[0].set_value("Shorten it.").run()

    assert not at.exception
    assert case.prompt in sent[0][0]["content"]
    assert "Shorten it." in _chat_text(at)
    assert "Sure, shortened." in _chat_text(at)

    next(b for b in at.button if b.label == "Apply changes to downloads").click().run()

    assert not at.exception
    assert case.note in _chat_text(at)
    result = at.session_state[_RESULT_KEY]
    # The original Revert to original restores is what the page generated.
    assert result.original == Original(_SCENARIO, _NARRATIVE)
    assert result.text == case.text_after_apply
    assert result.narrative == case.narrative_after_apply


def test_without_a_narrative_only_the_scenario_is_offered(monkeypatch):
    at = _page(monkeypatch, narrative=False)

    assert not [r for r in at.radio if r.label == "Editing:"]
    assert [e.label for e in at.expander] == ["Generated Scenario"]
    assert _download_labels(at) == ["Download Scenario"]


def test_each_target_keeps_its_own_conversation(monkeypatch):
    monkeypatch.setattr("core.assistant.call_llm_stream", lambda _c, _m: iter(["Done."]))
    at = _page(monkeypatch)
    at.chat_input[0].set_value("Scenario turn.").run()

    _pick(at, "Detection & Response")

    assert "Scenario turn." not in _chat_text(at)
    _pick(at, "Scenario")
    assert "Scenario turn." in _chat_text(at)


def _apply_button(at: AppTest):
    return next(b for b in at.button if b.label == "Apply changes to downloads")


def _captions_text(at: AppTest) -> str:
    return "\n".join(c.value for c in at.caption)


def test_apply_button_requires_both_a_user_turn_and_complete_setup(monkeypatch):
    monkeypatch.setattr("core.sidebar.load_dotenv", lambda *_a, **_k: False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("core.assistant.call_llm_stream", lambda _c, _m: iter(["Done."]))
    apply_calls: list[bool] = []

    def _call_llm(_config, _messages):
        apply_calls.append(True)
        return "# Revised scenario"

    monkeypatch.setattr("core.assistant.call_llm", _call_llm)

    at = _page(monkeypatch)

    # Complete setup, no user turn yet: Apply is disabled with the chat prompt caption.
    assert _apply_button(at).disabled is True
    assert "Ask for at least one change" in _captions_text(at)

    # After a user turn with complete setup: Apply is enabled and neither helper shows.
    at.chat_input[0].set_value("Shorten it.").run()
    assert not at.exception
    assert _apply_button(at).disabled is False
    assert "Ask for at least one change" not in _captions_text(at)
    assert "Complete the Setup requirements above" not in _captions_text(at)

    # Switching to a provider without credentials makes setup incomplete even
    # though the conversation already has a user turn: Apply must disable again
    # and explain the Setup blocker rather than asking for another chat turn.
    provider_select = next(
        s for s in at.sidebar.selectbox if s.label == "Model provider"
    )
    provider_select.set_value("Anthropic API").run()
    assert not at.exception
    assert "Shorten it." in _chat_text(at)
    assert at.chat_input[0].disabled is True
    assert _apply_button(at).disabled is True
    assert "Complete the Setup requirements above" in _captions_text(at)
    assert "Ask for at least one change" not in _captions_text(at)
    assert apply_calls == []

    # Completing Setup (entering the Anthropic API key) re-enables Apply and lets it run.
    api_key_input = next(
        t for t in at.sidebar.text_input if t.label == "Anthropic API key"
    )
    api_key_input.set_value("sk-ant-test").run()
    assert not at.exception
    assert _apply_button(at).disabled is False
    assert "Complete the Setup requirements above" not in _captions_text(at)
    assert "Ask for at least one change" not in _captions_text(at)

    _apply_button(at).click().run()
    assert not at.exception
    assert len(apply_calls) == 1
    assert at.session_state[_RESULT_KEY].text == "# Revised scenario"


def test_apply_handler_does_not_call_run_apply_when_setup_is_incomplete(monkeypatch):
    """Defensive guard: even if the Apply button somehow returns True while
    setup.complete is False, run_apply must not be invoked."""
    monkeypatch.setattr("core.sidebar.load_dotenv", lambda *_a, **_k: False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("core.assistant.call_llm_stream", lambda _c, _m: iter(["Done."]))

    at = _page(monkeypatch)
    at.chat_input[0].set_value("Shorten it.").run()
    assert not at.exception

    real_button = st.button
    observed_disabled: list[bool] = []

    def _force_apply_click(label, *args, **kwargs):
        result = real_button(label, *args, **kwargs)
        if label == "Apply changes to downloads":
            observed_disabled.append(bool(kwargs.get("disabled")))
            return True
        return result

    apply_calls: list[dict[str, object]] = []

    def _unexpected_apply(*args, **kwargs):
        apply_calls.append({"args": args, "kwargs": kwargs})
        return []

    monkeypatch.setattr(st, "button", _force_apply_click)
    monkeypatch.setattr("core.assistant.run_apply", _unexpected_apply)

    provider_select = next(
        s for s in at.sidebar.selectbox if s.label == "Model provider"
    )
    provider_select.set_value("Anthropic API").run()

    assert not at.exception
    assert not at.error
    assert observed_disabled == [True]
    assert apply_calls == []
    assert at.session_state[_RESULT_KEY].text == _SCENARIO


def test_assistant_renders_back_link_in_empty_state(monkeypatch):
    links: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(st, "page_link", lambda path, **kwargs: links.append((path, kwargs)))

    at = AppTest.from_file(_PAGE, default_timeout=60)
    at.run()

    assert not at.exception
    assert (WELCOME_PAGE.path, {"label": "Back to Welcome", "icon": "⬅️"}) in links


def test_assistant_renders_back_link_with_active_scenario(monkeypatch):
    links: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr(st, "page_link", lambda path, **kwargs: links.append((path, kwargs)))

    at = AppTest.from_file(_PAGE, default_timeout=60)
    at.session_state[PROVIDER_KEY] = "OpenAI API"
    at.session_state[MODEL_KEY] = "gpt-5.5"
    at.session_state["matrix"] = "Enterprise"
    at.session_state["industry"] = "Finance / Banking"
    at.session_state["company_size"] = COMPANY_SIZES[1]
    at.session_state[_RESULT_KEY] = Result(
        page_id="threat_group",
        text=_SCENARIO,
        filename=_SCENARIO_FILE,
        request=ScenarioRequest(captured_at="2026-09-08T09:30:00+00:00"),
    )
    at.session_state[HANDOFF_KEY] = "threat_group"
    at.run()

    assert not at.exception
    assert (WELCOME_PAGE.path, {"label": "Back to Welcome", "icon": "⬅️"}) in links


def test_stream_error_surfaces_in_ui_without_polluting_history_or_apply(monkeypatch):
    sent_chat: list[list[dict[str, str]]] = []
    sent_apply: list[list[dict[str, str]]] = []
    turn = 0

    def _stream(_config, messages):
        nonlocal turn
        turn += 1
        sent_chat.append(messages)
        if turn == 2:
            raise RuntimeError("upstream 503")
        yield f"Reply {turn}."

    def _call_llm(_config, messages):
        sent_apply.append(messages)
        return "# Revised scenario"

    monkeypatch.setattr("core.assistant.call_llm_stream", _stream)
    monkeypatch.setattr("core.assistant.call_llm", _call_llm)

    at = _page(monkeypatch)
    at.chat_input[0].set_value("First request.").run()
    assert not at.exception
    assert not at.error

    at.chat_input[0].set_value("Failed request.").run()
    assert not at.exception
    assert any("upstream 503" in e.value for e in at.error)

    # Next turn must send clean multi-turn history without the error or failed prompt.
    at.chat_input[0].set_value("Third request.").run()
    assert not at.exception
    assert not at.error
    assert sent_chat[2][1:] == [
        {"role": "user", "content": "First request."},
        {"role": "assistant", "content": "Reply 1."},
        {"role": "user", "content": "Third request."},
    ]
    third_payload = "\n".join(m["content"] for m in sent_chat[2])
    assert "upstream 503" not in third_payload
    assert "Failed request." not in third_payload

    # Apply must also never see the error text or the failed turn.
    next(b for b in at.button if b.label == "Apply changes to downloads").click().run()
    assert not at.exception
    apply_payload = "\n".join(m["content"] for m in sent_apply[0])
    assert "First request." in apply_payload
    assert "Third request." in apply_payload
    assert "upstream 503" not in apply_payload
    assert "Failed request." not in apply_payload


def test_failed_first_turn_leaves_apply_disabled(monkeypatch):
    def _stream(_config, _messages):
        raise RuntimeError("rate limited")
        yield  # pragma: no cover - generator marker

    monkeypatch.setattr("core.assistant.call_llm_stream", _stream)

    at = _page(monkeypatch)
    at.chat_input[0].set_value("First attempt.").run()

    assert not at.exception
    assert any("rate limited" in e.value for e in at.error)
    apply_button = next(b for b in at.button if b.label == "Apply changes to downloads")
    assert apply_button.disabled


def test_both_target_apply_passes_revised_scenario_into_defense_call(monkeypatch):
    apply_prompts: list[str] = []

    monkeypatch.setattr("core.assistant.call_llm_stream", lambda _c, _m: iter(["Done."]))

    def _call_llm(_config, messages):
        content = messages[1]["content"]
        apply_prompts.append(content)
        if len(apply_prompts) == 1:
            return "# Revised scenario targeting DC-FIN-02"
        return "## Revised narrative monitoring DC-FIN-02"

    monkeypatch.setattr("core.assistant.call_llm", _call_llm)

    at = _page(monkeypatch)
    _pick(at, "Scenario + Detection & Response")
    at.chat_input[0].set_value("Target DC-FIN-02.").run()
    next(b for b in at.button if b.label == "Apply changes to downloads").click().run()

    assert not at.exception
    assert len(apply_prompts) == 2
    assert "DC-FIN-02" in apply_prompts[1]
    assert _SCENARIO not in apply_prompts[1]


_TARGET_NAMES = {"scenario", "defense", "both"}


def _string_constants(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]


@pytest.mark.parametrize("path", [Path(_PAGE), Path(_PAGE).parent.parent / "core" / "assistant.py"])
def test_no_bare_target_strings(path):
    assert not _TARGET_NAMES & set(_string_constants(path))


def test_page_defines_no_state_or_widget_keys():
    tree = ast.parse(Path(_PAGE).read_text(encoding="utf-8"))
    widget_keys = [
        keyword
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "key" and isinstance(keyword.value, (ast.Constant, ast.JoinedStr))
    ]
    state_subscripts = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "session_state"
        and isinstance(node.slice, (ast.Constant, ast.JoinedStr))
    ]
    state_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Attribute)
        and node.func.value.attr == "session_state"
        and node.args
        and isinstance(node.args[0], (ast.Constant, ast.JoinedStr))
    ]
    assert not widget_keys
    assert not state_subscripts
    assert not state_calls
