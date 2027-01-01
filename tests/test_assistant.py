"""Tests for `core.assistant` — the Assistant's handoff, routes and model seam.

The Assistant page is a thin renderer over this module, so these tests assert
the behaviour the page promises: an empty state that offers the three ways to
create a scenario, a visible identity for the scenario being discussed, a route
back to the page that generated it, and that the captured scenario plus the
user's message reach the model seam with the reply retained.

No assertions are made about model wording — only about what is sent and what
is kept.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import pytest
import streamlit as st

from core.assistant import (
    APPLY_TRACE_NAME,
    APPLY_TRACE_TAGS,
    CLEANED_REPLY_KEY,
    CONVERSATIONS_KEY,
    MAX_HISTORY_CHARS,
    MAX_HISTORY_MESSAGES,
    STREAM_ERROR_KEY,
    AppliedArtifact,
    Artifact,
    AssistantScenario,
    Conversation,
    Target,
    apply_summary_note,
    build_apply_call,
    build_apply_messages,
    build_assistant_messages,
    guard_applied_artifact,
    render_empty_state,
    render_scenario_identity,
    resolve_download_artifacts,
    run_apply,
    scenario_handoff,
    stream_assistant_reply,
    TRUNCATION_MARKER,
    trim_chat_history,
)
from core.detections import DefenseCompanion
from core.request import Modifiers, Organisation, ScenarioRequest, SelectedEntity
from core.result import Result, Results
from core.routes import SCENARIO_PAGES, THREAT_GROUP_PAGE


def test_every_registered_page_path_exists() -> None:
    """`st.page_link` raises if a path doesn't match a real page file."""
    from pathlib import Path

    from core.routes import ASSISTANT_PAGE, WELCOME_PAGE

    repo_root = Path(__file__).resolve().parent.parent
    for page in (WELCOME_PAGE, *SCENARIO_PAGES, ASSISTANT_PAGE):
        assert (repo_root / page.path).is_file(), page.path


@pytest.fixture
def stub_streamlit(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Record the Streamlit surface `core.assistant` renders into."""
    controls: dict[str, Any] = {"page_links": [], "captions": [], "infos": [], "markdown": []}

    @contextmanager
    def _expander(*_args, **_kwargs):
        yield None

    monkeypatch.setattr(
        st, "page_link", lambda path, **kwargs: controls["page_links"].append({"path": path, **kwargs})
    )
    monkeypatch.setattr(st, "caption", lambda body, *a, **k: controls["captions"].append(body))
    monkeypatch.setattr(st, "info", lambda body, *a, **k: controls["infos"].append(body))
    monkeypatch.setattr(st, "markdown", lambda body="", *a, **k: controls["markdown"].append(body))
    monkeypatch.setattr(st, "expander", _expander)
    return controls


def _handoff(state: dict[str, Any], *, page_id: str = "threat_group") -> None:
    """Persist the Result a threat-group generation leaves behind."""
    Results(state).persist(
        Result(
            page_id=page_id,
            text="# APT29 Scenario\n\nBody.",
            filename="AttackGen_APT29_Enterprise_20260908-093000.md",
            request=ScenarioRequest(
                matrix="Enterprise",
                organisation=Organisation(industry="Finance / Banking", company_size="Medium"),
                selected_entity=SelectedEntity(type="threat actor group", name="APT29"),
                modifiers=Modifiers(purple_team_narrative=True),
                captured_at="2026-09-08T09:30:00+00:00",
            ),
        )
    )


class TestHandoff:
    def test_no_scenario_yet(self, fake_session_state) -> None:
        assert scenario_handoff() is None

    def test_scenario_identity_and_origin_survive_the_handoff(
        self, fake_session_state
    ) -> None:
        _handoff(fake_session_state)

        scenario = scenario_handoff()

        assert scenario is not None
        assert scenario.text == "# APT29 Scenario\n\nBody."
        assert scenario.origin == THREAT_GROUP_PAGE
        assert "APT29" in scenario.title
        assert "Enterprise ATT&CK" in scenario.title

    def test_a_cleared_scenario_is_gone(self, fake_session_state) -> None:
        _handoff(fake_session_state)
        Results(fake_session_state).clear("threat_group")

        assert scenario_handoff() is None


def _second_handoff(state: dict[str, Any], *, page_id: str = "custom") -> None:
    """Persist the Result a later generation leaves behind, taking the handoff."""
    Results(state).persist(
        Result(
            page_id=page_id,
            text="# Second Scenario\n\nBody.",
            filename="AttackGen_Custom_Enterprise_20260908-101500.md",
            request=ScenarioRequest(
                matrix="Enterprise", captured_at="2026-09-08T10:15:00+00:00"
            ),
        )
    )


class TestConversation:
    def test_identity_comes_from_the_handoff_metadata(self, fake_session_state) -> None:
        _handoff(fake_session_state)
        first = scenario_handoff().identity
        _second_handoff(fake_session_state, page_id="threat_group")

        assert first is not None
        assert scenario_handoff().identity != first

    def test_a_new_conversation_is_seeded_with_the_target_greeting(
        self, fake_session_state
    ) -> None:
        _handoff(fake_session_state)

        conversation = Conversation(scenario_handoff(), Target.DEFENSE)

        assert conversation.messages == [
            {"role": "assistant", "content": Target.DEFENSE.greeting}
        ]

    def test_a_second_scenario_starts_a_fresh_conversation(self, fake_session_state) -> None:
        _handoff(fake_session_state)
        first = Conversation(scenario_handoff(), Target.SCENARIO)
        first.append("user", "Make it about ransomware.")
        first.append("assistant", "Done.")

        _second_handoff(fake_session_state)
        second = Conversation(scenario_handoff(), Target.SCENARIO)

        assert second.messages == [
            {"role": "assistant", "content": Target.SCENARIO.greeting}
        ]
        assert "ransomware" not in second.chat_history()

    def test_regenerating_on_the_same_page_starts_a_fresh_conversation(
        self, fake_session_state
    ) -> None:
        _handoff(fake_session_state)
        Conversation(scenario_handoff(), Target.SCENARIO).append("user", "old turn")

        _second_handoff(fake_session_state, page_id="threat_group")

        assert "old turn" not in Conversation(scenario_handoff(), Target.SCENARIO).chat_history()

    def test_returning_to_the_same_scenario_keeps_its_history(
        self, fake_session_state
    ) -> None:
        _handoff(fake_session_state)
        Conversation(scenario_handoff(), Target.SCENARIO).append("user", "Add an inject.")

        # A later visit (a rerun, or navigating away and back) resolves the
        # handoff afresh; the result it names is unchanged.
        again = Conversation(scenario_handoff(), Target.SCENARIO)

        assert again.messages[-1] == {"role": "user", "content": "Add an inject."}

    def test_each_target_keeps_its_own_conversation(self, fake_session_state) -> None:
        _handoff(fake_session_state)
        Conversation(scenario_handoff(), Target.SCENARIO).append("user", "scenario turn")
        Conversation(scenario_handoff(), Target.DEFENSE).append("user", "defense turn")

        scenario_chat = Conversation(scenario_handoff(), Target.SCENARIO).chat_history()
        defense_chat = Conversation(scenario_handoff(), Target.DEFENSE).chat_history()
        both_chat = Conversation(scenario_handoff(), Target.BOTH).chat_history()

        assert "scenario turn" in scenario_chat and "defense turn" not in scenario_chat
        assert "defense turn" in defense_chat and "scenario turn" not in defense_chat
        assert "turn" not in both_chat

    def test_clear_resets_only_the_current_scenario_and_target(
        self, fake_session_state
    ) -> None:
        _handoff(fake_session_state)
        scenario_chat = Conversation(scenario_handoff(), Target.SCENARIO)
        scenario_chat.append("user", "scenario turn")
        Conversation(scenario_handoff(), Target.DEFENSE).append("user", "defense turn")

        scenario_chat.reset()

        assert Conversation(scenario_handoff(), Target.SCENARIO).messages == [
            {"role": "assistant", "content": Target.SCENARIO.greeting}
        ]
        assert "defense turn" in Conversation(scenario_handoff(), Target.DEFENSE).chat_history()

    def test_superseded_conversations_do_not_accumulate(self, fake_session_state) -> None:
        _handoff(fake_session_state)
        for target in Target:
            Conversation(scenario_handoff(), target).append("user", "first scenario")

        _second_handoff(fake_session_state)
        Conversation(scenario_handoff(), Target.SCENARIO)

        store = fake_session_state[CONVERSATIONS_KEY]
        assert list(store["targets"]) == [Target.SCENARIO]
        assert "first scenario" not in repr(store)

    def test_only_the_current_scenario_turns_reach_the_model(
        self, fake_session_state, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _handoff(fake_session_state)
        fake_session_state["chosen_model_provider"] = "OpenAI API"
        fake_session_state["llm_model_name"] = "gpt-5.5"
        fake_session_state["llm_api_key"] = "k"
        stale = Conversation(scenario_handoff(), Target.SCENARIO)
        stale.append("user", "Question about APT29.")
        stale.append("assistant", "Answer about APT29.")

        _second_handoff(fake_session_state)
        scenario = scenario_handoff()
        conversation = Conversation(scenario, Target.SCENARIO)
        conversation.append("user", "Earlier question.")
        conversation.append("assistant", "Earlier answer.")
        sent: list[Any] = []

        def _stream(config, messages):
            sent.append(messages)
            yield "Reply."

        monkeypatch.setattr("core.assistant.call_llm_stream", _stream)

        list(
            stream_assistant_reply(
                target=Target.SCENARIO,
                scenario=scenario,
                chat_history=conversation.messages,
                user_input="New question.",
            )
        )

        messages = sent[0]
        assert messages[0]["role"] == "system"
        assert "# Second Scenario" in messages[0]["content"]
        assert messages[1:] == [
            {"role": "user", "content": "Earlier question."},
            {"role": "assistant", "content": "Earlier answer."},
            {"role": "user", "content": "New question."},
        ]
        all_content = "\n".join(m["content"] for m in messages)
        assert "APT29" not in all_content
        assert Target.SCENARIO.greeting not in all_content


class TestNavigationSurfaces:
    def test_empty_state_offers_all_three_generation_entry_points(
        self, fake_session_state, stub_streamlit
    ) -> None:
        render_empty_state()

        linked = [link["path"] for link in stub_streamlit["page_links"]]
        assert linked == [page.path for page in SCENARIO_PAGES]
        assert stub_streamlit["infos"], "the empty state should explain itself"

    def test_identity_names_the_scenario_and_offers_the_way_back(
        self, fake_session_state, stub_streamlit
    ) -> None:
        _handoff(fake_session_state)

        render_scenario_identity(scenario_handoff())

        caption = " ".join(stub_streamlit["captions"])
        assert "APT29" in caption
        assert THREAT_GROUP_PAGE.label in caption
        back = stub_streamlit["page_links"][0]
        assert back["path"] == THREAT_GROUP_PAGE.path
        assert back["label"] == "Back to this scenario"

    def test_identity_without_a_known_origin_still_renders(
        self, fake_session_state, stub_streamlit
    ) -> None:
        _handoff(fake_session_state, page_id="gone")

        render_scenario_identity(scenario_handoff())

        assert stub_streamlit["captions"]
        assert stub_streamlit["page_links"] == []


class TestModelSeam:
    def test_scenario_and_user_message_reach_the_model(
        self, fake_session_state, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _handoff(fake_session_state)
        fake_session_state["chosen_model_provider"] = "OpenAI API"
        fake_session_state["llm_model_name"] = "gpt-5.5"
        fake_session_state["llm_api_key"] = "k"
        sent: list[Any] = []

        def _stream(config, messages):
            sent.append((config, messages))
            yield "<think>plan</think>"
            yield "Here is the answer."

        monkeypatch.setattr("core.assistant.call_llm_stream", _stream)

        chunks = list(
            stream_assistant_reply(
                target=Target.SCENARIO,
                scenario=scenario_handoff(),
                chat_history=[{"role": "assistant", "content": "greeting"}],
                user_input="Which inject tests containment?",
            )
        )

        config, messages = sent[0]
        assert config.trace_tags == ("assistant",)
        assert messages[0]["role"] == "system"
        assert "# APT29 Scenario" in messages[0]["content"]
        assert messages[1:] == [
            {"role": "user", "content": "Which inject tests containment?"}
        ]
        # The user sees the reply, with the model's thinking filtered out...
        assert "Here is the answer." in "".join(chunks)
        # ...and the cleaned reply is what the chat history keeps.
        assert fake_session_state[CLEANED_REPLY_KEY] == "Here is the answer."
        assert STREAM_ERROR_KEY not in fake_session_state

    def test_defense_target_carries_the_narrative_for_reference(self) -> None:
        messages = build_assistant_messages(
            target=Target.DEFENSE,
            scenario_text="# Scenario",
            defense_narrative="## Defender walkthrough",
            chat_history=[],
            user_input="Add a log source.",
        )

        assert messages[0]["role"] == "system"
        assert "# Scenario" in messages[0]["content"]
        assert "## Defender walkthrough" in messages[0]["content"]
        assert messages[1:] == [{"role": "user", "content": "Add a log source."}]

    def test_both_target_carries_scenario_and_narrative(self) -> None:
        messages = build_assistant_messages(
            target=Target.BOTH,
            scenario_text="# Scenario",
            defense_narrative="## Defender walkthrough",
            chat_history=[],
            user_input="Change the industry.",
        )

        assert messages[0]["role"] == "system"
        assert "# Scenario" in messages[0]["content"]
        assert "## Defender walkthrough" in messages[0]["content"]
        assert messages[1:] == [{"role": "user", "content": "Change the industry."}]

    def test_model_error_is_recorded_separately_and_never_stashed_as_cleaned_reply(
        self, fake_session_state, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _handoff(fake_session_state)
        fake_session_state["chosen_model_provider"] = "OpenAI API"
        fake_session_state["llm_model_name"] = "gpt-5.5"
        # Seed a stale reply from an earlier turn to confirm it is cleared.
        fake_session_state[CLEANED_REPLY_KEY] = "stale reply"

        def _stream(_config, _messages):
            raise RuntimeError("upstream 503")
            yield  # pragma: no cover - generator marker

        monkeypatch.setattr("core.assistant.call_llm_stream", _stream)

        chunks = list(
            stream_assistant_reply(
                target=Target.SCENARIO,
                scenario=scenario_handoff(),
                chat_history=[],
                user_input="hi",
            )
        )

        assert chunks == []
        assert CLEANED_REPLY_KEY not in fake_session_state
        assert "upstream 503" in fake_session_state[STREAM_ERROR_KEY]

    def test_mid_stream_error_does_not_stash_partial_reply(
        self, fake_session_state, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _handoff(fake_session_state)
        fake_session_state["chosen_model_provider"] = "OpenAI API"
        fake_session_state["llm_model_name"] = "gpt-5.5"

        def _stream(_config, _messages):
            yield "Partial answer..."
            raise RuntimeError("connection reset")

        monkeypatch.setattr("core.assistant.call_llm_stream", _stream)

        chunks = list(
            stream_assistant_reply(
                target=Target.SCENARIO,
                scenario=scenario_handoff(),
                chat_history=[],
                user_input="hi",
            )
        )

        assert "Partial" in "".join(chunks)
        assert CLEANED_REPLY_KEY not in fake_session_state
        assert "connection reset" in fake_session_state[STREAM_ERROR_KEY]

    def test_thinking_only_stream_leaves_cleaned_reply_unset(
        self, fake_session_state, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _handoff(fake_session_state)
        fake_session_state["chosen_model_provider"] = "OpenAI API"
        fake_session_state["llm_model_name"] = "gpt-5.5"

        def _stream(_config, _messages):
            yield "<think>internal only</think>"

        monkeypatch.setattr("core.assistant.call_llm_stream", _stream)

        list(
            stream_assistant_reply(
                target=Target.SCENARIO,
                scenario=scenario_handoff(),
                chat_history=[],
                user_input="hi",
            )
        )

        assert CLEANED_REPLY_KEY not in fake_session_state
        assert STREAM_ERROR_KEY not in fake_session_state


class TestNativeMultiTurnAndHistoryBudget:
    def test_emits_native_multi_turn_messages_not_flattened_transcript(self) -> None:
        history = [
            {"role": "assistant", "content": Target.SCENARIO.greeting},
            {"role": "user", "content": "Make the target a hospital."},
            {"role": "assistant", "content": "Updated to a regional hospital."},
            {"role": "user", "content": "Add a ransomware note inject."},
            {"role": "assistant", "content": "Added inject 3 with ransom note."},
        ]

        messages = build_assistant_messages(
            target=Target.SCENARIO,
            scenario_text="# Base Scenario",
            defense_narrative=None,
            chat_history=history,
            user_input="Keep it under two hours.",
        )

        assert [m["role"] for m in messages] == [
            "system",
            "user",
            "assistant",
            "user",
            "assistant",
            "user",
        ]
        assert "# Base Scenario" in messages[0]["content"]
        assert messages[1] == {"role": "user", "content": "Make the target a hospital."}
        assert messages[2] == {"role": "assistant", "content": "Updated to a regional hospital."}
        assert messages[3] == {"role": "user", "content": "Add a ransomware note inject."}
        assert messages[4] == {"role": "assistant", "content": "Added inject 3 with ransom note."}
        assert messages[5] == {"role": "user", "content": "Keep it under two hours."}
        # Ensure nothing was flattened as "assistant: ...\nuser: ..."
        assert "assistant:" not in messages[-1]["content"]
        assert "user:" not in messages[-1]["content"]

    def test_consecutive_assistant_messages_are_merged_to_preserve_alternation(self) -> None:
        history = [
            {"role": "assistant", "content": Target.SCENARIO.greeting},
            {"role": "user", "content": "Shorten phase 2."},
            {"role": "assistant", "content": "Shortened phase 2."},
            {"role": "assistant", "content": "✅ Applied changes to the scenario."},
        ]

        messages = build_assistant_messages(
            target=Target.SCENARIO,
            scenario_text="# Scenario",
            defense_narrative=None,
            chat_history=history,
            user_input="Now add containment checks.",
        )

        assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
        assert "Shortened phase 2." in messages[2]["content"]
        assert "✅ Applied changes to the scenario." in messages[2]["content"]

    def test_rolling_message_limit_drops_oldest_turns_and_aligns_on_user(self) -> None:
        history = [{"role": "assistant", "content": Target.SCENARIO.greeting}]
        for i in range(1, 6):
            history.append({"role": "user", "content": f"Question {i}"})
            history.append({"role": "assistant", "content": f"Answer {i}"})

        # Odd budget (3) would cut at Answer 4; trimming must drop the orphaned
        # assistant message so history starts cleanly on User 5.
        trimmed = trim_chat_history(history, max_messages=3, max_chars=10_000)
        assert trimmed == [
            {"role": "user", "content": "Question 5"},
            {"role": "assistant", "content": "Answer 5"},
        ]

        # Even budget (4) keeps the newest two full exchanges.
        messages = build_assistant_messages(
            target=Target.SCENARIO,
            scenario_text="# Scenario",
            defense_narrative=None,
            chat_history=history,
            user_input="Question 6",
            max_history_messages=4,
            max_history_chars=10_000,
        )
        assert messages[1:] == [
            {"role": "user", "content": "Question 4"},
            {"role": "assistant", "content": "Answer 4"},
            {"role": "user", "content": "Question 5"},
            {"role": "assistant", "content": "Answer 5"},
            {"role": "user", "content": "Question 6"},
        ]

    def test_rolling_char_budget_trims_oldest_turns_and_preserves_alignment(self) -> None:
        history = [
            {"role": "user", "content": "U1 " + ("x" * 80)},
            {"role": "assistant", "content": "A1 " + ("y" * 80)},
            {"role": "user", "content": "U2 short"},
            {"role": "assistant", "content": "A2 short"},
        ]

        # Budget fits U2 + A2 + A1, not U1 -> must drop orphaned A1 too.
        trimmed = trim_chat_history(history, max_messages=20, max_chars=120)
        assert trimmed == [
            {"role": "user", "content": "U2 short"},
            {"role": "assistant", "content": "A2 short"},
        ]

    def test_default_budget_caps_long_sessions(self) -> None:
        history: list[dict[str, str]] = []
        for i in range(MAX_HISTORY_MESSAGES):
            history.append({"role": "user", "content": f"Turn {i} " + ("a" * 100)})
            history.append({"role": "assistant", "content": f"Reply {i} " + ("b" * 100)})

        messages = build_assistant_messages(
            target=Target.SCENARIO,
            scenario_text="# Scenario",
            defense_narrative=None,
            chat_history=history,
            user_input="Latest turn",
        )

        prior = messages[1:-1]
        assert len(prior) <= MAX_HISTORY_MESSAGES
        assert sum(len(m["content"]) for m in prior) <= MAX_HISTORY_CHARS
        assert prior[0]["role"] == "user"
        assert f"Turn {MAX_HISTORY_MESSAGES - 1}" in prior[-2]["content"]
        assert "Turn 0 " not in "\n".join(m["content"] for m in prior)

    def test_conversation_chat_history_for_apply_is_not_trimmed(
        self, fake_session_state
    ) -> None:
        _handoff(fake_session_state)
        conversation = Conversation(scenario_handoff(), Target.SCENARIO)
        conversation.append("user", "Turn 0: change the industry to healthcare")
        conversation.append("assistant", "r" * (MAX_HISTORY_CHARS + 1))
        for i in range(1, MAX_HISTORY_MESSAGES):
            conversation.append("user", f"Turn {i}")
            conversation.append("assistant", f"Reply {i}")

        transcript = conversation.chat_history()
        assert "Turn 0: change the industry to healthcare" in transcript
        assert f"Reply {MAX_HISTORY_MESSAGES - 1}" in transcript
        assert Target.SCENARIO.greeting not in transcript

    def test_newest_exchange_survives_a_reply_over_the_char_budget(self) -> None:
        history = [
            {"role": "user", "content": "Older turn"},
            {"role": "assistant", "content": "Older reply"},
            {"role": "user", "content": "Restate the full scenario"},
            {"role": "assistant", "content": "s" * 500},
        ]

        trimmed = trim_chat_history(history, max_messages=20, max_chars=200)
        assert [m["role"] for m in trimmed] == ["user", "assistant"]
        assert trimmed[0]["content"] == "Restate the full scenario"
        assert trimmed[1]["content"].endswith(TRUNCATION_MARKER)
        assert sum(len(m["content"]) for m in trimmed) <= 200


# --- Apply: rewriting the downloadable artifact from the chat (issue #58) ----


class TestBuildApplyMessages:
    def test_scenario_mode_makes_one_call_with_no_cross_reference(self) -> None:
        calls = build_apply_messages(
            target=Target.SCENARIO,
            scenario_text="# Scenario",
            defense_narrative="## Narrative",
            chat_history="user: shorten it",
        )

        assert [c.artifact for c in calls] == [Artifact.SCENARIO]
        content = calls[0].messages[1]["content"]
        assert "# Scenario" in content
        assert "shorten it" in content
        # Not in `both` mode: the other artifact isn't pulled in for reference.
        assert "## Narrative" not in content

    def test_defense_mode_makes_one_call_with_no_cross_reference(self) -> None:
        calls = build_apply_messages(
            target=Target.DEFENSE,
            scenario_text="# Scenario",
            defense_narrative="## Narrative",
            chat_history="user: add a log source",
        )

        assert [c.artifact for c in calls] == [Artifact.DEFENSE]
        content = calls[0].messages[1]["content"]
        assert "## Narrative" in content
        assert "add a log source" in content
        assert "# Scenario" not in content

    def test_both_mode_makes_two_calls_each_given_the_others_current_text(self) -> None:
        calls = build_apply_messages(
            target=Target.BOTH,
            scenario_text="# Scenario",
            defense_narrative="## Narrative",
            chat_history="user: change the industry",
        )

        assert {c.artifact for c in calls} == {Artifact.SCENARIO, Artifact.DEFENSE}
        scenario_call = next(c for c in calls if c.artifact is Artifact.SCENARIO)
        defense_call = next(c for c in calls if c.artifact is Artifact.DEFENSE)

        # Each call revises its own artifact but is given the other's current
        # text so the pair can be kept aligned.
        assert "# Scenario" in scenario_call.messages[1]["content"]
        assert "## Narrative" in scenario_call.messages[1]["content"]
        assert "# Scenario" in defense_call.messages[1]["content"]
        assert "## Narrative" in defense_call.messages[1]["content"]

    def test_both_mode_omits_the_narrative_reference_when_there_is_none(self) -> None:
        """A `both`-mode call that has no narrative yet must not print "None"."""
        calls = build_apply_messages(
            target=Target.BOTH,
            scenario_text="# Scenario",
            defense_narrative=None,
            chat_history="",
        )

        scenario_call = next(c for c in calls if c.artifact is Artifact.SCENARIO)
        assert "None" not in scenario_call.messages[1]["content"]

    def test_both_mode_uses_revised_scenario_text_for_defense_call(self) -> None:
        calls = build_apply_messages(
            target=Target.BOTH,
            scenario_text="# Stale Scenario (OLD-HOST-01)",
            defense_narrative="## Narrative",
            chat_history="user: rename host to DC-FIN-02",
            revised_scenario_text="# Revised Scenario (DC-FIN-02)",
        )

        scenario_call = next(c for c in calls if c.artifact is Artifact.SCENARIO)
        defense_call = next(c for c in calls if c.artifact is Artifact.DEFENSE)

        assert "OLD-HOST-01" in scenario_call.messages[1]["content"]
        assert "DC-FIN-02" in defense_call.messages[1]["content"]
        assert "OLD-HOST-01" not in defense_call.messages[1]["content"]

    def test_build_apply_call_accepts_structured_chat_history(self) -> None:
        call = build_apply_call(
            artifact=Artifact.SCENARIO,
            target=Target.SCENARIO,
            scenario_text="# Scenario",
            defense_narrative=None,
            chat_history=[
                {"role": "assistant", "content": Target.SCENARIO.greeting},
                {"role": "user", "content": "Focus on lateral movement."},
                {"role": "assistant", "content": "Added SMB lateral movement."},
            ],
        )

        content = call.messages[1]["content"]
        assert "Focus on lateral movement." in content
        assert "Added SMB lateral movement." in content
        assert Target.SCENARIO.greeting not in content


class TestGuardAppliedArtifact:
    def test_empty_string_is_refused(self) -> None:
        assert guard_applied_artifact("") is None

    def test_whitespace_only_is_refused(self) -> None:
        assert guard_applied_artifact("   \n\t  ") is None

    def test_thinking_only_is_refused(self) -> None:
        assert guard_applied_artifact("<think>reasoning about it</think>") is None

    def test_thinking_is_stripped_from_a_real_return(self) -> None:
        raw = "<think>plan</think>\n# Revised scenario\n\nBody."
        assert guard_applied_artifact(raw) == "# Revised scenario\n\nBody."

    def test_short_return_is_not_refused(self) -> None:
        """No length-based check — a short-but-real revision must pass."""
        assert guard_applied_artifact("Ok.") == "Ok."


class TestRunApply:
    def _scenario(self) -> AssistantScenario:
        return AssistantScenario(
            Result(
                page_id="threat_group",
                text="# Scenario",
                filename="scn.md",
                defense=DefenseCompanion(
                    deterministic_md="...",
                    title="scn",
                    filename="scn_detection.md",
                    narrative_md="## Narrative",
                ),
            )
        )

    def test_scenario_mode_makes_one_traced_call(
        self, fake_session_state, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_session_state["chosen_model_provider"] = "OpenAI API"
        fake_session_state["llm_model_name"] = "gpt-5.5"
        calls: list[Any] = []

        def _call_llm(config, messages):
            calls.append((config, messages))
            return "# Revised scenario"

        monkeypatch.setattr("core.assistant.call_llm", _call_llm)

        result = run_apply(
            target=Target.SCENARIO, scenario=self._scenario(), chat_history="user: shorten it"
        )

        assert result == [AppliedArtifact(artifact=Artifact.SCENARIO, text="# Revised scenario")]
        assert len(calls) == 1
        config, _messages = calls[0]
        assert config.trace_name == APPLY_TRACE_NAME
        assert config.trace_tags == APPLY_TRACE_TAGS

    def test_both_mode_makes_two_calls_and_returns_both_artifacts(
        self, fake_session_state, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_session_state["chosen_model_provider"] = "OpenAI API"
        fake_session_state["llm_model_name"] = "gpt-5.5"

        def _call_llm(_config, messages):
            # `build_apply_messages` always yields scenario before defense.
            content = messages[1]["content"]
            return (
                "# Revised scenario"
                if content.startswith("Here is the current incident response scenario")
                else "## Revised narrative"
            )

        monkeypatch.setattr("core.assistant.call_llm", _call_llm)

        result = run_apply(
            target=Target.BOTH, scenario=self._scenario(), chat_history="user: change the industry"
        )

        assert {a.artifact for a in result} == {Artifact.SCENARIO, Artifact.DEFENSE}
        texts = {a.artifact: a.text for a in result}
        assert texts[Artifact.SCENARIO] == "# Revised scenario"
        assert texts[Artifact.DEFENSE] == "## Revised narrative"

    def test_both_mode_passes_revised_scenario_into_defense_call(
        self, fake_session_state, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_session_state["chosen_model_provider"] = "OpenAI API"
        fake_session_state["llm_model_name"] = "gpt-5.5"
        scenario = AssistantScenario(
            Result(
                page_id="threat_group",
                text="# Stale Scenario\n\nTarget host OLD-HOST-01 at 09:00 UTC.",
                filename="scn.md",
                defense=DefenseCompanion(
                    deterministic_md="...",
                    title="scn",
                    filename="scn_detection.md",
                    narrative_md="## Stale Narrative\n\nWatch OLD-HOST-01.",
                ),
            )
        )
        seen_prompts: list[str] = []

        def _call_llm(_config, messages):
            content = messages[1]["content"]
            seen_prompts.append(content)
            if len(seen_prompts) == 1:
                return "# Revised Scenario\n\nTarget host DC-FIN-02 at 02:15 UTC via T1059.001."
            return "## Revised Narrative\n\nMonitor DC-FIN-02 at 02:15 UTC for T1059.001."

        monkeypatch.setattr("core.assistant.call_llm", _call_llm)

        result = run_apply(
            target=Target.BOTH,
            scenario=scenario,
            chat_history="user: move to DC-FIN-02 at 02:15 UTC with PowerShell",
        )

        assert len(seen_prompts) == 2
        # Call 1 starts from the pre-edit scenario.
        assert "OLD-HOST-01" in seen_prompts[0]
        # Call 2 receives Call 1's newly revised scenario — not the stale original.
        assert "DC-FIN-02" in seen_prompts[1]
        assert "02:15 UTC" in seen_prompts[1]
        assert "T1059.001" in seen_prompts[1]
        assert "# Stale Scenario" not in seen_prompts[1]
        assert "09:00 UTC" not in seen_prompts[1]

        assert result is not None
        texts = {a.artifact: a.text for a in result}
        assert "DC-FIN-02" in texts[Artifact.SCENARIO]
        assert "DC-FIN-02" in texts[Artifact.DEFENSE]

    def test_empty_first_call_short_circuits_without_running_second_call(
        self, fake_session_state, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_session_state["chosen_model_provider"] = "OpenAI API"
        fake_session_state["llm_model_name"] = "gpt-5.5"
        seen = []

        def _call_llm(_config, messages):
            seen.append(messages)
            return "   " if len(seen) == 1 else "## Revised narrative"

        monkeypatch.setattr("core.assistant.call_llm", _call_llm)

        result = run_apply(
            target=Target.BOTH, scenario=self._scenario(), chat_history=""
        )

        assert result is None
        assert len(seen) == 1

    def test_empty_second_call_refuses_the_whole_apply(
        self, fake_session_state, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_session_state["chosen_model_provider"] = "OpenAI API"
        fake_session_state["llm_model_name"] = "gpt-5.5"
        seen = []

        def _call_llm(_config, messages):
            seen.append(messages)
            return "# Revised scenario" if len(seen) == 1 else "<think>oops</think>"

        monkeypatch.setattr("core.assistant.call_llm", _call_llm)

        result = run_apply(
            target=Target.BOTH, scenario=self._scenario(), chat_history=""
        )

        assert result is None
        assert len(seen) == 2


class TestApplySummaryNote:
    def test_scenario_only(self) -> None:
        note = apply_summary_note([AppliedArtifact(artifact=Artifact.SCENARIO, text="x")])
        assert note == "✅ Applied changes to the scenario."

    def test_both_artifacts(self) -> None:
        note = apply_summary_note(
            [
                AppliedArtifact(artifact=Artifact.SCENARIO, text="x"),
                AppliedArtifact(artifact=Artifact.DEFENSE, text="y"),
            ]
        )
        assert note == "✅ Applied changes to the scenario and the Detection & Response narrative."


class TestResolveDownloadArtifacts:
    def test_returns_scenario_and_defense_when_both_persisted(self) -> None:
        scenario = AssistantScenario(
            Result(
                page_id="threat_group",
                text="# Scenario",
                filename="scn_20260908.md",
                defense=DefenseCompanion(
                    deterministic_md="...", title="scn", filename="scn_20260908_detection.md"
                ),
            )
        )

        artifacts = resolve_download_artifacts(scenario)

        assert artifacts[Artifact.SCENARIO] == ("scn_20260908.md", "# Scenario")
        assert artifacts[Artifact.DEFENSE] == (
            "scn_20260908_detection.md",
            "# Detection & Response — scn\n\n...\n",
        )

    def test_no_defense_state_omits_it(self) -> None:
        scenario = AssistantScenario(
            Result(page_id="threat_group", text="# Scenario", filename="scn.md")
        )

        artifacts = resolve_download_artifacts(scenario)

        assert artifacts == {Artifact.SCENARIO: ("scn.md", "# Scenario")}
