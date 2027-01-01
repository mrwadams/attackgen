"""The AttackGen Assistant's state contract, prompts and recovery surfaces.

The chat page itself is thin: it renders what this module resolves. Keeping the
handoff, the prompt assembly and the model seam here means they can be tested
without a Streamlit runtime, and means the Assistant's two navigation
affordances — the empty state that offers the three ways to *create* a
scenario, and the "Back to scenario" route to the page that produced the one
being discussed — are derived from the same registry the scenario coordinator
links with (:mod:`core.routes`).

The Handoff is set by ``core.scenario_page`` when a base scenario is persisted
(see :mod:`core.result`). It names a page, and the Assistant reads that page's
Result, so it always discusses the scenario the page itself shows.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Any

import streamlit as st

from core.llm import call_llm, call_llm_stream
from core.response import (
    clean_model_response,
    clean_stream_response,
    stream_filter_thinking,
)
from core.routes import ASSISTANT_PAGE, SCENARIO_PAGES, PageInfo, page_info
from core.result import Result, Results
from core.schemas import LLMConfig
from core.summary import summary_line

CLEANED_REPLY_KEY = "_last_assistant_cleaned"
STREAM_ERROR_KEY = "_last_assistant_error"

# Session-state key of the Assistant's conversations. Owned by
# :class:`Conversation`; nothing else reads or writes it.
CONVERSATIONS_KEY = "assistant_conversations"

# Rolling context window bounds for prior chat turns sent to the model.
MAX_HISTORY_MESSAGES = 20
MAX_HISTORY_CHARS = 24_000


SCENARIO_SYSTEM_PROMPT = (
    "You are an AI assistant that helps users update and ask questions about their incident "
    "response scenario. Only respond to questions or requests relating to the scenario, or "
    "incident response testing in general. Format your responses using proper Markdown syntax "
    "with headers, bullet points, and formatting for readability."
)

DEFENSE_SYSTEM_PROMPT = (
    "You are an AI assistant that helps users refine the purple-team Detection & Response "
    "narrative that accompanies their incident response scenario. The narrative walks the "
    "scenario from the defender's side — detection opportunities, log sources, and response "
    "actions, stage by stage. Only respond to questions or requests relating to the detection "
    "and response of this scenario, or purple-team testing in general. Keep your suggestions "
    "grounded in the scenario provided for reference. Format your responses using proper "
    "Markdown syntax with headers, bullet points, and formatting for readability."
)

BOTH_SYSTEM_PROMPT = (
    "You are an AI assistant that helps users refine an incident response scenario and its "
    "accompanying purple-team Detection & Response narrative together. When a requested change "
    "affects both — a different threat actor, industry, technique, or timeline — apply it "
    "consistently across the two so the attacker's scenario and the defender's walkthrough stay "
    "aligned, and make clear which output each part of your response applies to. Only respond to "
    "questions or requests relating to the scenario, its detection and response, or incident "
    "response testing in general. Format your responses using proper Markdown syntax with "
    "headers, bullet points, and formatting for readability."
)

# Widget keys of the Assistant page.
TARGET_WIDGET_KEY = "assistant_target"
CLEAR_BUTTON_KEY = "clear_button"


class Artifact(Enum):
    """A document the Assistant revises and offers for download."""

    # (panel title, download label, how the apply note names it)
    SCENARIO = ("Generated Scenario", "Download Scenario", "the scenario")
    DEFENSE = (
        "Detection & Response Narrative",
        "Download Detection & Response",
        "the Detection & Response narrative",
    )

    def __init__(self, panel_title: str, download_label: str, noun: str) -> None:
        self.panel_title = panel_title
        self.download_label = download_label
        self.noun = noun

    def text_in(self, scenario: AssistantScenario) -> str | None:
        """This artifact's current text in the handed-off scenario."""
        if self is Artifact.SCENARIO:
            return scenario.text
        return scenario.defense_narrative


class Target(Enum):
    """What the Assistant is editing, as picked on the page's "Editing:" radio.

    Each target owns its radio label, the artifacts it shows and revises, its
    prompt, greeting and trace, and the key of its Apply button.
    """

    # (radio label, artifacts, system prompt, greeting, trace name, trace tags)
    SCENARIO = (
        "Scenario",
        (Artifact.SCENARIO,),
        SCENARIO_SYSTEM_PROMPT,
        "Hi, I can help you update and ask questions about your incident response scenario.",
        "AttackGen Assistant",
        ("assistant",),
    )
    DEFENSE = (
        "Detection & Response",
        (Artifact.DEFENSE,),
        DEFENSE_SYSTEM_PROMPT,
        "Hi, I can help you refine the Detection & Response narrative for your scenario.",
        "AttackGen Assistant — Detection & Response",
        ("assistant", "purple_team_narrative"),
    )
    BOTH = (
        "Scenario + Detection & Response",
        (Artifact.SCENARIO, Artifact.DEFENSE),
        BOTH_SYSTEM_PROMPT,
        "Hi, I can help you refine the scenario and its Detection & Response narrative "
        "together, keeping changes consistent across both.",
        "AttackGen Assistant — Scenario + Detection & Response",
        ("assistant", "purple_team_narrative"),
    )

    def __init__(
        self,
        label: str,
        artifacts: tuple[Artifact, ...],
        system_prompt: str,
        greeting: str,
        trace_name: str,
        trace_tags: tuple[str, ...],
    ) -> None:
        self.label = label
        self.artifacts = artifacts
        self.system_prompt = system_prompt
        self.greeting = greeting
        self.trace_name = trace_name
        self.trace_tags = trace_tags

    @classmethod
    def from_label(cls, label: str) -> Target:
        """The target whose radio label is ``label``."""
        for target in cls:
            if target.label == label:
                return target
        raise ValueError(f"unknown editing target: {label!r}")

    @property
    def apply_key(self) -> str:
        """The widget key of this target's Apply button."""
        return f"assistant_apply_{self.name.lower()}"

    def panels(self, scenario: AssistantScenario) -> list[tuple[str, str | None]]:
        """The (title, text) panels this target shows above the chat."""
        return [(artifact.panel_title, artifact.text_in(scenario)) for artifact in self.artifacts]


@dataclass(frozen=True)
class AssistantScenario:
    """The Result the Assistant is working on, as the Assistant sees it."""

    result: Result

    @property
    def text(self) -> str:
        return self.result.text

    @property
    def defense_narrative(self) -> str | None:
        return self.result.narrative

    @property
    def origin(self) -> PageInfo | None:
        """The page that generated this scenario, when it is still known."""
        return page_info(self.result.page_id)

    @property
    def identity(self) -> tuple[str, ...]:
        """Which generated Result this is.

        Two generations — on different pages, or a regenerate on the same
        one — never share a page and generation time, so they never share an
        identity, while an Apply to the same Result keeps it.
        """
        result = self.result
        return (result.page_id, result.generated_at or "", result.filename)

    @property
    def title(self) -> str:
        """A short human identity for the result, e.g. ``APT29 · Enterprise ATT&CK``."""
        line = summary_line(self.result.request)
        if line:
            return line
        origin = self.origin
        return origin.label if origin else "Generated scenario"


def scenario_handoff(session_state: Any | None = None) -> AssistantScenario | None:
    """Resolve the Result the Handoff points at.

    Returns ``None`` when there is none — no scenario generated yet, or the
    one handed off has been cleared — the Assistant's empty state, which
    offers the three ways to create one.
    """
    state = st.session_state if session_state is None else session_state
    result = Results(state).handed_off()
    return AssistantScenario(result) if result else None


class Conversation:
    """The Assistant's chat about one scenario, for one editing target.

    A conversation belongs to the scenario it is about as well as the target
    being edited: switching between Scenario, Detection & Response and the
    combined mode keeps a separate conversation per mode, while a newly
    generated scenario starts every mode afresh. Only the current scenario's
    conversations are kept — the first access for a different scenario drops
    the superseded ones, so they don't accumulate for the life of the session.

    Works against any mapping (``st.session_state`` by default), so the rule can
    be tested without a Streamlit runtime.
    """

    def __init__(
        self,
        scenario: AssistantScenario,
        target: Target,
        session_state: Any | None = None,
    ) -> None:
        self.target = target
        self._state = st.session_state if session_state is None else session_state
        store = self._state.get(CONVERSATIONS_KEY)
        if not store or store.get("identity") != scenario.identity:
            store = {"identity": scenario.identity, "targets": {}}
            self._state[CONVERSATIONS_KEY] = store
        targets = store["targets"]
        if target not in targets:
            targets[target] = self._seed()
        self._messages: list[dict[str, str]] = targets[target]

    def _seed(self) -> list[dict[str, str]]:
        return [{"role": "assistant", "content": self.target.greeting}]

    @property
    def messages(self) -> list[dict[str, str]]:
        """Every turn so far, starting with the greeting."""
        return list(self._messages)

    def chat_history(self) -> str:
        """Every turn so far, formatted as the transcript Apply revises from.

        Untrimmed: Apply rewrites the downloadable artifact from the whole
        conversation, so a change requested early in a long chat still lands.
        """
        return format_chat_history(self._messages)

    def append(self, role: str, content: str) -> None:
        """Add one turn to this conversation."""
        self._messages.append({"role": role, "content": content})

    def reset(self) -> None:
        """Start this scenario's conversation for this target over."""
        self._messages[:] = self._seed()


TRUNCATION_MARKER = "\n\n[…truncated]"


def _normalize_turns(messages: Sequence[dict[str, str]]) -> list[dict[str, str]]:
    """Keep non-empty user/assistant turns, merged so roles alternate from a user turn.

    Consecutive same-role messages (such as an assistant reply followed by an
    Apply summary note) are merged, and leading ``assistant`` messages (such as
    the UI greeting) are dropped.
    """
    normalized: list[dict[str, str]] = []
    for message in messages:
        role = message.get("role")
        content = (message.get("content") or "").strip()
        if role not in ("user", "assistant") or not content:
            continue
        if normalized and normalized[-1]["role"] == role:
            normalized[-1] = {
                "role": role,
                "content": f"{normalized[-1]['content']}\n\n{content}",
            }
        else:
            normalized.append({"role": role, "content": content})

    while normalized and normalized[0]["role"] != "user":
        normalized.pop(0)
    return normalized


def _newest_exchange(
    normalized: list[dict[str, str]], max_chars: int
) -> list[dict[str, str]]:
    """The last user turn and its reply, each cut to share ``max_chars``."""
    starts = [i for i, m in enumerate(normalized) if m["role"] == "user"]
    if not starts:
        return []
    exchange = normalized[starts[-1]:]
    share = max_chars // len(exchange)
    return [
        m
        if len(m["content"]) <= share
        else {
            "role": m["role"],
            "content": m["content"][: max(share - len(TRUNCATION_MARKER), 0)]
            + TRUNCATION_MARKER,
        }
        for m in exchange
    ]


def trim_chat_history(
    messages: Sequence[dict[str, str]],
    *,
    max_messages: int = MAX_HISTORY_MESSAGES,
    max_chars: int = MAX_HISTORY_CHARS,
) -> list[dict[str, str]]:
    """Normalize and trim prior chat turns to fit the rolling history budget.

    Drops the oldest turns beyond ``max_messages`` or ``max_chars`` and keeps
    the history starting on a ``user`` turn. The newest exchange is always
    kept, truncated when it alone exceeds ``max_chars``, so one long reply
    never leaves the next turn without the context it refers to.
    """
    if max_messages <= 0 or max_chars <= 0:
        return []

    normalized = _normalize_turns(messages)

    kept: list[dict[str, str]] = []
    total_chars = 0
    for message in reversed(normalized):
        if len(kept) >= max_messages:
            break
        msg_len = len(message["content"])
        if total_chars + msg_len > max_chars:
            break
        kept.append(message)
        total_chars += msg_len

    kept.reverse()
    while kept and kept[0]["role"] != "user":
        kept.pop(0)
    if not kept:
        return _newest_exchange(normalized, max_chars)
    return kept


def format_chat_history(messages: Sequence[dict[str, str]]) -> str:
    """Format every conversation turn as a plain-text transcript for Apply."""
    return "\n".join(f"{m['role']}: {m['content']}" for m in _normalize_turns(messages))


def _build_assistant_system_prompt(
    *,
    target: Target,
    scenario_text: str,
    defense_narrative: str | None,
) -> str:
    """Combine the target's system instructions with the current artifact context."""
    if target is Target.BOTH:
        return (
            f"{target.system_prompt}\n\n"
            f"Here is the incident response scenario:\n\n{scenario_text}\n\n"
            f"Here is the accompanying Detection & Response narrative:\n\n{defense_narrative}\n\n"
            "The user wants to refine both together. When a requested change affects both, "
            "apply it consistently across them and show the update to each."
        )
    if target is Target.DEFENSE:
        return (
            f"{target.system_prompt}\n\n"
            f"Here is the scenario, for reference:\n\n{scenario_text}\n\n"
            "Here is the current Detection & Response narrative the user wants to refine:"
            f"\n\n{defense_narrative}"
        )
    return (
        f"{target.system_prompt}\n\n"
        f"Here is the scenario that the user previously generated:\n\n{scenario_text}"
    )


def build_assistant_messages(
    *,
    target: Target,
    scenario_text: str,
    defense_narrative: str | None,
    chat_history: Sequence[dict[str, str]],
    user_input: str,
    max_history_messages: int = MAX_HISTORY_MESSAGES,
    max_history_chars: int = MAX_HISTORY_CHARS,
) -> list[dict[str, str]]:
    """Assemble native multi-turn messages for one Assistant turn.

    The target's instructions and current artifact text live in the ``system``
    message; prior turns are emitted as native ``user``/``assistant`` message
    dicts trimmed to the rolling history budget, followed by ``user_input``.
    """
    system_content = _build_assistant_system_prompt(
        target=target,
        scenario_text=scenario_text,
        defense_narrative=defense_narrative,
    )
    history_turns = trim_chat_history(
        chat_history,
        max_messages=max_history_messages,
        max_chars=max_history_chars,
    )
    messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]
    messages.extend(history_turns)
    if messages[-1]["role"] == "user":
        messages[-1] = {
            "role": "user",
            "content": f"{messages[-1]['content']}\n\n{user_input}",
        }
    else:
        messages.append({"role": "user", "content": user_input})
    return messages


def stream_assistant_reply(
    *,
    target: Target,
    scenario: AssistantScenario,
    chat_history: Sequence[dict[str, str]],
    user_input: str,
) -> Iterator[str]:
    """Stream one Assistant reply, stashing the cleaned text for the history.

    On success, the cleaned (thinking-stripped) reply lands in
    ``st.session_state[CLEANED_REPLY_KEY]`` so the caller can commit exactly
    what the user saw to the conversation. On failure, ``CLEANED_REPLY_KEY`` is
    left unset and the error message is recorded in
    ``st.session_state[STREAM_ERROR_KEY]`` so failed turns never pollute
    conversation history.
    """
    st.session_state.pop(CLEANED_REPLY_KEY, None)
    st.session_state.pop(STREAM_ERROR_KEY, None)

    messages = build_assistant_messages(
        target=target,
        scenario_text=scenario.text,
        defense_narrative=scenario.defense_narrative,
        chat_history=chat_history,
        user_input=user_input,
    )
    config = LLMConfig.from_session_state(
        trace_name=target.trace_name,
        trace_tags=target.trace_tags,
    )
    raw_chunks: list[str] = []

    def _tee(chunks):
        for chunk in chunks:
            raw_chunks.append(chunk)
            yield chunk

    try:
        yield from stream_filter_thinking(_tee(call_llm_stream(config, messages)))
    except Exception as e:  # noqa: BLE001 - surfaced to the user via STREAM_ERROR_KEY
        st.session_state.pop(CLEANED_REPLY_KEY, None)
        st.session_state[STREAM_ERROR_KEY] = (
            f"An error occurred while calling the model: {e}"
        )
        return

    thinking, cleaned = clean_stream_response(raw_chunks)
    if thinking:
        with st.expander("View Model's Reasoning"):
            st.markdown(thinking)
    if cleaned.strip():
        st.session_state[CLEANED_REPLY_KEY] = cleaned


# --- Apply: rewriting the downloadable artifact from the chat ---------------
#
# The chat stream refines a conversation; "apply" is a separate, dedicated
# model call that takes that mode's history and returns the complete revised
# artifact as raw Markdown, which is then written back to the page state and
# downloads the scenario coordinator renders. Combined mode runs two sequential
# calls — revising the scenario first and passing that newly revised scenario
# into the Detection & Response call so both artifacts stay aligned.

APPLY_TRACE_NAME = "AttackGen Assistant — Apply"
APPLY_TRACE_TAGS = ("assistant", "assistant_apply")

APPLY_SYSTEM_PROMPT = (
    "You are revising a document, given its current text and a chat history of "
    "requested changes. Return the complete, revised document as raw Markdown. "
    "Do not include any conversational framing, preamble, acknowledgement, or "
    "explanation of what changed — reply with only the finished document."
)

@dataclass(frozen=True)
class ApplyCall:
    """One dedicated apply call: which artifact it revises, and its messages."""

    artifact: Artifact
    messages: list[dict[str, str]]


@dataclass(frozen=True)
class AppliedArtifact:
    """One artifact's guarded, revised text from a completed apply call."""

    artifact: Artifact
    text: str


def build_apply_call(
    *,
    artifact: Artifact,
    target: Target,
    scenario_text: str,
    defense_narrative: str | None,
    chat_history: str | Sequence[dict[str, str]],
) -> ApplyCall:
    """Build the dedicated apply call for one artifact.

    When ``target`` is ``Target.BOTH``:
    - the ``Artifact.SCENARIO`` call receives the current Detection & Response
      narrative for reference (when present);
    - the ``Artifact.DEFENSE`` call receives ``scenario_text`` — which
      :func:`run_apply` supplies from the newly revised scenario returned by
      Call 1 — so the Detection & Response narrative stays aligned with it.
    """
    transcript = (
        chat_history
        if isinstance(chat_history, str)
        else format_chat_history(chat_history)
    )

    if artifact is Artifact.SCENARIO:
        reference = (
            "\n\nFor reference, here is the current Detection & Response "
            f"narrative (do not include or revise it in your reply):\n\n{defense_narrative}"
            if target is Target.BOTH and defense_narrative
            else ""
        )
        user_content = (
            f"Here is the current incident response scenario:\n\n{scenario_text}\n\n"
            f"Here is the chat history of requested refinements:\n{transcript}"
            f"{reference}\n\n"
            "Return the complete revised scenario as raw Markdown, and nothing else."
        )
        return ApplyCall(
            artifact=Artifact.SCENARIO,
            messages=[
                {"role": "system", "content": APPLY_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )

    if artifact is Artifact.DEFENSE:
        reference = (
            "\n\nFor reference, here is the revised incident response scenario "
            "(do not include or revise it in your reply; keep the Detection & Response "
            f"narrative aligned with it):\n\n{scenario_text}"
            if target is Target.BOTH
            else ""
        )
        user_content = (
            f"Here is the current Detection & Response narrative:\n\n{defense_narrative}\n\n"
            f"Here is the chat history of requested refinements:\n{transcript}"
            f"{reference}\n\n"
            "Return the complete revised narrative as raw Markdown, and nothing else."
        )
        return ApplyCall(
            artifact=Artifact.DEFENSE,
            messages=[
                {"role": "system", "content": APPLY_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
        )

    raise ValueError(f"unknown artifact: {artifact!r}")


def build_apply_messages(
    *,
    target: Target,
    scenario_text: str,
    defense_narrative: str | None,
    chat_history: str | Sequence[dict[str, str]],
    revised_scenario_text: str | None = None,
) -> list[ApplyCall]:
    """Build the dedicated apply call(s) for one Assistant mode.

    The single-artifact targets need one call; ``Target.BOTH`` needs two, one per
    artifact. When ``revised_scenario_text`` is provided, the Detection &
    Response call references that revised scenario instead of the original
    ``scenario_text``.
    """
    calls: list[ApplyCall] = []
    for artifact in target.artifacts:
        effective_scenario = (
            revised_scenario_text
            if artifact is Artifact.DEFENSE and revised_scenario_text is not None
            else scenario_text
        )
        calls.append(
            build_apply_call(
                artifact=artifact,
                target=target,
                scenario_text=effective_scenario,
                defense_narrative=defense_narrative,
                chat_history=chat_history,
            )
        )
    return calls


def guard_applied_artifact(raw_text: str) -> str | None:
    """Refuse an empty or whitespace-only apply return.

    Thinking tags are stripped the same way a chat reply's are; there is no
    length-based check — a short-but-real revision is not an error.
    """
    if not raw_text:
        return None
    _, cleaned = clean_model_response(raw_text)
    cleaned = cleaned.strip()
    return cleaned or None


def apply_write_back(
    scenario: AssistantScenario,
    applied: list[AppliedArtifact],
    session_state: Any | None = None,
) -> None:
    """Apply the revised artifacts to the Result the Assistant is discussing.

    One Apply for the whole set, so a combined revision is one point Revert to
    original can undo. The Detection & Response companion keeps its
    deterministic STIX reference byte-for-byte; only its narrative changes.
    """
    state = st.session_state if session_state is None else session_state
    texts = {a.artifact: a.text for a in applied}
    Results(state).apply(
        scenario.result.page_id,
        scenario=texts.get(Artifact.SCENARIO),
        narrative=texts.get(Artifact.DEFENSE),
    )


def run_apply(
    *,
    target: Target,
    scenario: AssistantScenario,
    chat_history: str | Sequence[dict[str, str]],
) -> list[AppliedArtifact] | None:
    """Make the dedicated apply call(s) for ``target`` and guard each result.

    For ``Target.BOTH``, calls run sequentially: Call 1 revises the scenario
    first; if Call 1 returns empty, ``run_apply`` returns ``None`` without
    running Call 2. Otherwise, Call 2 is built from Call 1's newly revised
    scenario text so the Detection & Response narrative stays in sync with it.

    Returns ``None`` — refusing the whole apply rather than writing back a
    partial, out-of-alignment pair — if any call's return is empty or
    whitespace-only. Raises whatever the model call raises; the caller (the
    Assistant page) decides how to surface that.
    """
    config = LLMConfig.from_session_state(
        trace_name=APPLY_TRACE_NAME, trace_tags=APPLY_TRACE_TAGS
    )
    results: list[AppliedArtifact] = []
    current_scenario_text = scenario.text

    for artifact in target.artifacts:
        call = build_apply_call(
            artifact=artifact,
            target=target,
            scenario_text=current_scenario_text,
            defense_narrative=scenario.defense_narrative,
            chat_history=chat_history,
        )
        raw = call_llm(config, call.messages)
        guarded = guard_applied_artifact(raw)
        if guarded is None:
            return None
        results.append(AppliedArtifact(artifact=artifact, text=guarded))
        if artifact is Artifact.SCENARIO:
            current_scenario_text = guarded

    return results


def apply_summary_note(applied: list[AppliedArtifact]) -> str:
    """The chat message marking a successful apply point in the history."""
    labels = [a.artifact.noun for a in applied]
    return f"✅ Applied changes to {' and '.join(labels)}."


def resolve_download_artifacts(scenario: AssistantScenario) -> dict[Artifact, tuple[str, str]]:
    """Filenames + data for the downloads the Assistant page offers.

    Read from the Result itself, so a download offered here is always the same
    file (same name, same content) the scenario page itself offers. Returns
    only the artifacts that exist — no ``Artifact.DEFENSE`` entry when the
    Result has no Detection & Response companion.
    """
    result = scenario.result
    artifacts = {Artifact.SCENARIO: (result.filename, result.text)}
    if result.defense:
        artifacts[Artifact.DEFENSE] = (result.defense.filename, result.defense.download_md)
    return artifacts


@dataclass(frozen=True)
class AssistantDownload:
    """One download button the Assistant page offers."""

    label: str
    data: str
    filename: str

    @property
    def key(self) -> str:
        """The widget key of this download button."""
        return f"assistant_download_{self.filename}"


def assistant_downloads(scenario: AssistantScenario, target: Target) -> list[AssistantDownload]:
    """The downloads for ``target``'s artifacts that exist, in its order."""
    artifacts = resolve_download_artifacts(scenario)
    downloads = []
    for artifact in target.artifacts:
        if artifact in artifacts:
            filename, data = artifacts[artifact]
            downloads.append(AssistantDownload(artifact.download_label, data, filename))
    return downloads


def _format_applied(value: str) -> str:
    try:
        parsed = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return str(value)
    return parsed.strftime("%Y-%m-%d %H:%M UTC" if parsed.tzinfo else "%Y-%m-%d %H:%M")


def applied_caption(result: Result) -> str | None:
    """The "refined via the Assistant" caption, or ``None`` if never applied.

    Shared by the scenario page's result and the Assistant page itself, so the
    two always describe the same Apply in the same words.
    """
    if not result.applied_at:
        return None
    return (
        "Refined via the AttackGen Assistant — last applied "
        f"{_format_applied(result.applied_at)}."
    )


# --- Navigation surfaces -----------------------------------------------------


def render_empty_state() -> None:
    """Offer the three ways to create a scenario instead of a dead end."""
    st.info(
        "No scenario yet. Generate one and it will be available here for "
        "questions and refinement — pick a starting point below."
    )
    for page in SCENARIO_PAGES:
        st.page_link(page.path, label=page.label, icon=page.icon)
        st.caption(page.description)


def choose_target(scenario: AssistantScenario) -> Target:
    """Render the "Editing:" choice and return the target picked.

    The Detection & Response and combined targets only exist when a
    purple-team narrative was generated alongside the scenario (page 1/2
    toggle). The combined target refines both together so a change made to one
    can be carried consistently into the other.
    """
    if not scenario.defense_narrative:
        return Target.SCENARIO
    label = st.radio(
        "Editing:",
        [target.label for target in Target],
        horizontal=True,
        key=TARGET_WIDGET_KEY,
    )
    return Target.from_label(label)


def render_scenario_identity(scenario: AssistantScenario) -> None:
    """Say which result the chat is using, and offer the way back to it."""
    origin = scenario.origin
    where = f" · generated on {origin.label}" if origin else ""
    st.caption(f"Discussing: **{scenario.title}**{where}")
    if origin:
        st.page_link(
            origin.path,
            label="Back to this scenario",
            icon="⬅️",
            help=(
                f"Return to {origin.label}, where the scenario and its downloads "
                "are still available."
            ),
        )


def render_assistant_link(*, label: str = "Open in Assistant") -> None:
    """Link to the Assistant from a scenario page's result actions."""
    st.page_link(ASSISTANT_PAGE.path, label=label, icon=ASSISTANT_PAGE.icon)
