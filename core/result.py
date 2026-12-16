"""A scenario page's Result, and the Assistant's Handoff to one.

Each scenario page holds at most one :class:`Result`: its latest generated
scenario, the downloads generated with it, the request that produced it and
any changes the Assistant has applied since. The Handoff names which page's
Result the Assistant is discussing — it holds only the page id, so the
Assistant always reads the same Result the page itself renders and the two
can never disagree.

:class:`Results` is the one way to read or change either. It works against
any mapping (``st.session_state`` in the app), so every rule here can be
tested without a Streamlit runtime.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from core.detections import DefenseCompanion
    from core.request import ScenarioRequest

# Session-state key of the Handoff: the page id whose Result the Assistant
# is discussing.
HANDOFF_KEY = "assistant_handoff"


def _result_key(page_id: str) -> str:
    return f"{page_id}_result"


@dataclass(frozen=True)
class Original:
    """The scenario and narrative a Result had before its first Apply."""

    text: str
    narrative: str | None


@dataclass(frozen=True)
class Result:
    """One scenario page's latest generated scenario and its downloads.

    ``layer`` is the Navigator layer as ``(json, filename)``; ``defense`` the
    Detection & Response companion and ``defense_report`` the structured
    report a narrative retry rebuilds its prompt from. ``run_id`` pins
    feedback to the LangSmith run that generated this Result. ``thinking``
    holds the model's extracted ``<think>`` reasoning, when present.
    ``original`` and ``applied_at`` are set by the first Apply and cleared by
    Revert to original.
    """

    page_id: str
    text: str
    filename: str
    request: ScenarioRequest | None = None
    layer: tuple[str, str] | None = None
    defense: DefenseCompanion | None = None
    defense_report: dict | None = None
    run_id: str | None = None
    thinking: str | None = None
    original: Original | None = None
    applied_at: str | None = None

    @property
    def generated_at(self) -> str | None:
        """When Generate was pressed for this Result."""
        return self.request.captured_at if self.request else None

    @property
    def narrative(self) -> str | None:
        """The purple-team narrative, when one was generated."""
        return self.defense.narrative_md if self.defense else None

    @property
    def applied(self) -> bool:
        """Has the Assistant applied changes to this Result?"""
        return self.applied_at is not None


class Results:
    """Every page's Result and the Handoff, over one session-state mapping."""

    def __init__(self, session_state: MutableMapping[str, Any]) -> None:
        self._state = session_state

    def get(self, page_id: str) -> Result | None:
        """The page's Result, or ``None`` when it has none."""
        return self._state.get(_result_key(page_id))

    def handed_off(self) -> Result | None:
        """The Result the Assistant is discussing, or ``None``.

        ``None`` too when the Handoff names a page whose Result has since
        gone, so the Assistant shows its empty state rather than a stale copy.
        """
        page_id = self._state.get(HANDOFF_KEY)
        return self.get(page_id) if page_id else None

    def persist(self, result: Result) -> None:
        """Make ``result`` its page's Result and hand it to the Assistant."""
        self._state[_result_key(result.page_id)] = result
        self._state[HANDOFF_KEY] = result.page_id

    def clear(self, page_id: str) -> None:
        """Drop the page's Result, and the Handoff while it points here."""
        self._state.pop(_result_key(page_id), None)
        if self._state.get(HANDOFF_KEY) == page_id:
            self._state.pop(HANDOFF_KEY, None)

    def attach_narrative(
        self, page_id: str, narrative_md: str, *, generated_at: str | None
    ) -> Result | None:
        """Add a purple-team narrative to the Result it was written for.

        ``generated_at`` names that Result. If the page's Result has been
        replaced or cleared since, or has no Detection & Response companion,
        nothing changes and this returns ``None``.
        """
        current = self.get(page_id)
        if current is None or current.defense is None or current.generated_at != generated_at:
            return None
        updated = replace(current, defense=current.defense.with_narrative(narrative_md))
        self._state[_result_key(page_id)] = updated
        return updated

    def apply(
        self,
        page_id: str,
        *,
        scenario: str | None = None,
        narrative: str | None = None,
        applied_at: str | None = None,
    ) -> Result | None:
        """Write revised scenario and/or narrative text into the page's Result.

        The first Apply keeps the Result's scenario and narrative as its
        original, so Revert to original undoes every Apply since rather than
        only the latest. The narrative is replaced only when the Result has a
        Detection & Response companion to hold it.
        """
        current = self.get(page_id)
        if current is None:
            return None
        defense = current.defense
        if narrative is not None and defense is not None:
            defense = defense.with_narrative(narrative)
        updated = replace(
            current,
            text=current.text if scenario is None else scenario,
            defense=defense,
            original=current.original or Original(current.text, current.narrative),
            applied_at=applied_at or datetime.now(timezone.utc).isoformat(),
        )
        self._state[_result_key(page_id)] = updated
        return updated

    def revert(self, page_id: str) -> Result | None:
        """Restore the scenario and narrative the Result had before its first Apply.

        Both move together, so the Detection & Response tab never describes a
        different incident from the scenario on screen.
        """
        current = self.get(page_id)
        if current is None or current.original is None:
            return current
        original = current.original
        defense = current.defense.with_narrative(original.narrative) if current.defense else None
        updated = replace(
            current, text=original.text, defense=defense, original=None, applied_at=None
        )
        self._state[_result_key(page_id)] = updated
        return updated
