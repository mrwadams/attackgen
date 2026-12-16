"""Tests for `core.result`: each page's Result and the Assistant's Handoff."""

from __future__ import annotations

from core.detections import DefenseCompanion
from core.request import ScenarioRequest
from core.result import Result, Results

_GENERATED_AT = "2026-09-08T09:30:00+00:00"


def _result(page_id: str = "threat_group", *, narrative: str | None = None, **overrides) -> Result:
    fields = {
        "page_id": page_id,
        "text": f"# {page_id} scenario",
        "filename": f"{page_id}.md",
        "request": ScenarioRequest(scenario_type=page_id, captured_at=_GENERATED_AT),
        "defense": DefenseCompanion(
            deterministic_md="## Reference",
            title=page_id,
            filename=f"{page_id}_detection.md",
            narrative_md=narrative,
        ),
    }
    return Result(**{**fields, **overrides})


def test_no_result_and_nothing_handed_off_to_begin_with() -> None:
    results = Results({})

    assert results.get("threat_group") is None
    assert results.handed_off() is None


def test_persisting_a_result_hands_it_to_the_assistant() -> None:
    results = Results({})
    result = _result()

    results.persist(result)

    assert results.get("threat_group") == result
    assert results.handed_off() == result


def test_the_latest_persisted_page_holds_the_handoff() -> None:
    results = Results({})
    results.persist(_result("threat_group"))
    results.persist(_result("custom"))

    assert results.handed_off().page_id == "custom"
    assert results.get("threat_group") is not None


def test_clearing_the_handed_off_page_leaves_the_assistant_empty() -> None:
    results = Results({})
    results.persist(_result())

    results.clear("threat_group")

    assert results.get("threat_group") is None
    assert results.handed_off() is None


def test_clearing_another_page_keeps_the_handoff() -> None:
    results = Results({})
    results.persist(_result("threat_group"))
    results.persist(_result("custom"))

    results.clear("threat_group")

    assert results.handed_off().page_id == "custom"


def test_the_assistant_sees_every_change_to_the_handed_off_result() -> None:
    results = Results({})
    results.persist(_result())

    results.apply("threat_group", scenario="# Refined")

    assert results.handed_off().text == "# Refined"


def test_a_narrative_attaches_to_the_result_it_was_written_for() -> None:
    results = Results({})
    results.persist(_result())

    updated = results.attach_narrative(
        "threat_group", "## Walkthrough", generated_at=_GENERATED_AT
    )

    assert updated.narrative == "## Walkthrough"
    assert results.get("threat_group").narrative == "## Walkthrough"
    assert updated.defense.deterministic_md == "## Reference"


def test_a_narrative_for_a_replaced_result_is_dropped() -> None:
    results = Results({})
    results.persist(_result())

    updated = results.attach_narrative(
        "threat_group", "## Walkthrough", generated_at="2026-09-08T08:00:00+00:00"
    )

    assert updated is None
    assert results.get("threat_group").narrative is None


def test_attaching_a_narrative_does_not_take_the_handoff() -> None:
    results = Results({})
    results.persist(_result("threat_group"))
    results.persist(_result("custom"))

    results.attach_narrative("threat_group", "## Walkthrough", generated_at=_GENERATED_AT)

    assert results.handed_off().page_id == "custom"


def test_apply_revises_the_scenario_and_narrative_and_marks_when() -> None:
    results = Results({})
    results.persist(_result(narrative="## Original walkthrough"))

    updated = results.apply(
        "threat_group",
        scenario="# Refined",
        narrative="## Refined walkthrough",
        applied_at="2026-09-08T10:00:00+00:00",
    )

    assert updated.text == "# Refined"
    assert updated.narrative == "## Refined walkthrough"
    assert updated.defense.deterministic_md == "## Reference"
    assert updated.applied
    assert updated.applied_at == "2026-09-08T10:00:00+00:00"


def test_apply_without_a_companion_leaves_it_absent() -> None:
    results = Results({})
    results.persist(_result(defense=None))

    updated = results.apply("threat_group", narrative="## Walkthrough")

    assert updated.defense is None
    assert updated.narrative is None


def test_apply_to_a_page_without_a_result_does_nothing() -> None:
    state: dict = {}

    assert Results(state).apply("threat_group", scenario="# Refined") is None
    assert state == {}


def test_revert_undoes_every_apply_since_the_first() -> None:
    results = Results({})
    results.persist(_result(narrative="## Original walkthrough"))
    results.apply("threat_group", scenario="# First", narrative="## First walkthrough")
    results.apply("threat_group", scenario="# Second")

    reverted = results.revert("threat_group")

    assert reverted.text == "# threat_group scenario"
    assert reverted.narrative == "## Original walkthrough"
    assert not reverted.applied
    assert reverted.original is None


def test_revert_without_an_apply_changes_nothing() -> None:
    results = Results({})
    result = _result()
    results.persist(result)

    assert results.revert("threat_group") == result


def test_a_new_result_starts_with_no_applies() -> None:
    results = Results({})
    results.persist(_result())
    results.apply("threat_group", scenario="# Refined")

    results.persist(_result(text="# Regenerated"))

    current = results.get("threat_group")
    assert not current.applied
    assert results.revert("threat_group").text == "# Regenerated"


def test_thinking_defaults_to_none_and_survives_enrichment_apply_and_revert() -> None:
    assert _result().thinking is None

    results = Results({})
    results.persist(_result(thinking="Step 1: analyze kill chain."))
    assert results.get("threat_group").thinking == "Step 1: analyze kill chain."

    enriched = results.attach_narrative(
        "threat_group", "## Walkthrough", generated_at=_GENERATED_AT
    )
    assert enriched.thinking == "Step 1: analyze kill chain."

    applied = results.apply("threat_group", scenario="# Refined")
    assert applied.thinking == "Step 1: analyze kill chain."

    reverted = results.revert("threat_group")
    assert reverted.thinking == "Step 1: analyze kill chain."
