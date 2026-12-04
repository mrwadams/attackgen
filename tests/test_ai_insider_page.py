"""Page-level tests for the AI Insider Threat Scenarios page, driven by Streamlit's AppTest."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from core.routes import AI_INSIDER_PAGE

_PAGE = str(Path(__file__).resolve().parent.parent / AI_INSIDER_PAGE.path)

_BLOCKER = (
    "Select at least one threat category (or a specific STRIDE threat) for the scenario."
)


def _readiness(at: AppTest) -> str:
    return "\n".join(i.value for i in at.info)


def test_generate_waits_for_a_threat_category_or_stride_threat():
    at = AppTest.from_file(_PAGE, default_timeout=60)
    at.run()

    assert not at.exception
    assert _BLOCKER in _readiness(at)
    assert next(b for b in at.button if b.label == "Generate Scenario").disabled

    next(m for m in at.multiselect if m.label == "Select threat categories:").select(
        "Credential Compromise"
    ).run()

    assert not at.exception
    assert _BLOCKER not in _readiness(at)
