"""Scenario page inputs survive a visit to another page, driven by Streamlit's AppTest."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from core.routes import AI_INSIDER_PAGE, CUSTOM_PAGE, THREAT_GROUP_PAGE, WELCOME_PAGE
from core.state import PERSISTED

_WELCOME = str(Path(__file__).resolve().parent.parent / WELCOME_PAGE.path)


def _open(page) -> AppTest:
    at = AppTest.from_file(_WELCOME, default_timeout=180)
    at.query_params[PERSISTED["matrix"]] = "ICS"
    at.run()
    return at.switch_page(page.path).run()


def _leave_and_return(at: AppTest, page) -> None:
    at.switch_page(WELCOME_PAGE.path).run()
    at.switch_page(page.path).run()
    assert not at.exception


def _values(at: AppTest) -> dict[str, object]:
    """Every main-area input on the page, by label."""
    main = at.main
    widgets = [*main.selectbox, *main.multiselect, *main.text_area, *main.toggle]
    return {w.label: w.value for w in widgets}


def _pick_template(at: AppTest, name: str) -> None:
    next(s for s in at.main.selectbox if s.label == "Select a template").select(name).run()


def _edit(at: AppTest, page) -> None:
    """Change the page's inputs away from their defaults."""
    if page is THREAT_GROUP_PAGE:
        group = at.main.selectbox[0]
        group.select_index(0).run()
    elif page is CUSTOM_PAGE:
        _pick_template(at, "Denial of Service")
        picker = at.main.multiselect[0]
        picker.unselect(picker.value[0]).run()
    else:
        _pick_template(at, at.main.selectbox[0].options[1])
        capabilities = next(
            m for m in at.main.multiselect if m.label == "Select agent capabilities:"
        )
        capabilities.unselect(capabilities.value[0]).run()
        at.main.text_area[0].set_value("An edited seed").run()
    for toggle in range(len(at.main.toggle)):
        at.main.toggle[toggle].set_value(True).run()


@pytest.mark.parametrize(
    "page", [THREAT_GROUP_PAGE, CUSTOM_PAGE, AI_INSIDER_PAGE], ids=lambda p: p.page_id
)
def test_inputs_survive_a_visit_to_another_page(page):
    at = _open(page)
    defaults = _values(at)
    _edit(at, page)
    edited = _values(at)
    assert edited != defaults

    _leave_and_return(at, page)

    assert _values(at) == edited


def test_picking_another_template_replaces_edited_techniques():
    at = _open(CUSTOM_PAGE)
    _edit(at, CUSTOM_PAGE)
    edited = at.main.multiselect[0].value
    _pick_template(at, "")
    assert at.main.multiselect[0].value == edited

    _pick_template(at, "Denial of Service")

    assert len(at.main.multiselect[0].value) == len(edited) + 1
