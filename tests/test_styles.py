"""The shared page heading and back link (issue #136).

`page_heading` keeps the green-title markup out of the pages, and `back_link`
routes back to the Welcome page via `st.page_link` so Streamlit preserves
`st.session_state` and inherits the active theme's text colour.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from core.routes import AI_INSIDER_PAGE, ASSISTANT_PAGE, SCENARIO_PAGES, WELCOME_PAGE
from core.styles import back_link, page_heading

REPO_ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def rendered(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, dict[str, Any]]]:
    calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(st, "markdown", lambda body, **kwargs: calls.append((body, kwargs)))
    return calls


@pytest.fixture
def page_links(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, dict[str, Any]]]:
    calls: list[tuple[Any, dict[str, Any]]] = []
    monkeypatch.setattr(st, "page_link", lambda page, **kwargs: calls.append((page, kwargs)))
    return calls


def test_page_heading_renders_the_green_title(rendered):
    page_heading("AttackGen Assistant💬")

    assert rendered == [
        (
            "# <span style='color: #1DB954;'>AttackGen Assistant💬</span>",
            {"unsafe_allow_html": True},
        )
    ]


def test_back_link_uses_page_link_to_welcome_without_raw_html(rendered, page_links):
    back_link()

    assert WELCOME_PAGE.path == "00_👋_Welcome.py"
    assert (REPO_ROOT / WELCOME_PAGE.path).is_file()
    assert page_links == [
        (
            "00_👋_Welcome.py",
            {"label": "Back to Welcome", "icon": "⬅️"},
        )
    ]
    assert rendered == []


def test_styles_has_no_raw_root_anchor_or_hardcoded_white():
    source = (REPO_ROOT / "core" / "styles.py").read_text(encoding="utf-8")

    assert '<a href="/' not in source
    assert "color: white" not in source


@pytest.mark.parametrize("page", [*SCENARIO_PAGES, ASSISTANT_PAGE], ids=lambda p: p.page_id)
def test_pages_leave_heading_and_back_link_html_to_the_helpers(page):
    source = (REPO_ROOT / page.path).read_text(encoding="utf-8")

    assert "#1DB954" not in source
    assert '<a href="/"' not in source
    assert "color: white" not in source
    assert "page_heading(" in source


@pytest.mark.parametrize("page", [*SCENARIO_PAGES, ASSISTANT_PAGE], ids=lambda p: p.page_id)
def test_all_pages_render_the_back_link(page):
    assert "back_link()" in (REPO_ROOT / page.path).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "page",
    [AI_INSIDER_PAGE, ASSISTANT_PAGE],
    ids=lambda p: p.page_id,
)
def test_back_link_resolves_in_multipage_app(page):
    at = AppTest.from_file(str(REPO_ROOT / WELCOME_PAGE.path), default_timeout=60)
    at.run()
    at.switch_page(page.path).run()

    assert not at.exception
    links = [(link.proto.page, link.proto.label, link.proto.icon) for link in at.get("page_link")]
    assert ("", "Back to Welcome", "⬅️") in links
