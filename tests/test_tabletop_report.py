"""Tests for the bundled HTML tabletop report template.

Guards three regressions in ``skills/attackgen-tabletop/assets/tabletop-report.html``:
- ``@media print`` must respect the active facilitator/participant toggle rather
  than revealing ``.facilitator-only`` material when printing participant view.
- The footer must reflect the bundled ATT&CK release (v19.1) with a ``FILL``
  hint rather than hardcoding stale v18.
- Detection scorecard radio inputs must stay keyboard-accessible (visually
  hidden rather than ``display:none``) with visible ``:focus-visible`` styling.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from core import navigator

SKILL_DIR = Path(__file__).resolve().parent.parent / "skills" / "attackgen-tabletop"
REPORT_PATH = SKILL_DIR / "assets" / "tabletop-report.html"
HTML_REPORT_REF = SKILL_DIR / "references" / "html-report.md"


def _extract_style(html: str) -> str:
    match = re.search(r"<style>(.*?)</style>", html, re.DOTALL)
    assert match, "tabletop-report.html must contain an inline <style> block"
    return match.group(1)


def _extract_at_rule_block(css: str, header: str) -> str:
    """Return the body of a CSS at-rule block (e.g. ``@media print``), handling nested braces."""
    idx = css.find(header)
    assert idx != -1, f"CSS block {header!r} not found"
    brace_start = css.find("{", idx)
    assert brace_start != -1, f"Opening brace for {header!r} not found"
    depth = 0
    for pos in range(brace_start, len(css)):
        ch = css[pos]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return css[brace_start + 1 : pos]
    raise AssertionError(f"Unclosed CSS block for {header!r}")


@pytest.fixture(scope="module")
def report_html() -> str:
    return REPORT_PATH.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def report_css(report_html: str) -> str:
    return _extract_style(report_html)


class TestPrintSpoilerProtection:
    def test_participant_mode_hides_facilitator_only_content(self, report_css: str) -> None:
        assert re.search(
            r"body\.participant\s+\.facilitator-only\s*\{[^}]*display\s*:\s*none",
            report_css,
        )

    def test_print_media_does_not_reveal_facilitator_only_content(
        self, report_css: str
    ) -> None:
        print_block = _extract_at_rule_block(report_css, "@media print")
        assert ".facilitator-only" not in print_block
        assert "body.participant" not in print_block

    def test_html_report_reference_reflects_view_respecting_print(self) -> None:
        ref_text = HTML_REPORT_REF.read_text(encoding="utf-8")
        assert "reveals facilitator material" not in ref_text


class TestFooterAttackVersion:
    def test_footer_does_not_hardcode_stale_v18(self, report_html: str) -> None:
        footer_match = re.search(r"<footer>(.*?)</footer>", report_html, re.DOTALL)
        assert footer_match, "tabletop-report.html must contain a <footer>"
        footer = footer_match.group(1)
        assert "v18" not in footer
        assert f"MITRE ATT&amp;CK v{navigator.ATTACK_VERSION}." in footer
        assert "MITRE ATT&amp;CK v19.1" in footer
        assert "<!-- FILL:" in footer


class TestScorecardKeyboardAccessibility:
    def test_scorecard_radio_inputs_are_not_display_none(self, report_css: str) -> None:
        match = re.search(r"\.score\s+input\s*\{([^}]*)\}", report_css)
        assert match, "expected a .score input CSS rule"
        declarations = match.group(1)
        assert not re.search(r"display\s*:\s*none", declarations)
        assert re.search(r"position\s*:\s*absolute", declarations)
        assert re.search(r"clip\s*:\s*rect\(0,\s*0,\s*0,\s*0\)", declarations)

    def test_scorecard_radios_have_focus_visible_styling(self, report_css: str) -> None:
        assert re.search(r"\.score[^{]*:focus-visible[^{]*\{[^}]*outline", report_css)


@pytest.mark.browser
class TestTabletopReportBrowser:
    def test_print_respects_facilitator_and_participant_views(self, page) -> None:
        page.goto(REPORT_PATH.as_uri(), wait_until="load")

        def facilitator_displays() -> list[str]:
            return page.eval_on_selector_all(
                ".facilitator-only",
                "els => els.map(el => getComputedStyle(el).display)",
            )

        # Facilitator view (default): visible on screen and in print.
        assert facilitator_displays() and all(d != "none" for d in facilitator_displays())
        page.emulate_media(media="print")
        assert all(d != "none" for d in facilitator_displays())

        # Participant view: hidden on screen and MUST stay hidden in print.
        page.emulate_media(media="screen")
        page.click("#viewToggle")
        assert page.evaluate("document.body.classList.contains('participant')")
        assert all(d == "none" for d in facilitator_displays())

        page.emulate_media(media="print")
        assert all(d == "none" for d in facilitator_displays())

        # Switching back to facilitator view restores visibility in print too.
        page.emulate_media(media="screen")
        page.click("#viewToggle")
        assert not page.evaluate("document.body.classList.contains('participant')")
        page.emulate_media(media="print")
        assert all(d != "none" for d in facilitator_displays())

    def test_scorecard_radios_are_keyboard_navigable_with_focus_ring(self, page) -> None:
        page.goto(REPORT_PATH.as_uri(), wait_until="load")

        # Tab until focus reaches a scorecard radio input.
        reached = False
        for _ in range(30):
            page.keyboard.press("Tab")
            is_score_radio = page.evaluate(
                "() => !!document.activeElement?.matches('.score input[type=\"radio\"]')"
            )
            if is_score_radio:
                reached = True
                break
        assert reached, "expected keyboard Tab to reach a scorecard radio input"

        # Focused label must display a visible focus outline.
        outline = page.evaluate(
            """() => {
                const label = document.activeElement.closest('label');
                const style = getComputedStyle(label);
                return {style: style.outlineStyle, width: style.outlineWidth};
            }"""
        )
        assert outline["style"] != "none"
        assert outline["width"] != "0px"

        # ArrowRight selects the next option in the radio group ("Partial").
        page.keyboard.press("ArrowRight")
        selected = page.evaluate(
            """() => {
                const el = document.activeElement;
                return {
                    checked: el.checked,
                    text: el.closest('label').textContent.trim(),
                };
            }"""
        )
        assert selected == {"checked": True, "text": "Partial"}
