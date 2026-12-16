"""Tests for `core.prompts` — the shared, headless prompt builders.

These prove the builders are Streamlit-free (no `fake_session_state` fixture is
needed) and pin the load-bearing details: the shared system prompt, the ATLAS
vs ATTACK branch selection, the AI-uplift append, British English consistency
across every scenario template, and alignment between the Page 1/2 prompt
section outline and `core.summary`'s facilitator quick links.
"""

from __future__ import annotations

import re

from core.ai_uplift import AI_UPLIFT_PROMPT
from core.prompts import (
    AI_INSIDER_SYSTEM_PROMPT,
    DEFINITIONS_INSTRUCTION,
    SCENARIO_SYSTEM_PROMPT,
    TABLETOP_SECTIONS_REQUEST,
    build_ai_insider_messages,
    build_custom_messages,
    build_threat_group_messages,
)
from core.summary import _QUICK_LINK_KEYWORDS, summarise_scenario
from data.ai_insider_threats import DEPLOYMENT_ARCHETYPES

BRITISH = "Write in British English."


def test_definitions_instruction_pinned():
    assert DEFINITIONS_INSTRUCTION == (
        "a bullet list defining the technical terms, acronyms and framework identifiers "
        "(for example technique names and IDs, STRIDE codes or the deployment archetype) "
        "that appear in this scenario, each in one plain-language sentence. Define only "
        "terms the scenario uses."
    )


def _asks_for_tabletop_sections_and_definitions(user: str) -> bool:
    return (
        TABLETOP_SECTIONS_REQUEST in user
        and f"2. **Definitions** — {DEFINITIONS_INSTRUCTION}" in user
    )


def test_tabletop_sections_align_with_summary_quick_links():
    """Every facilitator quick link in `core.summary` must be requested by
    `TABLETOP_SECTIONS_REQUEST` so generated scenarios populate the navigation
    surface reliably across providers."""
    headings = re.findall(
        r"^\d+\.\s+\*\*([^*]+)\*\*", TABLETOP_SECTIONS_REQUEST, re.MULTILINE
    )
    assert headings[:3] == [
        "Scenario Title & Overview",
        "Definitions",
        "Attack Narrative & Kill Chain",
    ]
    synthetic_markdown = "\n\n".join(
        [
            f"# {headings[0]}\n\nOpening overview paragraph.",
            *(f"## {heading}\n\nDetails." for heading in headings[1:]),
        ]
    )
    summary = summarise_scenario(synthetic_markdown)
    found_labels = {label for label, _section in summary.quick_links}
    expected_labels = {label for label, _keywords in _QUICK_LINK_KEYWORDS}
    assert found_labels == expected_labels


def test_scenario_system_prompt_pinned():
    assert SCENARIO_SYSTEM_PROMPT == (
        "You are a cybersecurity expert. Your task is to produce a comprehensive incident response "
        "testing scenario based on the information provided. Format your response using proper "
        "Markdown syntax with headers, bullet points, and formatting for readability."
    )


def test_ai_insider_system_prompt_pinned():
    assert AI_INSIDER_SYSTEM_PROMPT.startswith(
        "You are a cybersecurity expert specialising in AI agent security"
    )
    assert AI_INSIDER_SYSTEM_PROMPT.endswith("Write in British English.")


class TestThreatGroupMessages:
    def test_shape_and_system_prompt(self):
        msgs = build_threat_group_messages(
            matrix="Enterprise",
            selected_group_alias="APT29",
            kill_chain_string="Initial Access: Phishing (T1566)",
            industry="Finance",
            company_size="Large",
        )
        assert len(msgs) == 2
        assert msgs[0] == {"role": "system", "content": SCENARIO_SYSTEM_PROMPT}
        user = msgs[1]["content"]
        assert "APT29" in user and "Finance" in user and "Large" in user
        assert "Enterprise" in user  # {matrix} interpolated
        assert "Initial Access: Phishing (T1566)" in user
        assert BRITISH in user

    def test_atlas_branch_uses_case_study_wording(self):
        msgs = build_threat_group_messages(
            matrix="ATLAS",
            selected_group_alias="Some Case Study",
            kill_chain_string="x",
            industry="Tech",
            company_size="SMB",
        )
        assert "MITRE ATLAS case study" in msgs[1]["content"]
        assert BRITISH in msgs[1]["content"]

    def test_both_branches_ask_for_tabletop_sections_and_definitions(self):
        for matrix in ("Enterprise", "ATLAS"):
            user = build_threat_group_messages(
                matrix=matrix, selected_group_alias="APT29", kill_chain_string="x",
                industry="F", company_size="L",
            )[1]["content"]
            assert _asks_for_tabletop_sections_and_definitions(user), matrix

    def test_ai_uplift_appends_only_when_true(self):
        base = build_threat_group_messages(
            matrix="Enterprise", selected_group_alias="APT29", kill_chain_string="x",
            industry="F", company_size="L", ai_uplift=False,
        )[1]["content"]
        upl = build_threat_group_messages(
            matrix="Enterprise", selected_group_alias="APT29", kill_chain_string="x",
            industry="F", company_size="L", ai_uplift=True,
        )[1]["content"]
        assert not base.endswith(AI_UPLIFT_PROMPT)
        assert upl.endswith(AI_UPLIFT_PROMPT)


class TestCustomMessages:
    def test_attack_template_includes_british_english(self):
        """All Page 1/2 templates consistently request British English."""
        user = build_custom_messages(
            matrix="Enterprise",
            selected_techniques_string="T1059",
            template_info="",
            industry="Finance",
            company_size="Large",
        )[1]["content"]
        assert BRITISH in user
        assert "T1059" in user

    def test_atlas_template_keeps_british_english(self):
        user = build_custom_messages(
            matrix="ATLAS",
            selected_techniques_string="AML.T0051",
            template_info="This is a 'Prompt Injection Attack' scenario.",
            industry="Finance",
            company_size="Large",
        )[1]["content"]
        assert BRITISH in user
        assert "AML.T0051" in user
        assert "Prompt Injection Attack" in user

    def test_both_branches_ask_for_tabletop_sections_and_definitions(self):
        for matrix in ("Enterprise", "ATLAS"):
            user = build_custom_messages(
                matrix=matrix, selected_techniques_string="T1059", template_info="",
                industry="F", company_size="L",
            )[1]["content"]
            assert _asks_for_tabletop_sections_and_definitions(user), matrix


class TestAiInsiderMessages:
    def test_shape_and_content(self):
        archetype = next(iter(DEPLOYMENT_ARCHETYPES))
        msgs = build_ai_insider_messages(
            archetype_name=archetype,
            selected_categories=[],
            selected_stride=[],
            selected_capabilities=[],
            industry="Healthcare",
            company_size="Large",
        )
        assert msgs[0] == {"role": "system", "content": AI_INSIDER_SYSTEM_PROMPT}
        user = msgs[1]["content"]
        assert archetype in user
        assert "Healthcare" in user
        assert "tabletop exercise" in user
        # No capabilities selected -> the fallback line is used.
        assert "assume a capable frontier coding agent" in user

    def _build(self, **kwargs):
        return build_ai_insider_messages(
            archetype_name=next(iter(DEPLOYMENT_ARCHETYPES)),
            selected_categories=[],
            selected_stride=["E5"],
            selected_capabilities=[],
            industry="Healthcare",
            company_size="Large",
            **kwargs,
        )[1]["content"]

    def test_seed_block_renders_away_when_absent(self):
        """No seed inputs -> no stray header, and the prompt is unchanged from
        one built before the seed block existed."""
        user = self._build()
        assert "**Scenario seed**" not in user
        assert "**Required decision points**" not in user
        assert "**Threat scope**\n\n**Specific STRIDE threats in scope:**" in user
        assert "\n\n\n" not in user  # no blank-line hole where the block would be

    def test_scenario_seed_is_injected(self):
        user = self._build(scenario_seed="An overnight evaluation run reaches a partner.")
        assert "**Scenario seed**\nAn overnight evaluation run reaches a partner." in user
        # Seed sits between the threat scope and the detection strategies.
        assert user.index("**Threat scope**") < user.index("**Scenario seed**")
        assert user.index("**Scenario seed**") < user.index("**Available detection strategies")

    def test_blank_seed_is_treated_as_absent(self):
        assert "**Scenario seed**" not in self._build(scenario_seed="   \n  ")

    def test_required_decisions_are_bulleted_and_binding(self):
        user = self._build(required_decisions=["Containment — halt the fleet.", "Rotation — revoke."])
        assert "**Required decision points**" in user
        assert "the Discussion Questions section must force" in user
        assert "- Containment — halt the fleet." in user
        assert "- Rotation — revoke." in user

    def test_definitions_is_section_two_and_later_sections_renumbered(self):
        user = self._build()
        assert (
            "1. **Scenario Title & Overview** — a short, evocative title and a one-paragraph summary.\n"
            f"2. **Definitions** — {DEFINITIONS_INSTRUCTION}\n"
            "3. **Deployment Context** —"
        ) in user
        assert "4. **Attack Narrative & Timeline**" in user
        assert "5. **Affected Systems & Business Impact**" in user
        assert "6. **Detection Opportunities**" in user
        assert "7. **Discussion Questions**" in user
        assert "8. **Recommended Controls**" in user

    def test_required_decisions_render_without_a_seed(self):
        user = self._build(required_decisions=["Containment — halt the fleet."])
        assert "**Scenario seed**" not in user
        assert "**Required decision points**" in user
