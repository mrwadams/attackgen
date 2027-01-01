"""
Copyright (C) 2024, Matthew Adams

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

A copy of the licence is provided with this program. If you are unable
to view it, please see https://www.gnu.org/licenses/

------------------------------------------------------------------------------

AI Insider Threat Scenarios
===========================

Generates incident response testing scenarios in which a frontier AI agent
deployed inside the organisation behaves as an insider threat. Based on the
paper "Actions Speak Louder Than Tokens: An Insider Threat Model for Frontier
AI Agents" by Matt Adams (https://ai-insider-threat.matt-adams.co.uk).
"""

import streamlit as st

from core.prompts import build_ai_insider_messages
from core.request import (
    AIInsiderPayload,
    Modifiers,
    Organisation,
    ScenarioRequest,
    SelectedEntity,
)
from core.scenario_page import run_scenario_page
from core.sidebar import render_setup_sidebar
from core.state import keep_input, restore_input
from core.styles import back_link, inject_emoji_fonts, page_heading
from data.ai_insider_threats import (
    AGENT_CAPABILITIES,
    AI_INSIDER_TEMPLATES,
    DEPLOYMENT_ARCHETYPES,
    THREAT_CATEGORIES,
    resolve_template,
    selection_blockers,
    stride_code_from_option,
    stride_options,
)

# ------------------ Streamlit Configuration ------------------ #

st.set_page_config(page_title="AI Insider Threat Scenarios", page_icon="🤖")
inject_emoji_fonts()
setup = render_setup_sidebar()

industry = setup.industry
company_size = setup.company_size


# ------------------ Prompt Construction ------------------ #
# Prompt text lives in core/prompts.py (shared with the MCP server). This page
# only threads its own inputs into the shared builder.


def build_messages(request: ScenarioRequest):
    """Build messages exclusively from the Generate-time scenario request."""
    payload = request.payload
    return build_ai_insider_messages(
        archetype_name=request.selected_entity.name,
        selected_categories=list(payload.selected_categories),
        selected_stride=list(payload.selected_stride),
        selected_capabilities=list(payload.selected_capabilities),
        industry=request.organisation.industry,
        company_size=request.organisation.company_size,
        scenario_seed=payload.scenario_seed,
        required_decisions=list(payload.required_decisions),
    )


# ------------------ Streamlit UI ------------------ #

page_heading("AI Insider Threat Scenarios🤖")

st.markdown(
    "Generate incident response testing scenarios in which a **frontier AI agent deployed inside "
    "your organisation behaves as an insider threat**. Based on the threat model from "
    "[*Actions Speak Louder Than Tokens: An Insider Threat Model for Frontier AI Agents*]"
    "(https://ai-insider-threat.matt-adams.co.uk) by Matt Adams."
)
st.markdown("---")

# --- Optional template selection ---
restore_input("ai_insider_template", "")
with st.expander("Use a Template (Optional)"):
    st.markdown(
        "Pre-populates the selections below, which you can then adjust. Templates "
        "that rehearse a specific incident also fill in the scenario seed."
    )
    selected_template = st.selectbox(
        "Select a template",
        options=[""] + list(AI_INSIDER_TEMPLATES.keys()),
        format_func=lambda x: "Select a template" if x == "" else x,
        key="ai_insider_template",
    )
    keep_input("ai_insider_template")
    template = resolve_template(selected_template) if selected_template else None
    # Only a newly picked template fills the form, so later edits are kept.
    newly_picked = (
        st.session_state.get("ai_insider_applied_template", "") != selected_template
    )
    st.session_state["ai_insider_applied_template"] = selected_template
    if template and newly_picked:
        st.session_state['ai_insider_archetype'] = template['archetype']
        st.session_state['ai_insider_categories'] = template['categories']
        st.session_state['ai_insider_stride'] = [
            opt for opt in stride_options() if stride_code_from_option(opt) in template['stride']
        ]
        st.session_state['ai_insider_seed'] = template['brief']

st.markdown("")

# --- Deployment archetype ---
st.markdown("### 1. Deployment Archetype")
st.markdown(
    "How much autonomy the agent has — and where the human sits in the loop — is the primary "
    "determinant of its threat surface."
)
archetype_names = list(DEPLOYMENT_ARCHETYPES.keys())
restore_input("ai_insider_archetype", archetype_names[2])
selected_archetype = st.selectbox(
    "Select the agent's deployment archetype (autonomy level):",
    options=archetype_names,
    key="ai_insider_archetype",
)
keep_input("ai_insider_archetype")
_archetype = DEPLOYMENT_ARCHETYPES[selected_archetype]
st.info(
    f"**{_archetype['threat_level']} threat.** {_archetype['description']}\n\n"
    f"- **Access:** {_archetype['access']}\n"
    f"- **Detection:** {_archetype['detection']}\n"
    f"- **Critical control:** {_archetype['critical_control']}"
)

# --- Threat categories ---
st.markdown("### 2. Threat Categories (required)")
st.markdown("The insider threat categories the scenario should focus on.")
restore_input("ai_insider_categories", [])
selected_categories = st.multiselect(
    "Select threat categories:",
    options=list(THREAT_CATEGORIES.keys()),
    key="ai_insider_categories",
)
keep_input("ai_insider_categories")

# --- STRIDE threats ---
st.markdown("### 3. Specific STRIDE Threats (Optional)")
st.markdown(
    "Narrows the scenario to specific STRIDE threats. Left empty, the threats "
    "associated with your categories are used."
)
restore_input("ai_insider_stride", [])
selected_stride_options = st.multiselect(
    "Select STRIDE threats:",
    options=stride_options(),
    key="ai_insider_stride",
)
keep_input("ai_insider_stride")
selected_stride = [stride_code_from_option(opt) for opt in selected_stride_options]
# Left empty, build_ai_insider_messages derives STRIDE codes from
# selected_categories itself — shared with the MCP server.

# --- Agent capabilities ---
st.markdown("### 4. Frontier Agent Capabilities (Optional)")
st.markdown("Highlight the agent capabilities that make this a credible insider threat.")
restore_input("ai_insider_capabilities", list(AGENT_CAPABILITIES.keys()))
selected_capabilities = st.multiselect(
    "Select agent capabilities:",
    options=list(AGENT_CAPABILITIES.keys()),
    key="ai_insider_capabilities",
)
keep_input("ai_insider_capabilities")

# --- Scenario seed ---
st.markdown("### 5. Scenario Seed (Optional)")
st.markdown(
    "Describe the situation you want to rehearse — the deployment, what goes wrong, "
    "and who is affected. Left empty, the model invents a premise from your "
    "selections, so each run gives a fresh exercise."
)
restore_input("ai_insider_seed", "")
scenario_seed = st.text_area(
    "Scenario seed:",
    key="ai_insider_seed",
    height=200,
    placeholder=(
        "e.g. An overnight evaluation run the team believed was network-isolated, where the "
        "agent's activity reaches a partner's production systems."
    ),
)
keep_input("ai_insider_seed")

# Decisions the exercise must force. Supplied by a template only — there is no
# widget for these, so they last as long as the template is selected.
required_decisions = template['required_decisions'] if template else []
if required_decisions:
    st.caption(
        "This template also requires the exercise to force decisions on: "
        + "; ".join(decision.split(" — ", 1)[0] for decision in required_decisions)
        + "."
    )

st.markdown("")
st.markdown("---")
st.markdown("### Generate a Scenario")


def _requirements() -> list[str]:
    """This page's own readiness blocker: a threat category (or a STRIDE threat)."""
    return selection_blockers(selected_categories, selected_stride)


def _capture_inputs() -> ScenarioRequest:
    return ScenarioRequest(
        scenario_type="ai_insider",
        organisation=Organisation(industry=industry, company_size=company_size),
        selected_entity=SelectedEntity(
            type="deployment_archetype", name=selected_archetype
        ),
        modifiers=Modifiers(template=selected_template or None),
        payload=AIInsiderPayload(
            selected_categories=tuple(selected_categories),
            selected_stride=tuple(selected_stride),
            selected_capabilities=tuple(selected_capabilities),
            scenario_seed=scenario_seed,
            required_decisions=tuple(required_decisions),
        ),
    )


run_scenario_page(
    page_id="ai_insider",
    build_messages=build_messages,
    requirements=_requirements,
    setup=setup,
    download_name="AttackGen AI Insider Threat.md",
    trace_name="AI Insider Threat Scenario",
    trace_tags=("ai_insider_scenario",),
    capture_inputs=_capture_inputs,
)


back_link()
