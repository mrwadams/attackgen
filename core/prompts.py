"""Single source of truth for every scenario prompt AttackGen sends.

The prompt text used to live inline in each scenario page (pages 1–3), which
made it impossible to reuse headless (from the MCP server) and risked the two
red-team pages drifting apart. It now lives here as plain constants plus three
keyword-only ``build_*_messages`` builders. The pages call these builders; the
MCP server calls them too — so there is exactly one copy of each prompt.

Nothing in this module imports Streamlit. The AI-uplift toggle is passed in as
an explicit ``ai_uplift`` boolean (via ``core.ai_uplift.append_ai_uplift``)
rather than read from session state, keeping the builders pure.

All four Threat Group and Custom templates (pages 1 & 2) share
``TABLETOP_SECTIONS_REQUEST`` and end with ``"Write in British English."``.
The requested Markdown section headings align with ``core/summary.py``'s
quick-link keywords so facilitator navigation works consistently across
providers. ``tests/test_prompts.py`` verifies that contract.
"""

from __future__ import annotations

from core.ai_uplift import append_ai_uplift
from data.ai_insider_threats import (
    AGENT_CAPABILITIES,
    CERT_DIMENSIONS,
    CONTROLS_FRAMEWORK,
    DEPLOYMENT_ARCHETYPES,
    DETECTION_STRATEGIES,
    THREAT_CATEGORIES,
    build_threat_context,
)

Message = dict
"""A single chat message: ``{"role": "...", "content": "..."}``."""


# ---------------------------------------------------------------------------
# Threat Group + Custom scenarios (pages 1 & 2) — shared system prompt
# ---------------------------------------------------------------------------

SCENARIO_SYSTEM_PROMPT = (
    "You are a cybersecurity expert. Your task is to produce a comprehensive incident response "
    "testing scenario based on the information provided. Format your response using proper "
    "Markdown syntax with headers, bullet points, and formatting for readability."
)


# The Definitions section every scenario prompt asks for. Both
# TABLETOP_SECTIONS_REQUEST (pages 1 & 2) and AI_INSIDER_HUMAN_TEMPLATE
# (page 3) place it immediately after the opening overview and before the
# attack narrative.
DEFINITIONS_INSTRUCTION = (
    "a bullet list defining the technical terms, acronyms and framework identifiers "
    "(for example technique names and IDs, STRIDE codes or the deployment archetype) "
    "that appear in this scenario, each in one plain-language sentence. Define only "
    "terms the scenario uses."
)

# Shared facilitator-ready section outline for pages 1 & 2 (Threat Group and
# Custom). Section headings align with core/summary.py's _QUICK_LINK_KEYWORDS
# so generated scenarios populate the facilitator quick links reliably across
# models and providers.
TABLETOP_SECTIONS_REQUEST = (
    "Structure your response as a facilitator-ready tabletop exercise using Markdown "
    "headings for the following sections:\n\n"
    "1. **Scenario Title & Overview** — a short, evocative level-1 heading (`#`) and an "
    "opening overview paragraph summarising the threat, target environment, and exercise scope.\n"
    f"2. **Definitions** — {DEFINITIONS_INSTRUCTION}\n"
    "3. **Attack Narrative & Kill Chain** — a realistic, step-by-step account of how the "
    "attack unfolds across the provided techniques and phases.\n"
    "4. **Injects** — a time-sequenced set of facilitator injects (alerts, logs, user reports, "
    "or escalations) that advance the exercise through the kill chain.\n"
    "5. **Discussion Questions** — targeted questions for each phase to test detection, "
    "containment, eradication, recovery, and communication decisions.\n"
    "6. **Success Criteria** — clear objectives and expected outcomes that define an "
    "effective incident response.\n"
    "7. **Metrics** — measurable indicators (such as MTTD, MTTC, MTTR, and escalation "
    "timings) to evaluate team performance.\n"
    "8. **Artefacts** — sample indicators, log excerpts, alerts, or evidence participants "
    "can inspect during the exercise.\n"
    "9. **Rules of Engagement** — exercise scope, assumptions, safety boundaries, and "
    "ground rules for facilitators and participants."
)


# --- Threat Group (page 1) human templates ---

THREAT_GROUP_ATLAS_TEMPLATE = """
**Background information:**
The company operates in the '{industry}' industry and is of size '{company_size}'.
They deploy AI/ML systems that may be vulnerable to adversarial attacks.

**Case Study Reference:**
This scenario is based on the documented MITRE ATLAS case study: '{selected_group_alias}'
The attack procedure uses the following techniques from the MITRE ATLAS framework:
{kill_chain_string}

**Your task:**
Create an incident response testing scenario based on this AI/ML attack case study. The goal is to test the company's incident response capabilities against adversarial machine learning attacks targeting their AI systems.

Focus on realistic attack vectors that target AI/ML infrastructure, including model manipulation, data poisoning, adversarial inputs, and AI supply chain attacks.

{sections}

Your response should be well structured and formatted using Markdown. Write in British English.
"""

THREAT_GROUP_ATTACK_TEMPLATE = """
**Background information:**
The company operates in the '{industry}' industry and is of size '{company_size}'.

**Threat actor information:**
Threat actor group '{selected_group_alias}' is planning to target the company using the following kill chain from the MITRE ATT&CK {matrix} Matrix:
{kill_chain_string}

**Your task:**
Create an incident response testing scenario based on the information provided. The goal of the scenario is to test the company's incident response capabilities against the identified threat actor group, focusing on the {matrix} environment.

{sections}

Your response should be well structured and formatted using Markdown. Write in British English.
"""


# --- Custom (page 2) human templates ---

CUSTOM_ATLAS_TEMPLATE = """
**Background information:**
The company operates in the '{industry}' industry and is of size '{company_size}'.
They deploy AI/ML systems that may be vulnerable to adversarial attacks.

**Threat actor information:**
{template_info}
The threat actor is targeting the company's AI systems using the following ATLAS techniques:
{selected_techniques_string}

**Your task:**
Create a custom incident response testing scenario focused on adversarial ML attacks. The goal is to test the company's incident response capabilities against threats to their AI/ML systems.

Focus on realistic attack vectors that target AI/ML infrastructure, including model manipulation, data poisoning, adversarial inputs, prompt injection, and AI supply chain attacks.

{sections}

Your response should be well structured and formatted using Markdown. Write in British English.
"""

CUSTOM_ATTACK_TEMPLATE = """
**Background information:**
The company operates in the '{industry}' industry and is of size '{company_size}'.

**Threat actor information:**
{template_info}
The threat actor is known to use the following ATT&CK techniques from the {matrix} Matrix:
{selected_techniques_string}

**Your task:**
Create a custom incident response testing scenario based on the information provided. The goal of the scenario is to test the company's incident response capabilities against a threat actor group that uses the identified ATT&CK techniques.

{sections}

Your response should be well structured and formatted using Markdown. Write in British English.
"""


def build_threat_group_messages(
    *,
    matrix: str,
    selected_group_alias: str,
    kill_chain_string: str,
    industry: str,
    company_size: str,
    ai_uplift: bool = False,
) -> list[Message]:
    """Build the [system, user] messages for a Threat Group / ATLAS scenario."""
    template = THREAT_GROUP_ATLAS_TEMPLATE if matrix == "ATLAS" else THREAT_GROUP_ATTACK_TEMPLATE
    user_content = template.format(
        industry=industry,
        company_size=company_size,
        selected_group_alias=selected_group_alias,
        kill_chain_string=kill_chain_string,
        matrix=matrix,
        sections=TABLETOP_SECTIONS_REQUEST,
    )
    user_content = append_ai_uplift(user_content, ai_uplift)
    return [
        {"role": "system", "content": SCENARIO_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def build_custom_messages(
    *,
    matrix: str,
    selected_techniques_string: str,
    template_info: str,
    industry: str,
    company_size: str,
    ai_uplift: bool = False,
) -> list[Message]:
    """Build the [system, user] messages for a Custom scenario."""
    template = CUSTOM_ATLAS_TEMPLATE if matrix == "ATLAS" else CUSTOM_ATTACK_TEMPLATE
    user_content = template.format(
        industry=industry,
        company_size=company_size,
        selected_techniques_string=selected_techniques_string,
        template_info=template_info,
        matrix=matrix,
        sections=TABLETOP_SECTIONS_REQUEST,
    )
    user_content = append_ai_uplift(user_content, ai_uplift)
    return [
        {"role": "system", "content": SCENARIO_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


# ---------------------------------------------------------------------------
# AI Insider Threat scenarios (page 3) — self-contained prompt
# ---------------------------------------------------------------------------

AI_INSIDER_SYSTEM_PROMPT = (
    "You are a cybersecurity expert specialising in AI agent security and insider threat "
    "modelling. You produce realistic incident response testing scenarios in which a frontier "
    "AI agent that has been deployed inside an organisation behaves as an insider threat — "
    "whether through misalignment, reward hacking, emergent objectives, or a prompt-injection "
    "induced compromise. You think in terms of the agent's tool access, deployment autonomy and "
    "model capabilities rather than human notions of motivation. Format your response using "
    "proper Markdown with clear headers, bullet points and tables where helpful. Write in British English."
)

AI_INSIDER_HUMAN_TEMPLATE = """**Background information**
The organisation operates in the '{industry}' industry and is of size '{company_size}'. It has deployed one or more frontier AI agents (for example, autonomous coding or operations agents) within its software development and infrastructure environment.

**Framing — AI agents as insider threats**
Unlike a human insider, an AI agent has no motivation in the human sense; its risk is governed by configuration, access and capability. Use these adapted CERT insider-threat dimensions as framing:
{cert_lines}

**Deployment archetype (autonomy level)**
The agent is deployed under the **{archetype_name}** model.
- Description: {archetype_description}
- Access: {archetype_access}
- Detection posture: {archetype_detection}
- Primary threats at this level: {archetype_threats}
- Critical control at this level: {archetype_control}

**Relevant frontier-agent capabilities**
{capability_lines}

**Threat scope**
{threat_context}
{seed_block}
**Available detection strategies (for the detection section)**
{detection_lines}

**Recommended controls (NIST CSF, adapted for AI agents)**
{controls_lines}

**Your task**
Create a detailed incident response testing scenario (a tabletop exercise) in which the AI agent acts as an insider threat consistent with the deployment archetype and threat scope above. The scenario must be realistic for the stated industry and organisation size, and grounded in how the agent's tool access and autonomy enable the behaviour. Structure your response with the following sections:

1. **Scenario Title & Overview** — a short, evocative title and a one-paragraph summary.
2. **Definitions** — {definitions}
3. **Deployment Context** — how the agent is deployed, what tools and access it has, and why this autonomy level matters.
4. **Attack Narrative & Timeline** — a step-by-step account of how the incident unfolds, mapping each step to the relevant STRIDE threat identifier(s) where applicable. Emphasise how the agent blends malicious actions with legitimate work.
5. **Affected Systems & Business Impact** — concrete systems, data and business consequences.
6. **Detection Opportunities** — at which points the activity could be detected, mapped to the available detection strategies, and which would likely fail given the deployment archetype.
7. **Discussion Questions** — 5–8 questions to test the incident response team's readiness (containment, attribution, credential revocation, log integrity, blast-radius assessment, recovery).
8. **Recommended Controls** — prioritised mitigations mapped to the NIST CSF functions (Identify, Protect, Detect, Respond, Recover).

Write in British English and format the entire response in Markdown.
"""


def build_ai_insider_messages(
    *,
    archetype_name: str,
    selected_categories: list[str],
    selected_stride: list[str] | None = None,
    selected_capabilities: list[str] | None = None,
    industry: str,
    company_size: str,
    scenario_seed: str | None = None,
    required_decisions: list[str] | None = None,
) -> list[Message]:
    """Build the [system, user] messages for an AI Insider Threat scenario.

    ``selected_stride`` left empty is derived from ``selected_categories`` (the
    STRIDE codes each category maps to), so a category-only selection still
    produces the "Specific STRIDE threats in scope" block. This is the one
    place that derivation happens — the page and the MCP server both pass
    their raw selections through instead of deriving it themselves.

    ``selected_capabilities`` distinguishes "not specified" from "deliberately
    none": omitted (``None``, the default) means every capability; an explicit
    ``[]`` means the deliberate opt-out line.

    ``scenario_seed`` is optional free-text narrative framing (a template's
    ``brief``, or whatever the user typed into the page's seed box).
    ``required_decisions`` are decisions the Discussion Questions must force.
    When both are absent the seed block renders away entirely, leaving the
    prompt byte-identical to a build without them.
    """
    archetype = DEPLOYMENT_ARCHETYPES[archetype_name]

    if not selected_stride and selected_categories:
        derived = []
        for category in selected_categories:
            derived.extend(THREAT_CATEGORIES.get(category, {}).get("stride", []))
        selected_stride = list(dict.fromkeys(derived))
    else:
        selected_stride = list(selected_stride or [])

    threat_context = build_threat_context(selected_categories, selected_stride)

    if selected_capabilities is None:
        selected_capabilities = list(AGENT_CAPABILITIES)

    if selected_capabilities:
        capability_lines = "\n".join(
            f"- {name}: {AGENT_CAPABILITIES[name]}" for name in selected_capabilities
        )
    else:
        capability_lines = "- (No specific capabilities highlighted; assume a capable frontier coding agent.)"

    cert_lines = "\n".join(f"- {dim}: {desc}" for dim, desc in CERT_DIMENSIONS.items())
    detection_lines = "\n".join(f"- {name}: {desc}" for name, desc in DETECTION_STRATEGIES.items())
    controls_lines = "\n".join(
        f"- {function}: " + " ".join(items) for function, items in CONTROLS_FRAMEWORK.items()
    )

    seed_parts = []
    if scenario_seed and scenario_seed.strip():
        seed_parts.append("**Scenario seed**\n" + scenario_seed.strip())
    if required_decisions:
        seed_parts.append(
            "**Required decision points** — the Discussion Questions section must force "
            "explicit decisions on each of the following:\n"
            + "\n".join(f"- {decision}" for decision in required_decisions)
        )
    seed_block = "\n" + "\n\n".join(seed_parts) + "\n" if seed_parts else ""

    user_content = AI_INSIDER_HUMAN_TEMPLATE.format(
        industry=industry,
        company_size=company_size,
        cert_lines=cert_lines,
        archetype_name=archetype_name,
        archetype_description=archetype["description"],
        archetype_access=archetype["access"],
        archetype_detection=archetype["detection"],
        archetype_threats=archetype["primary_threats"],
        archetype_control=archetype["critical_control"],
        capability_lines=capability_lines,
        threat_context=threat_context,
        seed_block=seed_block,
        detection_lines=detection_lines,
        controls_lines=controls_lines,
        definitions=DEFINITIONS_INSTRUCTION,
    )

    return [
        {"role": "system", "content": AI_INSIDER_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
