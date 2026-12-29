"""AttackGen MCP server — expose scenario generation to agentic workflows.

Two tiers of tools, one MCP server:

* **Tier A — data tools** (no LLM call, no API key). They surface AttackGen's
  MITRE data: threat groups / ATLAS case studies, a resolved kill chain, the
  purple-team Detection & Response join, an ATT&CK Navigator layer, and the AI
  insider-threat option catalogue. Each returns structured data and — where
  useful — a ready-to-run ``messages`` prompt, so a *client's* model can generate
  the scenario with no key on the server side. These are safe to host over HTTP.

* **Tier B — generate tools** (bring-your-own-key). They call an LLM
  server-side via ``core.llm.call_llm`` and return a finished Markdown scenario.
  The provider/model/key are passed as tool arguments; when ``api_key`` is
  omitted, LiteLLM falls back to the provider's env var (``OPENAI_API_KEY`` etc.)
  — i.e. the *caller's own* key. For Custom, omitted ``model``/``api_key``/
  ``api_base`` fall back to ``CUSTOM_MODEL_NAME``/``CUSTOM_API_KEY``/
  ``CUSTOM_BASE_URL``, as in the Streamlit sidebar. Those variables can also
  come from the ``.env`` next to this file, which is loaded at import. Keep these
  on local stdio; do not expose them on a shared host, since they read
  credentials from the process environment and that ``.env``.

Run locally over stdio (default). Register in Claude Code with:
    claude mcp add attackgen -- python -m mcp_server

The heavy STIX bundles load lazily on first data-tool call (see
``core.attack_data``), so the stdio handshake is instant.
"""

from __future__ import annotations

import os
from collections.abc import Collection
from dataclasses import asdict
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from mcp.server.mcpserver import MCPServer

from core import attack_data as ad
from core.detections import defense_to_markdown, resolve_defense_report
from core.llm import call_llm
from core.matrices import MATRIX_NAMES
from core.models import PROVIDERS, get_models_for_provider, get_provider
from core.navigator import build_layer, dumps, normalise_technique_ids
from core.prompts import (
    build_ai_insider_messages,
    build_custom_messages,
    build_threat_group_messages,
)
from core.response import clean_model_response
from core.schemas import LLMConfig
from data import ai_insider_threats as aip

mcp = MCPServer("attackgen")

Matrix = Literal[MATRIX_NAMES]

# Read the .env next to this file, never one in the client's cwd. Variables
# already set (e.g. a client's `env` block) win.
load_dotenv(Path(__file__).with_name(".env"))

# Provider/model defaults for the zero-arg happy path on the generate tools.
_DEFAULT_PROVIDER = os.getenv("ATTACKGEN_PROVIDER", "OpenAI API")
_DEFAULT_MODEL = os.getenv("ATTACKGEN_MODEL", "")


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _make_config(
    *,
    provider: str,
    model: str,
    api_key: str | None,
    api_base: str | None,
    trace_name: str,
    trace_tags: tuple[str, ...],
) -> LLMConfig:
    """Build a validated LLMConfig for a generate tool.

    Each generate tool calls this first, so a bad provider or model fails
    before any MITRE data loads, and the resulting config is the one value the
    rest of the call uses. Validates the provider (and, except for Custom, the
    model) against the registry in ``core/models.py`` so a typo fails loudly
    instead of producing a confusing LiteLLM error. ``api_key=None`` leaves
    LiteLLM to read the provider's env var — the caller's own key. Custom is the
    exception: core.llm forces LiteLLM's OpenAI path for it, so the sidebar's
    fallbacks are applied here instead — ``CUSTOM_MODEL_NAME``,
    ``CUSTOM_API_KEY``, and ``CUSTOM_BASE_URL`` then the registry default.
    """
    provider_info = get_provider(provider)
    if provider_info is None:
        raise ValueError(f"Unknown provider '{provider}'. Valid: {sorted(PROVIDERS)}")
    if provider == "Custom":
        model = model or os.getenv("CUSTOM_MODEL_NAME", "")
        api_key = api_key or os.getenv("CUSTOM_API_KEY")
        api_base = api_base or os.getenv("CUSTOM_BASE_URL") or provider_info.default_api_base
    if not model:
        raise ValueError(
            "A model name is required (or set ATTACKGEN_MODEL, or CUSTOM_MODEL_NAME for Custom)."
        )
    if provider != "Custom":
        valid = {m.model_id for m in get_models_for_provider(provider)}
        if model not in valid:
            raise ValueError(
                f"Model '{model}' is not registered for {provider}. Valid: {sorted(valid)}"
            )
    return LLMConfig(
        provider=provider,
        model_name=model,
        api_key=api_key or None,
        api_base=api_base or None,
        trace_name=trace_name,
        trace_tags=trace_tags,
    )


def _generate(config: LLMConfig, messages: list[dict]) -> str:
    """Call the model and return the cleaned scenario (thinking stripped)."""
    raw = call_llm(config, messages)
    _thinking, cleaned = clean_model_response(raw)
    return cleaned


def _append_detection(scenario: str, matrix: Matrix, technique_ids: list[str]) -> str:
    """Append the Detection & Response section, when the matrix yields one."""
    report = resolve_defense_report(matrix, technique_ids)
    detection = defense_to_markdown(report) if report else None
    return f"{scenario}\n\n---\n\n{detection}" if detection else scenario


# ===========================================================================
# Tier A — data tools (no LLM, no API key)
# ===========================================================================


@mcp.tool()
def list_threat_groups(matrix: Matrix = "Enterprise") -> list[dict]:
    """List selectable threat actor groups (or ATLAS case studies).

    Returns ``[{"group", "url"}]`` for Enterprise/ICS threat groups, or the ATLAS
    case studies when ``matrix="ATLAS"``. Lists only groups with techniques in
    the requested matrix, the same ones the web app offers. Use a ``group``
    value from here with ``get_kill_chain`` or ``generate_threat_group_scenario``.
    """
    return [
        {"group": option["group"], "url": option["url"]}
        for option in ad.list_usable_scenario_options(matrix)
    ]


@mcp.tool()
def list_case_studies() -> list[dict]:
    """List MITRE ATLAS case studies with a short summary.

    Returns ``[{"group", "url", "summary", "case_study_type"}]``. The ``group``
    field is the case study name to pass to the ATLAS scenario tools.
    """
    return list(ad.list_case_studies())


@mcp.tool()
def get_kill_chain(
    matrix: Matrix,
    group: str,
    seed: int | None = None,
    industry: str | None = None,
    company_size: str | None = None,
) -> dict:
    """Resolve a threat group / case study to its kill chain (no LLM call).

    For Enterprise/ICS one technique is sampled per kill-chain phase (pass
    ``seed`` for a deterministic draw); ATLAS uses the case study's full
    documented procedure. Returns ``matrix``, ``group_alias``, ``techniques``
    (the set the scenario is built from), ``all_techniques`` (for Enterprise/ICS
    every technique the group uses, one row per technique and phase, so a
    multi-tactic technique appears once under each of its phases; for ATLAS the
    same list as ``techniques``, which can repeat a step), ``kill_chain_string``
    and ``messages``.
    ``messages`` is a ready-to-run prompt a client model can generate the
    scenario from when both ``industry`` and ``company_size`` are given, and
    ``None`` otherwise. Raises ``ValueError`` when the group is unknown or has no
    techniques in the matrix.
    """
    kc = _resolve_usable_kill_chain(matrix, group, seed)
    result = asdict(kc)
    if industry and company_size:
        result["messages"] = build_threat_group_messages(
            matrix=matrix,
            selected_group_alias=group,
            kill_chain_string=kc.kill_chain_string,
            industry=industry,
            company_size=company_size,
        )
    else:
        result["messages"] = None
    return result


def _resolve_usable_kill_chain(matrix: Matrix, group: str, seed: int | None) -> ad.KillChain:
    """Resolve a kill chain, raising ``ValueError`` when it has no techniques.

    An unknown group and a group with no techniques both resolve to an empty
    chain, so this is the one check that tells the client either way.
    """
    kc = ad.resolve_kill_chain(matrix, group, seed=seed)
    if not kc.techniques:
        raise ValueError(f"No techniques found for '{group}' in the {matrix} matrix.")
    return kc


def _known_technique_ids(matrix: Matrix, techniques: list[str]) -> list[str]:
    """Normalise techniques to bare IDs and require each one to be in the bundle.

    Accepts bare IDs or ``"Name (ID)"`` labels. Raises ``ValueError`` naming
    every ID the matrix's bundle does not contain, rather than letting the
    scenario, layer and detection report disagree about which techniques they
    cover.
    """
    ids = normalise_technique_ids(techniques)
    unknown = ad.unknown_technique_ids(matrix, ids)
    if unknown:
        raise ValueError(
            f"Unknown {matrix} technique ID(s) {unknown}. "
            "Check for typos, or whether they belong to a different matrix."
        )
    return ids


@mcp.tool()
def get_detection_report(matrix: Matrix, technique_ids: list[str]) -> dict:
    """Get the purple-team Detection & Response join for a set of techniques.

    Joins the techniques to MITRE's detection strategies/analytics (Enterprise/
    ICS, ATT&CK v18+) and mitigations — no LLM call. ``technique_ids`` may be bare
    IDs (``"T1059"``, ``"AML.T0051"``) or ``"Name (ID)"`` labels. Returns
    ``{"matrix", "markdown"}``. For ATLAS, ``markdown`` lists mitigations only,
    because ATLAS publishes no detection strategies. ``markdown`` is ``None``
    only when ``technique_ids`` is empty. Raises ``ValueError`` for an ID the
    matrix's bundle does not contain.
    """
    ids = _known_technique_ids(matrix, technique_ids)
    report = resolve_defense_report(matrix, ids)
    return {"matrix": matrix, "markdown": defense_to_markdown(report) if report else None}


@mcp.tool()
def get_navigator_layer(
    matrix: Matrix,
    technique_ids: list[str],
    name: str = "AttackGen scenario",
    description: str = "",
) -> dict:
    """Build an ATT&CK/ATLAS Navigator layer JSON for a set of techniques.

    ``technique_ids`` may be bare IDs or ``"Name (ID)"`` labels. Returns
    ``{"layer_json"}`` (a JSON string ready to upload to the Navigator), or
    ``layer_json=None`` for a matrix with no Navigator domain. Raises
    ``ValueError`` for an ID the matrix's bundle does not contain.
    """
    ids = _known_technique_ids(matrix, technique_ids)
    layer = build_layer(
        name=name,
        matrix=matrix,
        techniques=[(tid, None) for tid in ids],
        description=description,
    )
    return {"layer_json": dumps(layer) if layer else None}


@mcp.tool()
def list_ai_insider_options() -> dict:
    """List the option catalogue for AI insider-threat scenarios.

    Returns the valid values to pass to ``get_ai_insider_prompt`` /
    ``generate_ai_insider_scenario``: ``archetypes``, ``threat_categories``,
    ``stride`` threats, agent ``capabilities`` and quick-start ``templates``.

    Each entry in ``templates`` carries its ``name`` plus the selections it
    applies (``archetype``, ``categories``, ``stride``), its narrative ``brief``
    (an empty string when it has none) and the ``required_decisions`` its
    Discussion Questions must force, so a template can be chosen on merit and
    passed straight to ``template=``.
    """
    return {
        "archetypes": list(aip.DEPLOYMENT_ARCHETYPES.keys()),
        "threat_categories": list(aip.THREAT_CATEGORIES.keys()),
        "stride": aip.stride_options(),
        "capabilities": list(aip.AGENT_CAPABILITIES.keys()),
        "templates": [
            {"name": name, **aip.resolve_template(name)}
            for name in aip.AI_INSIDER_TEMPLATES
        ],
    }


def _stride_codes(values: list[str]) -> list[str]:
    """Normalise STRIDE selections to bare codes (``"S1"``).

    ``list_ai_insider_options`` advertises display labels (``"S1 — Credential ..."``)
    while templates carry codes, and the prompt builder only understands codes, so
    accept either form here. A value must match a code or an advertised label
    exactly — a known code followed by the wrong name is rejected, not read as
    that code. Raises ``ValueError`` for anything else, rather than letting the
    builder drop it silently. A threat named twice (as a code and as its label)
    is kept once, in first-seen order.
    """
    by_value = {code: code for code in aip.STRIDE_THREATS}
    by_value.update({option: aip.stride_code_from_option(option) for option in aip.stride_options()})
    unknown = [value for value in values if value not in by_value]
    if unknown:
        valid = ", ".join(aip.stride_options())
        raise ValueError(f"Unknown STRIDE threat {unknown}. Valid values: {valid}.")
    return list(dict.fromkeys(by_value[value] for value in values))


def _reject_unknown(kind: str, values: list[str], valid: Collection[str]) -> None:
    """Raise ``ValueError`` when any of ``values`` is not in ``valid``.

    The message names the unknown values and lists the valid ones, rather than
    letting the builder drop an unknown name silently or fail on it with a bare
    ``KeyError``.
    """
    unknown = [value for value in values if value not in valid]
    if unknown:
        raise ValueError(f"Unknown {kind} {unknown}. Valid values: {', '.join(valid)}.")


def _resolve_ai_insider_inputs(
    *,
    template: str | None,
    archetype: str,
    categories: list[str] | None,
    stride: list[str] | None,
    capabilities: list[str] | None,
    industry: str,
    company_size: str,
    scenario_seed: str | None,
) -> dict:
    """Merge a template's payload with explicit arguments into builder kwargs.

    A template fills gaps; any explicitly-supplied value wins over it. Raises
    ``ValueError`` when neither a template nor an archetype is given, or when
    the organisation context is missing — ``template`` gives those arguments
    defaults, so they are no longer required by the tool schema. Also raises
    for an unknown archetype, category, STRIDE threat or capability, and when
    the merged selection has no category and no STRIDE threat.

    No template supplies ``capabilities``, so it passes through unresolved
    (``None`` when the caller omits it too) — ``build_ai_insider_messages``
    is the one place that turns "not specified" into the full capability set,
    shared with page 3's multiselect default. Category-to-STRIDE derivation
    for a category-only selection lives there too.
    """
    preset = aip.resolve_template(template) if template else {}
    resolved_archetype = archetype or preset.get("archetype", "")
    if not resolved_archetype:
        raise ValueError("Supply either 'template' or 'archetype'.")
    _reject_unknown("deployment archetype", [resolved_archetype], aip.DEPLOYMENT_ARCHETYPES)
    if capabilities is not None:
        _reject_unknown("capability", capabilities, aip.AGENT_CAPABILITIES)
    if not industry or not company_size:
        raise ValueError("Both 'industry' and 'company_size' are required.")
    selected_categories = categories or preset.get("categories", [])
    _reject_unknown("threat category", selected_categories, aip.THREAT_CATEGORIES)
    selected_stride = _stride_codes(stride or preset.get("stride", []))
    blockers = aip.selection_blockers(selected_categories, selected_stride)
    if blockers:
        raise ValueError(blockers[0])
    seed = scenario_seed if scenario_seed is not None else preset.get("brief", "")
    return {
        "archetype_name": resolved_archetype,
        "selected_categories": selected_categories,
        "selected_stride": selected_stride,
        "selected_capabilities": capabilities,
        "industry": industry,
        "company_size": company_size,
        "scenario_seed": seed,
        "required_decisions": preset.get("required_decisions", []),
    }


@mcp.tool()
def get_ai_insider_prompt(
    archetype: str = "",
    categories: list[str] | None = None,
    stride: list[str] | None = None,
    capabilities: list[str] | None = None,
    industry: str = "",
    company_size: str = "",
    template: str | None = None,
    scenario_seed: str | None = None,
) -> dict:
    """Build the AI insider-threat prompt (no LLM call).

    Returns ``{"messages"}`` — a ready-to-run [system, user] prompt a client model
    can generate from. Use ``list_ai_insider_options`` for valid argument values.

    Pass ``template`` to apply a quick-start preset's archetype, categories,
    STRIDE threats and narrative brief; any argument you also supply explicitly
    overrides the template's value. ``scenario_seed`` is free-text framing that
    replaces the template's brief. Supply either ``template`` or ``archetype``.

    ``capabilities`` defaults to the full set (no template supplies it); pass
    ``[]`` to leave the agent's capabilities unspecified.

    Raises ``ValueError`` listing the valid values for an unknown archetype,
    category, STRIDE threat or capability, and when the resolved selection has
    no category and no STRIDE threat (page 3 blocks the same state).
    """
    messages = build_ai_insider_messages(
        **_resolve_ai_insider_inputs(
            template=template, archetype=archetype, categories=categories,
            stride=stride, capabilities=capabilities, industry=industry,
            company_size=company_size, scenario_seed=scenario_seed,
        )
    )
    return {"messages": messages}


# ===========================================================================
# Tier B — generate tools (bring-your-own-key; local stdio only)
# ===========================================================================


@mcp.tool()
def generate_threat_group_scenario(
    matrix: Matrix,
    group: str,
    industry: str,
    company_size: str,
    provider: str = _DEFAULT_PROVIDER,
    model: str = _DEFAULT_MODEL,
    api_key: str | None = None,
    api_base: str | None = None,
    ai_uplift: bool = False,
    seed: int | None = None,
    include_detection: bool = False,
) -> str:
    """Generate a full incident-response scenario for a threat group / case study.

    Resolves the kill chain, calls the model (BYO-key), and returns finished
    Markdown. ``api_key`` omitted → the provider's env var is used. ``ai_uplift``
    adds the AI-enhanced-adversary framing; ``include_detection`` appends the
    purple-team Detection & Response section.
    """
    config = _make_config(
        provider=provider, model=model, api_key=api_key, api_base=api_base,
        trace_name="Threat Group Scenario (MCP)", trace_tags=("threat_group_scenario", "mcp"),
    )
    kc = _resolve_usable_kill_chain(matrix, group, seed)
    messages = build_threat_group_messages(
        matrix=matrix,
        selected_group_alias=group,
        kill_chain_string=kc.kill_chain_string,
        industry=industry,
        company_size=company_size,
        ai_uplift=ai_uplift,
    )
    scenario = _generate(config, messages)
    return _append_detection(scenario, matrix, kc.technique_ids) if include_detection else scenario


@mcp.tool()
def generate_custom_scenario(
    matrix: Matrix,
    techniques: list[str],
    industry: str,
    company_size: str,
    provider: str = _DEFAULT_PROVIDER,
    model: str = _DEFAULT_MODEL,
    api_key: str | None = None,
    api_base: str | None = None,
    template_info: str = "",
    ai_uplift: bool = False,
    include_detection: bool = False,
) -> str:
    """Generate a custom scenario from a chosen set of ATT&CK / ATLAS techniques.

    ``techniques`` may be bare IDs or ``"Name (ID)"`` labels. Calls the model
    (BYO-key) and returns finished Markdown. ``include_detection`` appends the
    purple-team Detection & Response section. Raises ``ValueError`` for an ID
    the matrix's bundle does not contain, before any model call.
    """
    config = _make_config(
        provider=provider, model=model, api_key=api_key, api_base=api_base,
        trace_name="Custom Scenario (MCP)", trace_tags=("custom_scenario", "mcp"),
    )
    if not techniques:
        raise ValueError("At least one technique is required.")
    ids = _known_technique_ids(matrix, techniques)
    selected_techniques_string = "\n".join(techniques)
    messages = build_custom_messages(
        matrix=matrix,
        selected_techniques_string=selected_techniques_string,
        template_info=template_info,
        industry=industry,
        company_size=company_size,
        ai_uplift=ai_uplift,
    )
    scenario = _generate(config, messages)
    return _append_detection(scenario, matrix, ids) if include_detection else scenario


@mcp.tool()
def generate_ai_insider_scenario(
    archetype: str = "",
    categories: list[str] | None = None,
    stride: list[str] | None = None,
    capabilities: list[str] | None = None,
    industry: str = "",
    company_size: str = "",
    provider: str = _DEFAULT_PROVIDER,
    model: str = _DEFAULT_MODEL,
    api_key: str | None = None,
    api_base: str | None = None,
    template: str | None = None,
    scenario_seed: str | None = None,
) -> str:
    """Generate an AI insider-threat tabletop scenario (BYO-key).

    Models a frontier AI agent deployed inside the organisation acting as an
    insider threat. Use ``list_ai_insider_options`` for valid argument values.
    Returns finished Markdown.

    Pass ``template`` to apply a quick-start preset's archetype, categories,
    STRIDE threats and narrative brief; any argument you also supply explicitly
    overrides the template's value. ``scenario_seed`` is free-text framing that
    replaces the template's brief. Supply either ``template`` or ``archetype``.

    ``capabilities`` defaults to the full set (no template supplies it); pass
    ``[]`` to leave the agent's capabilities unspecified.

    Raises ``ValueError`` listing the valid values for an unknown archetype,
    category, STRIDE threat or capability, and when the resolved selection has
    no category and no STRIDE threat (page 3 blocks the same state).
    """
    config = _make_config(
        provider=provider, model=model, api_key=api_key, api_base=api_base,
        trace_name="AI Insider Threat Scenario (MCP)", trace_tags=("ai_insider_scenario", "mcp"),
    )
    messages = build_ai_insider_messages(
        **_resolve_ai_insider_inputs(
            template=template, archetype=archetype, categories=categories,
            stride=stride, capabilities=capabilities, industry=industry,
            company_size=company_size, scenario_seed=scenario_seed,
        )
    )
    return _generate(config, messages)


def main() -> None:
    """Entry point — run the MCP server over stdio."""
    mcp.run()


if __name__ == "__main__":
    main()
