"""Tests for `mcp_server` — tool registration, data tools, and generate tools.

Generate tools are exercised with the shared `mock_litellm_completion` fixture
and a monkeypatched kill-chain resolver, so no network or 53 MB bundle is
touched. LangSmith is forced off so `call_llm` takes the direct path.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import core.llm as llm_module
import mcp_server as s
from core.attack_data import KillChain
from core.prompts import DEFINITIONS_INSTRUCTION, build_ai_insider_messages
from data.ai_insider_threats import (
    AGENT_CAPABILITIES,
    DEPLOYMENT_ARCHETYPES,
    THREAT_CATEGORIES,
    resolve_template,
)
from tests.test_detections import FakeMitreData

EVAL_ESCAPE = "Evaluation Environment Escape"


@pytest.fixture
def no_langsmith(monkeypatch):
    monkeypatch.setattr(llm_module, "_get_langsmith_client", lambda: None)


@pytest.fixture
def canned_kill_chain(monkeypatch):
    """Replace the resolvers so generate tools don't load real data."""
    kc = KillChain(
        matrix="Enterprise",
        group_alias="APT29",
        techniques=[
            {"Technique Name": "Phishing", "ATT&CK ID": "T1566", "Phase Name": "Initial Access"}
        ],
        kill_chain_string="Initial Access: Phishing (T1566)",
        all_techniques=[
            {"Technique Name": "Phishing", "ATT&CK ID": "T1566", "Phase Name": "Initial Access"}
        ],
    )
    monkeypatch.setattr(s.ad, "resolve_threat_group_kill_chain", lambda *a, **k: kc)
    monkeypatch.setattr(s.ad, "resolve_case_study_kill_chain", lambda *a, **k: kc)
    return kc


class KnownTechniques:
    """Bundle stand-in for technique-ID validation: knows a fixed set of IDs."""

    def __init__(self, ids):
        self._ids = set(ids)

    def get_object_by_attack_id(self, external_id, obj_type):
        return SimpleNamespace(id=external_id) if external_id in self._ids else None

    def get_technique_by_id(self, external_id):
        return {"id": external_id} if external_id in self._ids else None


@pytest.fixture
def known_techniques(monkeypatch):
    """Validate technique IDs against a fixed set so no real bundle loads."""
    bundle = KnownTechniques({"T1059", "T1566", "AML.T0051"})
    monkeypatch.setattr(s.ad, "mitre_data_for_matrix", lambda matrix: bundle)
    monkeypatch.setattr(s.ad, "atlas_data", lambda: bundle)
    return bundle


EXPECTED_TOOLS = {
    "list_threat_groups", "list_case_studies", "get_kill_chain", "get_detection_report",
    "get_navigator_layer", "list_ai_insider_options", "get_ai_insider_prompt",
    "generate_threat_group_scenario", "generate_custom_scenario", "generate_ai_insider_scenario",
}


def test_all_tools_registered_with_schemas():
    tools = asyncio.run(s.mcp.list_tools())
    names = {t.name for t in tools}
    assert EXPECTED_TOOLS <= names
    for tool in tools:
        # snake_case since mcp 2.0; this was `inputSchema` on 1.x.
        assert tool.input_schema and tool.input_schema.get("type") == "object"


@pytest.mark.parametrize("matrix", ["Enterprise", "ICS", "ATLAS"])
def test_list_threat_groups_offers_exactly_page_one_options(matrix):
    # Over the shipped data, so a group page 1 hides (no techniques in this
    # matrix) is not offered to an MCP client either.
    listed = s.list_threat_groups(matrix)
    options = s.ad.list_usable_scenario_options(matrix)
    assert listed == [{"group": o["group"], "url": o["url"]} for o in options]


class TestDataTools:
    def test_get_navigator_layer_enterprise(self, known_techniques):
        out = s.get_navigator_layer("Enterprise", ["T1059", "Phishing (T1566)"])
        assert out["layer_json"] is not None
        layer = json.loads(out["layer_json"])
        assert layer["domain"] == "enterprise-attack"

    def test_get_detection_report_uses_injected_data(self, monkeypatch):
        monkeypatch.setattr(s.ad, "mitre_data_for_matrix", lambda matrix: FakeMitreData())
        out = s.get_detection_report("Enterprise", ["T1059"])
        assert out["matrix"] == "Enterprise"
        assert out["markdown"] and "Analytic 1428" in out["markdown"]

    def test_get_detection_report_rejects_unknown_ids(self, known_techniques):
        with pytest.raises(ValueError, match="T9999"):
            s.get_detection_report("Enterprise", ["T1059", "T9999"])

    def test_get_navigator_layer_rejects_unknown_ids(self, known_techniques):
        with pytest.raises(ValueError, match="T9999"):
            s.get_navigator_layer("Enterprise", ["T1059", "Made Up (T9999)"])

    def test_wrong_matrix_id_is_rejected(self, monkeypatch):
        # ATLAS knows AML.T0051 but not the ATT&CK ID T1059.
        monkeypatch.setattr(s.ad, "atlas_data", lambda: KnownTechniques({"AML.T0051"}))
        with pytest.raises(ValueError, match=r"Unknown ATLAS technique ID\(s\) \['T1059'\]"):
            s.get_navigator_layer("ATLAS", ["AML.T0051", "T1059"])

    def test_list_ai_insider_options_keys(self):
        opts = s.list_ai_insider_options()
        assert set(opts) == {"archetypes", "threat_categories", "stride", "capabilities", "templates"}
        assert opts["archetypes"]

    def test_list_ai_insider_options_templates_carry_payload(self):
        """Template entries are self-describing, so a client model can choose
        one without guessing from the name alone."""
        templates = {t["name"]: t for t in s.list_ai_insider_options()["templates"]}
        preset = templates[EVAL_ESCAPE]
        assert preset["archetype"] in DEPLOYMENT_ARCHETYPES
        assert set(preset["stride"]) == {"S5", "R4", "I5", "E5"}
        assert preset["brief"]

    def test_get_kill_chain_embeds_prompt_when_org_supplied(self, canned_kill_chain):
        out = s.get_kill_chain("Enterprise", "APT29", industry="Finance", company_size="Large")
        assert out["kill_chain_string"] == "Initial Access: Phishing (T1566)"
        assert out["messages"] is not None and out["messages"][0]["role"] == "system"

    def test_get_kill_chain_no_prompt_without_org(self, canned_kill_chain):
        out = s.get_kill_chain("Enterprise", "APT29")
        assert out["messages"] is None

    def test_get_kill_chain_returns_the_described_keys(self, canned_kill_chain):
        out = s.get_kill_chain("Enterprise", "APT29")
        assert set(out) == {
            "matrix", "group_alias", "techniques", "all_techniques", "kill_chain_string", "messages",
        }

    @pytest.mark.parametrize("matrix", ["Enterprise", "ATLAS"])
    def test_get_kill_chain_rejects_an_empty_chain(self, monkeypatch, matrix):
        """An unknown or technique-less group raises, as the generate tool
        does, instead of returning empty lists a client cannot tell apart from
        a missing industry or size."""
        empty = KillChain(matrix, "Nobody", [], "", [])
        monkeypatch.setattr(s.ad, "resolve_threat_group_kill_chain", lambda *a, **k: empty)
        monkeypatch.setattr(s.ad, "resolve_case_study_kill_chain", lambda *a, **k: empty)
        with pytest.raises(ValueError, match="No techniques found for 'Nobody'"):
            s.get_kill_chain(matrix, "Nobody", industry="Finance", company_size="Large")

    def test_get_ai_insider_prompt_builds_messages(self):
        archetype = next(iter(DEPLOYMENT_ARCHETYPES))
        out = s.get_ai_insider_prompt(
            archetype, categories=[], stride=["S1"], capabilities=[],
            industry="Healthcare", company_size="Large",
        )
        msgs = out["messages"]
        assert msgs[0]["role"] == "system"
        assert archetype in msgs[1]["content"]

    def test_get_ai_insider_prompt_from_template(self):
        """End-to-end: naming the preset alone must produce a prompt that
        demands containment, rotation, notification and evidence."""
        out = s.get_ai_insider_prompt(
            template=EVAL_ESCAPE, industry="Technology", company_size="Large",
        )
        user = out["messages"][1]["content"]
        assert "Human-as-Auditor (L4 — Critical Threat)" in user
        assert "**Scenario seed**" in user
        assert resolve_template(EVAL_ESCAPE)["brief"] in user
        for lead in ("Containment", "Identity rotation",
                     "Third-party notification", "Evidence preservation"):
            assert f"- {lead} — " in user
        # The preset's STRIDE threats made it into the threat scope.
        assert "E5 — Containment Boundary Assurance Failure" in user

    def test_explicit_args_override_the_template(self):
        archetype = "Human-as-Operator (L1 — Low Threat)"
        out = s.get_ai_insider_prompt(
            archetype=archetype, stride=["S1"], scenario_seed="My own framing.",
            template=EVAL_ESCAPE, industry="Technology", company_size="Large",
        )
        user = out["messages"][1]["content"]
        assert archetype in user
        assert "**Scenario seed**\nMy own framing." in user
        assert resolve_template(EVAL_ESCAPE)["brief"] not in user
        assert "S1 — Credential Harvesting" in user
        assert "E5 — Containment Boundary Assurance Failure" not in user
        # Categories weren't overridden, so the template's still apply.
        assert "Containment & Third-Party Impact" in user

    def test_advertised_stride_values_round_trip_into_the_prompt(self):
        """Every `stride` value `list_ai_insider_options` returns, passed back, must
        produce its threat in the prompt rather than being dropped."""
        archetype = next(iter(DEPLOYMENT_ARCHETYPES))
        for option in s.list_ai_insider_options()["stride"]:
            out = s.get_ai_insider_prompt(
                archetype, stride=[option], industry="Healthcare", company_size="Large",
            )
            assert option in out["messages"][1]["content"]

    def test_bare_stride_codes_are_still_accepted(self):
        archetype = next(iter(DEPLOYMENT_ARCHETYPES))
        out = s.get_ai_insider_prompt(
            archetype, stride=["S1"], industry="Healthcare", company_size="Large",
        )
        assert "S1 — Credential Harvesting" in out["messages"][1]["content"]

    def test_unknown_stride_value_raises(self):
        archetype = next(iter(DEPLOYMENT_ARCHETYPES))
        with pytest.raises(ValueError, match="Unknown STRIDE threat"):
            s.get_ai_insider_prompt(
                archetype, stride=["Z9 — Nope"], industry="Healthcare", company_size="Large",
            )

    def test_stride_label_with_the_wrong_name_raises(self):
        """A known code in front of a name that isn't its own is not that threat."""
        archetype = next(iter(DEPLOYMENT_ARCHETYPES))
        with pytest.raises(ValueError, match="Unknown STRIDE threat"):
            s.get_ai_insider_prompt(
                archetype, stride=["S1 — Not The Real Name"],
                industry="Healthcare", company_size="Large",
            )

    def test_stride_code_and_its_label_together_appear_once(self):
        archetype = next(iter(DEPLOYMENT_ARCHETYPES))
        label = s.list_ai_insider_options()["stride"][0]
        code = label.split(" — ", 1)[0]
        out = s.get_ai_insider_prompt(
            archetype, stride=[code, label], industry="Healthcare", company_size="Large",
        )
        assert out["messages"][1]["content"].count(f"- **{label}**") == 1

    def test_unknown_category_raises_listing_valid_ones(self):
        """A typo'd category alongside a valid one fails rather than being
        dropped, so the prompt never carries a partial scope."""
        archetype = next(iter(DEPLOYMENT_ARCHETYPES))
        valid = next(iter(THREAT_CATEGORIES))
        with pytest.raises(ValueError, match="Unknown threat category.*Bogus Category") as err:
            s.get_ai_insider_prompt(
                archetype, categories=["Bogus Category", valid],
                industry="Healthcare", company_size="Large",
            )
        assert valid in str(err.value)

    def test_unknown_archetype_raises_listing_valid_ones(self):
        valid = next(iter(DEPLOYMENT_ARCHETYPES))
        with pytest.raises(ValueError, match="Unknown deployment archetype.*Bogus") as err:
            s.get_ai_insider_prompt(
                "Bogus", stride=["S1"], industry="Healthcare", company_size="Large",
            )
        assert valid in str(err.value)

    def test_unknown_capability_raises_listing_valid_ones(self):
        archetype = next(iter(DEPLOYMENT_ARCHETYPES))
        valid = next(iter(AGENT_CAPABILITIES))
        with pytest.raises(ValueError, match="Unknown capability.*Bogus") as err:
            s.get_ai_insider_prompt(
                archetype, stride=["S1"], capabilities=[valid, "Bogus"],
                industry="Healthcare", company_size="Large",
            )
        assert valid in str(err.value)

    def test_empty_threat_scope_raises(self):
        """Page 3 blocks a scenario with no category and no STRIDE threat;
        the MCP tools hold the same rule rather than build an empty scope."""
        archetype = next(iter(DEPLOYMENT_ARCHETYPES))
        with pytest.raises(ValueError, match="threat category.*STRIDE threat"):
            s.get_ai_insider_prompt(
                archetype, categories=[], stride=[],
                industry="Healthcare", company_size="Large",
            )

    def test_every_template_alone_passes_the_scope_check(self):
        for template in s.list_ai_insider_options()["templates"]:
            out = s.get_ai_insider_prompt(
                template=template["name"], industry="Technology", company_size="Large",
            )
            assert out["messages"][1]["role"] == "user"

    def test_unknown_template_raises(self):
        with pytest.raises(ValueError, match="Unknown template"):
            s.get_ai_insider_prompt(template="Nope", industry="Tech", company_size="Large")

    def test_neither_template_nor_archetype_raises(self):
        with pytest.raises(ValueError, match="template.*archetype"):
            s.get_ai_insider_prompt(industry="Tech", company_size="Large")

    def test_missing_org_context_raises(self):
        """`template` gives industry/company_size defaults, so the schema no
        longer marks them required — a runtime guard keeps them mandatory."""
        with pytest.raises(ValueError, match="industry.*company_size"):
            s.get_ai_insider_prompt(template=EVAL_ESCAPE, industry="", company_size="Large")

    def test_omitted_capabilities_default_to_the_full_set(self):
        """No template supplies capabilities, so omitting the argument used to
        fall through to `[]` — which the builder answers with a generic line,
        handing MCP callers a weaker prompt than page 3 gives for the same
        template. The default now matches the page's multiselect."""
        out = s.get_ai_insider_prompt(
            template=EVAL_ESCAPE, industry="Technology", company_size="Large",
        )
        user = out["messages"][1]["content"]
        for capability in AGENT_CAPABILITIES:
            assert capability in user
        assert "No specific capabilities highlighted" not in user

    def test_explicit_empty_capabilities_still_opts_out(self):
        """`[]` is a deliberate choice, not an omission: it must keep the
        builder's unspecified-capabilities line rather than be back-filled."""
        out = s.get_ai_insider_prompt(
            template=EVAL_ESCAPE, capabilities=[],
            industry="Technology", company_size="Large",
        )
        assert "No specific capabilities highlighted" in out["messages"][1]["content"]

    def test_explicit_capabilities_win_over_the_default(self):
        one = next(iter(AGENT_CAPABILITIES))
        out = s.get_ai_insider_prompt(
            template=EVAL_ESCAPE, capabilities=[one],
            industry="Technology", company_size="Large",
        )
        user = out["messages"][1]["content"]
        assert one in user
        for other in list(AGENT_CAPABILITIES)[1:]:
            assert other not in user

    def test_category_only_selection_matches_the_streamlit_page(self):
        """Selecting categories with no explicit STRIDE threats used to
        silently drop the "Specific STRIDE threats in scope" block over MCP,
        because only page 3 derived STRIDE codes from categories itself. Both
        entry points now funnel through `build_ai_insider_messages`, so an MCP
        call must produce the same prompt as a direct call built the way the
        page builds it (raw selections, capabilities defaulted to the full
        set to match the page's multiselect default)."""
        archetype = next(iter(DEPLOYMENT_ARCHETYPES))
        category = next(iter(THREAT_CATEGORIES))

        mcp_messages = s.get_ai_insider_prompt(
            archetype, categories=[category],
            industry="Technology", company_size="Large",
        )["messages"]

        page_equivalent_messages = build_ai_insider_messages(
            archetype_name=archetype,
            selected_categories=[category],
            selected_stride=[],
            selected_capabilities=list(AGENT_CAPABILITIES),
            industry="Technology",
            company_size="Large",
        )

        assert mcp_messages == page_equivalent_messages
        assert "Specific STRIDE threats in scope" in mcp_messages[1]["content"]


class TestGenerateTools:
    def test_generate_threat_group_scenario(self, no_langsmith, canned_kill_chain, mock_litellm_completion):
        mock_litellm_completion.content = "# Scenario\n\nBody."
        out = s.generate_threat_group_scenario(
            "Enterprise", "APT29", "Finance", "Large",
            provider="Anthropic API", model="claude-sonnet-5", api_key="k",
        )
        assert out == "# Scenario\n\nBody."
        _args, kwargs = mock_litellm_completion.calls[0]
        assert kwargs["model"] == "anthropic/claude-sonnet-5"
        assert kwargs["api_key"] == "k"

    def test_generate_custom_scenario(self, no_langsmith, known_techniques, mock_litellm_completion):
        mock_litellm_completion.content = "custom scenario"
        out = s.generate_custom_scenario(
            "Enterprise", ["Phishing (T1566)", "T1059"], "Finance", "Large",
            provider="OpenAI API", model="gpt-5.5", api_key="k",
        )
        assert out == "custom scenario"
        _args, kwargs = mock_litellm_completion.calls[0]
        assert "T1566" in kwargs["messages"][1]["content"]

    def test_every_prompt_asks_for_definitions(
        self, no_langsmith, canned_kill_chain, known_techniques, mock_litellm_completion
    ):
        """The data and generate tools reach the Definitions instruction through
        the shared builders, so no tool can drift from the pages."""
        archetype = next(iter(DEPLOYMENT_ARCHETYPES))
        key = dict(provider="OpenAI API", model="gpt-5.5", api_key="k")
        s.generate_threat_group_scenario("Enterprise", "APT29", "Finance", "Large", **key)
        s.generate_custom_scenario("Enterprise", ["T1566"], "Finance", "Large", **key)
        s.generate_ai_insider_scenario(archetype, [], ["S1"], [], "Healthcare", "Large", **key)
        prompts = [kwargs["messages"][1]["content"] for _args, kwargs in mock_litellm_completion.calls]
        prompts.append(
            s.get_kill_chain("Enterprise", "APT29", industry="Finance", company_size="Large")[
                "messages"
            ][1]["content"]
        )
        prompts.append(
            s.get_ai_insider_prompt(
                archetype, categories=[], stride=["S1"], capabilities=[],
                industry="Healthcare", company_size="Large",
            )["messages"][1]["content"]
        )
        assert len(prompts) == 5
        assert all(DEFINITIONS_INSTRUCTION in prompt for prompt in prompts)

    def test_bad_provider_raises(self, canned_kill_chain):
        with pytest.raises(ValueError):
            s.generate_threat_group_scenario(
                "Enterprise", "APT29", "F", "L", provider="Bogus", model="x"
            )

    @pytest.mark.parametrize(
        "call",
        [
            lambda: s.generate_threat_group_scenario(
                "Enterprise", "APT29", "F", "L", provider="Bogus", model="x"
            ),
            lambda: s.generate_custom_scenario(
                "Enterprise", ["T1059"], "F", "L", provider="Bogus", model="x"
            ),
        ],
        ids=["threat_group", "custom"],
    )
    def test_bad_provider_raises_before_loading_mitre_data(self, monkeypatch, call):
        def fail(*_a, **_k):
            raise AssertionError("MITRE data loaded before the provider was checked")

        monkeypatch.setattr(s.ad, "resolve_threat_group_kill_chain", fail)
        monkeypatch.setattr(s.ad, "mitre_data_for_matrix", fail)
        with pytest.raises(ValueError, match="Unknown provider 'Bogus'"):
            call()

    def test_bad_model_raises(self, canned_kill_chain):
        with pytest.raises(ValueError):
            s.generate_threat_group_scenario(
                "Enterprise", "APT29", "F", "L", provider="Anthropic API", model="not-a-model"
            )

    def test_custom_provider_skips_model_validation(
        self, no_langsmith, known_techniques, mock_litellm_completion
    ):
        mock_litellm_completion.content = "ok"
        out = s.generate_custom_scenario(
            "Enterprise", ["T1059"], "F", "L",
            provider="Custom", model="my-local-model", api_base="http://127.0.0.1:1234/v1",
        )
        assert out == "ok"

    def test_custom_provider_falls_back_to_env(
        self, monkeypatch, no_langsmith, known_techniques, mock_litellm_completion
    ):
        monkeypatch.setenv("CUSTOM_MODEL_NAME", "env-model")
        monkeypatch.setenv("CUSTOM_API_KEY", "env-key")
        monkeypatch.setenv("CUSTOM_BASE_URL", "http://localhost:11434/v1")
        s.generate_custom_scenario("Enterprise", ["T1059"], "F", "L", provider="Custom", model="")
        _args, kwargs = mock_litellm_completion.calls[0]
        assert kwargs["model"] == "env-model"
        assert kwargs["api_key"] == "env-key"
        assert kwargs["api_base"] == "http://localhost:11434/v1"

    def test_custom_provider_arguments_beat_env(
        self, monkeypatch, no_langsmith, known_techniques, mock_litellm_completion
    ):
        monkeypatch.setenv("CUSTOM_MODEL_NAME", "env-model")
        monkeypatch.setenv("CUSTOM_API_KEY", "env-key")
        monkeypatch.setenv("CUSTOM_BASE_URL", "http://localhost:11434/v1")
        s.generate_custom_scenario(
            "Enterprise", ["T1059"], "F", "L", provider="Custom", model="arg-model",
            api_key="arg-key", api_base="http://example.test/v1",
        )
        _args, kwargs = mock_litellm_completion.calls[0]
        assert kwargs["model"] == "arg-model"
        assert kwargs["api_key"] == "arg-key"
        assert kwargs["api_base"] == "http://example.test/v1"

    def test_custom_provider_without_key_or_base(
        self, monkeypatch, no_langsmith, known_techniques, mock_litellm_completion
    ):
        # A blank CUSTOM_API_KEY= counts as no key.
        monkeypatch.setenv("CUSTOM_API_KEY", "")
        monkeypatch.delenv("CUSTOM_BASE_URL", raising=False)
        s.generate_custom_scenario(
            "Enterprise", ["T1059"], "F", "L", provider="Custom", model="m"
        )
        _args, kwargs = mock_litellm_completion.calls[0]
        assert kwargs["api_key"] == "not-required"
        assert kwargs["api_base"] == s.PROVIDERS["Custom"].default_api_base

    def test_missing_model_raises(self, canned_kill_chain):
        with pytest.raises(ValueError):
            s.generate_threat_group_scenario(
                "Enterprise", "APT29", "F", "L", provider="Anthropic API", model=""
            )

    def test_generate_ai_insider_scenario(self, no_langsmith, mock_litellm_completion):
        archetype = next(iter(DEPLOYMENT_ARCHETYPES))
        mock_litellm_completion.content = "# AI Insider Scenario"
        out = s.generate_ai_insider_scenario(
            archetype, [], ["S1"], [], "Healthcare", "Large",
            provider="Anthropic API", model="claude-sonnet-5", api_key="k",
        )
        assert out == "# AI Insider Scenario"
        _args, kwargs = mock_litellm_completion.calls[0]
        assert kwargs["model"] == "anthropic/claude-sonnet-5"
        # The chosen archetype made it into the built prompt.
        assert archetype in kwargs["messages"][1]["content"]

    def test_generate_ai_insider_scenario_from_template(
        self, no_langsmith, mock_litellm_completion
    ):
        mock_litellm_completion.content = "# Eval Escape"
        out = s.generate_ai_insider_scenario(
            template=EVAL_ESCAPE, industry="Technology", company_size="Large",
            provider="Anthropic API", model="claude-sonnet-5", api_key="k",
        )
        assert out == "# Eval Escape"
        _args, kwargs = mock_litellm_completion.calls[0]
        user = kwargs["messages"][1]["content"]
        assert "**Scenario seed**" in user
        assert "**Required decision points**" in user

    def test_generate_ai_insider_scenario_needs_template_or_archetype(self):
        with pytest.raises(ValueError, match="template.*archetype"):
            s.generate_ai_insider_scenario(
                industry="Technology", company_size="Large",
                provider="Anthropic API", model="claude-sonnet-5", api_key="k",
            )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"categories": ["Bogus Category"]},
            {"archetype": "Bogus", "stride": ["S1"]},
            {"stride": ["S1"], "capabilities": ["Bogus"]},
            {"categories": [], "stride": []},
        ],
        ids=["category", "archetype", "capability", "empty-scope"],
    )
    def test_ai_insider_scenario_rejects_bad_inputs_before_calling_the_model(
        self, no_langsmith, mock_litellm_completion, kwargs
    ):
        with pytest.raises(ValueError):
            s.generate_ai_insider_scenario(
                industry="Healthcare", company_size="Large",
                provider="Anthropic API", model="claude-sonnet-5", api_key="k",
                **{"archetype": next(iter(DEPLOYMENT_ARCHETYPES)), **kwargs},
            )
        assert mock_litellm_completion.calls == []

    def test_empty_kill_chain_raises(self, monkeypatch):
        """The guard fires before the model is ever called (no LLM mock needed)."""
        empty = KillChain("Enterprise", "APT29", [], "", [])
        monkeypatch.setattr(s.ad, "resolve_threat_group_kill_chain", lambda *a, **k: empty)
        with pytest.raises(ValueError):
            s.generate_threat_group_scenario(
                "Enterprise", "APT29", "Finance", "Large",
                provider="Anthropic API", model="claude-sonnet-5", api_key="k",
            )

    def test_empty_techniques_raises(self):
        with pytest.raises(ValueError):
            s.generate_custom_scenario(
                "Enterprise", [], "Finance", "Large",
                provider="Anthropic API", model="claude-sonnet-5", api_key="k",
            )

    def test_custom_scenario_rejects_unknown_ids_before_calling_the_model(
        self, no_langsmith, known_techniques, mock_litellm_completion
    ):
        with pytest.raises(ValueError, match="T9999"):
            s.generate_custom_scenario(
                "Enterprise", ["T1059", "T9999"], "Finance", "Large",
                provider="OpenAI API", model="gpt-5.5", api_key="k",
            )
        assert mock_litellm_completion.calls == []

    def test_threat_group_include_detection_appends_report(
        self, no_langsmith, mock_litellm_completion, monkeypatch
    ):
        # A T1059 kill chain so FakeMitreData resolves a detection join to append.
        kc = KillChain(
            matrix="Enterprise", group_alias="APT29",
            techniques=[{
                "Technique Name": "Command and Scripting Interpreter",
                "ATT&CK ID": "T1059", "Phase Name": "Execution",
            }],
            kill_chain_string="Execution: Command and Scripting Interpreter (T1059)",
            all_techniques=[],
        )
        monkeypatch.setattr(s.ad, "resolve_threat_group_kill_chain", lambda *a, **k: kc)
        monkeypatch.setattr(s.ad, "mitre_data_for_matrix", lambda matrix: FakeMitreData())
        mock_litellm_completion.content = "# Scenario body"
        out = s.generate_threat_group_scenario(
            "Enterprise", "APT29", "Finance", "Large",
            provider="Anthropic API", model="claude-sonnet-5", api_key="k",
            include_detection=True,
        )
        assert "# Scenario body" in out
        assert "\n\n---\n\n" in out  # detection section separator
        assert "Analytic 1428" in out  # the joined Detection & Response content

    def test_custom_include_detection_appends_report(
        self, no_langsmith, mock_litellm_completion, monkeypatch
    ):
        monkeypatch.setattr(s.ad, "mitre_data_for_matrix", lambda matrix: FakeMitreData())
        mock_litellm_completion.content = "custom body"
        out = s.generate_custom_scenario(
            "Enterprise", ["Command and Scripting Interpreter (T1059)"], "Finance", "Large",
            provider="OpenAI API", model="gpt-5.5", api_key="k",
            include_detection=True,
        )
        assert "custom body" in out
        assert "\n\n---\n\n" in out
        assert "Analytic 1428" in out


def test_dotenv_next_to_the_server_is_loaded_without_overriding_the_environment(tmp_path):
    """A clone's .env configures the MCP server, and a variable already set wins.

    Runs a copy of the server beside a temporary .env in a subprocess, so the
    import-time load sees a fresh environment and the developer's .env is never
    read. The subprocess runs from a separate directory, so an import-time
    load_dotenv() that searches the cwd (LiteLLM's, when LITELLM_MODE is DEV)
    cannot satisfy the test in place of the server's call."""
    repo = Path(s.__file__).parent
    server_dir, client_dir = tmp_path / "server", tmp_path / "client"
    server_dir.mkdir()
    client_dir.mkdir()
    shutil.copy(repo / "mcp_server.py", server_dir / "mcp_server.py")
    (server_dir / ".env").write_text(
        "ATTACKGEN_PROVIDER=Anthropic API\nATTACKGEN_MODEL=dotenv-model\n"
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"ATTACKGEN_PROVIDER", "ATTACKGEN_MODEL"}
    }
    env.update(
        ATTACKGEN_PROVIDER="Groq API",
        PYTHONPATH=os.pathsep.join([str(server_dir), str(repo)]),
    )
    probe = (
        "import json, mcp_server; "
        "print(json.dumps([mcp_server.__file__, "
        "mcp_server._DEFAULT_PROVIDER, mcp_server._DEFAULT_MODEL]))"
    )

    out = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=client_dir,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip().splitlines()[-1]

    server_file, provider, model = json.loads(out)
    assert Path(server_file).parent == server_dir
    assert provider == "Groq API"
    assert model == "dotenv-model"
