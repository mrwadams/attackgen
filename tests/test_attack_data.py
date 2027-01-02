"""Tests for `core.attack_data` — headless loaders + kill-chain resolution.

Enterprise/ICS resolution is exercised with a fake `MitreAttackData` covering the
four helpers used, so the 53 MB bundle is never loaded. ATLAS resolution runs
against the real bundled data. The tests pin the parity-critical behaviours:
phase names and order from the matrix's tactics, dedupe for display,
one-technique-per-phase sampling, the kill-chain string format, seed
determinism, and JSON-native output.
"""

from __future__ import annotations

import ast
import json
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

import core.attack_data as ad


class FakeMitreData:
    """Stand-in for `MitreAttackData` covering the four resolver helpers.

    Models a group with two phases. Phase display names and order come from the
    matrix's tactics, so "command-and-control" must read "Command and Control".
    The Initial Access phase has two distinct techniques so one-per-phase
    sampling has a real choice to make.
    """

    _TECHS = [
        ("attack-pattern--1", "Spearphishing Attachment", "T1566.001", "initial-access"),
        ("attack-pattern--2", "Drive-by Compromise", "T1189", "initial-access"),
        ("attack-pattern--3", "Web Protocols", "T1071.001", "command-and-control"),
    ]
    _TACTICS = [
        ("reconnaissance", "Reconnaissance"),
        ("initial-access", "Initial Access"),
        ("command-and-control", "Command and Control"),
    ]

    def get_tactics_by_matrix(self):
        return {
            "Fake ATT&CK": [
                {"x_mitre_shortname": short, "name": name} for short, name in self._TACTICS
            ]
        }

    def get_groups_by_alias(self, alias):
        if alias == "TESTGROUP":
            return [SimpleNamespace(id="intrusion-set--x")]
        return []

    def get_techniques_used_by_group(self, stix_id):
        return [
            {"object": {"id": sid, "name": name, "kill_chain_phases": [{"phase_name": phase}]}}
            for sid, name, _ext, phase in self._TECHS
        ]

    def get_attack_id(self, stix_id):
        return {sid: ext for sid, _n, ext, _p in self._TECHS}[stix_id]


class FakeTechniqueData:
    """Stand-in for `MitreAttackData` for list_technique_options.

    Shaped like the real bundle: a technique can carry a CAPEC reference with
    its own ``external_id``, which must not become a picker row, and a revoked
    technique is returned only when ``remove_revoked_deprecated`` is off.
    """

    _ACTIVE = [
        SimpleNamespace(
            id="attack-pattern--1",
            name="Spearphishing Attachment",
            external_references=[
                {"source_name": "mitre-attack", "external_id": "T1566.001"},
                {"source_name": "capec", "external_id": "CAPEC-163"},
            ],
        ),
        SimpleNamespace(
            id="attack-pattern--2",
            name="Drive-by Compromise",
            external_references=[
                {"source_name": "mitre-attack", "external_id": "T1189"},
            ],
        ),
    ]
    _REVOKED = SimpleNamespace(
        id="attack-pattern--3",
        name="Spearphishing Attachment",
        external_references=[{"source_name": "mitre-attack", "external_id": "T1193"}],
    )
    _IDS = {"attack-pattern--1": "T1566.001", "attack-pattern--2": "T1189", "attack-pattern--3": "T1193"}

    def get_techniques(self, remove_revoked_deprecated=False):
        if remove_revoked_deprecated:
            return list(self._ACTIVE)
        return [*self._ACTIVE, self._REVOKED]

    def get_attack_id(self, stix_id):
        return self._IDS[stix_id]


@pytest.fixture
def fake_enterprise(monkeypatch):
    monkeypatch.setattr(ad, "mitre_data_for_matrix", lambda matrix: FakeMitreData())
    return FakeMitreData()


class TestResolveThreatGroup:
    def test_unknown_group_returns_empty(self, fake_enterprise):
        kc = ad.resolve_threat_group_kill_chain("Enterprise", "NOPE")
        assert kc.techniques == [] and kc.all_techniques == [] and kc.kill_chain_string == ""

    def test_phase_names_from_tactics_and_one_per_phase(self, fake_enterprise):
        kc = ad.resolve_threat_group_kill_chain("Enterprise", "TESTGROUP", seed=0)
        phases = [t["Phase Name"] for t in kc.techniques]
        # One sampled technique per phase, named and ordered by the matrix's tactics.
        assert phases == ["Initial Access", "Command and Control"]
        # all_techniques holds the full deduped display set (3 techniques).
        assert len(kc.all_techniques) == 3

    def test_phases_follow_the_matrix_tactic_order(self, monkeypatch):
        fake = FakeMitreData()
        fake._TACTICS = [
            ("command-and-control", "Command and Control"),
            ("initial-access", "Initial Access"),
        ]
        monkeypatch.setattr(ad, "mitre_data_for_matrix", lambda matrix: fake)
        kc = ad.resolve_threat_group_kill_chain("Enterprise", "TESTGROUP", seed=0)
        assert [t["Phase Name"] for t in kc.techniques] == [
            "Command and Control",
            "Initial Access",
        ]
        assert kc.all_techniques[0]["Phase Name"] == "Command and Control"

    def test_phase_missing_from_the_matrix_raises(self, monkeypatch):
        fake = FakeMitreData()
        fake._TACTICS = [("initial-access", "Initial Access")]
        monkeypatch.setattr(ad, "mitre_data_for_matrix", lambda matrix: fake)
        with pytest.raises(ValueError, match=r"Web Protocols.*command-and-control"):
            ad.resolve_threat_group_kill_chain("Enterprise", "TESTGROUP", seed=0)

    def test_multi_tactic_technique_expands_across_all_phases(self, monkeypatch):
        class MultiTacticMitreData(FakeMitreData):
            _TACTICS = [
                ("initial-access", "Initial Access"),
                ("persistence", "Persistence"),
                ("defense-evasion", "Defense Evasion"),
            ]

            def get_techniques_used_by_group(self, stix_id):
                return [
                    {
                        "object": {
                            "id": "attack-pattern--valid-accounts",
                            "name": "Valid Accounts",
                            "kill_chain_phases": [
                                {"phase_name": "initial-access"},
                                {"phase_name": "persistence"},
                                {"phase_name": "defense-evasion"},
                            ],
                        }
                    }
                ]

            def get_attack_id(self, stix_id):
                return "T1078"

        monkeypatch.setattr(ad, "mitre_data_for_matrix", lambda matrix: MultiTacticMitreData())
        kc = ad.resolve_threat_group_kill_chain("Enterprise", "TESTGROUP", seed=0)

        expected = [
            {"Technique Name": "Valid Accounts", "ATT&CK ID": "T1078", "Phase Name": "Initial Access"},
            {"Technique Name": "Valid Accounts", "ATT&CK ID": "T1078", "Phase Name": "Persistence"},
            {"Technique Name": "Valid Accounts", "ATT&CK ID": "T1078", "Phase Name": "Defense Evasion"},
        ]
        assert kc.all_techniques == expected
        assert kc.techniques == expected

    @pytest.mark.parametrize("seed", range(20))
    def test_multi_tactic_technique_is_not_sampled_for_two_phases(self, monkeypatch, seed):
        # T1078 is Initial Access's only technique, so Persistence must take
        # T1543 rather than repeat T1078.
        class SharedTechniqueData(FakeMitreData):
            _TECHS = [
                ("attack-pattern--1", "Valid Accounts", "T1078", ["initial-access", "persistence"]),
                ("attack-pattern--2", "Create or Modify System Process", "T1543", ["persistence"]),
            ]
            _TACTICS = [("initial-access", "Initial Access"), ("persistence", "Persistence")]

            def get_techniques_used_by_group(self, stix_id):
                return [
                    {
                        "object": {
                            "id": sid,
                            "name": name,
                            "kill_chain_phases": [{"phase_name": p} for p in phases],
                        }
                    }
                    for sid, name, _ext, phases in self._TECHS
                ]

        monkeypatch.setattr(ad, "mitre_data_for_matrix", lambda matrix: SharedTechniqueData())
        kc = ad.resolve_threat_group_kill_chain("Enterprise", "TESTGROUP", seed=seed)

        assert [(t["Phase Name"], t["ATT&CK ID"]) for t in kc.techniques] == [
            ("Initial Access", "T1078"),
            ("Persistence", "T1543"),
        ]
        assert len(kc.all_techniques) == 3

    def test_later_invalid_phase_raises(self, monkeypatch):
        class BadLaterPhaseData(FakeMitreData):
            def get_techniques_used_by_group(self, stix_id):
                return [
                    {
                        "object": {
                            "id": "attack-pattern--1",
                            "name": "Valid Accounts",
                            "kill_chain_phases": [
                                {"phase_name": "initial-access"},
                                {"phase_name": "nonexistent-tactic"},
                            ],
                        }
                    }
                ]

        monkeypatch.setattr(ad, "mitre_data_for_matrix", lambda matrix: BadLaterPhaseData())
        with pytest.raises(ValueError, match=r"Valid Accounts.*nonexistent-tactic"):
            ad.resolve_threat_group_kill_chain("Enterprise", "TESTGROUP", seed=0)

    def test_empty_kill_chain_phases_skipped_gracefully(self, monkeypatch):
        class EmptyPhaseMitreData(FakeMitreData):
            def get_techniques_used_by_group(self, stix_id):
                return [
                    {
                        "object": {
                            "id": "attack-pattern--empty",
                            "name": "Phaseless Technique",
                            "kill_chain_phases": [],
                        }
                    },
                    {
                        "object": {
                            "id": "attack-pattern--missing",
                            "name": "Missing Phases Technique",
                        }
                    },
                    {
                        "object": {
                            "id": "attack-pattern--3",
                            "name": "Web Protocols",
                            "kill_chain_phases": [{"phase_name": "command-and-control"}],
                        }
                    },
                ]

        monkeypatch.setattr(ad, "mitre_data_for_matrix", lambda matrix: EmptyPhaseMitreData())
        kc = ad.resolve_threat_group_kill_chain("Enterprise", "TESTGROUP", seed=0)
        assert kc.all_techniques == [
            {"Technique Name": "Web Protocols", "ATT&CK ID": "T1071.001", "Phase Name": "Command and Control"}
        ]
        assert kc.techniques == kc.all_techniques

    def test_all_techniques_without_phases_returns_empty_kill_chain(self, monkeypatch):
        class OnlyEmptyPhaseData(FakeMitreData):
            def get_techniques_used_by_group(self, stix_id):
                return [
                    {
                        "object": {
                            "id": "attack-pattern--empty",
                            "name": "Phaseless Technique",
                            "kill_chain_phases": [],
                        }
                    }
                ]

        monkeypatch.setattr(ad, "mitre_data_for_matrix", lambda matrix: OnlyEmptyPhaseData())
        kc = ad.resolve_threat_group_kill_chain("Enterprise", "TESTGROUP", seed=0)
        assert kc.techniques == [] and kc.all_techniques == [] and kc.kill_chain_string == ""

    def test_kill_chain_string_format(self, fake_enterprise):
        kc = ad.resolve_threat_group_kill_chain("Enterprise", "TESTGROUP", seed=0)
        first = kc.kill_chain_string.splitlines()[0]
        # "Phase: Name (ID)"
        assert first.startswith("Initial Access: ")
        assert first.endswith(")") and "(" in first

    def test_seed_is_deterministic(self, fake_enterprise):
        a = ad.resolve_threat_group_kill_chain("Enterprise", "TESTGROUP", seed=7)
        b = ad.resolve_threat_group_kill_chain("Enterprise", "TESTGROUP", seed=7)
        assert a.kill_chain_string == b.kill_chain_string

    def test_output_is_json_native(self, fake_enterprise):
        kc = ad.resolve_threat_group_kill_chain("Enterprise", "TESTGROUP", seed=1)
        # Must not raise (no numpy / pandas Categorical leaking through).
        json.dumps(kc.techniques)
        json.dumps(kc.all_techniques)
        for t in kc.techniques:
            assert set(t) == {"Technique Name", "ATT&CK ID", "Phase Name"}
            assert all(isinstance(v, str) for v in t.values())


@pytest.mark.parametrize("seed", [0, 42])
def test_sampling_covers_every_phase_present(fake_enterprise, seed):
    kc = ad.resolve_threat_group_kill_chain("Enterprise", "TESTGROUP", seed=seed)
    # Two phases present in the fake -> exactly two sampled techniques.
    assert len(kc.techniques) == 2


class TestResolveCaseStudyAtlas:
    """ATLAS resolution against the real bundled data (deterministic, no sampling)."""

    def test_phase_order_follows_upstream_matrix(self):
        # The ATLAS 2026.12 matrix's tactic order.
        assert ad.PHASE_ORDER_ATLAS == [
            "Reconnaissance", "Resource Development", "AI Attack Adaptation",
            "Initial Access", "AI Model Access", "Execution", "Persistence",
            "Privilege Escalation", "Stealth", "Defense Impairment",
            "Credential Access", "Discovery", "Lateral Movement", "Collection",
            "Command and Control", "Exfiltration", "Impact",
        ]

    def test_phase_order_covers_every_bundled_tactic(self):
        # A tactic missing here falls outside the CategoricalDtype and its
        # steps lose their kill-chain position.
        names = {t["name"] for t in ad.atlas_data().tactics.values()}
        assert names - set(ad.PHASE_ORDER_ATLAS) == set()

    def test_known_case_study_resolves(self):
        studies = ad.list_case_studies()
        assert studies, "expected bundled ATLAS case studies"
        name = studies[0]["group"]
        kc = ad.resolve_case_study_kill_chain(name)
        assert kc.matrix == "ATLAS"
        assert kc.techniques, "case study should yield techniques"
        # No sampling: sampled set == full set for ATLAS.
        assert kc.techniques == kc.all_techniques
        json.dumps(kc.techniques)

    def test_unknown_case_study_returns_empty(self):
        kc = ad.resolve_case_study_kill_chain("no-such-case-study-xyz")
        assert kc.techniques == [] and kc.kill_chain_string == ""

    def test_case_study_preserves_procedure_order_within_each_phase(self):
        atlas = ad.atlas_data()
        case_studies = json.loads(
            (Path(ad._DATA_DIR) / "atlas-case-studies.json").read_text(encoding="utf-8")
        )
        phase_rank = {phase: idx for idx, phase in enumerate(ad.PHASE_ORDER_ATLAS)}
        checked = 0
        for study in case_studies:
            procedure = study.get("procedure", [])
            if not isinstance(procedure, list) or not procedure:
                continue
            raw = ad.get_techniques_from_case_study_procedure(procedure, atlas)
            if not raw:
                continue
            expected_ids = [
                t["ATT&CK ID"]
                for t in sorted(raw, key=lambda t: phase_rank[t["Phase Name"]])
            ]
            actual_ids = [
                t["ATT&CK ID"]
                for t in ad.resolve_case_study_kill_chain(study["group"]).techniques
            ]
            assert actual_ids == expected_ids, f"Reordered steps in {study['group']}"
            checked += 1
        assert checked > 0


class TestKillChainTechniqueIds:
    def test_technique_ids_derived_from_techniques(self):
        kc = ad.KillChain(
            matrix="Enterprise",
            group_alias="TESTGROUP",
            techniques=[
                {"Technique Name": "A", "ATT&CK ID": "T1001", "Phase Name": "Execution"},
                {"Technique Name": "B", "ATT&CK ID": "T1002", "Phase Name": "Persistence"},
            ],
            kill_chain_string="",
        )
        assert kc.technique_ids == ["T1001", "T1002"]

    def test_technique_ids_empty_for_empty_kill_chain(self):
        assert ad.KillChain("Enterprise", "NOPE", [], "", []).technique_ids == []


class TestResolveKillChain:
    """The one entry point callers outside `core` use to resolve a kill chain."""

    def test_dispatches_atlas_to_case_study_resolver(self):
        studies = ad.list_case_studies()
        name = studies[0]["group"]
        via_dispatcher = ad.resolve_kill_chain("ATLAS", name)
        via_direct = ad.resolve_case_study_kill_chain(name)
        assert via_dispatcher.techniques == via_direct.techniques
        assert via_dispatcher.matrix == "ATLAS"

    def test_dispatches_enterprise_to_threat_group_resolver(self, fake_enterprise):
        via_dispatcher = ad.resolve_kill_chain("Enterprise", "TESTGROUP", seed=0)
        via_direct = ad.resolve_threat_group_kill_chain("Enterprise", "TESTGROUP", seed=0)
        assert via_dispatcher.techniques == via_direct.techniques

    def test_dispatches_ics_to_threat_group_resolver(self, fake_enterprise):
        # fake_enterprise patches mitre_data_for_matrix for any matrix.
        via_dispatcher = ad.resolve_kill_chain("ICS", "TESTGROUP", seed=0)
        via_direct = ad.resolve_threat_group_kill_chain("ICS", "TESTGROUP", seed=0)
        assert via_dispatcher.techniques == via_direct.techniques

    def test_atlas_ignores_seed(self):
        studies = ad.list_case_studies()
        name = studies[0]["group"]
        # ATLAS has no sampling, so a seed makes no difference to the result.
        assert ad.resolve_kill_chain("ATLAS", name, seed=7).techniques == (
            ad.resolve_kill_chain("ATLAS", name).techniques
        )

    def test_unknown_matrix_raises(self, fake_enterprise):
        with pytest.raises(ValueError):
            ad.resolve_kill_chain("Mobile", "TESTGROUP")


class TestListings:
    def test_list_threat_groups_enterprise_shape(self):
        groups = ad.list_threat_groups("Enterprise")
        assert groups and set(groups[0]) == {"group", "url"}

    def test_unknown_matrix_raises(self):
        with pytest.raises(ValueError):
            ad.list_threat_groups("Mobile")


@pytest.mark.parametrize("matrix", ["Enterprise", "ICS"])
def test_every_shipped_threat_group_option_resolves(matrix):
    options = ad.list_usable_scenario_options(matrix)
    assert options, f"expected selectable {matrix} groups"

    enabled_names = {option["group"] for option in options}
    assert any(option["aliases"] for option in options)
    for option in options:
        assert set(option) == {"group", "url", "aliases", "label"}
        assert option["group"] in option["label"]
        assert all(alias in option["label"] for alias in option["aliases"])
        assert ad.resolve_threat_group_kill_chain(
            matrix, option["group"], seed=0
        ).techniques

    # The shipped mappings currently contain groups whose relationships belong
    # to another ATT&CK matrix. They must be filtered rather than selectable.
    for candidate in ad.list_threat_groups(matrix):
        if candidate["group"] not in enabled_names:
            assert not ad.resolve_threat_group_kill_chain(
                matrix, candidate["group"], seed=0
            ).techniques


@pytest.mark.parametrize("matrix", ["Enterprise", "ICS"])
def test_every_shipped_group_resolves_to_its_matrix_tactics(matrix):
    # Resolves every group in groups.json / groups_ics.json directly, not via
    # list_usable_scenario_options, which leaves out groups with no techniques.
    tactics = {
        tactic["name"]
        for tactic_list in ad.mitre_data_for_matrix(matrix).get_tactics_by_matrix().values()
        for tactic in tactic_list
    }
    with warnings.catch_warnings():
        # The pandas warning for a phase outside the categorical must not fire.
        warnings.simplefilter("error")
        for candidate in ad.list_threat_groups(matrix):
            kc = ad.resolve_threat_group_kill_chain(matrix, candidate["group"], seed=0)
            for row in kc.all_techniques + kc.techniques:
                assert row["Phase Name"] in tactics, (candidate["group"], row)
            # No phase is missing: every phase the group uses gets a sampled step.
            assert {t["Phase Name"] for t in kc.techniques} == {
                t["Phase Name"] for t in kc.all_techniques
            }, candidate["group"]


@pytest.mark.parametrize(
    ("matrix", "group", "phases"),
    [
        ("Enterprise", "APT29", {"Stealth", "Defense Impairment"}),
        ("ICS", "Sandworm Team", {"Inhibit Response Function"}),
    ],
)
def test_previously_dropped_phases_are_sampled(matrix, group, phases):
    kc = ad.resolve_threat_group_kill_chain(matrix, group, seed=0)
    assert phases <= {t["Phase Name"] for t in kc.techniques}


@pytest.fixture
def fake_candidates(monkeypatch):
    """Three Enterprise candidates whose kill chains raise, are empty, or resolve."""
    candidates = [
        {"group": "RAISES", "url": "https://example.com/raises"},
        {"group": "EMPTY", "url": "https://example.com/empty"},
        {"group": "OK", "url": "https://example.com/ok"},
    ]
    monkeypatch.setattr(ad, "list_threat_groups", lambda matrix: tuple(candidates))
    monkeypatch.setattr(
        ad,
        "mitre_data_for_matrix",
        lambda matrix: SimpleNamespace(get_groups_by_alias=lambda name: []),
    )

    def fake_resolve(matrix, name, seed=0):
        if name == "RAISES":
            raise ValueError("Technique T9999 has phase 'Nowhere', not one of the matrix's tactics.")
        if name == "EMPTY":
            return SimpleNamespace(techniques=[])
        return SimpleNamespace(techniques=[{"Technique Name": "Web Protocols"}])

    monkeypatch.setattr(ad, "resolve_threat_group_kill_chain", fake_resolve)
    ad.list_usable_scenario_options.cache_clear()
    yield candidates
    ad.list_usable_scenario_options.cache_clear()


def test_usable_options_exclude_empty_candidates(fake_candidates):
    """Pins the guarantee `pages/1_...py` relies on to treat these as unreachable."""
    fake_candidates[:] = [c for c in fake_candidates if c["group"] != "RAISES"]
    options = ad.list_usable_scenario_options("Enterprise")
    assert {option["group"] for option in options} == {"OK"}


def test_usable_options_let_a_resolver_error_propagate(fake_candidates):
    # A refresh that breaks phase mapping must fail loudly, not hide the group.
    with pytest.raises(ValueError, match="not one of the matrix's tactics"):
        ad.list_usable_scenario_options("Enterprise")


def test_natural_sort_key_orders_apt_numbers_numerically():
    # A plain string sort interleaves APT3 between APT29 and APT30; the natural
    # key must read the digit run as a number so APT3 precedes both.
    names = ["APT30", "APT3", "APT29", "APT1", "Lazarus Group", "apt28"]
    assert sorted(names, key=ad._natural_sort_key) == [
        "APT1",
        "APT3",
        "apt28",
        "APT29",
        "APT30",
        "Lazarus Group",
    ]


@pytest.mark.parametrize("matrix", ["Enterprise", "ICS"])
def test_scenario_options_are_natural_sorted(matrix):
    options = ad.list_usable_scenario_options(matrix)
    names = [option["group"] for option in options]
    assert names == sorted(names, key=ad._natural_sort_key)


def test_every_shipped_atlas_option_has_a_usable_procedure():
    options = ad.list_usable_scenario_options("ATLAS")
    assert options, "expected selectable ATLAS case studies"

    data_path = Path(__file__).parents[1] / "data" / "atlas-case-studies.json"
    studies = {study["group"]: study for study in json.loads(data_path.read_text())}
    enabled_names = {option["group"] for option in options}
    for option in options:
        assert option["aliases"] == ()
        assert studies[option["group"]]["procedure"]
        assert ad.resolve_case_study_kill_chain(option["group"]).techniques

    for name in studies.keys() - enabled_names:
        procedure = studies[name].get("procedure")
        assert not procedure or not ad.resolve_case_study_kill_chain(name).techniques


def test_threat_group_selector_has_no_implicit_selection_and_keeps_search_labels():
    page_path = (
        Path(__file__).parents[1] / "pages" / "1_🛡️_Threat_Group_Scenarios.py"
    )
    tree = ast.parse(page_path.read_text())
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "selectbox"
    ]
    assert len(calls) == 1
    keywords = {keyword.arg: keyword.value for keyword in calls[0].keywords}
    assert isinstance(keywords["index"], ast.Constant)
    assert keywords["index"].value is None
    # The formatted labels contain aliases and are what Streamlit searches.
    assert "format_func" in keywords


class TestMitreDataForMatrix:
    def test_rejects_atlas_and_unknown(self):
        # ATLAS has no MitreAttackData bundle; anything unknown is a caller error.
        # Both raise before any (53 MB) bundle load.
        with pytest.raises(ValueError):
            ad.mitre_data_for_matrix("ATLAS")
        with pytest.raises(ValueError):
            ad.mitre_data_for_matrix("Mobile")



class FakeLookupData:
    """Stand-in for `MitreAttackData.get_object_by_attack_id` over a fixed ID set."""

    _IDS = {"T1059", "T1059.001"}

    def get_object_by_attack_id(self, external_id, obj_type):
        return SimpleNamespace(id=external_id) if external_id in self._IDS else None


class TestUnknownTechniqueIds:
    def test_enterprise_returns_only_missing_ids(self, monkeypatch):
        monkeypatch.setattr(ad, "mitre_data_for_matrix", lambda matrix: FakeLookupData())
        ids = ["T1059", "T9999", "T1059.001", "T8888"]
        assert ad.unknown_technique_ids("Enterprise", ids) == ["T9999", "T8888"]

    def test_duplicates_reported_once_in_input_order(self, monkeypatch):
        monkeypatch.setattr(ad, "mitre_data_for_matrix", lambda matrix: FakeLookupData())
        ids = ["T8888", "T9999", "T8888"]
        assert ad.unknown_technique_ids("ICS", ids) == ["T8888", "T9999"]

    def test_atlas_against_real_bundle(self):
        # An ATT&CK ID passed to ATLAS is the wrong-matrix case.
        assert ad.unknown_technique_ids("ATLAS", ["AML.T0051", "T1059"]) == ["T1059"]

    def test_unknown_matrix_raises(self):
        with pytest.raises(ValueError):
            ad.unknown_technique_ids("Mobile", ["T1059"])


class TestListTechniqueOptions:
    def test_attack_branch_builds_display_names(self, monkeypatch):
        monkeypatch.setattr(ad, "mitre_data_for_matrix", lambda matrix: FakeTechniqueData())
        opts = ad.list_technique_options("Enterprise")
        # One row per active technique: the CAPEC reference and the revoked
        # technique are both left out.
        assert [o["Display Name"] for o in opts] == [
            "Spearphishing Attachment (T1566.001)",
            "Drive-by Compromise (T1189)",
        ]
        first = opts[0]
        assert set(first) == {"id", "Technique Name", "External ID", "Display Name"}
        assert first["External ID"] == "T1566.001"
        assert first["Display Name"] == "Spearphishing Attachment (T1566.001)"

    @pytest.mark.parametrize("matrix", ["Enterprise", "ICS", "ATLAS"])
    def test_offers_only_active_techniques_in_the_shipped_bundle(self, matrix):
        """The picker and the template guard share one notion of "active", and
        no label carries a missing ID or a non-ATT&CK reference."""
        opts = ad.list_technique_options(matrix)
        labels = [o["Display Name"] for o in opts]
        assert labels
        assert not [label for label in labels if label.endswith("(None)")]
        assert not set(labels) - ad.active_technique_labels(matrix)
        assert len({o["id"] for o in opts}) == len(opts)
        prefix = "AML.T" if matrix == "ATLAS" else "T"
        assert all(o["External ID"].startswith(prefix) for o in opts)

    def test_atlas_branch_against_real_bundle(self):
        opts = ad.list_technique_options("ATLAS")
        assert opts, "expected bundled ATLAS techniques"
        row = opts[0]
        assert set(row) == {"id", "Technique Name", "External ID", "Display Name"}
        assert row["Display Name"] == f"{row['Technique Name']} ({row['External ID']})"
