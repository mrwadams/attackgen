"""Tests for the ATLAS case-study refresh and the shipped ATLAS data.

The converter tests drive `scripts/generate_atlas_case_studies.py` from a small
in-memory v6 document. The shipped-data tests run against `data/` on purpose:
a refresh that leaves a case-study step pointing at a technique or tactic the
STIX bundle lacks must fail here, because `get_techniques_from_case_study_procedure`
drops such a step without a word.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import core.attack_data as ad
from scripts import generate_atlas_case_studies as gen

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _v6() -> dict:
    """A minimal ATLAS v6 document: one case study, steps listed out of order."""
    return {
        "format-version": "6.2.0",
        "case-studies": {
            "AML.CS9999": {
                "id": "AML.CS9999",
                "name": "Test Study",
                "description": "What happened.",
                "target": "A model",
                "type": "Research",
            },
        },
        "relationships": {
            "AML.CS9999": {
                "employs": [
                    {"source": "AML.CS9999", "target": "AML.T0040", "tactic": "AML.TA0000",
                     "step-id": "S01", "description": "Second step."},
                    {"source": "AML.CS9999", "target": "AML.T0000.001", "tactic": "AML.TA0002",
                     "step-id": "S00", "description": "First step."},
                ],
            },
            "AML.T0040": {"achieves": [{"source": "AML.T0040", "target": "AML.TA0000"}]},
        },
    }


def test_converter_writes_existing_shape_from_v6():
    [study] = gen.convert_case_studies(_v6())
    assert study == {
        "group": "Test Study",
        "id": "AML.CS9999",
        "url": "https://atlas.mitre.org/studies/AML.CS9999",
        "procedure": [
            {"tactic": "AML.TA0002", "technique": "AML.T0000.001", "description": "First step."},
            {"tactic": "AML.TA0000", "technique": "AML.T0040", "description": "Second step."},
        ],
        "target": "A model",
        "actor": "Unknown",
        "summary": "What happened.",
        "case_study_type": "research",
    }


def test_converter_takes_actor_from_attributed_to_entities():
    doc = _v6()
    doc["entities"] = {
        "AML.E0001": {"id": "AML.E0001", "name": "Team A"},
        "AML.E0002": {"id": "AML.E0002", "name": "Team B"},
    }
    doc["relationships"]["AML.CS9999"]["attributed-to"] = [
        {"source": "AML.CS9999", "target": "AML.E0001"},
        {"source": "AML.CS9999", "target": "AML.E0002"},
    ]
    [study] = gen.convert_case_studies(doc)
    assert study["actor"] == "Team A, Team B"


def test_converter_prefers_inline_actor():
    doc = _v6()
    doc["case-studies"]["AML.CS9999"]["actor"] = "Named Actor"
    doc["entities"] = {"AML.E0001": {"id": "AML.E0001", "name": "Team A"}}
    doc["relationships"]["AML.CS9999"]["attributed-to"] = [
        {"source": "AML.CS9999", "target": "AML.E0001"},
    ]
    [study] = gen.convert_case_studies(doc)
    assert study["actor"] == "Named Actor"


def test_source_is_pinned_to_the_2026_12_v6_yaml():
    assert gen.ATLAS_YAML_URL == (
        "https://raw.githubusercontent.com/mitre-atlas/atlas-data/"
        "v2026.12/dist/v6/ATLAS-2026.12.yaml"
    )


@pytest.fixture(scope="module")
def atlas():
    return ad.atlas_data()


@pytest.fixture(scope="module")
def studies():
    return json.loads((_DATA_DIR / "atlas-case-studies.json").read_text(encoding="utf-8"))


def test_shipped_stix_is_atlas_2026_12(atlas):
    assert (len(atlas.techniques), len(atlas.tactics), len(atlas.mitigations)) == (240, 17, 44)


def test_shipped_case_studies_are_atlas_2026_12(studies):
    assert len(studies) == 85


def test_every_case_study_step_resolves_in_shipped_stix(atlas, studies):
    unresolved = [
        (study["id"], step["technique"], step["tactic"])
        for study in studies
        for step in study["procedure"]
        if atlas.get_technique_by_id(step["technique"]) is None
        or step["tactic"] not in atlas.tactics
    ]
    assert unresolved == []


def test_kill_chain_keeps_procedure_order_within_a_phase(atlas, studies):
    reordered = []
    for study in studies:
        steps = ad.get_techniques_from_case_study_procedure(study["procedure"], atlas)
        # ``sorted`` is stable: steps sharing a phase stay in procedure order.
        expected = sorted(steps, key=lambda s: ad.PHASE_ORDER_ATLAS.index(s["Phase Name"]))
        kill_chain = ad.resolve_case_study_kill_chain(study["group"])
        if kill_chain.technique_ids != [s["ATT&CK ID"] for s in expected]:
            reordered.append(study["id"])
    assert reordered == []
