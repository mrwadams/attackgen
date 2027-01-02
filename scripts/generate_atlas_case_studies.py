#!/usr/bin/env python3
"""
Script to generate atlas-case-studies.json from the ATLAS v6 YAML

Downloads the ATLAS release pinned by ATLAS_VERSION from the
mitre-atlas/atlas-data repository and converts case studies to a JSON format
compatible with AttackGen's existing groups.json structure.

The v6 format keys case studies by ID and stores each study's procedure as
``employs`` relationships (with ``tactic`` and ``step-id``) and most actors
as ``attributed-to`` relationships to entities. The older
``dist/ATLAS.yaml`` is deprecated upstream and no longer updated.

To refresh, bump ATLAS_VERSION and re-run.
"""

import json
from collections import Counter
import yaml
import urllib.request
import sys
from pathlib import Path

ATLAS_VERSION = "2026.12"
ATLAS_YAML_URL = (
    "https://raw.githubusercontent.com/mitre-atlas/atlas-data/"
    f"v{ATLAS_VERSION}/dist/v6/ATLAS-{ATLAS_VERSION}.yaml"
)
OUTPUT_FILE = Path(__file__).parent.parent / "data" / "atlas-case-studies.json"


def fetch_atlas_yaml() -> dict:
    """Fetch the ATLAS v6 YAML from GitHub"""
    print(f"Fetching ATLAS YAML from {ATLAS_YAML_URL}...")
    # nosec B310 - ATLAS_YAML_URL is a hardcoded https:// constant defined above
    # and takes no caller input, so there is no scheme or destination to control.
    with urllib.request.urlopen(ATLAS_YAML_URL) as response:  # nosec B310
        content = response.read().decode('utf-8')
    return yaml.safe_load(content)


def convert_case_studies(atlas_data: dict) -> list:
    """
    Convert ATLAS case studies to AttackGen-compatible format.

    Target format matches groups.json structure:
    {
        "group": "case study name",  # Used for display and selection
        "url": "https://atlas.mitre.org/studies/ID",
        "id": "AML.CS0000",  # Case study ID
        "procedure": [...],  # Attack procedure steps
        "target": "...",
        "actor": "...",
        "summary": "...",
        "case_study_type": "incident|exercise|research"
    }
    """
    case_studies = []

    relationships = atlas_data.get("relationships", {})
    entities = atlas_data.get("entities", {})

    for cs_id, cs in atlas_data.get("case-studies", {}).items():
        # Convert procedure steps, in step-id order (S00, S01, ...)
        steps = sorted(
            relationships.get(cs_id, {}).get("employs", []),
            key=lambda step: step.get("step-id", ""),
        )
        procedure = []
        for step in steps:
            procedure.append({
                "tactic": step.get("tactic", ""),
                "technique": step.get("target", ""),
                "description": step.get("description", "")
            })

        # v6 keeps most actors as attributed-to relationships to entities
        attributed = [
            entities.get(rel.get("target"), {}).get("name", "")
            for rel in relationships.get(cs_id, {}).get("attributed-to", [])
        ]
        actor = cs.get("actor") or ", ".join(name for name in attributed if name) or "Unknown"

        case_study = {
            "group": cs.get("name", "Unknown Case Study"),  # 'group' key for UI compatibility
            "id": cs_id,
            "url": f"https://atlas.mitre.org/studies/{cs_id}",
            "procedure": procedure,
            "target": cs.get("target", ""),
            "actor": actor,
            "summary": cs.get("description", ""),
            "case_study_type": cs.get("type", "Incident").lower()
        }
        case_studies.append(case_study)

    # Sort by ID for consistent ordering
    case_studies.sort(key=lambda x: x["id"])

    return case_studies


def main():
    try:
        # Fetch and parse the ATLAS YAML
        atlas_data = fetch_atlas_yaml()

        # Convert case studies
        case_studies = convert_case_studies(atlas_data)

        # Ensure output directory exists
        OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

        # Write JSON file
        with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
            json.dump(case_studies, f, indent=2, ensure_ascii=False)

        print(f"Generated {len(case_studies)} case studies to {OUTPUT_FILE}")

        # Print summary
        for case_study_type, count in sorted(Counter(cs["case_study_type"] for cs in case_studies).items()):
            print(f"  - {case_study_type.capitalize()}: {count}")

        return 0

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
