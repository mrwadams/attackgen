"""Headless MITRE ATT&CK / ATLAS loaders + kill-chain resolution.

This is the framework-agnostic home for the data work that used to live inline
in the scenario pages: loading the STIX bundles, listing threat groups / case
studies, and turning a group alias (or ATLAS case study) into the sampled kill
chain that feeds the prompt. Both the Streamlit pages and the MCP server import
from here, so there is one implementation of the technique-selection logic.

No Streamlit. Data paths are resolved from this file's location (not the cwd),
so the MCP server can run from anywhere. The heavy ``MitreAttackData`` bundles
(enterprise-attack.json is ~53 MB) are loaded lazily behind ``lru_cache``
singletons — the first data call pays the cost, later calls are free, and merely
importing this module (e.g. at MCP-server startup) loads nothing.

Parity with the old page-1 logic is deliberate and load-bearing:
  * Enterprise/ICS sample **one technique per kill-chain phase**, drawn from the
    *non-deduplicated* technique set (so a technique listed under a phase several
    times is proportionally more likely to be picked) — matching the UI, whose
    kill chain varies run to run. A multi-tactic technique is listed under each
    of its phases, but the sample avoids giving one technique to two phases
    unless a phase has no other choice. ``resolve_threat_group_kill_chain`` is a plain
    function over cached data (not itself cached), so each call resamples; pass
    ``seed`` for a deterministic draw.
  * ATLAS uses the case study's full documented procedure, no sampling.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from types import MappingProxyType

import pandas as pd
from mitreattack.stix20 import MitreAttackData

from atlas_parser import ATLASData, get_techniques_from_case_study_procedure

_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# ATLAS kill-chain phase order. Enterprise and ICS read theirs from the bundle
# (see ``_tactic_names``).
PHASE_ORDER_ATLAS = [
    "Reconnaissance", "Resource Development", "AI Attack Adaptation",
    "Initial Access", "AI Model Access", "Execution", "Persistence",
    "Privilege Escalation", "Stealth", "Defense Impairment",
    "Credential Access", "Discovery", "Lateral Movement", "Collection",
    "Command and Control", "Exfiltration", "Impact",
]


# ---------------------------------------------------------------------------
# Lazy, cached bundle loaders
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def enterprise_data() -> MitreAttackData:
    return MitreAttackData(str(_DATA_DIR / "enterprise-attack.json"))


@lru_cache(maxsize=1)
def ics_data() -> MitreAttackData:
    return MitreAttackData(str(_DATA_DIR / "ics-attack.json"))


@lru_cache(maxsize=1)
def atlas_data() -> ATLASData:
    return ATLASData(str(_DATA_DIR / "stix-atlas.json"))


def mitre_data_for_matrix(matrix: str) -> MitreAttackData:
    """Return the ``MitreAttackData`` bundle for an ATT&CK matrix.

    Only ``"Enterprise"`` and ``"ICS"`` have ``MitreAttackData`` bundles; ATLAS
    uses ``atlas_data()`` instead. Raises ``ValueError`` for anything else.
    """
    if matrix == "Enterprise":
        return enterprise_data()
    if matrix == "ICS":
        return ics_data()
    raise ValueError(f"No MitreAttackData bundle for matrix '{matrix}' (use atlas_data() for ATLAS).")


def unknown_technique_ids(matrix: str, technique_ids: list[str]) -> list[str]:
    """Return the technique IDs the matrix's bundle does not contain.

    ``technique_ids`` are bare external IDs (``"T1059"``, ``"T1059.001"``,
    ``"AML.T0051"``). An ID counts as known when the bundle has it, including
    deprecated and revoked techniques. The result keeps input order with
    duplicates removed, and is empty when every ID resolves. Raises
    ``ValueError`` for an unknown matrix.
    """
    ids = list(dict.fromkeys(technique_ids))
    if matrix == "ATLAS":
        bundle = atlas_data()
        return [tid for tid in ids if not bundle.get_technique_by_id(tid)]
    bundle = mitre_data_for_matrix(matrix)
    return [tid for tid in ids if bundle.get_object_by_attack_id(tid, "attack-pattern") is None]


@lru_cache(maxsize=3)
def active_technique_labels(matrix: str) -> frozenset[str]:
    """``"Name (ID)"`` labels of the matrix's techniques that are neither revoked
    nor deprecated, in the same label format as the Custom page's picker.

    Raises ``ValueError`` for an unknown matrix.
    """
    if matrix == "ATLAS":
        return frozenset(
            f"{obj['name']} ({external_id})"
            for external_id, obj in atlas_data().techniques.items()
            if not obj.get("revoked") and not obj.get("x_mitre_deprecated")
        )
    bundle = mitre_data_for_matrix(matrix)
    return frozenset(
        f"{technique.name} ({bundle.get_attack_id(technique.id)})"
        for technique in bundle.get_techniques(remove_revoked_deprecated=True)
    )


# ---------------------------------------------------------------------------
# Group / case-study / technique listings
# ---------------------------------------------------------------------------

_GROUPS_FILE = {"Enterprise": "groups.json", "ICS": "groups_ics.json"}


@lru_cache(maxsize=4)
def list_threat_groups(matrix: str) -> tuple[dict, ...]:
    """Threat groups (Enterprise/ICS) or case studies (ATLAS) as ``{group,url}``.

    Returns a tuple (hashable, so the ``lru_cache`` is happy) of JSON-native
    dicts. For ATLAS this returns the case studies keyed the same way.
    """
    if matrix == "ATLAS":
        return tuple({"group": c["group"], "url": c["url"]} for c in list_case_studies())
    filename = _GROUPS_FILE.get(matrix)
    if filename is None:
        raise ValueError(f"Unknown matrix '{matrix}'.")
    df = pd.read_json(str(_DATA_DIR / filename))
    return tuple({"group": str(r["group"]), "url": str(r["url"])} for _, r in df.iterrows())


@lru_cache(maxsize=1)
def list_case_studies() -> tuple[dict, ...]:
    """ATLAS case studies with a short summary, as JSON-native dicts."""
    df = pd.read_json(str(_DATA_DIR / "atlas-case-studies.json"))
    out = []
    for _, r in df.iterrows():
        out.append({
            "group": str(r["group"]),
            "url": str(r["url"]),
            "summary": str(r.get("summary", "")) if r.get("summary") is not None else "",
            "case_study_type": str(r.get("case_study_type", "")) if r.get("case_study_type") is not None else "",
        })
    return tuple(out)


def _natural_sort_key(name: str) -> list:
    """Sort key that reads digit runs as numbers, not text.

    A plain string sort orders ``APT29`` before ``APT3`` before ``APT30`` (it
    compares digit by digit). Splitting on digit runs and comparing those runs
    numerically gives the ordering a reader expects: ``APT3, APT28, APT29,
    APT30``. Non-numeric names (``Lazarus Group``, ATLAS case studies) fall back
    to a case-insensitive text compare.
    """
    return [
        int(token) if token.isdigit() else token.casefold()
        for token in re.split(r"(\d+)", name)
    ]


@lru_cache(maxsize=3)
def list_usable_scenario_options(matrix: str) -> tuple[dict, ...]:
    """Return only groups/case studies that can produce a scenario.

    Each option contains ``group``, ``url``, ``aliases`` and a searchable
    ``label``. ATT&CK aliases are included in that label without changing the
    canonical group value returned after selection. ATLAS case studies have no
    aliases.

    A candidate is omitted if its kill chain has no techniques. For ATLAS that
    includes a case study with no procedure or whose technique IDs are missing
    from the shipped ATLAS bundle. A resolver error, such as a technique phase
    that is not one of the matrix's tactics, propagates so a broken data refresh
    fails loudly instead of hiding groups.
    """
    if matrix == "ATLAS":
        candidates = list_case_studies()
        mitre = None
    elif matrix in _GROUPS_FILE:
        candidates = list_threat_groups(matrix)
        mitre = mitre_data_for_matrix(matrix)
    else:
        raise ValueError(f"Unknown matrix '{matrix}'.")

    options = []
    for candidate in candidates:
        name = candidate["group"]
        kill_chain = resolve_kill_chain(matrix, name, seed=0)
        if not kill_chain.techniques:
            continue

        aliases: tuple[str, ...] = ()
        if mitre is not None:
            matches = mitre.get_groups_by_alias(name)
            if matches:
                aliases = tuple(
                    dict.fromkeys(
                        str(alias)
                        for alias in (getattr(matches[0], "aliases", None) or [])
                        if str(alias).casefold() != name.casefold()
                    )
                )

        label = f"{name} (aliases: {', '.join(aliases)})" if aliases else name
        options.append({
            "group": name,
            "url": candidate["url"],
            "aliases": aliases,
            "label": label,
        })
    options.sort(key=lambda option: _natural_sort_key(option["group"]))
    return tuple(options)


def list_technique_options(matrix: str) -> list[dict]:
    """The Custom page multiselect's options: one row per technique that is
    neither revoked nor deprecated.

    Each entry: ``{"id","Technique Name","External ID","Display Name"}`` where
    ``Display Name`` is ``"Name (ID)"``, the label ``active_technique_labels``
    and the templates use. The ID is the technique's ATT&CK (or ATLAS) ID, never
    a CAPEC or other reference's.
    """
    if matrix == "ATLAS":
        return [
            {
                "id": obj["id"],
                "Technique Name": obj["name"],
                "External ID": external_id,
                "Display Name": f"{obj['name']} ({external_id})",
            }
            for external_id, obj in atlas_data().techniques.items()
            if not obj.get("revoked") and not obj.get("x_mitre_deprecated")
        ]

    bundle = mitre_data_for_matrix(matrix)
    rows: list[dict] = []
    for technique in bundle.get_techniques(remove_revoked_deprecated=True):
        attack_id = bundle.get_attack_id(technique.id)
        rows.append({
            "id": technique.id,
            "Technique Name": technique.name,
            "External ID": attack_id,
            "Display Name": f"{technique.name} ({attack_id})",
        })
    return rows


# ---------------------------------------------------------------------------
# Kill-chain resolution
# ---------------------------------------------------------------------------


@dataclass
class KillChain:
    """A resolved kill chain for one threat group / case study.

    ``techniques`` is the set actually fed to the model (sampled one-per-phase for
    Enterprise/ICS; the full procedure for ATLAS). ``all_techniques`` is the full
    set for display, one row per (technique, phase), so a multi-tactic technique
    appears once under each of its phases. Each is a list of JSON-native dicts with keys
    ``Technique Name`` / ``ATT&CK ID`` / ``Phase Name``. ``kill_chain_string`` is
    the ``"Phase: Name (ID)"`` newline-joined form the prompt consumes.
    """

    matrix: str
    group_alias: str
    techniques: list[dict]
    kill_chain_string: str
    all_techniques: list[dict] = field(default_factory=list)

    @property
    def technique_ids(self) -> list[str]:
        """Bare ATT&CK/ATLAS IDs of ``techniques`` (the set fed to the model)."""
        return [t["ATT&CK ID"] for t in self.techniques]


def _kill_chain_string(techniques: list[dict]) -> str:
    return "\n".join(
        f"{t['Phase Name']}: {t['Technique Name']} ({t['ATT&CK ID']})" for t in techniques
    )


def _records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON-native records (str-cast so no numpy/Categorical leaks)."""
    return [
        {
            "Technique Name": str(row["Technique Name"]),
            "ATT&CK ID": str(row["ATT&CK ID"]),
            "Phase Name": str(row["Phase Name"]),
        }
        for _, row in df.iterrows()
    ]


@lru_cache(maxsize=2)
def _tactic_names(mitre: MitreAttackData) -> MappingProxyType[str, str]:
    """The bundle's tactics in matrix order, as ``{shortname: display name}``.

    Each Enterprise/ICS bundle holds one matrix, whose ``tactic_refs`` give the
    kill-chain phase order a technique's ``phase_name`` (a tactic shortname) is
    sorted by. Read-only, because every caller shares the cached mapping.
    """
    return MappingProxyType({
        tactic["x_mitre_shortname"]: tactic["name"]
        for tactics in mitre.get_tactics_by_matrix().values()
        for tactic in tactics
    })


def _sample_one_per_phase(rows: list[dict], seed: int | None) -> list[dict]:
    """Pick one row per phase, preferring a technique no other phase has taken.

    ``rows`` are in phase order and may list a multi-tactic technique under
    several phases. Phases with the fewest distinct techniques are filled first,
    so a small phase gets its pick before a larger one can take it. A phase whose
    every technique is already used still gets one, repeated, rather than being
    dropped. Returns the picks in phase order.
    """
    by_phase: dict[str, list[dict]] = {}
    for row in rows:
        by_phase.setdefault(row["Phase Name"], []).append(row)
    phase_order = list(by_phase)
    fill_order = sorted(
        phase_order,
        key=lambda p: (len({r["ATT&CK ID"] for r in by_phase[p]}), phase_order.index(p)),
    )

    rng = random.Random(seed)
    used: set[str] = set()
    picks: dict[str, dict] = {}
    for phase in fill_order:
        candidates = by_phase[phase]
        fresh = [r for r in candidates if r["ATT&CK ID"] not in used]
        pick = rng.choice(fresh or candidates)
        used.add(pick["ATT&CK ID"])
        picks[phase] = pick
    return [picks[p] for p in phase_order]


def resolve_threat_group_kill_chain(
    matrix: str, group_alias: str, *, seed: int | None = None
) -> KillChain:
    """Resolve an Enterprise/ICS threat group to a sampled kill chain.

    Resolve the group's techniques, expanding each across all of its
    ``kill_chain_phases`` (skipping techniques with no phases), dedupe for
    display, name and order the phases by the matrix's tactics, then sample one
    technique per phase from the *non-deduplicated* set, preferring techniques
    no other phase has taken (see ``_sample_one_per_phase``). ``seed`` makes the
    sampling deterministic; ``None`` reproduces the UI's per-call randomness.
    Returns a ``KillChain`` with empty technique lists when the group has no
    associated techniques (or none carry kill-chain phases). Raises ``ValueError``
    when any technique phase is not one of the matrix's tactics.
    """
    mitre = mitre_data_for_matrix(matrix)
    group = mitre.get_groups_by_alias(group_alias)
    if not group:
        return KillChain(matrix, group_alias, [], "", [])

    techniques = mitre.get_techniques_used_by_group(group[0].id)
    if not techniques:
        return KillChain(matrix, group_alias, [], "", [])

    tactic_names = _tactic_names(mitre)

    rows: list[dict[str, str]] = []
    for item in techniques:
        technique = item["object"]
        phases = technique.get("kill_chain_phases") or []
        if not phases:
            continue
        tech_name = technique["name"]
        attack_id = mitre.get_attack_id(technique["id"])
        for phase_entry in phases:
            phase = phase_entry["phase_name"]
            if phase not in tactic_names:
                raise ValueError(
                    f"Technique '{tech_name}' has phase '{phase}', which is not "
                    f"a tactic of the {matrix} matrix."
                )
            rows.append({
                "Technique Name": tech_name,
                "ATT&CK ID": attack_id,
                "Phase Name": tactic_names[phase],
            })

    if not rows:
        return KillChain(matrix, group_alias, [], "", [])

    techniques_df_llm = pd.DataFrame(rows)
    techniques_df = techniques_df_llm.drop_duplicates(
        ["Phase Name", "Technique Name", "ATT&CK ID"]
    ).copy()

    phase_dtype = pd.CategoricalDtype(categories=list(tactic_names.values()), ordered=True)
    techniques_df["Phase Name"] = techniques_df["Phase Name"].astype(phase_dtype)
    techniques_df_llm["Phase Name"] = techniques_df_llm["Phase Name"].astype(phase_dtype)
    techniques_df = techniques_df.sort_values("Phase Name")
    techniques_df_llm = techniques_df_llm.sort_values("Phase Name")

    all_records = _records(techniques_df.sort_values("Phase Name"))
    sampled_records = _sample_one_per_phase(_records(techniques_df_llm), seed)
    return KillChain(
        matrix=matrix,
        group_alias=group_alias,
        techniques=sampled_records,
        kill_chain_string=_kill_chain_string(sampled_records),
        all_techniques=all_records,
    )


def resolve_case_study_kill_chain(case_study_name: str) -> KillChain:
    """Resolve an ATLAS case study to its full documented kill chain (no sampling).

    Reads the case study's ``procedure`` from ``atlas-case-studies.json``, walks
    it into techniques via ``get_techniques_from_case_study_procedure``, and
    orders them by ``PHASE_ORDER_ATLAS`` — matching page 1's ATLAS branch.
    """
    atlas = atlas_data()
    df = pd.read_json(str(_DATA_DIR / "atlas-case-studies.json"))
    match = df[df["group"] == case_study_name]
    if match.empty:
        return KillChain("ATLAS", case_study_name, [], "", [])

    procedure = match.iloc[0].get("procedure", [])
    if not isinstance(procedure, list) or not procedure:
        return KillChain("ATLAS", case_study_name, [], "", [])

    techniques_list = get_techniques_from_case_study_procedure(procedure, atlas)
    if not techniques_list:
        return KillChain("ATLAS", case_study_name, [], "", [])

    techniques_df = pd.DataFrame(techniques_list)
    phase_dtype = pd.CategoricalDtype(categories=PHASE_ORDER_ATLAS, ordered=True)
    techniques_df["Phase Name"] = techniques_df["Phase Name"].astype(phase_dtype)
    # Stable, so steps sharing a phase keep their procedure order.
    techniques_df = techniques_df.sort_values("Phase Name", kind="stable")

    records = _records(techniques_df)
    return KillChain(
        matrix="ATLAS",
        group_alias=case_study_name,
        techniques=records,
        kill_chain_string=_kill_chain_string(records),
        all_techniques=records,
    )


def resolve_kill_chain(matrix: str, group_alias: str, *, seed: int | None = None) -> KillChain:
    """Resolve a threat group / case study to a ``KillChain`` for any matrix.

    The one entry point callers outside ``core`` should use: dispatches to
    ``resolve_case_study_kill_chain`` for ATLAS (``seed`` is ignored — there is
    no sampling) or ``resolve_threat_group_kill_chain`` for Enterprise/ICS
    (``seed`` makes the per-phase sample deterministic). Raises ``ValueError``
    for any other matrix.
    """
    if matrix == "ATLAS":
        return resolve_case_study_kill_chain(group_alias)
    if matrix in ("Enterprise", "ICS"):
        return resolve_threat_group_kill_chain(matrix, group_alias, seed=seed)
    raise ValueError(f"Unknown matrix '{matrix}'.")
