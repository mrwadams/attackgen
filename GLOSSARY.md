# AttackGen

AttackGen generates incident-response scenarios from MITRE ATT&CK and ATLAS (and an AI insider-threat model) for defenders to exercise against, and lets them refine those scenarios with the Assistant.

## Language

**Result**:
A scenario page's latest generated scenario, together with its downloads (Navigator layer, Detection & Response companion) and the request it was generated from. Each scenario page has at most one.
_Avoid_: output, generation, snapshot

**Handoff**:
Which page's **Result** the Assistant is currently discussing.
_Avoid_: last scenario, shared scenario

**Apply**:
The Assistant writing revised scenario or narrative text back into a **Result**.
_Avoid_: write-back, save, sync

**Revert to original**:
Restoring a **Result** to the scenario and narrative it had before its first **Apply**.
_Avoid_: undo, rollback
