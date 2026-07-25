# D/E Integrity Review

Question: Can Stage-D records or unbound Stage-E scalar records safely enter the Stage-E-to-H scientific path?

## Round 1 - Positions

`ARG-8C31`: Existing Stage-D rehearsal scores can provide headroom/calibration evidence because their routes and frame counts completed.

`ARG-4D72`: Stage D is engineering continuity only; later records must carry Stage-E runtime provenance and derive AUC/endpoint values from their three phase event rows.

`ARG-A915`: The only safe response is a new, broad contract and approval hierarchy around every later artifact.

## Round 1 - Critiques

`ARG-8C31` assumes the six rehearsal results are comparable. They use three runner hashes, mixed result schemas, a terminal diagnostic score labelled AUC, and no Stage-E provenance schema. That fails a direct comparison counterexample.

`ARG-4D72` assumes a small record-level fix can preserve the distinction. This holds only if eligibility is retained in both calibration and episode rows, and scalar calibration values are checked against the phase curves.

`ARG-A915` assumes the risk is scheduling rather than data lineage. The failure is a dropped field and an unbound scalar, so another approval layer would not prevent a caller from serializing a plausible-looking row.

## Round 1 - Rebuttals

`ARG-8C31` concedes that Stage-D's score is not an event-time normalized AUC and cannot be used for H selection or headroom.

`ARG-4D72` narrows its claim: real-but-safety-invalid Stage-E validation rows remain useful only to exclude a checkpoint, while rehearsal and synthetic rows are rejected from calibration, headroom, formal, and H400 admissions.

`ARG-A915` concedes that record provenance and derived metrics address the identified cause more directly.

## Round 1 - Judgment

| Judge | ARG-8C31 | ARG-4D72 | ARG-A915 | Strongest |
| --- | --- | --- | --- | --- |
| Logic | 2 | 9 | 4 | ARG-4D72 |
| Evidence | 2 | 9 | 3 | ARG-4D72 |
| Practicality | 3 | 9 | 2 | ARG-4D72 |

## Round 2 - Critiques

`ARG-4D72` could still accidentally reject real safety failures as synthetic. The implementation must distinguish `stage_e_runtime_invalid` from rehearsal/synthetic evidence so safety-first checkpoint selection remains possible without treating invalid data as a reward.

`ARG-8C31` has no remaining route from its conceded metric mismatch to admissible evidence.

`ARG-A915` has no mechanism that binds a scalar to a phase curve more strongly than storing the curve in the record itself.

## Round 2 - Rebuttals

`ARG-4D72` is implemented as a compact evidence-kind field plus the three phase rows already used by the protocol. Calibration derives its AUC and endpoint from those rows. Validation permits only a Stage-E runtime artifact, then selects only safe checkpoints.

## Round 2 - Judgment

| Judge | ARG-8C31 | ARG-4D72 | ARG-A915 | Strongest |
| --- | --- | --- | --- | --- |
| Logic | 1 | 10 | 3 | ARG-4D72 |
| Evidence | 1 | 10 | 3 | ARG-4D72 |
| Practicality | 1 | 10 | 2 | ARG-4D72 |
