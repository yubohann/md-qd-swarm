# Verdict: Stage D/E Evidence Admission

Rounds completed: 2
Convergence: yes

## Winning Argument

ID: `ARG-4D72` (revealed: retain Stage D as engineering-only, and bind Stage-E evidence to runtime provenance plus its event curve)

Stage-D results cannot support metric, headroom, or descriptor-effect claims: they are non-scientific rehearsal artifacts with mixed runner hashes and schemas, and their historical score is not event-time normalized AUC. No current Stage-E loader imports them.

The focused Stage-E repair keeps the existing protocol small. `EpisodeAuditRow` retains its evidence kind and eligibility; calibration records retain three phase rows and derive both AUC and endpoint count from those rows. Calibration, headroom, formal/H400 admission reject ineligible evidence. Checkpoint validation accepts only Stage-E runtime artifacts and safety-screens real invalid rows.

## Minority Positions

- `ARG-8C31`: lost because completed frames and routes do not make a mixed-source terminal score comparable to the primary metric.
- `ARG-A915`: lost because a new approval stack would not repair missing evidence provenance or derived metric linkage.

## Confidence

High for the protocol boundary and CPU verification. The real H-aware Isaac runner remains a separate unverified engineering task.
