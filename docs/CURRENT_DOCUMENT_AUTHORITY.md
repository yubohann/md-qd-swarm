# Current Document Authority

Effective date: 2026-07-28

This page defines the current documentation authority for `main`. A question
has one current authority. Generated artifacts, old queues, historical commits,
and retired documents cannot override it.

| Question | Current authority |
| --- | --- |
| Thesis, method, gates, and execution order | [Strong Research Execution Plan](STRONG_RESEARCH_EXECUTION_PLAN_2026-07-27.md) |
| Whether a formal experiment may start | [Current Validity Status](CURRENT_VALIDITY_STATUS.md) |
| 2025--2026 RL evidence and algorithm boundary | [Literature Review](LITERATURE_REVIEW_2025_2026_RL_CORE.md) |
| Freeze, failure, rerun, and provenance discipline | [Experiment Execution Policy](EXPERIMENT_EXECUTION_POLICY.md) |
| Repository lifecycle and ownership rules | [Repository Governance](REPOSITORY_GOVERNANCE.md) |

When documents disagree, use the authority above and then verify the recorded
commit, input hashes, environment hash, and receipt timestamp. The current
tree intentionally contains no historical audit ledger. Superseded documents
are retained only in Git history, where they may explain a failure mode but
cannot authorize a run or support a current claim.
