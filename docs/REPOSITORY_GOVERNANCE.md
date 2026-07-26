# Repository Governance

## One current tree

The default branch contains one supported implementation for each responsibility. Superseded research plans and status monoliths are removed from the current tree; Git history is the immutable remote archive, and an ignored local cold-palace directory may be used for convenience. Generated data remains outside the repository and is bound by content hash. Historical evidence is preserved but cannot remain a current entry point.

## Required change discipline

- Commit coherent source and tests at the end of each working session.
- Never leave useful Python source untracked overnight.
- Remove superseded files in the same commit that replaces them.
- Keep generated data outside the repository and bind it by content hash.
- Use a branch and pull request for structural or experiment-authority changes.
- Require the repository check, tests, security scan, documentation check, and build before merge.

## Experiment freeze discipline

The binding operational details are in
[EXPERIMENT_EXECUTION_POLICY.md](EXPERIMENT_EXECUTION_POLICY.md), including the five-day
deadline, no-rerun criteria, and absolute version-string freeze.

Before any formal run, perform one audit of the matrix, frozen scenario/episode/method
contracts, baselines, seeds, budgets, endpoints, and evidence gates. Record the audit and
freeze identifiers before launching jobs. Once a run starts, do not change the design for a
non-fatal historical bug or a new research idea. Record and isolate such failures, keep them
in the denominator, and finish the frozen run.

Pause only for a fatal validity or safety defect: target or private-manifest leakage, N0
changing with method/sensor, forged or mismatched N4/N5 evidence, cross-episode receipt reuse,
inconsistent physical execution, or an ineffective safety constraint. A fix retains every
existing version string and is separated by file landing time, directory, commit, and content
hash; it never overwrites an in-progress or completed run. This keeps
experiments comparable and limits rework to the affected evidence layer.

## Retirement rule

A file is retired when it is replaced, depends on a rejected scientific design, has no current entry point or test, duplicates another authority, or embeds machine/run-specific state. Before removal from the current tree, confirm that no current import, CLI, test, schema, or documentation link requires it. The deletion and reference repair are one coherent change.

Recovery uses the ignored local cold-palace copy, `git log -- <path>`, or `git show <commit>:<path>`. Restoring an old file as a current authority is forbidden; port the needed idea into the current architecture with tests and a new evidence chain.

## Authority

[CURRENT_DOCUMENT_AUTHORITY.md](CURRENT_DOCUMENT_AUTHORITY.md) is the sole authority map. The current research architecture and execution order are defined only by [STRONG_RESEARCH_EXECUTION_PLAN_2026-07-27.md](STRONG_RESEARCH_EXECUTION_PLAN_2026-07-27.md). README and CHANGELOG summarize released repository state. Generated run status, historical plans, old queues and old freeze files cannot override source contracts.
