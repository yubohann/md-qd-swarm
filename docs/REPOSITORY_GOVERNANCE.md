# Repository Governance

## One current tree

The default branch contains one supported implementation for each responsibility. Git history is the archive. Superseded runners, copied source trees, frozen debug receipts, generated manifests, and status monoliths are removed from the current tree rather than renamed as history.

## Required change discipline

- Commit coherent source and tests at the end of each working session.
- Never leave useful Python source untracked overnight.
- Remove superseded files in the same commit that replaces them.
- Keep generated data outside the repository and bind it by content hash.
- Use a branch and pull request for structural or experiment-authority changes.
- Require the repository check, tests, security scan, documentation check, and build before merge.

## Retirement rule

A file is retired when it is replaced, depends on a rejected scientific design, has no current entry point or test, duplicates another authority, or embeds machine/run-specific state. Before removal, confirm that no current import, CLI, test, schema, or documentation link requires it. The removal and reference repair are one commit.

Recovery uses `git log -- <path>` and `git show <commit>:<path>`. Restoring an old file directly to the default branch is forbidden; port the needed behavior into the current architecture with tests.

## Authority

[RESTRUCTURE_DECISION_2026-07-24.md](RESTRUCTURE_DECISION_2026-07-24.md) is the sole current research architecture decision. README and CHANGELOG describe released repository state. Generated run status cannot override source contracts.
