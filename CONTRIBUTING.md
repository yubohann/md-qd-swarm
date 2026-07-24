# Contributing

The current tree contains only supported work. Git history, releases, and external artifact storage provide historical reproducibility; obsolete executable code does not stay beside current entry points.

Before opening a change:

1. State which current contract or gate the change advances.
2. Add or update a test that fails without the change.
3. Run `python tools/check_repository.py`, `python -m pytest`, and `python -m build`.
4. Update `CHANGELOG.md` for user-visible behavior.
5. Retire superseded files in the same change; do not add `v2`, `final`, candidate-number, stage-number, backup, or dated duplicate runners.

Task generation must never import or consume method modules, candidate routes, policy outputs, discovery outcomes, or evaluator results. Method code may read public TaskSpec and public observations only.

Commit coherent verified changes at the end of each working session. Do not accumulate untracked source or generated evidence in allowlisted directories.
