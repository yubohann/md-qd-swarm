# Changelog

## Unreleased

### Added

- Complete self-authored MD-QD-Swarm QD + RL Python source across algorithms,
  baselines, environments, archives, methods, learners, builders, runners,
  training, smoke checks, analyses, and audits.
- Versioned algorithm and mission configurations required by the full source
  tree; generated artifacts, datasets, checkpoints, and third-party code remain
  outside Git.
- Parameterized `RIVERMARK_CITY_LITE_v1` derivation with explicit source and short-alias bindings.
- Final-location OpenUSD validation with zero-unresolved-reference and stale-staging-arc guards.
- Fail-closed City-Lite paired-dispatch builder and City-Lite-only dispatch loader.
- CPU pipeline smoke covering current parser ABI, historical input rejection, retry zero, closed permissions, and four-action order.
- Publication-first active plan and dynamic status bindings for the City-Lite path.

### Retired

- The first City-Lite output revision, whose derived USD layers retained absolute staging paths.
- R7/R13/R14 and historical collection schemas as inputs to the current dispatch loader.
