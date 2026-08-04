# Changelog

All notable public-source changes are recorded here.  Runtime evidence, local
assets, checkpoints, and private evaluation data are intentionally excluded.

## Unreleased

- Freeze the formal HM3D paper contract to one four-CF2X team and remove the
  active `{2,4,6}` fleet matrix from protocols, admission checks, and tests.
- Rate-limit commanded yaw to 10 degrees per second from the measured CF2X
  attitude and bind transit calibration evidence to that controller version.
- Build realised-QD descriptors from actual PhysX transit traces and reject
  translated copies of explorer trajectories from QD admission.
- Add deterministic multi-cluster coordinate, seed, start-set, receipt-order,
  and isolation-audit helpers as prerequisites for a future vectorized backend.

## 0.1.0 - 2026-08-02

- Record P07 and CF2X wall-clock phase timing without changing the physical-time metric.
- Sample communication connectivity at the frozen telemetry rate and expose its actual cadence.
- Declare the HM3D mesh dependency used by geometry utilities and their unit tests.
- Declare the SciPy morphology dependency used by the enclosed-free-space audit.
- Add a verified Isaac Lab Python launcher that refuses accidental system or bundled interpreters.
- Publish the HM3D-oriented multi-UAV exploration research core: public
  contracts, candidate adapters, realised-QD, receipt-grounded replay, tests,
  and reproducible protocol/configuration files.
- Add the compact five-row external-baseline matrix and the fixed-altitude BEV
  counterfactual adapter used to test whether 3D free-flight is necessary.
- Remove historical debug logs, local runtime reports, and raw research output
  from version control while preserving them locally.
- Document asset, license, and private-evaluation boundaries.  No HM3D assets,
  Isaac Sim content, third-party source trees, or formal experiment results are
  included in this release.
