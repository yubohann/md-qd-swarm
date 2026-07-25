# Stage 0 Final Catalogue Audit

Scope: read-only pre-Stage-A audit for the fast QD+RL authority. No Isaac,
Kit, targets, manifests, rollouts, labels, or training were created.

## Verified interfaces

- `method/t32_qd_rl/qdr_high_level_core.py` and
  `method/t32_qd_rl/qdr_candidate_adapter.py` provide the final public-only
  phase/context/evidence contracts. Their current CPU reports are synthetic
  contract evidence only.
- `method/t32_qd_rl/c3_safe_viewpoint_route_execution.py` can compile and
  validate eight-agent, public safety-bound route chains.
- `method/t32_qd_rl/camera_viewpoint_route.py` binds public ViewPose geometry,
  yaw, dwell frames, and route suffixes without target data.
- `method/t32_qd_rl/c3_public_3d_viewpoint_catalogue.py` can generate a
  target-free public 3-D ViewPose geometry catalogue for eight hubs.
- `scripts/audit_t32_c3_source_actor_binding_unit_scale_v3_3.py` is static
  source-binding evidence only. It does not establish execution validity; the
  target-free U20 remains a later hard gate.

## Required new work

- No module currently emits a final `ADAPTER_SCHEMA` v2 artifact containing
  12-24 complete eight-agent candidates bound to one U0/U34/U67 public context
  and segment bounds.
- The legacy C3 fleet-plan builders expose fixed/off-default or
  `prior_only/team_opportunity` selection. Those selectors are historical and
  cannot provide final Q0/Q1 candidate mechanisms.
- No in-repository implementation of IJRR-2025 submodular-lite or
  MAGICIAN-lite exists. Each needs a narrow public-input adapter and CPU smoke.

## Engineering boundary

The new builder may reuse only public geometry, frozen starts, ViewPose binding,
and the eight-agent safety compiler. It must not import a hidden manifest,
target visibility result, outcome, return, seed, or legacy C3 selector score.
It must create a fresh phase-specific artifact and verify its own 12-24 route,
descriptor, cell, correlation, context-hash, and resource-contract admission.
