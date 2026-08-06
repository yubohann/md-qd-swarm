# Investigation findings

## Symptom

The P0 route-progress primary episode `00626` completed 40 physics seconds but candidate generation took approximately 200.29 seconds at decision 1 and 121.82 seconds at decision 2. Decision 0, with no route-progress views, took 8.04 seconds.

## Observed conditions

- Occurs after the public sparse belief contains enough free space to produce route-progress prefixes.
- Frontier count changes only from 64 to 67, so the count change alone does not explain the timing.
- The current implementation computes an observation route for each source/observation pair and then invokes `_public_free_space_path` again for each progress point.
- The route-progress branch is active production behavior and is part of the candidate pool.

## Iteration 0: observation and test design

The next falsifiable test is a frozen-belief differential benchmark. It will report route-search call counts, component-flood counts, candidate counts, route lengths, and wall time with route-progress prefix replanning enabled and disabled/reused. A complete episode wall-clock measurement is not sufficient to establish causality.

## Route-quality symptom (separate from candidate-generation wall time)

The immutable fresh-process 40 s PhysX outcomes recorded only 23.277 m
(`00626`) and 22.021 m (`00803`) of fleet distance despite an active maximum
speed of approximately 1.17--1.22 m/s and no collision, boundary, or separation
violation. This is a route-supply problem until evidence proves otherwise, not a
reason to invalidate the already valid dynamics and safety evidence.

At `00803` decision 0, the route-opportunity catalog already contains direct
3--6 m observation edges. Most are rejected as
`public_free_component_disconnected` / `no_public_free_path`; another 5.128 m
publicly routed edge is rejected by the continuous static guard. The selected
four-agent manifest contains only 0.892, 0.414, 0.414, and 0.215 m routes.
This observation motivates H-4 through H-6. It does not yet prove the behaviour
of every decision or establish the minimal repair.

## Iteration 1: route-supply audit schema check

The first outcome-only audit failed before producing a result because the live
catalog intentionally uses `guarded_path_length_m = null` when a public FREE
route does not exist. It also uses the singular field
`individual_exploration_edge_admitted`. This is an expected semantic absence,
not a corrupt outcome. The audit now separately reports direct geometric
opportunity, existing public routed length, and admitted route length; its
regression fixture exercises the distinction before it is run on immutable
evidence.

## Iteration 2: two-outcome route-supply results

The audit passed under `env_isaaclab` and wrote new, non-overwriting artifacts
to `E:\\asset\\hm3d_p0_route_supply_audit_20260806\\`.

`00626`:

- decision 0 has a 4.267 m longest edge in a feasible team candidate and a
  9.630 m selected team path;
- decisions 1--2 have longest feasible-team edges of 2.266 m and 2.475 m;
- decision 2 contains a 3.661 m feasible team candidate while the selected
  team path is 3.403 m.

`00803`:

- decision 0 has 6.435 m direct opportunities and 2.381 m individually
  admitted edges, but only a 0.892 m longest edge appears in a feasible team
  candidate;
- decision 1 has a 1.807 m longest feasible-team edge and a 2.875 m candidate
  team path, while the selected team path is 1.411 m;
- decision 3 has a 5.028 m individually admitted edge but only a 1.189 m
  longest feasible-team edge;
- decision 4 contains a 4.063 m feasible candidate team path, while selection
  chooses 2.534 m.

Therefore H-4 survives only as a partial cause (public connectivity and
continuous clearance remove many long edges), while H-5 survives for the
remaining legal pool (the frontier score can choose a shorter, higher-gain
candidate). A new H-7 is required: bounded assignment enumeration and its
gain-density ordering can prevent long individually legal edges from entering
the common team pool at all. The evidence does not support changing controller
gains before this candidate-authority issue is tested.

## Iteration 3: connected-route audit correction

The outcome schema uses `guarded_path_length_m` for both executable public
routes and diagnostic geometric fallback proposals. In particular,
`public_free_component_disconnected` rows can contain a long direct proposal
even though the route guard has proved that no public FREE path exists. The
audit now reports these values separately as
`max_guarded_path_proposal_length_m` and
`max_public_free_connected_path_length_m`; the latter only accepts
`revalidated_public_access_plan`, `admitted`, and `outcome_backtrack` statuses.
This prevents a disconnected 5--7 m line from being counted as route supply.

## Iteration 4: fresh PhysX smoke crash

The post-change `00626` fresh-process smoke completed `decision0` (`12.4 s`
physical time, about `49.64 s` wall time) and then terminated with a Windows
access violation before producing an output outcome. The traceback points to
`hm3d_frontiers.py:neighbors_26` while `_public_free_space_path_result` is
building the next public route, not to a controller collision or safety guard.
The process also logged a collision-mesh UV primvar size mismatch and a PhysX
GPU transform-hierarchy fallback to CPU. These are observations only; they do
not yet identify whether the new route-extreme search amplified the failure or
whether the native runtime was already unstable.

## Iteration 5: component-flood bound check

The failing route-extreme progress file records
`component_flood_count=3`, `component_cache_free_voxel_count=324`, and
`bounded_path_expanded_node_count=362250`.  The immutable route-progress
control records at most `2360` cached FREE voxels and also completes all 40
physics seconds.  Therefore H-11 is eliminated as the primary root cause: the
component flood is finite and small relative to the observed crash.  The
dominant measured work is bounded route expansion and native continuous route
guard queries, not an infinite graph traversal.  H-12 is now the next
falsifiable comparison.

## Iteration 6: public frontier budget repair and clean fresh pair

The native access violation was reproduced again after adding the route-extreme branch. The failing decision recorded `frontier_extraction_wall_s=200.29`, `planning_wall_s=240.60`, and `route_guard_request_count=2111`, with a traceback near `_public_free_space_path_result` while Isaac native threads were still active. The public frontier stage was therefore allowed to generate an unbounded number of clusters, viewpoint/observation points, and per-decision public FREE path searches.

The production runner now bounds public frontier construction:

```text
PUBLIC_FRONTIER_CLUSTER_SEARCH_BUDGET=16
PUBLIC_FRONTIER_VIEWPOINTS_PER_CLUSTER=2
PUBLIC_FRONTIER_OBSERVATION_POINTS_PER_VIEWPOINT=2
PUBLIC_FRONTIER_PATH_SEARCH_BUDGET_PER_DECISION=384
PUBLIC_FRONTIER_VIEWPOINTS_PER_AGENT=8
```

Fresh-process `00626` and `00803` 40-second runs both finished with `P07_EXECUTION_SMOKE_COMPLETE`, `terminal_outcome=budget_exhausted`, zero collisions, zero failed fragments, zero out-of-bounds, and zero inter-agent separation violations. `00626` reports `frontier_extraction_wall_s` between 0.67 and 3.14 seconds and completed 3 vertical edges; `00803` completed 6 decisions, with one 5.0 m selected agent route at decision2 and a valid `no_reachable_viewpoint` hold for `uav2` on later decisions. The native crash is therefore closed as a candidate-generation explosion, not a controller or safety-threshold failure.

## Iteration 7: in-process Isaac episode reuse hangs in context.new_stage

The train_outcome canary initially put two episodes in one Isaac process. The first frontier_3d episode completed with P07_EXECUTION_SMOKE_COMPLETE, four decisions, and valid single_rl_training_transitions / marl_ipp_training_transitions. The second random episode printed COLLECTION_RUN_STARTED and then spent more than seven minutes without a first decision while CPU kept increasing.

py-spy showed the main thread stuck at run_hm3d_p07_exploration_episode.py:4926 context.new_stage(), inside the IsaacLab stop callback _app_control_on_stop_handle_fn, which repeatedly called self.render() because the timeline was not playing. This is an Isaac lifecycle bug in this deployment, not a planning or physics failure.

Mitigation for the current collection: run each P07 episode in a fresh Isaac process. A fresh random canary then completed in 185.05 s worker wall time with three decisions, single_rl_training_transitions=3, marl_ipp_training_transitions=3, terminal_outcome=budget_exhausted, and status=P07_EXECUTION_SMOKE_COMPLETE. No collision/failure was reported.

The in-process hang evidence is preserved as an engineering finding. It does not invalidate either fresh canary outcome, and the 300-decision collection must use one fresh Isaac process per episode until the lifecycle path is separately fixed.
