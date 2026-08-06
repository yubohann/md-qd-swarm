# Route-progress candidate generation investigation

## Active hypotheses

- H-1: Replanning a public-free BFS for every route-progress prefix is the dominant cause of the decision-1/2 wall-time spike. Test: hold the public belief, positions, and observation candidates fixed; compare a prefix path obtained by reusing the already computed route with the current second BFS, while counting path-search calls and elapsed time.
  Confidence: high

- H-2: The wall-time spike is primarily caused by public-belief topology growth or repeated component flooding, independent of route-progress prefix replanning. Test: run the same candidate construction with route-progress generation disabled and compare component floods, bounded BFS calls, and elapsed time against the current path.
  Confidence: medium

- H-7: The bounded assignment generator suppresses long individually legal
  edges before the shared candidate pool is exposed, because its expansion is
  ordered by gain density/short path and its primary rows do not reserve a
  long-route Pareto extreme. Test: on a frozen public state, add a
  method-neutral longest-team-route extreme to the generated assignment set
  while keeping all guards and candidate limits fixed. If the resulting pool
  gains a legal longer route without changing existing legal rows' safety or
  hashes, H-7 is confirmed as a candidate-supply defect.
  Confidence: high

- H-3: Route-progress candidate generation changes the selected route semantics in a way that cannot be preserved by path reuse. Test: compare endpoint, route length, path vertices, candidate hash, and selected manifest on a frozen synthetic belief before and after the optimization; any mismatch beyond declared ordering proves reuse is not semantics-preserving.
  Confidence: medium

- H-4: The low 40 s fleet distance is caused primarily by long observation
  edges disappearing before team assignment because their endpoints are not
  connected through the current public FREE component or fail the continuous
  route guard. Test: for every decision in the two immutable route-progress
  outcomes, compare the longest observed edge, longest individually admitted
  edge, longest edge admitted into a feasible team manifest, and the selected
  edge. If long observed edges exist but no long feasible-team edge does,
  selection cannot be the primary cause.
  Confidence: high

- H-5: The low fleet distance is primarily a selector bias toward short
  manifests despite the presence of longer, equally legal team candidates.
  Test: enumerate every feasible manifest in the outcome opportunity catalog;
  if a substantially longer legal candidate has an equal or higher frozen
  frontier score, H-5 survives. If it is absent or scores lower under the
  existing public score, H-5 is eliminated.
  Confidence: medium

- H-6: The controller is the primary cause of the low fleet distance because
  it cannot track longer guarded paths at the active speed envelope. Test:
  inspect planned versus realised travel and terminal tracking in the immutable
  outcomes, then run a frozen route-level tracking test only if a long public
  route is actually admitted. A lack of long admitted paths falsifies H-6 as
  the primary explanation for the current episode.
  Confidence: medium

- H-8: The route-supply audit can overstate executable route length by treating
  disconnected geometric fallback proposals as connected public paths. Test:
  classify every non-null `guarded_path_length_m` by `public_route_status` and
  require the connected-route metric to exclude `public_free_component_disconnected`.
  Confidence: eliminated by the iteration-3 schema test; the audit now separates
  proposal and connected-route lengths.

- H-9: The bounded longest-route search or its expanded common candidate pool
  increases route-generation work enough to trigger the native Isaac/PhysX
  access violation during the next decision. Test: run the same frozen public
  state through candidate construction with the new route-extreme branch
  enabled and disabled, recording route-search nodes, candidate count, peak
  Python memory and elapsed time; a crash-free pure-Python differential with
  identical guarded edges falsifies H-9 as a direct native cause.
  Confidence: medium

- H-10: The access violation is independent of the candidate change and is
  caused by Isaac/PhysX asset or thread state (the collision USD already emits
  a corrupt UV primvar warning and GPU hierarchy falls back to CPU). Test: run
  the prior immutable command shape in a fresh process with the route-extreme
  branch disabled and compare whether the same decision-1 public FREE search
  crashes. If it still crashes, the candidate change is not the root cause.
  Confidence: medium

- H-11: The public FREE search visits an unexpectedly unbounded coordinate
  region after decision 0, exhausting native/host resources. Test: instrument
  the frozen belief search with visited-node count, coordinate min/max and
  queue peak; a bounded, stable component proves the crash is elsewhere.
  Confidence: low

- H-12: The route-extreme branch changes the post-decision native query/state
  path and is responsible for the next-decision access violation, even though
  decision 0 selects the same manifest as the route-progress control. Test:
  rerun the same fresh-process reset/seed with an explicit route-extreme
  disable switch; compare the decision-1 outcome, route-guard calls, and native
  diagnostics. Confidence: medium

- H-13: The public frontier stage can generate an unbounded number of clusters,
  viewpoints, observation points, and per-decision public FREE path searches
  after sparse belief growth, leaving Isaac native work alive while pure Python
  planning explodes. Test: bound those stages with fixed budgets and rerun the
  same two-scene fresh pair. Confidence: confirmed by iteration 6; both clean
  smoke outcomes completed without access violation.

- H-14: Reusing an Isaac SimulationContext for a second episode causes
  context.new_stage() to trigger the old stop callback, whose render loop
  cannot exit because the timeline remains stopped. Test: run the same two-run
  plan in one process and sample with py-spy; a fresh-process single-run control
  should complete normally. Confidence: confirmed by iteration 7; the in-process
  second run hangs at worker line 4926, while fresh frontier_3d and random
  runs complete. Collection therefore uses one fresh Isaac process per episode
  until a separate lifecycle fix is implemented.
