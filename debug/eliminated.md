# 00803 XY Trajectory Investigation

## H3 eliminated: trace stitching or coordinate-frame corruption

The exact source record was reassembled from bootstrap, all six decision traces,
and the terminal tail.  At every boundary, the largest three-dimensional pose
jump was `0.002439 m` (`decision1 -> decision2`, UAV3); all others were smaller.
The trace is continuous and cannot create metre-scale hooks, crosses, or
backtracking by stitching separate coordinate frames together.

## H4 eliminated as the primary source of global path geometry

For the 24 commanded transit routes, actual motion generally followed the
time-indexed reference direction while that reference was moving, and every
route completed with final reference error at most `0.032 m`.  The controller
does overshoot short routes and extends their arc length, but it did not invent
the repeated 90--180 degree inter-decision changes: those changes already exist
in the commanded endpoint sequence.

## H5 eliminated: the video source is not a different flight

The visualization source has a different top-level `runtime_record_sha256` than
the corresponding compact result because it includes a 10 Hz
`physics_visualization_trace` and derived visualization fields.  Its scene,
controller, seed, reset eligibility hash, candidate-pool sequence, six selected
manifests, six action durations, and mobility metrics match.  More importantly,
all 24 canonical `(decision, UAV)` `controller_tracking_samples` hashes match
exactly.  The frame-by-frame tracking evidence therefore describes the flight
rendered in the MP4 rather than a similarly configured separate run.
