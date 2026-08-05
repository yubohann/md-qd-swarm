# 00803 XY Trajectory Investigation

## Active hypotheses

- H1: The lower-right panel is visually distorted because it projects a valid 3D trajectory into XY while showing altitude only at sparse markers. A route that is primarily vertical, or revisits the same horizontal corridor at different heights, will look like a loop, cross, or short line.
  - Test: Compare XY displacement, Z displacement, and full 3D arc length for each executed segment. If the odd-looking segments have substantial Z motion or repeated XY at distinct Z values, the panel is a lossy projection rather than evidence of an invalid flight path.
  - Status: confirmed for the vertical component of the display.

- H2: The actual team assignment/candidate generator repeatedly creates short, backtracking or nearly stationary per-UAV routes, so the odd traces represent a real exploration-quality defect rather than rendering only.
  - Test: Correlate each decision's assigned targets, planned lengths, realised durations, and realised 3D displacements with trace samples. If targets and realised motion are short/repetitive, H2 survives; if they are long and monotonic in 3D, it is eliminated.
  - Status: confirmed.

- H3: The replay has a coordinate-frame or trace-stitching error across segments, producing false discontinuities or folded paths.
  - Test: Check continuity at bootstrap/decision/tail boundaries and compare trace positions with source record decision start/end states. Any large uncommanded boundary jump confirms H3; continuous positions eliminate it.
  - Status: eliminated.

- H4: The controller is responsible for the apparent geometry through oscillation or failed tracking.
  - Test: Inspect speed, transit-completed flags, route timing, and deviation from target endpoints. Completion with low speed near segment endpoints and no failure argues against controller oscillation; persistent high-frequency position reversals or endpoint misses would support H4.
  - Status: eliminated as the source of inter-decision target reversals; confirmed as a secondary but material horizontal short-route overshoot/settling inefficiency.

- H5: The source JSON used by the video is a different execution from the main result JSON, so derived tracking numbers may not describe the rendered trajectory.
  - Test: Compare scene, reset, controller, candidate sequence, manifest, duration, and canonical per-decision/per-UAV controller telemetry hashes. Any mismatch eliminates use of the detailed trace evidence for this video.
  - Status: eliminated. The video source contains the same 24 canonical controller-telemetry streams; its distinct run-level hash is due to its added visualization trace and derived record fields.
