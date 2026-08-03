# Superseded P08/QD Chain

Archived on 2026-08-03. These files implement the obsolete P07/P08 `v3`
selection path: it used a workload-balance descriptor and a static,
camera-free execution schema. The active protocol instead uses
`hm3d-receipt-grounded-qd-v4`, public-observation complementarity, realised
execution receipts, cross-scene descriptor admission, and the paired P08
matrix.

They are retained for traceability only. They are not importable, executable,
or part of the test suite. The replacement entry points are:

- `scripts/run_hm3d_p07_exploration_episode.py`
- `scripts/run_hm3d_qd_replay_calibration.py`
- `scripts/assemble_hm3d_p08_qd_paired_evidence.py`
- `src/aerocity_method/evaluation/hm3d_p08_qd_matrix.py`
