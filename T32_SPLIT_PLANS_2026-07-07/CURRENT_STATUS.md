# T32 Current Status

Updated: 2026-07-15 Asia/Shanghai

The active paper scope is `RIVERMARK_CITY_LITE_v1`, not the complete official
Rivermark City. The first derived output directory
`hi_fi_search_rescue_rivermark_city_lite_v1` is retired: its final and base
layers retained absolute `.staging-*` arcs after the atomic directory move.
The current validator rejects it.

The corrected immutable build is
`isaaclab_high_fidelity_scenes/hi_fi_search_rescue_rivermark_city_lite_v1_r2`.
Its derived internal arcs are relative, and a fresh final-location CPU/OpenUSD
probe reports 20,316 active prims, 276 used layers, and zero unresolved active
references. The final USD SHA-256 is
`c8ec943618322c07f1ce8799e366b5fb984d3b302566b4404892fb50bfa86567`.
This is static construction evidence only.

The current City-Lite dispatch/loader CPU smoke passes all 21 checks, including
current parser ABI binding, one-job/one-process planning, retry zero, fixed
default-diffusion-descriptor-F9 order, closed execution permissions, and hard
rejection of old Full-City/R13/R14 paths, seeds, schemas, fixture admission,
historical version names, split-overlapping seeds, and retry mutation. The
current loader accepts only the City-Lite v1 schema.

No Isaac runtime admission, target/route admission, paired C3 rollout,
collection, training, C4, C5, validation, or blind run is authorized. The next
action is one shortest single-process City-Lite runtime admission after its
current-source command and explicit inputs are reported. Only after that may a
fresh G0T1 paired block be constructed. If either opportunity does not strictly
beat the same-contract default, stop before G1, scale-up, or training and repair
one evidenced mechanism at a time.
