# MD-QD-Swarm Current Status

Updated: 2026-07-15 Asia/Shanghai

The active paper mainline is the complete MD-QD-Swarm QD+RL method:
C3 return-supervised selector, C4 true actor-critic RL, C5 descriptor causality
and online QD, then frozen QxR evaluation. `RIVERMARK_CITY_LITE_v1` is the
current runtime benchmark and the scope of any result produced now; it is not
the project boundary or a claim about the complete official Rivermark City.

City-Lite r2 is the only admitted static scene artifact. Its final USD uses
relative internal arcs and passes the final-location CPU/OpenUSD composition
gate: 20,316 active prims, 276 used layers, zero unresolved active references,
and final USD SHA-256
`c8ec943618322c07f1ce8799e366b5fb984d3b302566b4404892fb50bfa86567`.
The first City-Lite output remains retired because it retained staging arcs.

The current source-bound City-Lite dispatch/loader CPU smoke passes 21 checks:
current parser ABI, one job/process, retry zero, fixed default-diffusion-
descriptor-F9 order, closed permissions, and rejection of Full-City/R13/R14
paths, seeds, schemas, fixture admission and split overlap.

No runtime scene admission, paired C3 rollout, collection, C3 training, C4,
C5, validation, or blind run is authorized. The immediate gate is one
single-process City-Lite runtime admission generated from current source and
explicit inputs. It must include an explicit collision decision for low props
such as bins, electrical boxes, terrace furniture and speed bumps. Only then may
one fresh G0T1 default/diffusion/descriptor/F9 paired block be generated. An
opportunity loss stops before G1, collection, C4 or C5 and triggers a
one-mechanism root-cause repair.
