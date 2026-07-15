# Eliminated Hypotheses

H-1 presentation-fleet collision isolation failure: eliminated. The failing
seed had the isolation applied to all 8 presentation drones, no modified layout
collision proxy, and 0 N maximum contact force. Its only failed safety field
was `trajectory_segment_collision_count_zero=false`.

H-2 random flight-envelope fluctuation: eliminated. The failing row commanded
exactly 9.0--15.0 m but observed 8.963150--15.584248 m. The later row with the
9.25--14.25 m command guard observed 9.160338--14.709410 m on a fresh seed.

H-3 native crash or partial process for the durable-completion row: eliminated.
The row returned 0, wrote `matrix_row_complete` at U500, and had a parent
clean exit. Only its old lifecycle predicate rejected `payload_written_close_pending`.

H-4 physical-smoke runtime cancellation failure: eliminated. Seed `866498260`
completed 24/24 updates with return code 0, all eight physical checks other
than cancellation true, candidate mode disabled, and status-owned
`candidate_action_decision_count=0`. The old checker incorrectly required the
same field in `gate_decision`, where physical mode never emits it.
