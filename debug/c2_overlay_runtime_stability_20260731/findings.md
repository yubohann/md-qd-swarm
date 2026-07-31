# C2 Overlay Runtime Stability Investigation

## Symptom

`overlay-runtime-smoke-v4` completed the selector-to-native-planner-to-MARSIM
execution chain, but the C2 container exited before the 35-second observation
window completed. Its C++ log contains:

```text
terminate called after throwing an instance of 'boost::wrapexcept<boost::lock_error>'
what(): boost: mutex lock failed in pthread_mutex_lock: Invalid argument
```

## Observed Conditions

- Occurs: v4, C2 `cubicle_office`, two upstream MARSIM drones, CPU/PCL mode,
  overlay enabled, 18-second warmup, 35-second observation.
- Selector evidence was valid before the exit: 18 native frontier snapshots,
  8 applied-route receipts, and measured motion from both agents.
- Not established: whether the native C2/MARSIM runtime crashes under the same
  conditions with the overlay disabled.
- First observed: 2026-07-31 during C2b runtime integration admission.

## Iteration 1: Differential Native-Control Design

The smoke runner now accepts `OverlayEnabled`. With it set to `false`, the
launch receives `c2_overlay_enabled:=false`, no Python selector is started,
and the runner waits the same post-trigger observation duration before it
checks Docker state. All map, drone count, initial positions, resources,
startup warmup, and native public trigger remain fixed.

Predeclared criterion: if the disabled-overlay control remains alive at the
end of 35 seconds, the overlay becomes the primary cause candidate; if it
fails with the same mutex error, the control rules out overlay-only causality.

## Iteration 1 Result: Overlay-Only Causality Eliminated

`overlay-runtime-native-control-v1` set only `c2_overlay_enabled:=false`; it
used the same isolated overlay build, C2 `cubicle_office` map, two MARSIM
quadrotors, CPU/PCL launch path, resource limits, initial positions, and
18-second startup warmup. The container emitted the same `boost::lock_error`
and exited before the runner could issue its public start trigger.

This is a valid negative control for the overlay-causality claim, not a valid
admission run. The previous runner left only partial evidence because the early
exit prevented triggering; it has now been changed to write a structured
failure summary before cleanup on future early exits.

## Iteration 2: Detached-Visualization Lifecycle Test

Both the upstream-derived FSM and the isolated overlay invoke `visualize(...)`
from detached `std::thread` instances at trajectory publication and replanning.
The observed exception is a mutex failure and the log contains `des manager`,
which is consistent with a detached thread using ROS/FSM state after invalid
lifetimes, but does not yet prove it. The next experiment makes only these
visualization calls synchronous, rebuilds the isolated overlay, and reruns the
same disabled-overlay control.

## Iteration 2 Result: Detached Visualization Eliminated

The three detached visualization calls were made synchronous in the isolated
overlay and the complete `exploration_node` was rebuilt. The disabled-overlay
control still exited before the native trigger with the identical mutex error.
That mutation did not stabilize the process, so it is not retained as a
production change.

## Iteration 3: Fully Unmodified Locked-Native Control

The stronger remaining confound was that the isolated overlay binary contains
compiled overlay code even when the feature flag is false.
`overlay-runtime-locked-native-control-v1` therefore mounted the previously
qualified locked catkin build rather than the isolated worktree. It used the
same C2 map, two upstream MARSIM vehicles, initial positions, CPU/PCL launch
contract, memory and pid limits, and public C2 start topic. It started no
selector and loaded no overlay code.

Result: the unmodified locked-native process also emitted two
`boost::lock_error` exceptions after planning began; the runner observed the
container stopped before cleanup. This removes the isolated overlay binary as a
necessary cause. The result is still not an admission run.

## Iteration 4: CPU-Allocation Differential Test

The last known-good cubicle-office qualification used 16 CPUs. Both failed
controls used 8 CPUs. The next test changes only that allocation in the locked
native control. It is a stability test, not a performance or algorithm result.

## Iteration 4 Result: CPU Allocation Eliminated

`overlay-runtime-locked-native-control-v2-16cpu` retained every control
condition and changed only the CPU allocation to 16. The same fatal exception
and pre-cleanup container exit remained. CPU allocation is therefore not the
distinguishing cause.

The old runner's `trigger_elapsed_seconds_since_container_start` value was
incorrect: it was calculated after the observation window rather than from the
trigger publication time. Its reported 44--48 second values are therefore not
evidence about trigger timing and are not used as a causal claim. The runner
now records Docker's start epoch and the trigger's high-precision publication
epoch directly.

## Iteration 5: Minimal Trigger-Profile Differential Test

The qualification worker and standalone trigger differ in both implementation
and subscriptions. To avoid attributing an effect to either one without a
control, the native smoke trigger now has two profiles: `none` and passive
`odom_cloud`. They run the same source, publish the same public start topic at
the same nominal in-container time, and carry no route or target data. The
observer profile remains alive during the post-publication window and records
only message counts. This isolates the subscriber/callback footprint while
leaving C2's planner, controller, dynamics, map, vehicles, and resources
unchanged.

## Iteration 5 Result: Passive Observation Is Not a Repair

`overlay-runtime-locked-native-profile-none-v1` used the corrected in-container
trigger and published at 15.949 seconds after Docker start. It exited with the
same two `boost::lock_error` messages immediately after native planning began.

`overlay-runtime-locked-native-profile-odom-cloud-v1` added only passive
odometry and point-cloud subscriptions and kept the trigger alive for 25 seconds
after publication. The trigger completed successfully and observed both agents
(3,882/3,760 odometry callbacks and 63/64 cloud callbacks), but the captured
native C2 log still ended with the same two mutex errors during subsequent
replanning. Passive subscriptions therefore do not repair the upstream crash.
The outer runner's Docker log-export operation blocked after the process exit,
so its summary was incomplete; the trigger evidence and native log were already
persisted. The runner now bounds Docker log collection and cleanup time, and
records an explicit timeout instead of hanging.

## Iteration 6: Trigger-Lifecycle Control

The remaining narrow version of the trigger hypothesis was that the
no-subscription client exited too soon after publishing and changed ROS
connection or callback timing. `overlay-runtime-locked-native-profile-none-
observe-v1` held the otherwise identical no-subscription trigger alive for 25
seconds after publication. It changed neither C2 planner code nor the map,
vehicles, controller, dynamics, resources, or public start topic.

Predeclared criterion: if the long-lived no-subscription client keeps the
locked-native C2 container alive, trigger lifecycle remains plausible. If the
container dies before the long-lived trigger completes and records the same
fatal mutex error, H-5 is eliminated.

## Iteration 6 Result: Trigger Lifecycle Eliminated

The trigger published successfully but did not reach its completion record; the
native container had already stopped and was not OOM-killed. The captured C2
log includes:

```text
terminate called after throwing an instance of 'boost::wrapexcept<boost::lock_error>'
what(): boost: mutex lock failed in pthread_mutex_lock: Invalid argument
```

H-5 is therefore eliminated. The next observation method is GDB attachment to
both unmodified upstream `exploration_node` processes before the same public
trigger. It changes no C2 executable, planner, controller, trajectory, map,
target data, QD/RL/RFG code, or benchmark condition; it only captures C++
throwing-thread and all-thread backtraces for root-cause diagnosis.

## Iteration 7: Pre-trigger GDB capture

`c2-native-gdb-pretrigger-stop-v1` initially exposed a PID-discovery flaw:
the old `pgrep -f` query could match its own shell command. The probe was
fixed to compare `/proc/*/exe` with the locked
`exploration_manager/exploration_node` path.

`c2-native-gdb-pretrigger-stop-v2` and `v3` then attached to both real
exploration nodes before any public navigation goal was published. Neither
GDB session caught a C++ throw; both exploration processes exited normally
from GDB's perspective. The native log still contained the two
`boost::lock_error` messages.

This weakens H-6: the error is not currently proven to originate inside an
exploration-node throwing frame. The next probe must observe all relevant
ROS child processes or capture the shutdown signal path.

## Iteration 8: No-GDB native control and shutdown attribution

`c2-native-nogdb-pretrigger-log-v4` ran the locked native C2 build without
overlay, selector, public trigger, or GDB. It still stopped before the
observation window and recorded the same mutex text. The copied
`/root/.ros/log` shows:

- the first XML-RPC failures are for the two exploration nodes;
- roslaunch then enters `ProcessMonitor.shutdown` and sends SIGINT to every
  child;
- both `pcl_render_node` processes return `-6` during that shutdown.

Therefore the current evidence does not justify saying that the planner
actively crashes during normal pre-trigger operation. It does establish that
the native container cannot yet pass a clean runtime-stability gate, and that
the shutdown/ROS-node lifecycle is now the primary diagnostic target.

The no-GDB mode is retained in `run_c2_native_gdb_probe.ps1` as a control
path. It does not alter the C2 binary or any QD/RL/RFG code.
