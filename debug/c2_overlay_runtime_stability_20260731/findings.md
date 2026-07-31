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

## Iteration 9: Separate shutdown initiation from renderer teardown

The 1-UAV control is new evidence: the same failure class remains when no
second vehicle exists, so multi-UAV synchronization, swarm communication, and
our QD/RL/RFG stack are not necessary causes. Its ROS chronology is also
important: `ProcessMonitor.shutdown` is logged before roslaunch sends SIGINT
to `pcl_render_node`, and that renderer later returns `-6`. Thus the old
phrase “the renderer crashed and shut C2 down” would overstate the evidence.

The diagnostic runner has been extended, without changing upstream code, to
record Docker `StartedAt`, `FinishedAt`, exit code, OOM state, process snapshots
and Docker event timelines before its own cleanup. It can now attach GDB via
an exact executable match to either `exploration_node` or `pcl_render_node`,
or to the verified roslaunch parent to catch an incoming SIGINT/SIGTERM/SIGHUP.
The next falsifying test targets the renderer; a signal-capture run follows if
the overall shutdown initiator remains unknown.

## Iteration 9 Result: Renderer teardown defect confirmed

`c2-native-gdb-pcl-pretrigger-1uav-v1` uses one upstream vehicle, no overlay,
no target, no selector and no public start trigger. GDB attached by exact
`/proc/<pid>/exe` match to the upstream `pcl_render_node` before the observed
interval. It caught the real `boost::lock_error` in the renderer main thread:

```text
ros::TimerManager<ros::Time,...>::remove
ros::Timer::Impl::stop / ~Impl
ros::Timer::~Timer
exit
```

This is not a planning, dynamics, multi-agent, QD, RFG, or RB-SF-SAC failure.
The local source declares its three `ros::Timer` objects at global scope, and
the current official MARSIM `ubuntu20` source has the same pattern. Public
ROS1 reports #318, #720 and #2215 independently describe this class of late
ROS-object destruction and `boost::lock_error`; their consistent remedy is
deterministic destruction before ROS singleton teardown, not exception
suppression.

Docker reports a clean PID-1 exit status after the early termination. A
renderer compatibility patch must therefore remain separate from the
unresolved question of what initiates roslaunch shutdown. The next probe
catches termination signals on the verified roslaunch parent PID.

## Iteration 10: Trace the shutdown initiator in the roslaunch process

Inspection of Noetic `roslaunch` confirms three materially different ways to
reach teardown: a signal handler (`rl_signal` -> `pmon_shutdown` ->
`ProcessMonitor.shutdown`), the parent/runner stop path, or the monitor's own
required/all-process lifecycle path. The existing C++ GDB signal probe is not
sufficient, because it stops first on the diagnostic `SIGCONT` used to resume
the paused process.

The next controlled run therefore mounts a diagnostic-only `sitecustomize.py`
ahead of the Python path for the roslaunch front-end. It makes no source or
runtime change to ROS, C2, MARSIM, planners, controllers, dynamics, map,
vehicles, targets, QD, RL, RFG, or public interfaces. It writes event stacks
to the per-run evidence directory before and after all shutdown-related methods.

The first attempt (`c2-compat-shutdown-trace-1uav-v1`) is invalid and excluded
from diagnosis: a PowerShell interpolation error prefixed `roslaunch` with a
backslash, producing `command not found` and container exit code 127 before ROS
started. The runner command composition was corrected before any further C2
inference.

The corrected hook attempt (`c2-compat-shutdown-trace-1uav-v2`) is also
excluded: it changes the observed container exit from the normal early exit to
255 yet records only `trace.installed`, not a completed patch-install marker or
any shutdown event. It is therefore not a transparent observer on this ROS
Noetic image. The next signal probe instead fixes a concrete defect in the
existing GDB command: it now passes the harness-generated `SIGSTOP`/`SIGCONT`,
so the debugger remains attached to PID 1 until a real SIGINT, SIGTERM, or
SIGHUP is received.

## Iteration 11: Signal attribution with repaired PID-1 GDB probe

`c2-compat-roslaunch-signal-1uav-v3` uses the renderer-compatible workspace,
one upstream vehicle, no target, no selector, no public trigger, and no
QD/RL/RFG. The repaired GDB command ignores the harness's own SIGSTOP/SIGCONT
pair. It then catches a real `SIGTERM` at roslaunch PID 1 while C2 continues to
emit `wait for trigger` and frontier-computation lines. The signal has
`si_code=SI_USER` and appears as PID 0 inside the container namespace; Docker
records clean exit code 0.

This eliminates the claim that roslaunch independently stopped because the map
publisher finished. It does not yet identify the host sender. Because this
probe's `finally` forcibly removes its own container, an interrupted parent
runner remains the leading explanation. The next falsifying test separates
Docker start from the observer process completely: `-StartOnly -NoGdb` starts
the exact compatibility control and intentionally leaves it running; a later
independent observer checks it after at least 60 seconds.

## Iteration 12: Detached lifecycle result and invalid PID-1 witness

`c2-compat-detached-lifecycle-1uav-v1` used `-StartOnly -NoGdb`, so its
PowerShell runner returned without calling Docker inspection, stop, or remove.
An independent observer found the compatibility-only, one-UAV container had
nevertheless exited after about 17 seconds with Docker exit code 0 and no OOM
flag. The log records normal `map_pub` completion followed by
`ProcessMonitor.shutdown` and child SIGINT. This eliminates the runner's
`finally` as a necessary cause, but does not yet identify the actual shutdown
initiator.

The first PID-1 witness attempt is invalid. The wrapper enabled `set -u`
before sourcing Noetic, and `/opt/ros/noetic/setup.bash` read an undefined
`ROS_MASTER_URI`; it exited before starting roslaunch. This is a diagnostic
wrapper defect, not a C2 crash, a Docker permission failure, or an algorithm
failure. The wrapper was corrected to suspend `nounset` only while sourcing
ROS environments. The next minimal run uses the same C2 conditions and the
corrected observer.

## Iteration 13: WSL stderr handling defect in the witness runner

`pid1-signal-witness-1uav-v3` corrected the ROS setup issue and reached a
valid `roslaunch` child. Its 25-second Docker inspection reports `Running:
true`, `OOMKilled: false`, and a writable Windows bind mount for evidence.
The run is nevertheless excluded: the host's WSL command prints a benign
localhost/NAT notice to stderr. PowerShell promoted that stderr text to a
terminating `NativeCommandError` even though the WSL command had succeeded,
so the runner's `finally` removed the still-running test container before it
saved logs or event records.

This establishes a harness compatibility defect, not a filesystem permission,
cgroup, memory, Docker, ROS, or algorithm defect. The next run uses a wrapper
which records WSL standard output, standard error, and true exit code
separately; only a nonzero exit code can abort its observation window.

## Iteration 14: Valid shell-PID1 environment and permission control

`pid1-signal-witness-1uav-v4` is the first valid PID-1 witness. It used one
upstream C2/MARSIM UAV with the renderer timer-lifetime-only compatibility
build, no target, selector, QD, RL, RFG, or navigation trigger. At the full
35-second observation point it was still running; Docker reports no OOM, and
the PID-1 witness recorded no TERM, INT, or HUP. Docker events contain only
container create/start and the explicit read-only process snapshot; no kill,
die, or stop action occurred before observation ended.

The in-container snapshot independently confirms root execution, a writable
`/evidence` bind mount, readable `/workspace`, about 1.05 GB current memory
under a 12 GB limit, 101 processes under a 2048 limit, and zero `memory.events`
for `max`, `oom`, and `oom_kill`. Therefore permissions, cgroup limits,
ordinary Docker/WSL background execution, and an external generic signal are
not necessary explanations for the early exit. The evidence points instead to
a direct-roslaunch-PID1 lifecycle difference, which is tested next.

## Iteration 15: Direct roslaunch PID-1 control

`direct-roslaunch-pid1-1uav-v1` reuses the stderr-safe observer and removes
the shell witness, making the same roslaunch command Docker PID 1. It remains
running at 35 seconds, with no OOM and a Docker timeline containing only its
start event. Its C2 log has neither `ProcessMonitor.shutdown` nor
`boost::lock_error`. Thus Docker PID-1 treatment is not the cause. The former
early shutdown is now confined to the older diagnostic launch envelope or its
host invocation, whose additional ptrace/seccomp options and process handling
must be tested directly before altering C2 code.

## Iteration 16: Exact old-runner reproducibility control

`c2-compat-detached-lifecycle-1uav-v2` invoked the current old GDB runner in
its exact detached `-StartOnly -NoGdb` mode. It retained the previously
suspected `CAP_SYS_PTRACE` and `seccomp=unconfined` options as well as the same
image, compatibility workspace, launch command, `cubicle_office`, one MARSIM
vehicle, and limits. Independent inspection after more than 40 seconds reports
`Running: true`, `OOMKilled: false`, and no shutdown, signal, mutex, or
renderer exception in Docker logs. The container was then explicitly removed
as completed diagnostic work.

This eliminates the old runner's launch envelope and makes the single earlier
17-second exit non-reproducible. The remaining confirmed platform issue is
strictly the upstream renderer's timer destruction order *after a deliberate
ROS shutdown*, for which the isolated compatibility patch is valid. There is
no evidence that permissions, Docker/WSL resource control, C2 normal startup,
the map, vehicle dynamics, QD, RL, RFG, or the selector causes an early exit.

## Iteration 17: Two-UAV public-planning environment control

`c2-compat-2uav-public-trigger-control-v1` covers the realistic load missing
from the single-UAV controls: two upstream MARSIM vehicles in
`cubicle_office`, the public C2 `/move_base_simple/goal` trigger, and 35
seconds of post-trigger observation. It intentionally contains no target
truth, selector, QD, RL, RFG, or candidate intervention. The case summary
records `container_running_after_observation: true`, no OOM, an available
process snapshot, and complete Docker event/log capture. No shutdown or
renderer mutex error occurred before controlled cleanup.

This completes the environment audit. A stale WSL stderr warning and a
previously stranded Docker `strace` process were diagnostic-harness faults;
neither is a C2 runtime failure. The prior single early-exit record is not
reproducible under both one-UAV and two-UAV controls. C2 remains
`VALIDITY_NOT_READY` for separate benchmark-admission reasons, but normal
runtime stability is no longer the blocking reason. The only retained runtime
compatibility change is the narrow, source-audited renderer timer-lifetime
patch, required for clean ROS teardown.

## Iteration 18: Current host, permission, and interference recheck

The host currently has 54.44 GiB free on `C:` and 12.43 GiB free physical
memory. Docker is intentionally installed inside `Ubuntu-22.04` WSL rather
than on the Windows PowerShell `PATH`; Docker Engine 29.1.3 was healthy. The
only live Docker container before this check was an abandoned 212 MiB source
`grep` process. It had no mounts, GPU request, C2 process, or restart policy,
and was explicitly stopped.

`c2-environment-recheck-1uav-v1` then used the normal WSL Docker path,
one upstream MARSIM UAV, direct roslaunch PID 1, 8 CPUs, 12 GiB memory, 14 GiB
memory+swap, and 35 seconds of observation. Its C2 container was still
running at the observation boundary, `OOMKilled` was false, Docker recorded
only create/start events, and its logs continued producing native frontier
work. The workspace and evidence mounts were read-write in the live inspect;
the deliberately immutable launch and LKH inputs remained read-only.

This reproduces the previous environment conclusion on the current machine:
there is no evidence of a permission block, competing runtime, Docker/WSL OOM,
or a QD/RL/RFG interaction. The WSL stderr notice is a harness-interface risk,
not a simulation fault. `run_c2_native_gdb_probe.ps1` now routes its remaining
direct WSL calls through the stderr-safe `Invoke-Wsl` helper, preserving stderr
as evidence and treating only a nonzero exit code as failure. Disk capacity is
the remaining operational constraint: one high-fidelity C2 container at a time
is appropriate, and the 28.63 GiB reclaimable images plus 3.132 GiB stopped
containers must not be removed without a targeted pre-experiment cleanup plan.

## Iteration 19: Verify the repaired diagnostic entrypoint

`c2-wsl-helper-recheck-1uav-v1` ran the modified
`run_c2_native_gdb_probe.ps1` in `StartOnly + NoGdb` mode. It returned the
expected structured `DETACHED_CONTAINER_STARTED` result, with the newly
started C2 container explicitly inspected as `Running: true` and
`OOMKilled: false`. The container was then removed by its exact name because
this start-only run is diagnostic-only. The result verifies the wrapper change
on the actual WSL/Docker path; no QD, RL, RFG, target, selector, trajectory,
controller, planner, map, or vehicle behavior was changed.
