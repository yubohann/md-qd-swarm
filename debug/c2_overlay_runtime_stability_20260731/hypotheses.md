# Hypotheses and Status

## H-6: A particular C2 exploration-node thread or object lifetime performs the invalid mutex operation. (Not supported; retired)

The same fatal `boost::lock_error` occurs in an unmodified locked-native C2
build after native planning begins. Overlay state, trigger subscriptions, CPU
allocation, and trigger-process lifetime have been separately eliminated. The
remaining actionable question is which exploration-node thread reaches the
throw and what owns the invalid mutex.

Test: attach GDB to both upstream `exploration_node` processes before publishing
C2's public start topic. Install `catch throw`, capture the throwing thread and
all-thread backtraces, then detach. If no GDB session catches a C++ throw while
the container still aborts with the documented exception, this hypothesis is
not supported by the instrumentation and the investigation must move to a
different observation method.

Confidence: medium-low after the v2/v3 GDB captures: both real exploration
nodes were attached before the trigger, but neither session caught a C++
throw. The hypothesis remains possible because the exception may be raised in
a child process or during shutdown.

## H-7: ROS shutdown or node-lifecycle cleanup reaches an invalid Boost mutex. (Resolved only as renderer teardown)

The no-GDB control reproduced the failure without overlay, selector, target,
or public trigger. Its per-node logs show roslaunch entering
`ProcessMonitor.shutdown`, followed by SIGINT cleanup and `pcl_render_node`
returning `-6`. The two lock-error strings may therefore belong to a
shutdown/cleanup path rather than active planner execution.

Test: add an exit-signal/child-process monitor that records Docker
`FinishedAt`, ROS launch shutdown cause, and all native child exit statuses
before cleanup. A clean 60-second no-trigger run must remain alive; an
externally requested shutdown must be distinguishable from an internal abort.

Confidence: medium.

## H-9: The roslaunch parent receives an external SIGINT/SIGTERM/SIGHUP before it initiates `ProcessMonitor.shutdown`. (Harness observation; retired)

The renderer GDB capture proves a timer-lifecycle exception during C++ process
exit, but it does not explain why roslaunch begins the overall exit sequence.

Test: attach GDB to the exact PID 1 command line for
`roslaunch /qualification/c2_native.launch` and catch SIGINT, SIGTERM, and
SIGHUP. Record `siginfo` and all threads. If no signal is caught while
`ProcessMonitor.shutdown` still appears, an internal ROS/XML-RPC shutdown path
becomes the primary candidate; if a signal is caught, identify its sender
before changing native code.

Confidence: medium.

## H-10: A `roslaunch` internal lifecycle path initiates shutdown without an incoming Unix termination signal. (Not supported; retired)

The compatibility run removes the renderer's known teardown exception, but the
overall launch still enters `ProcessMonitor.shutdown` after `map_pub` exits and
while all persistent C2/MARSIM nodes are still alive. The existing GDB signal
probe was not conclusive because GDB stopped on the instrumentation's own
`SIGCONT` before the later event.

Test: inject a diagnostic-only `sitecustomize.py` into the `roslaunch` Python
interpreter. It records stack traces for `ProcessMonitor.shutdown`,
`pmon_shutdown`, `rl_signal`, runner stop, parent stop, and monitor post-run.
If the first shutdown record's stack comes from `pmon_shutdown` or `rl_signal`,
H-9 is supported; if it comes from `ROSLaunchRunner.stop` or parent shutdown
without those functions, H-10 is supported and the caller can be traced. If no
trace record is written, this instrumentation path is invalid and must not be
used for attribution.

Confidence: medium.

## H-11: The diagnostic runner's parent lifecycle triggers its own `finally` cleanup, which sends Docker SIGTERM to roslaunch. (Eliminated)

The corrected PID-1 GDB probe caught a real SIGTERM while `exploration_node`
was still repeatedly reporting `wait for trigger`; Docker then records a clean
exit. The signal sender appears as PID 0 from inside the namespace, which is
consistent with Docker daemon delivery. The probe's `finally` owns a forced
container removal, so a host-side interruption of its PowerShell process could
explain both the signal and the timing.

Test: start the same 1-UAV renderer-compatible runtime using the runner's
`-StartOnly -NoGdb` mode, which returns after Docker start and deliberately does
not inspect, stop, or remove the container. In a separate command/process, wait
at least 60 seconds and inspect it. If it remains running, H-11 is strongly
supported and the former early exits are harness lifecycle artifacts. If it
still stops and the independent observer sees a genuine signal or crash, H-11
is eliminated.

Eliminated on 2026-07-31 by the detached `-StartOnly -NoGdb` control. The
runner returned immediately and deliberately performed neither inspection nor
cleanup, but the renderer-compatible 1-UAV container still exited after about
17 seconds with Docker exit code 0. Its log shows `map_pub` completing its
designed 11 publishes, followed by `ProcessMonitor.shutdown` and child SIGINT.
Thus the runner's `finally` is not a necessary cause of the stop. It may have
confounded earlier timing observations, but it cannot explain the independent
shutdown.

## H-12: An external signal reaches the C2 container PID 1 after `map_pub` exits. (Eliminated for the shell-PID1 control)

The repaired GDB probe captured a real SIGTERM at the roslaunch process while
the native nodes remained alive. A detached run independently shows that the
overall shutdown persists without the diagnostic runner owning cleanup. We
still need a non-debugger PID-1 record to distinguish an externally delivered
signal from a ROS-internal shutdown sequence that only appears externally as a
signal.

Test: run a shell PID-1 witness with one upstream vehicle, the
renderer-lifetime-only compatibility build, no target, selector, QD, RL, RFG,
or public trigger. It must log TERM/INT/HUP before forwarding to its unchanged
roslaunch child while an independent Docker event observer records the same
container. If no PID-1 signal is logged but roslaunch exits, H-12 is
eliminated in favor of internal ROS lifecycle investigation. If a signal is
logged, the time and Docker event record establish whether Docker reports a
matching stop action.

Eliminated for the minimal shell-PID1 control by
`pid1-signal-witness-1uav-v4`. It kept C2 running for the full 35-second
window, logged no TERM/INT/HUP at PID 1, and Docker recorded no kill, die, or
stop event during observation. This rules out a generic Docker/WSL/host signal
as the necessary cause in that control. It does not yet explain why the direct
roslaunch-PID1 configuration stops early.

## H-13: Direct `roslaunch` as Docker PID 1 has a distinct ROS/PID-1 lifecycle path. (Eliminated)

The detached direct-roslaunch control stopped after roughly 17 seconds, while
the otherwise equivalent shell-PID1 witness was alive at 35 seconds without a
termination signal. The only intentional distinction is whether roslaunch is
Docker PID 1 or a child supervised by the diagnostic shell. This may be a
ROS1/PID-1 lifecycle behavior, an internal parent-process shutdown path, or a
remaining direct-launch harness difference; it is not a QD/RL/RFG change.

Test: reuse the WSL-stderr-safe witness runner but launch the same C2 command
directly, without the shell wrapper. Compare Docker state, logs, cgroup
accounting, and event timeline at the same 35-second point. If it exits while
the shell-PID1 control survives, H-13 is supported and the next fix must be a
transparent C2 container entrypoint/lifecycle adapter. If it survives, the
prior direct-launch scripts contain another harness defect.

Eliminated on 2026-07-31 by `direct-roslaunch-pid1-1uav-v1`. With the same
map, one upstream MARSIM vehicle, renderer timer-lifetime-only compatibility
build, resource limits, no target, selector, QD, RL, RFG, or public trigger,
direct roslaunch PID 1 was still running after 35 seconds. Docker recorded no
kill, die, or stop event and no OOM. Therefore direct PID-1 status is not a
necessary cause of the earlier stop.

## H-14: The older GDB-runner launch envelope causes the early shutdown. (Eliminated)

The latest stderr-safe direct control and the shell-PID1 control both remain
alive, whereas the old `-StartOnly -NoGdb` control stopped early. Remaining
differences include the old runner's `SYS_PTRACE` capability, unconfined seccomp
profile, command composition, and the host invocation pattern that previously
interacted badly with WSL stderr and tracing. No C2 binary, map, vehicle,
planner, controller, target, QD, RL, or RFG difference is implicated.

Test: run the current old GDB runner exactly in `-StartOnly -NoGdb` mode with
the same compatibility workspace and one vehicle, then observe its detached
container independently for 35 seconds with the new stderr-safe observer. If
it stops while the direct control survives, compare the docker launch argument
sets and remove the offending diagnostic-only option. If it survives, the old
early exit was an external/harness timing artifact and its prior result is
retired.

Eliminated on 2026-07-31 by `c2-compat-detached-lifecycle-1uav-v2`. It reused
the old runner's actual `-StartOnly -NoGdb` envelope, including
`CAP_SYS_PTRACE`, `seccomp=unconfined`, the identical compatibility workspace,
image, launch command, map, vehicle, and resource limits. It remained running
for more than 40 seconds with no OOM, shutdown, signal, `boost::lock_error`,
or container exit. The older v1 early-stop observation is non-reproducible and
cannot support a C2 runtime-stability claim.

## H-15: A current host permission or competing environment blocks normal C2 startup. (Eliminated)

The Windows PowerShell session cannot resolve `docker` directly, and WSL emits
a localhost/NAT notice on stderr. Either observation could be mistaken for an
environmental block. The falsifying control must run Docker from the Ubuntu
WSL distribution where it is installed, inspect the live container and Docker
event stream, and leave every C2 method component disabled.

Test: start one upstream C2/MARSIM UAV with the renderer-lifetime-only
compatibility build, direct `roslaunch` PID 1, 8 CPUs, 12 GiB memory and a
35-second observation. If Docker reports a stop, OOM, invalid writable bind
mount, or C2 mutex error before the observation ends, H-15 survives. If it is
still running with only create/start events, permissions and background
interference are not necessary causes.

Eliminated on 2026-07-31 by `c2-environment-recheck-1uav-v1`: Docker was
available as `/usr/bin/docker` inside `Ubuntu-22.04`; the container remained
`Running: true` with `OOMKilled: false` after 35 seconds; the event stream
contained only create/start; and its `/workspace` and `/evidence` mounts were
present with read-write access. The test had no target, selector, QD, RL, RFG,
or public navigation trigger. A stale 212 MiB `grep` diagnostic container was
also removed and had no workspace mount, GPU request, or C2 process.

The repaired GDB entrypoint was separately validated by
`c2-wsl-helper-recheck-1uav-v1` in `StartOnly + NoGdb` mode. It returned the
structured `DETACHED_CONTAINER_STARTED` summary under PowerShell's normal
error policy, then the explicitly named diagnostic container was inspected as
running and removed. This confirms the remaining direct WSL calls no longer
turn the host's stderr notice into a false launch failure.

## Closure

There is no remaining active hypothesis that C2 normal startup, its two-UAV
public planning path, Windows bind permissions, Docker/WSL resource controls,
or the method stack causes an early shutdown. Earlier H-6/H-9/H-10 observations
remain in this file for auditability but are retired because clean controls no
longer reproduce the claimed startup failure. The confirmed, bounded issue is
H-7's upstream ROS1 renderer timer destruction defect on deliberate process
teardown; the compatibility patch addresses exactly that lifetime ordering.
