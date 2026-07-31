# Eliminated Hypotheses

## H-2: The overlay callback/state lifecycle is the sole cause of the C++ crash.

Eliminated on 2026-07-31 by `overlay-runtime-native-control-v1`. The control
launch set `c2_overlay_enabled:=false`, so it did not construct overlay
publishers/subscribers, did not create selector state, and did not start the
Python selector. It still emitted the same:

```text
boost::lock_error ... pthread_mutex_lock: Invalid argument
```

and exited before the native trigger. The result does not prove that overlay
code has no effect on timing or stability, but it rules out the claim that it
is the sole cause of this fatal runtime error.

## H-1: Detached visualization threads cause the native C2/MARSIM runtime crash.

Eliminated on 2026-07-31 by rebuilding the isolated overlay after replacing all
three FSM detached `visualize(...)` calls with synchronous calls, then running
`overlay-runtime-native-control-v2` with `c2_overlay_enabled:=false`. The
container still terminated before the native trigger with the same
`boost::lock_error`. The synchronous visualization mutation is not retained as
a fix candidate and will be precisely restored before later binary comparison.

## H-3: The runner falsely reported a crash during cleanup.

Eliminated on 2026-07-31 by `overlay-runtime-locked-native-control-v1`. Its
structured summary recorded `container_running_after_selector: false` before
the `finally` block stopped or removed the container, and the fatal exception
appeared in the captured roslaunch log before cleanup. The status is therefore
a genuine runtime failure, not an artifact of Docker shutdown.

## H-4: The two-agent CPU/PCL runtime requires the previously qualified 16-CPU budget.

Eliminated on 2026-07-31 by `overlay-runtime-locked-native-control-v2-16cpu`.
It changed only the locked-native container CPU allocation from 8 to 16 while
retaining the map, two drones, start positions, launch wrapper, memory/pid
limits, standalone public trigger, and 20-second observation. It still emitted
the same two `boost::lock_error` exceptions and had stopped before cleanup.

## H-5: The standalone public trigger's observer profile, callback load, or lifecycle is the cause of the C2 crash.

Eliminated on 2026-07-31 by two controlled locked-native runs with the same
public C2 start topic and no overlay. First,
`overlay-runtime-locked-native-profile-odom-cloud-v1` added only passive
odometry/point-cloud subscriptions and kept the trigger alive for 25 seconds
after publication. Its trigger observed both agents for the full window, while
the native C2 log still contained the same two fatal `boost::lock_error`
exceptions. Second,
`overlay-runtime-locked-native-profile-none-observe-v1` used no subscriptions
but held the trigger process alive for the same 25-second post-publication
window. The native container still died before trigger completion, with the
same exception recorded in the native log.

Therefore neither passive subscriptions nor the trigger process exiting soon
after publication is a necessary explanation for this runtime failure.

## H-6 is not confirmed

The first GDB implementation had a false-positive PID match. After fixing it,
v2 and v3 attached to both actual `exploration_node` executables before the
trigger, but captured no C++ throw. H-6 is therefore downgraded rather than
eliminated; the throwing process may be another ROS child or a shutdown path.

## Shutdown attribution is still open

The no-GDB control reproduced the stop and copied the ROS logs. Because the
logs show `ProcessMonitor.shutdown` followed by child SIGINT cleanup, the
lock-error text alone cannot yet be used as proof of an active planner crash.
The C2 runtime remains `VALIDITY_NOT_READY` until a clean runtime monitor
separates spontaneous exit, external stop, and cleanup-time abort.

## H-8: `pcl_render_node` is not the direct source of the observed exception.

Eliminated on 2026-07-31 by `c2-native-gdb-pcl-pretrigger-1uav-v1`. GDB
attached by the exact renderer executable path before any target, selector, or
public start trigger. It caught the real exception in the renderer main thread:

```text
__cxa_throw
boost::throw_exception<boost::lock_error>
ros::TimerManager<...>::remove
ros::Timer::Impl::stop / ~Impl
ros::Timer::~Timer
exit
```

The current official MARSIM `ubuntu20` source contains the same global
`ros::Timer` pattern (blob `18dbc6d45c0970305042fc5e96e5b73e4ad4d7af`). This
confirms a ROS1 teardown-order defect in `pcl_render_node`; it does not
identify what asks roslaunch to begin shutdown.

## H-11: The diagnostic runner's parent lifecycle is necessary for the shutdown.

Eliminated on 2026-07-31 by `c2-compat-detached-lifecycle-1uav-v1`. The
`-StartOnly -NoGdb` runner returned after starting the container and did not
inspect, stop, or remove it. The separately observed container nevertheless
exited after about 17 seconds with exit code 0. Its C2 log has `map_pub`
finish its normal 11 publishes, followed by `ProcessMonitor.shutdown` and
child SIGINT. Therefore the runner's cleanup path is not required for this
shutdown.

## Invalid diagnostic attempt: `c2-pid1-signal-witness-1uav-v1`

Excluded from all C2 and environment attribution. The diagnostic wrapper set
Bash `nounset` before sourcing `/opt/ros/noetic/setup.bash`; that upstream
setup script reads an initially undefined `ROS_MASTER_URI`, so the wrapper
exited with `ROS_MASTER_URI: unbound variable` before `roslaunch` began. The
wrapper now disables `nounset` only while sourcing ROS setup, then restores it.

## Invalid diagnostic attempt: `pid1-signal-witness-1uav-v3`

Excluded from shutdown attribution. It reached a valid C2 roslaunch start and
its 25-second container inspection recorded `Running: true`, but PowerShell
treated this host's non-fatal WSL localhost/NAT stderr notice as a terminating
native-command error. The runner entered its cleanup finally block and removed
the still-running container before it could save C2 logs or Docker events. The
witness and container were not the failure; the runner now records WSL stdout,
stderr, and exit code separately.

## H-12: A generic Docker/WSL/host termination signal is necessary for C2 to stop.

Eliminated for the minimally supervised shell-PID1 control by
`pid1-signal-witness-1uav-v4`. It ran one upstream MARSIM UAV for a full
35-second observation without target, selector, QD, RL, RFG, or trigger. The
PID-1 log contains no TERM/INT/HUP; Docker's event stream contains no kill,
die, or stop action; the end-of-window inspection is `Running: true` and
`OOMKilled: false`. The same run confirmed the evidence bind mount is writable
and the workspace readable, with no cgroup OOM or PID-limit events. This does
not eliminate a lifecycle difference specific to direct roslaunch as PID 1.

## H-13: Direct roslaunch PID 1 is necessary for early C2 shutdown.

Eliminated on 2026-07-31 by `direct-roslaunch-pid1-1uav-v1`. It differs from
the valid shell-PID1 control only by running the same roslaunch command
directly as container PID 1. At the same 35-second observation boundary it
remained running with no OOM and no Docker kill, die, or stop event. The old
direct-launch stop is therefore not explained by Docker PID-1 semantics.

## H-14: The old GDB-runner launch envelope is necessary for early C2 shutdown.

Eliminated on 2026-07-31 by `c2-compat-detached-lifecycle-1uav-v2`. The
current old runner in `-StartOnly -NoGdb` mode used its native
`CAP_SYS_PTRACE`, `seccomp=unconfined`, identical image, renderer-compatible
workspace, launch command, map, one vehicle, and resource limits. It remained
running beyond 40 seconds with no OOM or shutdown/mutex text in Docker logs.
The previous v1 early-exit record is not reproducible and is retired as causal
evidence; it must not be used to reject C2 or blame any method component.

## H-15: Current host permissions or another active environment block C2.

Eliminated on 2026-07-31 by `c2-environment-recheck-1uav-v1`. Windows
PowerShell lacks a Docker executable on `PATH`, but Docker is installed and
healthy inside `Ubuntu-22.04` WSL, which is the actual execution boundary used
by the runners. The WSL localhost/NAT stderr notice is non-fatal and must be
recorded separately from its exit code. Under the standard 8 CPU / 12 GiB
container limits, direct upstream C2/MARSIM roslaunch remained alive for the
full 35-second observation, with `OOMKilled: false` and only Docker create and
start events. The current workspace and evidence bind mounts were both
read-write; the LKH and launch inputs were intentionally read-only. No target,
selector, QD, RL, RFG, or public navigation trigger was present. Therefore a
host permission failure, generic WSL/Docker interference, or the small stale
diagnostic container is not a necessary explanation for the previous symptom.

The remaining unwrapped calls in `run_c2_native_gdb_probe.ps1` were changed to
the same stderr-safe WSL wrapper and validated by a `StartOnly + NoGdb` run.
It reported a structured running state rather than a false PowerShell failure.
