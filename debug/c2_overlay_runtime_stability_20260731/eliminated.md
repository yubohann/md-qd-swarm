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
