# Active Hypotheses

## H-6: A particular C2 exploration-node thread or object lifetime performs the invalid mutex operation.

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

## H-7: ROS shutdown or node-lifecycle cleanup reaches an invalid Boost mutex.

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
