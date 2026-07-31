param(
    [Parameter(Mandatory = $true)][string]$CaseId,
    [ValidateSet('cubicle_office')][string]$Map = 'cubicle_office',
    [ValidateRange(1, 2)][int]$Agents = 2,
    [ValidateRange(2, 16)][int]$Cpus = 8,
    [ValidateRange(4, 14)][int]$MemoryGb = 12,
    [ValidateRange(6, 18)][int]$MemorySwapGb = 14,
    [ValidateRange(256, 4096)][int]$PidsLimit = 2048,
    [ValidateRange(8, 30)][int]$WarmupSeconds = 12,
    [ValidateRange(5, 45)][int]$PostTriggerObserveSeconds = 20,
    [bool]$PublishStartTrigger = $false,
    [ValidateSet('locked_native', 'overlay_renderer_compat')][string]$RuntimeBuild = 'locked_native',
    [ValidateSet('ExplorationThrow', 'PclRenderThrow', 'RoslaunchSignal')][string]$GdbTarget = 'ExplorationThrow',
    [switch]$TraceRoslaunchShutdown,
    [switch]$StartOnly,
    [switch]$NoGdb
)

$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion.Major -ge 7) {
    $PSNativeCommandUseErrorActionPreference = $false
}
$AttachGdb = -not [bool]$NoGdb
if ($StartOnly -and $AttachGdb) {
    throw 'StartOnly requires -NoGdb so the detached control has no debugger parent process.'
}

function Write-Utf8NoBom([string]$Path, [object]$Content) {
    $value = if ($Content -is [string]) { $Content } else { $Content | ConvertTo-Json -Depth 12 }
    [System.IO.File]::WriteAllText($Path, $value, [System.Text.UTF8Encoding]::new($false))
}

function Convert-ToWslPath([string]$Path) {
    $resolved = (Resolve-Path -LiteralPath $Path).Path
    $drive = $resolved.Substring(0, 1).ToLowerInvariant()
    $tail = $resolved.Substring(2).Replace('\', '/')
    return "/mnt/$drive$tail"
}

function Invoke-Wsl([string[]]$Arguments) {
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $stderrPath = [System.IO.Path]::GetTempFileName()
    try {
        # WSL emits a non-fatal localhost/NAT notice on stderr on this host.
        # Keep it separate so an empty `docker ps` cannot be mistaken for an
        # active C2 container.
        $stdout = & wsl.exe @Arguments 2> $stderrPath
        $exitCode = $LASTEXITCODE
        $stderr = [System.IO.File]::ReadAllLines($stderrPath)
        return [PSCustomObject]@{ Output = @($stdout); ErrorOutput = @($stderr); ExitCode = $exitCode }
    } finally {
        Remove-Item -LiteralPath $stderrPath -Force -ErrorAction SilentlyContinue
        $ErrorActionPreference = $previousPreference
    }
}

function Get-GitHeadOrUnknown([string]$Path) {
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $value = (& git -C $Path rev-parse HEAD 2>$null) -join ''
        if ($LASTEXITCODE -eq 0 -and -not [string]::IsNullOrWhiteSpace($value)) {
            return $value.Trim()
        }
        return 'unknown'
    } finally {
        $ErrorActionPreference = $previousPreference
    }
}

function Save-ContainerState([string]$Label) {
    $inspect = Invoke-Wsl @('-e', 'docker', 'inspect', $container)
    $outputPath = Join-Path $evidence ("container-state-" + $Label + '.json')
    $capturedAt = [DateTimeOffset]::UtcNow.ToString('o')
    if ($inspect.ExitCode -ne 0) {
        Write-Utf8NoBom $outputPath ([ordered]@{
            captured_at_utc = $capturedAt
            inspect_exit_code = $inspect.ExitCode
            inspect_stderr = @($inspect.ErrorOutput)
            state = $null
        })
        return [ordered]@{
            captured_at_utc = $capturedAt
            inspect_exit_code = $inspect.ExitCode
            state = $null
        }
    }

    $raw = @($inspect.Output) -join "`n"
    $decoded = $raw | ConvertFrom-Json
    $state = $decoded[0].State
    $summary = [ordered]@{
        captured_at_utc = $capturedAt
        inspect_exit_code = $inspect.ExitCode
        state = [ordered]@{
            status = $state.Status
            running = [bool]$state.Running
            paused = [bool]$state.Paused
            restarting = [bool]$state.Restarting
            oom_killed = [bool]$state.OOMKilled
            dead = [bool]$state.Dead
            pid = $state.Pid
            exit_code = $state.ExitCode
            error = $state.Error
            started_at = $state.StartedAt
            finished_at = $state.FinishedAt
        }
        raw_inspect = $decoded
    }
    Write-Utf8NoBom $outputPath $summary
    return $summary
}

function Save-ProcessSnapshot([string]$Label) {
    # When ROS has already torn down its PID namespace, a Docker exec client
    # can block on this Windows/WSL host.  This evidence probe must report that
    # condition rather than prevent its own summary and cleanup from running.
    $snapshot = Invoke-Wsl @('-e', 'timeout', '12s', 'docker', 'exec', $container, 'bash', '-lc', 'ps -eo pid=,ppid=,stat=,etimes=,args=')
    $snapshotPath = Join-Path $evidence ("process-snapshot-" + $Label + '.txt')
    (@($snapshot.Output) + @($snapshot.ErrorOutput)) | Set-Content -LiteralPath $snapshotPath -Encoding utf8
    return [ordered]@{
        label = $Label
        exit_code = $snapshot.ExitCode
        available = ($snapshot.ExitCode -eq 0)
        file = [System.IO.Path]::GetFileName($snapshotPath)
    }
}

function Save-DockerEvents([DateTimeOffset]$Since, [string]$Label) {
    $until = [DateTimeOffset]::UtcNow
    # Bound event collection for the same reason as process snapshots.  A
    # timeout is a diagnostic result, not a reason to abandon the run record.
    $events = Invoke-Wsl @('-e', 'timeout', '12s', 'docker', 'events', '--since', $Since.ToUnixTimeSeconds(), '--until', $until.ToUnixTimeSeconds(), '--filter', "container=$container", '--format', '{{json .}}')
    $eventsPath = Join-Path $evidence ("docker-events-" + $Label + '.jsonl')
    (@($events.Output) + @($events.ErrorOutput)) | Set-Content -LiteralPath $eventsPath -Encoding utf8
    return [ordered]@{
        since_utc = $Since.ToString('o')
        until_utc = $until.ToString('o')
        exit_code = $events.ExitCode
        timed_out = ($events.ExitCode -eq 124)
        file = [System.IO.Path]::GetFileName($eventsPath)
    }
}

if ($CaseId -notmatch '^[A-Za-z0-9_-]{1,100}$') {
    throw 'CaseId must be an ASCII identifier containing only letters, digits, underscore, or hyphen'
}

$root = Split-Path -Parent $PSScriptRoot
$lockedBuild = Join-Path (Join-Path (Split-Path -Parent $root) 'aerocity-method') 'external\build\c2-explorer-docker'
$compatOverlay = Join-Path $root 'external\overlays\c2-rfg-overlay'
$workspace = if ($RuntimeBuild -eq 'locked_native') { $lockedBuild } else { $compatOverlay }
$launch = Join-Path $root 'configs\external\c2_container\open_plan_office_cpu_2uav.launch'
$trigger = Join-Path $root 'scripts\external_smoke_helpers\c2_overlay_trigger.py'
$shutdownTraceHook = Join-Path $root 'scripts\external_smoke_helpers\c2_roslaunch_shutdown_trace'
$node = Join-Path $workspace 'devel\lib\exploration_manager\exploration_node'
$rendererNode = Join-Path $workspace 'devel\lib\local_sensing_node\pcl_render_node'
$rendererSource = Join-Path $workspace 'src\MARSIM\local_sensing\src\pointcloud_render_node.cpp'
# C2's build does not produce LKH; retain the separately locked executable for
# both the upstream and renderer-compatibility controls.  It is mounted
# read-only and no solver source or behaviour changes between arms.
$lkh = Join-Path $lockedBuild 'external-tools\LKH'
$evidence = Join-Path $root ('reports\benchmark-qualification\c2\' + $CaseId)
$image = 'aerocity/c2-noetic-deps:gdb-20260731'

foreach ($path in @($workspace, $launch, $trigger, $node, $rendererNode, $rendererSource, $lkh)) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Required native C2 artifact is missing: $path" }
}
if ($TraceRoslaunchShutdown -and -not (Test-Path -LiteralPath (Join-Path $shutdownTraceHook 'sitecustomize.py'))) {
    throw "Required roslaunch shutdown trace hook is missing: $shutdownTraceHook"
}
if (Test-Path -LiteralPath $evidence) { throw "Evidence directory already exists: $evidence" }
New-Item -ItemType Directory -Path $evidence | Out-Null

$gdbCommandPath = Join-Path $evidence 'catch-event.gdb'
$gdbCommand = if ($GdbTarget -eq 'RoslaunchSignal') {
@'
set pagination off
set print thread-events off
set print pretty on
set confirm off
handle SIGINT stop print pass
handle SIGTERM stop print pass
handle SIGHUP stop print pass
handle SIGSTOP nostop noprint pass
handle SIGCONT nostop noprint pass
catch signal SIGINT SIGTERM SIGHUP
commands
  silent
  echo === SHUTDOWN_SIGNAL_CAUGHT ===\n
  p $_siginfo
  bt full
  echo === ALL_THREADS ===\n
  thread apply all bt full
  echo === END_SHUTDOWN_SIGNAL ===\n
  detach
  quit
end
shell while [ ! -f /evidence/gdb-resume ]; do sleep 0.05; done
continue
'@
} else {
@'
set pagination off
set print thread-events off
set print pretty on
set confirm off
handle SIGINT nostop noprint pass
handle SIGTERM nostop noprint pass
handle SIGSTOP nostop noprint pass
handle SIGCONT nostop noprint pass
catch throw
commands
  silent
  echo === CXX_THROW_CAUGHT ===\n
  bt full
  echo === ALL_THREADS ===\n
  thread apply all bt full
  echo === END_CXX_THROW ===\n
  detach
  quit
end
shell while [ ! -f /evidence/gdb-resume ]; do sleep 0.05; done
continue
'@
}
$gdbCommand | Set-Content -LiteralPath $gdbCommandPath -Encoding ascii

$active = Invoke-Wsl @('-e', 'docker', 'ps', '--filter', 'name=aerocity-c2-runtime-', '--format', '{{.Names}}')
if ($active.ExitCode -ne 0) { throw 'Unable to inspect active C2 runtime containers' }
if (($active.Output -join '').Trim()) { throw "Another C2 runtime container is running: $($active.Output -join '')" }

$container = 'aerocity-c2-gdb-' + $CaseId
$existing = Invoke-Wsl @('-e', 'docker', 'ps', '-a', '--filter', "name=^/$container$", '--format', '{{.Names}}')
if ($existing.ExitCode -ne 0) { throw 'Unable to inspect reserved GDB probe container names' }
if (($existing.Output -join '').Trim()) { throw "Container name is already reserved: $container" }

$workspaceWsl = Convert-ToWslPath $workspace
$launchWsl = Convert-ToWslPath $launch
$triggerWsl = Convert-ToWslPath $trigger
$lkhWsl = Convert-ToWslPath $lkh
$evidenceWsl = Convert-ToWslPath $evidence
$shutdownTraceHookWsl = if ($TraceRoslaunchShutdown) { Convert-ToWslPath $shutdownTraceHook } else { $null }
$launchArgs = @(
    "map_model:=$Map",
    "drone_num:=$Agents",
    'init_1_x:=-13.5', 'init_1_y:=0', 'init_1_z:=1',
    'max_vel:=2.0', 'max_acc:=2.0'
)
if ($Agents -ge 2) {
    $launchArgs += @('init_2_x:=-13.5', 'init_2_y:=-1', 'init_2_z:=1')
}
$shutdownTraceEnvironment = if ($TraceRoslaunchShutdown) {
    'export C2_ROSLAUNCH_SHUTDOWN_TRACE=/evidence/roslaunch-shutdown-stack.log; export PYTHONPATH=/diagnostic:${PYTHONPATH:-}; '
} else {
    ''
}
$launchCommand = 'source /opt/ros/noetic/setup.bash && source /workspace/devel/setup.bash && ' + $shutdownTraceEnvironment + 'roslaunch /qualification/c2_native.launch ' + ($launchArgs -join ' ')

$sourceIdentity = [ordered]@{
    schema_version = 'c2-native-gdb-probe-v4'
    runtime_build = $RuntimeBuild
    image = $image
    workspace = (Resolve-Path -LiteralPath $workspace).Path
    upstream_base_commit = (Get-GitHeadOrUnknown $workspace)
    exploration_node_sha256 = (Get-FileHash -LiteralPath $node -Algorithm SHA256).Hash.ToLowerInvariant()
    pcl_render_node_sha256 = (Get-FileHash -LiteralPath $rendererNode -Algorithm SHA256).Hash.ToLowerInvariant()
    pcl_render_source_sha256 = (Get-FileHash -LiteralPath $rendererSource -Algorithm SHA256).Hash.ToLowerInvariant()
    renderer_timer_lifetime = $(if ($RuntimeBuild -eq 'overlay_renderer_compat') { 'three_ros_timers_are_main_scope_locals' } else { 'upstream_global_timer_declarations' })
    launch_sha256 = (Get-FileHash -LiteralPath $launch -Algorithm SHA256).Hash.ToLowerInvariant()
    trigger_sha256 = (Get-FileHash -LiteralPath $trigger -Algorithm SHA256).Hash.ToLowerInvariant()
    gdb_command_sha256 = (Get-FileHash -LiteralPath $gdbCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()
    roslaunch_shutdown_trace_enabled = [bool]$TraceRoslaunchShutdown
    roslaunch_shutdown_trace_hook_sha256 = $(if ($TraceRoslaunchShutdown) { (Get-FileHash -LiteralPath (Join-Path $shutdownTraceHook 'sitecustomize.py') -Algorithm SHA256).Hash.ToLowerInvariant() } else { $null })
    attach_gdb = $AttachGdb
    gdb_target = $(if ($AttachGdb) { $GdbTarget } else { 'NONE' })
    agents = $Agents
    control_contract = $(if ($RuntimeBuild -eq 'locked_native') {
        'Upstream locked C2/MARSIM only; optional gdb root-cause instrumentation attaches before the public start trigger. No overlay, target truth, candidate, QD, RL, RFG, trajectory, map, controller, or dynamics change is made.'
    } else {
        'C2/MARSIM compatibility control. The separately-built overlay changes only pcl_render_node timer destruction order; it does not alter planner, controller, dynamics, map, vehicle count, target truth, candidate, QD, RL, RFG, trajectory, or public start interface.'
    })
}
Write-Utf8NoBom (Join-Path $evidence 'source-identity.json') $sourceIdentity

$dockerArgs = @(
    '-e', 'docker', 'run', '-d',
    '--name', $container,
    '--cap-add=SYS_PTRACE',
    '--security-opt', 'seccomp=unconfined',
    '--cpus', $Cpus,
    '--memory', "${MemoryGb}g",
    '--memory-swap', "${MemorySwapGb}g",
    '--pids-limit', $PidsLimit,
    '--mount', "type=bind,src=$workspaceWsl,dst=/workspace",
    '--mount', "type=bind,src=$lkhWsl,dst=/usr/local/bin/LKH,readonly",
    '--mount', "type=bind,src=$launchWsl,dst=/qualification/c2_native.launch,readonly",
    '--mount', "type=bind,src=$triggerWsl,dst=/qualification/c2_overlay_trigger.py,readonly",
    '--mount', "type=bind,src=$evidenceWsl,dst=/evidence",
    $(if ($TraceRoslaunchShutdown) { @('--mount', "type=bind,src=$shutdownTraceHookWsl,dst=/diagnostic,readonly") }),
    $image, 'bash', '-lc', $launchCommand
)
$containerStart = Invoke-Wsl $dockerArgs
$containerId = $containerStart.Output
if ($containerStart.ExitCode -ne 0) { throw 'Failed to start the native C2 GDB container' }
Write-Utf8NoBom (Join-Path $evidence 'container-start.stderr.log') ($containerStart.ErrorOutput -join "`n")

try {
    $containerInspectResult = Invoke-Wsl @('-e', 'docker', 'inspect', $container)
    if ($containerInspectResult.ExitCode -ne 0) { throw 'Unable to inspect the native C2 GDB container after start' }
    Write-Utf8NoBom (Join-Path $evidence 'container-inspect.json') ($containerInspectResult.Output -join "`n")
    Write-Utf8NoBom (Join-Path $evidence 'container-inspect.stderr.log') ($containerInspectResult.ErrorOutput -join "`n")
    $containerInspect = Get-Content -LiteralPath (Join-Path $evidence 'container-inspect.json') -Raw | ConvertFrom-Json
    $containerStartedAt = [DateTimeOffset]::Parse($containerInspect[0].State.StartedAt)
    $containerStateAfterStart = Save-ContainerState 'after-start'
    if ($StartOnly) {
        $summary = [ordered]@{
            schema_version = 'c2-native-gdb-probe-v4'
            case_id = $CaseId
            map = $Map
            agents = $Agents
            runtime_build = $RuntimeBuild
            container = $container
            container_id = ($containerId -join '').Trim()
            attach_gdb = $false
            start_only = $true
            container_state_after_start = $containerStateAfterStart.state
            status = 'DETACHED_CONTAINER_STARTED'
            claim_limit = 'Detached lifecycle control only. No C2 goal, target, selector, QD, RL, RFG, trajectory, map, controller, or dynamics change is made. A later independent observer owns any inspection and cleanup.'
        }
        Write-Utf8NoBom (Join-Path $evidence 'case-summary.json') $summary
        Write-Output ($summary | ConvertTo-Json -Compress)
        return
    }
    if ($AttachGdb) {
    $pidDeadline = [DateTime]::UtcNow.AddSeconds(18)
    $nodePids = @()
    $gdbTargetLabel = switch ($GdbTarget) {
        'ExplorationThrow' { 'exploration_node'; break }
        'PclRenderThrow' { 'pcl_render_node'; break }
        'RoslaunchSignal' { 'roslaunch'; break }
    }
    $gdbTargetExecutable = switch ($GdbTarget) {
        'ExplorationThrow' { '/workspace/devel/lib/exploration_manager/exploration_node'; break }
        'PclRenderThrow' { '/workspace/devel/lib/local_sensing_node/pcl_render_node'; break }
        default { $null }
    }
    $expectedGdbTargets = if ($GdbTarget -eq 'RoslaunchSignal') { 1 } else { $Agents }
    do {
        $snapshotResult = Save-ProcessSnapshot 'before-attach'
        if ($GdbTarget -eq 'RoslaunchSignal') {
            # PID 1 is the foreground roslaunch process in this probe. Verify
            # its command line rather than blindly attaching to an arbitrary
            # Python child such as rosmaster.
            $pidResult = Invoke-Wsl @('-e', 'docker', 'exec', $container, 'bash', '-lc', "if tr '\000' ' ' < /proc/1/cmdline 2>/dev/null | grep -Fq '/opt/ros/noetic/bin/roslaunch /qualification/c2_native.launch'; then printf '1\n'; fi")
        } else {
            # Linux stores \`comm\` in a 15-character field, so \`pgrep -x\`
            # cannot reliably identify \`exploration_node\`. Match the exact
            # executable path in /proc for both supported native binaries.
            $findCommand = "target='$gdbTargetExecutable'; for proc in /proc/[0-9]*; do exe=`$(readlink `"`$proc/exe`" 2>/dev/null || true); if [ `"`$exe`" = `"`$target`" ]; then basename `"`$proc`"; fi; done"
            $pidResult = Invoke-Wsl @('-e', 'docker', 'exec', $container, 'bash', '-lc', $findCommand)
        }
        $nodePids = @($pidResult.Output | ForEach-Object { $_.ToString().Trim() } | Where-Object { $_ -match '^\d+$' })
            if ($nodePids.Count -eq $expectedGdbTargets) { break }
        Start-Sleep -Milliseconds 300
    } while ([DateTime]::UtcNow -lt $pidDeadline)
        if ($nodePids.Count -ne $expectedGdbTargets) {
            throw "Expected exactly $expectedGdbTargets $gdbTargetLabel process(es) before probe continuation; observed: $($nodePids -join ', ')"
    }
    # Freeze the selected native process(es) immediately after discovery. This
    # prevents a pre-trigger failure from racing the catchpoint installation.
    # It is root-cause instrumentation only and is never used for benchmark
    # timing, planning, controller, dynamics, QD, RL, or RFG conclusions.
    $nodePidList = $nodePids -join ' '
    $stopResult = Invoke-Wsl @('-e', 'docker', 'exec', $container, 'bash', '-lc', "kill -STOP $nodePidList")
    if ($stopResult.ExitCode -ne 0) { throw "Unable to pause $gdbTargetLabel process(es) before GDB attach" }
    Write-Utf8NoBom (Join-Path $evidence 'gdb-target-pids.json') ([ordered]@{ target = $GdbTarget; process_label = $gdbTargetLabel; pids = @($nodePids); paused_before_attach = $true; attached_before_trigger = $true })
    # The shared command file waits on /evidence/gdb-resume, so all catchpoints
    # are installed before any selected target continues.

    for ($index = 0; $index -lt $nodePids.Count; $index++) {
        $nodePid = $nodePids[$index]
        $agent = $index + 1
        $gdbShell = "gdb -q -p $nodePid -x /evidence/catch-event.gdb > /evidence/gdb-target-$agent.log 2>&1; status=`$?; echo `$status > /evidence/gdb-target-$agent.exit.txt; exit `$status"
        $attached = Invoke-Wsl @('-e', 'docker', 'exec', '-d', $container, 'bash', '-lc', $gdbShell)
        if ($attached.ExitCode -ne 0) { throw "Failed to start gdb for $gdbTargetLabel PID $nodePid" }
    }

    $attachDeadline = [DateTime]::UtcNow.AddSeconds(12)
    do {
        $attachedLogs = @(Get-ChildItem -LiteralPath $evidence -Filter 'gdb-target-*.log' -ErrorAction SilentlyContinue | Where-Object { (Get-Content -LiteralPath $_.FullName -Raw -ErrorAction SilentlyContinue) -match 'Catchpoint 1' })
            if ($attachedLogs.Count -eq $expectedGdbTargets) { break }
        Start-Sleep -Milliseconds 250
    } while ([DateTime]::UtcNow -lt $attachDeadline)
        if ($attachedLogs.Count -ne $expectedGdbTargets) { throw "GDB did not attach to all $expectedGdbTargets $gdbTargetLabel process(es) before the probe continued" }
    $continueResult = Invoke-Wsl @('-e', 'docker', 'exec', $container, 'bash', '-lc', "kill -CONT $nodePidList")
    if ($continueResult.ExitCode -ne 0) { throw "Unable to resume $gdbTargetLabel process(es) after GDB attach" }
    New-Item -ItemType File -Path (Join-Path $evidence 'gdb-resume') | Out-Null
    } else {
        $noGdbSnapshot = Save-ProcessSnapshot 'no-gdb'
    }

    # The requested warmup is measured from Docker start, not from after the
    # debugger attaches. That preserves the native initialization boundary
    # while avoiding a second long wait that can miss a pre-trigger failure.
    $warmupDeadline = $containerStartedAt.AddSeconds($WarmupSeconds)
    $remainingWarmupMilliseconds = [int][Math]::Ceiling(($warmupDeadline - [DateTimeOffset]::UtcNow).TotalMilliseconds)
    if ($remainingWarmupMilliseconds -gt 0) { Start-Sleep -Milliseconds $remainingWarmupMilliseconds }

    $preTriggerState = Invoke-Wsl @('-e', 'docker', 'inspect', $container, '--format', '{{.State.Running}}')
    if ($preTriggerState.ExitCode -ne 0) { throw 'Unable to inspect the native C2 container before the public trigger' }
    $preTriggerRunning = ($preTriggerState.Output -join '').Trim() -eq 'true'
    if (-not $preTriggerRunning -and $PublishStartTrigger) { throw 'C2 container exited before the public trigger; inspect roslaunch.log.' }
    if ($PublishStartTrigger) {
        $triggerCommand = "source /opt/ros/noetic/setup.bash && source /workspace/devel/setup.bash && python3 /qualification/c2_overlay_trigger.py --case-id '$CaseId' --wait-seconds 0 --subscriber-profile none --post-publish-observe-seconds 0 --output /evidence/native-trigger.json --completion-output /evidence/native-trigger-complete.json"
        $triggerResult = Invoke-Wsl @('-e', 'docker', 'exec', $container, 'bash', '-lc', $triggerCommand)
        (@($triggerResult.Output) + @($triggerResult.ErrorOutput)) | Set-Content -LiteralPath (Join-Path $evidence 'trigger-output.log') -Encoding utf8
        if ($triggerResult.ExitCode -ne 0) { throw "Public C2 trigger failed with exit code $($triggerResult.ExitCode)" }
    } else {
        Write-Utf8NoBom (Join-Path $evidence 'native-trigger.json') ([ordered]@{ status = 'NOT_PUBLISHED_PRETRIGGER_GDB_PROBE'; claim_limit = 'No C2 navigation goal was published in this root-cause probe.' })
    }

    Start-Sleep -Seconds $PostTriggerObserveSeconds
    $containerStateAfterObserve = Save-ContainerState 'after-observation'
    $processSnapshotAfterObserve = Save-ProcessSnapshot 'after-observation'
    $dockerEvents = Save-DockerEvents $containerStartedAt 'through-observation'
    $running = [bool]$containerStateAfterObserve.state.running
    $oomKilled = [bool]$containerStateAfterObserve.state.oom_killed
    $gdbLogs = Get-ChildItem -LiteralPath $evidence -Filter 'gdb-target-*.log' -ErrorAction SilentlyContinue | ForEach-Object {
        $content = Get-Content -LiteralPath $_.FullName -Raw
        [ordered]@{ file = $_.Name; caught_throw = ($content -match 'CXX_THROW_CAUGHT'); caught_shutdown_signal = ($content -match 'SHUTDOWN_SIGNAL_CAUGHT') }
    }
    $summary = [ordered]@{
        schema_version = 'c2-native-gdb-probe-v4'
        case_id = $CaseId
        map = $Map
        agents = $Agents
        runtime_build = $RuntimeBuild
        container = $container
        container_id = ($containerId -join '').Trim()
        resource_limits = @{ cpus = $Cpus; memory_gb = $MemoryGb; memory_swap_gb = $MemorySwapGb; pids = $PidsLimit }
        warmup_seconds = $WarmupSeconds
        post_trigger_observe_seconds = $PostTriggerObserveSeconds
        publish_start_trigger = $PublishStartTrigger
        roslaunch_shutdown_trace_enabled = [bool]$TraceRoslaunchShutdown
        attach_gdb = $AttachGdb
        gdb_target = $(if ($AttachGdb) { $GdbTarget } else { 'NONE' })
        processes_gated_until_all_gdb_sessions_ready = $AttachGdb
        container_running_after_observation = $running
        oom_killed = $oomKilled
        container_state_after_start = $containerStateAfterStart.state
        container_state_after_observation = $containerStateAfterObserve.state
        process_snapshot_after_observation = $processSnapshotAfterObserve
        docker_events = $dockerEvents
        gdb = @($gdbLogs)
        status = $(if (-not $AttachGdb -and $running) { 'NO_GDB_CONTAINER_STILL_RUNNING' } elseif (-not $AttachGdb) { 'NO_GDB_PROCESS_EXITED' } elseif (@($gdbLogs | Where-Object { $_.caught_shutdown_signal }).Count -gt 0) { 'SHUTDOWN_SIGNAL_CAPTURED' } elseif (-not $oomKilled -and @($gdbLogs | Where-Object { $_.caught_throw }).Count -gt 0) { 'THROW_CAPTURED' } elseif ($running) { 'NO_EVENT_CAPTURED' } else { 'PROCESS_EXITED_WITHOUT_GDB_EVENT_CAPTURE' })
        claim_limit = 'Root-cause instrumentation only. This is not a planner, controller, dynamics, benchmark, QD, RL, RFG, or performance experiment.'
    }
    Write-Utf8NoBom (Join-Path $evidence 'case-summary.json') $summary
    Write-Output ($summary | ConvertTo-Json -Compress)
}
catch {
    Write-Utf8NoBom (Join-Path $evidence 'runner-error.json') ([ordered]@{
        schema_version = 'c2-native-gdb-probe-v4'
        case_id = $CaseId
        runtime_build = $RuntimeBuild
        error = $_.Exception.Message
    })
    throw
}
finally {
    if (-not $StartOnly) {
        $previousPreference = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        try {
            $containerStateBeforeCleanup = Save-ContainerState 'before-cleanup'
            $dockerEventsBeforeCleanup = Save-DockerEvents $containerStartedAt 'before-cleanup'
            $logs = Invoke-Wsl @('-e', 'timeout', '25s', 'docker', 'logs', $container)
            (@($logs.Output) + @($logs.ErrorOutput)) | Set-Content -LiteralPath (Join-Path $evidence 'roslaunch.log') -Encoding utf8
            $rosLogCopy = Invoke-Wsl @('-e', 'timeout', '25s', 'docker', 'cp', ($container + ':/root/.ros/log'), ($evidenceWsl + '/ros-log'))
            Write-Utf8NoBom (Join-Path $evidence 'cleanup-status.json') ([ordered]@{
                docker_logs_exit_code = $logs.ExitCode
                docker_ros_log_copy_exit_code = $rosLogCopy.ExitCode
                container_state_before_cleanup = $containerStateBeforeCleanup.state
                docker_events_before_cleanup = $dockerEventsBeforeCleanup
            })
            $removed = Invoke-Wsl @('-e', 'timeout', '25s', 'docker', 'rm', '-f', $container)
            $cleanup = Get-Content -LiteralPath (Join-Path $evidence 'cleanup-status.json') -Raw | ConvertFrom-Json
            $cleanup | Add-Member -NotePropertyName docker_remove_exit_code -NotePropertyValue $removed.ExitCode
            Write-Utf8NoBom (Join-Path $evidence 'cleanup-status.json') $cleanup
        } finally {
            $ErrorActionPreference = $previousPreference
        }
    }
}
