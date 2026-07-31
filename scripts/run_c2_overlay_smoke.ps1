param(
    [Parameter(Mandatory = $true)][string]$CaseId,
    [ValidateSet('cubicle_office', 'open_plan_office', 'octa_maze')][string]$Map = 'cubicle_office',
    [ValidateRange(2, 16)][int]$Cpus = 8,
    [ValidateRange(4, 14)][int]$MemoryGb = 12,
    [ValidateRange(6, 18)][int]$MemorySwapGb = 14,
    [ValidateRange(256, 4096)][int]$PidsLimit = 2048,
    [ValidateRange(0.5, 5.0)][double]$DecisionBudgetSeconds = 1.0,
    [ValidateRange(10, 30)][int]$StartupWarmupSeconds = 12,
    [ValidateRange(20, 55)][int]$ObserveSeconds = 35,
    [bool]$OverlayEnabled = $true,
    [ValidateSet('overlay', 'locked_native')][string]$RuntimeBuild = 'overlay',
    [ValidateSet('host_after_warmup', 'container_timed')][string]$TriggerMode = 'host_after_warmup',
    [ValidateRange(0, 30)][int]$TriggerLaunchDelaySeconds = 0,
    [ValidateSet('none', 'odom_cloud')][string]$TriggerSubscriberProfile = 'none',
    [ValidateRange(0, 55)][int]$TriggerPostPublishObserveSeconds = 0,
    [switch]$AllowFrozenHoldout
)

$ErrorActionPreference = 'Stop'
# WSL can emit a benign localhost/NAT notice on stderr.  PowerShell 7 may
# otherwise promote that notice to a NativeCommandError when the preference is
# Stop, even though the underlying command succeeded.  Native command results
# below are therefore judged by their real process exit codes.
if ($PSVersionTable.PSVersion.Major -ge 7) {
    $PSNativeCommandUseErrorActionPreference = $false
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

function Read-TextOrEmpty([string]$Path) {
    if (Test-Path -LiteralPath $Path) { return Get-Content -LiteralPath $Path -Raw }
    return ''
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

function Get-GitStatusOrEmpty([string]$Path) {
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $value = (& git -C $Path status --short 2>$null)
        if ($LASTEXITCODE -eq 0) { return $value -join [Environment]::NewLine }
        return ''
    } finally {
        $ErrorActionPreference = $previousPreference
    }
}

function Invoke-WslCapture([string[]]$Arguments) {
    # WSL currently writes a non-fatal localhost/NAT notice to stderr. Keep it
    # in the per-run log but use the real process exit code for control flow.
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    $stderrPath = [System.IO.Path]::GetTempFileName()
    try {
        $captured = & wsl.exe @Arguments 2> $stderrPath
        $exitCode = $LASTEXITCODE
        $stderr = [System.IO.File]::ReadAllLines($stderrPath)
    } finally {
        [System.IO.File]::Delete($stderrPath)
        $ErrorActionPreference = $previousPreference
    }
    return [PSCustomObject]@{ Output = @($captured); ErrorOutput = @($stderr); ExitCode = $exitCode }
}

function Invoke-WslCaptureWithTimeout([string[]]$Arguments, [int]$TimeoutSeconds = 20) {
    # WSL can occasionally leave its client blocked after a C2 process aborts.
    # The runner must retain a bounded, explicit failure record rather than hang
    # indefinitely while collecting Docker logs or removing its own container.
    $stdoutPath = [System.IO.Path]::GetTempFileName()
    $stderrPath = [System.IO.Path]::GetTempFileName()
    try {
        $process = Start-Process -FilePath 'wsl.exe' -ArgumentList $Arguments `
            -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath `
            -PassThru -WindowStyle Hidden
        $completed = $process.WaitForExit($TimeoutSeconds * 1000)
        if (-not $completed) {
            # Stop only the WSL client tree that this helper created. The
            # target PID is explicit; this never targets the shared Docker or
            # WSL service process.
            & taskkill.exe /PID $process.Id /T /F 2>$null | Out-Null
            $process.WaitForExit(5000) | Out-Null
        }
        # Refresh before reading ExitCode. On some Windows/.NET combinations a
        # redirected child has exited but the cached Process fields have not
        # been populated yet, which made a completed Docker log export look
        # like an unknown exit.
        $process.Refresh()
        $stdout = if (Test-Path -LiteralPath $stdoutPath) {
            [System.IO.File]::ReadAllLines($stdoutPath)
        } else {
            @()
        }
        $stderr = if (Test-Path -LiteralPath $stderrPath) {
            [System.IO.File]::ReadAllLines($stderrPath)
        } else {
            @()
        }
        return [PSCustomObject]@{
            Output = @($stdout)
            ErrorOutput = @($stderr)
            ExitCode = $(if ($completed) { $process.ExitCode } else { $null })
            TimedOut = -not $completed
        }
    } finally {
        Remove-Item -LiteralPath $stdoutPath, $stderrPath -Force -ErrorAction SilentlyContinue
    }
}

if ($CaseId -notmatch '^[A-Za-z0-9_-]{1,100}$') {
    throw 'CaseId must be an ASCII identifier containing only letters, digits, underscore, or hyphen'
}

# These are the upstream scene-launch positions, not convenient coordinates
# shared across maps.  A run on the wrong side of a map is invalid evidence.
$sceneProfile = switch ($Map) {
    'cubicle_office' {
        [PSCustomObject]@{
            role = 'development'
            initial_positions = @{ agent_1 = @(-13.5, 0.0, 1.0); agent_2 = @(-13.5, -1.0, 1.0) }
        }
    }
    'open_plan_office' {
        [PSCustomObject]@{
            role = 'diagnostic_only'
            initial_positions = @{ agent_1 = @(5.0, 1.0, 1.0); agent_2 = @(3.0, 1.0, 1.0) }
        }
    }
    'octa_maze' {
        [PSCustomObject]@{
            role = 'frozen_holdout'
            initial_positions = @{ agent_1 = @(-14.0, 2.6, 1.0); agent_2 = @(-14.0, -2.3, 1.0) }
        }
    }
}
if ($sceneProfile.role -eq 'frozen_holdout' -and -not $AllowFrozenHoldout) {
    throw 'octa_maze is frozen holdout. Pass -AllowFrozenHoldout only for a registered, non-development evaluation run.'
}
$initialPositions = $sceneProfile.initial_positions
$agent1Start = @($initialPositions.agent_1)
$agent2Start = @($initialPositions.agent_2)

$root = Split-Path -Parent $PSScriptRoot
$overlay = Join-Path $root 'external\overlays\c2-rfg-overlay'
$overlayLaunch = Join-Path $root 'configs\external\c2_container\c2_overlay_cpu_2uav.launch'
$nativeLaunch = Join-Path $root 'configs\external\c2_container\open_plan_office_cpu_2uav.launch'
$selector = Join-Path $root 'scripts\external_smoke_helpers\c2_overlay_selector_probe.py'
$wire = Join-Path $root 'scripts\external_smoke_helpers\c2_overlay_wire.py'
$trigger = Join-Path $root 'scripts\external_smoke_helpers\c2_overlay_trigger.py'
$lockedBuild = Join-Path (Join-Path (Split-Path -Parent $root) 'aerocity-method') 'external\build\c2-explorer-docker'
$workspace = if ($RuntimeBuild -eq 'overlay') { $overlay } else { $lockedBuild }
$launch = if ($RuntimeBuild -eq 'overlay') { $overlayLaunch } else { $nativeLaunch }
# C2 expects LKH at /usr/local/bin/LKH, but its catkin workspace does not
# build that external executable. Keep the overlay source tree isolated and
# mount the separately locked, hash-recorded solver used by the native build.
$lkhWorkspace = if ($RuntimeBuild -eq 'overlay') { $lockedBuild } else { $workspace }
$lkh = Join-Path $lkhWorkspace 'external-tools\LKH'
$node = Join-Path $workspace 'devel\lib\exploration_manager\exploration_node'
$managerSource = Join-Path $workspace 'src\swarm_exploration\exploration_manager\src\c2_exploration_manager.cpp'
$fsmSource = Join-Path $workspace 'src\swarm_exploration\exploration_manager\src\c2_exploration_fsm.cpp'
$evidence = Join-Path $root ('reports\benchmark-qualification\c2\' + $CaseId)

if ($RuntimeBuild -eq 'locked_native' -and $OverlayEnabled) {
    throw 'locked_native cannot enable the overlay; use RuntimeBuild=overlay for selector integration.'
}
if ($OverlayEnabled -and $TriggerPostPublishObserveSeconds -gt 0) {
    throw 'A post-publish trigger observer is only valid for the overlay-disabled stability control.'
}

$requiredPaths = @($workspace, $launch, $trigger, $lkh, $node, $managerSource, $fsmSource)
if ($OverlayEnabled) { $requiredPaths += @($selector, $wire) }
foreach ($path in $requiredPaths) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Required overlay artifact is missing: $path" }
}
if ($RuntimeBuild -eq 'overlay' -and (Get-Item -LiteralPath $node).LastWriteTimeUtc -lt (Get-Item -LiteralPath $managerSource).LastWriteTimeUtc) {
    throw 'Overlay binary is older than c2_exploration_manager.cpp; rebuild the isolated overlay first'
}
if ($RuntimeBuild -eq 'overlay' -and (Get-Item -LiteralPath $node).LastWriteTimeUtc -lt (Get-Item -LiteralPath $fsmSource).LastWriteTimeUtc) {
    throw 'Overlay binary is older than c2_exploration_fsm.cpp; rebuild the isolated overlay first'
}
if (Test-Path -LiteralPath $evidence) {
    throw "Evidence directory already exists; choose a new CaseId: $evidence"
}
New-Item -ItemType Directory -Path $evidence | Out-Null

$activeResult = Invoke-WslCapture @('-e', 'docker', 'ps', '--filter', 'name=aerocity-c2-runtime-', '--format', '{{.Names}}')
if ($activeResult.ExitCode -ne 0) { throw "Unable to inspect active C2 runtime containers (exit code $($activeResult.ExitCode))" }
$active = $activeResult.Output -join ''
if ($active.Trim()) { throw "Another C2 runtime container is running: $active" }

$container = 'aerocity-c2-runtime-' + $RuntimeBuild + '-' + $CaseId
$existingResult = Invoke-WslCapture @('-e', 'docker', 'ps', '-a', '--filter', "name=^/$container$", '--format', '{{.Names}}')
if ($existingResult.ExitCode -ne 0) { throw "Unable to inspect reserved C2 overlay container names (exit code $($existingResult.ExitCode))" }
$existing = $existingResult.Output -join ''
if ($existing.Trim()) { throw "Container name is already reserved; choose a new CaseId: $container" }

$workspaceWsl = Convert-ToWslPath $workspace
$launchWsl = Convert-ToWslPath $launch
$selectorWsl = Convert-ToWslPath $selector
$wireWsl = Convert-ToWslPath $wire
$triggerWsl = Convert-ToWslPath $trigger
$lkhWsl = Convert-ToWslPath $lkh
$evidenceWsl = Convert-ToWslPath $evidence

$sourceIdentity = [ordered]@{
    schema_version = 'c2-runtime-source-identity-v2'
    runtime_build = $RuntimeBuild
    upstream_base_commit = (Get-GitHeadOrUnknown $workspace)
    workspace = (Resolve-Path -LiteralPath $workspace).Path
    exploration_node_sha256 = (Get-FileHash -LiteralPath $node -Algorithm SHA256).Hash.ToLowerInvariant()
    c2_exploration_manager_sha256 = (Get-FileHash -LiteralPath $managerSource -Algorithm SHA256).Hash.ToLowerInvariant()
    c2_exploration_fsm_sha256 = (Get-FileHash -LiteralPath $fsmSource -Algorithm SHA256).Hash.ToLowerInvariant()
    locked_lkh_source = (Resolve-Path -LiteralPath $lkh).Path
    locked_lkh_sha256 = (Get-FileHash -LiteralPath $lkh -Algorithm SHA256).Hash.ToLowerInvariant()
    launch_wrapper_sha256 = (Get-FileHash -LiteralPath $launch -Algorithm SHA256).Hash.ToLowerInvariant()
    selector_sha256 = $(if ($OverlayEnabled) { (Get-FileHash -LiteralPath $selector -Algorithm SHA256).Hash.ToLowerInvariant() } else { $null })
    wire_codec_sha256 = $(if ($OverlayEnabled) { (Get-FileHash -LiteralPath $wire -Algorithm SHA256).Hash.ToLowerInvariant() } else { $null })
    trigger_sha256 = (Get-FileHash -LiteralPath $trigger -Algorithm SHA256).Hash.ToLowerInvariant()
    overlay_enabled = $OverlayEnabled
}
Write-Utf8NoBom (Join-Path $evidence 'source-identity.json') $sourceIdentity
Write-Utf8NoBom (Join-Path $evidence 'workspace-status.txt') (Get-GitStatusOrEmpty $workspace)

$runNonce = ('smoke' + (Get-Date -Format 'yyyyMMddHHmmss'))
$launchArgs = @(
    "map_model:=$Map",
    'drone_num:=2',
    "init_1_x:=$($agent1Start[0])", "init_1_y:=$($agent1Start[1])", "init_1_z:=$($agent1Start[2])",
    "init_2_x:=$($agent2Start[0])", "init_2_y:=$($agent2Start[1])", "init_2_z:=$($agent2Start[2])",
    'max_vel:=2.0', 'max_acc:=2.0'
)
if ($RuntimeBuild -eq 'overlay') {
    $launchArgs += @(
        ("c2_overlay_enabled:=" + $OverlayEnabled.ToString().ToLowerInvariant()),
        "c2_overlay_case_id:=$CaseId",
        "c2_overlay_scene:=$Map",
        "c2_overlay_run_nonce:=$runNonce",
        "c2_overlay_decision_budget_seconds:=$DecisionBudgetSeconds"
    )
}
$launchFile = if ($RuntimeBuild -eq 'overlay') { '/qualification/c2_overlay.launch' } else { '/qualification/c2_native.launch' }
$trajectoryOwner = if ($RuntimeBuild -eq 'overlay') { 'isolated_c2_overlay_native_planner' } else { 'upstream_c2_native_planner' }
$launchCommand = "source /opt/ros/noetic/setup.bash && source /workspace/devel/setup.bash && roslaunch $launchFile $($launchArgs -join ' ')"

$launchStopwatch = [System.Diagnostics.Stopwatch]::StartNew()
$dockerArgs = @(
    '-e', 'docker', 'run', '-d',
    '--name', $container,
    '--cpus', $Cpus,
    '--memory', "${MemoryGb}g",
    '--memory-swap', "${MemorySwapGb}g",
    '--pids-limit', $PidsLimit,
    '--mount', "type=bind,src=$workspaceWsl,dst=/workspace",
    '--mount', "type=bind,src=$lkhWsl,dst=/usr/local/bin/LKH,readonly",
    '--mount', "type=bind,src=$launchWsl,dst=$launchFile,readonly",
    '--mount', "type=bind,src=$triggerWsl,dst=/qualification/c2_overlay_trigger.py,readonly"
)
if ($OverlayEnabled) {
    $dockerArgs += @(
        '--mount', "type=bind,src=$selectorWsl,dst=/qualification/c2_overlay_selector_probe.py,readonly",
        '--mount', "type=bind,src=$wireWsl,dst=/qualification/c2_overlay_wire.py,readonly"
    )
}
$dockerArgs += @(
    '--mount', "type=bind,src=$evidenceWsl,dst=/evidence",
    'aerocity/c2-noetic-deps:20260729',
    'bash', '-lc', $launchCommand
)
$containerId = & wsl.exe @dockerArgs
if ($LASTEXITCODE -ne 0) { throw 'Failed to start the C2 overlay container' }

$cleanupStarted = $false
try {
    Write-Utf8NoBom (Join-Path $evidence 'container-inspect.json') ((& wsl.exe -e docker inspect $container) -join "`n")
    $containerInspect = Get-Content -LiteralPath (Join-Path $evidence 'container-inspect.json') -Raw | ConvertFrom-Json
    $containerStartedAt = [DateTimeOffset]::Parse($containerInspect[0].State.StartedAt)
    $containerStartedAtUtc = $containerStartedAt.UtcDateTime
    # Docker records the start time at sub-second precision. Keep the epoch
    # representation as a number so it can be compared directly with Python's
    # time.time() without flooring an entire second.
    $containerStartedAtUnixSeconds = $containerStartedAt.ToUnixTimeMilliseconds() / 1000.0
    $triggerCommand = (
        "source /opt/ros/noetic/setup.bash && source /workspace/devel/setup.bash && " +
        "python3 /qualification/c2_overlay_trigger.py --case-id '$CaseId' " +
        "--wait-seconds $StartupWarmupSeconds --subscriber-profile $TriggerSubscriberProfile " +
        "--post-publish-observe-seconds $TriggerPostPublishObserveSeconds " +
        "--output /evidence/native-trigger.json --completion-output /evidence/native-trigger-complete.json"
    )
    $triggerStartedAsync = $false
    if ($TriggerMode -eq 'container_timed') {
        # Start the ROS client before any host-side inspection or selector work.
        # It waits inside the container, mirroring the qualification probe's
        # timing boundary rather than adding runner-dependent launch latency.
        $asyncTriggerCommand = $triggerCommand + '; status=$?; echo $status > /evidence/trigger-exit-code.txt; exit $status'
        $triggerExec = & wsl.exe -e docker exec -d $container bash -lc $asyncTriggerCommand
        if ($LASTEXITCODE -ne 0) { throw 'Failed to start the in-container native trigger process' }
        $triggerStartedAsync = $true
    }

    if ($OverlayEnabled) {
        $selectorCommand = (
            "source /opt/ros/noetic/setup.bash && source /workspace/devel/setup.bash && " +
            "python3 /qualification/c2_overlay_selector_probe.py --case-id '$CaseId' --agents 2 " +
            "--observe-seconds $ObserveSeconds --ready /evidence/selector-ready.json " +
            "--output /evidence/selector-runtime.json > /evidence/selector-output.log 2>&1; " +
            'status=$?; echo $status > /evidence/selector-exit-code.txt; exit $status'
        )
        $selectorExec = & wsl.exe -e docker exec -d $container bash -lc $selectorCommand
        if ($LASTEXITCODE -ne 0) { throw 'Failed to start the overlay selector probe' }

        $readyDeadline = [DateTime]::UtcNow.AddSeconds(18)
        while (-not (Test-Path -LiteralPath (Join-Path $evidence 'selector-ready.json')) -and [DateTime]::UtcNow -lt $readyDeadline) {
            Start-Sleep -Milliseconds 250
        }
        if (-not (Test-Path -LiteralPath (Join-Path $evidence 'selector-ready.json'))) {
            throw 'Selector did not become ready before the timeout'
        }
    }

    if ($TriggerMode -eq 'host_after_warmup') {
        # C2's own qualifying probe waits 12 seconds for map, point-cloud, and
        # frontier initialization before publishing this public start topic.
        # This remains a timing contract, not a selector delay.
        $remainingWarmupSeconds = $StartupWarmupSeconds - $launchStopwatch.Elapsed.TotalSeconds
        if ($remainingWarmupSeconds -gt 0.0) {
            Start-Sleep -Milliseconds ([int][Math]::Ceiling($remainingWarmupSeconds * 1000.0))
        }
    }

    if ($TriggerLaunchDelaySeconds -gt 0) {
        Start-Sleep -Seconds $TriggerLaunchDelaySeconds
    }

    $preTriggerRunning = ((& wsl.exe -e docker inspect $container --format '{{.State.Running}}') -join '').Trim() -eq 'true'
    if (-not $preTriggerRunning) {
        throw 'C2 container exited before the native trigger; inspect roslaunch.log for the runtime failure.'
    }
    if (-not $triggerStartedAsync) {
        $hostTriggerCommand = $triggerCommand.Replace("--wait-seconds $StartupWarmupSeconds", '--wait-seconds 0')
        $triggerResult = Invoke-WslCapture @(
            '-e', 'docker', 'exec', $container, 'bash', '-lc', $hostTriggerCommand
        )
        $triggerResult.Output | Set-Content -LiteralPath (Join-Path $evidence 'trigger-output.log') -Encoding utf8
        if ($triggerResult.ExitCode -ne 0) {
            throw "Native C2 trigger failed with exit code $($triggerResult.ExitCode)"
        }
        '0' | Set-Content -LiteralPath (Join-Path $evidence 'trigger-exit-code.txt') -Encoding ascii
    } else {
        $triggerDeadline = [DateTime]::UtcNow.AddSeconds($StartupWarmupSeconds + 25)
        while (-not (Test-Path -LiteralPath (Join-Path $evidence 'native-trigger.json')) -and [DateTime]::UtcNow -lt $triggerDeadline) {
            Start-Sleep -Milliseconds 250
        }
        if (-not (Test-Path -LiteralPath (Join-Path $evidence 'native-trigger.json'))) {
            throw 'The in-container native trigger did not publish before the timeout'
        }
    }
    $triggerEvidence = Get-Content -LiteralPath (Join-Path $evidence 'native-trigger.json') -Raw | ConvertFrom-Json
    $triggerPublishedAtUnixSeconds = [double]$triggerEvidence.published_at_unix_seconds
    $triggerElapsedSeconds = [Math]::Round($triggerPublishedAtUnixSeconds - $containerStartedAtUnixSeconds, 3)

    $topicCommand = if ($OverlayEnabled) {
        'source /opt/ros/noetic/setup.bash && rostopic info /c2_overlay/select_candidate && rostopic info /planning/bspline_1 && rostopic info /planning/bspline_2'
    } else {
        'source /opt/ros/noetic/setup.bash && rostopic info /planning/bspline_1 && rostopic info /planning/bspline_2'
    }
    $topicResult = Invoke-WslCaptureWithTimeout -Arguments @(
        '-e', 'docker', 'exec', $container, 'bash', '-lc', $topicCommand
    ) -TimeoutSeconds 20
    $topicLines = @($topicResult.Output) + @($topicResult.ErrorOutput)
    if ($topicResult.TimedOut) {
        $topicLines += '[RUNNER_TOPIC_QUERY_TIMEOUT: query stopped after 20 seconds]'
    }
    $topicLines | Set-Content -LiteralPath (Join-Path $evidence 'topic-ownership-after-trigger.txt') -Encoding utf8

    if ($OverlayEnabled) {
        $selectorDeadline = [DateTime]::UtcNow.AddSeconds($ObserveSeconds + 25)
        while (-not (Test-Path -LiteralPath (Join-Path $evidence 'selector-runtime.json')) -and [DateTime]::UtcNow -lt $selectorDeadline) {
            Start-Sleep -Seconds 1
        }
        if (-not (Test-Path -LiteralPath (Join-Path $evidence 'selector-runtime.json'))) {
            throw 'Selector did not produce its runtime evidence before the timeout'
        }
    } else {
        # Keep the native C2/MARSIM process under observation for exactly the
        # same window as an overlay case. This is the crash-causality control,
        # not a route-selection or performance experiment.
        $remainingObserveSeconds = [Math]::Max(0.0, $ObserveSeconds - [double]$triggerEvidence.post_publish_observe_seconds)
        if ($remainingObserveSeconds -gt 0.0) { Start-Sleep -Milliseconds ([int][Math]::Ceiling($remainingObserveSeconds * 1000.0)) }
    }

    if ($triggerStartedAsync) {
        $triggerCompletionDeadline = [DateTime]::UtcNow.AddSeconds(15)
        while (-not (Test-Path -LiteralPath (Join-Path $evidence 'native-trigger-complete.json')) -and [DateTime]::UtcNow -lt $triggerCompletionDeadline) {
            Start-Sleep -Milliseconds 250
        }
        if (-not (Test-Path -LiteralPath (Join-Path $evidence 'native-trigger-complete.json'))) {
            throw 'The in-container native trigger did not complete its observation window'
        }
        $triggerEvidence = Get-Content -LiteralPath (Join-Path $evidence 'native-trigger-complete.json') -Raw | ConvertFrom-Json
    }
    $triggerExitText = (Read-TextOrEmpty (Join-Path $evidence 'trigger-exit-code.txt')).Trim()
    if ($triggerExitText -ne '0') { throw "Native C2 trigger exited with code '$triggerExitText'" }

    $resourceResult = Invoke-WslCaptureWithTimeout -Arguments @(
        '-e', 'docker', 'stats', $container, '--no-stream', '--format', '{{json .}}'
    ) -TimeoutSeconds 20
    if ($resourceResult.TimedOut -or $resourceResult.ExitCode -ne 0) {
        Write-Utf8NoBom (Join-Path $evidence 'resource-final.json') ([ordered]@{
            available = $false
            timed_out = $resourceResult.TimedOut
            exit_code = $resourceResult.ExitCode
        })
    } else {
        ($resourceResult.Output -join [Environment]::NewLine) | Set-Content -LiteralPath (Join-Path $evidence 'resource-final.json') -Encoding utf8
    }

    $selectorReport = if ($OverlayEnabled) {
        Get-Content -LiteralPath (Join-Path $evidence 'selector-runtime.json') -Raw | ConvertFrom-Json
    } else {
        [PSCustomObject]@{ status = 'NOT_STARTED_OVERLAY_DISABLED_CONTROL'; snapshots = [PSCustomObject]@{}; receipts = @(); failures = @(); parse_errors = @() }
    }
    $selectorExitText = if ($OverlayEnabled) {
        (Read-TextOrEmpty (Join-Path $evidence 'selector-exit-code.txt')).Trim()
    } else {
        'NOT_STARTED_OVERLAY_DISABLED_CONTROL'
    }
    $topicOwnership = Read-TextOrEmpty (Join-Path $evidence 'topic-ownership-after-trigger.txt')
    $containerRunning = ((& wsl.exe -e docker inspect $container --format '{{.State.Running}}') -join '').Trim() -eq 'true'
    $oomKilled = ((& wsl.exe -e docker inspect $container --format '{{.State.OOMKilled}}') -join '').Trim() -eq 'true'

    $summary = [ordered]@{
        schema_version = 'c2-runtime-smoke-v2'
        case_id = $CaseId
        runtime_build = $RuntimeBuild
        map = $Map
        agents = 2
        container = $container
        container_id = ($containerId -join '').Trim()
        image = 'aerocity/c2-noetic-deps:20260729'
        resource_limits = @{ cpus = $Cpus; memory_gb = $MemoryGb; memory_swap_gb = $MemorySwapGb; pids = $PidsLimit }
        startup_warmup_seconds = $StartupWarmupSeconds
        trigger_mode = $TriggerMode
        trigger_launch_delay_seconds = $TriggerLaunchDelaySeconds
        container_started_at_utc = $containerStartedAtUtc.ToString('o')
        container_started_at_unix_seconds = $containerStartedAtUnixSeconds
        trigger_published_at_unix_seconds = $triggerPublishedAtUnixSeconds
        trigger_elapsed_seconds_since_container_start = $triggerElapsedSeconds
        trigger_subscriber_profile = $triggerEvidence.subscriber_profile
        trigger_subscriber_message_counts = $triggerEvidence.subscriber_message_counts
        trigger_post_publish_observe_seconds = $triggerEvidence.post_publish_observe_seconds
        scene_role = $sceneProfile.role
        initial_positions = $initialPositions
        quadrotor_execution = 'upstream_marsim_cascade_pid_and_dynamics'
        trajectory_owner = $trajectoryOwner
        overlay_enabled = $OverlayEnabled
        selector = $(if ($OverlayEnabled) { 'deterministic-first-legal-native-frontier' } else { 'not_started_native_stability_control' })
        selector_exit_code = $selectorExitText
        selector_status = $selectorReport.status
        snapshot_count = @($selectorReport.snapshots.psobject.Properties).Count
        receipt_count = @($selectorReport.receipts).Count
        selector_failures = @($selectorReport.failures)
        selector_parse_errors = @($selectorReport.parse_errors)
        container_running_after_selector = $containerRunning
        oom_killed = $oomKilled
        topic_ownership_captured = -not [string]::IsNullOrWhiteSpace($topicOwnership)
        status = $(if (($OverlayEnabled -and $selectorReport.status -eq 'PASS' -or -not $OverlayEnabled) -and -not $oomKilled -and $containerRunning) { 'PASS' } else { 'FAIL' })
        claim_limit = $(if ($OverlayEnabled) {
            'Runtime integration admission only. No target truth enters the selector; no QD, RL, RFG, search-score, or benchmark-performance result is claimed.'
        } else {
            'Native C2/MARSIM stability control only. The overlay and its selector are disabled; no target truth, QD, RL, RFG, or benchmark-performance claim is made.'
        })
    }
    Write-Utf8NoBom (Join-Path $evidence 'case-summary.json') $summary
    Write-Output ($summary | ConvertTo-Json -Compress)
    if ($summary.status -ne 'PASS') { exit 8 }
}
catch {
    # Preserve an auditable failure record even when C2 exits before the
    # selector or trigger can finish. Without this branch, the runner could
    # leave a log-only failure that is too easy to misclassify later.
    $runnerError = $_.Exception.Message
    $runningResult = Invoke-WslCaptureWithTimeout @('-e', 'docker', 'inspect', $container, '--format', '{{.State.Running}}')
    $oomResult = Invoke-WslCaptureWithTimeout @('-e', 'docker', 'inspect', $container, '--format', '{{.State.OOMKilled}}')
    $containerRunning = -not $runningResult.TimedOut -and (($runningResult.Output -join '').Trim() -eq 'true')
    $oomKilled = -not $oomResult.TimedOut -and (($oomResult.Output -join '').Trim() -eq 'true')
    Write-Utf8NoBom (Join-Path $evidence 'runner-error.json') ([ordered]@{
        schema_version = 'c2-runtime-runner-error-v2'
        case_id = $CaseId
        runtime_build = $RuntimeBuild
        overlay_enabled = $OverlayEnabled
        error = $runnerError
        container_running_at_error = $containerRunning
        oom_killed_at_error = $oomKilled
        docker_state_query_timed_out = $runningResult.TimedOut -or $oomResult.TimedOut
    })
    $summary = [ordered]@{
        schema_version = 'c2-runtime-smoke-v2'
        case_id = $CaseId
        runtime_build = $RuntimeBuild
        map = $Map
        agents = 2
        container = $container
        container_id = ($containerId -join '').Trim()
        image = 'aerocity/c2-noetic-deps:20260729'
        resource_limits = @{ cpus = $Cpus; memory_gb = $MemoryGb; memory_swap_gb = $MemorySwapGb; pids = $PidsLimit }
        startup_warmup_seconds = $StartupWarmupSeconds
        trigger_mode = $TriggerMode
        trigger_launch_delay_seconds = $TriggerLaunchDelaySeconds
        trigger_elapsed_seconds_since_container_start = $null
        scene_role = $sceneProfile.role
        initial_positions = $initialPositions
        quadrotor_execution = 'upstream_marsim_cascade_pid_and_dynamics'
        trajectory_owner = $trajectoryOwner
        overlay_enabled = $OverlayEnabled
        selector = $(if ($OverlayEnabled) { 'deterministic-first-legal-native-frontier' } else { 'not_started_native_stability_control' })
        selector_exit_code = 'NOT_REACHED_RUNNER_ERROR'
        selector_status = 'NOT_REACHED_RUNNER_ERROR'
        snapshot_count = 0
        receipt_count = 0
        selector_failures = @()
        selector_parse_errors = @()
        container_running_after_selector = $containerRunning
        oom_killed = $oomKilled
        topic_ownership_captured = $false
        status = 'FAIL'
        runner_error = $runnerError
        claim_limit = 'Runtime failure evidence only. No target truth, QD, RL, RFG, search-score, or benchmark-performance result is claimed.'
    }
    Write-Utf8NoBom (Join-Path $evidence 'case-summary.json') $summary
    Write-Output ($summary | ConvertTo-Json -Compress)
    exit 8
}
finally {
    $cleanupStarted = $true
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $logResult = Invoke-WslCaptureWithTimeout -Arguments @('-e', 'docker', 'logs', $container) -TimeoutSeconds 25
        $logLines = @($logResult.Output) + @($logResult.ErrorOutput)
        if ($logResult.TimedOut) {
            $logLines += '[RUNNER_DOCKER_LOGS_TIMEOUT: log collection stopped after 25 seconds]'
        }
        $logLines | Set-Content -LiteralPath (Join-Path $evidence 'roslaunch.log') -Encoding utf8
        Write-Utf8NoBom (Join-Path $evidence 'cleanup-status.json') ([ordered]@{
            docker_logs_timed_out = $logResult.TimedOut
            docker_logs_exit_code = $logResult.ExitCode
        })
        # This container was created solely for this smoke run. Bound cleanup
        # prevents one failed Docker client call from blocking future evidence.
        $removeResult = Invoke-WslCaptureWithTimeout -Arguments @('-e', 'docker', 'rm', '-f', $container) -TimeoutSeconds 25
        $cleanup = Get-Content -LiteralPath (Join-Path $evidence 'cleanup-status.json') -Raw | ConvertFrom-Json
        $cleanup | Add-Member -NotePropertyName docker_remove_timed_out -NotePropertyValue $removeResult.TimedOut
        $cleanup | Add-Member -NotePropertyName docker_remove_exit_code -NotePropertyValue $removeResult.ExitCode
        Write-Utf8NoBom (Join-Path $evidence 'cleanup-status.json') $cleanup
    } finally {
        $ErrorActionPreference = $previousPreference
    }
}
