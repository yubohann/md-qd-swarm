param(
    [Parameter(Mandatory = $true)][string]$CaseId,
    [ValidateSet('cubicle_office')][string]$Map = 'cubicle_office',
    [ValidateRange(2, 16)][int]$Cpus = 8,
    [ValidateRange(4, 14)][int]$MemoryGb = 12,
    [ValidateRange(6, 18)][int]$MemorySwapGb = 14,
    [ValidateRange(256, 4096)][int]$PidsLimit = 2048,
    [ValidateRange(8, 30)][int]$WarmupSeconds = 12,
    [ValidateRange(5, 45)][int]$PostTriggerObserveSeconds = 20,
    [bool]$PublishStartTrigger = $false,
    [switch]$NoGdb
)

$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion.Major -ge 7) {
    $PSNativeCommandUseErrorActionPreference = $false
}
$AttachGdb = -not [bool]$NoGdb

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

if ($CaseId -notmatch '^[A-Za-z0-9_-]{1,100}$') {
    throw 'CaseId must be an ASCII identifier containing only letters, digits, underscore, or hyphen'
}

$root = Split-Path -Parent $PSScriptRoot
$lockedBuild = Join-Path (Join-Path (Split-Path -Parent $root) 'aerocity-method') 'external\build\c2-explorer-docker'
$launch = Join-Path $root 'configs\external\c2_container\open_plan_office_cpu_2uav.launch'
$trigger = Join-Path $root 'scripts\external_smoke_helpers\c2_overlay_trigger.py'
$node = Join-Path $lockedBuild 'devel\lib\exploration_manager\exploration_node'
$lkh = Join-Path $lockedBuild 'external-tools\LKH'
$evidence = Join-Path $root ('reports\benchmark-qualification\c2\' + $CaseId)
$image = 'aerocity/c2-noetic-deps:gdb-20260731'

foreach ($path in @($lockedBuild, $launch, $trigger, $node, $lkh)) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Required native C2 artifact is missing: $path" }
}
if (Test-Path -LiteralPath $evidence) { throw "Evidence directory already exists: $evidence" }
New-Item -ItemType Directory -Path $evidence | Out-Null

$gdbCommandPath = Join-Path $evidence 'catch-throw.gdb'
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
'@ | Set-Content -LiteralPath $gdbCommandPath -Encoding ascii

$active = Invoke-Wsl @('-e', 'docker', 'ps', '--filter', 'name=aerocity-c2-runtime-', '--format', '{{.Names}}')
if ($active.ExitCode -ne 0) { throw 'Unable to inspect active C2 runtime containers' }
if (($active.Output -join '').Trim()) { throw "Another C2 runtime container is running: $($active.Output -join '')" }

$container = 'aerocity-c2-gdb-' + $CaseId
$existing = Invoke-Wsl @('-e', 'docker', 'ps', '-a', '--filter', "name=^/$container$", '--format', '{{.Names}}')
if ($existing.ExitCode -ne 0) { throw 'Unable to inspect reserved GDB probe container names' }
if (($existing.Output -join '').Trim()) { throw "Container name is already reserved: $container" }

$workspaceWsl = Convert-ToWslPath $lockedBuild
$launchWsl = Convert-ToWslPath $launch
$triggerWsl = Convert-ToWslPath $trigger
$lkhWsl = Convert-ToWslPath $lkh
$evidenceWsl = Convert-ToWslPath $evidence
$launchArgs = @(
    "map_model:=$Map",
    'drone_num:=2',
    'init_1_x:=-13.5', 'init_1_y:=0', 'init_1_z:=1',
    'init_2_x:=-13.5', 'init_2_y:=-1', 'init_2_z:=1',
    'max_vel:=2.0', 'max_acc:=2.0'
)
$launchCommand = "source /opt/ros/noetic/setup.bash && source /workspace/devel/setup.bash && roslaunch /qualification/c2_native.launch $($launchArgs -join ' ')"

$sourceIdentity = [ordered]@{
    schema_version = 'c2-native-gdb-probe-v1'
    image = $image
    locked_workspace = (Resolve-Path -LiteralPath $lockedBuild).Path
    locked_workspace_head = (Get-GitHeadOrUnknown $lockedBuild)
    exploration_node_sha256 = (Get-FileHash -LiteralPath $node -Algorithm SHA256).Hash.ToLowerInvariant()
    launch_sha256 = (Get-FileHash -LiteralPath $launch -Algorithm SHA256).Hash.ToLowerInvariant()
    trigger_sha256 = (Get-FileHash -LiteralPath $trigger -Algorithm SHA256).Hash.ToLowerInvariant()
    gdb_command_sha256 = (Get-FileHash -LiteralPath $gdbCommandPath -Algorithm SHA256).Hash.ToLowerInvariant()
    attach_gdb = $AttachGdb
    control_contract = 'Upstream locked C2/MARSIM only; optional gdb root-cause instrumentation attaches before the public start trigger. No overlay, target truth, candidate, QD, RL, RFG, trajectory, map, controller, or dynamics change is made.'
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
    $image, 'bash', '-lc', $launchCommand
)
$containerId = & wsl.exe @dockerArgs
if ($LASTEXITCODE -ne 0) { throw 'Failed to start the native C2 GDB container' }

try {
    Write-Utf8NoBom (Join-Path $evidence 'container-inspect.json') ((& wsl.exe -e docker inspect $container) -join "`n")
    $containerInspect = Get-Content -LiteralPath (Join-Path $evidence 'container-inspect.json') -Raw | ConvertFrom-Json
    $containerStartedAt = [DateTimeOffset]::Parse($containerInspect[0].State.StartedAt)
    if ($AttachGdb) {
    $pidDeadline = [DateTime]::UtcNow.AddSeconds(18)
    $nodePids = @()
    do {
        # Linux stores \`comm\` in a 15-character field, so \`pgrep -x\` cannot
        # match the 16-character \`exploration_node\` binary name reliably.
        # Match the locked executable path from the launch command instead.
        $processSnapshot = Invoke-Wsl @('-e', 'docker', 'exec', $container, 'bash', '-lc', 'ps -eo pid=,args=')
        (@($processSnapshot.Output) + @($processSnapshot.ErrorOutput)) | Set-Content -LiteralPath (Join-Path $evidence 'process-snapshot-before-attach.txt') -Encoding utf8
        $pidResult = Invoke-Wsl @('-e', 'docker', 'exec', $container, 'bash', '-lc', 'target=/workspace/devel/lib/exploration_manager/exploration_node; for proc in /proc/[0-9]*; do exe=$(readlink "$proc/exe" 2>/dev/null || true); if [ "$exe" = "$target" ]; then basename "$proc"; fi; done')
        $nodePids = @($pidResult.Output | ForEach-Object { $_.ToString().Trim() } | Where-Object { $_ -match '^\d+$' })
        if ($nodePids.Count -eq 2) { break }
        Start-Sleep -Milliseconds 300
    } while ([DateTime]::UtcNow -lt $pidDeadline)
    if ($nodePids.Count -ne 2) {
        throw "Expected exactly two exploration_node processes before trigger; observed: $($nodePids -join ', ')"
    }
    # Freeze both nodes immediately after discovery. The crash can occur before
    # any public goal is published, so waiting until warmup is too late. This is
    # root-cause instrumentation only and is never used for benchmark timing.
    $nodePidList = $nodePids -join ' '
    $stopResult = Invoke-Wsl @('-e', 'docker', 'exec', $container, 'bash', '-lc', "kill -STOP $nodePidList")
    if ($stopResult.ExitCode -ne 0) { throw "Unable to pause both exploration_node processes before GDB attach" }
    Write-Utf8NoBom (Join-Path $evidence 'exploration-node-pids.json') ([ordered]@{ pids = @($nodePids); paused_before_attach = $true; attached_before_trigger = $true })
    # The shared command file waits on /evidence/gdb-resume, so both catchpoints
    # are installed before either C2 process continues.

    for ($index = 0; $index -lt $nodePids.Count; $index++) {
        $nodePid = $nodePids[$index]
        $agent = $index + 1
        $gdbShell = "gdb -q -p $nodePid -x /evidence/catch-throw.gdb > /evidence/gdb-agent-$agent.log 2>&1; status=`$?; echo `$status > /evidence/gdb-agent-$agent.exit.txt; exit `$status"
        $attached = & wsl.exe -e docker exec -d $container bash -lc $gdbShell
        if ($LASTEXITCODE -ne 0) { throw "Failed to start gdb for exploration_node PID $nodePid" }
    }

    $attachDeadline = [DateTime]::UtcNow.AddSeconds(12)
    do {
        $attachedLogs = @(Get-ChildItem -LiteralPath $evidence -Filter 'gdb-agent-*.log' -ErrorAction SilentlyContinue | Where-Object { (Get-Content -LiteralPath $_.FullName -Raw -ErrorAction SilentlyContinue) -match 'Catchpoint 1 \(throw\)' })
        if ($attachedLogs.Count -eq 2) { break }
        Start-Sleep -Milliseconds 250
    } while ([DateTime]::UtcNow -lt $attachDeadline)
    if ($attachedLogs.Count -ne 2) { throw 'GDB did not attach to both exploration_node processes before the trigger' }
    $continueResult = Invoke-Wsl @('-e', 'docker', 'exec', $container, 'bash', '-lc', "kill -CONT $nodePidList")
    if ($continueResult.ExitCode -ne 0) { throw "Unable to resume exploration_node processes after GDB attach" }
    New-Item -ItemType File -Path (Join-Path $evidence 'gdb-resume') | Out-Null
    } else {
        $processSnapshot = Invoke-Wsl @('-e', 'docker', 'exec', $container, 'bash', '-lc', 'ps -eo pid=,args=')
        (@($processSnapshot.Output) + @($processSnapshot.ErrorOutput)) | Set-Content -LiteralPath (Join-Path $evidence 'process-snapshot-no-gdb.txt') -Encoding utf8
    }

    # The requested warmup is measured from Docker start, not from after the
    # debugger attaches. That preserves the native initialization boundary
    # while avoiding a second long wait that can miss a pre-trigger failure.
    $warmupDeadline = $containerStartedAt.AddSeconds($WarmupSeconds)
    $remainingWarmupMilliseconds = [int][Math]::Ceiling(($warmupDeadline - [DateTimeOffset]::UtcNow).TotalMilliseconds)
    if ($remainingWarmupMilliseconds -gt 0) { Start-Sleep -Milliseconds $remainingWarmupMilliseconds }

    $preTriggerRunning = ((& wsl.exe -e docker inspect $container --format '{{.State.Running}}') -join '').Trim() -eq 'true'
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
    $running = ((& wsl.exe -e docker inspect $container --format '{{.State.Running}}') -join '').Trim() -eq 'true'
    $oomKilled = ((& wsl.exe -e docker inspect $container --format '{{.State.OOMKilled}}') -join '').Trim() -eq 'true'
    $gdbLogs = Get-ChildItem -LiteralPath $evidence -Filter 'gdb-agent-*.log' -ErrorAction SilentlyContinue | ForEach-Object {
        [ordered]@{ file = $_.Name; caught_throw = ((Get-Content -LiteralPath $_.FullName -Raw) -match 'CXX_THROW_CAUGHT') }
    }
    $summary = [ordered]@{
        schema_version = 'c2-native-gdb-probe-v1'
        case_id = $CaseId
        map = $Map
        agents = 2
        container = $container
        container_id = ($containerId -join '').Trim()
        resource_limits = @{ cpus = $Cpus; memory_gb = $MemoryGb; memory_swap_gb = $MemorySwapGb; pids = $PidsLimit }
        warmup_seconds = $WarmupSeconds
        post_trigger_observe_seconds = $PostTriggerObserveSeconds
        publish_start_trigger = $PublishStartTrigger
        attach_gdb = $AttachGdb
        nodes_gated_until_both_gdb_sessions_ready = $AttachGdb
        container_running_after_observation = $running
        oom_killed = $oomKilled
        gdb = @($gdbLogs)
        status = $(if (-not $AttachGdb -and $running) { 'NO_GDB_CONTAINER_STILL_RUNNING' } elseif (-not $AttachGdb) { 'NO_GDB_PROCESS_EXITED' } elseif (-not $oomKilled -and @($gdbLogs | Where-Object { $_.caught_throw }).Count -gt 0) { 'THROW_CAPTURED' } elseif ($running) { 'NO_THROW_CAPTURED' } else { 'PROCESS_EXITED_WITHOUT_GDB_THROW_CAPTURE' })
        claim_limit = 'Root-cause instrumentation only. This is not a planner, controller, dynamics, benchmark, QD, RL, RFG, or performance experiment.'
    }
    Write-Utf8NoBom (Join-Path $evidence 'case-summary.json') $summary
    Write-Output ($summary | ConvertTo-Json -Compress)
}
catch {
    Write-Utf8NoBom (Join-Path $evidence 'runner-error.json') ([ordered]@{
        schema_version = 'c2-native-gdb-probe-v1'
        case_id = $CaseId
        error = $_.Exception.Message
    })
    throw
}
finally {
    $previousPreference = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        $logs = Invoke-Wsl @('-e', 'timeout', '25s', 'docker', 'logs', $container)
        (@($logs.Output) + @($logs.ErrorOutput)) | Set-Content -LiteralPath (Join-Path $evidence 'roslaunch.log') -Encoding utf8
        $rosLogCopy = Invoke-Wsl @('-e', 'timeout', '25s', 'docker', 'cp', ($container + ':/root/.ros/log'), ($evidenceWsl + '/ros-log'))
        Write-Utf8NoBom (Join-Path $evidence 'cleanup-status.json') ([ordered]@{
            docker_logs_exit_code = $logs.ExitCode
            docker_ros_log_copy_exit_code = $rosLogCopy.ExitCode
        })
        $removed = Invoke-Wsl @('-e', 'timeout', '25s', 'docker', 'rm', '-f', $container)
        $cleanup = Get-Content -LiteralPath (Join-Path $evidence 'cleanup-status.json') -Raw | ConvertFrom-Json
        $cleanup | Add-Member -NotePropertyName docker_remove_exit_code -NotePropertyValue $removed.ExitCode
        Write-Utf8NoBom (Join-Path $evidence 'cleanup-status.json') $cleanup
    } finally {
        $ErrorActionPreference = $previousPreference
    }
}
