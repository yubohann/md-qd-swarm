param(
    [Parameter(Mandatory = $true)][ValidatePattern('^[A-Za-z0-9_-]{1,100}$')][string]$CaseId,
    [ValidateSet('shell_pid1_witness', 'direct_roslaunch_pid1')][string]$LaunchMode = 'shell_pid1_witness',
    [ValidateRange(15, 90)][int]$ObserveSeconds = 35,
    [ValidateRange(2, 16)][int]$Cpus = 8,
    [ValidateRange(4, 14)][int]$MemoryGb = 12,
    [ValidateRange(6, 18)][int]$MemorySwapGb = 14,
    [ValidateRange(256, 4096)][int]$PidsLimit = 2048
)

$ErrorActionPreference = 'Stop'

function Convert-ToWslPath([string]$Path) {
    $resolved = (Resolve-Path -LiteralPath $Path).Path
    return '/mnt/' + $resolved.Substring(0, 1).ToLowerInvariant() + $resolved.Substring(2).Replace('\', '/')
}

function Write-Utf8NoBom([string]$Path, [object]$Content) {
    $text = if ($Content -is [string]) { $Content } else { $Content | ConvertTo-Json -Depth 12 }
    [System.IO.File]::WriteAllText($Path, $text, [System.Text.UTF8Encoding]::new($false))
}

function Invoke-Wsl([string[]]$Arguments) {
    # This host's WSL prints a non-fatal localhost/NAT notice on stderr.  Do
    # not let PowerShell turn that warning into a terminating native-command
    # error; preserve it alongside the actual WSL exit code instead.
    $previousPreference = $ErrorActionPreference
    $stderrPath = [System.IO.Path]::GetTempFileName()
    $ErrorActionPreference = 'Continue'
    try {
        $stdout = & wsl.exe @Arguments 2> $stderrPath
        return [PSCustomObject]@{
            Output = @($stdout)
            ErrorOutput = @([System.IO.File]::ReadAllLines($stderrPath))
            ExitCode = $LASTEXITCODE
        }
    } finally {
        Remove-Item -LiteralPath $stderrPath -Force -ErrorAction SilentlyContinue
        $ErrorActionPreference = $previousPreference
    }
}

$root = Split-Path -Parent $PSScriptRoot
$methodRoot = Join-Path (Split-Path -Parent $root) 'aerocity-method'
$workspace = Join-Path $root 'external\overlays\c2-rfg-overlay'
$lkh = Join-Path $methodRoot 'external\build\c2-explorer-docker\external-tools\LKH'
$launch = Join-Path $root 'configs\external\c2_container\open_plan_office_cpu_2uav.launch'
$wrapper = Join-Path $root 'scripts\external_smoke_helpers\c2_pid1_signal_witness.sh'
$evidence = Join-Path $root ('reports\benchmark-qualification\c2\' + $CaseId)
$container = 'aerocity-c2-pid1-' + $CaseId
$image = 'aerocity/c2-noetic-deps:gdb-20260731'

foreach ($path in @($workspace, $lkh, $launch)) {
    if (-not (Test-Path -LiteralPath $path)) { throw "Missing required witness artifact: $path" }
}
if ($LaunchMode -eq 'shell_pid1_witness' -and -not (Test-Path -LiteralPath $wrapper)) {
    throw "Missing required shell PID-1 witness: $wrapper"
}
if (Test-Path -LiteralPath $evidence) { throw "Evidence directory already exists: $evidence" }
$existingResult = Invoke-Wsl @('-e', 'docker', 'ps', '-a', '--filter', "name=^/$container$", '--format', '{{.Names}}')
$existing = $existingResult.Output -join ''
if ($existingResult.ExitCode -ne 0) { throw 'Unable to inspect Docker container names.' }
if (-not [string]::IsNullOrWhiteSpace($existing)) { throw "Container name is already reserved: $container" }

New-Item -ItemType Directory -Path $evidence | Out-Null
$workspaceWsl = Convert-ToWslPath $workspace
$lkhWsl = Convert-ToWslPath $lkh
$launchWsl = Convert-ToWslPath $launch
$wrapperWsl = if ($LaunchMode -eq 'shell_pid1_witness') { Convert-ToWslPath $wrapper } else { $null }
$evidenceWsl = Convert-ToWslPath $evidence

$launchArgs = @(
    'map_model:=cubicle_office', 'drone_num:=1',
    'init_1_x:=-13.5', 'init_1_y:=0', 'init_1_z:=1',
    'max_vel:=2.0', 'max_acc:=2.0'
)
$dockerArgs = @(
    '-e', 'docker', 'run', '-d', '--name', $container,
    '--cpus', $Cpus,
    '--memory', "${MemoryGb}g",
    '--memory-swap', "${MemorySwapGb}g",
    '--pids-limit', $PidsLimit,
    '--mount', "type=bind,src=$workspaceWsl,dst=/workspace",
    '--mount', "type=bind,src=$lkhWsl,dst=/usr/local/bin/LKH,readonly",
    '--mount', "type=bind,src=$launchWsl,dst=/qualification/c2_native.launch,readonly",
    '--mount', "type=bind,src=$evidenceWsl,dst=/evidence"
)
if ($LaunchMode -eq 'shell_pid1_witness') {
    $dockerArgs += @(
        '--mount', "type=bind,src=$wrapperWsl,dst=/qualification/c2_pid1_signal_witness.sh,readonly",
        $image, 'bash', '/qualification/c2_pid1_signal_witness.sh'
    ) + $launchArgs
} else {
    $directLaunchCommand = 'source /opt/ros/noetic/setup.bash && source /workspace/devel/setup.bash && roslaunch /qualification/c2_native.launch ' + ($launchArgs -join ' ')
    $dockerArgs += @($image, 'bash', '-lc', $directLaunchCommand)
}

$startedAt = [DateTimeOffset]::UtcNow
$startedResult = Invoke-Wsl $dockerArgs
$containerId = $startedResult.Output -join ''
if ($startedResult.ExitCode -ne 0) { throw 'Failed to start PID-1 signal witness container.' }

try {
    Start-Sleep -Seconds $ObserveSeconds
    $stateResult = Invoke-Wsl @('-e', 'docker', 'inspect', $container)
    $state = $stateResult.Output -join "`n"
    $stateExitCode = $stateResult.ExitCode
    Write-Utf8NoBom (Join-Path $evidence 'container-state.json') $state
    Write-Utf8NoBom (Join-Path $evidence 'container-state.stderr.log') ($stateResult.ErrorOutput -join "`n")
    if ($stateExitCode -ne 0) { throw 'Unable to inspect PID-1 witness container.' }
    $logsResult = Invoke-Wsl @('-e', 'timeout', '15s', 'docker', 'logs', '--timestamps', $container)
    Write-Utf8NoBom (Join-Path $evidence 'docker-logs.log') ($logsResult.Output -join "`n")
    Write-Utf8NoBom (Join-Path $evidence 'docker-logs.stderr.log') ($logsResult.ErrorOutput -join "`n")
    $until = [DateTimeOffset]::UtcNow
    $eventsResult = Invoke-Wsl @('-e', 'docker', 'events', '--since', $startedAt.ToUnixTimeSeconds(), '--until', $until.ToUnixTimeSeconds(), '--filter', "container=$container", '--format', '{{json .}}')
    Write-Utf8NoBom (Join-Path $evidence 'docker-events.jsonl') ($eventsResult.Output -join "`n")
    Write-Utf8NoBom (Join-Path $evidence 'docker-events.stderr.log') ($eventsResult.ErrorOutput -join "`n")
    Write-Utf8NoBom (Join-Path $evidence 'witness-case.json') ([ordered]@{
        schema_version = 'c2-pid1-signal-witness-v2'
        case_id = $CaseId
        launch_mode = $LaunchMode
        container = $container
        container_id = $containerId.Trim()
        started_at_utc = $startedAt.ToString('o')
        observed_until_utc = $until.ToString('o')
        observe_seconds = $ObserveSeconds
        resource_limits = @{ cpus = $Cpus; memory_gb = $MemoryGb; memory_swap_gb = $MemorySwapGb; pids = $PidsLimit }
        docker_logs_exit_code = $logsResult.ExitCode
        docker_events_exit_code = $eventsResult.ExitCode
        contract = 'Diagnostic-only: one upstream C2/MARSIM UAV with the renderer timer-lifetime compatibility patch. No target, selector, QD, RL, RFG, public navigation trigger, planner, controller, dynamics, map, or vehicle change. The only varied factor is the documented Docker PID-1 launch mode.'
    })
    Write-Output $state
} catch {
    Write-Utf8NoBom (Join-Path $evidence 'runner-error.json') ([ordered]@{
        case_id = $CaseId
        error = $_.Exception.ToString()
    })
    throw
} finally {
    Invoke-Wsl @('-e', 'docker', 'rm', '-f', $container) | Out-Null
}
