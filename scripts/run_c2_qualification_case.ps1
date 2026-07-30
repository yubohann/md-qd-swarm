param(
    [Parameter(Mandatory = $true)][ValidateSet('open_plan_office', 'cubicle_office', 'octa_maze')][string]$Map,
    [Parameter(Mandatory = $true)][ValidateSet(1, 2)][int]$Agents,
    [Parameter(Mandatory = $true)][string]$CaseId,
    [ValidateSet('Runtime', 'TaskProgress', 'ObservationSchema', 'ResetFingerprint', 'TargetSearchObservation', 'PublicSweep')][string]$ProbeMode = 'Runtime',
    [double]$Init1X = 0.0,
    [double]$Init1Y = 0.0,
    [double]$Init1Z = 0.0,
    [double]$Init2X = 0.0,
    [double]$Init2Y = 0.0,
    [double]$Init2Z = 0.0,
    [ValidateRange(1, 16)][int]$Cpus = 8,
    [ValidateRange(2, 14)][int]$MemoryGb = 12,
    [ValidateRange(2, 18)][int]$MemorySwapGb = 14,
    [ValidateRange(256, 4096)][int]$PidsLimit = 2048
)

$ErrorActionPreference = 'Continue'
$officialStarts = switch ($Map) {
    'open_plan_office' { @(5.0, 1.0, 1.0, 3.0, 1.0, 1.0) }
    'cubicle_office' { @(-13.5, 0.0, 1.0, -13.5, -1.0, 1.0) }
    'octa_maze' { @(-14.0, 2.6, 1.0, -14.0, -2.3, 1.0) }
}
$startParameterNames = @('Init1X', 'Init1Y', 'Init1Z', 'Init2X', 'Init2Y', 'Init2Z')
$startWasOverridden = ($startParameterNames | Where-Object { $PSBoundParameters.ContainsKey($_) }).Count -gt 0
if (-not $PSBoundParameters.ContainsKey('Init1X')) { $Init1X = $officialStarts[0] }
if (-not $PSBoundParameters.ContainsKey('Init1Y')) { $Init1Y = $officialStarts[1] }
if (-not $PSBoundParameters.ContainsKey('Init1Z')) { $Init1Z = $officialStarts[2] }
if (-not $PSBoundParameters.ContainsKey('Init2X')) { $Init2X = $officialStarts[3] }
if (-not $PSBoundParameters.ContainsKey('Init2Y')) { $Init2Y = $officialStarts[4] }
if (-not $PSBoundParameters.ContainsKey('Init2Z')) { $Init2Z = $officialStarts[5] }
$root = Split-Path -Parent $PSScriptRoot
$localBuild = Join-Path $root 'external\build\c2-explorer-docker'
$legacyBuild = Join-Path (Join-Path (Split-Path -Parent $root) 'aerocity-method') 'external\build\c2-explorer-docker'
if (Test-Path -LiteralPath $localBuild) {
    $build = $localBuild
    $buildSource = 'md_qd_swarm_local_build'
} elseif (Test-Path -LiteralPath $legacyBuild) {
    # Reuse the existing locked C2 catkin workspace rather than copy a large build artifact.
    $build = $legacyBuild
    $buildSource = 'aerocity_method_locked_build_fallback'
} else {
    throw "C2 catkin workspace is unavailable at $localBuild or $legacyBuild"
}
$launch = Join-Path $root 'configs\external\c2_container\open_plan_office_cpu_2uav.launch'
$runtimeProbe = Join-Path $root 'scripts\external_smoke_helpers\c2_runtime_probe.py'
$taskProgressProbe = Join-Path $root 'scripts\external_smoke_helpers\c2_task_progress_probe.py'
$observationSchemaProbe = Join-Path $root 'scripts\external_smoke_helpers\c2_observation_schema_probe.py'
$targetSearchObservationProbe = Join-Path $root 'scripts\external_smoke_helpers\c2_target_search_observation_probe.py'
$targetSearchObservationMetrics = Join-Path $root 'scripts\external_smoke_helpers\c2_target_search_observation_metrics.py'
$publicSweepProbe = Join-Path $root 'scripts\external_smoke_helpers\c2_public_sweep_probe.py'
$publicSweepMetrics = Join-Path $root 'scripts\external_smoke_helpers\c2_public_sweep_metrics.py'
$publicSweepConfig = Join-Path $root 'configs\external\c2_public_sweep.json'
$resetFingerprintProbe = Join-Path $root 'scripts\external_smoke_helpers\c2_reset_fingerprint_probe.py'
$resetFingerprintMetrics = Join-Path $root 'scripts\external_smoke_helpers\c2_reset_fingerprint_metrics.py'
$observationSchemaMetrics = Join-Path $root 'scripts\external_smoke_helpers\c2_observation_schema_metrics.py'
$velocityEvidence = Join-Path $root 'scripts\external_smoke_helpers\c2_velocity_evidence.py'
$progressMetrics = Join-Path $root 'scripts\external_smoke_helpers\c2_progress_metrics.py'
$evidence = if ($ProbeMode -in @('TargetSearchObservation', 'PublicSweep')) {
    Join-Path $root ('private_eval\c2\' + $CaseId)
} else {
    Join-Path $root ('reports\benchmark-qualification\c2\' + $CaseId)
}
New-Item -ItemType Directory -Force -Path $evidence | Out-Null

if ($ProbeMode -eq 'Runtime') {
    $probe = $runtimeProbe
    $probeArtifact = 'runtime.json'
    $probeExtraArgs = "--max-velocity-mps 2.0 --speed-tolerance-ratio 1.5"
} elseif ($ProbeMode -eq 'TaskProgress') {
    $probe = $taskProgressProbe
    $probeArtifact = 'task-progress.json'
    $probeExtraArgs = "--voxel-size-m 0.1 --minimum-growth-voxels 1000"
} elseif ($ProbeMode -eq 'ObservationSchema') {
    $probe = $observationSchemaProbe
    $probeArtifact = 'observation-schema.json'
    $probeExtraArgs = ""
} elseif ($ProbeMode -eq 'TargetSearchObservation') {
    $probe = $targetSearchObservationProbe
    $probeArtifact = 'target-search-observations.private.json'
    $probeExtraArgs = "--episode-id development-episode-000 --max-sync-delta-seconds 0.05 --trigger-native-planner"
} elseif ($ProbeMode -eq 'PublicSweep') {
    $probe = $publicSweepProbe
    $probeArtifact = 'target-search-observations.private.json'
    $probeExtraArgs = "--episode-id development-episode-000 --max-sync-delta-seconds 0.05 --config '/qualification/c2_public_sweep.json' --pcd '/workspace/src/MARSIM/map_generator/resource/$Map.pcd'"
} else {
    $probe = $resetFingerprintProbe
    $probeArtifact = 'reset-fingerprint.json'
    $probeExtraArgs = "--observe-seconds 8 --position-tolerance-m 0.5 --quantization-m 0.1"
}

function Write-Utf8NoBom([string]$Path, [string]$Content) {
    [System.IO.File]::WriteAllText($Path, $Content, [System.Text.UTF8Encoding]::new($false))
}

$running = (& wsl.exe -e docker ps --filter 'name=aerocity-c2-' --format '{{.Names}}') -join ''
if ($running.Trim()) {
    throw "Another C2 qualification container is running: $running"
}

$container = 'aerocity-c2-' + ($CaseId -replace '[^A-Za-z0-9_.-]', '-')
$existing = (& wsl.exe -e docker ps -a --filter "name=^/$container$" --format '{{.Names}}') -join ''
if ($existing.Trim()) {
    throw "Container already exists; use a new CaseId: $container"
}

function Convert-ToWslPath([string]$Path) {
    $resolved = (Resolve-Path -LiteralPath $Path).Path
    $drive = $resolved.Substring(0, 1).ToLowerInvariant()
    $tail = $resolved.Substring(2).Replace('\', '/')
    return "/mnt/$drive$tail"
}

$buildWsl = Convert-ToWslPath $build
$launchWsl = Convert-ToWslPath $launch
$probeWsl = Convert-ToWslPath $probe
$velocityEvidenceWsl = Convert-ToWslPath $velocityEvidence
$progressMetricsWsl = Convert-ToWslPath $progressMetrics
$observationSchemaMetricsWsl = Convert-ToWslPath $observationSchemaMetrics
$publicSweepConfigWsl = Convert-ToWslPath $publicSweepConfig
$evidenceWsl = Convert-ToWslPath $evidence
$lkhWsl = "$buildWsl/external-tools/LKH"

$launchArgs = @(
    "map_model:=$Map",
    "drone_num:=$Agents",
    "init_1_x:=$Init1X", "init_1_y:=$Init1Y", "init_1_z:=$Init1Z",
    "init_2_x:=$Init2X", "init_2_y:=$Init2Y", "init_2_z:=$Init2Z"
) -join ' '
$launchCommand = "source /opt/ros/noetic/setup.bash && source /workspace/devel/setup.bash && roslaunch /qualification/c2_cpu.launch $launchArgs"

$containerId = & wsl.exe -e docker run -d `
    --name $container `
    --cpus $Cpus `
    --memory "${MemoryGb}g" `
    --memory-swap "${MemorySwapGb}g" `
    --pids-limit $PidsLimit `
    --mount "type=bind,src=$buildWsl,dst=/workspace" `
    --mount "type=bind,src=$lkhWsl,dst=/usr/local/bin/LKH,readonly" `
    --mount "type=bind,src=$launchWsl,dst=/qualification/c2_cpu.launch,readonly" `
    --mount "type=bind,src=$probeWsl,dst=/qualification/probe.py,readonly" `
    --mount "type=bind,src=$publicSweepConfigWsl,dst=/qualification/c2_public_sweep.json,readonly" `
    --mount "type=bind,src=$evidenceWsl,dst=/evidence" `
    aerocity/c2-noetic-deps:20260729 `
    bash -lc $launchCommand
if ($LASTEXITCODE -ne 0) {
    throw 'Failed to start C2 qualification container'
}
if ($ProbeMode -eq 'Runtime') {
    # The compatibility probe imports this evidence helper from its own directory.
    & wsl.exe -e docker cp $velocityEvidenceWsl "$($container):/qualification/c2_velocity_evidence.py" 2>$null
} elseif ($ProbeMode -eq 'TaskProgress') {
    # The task-progress probe imports the pure voxel-accounting helper.
    & wsl.exe -e docker cp $progressMetricsWsl "$($container):/qualification/c2_progress_metrics.py" 2>$null
} elseif ($ProbeMode -eq 'ObservationSchema') {
    # The public observation probe derives source-observation IDs through this pure ledger.
    & wsl.exe -e docker cp $observationSchemaMetricsWsl "$($container):/qualification/c2_observation_schema_metrics.py" 2>$null
} elseif ($ProbeMode -eq 'TargetSearchObservation') {
    # ROS Noetic uses Python 3.8, so use the dependency-free schema-compatible helper.
    $targetSearchObservationMetricsWsl = Convert-ToWslPath $targetSearchObservationMetrics
    & wsl.exe -e docker cp $targetSearchObservationMetricsWsl "$($container):/qualification/c2_target_search_observation_metrics.py" 2>$null
} elseif ($ProbeMode -eq 'PublicSweep') {
    $publicSweepMetricsWsl = Convert-ToWslPath $publicSweepMetrics
    $targetSearchObservationMetricsWsl = Convert-ToWslPath $targetSearchObservationMetrics
    & wsl.exe -e docker cp $publicSweepMetricsWsl "$($container):/qualification/c2_public_sweep_metrics.py" 2>$null
    if ($LASTEXITCODE -ne 0) { throw 'Failed to copy the C2 public sweep metric helper into the container' }
    & wsl.exe -e docker cp $targetSearchObservationMetricsWsl "$($container):/qualification/c2_target_search_observation_metrics.py" 2>$null
} elseif ($ProbeMode -eq 'ResetFingerprint') {
    $resetFingerprintMetricsWsl = Convert-ToWslPath $resetFingerprintMetrics
    & wsl.exe -e docker cp $resetFingerprintMetricsWsl "$($container):/qualification/c2_reset_fingerprint_metrics.py" 2>$null
}
if ($LASTEXITCODE -ne 0) {
    throw 'Failed to copy the selected C2 probe helper into the container'
}

$inspectPath = Join-Path $evidence 'container-inspect.json'
Write-Utf8NoBom $inspectPath ((& wsl.exe -e docker inspect $container 2>$null) -join "`n")

Start-Sleep -Seconds 3
$probeCommand = "source /opt/ros/noetic/setup.bash && source /workspace/devel/setup.bash && python3 /qualification/probe.py --case-id '$CaseId' --map '$Map' --agents $Agents --init-1-x $Init1X --init-1-y $Init1Y --init-1-z $Init1Z --init-2-x $Init2X --init-2-y $Init2Y --init-2-z $Init2Z $probeExtraArgs --output '/evidence/$probeArtifact'"
$probeOutput = & wsl.exe -e docker exec $container bash -lc $probeCommand 2>&1
$probeExit = $LASTEXITCODE
Write-Utf8NoBom (Join-Path $evidence 'probe-output.log') ($probeOutput -join "`n")

$launchAlive = ((& wsl.exe -e docker inspect $container --format '{{.State.Running}}' 2>$null) -join '').Trim() -eq 'true'
$containerExitCode = [int](((& wsl.exe -e docker inspect $container --format '{{.State.ExitCode}}' 2>$null) -join '').Trim())
$oomKilled = ((& wsl.exe -e docker inspect $container --format '{{.State.OOMKilled}}' 2>$null) -join '').Trim() -eq 'true'
& wsl.exe -e sh -lc "docker logs '$container' > '$evidenceWsl/roslaunch.log' 2>&1" 2>$null
if ($launchAlive) {
    & wsl.exe -e sh -lc "docker stats '$container' --no-stream --format '{{json .}}' > '$evidenceWsl/resource-final.json'" 2>$null
    & wsl.exe -e docker stop --time 10 $container 2>$null | Out-Null
} else {
    Write-Utf8NoBom (Join-Path $evidence 'resource-final.json') '{}'
}

$probeArtifactExists = Test-Path -LiteralPath (Join-Path $evidence $probeArtifact)
$passed = $probeExit -eq 0 -and $probeArtifactExists -and $launchAlive -and -not $oomKilled

$initialPositions = [ordered]@{ agent_1 = @($Init1X, $Init1Y, $Init1Z) }
if ($Agents -ge 2) { $initialPositions['agent_2'] = @($Init2X, $Init2Y, $Init2Z) }

$summary = [ordered]@{
    schema_version = 'c2-qualification-case-v4'
    case_id = $CaseId
    map = $Map
    agents = $Agents
    container = $container
    container_id = ($containerId -join '').Trim()
    image = 'aerocity/c2-noetic-deps:20260729'
    workspace_build_source = $buildSource
    resource_limits = @{ cpus = $Cpus; memory_gb = $MemoryGb; memory_swap_gb = $MemorySwapGb; pids = $PidsLimit }
    initial_positions = $initialPositions
    initial_positions_source = $(if ($startWasOverridden) { 'explicit_override' } else { 'upstream_scene_launch' })
    probe_mode = $ProbeMode
    runtime_gate = @{
        warmup_seconds = 12.0
        observe_seconds = 30.0
        max_velocity_mps = 2.0
        speed_tolerance_ratio = 1.5
    }
    launch_wrapper = 'configs/external/c2_container/open_plan_office_cpu_2uav.launch'
    planner_source_modified = $false
    controller_equations_modified = $false
    dynamics_equations_modified = $false
    renderer_compatibility_change = 'upstream OpenGL renderer replaced by upstream CPU PCL renderer'
    runtime_compatibility_change = '200 Hz simulator/controller hot-path logging disabled'
    execution_owner = $(if ($ProbeMode -eq 'PublicSweep') { 'external_public_geometry_sweep_over_upstream_marsim_pid_and_dynamics' } elseif ($ProbeMode -eq 'TargetSearchObservation') { 'upstream_c2_frontier_planner' } else { 'qualification_probe_only' })
    probe_exit_code = $probeExit
    launch_alive_after_probe = $launchAlive
    container_exit_code_before_cleanup = $containerExitCode
    oom_killed = $oomKilled
    runtime_artifact = $probeArtifact
    runtime_artifact_exists = $probeArtifactExists
    status = $(if ($passed) { 'PASS' } else { 'FAIL' })
}
Write-Utf8NoBom (Join-Path $evidence 'case-summary.json') ($summary | ConvertTo-Json -Depth 6)
Write-Output ($summary | ConvertTo-Json -Compress)
exit $(if ($passed) { 0 } else { 8 })
