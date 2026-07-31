param(
    [Parameter(Mandatory = $true)]
    [string]$OverlayWorktree
)

$ErrorActionPreference = 'Stop'

function Get-RepoRoot {
    return Split-Path -Parent $PSScriptRoot
}

$root = Get-RepoRoot
$patch = Join-Path $root 'patches\c2\0001-pcl-render-local-timer-lifetime.patch'
$source = Join-Path $OverlayWorktree 'src\MARSIM\local_sensing\src\pointcloud_render_node.cpp'

if (-not (Test-Path -LiteralPath $patch)) {
    throw "Required compatibility patch is missing: $patch"
}
if (-not (Test-Path -LiteralPath $source)) {
    throw "C2 overlay source is missing: $source"
}

$sourceText = Get-Content -LiteralPath $source -Raw
if ($sourceText -match 'ros::Timer local_sensing_timer;\s*\r?\n\s*ros::Timer pose_timer;\s*\r?\n\s*ros::Timer dynobj_timer;') {
    Write-Output 'C2 renderer timer-lifetime patch is already applied.'
    exit 0
}

if ($sourceText -notmatch 'ros::Timer local_sensing_timer, pose_timer, dynobj_timer;') {
    throw 'C2 renderer source does not match the locked upstream timer declaration; refusing to patch an unknown revision.'
}

& git -C $OverlayWorktree apply --check $patch
if ($LASTEXITCODE -ne 0) {
    throw 'The compatibility patch does not apply cleanly. Inspect the overlay revision instead of forcing it.'
}
& git -C $OverlayWorktree apply $patch
if ($LASTEXITCODE -ne 0) {
    throw 'git apply failed while applying the C2 renderer compatibility patch.'
}
Write-Output 'Applied C2 renderer timer-lifetime compatibility patch.'
