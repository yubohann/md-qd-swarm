<#
Clone verified official repositories associated with the 2026 HM3D-use paper corpus.
Only author-linked or repository-description-confirmed implementations are included.
Shallow clones and disabled LFS keep this reference corpus bounded.
#>
[CmdletBinding()]
param(
    [string]$Root = 'E:\HM3D_2026_papers_and_repos'
)

$ErrorActionPreference = 'Stop'
$repoRoot = Join-Path $Root 'official_repositories'
New-Item -ItemType Directory -Force -Path $repoRoot | Out-Null

$repos = @(
    @{ paper_id = '2607.25448'; paper = 'Room-Mediated Co-occurrence'; repo = 'UTS-RI/RPV-SemNav'; evidence = 'Paper project page and GitHub description.' },
    @{ paper_id = '2607.21025'; paper = 'ZONDA'; repo = $null; evidence = 'No official repository found after author-link and GitHub exact-title checks.' },
    @{ paper_id = '2607.18200'; paper = 'Learning Adaptive Safety Margins'; repo = 'junyi2005/safety-critic'; evidence = 'Paper project page and GitHub description.' },
    @{ paper_id = '2607.17938'; paper = 'MuViSeg'; repo = $null; evidence = 'No official repository found after author-link and GitHub exact-title checks.' },
    @{ paper_id = '2607.15758'; paper = 'SkillNav'; repo = 'XiandaGuo/SkillNav'; evidence = 'Linked in arXiv HTML; checked separately because the URL may no longer be public.' },
    @{ paper_id = '2607.14514'; paper = 'VTM-Nav'; repo = $null; evidence = 'No official repository found after author-link and GitHub exact-title checks.' },
    @{ paper_id = '2607.10991'; paper = 'Think When It Matters'; repo = $null; evidence = 'No official repository found after author-link and GitHub exact-title checks.' },
    @{ paper_id = '2607.13072'; paper = 'HRO'; repo = $null; evidence = 'No official repository found after author-link and GitHub exact-title checks.' },
    @{ paper_id = '2607.09971'; paper = 'TopoExplore'; repo = $null; evidence = 'No official repository found after author-link and GitHub exact-title checks.' },
    @{ paper_id = '2607.06534'; paper = 'CAIRN'; repo = $null; evidence = 'A public project website exists, but no public implementation repository was found.' },
    @{ paper_id = '2606.30696'; paper = 'ViTL'; repo = $null; evidence = 'No official repository found after author-link and GitHub exact-title checks.' },
    @{ paper_id = '2606.18634'; paper = 'EffiNav'; repo = $null; evidence = 'No official repository found after author-link and GitHub exact-title checks.' },
    @{ paper_id = '2606.14267'; paper = 'FloVerse'; repo = 'wikiahuang/floverse'; evidence = 'Author GitHub account and project page.' },
    @{ paper_id = '2606.08992'; paper = 'SpaceVLN'; repo = 'Charles-Donne/SpaceVLN'; evidence = 'Project page and matching repository.' },
    @{ paper_id = '2606.01788'; paper = 'PlatonicNav'; repo = 'AIGeeksGroup/PlatonicNav'; evidence = 'Direct arXiv HTML link.' },
    @{ paper_id = '2606.01313'; paper = 'PSG-Nav'; repo = 'Chenrf1121/psg-nav'; evidence = 'Project page and repository description: ICML 2026.' },
    @{ paper_id = '2605.27582'; paper = 'Uni-LaViRA'; repo = 'NJU-R-L-Group-Embodied-Lab/uni-lavira-code'; evidence = 'Exact paper title in GitHub description.' },
    @{ paper_id = '2605.22814'; paper = 'Remember to be Curious'; repo = 'recuriosity/recuriosity'; evidence = 'Exact paper title in GitHub description.' },
    @{ paper_id = '2605.15597'; paper = 'CM-EVS'; repo = 'Strange-animalss/CM-EVS'; evidence = 'Exact code-release statement in GitHub description.' },
    @{ paper_id = '2605.09869'; paper = 'ConsistNav'; repo = 'wanghaosen0813/ConsistNav-anonymous-release'; evidence = 'Exact anonymous-release repository description.' },
    @{ paper_id = '2605.01700'; paper = 'TrajRAG'; repo = $null; evidence = 'No official repository found after author-link and GitHub exact-title checks.' },
    @{ paper_id = '2604.12486'; paper = 'DeCoNav'; repo = $null; evidence = 'No official repository found after author-link and GitHub exact-title checks.' },
    @{ paper_id = '2604.03139'; paper = 'FSUNav'; repo = $null; evidence = 'No official repository found after author-link and GitHub exact-title checks.' },
    @{ paper_id = '2604.02318'; paper = 'Stop Wandering'; repo = $null; evidence = 'No official repository found after author-link and GitHub exact-title checks.' },
    @{ paper_id = '2603.28691'; paper = 'DRIVE-Nav'; repo = 'coolmaoguo/DRIVE-Nav'; evidence = 'Author project page and matching repository.' },
    @{ paper_id = '2603.26788'; paper = 'ReMemNav'; repo = $null; evidence = 'No official repository found after author-link and GitHub exact-title checks.' },
    @{ paper_id = '2603.18624'; paper = 'REST'; repo = $null; evidence = 'The only GitHub link in the paper is a dependency, json_repair, not REST implementation.' },
    @{ paper_id = '2603.18443'; paper = 'SR-Nav'; repo = 'Mzyw-1314/SR-Nav'; evidence = 'Direct arXiv HTML link and GitHub description says official code.' },
    @{ paper_id = '2603.17712'; paper = 'AERR-Nav'; repo = 'kim-os/AERR-Nav'; evidence = 'Direct arXiv HTML link.' },
    @{ paper_id = '2603.06445'; paper = 'WanderDream'; repo = 'RuipingL/WanderDream'; evidence = 'Direct arXiv HTML link and repository description.' },
    @{ paper_id = '2603.03935'; paper = 'DISC'; repo = 'DFKI-NI/DISC'; evidence = 'Direct arXiv HTML link; checked separately because the URL may no longer be public.' },
    @{ paper_id = '2603.03953'; paper = 'RVN-Bench'; repo = 'Sequor-Robotics-Research/RVN-Bench'; evidence = 'Project page and matching repository.' },
    @{ paper_id = '2602.21198'; paper = 'Reflective Test-Time Planning'; repo = 'Reflective-Test-Time-Planning/Reflective-Test-Time-Planning'; local_path = 'E:\h\rttp'; evidence = 'Direct arXiv HTML link. A short path is required on Windows because the repository contains very long asset paths.' },
    @{ paper_id = '2602.12971'; paper = 'INHerit-SG'; repo = 'FangYukTung/HM3DSem-SQR'; evidence = 'Author project page and matching HM3D semantic-query repository.' },
    @{ paper_id = '2602.05467'; paper = 'MerNav'; repo = $null; evidence = 'Public project page exists, but no implementation repository was found.' },
    @{ paper_id = '2601.21409'; paper = 'DSCD-Nav'; repo = $null; evidence = 'No official repository found after author-link and GitHub exact-title checks.' },
    @{ paper_id = '2606.03509'; paper = 'EvoMemNav'; repo = 'caicaiya123/EvoMemNav'; evidence = 'Exact paper name in repository description; repository is currently an empty or near-empty release.' },
    @{ paper_id = '10.1109/LRA.2026.3655277'; paper = 'Curiosity-Driven Zero-Shot Object Navigation'; repo = $null; evidence = 'No official repository found after exact-title check.' },
    @{ paper_id = '10.1109/LRA.2026.3653375'; paper = 'RUSH'; repo = $null; evidence = 'No official repository found after exact-title check.' },
    @{ paper_id = '10.1109/ACCESS.2026.3712357'; paper = 'ForesightNav'; repo = $null; evidence = 'Paper linked an anonymous 4open.science URL, but it is no longer cloneable.' },
    @{ paper_id = '10.1109/ACCESS.2026.3704550'; paper = 'VOCA'; repo = $null; evidence = 'No official repository found after exact-title check.' }
)

$records = @()
foreach ($entry in $repos) {
    $record = [ordered]@{ paper_id = $entry.paper_id; paper = $entry.paper; repository = $entry.repo; evidence = $entry.evidence; local_path = $null; status = $null; commit = $null; detail = $null }
    if (-not $entry.repo) { $record.status = 'no_public_official_repository_found'; $records += [pscustomobject]$record; continue }
    $name = $entry.repo.Replace('/', '__')
    $path = Join-Path $repoRoot $name
    if ($entry.local_path) { $path = $entry.local_path }
    $record.local_path = $path
    if (Test-Path -LiteralPath (Join-Path $path '.git')) {
        $record.status = 'already_cloned'
        $record.commit = (& git -C $path rev-parse HEAD).Trim()
        $records += [pscustomobject]$record
        continue
    }
    try {
        $env:GIT_LFS_SKIP_SMUDGE = '1'
        $gitOutput = & git clone --depth 1 --no-tags "https://github.com/$($entry.repo).git" $path 2>&1
        $gitExitCode = $LASTEXITCODE
        if ($gitExitCode -ne 0) { throw "git clone exited ${gitExitCode}: $($gitOutput -join ' ')" }
        $record.status = 'cloned'
        $record.commit = (& git -C $path rev-parse HEAD).Trim()
    } catch {
        $record.status = 'clone_failed'
        $record.detail = $_.Exception.Message
    } finally { Remove-Item Env:GIT_LFS_SKIP_SMUDGE -ErrorAction SilentlyContinue }
    $records += [pscustomobject]$record
}

$manifest = [ordered]@{
    generated_at = (Get-Date).ToString('o')
    cutoff = '2026-07-31'
    policy = 'Only official or author-linked repositories; shallow clone; Git LFS files are intentionally not fetched.'
    repositories = $records
}
$manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $Root 'official_repository_manifest.json') -Encoding utf8
$records | Group-Object status | Sort-Object Name | ForEach-Object { "{0}: {1}" -f $_.Name, $_.Count }
