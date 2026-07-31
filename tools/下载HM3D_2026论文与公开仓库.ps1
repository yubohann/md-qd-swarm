<#
Download public PDF copies of verified 2026 HM3D-use papers.
Official public copies only. No paywall bypass. No HM3D scene assets.
#>
[CmdletBinding()]
param(
    [string]$Root = 'E:\HM3D_2026_papers_and_repos',
    [switch]$RetryFailed
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

$papers = @(
    @{ id = '2607.25448'; title = 'Room-Mediated Co-occurrence for Zero-Shot Object-Centric Semantic Navigation via Frontier Scoring'; kind = 'arxiv' },
    @{ id = '2607.21025'; title = 'ZONDA: Zero-shot Object Navigation with Dynamic Avoidance in Multi-floor Environments'; kind = 'arxiv' },
    @{ id = '2607.18200'; title = 'Learning Adaptive Safety Margins for Visual Navigation'; kind = 'arxiv' },
    @{ id = '2607.17938'; title = 'MuViSeg: Multi-View Segment Correspondences from Dense Geometry Priors'; kind = 'arxiv' },
    @{ id = '2607.15758'; title = 'SkillNav: Score-Level Skill Intervention for Zero-Shot Object Goal Navigation'; kind = 'arxiv' },
    @{ id = '2607.14514'; title = 'VTM-Nav: Harnessing Cross-Episode Experience for Object-Goal Navigation with Hierarchical Visual-Topological Memory'; kind = 'arxiv' },
    @{ id = '2607.10991'; title = 'Think When It Matters: Conditional VLM Reasoning for Social Navigation with RL Policies'; kind = 'arxiv' },
    @{ id = '2607.13072'; title = 'HRO: Hierarchical Room-to-Object Framework for Zero-Shot Object Goal Navigation with Large Language Models'; kind = 'arxiv' },
    @{ id = '2607.09971'; title = 'TopoExplore: Topological Discrimination for Archive-Based Exploration'; kind = 'arxiv' },
    @{ id = '2607.06534'; title = 'CAIRN: Cross-Room 3D Scene Understanding with Topology-Aware Large Multimodal Models'; kind = 'arxiv' },
    @{ id = '2606.30696'; title = 'ViTL: Temporal Logic-Guided Zero-Shot Natural Language Navigation via Vision-Language Models'; kind = 'arxiv' },
    @{ id = '2606.18634'; title = 'EffiNav: Fusing Depth and Vision-Language for Efficient Object Goal Navigation'; kind = 'arxiv' },
    @{ id = '2606.14267'; title = 'FloVerse: Floor Plan-Guided Multi-Modal Navigation'; kind = 'arxiv' },
    @{ id = '2606.08992'; title = 'SpaceVLN: A Zero-Shot Vision-and-Language Navigation Agent with Online Spatial Cognitive Memory and Reasoning'; kind = 'arxiv' },
    @{ id = '2606.03509'; title = 'EvoMemNav: Efficient Self-Evolving Fine-Grained Memory for Zero-Shot Embodied Navigation'; kind = 'arxiv' },
    @{ id = '2606.01788'; title = 'PlatonicNav: Unveiling Semantic Correspondence in Navigation with Platonic Topological Maps'; kind = 'arxiv' },
    @{ id = '2606.01313'; title = 'PSG-Nav: Probabilistic Scene Graph Navigation via Multiverse Decision Making'; kind = 'arxiv' },
    @{ id = '2605.27582'; title = 'Uni-LaViRA: Language-Vision-Robot Actions Translation for Unified Embodied Navigation'; kind = 'arxiv' },
    @{ id = '2605.22814'; title = 'Remember to be Curious: Episodic Context and Persistent Worlds for 3D Exploration'; kind = 'arxiv' },
    @{ id = '2605.15597'; title = 'CM-EVS: Sparse Panoramic RGB-D-Pose Data for Complete Scene Coverage'; kind = 'arxiv' },
    @{ id = '2605.09869'; title = 'ConsistNav: Closing the Action Consistency Gap in Zero-Shot Object Navigation with Semantic Executive Control'; kind = 'arxiv' },
    @{ id = '2605.01700'; title = 'TrajRAG: Retrieving Geometric-Semantic Experience for Zero-Shot Object Navigation'; kind = 'arxiv' },
    @{ id = '2604.12486'; title = 'DeCoNav: Dialog enhanced Long-Horizon Collaborative Vision-Language Navigation'; kind = 'arxiv' },
    @{ id = '2604.03139'; title = 'FSUNav: A Cerebrum-Cerebellum Architecture for Fast, Safe, and Universal Zero-Shot Goal-Oriented Navigation'; kind = 'arxiv' },
    @{ id = '2604.02318'; title = 'Stop Wandering: Efficient Vision-Language Navigation via Metacognitive Reasoning'; kind = 'arxiv' },
    @{ id = '2603.28691'; title = 'DRIVE-Nav: Directional Reasoning, Inspection, and Verification for Efficient Open-Vocabulary Navigation'; kind = 'arxiv' },
    @{ id = '2603.26788'; title = 'ReMemNav: A Rethinking and Memory-Augmented Framework for Zero-Shot Object Navigation'; kind = 'arxiv' },
    @{ id = '2603.18624'; title = 'REST: Receding Horizon Explorative Steiner Tree for Zero-Shot Object-Goal Navigation'; kind = 'arxiv' },
    @{ id = '2603.18443'; title = 'SR-Nav: Spatial Relationships Matter for Zero-shot Object Goal Navigation'; kind = 'arxiv' },
    @{ id = '2603.17712'; title = 'AERR-Nav: Adaptive Exploration-Recovery-Reminiscing Strategy for Zero-Shot Object Navigation'; kind = 'arxiv' },
    @{ id = '2603.06445'; title = 'What if? Emulative Simulation with World Models for Situated Reasoning'; kind = 'arxiv' },
    @{ id = '2603.03935'; title = 'DISC: Dense Integrated Semantic Context for Large-Scale Open-Set Semantic Mapping'; kind = 'arxiv' },
    @{ id = '2603.03953'; title = 'RVN-Bench: A Benchmark for Reactive Visual Navigation'; kind = 'arxiv' },
    @{ id = '10.1109/LRA.2026.3655277'; title = 'Curiosity-Driven Zero-Shot Object Navigation With Vision-Language Models'; kind = 'doi' },
    @{ id = '2602.21198'; title = 'Learning from Trials and Errors: Reflective Test-Time Planning for Embodied LLMs'; kind = 'arxiv' },
    @{ id = '2602.12971'; title = 'INHerit-SG: Incremental Hierarchical Semantic Scene Graphs with RAG-Style Retrieval'; kind = 'arxiv' },
    @{ id = '2602.05467'; title = 'MerNav: A Highly Generalizable Memory-Execute-Review Framework for Zero-Shot Object Goal Navigation'; kind = 'arxiv' },
    @{ id = '10.1109/LRA.2026.3653375'; title = 'RUSH: Recursive and Scalable 3D Coarse to Fine Path Planning'; kind = 'doi' },
    @{ id = '2601.21409'; title = 'DSCD-Nav: Dual-Stance Cooperative Debate for Object Navigation'; kind = 'arxiv' },
    @{ id = '10.1109/ACCESS.2026.3712357'; title = 'ForesightNav: Adaptive Semantic-Geometric Planning for Universal Zero-Shot Goal-Oriented Navigation'; kind = 'doi' },
    @{ id = '10.1109/ACCESS.2026.3704550'; title = 'VOCA: A VLM-Optimized Call Approach for Zero-Shot Navigation Using Target-Context Cues'; kind = 'doi' }
)

$pdfRoot = Join-Path $Root 'papers_pdf'
New-Item -ItemType Directory -Force -Path $pdfRoot | Out-Null

function Test-PdfFile([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return $false }
    if ((Get-Item -LiteralPath $Path).Length -lt 1024) { return $false }
    $stream = [System.IO.File]::OpenRead($Path)
    try {
        $bytes = New-Object byte[] 4
        [void]$stream.Read($bytes, 0, 4)
        return [System.Text.Encoding]::ASCII.GetString($bytes) -eq '%PDF'
    } finally { $stream.Dispose() }
}

function Get-OpenAlexPdfUrl([string]$Doi) {
    $encoded = [uri]::EscapeDataString("https://doi.org/$Doi")
    $work = Invoke-RestMethod -Uri "https://api.openalex.org/works/$encoded" -Headers @{ 'User-Agent' = 'HM3D-literature-audit/1.0' }
    foreach ($location in @($work.best_oa_location, $work.primary_location)) {
        if ($location -and $location.pdf_url) { return $location.pdf_url }
    }
    return $null
}

function Get-CrossrefPdfUrl([string]$Doi) {
    $encoded = [uri]::EscapeDataString($Doi)
    $message = (Invoke-RestMethod -Uri "https://api.crossref.org/works/$encoded" -Headers @{ 'User-Agent' = 'HM3D-literature-audit/1.0' }).message
    foreach ($link in @($message.link)) {
        if ($link.URL -match '(?i)\.pdf(?:\?|$)' -or $link.'content-type' -match '(?i)pdf') { return $link.URL }
    }
    return $null
}

$records = @()
foreach ($paper in $papers) {
    $safeId = $paper.id -replace '[^A-Za-z0-9._-]', '_'
    $file = Join-Path $pdfRoot "$safeId.pdf"
    $record = [ordered]@{ id = $paper.id; kind = $paper.kind; title = $paper.title; source_url = $null; local_pdf = $file; status = $null; detail = $null; bytes = $null }
    if (Test-PdfFile $file) {
        $record.status = 'already_downloaded'; $record.bytes = (Get-Item -LiteralPath $file).Length; $records += [pscustomobject]$record; continue
    }
    try {
        if ($paper.kind -eq 'arxiv') { $record.source_url = "https://arxiv.org/pdf/$($paper.id)" }
        else {
            $record.source_url = Get-OpenAlexPdfUrl $paper.id
            if (-not $record.source_url) { $record.source_url = Get-CrossrefPdfUrl $paper.id }
        }
        if (-not $record.source_url) { throw 'No official open PDF URL was exposed by OpenAlex.' }
        $partial = "$file.part"
        Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue
        Invoke-WebRequest -Uri $record.source_url -OutFile $partial -MaximumRedirection 5 -Headers @{ 'User-Agent' = 'Mozilla/5.0 HM3D-literature-audit/1.0' }
        if (-not (Test-PdfFile $partial)) { Remove-Item -LiteralPath $partial -Force -ErrorAction SilentlyContinue; throw 'The public URL did not return a valid PDF.' }
        Move-Item -LiteralPath $partial -Destination $file -Force
        $record.status = 'downloaded'; $record.bytes = (Get-Item -LiteralPath $file).Length
    } catch { $record.status = 'download_failed'; $record.detail = $_.Exception.Message }
    $records += [pscustomobject]$record
}

$manifest = [ordered]@{
    generated_at = (Get-Date).ToString('o')
    cutoff = '2026-07-31'
    definition = '2026 papers that directly cite HM3D and whose abstract explicitly reports HM3D training, evaluation, data construction, or benchmarking.'
    public_pdf_policy = 'Official open copies only; no paywall bypass.'
    papers = $records
}
$manifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $Root 'paper_download_manifest.json') -Encoding utf8
$records | Group-Object status | Sort-Object Name | ForEach-Object { "{0}: {1}" -f $_.Name, $_.Count }
