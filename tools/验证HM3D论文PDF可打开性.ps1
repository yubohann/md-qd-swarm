<#
.SYNOPSIS
Validates that every downloaded PDF in the HM3D 2026 literature corpus can be
parsed by Poppler's pdftotext, rather than merely checking its extension.

.DESCRIPTION
The script reads paper_download_manifest.json, checks each listed local PDF,
and writes pdf_openability_audit.json beside the manifest. It does not attempt
to fetch paywalled articles or alter the source PDFs.
#>
[CmdletBinding()]
param(
    [string]$Root = 'E:\HM3D_2026_papers_and_repos',
    [string]$ManifestPath,
    [string]$OutputPath
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

if (-not $ManifestPath) {
    $ManifestPath = Join-Path $Root 'paper_download_manifest.json'
}
if (-not $OutputPath) {
    $OutputPath = Join-Path $Root 'pdf_openability_audit.json'
}

function Resolve-PdfToText {
    $knownPath = Join-Path ${env:ProgramFiles} 'Git\mingw64\bin\pdftotext.exe'
    if (Test-Path -LiteralPath $knownPath) {
        return $knownPath
    }
    $command = Get-Command 'pdftotext.exe' -ErrorAction SilentlyContinue
    if ($command) {
        return $command.Source
    }
    throw 'pdftotext.exe was not found. Install Poppler or Git for Windows with its bundled pdftotext.'
}

function Test-PdfHeader([string]$Path) {
    $stream = [System.IO.File]::OpenRead($Path)
    try {
        $bytes = New-Object byte[] 5
        $read = $stream.Read($bytes, 0, $bytes.Length)
        return $read -eq 5 -and [System.Text.Encoding]::ASCII.GetString($bytes) -eq '%PDF-'
    } finally {
        $stream.Dispose()
    }
}

function Test-PdfEofMarker([string]$Path) {
    $stream = [System.IO.File]::OpenRead($Path)
    try {
        $length = $stream.Length
        $readLength = [Math]::Min(2048, $length)
        [void]$stream.Seek(-$readLength, [System.IO.SeekOrigin]::End)
        $bytes = New-Object byte[] $readLength
        [void]$stream.Read($bytes, 0, $readLength)
        return [System.Text.Encoding]::ASCII.GetString($bytes) -match '%%EOF'
    } finally {
        $stream.Dispose()
    }
}

if (-not (Test-Path -LiteralPath $ManifestPath)) {
    throw "Manifest does not exist: $ManifestPath"
}

$pdfToText = Resolve-PdfToText
$manifest = Get-Content -Raw -LiteralPath $ManifestPath | ConvertFrom-Json
$records = @()

foreach ($paper in $manifest.papers) {
    $path = [string]$paper.local_pdf
    $record = [ordered]@{
        id = [string]$paper.id
        title = [string]$paper.title
        local_pdf = $path
        file_exists = Test-Path -LiteralPath $path -PathType Leaf
        bytes = $null
        pdf_header = $false
        eof_marker = $false
        pdftotext_exit_code = $null
        extracted_text_bytes = $null
        status = $null
        detail = $null
    }

    if (-not $record.file_exists) {
        $record.status = 'missing'
        $record.detail = 'The manifest entry has no local PDF file.'
        $records += [pscustomobject]$record
        continue
    }

    try {
        $record.bytes = (Get-Item -LiteralPath $path).Length
        if ($record.bytes -lt 1024) {
            $record.status = 'invalid'
            $record.detail = 'The file is smaller than 1024 bytes.'
            $records += [pscustomobject]$record
            continue
        }

        $record.pdf_header = Test-PdfHeader $path
        $record.eof_marker = Test-PdfEofMarker $path
        if (-not $record.pdf_header) {
            $record.status = 'invalid'
            $record.detail = 'The file does not begin with a PDF header.'
            $records += [pscustomobject]$record
            continue
        }

        $temporaryText = Join-Path $env:TEMP ("hm3d-pdf-openability-{0}.txt" -f [guid]::NewGuid().ToString('N'))
        try {
            & $pdfToText '-q' '-enc' 'UTF-8' $path $temporaryText
            $record.pdftotext_exit_code = $LASTEXITCODE
            if (Test-Path -LiteralPath $temporaryText) {
                $record.extracted_text_bytes = (Get-Item -LiteralPath $temporaryText).Length
            } else {
                $record.extracted_text_bytes = 0
            }
        } finally {
            Remove-Item -LiteralPath $temporaryText -Force -ErrorAction SilentlyContinue
        }

        if ($record.pdftotext_exit_code -ne 0) {
            $record.status = 'unreadable'
            $record.detail = 'pdftotext could not parse the complete PDF.'
        } elseif ($record.extracted_text_bytes -le 0) {
            $record.status = 'unreadable'
            $record.detail = 'pdftotext parsed the file but extracted no text.'
        } else {
            $record.status = 'openable'
        }
    } catch {
        $record.status = 'unreadable'
        $record.detail = $_.Exception.Message
    }

    $records += [pscustomobject]$record
}

$summary = [ordered]@{
    total = $records.Count
    openable = @($records | Where-Object status -eq 'openable').Count
    missing = @($records | Where-Object status -eq 'missing').Count
    invalid = @($records | Where-Object status -eq 'invalid').Count
    unreadable = @($records | Where-Object status -eq 'unreadable').Count
}
$report = [ordered]@{
    generated_at = (Get-Date).ToString('o')
    manifest_path = (Resolve-Path -LiteralPath $ManifestPath).Path
    validator = [ordered]@{
        executable = $pdfToText
        criterion = 'A PDF is openable when pdftotext parses the complete file with exit code 0 and extracts non-empty text.'
    }
    summary = $summary
    papers = $records
}
$report | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $OutputPath -Encoding utf8

[pscustomobject]$summary
Write-Output "Audit written to: $OutputPath"
