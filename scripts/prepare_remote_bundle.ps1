param(
    [string]$Destination = "$PSScriptRoot\..\artifacts\remote-transfer"
)

$ErrorActionPreference = "Stop"
$root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$destinationPath = [System.IO.Path]::GetFullPath($Destination)
$required = @(
    "data\chunks\legal_chunks.jsonl",
    "indexes\retrieval.sqlite3"
)

New-Item -ItemType Directory -Force -Path $destinationPath | Out-Null
$manifest = @()
foreach ($relative in $required) {
    $source = Join-Path $root $relative
    if (-not (Test-Path -LiteralPath $source -PathType Leaf)) {
        throw "Required transfer artifact is missing: $source"
    }
    $target = Join-Path $destinationPath $relative
    New-Item -ItemType Directory -Force -Path (Split-Path $target) | Out-Null
    Copy-Item -LiteralPath $source -Destination $target -Force
    $item = Get-Item -LiteralPath $source
    $manifest += [pscustomobject]@{
        path = $relative.Replace("\", "/")
        bytes = $item.Length
        sha256 = (Get-FileHash -LiteralPath $source -Algorithm SHA256).Hash.ToLowerInvariant()
    }
}
$manifest | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath (Join-Path $destinationPath "transfer_manifest.json") -Encoding utf8
Write-Host "Remote bundle prepared at $destinationPath"
