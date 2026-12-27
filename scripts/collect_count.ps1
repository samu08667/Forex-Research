# Conta i test che pytest raccoglie a uno o più commit, senza toccare il ramo
# corrente: per ogni commit crea un worktree temporaneo, lancia
# `uv run pytest --collect-only -q` (tutti e `-m "not slow"`) e lo rimuove.
# Serve per i conteggi citati come prova in un ADR (CODING_STANDARDS.md).
# Uso: powershell -File scripts/collect_count.ps1 COMMIT [COMMIT...]

$ErrorActionPreference = 'Stop'
if ($args.Count -eq 0) {
    Write-Error 'Uso: powershell -File scripts/collect_count.ps1 COMMIT [COMMIT...]'
}
Set-Location (Split-Path $PSScriptRoot -Parent)

function Get-Collected([string]$dir, [string]$marker) {
    $cmd = 'uv run pytest --collect-only -q'
    if ($marker) { $cmd += " -m `"$marker`"" }
    # cmd /c: in Windows PowerShell 5.1 un 2>&1 su un comando nativo ferma lo script.
    $out = cmd /c "cd /d `"$dir`" && $cmd 2>&1"
    $line = $out | Where-Object { $_ -match '^\d+(/\d+)? tests? (collected|selected)' } | Select-Object -Last 1
    if (-not $line) { return 'raccolta fallita' }
    return ($line -split ' ')[0]
}

foreach ($commit in $args) {
    $sha = (git rev-parse --short "$commit^{commit}").Trim()
    $dir = Join-Path ([IO.Path]::GetTempPath()) "collect-$sha"
    git worktree add --detach --quiet $dir $sha
    try {
        $all = Get-Collected $dir ''
        $fast = Get-Collected $dir 'not slow'
        "{0}: {1} test raccolti; -m `"not slow`": {2}" -f $sha, $all, $fast
    }
    finally {
        git worktree remove --force $dir
    }
}
