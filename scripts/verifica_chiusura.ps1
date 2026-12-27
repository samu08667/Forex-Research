# Verifica di chiusura di un ticket (CLAUDE.md), completa o incrementale (ADR 0022, decisione 4; ADR 0023; ADR 0028).
# La scelta la fa `scripts/chiusura.py scegli`. La completa ha due momenti:
#   1. se un ingresso dell'addestramento e' cambiato (o con -Completa), `reconcile train` riaddestra da zero i modelli
#      e rinnova la cache (ADR 0014); altrimenti si riusano le voci scritte e controllate dall'ultima verifica
#      completa registrata;
#   2. nello stesso momento, con la cache accesa, `forex-issue2 reconcile` e `pytest` completo, sotto coverage, su piu'
#      processi (pytest-xdist; i gruppi dei test stanno in tests/conftest.py).
# Fotografa la cache all'inizio, dopo l'addestramento e alla fine: `chiusura.py cache-controllo` fallisce se una
# famiglia non e' stata riaddestrata quando doveva, se una voce riusata non e' quella registrata o se reconcile o
# pytest hanno scritto nella cache. Misura la copertura dei rami sulle righe cambiate rispetto a `main` (diff-cover,
# soglia 100%): conta solo cio' che eseguono i test, non l'addestramento ne' reconcile (ADR 0028, decisione 5).
# `chiusura.py riepilogo` scrive il riepilogo e, se i controlli escono con 0 e il working tree e' pulito, registra
# commit, esito, dati uniti e fotografia finale per le verifiche successive.
# L'incrementale riusa la riga di reconcile della completa registrata, lancia i test veloci e, con `-m slow`,
# i file di test aggiunti o modificati; accende la cache solo se la fotografia attuale coincide con quella
# registrata (`cache_on` di `scegli`), altrimenti FOREX_NO_CACHE=1, e controlla che pytest non scriva nella
# cache. La copertura unisce i dati della completa, senza i contesti dei test cambiati, a quelli dei test
# appena lanciati.
# COVERAGE_CORE=ctrace: con il core predefinito `sysmon` di Python 3.14 i contesti per test sono incompleti e gli
# archi hanno un'altra forma, che non si puo' unire a quella di ctrace.
# FOREX_NO_CACHE, FOREX_CACHE_REFRESH, COVERAGE_CORE, COVERAGE_FILE e PYTHONIOENCODING tornano come prima alla fine.
# Uscite e tempi vanno in artifacts\chiusura\; il riepilogo finale si copia nel commento di chiusura.
# Esce con 0 solo se escono con 0 l'addestramento, pytest, la copertura, il controllo della cache e (nella completa)
# reconcile.
# Uso: powershell -File scripts/verifica_chiusura.ps1 [-Completa]
#   -Completa forza la verifica completa, con i modelli riaddestrati da zero.

param([switch]$Completa)

$ErrorActionPreference = 'Stop'
$clock = [Diagnostics.Stopwatch]::StartNew()
Set-Location (Split-Path $PSScriptRoot -Parent)
$out = 'artifacts\chiusura'
New-Item -ItemType Directory -Force $out | Out-Null
$commit = (git rev-parse --short HEAD).Trim()
$dirty = if (git status --porcelain) { ' (con modifiche non salvate)' } else { '' }
$diffCover = "uv run diff-cover $out\coverage.xml --compare-branch=main --branch-coverage --fail-under=100"
# Le fotografie e i dati di una corsa precedente non devono passare per quelli di questa.
$staleFiles = 'coverage.xml', 'copertura.txt', 'completa.coverage', 'cache_controllo.txt',
'cache_inizio.json', 'cache_train.json', 'cache_pytest.json', 'fatti.json', 'riepilogo.txt', 'train.txt',
'reconcile.txt', 'pytest.txt', '.coverage.pytest'
foreach ($stale in $staleFiles) {
    if (Test-Path "$out\$stale") { Remove-Item "$out\$stale" }
}
# I comandi di rapporto di coverage uniscono da soli (e cancellano) i file `<file dei dati>.*` della cartella:
# i dati uniti non cominciano con `.coverage`, che raccoglierebbe .coverage.pytest.
# Il rcfile fa entrare nel rapporto anche i file di forex_prediction mai eseguiti.
$rc = "$out\coveragerc"
Set-Content -Encoding ASCII $rc "[run]`r`nsource = forex_prediction`r`nbranch = True"

# cmd /c: in Windows PowerShell 5.1 un 2>&1 su un comando nativo trasforma
# stderr in errori che fermano lo script.
function Invoke-Logged([string]$command, [string]$log) {
    cmd /c "$command > $log 2>&1"
    $LASTEXITCODE
}

# Lancia un comando senza aspettarlo, con l'ambiente di adesso; Wait-Logged ne da' codice di uscita e secondi.
# Il processo si tiene in $running: se lo script si interrompe, il finally ferma quelli ancora in corso.
$running = New-Object System.Collections.ArrayList
function Start-Logged([string]$command, [string]$log) {
    $info = New-Object Diagnostics.ProcessStartInfo
    $info.FileName = $env:ComSpec
    $info.Arguments = "/d /s /c `"$command > $log 2>&1`""
    $info.WorkingDirectory = (Get-Location).Path
    $info.UseShellExecute = $false
    $process = [Diagnostics.Process]::Start($info)
    $running.Add($process) | Out-Null
    $process
}

function Wait-Logged([Diagnostics.Process]$process) {
    # Attese brevi: con WaitForExit() senza limite Ctrl+C non arriverebbe al finally.
    while (-not $process.WaitForExit(200)) { }
    @{ Code = $process.ExitCode; Seconds = ($process.ExitTime - $process.StartTime).TotalSeconds }
}

# chiusura.py stampa motivi in italiano: UTF-8 in uscita da Python, e il log si legge con -Encoding UTF8.
function Invoke-Utf8Logged([string]$command, [string]$log) {
    $previous = $env:PYTHONIOENCODING
    $env:PYTHONIOENCODING = 'utf-8'
    try { Invoke-Logged $command $log }
    finally { [Environment]::SetEnvironmentVariable('PYTHONIOENCODING', $previous) }
}

# Fotografia della cache in $out\<nome>.json. Il codice di uscita non serve: se il file manca,
# cache-controllo esce con 1 e lo dice.
function Save-CacheSnapshot([string]$name) {
    Invoke-Utf8Logged "uv run python scripts/chiusura.py cache-stato $out\$name.json" "$out\$name.txt" | Out-Null
}

# Unisce i dati di copertura, ne scrive l'XML e lancia diff-cover; si ferma al primo codice diverso da 0.
function Invoke-DiffCoverage([string]$combined, [string[]]$inputs) {
    $log = "$out\combina.txt"
    $code = Invoke-Logged "uv run coverage combine --keep --rcfile=$rc --data-file=$combined $($inputs -join ' ')" $log
    if ($code -eq 0) {
        $log = "$out\coverage_xml.txt"
        $code = Invoke-Logged "uv run coverage xml --rcfile=$rc --data-file=$combined -o $out\coverage.xml" $log
    }
    if ($code -eq 0) {
        $log = "$out\copertura.txt"
        $code = Invoke-Logged $diffCover $log
    }
    @{ Code = $code; Log = $log }
}

$force = if ($Completa) { ' --completa' } else { '' }
cmd /c "uv run python scripts/chiusura.py --out $out scegli$force > $out\scelta.json 2> $out\scelta.err"
if ($LASTEXITCODE -ne 0) {
    Get-Content "$out\scelta.err"
    exit 1
}
$choice = Get-Content -Raw "$out\scelta.json" | ConvertFrom-Json
$full = $choice.mode -eq 'completa'
$tests = @($choice.tests)
# Processi e gruppi dei test: tests/conftest.py ordina i gruppi, xdist non deve riordinarli.
$parallel = "-n $($choice.workers) --dist loadgroup --no-loadscope-reorder"

$names = 'FOREX_NO_CACHE', 'FOREX_CACHE_REFRESH', 'COVERAGE_CORE', 'COVERAGE_FILE', 'PYTHONIOENCODING'
$saved = @{}
foreach ($name in $names) { $saved[$name] = [Environment]::GetEnvironmentVariable($name) }
try {
    $env:COVERAGE_CORE = 'ctrace'
    [Environment]::SetEnvironmentVariable('FOREX_NO_CACHE', $null)
    [Environment]::SetEnvironmentVariable('FOREX_CACHE_REFRESH', $null)
    Save-CacheSnapshot 'cache_inizio'
    if ($full) {
        $inputs = @("$out\.coverage.pytest")
        $trainedState = 'cache_inizio'  # senza riaddestramento fra le due fotografie non succede niente
        if ($choice.retrain) {
            $train = Wait-Logged (Start-Logged "uv run python -m forex_prediction.reconcile train" "$out\train.txt")
            $trainedState = 'cache_train'
            Save-CacheSnapshot $trainedState
        }
        # Con l'addestramento fallito reconcile e pytest riaddestrerebbero ognuno per conto suo: ci si ferma qui.
        if (-not $choice.retrain -or $train.Code -eq 0) {
            $reconcileRun = Start-Logged "uv run python -m forex_prediction.reconcile reconcile" "$out\reconcile.txt"
            $env:COVERAGE_FILE = "$out\.coverage.pytest"
            # I test reconcile_twin ripetono le fasi con i modelli della cache: le esegue reconcile qui sopra.
            $pytestRun = Start-Logged "uv run pytest -q $parallel -m `"not reconcile_twin`" --cov=forex_prediction --cov-branch --cov-context=test --cov-report=" "$out\pytest.txt"
            $pytest = Wait-Logged $pytestRun
            $reconcile = Wait-Logged $reconcileRun
            $pytestCode = $pytest.Code
            Save-CacheSnapshot 'cache_pytest'
            $reused = if ($choice.retrain) { '' } else { ' --registrata' }
            $env:PYTHONIOENCODING = 'utf-8'
            $cacheRun = Start-Logged "uv run python scripts/chiusura.py --out $out cache-controllo --inizio $out\cache_inizio.json --dopo-train $out\$trainedState.json --fine $out\cache_pytest.json$reused" "$out\cache_controllo.txt"
            $combined = "$out\completa.coverage"
            $coverage = Invoke-DiffCoverage $combined $inputs
            $coverageCode = $coverage.Code
            $coverageLog = $coverage.Log
            $cacheCode = (Wait-Logged $cacheRun).Code
        }
    }
    else {
        if (-not $choice.cache_on) { $env:FOREX_NO_CACHE = '1' }
        $drops = ($choice.dropped | ForEach-Object { " --drop $_" }) -join ''
        $coverageLog = "$out\filtro.txt"
        $coverageCode = Invoke-Logged "uv run python scripts/chiusura.py copertura --base $out\base.coverage --out $out\.coverage.base$drops" $coverageLog
        $env:COVERAGE_FILE = "$out\.coverage.incr"
        $pytest = Wait-Logged (Start-Logged "uv run pytest -q $parallel -m `"not slow`" --cov=forex_prediction --cov-branch --cov-report=" "$out\pytest.txt")
        $pytestCode = $pytest.Code
        $slowCode = 0
        if ($tests.Count -gt 0) {
            $slow = Wait-Logged (Start-Logged "uv run pytest -q -m slow $($tests -join ' ') --cov=forex_prediction --cov-branch --cov-append --cov-report=" "$out\pytest_lenti.txt")
            $slowCode = $slow.Code
        }
        Save-CacheSnapshot 'cache_pytest'
        # Nessun reconcile in questa corsa: la fotografia iniziale fa da quella dopo l'addestramento, e la voce scritta
        # per ogni famiglia non si controlla.
        $cacheCode = Invoke-Utf8Logged "uv run python scripts/chiusura.py cache-controllo --inizio $out\cache_inizio.json --dopo-train $out\cache_inizio.json --fine $out\cache_pytest.json --senza-famiglie" "$out\cache_controllo.txt"
        if ($coverageCode -eq 0) {
            $coverage = Invoke-DiffCoverage "$out\incrementale.coverage" @("$out\.coverage.base", "$out\.coverage.incr")
            $coverageCode = $coverage.Code
            $coverageLog = $coverage.Log
        }
    }
}
finally {
    foreach ($process in $running) {
        # /T ferma anche i figli: uv, python e i processi di xdist.
        if (-not $process.HasExited) { cmd /c "taskkill /T /F /PID $($process.Id) > nul 2>&1" }
    }
    foreach ($name in $names) { [Environment]::SetEnvironmentVariable($name, $saved[$name]) }
}

# Il riepilogo lo compone `chiusura.py riepilogo` dai fatti della corsa e dai log di $out: i suoi test fissano
# il formato (ADR 0023, decisione 8). Nella completa riuscita registra anche l'esito.
$facts = [ordered]@{
    commit            = $commit
    dirty             = [bool]$dirty
    train_seconds     = $train.Seconds
    train_code        = $train.Code
    pytest_seconds    = $pytest.Seconds
    pytest_code       = $pytestCode
    slow_seconds      = $slow.Seconds
    slow_code         = if ($full) { $null } else { $slowCode }
    reconcile_seconds = $reconcile.Seconds
    reconcile_code    = $reconcile.Code
    total_seconds     = $clock.Elapsed.TotalSeconds
    cache_code        = $cacheCode
    coverage_code     = $coverageCode
    coverage_log      = $coverageLog
    combined          = $combined
}
$facts | ConvertTo-Json | Out-File -Encoding utf8 "$out\fatti.json"
$summaryCode = Invoke-Utf8Logged "uv run python scripts/chiusura.py --out $out riepilogo --fatti $out\fatti.json" "$out\riepilogo_errori.txt"
if ($summaryCode -ne 0 -and $summaryCode -ne 1) {
    Get-Content -Encoding UTF8 "$out\riepilogo_errori.txt"
    exit 1
}
Get-Content -Encoding UTF8 "$out\riepilogo.txt"
exit $summaryCode
