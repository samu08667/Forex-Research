"""Scelta fra verifica completa e incrementale ed esito registrato (ADR 0022, decisione 4; ADR 0023; ADR 0024;
ADR 0028).

Lo chiama `scripts/verifica_chiusura.ps1`; la logica sta qui perché i suoi rami abbiano test sintetici.
Una verifica completa riuscita, a working tree pulito, registra il commit su cui è girata e il suo esito
fuori da git (`artifacts/chiusura/`); la verifica successiva confronta con `git diff` quel commit e il
working tree, e rifà la verifica completa nei casi dubbi.

Uso:
    uv run python scripts/chiusura.py scegli [--completa] [--cache-dir CARTELLA]
        stampa su stdout il JSON {"mode", "reason", "commit", "base_commit", "base_finished", "reconcile",
        "tests", "dropped", "cache_on", "retrain", "retrain_reason", "trained", "workers"}; i campi della base sono
        null se la verifica è completa; `commit` è l'SHA di HEAD se il working tree è pulito, altrimenti null;
        `retrain` dice se la completa riaddestra i modelli, `trained` quale verifica li ha addestrati se si riusano;
        `workers` è il numero di processi di pytest. Un esito registrato senza `base.coverage` vale come assente.
    uv run python scripts/chiusura.py registra --commit SHA --reconcile RIGA --coverage FILE --cache FILE
            [--addestrata TESTO]
        SHA è il `commit` di `scegli` (vuoto se null); RIGA è la riga del riepilogo di reconcile senza il prefisso
        `uv run forex-issue2 reconcile: `; TESTO è `trained` di `scegli`, vuoto se la verifica ha riaddestrato.
        Se SHA non è vuoto, HEAD è ancora SHA e il working tree è pulito, scrive `ultima_completa.json` con quel
        commit e la fotografia della cache (`files` di `cache-stato`, presa alla fine) e copia FILE in
        `base.coverage`; stampa se l'esito è stato registrato e, se no, perché.
    uv run python scripts/chiusura.py riepilogo --fatti FILE
        scrive `riepilogo.txt` nella cartella delle uscite dalla scelta (`scelta.json`), dai fatti della corsa che il
        `.ps1` raccoglie in FILE (JSON: `commit` a 7 caratteri, `dirty`, secondi e codici di uscita di train, di
        pytest, dei test lenti, di reconcile, `total_seconds`, `cache_code`, `coverage_code`, `coverage_log`,
        `combined`) e dai log della cartella. Una verifica completa riuscita registra l'esito come `registra`.
        Esce con 1 se un controllo è fallito.
    uv run python scripts/chiusura.py cache-stato FILE [--cache-dir CARTELLA]
        scrive in FILE `{"taken_ns", "files"}`: l'istante e, per ogni `*.pkl` della cache, SHA-256 e mtime_ns.
    uv run python scripts/chiusura.py cache-controllo --inizio FILE --dopo-train FILE --fine FILE
            [--senza-famiglie | --registrata]
        FILE sono fotografie di `cache-stato`. Stampa un problema per riga ed esce con 1 se ce n'è uno: una
        famiglia senza voce scritta dopo l'inizio (non con --senza-famiglie) o una scrittura nella cache fra
        --dopo-train e --fine (ADR 0024, decisione 3). Con --registrata i modelli si riusano: alla fine le voci
        devono essere quelle dell'esito registrato, una per famiglia (ADR 0028, decisione 4).
    uv run python scripts/chiusura.py copertura --base FILE --out FILE [--drop FILE]...
        scrive in --out i dati di copertura di --base senza i contesti dei file di test indicati con --drop
        (ADR 0022, decisione 4); `--out` qui è il file di uscita, non la cartella delle opzioni comuni.
Opzioni comuni: --out CARTELLA (predefinita `artifacts/chiusura` sotto la radice del repository) e
--root CARTELLA (la radice del repository, predefinita quella del progetto).
Codice di uscita: 0; `riepilogo` esce con 1 se la verifica è fallita; `copertura` esce con 1 e
scrive il motivo su stderr se --base manca o non ha archi; `cache-controllo` esce con 1 se trova
un problema o se una fotografia manca o non si legge (motivo su stderr).
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Collection
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from coverage import CoverageData

from forex_prediction.ingest import stat_fingerprint
from forex_prediction.paths import PROJECT_ROOT
from forex_prediction.training_cache import FAMILY_MODULES, import_closure, library_versions

RECORD_FORMAT = 3
RECORD_NAME = "ultima_completa.json"
COVERAGE_NAME = "base.coverage"
# Prefissi (che finiscono con «/») e file di cui reconcile dipende (D4); gli ultimi due cambiano la verifica stessa.
RECONCILE_INPUTS: tuple[str, ...] = (
    "src/",
    "config/",
    "tests/expected_issue2.json",
    "pyproject.toml",
    "uv.lock",
    "scripts/verifica_chiusura.ps1",
    "scripts/chiusura.py",
)
# Ingressi dell'addestramento oltre ai moduli delle famiglie (ADR 0028, decisione 4): le tabelle di configurazione, da
# cui dipendono segnali e modelli, e i moduli che danno a ogni famiglia dati, confini e parametri.
TRAINING_INPUTS: tuple[str, ...] = (
    "config/",
    "src/forex_prediction/reconcile/pipeline.py",
    "src/forex_prediction/reconcile/core.py",
)
MAIN_BRANCH = "main"
# File della radice che cambiano raccolta, marcatori o copertura dei test, come ogni `conftest.py` (ADR 0023,
# decisione 5, caso 8).
TEST_CONFIG_FILES = frozenset({"pytest.ini", "setup.cfg", "tox.ini", ".coveragerc"})


@dataclass(frozen=True)
class Change:
    """Un file cambiato rispetto al commit della verifica registrata; `path` ha `/` ed è relativo alla radice."""

    path: str
    deleted: bool


@dataclass(frozen=True)
class CacheFile:
    """Una voce `*.pkl` della cache degli addestramenti: impronta del contenuto e istante dell'ultima scrittura."""

    sha256: str
    mtime_ns: int


@dataclass(frozen=True)
class Record:
    """Esito registrato di una verifica completa riuscita (D2).

    `cache` è la fotografia della cache alla fine (ADR 0024, decisione 3); `trained` è la verifica che ha addestrato
    i modelli, «<commit> del <istante>»: resta la stessa finché le verifiche successive li riusano.
    """

    commit: str
    finished: str
    dataset: str
    environment: dict[str, str]
    reconcile: str
    cache: dict[str, CacheFile]
    trained: str


@dataclass(frozen=True)
class Choice:
    """Verifica da fare. `tests`: file di test da rilanciare con `-m slow`; `dropped`: test cambiati o cancellati."""

    mode: Literal["completa", "incrementale"]
    reason: str
    base: Record | None
    tests: tuple[str, ...]
    dropped: tuple[str, ...]
    cache_on: bool = False  # vero solo se la cache è quella registrata (ADR 0024, decisione 3)


def reconcile_input(path: str) -> bool:
    """Vero se `path` è un ingresso della riconciliazione (D4): un file elencato o un file sotto un prefisso."""
    return any(path == entry or (entry.endswith("/") and path.startswith(entry)) for entry in RECONCILE_INPUTS)


def training_files() -> frozenset[str]:
    """File dei moduli che decidono l'addestramento: la chiusura di ogni famiglia e la cache stessa."""
    modules = {"forex_prediction.training_cache"}
    for module in FAMILY_MODULES.values():
        modules.update(import_closure(module))
    return frozenset(
        Path(sys.modules[name].__file__).resolve().relative_to(PROJECT_ROOT).as_posix() for name in modules
    )


def pytest_workers() -> int:
    """Processi di pytest-xdist: i core fisici (metà dei processori logici) meno quello di reconcile."""
    return max(1, (os.cpu_count() or 1) // 2 - 1)


def is_test_file(path: str) -> bool:
    """Vero per `tests/**/test_*.py`."""
    name = path.rsplit("/", 1)[-1]
    return path.startswith("tests/") and name.startswith("test_") and name.endswith(".py")


def configures_tests(path: str) -> bool:
    """Vero per un `conftest.py` in qualunque cartella e per i file di `TEST_CONFIG_FILES` nella radice."""
    return path.rsplit("/", 1)[-1] == "conftest.py" or path in TEST_CONFIG_FILES


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    """Lancia git in `root` e ne raccoglie l'uscita."""
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, encoding="utf-8")


def head(root: Path) -> str:
    """SHA intero di `HEAD`."""
    return _git(root, "rev-parse", "HEAD").stdout.strip()


def clean_tree(root: Path) -> bool:
    """Vero se `git status --porcelain` è vuoto."""
    return not _git(root, "status", "--porcelain").stdout.strip()


def changes_since(commit: str, root: Path) -> list[Change] | None:
    """File cambiati dal `commit` al working tree, in ordine di percorso (D3); `None` se il commit non esiste."""
    if _git(root, "cat-file", "-e", f"{commit}^{{commit}}").returncode != 0:
        return None
    changes: dict[str, bool] = {}
    fields = _git(root, "diff", "--name-status", "--no-renames", "-z", commit).stdout.split("\0")
    for status, path in zip(fields[0::2], fields[1::2]):
        changes[path] = status == "D"
    for path in _git(root, "ls-files", "--others", "--exclude-standard", "-z").stdout.split("\0"):
        if path:
            changes[path] = False
    return [Change(path, changes[path]) for path in sorted(changes)]


def changes_from_main(root: Path) -> list[Change] | None:
    """File cambiati rispetto a dove il ramo si stacca da `main`, come diff-cover; `None` se `main` non esiste."""
    base = _git(root, "merge-base", MAIN_BRANCH, "HEAD")
    return changes_since(base.stdout.strip(), root) if base.returncode == 0 else None


def dataset_fingerprint(dataset: Path) -> str | None:
    """SHA-256 del manifest e dei file `(percorso, dimensione, mtime_ns)` di `dataset`; `None` senza manifest (D4)."""
    manifest = dataset / "manifest.json"
    if not manifest.is_file():
        return None
    digest = hashlib.sha256()
    digest.update(hashlib.sha256(manifest.read_bytes()).digest())
    digest.update(stat_fingerprint(dataset, (dataset,)).encode())
    return digest.hexdigest()


def environment() -> dict[str, str]:
    """Versione di Python e delle librerie di addestramento (ADR 0014, decisione 3)."""
    return library_versions()


def cache_snapshot(root: Path) -> dict[str, CacheFile]:
    """Voci `*.pkl` della cartella `root` della cache (nome, SHA-256, mtime_ns); vuoto se la cartella manca.

    Si ignorano i `.tmp` e ogni altro file: il nome si lega alla famiglia con il prefisso `<famiglia>-`
    (ADR 0014, decisione 4).
    """
    files: dict[str, CacheFile] = {}
    for path in sorted(root.glob("*.pkl")):
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        files[path.name] = CacheFile(digest, path.stat().st_mtime_ns)
    return files


def cache_problems(
    started_ns: int,
    trained: dict[str, CacheFile],
    finished: dict[str, CacheFile],
    families: Collection[str],
) -> list[str]:
    """Problemi che impediscono di dire che reconcile e pytest hanno letto le voci addestrate in questa corsa.

    Regole: ADR 0024, decisione 3.

    `trained` è la fotografia dopo l'addestramento, `finished` quella dopo reconcile e pytest. Una famiglia senza un
    file con `mtime_ns` successivo a `started_ns` non è stata scritta; un file aggiunto, cambiato o tolto fra le due
    fotografie è una scrittura della verifica. Senza scritture e con le voci appena scritte si sono lette solo
    quelle: una chiave diversa avrebbe fatto addestrare e scrivere.
    """
    problems = [
        f"l'addestramento non ha scritto la voce di {family}"
        for family in sorted(families)
        if not any(name.startswith(f"{family}-") and entry.mtime_ns > started_ns for name, entry in trained.items())
    ]
    return problems + _differences(trained, finished, "durante la verifica")


def reused_cache_problems(
    recorded: dict[str, CacheFile], finished: dict[str, CacheFile], families: Collection[str]
) -> list[str]:
    """Problemi che impediscono di dire che la verifica ha riusato i modelli registrati (ADR 0028, decisione 4).

    Alla fine le voci devono essere quelle registrate, contenuto e istante di scrittura, con una voce per famiglia.
    """
    problems = [
        f"la verifica registrata non ha una voce di {family}"
        for family in sorted(families)
        if not any(name.startswith(f"{family}-") for name in recorded)
    ]
    changed = _differences(recorded, finished, "rispetto alla verifica registrata")
    if changed:
        changed.append("gli ingressi dell'addestramento sono cambiati: rilancia con -Completa")
    return problems + changed


def _differences(before: dict[str, CacheFile], after: dict[str, CacheFile], when: str) -> list[str]:
    """Una riga per ogni voce tolta o scritta fra due fotografie della cache."""
    problems = []
    for name in sorted(set(before) | set(after)):
        if name not in after:
            problems.append(f"voce tolta {when}: {name}")
        elif before.get(name) != after[name]:
            problems.append(f"voce scritta {when}: {name}")
    return problems


def _cache_files(raw: dict) -> dict[str, CacheFile]:
    """Voci della cache lette da un oggetto JSON `{nome: {"sha256", "mtime_ns"}}`."""
    return {str(name): CacheFile(str(entry["sha256"]), int(entry["mtime_ns"])) for name, entry in raw.items()}


def write_snapshot(path: Path, files: dict[str, CacheFile]) -> None:
    """Scrive in `path` la fotografia `{"taken_ns", "files"}`, con l'istante di adesso."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"taken_ns": time.time_ns(), "files": {n: asdict(e) for n, e in files.items()}}) + "\n"
    path.write_text(text, encoding="utf-8")


def read_snapshot(path: Path) -> tuple[int, dict[str, CacheFile]]:
    """`(taken_ns, files)` di una fotografia scritta da `write_snapshot`; `ValueError` se manca o non si legge."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return int(data["taken_ns"]), _cache_files(data["files"])
    except OSError, ValueError, KeyError, TypeError, AttributeError:
        raise ValueError(f"fotografia della cache assente o illeggibile: {path}") from None


def read_record(path: Path) -> Record | None:
    """Esito registrato in `path`; `None` se il file manca, non si legge o ha un altro `format`."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["format"] != RECORD_FORMAT:
            return None
        return Record(
            commit=str(data["commit"]),
            finished=str(data["finished"]),
            dataset=str(data["dataset"]),
            environment={str(k): str(v) for k, v in data["environment"].items()},
            reconcile=str(data["reconcile"]),
            cache=_cache_files(data["cache"]),
            trained=str(data["trained"]),
        )
    except OSError, ValueError, KeyError, TypeError, AttributeError:
        return None


def write_record(path: Path, record: Record) -> None:
    """Scrive `record` in `path`, creando la cartella."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"format": RECORD_FORMAT, **asdict(record)}, indent=2) + "\n", encoding="utf-8")


def _full(reason: str) -> Choice:
    """Verifica completa con il `reason` dato."""
    return Choice("completa", reason, None, (), ())


def choose(
    record: Record | None,
    changes: list[Change] | None,
    dataset: str | None,
    env: dict[str, str],
    force: bool,
    cache: dict[str, CacheFile] | None = None,
) -> Choice:
    """Verifica da fare, con il motivo: il primo dei casi di D5 che si presenta dà la verifica completa.

    `cache` è la fotografia attuale della cache: la verifica incrementale accende la cache solo se coincide con
    quella registrata (ADR 0024, decisione 3).
    """
    if force:
        return _full("verifica completa richiesta con -Completa")
    if record is None:
        return _full("nessuna verifica completa registrata")
    if changes is None:
        return _full(f"il commit {record.commit[:7]} della verifica registrata non esiste nel repository")
    if dataset != record.dataset:
        return _full("il dataset è cambiato dalla verifica registrata")
    if env != record.environment:
        return _full("Python o le librerie sono cambiati dalla verifica registrata")
    paths = sorted(change.path for change in changes)
    for path in paths:
        if reconcile_input(path):
            return _full(f"cambiato un ingresso della riconciliazione: {path}")
    for path in paths:
        if path.startswith("tests/") and not is_test_file(path):
            return _full(f"cambiato un file dei test che non è un file di test: {path}")
    for path in paths:
        if configures_tests(path):
            return _full(f"cambiato un file che configura i test: {path}")
    dropped = tuple(path for path in paths if is_test_file(path))
    deleted = {change.path for change in changes if change.deleted}
    tests = tuple(path for path in dropped if path not in deleted)
    cache_on = cache is not None and cache == record.cache
    return Choice("incrementale", "nessun ingresso della riconciliazione cambiato", record, tests, dropped, cache_on)


def retrain_reason(
    record: Record | None,
    since_record: list[Change] | None,
    since_main: list[Change] | None,
    dataset: str | None,
    env: dict[str, str],
    force: bool,
    cache: dict[str, CacheFile],
) -> str | None:
    """Perché la verifica completa riaddestra i modelli; `None` se riusa quelli registrati (ADR 0028, decisione 4).

    I modelli si riusano solo se le voci della cache sono quelle che una verifica completa riuscita ha scritto e
    controllato, e se nessun ingresso dell'addestramento è cambiato né da allora né rispetto a `main`: le righe
    dell'addestramento cambiate nel ramo devono essere eseguite in questa corsa, per la copertura del diff.
    """
    if force:
        return "richiesto con -Completa"
    if record is None:
        return "nessuna verifica completa registrata"
    if since_record is None:
        return f"il commit {record.commit[:7]} della verifica registrata non esiste nel repository"
    if since_main is None:
        return f"il ramo {MAIN_BRANCH} non esiste nel repository"
    if dataset != record.dataset:
        return "il dataset è cambiato"
    if env != record.environment:
        return "Python o le librerie sono cambiati"
    if cache != record.cache:
        return "la cache non è quella della verifica registrata"
    files = training_files()
    for changes, where in ((since_record, "dalla verifica registrata"), (since_main, f"rispetto a {MAIN_BRANCH}")):
        for path in sorted(change.path for change in changes):
            if path in files or path.startswith(TRAINING_INPUTS):
                return f"ingresso dell'addestramento cambiato {where}: {path}"
    return None


def filter_coverage(base: Path, out: Path, dropped: Collection[str]) -> None:
    """Scrive in `out` i dati di copertura di `base` senza i contesti dei file di test in `dropped`.

    I contesti vengono da una verifica completa con `--cov-context=test` e `COVERAGE_CORE=ctrace` (con il core
    predefinito `sysmon` di Python 3.14 il contesto dinamico è incompleto): `tests/test_x.py::test_nome|run`.
    Si toglie ogni contesto che comincia con `<file>::`; restano il contesto vuoto (importazione) e quelli che
    non sono test (per esempio `reconcile`). Gli archi di `out` sono quelli dei contesti tenuti: un test tolto non
    copre più nulla finché non lo si rilancia. Ogni file misurato di `base` resta in `out`, anche senza archi, così
    il rapporto lo conta con le righe scoperte. `out` viene sostituito se esiste. Il risultato non ha contesti:
    serve solo a essere unito ai dati dei test rilanciati (ADR 0022, decisione 4).

    Alza `ValueError` se `base` non esiste o non ha archi (verifica lanciata senza `--cov-branch`).
    """
    if not base.is_file():
        raise ValueError(f"dati di copertura della verifica completa assenti: {base}")
    source = CoverageData(basename=str(base))
    source.read()
    if not source.has_arcs():
        raise ValueError(f"dati di copertura senza archi (verifica lanciata senza --cov-branch): {base}")
    if dropped:
        names = "|".join(re.escape(name) for name in dropped)
        source.set_query_contexts([rf"^(?!(?:{names})::)"])
    target = CoverageData(basename=str(out))
    target.erase()
    # Archi prima di ogni `touch_file`: su dati ancora vuoti `touch_file` alza `DataError`.
    target.add_arcs({})
    for measured in source.measured_files():
        arcs = source.arcs(measured)
        if arcs:
            target.add_arcs({measured: arcs})
        else:
            target.touch_file(measured)
    target.write()


def _scegli(root: Path, out: Path, force: bool, cache_dir: Path) -> int:
    # Senza la copertura della completa la incrementale non può tenere valida la copertura del diff.
    record = read_record(out / RECORD_NAME) if (out / COVERAGE_NAME).is_file() else None
    changes = changes_since(record.commit, root) if record else None
    dataset, env, cache = dataset_fingerprint(root / "data" / "eurusd"), environment(), cache_snapshot(cache_dir)
    choice = choose(record, changes, dataset, env, force, cache)
    full = choice.mode == "completa"
    retrain = retrain_reason(record, changes, changes_from_main(root), dataset, env, force, cache) if full else None
    base = choice.base
    print(
        json.dumps(
            {
                "mode": choice.mode,
                "reason": choice.reason,
                "commit": head(root) if clean_tree(root) else None,
                "base_commit": base.commit if base else None,
                "base_finished": base.finished if base else None,
                "reconcile": base.reconcile if base else None,
                "tests": list(choice.tests),
                "dropped": list(choice.dropped),
                "cache_on": choice.cache_on,
                "retrain": retrain is not None,
                "retrain_reason": retrain,
                "trained": record.trained if full and retrain is None else None,
                "workers": pytest_workers(),
            }
        )
    )
    return 0


def _snapshot_files(path: Path) -> dict[str, CacheFile] | None:
    """Voci di una fotografia, `None` se manca o non si legge."""
    try:
        return read_snapshot(path)[1]
    except ValueError:
        return None


def _cache_controllo(
    started: Path, trained: Path, finished: Path, families: Collection[str], record: Path | None
) -> int:
    try:
        started_ns = read_snapshot(started)[0]
        after = read_snapshot(finished)[1]
        if record is None:
            problems = cache_problems(started_ns, read_snapshot(trained)[1], after, families)
        elif (found := read_record(record)) is None:
            raise ValueError(f"esito registrato assente o illeggibile: {record}")
        else:
            problems = reused_cache_problems(found.cache, after, families)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    for problem in problems:
        print(problem)
    return 1 if problems else 0


def register(root: Path, out: Path, commit: str, reconcile: str, coverage: Path, cache: Path, trained: str = "") -> str:
    """Registra l'esito di una verifica completa riuscita, se si può; la riga del riepilogo che lo dice.

    `trained` è la verifica che ha addestrato i modelli riusati; vuoto se li ha addestrati questa.
    """
    dataset = dataset_fingerprint(root / "data" / "eurusd")
    if not commit or not clean_tree(root):
        return "esito non registrato: modifiche non salvate"
    if head(root) != commit:
        return "esito non registrato: HEAD è cambiato durante la verifica"
    if dataset is None:
        return "esito non registrato: dataset senza manifest"
    if not coverage.is_file():
        return "esito non registrato: dati di copertura assenti"
    if (files := _snapshot_files(cache)) is None:
        return "esito non registrato: fotografia della cache assente"
    out.mkdir(parents=True, exist_ok=True)
    # La copertura prima del record: il record è ciò che le verifiche successive leggono.
    shutil.copyfile(coverage, out / COVERAGE_NAME)
    now = datetime.now().isoformat(timespec="seconds")
    trained = trained or f"{commit[:7]} del {now}"
    write_record(out / RECORD_NAME, Record(commit, now, dataset, environment(), reconcile, files, trained))
    return "esito registrato per le verifiche successive"


def _decimal(seconds: float) -> str:
    """Secondi con una cifra decimale, come `{0:N1}` di Windows PowerShell in italiano: `1.308,5`."""
    return f"{seconds:,.1f}".translate(str.maketrans(",.", ".,"))


def _lines(path: Path) -> list[str]:
    """Le righe non vuote di un log, nessuna se manca; i log di cmd non sono UTF-8, ma le righe lette sono ASCII."""
    if not path.is_file():
        return []
    return [line for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]


def _last(path: Path) -> str:
    lines = _lines(path)
    return lines[-1] if lines else ""


def failed(full: bool, facts: dict) -> bool:
    """Se la verifica fallisce: un codice diverso da 0; il codice 5 dei test lenti (nessun test) non conta."""
    codes = [facts["pytest_code"], facts["coverage_code"], facts["cache_code"]]
    if full:
        codes += [facts["reconcile_code"], facts["train_code"] or 0]
    elif facts.get("slow_code") not in (None, 0, 5):
        return True
    return any(code != 0 for code in codes)


def reconcile_line(out: Path, facts: dict) -> str:
    """La riga di reconcile di una verifica completa, senza il prefisso del comando: fasi OK, tempo, codice."""
    stages = [line for line in _lines(out / "reconcile.txt") if re.match(r"S\d+ (OK |FAIL)", line)]
    ok = sum(1 for line in stages if re.match(r"S\d+ OK ", line))
    seconds, code = _decimal(facts["reconcile_seconds"]), facts["reconcile_code"]
    return f"{ok}/{len(stages)} fasi OK; {seconds} s; codice di uscita {code}"


def cache_lines(choice: dict, out: Path, code: int) -> list[str]:
    """Le righe `cache:` del riepilogo (ADR 0024, decisione 6) dal codice e dal log di `cache-controllo`."""
    if code == 0:
        if choice["retrain"]:
            return ["cache: voci addestrate in questa corsa, lette da reconcile e pytest senza scritture"]
        if choice["mode"] == "completa":
            return ["cache: voci della verifica registrata, lette da reconcile e pytest senza scritture"]
        return ["cache: pytest non ha scritto nella cache"]
    log = out / "cache_controllo.txt"
    problems = _lines(log)
    if code == 1 and problems:
        # Codice 1: un problema per riga, o il motivo di una fotografia illeggibile.
        return [f"cache: {problem}" for problem in problems]
    # Un altro codice è un errore imprevisto (traceback): basta la sua ultima riga.
    return [f"cache: chiusura.py cache-controllo esce con {code}: {problems[-1] if problems else f'vedi {log}'}"]


def coverage_lines(out: Path, facts: dict) -> list[str]:
    """La riga della copertura del diff e le righe `Missing lines` di diff-cover."""
    log = Path(facts["coverage_log"])
    lines = _lines(log)
    found = next((line for line in lines if re.match(r"Coverage:|No lines", line)), lines[-1] if lines else "")
    text = (
        f"copertura dei rami sulle righe cambiate rispetto a main: {found}; codice di uscita {facts['coverage_code']}"
    )
    return [text] + [line for line in _lines(out / "copertura.txt") if "Missing lines" in line]


def summary(choice: dict, facts: dict, out: Path, recorded: str) -> list[str]:
    """Le righe del riepilogo (ADR 0023, decisione 8; ADR 0024, decisione 6); `recorded` è l'ultima."""
    full = choice["mode"] == "completa"
    dirty = " (con modifiche non salvate)" if facts["dirty"] else ""
    command = f"uv run pytest -n {choice['workers']}"
    total = f"durata totale: {_decimal(facts['total_seconds'])} s"
    if full:
        if choice["retrain"]:
            mode = f"modelli riaddestrati da zero ({choice['retrain_reason']}), poi cache accesa"
        else:
            mode = f"modelli della verifica su {choice['trained']}, addestramento e suoi ingressi non cambiati"
        lines = [
            f"Verifica completa su {facts['commit']}{dirty}: {choice['reason']}",
            f"modalità della cache: {mode}",
        ]
        if choice["retrain"]:
            lines.append(
                f"uv run python -m forex_prediction.reconcile train: {_decimal(facts['train_seconds'])} s; "
                f"codice di uscita {facts['train_code']}"
            )
            if facts["train_code"] != 0:
                stopped = "pytest, reconcile e copertura non lanciati: l'addestramento è fallito"
                return lines + [f"{stopped}: {_last(out / 'train.txt')}", total, recorded]
    pytest = (
        f"{_last(out / 'pytest.txt')}; {_decimal(facts['pytest_seconds'])} s; codice di uscita {facts['pytest_code']}"
    )
    if full:
        lines += [
            f"{command}: {pytest}",
            f"uv run forex-issue2 reconcile: {reconcile_line(out, facts)}",
        ]
    else:
        base = choice["base_commit"][:7]
        mode = "cache accesa" if choice["cache_on"] else "FOREX_NO_CACHE=1"
        lines = [
            f"Verifica incrementale su {facts['commit']}{dirty} rispetto a {base} "
            f"(verifica completa del {choice['base_finished']}): {choice['reason']}",
            f"modalità della cache: {mode}",
            f'{command} -m "not slow": {pytest}',
        ]
        if choice["tests"]:
            lines.append(
                f"uv run pytest -m slow {' '.join(choice['tests'])}: {_last(out / 'pytest_lenti.txt')}; "
                f"{_decimal(facts['slow_seconds'])} s; codice di uscita {facts['slow_code']}"
            )
        lines.append(f"uv run forex-issue2 reconcile: riusato dalla verifica completa su {base}: {choice['reconcile']}")
    return lines + cache_lines(choice, out, facts["cache_code"]) + coverage_lines(out, facts) + [total, recorded]


def _riepilogo(root: Path, out: Path, facts_path: Path) -> int:
    choice = json.loads((out / "scelta.json").read_text(encoding="utf-8-sig"))
    facts = json.loads(facts_path.read_text(encoding="utf-8-sig"))
    full = choice["mode"] == "completa"
    bad = failed(full, facts)
    if not full:
        recorded = "esito non registrato: la verifica incrementale non registra"
    elif bad:
        recorded = "esito non registrato: un controllo ha un codice di uscita diverso da 0"
    else:
        coverage = Path(facts["combined"])
        line, snapshot = reconcile_line(out, facts), out / "cache_pytest.json"
        recorded = register(root, out, choice["commit"] or "", line, coverage, snapshot, choice["trained"] or "")
    text = "\n".join(summary(choice, facts, out, recorded)) + "\n"
    (out / "riepilogo.txt").write_text(text, encoding="utf-8")
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    """Esegue un sottocomando: `scegli`, `registra`, `riepilogo`, `copertura`, `cache-stato` o `cache-controllo`."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--out", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    choose_parser = commands.add_parser("scegli")
    choose_parser.add_argument("--completa", action="store_true")
    record_parser = commands.add_parser("registra")
    record_parser.add_argument("--commit", required=True)
    record_parser.add_argument("--reconcile", required=True)
    record_parser.add_argument("--coverage", type=Path, required=True)
    record_parser.add_argument("--cache", type=Path, required=True)
    record_parser.add_argument("--addestrata", default="")
    summary_parser = commands.add_parser("riepilogo")
    summary_parser.add_argument("--fatti", type=Path, required=True)
    state_parser = commands.add_parser("cache-stato")
    state_parser.add_argument("file", type=Path)
    check_parser = commands.add_parser("cache-controllo")
    check_parser.add_argument("--inizio", type=Path, required=True)
    check_parser.add_argument("--dopo-train", type=Path, required=True)
    check_parser.add_argument("--fine", type=Path, required=True)
    check_mode = check_parser.add_mutually_exclusive_group()
    check_mode.add_argument("--senza-famiglie", action="store_true")
    check_mode.add_argument("--registrata", action="store_true")
    for parser_with_dir in (choose_parser, state_parser):
        parser_with_dir.add_argument("--cache-dir", type=Path)
    filter_parser = commands.add_parser("copertura")
    filter_parser.add_argument("--base", type=Path, required=True)
    filter_parser.add_argument("--out", type=Path, required=True, dest="filtered")
    filter_parser.add_argument("--drop", action="append", default=[])
    args = parser.parse_args(argv)
    if args.command == "copertura":
        try:
            filter_coverage(args.base, args.filtered, args.drop)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
        return 0
    if args.command == "cache-controllo":
        record = (args.out or args.root / "artifacts" / "chiusura") / RECORD_NAME if args.registrata else None
        families = () if args.senza_famiglie else FAMILY_MODULES
        return _cache_controllo(args.inizio, args.dopo_train, args.fine, families, record)
    cache_dir = getattr(args, "cache_dir", None) or args.root / "data" / "cache"
    if args.command == "cache-stato":
        write_snapshot(args.file, cache_snapshot(cache_dir))
        return 0
    out = args.out or args.root / "artifacts" / "chiusura"
    if args.command == "scegli":
        return _scegli(args.root, out, args.completa, cache_dir)
    if args.command == "riepilogo":
        return _riepilogo(args.root, out, args.fatti)
    print(register(args.root, out, args.commit, args.reconcile, args.coverage, args.cache, args.addestrata))
    return 0


if __name__ == "__main__":
    sys.exit(main())
