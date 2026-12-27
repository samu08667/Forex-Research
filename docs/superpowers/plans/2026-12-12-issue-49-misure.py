"""Misure dell'issue #49: da quali file dipende `forex-issue2 reconcile`.

Sottocomando `aperti`: installa un audit hook sugli eventi `open` e sui sottoprocessi, lancia
`forex_prediction.reconcile.main(["reconcile"])` nello stesso processo e stampa il codice di uscita,
i file aperti sotto `PROJECT_ROOT` (percorsi relativi, con `/`, ordinati, senza duplicati, raggruppati
per primo componente) e le righe di comando dei sottoprocessi. `data/eurusd/`, `.venv/` e le cartelle
`__pycache__` sono riassunti in un conteggio di file. I percorsi fuori da `PROJECT_ROOT` (o che non si
risolvono) non compaiono nell'elenco: se ne stampa il conteggio. L'audit hook vede solo i file aperti da
Python: quelli aperti da librerie C (pyarrow, numpy) non compaiono, quindi l'elenco vale per le aperture
a livello Python. Se reconcile lancia un'eccezione, l'elenco parziale si stampa lo stesso.

Sottocomando `contesti [FILE_DI_TEST]` (predefinito `tests/test_brier.py`): per ciascun core di coverage
(`sysmon`, `ctrace`) lancia pytest su quel file con `--cov=forex_prediction --cov-branch --cov-context=test`,
`COVERAGE_CORE` impostato e `COVERAGE_FILE` in una cartella temporanea, poi stampa il core, i test passati e
il numero di contesti misurati (il contesto vuoto, che coverage registra per il codice fuori dai test, non
si conta) e se coverage ha avvisato che i contesti dinamici non sono supportati.

Uso, dalla cartella del progetto. `aperti` con la cache degli addestramenti spenta (ADR 0014, decisione 6):

    $env:FOREX_NO_CACHE = '1'; uv run python docs/superpowers/plans/2026-12-12-issue-49-misure.py aperti
    uv run python docs/superpowers/plans/2026-12-12-issue-49-misure.py contesti tests/test_brier.py
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

CORES = ("sysmon", "ctrace")
DEFAULT_TEST_FILE = "tests/test_brier.py"
SUMMARIZED = ("data/eurusd", ".venv")
SPAWN_EVENTS = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "_winapi.CreateProcess")

opened: set[str] = set()
listed: set[str] = set()
spawned: list[str] = []


def audit(event: str, args: tuple) -> None:
    """Registra file aperti, cartelle elencate e sottoprocessi; non fa altro, per non disturbare reconcile."""
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        opened.add(os.path.abspath(os.fsdecode(args[0])))
    elif event in ("os.listdir", "os.scandir") and isinstance(args[0], (str, bytes, os.PathLike)):
        listed.add(os.path.abspath(os.fsdecode(args[0])))
    elif event in SPAWN_EVENTS:
        spawned.append(f"{event}: {args[:2]!r}")


def relative_to_root(paths: set[str]) -> tuple[list[str], int]:
    """Percorsi sotto PROJECT_ROOT (relativi, con `/`, ordinati, senza duplicati) e quanti ne restano fuori."""
    from forex_prediction.paths import PROJECT_ROOT  # dopo l'hook, perché `paths` è fra i file di src/

    root = PROJECT_ROOT.resolve()
    inside = set()
    dropped = 0
    for raw in paths:
        try:
            inside.add(Path(raw).resolve().relative_to(root).as_posix())
        except ValueError, OSError:
            dropped += 1
    return sorted(inside), dropped


def group_files(relative: list[str]) -> dict[str, list[str]]:
    """Raggruppa per primo componente; i percorsi di SUMMARIZED e `__pycache__` diventano conteggi."""
    groups: dict[str, list[str]] = defaultdict(list)
    summary: dict[str, int] = defaultdict(int)
    for rel in relative:
        folded = next((prefix for prefix in SUMMARIZED if rel.startswith(prefix + "/")), None)
        if folded is None and "/__pycache__/" in rel:
            folded = rel.split("/__pycache__/")[0] + "/__pycache__"
        if folded:
            summary[folded] += 1
        else:
            groups[rel.split("/")[0]].append(rel)
    for folded, count in sorted(summary.items()):
        groups[folded.split("/")[0]].append(f"{folded}/ ({count} file)")
    return {key: sorted(groups[key]) for key in sorted(groups)}


def print_opened(code: int | None) -> None:
    print(f"codice di uscita: {'eccezione, elenco parziale' if code is None else code}")
    files_inside, files_dropped = relative_to_root(opened)
    print("\n== file aperti sotto PROJECT_ROOT ==")
    for group, files in group_files(files_inside).items():
        print(f"\n[{group}] {len(files)} voci")
        for item in files:
            print(f"  {item}")
    print(f"\npercorsi aperti fuori da PROJECT_ROOT o non risolvibili: {files_dropped}")
    dirs_inside, dirs_dropped = relative_to_root(listed)
    print("\n== cartelle elencate sotto PROJECT_ROOT ==")
    for rel in dirs_inside:
        print(f"  {rel}")
    print(f"\ncartelle elencate fuori da PROJECT_ROOT o non risolvibili: {dirs_dropped}")
    print(f"\n== sottoprocessi: {len(spawned)} ==")
    for line in spawned:
        print(f"  {line}")


def run_opened() -> int:
    sys.addaudithook(audit)  # prima dell'import di reconcile, per vedere anche i file di src/
    from forex_prediction.reconcile import main as reconcile_main

    code = None
    try:
        code = reconcile_main(["reconcile"])
    finally:
        print_opened(code)
    return code


def count_contexts(core: str, test_file: str) -> tuple[int, int, bool]:
    """Test passati, contesti misurati (senza quello vuoto) e avviso dei contesti dinamici, per un core."""
    import coverage

    from forex_prediction.paths import PROJECT_ROOT

    with tempfile.TemporaryDirectory() as tmp:
        data_file = str(Path(tmp) / "coverage-data")
        env = {**os.environ, "COVERAGE_CORE": core, "COVERAGE_FILE": data_file}
        command = [sys.executable, "-m", "pytest", "-q", test_file]
        command += ["--cov=forex_prediction", "--cov-branch", "--cov-context=test"]
        done = subprocess.run(command, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
        data = coverage.CoverageData(data_file)
        data.read()
        contexts = {c for c in data.measured_contexts() if c}
    passed = re.search(r"(\d+) passed", done.stdout)
    return int(passed.group(1)) if passed else 0, len(contexts), "no-sysmon-context" in done.stdout


def run_contexts(test_file: str) -> int:
    print(f"file di test: {test_file}; il contesto vuoto non si conta")
    for core in CORES:
        passed, contexts, warned = count_contexts(core, test_file)
        print(f"core {core}: test passati {passed}, contesti misurati {contexts}, avviso no-sysmon-context {warned}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["aperti", "contesti"])
    parser.add_argument("test_file", nargs="?", default=DEFAULT_TEST_FILE, help="file di test per `contesti`")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    return run_opened() if args.command == "aperti" else run_contexts(args.test_file)


if __name__ == "__main__":
    sys.exit(main())
