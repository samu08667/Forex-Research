"""Prove di mutazione: per ogni condizione tolta o cambiata nel codice, quale test fallisce (ADR 0030, decisione 2).

La copertura dice che un test esegue una riga, non che fallirebbe se la condizione mancasse. Qui ogni mutazione si
applica a una propria copia temporanea dei file del repository (quelli non ignorati da git, com'è il working tree),
alcune prove girano insieme e il working tree resta com'è.

Uso: uv run python scripts/mutation_check.py MUTAZIONI.toml [--jobs 4] [--timeout 300]
Il file, da tenere in `artifacts/`, elenca i test e le mutazioni:

    tests = ["tests/test_calibration_tables.py"]

    [[mutation]]
    name = "senza il filtro defined"
    file = "src/forex_prediction/calibration_tables.py"
    old = "mask & s.defined"
    new = "mask"

`old` compare una volta sola nel file; un testo su più righe si scrive fra ''' '''. `tests`, in cima, vale per tutte le
mutazioni; dentro una `[[mutation]]` lo sostituisce per quella sola, e meno test vuol dire una prova più veloce.
Gli stessi test girano anche su una copia senza mutazioni e devono passare. `data/` non si copia: i test sul dataset
risultano saltati. La copia non è un repository git: un test che arriva a un comando `git`, per esempio con
`analysis_archive.revision`, ne sostituisce il risultato con `monkeypatch`.

Ogni riga dell'uscita dà l'esito di una mutazione: RILEVATA con il test che fallisce e il suo errore (da leggere: un
NameError dice che la mutazione è scritta male), NON RILEVATA, NON MISURATA (pytest non ha potuto eseguire i test).
Codice di uscita: 0 se sono tutte rilevate, 1 se qualcuna non lo è, 2 se il file delle mutazioni è sbagliato o i test
non passano senza mutazioni.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEYS = ("name", "file", "old", "new")
DETECTED, SURVIVED, UNMEASURED = "RILEVATA", "NON RILEVATA", "NON MISURATA"
PLURALS = {DETECTED: "rilevate", SURVIVED: "non rilevate", UNMEASURED: "non misurate"}


def tree_files(root: Path) -> list[str]:
    """I file del working tree che git segue o seguirebbe, con `/` nei percorsi; senza quelli cancellati."""
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=root,
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    return [name for name in listed.stdout.split("\0") if name and (root / name).is_file()]


def copy_tree(root: Path, files: list[str], target: Path) -> None:
    for name in files:
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / name, target / name)


def problem(mutation: dict, root: Path, files: set[str]) -> str | None:
    """Perché la mutazione non si può applicare; nessuno se si può."""
    missing = [key for key in KEYS if key not in mutation]
    unknown = sorted(set(mutation) - {*KEYS, "tests"})
    if missing or unknown:
        parts = [f"mancano {', '.join(missing)}"] if missing else []
        return "; ".join(parts + ([f"chiavi sconosciute {', '.join(unknown)}"] if unknown else []))
    if not mutation["tests"]:
        return "nessun test indicato"
    if mutation["file"] not in files:
        return f"{mutation['file']} non è fra i file del repository"
    if mutation["old"] == mutation["new"]:
        return "`new` è uguale a `old`"
    found = (root / mutation["file"]).read_text(encoding="utf-8").count(mutation["old"])
    if found != 1:
        return f"`old` compare {found} volte in {mutation['file']}, deve comparire una volta"
    return None


def run_tests(root: Path, files: list[str], tests: tuple[str, ...], mutation: dict | None, timeout: float):
    """Codice di uscita di pytest (nessuno se il tempo è scaduto) e righe dell'uscita, su una copia nuova dei file."""
    with tempfile.TemporaryDirectory(prefix="mutation_", ignore_cleanup_errors=True) as folder:
        copy = Path(folder)
        copy_tree(root, files, copy)
        if mutation:
            path = copy / mutation["file"]
            path.write_text(
                path.read_text(encoding="utf-8").replace(mutation["old"], mutation["new"]), encoding="utf-8"
            )
        # le variabili PYTEST_* di chi lancia le prove non riguardano le copie; PYTHONPATH fa leggere la copia, e non il
        # pacchetto installato, anche ai processi avviati dai test; COLUMNS evita gli errori troncati
        env = {key: value for key, value in os.environ.items() if not key.startswith("PYTEST_")}
        env |= {"PYTHONPATH": str(copy / "src"), "PYTHONUTF8": "1", "COLUMNS": "200"}
        command = [sys.executable, "-m", "pytest", "-q", "-x", "-rfE", "--tb=no", "-p", "no:cacheprovider", *tests]
        try:
            done = subprocess.run(
                command,
                cwd=copy,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return None, []
    return done.returncode, done.stdout.strip().splitlines()


def tally(lines: list[str]) -> str:
    """Il conteggio finale di pytest senza la durata, per esempio `2 passed, 1 skipped`."""
    return re.sub(r" in [\d.]+s.*$", "", lines[-1]).strip("= ") if lines else "nessuna uscita"


def first_failure(lines: list[str]) -> str:
    """Il primo test fallito con il suo errore, dal riepilogo di pytest."""
    return next((line.split(" ", 1)[1] for line in lines if line.startswith(("FAILED ", "ERROR "))), tally(lines))


def unmeasured(code: int | None, lines: list[str], timeout: float) -> str:
    return f"oltre {timeout:g} s" if code is None else f"pytest esce con {code}: {first_failure(lines)}"


def outcome(code: int | None, lines: list[str], timeout: float) -> tuple[str, str]:
    """Esito di una mutazione e il suo dettaglio: solo il codice 1 di pytest vuol dire che un test è fallito."""
    if code == 1:
        return DETECTED, first_failure(lines)
    if code == 0:
        return SURVIVED, f"nessun test fallisce ({tally(lines)})"
    return UNMEASURED, unmeasured(code, lines, timeout)


def baseline_problem(code: int | None, lines: list[str], timeout: float) -> str | None:
    """Perché i test sulla copia senza mutazioni non valgono come confronto; nessuno se passano."""
    if code == 0:
        return None if re.search(r"\d+ passed", tally(lines)) else f"nessun test eseguito: {tally(lines)}"
    return first_failure(lines) if code == 1 else unmeasured(code, lines, timeout)


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description="Prove di mutazione su copie temporanee (ADR 0030).")
    parser.add_argument("plan", type=Path, help="file TOML con i test e le mutazioni")
    parser.add_argument("--jobs", type=int, default=4, help="prove che girano insieme (4)")
    parser.add_argument("--timeout", type=float, default=300, help="secondi per ogni prova (300)")
    args = parser.parse_args(argv)
    plan = tomllib.loads(args.plan.read_text(encoding="utf-8"))
    mutations = [{"tests": plan.get("tests", []), **mutation} for mutation in plan.get("mutation", [])]
    files = tree_files(root)
    known = set(files)
    wrong = [f"{m.get('name', '(senza nome)')}: {p}" for m in mutations if (p := problem(m, root, known))]
    if not mutations:
        wrong = ["il file non ha nessuna `[[mutation]]`"]
    if wrong:
        print("\n".join(wrong))
        return 2

    baselines = list(dict.fromkeys(tuple(m["tests"]) for m in mutations))
    runs = [(tests, None) for tests in baselines] + [(tuple(m["tests"]), m) for m in mutations]
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(lambda run: run_tests(root, files, *run, args.timeout), runs))
    failed = [
        f"SENZA MUTAZIONI {' '.join(tests)}: {p}"
        for tests, result in zip(baselines, results)
        if (p := baseline_problem(*result, args.timeout))
    ]
    if failed:
        print("\n".join(failed))
        return 2
    outcomes = [outcome(*result, args.timeout) for result in results[len(baselines) :]]
    for mutation, (verdict, detail) in zip(mutations, outcomes):
        print(f"{verdict} {mutation['name']}: {detail}")
    counts = Counter(verdict for verdict, _ in outcomes)
    print(f"{len(mutations)} mutazioni:", ", ".join(f"{counts[v]} {text}" for v, text in PLURALS.items() if counts[v]))
    return 0 if counts[DETECTED] == len(mutations) else 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
