"""Test di `scripts/mutation_check.py` (ADR 0030, decisione 2) su un repository sintetico in `tmp_path`.

Il pacchetto sintetico si chiama `forex_prediction` come quello installato: se una prova importasse il codice installato
invece della copia con la mutazione, `forex_prediction.calc` non esisterebbe e la corsa senza mutazioni fallirebbe.
"""

import importlib.util
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("mutation_check", ROOT / "scripts" / "mutation_check.py")
mutation_check = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mutation_check)

CALC = """\
def clip(x, low):
    if x < low:
        return low
    return x


def label(x):
    return "alto" if x > 0 else "basso"


def countdown(n):
    while n > 0:
        n -= 1
    return n
"""
TESTS = """\
import subprocess
import sys

import pytest

from forex_prediction.calc import clip, countdown, label


def test_clip():
    assert clip(-1, 0) == 0


def test_label():
    assert label(1) == "alto"


def test_countdown():
    assert countdown(2) == 0


def test_label_in_another_process():
    code = "from forex_prediction.calc import label; print(label(-1))"
    assert subprocess.check_output([sys.executable, "-c", code], text=True).strip() == "basso"


def test_broken():
    assert clip(5, 0) == 6


@pytest.mark.skip(reason="senza dataset")
def test_skipped():
    assert clip(5, 0) == 5
"""
CLIP = 'name = "senza il limite basso"\nfile = "src/forex_prediction/calc.py"\nold = "if x < low:"\nnew = "if False:"\n'
LABEL = 'name = "etichetta fissa"\nfile = "src/forex_prediction/calc.py"\nold = "x > 0 else"\nnew = "True else"\n'


@pytest.fixture
def repo(tmp_path):
    """Un repository con file non ancora in un commit e un file ignorato, come durante un task."""
    files = {
        "pyproject.toml": '[tool.pytest.ini_options]\npythonpath = ["src"]\n',
        ".gitignore": "data/\n__pycache__/\n.pytest_cache/\n",
        "data/pesante.bin": "non si copia",
        "src/forex_prediction/__init__.py": "",
        "src/forex_prediction/calc.py": CALC,
        "tests/test_calc.py": TESTS,
    }
    root = tmp_path / "repo"
    for name, text in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    return root


def check(repo, capsys, tests, *mutations, options=()):
    """Codice di uscita e righe stampate per un file di mutazioni con i `tests` indicati per nome."""
    names = ", ".join(f'"tests/test_calc.py::{name}"' for name in tests)
    plan = repo.parent / "mutazioni.toml"
    plan.write_text(f"tests = [{names}]\n" + "".join(f"\n[[mutation]]\n{m}" for m in mutations), encoding="utf-8")
    code = mutation_check.main([str(plan), *options], root=repo)
    return code, capsys.readouterr().out.splitlines()


def test_detected_mutation_names_the_test_that_fails(repo, capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "40")  # pytest taglia l'errore alla larghezza del terminale
    code, lines = check(repo, capsys, ["test_label", "test_clip"], CLIP)
    assert (code, lines[0]) == (0, "RILEVATA senza il limite basso: tests/test_calc.py::test_clip - assert -1 == 0")
    assert lines[-1] == "1 mutazioni: 1 rilevate"


def test_surviving_mutation_gives_exit_code_1_and_keeps_the_order(repo, capsys):
    code, lines = check(repo, capsys, ["test_label", "test_clip"], LABEL, CLIP)
    assert code == 1
    assert lines[0] == "NON RILEVATA etichetta fissa: nessun test fallisce (2 passed)"
    assert lines[1].startswith("RILEVATA senza il limite basso: ")
    assert lines[-1] == "2 mutazioni: 1 rilevate, 1 non rilevate"


def test_tests_of_a_mutation_replace_the_common_ones(repo, capsys):
    own = LABEL + 'tests = ["tests/test_calc.py::test_label_in_another_process"]\n'
    code, lines = check(repo, capsys, ["test_label"], own)
    assert code == 0
    assert lines[0].startswith("RILEVATA etichetta fissa: tests/test_calc.py::test_label_in_another_process - ")


def test_pytest_options_of_the_caller_do_not_reach_the_copies(repo, capsys, monkeypatch):
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k test_label")
    code, _ = check(repo, capsys, ["test_label", "test_clip"], CLIP)
    assert code == 0


def test_working_tree_is_untouched(repo, capsys):
    before = {path: path.read_bytes() for path in repo.rglob("*") if path.is_file()}
    check(repo, capsys, ["test_clip"], CLIP)
    assert {path: path.read_bytes() for path in repo.rglob("*") if path.is_file()} == before


def test_copy_has_untracked_files_and_leaves_out_ignored_and_deleted_ones(repo, tmp_path):
    subprocess.run(["git", "add", "pyproject.toml"], cwd=repo, check=True)
    (repo / "pyproject.toml").unlink()
    mutation_check.copy_tree(repo, mutation_check.tree_files(repo), tmp_path / "copia")
    copied = {p.relative_to(tmp_path / "copia").as_posix() for p in (tmp_path / "copia").rglob("*") if p.is_file()}
    assert copied == {
        ".gitignore",
        "src/forex_prediction/__init__.py",
        "src/forex_prediction/calc.py",
        "tests/test_calc.py",
    }


@pytest.mark.parametrize(
    ("test", "message"),
    [
        ("test_broken", "tests/test_calc.py::test_broken - assert 5 == 6"),
        ("test_skipped", "nessun test eseguito: 1 skipped"),
        ("test_absent", "pytest esce con 4"),
    ],
)
def test_tests_must_pass_without_mutations(repo, capsys, test, message):
    code, lines = check(repo, capsys, [test], CLIP)
    assert code == 2
    assert lines[0].startswith(f"SENZA MUTAZIONI tests/test_calc.py::{test}: {message}")
    assert not any("RILEVATA" in line for line in lines)


def test_mutation_that_breaks_the_import_is_not_a_detection(repo, capsys):
    code, lines = check(repo, capsys, ["test_clip"], CLIP.replace("if False:", "if ("))
    assert code == 1
    assert lines[0].startswith("NON MISURATA senza il limite basso: pytest esce con ")
    assert lines[-1] == "1 mutazioni: 1 non misurate"


def test_mutation_over_the_time_limit_is_not_measured(repo, capsys):
    slow = CLIP.replace("if x < low:", "n -= 1").replace("if False:", "n -= 1; __import__('time').sleep(15)")
    code, lines = check(repo, capsys, ["test_countdown"], slow, options=["--timeout", "5"])
    assert (code, lines[0]) == (1, "NON MISURATA senza il limite basso: oltre 5 s")


def test_every_wrong_mutation_is_listed_before_any_run(repo, capsys, monkeypatch):
    monkeypatch.setattr(mutation_check, "run_tests", lambda *args: pytest.fail("nessuna prova deve partire"))
    code, lines = check(
        repo,
        capsys,
        ["test_clip"],
        CLIP.replace("x < low", "x <= low"),
        CLIP.replace("if x < low:", "return"),
        CLIP.replace("calc.py", "altro.py"),
        LABEL.replace("True else", "x > 0 else"),
        'name = "a metà"\n',
        LABEL.replace("old", "vecchio"),
    )
    assert code == 2
    assert lines == [
        "senza il limite basso: `old` compare 0 volte in src/forex_prediction/calc.py, deve comparire una volta",
        "senza il limite basso: `old` compare 4 volte in src/forex_prediction/calc.py, deve comparire una volta",
        "senza il limite basso: src/forex_prediction/altro.py non è fra i file del repository",
        "etichetta fissa: `new` è uguale a `old`",
        "a metà: mancano file, old, new",
        "etichetta fissa: mancano old; chiavi sconosciute vecchio",
    ]


def test_mutation_without_tests_and_empty_file_are_errors(repo, capsys):
    assert check(repo, capsys, [], CLIP) == (2, ["senza il limite basso: nessun test indicato"])
    assert check(repo, capsys, ["test_clip"]) == (2, ["il file non ha nessuna `[[mutation]]`"])


def test_jobs_limit_the_runs_at_the_same_time(repo, capsys, monkeypatch):
    seen = []
    pool = mutation_check.ThreadPoolExecutor
    monkeypatch.setattr(mutation_check, "ThreadPoolExecutor", lambda jobs: seen.append(jobs) or pool(jobs))
    check(repo, capsys, ["test_clip"], CLIP)
    check(repo, capsys, ["test_clip"], CLIP, options=["--jobs", "2"])
    assert seen == [4, 2]
