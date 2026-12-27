"""Test di `scripts/same_code.py`: rinomine e più file nuovi (ADR 0011, decisione 4; ADR 0017, decisione 2).

Tutti i casi usano codice sintetico (valori inventati, non della specifica) scritto in `tmp_path`, senza git: la CI
clona con profondità 1 e un commit vecchio non sarebbe disponibile.
"""

import argparse
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("same_code", ROOT / "scripts" / "same_code.py")
same_code = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(same_code)

OLD = "def _a():\n    return 1\n\ndef b():\n    return _a()\n\nX = _a()\n"
NEW = "def a_runs():\n    return 1\n\ndef b():\n    return a_runs()\n\nX = a_runs()\n"


def write(directory: Path, text: str, name: str = "new.py") -> Path:
    path = directory / name
    path.write_text(text, encoding="utf-8")
    return path


def test_identical_code_has_no_differences(tmp_path):
    assert same_code.differences(OLD, [write(tmp_path, OLD)], []) == []


def test_without_rename_the_moved_function_is_reported(tmp_path):
    assert same_code.differences(OLD, [write(tmp_path, NEW)], []) == [
        "primo livello X: diverso",
        "primo livello _a: mancante",
        "primo livello b: diverso",
        "primo livello a_runs: solo nel nuovo",
    ]


def test_rename_reaches_definition_calls_and_assignments(tmp_path):
    assert same_code.differences(OLD, [write(tmp_path, NEW)], [("_a", "a_runs")]) == []


def test_rename_does_not_hide_a_changed_body(tmp_path):
    changed = NEW.replace("return 1", "return 2")
    assert same_code.differences(OLD, [write(tmp_path, changed)], [("_a", "a_runs")]) == [
        "primo livello a_runs: diverso"
    ]


def test_rename_reaches_attributes_and_closures(tmp_path):
    old = "def f():\n    def g():\n        return m._a()\n    return g\n"
    new = "def f():\n    def g():\n        return m.a_runs()\n    return g\n"
    assert same_code.differences(old, [write(tmp_path, new)], [("_a", "a_runs")]) == []


def test_unknown_old_name_is_reported(tmp_path):
    assert same_code.differences(OLD, [write(tmp_path, OLD)], [("_z", "z_runs")]) == [
        "rinomina _z=z_runs: _z non compare nel vecchio codice"
    ]


def test_new_name_already_in_old_code_is_reported(tmp_path):
    # la rinomina si salta: senza di essa il vecchio `_a` sparirebbe e comparirebbero righe di differenza
    assert same_code.differences(OLD, [write(tmp_path, OLD)], [("_a", "b")]) == [
        "rinomina _a=b: b esiste già nel vecchio codice"
    ]


def test_rename_lines_come_before_the_other_differences(tmp_path):
    changed = OLD.replace("X = _a()", "X = 2")
    assert same_code.differences(OLD, [write(tmp_path, changed)], [("_z", "z_runs")]) == [
        "rinomina _z=z_runs: _z non compare nel vecchio codice",
        "primo livello X: diverso",
    ]


def test_same_old_name_twice_is_reported_and_the_second_is_skipped(tmp_path):
    pairs = [("_a", "a_runs"), ("_a", "other")]
    assert same_code.differences(OLD, [write(tmp_path, NEW)], pairs) == [
        "rinomina _a=other: _a è già rinominato in a_runs"
    ]


def test_same_new_name_twice_is_reported_and_the_second_is_skipped(tmp_path):
    old = OLD + "\ndef _c():\n    return 3\n"
    new = NEW + "\ndef _c():\n    return 3\n"
    assert same_code.differences(old, [write(tmp_path, new)], [("_a", "a_runs"), ("_c", "a_runs")]) == [
        "rinomina _c=a_runs: a_runs è già il nuovo nome di _a"
    ]


def test_repeated_old_name_on_the_command_line_reaches_differences(tmp_path, monkeypatch, capsys):
    # `main` passa le coppie, non un dizionario che fonderebbe i due `--rename _a=...` in silenzio
    monkeypatch.setattr(same_code.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=OLD))
    new = write(tmp_path, NEW)
    argv = ["abc1234", "old.py", str(new), "--rename", "_a=a_runs", "--rename", "_a=other"]
    assert same_code.main(argv) == 1
    assert capsys.readouterr().out == "rinomina _a=other: _a è già rinominato in a_runs\n"


def test_main_reads_a_folder_and_a_file_together(tmp_path, monkeypatch, capsys):
    # il vecchio codice sta in due parti: una in una cartella (anche in una sottocartella), una in un file a parte.
    # Se `main` leggesse solo il primo percorso o non espandesse le cartelle, resterebbe qualcosa di «mancante»
    monkeypatch.setattr(same_code.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=OLD))
    folder = tmp_path / "package"
    (folder / "sub").mkdir(parents=True)
    write(folder / "sub", "def _a():\n    return 1\n", "first.py")
    second = write(tmp_path, "def b():\n    return _a()\n\nX = _a()\n", "second.py")
    assert same_code.main(["abc1234", "old.py", str(folder), str(second)]) == 0
    assert capsys.readouterr().out == "nessuna differenza\n"


def test_main_prints_no_difference_and_exits_with_0(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(same_code.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=OLD))
    assert same_code.main(["abc1234", "old.py", str(write(tmp_path, NEW)), "--rename", "_a=a_runs"]) == 0
    assert capsys.readouterr().out == "nessuna differenza\n"


def test_assignment_keys_are_recomputed_after_the_rename(tmp_path):
    old = "_a = 1\n_a, B = 1, 2\n"
    new = "a_runs = 1\na_runs, B = 1, 2\n"
    assert same_code.differences(old, [write(tmp_path, new)], [("_a", "a_runs")]) == []


# Una costruzione per caso: il nome da rinominare compare solo lì, quindi togliere il visitatore (o il ramo di `_names`)
# fa fallire il test.
RENAMED_CONSTRUCTS = {
    "parameter": ("def f(_a):\n    pass\n", "def f(a_runs):\n    pass\n"),
    "keyword": ("def g():\n    return f(_a=1, **kw)\n", "def g():\n    return f(a_runs=1, **kw)\n"),
    "class": ("class _a:\n    pass\n", "class a_runs:\n    pass\n"),
    "async function": ("async def _a():\n    pass\n", "async def a_runs():\n    pass\n"),
    "closure definition": (
        "def f():\n    def _a():\n        return 1\n    return _a\n",
        "def f():\n    def a_runs():\n        return 1\n    return a_runs\n",
    ),
}


@pytest.mark.parametrize("construct", RENAMED_CONSTRUCTS)
def test_rename_reaches_every_kind_of_name(tmp_path, construct):
    old, new = RENAMED_CONSTRUCTS[construct]
    assert same_code.differences(old, [write(tmp_path, new)], [("_a", "a_runs")]) == []
    # senza la rinomina il vecchio nome non coincide: la costruzione è davvero distinta
    assert same_code.differences(old, [write(tmp_path, new)], []) != []


def test_a_folder_is_expanded_to_its_python_files(tmp_path):
    (tmp_path / "sub").mkdir()
    inner = write(tmp_path / "sub", "X = 1\n", "inner.py")
    outer = write(tmp_path, "Y = 2\n", "outer.py")
    write(tmp_path, "not python", "notes.txt")
    assert same_code.collect_files([tmp_path]) == sorted([inner, outer])
    assert same_code.collect_files([outer]) == [outer]


def test_several_new_files_are_merged(tmp_path):
    first = write(tmp_path, "def _a():\n    return 1\n", "first.py")
    second = write(tmp_path, "def b():\n    return _a()\n\nX = _a()\n", "second.py")
    assert same_code.differences(OLD, [first, second], []) == []


@pytest.mark.parametrize("text", ["_a", "=a_runs", "_a=", "_a=b=c"])
def test_malformed_rename_is_rejected(text):
    with pytest.raises(argparse.ArgumentTypeError, match="vecchio=nuovo"):
        same_code.parse_rename(text)


def test_parse_rename_splits_old_and_new():
    assert same_code.parse_rename("_a=a_runs") == ("_a", "a_runs")


def test_malformed_rename_on_the_command_line_exits_with_2_and_names_the_form(capsys):
    with pytest.raises(SystemExit) as error:
        same_code.main(["abc1234", "old.py", "new.py", "--rename", "_a"])
    assert error.value.code == 2
    assert "la forma è vecchio=nuovo" in capsys.readouterr().err
