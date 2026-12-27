"""Test di `scripts/chiusura.py`: scelta fra verifica completa e incrementale, ed esito registrato (ADR 0022).

Tutti i casi usano valori sintetici (commit, impronte e versioni inventati, non della specifica) e repository git
creati in `tmp_path`: non toccano il repository del progetto.
"""

import dataclasses
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import conftest
import pytest
from coverage import CoverageData

from forex_prediction import paths

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("chiusura", ROOT / "scripts" / "chiusura.py")
chiusura = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(chiusura)
Change = chiusura.Change
CacheFile = chiusura.CacheFile
FAMILIES = ("logistic", "boosting", "mlp", "predictive", "economic")
# Voci sintetiche della cache: impronte e istanti inventati, non valori della specifica.
FRESH = {
    "logistic-k.pkl": CacheFile("a", 20),
    "boosting-k.pkl": CacheFile("b", 20),
    "mlp-k.pkl": CacheFile("c", 20),
    "predictive-k.pkl": CacheFile("d", 20),
    "economic-k.pkl": CacheFile("e", 20),
}

ENV = {"python": "3.0", "numpy": "1"}
BASE = chiusura.Record(
    commit="0123456789abcdef0123456789abcdef01234567",
    finished="2026-01-02T03:04:05",
    dataset="d",
    environment=ENV,
    reconcile="21/21 fasi OK",
    cache={"logistic-k.pkl": CacheFile("a", 20)},
    trained="abcdef0 del 2026-01-01T00:00:00",
)


def git(root: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=root, capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def write(root: Path, name: str, text: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    for name in ("src/m.py", "tests/test_a.py", "tests/conftest.py", "docs/x.md"):
        write(root, name, "x = 1\n")
    write(root, ".gitignore", "data/\n")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "base")
    return root, git(root, "rev-parse", "HEAD")


def add_dataset(root: Path) -> Path:
    """Il dataset sta in `data/`, ignorato da git come nel progetto."""
    dataset = root / "data" / "eurusd"
    write(root, "data/eurusd/manifest.json", "{}")
    write(root, "data/eurusd/a.parquet", "aaa")
    return dataset


def test_force_gives_full():
    c = chiusura.choose(BASE, [], "d", ENV, force=True)
    assert (c.mode, c.reason, c.base) == ("completa", "verifica completa richiesta con -Completa", None)


def test_missing_record_gives_full():
    assert chiusura.choose(None, [], "d", ENV, False).reason == "nessuna verifica completa registrata"


def test_unknown_commit_gives_full():
    c = chiusura.choose(BASE, None, "d", ENV, False)
    assert c.reason == f"il commit {BASE.commit[:7]} della verifica registrata non esiste nel repository"


def test_changed_or_missing_dataset_gives_full():
    for dataset in ("altro", None):
        c = chiusura.choose(BASE, [], dataset, ENV, False)
        assert c.reason == "il dataset è cambiato dalla verifica registrata", dataset


def test_changed_environment_gives_full():
    c = chiusura.choose(BASE, [], "d", {**ENV, "numpy": "0"}, False)
    assert c.reason == "Python o le librerie sono cambiati dalla verifica registrata"


@pytest.mark.parametrize(
    "path",
    [
        "src/forex_prediction/x.py",
        "config/a.csv",
        "tests/expected_issue2.json",
        "pyproject.toml",
        "uv.lock",
        "scripts/verifica_chiusura.ps1",
        "scripts/chiusura.py",
    ],
)
def test_changed_input_gives_full(path):
    changes = [Change("docs/a.md", False), Change(path, True)]
    assert chiusura.choose(BASE, changes, "d", ENV, False).reason == (
        f"cambiato un ingresso della riconciliazione: {path}"
    )


def test_first_changed_input_in_alphabetical_order_is_the_reason():
    changes = [Change("uv.lock", False), Change("config/z.csv", False), Change("src/a.py", False)]
    assert chiusura.choose(BASE, changes, "d", ENV, False).reason == (
        "cambiato un ingresso della riconciliazione: config/z.csv"
    )


def test_changed_test_support_file_gives_full():
    c = chiusura.choose(BASE, [Change("tests/conftest.py", False)], "d", ENV, False)
    assert c.reason == "cambiato un file dei test che non è un file di test: tests/conftest.py"


def test_first_changed_test_support_file_in_alphabetical_order_is_the_reason():
    changes = [Change("tests/data/b.csv", False), Change("tests/common.py", False), Change("tests/test_a.py", False)]
    assert chiusura.choose(BASE, changes, "d", ENV, False).reason == (
        "cambiato un file dei test che non è un file di test: tests/common.py"
    )


@pytest.mark.parametrize(
    "path", ["conftest.py", "scripts/conftest.py", "pytest.ini", "setup.cfg", "tox.ini", ".coveragerc"]
)
def test_changed_test_configuration_file_gives_full(path):
    changes = [Change("docs/a.md", False), Change(path, False), Change("tests/test_a.py", False)]
    assert chiusura.choose(BASE, changes, "d", ENV, False).reason == f"cambiato un file che configura i test: {path}"


def test_test_configuration_names_elsewhere_are_not_test_configuration():
    changes = [Change("tests/test_x.py", False), Change("docs/pytest.ini", False), Change("docs/setup.cfg", False)]
    assert chiusura.choose(BASE, changes, "d", ENV, False).mode == "incrementale"


def test_input_wins_over_test_support_file():
    changes = [Change("tests/conftest.py", False), Change("uv.lock", False)]
    assert chiusura.choose(BASE, changes, "d", ENV, False).reason == (
        "cambiato un ingresso della riconciliazione: uv.lock"
    )


def test_only_tests_and_docs_give_incremental():
    changes = [Change("tests/test_b.py", False), Change("tests/test_c.py", True), Change("docs/a.md", False)]
    c = chiusura.choose(BASE, changes, "d", ENV, False)
    assert (c.mode, c.reason, c.base) == ("incrementale", "nessun ingresso della riconciliazione cambiato", BASE)
    assert (c.tests, c.dropped) == (("tests/test_b.py",), ("tests/test_b.py", "tests/test_c.py"))


def test_deleted_test_file_is_dropped_not_run():
    c = chiusura.choose(BASE, [Change("tests/test_a.py", True)], "d", ENV, False)
    assert (c.mode, c.tests, c.dropped) == ("incrementale", (), ("tests/test_a.py",))


def test_test_file_in_a_subfolder_is_a_test_file():
    assert chiusura.is_test_file("tests/sub/test_x.py")
    assert not any(
        map(chiusura.is_test_file, ["tests/sub/x.py", "tests/test_x.txt", "src/test_x.py", "tests/conftest.py"])
    )


def test_changes_since_sees_modified_staged_and_deleted_files(repo):
    root, sha = repo
    write(root, "src/m.py", "x = 2\n")
    write(root, "docs/new.md", "n\n")
    git(root, "add", "docs/new.md")
    (root / "tests" / "test_a.py").unlink()
    assert chiusura.changes_since(sha, root) == [
        Change("docs/new.md", False),
        Change("src/m.py", False),
        Change("tests/test_a.py", True),
    ]


def test_no_changes_is_an_empty_list(repo):
    root, sha = repo
    assert chiusura.changes_since(sha, root) == []


def test_untracked_source_file_is_a_change(repo):
    root, sha = repo
    write(root, "src/nuovo.py", "y = 1\n")
    changes = chiusura.changes_since(sha, root)
    assert changes == [Change("src/nuovo.py", False)]
    record = chiusura.Record(sha, "t", "d", ENV, "r", {}, "t")
    assert chiusura.choose(record, changes, "d", ENV, False).reason == (
        "cambiato un ingresso della riconciliazione: src/nuovo.py"
    )


def test_rename_out_of_src_is_two_changes(repo):
    root, sha = repo
    git(root, "mv", "src/m.py", "tests/m.py")
    assert chiusura.changes_since(sha, root) == [Change("src/m.py", True), Change("tests/m.py", False)]


def test_changes_since_unknown_commit_is_none(repo):
    root, _ = repo
    assert chiusura.changes_since("0123456789abcdef" * 2 + "01234567", root) is None


def test_head_is_the_full_sha(repo):
    root, sha = repo
    assert chiusura.head(root) == sha
    assert len(sha) == 40


def test_clean_tree(repo):
    root, _ = repo
    assert chiusura.clean_tree(root)
    write(root, "docs/x.md", "y\n")
    assert not chiusura.clean_tree(root)
    git(root, "checkout", "docs/x.md")
    assert chiusura.clean_tree(root)
    write(root, "docs/new.md", "n\n")
    assert not chiusura.clean_tree(root)


def test_dataset_fingerprint_sees_manifest_and_files(tmp_path):
    dataset = tmp_path / "eurusd"
    assert chiusura.dataset_fingerprint(dataset) is None
    write(tmp_path, "eurusd/a.parquet", "aaa")
    assert chiusura.dataset_fingerprint(dataset) is None
    write(tmp_path, "eurusd/manifest.json", "{}")
    first = chiusura.dataset_fingerprint(dataset)
    assert first == chiusura.dataset_fingerprint(dataset)
    seen = {first}
    write(tmp_path, "eurusd/manifest.json", '{"a": 1}')
    seen.add(chiusura.dataset_fingerprint(dataset))
    write(tmp_path, "eurusd/a.parquet", "aaaa")
    seen.add(chiusura.dataset_fingerprint(dataset))
    stat = (dataset / "a.parquet").stat()
    os.utime(dataset / "a.parquet", ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    seen.add(chiusura.dataset_fingerprint(dataset))
    write(tmp_path, "eurusd/sub/b.parquet", "b")
    seen.add(chiusura.dataset_fingerprint(dataset))
    assert len(seen) == 5


def test_environment_has_python_and_the_libraries():
    env = chiusura.environment()
    assert env["python"] == sys.version
    assert "numpy" in env
    assert all(isinstance(v, str) for v in env.values())


def test_record_round_trip(tmp_path):
    path = tmp_path / "sub" / "ultima_completa.json"
    chiusura.write_record(path, BASE)
    assert chiusura.read_record(path) == BASE
    assert json.loads(path.read_text(encoding="utf-8"))["format"] == chiusura.RECORD_FORMAT


def test_unreadable_record_is_none(tmp_path):
    path = tmp_path / "r.json"
    assert chiusura.read_record(path) is None
    chiusura.write_record(path, BASE)
    good = json.loads(path.read_text(encoding="utf-8"))
    for text in (
        "{rotto",
        json.dumps({**good, "format": chiusura.RECORD_FORMAT + 1}),
        json.dumps({k: v for k, v in good.items() if k != "trained"}),
        json.dumps({k: v for k, v in good.items() if k != "cache"}),
        json.dumps({"format": 1}),
        "[]",
        json.dumps({**good, "environment": []}),
    ):
        path.write_text(text, encoding="utf-8")
        assert chiusura.read_record(path) is None, text


def register(
    root: Path, out: Path, tmp_path: Path, capsys, commit: str | None = None, with_coverage=True, cache="vuota"
) -> str:
    """Lancia `registra`; senza `commit` passa quello di HEAD, come farebbe `scegli` a working tree pulito.

    `cache` è la fotografia da passare: "vuota" ne scrive una senza voci, `None` non scrive nessun file.
    """
    coverage = tmp_path / "cov.coverage"
    if with_coverage:
        coverage.write_text("dati di copertura", encoding="utf-8")
    snapshot = tmp_path / "cache.json"
    if cache is not None:
        snapshot.write_text(json.dumps({"taken_ns": 1, "files": {} if cache == "vuota" else cache}), encoding="utf-8")
    capsys.readouterr()
    args = [
        "--root",
        str(root),
        "--out",
        str(out),
        "registra",
        "--commit",
        git(root, "rev-parse", "HEAD") if commit is None else commit,
        "--reconcile",
        "21/21 fasi OK",
        "--coverage",
        str(coverage),
        "--cache",
        str(snapshot),
    ]
    assert chiusura.main(args) == 0
    return capsys.readouterr().out.strip()


def test_dirty_tree_is_not_recorded(repo, tmp_path, capsys):
    root, _ = repo
    add_dataset(root)
    write(root, "docs/x.md", "modificato\n")
    out = tmp_path / "out"
    assert register(root, out, tmp_path, capsys) == "esito non registrato: modifiche non salvate"
    assert not out.exists()


def test_empty_commit_is_not_recorded(repo, tmp_path, capsys):
    """`scegli` dà `commit` null con working tree sporco: il `.ps1` passa una stringa vuota."""
    root, _ = repo
    add_dataset(root)
    out = tmp_path / "out"
    assert register(root, out, tmp_path, capsys, commit="") == "esito non registrato: modifiche non salvate"
    assert not out.exists()


def test_head_moved_during_the_verification_is_not_recorded(repo, tmp_path, capsys):
    root, sha = repo
    add_dataset(root)
    out = tmp_path / "out"
    write(root, "docs/x.md", "committato mentre la verifica gira\n")
    git(root, "commit", "-q", "-am", "durante")
    assert git(root, "rev-parse", "HEAD") != sha
    assert (
        register(root, out, tmp_path, capsys, commit=sha) == "esito non registrato: HEAD è cambiato durante la verifica"
    )
    assert not out.exists()


def test_missing_coverage_data_is_not_recorded(repo, tmp_path, capsys):
    root, _ = repo
    add_dataset(root)
    out = tmp_path / "out"
    assert (
        register(root, out, tmp_path, capsys, with_coverage=False) == "esito non registrato: dati di copertura assenti"
    )
    assert not out.exists()


def test_clean_tree_without_dataset_is_not_recorded(repo, tmp_path, capsys):
    root, _ = repo
    out = tmp_path / "out"
    assert register(root, out, tmp_path, capsys) == "esito non registrato: dataset senza manifest"
    assert not out.exists()


def test_clean_tree_is_recorded(repo, tmp_path, capsys):
    root, sha = repo
    dataset = add_dataset(root)
    out = tmp_path / "out"
    commit = scegli(root, out, capsys)["commit"]
    assert register(root, out, tmp_path, capsys, commit=commit) == "esito registrato per le verifiche successive"
    record = chiusura.read_record(out / "ultima_completa.json")
    assert record.commit == sha
    assert record.dataset == chiusura.dataset_fingerprint(dataset)
    assert record.environment == chiusura.environment()
    assert record.reconcile == "21/21 fasi OK"
    assert len(record.finished) == len("2026-01-02T03:04:05")
    assert (out / "base.coverage").read_text(encoding="utf-8") == "dati di copertura"


def test_missing_cache_snapshot_is_not_recorded(repo, tmp_path, capsys):
    root, _ = repo
    add_dataset(root)
    out = tmp_path / "out"
    assert register(root, out, tmp_path, capsys, cache=None) == "esito non registrato: fotografia della cache assente"
    assert not out.exists()


def test_record_keeps_the_cache_snapshot(repo, tmp_path, capsys):
    root, _ = repo
    add_dataset(root)
    out = tmp_path / "out"
    snapshot = {"mlp-k.pkl": {"sha256": "c", "mtime_ns": 20}}
    register(root, out, tmp_path, capsys, cache=snapshot)
    assert chiusura.read_record(out / "ultima_completa.json").cache == {"mlp-k.pkl": CacheFile("c", 20)}


def scegli(root: Path, out: Path, capsys, *extra: str) -> dict:
    capsys.readouterr()
    assert chiusura.main(["--root", str(root), "--out", str(out), "scegli", *extra]) == 0
    return json.loads(capsys.readouterr().out)


def test_scegli_prints_the_choice_as_json(repo, tmp_path, capsys):
    root, sha = repo
    add_dataset(root)
    out = tmp_path / "out"
    first = scegli(root, out, capsys)
    assert first == {
        "mode": "completa",
        "reason": "nessuna verifica completa registrata",
        "commit": sha,
        "base_commit": None,
        "base_finished": None,
        "reconcile": None,
        "tests": [],
        "dropped": [],
        "cache_on": False,
        "retrain": True,
        "retrain_reason": "nessuna verifica completa registrata",
        "trained": None,
        "workers": chiusura.pytest_workers(),
    }
    register(root, out, tmp_path, capsys)
    write(root, "docs/x.md", "modificato\n")
    write(root, "tests/test_b.py", "y = 1\n")
    (root / "tests" / "test_a.py").unlink()
    second = scegli(root, out, capsys)
    record = chiusura.read_record(out / "ultima_completa.json")
    assert second == {
        "mode": "incrementale",
        "reason": "nessun ingresso della riconciliazione cambiato",
        "commit": None,
        "base_commit": sha,
        "base_finished": record.finished,
        "reconcile": "21/21 fasi OK",
        "tests": ["tests/test_b.py"],
        "dropped": ["tests/test_a.py", "tests/test_b.py"],
        "cache_on": True,
        "retrain": False,
        "retrain_reason": None,
        "trained": None,
        "workers": chiusura.pytest_workers(),
    }
    write(root, "src/m.py", "x = 3\n")
    third = scegli(root, out, capsys)
    assert (third["mode"], third["reason"]) == ("completa", "cambiato un ingresso della riconciliazione: src/m.py")


def test_scegli_completa_option_forces_full(repo, tmp_path, capsys):
    root, _ = repo
    add_dataset(root)
    out = tmp_path / "out"
    register(root, out, tmp_path, capsys)
    result = scegli(root, out, capsys, "--completa")
    assert (result["mode"], result["reason"]) == ("completa", "verifica completa richiesta con -Completa")
    assert (result["retrain"], result["retrain_reason"]) == (True, "richiesto con -Completa")


def test_scegli_with_a_commit_missing_from_the_repository_is_full(repo, tmp_path, capsys):
    root, sha = repo
    add_dataset(root)
    out = tmp_path / "out"
    register(root, out, tmp_path, capsys)
    record = chiusura.read_record(out / "ultima_completa.json")
    unknown = "0123456789abcdef" * 2 + "01234567"
    chiusura.write_record(out / "ultima_completa.json", dataclasses.replace(record, commit=unknown))
    result = scegli(root, out, capsys)
    assert result["reason"] == f"il commit {unknown[:7]} della verifica registrata non esiste nel repository"


def test_scegli_without_the_recorded_coverage_is_full(repo, tmp_path, capsys):
    root, _ = repo
    add_dataset(root)
    out = tmp_path / "out"
    register(root, out, tmp_path, capsys)
    (out / "base.coverage").unlink()
    result = scegli(root, out, capsys)
    assert (result["mode"], result["reason"], result["base_commit"]) == (
        "completa",
        "nessuna verifica completa registrata",
        None,
    )


def test_project_paths_are_reconcile_inputs_or_outputs():
    """D4: ogni percorso di `forex_prediction.paths` è un ingresso di reconcile, il dataset o un'uscita."""

    def under(rel: str, prefix: str) -> bool:
        return rel == prefix or rel.startswith(prefix + "/")

    constants = {
        name: value
        for name, value in vars(paths).items()
        if isinstance(value, Path) and value != paths.PROJECT_ROOT and paths.PROJECT_ROOT in value.parents
    }
    assert constants, "nessuna costante di percorso trovata"
    for name, value in constants.items():
        rel = value.relative_to(paths.PROJECT_ROOT).as_posix()
        known = (
            chiusura.reconcile_input(rel)
            or chiusura.reconcile_input(rel + "/")
            or under(rel, "data/eurusd")
            or under(rel, "artifacts")
            or under(rel, "data/cache")
        )
        assert known, f"{name} = {rel}: né ingresso di reconcile né dataset né uscita (D4)"


# Archi sintetici (non della specifica): ogni contesto ne porta di propri.
SRC = str(Path(__file__).resolve().parent / "synthetic_m.py")
A_ARCS = [(1, 2), (2, 3)]
B_ARCS = [(1, 2), (2, 4)]
IMPORT_ARCS = [(-1, 1), (1, 5)]
RECONCILE_ARCS = [(1, 6)]


def make_coverage(base: Path, contexts: dict[str, list[tuple[int, int]]]) -> Path:
    """Scrive dati di copertura sintetici: un contesto dinamico per voce, gli archi su `SRC`."""
    data = CoverageData(basename=str(base))
    for context, arcs in contexts.items():
        data.set_context(context)
        data.add_arcs({SRC: arcs})
    data.write()
    return base


def read_arcs(base: Path) -> set[tuple[int, int]]:
    data = CoverageData(basename=str(base))
    data.read()
    return set(data.arcs(SRC) or [])


def three_contexts(tmp_path: Path) -> Path:
    return make_coverage(
        tmp_path / "base", {"tests/test_a.py::t|run": A_ARCS, "tests/test_b.py::t|run": B_ARCS, "": IMPORT_ARCS}
    )


def test_filter_drops_contexts_of_dropped_files(tmp_path):
    chiusura.filter_coverage(three_contexts(tmp_path), tmp_path / "out", ["tests/test_a.py"])
    assert read_arcs(tmp_path / "out") == set(B_ARCS) | set(IMPORT_ARCS)


def test_filter_drops_every_listed_file(tmp_path):
    chiusura.filter_coverage(three_contexts(tmp_path), tmp_path / "out", ["tests/test_a.py", "tests/test_b.py"])
    assert read_arcs(tmp_path / "out") == set(IMPORT_ARCS)


def test_filter_keeps_everything_without_dropped_files(tmp_path):
    chiusura.filter_coverage(three_contexts(tmp_path), tmp_path / "out", [])
    assert read_arcs(tmp_path / "out") == set(A_ARCS) | set(B_ARCS) | set(IMPORT_ARCS)


def test_filter_keeps_non_test_contexts(tmp_path):
    base = make_coverage(
        tmp_path / "base", {"tests/test_a.py::t|run": A_ARCS, "reconcile": RECONCILE_ARCS, "": IMPORT_ARCS}
    )
    chiusura.filter_coverage(base, tmp_path / "out", ["tests/test_a.py"])
    assert read_arcs(tmp_path / "out") == set(RECONCILE_ARCS) | set(IMPORT_ARCS)


def test_filter_matches_the_whole_file_name_and_escapes_it(tmp_path):
    # `test_a.py` non è `test_ab.py` e il punto non è un carattere qualunque.
    base = make_coverage(
        tmp_path / "base",
        {"tests/test_ab.py::t|run": A_ARCS, "tests/test_aXpy::t|run": B_ARCS, "tests/test_a.py::t|run": [(7, 8)]},
    )
    chiusura.filter_coverage(base, tmp_path / "out", ["tests/test_a.py"])
    assert read_arcs(tmp_path / "out") == set(A_ARCS) | set(B_ARCS)


def test_filter_replaces_an_existing_output(tmp_path):
    out = make_coverage(tmp_path / "out", {"vecchio": [(9, 10)]})
    chiusura.filter_coverage(three_contexts(tmp_path), out, ["tests/test_a.py"])
    assert read_arcs(out) == set(B_ARCS) | set(IMPORT_ARCS)


def test_copertura_subcommand_writes_the_filtered_file(tmp_path):
    base = three_contexts(tmp_path)
    out = tmp_path / "out"
    unrelated = tmp_path / "other"
    args = ["--root", str(tmp_path), "--out", str(unrelated), "copertura", "--base", str(base), "--out", str(out)]
    assert chiusura.main([*args, "--drop", "tests/test_a.py", "--drop", "tests/test_b.py"]) == 0
    assert read_arcs(out) == set(IMPORT_ARCS)
    assert not unrelated.exists()


def test_filter_keeps_a_file_left_without_arcs(tmp_path):
    other = str(tmp_path / "synthetic_b.py")
    base = three_contexts(tmp_path)
    data = CoverageData(basename=str(base))
    data.read()
    data.set_context("tests/test_a.py::t|run")
    data.add_arcs({other: [(1, 2)]})
    data.write()
    chiusura.filter_coverage(base, tmp_path / "out", ["tests/test_a.py"])
    kept = CoverageData(basename=str(tmp_path / "out"))
    kept.read()
    assert set(kept.measured_files()) == {SRC, other}
    assert kept.arcs(other) == []


def test_filter_refuses_a_missing_base_without_creating_files(tmp_path):
    with pytest.raises(ValueError, match="assenti"):
        chiusura.filter_coverage(tmp_path / "manca", tmp_path / "out", [])
    assert list(tmp_path.iterdir()) == []


def test_filter_refuses_line_only_data(tmp_path):
    data = CoverageData(basename=str(tmp_path / "base"))
    data.add_lines({SRC: [1, 2, 3]})
    data.write()
    with pytest.raises(ValueError, match="senza archi"):
        chiusura.filter_coverage(tmp_path / "base", tmp_path / "out", [])
    assert not (tmp_path / "out").exists()


def test_copertura_subcommand_reports_a_missing_base_on_stderr(tmp_path, capsys):
    args = ["copertura", "--base", str(tmp_path / "manca"), "--out", str(tmp_path / "out")]
    assert chiusura.main(args) == 1
    assert "assenti" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_filter_keeps_the_files_when_every_context_is_dropped(tmp_path):
    # Dati sintetici: l'unico contesto con archi è quello tolto, quindi nessun file conserva archi.
    base = make_coverage(tmp_path / "base", {"tests/test_a.py::t|run": A_ARCS})
    chiusura.filter_coverage(base, tmp_path / "out", ["tests/test_a.py"])
    kept = CoverageData(basename=str(tmp_path / "out"))
    kept.read()
    assert kept.has_arcs()
    assert set(kept.measured_files()) == {SRC}
    assert kept.arcs(SRC) == []


def test_fresh_entries_and_no_later_write_have_no_problems():
    assert chiusura.cache_problems(10, FRESH, dict(FRESH), FAMILIES) == []


def test_old_entry_is_a_problem():
    after = {**FRESH, "mlp-k.pkl": CacheFile("c", 5)}
    assert chiusura.cache_problems(10, after, dict(after), FAMILIES) == [
        "l'addestramento non ha scritto la voce di mlp"
    ]


def test_missing_family_is_a_problem():
    after = {name: entry for name, entry in FRESH.items() if name != "boosting-k.pkl"}
    assert chiusura.cache_problems(10, after, dict(after), FAMILIES) == [
        "l'addestramento non ha scritto la voce di boosting"
    ]


def test_entry_of_another_family_does_not_count_for_a_family():
    """Il nome si lega alla famiglia con il prefisso `<famiglia>-`."""
    after = {"logistic-k.pkl": CacheFile("a", 20), "logisticx.pkl": CacheFile("b", 20)}
    assert chiusura.cache_problems(10, after, dict(after), ("logistic", "logis")) == [
        "l'addestramento non ha scritto la voce di logis"
    ]


def test_later_write_is_a_problem():
    later = {**FRESH, "mlp-k.pkl": CacheFile("altro", 30)}
    assert chiusura.cache_problems(10, FRESH, later, FAMILIES) == ["voce scritta durante la verifica: mlp-k.pkl"]


def test_later_new_file_is_a_problem():
    later = {**FRESH, "mlp-nuova.pkl": CacheFile("d", 30)}
    assert chiusura.cache_problems(10, FRESH, later, FAMILIES) == ["voce scritta durante la verifica: mlp-nuova.pkl"]


def test_later_removed_file_is_a_problem():
    later = {name: entry for name, entry in FRESH.items() if name != "mlp-k.pkl"}
    assert chiusura.cache_problems(10, FRESH, later, FAMILIES) == ["voce tolta durante la verifica: mlp-k.pkl"]


def test_no_families_ignores_missing_entries():
    assert chiusura.cache_problems(10, {}, {}, ()) == []


def test_cache_snapshot_reads_hash_and_mtime(tmp_path):
    cache = tmp_path / "cache"
    write(cache, "mlp-k.pkl", "abc")
    write(cache, "mlp-k.pkl.tmp", "scartato")
    write(cache, "note.txt", "scartato")
    snapshot = chiusura.cache_snapshot(cache)
    assert list(snapshot) == ["mlp-k.pkl"]
    assert snapshot["mlp-k.pkl"] == CacheFile(
        hashlib.sha256(b"abc").hexdigest(), (cache / "mlp-k.pkl").stat().st_mtime_ns
    )
    assert chiusura.cache_snapshot(tmp_path / "manca") == {}


def test_incremental_turns_the_cache_on_only_with_the_recorded_snapshot():
    same = dict(BASE.cache)
    assert chiusura.choose(BASE, [], "d", ENV, False, same).cache_on
    assert not chiusura.choose(BASE, [], "d", ENV, False, {"logistic-k.pkl": CacheFile("a", 21)}).cache_on
    assert not chiusura.choose(BASE, [], "d", ENV, False, {}).cache_on
    assert not chiusura.choose(BASE, [], "d", ENV, False).cache_on
    assert not chiusura.choose(BASE, [], "d", ENV, True, same).cache_on
    assert not chiusura.choose(None, [], "d", ENV, False, same).cache_on


def test_record_format_1_is_unreadable(tmp_path):
    path = tmp_path / "r.json"
    chiusura.write_record(path, BASE)
    old = json.loads(path.read_text(encoding="utf-8"))
    del old["cache"]
    path.write_text(json.dumps({**old, "format": 1}), encoding="utf-8")
    assert chiusura.read_record(path) is None


def test_record_round_trip_keeps_the_cache(tmp_path):
    path = tmp_path / "r.json"
    chiusura.write_record(path, BASE)
    assert json.loads(path.read_text(encoding="utf-8"))["cache"] == {"logistic-k.pkl": {"sha256": "a", "mtime_ns": 20}}
    assert chiusura.read_record(path).cache == BASE.cache


def write_snapshot_file(path: Path, taken_ns: int, files: dict[str, CacheFile]) -> Path:
    path.write_text(
        json.dumps({"taken_ns": taken_ns, "files": {n: dataclasses.asdict(e) for n, e in files.items()}}),
        encoding="utf-8",
    )
    return path


def control(tmp_path: Path, trained: dict, finished: dict, *extra: str) -> int:
    args = [
        "--out",
        str(tmp_path / "out"),
        "cache-controllo",
        "--inizio",
        str(write_snapshot_file(tmp_path / "inizio.json", 10, {})),
        "--dopo-train",
        str(write_snapshot_file(tmp_path / "train.json", 25, trained)),
        "--fine",
        str(write_snapshot_file(tmp_path / "fine.json", 30, finished)),
        *extra,
    ]
    return chiusura.main(args)


def test_cache_controllo_exits_1_with_a_problem(tmp_path, capsys):
    later = {**FRESH, "mlp-k.pkl": CacheFile("altro", 30)}
    assert control(tmp_path, FRESH, later) == 1
    assert capsys.readouterr().out.splitlines() == ["voce scritta durante la verifica: mlp-k.pkl"]


def test_cache_controllo_exits_0_without_problems(tmp_path, capsys):
    assert control(tmp_path, FRESH, dict(FRESH)) == 0
    assert capsys.readouterr().out == ""


def test_cache_controllo_checks_the_families_of_the_training_cache(tmp_path, capsys):
    assert control(tmp_path, {}, {}) == 1
    assert capsys.readouterr().out.splitlines() == [
        f"l'addestramento non ha scritto la voce di {family}" for family in sorted(FAMILIES)
    ]


def test_cache_controllo_without_families_ignores_missing_entries(tmp_path, capsys):
    assert control(tmp_path, {}, {}, "--senza-famiglie") == 0
    assert capsys.readouterr().out == ""


def test_cache_controllo_without_families_still_sees_later_writes(tmp_path, capsys):
    assert control(tmp_path, {}, {"mlp-k.pkl": CacheFile("d", 30)}, "--senza-famiglie") == 1
    assert capsys.readouterr().out.splitlines() == ["voce scritta durante la verifica: mlp-k.pkl"]


def test_cache_controllo_reports_an_unreadable_snapshot_on_stderr(tmp_path, capsys):
    args = ["cache-controllo", "--inizio", str(tmp_path / "manca.json")]
    args += ["--dopo-train", str(tmp_path / "a.json"), "--fine", str(tmp_path / "b.json")]
    assert chiusura.main(args) == 1
    assert "fotografia della cache assente o illeggibile" in capsys.readouterr().err


def test_cache_stato_writes_the_instant_and_the_entries(tmp_path):
    cache = tmp_path / "cache"
    write(cache, "mlp-k.pkl", "abc")
    target = tmp_path / "sub" / "stato.json"
    before = time.time_ns()
    assert chiusura.main(["cache-stato", str(target), "--cache-dir", str(cache)]) == 0
    data = json.loads(target.read_text(encoding="utf-8"))
    assert before <= data["taken_ns"] <= time.time_ns()
    assert data["files"] == {"mlp-k.pkl": dataclasses.asdict(chiusura.cache_snapshot(cache)["mlp-k.pkl"])}


def test_cache_stato_defaults_to_the_cache_under_the_root(tmp_path):
    write(tmp_path / "data" / "cache", "mlp-k.pkl", "abc")
    target = tmp_path / "stato.json"
    assert chiusura.main(["--root", str(tmp_path), "cache-stato", str(target)]) == 0
    assert list(json.loads(target.read_text(encoding="utf-8"))["files"]) == ["mlp-k.pkl"]


def test_scegli_turns_the_cache_on_only_when_it_is_the_recorded_one(repo, tmp_path, capsys):
    root, _ = repo
    add_dataset(root)
    out = tmp_path / "out"
    write(root, "data/cache/mlp-k.pkl", "abc")
    stato = tmp_path / "stato.json"
    assert chiusura.main(["--root", str(root), "cache-stato", str(stato)]) == 0
    register(root, out, tmp_path, capsys, cache=json.loads(stato.read_text(encoding="utf-8"))["files"])
    assert scegli(root, out, capsys)["cache_on"] is True
    write(root, "data/cache/mlp-k.pkl", "cambiata")
    assert scegli(root, out, capsys)["cache_on"] is False


# Riaddestrare o riusare i modelli registrati (ADR 0028, decisione 4).
TRAINING_FILE = "src/forex_prediction/boosting.py"


def reason(record=BASE, since_record=(), since_main=(), dataset="d", env=ENV, force=False, cache=BASE.cache):
    changes = [None if c is None else [Change(path, False) for path in c] for c in (since_record, since_main)]
    return chiusura.retrain_reason(record, *changes, dataset, env, force, cache)


def test_unchanged_training_reuses_the_recorded_models():
    assert reason() is None
    others = ["docs/a.md", "src/forex_prediction/predictive_comparisons.py", "tests/test_a.py", "uv.lock"]
    assert reason(since_record=others, since_main=others) is None


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"force": True}, "richiesto con -Completa"),
        ({"record": None}, "nessuna verifica completa registrata"),
        (
            {"since_record": None},
            f"il commit {BASE.commit[:7]} della verifica registrata non esiste nel repository",
        ),
        ({"since_main": None}, "il ramo main non esiste nel repository"),
        ({"dataset": "altro"}, "il dataset è cambiato"),
        ({"env": {**ENV, "numpy": "0"}}, "Python o le librerie sono cambiati"),
        (
            {"cache": {"logistic-k.pkl": CacheFile("a", 21)}},
            "la cache non è quella della verifica registrata",
        ),
        (
            {"since_record": ["docs/a.md", TRAINING_FILE]},
            f"ingresso dell'addestramento cambiato dalla verifica registrata: {TRAINING_FILE}",
        ),
        (
            {"since_main": [TRAINING_FILE]},
            f"ingresso dell'addestramento cambiato rispetto a main: {TRAINING_FILE}",
        ),
        (
            {"since_record": ["config/predictive_models.json"]},
            "ingresso dell'addestramento cambiato dalla verifica registrata: config/predictive_models.json",
        ),
        (
            {"since_main": ["src/forex_prediction/reconcile/pipeline.py"]},
            "ingresso dell'addestramento cambiato rispetto a main: src/forex_prediction/reconcile/pipeline.py",
        ),
    ],
)
def test_changed_training_input_retrains(changes, expected):
    assert reason(**changes) == expected


def test_training_files_are_the_closures_of_the_families_and_the_cache():
    files = chiusura.training_files()
    names = ("boosting", "mlp", "logistic", "windows", "predictive_test", "economic_test", "training_cache")
    assert {f"src/forex_prediction/{name}.py" for name in names} <= files
    assert "src/forex_prediction/predictive_comparisons.py" not in files
    assert all((ROOT / name).is_file() for name in files)
    assert all((ROOT / name).exists() for name in chiusura.TRAINING_INPUTS)


def test_changes_from_main_start_where_the_branch_leaves_it(repo):
    root, _ = repo
    git(root, "switch", "-q", "-c", "ramo")
    write(root, "src/m.py", "x = 2\n")
    git(root, "commit", "-q", "-am", "ramo")
    git(root, "switch", "-q", "main")
    write(root, "docs/x.md", "main va avanti\n")
    git(root, "commit", "-q", "-am", "main")
    git(root, "switch", "-q", "ramo")
    assert chiusura.changes_from_main(root) == [Change("src/m.py", False)]
    git(root, "branch", "-q", "-D", "main")
    assert chiusura.changes_from_main(root) is None


def test_scegli_reuses_the_models_until_a_training_input_changes(repo, tmp_path, capsys):
    root, sha = repo
    add_dataset(root)
    out = tmp_path / "out"
    register(root, out, tmp_path, capsys)
    write(root, "src/m.py", "x = 3\n")
    result = scegli(root, out, capsys)
    assert (result["mode"], result["retrain"], result["retrain_reason"]) == ("completa", False, None)
    assert result["trained"].startswith(f"{sha[:7]} del ")
    write(root, TRAINING_FILE, "x = 1\n")
    result = scegli(root, out, capsys)
    assert (result["retrain"], result["trained"]) == (True, None)
    assert result["retrain_reason"].endswith(f"dalla verifica registrata: {TRAINING_FILE}")


@pytest.mark.parametrize(("logical", "expected"), [(16, 7), (4, 1), (2, 1), (None, 1)])
def test_pytest_leaves_a_core_to_reconcile(monkeypatch, logical, expected):
    monkeypatch.setattr(chiusura.os, "cpu_count", lambda: logical)
    assert chiusura.pytest_workers() == expected


def test_reused_models_must_be_the_recorded_ones():
    assert chiusura.reused_cache_problems(FRESH, dict(FRESH), FAMILIES) == []
    hint = "gli ingressi dell'addestramento sono cambiati: rilancia con -Completa"
    later = {**FRESH, "mlp-k.pkl": CacheFile("c", 30)}
    assert chiusura.reused_cache_problems(FRESH, later, FAMILIES) == [
        "voce scritta rispetto alla verifica registrata: mlp-k.pkl",
        hint,
    ]
    without = {name: entry for name, entry in FRESH.items() if name != "mlp-k.pkl"}
    assert chiusura.reused_cache_problems(FRESH, without, FAMILIES) == [
        "voce tolta rispetto alla verifica registrata: mlp-k.pkl",
        hint,
    ]
    assert chiusura.reused_cache_problems(without, dict(without), FAMILIES) == [
        "la verifica registrata non ha una voce di mlp"
    ]


def test_cache_controllo_compares_reused_models_with_the_record(tmp_path, capsys):
    record = tmp_path / "out" / "ultima_completa.json"
    assert control(tmp_path, FRESH, dict(FRESH), "--registrata") == 1
    assert "esito registrato assente o illeggibile" in capsys.readouterr().err
    chiusura.write_record(record, dataclasses.replace(BASE, cache=FRESH))
    # Le voci hanno un istante precedente all'inizio (10): con --registrata non serve che siano nuove.
    old = {name: dataclasses.replace(entry, mtime_ns=5) for name, entry in FRESH.items()}
    assert control(tmp_path, old, dict(old), "--registrata") == 1
    assert capsys.readouterr().out.startswith("voce scritta rispetto alla verifica registrata: boosting-k.pkl")
    chiusura.write_record(record, dataclasses.replace(BASE, cache=old))
    assert control(tmp_path, old, dict(old), "--registrata") == 0
    assert control(tmp_path, old, dict(old)) == 1


# Gruppi dei test per pytest-xdist (tests/conftest.py).
def test_tests_with_their_own_group_exist():
    for nodeid in conftest.OWN_GROUPS:
        path, name = nodeid.split("::")
        assert f"def {name}(" in (ROOT / path).read_text(encoding="utf-8"), nodeid
    for path in (*conftest.PERIOD_FILES, *conftest.SHORT_FILES, *conftest.LONG_FILES):
        assert (ROOT / path).is_file(), path


def test_distribution_groups():
    group = conftest.distribution_group
    own, name = next(iter(conftest.OWN_GROUPS.items()))
    assert group(own, True, True) == name
    assert group("tests/test_economic_test.py::test_x", True, True) == "periodi"
    assert group("tests/test_economic_test.py::test_x", False, False) == "tests/test_economic_test.py"
    assert (group("tests/test_a.py::t", True, True), group("tests/test_a.py::t", True, False)) == ("fasi", "dati")
    groups = ["tests/test_a.py", conftest.LONG_FILES[0], conftest.SHORT_FILES[0], "dati", "identità"]
    assert sorted(groups, key=conftest.group_order) == groups[::-1]


# Riepilogo (ADR 0023, decisione 8; ADR 0024, decisione 6). Log, tempi e codici sintetici, nella forma di quelli
# che il `.ps1` scrive in artifacts/chiusura.
FULL_CHOICE = {
    "mode": "completa",
    "reason": "cambiato un ingresso della riconciliazione: src/m.py",
    "commit": None,
    "base_commit": None,
    "base_finished": None,
    "reconcile": None,
    "tests": [],
    "dropped": [],
    "cache_on": False,
    "retrain": True,
    "retrain_reason": "richiesto con -Completa",
    "trained": None,
    "workers": 3,
}
REUSED = {"retrain": False, "retrain_reason": None, "trained": "abc1234 del 2026-01-01T00:00:00"}
INCREMENTAL_CHOICE = {
    "mode": "incrementale",
    "reason": "cambiati solo file che reconcile non legge",
    "commit": None,
    "base_commit": BASE.commit,
    "base_finished": "2026-01-02T03:04:05",
    "reconcile": "29/29 fasi OK; 487,9 s; codice di uscita 0",
    "tests": ["tests/test_a.py"],
    "dropped": ["tests/test_a.py"],
    "cache_on": True,
    "retrain": False,
    "retrain_reason": None,
    "trained": None,
    "workers": 3,
}


def run_facts(out: Path, **changes) -> dict:
    """Fatti di una corsa riuscita, come li scrive il `.ps1`; `changes` ne cambia alcuni."""
    facts = {
        "commit": "abcdef0",
        "dirty": False,
        "train_seconds": 61.04,
        "train_code": 0,
        "total_seconds": 1400.0,
        "pytest_seconds": 467.84,
        "pytest_code": 0,
        "slow_seconds": None,
        "slow_code": None,
        "reconcile_seconds": 1308.48,
        "reconcile_code": 0,
        "cache_code": 0,
        "coverage_code": 0,
        "coverage_log": str(out / "copertura.txt"),
        "combined": str(out / "completa.coverage"),
    }
    return facts | changes


def write_logs(out: Path) -> None:
    write(out, "pytest.txt", "....\n12 passed in 3.21s\n\n")
    write(out, "pytest_lenti.txt", "2 passed in 9.00s\n")
    write(out, "reconcile.txt", "cache rinnovata: mlp addestrato e salvato\nS0 OK  uno\nS1 OK  due\nS2 FAIL tre\n")
    write(out, "copertura.txt", "Diff Coverage\nsrc/m.py (50%): Missing lines 3-4\nCoverage: 50%\n")


def test_decimal_writes_seconds_like_powershell_in_italian():
    assert [chiusura._decimal(s) for s in (1308.48, 467.84, 0.04)] == ["1.308,5", "467,8", "0,0"]


def test_full_summary_follows_the_adr_format(tmp_path):
    write_logs(tmp_path)
    lines = chiusura.summary(FULL_CHOICE, run_facts(tmp_path, dirty=True), tmp_path, "esito non registrato: x")
    assert lines == [
        "Verifica completa su abcdef0 (con modifiche non salvate): "
        "cambiato un ingresso della riconciliazione: src/m.py",
        "modalità della cache: modelli riaddestrati da zero (richiesto con -Completa), poi cache accesa",
        "uv run python -m forex_prediction.reconcile train: 61,0 s; codice di uscita 0",
        "uv run pytest -n 3: 12 passed in 3.21s; 467,8 s; codice di uscita 0",
        "uv run forex-issue2 reconcile: 2/3 fasi OK; 1.308,5 s; codice di uscita 0",
        "cache: voci addestrate in questa corsa, lette da reconcile e pytest senza scritture",
        "copertura dei rami sulle righe cambiate rispetto a main: Coverage: 50%; codice di uscita 0",
        "src/m.py (50%): Missing lines 3-4",
        "durata totale: 1.400,0 s",
        "esito non registrato: x",
    ]


def test_incremental_summary_follows_the_adr_format(tmp_path):
    write_logs(tmp_path)
    facts = run_facts(tmp_path, slow_seconds=9.04, slow_code=0, reconcile_seconds=None, reconcile_code=None)
    lines = chiusura.summary(INCREMENTAL_CHOICE, facts, tmp_path, "esito non registrato: y")
    assert lines[:5] == [
        "Verifica incrementale su abcdef0 rispetto a 0123456 (verifica completa del 2026-01-02T03:04:05): "
        "cambiati solo file che reconcile non legge",
        "modalità della cache: cache accesa",
        'uv run pytest -n 3 -m "not slow": 12 passed in 3.21s; 467,8 s; codice di uscita 0',
        "uv run pytest -m slow tests/test_a.py: 2 passed in 9.00s; 9,0 s; codice di uscita 0",
        "uv run forex-issue2 reconcile: riusato dalla verifica completa su 0123456: "
        "29/29 fasi OK; 487,9 s; codice di uscita 0",
    ]
    assert lines[5] == "cache: pytest non ha scritto nella cache"
    assert lines[-2:] == ["durata totale: 1.400,0 s", "esito non registrato: y"]


def test_full_summary_with_reused_models_names_the_verification_that_trained_them(tmp_path):
    write_logs(tmp_path)
    facts = run_facts(tmp_path, train_seconds=None, train_code=None)
    lines = chiusura.summary(FULL_CHOICE | REUSED, facts, tmp_path, "x")
    assert lines[1] == (
        "modalità della cache: modelli della verifica su abc1234 del 2026-01-01T00:00:00, "
        "addestramento e suoi ingressi non cambiati"
    )
    assert lines[2].startswith("uv run pytest -n 3: ")
    assert lines[4] == "cache: voci della verifica registrata, lette da reconcile e pytest senza scritture"


def test_full_summary_stops_at_a_failed_training(tmp_path):
    write(tmp_path, "train.txt", "Traceback\nValueError: classe assente\n")
    missing = dict.fromkeys(("pytest_seconds", "pytest_code", "reconcile_seconds", "reconcile_code", "cache_code"))
    facts = run_facts(tmp_path, train_code=1, coverage_code=None, coverage_log=None, **missing)
    lines = chiusura.summary(FULL_CHOICE, facts, tmp_path, "x")
    assert lines[2:] == [
        "uv run python -m forex_prediction.reconcile train: 61,0 s; codice di uscita 1",
        "pytest, reconcile e copertura non lanciati: l'addestramento è fallito: ValueError: classe assente",
        "durata totale: 1.400,0 s",
        "x",
    ]
    assert chiusura.failed(True, facts)


def test_incremental_summary_without_slow_tests_and_with_the_cache_off(tmp_path):
    write_logs(tmp_path)
    choice = INCREMENTAL_CHOICE | {"tests": [], "cache_on": False}
    lines = chiusura.summary(choice, run_facts(tmp_path, reconcile_seconds=None), tmp_path, "z")
    assert lines[1] == "modalità della cache: FOREX_NO_CACHE=1"
    assert lines[3].startswith("uv run forex-issue2 reconcile: riusato")


def test_cache_lines_give_one_line_per_problem(tmp_path):
    write(tmp_path, "cache_controllo.txt", "voce scritta mlp-k.pkl\n\nmanca la voce di mlp\n")
    assert chiusura.cache_lines(FULL_CHOICE, tmp_path, 1) == [
        "cache: voce scritta mlp-k.pkl",
        "cache: manca la voce di mlp",
    ]


def test_cache_lines_give_the_last_line_of_an_unexpected_error(tmp_path):
    write(tmp_path, "cache_controllo.txt", "Traceback (most recent call last):\nKeyError: 'files'\n")
    assert chiusura.cache_lines(FULL_CHOICE, tmp_path, 2) == [
        "cache: chiusura.py cache-controllo esce con 2: KeyError: 'files'"
    ]
    (tmp_path / "cache_controllo.txt").unlink()
    log = tmp_path / "cache_controllo.txt"
    assert chiusura.cache_lines(INCREMENTAL_CHOICE, tmp_path, 1) == [
        f"cache: chiusura.py cache-controllo esce con 1: vedi {log}"
    ]


def test_coverage_line_without_a_coverage_line_is_the_last_line_of_the_log(tmp_path):
    write(tmp_path, "filtro.txt", "base senza archi\n")
    facts = run_facts(tmp_path, coverage_log=str(tmp_path / "filtro.txt"), coverage_code=1)
    assert chiusura.coverage_lines(tmp_path, facts) == [
        "copertura dei rami sulle righe cambiate rispetto a main: base senza archi; codice di uscita 1"
    ]
    write(tmp_path, "filtro.txt", "No lines with coverage information in this diff.\nfine\n")
    assert chiusura.coverage_lines(tmp_path, facts)[0].endswith(
        ": No lines with coverage information in this diff.; codice di uscita 1"
    )


@pytest.mark.parametrize(
    ("full", "changes", "expected"),
    [
        (True, {}, False),
        (True, {"reconcile_code": 1}, True),
        (True, {"cache_code": 1}, True),
        (True, {"train_code": 1}, True),
        (True, {"train_code": None}, False),  # modelli riusati: nessun addestramento
        (False, {"reconcile_code": None, "slow_code": 5}, False),  # nessun test lento nei file indicati
        (False, {"reconcile_code": None, "slow_code": 1}, True),
        (False, {"reconcile_code": None, "coverage_code": 1}, True),
        (False, {"reconcile_code": None, "pytest_code": 1}, True),
    ],
)
def test_failed(tmp_path, full, changes, expected):
    assert chiusura.failed(full, run_facts(tmp_path, **changes)) is expected


def riepilogo(root: Path, out: Path, choice: dict, facts: dict) -> tuple[int, list[str]]:
    write(out, "scelta.json", json.dumps(choice))
    write(out, "fatti.json", json.dumps(facts))
    code = chiusura.main(["--root", str(root), "--out", str(out), "riepilogo", "--fatti", str(out / "fatti.json")])
    return code, (out / "riepilogo.txt").read_text(encoding="utf-8").splitlines()


def test_riepilogo_of_a_full_verification_that_passed_records_it(repo, tmp_path):
    root, sha = repo
    add_dataset(root)
    out = tmp_path / "out"
    write_logs(out)
    write(out, "completa.coverage", "dati di copertura")
    write(out, "cache_pytest.json", json.dumps({"taken_ns": 1, "files": {}}))
    code, lines = riepilogo(root, out, FULL_CHOICE | {"commit": sha}, run_facts(out))
    assert code == 0
    assert lines[-1] == "esito registrato per le verifiche successive"
    assert chiusura.read_record(out / "ultima_completa.json").reconcile == "2/3 fasi OK; 1.308,5 s; codice di uscita 0"


@pytest.mark.parametrize(("changes", "same"), [({}, False), (REUSED, True)])
def test_record_names_the_verification_that_trained_the_models(repo, tmp_path, changes, same):
    """Con i modelli riusati il nome passa da un esito al successivo; con l'addestramento è questa verifica."""
    root, sha = repo
    add_dataset(root)
    out = tmp_path / "out"
    write_logs(out)
    write(out, "completa.coverage", "dati di copertura")
    write(out, "cache_pytest.json", json.dumps({"taken_ns": 1, "files": {}}))
    assert riepilogo(root, out, FULL_CHOICE | changes | {"commit": sha}, run_facts(out))[0] == 0
    record = chiusura.read_record(out / "ultima_completa.json")
    assert record.trained == (REUSED["trained"] if same else f"{sha[:7]} del {record.finished}")


def test_riepilogo_of_a_failed_full_verification_does_not_record(repo, tmp_path):
    root, sha = repo
    add_dataset(root)
    out = tmp_path / "out"
    write_logs(out)
    code, lines = riepilogo(root, out, FULL_CHOICE | {"commit": sha}, run_facts(out, pytest_code=1))
    assert code == 1
    assert lines[-1] == "esito non registrato: un controllo ha un codice di uscita diverso da 0"
    assert not (out / "ultima_completa.json").exists()


def test_riepilogo_of_an_incremental_verification_does_not_record(repo, tmp_path):
    root, _ = repo
    out = tmp_path / "out"
    write_logs(out)
    facts = run_facts(out, slow_seconds=1.0, slow_code=5, reconcile_seconds=None, reconcile_code=None)
    code, lines = riepilogo(root, out, INCREMENTAL_CHOICE, facts)
    assert code == 0
    assert lines[-1] == "esito non registrato: la verifica incrementale non registra"


def test_riepilogo_reads_json_with_a_bom(repo, tmp_path):
    """Windows PowerShell 5.1 scrive JSON in UTF-8 con BOM."""
    root, _ = repo
    out = tmp_path / "out"
    write_logs(out)
    facts = run_facts(out, reconcile_seconds=None, reconcile_code=None)
    (out / "fatti.json").write_text(json.dumps(facts), encoding="utf-8-sig")
    (out / "scelta.json").write_text(json.dumps(INCREMENTAL_CHOICE | {"tests": []}), encoding="utf-8-sig")
    args = ["--root", str(root), "--out", str(out), "riepilogo", "--fatti", str(out / "fatti.json")]
    assert chiusura.main(args) == 0
