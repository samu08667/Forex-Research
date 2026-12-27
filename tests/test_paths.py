"""Percorsi predefiniti di forex-issue2: partono dalla cartella del progetto, non da quella corrente."""

from forex_prediction.dataset import DEFAULT_DATASET
from forex_prediction.paths import (
    CACHE_DIR,
    CALENDAR_EXCEPTIONS,
    DATASET_DIR,
    EXPECTED_ISSUE2,
    PROJECT_ROOT,
    REPORT_ISSUE2,
    SESSION_COVERAGE,
    SESSION_HOLIDAYS,
    SIGNAL_EXCLUSIONS,
)
from forex_prediction.reconcile import Pipeline, build_parser, main


def test_project_root_holds_pyproject_and_config():
    assert (PROJECT_ROOT / "pyproject.toml").is_file()
    for p in (CALENDAR_EXCEPTIONS, SIGNAL_EXCLUSIONS, SESSION_HOLIDAYS, SESSION_COVERAGE, EXPECTED_ISSUE2):
        assert p.is_absolute() and p.is_file() and p.is_relative_to(PROJECT_ROOT)
    assert DATASET_DIR.is_relative_to(PROJECT_ROOT) and REPORT_ISSUE2.is_relative_to(PROJECT_ROOT)


def test_cache_dir_is_outside_git():
    import subprocess

    assert CACHE_DIR == PROJECT_ROOT / "data" / "cache"
    ignored = subprocess.run(["git", "check-ignore", "-q", "data/cache/x.pkl"], cwd=PROJECT_ROOT)
    assert ignored.returncode == 0


def test_cli_defaults_do_not_depend_on_the_current_folder(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    args = build_parser().parse_args(["reconcile"])
    assert (args.dataset, args.expected, args.report) == (DATASET_DIR, EXPECTED_ISSUE2, REPORT_ISSUE2)
    assert build_parser().parse_args(["ingest"]).dataset == DATASET_DIR
    assert DEFAULT_DATASET == DATASET_DIR


def test_pipeline_reads_config_from_another_folder(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    p = Pipeline(DATASET_DIR)
    assert p.exceptions and p.closures and p.coverage  # nessun FileNotFoundError


def test_cli_options_are_relative_to_the_current_folder(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "exp.json").write_text("{}", encoding="utf-8")
    code = main(
        ["reconcile", "--dataset", "nodata", "--expected", "exp.json", "--report", "out/r.md", "--explain", "S0"]
    )
    out = capsys.readouterr().out
    assert code == 1 and "manifest mancante" in out and "nodata" in out
    assert (tmp_path / "out" / "r.md").is_file()


def test_reconcile_builds_the_pipeline_with_the_cache_switch(monkeypatch, tmp_path):
    """`main` passa alla `Pipeline` la cartella della cache, o `None` con `FOREX_NO_CACHE=1`."""
    built = []

    class RecordingPipeline:
        def __init__(self, dataset_root, source_root=None, cache_root=None, cache_refresh=False, workers=1):
            built.append(cache_root)

    monkeypatch.setattr("forex_prediction.reconcile.cli.Pipeline", RecordingPipeline)
    monkeypatch.setattr("forex_prediction.reconcile.cli.default_stages", lambda *a, **k: [])
    report = str(tmp_path / "r.md")
    monkeypatch.delenv("FOREX_NO_CACHE", raising=False)
    main(["reconcile", "--report", report])
    monkeypatch.setenv("FOREX_NO_CACHE", "1")
    main(["reconcile", "--report", report])
    assert built == [CACHE_DIR, None]


def test_reconcile_builds_the_pipeline_with_the_refresh_switch(monkeypatch, tmp_path):
    """`main` passa alla `Pipeline` `cache_refresh=True` solo con `FOREX_CACHE_REFRESH` acceso."""
    built = []

    class RecordingPipeline:
        def __init__(self, dataset_root, source_root=None, cache_root=None, cache_refresh=False, workers=1):
            built.append(cache_refresh)

    monkeypatch.setattr("forex_prediction.reconcile.cli.Pipeline", RecordingPipeline)
    monkeypatch.setattr("forex_prediction.reconcile.cli.default_stages", lambda *a, **k: [])
    report = str(tmp_path / "r.md")
    monkeypatch.delenv("FOREX_CACHE_REFRESH", raising=False)
    main(["reconcile", "--report", report])
    monkeypatch.setenv("FOREX_CACHE_REFRESH", "1")
    main(["reconcile", "--report", report])
    assert built == [False, True]


def test_installed_package_finds_the_project_root(tmp_path):
    """Il pacchetto installato, importato fuori da pytest e fuori dal progetto, trova la cartella del progetto.

    Sotto pytest `src/` è già nel percorso di importazione (`pythonpath` in `pyproject.toml`): solo un processo
    separato, senza `PYTHONPATH`, vede l'installazione vera e si accorge se non è modificabile.
    """
    import os
    import subprocess
    import sys

    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    out = subprocess.run(
        [sys.executable, "-c", "import forex_prediction.paths as p; print(p.PROJECT_ROOT)"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out == str(PROJECT_ROOT)


def test_package_reexports_the_names_defined_in_its_modules():
    import forex_prediction.reconcile as package
    from forex_prediction import paths
    from forex_prediction.reconcile import cli, core, data, models, pipeline, predictive, references, trading, version

    defined = {
        paths: ["DATASET_DIR"],
        pipeline: ["Pipeline"],
        cli: ["build_parser", "main", "default_stages"],
        core: ["Stage", "describe_differences", "fmt", "run_stages", "per_quarter"],
        data: ["contiguous_runs", "first_unordered"],
        references: ["band_reference_problems"],
        models: ["boosting_problems", "mlp_problems"],
        trading: ["account_counts", "account_problems", "trade_problems"],
        version: ["trend_choice_problems", "trend_variants"],
        predictive: ["dev_slice_problems"],
    }
    for module, names in defined.items():
        for name in names:
            assert getattr(package, name) is getattr(module, name), name
    assert sorted(package.__all__) == sorted(n for names in defined.values() for n in names)
