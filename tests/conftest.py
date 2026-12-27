"""Marker `archive` e `source`: saltati se il dataset o l'archivio non ci sono; guardia del marker `slow`."""

import json
import os
from pathlib import Path

import pytest

from forex_prediction.paths import DATASET_DIR

DATASET = DATASET_DIR


def _source_root() -> Path | None:
    configured = os.environ.get("FOREX_ARCHIVE_ROOT")
    return Path(configured) if configured else None


# Gruppi di `--dist loadgroup` (ADR 0028): i test di un gruppo girano nello stesso processo di pytest-xdist e ne
# condividono le fixture di sessione, così i tick e i tre periodi non si ricostruiscono in ogni processo.
# Hanno un gruppo proprio i test che costruiscono una `Pipeline` loro e quelli che addestrano al primo confine.
OWN_GROUPS = {
    "tests/test_training_cache.py::test_cache_on_the_archive_is_bit_identical": "identità",
    "tests/test_training_cache.py::test_test_stages_pass_with_the_models_of_the_cache": "periodi",
    "tests/test_reconcile.py::test_reconcile_from_another_folder_gives_the_same_result": "altra cartella",
    "tests/test_reconcile.py::test_reconcile_writes_predictions": "altra cartella",
    "tests/test_boosting.py::test_first_boundary_on_the_archive_matches_the_expected_training": "primo confine",
    "tests/test_mlp.py::test_first_boundary_on_the_archive_matches_the_expected_training": "primo confine",
}
# File i cui test `archive` leggono anche i dati del test predittivo e del test economico.
PERIOD_FILES = (
    "tests/test_economic_test.py",
    "tests/test_period_replay.py",
    "tests/test_predictive_test.py",
    "tests/test_reconcile_experiment.py",
    "tests/test_reconcile_period_replay.py",
    "tests/test_reconcile_predictive.py",
)
# Ordine di partenza: prima i gruppi lunghi, uno per processo. xdist accoda subito un secondo gruppo a un processo
# che ne ha uno di uno o due test: i file brevi qui sotto evitano che dietro un test lungo aspetti un file lungo.
FIRST_GROUPS = ("identità", "periodi", "altra cartella", "fasi", "dati", "primo confine")
SHORT_FILES = ("tests/test_clock.py", "tests/test_module_size.py", "tests/test_drawdown.py", "tests/test_brier.py")
LONG_FILES = ("tests/test_boosting.py", "tests/test_training_cache.py", "tests/test_predictive_test.py")


def distribution_group(nodeid: str, archive: bool, pipeline: bool) -> str:
    """Gruppo di un test: uno di `FIRST_GROUPS` se legge il dataset (`archive`), altrimenti il suo file.

    `pipeline`: il test usa la fixture `archive_pipeline`; gli altri `archive` usano le fixture dei dati di sviluppo.
    """
    path = nodeid.split("::")[0]
    if not archive:
        return path
    if nodeid in OWN_GROUPS:
        return OWN_GROUPS[nodeid]
    if path in PERIOD_FILES:
        return "periodi"
    return "fasi" if pipeline else "dati"


def group_order(group: str) -> int:
    """Posizione di partenza di un gruppo; quelli senza un posto fissato partono insieme, per ultimi."""
    order = (*FIRST_GROUPS, *SHORT_FILES, *LONG_FILES)
    return order.index(group) if group in order else len(order)


def _distribute(items) -> None:
    """Assegna i gruppi e ordina i test; vale solo dentro un processo di xdist, in serie l'ordine non cambia."""
    groups = {}
    for item in items:
        groups[item] = distribution_group(
            item.nodeid, "archive" in item.keywords, "archive_pipeline" in item.fixturenames
        )
        item.add_marker(pytest.mark.xdist_group(groups[item]))
    items.sort(key=lambda item: group_order(groups[item]))


def pytest_collection_modifyitems(config, items):
    no_dataset = pytest.mark.skip(reason="dataset non importato (data/eurusd/manifest.json)")
    no_source = pytest.mark.skip(reason="archivio vecchio non raggiungibile")
    has_dataset = (DATASET / "manifest.json").exists()
    source_root = _source_root()
    has_source = source_root is not None and (source_root / "ticks").exists()
    for item in items:
        if "archive" in item.keywords and not has_dataset:
            item.add_marker(no_dataset)
        if "source" in item.keywords and not has_source:
            item.add_marker(no_source)
    if getattr(config.option, "loadgroup", False):
        _distribute(items)


GUARD = pytest.StashKey[pytest.MonkeyPatch]()


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Guardia del marker `slow`: un test `archive` senza `slow` non può addestrare i modelli.

    Gira prima delle fixture (anche quelle di modulo): se il test addestra, `Pipeline._trained` solleva.
    """
    if "archive" not in item.keywords or "slow" in item.keywords:
        return
    from forex_prediction.reconcile import Pipeline

    def refuse(self, family, *args, **kwargs):
        raise RuntimeError(f"test archive senza marcatore slow: addestra {family}")

    patch = pytest.MonkeyPatch()
    patch.setattr(Pipeline, "_trained", refuse)
    item.stash[GUARD] = patch


@pytest.hookimpl(trylast=True)
def pytest_runtest_teardown(item):
    """Ripristina `Pipeline._trained` se la guardia lo aveva sostituito."""
    patch = item.stash.get(GUARD, None)
    if patch is not None:
        patch.undo()
        del item.stash[GUARD]


DEV_END = "2025-08-01 00:00:00"


@pytest.fixture(scope="session")
def expected() -> dict:
    return json.loads((Path(__file__).parent / "expected_issue2.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def archive_pipeline():
    """Pipeline di `reconcile` sul dataset del progetto, calcolata una volta per sessione."""
    from forex_prediction.parallel import training_workers
    from forex_prediction.reconcile import Pipeline
    from forex_prediction.training_cache import cache_refresh, default_cache_root

    # Dentro un processo di xdist gli addestramenti restano in serie: i core sono già occupati dagli altri test.
    workers = 1 if "PYTEST_XDIST_WORKER" in os.environ else training_workers()
    return Pipeline(DATASET_DIR, cache_root=default_cache_root(), cache_refresh=cache_refresh(), workers=workers)


@pytest.fixture(scope="session")
def dataset():
    from forex_prediction.dataset import open_dataset

    return open_dataset(DATASET)


@pytest.fixture(scope="session")
def dev_ticks(dataset):
    """Tick dello sviluppo: fino al 1 agosto 2025 00:00 UTC escluso."""
    from synth import ms

    return dataset.ticks(end_ms=ms(DEV_END))


@pytest.fixture(scope="session")
def broker(dataset):
    return dataset.broker_m15()


@pytest.fixture(scope="session")
def c15_resolved(dev_ticks, broker):
    """Candele M15 dello sviluppo, con le chiusure ambigue risolte con il bid del broker."""
    from forex_prediction.candles import build_candles, resolve_ambiguous_closes

    return resolve_ambiguous_closes(dev_ticks, build_candles(dev_ticks, 900_000), broker)


@pytest.fixture(scope="session")
def h4(dev_ticks):
    """Candele H4 dello sviluppo."""
    from forex_prediction.candles import build_candles

    return build_candles(dev_ticks, 14_400_000)


@pytest.fixture(scope="session")
def sessions():
    from datetime import date

    from forex_prediction.trading_calendar import ordinary_sessions

    return ordinary_sessions(date(2023, 4, 4), date(2025, 7, 31))


@pytest.fixture(scope="session")
def cands(dev_ticks, c15_resolved, broker, sessions):
    """Candidati della griglia ordinaria dello sviluppo (da maggio 2023 a luglio 2025)."""
    from synth import ms

    from forex_prediction.candidates import build_candidates
    from forex_prediction.candles import build_candles
    from forex_prediction.trading_calendar import load_exceptions, signal_exclusions
    from forex_prediction.windows import WindowRule, build_window_table

    end = ms(DEV_END)
    exceptions = load_exceptions("config/calendar_exceptions.csv")
    table = build_window_table(dev_ticks, c15_resolved, broker, sessions, exceptions, end, WindowRule())
    return build_candidates(
        dev_ticks,
        c15_resolved,
        build_candles(dev_ticks, 14_400_000),
        broker,
        sessions,
        exceptions,
        signal_exclusions("config/signal_exclusions.csv"),
        table,
        first_signal_ms=ms("2023-05-01 21:30:00"),
        dev_end_ms=end,
    )


@pytest.fixture(scope="session")
def outcomes(dev_ticks, c15_resolved, cands):
    """Esiti di tutti i candidati ammessi dello sviluppo (da maggio 2023 a luglio 2025)."""
    from forex_prediction.outcomes import compute_outcomes

    return compute_outcomes(dev_ticks, c15_resolved, cands)


@pytest.fixture
def text(request, folder) -> str:
    """Il `results.md` scritto dallo `script` del modulo di test nella sua fixture `folder`."""
    assert request.module.script.main() == 0
    return (folder / "results.md").read_text(encoding="utf-8")
