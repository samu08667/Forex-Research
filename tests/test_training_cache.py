"""Cache degli addestramenti: impronta, lettura e scrittura, risultati identici bit per bit con e senza cache.

I dati sono sintetici (`world()` di `synth.py`), tranne nel test `archive` sul dataset del progetto.
"""

import copy
import importlib
import pickle
import re
import struct
import subprocess
import sys
from dataclasses import replace

import numpy as np
import pytest
from synth import BOUNDARIES, synthetic_choice, world

from forex_prediction import training_cache
from forex_prediction.boosting import validate_boosting
from forex_prediction.brier import ECONOMIC_BOUNDARIES, QUARTER_STARTS_UTC, TEST_BOUNDARIES
from forex_prediction.candidate_models import candidate_models
from forex_prediction.logistic import validate_logistic
from forex_prediction.mlp import select_configuration as select_mlp
from forex_prediction.mlp import validate_mlp
from forex_prediction.paths import CACHE_DIR, DATASET_DIR
from forex_prediction.reconcile import Pipeline, default_stages, main, run_stages
from forex_prediction.reconcile.data import data_stages
from forex_prediction.reconcile.references import reference_stages
from forex_prediction.reconcile.signals import signal_stages
from forex_prediction.walkforward import feature_matrix, validation_mask

BOOSTING_CLOSURE = tuple(
    sorted(
        f"forex_prediction.{name}"
        for name in (
            "boosting",
            "brier",
            "candidates",
            "candles",
            "config_files",
            "dataset",
            "features",
            "outcomes",
            "parallel",
            "paths",
            "sessions",
            "trading_calendar",
            "walkforward",
            "windows",
        )
    )
)


def test_closure_of_boosting():
    closure = training_cache.import_closure("forex_prediction.boosting")
    assert closure == tuple(sorted(("forex_prediction", *BOOSTING_CLOSURE)))
    for outside in ("forex_prediction.reconcile.pipeline", "forex_prediction.trade", "forex_prediction.logistic"):
        assert outside not in closure


@pytest.fixture
def fresh_sources(monkeypatch):
    """Istantanea dei sorgenti vuota per il test e ripristinata dopo: i pacchetti finti non restano in memoria."""
    monkeypatch.setattr(training_cache, "_SOURCES", {})


def test_closure_follows_imports_inside_functions(tmp_path, monkeypatch, fresh_sources):
    package = tmp_path / "closure_fixture"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "a.py").write_text(
        "def f():\n    import closure_fixture.b\n\n\ndef g():\n    from closure_fixture import c\n",
        encoding="utf-8",
    )
    for name in ("b", "c", "unused"):
        (package / f"{name}.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    try:
        closure = training_cache.import_closure("closure_fixture.a", package="closure_fixture")
    finally:
        for name in [n for n in sys.modules if n.split(".")[0] == "closure_fixture"]:
            del sys.modules[name]
    assert closure == ("closure_fixture", "closure_fixture.a", "closure_fixture.b", "closure_fixture.c")


def test_source_changed_during_the_run_keeps_the_key(tmp_path, monkeypatch, fresh_sources):
    # sintetico: un modulo finto riscritto dopo l'import. Nello stesso processo la chiave resta quella del codice
    # caricato; un processo nuovo (istantanea vuota) vede il codice nuovo e riaddestra.
    package = tmp_path / "source_fixture"
    package.mkdir()
    (package / "__init__.py").write_text("", encoding="utf-8")
    module = package / "m.py"
    module.write_text("def train(features, outcomes, boundaries):\n    return 'OLD'\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "dont_write_bytecode", True)  # il secondo import legge il file, non un .pyc vecchio
    monkeypatch.setitem(training_cache.FAMILY_MODULES, "fake", "source_fixture.m")
    features, outcomes = world()
    root = tmp_path / "cache"
    try:
        loaded = importlib.import_module("source_fixture.m")
        key = training_cache.fingerprint("fake", features, outcomes, BOUNDARIES)
        assert training_cache.cached(root, "fake", loaded.train, features, outcomes, BOUNDARIES) == "OLD"

        module.write_text("def train(features, outcomes, boundaries):\n    return 'NEWER'\n", encoding="utf-8")
        assert training_cache.fingerprint("fake", features, outcomes, BOUNDARIES) == key
        assert training_cache.cached(root, "fake", _refuse, features, outcomes, BOUNDARIES) == "OLD"

        training_cache._SOURCES.clear()
        for name in [n for n in sys.modules if n.split(".")[0] == "source_fixture"]:
            del sys.modules[name]
        importlib.invalidate_caches()
        reloaded = importlib.import_module("source_fixture.m")
        assert training_cache.fingerprint("fake", features, outcomes, BOUNDARIES) != key
        assert training_cache.cached(root, "fake", reloaded.train, features, outcomes, BOUNDARIES) == "NEWER"
    finally:
        for name in [n for n in sys.modules if n.split(".")[0] == "source_fixture"]:
            del sys.modules[name]


def test_sources_are_read_when_the_module_is_imported():
    # processo nuovo: solo l'import di `training_cache`, nessuna impronta calcolata
    script = "from forex_prediction import training_cache as t; print(' '.join(sorted(t._SOURCES)))"
    printed = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout
    expected = {"forex_prediction.training_cache"}
    for module in training_cache.FAMILY_MODULES.values():
        expected.update(training_cache.import_closure(module))
    assert set(printed.split()) == expected


def test_same_inputs_same_key():
    features, outcomes = world()
    first = training_cache.fingerprint("boosting", features, outcomes, BOUNDARIES)
    second = training_cache.fingerprint("boosting", features, outcomes, list(BOUNDARIES))
    assert first == second
    assert re.fullmatch("[0-9a-f]{64}", first)


def _changed(array, index=0):
    """Copia di `array` con un elemento cambiato."""
    copy = array.copy()
    copy[index] = copy[index] + 1
    return copy


def test_key_changes_with_each_input(monkeypatch):
    features, outcomes = world()
    keys = [training_cache.fingerprint("boosting", features, outcomes, BOUNDARIES)]

    def record(family="boosting", feats=features, outs=outcomes, boundaries=BOUNDARIES):
        key = training_cache.fingerprint(family, feats, outs, boundaries)
        assert key not in keys
        keys.append(key)

    record(family="mlp")
    record(feats=replace(features, distance_pips=_changed(features.distance_pips)))
    record(feats=replace(features, signal_ms=features.signal_ms.view(np.uint64)))  # stessi byte, cambia solo il dtype
    record(outs=replace(outcomes, known_ms=_changed(outcomes.known_ms)))
    record(outs=replace(outcomes, outcome=(outcomes.outcome + 1) % 3))
    record(boundaries=[*BOUNDARIES[:-1], BOUNDARIES[-1] + 1])

    module_source = training_cache.module_source
    for changed_module in ("forex_prediction.walkforward", "forex_prediction.training_cache"):
        monkeypatch.setattr(
            training_cache,
            "module_source",
            lambda module, target=changed_module: module_source(module) + (b"#" if module == target else b""),
        )
        record()
        monkeypatch.undo()

    versions = training_cache.library_versions()
    for name in ("python", "numpy", "scikit-learn", "scipy"):
        changed = {**versions, name: versions[name] + "x"}
        monkeypatch.setattr(training_cache, "library_versions", lambda changed=changed: changed)
        record()
    assert len(keys) == 13


def test_library_versions_name_python_and_pinned_libraries():
    assert training_cache.library_versions()["python"] == sys.version
    assert set(training_cache.library_versions()) == {"python", "numpy", "scipy", "scikit-learn"}


def test_source_line_endings_do_not_change_the_key(tmp_path):
    crlf, lf = tmp_path / "crlf.py", tmp_path / "lf.py"
    crlf.write_bytes(b"a = 1\r\nb = 2\r\n")
    lf.write_bytes(b"a = 1\nb = 2\n")
    assert training_cache.normalized_source(crlf) == training_cache.normalized_source(lf) == b"a = 1\nb = 2\n"


def test_key_does_not_depend_on_the_current_folder(tmp_path, monkeypatch):
    features, outcomes = world()
    before = training_cache.fingerprint("logistic", features, outcomes, BOUNDARIES)
    monkeypatch.chdir(tmp_path)
    assert training_cache.fingerprint("logistic", features, outcomes, BOUNDARIES) == before


def test_no_cache_switch_values(monkeypatch):
    monkeypatch.delenv(training_cache.NO_CACHE_ENV, raising=False)
    assert training_cache.default_cache_root() == CACHE_DIR
    for off in ("", "0"):
        monkeypatch.setenv(training_cache.NO_CACHE_ENV, off)
        assert training_cache.default_cache_root() == CACHE_DIR, off
    for on in ("1", "true"):
        monkeypatch.setenv(training_cache.NO_CACHE_ENV, on)
        assert training_cache.default_cache_root() is None, on


def test_refresh_switch_values(monkeypatch):
    monkeypatch.delenv(training_cache.REFRESH_ENV, raising=False)
    assert training_cache.cache_refresh() is False
    for off in ("", "0"):
        monkeypatch.setenv(training_cache.REFRESH_ENV, off)
        assert training_cache.cache_refresh() is False, off
    for on in ("1", "true"):
        monkeypatch.setenv(training_cache.REFRESH_ENV, on)
        assert training_cache.cache_refresh() is True, on


def test_unknown_family_is_rejected():
    features, outcomes = world()
    with pytest.raises(ValueError, match="famiglia"):
        training_cache.fingerprint("forest", features, outcomes, BOUNDARIES)


class Trainer:
    """`train` di prova: conta le chiamate e restituisce un oggetto picklabile con un array."""

    def __init__(self):
        self.calls = 0

    def __call__(self, features, outcomes, boundaries):
        self.calls += 1
        return {"signal": features.signal_ms.copy(), "boundaries": list(boundaries)}


def _cache_file(root, features, outcomes, family="boosting"):
    return root / f"{family}-{training_cache.fingerprint(family, features, outcomes, BOUNDARIES)}.pkl"


def test_second_call_reads_the_cache(tmp_path):
    features, outcomes = world()
    train = Trainer()
    first = training_cache.cached(tmp_path, "boosting", train, features, outcomes, BOUNDARIES)
    second = training_cache.cached(tmp_path, "boosting", train, features, outcomes, BOUNDARIES)
    assert train.calls == 1
    assert np.array_equal(first["signal"], second["signal"]) and second["boundaries"] == BOUNDARIES


def test_each_call_says_on_stderr_whether_it_read_or_trained(tmp_path, capsys):
    features, outcomes = world()
    for root in (tmp_path, tmp_path, None):
        training_cache.cached(root, "boosting", Trainer(), features, outcomes, BOUNDARIES)
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.splitlines() == [
        "cache: boosting addestrato e salvato",
        "cache: boosting letto",
        "cache spenta: boosting addestrato",
    ]


def test_none_root_always_trains_and_writes_nothing(tmp_path):
    features, outcomes = world()
    train = Trainer()
    for _ in range(2):
        training_cache.cached(None, "boosting", train, features, outcomes, BOUNDARIES)
    assert train.calls == 2
    assert list(tmp_path.iterdir()) == []


def test_refresh_trains_without_reading_and_overwrites(tmp_path):
    features, outcomes = world()
    path = _cache_file(tmp_path, features, outcomes)
    key = training_cache.fingerprint("boosting", features, outcomes, BOUNDARIES)
    _write_entry(path, (training_cache.CACHE_FORMAT, key, {"stale": True}))  # voce valida con un altro valore
    train = Trainer()
    value = training_cache.cached(tmp_path, "boosting", train, features, outcomes, BOUNDARIES, refresh=True)
    assert train.calls == 1 and "stale" not in value
    again = training_cache.cached(tmp_path, "boosting", _refuse, features, outcomes, BOUNDARIES)
    assert np.array_equal(again["signal"], value["signal"]) and "stale" not in again
    assert [p.name for p in tmp_path.iterdir()] == [path.name]


def test_refresh_says_on_stderr_that_it_renewed(tmp_path, capsys):
    features, outcomes = world()
    training_cache.cached(tmp_path, "logistic", Trainer(), features, outcomes, BOUNDARIES, refresh=True)
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.splitlines() == ["cache rinnovata: logistic addestrato e salvato"]


def test_refresh_without_root_writes_nothing(tmp_path, capsys):
    features, outcomes = world()
    train = Trainer()
    training_cache.cached(None, "logistic", train, features, outcomes, BOUNDARIES, refresh=True)
    assert train.calls == 1 and list(tmp_path.iterdir()) == []
    assert capsys.readouterr().err.splitlines() == ["cache spenta: logistic addestrato"]


def test_missing_root_is_created(tmp_path):
    features, outcomes = world()
    root = tmp_path / "a" / "cache"
    training_cache.cached(root, "boosting", Trainer(), features, outcomes, BOUNDARIES)
    assert _cache_file(root, features, outcomes).is_file()


def test_default_boundaries_are_the_quarter_starts(tmp_path):
    features, outcomes = world()
    value = training_cache.cached(tmp_path, "boosting", Trainer(), features, outcomes)
    assert value["boundaries"] == QUARTER_STARTS_UTC


def test_garbage_file_retrains(tmp_path):
    features, outcomes = world()
    train = Trainer()
    _cache_file(tmp_path, features, outcomes).write_bytes(b"non pickle")
    training_cache.cached(tmp_path, "boosting", train, features, outcomes, BOUNDARIES)
    assert train.calls == 1
    training_cache.cached(tmp_path, "boosting", train, features, outcomes, BOUNDARIES)
    assert train.calls == 1  # il file è stato riscritto e ora si legge


def test_truncated_file_retrains(tmp_path):
    features, outcomes = world()
    train = Trainer()
    training_cache.cached(tmp_path, "boosting", train, features, outcomes, BOUNDARIES)
    path = _cache_file(tmp_path, features, outcomes)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])
    training_cache.cached(tmp_path, "boosting", train, features, outcomes, BOUNDARIES)
    assert train.calls == 2
    assert pickle.loads(path.read_bytes())[2]["boundaries"] == BOUNDARIES  # riscritto intero


def _write_entry(path, entry):
    path.write_bytes(pickle.dumps(entry, protocol=pickle.HIGHEST_PROTOCOL))


def test_wrong_key_inside_the_file_retrains(tmp_path):
    features, outcomes = world()
    train = Trainer()
    path = _cache_file(tmp_path, features, outcomes)
    _write_entry(path, (training_cache.CACHE_FORMAT, "0" * 64, "vecchio"))
    assert training_cache._read(path, training_cache.fingerprint("boosting", features, outcomes, BOUNDARIES)) == (
        False,
        None,
    )
    value = training_cache.cached(tmp_path, "boosting", train, features, outcomes, BOUNDARIES)
    assert train.calls == 1 and value != "vecchio"


def test_wrong_format_inside_the_file_retrains(tmp_path):
    features, outcomes = world()
    train = Trainer()
    key = training_cache.fingerprint("boosting", features, outcomes, BOUNDARIES)
    path = _cache_file(tmp_path, features, outcomes)
    _write_entry(path, (training_cache.CACHE_FORMAT + 1, key, "vecchio"))
    assert training_cache._read(path, key) == (False, None)
    value = training_cache.cached(tmp_path, "boosting", train, features, outcomes, BOUNDARIES)
    assert train.calls == 1 and value != "vecchio"


def test_new_key_replaces_the_old_file(tmp_path):
    features, outcomes = world()
    other, other_outcomes = world(seed=8)
    training_cache.cached(tmp_path, "logistic", Trainer(), features, outcomes, BOUNDARIES)
    training_cache.cached(tmp_path, "boosting", Trainer(), features, outcomes, BOUNDARIES)
    training_cache.cached(tmp_path, "boosting", Trainer(), other, other_outcomes, BOUNDARIES)
    assert sorted(p.name for p in tmp_path.glob("boosting-*.pkl")) == [
        _cache_file(tmp_path, other, other_outcomes).name
    ]
    assert len(list(tmp_path.glob("logistic-*.pkl"))) == 1


def test_no_temporary_file_is_left(tmp_path):
    features, outcomes = world()
    training_cache.cached(tmp_path, "boosting", Trainer(), features, outcomes, BOUNDARIES)
    assert [p.suffix for p in tmp_path.iterdir()] == [".pkl"]


def test_write_errors_propagate(tmp_path):
    features, outcomes = world()
    blocker = tmp_path / "file"
    blocker.write_text("non è una cartella", encoding="utf-8")
    with pytest.raises((FileExistsError, NotADirectoryError)):
        training_cache.cached(blocker / "cache", "boosting", Trainer(), features, outcomes, BOUNDARIES)


def test_failed_write_leaves_no_temporary_file(tmp_path):
    features, outcomes = world()
    with pytest.raises((pickle.PicklingError, AttributeError, TypeError), match="pickle"):
        training_cache.cached(tmp_path, "boosting", lambda *args: lambda: None, features, outcomes, BOUNDARIES)
    assert list(tmp_path.iterdir()) == []


def _assert_retrains_when_changed(tmp_path, change):
    """Scrive la cache con i dati di `world()`, poi chiama `change()` e verifica che la seconda chiamata addestri.

    `change` modifica ciò che entra nell'impronta e restituisce i nuovi (feature, esiti). Una terza chiamata con
    lo stesso cambiamento legge la voce appena scritta: la cache non è semplicemente spenta.
    """
    features, outcomes = world()
    train = Trainer()
    training_cache.cached(tmp_path, "boosting", train, features, outcomes, BOUNDARIES)
    assert train.calls == 1
    features, outcomes = change(features, outcomes)
    training_cache.cached(tmp_path, "boosting", train, features, outcomes, BOUNDARIES)
    assert train.calls == 2
    training_cache.cached(tmp_path, "boosting", train, features, outcomes, BOUNDARIES)
    assert train.calls == 2


@pytest.mark.parametrize("changed_module", ["forex_prediction.boosting", "forex_prediction.walkforward"])
def test_changed_training_source_retrains(tmp_path, monkeypatch, changed_module):
    # `boosting` è il modulo della famiglia, `walkforward` uno importato: il sorgente di entrambi conta
    module_source = training_cache.module_source

    def change(features, outcomes):
        monkeypatch.setattr(
            training_cache,
            "module_source",
            lambda module: module_source(module) + (b"#" if module == changed_module else b""),
        )
        return features, outcomes

    _assert_retrains_when_changed(tmp_path, change)


def test_changed_features_retrain(tmp_path):
    def change(features, outcomes):
        return replace(features, distance_pips=_changed(features.distance_pips)), outcomes

    _assert_retrains_when_changed(tmp_path, change)


def test_changed_outcomes_retrain(tmp_path):
    def change(features, outcomes):
        return features, replace(outcomes, outcome=(outcomes.outcome + 1) % 3)

    _assert_retrains_when_changed(tmp_path, change)


def test_changed_library_version_retrains(tmp_path, monkeypatch):
    versions = training_cache.library_versions()

    def change(features, outcomes):
        monkeypatch.setattr(
            training_cache, "library_versions", lambda: {**versions, "scikit-learn": versions["scikit-learn"] + "x"}
        )
        return features, outcomes

    _assert_retrains_when_changed(tmp_path, change)


def _float_bits(value):
    """Byte del float a 64 bit: `nan` è confrontabile, `0.0` e `-0.0` sono diversi."""
    return struct.pack("<d", value)


def _array_bits(array):
    """Tipo, forma e byte dell'array contiguo."""
    return [array.dtype.str.encode(), repr(array.shape).encode(), np.ascontiguousarray(array).tobytes()]


def training_bits(family, value):
    """Byte di quanto il walk-forward di una famiglia produce: Brier, probabilità, pesi e prolungamenti."""
    bits = []
    if family == "mlp":
        runs, extensions = value.runs, value.extensions
    else:
        runs, extensions = value, {}
    for version, version_runs in runs.items():
        for run in version_runs:
            bits += [version.encode(), _float_bits(run.brier)]
            if family != "logistic":
                bits += [_float_bits(b) for b in run.brier_by_quarter]
            for quarter in run.quarters:
                bits.append(repr(quarter.quarter_start_ms).encode())
                if family == "logistic":
                    bits += [_float_bits(run.c), _float_bits(quarter.brier), *_array_bits(quarter.probabilities)]
                    continue
                for duration, probabilities in sorted(quarter.probabilities.items()):
                    bits += [repr(duration).encode(), *_array_bits(probabilities)]
                if family == "boosting":
                    bits += _array_bits(quarter.initial)
                    continue
                for duration, weights in sorted(quarter.snapshots.items()):
                    bits.append(repr(duration).encode())
                    for array in weights:
                        bits += _array_bits(array)
    for version, decisions in extensions.items():
        for e in decisions:
            bits.append(repr((version, e.version, e.hidden, e.checkpoint, e.extended)).encode())
            bits += [_float_bits(e.best_previous), _float_bits(e.brier), _float_bits(e.improvement)]
    return bits


def replayed_bits(features, outcomes, logistic, boosting, mlp, boundaries):
    """Byte delle probabilità dei cinque modelli riprodotti sui segnali di validazione di ogni trimestre."""
    models = candidate_models(
        synthetic_choice({"logistic": "base", "boosting": "base", "mlp": "base"}), logistic, boosting, mlp, boundaries
    )
    bits = []
    for key, quarters in models.items():
        X = feature_matrix(features, quarters[0].version)
        for model in quarters:
            X_val = X[validation_mask(outcomes, model.quarter_start_ms, model.quarter_end_ms)]
            bits += [key.encode(), *_array_bits(model.predict(X_val))]
    return bits


TRAINERS = {"logistic": validate_logistic, "boosting": validate_boosting, "mlp": validate_mlp}


def _refuse(*_):
    raise AssertionError("addestramento non atteso: il valore va letto dalla cache")


@pytest.fixture(scope="module")
def trained_world():
    # sintetico: walk-forward delle tre famiglie su due trimestri di `world()`
    features, outcomes = world(per_period=200)
    return features, outcomes, {family: train(features, outcomes, BOUNDARIES) for family, train in TRAINERS.items()}


def test_cached_results_are_bit_identical(trained_world, tmp_path):
    features, outcomes, direct = trained_world
    loaded = {}
    for family, train in TRAINERS.items():
        training_cache.cached(tmp_path, family, train, features, outcomes, BOUNDARIES)
        loaded[family] = training_cache.cached(tmp_path, family, _refuse, features, outcomes, BOUNDARIES)
        assert training_bits(family, loaded[family]) == training_bits(family, direct[family]), family
    assert replayed_bits(features, outcomes, *loaded.values(), BOUNDARIES) == replayed_bits(
        features, outcomes, *direct.values(), BOUNDARIES
    )


def _nudged(array, index):
    """Sposta di un ulp l'elemento `index` di `array`, sul posto."""
    array[index] = np.nextafter(array[index], np.inf)


def test_bits_detect_a_changed_value(trained_world):
    # i confronti dei byte non sono vuoti: basta un ulp su una probabilità, un Brier o un peso
    features, outcomes, direct = trained_world
    for family, change in (
        ("logistic", lambda v: _nudged(v["base"][0].quarters[0].probabilities, (0, 0))),
        (
            "logistic",
            lambda v: v["trend"].__setitem__(
                0, replace(v["trend"][0], brier=np.nextafter(v["trend"][0].brier, np.inf))
            ),
        ),
        ("boosting", lambda v: _nudged(v["base"][0].quarters[1].probabilities[50], (0, 2))),
        ("boosting", lambda v: _nudged(v["base"][0].quarters[0].initial, 1)),
        ("mlp", lambda v: _nudged(v.runs["base"][0].quarters[0].snapshots[v.runs["base"][0].epochs].W1, (0, 0))),
        (
            "mlp",
            lambda v: v.extensions["base"].__setitem__(
                0, replace(v.extensions["base"][0], extended=not v.extensions["base"][0].extended)
            ),
        ),
    ):
        value = copy.deepcopy(direct[family])
        change(value)
        assert training_bits(family, value) != training_bits(family, direct[family]), family
    changed = copy.deepcopy(direct["mlp"])
    run = select_mlp(changed.runs["base"])  # la run che `candidate_models` riproduce
    _nudged(run.quarters[0].snapshots[run.epochs].b2, 0)
    assert replayed_bits(features, outcomes, direct["logistic"], direct["boosting"], changed, BOUNDARIES) != (
        replayed_bits(features, outcomes, *direct.values(), BOUNDARIES)
    )


def _write_world(pipeline):
    """Feature ed esiti sintetici al posto di quelli del dataset."""
    pipeline.__dict__["features"], pipeline.__dict__["outcomes"] = world()
    return pipeline


def test_pipeline_uses_its_cache_root(tmp_path, monkeypatch):
    calls = []

    def count(features, outcomes, boundaries):
        calls.append(boundaries)
        return {"logistic": len(calls)}

    monkeypatch.setattr("forex_prediction.reconcile.pipeline.validate_logistic", count)
    for _ in range(2):
        assert _write_world(Pipeline(tmp_path / "x", cache_root=tmp_path)).logistic == {"logistic": 1}
    assert len(calls) == 1
    calls.clear()
    for n in (1, 2):
        assert _write_world(Pipeline(tmp_path / "x")).logistic == {"logistic": n}
    assert len(calls) == 2


def test_pipeline_passes_cache_refresh_to_cached(tmp_path, monkeypatch):
    calls = []

    def count(features, outcomes, boundaries):
        calls.append(boundaries)
        return {"logistic": len(calls)}

    monkeypatch.setattr("forex_prediction.reconcile.pipeline.validate_logistic", count)
    assert _write_world(Pipeline(tmp_path / "x", cache_root=tmp_path)).logistic == {"logistic": 1}
    assert _write_world(Pipeline(tmp_path / "x", cache_root=tmp_path, cache_refresh=True)).logistic == {"logistic": 2}
    assert len(calls) == 2  # con una voce già presente il rinnovo riaddestra
    assert _write_world(Pipeline(tmp_path / "x", cache_root=tmp_path)).logistic == {"logistic": 2}  # e la voce è nuova
    assert len(calls) == 2


def test_parameters_change_the_key():
    features, outcomes = world()
    keys = {training_cache.fingerprint("predictive", features, outcomes, BOUNDARIES, p) for p in ("", "a", "b")}
    assert len(keys) == 3


TEST_FAMILIES = {  # proprietà della `Pipeline`, sua `Pipeline` dei dati, funzione che addestra, confini
    "predictive_fits": ("predictive", "fit_models", TEST_BOUNDARIES),
    "economic_fits": ("economic", "fit_economic_models", ECONOMIC_BOUNDARIES),
}


@pytest.mark.parametrize("name", TEST_FAMILIES)
def test_models_of_the_tests_are_read_from_the_cache_with_the_same_specs(tmp_path, monkeypatch, name):
    source, function, boundaries = TEST_FAMILIES[name]
    calls = []

    def train(specs, features, outcomes, found):
        calls.append((specs, found))
        return len(calls)

    monkeypatch.setattr(f"forex_prediction.reconcile.pipeline.{function}", train)

    def value(specs):
        p = Pipeline(tmp_path / "x", cache_root=tmp_path)
        p.__dict__["model_specs"] = specs
        p.__dict__[source] = _write_world(Pipeline(tmp_path / "x"))
        return getattr(p, name)

    assert [value(("a",)), value(("a",)), value(("b",))] == [1, 1, 2]  # modelli diversi: voce diversa
    assert calls == [(("a",), boundaries), (("b",), boundaries)]


def _train_world(monkeypatch, tmp_path):
    """`forex-issue2 train` su dati sintetici con addestratori finti; ritorna i `mapper` ricevuti per famiglia."""
    seen = {}

    def fake(name):
        def train(*_, mapper=None):
            seen[name] = mapper
            return name

        return train

    module = "forex_prediction.reconcile.pipeline"
    monkeypatch.setattr(f"{module}.validate_logistic", fake("logistic"))
    monkeypatch.setattr("forex_prediction.boosting.validate_boosting", fake("boosting"))
    monkeypatch.setattr("forex_prediction.mlp.validate_mlp", fake("mlp"))
    monkeypatch.setattr(f"{module}.fit_models", fake("predictive"))
    monkeypatch.setattr(f"{module}.fit_economic_models", fake("economic"))
    features, outcomes = world()
    monkeypatch.setattr(Pipeline, "features", features)
    monkeypatch.setattr(Pipeline, "outcomes", outcomes)
    monkeypatch.setattr("forex_prediction.reconcile.cli.default_cache_root", lambda: tmp_path)
    monkeypatch.setenv("FOREX_WORKERS", "2")
    return seen


def test_train_renews_every_family_with_one_group_of_processes(tmp_path, monkeypatch, capsys):
    seen = _train_world(monkeypatch, tmp_path)
    for _ in range(2):  # la seconda volta le voci ci sono già: si riaddestra lo stesso
        seen.clear()
        assert main(["train", "--dataset", str(tmp_path / "x")]) == 0
        assert set(seen) == set(training_cache.FAMILY_MODULES)
    assert {path.name.split("-")[0] for path in tmp_path.glob("*.pkl")} == set(training_cache.FAMILY_MODULES)
    mappers = [mapper for family, mapper in seen.items() if family != "logistic"]
    assert len({id(mapper.__self__) for mapper in mappers}) == 1  # lo stesso gruppo per tutte
    assert "cache rinnovata: economic" in capsys.readouterr().err


def test_train_refuses_to_run_with_the_cache_off(monkeypatch, capsys):
    monkeypatch.setenv("FOREX_NO_CACHE", "1")
    monkeypatch.setattr("forex_prediction.reconcile.cli.Pipeline", _refuse)
    assert main(["train"]) == 1
    assert "FOREX_NO_CACHE" in capsys.readouterr().err


def test_pipeline_with_workers_trains_in_its_own_group(tmp_path, monkeypatch):
    """Fuori da `train`, una `Pipeline` con più processi apre un gruppo per la famiglia che addestra."""
    seen = _train_world(monkeypatch, tmp_path)
    assert Pipeline(tmp_path / "x", workers=2).boosting == "boosting"
    assert seen["boosting"].__self__._max_workers == 2
    assert Pipeline(tmp_path / "x").boosting == "boosting"
    assert seen["boosting"] is None


DEVELOPMENT_DATA = ("ticks", "broker", "c15", "h4", "d1", "sessions", "cands", "outcomes", "features")


def _copy_of(source, root, monkeypatch):
    """`Pipeline` che legge i modelli di `source` da una cache di prova in `root` e non può addestrare."""
    data = {family: (getattr(source, family), source, QUARTER_STARTS_UTC, "") for family in TRAINERS}
    specs = repr(source.model_specs)
    data["predictive"] = (source.predictive_fits, source.predictive, TEST_BOUNDARIES, specs)
    data["economic"] = (source.economic_fits, source.economic, ECONOMIC_BOUNDARIES, specs)
    for family, (value, test, boundaries, parameters) in data.items():
        training_cache.cached(
            root, family, lambda *_, value=value: value, test.features, test.outcomes, boundaries, parameters=parameters
        )
    for name in ("validate_logistic", "fit_models", "fit_economic_models"):
        monkeypatch.setattr(f"forex_prediction.reconcile.pipeline.{name}", _refuse)
    monkeypatch.setattr("forex_prediction.boosting.validate_boosting", _refuse)
    monkeypatch.setattr("forex_prediction.mlp.validate_mlp", _refuse)
    p = Pipeline(DATASET_DIR, cache_root=root)
    # I dati dei due test sono gli stessi oggetti: la prova riguarda i modelli, non la ricostruzione dai tick.
    p.__dict__.update(predictive=source.predictive, economic=source.economic)
    return p


@pytest.mark.archive
@pytest.mark.slow
def test_cache_on_the_archive_is_bit_identical(archive_pipeline, tmp_path, monkeypatch):
    """La copia ricostruisce dai tick i dati dello sviluppo, quindi prova anche che la chiave si riproduce."""
    source, p = archive_pipeline, _copy_of(archive_pipeline, tmp_path, monkeypatch)
    trained = {family: getattr(source, family) for family in TRAINERS}
    for family, value in trained.items():
        assert training_bits(family, getattr(p, family)) == training_bits(family, value), family
    assert replayed_bits(p.features, p.outcomes, p.logistic, p.boosting, p.mlp, QUARTER_STARTS_UTC) == replayed_bits(
        source.features, source.outcomes, *trained.values(), QUARTER_STARTS_UTC
    )
    for read, written in (
        (p.predictive_fits, source.predictive_fits),
        (list(p.economic_fits.values()), list(source.economic_fits.values())),
    ):
        assert [_array_bits(f.probabilities) for f in read] == [_array_bits(f.probabilities) for f in written]


def _stages_from_the_cache(archive_pipeline, expected, tmp_path, monkeypatch, first, last):
    """Esito delle fasi da `first` a `last` (esclusa; `None` per tutte) con i modelli letti dalla cache di prova."""
    p = _copy_of(archive_pipeline, tmp_path, monkeypatch)
    # I bit dei dati dello sviluppo li prova il test qui sopra: qui sono gli stessi oggetti.
    p.__dict__.update({name: getattr(archive_pipeline, name) for name in DEVELOPMENT_DATA})
    stages = default_stages(
        p, expected, tmp_path / "logistic.parquet", tmp_path / "boosting.parquet", tmp_path / "mlp.parquet"
    )
    return [(s.id, s.ok) for s in run_stages(stages[first:last])]


# Le fasi dei modelli in due test, così girano in processi diversi: insieme vanno da S12, la prima fase dei modelli,
# all'ultima, e una fase aggiunta in fondo entra nel secondo senza toccarlo. La verifica di chiusura li toglie con
# `not reconcile_twin`: nello stesso momento reconcile esegue tutte le fasi con i modelli della cache (ADR 0028, 5).
@pytest.mark.archive
@pytest.mark.slow
@pytest.mark.reconcile_twin
def test_validation_stages_pass_with_the_models_of_the_cache(archive_pipeline, expected, tmp_path, monkeypatch):
    p = archive_pipeline
    before_models = sum(len(group(p, expected)) for group in (data_stages, signal_stages, reference_stages))
    results = _stages_from_the_cache(p, expected, tmp_path, monkeypatch, before_models, 21)
    assert results == [(f"S{n}", True) for n in range(12, 21)]


@pytest.mark.archive
@pytest.mark.slow
@pytest.mark.reconcile_twin
def test_test_stages_pass_with_the_models_of_the_cache(archive_pipeline, expected, tmp_path, monkeypatch):
    results = _stages_from_the_cache(archive_pipeline, expected, tmp_path, monkeypatch, 21, None)
    assert results and results == [(f"S{n}", True) for n in range(21, 21 + len(results))]
