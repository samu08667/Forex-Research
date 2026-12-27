"""Archivio delle combinazioni di feature e semi. Tutti i valori sono sintetici."""

import importlib.util
import shutil

import numpy as np
import pyarrow.parquet as pq
import pytest
from synth import BOUNDARIES, world

from forex_prediction import analysis_archive, input_study
from forex_prediction.feature_subsets import INPUT_SETS, ZERO_DISTANCE, subset_forecast
from forex_prediction.input_study import (
    StudyKey,
    read_study,
    study_columns,
    study_fingerprints,
    study_keys,
    study_metadata,
    study_scores,
    write_study,
)
from forex_prediction.paths import PROJECT_ROOT

PARAMETERS = {
    "logistic": {"c": 0.1},
    "boosting": {"depth": 2, "n_estimators": 50},
    "mlp": {"hidden": 8, "epochs": 2},
}
KEYS = [
    StudyKey("logistic", "sessions", 42),
    StudyKey("mlp", "recent prices", 43),
    StudyKey("mlp", ZERO_DISTANCE, 42),
    StudyKey("boosting", "all inputs", 42),
]
PERIOD_BOUNDS = {"validation": BOUNDARIES, "predictive": BOUNDARIES[1:]}
SCRIPT = PROJECT_ROOT / "scripts" / "build_input_study.py"
_SPEC = importlib.util.spec_from_file_location("build_input_study", SCRIPT)


def backwards(function, jobs):
    """Esegue i lavori dall'ultimo al primo e restituisce i risultati nell'ordine dei lavori, come `pool.map`."""
    return [function(job) for job in reversed(list(jobs))][::-1]


def samples() -> dict:
    """Due periodi con dati diversi, così uno scambio fra periodi cambia i valori."""
    return {"validation": world(), "predictive": world(seed=8)}


@pytest.fixture
def marks(monkeypatch) -> dict[str, str]:
    """Impronte dei dati e del codice comune finte e modificabili, commit finto: dataset e git possono mancare."""
    found = {"data": "dati", "code": "codice"}
    monkeypatch.setattr(input_study, "revision", lambda: "abc")
    for module in (analysis_archive, input_study):
        monkeypatch.setattr(module, "fingerprints", lambda: dict(found))
    return found


def test_the_study_has_24_combinations_and_five_seeds_for_the_mlp():
    keys = study_keys()
    assert len(keys) == len(set(keys)) == 61
    seed_42 = [(k.family, k.input_set) for k in keys if k.seed == 42 and k.input_set != ZERO_DISTANCE]
    assert seed_42 == [(f, s) for f in ("logistic", "boosting", "mlp") for s in INPUT_SETS]
    mlp = {(k.input_set, k.seed) for k in keys if k.family == "mlp"}
    assert mlp == {(s, seed) for s in (*INPUT_SETS, ZERO_DISTANCE) for seed in (42, 43, 44, 45, 46)}


def test_columns_have_the_bits_of_subset_forecast_in_boundary_order():
    data = samples()
    columns = study_columns(data, PERIOD_BOUNDS, PARAMETERS, KEYS, backwards)
    assert columns["period"].tolist() == ["validation"] * 120 + ["predictive"] * 60
    for period, bounds in PERIOD_BOUNDS.items():
        scores = study_scores(columns, period, bounds, {str(key): key for key in KEYS})
        for key in KEYS:
            signal_ms, labels, probabilities = subset_forecast(
                *data[period], key.family, key.input_set, PARAMETERS[key.family], bounds, key.seed
            )
            assert scores.signal_ms.tobytes() == signal_ms.tobytes()
            assert scores.labels.tobytes() == labels.tobytes()
            assert scores.probabilities[str(key)].tobytes() == probabilities.tobytes()


def test_boosting_the_longest_training_starts_first():
    order = []

    def recorded(function, jobs):
        jobs = list(jobs)
        order.extend(job[2] for job in jobs)
        return map(function, jobs)

    study_columns(samples(), PERIOD_BOUNDS, PARAMETERS, KEYS, recorded)
    assert order == ["boosting"] * 3 + ["logistic"] * 3 + ["mlp"] * 6


@pytest.mark.parametrize(("changed", "message"), [(0, "signal times differ"), (1, "outcomes differ")])
def test_keys_with_other_signals_or_outcomes_are_rejected(monkeypatch, changed, message):
    def moved(*job):
        found = list(subset_forecast(*job))
        if job[3] == "recent prices":
            found[changed] = found[changed] + 1
        return tuple(found)

    monkeypatch.setattr(input_study, "subset_forecast", moved)
    with pytest.raises(ValueError, match=message):
        study_columns(samples(), PERIOD_BOUNDS, PARAMETERS, KEYS)


def test_scores_take_only_the_requested_period_and_keys():
    columns = study_columns(samples(), PERIOD_BOUNDS, PARAMETERS, KEYS)
    scores = study_scores(columns, "predictive", BOUNDARIES[1:], {"control": KEYS[2]})
    assert (list(scores.errors), len(scores.labels), scores.boundaries) == (["control"], 60, BOUNDARIES[1:])
    assert scores.signal_ms.min() == BOUNDARIES[1]


def test_round_trip_keeps_commit_parameters_and_every_bit(marks, tmp_path):
    columns = study_columns(samples(), PERIOD_BOUNDS, PARAMETERS, KEYS)
    path = tmp_path / "study" / "input_study.parquet"
    write_study(path, columns, PARAMETERS, study_metadata())
    commit, parameters, found = read_study(path)
    assert (commit, parameters) == ("abc", PARAMETERS)
    assert list(found) == list(columns)
    assert found.pop("period").tolist() == columns["period"].tolist()
    for name, values in found.items():
        assert (values.dtype, values.tobytes()) == (columns[name].dtype, columns[name].tobytes()), name


def test_parameters_and_columns_come_from_the_same_file(marks, tmp_path, monkeypatch):
    path, later = tmp_path / "input_study.parquet", tmp_path / "later.parquet"
    write_study(path, {"period": np.array(["first"])}, {"mlp": {"epochs": 1}}, study_metadata())
    write_study(later, {"period": np.array(["second"])}, {"mlp": {"epochs": 2}}, study_metadata())

    def replaced_after(read):
        def reading(source):
            found = read(source)
            shutil.copyfile(later, path)  # qualcuno riscrive l'archivio subito dopo la prima lettura
            return found

        return reading

    for name in ("read_schema", "read_table"):
        monkeypatch.setattr(pq, name, replaced_after(getattr(pq, name)))
    _, parameters, columns = read_study(path)
    assert (parameters, columns["period"].tolist()) == ({"mlp": {"epochs": 1}}, ["first"])


@pytest.mark.parametrize("name", ["data", "code"])
def test_a_study_of_other_data_or_common_code_is_rejected(marks, tmp_path, name):
    path = tmp_path / "input_study.parquet"
    write_study(path, {"period": np.array(["validation"])}, PARAMETERS, study_metadata())
    marks[name] = "altro"
    with pytest.raises(ValueError, match=rf"impronta diversa \({name}\).*build_input_study\.py"):
        read_study(path)


@pytest.mark.parametrize("module", ["feature_subsets", "input_study"])
def test_a_study_of_another_training_module_is_rejected(marks, tmp_path, monkeypatch, module):
    path = tmp_path / "input_study.parquet"
    write_study(path, {"period": np.array(["validation"])}, PARAMETERS, study_metadata())
    original = input_study.module_source

    def edited(name):
        return original(name) + (b"# altro" if name == f"forex_prediction.{module}" else b"")

    monkeypatch.setattr(input_study, "module_source", edited)
    with pytest.raises(ValueError, match=r"impronta diversa \(study\)"):
        read_study(path)


def test_metadata_have_the_revision_and_the_three_fingerprints(marks):
    found = study_metadata()
    assert found == {"commit": "abc", **study_fingerprints()}
    assert (found["data"], found["code"], len(found["study"])) == ("dati", "codice", 64)


def test_script_stops_without_the_dataset(tmp_path, monkeypatch, capsys):
    build = importlib.util.module_from_spec(_SPEC)
    _SPEC.loader.exec_module(build)
    monkeypatch.setattr(build, "DATASET_DIR", tmp_path / "assente")
    assert build.main() == 1
    assert "dataset assente" in capsys.readouterr().err
