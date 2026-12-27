"""Addestramenti in più processi: stesso numero di risultati, stesso ordine, stessi bit della serie (ADR 0028)."""

import os
import pickle

import numpy as np
import pytest
from synth import BOUNDARIES, world

from forex_prediction import parallel
from forex_prediction.boosting import validate_boosting
from forex_prediction.brier import TEST_BOUNDARIES
from forex_prediction.mlp import validate_mlp
from forex_prediction.parallel import training_map, training_workers
from forex_prediction.predictive_test import fit_models, load_model_specs
from forex_prediction.walkforward import feature_matrix


def _process(_):
    return os.getpid()


def test_workers_default_leaves_processors_free(monkeypatch):
    monkeypatch.delenv("FOREX_WORKERS", raising=False)
    for processors, workers in ((16, 14), (2, 1), (None, 1)):  # sintetico
        monkeypatch.setattr(parallel.os, "cpu_count", lambda n=processors: n)
        assert training_workers() == workers


def test_workers_variable_wins(monkeypatch):
    monkeypatch.setenv("FOREX_WORKERS", "3")
    assert training_workers() == 3


@pytest.mark.parametrize("value", ["0", "-1", "due", "1.5"])
def test_workers_variable_must_be_a_positive_integer(monkeypatch, value):
    monkeypatch.setenv("FOREX_WORKERS", value)
    with pytest.raises(ValueError, match="FOREX_WORKERS"):
        training_workers()


def test_one_worker_stays_in_this_process():
    with training_map(1) as mapper:
        assert mapper is map


@pytest.fixture(scope="module")
def two_processes():
    with training_map(2) as mapper:
        yield mapper


def test_more_workers_use_other_processes_and_keep_the_order(two_processes):
    assert os.getpid() not in set(two_processes(_process, range(4)))
    assert list(two_processes(abs, [-3, 2, -1])) == [3, 2, 1]


def _recording(mapper, seen):
    """`mapper` che annota quanti lavori riceve: prova che la funzione lo usa davvero."""

    def run(function, jobs):
        jobs = list(jobs)
        seen.append(len(jobs))
        return mapper(function, jobs)

    return run


def test_boosting_in_processes_is_bit_identical(two_processes):
    features, outcomes = world(per_period=60)
    seen = []
    serial = validate_boosting(features, outcomes, BOUNDARIES)
    spread = validate_boosting(features, outcomes, BOUNDARIES, mapper=_recording(two_processes, seen))
    assert seen == [2 * 3 * (len(BOUNDARIES) - 1)]  # versioni, profondità, trimestri
    for version, runs in serial.items():
        for a, b in zip(runs, spread[version], strict=True):
            assert (a.version, a.depth, a.n_estimators, a.brier) == (b.version, b.depth, b.n_estimators, b.brier)
            for qa, qb in zip(a.quarters, b.quarters, strict=True):
                assert qa.quarter_start_ms == qb.quarter_start_ms
                for k, probabilities in qa.probabilities.items():
                    assert probabilities.tobytes() == qb.probabilities[k].tobytes()


def test_mlp_in_processes_is_bit_identical(two_processes):
    features, outcomes = world(per_period=60)
    seen = []
    serial = validate_mlp(features, outcomes, BOUNDARIES)
    spread = validate_mlp(features, outcomes, BOUNDARIES, mapper=_recording(two_processes, seen))
    assert len(seen) == 1 and seen[0] == len({(r.version, r.hidden) for runs in serial.runs.values() for r in runs})
    assert serial.extensions == spread.extensions
    for version, runs in serial.runs.items():
        for a, b in zip(runs, spread.runs[version], strict=True):
            assert (a.version, a.hidden, a.epochs, a.brier) == (b.version, b.hidden, b.epochs, b.brier)
            for qa, qb in zip(a.quarters, b.quarters, strict=True):
                for wa, wb in zip(qa.snapshots[a.epochs], qb.snapshots[a.epochs], strict=True):
                    assert wa.tobytes() == wb.tobytes()


def test_test_models_in_processes_are_bit_identical_and_survive_pickle(two_processes):
    # sintetico: `world()` sul periodo del test predittivo, con i modelli veri del file
    features, outcomes = world(TEST_BOUNDARIES, per_period=60)
    specs, seen = load_model_specs(), []
    serial = fit_models(specs, features, outcomes, TEST_BOUNDARIES)
    spread = fit_models(specs, features, outcomes, TEST_BOUNDARIES, _recording(two_processes, seen))
    assert seen == [len(specs)]
    assert [f.spec for f in serial] == [f.spec for f in spread] == list(specs)
    for a, b in zip(serial, spread, strict=True):
        assert a.probabilities.tobytes() == b.probabilities.tobytes()
        rows = np.isin(features.signal_ms, a.signal_ms)
        X = feature_matrix(features, a.spec.version)[rows]
        reread = pickle.loads(pickle.dumps(a))  # il previsore passa dalla cache
        assert a.model.predict(X).tobytes() == reread.model.predict(X).tobytes()
