"""Segnali del test predittivo: periodo, ammissione all'emissione, `Pipeline` con fine del periodo (issue #12)."""

import dataclasses
import json
import math
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from synth import BOUNDARIES, ms, synthetic_choice, world
from validation_runs import BOOSTING, LOGISTIC, MLP

from forex_prediction import predictive_test, walkforward
from forex_prediction.blocks import BlockInterval, assign_blocks, block_interval, block_layout
from forex_prediction.boosting import fit_quarter as fit_boosting_quarter
from forex_prediction.brier import (
    DEV_END_MS,
    TEST_BOUNDARIES,
    TEST_END_MS,
    band_reference_probabilities,
    reference_probabilities,
    signal_errors,
    subset_outcomes,
    training_set,
)
from forex_prediction.candidate_models import SECONDARY_CANDIDATES, model_at
from forex_prediction.logistic import walk_forward
from forex_prediction.mlp import fit_quarter as fit_mlp_quarter
from forex_prediction.outcomes import SignalOutcomes
from forex_prediction.paths import CALENDAR_EXCEPTIONS, PREDICTIVE_MODELS
from forex_prediction.predictive_test import (
    ADVANTAGE_READINGS,
    INCOMPLETE,
    ROLES,
    TREND_READINGS,
    ModelSpec,
    PairedComparison,
    PredictiveCounts,
    PredictiveFit,
    advantage_series,
    conclusion,
    fit_predictive_model,
    interval_reading,
    load_model_specs,
    model_spec_problems,
    outcome_contributions,
    paired_comparison,
    predictive_counts,
    ranking,
    ranking_table,
)
from forex_prediction.predictive_test import predictive_test as build_predictive_test
from forex_prediction.reconcile import Pipeline
from forex_prediction.replay import PROBABILITY_TOLERANCE
from forex_prediction.trading_calendar import (
    H4_MS,
    find_unlisted_gaps,
    grid_signals,
    load_exceptions,
    ordinary_sessions,
)
from forex_prediction.version_choice import FAMILIES
from forex_prediction.walkforward import VERSIONS, feature_matrix, usable_rows


def test_test_boundaries():
    assert TEST_BOUNDARIES == [DEV_END_MS, TEST_END_MS]
    assert TEST_END_MS == round(datetime(2026, 2, 1, tzinfo=timezone.utc).timestamp() * 1000)


def test_grid_admits_at_emission_only_expiries_before_the_end():
    # valori sintetici: sessione ordinaria di mercoledì 14/01/2026, fine fissata alle 12:00 UTC
    end = ms("2026-01-14 12:00:00")
    sig = grid_signals(ordinary_sessions(date(2026, 1, 14), date(2026, 1, 14)), 0, end)
    assert sig[-1] == ms("2026-01-14 07:45:00")  # scadenza 11:45, prima della fine
    assert ms("2026-01-14 08:00:00") not in sig  # scadenza alle 12:00: fuori, qualunque tocco


def test_pipeline_end_sets_sessions(tmp_path):
    """Le sessioni arrivano al giorno UTC dell'ultimo istante del periodo (`end_ms - 1`)."""
    assert Pipeline(tmp_path).end_ms == DEV_END_MS
    assert Pipeline(tmp_path).sessions[-1].close_ms == ms("2025-07-31 20:59:00")  # giovedì, ora legale
    test_sessions = Pipeline(tmp_path, end_ms=TEST_END_MS).sessions
    assert test_sessions[-1].close_ms == ms("2026-01-30 21:59:00")  # venerdì, ora solare: il 31/01 è sabato
    assert test_sessions[0] == Pipeline(tmp_path).sessions[0]


def test_pipeline_predictive_shares_the_dataset_without_cache(tmp_path):
    dev = Pipeline(tmp_path, source_root=tmp_path / "src", cache_root=tmp_path / "cache")
    test = dev.predictive
    assert test.end_ms == TEST_END_MS
    assert (test.dataset_root, test.source_root, test.cache_root) == (dev.dataset_root, dev.source_root, None)
    assert dev.predictive is test


@pytest.mark.archive
def test_pipeline_end_limits_ticks(archive_pipeline):
    ticks = archive_pipeline.predictive.ticks
    assert ticks.utc_ms[-1] < TEST_END_MS
    assert ticks.utc_ms[-1] > ms("2026-01-30 21:00:00")  # l'ultima seduta del periodo è dentro
    assert archive_pipeline.ticks.utc_ms[-1] < DEV_END_MS


@pytest.mark.archive
def test_no_unlisted_gaps_in_the_predictive_test(dataset):
    """Con le quattro righe del 24/25 e 31/12/2025 (D1) i tick del test non hanno lacune non elencate."""
    ticks = dataset.ticks(start_ms=ms("2025-07-25 00:00:00"), end_ms=ms("2026-02-02 00:00:00"))
    sessions = ordinary_sessions(date(2025, 7, 25), date(2026, 2, 1))
    exceptions = load_exceptions(Path(CALENDAR_EXCEPTIONS))
    assert find_unlisted_gaps(ticks, sessions, exceptions) == []


# ---- modelli del test predittivo dalla validazione (criterio 1: feature e parametri fissati) ------

KEYS = ["logistic", "boosting", "mlp", "logistic trend", "boosting trend", "mlp trend"]


def validation_choice():
    """La scelta di validazione delle run sintetiche di `test_version_choice`: i tre candidati con la base.

    I parametri dei candidati sono quelli della run selezionata di ciascuna famiglia in versione base.
    """
    parameters = {
        "logistic": {"c": 0.1},
        "boosting": {"depth": 2, "n_estimators": 50},
        "mlp": {"hidden": 8, "epochs": 25},
    }
    choice = synthetic_choice({family: "base" for family in FAMILIES})
    candidates = {f: dataclasses.replace(c, parameters=parameters[f]) for f, c in choice.candidates.items()}
    return dataclasses.replace(choice, candidates=candidates)


def problems(specs, choice=None):
    return model_spec_problems(specs, choice or validation_choice(), LOGISTIC, BOOSTING, MLP)


def with_changed(specs, key, **changes):
    return tuple(dataclasses.replace(s, **changes) if s.key == key else s for s in specs)


def test_model_specs_file_lists_the_six_models_in_order():
    specs = load_model_specs()
    assert [s.key for s in specs] == KEYS
    assert [s.role for s in specs] == ["candidate"] * 3 + ["trend_difference", "secondary", "secondary"]
    assert all(s.features == VERSIONS[s.version] for s in specs)
    assert ROLES == ("candidate", "secondary", "trend_difference")
    assert PREDICTIVE_MODELS.name == "predictive_models.json"


def write_models(tmp_path, **changes):
    """Copia del file di configurazione con il primo modello modificato."""
    data = json.loads(PREDICTIVE_MODELS.read_text(encoding="utf-8"))
    data["models"][0].update(changes)
    path = tmp_path / "models.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "changes",
    [
        {"role": "reference"},  # ruolo sconosciuto
        {"features": ["m15_change"]},  # feature che non sono quelle della versione
        {"family": "forest"},  # famiglia sconosciuta
        {"version": "extended"},  # versione sconosciuta
    ],
)
def test_load_model_specs_rejects_an_unknown_role_or_features_not_of_the_version(tmp_path, changes):
    with pytest.raises(ValueError, match="logistic"):
        load_model_specs(write_models(tmp_path, **changes))


@pytest.mark.parametrize("missing", ["parameters", "role", "key"])
def test_load_model_specs_names_the_row_and_the_missing_key(tmp_path, missing):
    data = json.loads(PREDICTIVE_MODELS.read_text(encoding="utf-8"))
    del data["models"][1][missing]
    path = tmp_path / "models.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match=f"modello 2 .*: manca la chiave '{missing}'"):
        load_model_specs(path)


def test_load_model_specs_names_the_file_and_the_model_of_a_bad_role(tmp_path):
    # sintetico: ruolo `x` nel secondo modello
    data = json.loads(PREDICTIVE_MODELS.read_text(encoding="utf-8"))
    data["models"][1]["role"] = "x"
    path = tmp_path / "predictive_models.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="predictive_models.json, modello 2 .*ruolo 'x' sconosciuto"):
        load_model_specs(path)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ({}, "predictive_models.json: manca la chiave 'models'"),
        ({"models": {"key": "logistic"}}, "predictive_models.json: 'models' non è un elenco"),
    ],
)
def test_load_model_specs_checks_the_models_list(tmp_path, content, message):
    path = tmp_path / "predictive_models.json"
    path.write_text(json.dumps(content), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_model_specs(path)


def test_load_model_specs_reads_a_valid_copy(tmp_path):
    assert load_model_specs(write_models(tmp_path)) == load_model_specs()


def test_model_spec_problems_is_empty_for_the_validation_choice():
    assert problems(load_model_specs()) == []


def test_model_spec_problems_names_a_different_parameter():
    specs = with_changed(load_model_specs(), "boosting trend", parameters={"depth": 4, "n_estimators": 50})
    assert problems(specs) == [
        "boosting trend: parametri {'depth': 4, 'n_estimators': 50} invece di {'depth': 3, 'n_estimators': 50}"
    ]


def test_model_spec_problems_names_a_candidate_whose_version_differs():
    # in validazione il trend vince sulla logistica: il candidato diventa la logistica con trend
    choice = validation_choice()
    candidates = {**choice.candidates, "logistic": dataclasses.replace(choice.candidates["logistic"], version="trend")}
    found = problems(load_model_specs(), dataclasses.replace(choice, candidates=candidates))
    assert found == [
        "logistic: versione base invece di trend, scelta in validazione",
        "logistic: la chiave del modello dovrebbe essere logistic base",
        "logistic trend: la chiave del modello dovrebbe essere logistic",
    ]


def test_model_spec_problems_names_a_candidate_with_different_parameters():
    choice = validation_choice()
    candidates = {**choice.candidates, "mlp": dataclasses.replace(choice.candidates["mlp"], parameters={"hidden": 16})}
    found = problems(load_model_specs(), dataclasses.replace(choice, candidates=candidates))
    assert found == ["mlp: parametri {'hidden': 8, 'epochs': 25} invece di {'hidden': 16} del candidato"]


def test_model_spec_problems_names_a_missing_secondary_candidate():
    specs = tuple(s for s in load_model_specs() if s.key != "mlp trend")
    assert problems(specs) == ["mlp trend: candidato secondario mancante"]


def test_model_spec_problems_names_a_secondary_that_is_not_a_secondary_candidate():
    specs = with_changed(load_model_specs(), "logistic trend", role="secondary")
    assert problems(specs) == ["logistic trend: ruolo secondary ma logistic trend non è un candidato secondario"]
    assert ("logistic", "trend") not in SECONDARY_CANDIDATES


def test_model_spec_problems_names_a_missing_candidate():
    specs = tuple(s for s in load_model_specs() if s.key != "boosting")
    assert problems(specs) == ["boosting: candidato mancante"]


# ---- addestramento al confine del test predittivo (criterio 1, prima frase; D4) ----------------

FIT_BOUNDARIES = BOUNDARIES[1:]  # sintetico: si addestra al secondo confine di `world()` e si prevede l'ultimo periodo


def spec(family, version="base", **parameters):
    """Modello sintetico della famiglia con i parametri dati (chiave e ruolo non contano per l'addestramento)."""
    return ModelSpec(family, family, version, "candidate", VERSIONS[version], parameters)


SPECS = [
    spec("logistic", c=0.1),
    spec("boosting", depth=2, n_estimators=50),
    spec("mlp", hidden=8, epochs=10),
    spec("logistic", "trend", c=0.1),
]


@pytest.mark.parametrize("model", SPECS, ids=lambda m: f"{m.family} {m.version}")
def test_fit_predictive_model_trains_only_on_outcomes_known_before_the_boundary(model):
    features, outcomes = world(per_period=200)  # sintetico
    boundary = FIT_BOUNDARIES[0]
    fit = fit_predictive_model(model, features, outcomes, FIT_BOUNDARIES)
    usable = usable_rows(features, model.version)
    assert fit.training == training_set(subset_outcomes(outcomes, usable), boundary)
    test = (outcomes.signal_ms >= boundary) & (outcomes.signal_ms < FIT_BOUNDARIES[1])
    assert fit.signal_ms.tolist() == outcomes.signal_ms[test].tolist()
    assert fit.labels.tolist() == outcomes.outcome[test].tolist()
    # gli esiti noti al confine o dopo non entrano: cambiarli non cambia le probabilità
    late = outcomes.known_ms >= boundary
    relabeled = SignalOutcomes(
        outcomes.signal_ms,
        np.where(late & ~test, (outcomes.outcome + 1) % 3, outcomes.outcome).astype(np.int8),
        outcomes.known_ms,
        outcomes.touch_on_first_quote,
    )
    assert np.array_equal(
        fit_predictive_model(model, features, relabeled, FIT_BOUNDARIES).probabilities, fit.probabilities
    )
    # un esito noto 1 ms prima del confine spostato esattamente al confine esce dall'addestramento
    last = int(np.flatnonzero(outcomes.known_ms < boundary)[-1])
    known = outcomes.known_ms.copy()
    known[last] = boundary
    moved = SignalOutcomes(outcomes.signal_ms, outcomes.outcome, known, outcomes.touch_on_first_quote)
    assert fit_predictive_model(model, features, moved, FIT_BOUNDARIES).training.n == fit.training.n - 1


@pytest.mark.parametrize("model", SPECS, ids=lambda m: f"{m.family} {m.version}")
def test_fit_keeps_a_model_that_reproduces_its_probabilities(model):
    features, outcomes = world(per_period=200)  # sintetico
    fit = fit_predictive_model(model, features, outcomes, FIT_BOUNDARIES)
    rows = np.searchsorted(features.signal_ms, fit.signal_ms)
    X = feature_matrix(features, model.version)[rows]
    np.testing.assert_allclose(fit.model.predict(X), fit.probabilities, rtol=0, atol=PROBABILITY_TOLERANCE)
    assert (fit.model.family, fit.model.version) == (model.family, model.version)


@pytest.mark.parametrize("model", SPECS, ids=lambda m: f"{m.family} {m.version}")
def test_fit_model_covers_only_the_test_period(model):
    features, outcomes = world(per_period=200)  # sintetico
    fit = fit_predictive_model(model, features, outcomes, FIT_BOUNDARIES)
    assert (fit.model.quarter_start_ms, fit.model.quarter_end_ms) == tuple(FIT_BOUNDARIES)
    assert model_at([fit.model], FIT_BOUNDARIES[0]) is fit.model
    with pytest.raises(ValueError, match="fuori dai trimestri"):
        model_at([fit.model], FIT_BOUNDARIES[1])


@pytest.mark.parametrize(
    "first, second, direct",
    [
        (
            spec("logistic", c=0.1),
            spec("logistic", c=10.0),
            lambda f, o, m: walk_forward(f, o, "base", m.parameters["c"], FIT_BOUNDARIES).quarters[0].probabilities,
        ),
        (
            spec("boosting", depth=2, n_estimators=50),
            spec("boosting", depth=2, n_estimators=200),
            lambda f, o, m: fit_boosting_quarter(f, o, "base", 2, *FIT_BOUNDARIES).probabilities[
                m.parameters["n_estimators"]
            ],
        ),
        (
            spec("boosting", depth=2, n_estimators=50),
            spec("boosting", depth=4, n_estimators=50),
            lambda f, o, m: fit_boosting_quarter(f, o, "base", m.parameters["depth"], *FIT_BOUNDARIES).probabilities[
                50
            ],
        ),
        (spec("mlp", hidden=8, epochs=10), spec("mlp", hidden=8, epochs=25), None),
        (spec("mlp", hidden=8, epochs=10), spec("mlp", hidden=16, epochs=10), None),
    ],
    ids=["c", "n_estimators", "depth", "epochs", "hidden"],
)
def test_fit_predictive_model_reads_the_parameters_of_the_spec(first, second, direct):
    features, outcomes = world(per_period=200)  # sintetico

    def mlp_direct(m):
        quarter = fit_mlp_quarter(features, outcomes, "base", m.parameters["hidden"], *FIT_BOUNDARIES)
        quarter.advance_to(m.parameters["epochs"])
        return quarter.probabilities[m.parameters["epochs"]]

    fits = [fit_predictive_model(m, features, outcomes, FIT_BOUNDARIES) for m in (first, second)]
    for m, fit in zip((first, second), fits):
        expected = mlp_direct(m) if direct is None else direct(features, outcomes, m)
        assert np.array_equal(fit.probabilities, expected)
    assert not np.array_equal(fits[0].probabilities, fits[1].probabilities)


def test_mlp_straight_to_epochs_equals_the_validation_sequence():
    """Review Focus 3: in validazione la rete passa da 10 a 25 epoche; sul test va a 25 in un passo."""
    features, outcomes = world(per_period=200)  # sintetico
    straight = fit_mlp_quarter(features, outcomes, "base", 8, *FIT_BOUNDARIES)
    straight.advance_to(25)
    sequence = fit_mlp_quarter(features, outcomes, "base", 8, *FIT_BOUNDARIES)
    sequence.advance_to(10)
    sequence.advance_to(25)
    assert np.array_equal(straight.probabilities[25], sequence.probabilities[25])
    fit = fit_predictive_model(spec("mlp", hidden=8, epochs=25), features, outcomes, FIT_BOUNDARIES)
    assert np.array_equal(fit.probabilities, sequence.probabilities[25])


@pytest.mark.parametrize("model", SPECS[:3], ids=lambda m: m.family)
def test_test_signal_without_trend_raises(model):
    """Review Focus 1: un segnale di test senza trend giornaliero ferma anche i modelli in versione base."""
    features, outcomes = world()  # sintetico
    features.daily_trend_pips[int(np.flatnonzero(features.signal_ms >= FIT_BOUNDARIES[0])[0])] = np.nan
    with pytest.raises(ValueError, match="senza trend"):
        fit_predictive_model(model, features, outcomes, FIT_BOUNDARIES)


def test_fit_predictive_model_checks_library_versions(monkeypatch):
    monkeypatch.setattr(walkforward, "installed_version", lambda name: "0.0.0")
    features, outcomes = world()  # sintetico
    with pytest.raises(RuntimeError, match="versione installata 0.0.0"):
        fit_predictive_model(SPECS[0], features, outcomes, FIT_BOUNDARIES)


def test_fit_predictive_model_rejects_an_unknown_family():
    features, outcomes = world()  # sintetico
    with pytest.raises(ValueError, match="famiglia 'forest' sconosciuta"):
        fit_predictive_model(
            dataclasses.replace(SPECS[0], key="forest", family="forest"), features, outcomes, FIT_BOUNDARIES
        )


@pytest.mark.archive
@pytest.mark.slow
def test_test_fits_on_the_archive_share_signals_and_labels(archive_pipeline):
    test = archive_pipeline.predictive
    features, outcomes = test.features, test.outcomes
    fits = list(archive_pipeline.predictive_test.fits.values())
    assert [fit.spec for fit in fits] == list(load_model_specs())
    assert all(isinstance(fit, PredictiveFit) for fit in fits)
    signal_ms, labels = fits[0].signal_ms, fits[0].labels
    assert len(signal_ms) > 0
    # ammissione all'emissione (D2): la Pipeline del test rispetta `end_ms`
    assert signal_ms.min() >= DEV_END_MS
    assert signal_ms.max() <= TEST_END_MS - 1 - H4_MS
    assert outcomes.signal_ms.max() <= TEST_END_MS - 1 - H4_MS
    for fit in fits:
        assert np.array_equal(fit.signal_ms, signal_ms) and np.array_equal(fit.labels, labels)
        assert fit.probabilities.shape == (len(signal_ms), 3)
        assert np.allclose(fit.probabilities.sum(axis=1), 1.0)
        usable = usable_rows(features, fit.spec.version)
        assert fit.training == training_set(subset_outcomes(outcomes, usable), DEV_END_MS)
    reference = training_set(outcomes, DEV_END_MS)
    assert all(fit.training.n == reference.n for fit in fits if fit.spec.version == "base")
    assert reference_probabilities(outcomes, DEV_END_MS, signal_ms).shape == (len(signal_ms), 3)
    assert band_reference_probabilities(outcomes, DEV_END_MS, signal_ms).shape == (len(signal_ms), 3)


# ---- Brier, contributi, conteggi e classifica (criterio 3; D6, D7) -------------------------------


def test_contributions_sum_to_the_mean_brier():
    # valori sintetici: due segnali, esiti superiore e scadenza
    p = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])
    labels = np.array([0, 2])
    c = outcome_contributions(p, labels)
    assert c.shape == (3,)
    assert c.tolist() == pytest.approx([0.13, 0.05, 0.04])  # media per esito dei quadrati
    assert abs(c.sum() - signal_errors(p, labels).mean()) < 1e-12


def test_ranking_orders_by_unrounded_brier():  # Review Focus 4
    # valori sintetici: differiscono solo oltre il quinto decimale, a e b arrotondati sarebbero pari
    places = ranking({"a": 0.5800001, "b": 0.58000009, "c": 0.6})
    assert [(place, key) for place, key, _ in places] == [(1, "b"), (2, "a"), (3, "c")]


def test_exact_ties_share_the_place_and_skip_the_next():
    # valori sintetici
    assert ranking({"a": 0.58, "b": 0.58, "c": 0.6}) == [(1, "a", 0.58), (1, "b", 0.58), (3, "c", 0.6)]


def test_ranking_ties_that_are_not_first_share_their_own_place():
    # valori sintetici: il pari merito al secondo posto, e il suo successivo salta al quarto
    ties = ranking({"a": 0.5, "b": 0.6, "c": 0.6, "d": 0.7})
    assert [(place, key) for place, key, _ in ties] == [(1, "a"), (2, "b"), (2, "c"), (4, "d")]


def count_outcomes(touch_on_first_quote):
    """Sintetico: sei segnali, quattro nel periodo [1000, 2000) (superiore, inferiore, scadenza, indeterminato)."""
    signal = np.array([500, 1000, 1200, 1500, 1900, 2000], dtype=np.int64)
    outcome = np.array([0, 0, 1, 2, -1, 0], dtype=np.int8)
    return SignalOutcomes(signal, outcome, np.where(outcome < 0, -1, signal + 100), np.array(touch_on_first_quote))


def test_counts_sum_to_the_evaluable_signals_and_share_first_quote():
    # valori sintetici: 4 segnali nel periodo, uno indeterminato, uno toccato alla prima quotazione
    outcomes = count_outcomes([False, False, True, False, False, False])
    counts = predictive_counts(outcomes, [1000, 2000])
    assert counts == PredictiveCounts(3, (1, 1, 1), 1, 1, 1 / 3)
    assert sum(counts.outcomes) == counts.evaluable


def test_counts_exclude_signals_outside_the_period():
    # valori sintetici: i tocchi alla prima quotazione prima e dopo il periodo non si contano
    outcomes = count_outcomes([True, False, True, False, False, True])
    assert predictive_counts(outcomes, [1000, 2000]) == PredictiveCounts(3, (1, 1, 1), 1, 1, 1 / 3)
    # il confine finale è escluso, quello iniziale incluso
    assert predictive_counts(outcomes, [500, 2000]) == PredictiveCounts(4, (2, 1, 1), 1, 2, 2 / 4)


def test_counts_share_is_undefined_without_evaluable_signals():
    # valori sintetici: nessun segnale valutabile nel periodo
    counts = predictive_counts(count_outcomes([False] * 6), [1900, 2000])
    assert (counts.evaluable, counts.outcomes, counts.indeterminate, counts.first_quote) == (0, (0, 0, 0), 1, 0)
    assert math.isnan(counts.first_quote_share)


# ---- Intervallo del vantaggio sul riferimento principale (criterio 3; D8) ----------------------


def test_interval_reading():  # Review Focus 5, valori sintetici
    nan = float("nan")
    assert interval_reading(BlockInterval(1, 0.01, 0.001, 0.02, 0), ADVANTAGE_READINGS) == "vantaggio supportato"
    assert interval_reading(BlockInterval(1, 0.01, 0.0, 0.02, 0), ADVANTAGE_READINGS) == "inconcludente"
    assert interval_reading(BlockInterval(1, -0.01, -0.02, 0.0, 0), ADVANTAGE_READINGS) == "inconcludente"
    assert interval_reading(BlockInterval(1, -0.01, -0.02, -0.001, 0), ADVANTAGE_READINGS) == "favorisce il riferimento"
    assert interval_reading(BlockInterval(1, 0.0, nan, nan, 10_000), ADVANTAGE_READINGS) == "confronto incompleto"


def test_interval_reading_uses_the_readings_it_is_given():
    # valori sintetici: le stesse tre posizioni, con le parole del confronto base/trend
    assert interval_reading(BlockInterval(1, 0.01, 0.001, 0.02, 0), TREND_READINGS) == "trend supportato"
    assert interval_reading(BlockInterval(1, 0.0, -0.01, 0.01, 0), TREND_READINGS) == "inconcludente"
    assert interval_reading(BlockInterval(1, -0.01, -0.02, -0.001, 0), TREND_READINGS) == "favorisce la base"
    assert INCOMPLETE == "confronto incompleto"


def test_readings_are_ordered_supported_inconclusive_unfavourable():
    assert ADVANTAGE_READINGS == ("vantaggio supportato", "inconcludente", "favorisce il riferimento")
    assert TREND_READINGS == ("trend supportato", "inconcludente", "favorisce la base")


def test_advantage_is_reference_minus_model():
    # valori sintetici: due segnali; il modello (probabilità sull'esito) batte il riferimento uniforme
    labels = np.array([0, 1])
    model = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1]])
    reference = np.array([1 / 3, 1 / 3, 1 / 3])
    advantage = advantage_series(reference, model, labels)
    assert advantage.tolist() == pytest.approx(
        (signal_errors(reference, labels) - signal_errors(model, labels)).tolist()
    )
    assert (advantage > 0).all()
    assert advantage.mean() == pytest.approx(
        signal_errors(reference, labels).mean() - signal_errors(model, labels).mean()
    )
    # il riferimento migliore del modello dà un vantaggio negativo
    assert (advantage_series(model, reference, labels) < 0).all()


def interval_world(n=300, seed=3):
    """Sintetico: `n` segnali sparsi nel test predittivo dal primo lunedì, con un vantaggio medio positivo."""
    rng = np.random.default_rng(seed)
    signal_ms = np.sort(rng.integers(ms("2025-08-04 00:00:00"), TEST_END_MS, size=n)).astype(np.int64)
    return signal_ms, rng.normal(0.02, 0.05, size=n)


def test_paired_comparison_uses_the_test_period_as_one_block_layout():
    # il 1° agosto 2025 è venerdì: primo blocco di due giorni (ven-sab), conservato anche se vuoto
    signal_ms, values = interval_world()
    comparison = paired_comparison("candidato", values, signal_ms, (1,), ADVANTAGE_READINGS)
    layout = block_layout(TEST_BOUNDARIES, 1)
    assert layout.start_ms[0] == DEV_END_MS and layout.start_ms[1] == ms("2025-08-03 00:00:00")
    assert len(layout.start_ms) == 27 and layout.counts == [27]  # il test è un solo periodo
    assert assign_blocks(layout, signal_ms).min() == 1  # nessun segnale nel primo blocco, che resta
    assert comparison.name == "candidato"
    assert comparison.intervals == (block_interval(values, assign_blocks(layout, signal_ms), layout),)


def test_paired_comparison_follows_one_generator_seeded_42():  # ricostruisce le estrazioni con default_rng(42)
    signal_ms, values = interval_world()
    block = assign_blocks(block_layout(TEST_BOUNDARIES, 1), signal_ms)  # 27 blocchi, il primo vuoto
    sums = np.bincount(block, weights=values, minlength=27)
    sizes = np.bincount(block, minlength=27)
    rng = np.random.default_rng(42)
    means = []
    for _ in range(10_000):
        drawn = rng.integers(0, 27, size=27)  # senza strati: tutti i 27 blocchi, un solo generatore
        means.append(sums[drawn].sum() / sizes[drawn].sum())
    lower, upper = np.percentile(means, (2.5, 97.5))
    (interval,) = paired_comparison("candidato", values, signal_ms, (1,), ADVANTAGE_READINGS).intervals
    assert interval == BlockInterval(1, float(values.mean()), float(lower), float(upper), 0)


def scripted_intervals(monkeypatch, by_weeks):
    """Sostituisce `block_interval` con intervalli decisi a mano, uno per durata."""

    def fake(values, block, layout, *args, **kwargs):
        return by_weeks[layout.weeks]

    monkeypatch.setattr(predictive_test, "block_interval", fake)


def test_paired_comparison_has_one_interval_per_duration_and_flags_disagreement(monkeypatch):
    # durate (1, 2) sintetiche: il limite inferiore è sopra zero a una durata e non all'altra
    signal_ms, values = interval_world()
    real = paired_comparison("candidato", values, signal_ms, (1, 2), ADVANTAGE_READINGS)
    assert [i.weeks for i in real.intervals] == [1, 2]
    assert real.readings == tuple(interval_reading(i, ADVANTAGE_READINGS) for i in real.intervals)
    assert real.readings == ("vantaggio supportato", "vantaggio supportato") and not real.duration_dependent
    scripted_intervals(
        monkeypatch, {1: BlockInterval(1, 0.01, 0.002, 0.02, 0), 2: BlockInterval(2, 0.01, -0.001, 0.02, 0)}
    )
    split = paired_comparison("candidato", values, signal_ms, (1, 2), ADVANTAGE_READINGS)
    assert split.readings == ("vantaggio supportato", "inconcludente") and split.duration_dependent


def test_paired_comparison_ignores_an_incomplete_interval_when_flagging_disagreement(monkeypatch):
    # valori sintetici: un intervallo senza estrazioni definite non è una lettura diversa, è un confronto incompleto
    signal_ms, values = interval_world()
    nan = float("nan")
    scripted_intervals(
        monkeypatch, {1: BlockInterval(1, 0.01, 0.002, 0.02, 0), 2: BlockInterval(2, 0.01, nan, nan, 10_000)}
    )
    comparison = paired_comparison("candidato", values, signal_ms, (1, 2), ADVANTAGE_READINGS)
    assert comparison.readings == ("vantaggio supportato", INCOMPLETE) and not comparison.duration_dependent
    assert paired_comparison("candidato", values, signal_ms, (2,), ADVANTAGE_READINGS).readings == (INCOMPLETE,)


def test_paired_comparison_rejects_signals_outside_the_test_period():
    # valori sintetici: un segnale prima del confine iniziale non ha un blocco
    with pytest.raises(ValueError, match="fuori"):
        paired_comparison("candidato", np.array([0.1]), np.array([DEV_END_MS - 1]), (1,), ADVANTAGE_READINGS)


# ---- Test predittivo completo: classifica, vantaggi e confronto base/trend (criteri 3 e 4; D6, D8, D9) -----


@pytest.fixture(scope="module")
def informative_trend():
    """Sintetico: `world()` sul periodo del test predittivo, con il trend giornaliero quasi uguale all'esito.

    Così ogni versione con trend ha un Brier più basso della base della sua famiglia.
    """
    features, outcomes = world(TEST_BOUNDARIES, per_period=200)
    noise = np.random.default_rng(5).normal(0, 0.1, len(outcomes.outcome))
    features.daily_trend_pips[:] = outcomes.outcome + noise
    return features, outcomes, build_predictive_test(features, outcomes, load_model_specs(), (1,))


def test_predictive_test_uses_the_models_already_trained(informative_trend, monkeypatch):
    features, outcomes, result = informative_trend
    trained = list(result.fits.values())
    monkeypatch.setattr(predictive_test, "fit_predictive_model", lambda *_: pytest.fail("riaddestramento"))
    again = build_predictive_test(features, outcomes, load_model_specs(), (1,), trained=trained)
    assert again.brier == result.brier and list(again.fits.values()) == trained
    with pytest.raises(ValueError, match="non sono quelli del test predittivo"):
        build_predictive_test(features, outcomes, load_model_specs(), (1,), trained=trained[1:])


def test_predictive_test_scores_every_model_and_both_references(informative_trend):
    features, outcomes, result = informative_trend
    specs = load_model_specs()
    assert list(result.fits) == [s.key for s in specs]
    assert result.counts == predictive_counts(outcomes)
    test = (outcomes.signal_ms >= DEV_END_MS) & (outcomes.signal_ms < TEST_END_MS)
    assert result.signal_ms.tolist() == outcomes.signal_ms[test].tolist()
    assert result.labels.tolist() == outcomes.outcome[test].tolist()
    assert np.array_equal(
        result.references["reference"], reference_probabilities(outcomes, DEV_END_MS, result.signal_ms)
    )
    assert np.array_equal(
        result.references["band reference"], band_reference_probabilities(outcomes, DEV_END_MS, result.signal_ms)
    )
    probabilities = {**{k: f.probabilities for k, f in result.fits.items()}, **result.references}
    assert list(result.brier) == [*KEYS, "reference", "band reference"]
    for key, p in probabilities.items():
        assert result.brier[key] == signal_errors(p, result.labels).mean()
        assert np.array_equal(result.contributions[key], outcome_contributions(p, result.labels))


def test_ranking_keeps_only_candidates(informative_trend):
    _, _, result = informative_trend
    candidates = {"logistic", "boosting", "mlp"}
    assert {key for _, key, _ in result.ranking} == candidates and len(result.ranking) == 3
    assert result.ranking == ranking({key: result.brier[key] for key in KEYS[:3]})


def test_trend_difference_never_changes_the_ranking(informative_trend):
    _, _, result = informative_trend
    for family in FAMILIES:  # premessa: il trend batte la base in ogni famiglia
        assert result.brier[f"{family} trend"] < result.brier[family]
    assert [key for _, key, _ in result.ranking] == sorted(KEYS[:3], key=result.brier.get)


def test_advantages_are_reference_minus_each_candidate(informative_trend):
    _, _, result = informative_trend
    assert list(result.advantages) == KEYS[:3]
    for key, comparison in result.advantages.items():
        values = advantage_series(result.references["reference"], result.fits[key].probabilities, result.labels)
        assert comparison == paired_comparison(comparison.name, values, result.signal_ms, (1,), ADVANTAGE_READINGS)
        assert comparison.intervals[0].mean == pytest.approx(result.brier["reference"] - result.brier[key])


def test_secondary_comparisons_are_base_minus_trend_of_their_family(informative_trend):
    _, _, result = informative_trend
    assert list(result.secondary) == ["boosting trend", "mlp trend"]
    for key, comparison in result.secondary.items():
        base = key.split()[0]
        values = signal_errors(result.fits[base].probabilities, result.labels) - signal_errors(
            result.fits[key].probabilities, result.labels
        )
        assert comparison == paired_comparison(comparison.name, values, result.signal_ms, (1,), TREND_READINGS)
        assert comparison.intervals[0].mean == pytest.approx(result.brier[base] - result.brier[key])
        assert comparison.readings == ("trend supportato",)  # base − trend positivo: il trend prevede meglio


def test_trend_differences_cover_the_three_families(informative_trend):
    _, _, result = informative_trend
    assert list(result.trend_differences) == list(FAMILIES)
    for family in FAMILIES:
        assert result.trend_differences[family] == result.brier[family] - result.brier[f"{family} trend"]
    assert "logistic trend" not in result.secondary  # la logistica con trend ha la differenza, non l'intervallo


def test_predictive_test_needs_both_versions_of_every_family(informative_trend):
    features, outcomes, _ = informative_trend
    specs = tuple(s for s in load_model_specs() if s.key != "logistic trend")
    with pytest.raises(ValueError, match="logistic: versione trend mancante o ripetuta"):
        build_predictive_test(features, outcomes, specs, (1,))
    repeated = (*load_model_specs(), dataclasses.replace(load_model_specs()[0], key="logistic bis"))
    with pytest.raises(ValueError, match="logistic: versione base mancante o ripetuta"):
        build_predictive_test(features, outcomes, repeated, (1,))


@pytest.mark.parametrize("field", ["labels", "signal_ms"])
def test_predictive_test_rejects_models_that_see_different_test_labels(informative_trend, monkeypatch, field):
    features, outcomes, result = informative_trend

    def fit(spec, *args):  # sintetico: l'MLP con trend vede un'etichetta, o un istante, diversi
        fit = result.fits[spec.key]
        if spec.key == "mlp trend":
            values = getattr(fit, field).copy()
            values[0] = (values[0] + 1) % 3 if field == "labels" else values[0] + 1
            fit = dataclasses.replace(fit, **{field: values})
        return fit

    monkeypatch.setattr(predictive_test, "fit_predictive_model", fit)
    with pytest.raises(ValueError, match="mlp trend: segnali o esiti del test diversi da quelli di logistic"):
        build_predictive_test(features, outcomes, load_model_specs(), (1,))


def comparison(name, readings, *intervals, dependent=False):
    """Sintetico: un confronto con intervalli e letture scritti a mano."""
    return PairedComparison(name, intervals, readings, dependent)


def test_conclusion_combines_the_readings_of_the_durations():
    # valori sintetici
    # riga 210: «Sosteniamo una conclusione solo se entrambi gli intervalli la supportano.»
    one, two = BlockInterval(1, 0.01, 0.002, 0.02, 0), BlockInterval(2, 0.01, 0.001, 0.02, 0)
    gap = BlockInterval(2, 0.01, float("nan"), float("nan"), 10_000)
    agree = comparison("a", ("vantaggio supportato", "vantaggio supportato"), one, two)
    assert conclusion(agree) == "vantaggio supportato"
    split = comparison("a", ("vantaggio supportato", "inconcludente"), one, two, dependent=True)
    assert conclusion(split) == "dipende dalla durata"
    missing = comparison("a", ("vantaggio supportato", INCOMPLETE), one, gap)
    assert conclusion(missing) == "confronto incompleto"
    both = comparison("a", ("vantaggio supportato", "inconcludente", INCOMPLETE), one, two, gap, dependent=True)
    assert conclusion(both) == "dipende dalla durata; confronto incompleto"
    assert conclusion(comparison("a", ())) == "confronto incompleto"  # nessuna durata: nessun intervallo


def test_ranking_table_reports_every_reading_even_when_unfavourable(informative_trend):
    _, _, result = informative_trend
    # letture sintetiche, scritte a mano: sfavorevoli, inconcludenti, incomplete, dipendenti dalla durata
    nan = float("nan")
    worse = BlockInterval(1, -0.01, -0.02, -0.005, 0)
    advantages = {
        "logistic": comparison("riferimento − logistic", ("favorisce il riferimento",), worse),
        "boosting": comparison("riferimento − boosting", ("inconcludente",), BlockInterval(1, 0.0, -0.01, 0.01, 0)),
        "mlp": comparison("riferimento − mlp", (INCOMPLETE,), BlockInterval(1, 0.0, nan, nan, 10_000)),
    }
    secondary = {
        "boosting trend": comparison("boosting − boosting trend", ("favorisce la base",), worse),
        "mlp trend": comparison(
            "mlp − mlp trend",
            ("trend supportato", "inconcludente"),
            BlockInterval(1, 0.01, 0.002, 0.02, 0),
            BlockInterval(2, 0.01, -0.001, 0.02, 0),
            dependent=True,
        ),
    }
    shown = dataclasses.replace(result, advantages=advantages, secondary=secondary)
    table = ranking_table(shown)
    lines = table.splitlines()
    rows = [
        "| logistic | 1 | -0.01000 | -0.02000 | -0.00500 | 0 | favorisce il riferimento | favorisce il riferimento |",
        "| boosting | 1 | 0.00000 | -0.01000 | 0.01000 | 0 | inconcludente | inconcludente |",
        "| mlp | 1 | 0.00000 | nan | nan | 10000 | confronto incompleto | confronto incompleto |",
        "| boosting trend | 1 | -0.01000 | -0.02000 | -0.00500 | 0 | favorisce la base | favorisce la base |",
        "| mlp trend | 1 | 0.01000 | 0.00200 | 0.02000 | 0 | trend supportato | dipende dalla durata |",
        "| mlp trend | 2 | 0.01000 | -0.00100 | 0.02000 | 0 | inconcludente | dipende dalla durata |",
    ]
    for row in rows:
        assert row in lines
    # classifica, Brier e contributi degli otto previsori, conteggi e differenze base − trend
    for place, key, brier in result.ranking:
        assert f"| {place} | {key} | {brier:.5f} |" in lines
    labels = {
        "candidate": "candidato",
        "secondary": "candidato secondario",
        "trend_difference": "differenza base − trend",
    }
    roles = {key: labels[fit.spec.role] for key, fit in result.fits.items()}
    for key in [*KEYS, "reference", "band reference"]:
        c = result.contributions[key]
        role = roles.get(key, "riferimento")
        assert f"| {key} | {role} | {result.brier[key]:.5f} | {c[0]:.5f} | {c[1]:.5f} | {c[2]:.5f} |" in lines
    counts = result.counts
    assert (
        f"| {counts.evaluable} | {counts.outcomes[0]} | {counts.outcomes[1]} | {counts.outcomes[2]} "
        f"| {counts.indeterminate} | {counts.first_quote} | {counts.first_quote_share:.5f} |"
    ) in lines
    for family in FAMILIES:
        assert f"| {family} | {result.trend_differences[family]:.5f} |" in lines
