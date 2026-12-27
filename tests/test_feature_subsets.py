"""Addestramento con un sottoinsieme delle feature di base. Tutti i dati di questo file sono sintetici."""

from dataclasses import replace

import numpy as np
import pytest
from synth import BOUNDARIES, world

from forex_prediction.boosting import fit_quarter as fit_boosting_quarter
from forex_prediction.feature_subsets import INPUT_SETS, ZERO_DISTANCE, input_matrix, subset_forecast
from forex_prediction.features import BASE_COLUMNS
from forex_prediction.logistic import fit_logistic, walk_forward
from forex_prediction.mlp import fit_quarter as fit_mlp_quarter
from forex_prediction.mlp import validate_combination
from forex_prediction.predictive_comparisons import aligned_scores
from forex_prediction.predictive_test import ModelSpec, fit_predictive_model

PARAMETERS = {
    "logistic": {"c": 0.1},
    "boosting": {"depth": 2, "n_estimators": 50},
    "mlp": {"hidden": 8, "epochs": 25},
}


def original_validation(family, features, outcomes):
    """Istanti, esiti e probabilità dei trimestri, dalle funzioni di validazione della famiglia."""
    if family == "logistic":
        quarters = walk_forward(features, outcomes, "base", 0.1, BOUNDARIES).quarters
        found = [q.probabilities for q in quarters]
    elif family == "boosting":
        periods = zip(BOUNDARIES[:-1], BOUNDARIES[1:])
        quarters = [fit_boosting_quarter(features, outcomes, "base", 2, start, end) for start, end in periods]
        found = [q.probabilities[50] for q in quarters]
    else:  # la rete passa da 10, 25 e 50 epoche: contano le previsioni a 25
        quarters = validate_combination(features, outcomes, "base", 8, BOUNDARIES)[0][0].quarters
        found = [q.probabilities[25] for q in quarters]
    return (
        np.concatenate([q.signal_ms for q in quarters]),
        np.concatenate([q.labels for q in quarters]),
        np.concatenate(found),
    )


def assert_identical(forecast, original):
    """Stessi istanti, esiti e probabilità, bit per bit."""
    for ours, theirs in zip(forecast, original, strict=True):
        assert (ours.dtype, ours.shape) == (theirs.dtype, theirs.shape)
        assert ours.tobytes() == theirs.tobytes()


@pytest.mark.parametrize("family", PARAMETERS)
def test_all_inputs_reproduce_the_original_models_bit_for_bit(family):
    features, outcomes = world(per_period=300)
    outcomes.outcome[[350, 700]] = -1  # un segnale indeterminato per trimestre: fuori da addestramento e valutazione
    parameters = PARAMETERS[family]
    validation = subset_forecast(features, outcomes, family, "all inputs", parameters, BOUNDARIES)
    assert len(validation[0]) == 598
    assert_identical(validation, original_validation(family, features, outcomes))
    test = subset_forecast(features, outcomes, family, "all inputs", parameters, BOUNDARIES[1:])
    spec = ModelSpec(family, family, "base", "candidate", BASE_COLUMNS, parameters)
    fit = fit_predictive_model(spec, features, outcomes, BOUNDARIES[1:])
    assert_identical(test, (fit.signal_ms, fit.labels, fit.probabilities))


def test_input_sets_take_their_columns_in_the_original_order():
    # posizioni in m15_change, m15_range, distance, sydney, tokyo, london, newyork
    positions = {
        "all inputs": [0, 1, 2, 3, 4, 5, 6],
        "without distance": [0, 1, 3, 4, 5, 6],
        "sessions": [3, 4, 5, 6],
        "sessions and distance": [2, 3, 4, 5, 6],
        "without change": [1, 2, 3, 4, 5, 6],
        "without range": [0, 2, 3, 4, 5, 6],
        "recent prices and distance": [0, 1, 2],
        "recent prices": [0, 1],
    }
    assert list(INPUT_SETS) == list(positions)
    features, _ = world()
    for name, expected in positions.items():
        X, columns = input_matrix(features, name)
        assert columns == tuple(BASE_COLUMNS[k] for k in expected)
        assert np.array_equal(X, features.base()[:, expected])


def test_forecasts_depend_only_on_the_inputs_of_their_set():
    features, outcomes = world()
    noise = np.random.default_rng(1).normal(size=len(features.signal_ms))

    def forecasts(table):
        return {name: subset_forecast(table, outcomes, "logistic", name, {"c": 0.1}, BOUNDARIES) for name in INPUT_SETS}

    before = forecasts(features)
    assert list(aligned_scores(before, BOUNDARIES).errors) == list(INPUT_SETS)
    for column in ("m15_change", "m15_range", "distance"):
        after = forecasts(replace(features, **{f"{column}_pips": noise}))
        changed = {name for name in INPUT_SETS if not np.array_equal(before[name][2], after[name][2])}
        assert changed == {name for name, columns in INPUT_SETS.items() if column in columns}


@pytest.mark.parametrize("family", PARAMETERS)
def test_sessions_alone_need_no_standardization(family):
    features, outcomes = world()
    arguments = (outcomes, family, "sessions", PARAMETERS[family], BOUNDARIES[1:])
    signal_ms, _, found = subset_forecast(features, *arguments)
    flags = features.sessions[np.searchsorted(features.signal_ms, signal_ms)]
    patterns, first, group = np.unique(flags, axis=0, return_index=True, return_inverse=True)
    np.testing.assert_allclose(found, found[first][group], rtol=0, atol=1e-12)  # una previsione per combinazione
    assert len(np.unique(found.round(9), axis=0)) > len(patterns) / 2
    noise = np.random.default_rng(1).normal(size=(3, len(features.signal_ms)))
    without_prices = replace(features, m15_change_pips=noise[0], m15_range_pips=noise[1], distance_pips=noise[2])
    assert np.array_equal(subset_forecast(without_prices, *arguments)[2], found)


def test_unknown_family_is_an_error():
    with pytest.raises(ValueError, match="'forest' sconosciuta"):
        subset_forecast(*world(), "forest", "sessions", {}, BOUNDARIES)


def test_subset_standardizes_its_pip_columns_on_the_training_rows():
    features, outcomes = world()
    _, _, found = subset_forecast(features, outcomes, "logistic", "sessions and distance", {"c": 0.1}, BOUNDARIES[1:])
    distance = features.distance_pips
    train = outcomes.known_ms < BOUNDARIES[1]
    scaled = (distance - distance[train].mean()) / distance[train].std()
    X = np.column_stack([scaled, features.sessions])
    model, _ = fit_logistic(X[train], outcomes.outcome[train].astype(np.int64), 0.1)
    evaluated = outcomes.signal_ms >= BOUNDARIES[1]
    np.testing.assert_allclose(found, model.predict_proba(X[evaluated]), rtol=0, atol=1e-12)


def test_zero_distance_keeps_seven_positions_and_removes_the_information():
    features, outcomes = world()
    control = subset_forecast(features, outcomes, "mlp", ZERO_DISTANCE, PARAMETERS["mlp"], BOUNDARIES[1:])
    # la rete originale a sette ingressi con la distanza standardizzata azzerata in addestramento e in valutazione
    quarter = fit_mlp_quarter(features, outcomes, "base", 8, *BOUNDARIES[1:])
    quarter.network.X[:, 2] = 0.0
    quarter.X_val[:, 2] = 0.0
    quarter.advance_to(25)
    assert_identical(control, (quarter.signal_ms, quarter.labels, quarter.probabilities[25]))
    dropped = subset_forecast(features, outcomes, "mlp", "without distance", PARAMETERS["mlp"], BOUNDARIES[1:])
    assert not np.array_equal(control[2], dropped[2])  # una posizione in meno cambia l'inizializzazione


def test_seed_changes_the_mlp():
    features, outcomes = world()
    arguments = (features, outcomes, "mlp", "sessions", PARAMETERS["mlp"], BOUNDARIES)
    default, same, other = (subset_forecast(*arguments, **seed)[2] for seed in ({}, {"seed": 42}, {"seed": 43}))
    assert np.array_equal(default, same)
    assert not np.array_equal(default, other)
