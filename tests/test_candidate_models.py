import numpy as np
import pytest
from synth import BOUNDARIES, synthetic_choice, world

from forex_prediction.boosting import select_configuration as select_boosting
from forex_prediction.boosting import validate_boosting
from forex_prediction.candidate_models import (
    SECONDARY_CANDIDATES,
    QuarterModel,
    candidate_models,
    model_at,
    model_key,
)
from forex_prediction.logistic import select_c, validate_logistic
from forex_prediction.mlp import select_configuration as select_mlp
from forex_prediction.mlp import validate_mlp
from forex_prediction.walkforward import feature_matrix, validation_mask

KEYS = ["logistic", "boosting", "mlp", "boosting trend", "mlp trend"]


ALL_BASE = {"logistic": "base", "boosting": "base", "mlp": "base"}


@pytest.fixture(scope="module")
def trained():
    # sintetico: due trimestri di `world()`, walk-forward completo delle tre famiglie
    features, outcomes = world(per_period=200)
    return (
        features,
        outcomes,
        validate_logistic(features, outcomes, BOUNDARIES),
        validate_boosting(features, outcomes, BOUNDARIES),
        validate_mlp(features, outcomes, BOUNDARIES),
    )


def _selected_probabilities(family, version, logistic, boosting, mlp):
    """Probabilità per trimestre della run selezionata, come le legge `paired_scores` (D5)."""
    if family == "logistic":
        return [q.probabilities for q in select_c(logistic[version]).quarters]
    if family == "boosting":
        run = select_boosting(boosting[version])
        return [q.probabilities[run.n_estimators] for q in run.quarters]
    run = select_mlp(mlp.runs[version])
    return [q.probabilities[run.epochs] for q in run.quarters]


def test_candidate_models_reproduce_the_selected_run(trained):
    features, outcomes, logistic, boosting, mlp = trained
    models = candidate_models(synthetic_choice(ALL_BASE), logistic, boosting, mlp, BOUNDARIES)
    assert list(models) == KEYS
    for key, quarters in models.items():
        family, version = quarters[0].family, quarters[0].version
        expected = _selected_probabilities(family, version, logistic, boosting, mlp)
        X = feature_matrix(features, version)  # feature grezze della versione, non standardizzate
        assert len(quarters) == len(expected) == len(BOUNDARIES) - 1
        for model, start, end, probabilities in zip(quarters, BOUNDARIES[:-1], BOUNDARIES[1:], expected):
            assert (model.quarter_start_ms, model.quarter_end_ms) == (start, end)
            X_raw_val = X[validation_mask(outcomes, start, end)]
            assert np.array_equal(model.predict(X_raw_val), probabilities), (key, start)


def test_candidate_models_keys_and_versions(trained):
    _, _, logistic, boosting, mlp = trained
    models = candidate_models(synthetic_choice(ALL_BASE), logistic, boosting, mlp, BOUNDARIES)
    assert list(models) == KEYS
    assert [models[k][0].version for k in KEYS] == ["base", "base", "base", "trend", "trend"]
    assert [models[k][0].family for k in KEYS] == ["logistic", "boosting", "mlp", "boosting", "mlp"]
    assert all(isinstance(m, QuarterModel) for quarters in models.values() for m in quarters)
    assert SECONDARY_CANDIDATES == (("boosting", "trend"), ("mlp", "trend"))


def test_model_key_names_the_version_only_off_the_ranked_candidate():
    choice = synthetic_choice(ALL_BASE)
    assert model_key("logistic", "base", choice) == "logistic"
    assert model_key("boosting", "trend", choice) == "boosting trend"


def test_secondary_equal_to_the_ranked_candidate_raises(trained):
    _, _, logistic, boosting, mlp = trained
    with pytest.raises(ValueError, match="boosting"):
        candidate_models(synthetic_choice({**ALL_BASE, "boosting": "trend"}), logistic, boosting, mlp, BOUNDARIES)


def _quarter(start, end):
    return QuarterModel("logistic", "base", start, end, lambda X: X)


def test_model_at_picks_the_quarter_and_rejects_outside():
    # sintetico: tre trimestri contigui [10, 20), [20, 30), [30, 40)
    models = [_quarter(10, 20), _quarter(20, 30), _quarter(30, 40)]
    assert model_at(models, 20) is models[1]  # il confine va al trimestre che inizia lì
    assert model_at(models, 10) is models[0]
    assert model_at(models, 39) is models[2]
    with pytest.raises(ValueError, match="fuori dai trimestri"):
        model_at(models, 9)
    with pytest.raises(ValueError, match="fuori dai trimestri"):
        model_at(models, 40)
