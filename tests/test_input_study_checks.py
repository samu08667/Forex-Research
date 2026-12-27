"""Controlli bloccanti comuni agli script di analisi (issue #61). Tutti i valori sono sintetici."""

import copy
import importlib.util
from dataclasses import replace

import pytest
from synth import DAY_MS, SUNDAY_MS, WEEK_MS, calibration_scores, probability_rows

from forex_prediction.input_study_checks import FULL, outcome_problems, problems
from forex_prediction.outcomes import Outcome
from forex_prediction.paths import PROJECT_ROOT
from forex_prediction.predictive_comparisons import aligned_scores
from forex_prediction.predictive_test import REFERENCE_KEYS

_SPEC = importlib.util.spec_from_file_location("calibration_script", PROJECT_ROOT / "scripts" / "calibration.py")
calibration_script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(calibration_script)

U, L, E = Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY
MODELS = ("logistic", "boosting", "mlp")
LABELS = {"validation": [U, L, E], "predictive": [U, L], "economic": [U, E]}
ROW = (0.25, 0.25, 0.5)  # Brier 0,875 su un tocco e 0,375 su una scadenza; contributo della scadenza 0,25 sui tocchi
BOUNDARIES = [SUNDAY_MS, SUNDAY_MS + WEEK_MS]
VALIDATION_BRIER = 0.70833  # (0,875 + 0,875 + 0,375) / 3
PARAMETERS = {
    "logistic": {"c": 1.0},
    "boosting": {"depth": 3, "n_estimators": 100},
    "mlp": {"hidden": 16, "epochs": 25},
}
EXPECTED = {
    "logistic": {"brier": {"base": [VALIDATION_BRIER] * 3}, "selected_c": {"base": 1.0}},
    "boosting": {"brier": {"base": [[VALIDATION_BRIER] * 3] * 3}, "selected": {"base": [3, 100]}},
    "mlp": {
        "brier": {"base": {"16": [VALIDATION_BRIER] * 3}},
        "epochs": {"base": {"16": [10, 25, 50]}},
        "selected": {"base": [16, 25]},
    },
    "brier": {"signals": 3},
    "outcomes": [[1, 0, 1], [0, 1, 0]],
    "reconciliation": {"admitted": [2, 1]},
    "predictive_ranking": {
        "brier": dict.fromkeys(MODELS, 0.875),
        "contributions": {name: [0.3125, 0.3125, 0.25] for name in (*MODELS, *REFERENCE_KEYS)},
    },
    "predictive_signals": {"counts": {"evaluable": 2, "outcomes": [1, 1, 0], "indeterminate": 0}},
    "economic_signals": {"counts": {"evaluable": 2, "outcomes": [1, 0, 1], "indeterminate": 0}},
}
# Dove sta il numero di segnali registrato di ogni periodo.
SIGNAL_KEYS = [
    ("validation", ("brier",), "signals"),
    ("predictive", ("predictive_signals", "counts"), "evaluable"),
    ("economic", ("economic_signals", "counts"), "evaluable"),
]


def common_archive(**changed):
    """I cinque previsori dei tre periodi; `changed` sostituisce gli esiti di un periodo."""
    return {
        period: calibration_scores(
            [SUNDAY_MS + k * DAY_MS for k in range(len(labels))], labels, [ROW] * len(labels), BOUNDARIES
        )
        for period, labels in (LABELS | changed).items()
    }


def study_archive(**changed):
    """Le tre famiglie con tutte le feature, sugli stessi segnali di `common_archive`."""
    found = {}
    for period, scores in common_archive(**changed).items():
        rows = probability_rows(*[ROW] * len(scores.labels))
        found[period] = {
            family: aligned_scores({FULL: (scores.signal_ms, scores.labels, rows)}, BOUNDARIES) for family in MODELS
        }
    return found


def test_matching_archives_pass_every_check():
    assert FULL == "all inputs"
    assert outcome_problems(EXPECTED, common_archive()) == []
    assert problems(EXPECTED, PARAMETERS, common_archive(), study_archive()) == []
    assert calibration_script.problems(EXPECTED, common_archive()) == []


@pytest.mark.parametrize(
    ("period", "labels", "message"),
    [
        ("validation", [U, U, E], "validation: outcomes [2, 0, 1], recorded [1, 1, 1]"),
        ("predictive", [L, L], "predictive: outcomes [0, 2, 0], recorded [1, 1, 0]"),
        ("economic", [L, E], "economic: outcomes [0, 1, 1], recorded [1, 0, 1]"),
    ],
)
def test_an_exchanged_outcome_is_reported_with_the_same_number_of_signals(period, labels, message):
    assert outcome_problems(EXPECTED, common_archive(**{period: labels})) == [message]


@pytest.mark.parametrize(("period", "path", "key"), SIGNAL_KEYS)
def test_another_number_of_signals_is_one_line(period, path, key):
    expected = copy.deepcopy(EXPECTED)
    section = expected
    for name in path:
        section = section[name]
    section[key] += 5
    recorded = len(LABELS[period]) + 5
    assert outcome_problems(expected, common_archive()) == [
        f"{period}: {len(LABELS[period])} signals, recorded {recorded}"
    ]


def test_the_same_change_in_both_archives_is_found_only_by_the_outcome_check():
    originals, study = common_archive(economic=[L, E]), study_archive(economic=[L, E])
    assert problems(EXPECTED, PARAMETERS, originals, study) == []
    assert outcome_problems(EXPECTED, originals) == ["economic: outcomes [0, 1, 1], recorded [1, 0, 1]"]


def test_a_different_probability_names_the_field():
    originals = common_archive()
    probabilities = originals["economic"].probabilities | {"mlp": probability_rows(ROW, (0.25, 0.5, 0.25))}
    originals["economic"] = replace(originals["economic"], probabilities=probabilities)
    assert problems(EXPECTED, PARAMETERS, originals, study_archive()) == [
        "economic mlp: probabilities differ from the common archive"
    ]


def test_calibration_problems_keep_their_messages_and_order():
    expected = copy.deepcopy(EXPECTED)
    expected["brier"]["signals"] = 4
    expected["predictive_ranking"]["contributions"]["mlp"][E] = 0.25001
    expected["predictive_ranking"]["contributions"][REFERENCE_KEYS[1]][E] = 0.24999
    assert calibration_script.problems(expected, common_archive(economic=[L, E])) == [
        "validation: 3 signals, recorded 4",
        "economic: outcomes [0, 1, 1], recorded [1, 0, 1]",
        "mlp: expiry contribution 0.25000, recorded 0.25001",
        "band: expiry contribution 0.25000, recorded 0.24999",
    ]
