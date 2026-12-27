"""Controlli bloccanti di `scripts/input_study.py`. Tutti i valori sono sintetici."""

import copy
import importlib.util
from dataclasses import replace

import numpy as np
import pytest
from synth import SUNDAY_MS, WEEK_MS, probability_rows

from forex_prediction.outcomes import Outcome
from forex_prediction.paths import PROJECT_ROOT
from forex_prediction.predictive_comparisons import aligned_scores

_SPEC = importlib.util.spec_from_file_location("input_study_script", PROJECT_ROOT / "scripts" / "input_study.py")
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)

FAMILIES = ("logistic", "boosting", "mlp")
PERIODS = ("validation", "predictive", "economic")
SELECTED = {
    "logistic": {"c": 1.0},
    "boosting": {"depth": 3, "n_estimators": 100},
    "mlp": {"hidden": 16, "epochs": 25},
}
# Ogni griglia ha 0,5, il Brier vero delle serie sintetiche, nel punto scelto e un minimo più basso altrove.
EXPECTED = {
    "logistic": {"brier": {"base": [0.1, 0.5, 0.9]}, "selected_c": {"base": 1.0}},
    "boosting": {
        "brier": {"base": [[0.1, 0.9, 0.9], [0.9, 0.5, 0.9], [0.9, 0.9, 0.9]]},
        "selected": {"base": [3, 100]},
    },
    "mlp": {
        "brier": {"base": {"8": [0.1, 0.9, 0.9], "16": [0.9, 0.5, 0.9]}},
        "epochs": {"base": {"8": [10, 25, 50], "16": [10, 25, 50]}},
        "selected": {"base": [16, 25]},
    },
    "brier": {"signals": 2},
    "outcomes": [[2, 0, 0]],
    "reconciliation": {"admitted": [2]},
    "predictive_ranking": {"brier": dict.fromkeys(FAMILIES, 0.5)},
    "predictive_signals": {"counts": {"evaluable": 2, "outcomes": [2, 0, 0], "indeterminate": 0}},
    "economic_signals": {"counts": {"evaluable": 2, "outcomes": [2, 0, 0], "indeterminate": 0}},
}


def scores(names):
    """Due segnali con esito superiore e probabilità (0,5, 0,5, 0) per ogni nome: Brier 0,5."""
    signal_ms, labels = np.array([SUNDAY_MS, SUNDAY_MS + 1]), np.array([Outcome.UPPER, Outcome.UPPER])
    rows = probability_rows((0.5, 0.5, 0.0), (0.5, 0.5, 0.0))
    return aligned_scores({name: (signal_ms, labels, rows.copy()) for name in names}, [SUNDAY_MS, SUNDAY_MS + WEEK_MS])


def problems(expected=EXPECTED, parameters=SELECTED, originals=None):
    families = {period: {family: scores(["all inputs"]) for family in FAMILIES} for period in PERIODS}
    originals = originals or {period: scores(FAMILIES) for period in PERIODS}
    return script.problems(expected, parameters, originals, families)


def test_matching_values_have_no_problems():
    assert problems() == []


def test_recorded_briers_are_those_of_the_selected_parameters():
    assert script.recorded_briers(EXPECTED)["validation"] == dict.fromkeys(FAMILIES, 0.5)


def test_other_parameters_are_reported():
    found = problems(parameters={**SELECTED, "logistic": {"c": 0.1}})
    assert len(found) == 1
    assert found[0].startswith("parameters {'logistic': {'c': 0.1}")


@pytest.mark.parametrize(
    ("period", "path"),
    [
        ("validation", ("brier", "signals")),
        ("predictive", ("predictive_signals", "counts", "evaluable")),
        ("economic", ("economic_signals", "counts", "evaluable")),
    ],
)
def test_another_number_of_signals_is_reported(period, path):
    expected = copy.deepcopy(EXPECTED)
    section = expected
    for key in path[:-1]:
        section = section[key]
    section[path[-1]] = 3
    assert problems(expected) == [f"{period} {family}: 2 signals, recorded 3" for family in FAMILIES]


def test_another_recorded_brier_is_reported():
    expected = copy.deepcopy(EXPECTED)
    expected["mlp"]["brier"]["base"]["16"][1] = 0.50001
    expected["predictive_ranking"]["brier"]["boosting"] = 0.49999
    assert problems(expected) == [
        "validation mlp: Brier 0.5, recorded 0.50001",
        "predictive boosting: Brier 0.5, recorded 0.49999",
    ]


def test_a_single_different_bit_is_reported():
    originals = {period: scores(FAMILIES) for period in PERIODS}
    originals["economic"].probabilities["boosting"][1, 0] = np.nextafter(0.5, 1)
    assert problems(originals=originals) == ["economic boosting: probabilities differ from the common archive"]


@pytest.mark.parametrize(("field", "name"), [("signal_ms", "signal times"), ("labels", "outcomes")])
def test_other_signals_or_outcomes_are_reported(field, name):
    originals = {period: scores(FAMILIES) for period in PERIODS}
    values = getattr(originals["predictive"], field)
    originals["predictive"] = replace(originals["predictive"], **{field: values + np.array([0, 1])})
    assert problems(originals=originals) == [
        f"predictive {family}: {name} differ from the common archive" for family in FAMILIES
    ]


def test_main_stops_without_writing_when_a_check_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(script, "OUTPUT", tmp_path / "results.md")
    monkeypatch.setattr(script, "read_archive", lambda path: ("abc", {}))
    monkeypatch.setattr(script, "read_study", lambda path: ("abc", {}, {}))
    for name in ("period_scores", "study_scores"):
        monkeypatch.setattr(script, name, lambda *args: None)
    monkeypatch.setattr(script, "problems", lambda *args: ["mlp: diverso"])
    with pytest.raises(SystemExit, match="nessun file scritto:\nmlp: diverso"):
        script.main()
    assert not (tmp_path / "results.md").exists()


@pytest.mark.parametrize(
    ("error", "message"),
    [(FileNotFoundError("assente"), "assente\nRilancia .*build_input_study"), (ValueError("vecchio"), "^vecchio$")],
)
def test_main_says_which_archive_to_rebuild(monkeypatch, error, message):
    def unreadable(path):
        raise error

    monkeypatch.setattr(script, "read_archive", unreadable)
    with pytest.raises(SystemExit, match=message):
        script.main()
