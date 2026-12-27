"""Confronti fra insiemi di feature e semi (issue #59 e #60): valori sintetici, calcolati a mano."""

import numpy as np
import pytest
from synth import SUNDAY_MS, WEEK_MS, probability_rows

from forex_prediction.analysis_archive import PREDICTIVE, VALIDATION
from forex_prediction.input_tables import (
    below_reference,
    boundary_samples,
    case_table,
    grid_position,
    grid_table,
    score_grid,
    seed_increases,
    seed_summary,
    seed_table,
    spans,
)
from forex_prediction.outcomes import Outcome
from forex_prediction.predictive_comparisons import aligned_scores

U, L, E = Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY
SURE = (1.0, 0.0, 0.0)  # Brier 0 su un superiore
HALF = (0.5, 0.5, 0.0)  # Brier 0,5 su un superiore
WRONG = (0.0, 1.0, 0.0)  # Brier 2 su un superiore


def upper_scores(**forecasts):
    """Due segnali con esito superiore; ogni previsore ha le sue due righe."""
    signal_ms, labels = np.array([SUNDAY_MS, SUNDAY_MS + 1]), np.array([U, U])
    found = {name: (signal_ms, labels, probability_rows(*rows)) for name, rows in forecasts.items()}
    return aligned_scores(found, [SUNDAY_MS, SUNDAY_MS + WEEK_MS])


def two_seeds():
    """Reti complete diverse: aumento 0,25 con il seme 42 e -0,5 con il 43, ciascuno contro la propria."""
    return {
        42: upper_scores(reduced=[HALF, SURE], full=[SURE, SURE]),
        43: upper_scores(reduced=[HALF, HALF], full=[WRONG, SURE]),
    }


def test_seed_increases_use_the_full_network_of_the_same_seed():
    assert seed_increases(two_seeds(), "reduced", "full").tolist() == [0.25, -0.5]


def test_seed_summary_counts_only_strictly_positive_increases():
    found = seed_summary(np.array([0.1, 0.0, -0.1, 0.2, 0.3]))
    assert found.mean == pytest.approx(0.1)
    assert found.spread == pytest.approx(0.158114, abs=5e-7)
    assert (found.lowest, found.highest, found.worse) == (-0.1, 0.3, 3)


def test_seed_table_has_every_seed_and_the_summary():
    lines = seed_table(two_seeds(), [("reduced", "full"), ("full", "reduced")]).splitlines()
    assert lines[0] == "| Difference | Seed 42 | Seed 43 | Mean | SD | Min | Max | Positive seeds |"
    # Media -0,125; deviazione campionaria 0,75 / radice di 2.
    assert (
        lines[2] == "| reduced minus full | +0.25000 | -0.50000 | -0.12500 | 0.53033 | -0.50000 | +0.25000 | 1 of 2 |"
    )
    assert lines[3].startswith("| full minus reduced | -0.25000 | +0.50000 |")


def test_case_table_counts_strictly_positive_cases_in_each_group():
    equal = {42: upper_scores(reduced=[HALF, HALF], full=[HALF, HALF])}
    table = case_table({"Period": [two_seeds()], "Boundary": [two_seeds(), equal, two_seeds()]}, [("reduced", "full")])
    assert table.splitlines() == [
        "| Difference | Period | Boundary |",
        "|---|---|---|",
        "| reduced minus full | 1 of 2 | 2 of 5 |",
    ]


def test_score_grid_has_a_row_per_input_set_and_a_column_per_family():
    grid = score_grid(
        {"mlp": upper_scores(a=[HALF, SURE], b=[WRONG, SURE]), 43: upper_scores(a=[SURE, SURE], b=[HALF, HALF])}
    )
    assert grid.splitlines() == [
        "| Inputs | mlp | 43 |",
        "|---|---|---|",
        "| a | 0.25000 | 0.00000 |",
        "| b | 1.00000 | 0.50000 |",
    ]


def test_spans_add_the_quarters_only_with_several_boundaries():
    boundaries = [SUNDAY_MS + k * WEEK_MS for k in range(5)]
    signal_ms = np.array([boundaries[0], boundaries[1] - 1, boundaries[1], boundaries[4] - 1])
    rows = (signal_ms, np.array([U, L, E, U]), probability_rows(*[HALF] * 4))
    found = spans(VALIDATION, aligned_scores({"a": rows}, boundaries))
    assert list(found) == [
        "validation",
        *(f"quarter from {day}" for day in ("2025-02-02", "2025-02-09", "2025-02-16", "2025-02-23")),
    ]
    assert [s.signal_ms.tolist() for s in found.values()] == [
        signal_ms.tolist(),
        signal_ms[:2].tolist(),
        [signal_ms[2]],
        [],
        [signal_ms[3]],
    ]
    single = aligned_scores({"a": rows}, [boundaries[0], boundaries[4]])
    assert list(spans(PREDICTIVE, single)) == ["predictive"]


def test_boundary_samples_take_the_quarters_instead_of_the_period_that_joins_them():
    boundaries = [SUNDAY_MS + k * WEEK_MS for k in range(3)]
    signal_ms = np.array([boundaries[0], boundaries[1], boundaries[2] - 1])
    rows = (signal_ms, np.array([U, L, E]), probability_rows(*[HALF] * 3))
    validation = {seed: aligned_scores({"a": rows}, boundaries) for seed in (42, 43)}
    single = {seed: aligned_scores({"a": rows}, [boundaries[0], boundaries[2]]) for seed in (42, 43)}
    found = boundary_samples({VALIDATION: validation, PREDICTIVE: single})
    assert list(found) == ["quarter from 2025-02-02", "quarter from 2025-02-09", "predictive"]
    assert [list(by_seed) for by_seed in found.values()] == [[42, 43]] * 3
    assert [len(by_seed[43].labels) for by_seed in found.values()] == [1, 2, 3]


def test_below_reference_is_strict():
    families = {"logistic": upper_scores(a=[HALF, HALF], b=[HALF, SURE]), "mlp": upper_scores(a=[SURE, SURE])}
    assert below_reference(families, 0.5) == ["logistic with b", "mlp with a"]


def test_grid_position_names_the_two_boundaries_and_the_interior():
    assert [grid_position(v, (10, 25, 50)) for v in (10, 25, 50)] == ["lower boundary", "interior", "upper boundary"]
    with pytest.raises(ValueError, match="40"):
        grid_position(40, (10, 25, 50))


def test_grid_table_reads_the_starting_grids_of_the_three_families():
    parameters = {
        "logistic": {"c": 10.0},
        "boosting": {"depth": 3, "n_estimators": 50},
        "mlp": {"hidden": 16, "epochs": 25},
    }
    assert grid_table(parameters).splitlines() == [
        "| Model | Parameter | Selected | Starting grid | Position |",
        "|---|---|---|---|---|",
        "| logistic | c | 10.0 | 0.1, 1.0, 10.0 | upper boundary |",
        "| boosting | depth | 3 | 2, 3, 4 | interior |",
        "| boosting | n_estimators | 50 | 50, 100, 200 | lower boundary |",
        "| mlp | hidden | 16 | 8, 16 | upper boundary |",
        "| mlp | epochs | 25 | 10, 25, 50 | interior |",
    ]
