"""Divisioni nel tempo, profilo e terzi del vantaggio sulla fascia oraria (issue #61). Tutti i valori sono sintetici."""

import math
import warnings

import numpy as np
import pytest
from synth import DAY_MS, SUNDAY_MS, WEEK_MS, ms

from forex_prediction.analysis_archive import ECONOMIC, PREDICTIVE, VALIDATION
from forex_prediction.brier import ECONOMIC_BOUNDARIES, QUARTER_STARTS_UTC, TEST_BOUNDARIES
from forex_prediction.distance_references import distance_edges
from forex_prediction.outcomes import Outcome
from forex_prediction.performance_gap import (
    MLP,
    N_THIRDS,
    QUARTER_CUTS,
    WITHOUT_DISTANCE,
    GapSample,
    advantage,
    cut_groups,
    distance_thirds,
    gap_sample,
    group_scores,
    hour_groups,
    month_groups,
    sample_profile,
)
from forex_prediction.predictive_comparisons import BAND, OVERALL, aligned_scores

U, L, E = Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY
SURE_UP = (1.0, 0.0, 0.0)  # Brier 0 se l'esito è superiore, 2 altrimenti
EVEN = (0.5, 0.5, 0.0)  # Brier 0,5 su un tocco, 1,5 su una scadenza
HALF_UP = (0.5, 0.0, 0.5)  # Brier 0,5 su superiore o scadenza, 1,5 su inferiore
STARTS = {VALIDATION: QUARTER_STARTS_UTC[0], PREDICTIVE: TEST_BOUNDARIES[0], ECONOMIC: ECONOMIC_BOUNDARIES[0]}
LABELS = [U, L, E]
SEEDS = (42, 43)


def make_scores(signal_ms, labels, band, mlp, boundaries):
    signal_ms, labels = np.array(signal_ms, dtype=np.int64), np.array(labels, dtype=np.int64)
    rows = {OVERALL: band, BAND: band, MLP: mlp, WITHOUT_DISTANCE: band}
    return aligned_scores({name: (signal_ms, labels, np.array(p)) for name, p in rows.items()}, boundaries)


def weekly_sample(labels, days, changes, distances):
    """Un campione di quattro settimane, un segnale per ogni giorno di `days`."""
    signal_ms = [SUNDAY_MS + day * DAY_MS for day in days]
    rows = [EVEN] * len(labels)
    scores = make_scores(signal_ms, labels, rows, rows, [SUNDAY_MS, SUNDAY_MS + 4 * WEEK_MS])
    return GapSample(scores, np.array(distances, dtype=float), np.array(changes, dtype=float))


def labelled(groups):
    return [(label, rows.tolist()) for label, rows in groups]


def period_value(period):
    """Un numero diverso per periodo, per riconoscere le righe prese dal periodo sbagliato."""
    return 100.0 * (1 + list(STARTS).index(period))


def seed_row(seed, input_set):
    """Una riga diversa per seme e insieme di feature; la somma è 1."""
    p = (seed - 40) / 16 + (0.25 if input_set == "without distance" else 0.0)
    return (p, 0.0, 1.0 - p)


def forecast_columns():
    """`FORECASTS` sintetico: tre segnali per periodo; ogni previsore ha la sua riga di probabilità."""
    rows = []
    for period, start in STARTS.items():
        for k, name in enumerate(("logistic", "boosting", "mlp", OVERALL, BAND)):
            for i, label in enumerate(LABELS):
                rows.append((period, name, start + i * DAY_MS, label, period_value(period) + i, k / 8, 1 - k / 8))
    period, name, signal_ms, outcome, value, upper, lower = map(np.array, zip(*rows))
    return {
        "period": period,
        "forecast": name,
        "signal_ms": signal_ms,
        "outcome": outcome,
        "distance_pips": value,
        "m15_change_pips": -value,
        "p_upper": upper,
        "p_lower": lower,
        "p_expiry": np.zeros(len(value)),
    }


def study_columns():
    """`STUDY` sintetico: le due reti a due semi, sugli stessi segnali di `forecast_columns`."""
    columns = {
        "period": np.repeat(list(STARTS), len(LABELS)),
        "signal_ms": np.array([start + i * DAY_MS for start in STARTS.values() for i in range(len(LABELS))]),
        "outcome": np.array(LABELS * len(STARTS)),
    }
    for seed in SEEDS:
        for input_set in ("all inputs", "without distance"):
            for name, p in zip(("p_upper", "p_lower", "p_expiry"), seed_row(seed, input_set)):
                columns[f"mlp | {input_set} | {seed} | {name}"] = np.full(len(columns["outcome"]), p)
    return columns


@pytest.mark.parametrize("period", [VALIDATION, PREDICTIVE, ECONOMIC])
@pytest.mark.parametrize("seed", SEEDS)
def test_sample_takes_only_the_requested_period_and_seed(period, seed):
    found = gap_sample(forecast_columns(), study_columns(), period, seed)
    scores, value = found.scores, period_value(period)
    assert scores.signal_ms.tolist() == [STARTS[period] + i * DAY_MS for i in range(3)]
    assert scores.labels.tolist() == LABELS
    assert list(scores.probabilities) == [OVERALL, BAND, MLP, WITHOUT_DISTANCE]
    assert scores.probabilities[OVERALL].tolist() == [[0.375, 0.625, 0.0]] * 3
    assert scores.probabilities[BAND].tolist() == [[0.5, 0.5, 0.0]] * 3
    assert scores.probabilities[MLP].tolist() == [list(seed_row(seed, "all inputs"))] * 3
    assert scores.probabilities[WITHOUT_DISTANCE].tolist() == [list(seed_row(seed, "without distance"))] * 3
    assert found.distance_pips.tolist() == [value, value + 1, value + 2]
    assert found.change_pips.tolist() == [-value, -value - 1, -value - 2]


@pytest.mark.parametrize(
    ("period", "boundaries"),
    [(VALIDATION, QUARTER_STARTS_UTC), (PREDICTIVE, TEST_BOUNDARIES), (ECONOMIC, ECONOMIC_BOUNDARIES)],
)
def test_sample_keeps_the_original_boundaries(period, boundaries):
    assert gap_sample(forecast_columns(), study_columns(), period, 42).scores.boundaries == boundaries


@pytest.mark.parametrize(
    ("column", "change", "message"),
    [("signal_ms", 1, "signal times differ"), ("outcome", 1, "outcomes differ")],
)
def test_misaligned_archives_are_rejected(column, change, message):
    study = study_columns()
    study[column][0] += change
    with pytest.raises(ValueError, match=message):
        gap_sample(forecast_columns(), study, VALIDATION, 42)
    assert len(gap_sample(forecast_columns(), study, PREDICTIVE, 42).scores.labels) == 3


def test_advantage_is_positive_when_the_band_is_worse():
    scores = make_scores([0, 1, 2], [U, L, E], [EVEN] * 3, [SURE_UP] * 3, [0, 3])
    assert advantage(scores, MLP).tolist() == [0.5, -1.5, -0.5]
    assert advantage(scores, WITHOUT_DISTANCE).tolist() == [0.0, 0.0, 0.0]


def test_contributions_add_up_to_the_signal_weighted_mean():
    # Fascia: 0,5 0,5 0,5 1,5. MLP: 0 0 2 2. Differenze: 0,5 0,5 -1,5 -0,5, media -0,25.
    scores = make_scores([0, 1, 2, 3], [U, U, L, E], [EVEN] * 4, [SURE_UP] * 4, [0, 4])
    groups = [("one", np.array([True, False, False, False])), ("three", np.array([False, True, True, True]))]
    first, second = group_scores(scores, MLP, groups)
    assert (first.label, first.signals, first.touches) == ("one", 1, 1)
    assert (first.band_brier, first.model_brier, first.difference, first.contribution) == (0.5, 0.0, 0.5, 0.125)
    assert (second.label, second.signals, second.touches) == ("three", 3, 2)
    assert second.band_brier == pytest.approx(2.5 / 3)
    assert second.model_brier == pytest.approx(4 / 3)
    assert second.difference == pytest.approx(-0.5)
    assert second.contribution == -0.375
    assert first.contribution + second.contribution == -0.25  # la media dei due gruppi sarebbe 0


def test_group_scores_use_the_requested_network():
    scores = make_scores([0, 1], [U, U], [EVEN] * 2, [SURE_UP] * 2, [0, 2])
    (found,) = group_scores(scores, WITHOUT_DISTANCE, [("all", np.array([True, True]))])
    assert (found.model_brier, found.difference, found.contribution) == (0.5, 0.0, 0.0)


@pytest.mark.parametrize(
    "masks",
    [
        [[True, False, False], [False, True, False]],
        [[True, True, False], [False, True, True]],
        [],
    ],
    ids=["missing signal", "signal in two groups", "no groups"],
)
def test_groups_that_are_not_a_partition_are_rejected(masks):
    scores = make_scores([0, 1, 2], [U, L, E], [EVEN] * 3, [SURE_UP] * 3, [0, 3])
    with pytest.raises(ValueError, match="exactly one group"):
        group_scores(scores, MLP, [(str(k), np.array(mask)) for k, mask in enumerate(masks)])


def test_an_empty_group_has_no_brier_and_contributes_nothing():
    scores = make_scores([0, 1], [U, U], [EVEN] * 2, [SURE_UP] * 2, [0, 2])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        empty, _ = group_scores(scores, MLP, [("empty", np.zeros(2, bool)), ("all", np.ones(2, bool))])
    assert (empty.signals, empty.touches, empty.contribution) == (0, 0, 0.0)
    assert all(math.isnan(v) for v in (empty.band_brier, empty.model_brier, empty.difference))


def test_quarter_cuts_are_the_planned_dates():
    def days(*texts):
        return [ms(f"{text} 00:00:00") for text in texts]

    assert QUARTER_CUTS == {
        VALIDATION: days("2024-08-01", "2024-11-01", "2025-02-01", "2025-05-01", "2025-08-01"),
        PREDICTIVE: days("2025-08-01", "2025-11-01", "2026-02-01"),
        ECONOMIC: [*days("2026-02-01", "2026-05-01"), ECONOMIC_BOUNDARIES[-1]],
    }


@pytest.mark.parametrize(
    ("period", "boundaries", "labels"),
    [
        (PREDICTIVE, TEST_BOUNDARIES, ["2025-08-01 to 2025-11-01", "2025-11-01 to 2026-02-01"]),
        (ECONOMIC, ECONOMIC_BOUNDARIES, ["2026-02-01 to 2026-05-01", "2026-05-01 to 2026-07-28T20:58:58.887000+00:00"]),
    ],
)
def test_an_inner_cut_starts_the_next_quarter(period, boundaries, labels):
    cut = QUARTER_CUTS[period][1]
    scores = make_scores([cut - 1, cut], [U, L], [EVEN] * 2, [SURE_UP] * 2, boundaries)
    groups = cut_groups(scores.signal_ms, QUARTER_CUTS[period])
    assert labelled(groups) == [(labels[0], [True, False]), (labels[1], [False, True])]
    assert [g.signals for g in group_scores(scores, MLP, groups)] == [1, 1]
    assert scores.boundaries == boundaries
    assert len(boundaries) == 2


def test_cuts_without_signals_have_no_group_and_the_end_is_excluded():
    cuts = [SUNDAY_MS + k * DAY_MS for k in range(4)]
    signal_ms = np.array([cuts[0], cuts[2], cuts[3]])
    assert labelled(cut_groups(signal_ms, cuts)) == [
        ("2025-02-02 to 2025-02-03", [True, False, False]),
        ("2025-02-04 to 2025-02-05", [False, True, False]),
    ]


def test_months_include_their_first_and_last_millisecond_and_keep_the_year():
    april, may = ms("2025-04-01 00:00:00"), ms("2025-05-01 00:00:00")
    next_april = ms("2026-04-10 12:00:00")
    assert labelled(month_groups(np.array([april - 1, april, may - 1, may, next_april]))) == [
        ("2025-03", [True, False, False, False, False]),
        ("2025-04", [False, True, True, False, False]),
        ("2025-05", [False, False, False, True, False]),
        ("2026-04", [False, False, False, False, True]),
    ]


def test_hours_join_the_same_hour_of_two_days():
    nine, ten = SUNDAY_MS + 9 * DAY_MS // 24, SUNDAY_MS + 10 * DAY_MS // 24
    assert labelled(hour_groups(np.array([nine - 1, nine, ten - 1, ten, nine + DAY_MS]))) == [
        ("08", [True, False, False, False, False]),
        ("09", [False, True, True, False, True]),
        ("10", [False, False, False, True, False]),
    ]


def test_profile_counts_outcomes_and_uses_the_sample_deviation():
    # Righe scelte: variazioni 1, 2, 3, 6: media 3, somma dei quadrati degli scarti 14, su 3.
    sample = weekly_sample([U, L, L, E, U], [0, 1, 2, 3, 4], [1, 2, 3, 6, 50], [4, 6, 8, 10, 90])
    found = sample_profile(sample, np.array([True, True, True, True, False]))
    assert (found.signals, found.outcomes, found.touches, found.touch_weeks) == (4, (1, 2, 1), 3, 1)
    assert found.volatility_pips == pytest.approx(math.sqrt(14 / 3))
    assert found.mean_distance_pips == 7.0


def test_a_week_of_expiries_only_is_not_a_touch_week():
    sample = weekly_sample([U, E, L, U], [6, 7, 14, 15], [0] * 4, [1] * 4)
    assert sample_profile(sample, np.ones(4, bool)).touch_weeks == 2
    assert sample_profile(sample, np.array([False, True, True, True])).touch_weeks == 1


def test_profile_of_one_signal_and_of_none_is_undefined_without_warnings():
    sample = weekly_sample([U, E], [0, 1], [3, 5], [4, 6])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        one = sample_profile(sample, np.array([True, False]))
        none = sample_profile(sample, np.zeros(2, bool))
    assert (one.signals, one.touches, one.mean_distance_pips) == (1, 1, 4.0)
    assert math.isnan(one.volatility_pips)
    assert (none.signals, none.outcomes, none.touches, none.touch_weeks) == (0, (0, 0, 0), 0, 0)
    assert math.isnan(none.volatility_pips) and math.isnan(none.mean_distance_pips)


def test_a_distance_on_an_edge_goes_to_the_upper_third():
    found = distance_thirds(np.array([10.0, 20.0]), np.array([9.9, 10.0, 19.9, 20.0]))
    assert [rows.tolist() for rows in found] == [
        [True, False, False, False],
        [False, True, True, False],
        [False, False, False, True],
    ]


def test_equal_edges_leave_the_middle_third_empty():
    found = distance_thirds(np.array([10.0, 10.0]), np.array([9.0, 10.0, 11.0]))
    assert [rows.tolist() for rows in found] == [[True, False, False], [False] * 3, [False, True, True]]


def test_validation_edges_are_applied_unchanged_to_other_distances():
    edges = distance_edges(np.array([0.0, 3.0, 6.0, 9.0]), N_THIRDS)
    assert edges == pytest.approx([3.0, 6.0])
    # Fuori dall'intervallo di validazione valgono le classi estreme; con bordi propri sarebbero altre classi.
    found = distance_thirds(edges, np.array([-5.0, 100.0, 200.0, 300.0]))
    assert [rows.tolist() for rows in found] == [[True, False, False, False], [False] * 4, [False, True, True, True]]
