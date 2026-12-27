"""Tabelle del divario fra validazione e test predittivo (issue #61). Tutti i valori sono sintetici."""

import numpy as np
import pytest
from synth import DAY_MS, WEEK_MS, ms, table_lines

from forex_prediction.analysis_archive import ECONOMIC, PREDICTIVE
from forex_prediction.brier import ECONOMIC_BOUNDARIES, QUARTER_STARTS_UTC, TEST_BOUNDARIES
from forex_prediction.input_study_checks import band_problems
from forex_prediction.outcomes import Outcome
from forex_prediction.performance_gap import MLP, WITHOUT_DISTANCE, GapSample, hour_groups, month_groups
from forex_prediction.performance_gap_sensitivity import ScoreChange, overlaps
from forex_prediction.performance_gap_tables import (
    april_table,
    change_table,
    division_table,
    period_table,
    phase_share_table,
    phase_table,
    profile_table,
    quarter_groups,
    reversal_table,
    share_table,
    side_table,
    third_table,
)
from forex_prediction.predictive_comparisons import BAND, OVERALL, AlignedScores
from forex_prediction.trading_calendar import M15_MS

U, L, E = Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY
HOUR_MS = 3_600_000
PROFILE = (
    "Signals | Volatility (pips) | Mean distance (pips) | Touches | Touch rate | Upper first | Upper rate "
    "| Lower first | Lower rate | Expiries | Expiry rate | Upper share of touches"
)


def make(signal_ms, labels, band, mlp, boundaries=QUARTER_STARTS_UTC, without=None, probabilities=None):
    """Punteggi con gli errori dati segnale per segnale; il riferimento principale sbaglia sempre 0,7."""
    errors = {OVERALL: [0.7] * len(labels), BAND: band, MLP: mlp, WITHOUT_DISTANCE: without or mlp}
    return AlignedScores(
        boundaries,
        np.array(signal_ms, dtype=np.int64),
        np.array(labels, dtype=np.int64),
        {name: np.array(rows, dtype=float) for name, rows in (probabilities or {}).items()},
        {name: np.array(values, dtype=float) for name, values in errors.items()},
    )


def sample(scores, distances=None, changes=None):
    n = len(scores.labels)
    return GapSample(
        scores,
        np.array(distances if distances is not None else [10.0] * n),
        np.array(changes if changes is not None else [0.0] * n),
    )


def mask(text):
    """Una cifra per segnale: «1» se è nel gruppo."""
    return np.array([digit == "1" for digit in text])


def test_period_table_has_both_references_and_the_difference():
    start = ms("2024-08-05 00:00:00")
    one = make([start, start + DAY_MS], [U, E], [0.6, 0.5], [0.4, 0.5])
    two = make([start], [L], [0.5], [0.75])
    assert table_lines(period_table({"One": one, "Two": two})) == [
        "Sample | Signals | Main reference Brier | Band Brier | MLP Brier | Band minus MLP",
        "One | 2 | 0.70000 | 0.55000 | 0.45000 | +0.10000",
        "Two | 1 | 0.70000 | 0.50000 | 0.75000 | -0.25000",
    ]


def test_short_months_keep_every_value():
    days = ["2024-08-05", "2024-08-06", "2024-08-07", "2024-09-02"]
    scores = make([ms(f"{day} 00:00:00") for day in days], [U, L, E, E], [0.9, 0.5, 0.4, 0.2], [0.3, 0.5, 0.4, 0.4])
    assert table_lines(division_table("Month", sample(scores), month_groups(scores.signal_ms))) == [
        "Month | Signals | Touches | Band Brier | MLP Brier | Band minus MLP | Contribution",
        "2024-08 | 3 | 2 | 0.60000 | 0.40000 | +0.20000 | +0.15000",
        "2024-09 | 1 | 0 | 0.20000 | 0.40000 | -0.20000 | -0.05000",
        "all signals | 4 | 2 | 0.50000 | 0.40000 | +0.10000 | +0.10000",
    ]


def test_hours_warn_only_about_sparse_groups():
    # tre tocchi alla settimana per dieci settimane alle 05, più un tocco alle 07
    start = ms("2024-08-05 05:00:00")
    signal_ms = [start + week * WEEK_MS + day * DAY_MS for week in range(10) for day in range(3)]
    signal_ms.append(signal_ms[-1] + 2 * HOUR_MS)
    scores = make(signal_ms, [U] * 31, [0.5] * 31, [0.25] * 31)
    assert table_lines(division_table("UTC hour", sample(scores), hour_groups(scores.signal_ms), with_weeks=True)) == [
        "UTC hour | Signals | Touches | Band Brier | MLP Brier | Band minus MLP | Contribution "
        "| Weeks with touches | Note",
        "05 | 30 | 30 | 0.50000 | 0.25000 | +0.25000 | +0.24194 | 10 | ",
        "07 | 1 | 1 | 0.50000 | 0.25000 | +0.25000 | +0.00806 | 1 | sparse",
        "all signals | 31 | 31 | 0.50000 | 0.25000 | +0.25000 | +0.25000 | 10 | ",
    ]


@pytest.mark.parametrize(
    ("period", "boundaries", "days", "labels"),
    [
        (
            PREDICTIVE,
            TEST_BOUNDARIES,
            ["2025-10-31", "2025-11-01", "2026-01-05"],
            ["2025-08-01 to 2025-11-01", "2025-11-01 to 2026-02-01"],
        ),
        (
            ECONOMIC,
            ECONOMIC_BOUNDARIES,
            ["2026-04-30", "2026-05-01", "2026-07-06"],
            ["2026-02-01 to 2026-05-01", "2026-05-01 to 2026-07-28T20:58:58.887000+00:00 (partial)"],
        ),
    ],
)
def test_test_periods_have_two_quarters_that_add_up(period, boundaries, days, labels):
    scores = make([ms(f"{day} 00:00:00") for day in days], [U, L, E], [0.6, 0.3, 0.3], [0.3, 0.6, 0.3], boundaries)
    assert table_lines(division_table("Quarter", sample(scores), quarter_groups(scores.signal_ms, period)))[1:] == [
        f"{labels[0]} | 1 | 1 | 0.60000 | 0.30000 | +0.30000 | +0.10000",
        f"{labels[1]} | 2 | 1 | 0.30000 | 0.45000 | -0.15000 | -0.10000",
        "all signals | 3 | 2 | 0.40000 | 0.40000 | +0.00000 | +0.00000",
    ]


def test_profile_shows_counts_and_rates_to_two_decimals():
    start = ms("2024-08-05 00:00:00")
    scores = make([start + k * M15_MS for k in range(7)], [U, U, L, E, E, E, E], [0.5] * 7, [0.5] * 7)
    found = sample(scores, [10.0, 20.0, 30.0, 0, 0, 0, 0], [1.0, 3.0, 0, 0, 0, 0, 0])
    first = mask("1110000")
    everything = np.ones(7, dtype=bool)
    assert table_lines(
        profile_table([("whole", found, everything), ("part", found, first), ("none", found, ~everything)])
    ) == [
        f"Group | {PROFILE}",
        "whole | 7 | 1.13 | 8.57 | 3 | 42.86% | 2 | 28.57% | 1 | 14.29% | 4 | 57.14% | 66.67%",
        "part | 3 | 1.53 | 20.00 | 3 | 100.00% | 2 | 66.67% | 1 | 33.33% | 0 | 0.00% | 66.67%",
        "none | 0 | nan | nan | 0 | nan | 0 | nan | 0 | nan | 0 | nan | nan",
    ]


def test_a_third_with_one_signal_keeps_its_row_and_only_sparse_thirds_are_marked():
    # trenta tocchi in dieci settimane sotto il primo bordo, uno solo sul secondo, nessuno in mezzo
    start = ms("2025-08-04 00:00:00")
    signal_ms = [start + week * WEEK_MS + day * DAY_MS for week in range(10) for day in range(3)]
    signal_ms.append(signal_ms[-1] + DAY_MS)
    scores = make(signal_ms, [U] * 15 + [L] * 16, [0.5] * 31, [0.25] * 30 + [0.75], TEST_BOUNDARIES)
    found = sample(scores, [10.0] * 30 + [23.6], [2.0] * 31)
    assert table_lines(third_table(found, np.array([19.154, 23.6]))) == [
        f"Distance per side | {PROFILE} | Band Brier | MLP Brier | Band minus MLP | Weeks with touches | Note",
        "below 19.15 pips | 30 | 0.00 | 10.00 | 30 | 100.00% | 15 | 50.00% | 15 | 50.00% | 0 | 0.00% | 50.00% "
        "| 0.50000 | 0.25000 | +0.25000 | 10 | ",
        "19.15 to below 23.60 pips | 0 | nan | nan | 0 | nan | 0 | nan | 0 | nan | 0 | nan | nan "
        "| nan | nan | nan | 0 | sparse",
        "at least 23.60 pips | 1 | nan | 23.60 | 1 | 100.00% | 0 | 0.00% | 1 | 100.00% | 0 | 0.00% | 0.00% "
        "| 0.50000 | 0.75000 | -0.25000 | 1 | sparse",
    ]


def test_shares_show_the_denominator_and_no_total():
    start = ms("2025-04-01 00:00:00")
    scores = make([start + k * DAY_MS for k in range(4)], [U, E, L, E], [0.9, 0.5, 0.5, 0.5], [0.4, 0.25, 0.75, 0.5])
    groups = [("April", mask("1100")), ("dates", mask("0110"))]
    header = "Group | Signals | Touches | Summed difference | Contribution | All signals "
    header += "| Summed difference, all signals | Share of net difference"
    assert table_lines(share_table(scores, groups)) == [
        header,
        "April | 2 | 1 | +0.75000 | +0.18750 | 4 | +0.50000 | 150.00%",
        "dates | 2 | 1 | +0.00000 | +0.00000 | 4 | +0.50000 | 0.00%",
    ]
    assert table_lines(share_table(scores, overlaps(groups)))[1:] == [
        "April & dates | 1 | 0 | +0.25000 | +0.06250 | 4 | +0.50000 | 50.00%"
    ]


def test_phases_show_the_range_without_choosing_one():
    # il quarto d'ora zero dell'epoca ha fase 0: due segnali in fase 0, uno in fase 1, uno in fase 2
    signal_ms = [0, 17 * M15_MS, M15_MS, 2 * M15_MS]
    scores = make(signal_ms, [U] * 4, [0.5, 0.75, 0.5, 0.5], [0.25, 0.25, 0.75, 0.25])
    counts = "Positive phases | Defined phases | Fewest signals | Most signals"
    assert table_lines(phase_table({"Sample": scores})) == [
        f"Band minus MLP | Lowest | Highest | {counts}",
        "Sample | -0.25000 | +0.37500 | 2 | 3 | 0 | 2",
    ]
    # quote: 0,5 / 0,75 in fase 0, zero in fase 1 e tutto in fase 2
    assert table_lines(phase_share_table(scores, [("group", mask("0101"))])) == [
        f"Share of net difference | Lowest | Highest | {counts}",
        "group | 0.00% | 100.00% | 2 | 3 | 0 | 2",
    ]


def april_scores(mlp, without, band_touch, labels=(U, E)):
    """Due segnali di aprile; `band_touch` è U + L previsto dalla fascia."""
    start = ms("2025-04-02 00:00:00")
    rows = {
        BAND: [(band_touch, 0.0, 1 - band_touch)] * 2,
        MLP: [(0.25, 0.25, 0.5)] * 2,
        WITHOUT_DISTANCE: [(0.5, 0.25, 0.25)] * 2,
    }
    return make([start, start + DAY_MS], labels, [0.5, 0.7], mlp, without=without, probabilities=rows)


def test_april_rows_have_the_three_forecasts_of_every_seed():
    by_seed = {42: april_scores([0.2, 0.4], [0.1, 0.1], 0.5209), 43: april_scores([0.6, 0.8], [0.3, 0.3], 0.5214)}
    assert table_lines(april_table(by_seed)) == [
        "Seed | Forecast | Signals | Touches | Observed touch rate | Predicted touch rate | Brier",
        "42 | band | 2 | 1 | 50.00% | 52.09% | 0.60000",
        "42 | mlp | 2 | 1 | 50.00% | 50.00% | 0.30000",
        "42 | without distance | 2 | 1 | 50.00% | 75.00% | 0.10000",
        "43 | band | 2 | 1 | 50.00% | 52.14% | 0.60000",
        "43 | mlp | 2 | 1 | 50.00% | 50.00% | 0.70000",
        "43 | without distance | 2 | 1 | 50.00% | 75.00% | 0.30000",
    ]


def test_reversal_is_read_seed_by_seed():
    first = {42: april_scores([0.5, 0.5], [0.25, 0.25], 0.5), 43: april_scores([0.5, 0.5], [0.25, 0.25], 0.5)}
    second = {42: april_scores([0.25, 0.25], [0.75, 0.75], 0.5), 43: april_scores([0.75, 0.75], [0.25, 0.25], 0.5)}
    assert table_lines(reversal_table(first, second)) == [
        "Seed | MLP minus without distance, 1-15 April | 16-30 April | Reversed",
        "42 | +0.25000 | -0.50000 | yes",
        "43 | +0.25000 | +0.50000 | no",
    ]


def test_reversal_pairs_the_halves_by_seed_and_not_by_position():
    first = {seed: april_scores([0.5, 0.5], [0.25, 0.25], 0.5) for seed in (42, 43)}
    second = {43: april_scores([0.75, 0.75], [0.25, 0.25], 0.5), 42: april_scores([0.25, 0.25], [0.75, 0.75], 0.5)}
    assert table_lines(reversal_table(first, second))[1:] == [
        "42 | +0.25000 | -0.50000 | yes",
        "43 | +0.25000 | +0.50000 | no",
    ]


def test_called_sides_cover_every_signal():
    start = ms("2025-04-02 00:00:00")
    up, down, tied, nothing = (0.5, 0.25, 0.25), (0.25, 0.5, 0.25), (0.25, 0.25, 0.5), (0.0, 0.0, 1.0)
    rows = [up, down, down, down, tied, nothing]
    labels = [L, U, L, E, U, E]
    signal_ms = [start + k * M15_MS for k in range(6)]
    others = {BAND: [up] * 6, WITHOUT_DISTANCE: [up] * 6}  # chiamano sempre il lato superiore: non si leggono
    scores = make(signal_ms, labels, [0.5] * 6, [0.5] * 6, probabilities={MLP: rows} | others)
    assert table_lines(side_table(scores)) == [
        "Called side | Signals | Touches | Upper first | Lower first",
        "upper | 1 | 1 | 0 | 1",
        "lower | 3 | 2 | 1 | 1",
        "none | 2 | 1 | 1 | 0",
    ]


def test_changes_separate_the_band_from_the_forecast():
    assert table_lines(change_table([("42", MLP, ScoreChange(-0.25, 0.125, -0.375))])) == [
        "Seed | Forecast | Band change | Forecast change | Change in band minus forecast",
        "42 | mlp | -0.25000 | +0.12500 | -0.37500",
    ]


def test_band_check_compares_five_decimals():
    start = TEST_BOUNDARIES[0]
    scores = make([start, start + DAY_MS], [U, E], [0.6, 0.500024], [0.1, 0.1], TEST_BOUNDARIES)  # media 0,550012
    same, other = ({"predictive_ranking": {"brier": {"band reference": value}}} for value in (0.55001, 0.55002))
    assert band_problems(same, scores) == []
    assert band_problems(other, scores) == ["predictive band: Brier 0.55001, recorded 0.55002"]
