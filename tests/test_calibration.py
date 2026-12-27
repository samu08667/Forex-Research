"""Movimento, direzione e confidenza delle previsioni (issue #58): valori sintetici."""

import warnings

import numpy as np
import pytest
from synth import probability_rows

from forex_prediction.block_draws import block_draws, draw_interval, draw_means
from forex_prediction.blocks import BLOCK_WEEKS, N_RESAMPLES, assign_blocks, block_layout
from forex_prediction.brier import DAY_MS, utc_ms
from forex_prediction.calibration import (
    confidence_class,
    confidence_fifths,
    direction_errors,
    group_difference,
    high_confidence_upper,
    matched_rates,
    movement_errors,
    non_overlapping,
    sides,
)
from forex_prediction.outcomes import Outcome
from forex_prediction.predictive_test import INCOMPLETE, outcome_contributions
from forex_prediction.trading_calendar import H4_MS

U, L, E = Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY
READINGS = ("primo maggiore", "inconcludente", "secondo maggiore")
# Valori sintetici: otto settimane intere da una domenica, e la loro divisione in due trimestri.
START = utc_ms("2025-02-02T00:00:00")
WEEK = 7 * DAY_MS
EIGHT_WEEKS = [START, START + 8 * WEEK]
TWO_QUARTERS = [START, START + 4 * WEEK, START + 8 * WEEK]
HOUR = 3_600_000
QUARTER_HOUR = HOUR // 4


def test_movement_score_is_the_expiry_contribution():
    # Valori sintetici: 200 previsioni casuali con esiti casuali.
    rng = np.random.default_rng(1)
    p = rng.dirichlet(np.ones(3), size=200)
    y = rng.integers(0, 3, size=200)
    assert movement_errors(p, y).mean() == pytest.approx(outcome_contributions(p, y)[E], abs=1e-12)


def test_direction_uses_touches_with_a_positive_sum():
    # Valori sintetici.
    p = probability_rows((0.3, 0.1, 0.6), (0, 0, 1), (0.3, 0.1, 0.6))
    s = sides(p, np.array([U, L, E]))
    np.testing.assert_allclose(direction_errors(s), [0.0625, np.nan, np.nan])
    assert s.defined.tolist() == [True, False, True]
    assert s.tied.tolist() == [False, False, False]
    np.testing.assert_allclose(s.confidence, [0.75, np.nan, 0.75])
    np.testing.assert_allclose(s.upper_share, [0.75, np.nan, 0.75])
    assert s.correct.tolist() == [True, False, False]


def test_even_forecast_scores_a_quarter_and_makes_no_call():
    # Valori sintetici.
    p = probability_rows((0.2, 0.2, 0.6), (0.2, 0.2, 0.6))
    s = sides(p, np.array([U, L]))
    assert direction_errors(s).tolist() == [0.25, 0.25]
    assert s.tied.tolist() == [True, True]
    assert s.correct.tolist() == [False, False]


def test_correct_needs_a_touch_on_the_called_side():
    # Valori sintetici: lato chiamato per esito, più una scadenza.
    up, down = (0.3, 0.1, 0.6), (0.1, 0.3, 0.6)
    s = sides(probability_rows(up, up, down, down, down), np.array([U, L, U, L, E]))
    assert s.called_up.tolist() == [True, True, False, False, False]
    assert s.touch.tolist() == [True, True, True, True, False]
    assert s.upper_first.tolist() == [True, False, True, False, False]
    assert s.correct.tolist() == [True, False, False, True, False]


def test_fifths_use_every_signal_of_the_period():
    # Valori sintetici: dieci confidenze crescenti.
    confidence = np.arange(50, 60) / 100
    expected = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    assert confidence_fifths(confidence).tolist() == expected
    assert confidence_fifths(np.append(confidence, np.nan)).tolist() == [*expected, -1]


def test_fifths_can_be_formed_within_groups():
    # Valori sintetici: due gruppi con confidenze disgiunte.
    confidence = np.concatenate([np.arange(50, 55), np.arange(70, 75)]) / 100
    groups = np.repeat([0, 1], 5)
    assert confidence_fifths(confidence, groups).tolist() == [0, 1, 2, 3, 4] * 2
    assert confidence_fifths(confidence).tolist() == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_constant_confidence_leaves_the_lowest_fifth_empty():
    # Valori sintetici.
    assert confidence_fifths(np.full(10, 0.6)).tolist() == [4] * 10


def test_class_edges_belong_to_the_upper_class():
    # Valori sintetici: i bordi delle classi, gli estremi e una confidenza non definita.
    confidence = np.array([0.5, 0.52, 0.55, 0.60, 0.70, 1.0, np.nan])
    assert confidence_class(confidence).tolist() == [0, 1, 2, 3, 4, 4, -1]


def test_high_confidence_upper_takes_only_upper_calls():
    # Valori sintetici: l'ultima è una scadenza.
    p = probability_rows((0.55, 0.45, 0), (0.54, 0.46, 0), (0.4, 0.6, 0), (0.6, 0.4, 0))
    s = sides(p, np.array([U, U, L, E]))
    assert high_confidence_upper(s).tolist() == [True, False, False, True]


def test_window_is_closed_at_four_hours():
    # Valori sintetici.
    signal_ms = START + np.array([0, HOUR, H4_MS, H4_MS + QUARTER_HOUR, 2 * H4_MS + QUARTER_HOUR, 34 * QUARTER_HOUR])
    kept = [True, False, False, True, False, True]
    assert non_overlapping(signal_ms, np.ones(6, dtype=bool)).tolist() == kept
    # L'ordine è quello del tempo, non quello delle righe.
    assert non_overlapping(signal_ms[::-1], np.ones(6, dtype=bool)).tolist() == kept[::-1]
    # Il primo segnale non è scelto: la finestra si apre al secondo.
    selected = np.array([False, True, True, True, True, True])
    assert non_overlapping(signal_ms, selected).tolist() == [False, True, False, False, True, False]


def test_matching_weights_the_others_by_the_selected_touches():
    # Valori sintetici: cella A (3 scelti, 2 altri), B (1 e 1), C (1 scelto solo), D (1 altro solo).
    cell = np.array([0, 0, 0, 0, 0, 1, 1, 2, 3])
    signal_ms = START + cell * DAY_MS + np.arange(9) * QUARTER_HOUR
    selected = np.array([True, True, True, False, False, True, False, True, False])
    upper_first = np.array([True, True, False, True, False, False, True, True, True])
    found = matched_rates(signal_ms, selected, ~selected, upper_first)
    assert (found.selected, found.matched, found.cells) == (5, 4, 2)
    assert found.selected_rate == 0.5
    assert found.other_rate == 0.625


def test_matching_separates_days_and_bands():
    # Valori sintetici: stessa fascia in giorni diversi e stesso giorno in fasce diverse.
    signal_ms = START + np.array([0, DAY_MS, 2 * DAY_MS, 2 * DAY_MS + H4_MS])
    selected = np.array([True, False, True, False])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = matched_rates(signal_ms, selected, ~selected, np.ones(4, dtype=bool))
    assert (found.selected, found.matched, found.cells) == (2, 0, 0)
    assert np.isnan(found.selected_rate) and np.isnan(found.other_rate)


def weekly_pairs():
    """Valori sintetici: in ognuna delle otto settimane un segnale del primo gruppo e uno del secondo."""
    signal_ms = START + np.repeat(np.arange(8), 2) * WEEK + np.tile([DAY_MS, 2 * DAY_MS], 8)
    first = np.tile([True, False], 8)
    return signal_ms, first, ~first


def test_group_difference_shares_the_draws():
    signal_ms, first, second = weekly_pairs()
    values = first.astype(float)
    for left, right, mean, reading in ((first, second, 1.0, READINGS[0]), (second, first, -1.0, READINGS[2])):
        found = group_difference("d", values, signal_ms, left, right, READINGS, EIGHT_WEEKS)
        assert found.name == "d"
        assert [i.weeks for i in found.intervals] == list(BLOCK_WEEKS)
        assert [(i.mean, i.lower, i.upper) for i in found.intervals] == [(mean, mean, mean)] * 3
        assert found.readings == (reading,) * 3
        assert not found.duration_dependent


def test_group_difference_flags_readings_that_change_with_the_duration():
    # Valori sintetici: il primo gruppo alterna 2 e -1, quindi a 2 e 4 settimane ogni blocco ha media 0,5.
    signal_ms, first, second = weekly_pairs()
    values = np.zeros(16)
    values[first] = np.tile([2.0, -1.0], 4)
    found = group_difference("d", values, signal_ms, first, second, READINGS, EIGHT_WEEKS)
    assert found.readings == (READINGS[1], READINGS[0], READINGS[0])
    assert found.duration_dependent


def test_group_difference_has_the_bits_of_the_drawn_means():
    # Valori sintetici casuali; fuori dai due gruppi i valori sono `nan` e non devono pesare.
    rng = np.random.default_rng(2)
    signal_ms = START + np.sort(rng.integers(0, 8 * WEEK, size=300))
    group = rng.integers(0, 3, size=300)
    first, second = group == 0, group == 1
    values = np.where(group == 2, np.nan, rng.random(300))
    found = group_difference("d", values, signal_ms, first, second, READINGS, TWO_QUARTERS)
    observed = values[first].mean() - values[second].mean()
    for weeks, interval in zip(BLOCK_WEEKS, found.intervals, strict=True):
        layout = block_layout(TWO_QUARTERS, weeks)
        block = assign_blocks(layout, signal_ms)
        draws = block_draws(layout)
        difference = draw_means(draws, values[first], block[first]) - draw_means(draws, values[second], block[second])
        assert interval == draw_interval(weeks, observed, difference)


@pytest.mark.parametrize("empty", ["first", "second"])
def test_empty_group_is_incomplete(empty):
    signal_ms, full, _ = weekly_pairs()
    groups = {"first": full, "second": full, empty: np.zeros(16, dtype=bool)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = group_difference("d", np.ones(16), signal_ms, **groups, readings=READINGS, boundaries=EIGHT_WEEKS)
    for interval in found.intervals:
        assert np.isnan(interval.mean)
        assert interval.undefined == N_RESAMPLES
    assert found.readings == (INCOMPLETE,) * 3
    assert not found.duration_dependent
