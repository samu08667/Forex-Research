"""Confronti predittivi dell'issue #57 (ADR 0027): segno, livelli, allineamento e tabelle, su valori sintetici."""

import numpy as np
import pytest
from synth import BOUNDARIES, make, ms, world

from forex_prediction.blocks import assign_blocks, block_interval, block_layout
from forex_prediction.brier import (
    DAY_MS,
    band_reference_probabilities,
    reference_probabilities,
    signal_errors,
)
from forex_prediction.distance_references import distance_reference
from forex_prediction.predictive_comparisons import (
    PRIMARY,
    RETROSPECTIVE,
    SECONDARY,
    SELECTION,
    aligned_scores,
    band_table,
    compare,
    comparison_table,
    pair_comparisons,
    reference_forecasts,
    score_table,
)
from forex_prediction.trading_calendar import H4_MS
from forex_prediction.walkforward import validation_mask

PERIOD = [ms("2024-09-01 00:00:00"), ms("2024-10-13 00:00:00")]  # sei settimane intere, dalla domenica
SIGNALS = PERIOD[0] + np.arange(42) * DAY_MS  # un segnale al giorno, alle 00:00 UTC
LABELS = np.zeros(42, dtype=np.int64)
SURE = np.tile([1.0, 0.0, 0.0], (42, 1))  # errore 0
WRONG = np.tile([0.0, 1.0, 0.0], (42, 1))  # errore 2


def scores(**probabilities):
    return aligned_scores({name: (SIGNALS, LABELS, p) for name, p in probabilities.items()}, PERIOD)


def test_a_positive_difference_favors_the_second_forecast():
    s = scores(wrong=WRONG, sure=SURE)
    first = compare(s, "wrong", "sure", RETROSPECTIVE)
    assert [i.mean for i in first.paired.intervals] == [2.0, 2.0, 2.0]
    assert set(first.paired.readings) == {"favors sure"}
    second = compare(s, "sure", "wrong", RETROSPECTIVE)
    assert [i.mean for i in second.paired.intervals] == [-2.0, -2.0, -2.0]
    assert set(second.paired.readings) == {"favors sure"}


def test_every_comparison_uses_one_two_and_four_week_blocks_with_the_ten_thousand_draws_of_seed_42():
    errors = np.random.default_rng(1).random((42, 3))
    s = scores(noise=errors / errors.sum(axis=1, keepdims=True), sure=SURE)
    found = compare(s, "noise", "sure", RETROSPECTIVE).paired.intervals
    for weeks, interval in zip((1, 2, 4), found, strict=True):
        layout = block_layout(PERIOD, weeks)
        values = s.errors["noise"] - s.errors["sure"]
        assert interval == block_interval(values, assign_blocks(layout, SIGNALS), layout, 10_000, 42)


def test_the_planned_level_covers_only_the_planned_durations():
    c = compare(scores(wrong=WRONG, sure=SURE), "wrong", "sure", PRIMARY, planned=(1,))
    assert c.levels == (PRIMARY, RETROSPECTIVE, RETROSPECTIVE)
    c = compare(scores(wrong=WRONG, sure=SURE), "wrong", "sure", SELECTION, planned=(1, 2))
    assert c.levels == (SELECTION, SELECTION, RETROSPECTIVE)


def test_blocks_do_not_cross_the_quarters():
    """Due trimestri che si toccano a metà settimana: la settimana del confine dà due blocchi, non uno."""
    boundaries = [PERIOD[0], PERIOD[0] + 17 * DAY_MS, PERIOD[1]]
    noise = np.random.default_rng(5).random((42, 3))
    noise /= noise.sum(axis=1, keepdims=True)
    sources = {"a": (SIGNALS, LABELS, noise), "b": (SIGNALS, LABELS, SURE)}
    found = compare(aligned_scores(sources, boundaries), "a", "b", RETROSPECTIVE)
    layout = block_layout(boundaries, 1)
    assert layout.counts == [3, 4]
    assert found.blocks[0] == 7
    errors = signal_errors(noise, LABELS)
    assert found.paired.intervals[0] == block_interval(errors, assign_blocks(layout, SIGNALS), layout)
    single = block_layout(PERIOD, 1)
    assert found.paired.intervals[0] != block_interval(errors, assign_blocks(single, SIGNALS), single)


def test_undefined_draws_are_counted():
    """Un solo segnale in sei settimane: le estrazioni che non pescano il suo blocco sono indefinite."""
    s = aligned_scores({"a": (SIGNALS[:1], LABELS[:1], WRONG[:1]), "b": (SIGNALS[:1], LABELS[:1], SURE[:1])}, PERIOD)
    c = compare(s, "a", "b", RETROSPECTIVE)
    undefined = [i.undefined for i in c.paired.intervals]
    assert abs(undefined[0] / 10_000 - (5 / 6) ** 6) < 0.02
    assert f"| {undefined[0]} |" in comparison_table([c])


def test_misaligned_instants_and_outcomes_are_errors():
    good = (SIGNALS, LABELS, SURE)
    with pytest.raises(ValueError, match="b: signal times differ from a"):
        aligned_scores({"a": good, "b": (SIGNALS + 1, LABELS, SURE)}, PERIOD)
    with pytest.raises(ValueError, match="b: outcomes differ from a"):
        aligned_scores({"a": good, "b": (SIGNALS, LABELS + 1, SURE)}, PERIOD)
    with pytest.raises(ValueError, match="b: 41 forecasts for 42 signals"):
        aligned_scores({"a": good, "b": (SIGNALS, LABELS, SURE[:41])}, PERIOD)


def test_pairs_and_levels_of_the_predictive_test():
    """Ogni coppia porta il proprio livello: la logistica non è un candidato secondario (ADR 0009, decisione 11)."""
    names = ["overall", "band", "logistic", "boosting", "mlp", "logistic trend", "boosting trend", "mlp trend"]
    s = scores(**{name: SURE for name in names})
    trends = [("logistic", "logistic trend", RETROSPECTIVE)]
    trends += [(family, f"{family} trend", SECONDARY) for family in ("boosting", "mlp")]
    found = pair_comparisons(s, primary=True, trend_pairs=trends, planned=(1,))
    assert [(c.left, c.right, c.levels[0]) for c in found] == [
        ("overall", "logistic", PRIMARY),
        ("overall", "boosting", PRIMARY),
        ("overall", "mlp", PRIMARY),
        ("logistic", "logistic trend", RETROSPECTIVE),
        ("boosting", "boosting trend", SECONDARY),
        ("mlp", "mlp trend", SECONDARY),
        ("boosting", "mlp", RETROSPECTIVE),
        ("logistic", "mlp", RETROSPECTIVE),
        ("logistic", "boosting", RETROSPECTIVE),
        ("band", "logistic", RETROSPECTIVE),
        ("band", "boosting", RETROSPECTIVE),
        ("band", "mlp", RETROSPECTIVE),
        ("overall", "band", RETROSPECTIVE),
    ]


def test_outside_the_predictive_test_no_comparison_is_primary():
    s = scores(**{name: SURE for name in ["overall", "band", "logistic", "boosting", "mlp"]})
    found = pair_comparisons(s, primary=False)
    assert len(found) == 10
    assert {level for c in found for level in c.levels} == {RETROSPECTIVE}


def test_reference_forecasts_follow_each_boundary():
    """Ogni trimestre usa i propri bordi e le proprie frequenze, sugli stessi segnali in ordine."""
    features, outcomes = world(per_period=300, seed=3)
    distance = features.distance_pips
    found, cells = reference_forecasts(outcomes, distance, BOUNDARIES, (2, 3))
    assert list(found) == [
        "overall",
        "band",
        "distance (2 bins)",
        "band x distance (2 bins)",
        "distance (3 bins)",
        "band x distance (3 bins)",
    ]
    masks = [validation_mask(outcomes, a, b) for a, b in zip(BOUNDARIES[:-1], BOUNDARIES[1:])]
    expected = {
        "overall": [reference_probabilities(outcomes, b, outcomes.signal_ms[m]) for b, m in zip(BOUNDARIES, masks)],
        "band": [band_reference_probabilities(outcomes, b, outcomes.signal_ms[m]) for b, m in zip(BOUNDARIES, masks)],
        "distance (3 bins)": [
            distance_reference(outcomes, distance, b, m, 3, False).probabilities for b, m in zip(BOUNDARIES, masks)
        ],
        "band x distance (3 bins)": [
            distance_reference(outcomes, distance, b, m, 3, True).probabilities for b, m in zip(BOUNDARIES, masks)
        ],
    }
    for name, parts in expected.items():
        np.testing.assert_array_equal(found[name][2], np.concatenate(parts))
        np.testing.assert_array_equal(found[name][0], np.concatenate([outcomes.signal_ms[m] for m in masks]))
        np.testing.assert_array_equal(found[name][1], np.concatenate([outcomes.outcome[m] for m in masks]))
    assert not np.array_equal(expected["overall"][0][0], expected["overall"][1][0])
    assert [(c.name, c.boundary_ms, c.distinct_edges) for c in cells] == [
        (name, b, bins - 1)
        for bins in (2, 3)
        for name in (f"distance ({bins} bins)", f"band x distance ({bins} bins)")
        for b in BOUNDARIES[:-1]
    ]


def test_smallest_cell_counts_only_cells_with_evaluated_signals():
    """Fascia 0 con due esempi e un segnale; fascia 1 con un esempio e nessun segnale."""
    start = 10 * DAY_MS
    outcomes = make([0, 1, H4_MS, start], [0, 1, 2, 0], [2, 3, H4_MS + 1, start + 1])
    _, cells = reference_forecasts(outcomes, np.ones(4), [start, start + DAY_MS], (1,))
    assert [(c.name, c.smallest_cell, c.distinct_edges) for c in cells] == [
        ("distance (1 bins)", 3, 0),
        ("band x distance (1 bins)", 2, 0),
    ]


def test_score_table_gives_unrounded_brier_and_contributions():
    third = np.full((42, 3), [0.5, 0.3, 0.2])
    table = score_table(scores(third=third, sure=SURE)).splitlines()
    brier = float(signal_errors(third, LABELS).mean())
    assert table[2] == f"| third | 42 | {brier!r} | 0.25000 | 0.09000 | 0.04000 |"
    assert table[3] == "| sure | 42 | 0.0 | 0.00000 | 0.00000 | 0.00000 |"


def test_comparison_table_has_one_row_per_duration():
    table = comparison_table([compare(scores(a=WRONG, b=SURE), "a", "b", PRIMARY, planned=(1,))]).splitlines()
    assert table[2] == "| a minus b | primary | 1 | 6 | 2.00000 | 2.00000 | 2.00000 | 0 | favors b |"
    assert table[4] == "| a minus b | retrospective | 4 | 2 | 2.00000 | 2.00000 | 2.00000 | 0 | favors b |"


def test_comparison_table_reads_a_missing_interval_as_incomplete():
    empty = (SIGNALS[:0], LABELS[:0], SURE[:0])
    table = comparison_table([compare(aligned_scores({"a": empty, "b": empty}, PERIOD), "a", "b", RETROSPECTIVE)])
    assert table.splitlines()[2] == "| a minus b | retrospective | 1 | 6 | nan | nan | nan | 10000 | incomplete |"


def test_band_table_splits_the_brier_by_utc_band():
    signals = np.array([PERIOD[0], PERIOD[0] + 4 * H4_MS, PERIOD[0] + 4 * H4_MS + 1])
    p = np.array([[1.0, 0, 0], [0, 1.0, 0], [1.0, 0, 0]])
    table = band_table(aligned_scores({"a": (signals, LABELS[:3], p)}, PERIOD)).splitlines()
    assert table[2] == "| 00-04 | 1 | 0.00000 |"
    assert table[3] == "| 04-08 | 0 | nan |"
    assert table[6] == "| 16-20 | 2 | 1.00000 |"
    assert len(table) == 8
