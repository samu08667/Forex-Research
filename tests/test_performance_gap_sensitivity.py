"""Quote, contributi, fasi e metà di aprile del vantaggio sulla fascia (issue #61). Tutti i valori sono sintetici."""

import math

import numpy as np
import pytest
from synth import DAY_MS, SUNDAY_MS, WEEK_MS, ms

from forex_prediction.brier import QUARTER_STARTS_UTC
from forex_prediction.calibration import non_overlapping
from forex_prediction.calibration_tables import restricted, selected_rows
from forex_prediction.input_tables import seed_table
from forex_prediction.outcomes import Outcome
from forex_prediction.performance_gap import MLP, WITHOUT_DISTANCE, GapSample, advantage
from forex_prediction.performance_gap_sensitivity import (
    APRIL_END_MS,
    APRIL_MIDDLE_MS,
    APRIL_START_MS,
    N_PHASES,
    PhaseRange,
    Share,
    april_half,
    contribution_interval,
    in_april,
    net_share,
    overlaps,
    phase_range,
    reversed_order,
    score_change,
    selected_groups,
    thinning_phase,
)
from forex_prediction.predictive_comparisons import BAND, RETROSPECTIVE, AlignedScores, aligned_scores, compare
from forex_prediction.trading_calendar import H4_MS, M15_MS

U, L, E = Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY


def error_scores(signal_ms, boundaries, **errors):
    """Punteggi con gli errori dati segnale per segnale; probabilità ed esiti qui non servono."""
    names = {"band": BAND, "full": MLP, "reduced": WITHOUT_DISTANCE}
    found = {names[key]: np.array(values, dtype=float) for key, values in errors.items()}
    return AlignedScores(boundaries, np.array(signal_ms, dtype=np.int64), np.zeros(len(signal_ms)), {}, found)


def mask(*rows):
    return np.array(rows, dtype=bool)


@pytest.mark.parametrize(
    ("values", "rows", "expected"),
    [
        ([1, 2, -1, 2], [1, 1, 0, 0], Share(2, 3.0, 4, 4.0, 0.75)),
        ([1, 2, -1, 2], [0, 0, 1, 0], Share(1, -1.0, 4, 4.0, -0.25)),
        ([1, 2, -1, 2], [1, 1, 0, 1], Share(3, 5.0, 4, 4.0, 1.25)),
        ([1, 2, -1, 2], [0, 0, 0, 0], Share(0, 0.0, 4, 4.0, 0.0)),
        ([-1, -3], [1, 0], Share(1, -1.0, 2, -4.0, 0.25)),
        ([1, -3], [1, 0], Share(1, 1.0, 2, -2.0, -0.5)),
    ],
    ids=["positive", "negative", "above one", "empty group", "negative total", "against a negative total"],
)
def test_share_divides_the_group_sum_by_the_whole_sum(values, rows, expected):
    assert net_share(np.array(values, dtype=float), mask(*rows)) == expected


def test_share_of_a_zero_total_is_undefined():
    found = net_share(np.array([1.0, -1.0]), mask(1, 0))
    assert (found.signals, found.net, found.all_signals, found.all_net) == (1, 1.0, 2, 0.0)
    assert math.isnan(found.share)


def test_shares_of_overlapping_groups_exceed_their_union_by_the_intersection():
    values = np.ones(4)
    first, second = mask(1, 1, 0, 0), mask(0, 1, 1, 0)
    ((label, both),) = overlaps([("one", first), ("two", second)])
    assert (label, both.tolist()) == ("one & two", [False, True, False, False])
    parts = [net_share(values, rows).share for rows in (first, second, both, first | second)]
    assert parts == [0.5, 0.5, 0.25, 0.75]


def test_overlaps_cover_every_pair_even_when_empty():
    groups = [("a", mask(1, 0)), ("b", mask(0, 1)), ("c", mask(1, 1))]
    assert [(label, rows.tolist()) for label, rows in overlaps(groups)] == [
        ("a & b", [False, False]),
        ("a & c", [True, False]),
        ("b & c", [False, True]),
    ]


def test_selected_groups_start_included_and_end_excluded():
    texts = ["2025-01-31 23:59:59.999", "2025-02-01 00:00:00", "2025-03-31 23:59:59.999", "2025-04-01 00:00:00"]
    texts += ["2025-04-30 23:59:59.999", "2025-05-01 00:00:00"]
    signal_ms = [ms(text) for text in texts]
    scores = error_scores(signal_ms, QUARTER_STARTS_UTC, band=[0] * 6, full=[0] * 6)
    sample = GapSample(scores, np.array([1.0, 10.0, 20.0, 19.9, 30.0, 5.0]), np.zeros(6))
    found = {label: rows.tolist() for label, rows in selected_groups(sample, np.array([10.0, 20.0]))}
    assert found == {
        "widest third": [False, False, True, False, True, False],
        "February to April 2025": [False, True, True, True, True, False],
        "April 2025": [False, False, False, True, True, False],
        "18, 25, 29 and 30 April 2025": [False, False, False, False, True, False],
    }


@pytest.mark.parametrize("day", [18, 25, 29, 30])
def test_selected_dates_include_the_whole_utc_day(day):
    start = ms(f"2025-04-{day} 00:00:00")
    signal_ms = [start - 1, start, start + DAY_MS - 1, start + DAY_MS]
    scores = error_scores(signal_ms, QUARTER_STARTS_UTC, band=[0] * 4, full=[0] * 4)
    _, rows = selected_groups(GapSample(scores, np.zeros(4), np.zeros(4)), np.array([1.0, 2.0]))[-1]
    # Il 29 e il 30 sono giorni vicini: l'istante appena fuori dall'uno cade nell'altro.
    assert rows.tolist() == [day == 30, True, True, day == 29]


def test_contribution_keeps_the_other_signals_in_every_denominator():
    # Due settimane con un segnale ciascuna; solo la prima è nel gruppo, con differenza 1. L'altra vale 5.
    # A blocchi di una settimana ogni estrazione vale 0, 0,5 o 1; sul solo gruppo varrebbe 1 o sarebbe indefinita.
    signal_ms = [SUNDAY_MS, SUNDAY_MS + WEEK_MS]
    scores = error_scores(signal_ms, [SUNDAY_MS, SUNDAY_MS + 2 * WEEK_MS], band=[1, 5], full=[0, 0], reduced=[3, 5])
    found = contribution_interval(scores, MLP, mask(1, 0))
    limits = [(i.weeks, i.mean, i.lower, i.upper, i.undefined) for i in found.paired.intervals]
    assert limits == [(1, 0.5, 0.0, 1.0, 0), (2, 0.5, 0.5, 0.5, 0), (4, 0.5, 0.5, 0.5, 0)]
    assert found.paired.readings == ("inconclusive", "favors mlp", "favors mlp")
    assert (found.levels, found.blocks) == ((RETROSPECTIVE,) * 3, (2, 1, 1))
    values = advantage(scores, MLP)
    assert net_share(values, mask(1, 0)).share * values.mean() == pytest.approx(0.5)
    assert contribution_interval(scores, WITHOUT_DISTANCE, mask(1, 0)).paired.intervals[0].mean == -1.0


def test_scores_without_april_keep_every_block_and_the_neighbouring_days():
    signal_ms = [APRIL_START_MS - 1, APRIL_START_MS, APRIL_END_MS - 1, APRIL_END_MS]
    scores = error_scores(signal_ms, QUARTER_STARTS_UTC, band=[1, 9, 9, 2], full=[0] * 4)
    without = selected_rows(scores, ~in_april(scores.signal_ms))
    assert without.signal_ms.tolist() == [ms("2025-03-31 23:59:59.999"), ms("2025-05-01 00:00:00")]
    before, after = (compare(s, BAND, MLP, RETROSPECTIVE) for s in (scores, without))
    assert after.blocks == before.blocks
    assert [i.mean for i in after.paired.intervals] == [1.5] * 3
    assert after.paired.intervals[0].undefined > 0  # estrazioni con soli blocchi vuoti


def test_april_is_removed_before_thinning():
    signal_ms = np.array([APRIL_END_MS - H4_MS // 2, APRIL_END_MS])
    assert non_overlapping(signal_ms, np.ones(2, dtype=bool)).tolist() == [True, False]
    assert non_overlapping(signal_ms, ~in_april(signal_ms)).tolist() == [False, True]


def test_phase_is_the_quarter_hour_modulo_seventeen():
    assert N_PHASES == 17
    assert thinning_phase(np.array([0, 1, 16, 17, 35]) * M15_MS).tolist() == [0, 1, 16, 0, 1]


def test_phases_split_the_sample_without_overlaps_across_a_weekend():
    friday = SUNDAY_MS + 5 * DAY_MS
    monday = SUNDAY_MS + 8 * DAY_MS
    signal_ms = np.concatenate([start + np.arange(80) * M15_MS for start in (friday, monday)])
    phase = thinning_phase(signal_ms)
    parts = [signal_ms[phase == k] for k in range(17)]
    assert sorted(np.concatenate(parts).tolist()) == signal_ms.tolist()
    assert all(np.diff(part).min() > H4_MS for part in parts)


def test_phase_range_leaves_out_and_counts_undefined_phases():
    # Fase 0: 1 e 3, media 2. Fase 1: -1. Fase 2: 0, non positiva. Fase 3: indefinita. Le altre sono vuote.
    signal_ms = np.array([0, 17, 1, 2, 3]) * M15_MS
    values = np.array([1.0, 3.0, -1.0, 0.0, np.nan])

    def mean(rows):
        assert rows.any()  # una fase vuota non arriva alla statistica
        return float(values[rows].mean())

    assert phase_range(signal_ms, mean) == PhaseRange(-1.0, 2.0, 1, 3, 0, 2)


def test_phase_range_with_every_phase_defined():
    signal_ms = np.arange(18) * M15_MS
    assert phase_range(signal_ms, lambda rows: float(rows.sum())) == PhaseRange(1.0, 2.0, 17, 17, 1, 2)


def test_phase_range_without_a_defined_phase():
    found = phase_range(np.array([0]), lambda rows: float("nan"))
    assert math.isnan(found.lowest) and math.isnan(found.highest)
    assert (found.positive, found.defined, found.fewest_signals, found.most_signals) == (0, 0, 0, 1)


def test_april_halves_split_at_midnight_and_add_upper_and_lower():
    assert APRIL_MIDDLE_MS == ms("2025-04-16 00:00:00")
    signal_ms = np.array([APRIL_START_MS, APRIL_MIDDLE_MS - 1, APRIL_MIDDLE_MS])
    labels = np.array([U, E, L])
    band = np.array([[0.5, 0.25, 0.25], [0.25, 0.25, 0.5], [0.0, 1.0, 0.0]])
    mlp = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    series = {BAND: (signal_ms, labels, band), MLP: (signal_ms, labels, mlp)}
    scores = aligned_scores(series, QUARTER_STARTS_UTC)
    first = april_half(restricted(scores, APRIL_START_MS, APRIL_MIDDLE_MS))
    second = april_half(restricted(scores, APRIL_MIDDLE_MS, APRIL_END_MS))
    assert (first.signals, first.touches, first.observed_rate) == (2, 1, 0.5)
    assert first.predicted_rate == {BAND: 0.625, MLP: 0.5}
    assert first.brier == {BAND: 0.375, MLP: 0.0}
    assert (second.signals, second.touches, second.observed_rate) == (1, 1, 1.0)
    assert second.predicted_rate == {BAND: 1.0, MLP: 1.0}
    assert second.brier == {BAND: 0.0, MLP: 2.0}


@pytest.mark.parametrize(
    ("band", "full", "expected"),
    [
        ([1.5, 1.5], [0.5, 0.5], (0.5, 0.0, 0.5)),
        ([1.0, 1.0], [0.75, 1.25], (0.0, 0.5, -0.5)),
        ([0.75, 0.75], [0.75, 0.75], (-0.25, 0.25, -0.5)),
    ],
    ids=["only the band", "only the network", "both"],
)
def test_change_of_the_advantage_separates_band_and_network(band, full, expected):
    before = error_scores([0, 1, 2], [0, 9], band=[1, 1, 1], full=[0.5, 0.5, 0.5], reduced=[7, 7, 7])
    after = error_scores([3, 4], [0, 9], band=band, full=full, reduced=[7, 7])
    found = score_change(before, after, MLP)
    assert (found.band, found.model, found.advantage) == expected


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [(1, -1, True), (-1, 1, True), (1, 2, False), (-1, -2, False), (0, 1, False), (-1, 0, False), (0, 0, False)],
)
def test_order_is_reversed_only_with_strictly_opposite_signs(first, second, expected):
    # Differenze MLP completa meno MLP senza distanza nelle due metà.
    halves = [error_scores([0, 1], [0, 2], full=[2 + d, 2 + d], reduced=[2, 2]) for d in (first, second)]
    assert reversed_order(*halves) is expected


def test_seed_table_counts_the_seeds_with_a_worse_band():
    by_seed = {
        42 + k: error_scores([0, 1], [0, 2], band=[1, 1], full=[1 - d, 1 - d])
        for k, d in enumerate([0.5, 0.25, 0.25, -0.5, 0.0])
    }
    row = seed_table(by_seed, [(BAND, MLP)]).splitlines()[-1]
    cells = [cell.strip() for cell in row.strip("|").split("|")]
    assert cells[:7] == ["band minus mlp", "+0.50000", "+0.25000", "+0.25000", "-0.50000", "+0.00000", "+0.10000"]
    assert cells[-1] == "3 of 5"
