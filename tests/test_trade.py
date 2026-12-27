"""Vita di un trade a un lotto. Tutti i valori di questo file sono sintetici."""

import dataclasses
import math
from datetime import date

import numpy as np
import pytest
from synth import ms
from trade_paths import (
    DEFINED_MEAN,
    INSIDE,
    LONG_P,
    MID2,
    MIN,
    NO_ROLLOVER,
    SHORT_P,
    TOUCH,
    UNDEFINED_MEAN,
    D,
    T,
    double_touch_path,
    expiry_path,
    expiry_tick_then_gap_path,
    first_quote_on_threshold_path,
    gap_before_first_quote_on_threshold_path,
    gap_no_touch_path,
    gap_then_touch_path,
    lane,
    prudential_entry_and_exit_path,
    quotes,
    signal_barriers,
    steady,
    touch_path,
    touch_rows,
    with_distant_ticks,
)

from forex_prediction.candidates import DAY_MS as DAY
from forex_prediction.outcomes import Outcome, SignalBarriers, compute_outcomes_at
from forex_prediction.trade import (
    Choice,
    Direction,
    EntryStatus,
    charge_extra_cost,
    choose_direction,
    entry_quote,
    expected_values,
    expiry_mean,
    expiry_moves,
    least_favourable,
    life_window,
    rollover_instants,
    simulate_one_lot,
    trade_life,
    week_start_ms,
)
from forex_prediction.trading_calendar import H4_MS as H4
from forex_prediction.trading_calendar import ordinary_sessions
from forex_prediction.windows import commission_pips


def test_tick_at_the_signal_instant_is_the_first_quote():
    t = quotes([(T - 1000, 107_990, 107_992), (T, 108_000, 108_002), *steady(T + MIN, T + H4 + MIN)])
    long_, short = (entry_quote(t, T, MID2, D, d) for d in (Direction.LONG, Direction.SHORT))
    assert (long_.status, long_.ms, long_.price, short.price, long_.prudential) == (
        EntryStatus.ENTERED,
        T,
        108_002,
        108_000,
        False,
    )


def test_first_quote_on_threshold_expires_entry_and_keeps_the_outcome():
    rows = [(T - 1000, *INSIDE), (T + 5000, 108_099, 108_101), *steady(T + MIN, T + H4 + MIN)]  # mid2 216_200 = soglia
    expired = entry_quote(quotes(rows), T, MID2, D, Direction.LONG)
    assert (expired.status, expired.ms, expired.price, expired.mid2, expired.prudential) == (
        EntryStatus.EXPIRED,
        -1,
        -1,
        -1,
        False,
    )
    o = compute_outcomes_at(quotes(rows), np.array([T]), np.array([MID2]), np.array([D]))
    assert (Outcome(o.outcome[0]), bool(o.touch_on_first_quote[0])) == (Outcome.UPPER, True)


def test_mixed_first_millisecond_skips_entry():
    rows = [(T - 1000, *INSIDE), (T + 5000, *INSIDE), (T + 5000, 108_099, 108_101), *steady(T + MIN, T + H4 + MIN)]
    for direction in Direction:  # lo stato non dipende dalla direzione
        assert entry_quote(quotes(rows), T, MID2, D, direction).status == EntryStatus.SKIPPED_ORDER


def test_same_ms_inside_quotes_take_the_least_favourable_tick():
    # tick a: (108_000, 108_002) mid2 216_002; tick b: (107_998, 108_004) mid2 216_002
    rows = [
        (T - 1000, *INSIDE),
        (T + 5000, 108_000, 108_002),
        (T + 5000, 107_998, 108_004),
        *steady(T + MIN, T + H4 + MIN),
    ]
    long_, short = (entry_quote(quotes(rows), T, MID2, D, d) for d in (Direction.LONG, Direction.SHORT))
    assert (long_.price, long_.mid2, short.price, short.mid2, long_.prudential, short.prudential) == (
        108_004,
        216_002,
        107_998,
        216_002,
        True,
        True,
    )


def test_least_favourable_tick_carries_its_own_mid_into_the_commission():
    # tick a: (108_000, 108_002) mid2 216_002; tick b: (108_001, 108_007) mid2 216_008, ask più alto
    rows = [
        (T - 1000, *INSIDE),
        (T + 5000, 108_000, 108_002),
        (T + 5000, 108_001, 108_007),
        *steady(T + MIN, T + H4 + MIN),
    ]
    long_ = entry_quote(quotes(rows), T, MID2, D, Direction.LONG)
    assert (long_.price, long_.mid2) == (108_007, 216_008)  # prezzo e mid dallo stesso tick
    short = entry_quote(quotes(rows), T, MID2, D, Direction.SHORT)
    assert (short.price, short.mid2) == (108_000, 216_002)  # bid più basso: il tick a


def test_no_quote_before_expiry_skips_entry():
    t = quotes([(T - 1000, *INSIDE), (T + H4 + 1, *INSIDE)])
    assert entry_quote(t, T, MID2, D, Direction.LONG).status == EntryStatus.NO_QUOTE


def test_quote_exactly_at_expiry_is_still_a_first_quote():
    t = quotes([(T - 1000, *INSIDE), (T + H4, *INSIDE)])
    assert entry_quote(t, T, MID2, D, Direction.LONG).status == EntryStatus.ENTERED


def test_no_quote_at_all_after_the_signal_skips_entry():
    t = quotes([(T - 1000, *INSIDE)])
    assert entry_quote(t, T, MID2, D, Direction.SHORT).status == EntryStatus.NO_QUOTE


def test_equal_worst_price_takes_the_highest_mid_in_any_order():
    # tick a: (108_000, 108_004) mid2 216_004; tick b: (108_002, 108_004) mid2 216_006, stesso ask
    a, b = (T + 5000, 108_000, 108_004), (T + 5000, 108_002, 108_004)
    for group in ([a, b], [b, a]):  # l'ordine nello stesso millisecondo non decide
        rows = [(T - 1000, *INSIDE), *group, *steady(T + MIN, T + H4 + MIN)]
        long_ = entry_quote(quotes(rows), T, MID2, D, Direction.LONG)
        assert (long_.price, long_.mid2) == (108_004, 216_006)


def test_identical_duplicates_in_the_first_millisecond_are_not_prudential():
    rows = [(T - 1000, *INSIDE), (T + 5000, *INSIDE), (T + 5000, *INSIDE), *steady(T + MIN, T + H4 + MIN)]
    for direction in Direction:
        assert entry_quote(quotes(rows), T, MID2, D, direction).prudential is False


@pytest.mark.parametrize(
    "path",
    [
        touch_path,
        expiry_path,
        gap_then_touch_path,
        gap_no_touch_path,
        first_quote_on_threshold_path,
        gap_before_first_quote_on_threshold_path,
    ],
)
def test_distant_ticks_do_not_change_the_life(path):  # valori sintetici
    for d in Direction:
        near = trade_life(path(), T, MID2, D, d, NO_ROLLOVER)
        assert repr(trade_life(with_distant_ticks(path()), T, MID2, D, d, NO_ROLLOVER)) == repr(near)


@pytest.mark.parametrize(
    "path",
    [
        touch_path,
        expiry_path,
        gap_then_touch_path,
        gap_no_touch_path,
        first_quote_on_threshold_path,
        gap_before_first_quote_on_threshold_path,
    ],
)
def test_life_window_cuts_the_distant_ticks(path):  # valori sintetici
    # ogni percorso va dal tick prima del segnale al primo millisecondo dopo la scadenza: la finestra lo restituisce
    # intero e scarta i tick lontani; senza il taglio, S15 ricalcolerebbe gli esiti su tutto il periodo a ogni segnale
    window = life_window(with_distant_ticks(path()), T)
    assert window.utc_ms.tolist() == path().utc_ms.tolist()


def test_life_window_keeps_every_tick_of_the_first_millisecond_after_expiry():  # valori sintetici
    rows = [
        (T - 1000, *INSIDE),
        *steady(T + 1000, T + H4),
        (T + H4 + 1000, *INSIDE),
        (T + H4 + 1000, *TOUCH),
        (T + H4 + 2000, *INSIDE),
    ]
    assert life_window(quotes(rows), T).utc_ms.tolist()[-3:] == [T + H4 - 5 * MIN + 1000, T + H4 + 1000, T + H4 + 1000]


def test_tick_before_the_signal_decides_the_gap_even_among_distant_ticks():  # valori sintetici
    life = trade_life(
        with_distant_ticks(gap_before_first_quote_on_threshold_path()), T, MID2, D, Direction.LONG, NO_ROLLOVER
    )
    assert (life.outcome, life.entry.status) == (Outcome.INDETERMINATE, EntryStatus.EXPIRED)


def test_expiry_exit_takes_every_tick_of_the_first_millisecond_after_expiry():
    # valori sintetici: due quotazioni diverse a T + H4 + 1000, poi un tick dopo; long esce al bid più basso
    rows = [
        (T - 1000, *INSIDE),
        *steady(T + 1000, T + H4),
        (T + H4 + 1000, 108_050, 108_052),
        (T + H4 + 1000, 108_049, 108_053),
        (T + H4 + 2000, *INSIDE),
        (T + 3 * H4, *INSIDE),
    ]
    life = trade_life(quotes(rows), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    assert (life.outcome, life.exit_ms, life.exit_price, life.prudential) == (
        Outcome.EXPIRY,
        T + H4 + 1000,
        108_049,
        True,
    )


def test_expiry_exit_is_the_tick_at_expiry_even_before_a_gap():
    life = trade_life(expiry_tick_then_gap_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    assert (life.outcome, life.exit_ms, life.known) == (Outcome.EXPIRY, T + H4, True)


def test_commission_is_converted_at_the_execution_mid():
    assert commission_pips(216_002) == pytest.approx(2.60 * 1.08001 / 10)


def test_rollover_is_five_pm_new_york():
    assert rollover_instants(ordinary_sessions(date(2024, 5, 13), date(2024, 5, 13)))[0] == ms("2024-05-13 21:00:00")


def test_long_touch_net_pips():  # tocco superiore a T + 30 min: bid 108_100, ask 108_102 (mid2 216_202)
    life = trade_life(touch_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    assert (life.outcome, life.exit_ms, life.exit_price, life.busy_until_ms) == (
        Outcome.UPPER,
        T + 30 * MIN,
        108_100,
        T + 30 * MIN,
    )
    assert life.gross_pips == pytest.approx(9.8)  # (108_100 − 108_002) / 10
    assert life.net_pips == pytest.approx(9.2381348)  # 9,8 − 0,2808026 − 0,2810626


def test_short_enters_on_bid_and_exits_on_ask():
    life = trade_life(touch_path(), T, MID2, D, Direction.SHORT, NO_ROLLOVER)
    assert (life.entry.price, life.exit_price) == (108_000, 108_102)
    assert life.net_pips == pytest.approx(-10.7618652)  # (108_000 − 108_102) / 10 = −10,2; − 0,2808026 − 0,2810626


def test_expiry_exit_on_first_tick_at_or_after_expiry():  # ultimo tick a T + H4 + 1000: bid 108_050, ask 108_052
    life = trade_life(expiry_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    assert (life.outcome, life.exit_ms, life.exit_price) == (Outcome.EXPIRY, T + H4 + 1000, 108_050)
    assert life.net_pips == pytest.approx(4.2382648)  # (108_050 − 108_002) / 10 = 4,8; − 0,2808026 − 0,2809326


# (108_100, 108_102) e (108_103, 108_105) nello stesso ms
def test_same_ms_touch_ticks_take_the_least_favourable_exit():
    long_, short = (trade_life(double_touch_path(), T, MID2, D, d, NO_ROLLOVER) for d in Direction)
    assert (long_.exit_price, long_.prudential, short.exit_price, short.prudential) == (108_100, True, 108_105, True)


def test_prudential_entry_and_exit_count_once():
    life = trade_life(prudential_entry_and_exit_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    assert life.prudential is True and isinstance(life.prudential, bool)


def test_gap_makes_the_result_unknown_but_the_trade_executed():  # lacuna di 20 min dopo l'ingresso, tocco a T + 60 min
    life = trade_life(gap_then_touch_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    assert (life.executed, life.known, life.outcome, life.busy_until_ms) == (
        True,
        False,
        Outcome.INDETERMINATE,
        T + 60 * MIN,
    )
    assert math.isnan(life.net_pips) and math.isnan(life.commission_pips)


def test_gap_without_touch_blocks_until_expiry():
    assert trade_life(gap_no_touch_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER).busy_until_ms == T + H4


def test_rollover_crossing_keeps_pre_swap_pips_and_unknown_net():
    life = trade_life(touch_path(), T, MID2, D, Direction.LONG, np.array([T + 10 * MIN]))
    assert life.crosses_rollover and life.pre_swap_pips == pytest.approx(9.2381348) and math.isnan(life.net_pips)


def test_rollover_counts_after_the_entry_up_to_the_exit_included():
    at_entry = trade_life(touch_path(), T, MID2, D, Direction.LONG, np.array([T + 1000]))
    at_exit = trade_life(touch_path(), T, MID2, D, Direction.LONG, np.array([T + 30 * MIN]))
    assert (at_entry.crosses_rollover, at_exit.crosses_rollover) == (False, True)
    assert at_entry.net_pips == pytest.approx(9.2381348)


def test_expired_entry_has_zero_trades_and_zero_commission():
    life = trade_life(first_quote_on_threshold_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    assert (life.executed, life.commission_pips, life.busy_until_ms) == (False, 0.0, -1)


def test_touch_millisecond_with_an_inside_tick_exits_on_the_touching_tick_only():
    # nel millisecondo del tocco: tick INSIDE (108_000, 108_002) e tick che tocca (108_100, 108_102)
    path = quotes(touch_rows(touch=(INSIDE, TOUCH)))
    long_, short = (trade_life(path, T, MID2, D, d, NO_ROLLOVER) for d in Direction)
    assert (long_.exit_price, long_.prudential, short.exit_price, short.prudential) == (108_100, False, 108_102, False)


# Scadenze (valori sintetici): ingresso a t + 1000 sul tick INSIDE (mid2 216_002), uscita sul primo tick alla scadenza
# o dopo, a t + H4 + 1000, senza tocchi.
def expiry_rows(t, exit_quote, entry=(INSIDE,)):
    return [
        (t - 1000, *INSIDE),
        *((t + 1000, *q) for q in entry),
        *steady(t + 5 * MIN + 1000, t + H4),
        (t + H4 + 1000, *exit_quote),
    ]


EXIT_PLUS_5 = (108_050, 108_052)  # mid2 216_102: +100 / 20 = +5,0 pip dal mid2 d'ingresso 216_002
EXIT_PLUS_2 = (108_020, 108_022)  # mid2 216_042: +40 / 20 = +2,0 pip
MIXED_ENTRY = (INSIDE, (107_998, 108_004))  # due quotazioni diverse, entrambe dentro: prezzo prudenziale


def expiry_fixture(*specs):
    """specs: (segnale, quotazione d'uscita[, quotazioni d'ingresso]).

    Restituisce ticks, barriere, esiti e variazioni.
    """
    ticks = quotes(sorted(row for spec in specs for row in expiry_rows(*spec)))
    signals = np.array([spec[0] for spec in specs], dtype=np.int64)
    barriers = SignalBarriers(
        signals, np.full(len(specs), MID2, dtype=np.int64), np.full(len(specs), D), np.full(len(specs), 1.0)
    )
    outcomes = compute_outcomes_at(ticks, barriers.signal_ms, barriers.mid2, barriers.distance_pips)
    return outcomes, expiry_moves(ticks, barriers, outcomes)


def abc():
    """A (T, +5,0 pip), B (T + 7 giorni, +2,0 pip), C (T + 1 giorno, ingresso prudenziale: non utilizzabile)."""
    return expiry_fixture((T, EXIT_PLUS_5), (T + 7 * DAY, EXIT_PLUS_2), (T + DAY, EXIT_PLUS_5, MIXED_ENTRY))


def test_week_starts_on_sunday_utc():
    assert week_start_ms(ms("2024-05-14 10:00:00")) == ms("2024-05-12 00:00:00")
    assert week_start_ms(ms("2024-05-12 00:00:00")) == ms("2024-05-12 00:00:00")
    assert week_start_ms(ms("2024-05-11 23:59:59.999")) == ms("2024-05-05 00:00:00")


def test_expiry_moves_are_signed_mid_changes_and_nan_when_not_usable():
    outcomes, moves = abc()
    assert [Outcome(o) for o in outcomes.outcome] == [Outcome.EXPIRY] * 3
    assert moves.move_pips[:2].tolist() == [5.0, 2.0] and math.isnan(moves.move_pips[2])
    assert moves.entry_ms.tolist() == [T + 1000, T + 7 * DAY + 1000, -1]
    assert moves.exit_ms.tolist() == [T + H4 + 1000, T + 7 * DAY + H4 + 1000, -1]


def test_expiry_move_is_not_usable_with_a_prudential_exit():
    # due quotazioni diverse nel millisecondo di uscita: l'ordine non è dimostrabile
    # e la variazione dipenderebbe da esso
    ticks = quotes(expiry_rows(T, EXIT_PLUS_5) + [(T + H4 + 1000, *EXIT_PLUS_2)])
    barriers = SignalBarriers(np.array([T]), np.array([MID2]), np.array([D]), np.array([1.0]))
    outcomes = compute_outcomes_at(ticks, barriers.signal_ms, barriers.mid2, barriers.distance_pips)
    moves = expiry_moves(ticks, barriers, outcomes)
    assert (Outcome(outcomes.outcome[0]), math.isnan(moves.move_pips[0]), moves.exit_ms[0]) == (
        Outcome.EXPIRY,
        True,
        -1,
    )


def test_expiry_move_is_not_defined_on_a_touch():
    ticks = touch_path()
    barriers = SignalBarriers(np.array([T]), np.array([MID2]), np.array([D]), np.array([1.0]))
    outcomes = compute_outcomes_at(ticks, barriers.signal_ms, barriers.mid2, barriers.distance_pips)
    moves = expiry_moves(ticks, barriers, outcomes)
    assert (Outcome(outcomes.outcome[0]), math.isnan(moves.move_pips[0]), moves.entry_ms[0]) == (
        Outcome.UPPER,
        True,
        -1,
    )
    assert expiry_mean(moves, outcomes, np.array([True]), T + 30 * DAY).total == 0


def test_expiry_mean_on_usable_expiries():
    outcomes, moves = abc()
    m = expiry_mean(moves, outcomes, np.array([True, True, True]), boundary_ms=T + 30 * DAY)
    assert (m.mean_pips, m.usable, m.total, m.weeks, m.single_week) == (pytest.approx(3.5), 2, 3, 2, False)


# B a T + 5 ore (invece di T + 1 ora, per non sovrapporre i tick): stessa settimana di A
def test_single_week_is_flagged():
    outcomes, moves = expiry_fixture((T, EXIT_PLUS_5), (T + 5 * 60 * MIN, EXIT_PLUS_2))
    m = expiry_mean(moves, outcomes, np.array([True, True]), T + 30 * DAY)
    assert (m.usable, m.weeks, m.single_week) == (2, 1, True)


def test_expiry_mean_is_undefined_without_usable_expiries():
    outcomes, moves = abc()
    m = expiry_mean(moves, outcomes, np.array([False, False, True]), T + 30 * DAY)
    assert (m.defined, m.usable, m.total) == (False, 0, 1) and math.isnan(m.mean_pips)


# esito noto a T + H4 < confine, tick di uscita a T + H4 + 1000 >= confine
def test_exit_after_the_boundary_is_not_usable():
    outcomes, moves = abc()
    m = expiry_mean(moves, outcomes, np.array([True, False, False]), boundary_ms=T + H4 + 500)
    assert (m.usable, m.total) == (0, 1)


def test_expected_values():
    long_, short = expected_values(np.array([[0.5, 0.2, 0.3]]), np.array([10.0]), 2.0, np.array([1.5]))
    assert (long_[0], short[0]) == (pytest.approx(2.1), pytest.approx(-5.1))


def test_choose_direction():
    got = choose_direction(np.array([2.1, -0.4, 0.0, -1.0, 1.0]), np.array([-5.1, 0.3, -1.0, 0.0, 1.0]))
    assert got.tolist() == [Choice.LONG, Choice.SHORT, Choice.NONE, Choice.NONE, Choice.TIE]


def test_expiry_moves_reject_barriers_and_outcomes_of_different_signals():
    ticks = quotes(steady(T - 1000, T + 2 * H4))
    barriers = SignalBarriers(np.array([T, T + MIN]), np.array([MID2, MID2]), np.array([D, D]), np.array([1.0, 1.0]))
    for signals in (np.array([T]), np.array([T, T + 2 * MIN])):  # un segnale in meno, poi un segnale diverso
        outcomes = compute_outcomes_at(ticks, signals, np.full(len(signals), MID2), np.full(len(signals), D))
        with pytest.raises(ValueError, match="segnali diversi"):
            expiry_moves(ticks, barriers, outcomes)


def lot(signals, probabilities, ticks, mean=DEFINED_MEAN, cost=0.5, **kwargs):
    barriers = signal_barriers(signals, cost=cost)
    return simulate_one_lot(ticks, barriers, np.array(probabilities), mean, NO_ROLLOVER, **kwargs)


def test_opposite_signal_keeps_the_original_exit():
    # S1 a T long, tocco superiore a T + 30 min; S2 a T + 15 min short; S3 a T + 45 min long, tocco a T + 75 min
    sim = lot([T, T + 15 * MIN, T + 45 * MIN], [LONG_P, SHORT_P, LONG_P], lane(touches=(T + 30 * MIN, T + 75 * MIN)))
    assert sim.position_open.tolist() == [False, True, False]
    assert sim.choice.tolist() == [Choice.LONG, Choice.NONE, Choice.LONG]
    assert [(t.signal_ms, t.direction, t.exit_ms) for t in sim.trades] == [
        (T, Direction.LONG, T + 30 * MIN),
        (T + 45 * MIN, Direction.LONG, T + 75 * MIN),
    ]
    assert sim.busy_until_ms == T + 75 * MIN
    assert np.isnan(sim.ev_long[1]) and np.isnan(sim.ev_short[1])  # posizione occupata: nessun valore atteso
    assert sim.ev_long[[0, 2]].tolist() == [pytest.approx(6.5)] * 2


def test_exit_at_the_signal_instant_keeps_the_position_open():
    # uscita esattamente a T + 30 min, S2 a T + 30 min (occupata), S3 un millisecondo dopo (libera)
    sim = lot([T, T + 30 * MIN, T + 30 * MIN + 1], [LONG_P] * 3, lane(touches=(T + 30 * MIN,)))
    assert sim.position_open.tolist() == [False, True, False]
    assert [t.signal_ms for t in sim.trades] == [T, T + 30 * MIN + 1]


def test_expired_entry_costs_nothing_and_frees_the_next_signal():
    # S1: prima quotazione a T + 1000 con mid2 216_200 = soglia, ingresso scaduto; S2 a T + 10 min entra sul tick
    # a T + 10 min + 1000 ed esce sul primo tick a T + 10 min + H4 (T + 250 min + 1000), senza tocchi
    sim = lot([T, T + 10 * MIN], [LONG_P, LONG_P], lane(entry=((108_099, 108_101),)))
    assert (sim.entries, sim.expired_entries, sim.position_open.tolist()) == (1, 1, [False, False])
    assert [t.executed for t in sim.trades] == [False, True]
    assert sim.busy_until_ms == T + 250 * MIN + 1000


def test_skipped_entries_are_counted_and_leave_the_position_free():
    # S1: due quotazioni diverse nel primo millisecondo, una sulla soglia (ordine incerto); S2: nessun tick
    # fino alla scadenza (l'ultimo tick è a T + 2 * H4, S2 è a T + 3 * H4)
    ticks = lane(entry=(INSIDE, (108_099, 108_101)))
    sim = lot([T, T + 3 * H4], [LONG_P, LONG_P], ticks)
    assert (sim.entries, sim.skipped_entries, sim.expired_entries, sim.position_open.tolist()) == (
        0,
        2,
        0,
        [False, False],
    )
    assert sim.busy_until_ms == -1
    assert math.isnan(sim.mean_net_pips) and sim.total_net_pips == 0.0


def test_unknown_exit_blocks_until_observed_touch():
    # S1 entra a T + 1000, poi nessun tick fino a T + 20 min + 1000 (lacuna di 20 min): esito indeterminato; il
    # primo mid sulla soglia dopo l'ingresso è a T + 60 min. S2 a T + 40 min è occupata, S3 a T + 70 min è libera
    # e esce sul primo tick a T + 70 min + H4 (T + 310 min + 1000, INSIDE): bid 108_000, ask d'ingresso 108_002
    sim = lot(
        [T, T + 40 * MIN, T + 70 * MIN],
        [LONG_P] * 3,
        lane(touches=(T + 60 * MIN,), gap=(T + 1000, T + 20 * MIN + 1000)),
    )
    assert (sim.entries, sim.unknown, sim.known, sim.position_open.tolist()) == (2, 1, 1, [False, True, False])
    assert math.isnan(sim.total_net_pips)
    # S3: lordo (108_000 - 108_002) / 10 = -0,2; commissioni 2 * 2,60 * 1,08001 / 10 = 0,5616052; netto -0,7616052
    assert sim.mean_net_pips == pytest.approx(-0.7616052)


def test_unknown_exit_is_counted_as_one_entry():
    sim = lot([T], [LONG_P], lane(gap=(T + 1000, T + 20 * MIN + 1000)))
    assert (sim.entries, sim.unknown, sim.known, sim.busy_until_ms) == (1, 1, 0, T + H4)
    assert math.isnan(sim.mean_net_pips) and math.isnan(sim.total_net_pips)


def test_known_trades_sum_and_average_net_pips():
    # due long con tocco superiore: S1 a T (tocco a T + 30 min), S2 a T + 45 min (tocco a T + 75 min). Ciascuno:
    # lordo (108_100 - 108_002) / 10 = 9,8; commissioni 0,2808026 + 0,2810626; netto 9,2381348
    sim = lot([T, T + 45 * MIN], [LONG_P] * 2, lane(touches=(T + 30 * MIN, T + 75 * MIN)))
    assert (sim.known, sim.unknown) == (2, 0)
    assert (sim.mean_net_pips, sim.total_net_pips) == (pytest.approx(9.2381348), pytest.approx(2 * 9.2381348))


def test_prudential_trade_is_counted_once():
    sim = lot([T], [LONG_P], lane(entry=MIXED_ENTRY, touches=(T + 30 * MIN,)))
    assert (sim.entries, sim.prudential) == (1, 1)


def test_undefined_expiry_mean_makes_the_simulation_not_evaluable():
    sim = lot([T, T + 10 * MIN], [LONG_P, SHORT_P], lane(), mean=UNDEFINED_MEAN)
    assert (sim.evaluable, sim.trades, sim.entries, sim.positive_ties, sim.busy_until_ms) == (False, [], 0, 0, -1)
    assert sim.choice.tolist() == [Choice.NONE, Choice.NONE]
    assert sim.position_open.tolist() == [False, False]
    assert np.isnan(sim.ev_long).all() and np.isnan(sim.ev_short).all()
    assert sim.expiry_mean is UNDEFINED_MEAN


def test_not_evaluable_simulation_keeps_the_initial_position_open():
    # posizione iniziale aperta fino a T + 1 min: il segnale a T è coperto, quello a T + 2 min no; nulla cambia
    sim = lot([T, T + 2 * MIN], [LONG_P, SHORT_P], lane(), mean=UNDEFINED_MEAN, busy_until_ms=T + MIN)
    assert (sim.evaluable, sim.trades, sim.busy_until_ms) == (False, [], T + MIN)
    assert sim.position_open.tolist() == [True, False]
    assert sim.choice.tolist() == [Choice.NONE, Choice.NONE]


def test_positive_tie_is_skipped_and_counted():  # costo negativo (impossibile nei dati) per forzare la parità
    sim = lot([T], [[0.5, 0.5, 0.0]], lane(), cost=-1.0)  # long e short valgono entrambi +1,0 pip
    assert (sim.positive_ties, sim.trades, sim.choice.tolist(), sim.position_open.tolist()) == (
        1,
        [],
        [Choice.TIE],
        [False],
    )


def test_initial_busy_until_carries_the_position_over():
    # posizione aperta fino a T + 1 min: il segnale a T è occupato, quello a T + 2 min è libero
    sim = lot([T, T + 2 * MIN], [LONG_P] * 2, lane(), busy_until_ms=T + MIN)
    assert sim.position_open.tolist() == [True, False]
    assert [t.signal_ms for t in sim.trades] == [T + 2 * MIN]
    assert (
        lot([T], [LONG_P], lane(), busy_until_ms=T + MIN).busy_until_ms == T + MIN
    )  # nessun ingresso: stato invariato


def test_least_favourable_picks_the_same_tick_as_the_execution():
    # sintetico: due tick dello stesso millisecondo, il secondo ha l'ask più alto e il bid più basso
    bid, ask = np.array([108_000, 107_998]), np.array([108_002, 108_004])
    assert (least_favourable(bid, ask, buy=True), least_favourable(bid, ask, buy=False)) == (1, 1)


def test_least_favourable_breaks_a_price_tie_with_the_higher_mid():
    # sintetico: stesso ask, il primo tick ha il bid più alto e quindi il mid più alto
    bid, ask = np.array([108_000, 107_996]), np.array([108_002, 108_002])
    assert least_favourable(bid, ask, buy=True) == 0


def test_exit_mid2_is_the_mid_of_the_exit_tick():
    assert trade_life(touch_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER).exit_mid2 == 216_202


def test_exit_mid2_is_minus_one_without_an_exit():
    life = trade_life(gap_then_touch_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    assert (life.exit_price, life.exit_mid2) == (-1, -1)


# Costo extra per trade completato (issue #64), valori sintetici.


@pytest.mark.parametrize("direction", list(Direction))
def test_extra_cost_is_charged_once_per_executed_trade(direction):
    life = trade_life(touch_path(), T, MID2, D, direction, NO_ROLLOVER)
    charged = charge_extra_cost(life, 0.5)
    assert life.pre_swap_pips - charged.pre_swap_pips == pytest.approx(0.5)
    assert life.net_pips - charged.net_pips == pytest.approx(0.5)
    assert dataclasses.replace(charged, pre_swap_pips=life.pre_swap_pips, net_pips=life.net_pips) == life
    barriers, probabilities = signal_barriers([T]), np.array([LONG_P if direction == Direction.LONG else SHORT_P])
    one = simulate_one_lot(touch_path(), barriers, probabilities, DEFINED_MEAN, NO_ROLLOVER, extra_cost_pips=0.5)
    assert one.trades == [charged]


def test_extra_cost_leaves_expired_and_unknown_results_alone():
    expired = trade_life(first_quote_on_threshold_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    assert charge_extra_cost(expired, 0.5) == expired and (expired.executed, expired.net_pips) == (False, 0.0)
    unknown = trade_life(gap_then_touch_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    charged = charge_extra_cost(unknown, 0.5)
    assert unknown.executed and math.isnan(charged.pre_swap_pips) and math.isnan(charged.net_pips)
    # rollover attraversato: lo swap è ignoto, quindi il trade non paga nulla e il valore prima dello swap resta com'era
    crossed = trade_life(touch_path(), T, MID2, D, Direction.LONG, np.array([T + 10 * MIN]))
    charged = charge_extra_cost(crossed, 0.5)
    assert math.isfinite(crossed.pre_swap_pips) and charged.pre_swap_pips == crossed.pre_swap_pips
    assert crossed.executed and math.isnan(charged.net_pips)
