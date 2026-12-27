"""Esposizione e confronti fra modelli e regole semplici. Tutti i valori di questo file sono sintetici."""

import math

import numpy as np
import pytest
from synth import economic_trades, ms
from trade_paths import DEFINED_MEAN, H4, MIN, NO_ROLLOVER, T, double_touch_path, lane, signal_barriers

from forex_prediction.account import Decision
from forex_prediction.analysis_archive import trade_columns
from forex_prediction.blocks import DAY_MS, WEEK_MS
from forex_prediction.predictive_test import INCOMPLETE
from forex_prediction.rule_comparison import compare_with_rule, eligible_path, market_time, opposite_rules
from forex_prediction.simple_rules import HOUR_MS, rule_probabilities
from forex_prediction.trade_concentration import rows_where
from forex_prediction.trading_calendar import Session
from forex_prediction.validation_simulations import QuarterInputs, simulate_validation
from forex_prediction.windows import commission_pips

START = ms("2024-05-05 00:00:00")  # domenica: otto settimane intere, quindi 8, 4 e 2 blocchi
WEEKS = 8
PERIOD = [START, START + WEEKS * WEEK_MS]
HIGHER, INCONCLUSIVE, LOWER = "model higher", "inconclusive", "rule higher"


def test_eligible_path_counts_only_eligible_signals():
    entered, no_choice = Decision.ENTERED, Decision.NO_CHOICE
    decision = np.array([entered, entered, Decision.POSITION_OPEN, no_choice, Decision.EXPIRED], dtype=np.int8)
    path = eligible_path({"decision": decision}, np.array([False, True, True, False, True]))
    assert (path.admitted, path.flat, path.positive, path.entered) == (3, 2, 2, 1)
    assert path.decisions == {d: int(d in (entered, Decision.POSITION_OPEN, Decision.EXPIRED)) for d in Decision}


def positions(*trades):
    """Colonne di trade `(ingresso, uscita, posizione occupata fino a)`, in ore da `START`; `None` è un'uscita ignota.

    In coda c'è un segnale senza ingresso, con gli istanti a -1 come in `trade_columns`.
    """

    def instants(k):
        return np.array([-1 if t[k] is None else START + round(t[k] * HOUR_MS) for t in trades] + [-1], dtype=np.int64)

    return {
        "decision": np.array([Decision.ENTERED] * len(trades) + [Decision.POSITION_OPEN], dtype=np.int8),
        "entry_ms": instants(0),
        "exit_ms": instants(1),
        "busy_until_ms": instants(2),
    }


def sessions(*hours):
    return [Session(START + a * HOUR_MS, START + b * HOUR_MS) for a, b in hours]


def test_market_time_counts_only_open_sessions():
    # mercato aperto fra le ore 10-20 e 22-32; il secondo trade va da 18 a 23, con due ore di chiusura in mezzo
    found = market_time(positions((11, 12.5, 12.5), (18, 23, 23)), sessions((10, 20), (22, 32)), PERIOD)
    assert (found.entries, found.hours, found.open_hours) == (2, 4.5, 20.0)
    assert (found.share, found.mean_hours) == (0.225, 2.25)


def test_market_time_stops_at_the_end_of_the_period():
    # periodo di 24 ore: la prima sessione comincia tre ore prima, l'ultima finisce sei ore dopo; una terza è fuori
    open_hours = sessions((-3, 5), (20, 30), (40, 50))
    found = market_time(positions((22, 26, 26)), open_hours, [START, START + DAY_MS])
    assert (found.hours, found.open_hours) == (2.0, 9.0)


def test_market_time_of_an_unknown_exit_reaches_busy_until():
    found = market_time(positions((11, None, 15), (16, 17, 19)), sessions((10, 20)), PERIOD)
    assert (found.entries, found.hours) == (2, 5.0)  # con l'uscita conosciuta conta l'uscita


def test_market_time_without_entries():
    found = market_time(positions(), sessions((10, 20)), PERIOD)
    assert (found.entries, found.hours, found.open_hours, found.share) == (0, 0.0, 10.0, 0.0)
    assert math.isnan(found.mean_hours)


def weekly(*pips_by_week):
    """Trade con i pip dati per ogni settimana del periodo, entrati a un'ora l'uno dall'altro."""
    trades = [
        (START + week * WEEK_MS + (k + 1) * HOUR_MS, value)
        for week, pips in enumerate(pips_by_week)
        for k, value in enumerate(pips)
    ]
    return economic_trades([t for t, _ in trades], [value for _, value in trades])


def compared(own, other):
    return compare_with_rule("mlp", "always long", own, other, PERIOD)


def limits(comparison):
    return [(i.mean, i.lower, i.upper, i.undefined) for i in comparison.intervals]


def test_differences_are_model_minus_rule():
    # ogni settimana +2 due volte contro -1 quattro volte: medie 2 e -1; totali 4 e -4, cioè 8 a settimana
    model, rule = weekly(*[[2.0] * 2] * WEEKS), weekly(*[[-1.0] * 4] * WEEKS)
    found, swapped = compared(model, rule), compared(rule, model)
    assert (found.model, found.rule) == ("mlp", "always long")
    assert limits(found.mean) == [(3.0, 3.0, 3.0, 0)] * 3
    assert limits(found.total) == [(64.0, 64.0, 64.0, 0)] * 3
    assert found.mean.readings == found.total.readings == (HIGHER,) * 3
    assert limits(swapped.mean) == [(-3.0, -3.0, -3.0, 0)] * 3
    assert limits(swapped.total) == [(-64.0, -64.0, -64.0, 0)] * 3
    assert swapped.mean.readings == swapped.total.readings == (LOWER,) * 3


def test_total_difference_uses_the_same_draws_for_both_series():
    series = weekly(*([10.0 * week - 25.0, 1.0] for week in range(WEEKS)))
    found = compared(series, series)
    assert limits(found.total) == limits(found.mean) == [(0.0, 0.0, 0.0, 0)] * 3
    assert found.mean.readings == found.total.readings == (INCONCLUSIVE,) * 3


def test_empty_weeks_leave_the_mean_undefined_and_the_total_defined():
    found = compared(weekly([], [], [4.0]), weekly(*[[1.0]] * WEEKS))
    assert all(0 < i.undefined < 10_000 for i in found.mean.intervals)
    assert [i.undefined for i in found.total.intervals] == [0, 0, 0]
    assert [i.mean for i in found.total.intervals] == [-4.0] * 3
    # senza la settimana del modello il totale vale 0 - 8: è il limite inferiore
    assert [i.lower for i in found.total.intervals] == [-8.0] * 3


@pytest.mark.parametrize("unknown_in_the_model", [False, True])
def test_unknown_outcome_blocks_the_total_only(unknown_in_the_model):
    known, partial = weekly(*[[2.0]] * WEEKS), weekly([-1.0, math.nan], *[[-1.0]] * (WEEKS - 1))
    found = compared(partial, known) if unknown_in_the_model else compared(known, partial)
    assert np.isnan([row[:3] for row in limits(found.total)]).all()
    assert found.total.readings == (INCOMPLETE,) * 3
    assert not found.total.duration_dependent
    expected = -3.0 if unknown_in_the_model else 3.0
    assert limits(found.mean) == [(expected, expected, expected, 0)] * 3


def test_series_without_known_trades():
    empty, series = weekly(), weekly(*[[1.5]] * WEEKS)
    for found, total, reading in (
        (compared(series, empty), 12.0, HIGHER),
        (compared(empty, series), -12.0, LOWER),
    ):
        assert found.mean.readings == (INCOMPLETE,) * 3
        assert np.isnan([i.mean for i in found.mean.intervals]).all()
        assert limits(found.total) == [(total, total, total, 0)] * 3
        assert found.total.readings == (reading,) * 3


def test_three_durations_in_order():
    # +3 e -2 a settimane alterne: ogni blocco di due o quattro settimane è positivo, quelli di una no
    found = compared(weekly(*[[3.0], [-2.0]] * (WEEKS // 2)), weekly())
    assert [i.weeks for i in found.mean.intervals] == [i.weeks for i in found.total.intervals] == [1, 2, 4]
    assert found.total.readings == (INCONCLUSIVE, HIGHER, HIGHER)
    assert found.total.duration_dependent


def rule_columns(rule, signals, ticks):
    """Le righe a un lotto di `trade_columns` per una regola simulata su `ticks`."""
    barriers = signal_barriers(signals)
    inputs = QuarterInputs(np.arange(len(signals)), rule_probabilities(rule, barriers.signal_ms), DEFINED_MEAN)
    columns = trade_columns("economic", simulate_validation(rule, ticks, barriers, [inputs], NO_ROLLOVER, []), barriers)
    return rows_where(columns, simulation="one_lot")


def both_rules(signals, ticks):
    return rule_columns("always long", signals, ticks), rule_columns("always short", signals, ticks)


SIGNALS = [T, T + 15 * MIN, T + 45 * MIN]  # il secondo trova la posizione aperta


def test_opposite_rules_share_signals_and_exits():
    found = opposite_rules(*both_rules(SIGNALS, lane(touches=(T + 30 * MIN, T + 75 * MIN))))
    assert (found.entries, found.same_signal, found.same_exit) == ((2, 2), 2, 2)
    # per ogni segnale due trade, long e short: ciascuno paga 0,2 pip di spread e le commissioni dei due lati, con
    # ingresso al mid2 216_002 e uscita al mid2 216_202
    trades = 2 * 2
    spread = trades * 0.2
    commissions = trades * (commission_pips(216_002) + commission_pips(216_202))
    assert (found.mid_pips, found.spread_pips) == (0.0, pytest.approx(spread))
    assert found.commission_pips == pytest.approx(commissions)
    assert found.combined_pips == pytest.approx(-(spread + commissions))


def test_opposite_rules_that_leave_on_different_quotes_keep_a_price_move():
    # due quotazioni nel millisecondo del tocco: il long esce al bid più basso (mid2 216_202), lo short all'ask più
    # alto (mid2 216_208). Stesso segnale e stessa uscita, ma lo short perde 6 / 20 = 0,3 pip di mid in più
    found = opposite_rules(*both_rules([T], double_touch_path()))
    assert (found.entries, found.same_signal, found.same_exit) == ((1, 1), 1, 1)
    commissions = 2 * commission_pips(216_002) + commission_pips(216_202) + commission_pips(216_208)
    assert found.mid_pips == pytest.approx(-0.3)
    assert found.spread_pips == pytest.approx(0.4)
    assert found.commission_pips == pytest.approx(commissions)
    assert found.combined_pips == pytest.approx(-0.3 - 0.4 - commissions)


def test_opposite_rules_with_a_different_exit():
    long, short = both_rules(SIGNALS, lane(touches=(T + 30 * MIN, T + 75 * MIN)))
    moved = short | {"exit_ms": short["exit_ms"] + np.array([0, 0, 1])}
    found = opposite_rules(long, moved)
    assert (found.same_signal, found.same_exit) == (2, 1)
    missing = short | {"decision": np.array([Decision.ENTERED, Decision.POSITION_OPEN, Decision.EXPIRED])}
    for first, second, entries in ((long, missing, (2, 1)), (missing, long, (1, 2))):
        found = opposite_rules(first, second)
        assert (found.entries, found.same_signal, found.same_exit) == (entries, 1, 1)


def test_opposite_rules_with_an_unknown_outcome():
    # 25 minuti senza tick dopo il primo ingresso: uscita non ricostruibile in entrambe, posizione fino a T + 4 ore
    signals = [T, T + H4 + 15 * MIN]
    ticks = lane(gap=(T + 2000, T + 25 * MIN), touches=(T + H4 + 30 * MIN,), end=T + 3 * H4)
    found = opposite_rules(*both_rules(signals, ticks))
    assert (found.entries, found.same_signal, found.same_exit) == ((2, 2), 2, 1)
    parts = (found.mid_pips, found.spread_pips, found.commission_pips, found.combined_pips)
    assert np.isnan(parts).all()  # il secondo trade è conosciuto, ma da solo non dà la somma


@pytest.mark.parametrize("swapped", [False, True])
def test_opposite_rules_with_an_unknown_outcome_in_one_series_only(swapped):
    """Un ignoto in una sola delle due serie, in qualunque posizione, rende `nan` le parti e la somma."""
    # tick sintetici: il primo trade ha l'uscita ignota; una serie non vi entra e le resta il solo trade conosciuto
    signals = [T, T + H4 + 15 * MIN]
    ticks = lane(gap=(T + 2000, T + 25 * MIN), touches=(T + H4 + 30 * MIN,), end=T + 3 * H4)
    long, short = both_rules(signals, ticks)
    short = short | {"decision": np.array([Decision.EXPIRED, Decision.ENTERED])}
    found = opposite_rules(short, long) if swapped else opposite_rules(long, short)
    assert found.entries == ((1, 2) if swapped else (2, 1))
    parts = (found.mid_pips, found.spread_pips, found.commission_pips, found.combined_pips)
    assert np.isnan(parts).all()


def test_opposite_rules_need_the_same_signals():
    long, short = both_rules(SIGNALS, lane(touches=(T + 30 * MIN, T + 75 * MIN)))
    with pytest.raises(ValueError, match="segnali"):
        opposite_rules(long, short | {"signal_ms": short["signal_ms"] + 1})
