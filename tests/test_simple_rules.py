"""Regole semplici nella simulazione a un lotto. Tutti i valori di questo file sono sintetici."""

import math
from dataclasses import replace

import numpy as np
import pytest
from synth import ms
from trade_paths import DEFINED_MEAN, H4, MIN, NO_ROLLOVER, T, lane, signal_barriers

from forex_prediction.simple_rules import SIMPLE_RULES, eligible_signals, rule_probabilities
from forex_prediction.trade import Choice, Direction, simulate_one_lot
from forex_prediction.windows import commission_pips

FOUR_PM = ms("2024-05-14 16:00:00")  # T più sei ore
HOUR_RULE = "short 16:00-16:59"


def simulate(rule, signals, ticks=None, distance=10.0, cost=0.5, mean=DEFINED_MEAN, **kwargs):
    barriers = signal_barriers(signals, distance, cost)
    ticks = ticks or lane(end=FOUR_PM + 3 * H4)
    return simulate_one_lot(ticks, barriers, rule_probabilities(rule, barriers.signal_ms), mean, NO_ROLLOVER, **kwargs)


def entered(sim):
    return [(t.signal_ms, t.direction) for t in sim.trades if t.executed]


def test_rules_keep_their_order():
    assert list(SIMPLE_RULES) == ["always long", "always short", HOUR_RULE]  # l'ordine delle tabelle


def test_rules_mark_the_eligible_signals():
    times = ["14 15:45:00", "14 16:00:00", "14 16:15:00", "14 16:45:00", "14 17:00:00", "15 04:00:00", "15 16:00:00"]
    signals = np.array([ms(f"2024-05-{t}") for t in times])
    long, short, none = [1, 0, 0], [0, 1, 0], [0, 0, 1]
    expected = {
        "always long": [long] * 7,
        "always short": [short] * 7,
        HOUR_RULE: [none, short, short, short, none, none, short],
    }
    assert {rule: rule_probabilities(rule, signals).tolist() for rule in SIMPLE_RULES} == expected
    assert {rule: eligible_signals(rule, signals).tolist() for rule in SIMPLE_RULES} == {
        "always long": [True] * 7,
        "always short": [True] * 7,
        HOUR_RULE: [False, True, True, True, False, False, True],
    }


@pytest.mark.parametrize("cost", [0.5, 2.0])
def test_opposite_sides_pay_spread_and_commissions_once(cost):
    # ingresso a T + 1 s su 108_000/108_002, tocco superiore a T + 30 min su 108_100/108_102; il costo stimato al
    # segnale serve alla scelta e non entra nei pip netti
    ticks = lane(touches=(T + 30 * MIN,))
    commissions = commission_pips(216_002) + commission_pips(216_202)
    for rule, direction, gross in (("always long", Direction.LONG, 9.8), ("always short", Direction.SHORT, -10.2)):
        sim = simulate(rule, [T], ticks, cost=cost)
        assert entered(sim) == [(T, direction)]
        assert sim.trades[0].exit_ms == T + 30 * MIN
        assert sim.total_net_pips == pytest.approx(gross - commissions)


def test_missing_four_pm_signal_leaves_the_next_one_of_the_hour():
    signals = [FOUR_PM - 15 * MIN, FOUR_PM + 15 * MIN, FOUR_PM + 60 * MIN]
    assert entered(simulate(HOUR_RULE, signals)) == [(FOUR_PM + 15 * MIN, Direction.SHORT)]


def test_open_position_skips_the_signal():
    # la posizione iniziale si chiude alle 16:05, quella aperta alle 16:15 tocca la soglia alle 16:20
    signals = [FOUR_PM + k * 15 * MIN for k in range(4)]
    ticks = lane(touches=(FOUR_PM + 20 * MIN,), end=FOUR_PM + 3 * H4)
    sim = simulate(HOUR_RULE, signals, ticks, busy_until_ms=FOUR_PM + 5 * MIN)
    assert sim.position_open.tolist() == [True, False, False, True]
    assert entered(sim) == [(signals[1], Direction.SHORT), (signals[2], Direction.SHORT)]


def test_hour_rule_enters_again_after_an_exit_within_the_hour():
    # tocchi alle 16:05, 16:20 e 16:35: la posizione è libera a ogni segnale; quella delle 16:45 scade alle 20:45
    signals = [*(FOUR_PM + k * 15 * MIN for k in range(4)), FOUR_PM + 6 * H4]  # l'ultimo è alle 16:00 del giorno dopo
    ticks = lane(touches=[FOUR_PM + m * MIN for m in (5, 20, 35)], end=FOUR_PM + 8 * H4)
    assert entered(simulate(HOUR_RULE, signals, ticks)) == [(signal, Direction.SHORT) for signal in signals]


def test_unknown_outcome_keeps_the_position_busy():
    # dopo l'ingresso delle 16:00 mancano i tick per 25 minuti: uscita non ricostruibile, posizione fino alle 20:00
    signals = [FOUR_PM, FOUR_PM + 15 * MIN, FOUR_PM + 6 * H4]  # l'ultimo è alle 16:00 del giorno dopo
    ticks = lane(gap=(FOUR_PM + 2000, FOUR_PM + 25 * MIN), end=FOUR_PM + 8 * H4)
    first_day = simulate(HOUR_RULE, signals[:2], ticks)
    assert (first_day.entries, first_day.unknown) == (1, 1)
    assert math.isnan(first_day.total_net_pips)
    assert first_day.position_open.tolist() == [False, True]
    assert first_day.busy_until_ms == FOUR_PM + H4
    both_days = simulate(HOUR_RULE, signals, ticks)
    assert both_days.position_open.tolist() == [False, True, False]
    assert entered(both_days) == [(signals[0], Direction.SHORT), (signals[2], Direction.SHORT)]


def test_untouched_trade_closes_at_expiry():
    signals = [FOUR_PM, FOUR_PM + H4, FOUR_PM + H4 + 15 * MIN]
    sim = simulate("always short", signals)
    assert sim.position_open.tolist() == [False, True, False]
    # primo tick alla scadenza o dopo; stesse quotazioni in entrata e in uscita: si perdono 0,2 pip di spread
    assert (sim.trades[0].exit_ms, sim.trades[0].gross_pips) == (FOUR_PM + H4 + 1000, pytest.approx(-0.2))


def test_certain_side_is_refused_when_the_distance_does_not_exceed_the_cost():
    # segnali ammessi: distanza almeno doppia del costo, quindi il rifiuto non capita (qui la distanza è forzata)
    for rule, side in (("always long", Choice.LONG), ("always short", Choice.SHORT)):
        refused = simulate(rule, [T], distance=0.5, cost=0.5)
        assert (refused.choice.tolist(), refused.trades, refused.busy_until_ms) == ([Choice.NONE], [], -1)
        assert simulate(rule, [T], distance=1.0, cost=0.5).choice.tolist() == [side]


def test_no_entry_needs_an_expiry_mean_within_the_cost():
    within, beyond = (
        simulate(HOUR_RULE, [T], mean=replace(DEFINED_MEAN, mean_pips=pips), cost=0.5) for pips in (0.5, 0.6)
    )
    assert within.choice.tolist() == [Choice.NONE]
    assert beyond.choice.tolist() == [Choice.LONG]  # limite dichiarato nella docstring del modulo
