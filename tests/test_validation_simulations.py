"""Le sei simulazioni in catena sui trimestri di validazione. I valori sono sintetici (percorsi di `trade_paths`)."""

import dataclasses
import math

import numpy as np
import pytest
from trade_paths import (
    DEFINED_MEAN,
    INSIDE,
    LONG_P,
    MIN,
    NO_ROLLOVER,
    TOUCH,
    UNDEFINED_MEAN,
    T,
    lane,
    signal_barriers,
)

from forex_prediction.account import Decision, load_volume_specs, one_lot_decisions
from forex_prediction.trade import EntryStatus, ExpiryMean
from forex_prediction.validation_simulations import (
    SIMULATIONS,
    ExecutedTrades,
    QuarterInputs,
    candidate_inputs,
    executed_trades,
    period_comparison,
    period_counts,
    simulate_validation,
)
from forex_prediction.version_choice import SelectedRun

SPECS = load_volume_specs()
GAP = (T + 1000, T + 20 * MIN + 1000)  # lacuna di 20 minuti dopo l'ingresso a T: uscita indeterminabile
NET_EUR = 8.5455961  # long a 0,10 lotti con uscita al tocco (come in test_account: test_balance_carries_the_...)


def mean_at(boundary_ms, template=DEFINED_MEAN) -> ExpiryMean:
    return dataclasses.replace(template, boundary_ms=boundary_ms)


def quarter_inputs(rows, mean=DEFINED_MEAN) -> QuarterInputs:
    return QuarterInputs(np.array(rows, dtype=np.int64), np.array([LONG_P] * len(rows)), mean)


def fake_run(*signal_groups, starts=None) -> SelectedRun:
    """Run finta: un trimestre per gruppo di segnali, probabilità diverse per trimestre."""
    starts = starts or [T + 10 * MIN * q for q in range(len(signal_groups))]
    quarters = [
        (start, np.array(group, dtype=np.int64), np.zeros(len(group), dtype=np.int8), np.full((len(group), 3), q / 10))
        for q, (start, group) in enumerate(zip(starts, signal_groups))
    ]
    return SelectedRun("finta", {}, 0.0, quarters)


def test_simulations_are_the_one_lot_and_the_account():
    assert SIMULATIONS == ("one_lot", "account")


def test_candidate_inputs_map_the_run_signals_to_barrier_rows():
    barriers = signal_barriers([T, T + MIN, T + 2 * MIN, T + 3 * MIN])
    run = fake_run([T, T + MIN], [T + 3 * MIN])
    means = [mean_at(T), mean_at(T + 10 * MIN)]
    first, second = candidate_inputs(run, barriers.signal_ms, means)
    assert first.rows.tolist() == [0, 1] and second.rows.tolist() == [3]
    assert first.rows.dtype == np.int64
    assert np.array_equal(first.probabilities, run.quarters[0][3])
    assert np.array_equal(second.probabilities, run.quarters[1][3])
    assert first.expiry_mean is means[0] and second.expiry_mean is means[1]


def test_candidate_inputs_reject_a_signal_missing_from_the_barriers():
    barriers = signal_barriers([T, T + 2 * MIN])
    with pytest.raises(ValueError, match="assenti"):  # T + 1 min non è fra le barriere
        candidate_inputs(fake_run([T, T + MIN]), barriers.signal_ms, [mean_at(T)])
    with pytest.raises(ValueError, match="assenti"):  # oltre l'ultima barriera
        candidate_inputs(fake_run([T, T + 3 * MIN]), barriers.signal_ms, [mean_at(T)])


def test_candidate_inputs_reject_a_mean_of_another_boundary():
    barriers = signal_barriers([T, T + MIN])
    with pytest.raises(ValueError, match="confine"):
        candidate_inputs(fake_run([T, T + MIN]), barriers.signal_ms, [mean_at(T + MIN)])


def test_candidate_inputs_reject_a_wrong_number_of_means():
    barriers = signal_barriers([T, T + MIN])
    with pytest.raises(ValueError, match="medie"):
        candidate_inputs(fake_run([T], [T + MIN]), barriers.signal_ms, [mean_at(T)])


def two_quarters():
    """Trimestre 1: segnale T (tocco a T + 30 min). Trimestre 2: T + 15 min e T + 45 min (tocco a T + 75 min)."""
    barriers = signal_barriers([T, T + 15 * MIN, T + 45 * MIN])
    inputs = [quarter_inputs([0], mean_at(T)), quarter_inputs([1, 2], mean_at(T + 10 * MIN))]
    return barriers, inputs


def test_position_open_at_the_boundary_blocks_the_next_quarter():
    barriers, inputs = two_quarters()
    path = lane(touches=(T + 30 * MIN, T + 75 * MIN))
    sim = simulate_validation("logistic", path, barriers, inputs, NO_ROLLOVER, SPECS)
    assert sim.key == "logistic"
    assert sim.one_lot[0].busy_until_ms == T + 30 * MIN
    assert sim.one_lot[1].position_open.tolist() == [True, False]
    assert sim.account[1].position_open.tolist() == [True, False]
    assert sim.account[1].decision[0] == Decision.POSITION_OPEN
    assert [t.signal_ms for t in sim.one_lot[1].trades] == [T + 45 * MIN]
    assert [t.life.signal_ms for t in sim.account[1].trades] == [T + 45 * MIN]
    assert [s.tolist() for s in sim.signal_ms] == [[T], [T + 15 * MIN, T + 45 * MIN]]


def test_balance_carries_over_the_boundary():
    barriers, inputs = two_quarters()
    sim = simulate_validation(
        "logistic", lane(touches=(T + 30 * MIN, T + 75 * MIN)), barriers, inputs, NO_ROLLOVER, SPECS
    )
    first = sim.account[0].trades[0]
    assert first.net_eur == pytest.approx(NET_EUR)
    assert sim.account[1].balance_eur == pytest.approx(1000.0 + first.net_eur + sim.account[1].trades[0].net_eur)
    assert sim.account[1].balance_eur != pytest.approx(1000.0 + sim.account[1].trades[0].net_eur)


def test_unverified_balance_carries_over_the_boundary():
    # trimestre 1: uscita sconosciuta (lacuna dopo l'ingresso, posizione libera al tocco osservato a T + 60 min);
    # trimestre 2: segnale a T + 70 min con uscita al tocco a T + 100 min
    barriers = signal_barriers([T, T + 70 * MIN])
    inputs = [quarter_inputs([0], mean_at(T)), quarter_inputs([1], mean_at(T + 65 * MIN))]
    path = lane(touches=(T + 60 * MIN, T + 100 * MIN), gap=GAP)
    sim = simulate_validation("logistic", path, barriers, inputs, NO_ROLLOVER, SPECS)
    assert not sim.account[0].balance_verified and sim.account[0].trades[0].known is False
    assert not sim.account[1].balance_verified and not sim.account[1].trades[0].balance_verified
    assert sim.account[1].balance_eur == pytest.approx(1000.0 + sim.account[1].trades[0].net_eur)


def test_not_evaluable_quarter_passes_the_state_through():
    barriers = signal_barriers([T, T + 45 * MIN, T + 60 * MIN])
    inputs = [
        quarter_inputs([0], mean_at(T)),
        quarter_inputs([1], mean_at(T + 10 * MIN, UNDEFINED_MEAN)),
        quarter_inputs([2], mean_at(T + 20 * MIN)),
    ]
    sim = simulate_validation(
        "logistic", lane(touches=(T + 30 * MIN, T + 90 * MIN)), barriers, inputs, NO_ROLLOVER, SPECS
    )
    assert sim.one_lot[1].trades == [] and not sim.one_lot[1].evaluable
    assert sim.account[1].trades == [] and not sim.account[1].evaluable
    assert sim.one_lot[2].evaluable and len(sim.one_lot[2].trades) == 1
    net_of_q1, net_of_q3 = sim.account[0].trades[0].net_eur, sim.account[2].trades[0].net_eur
    assert sim.account[1].balance_eur == pytest.approx(1000.0 + net_of_q1)
    assert sim.account[2].balance_eur == pytest.approx(1000.0 + net_of_q1 + net_of_q3)


def test_not_evaluable_quarter_keeps_the_position_open_for_the_next_quarter():
    # trimestre 1: segnale T, uscita al tocco a T + 30 min; trimestre 2 non valutabile con segnale a T + 10 min;
    # trimestre 3: segnale a T + 20 min, con la posizione del trimestre 1 ancora aperta
    barriers = signal_barriers([T, T + 10 * MIN, T + 20 * MIN])
    inputs = [
        quarter_inputs([0], mean_at(T)),
        quarter_inputs([1], mean_at(T + 10 * MIN, UNDEFINED_MEAN)),
        quarter_inputs([2], mean_at(T + 20 * MIN)),
    ]
    sim = simulate_validation("logistic", lane(touches=(T + 30 * MIN,)), barriers, inputs, NO_ROLLOVER, SPECS)
    assert sim.one_lot[1].position_open.tolist() == [True] and sim.account[1].position_open.tolist() == [True]
    assert sim.one_lot[2].position_open.tolist() == [True] and sim.account[2].position_open.tolist() == [True]
    assert sim.account[2].decision.tolist() == [Decision.POSITION_OPEN]
    assert sim.one_lot[2].trades == [] and sim.account[2].trades == []
    assert sim.one_lot[2].busy_until_ms == sim.account[2].busy_until_ms == T + 30 * MIN


def test_both_simulations_use_the_same_inputs_of_the_quarter():
    barriers, inputs = two_quarters()
    sim = simulate_validation(
        "logistic", lane(touches=(T + 30 * MIN, T + 75 * MIN)), barriers, inputs, NO_ROLLOVER, SPECS
    )
    for one_lot, account in zip(sim.one_lot, sim.account):
        free = ~one_lot.position_open
        assert free.any()
        assert np.array_equal(one_lot.choice[free], account.choice[free])
        assert np.array_equal(one_lot.ev_long[free], account.ev_long[free])
        assert one_lot.expiry_mean is account.expiry_mean


def touch_sim():
    barriers, inputs = two_quarters()
    return simulate_validation(
        "logistic", lane(touches=(T + 30 * MIN, T + 75 * MIN)), barriers, inputs, NO_ROLLOVER, SPECS
    )


def test_executed_trades_skip_the_entries_not_executed():
    sim = touch_sim().one_lot[0]
    entered = sim.trades[0]
    expired = dataclasses.replace(entered, entry=dataclasses.replace(entered.entry, status=EntryStatus.EXPIRED, ms=-1))
    mixed = dataclasses.replace(sim, trades=[expired, entered])
    trades = executed_trades([mixed])
    assert trades.entry_ms.tolist() == [T + 1000]
    assert trades.net_pips.tolist() == [entered.net_pips]


def test_executed_trades_use_the_entry_instant():
    sim = touch_sim()
    assert executed_trades([sim.one_lot[0]]).entry_ms.tolist() == [T + 1000]  # lane: ingresso a T + 1000
    assert executed_trades([sim.account[0]]).entry_ms.tolist() == [T + 1000]
    assert executed_trades(sim.one_lot).entry_ms.dtype == np.int64


def test_executed_trades_concatenate_the_periods_in_order():
    sim = touch_sim()
    trades = executed_trades(sim.one_lot)
    assert trades.entry_ms.tolist() == [T + 1000, T + 45 * MIN + 1000]
    assert trades.net_pips.tolist() == [t.net_pips for s in sim.one_lot for t in s.trades]
    assert executed_trades([]).entry_ms.tolist() == []


def test_executed_trades_of_the_account_carry_the_account_net_pips():
    sim = touch_sim().account[0]
    trade = dataclasses.replace(sim.trades[0], net_pips=1.25)  # distinto dai pip netti a un lotto della vita
    assert trade.life.net_pips != 1.25
    assert executed_trades([dataclasses.replace(sim, trades=[trade])]).net_pips.tolist() == [1.25]


def test_executed_trades_mark_the_unknown_result_with_nan():
    # lacuna dopo l'ingresso: l'uscita è indeterminabile, il trade resta un ingresso con pip sconosciuti
    barriers = signal_barriers([T])
    sim = simulate_validation(
        "x", lane(touches=(T + 60 * MIN,), gap=GAP), barriers, [quarter_inputs([0], mean_at(T))], NO_ROLLOVER, SPECS
    )
    for simulation in (sim.one_lot, sim.account):
        trades = executed_trades(simulation)
        assert trades.entry_ms.tolist() == [T + 1000]
        assert math.isnan(trades.net_pips[0]) and trades.known.tolist() == [False]


def test_unknown_results_count_as_entries_but_not_in_the_mean():
    c = period_counts(ExecutedTrades(np.array([1, 2, 3]), np.array([2.0, np.nan, -1.0])))
    assert (c.entries, c.known, c.unknown) == (3, 2, 1)
    assert c.mean_net_pips == 0.5 and math.isnan(c.total_net_pips) and c.unknown_share == pytest.approx(1 / 3)


def test_the_total_is_the_sum_when_every_result_is_known():
    c = period_counts(ExecutedTrades(np.array([1, 2]), np.array([2.0, -0.5])))
    assert (c.unknown, c.total_net_pips, c.mean_net_pips, c.unknown_share) == (0, 1.5, 0.75, 0.0)


def test_mean_is_undefined_without_known_results_even_with_zero_entries():
    c = period_counts(ExecutedTrades(np.array([], dtype=np.int64), np.array([])))
    assert (c.entries, c.unknown_share) == (0, None) and math.isnan(c.mean_net_pips)


def test_mean_is_undefined_when_every_entry_is_unknown():
    c = period_counts(ExecutedTrades(np.array([1]), np.array([np.nan])))
    assert (c.entries, c.known, c.unknown, c.unknown_share) == (1, 0, 1, 1.0)
    assert math.isnan(c.mean_net_pips) and math.isnan(c.total_net_pips)


def test_period_comparison_of_a_quarter_and_of_the_whole_validation():
    sim = touch_sim()  # trimestre 2: T + 15 min con la posizione aperta, T + 45 min comune
    first, second, whole = period_comparison(sim, 0), period_comparison(sim, 1), period_comparison(sim)
    assert (first.both, second.both) == (1, 1)
    assert second.signal_ms.tolist() == [T + 15 * MIN, T + 45 * MIN]
    assert second.one_lot.tolist() == [Decision.POSITION_OPEN, Decision.ENTERED]
    assert whole.signal_ms.tolist() == [T, T + 15 * MIN, T + 45 * MIN]
    assert whole.both == first.both + second.both == 2
    assert whole.one_lot_only == whole.account_only == 0


def test_period_comparison_uses_the_decisions_of_each_simulation():
    sim = touch_sim()
    changed = dataclasses.replace(
        sim,
        account=[
            sim.account[0],
            dataclasses.replace(sim.account[1], decision=np.array([Decision.POSITION_OPEN] * 2, dtype=np.int8)),
        ],
    )
    comparison = period_comparison(changed, 1)
    assert (comparison.both, comparison.one_lot_only, comparison.account_only) == (0, 1, 0)
    assert comparison.differences() == [(T + 45 * MIN, "account", Decision.POSITION_OPEN)]


# Costo extra per trade completato (issue #64), valori sintetici.


def replay(path, probabilities, signals, extra, **kwargs):
    inputs = [QuarterInputs(np.arange(len(signals)), np.array(probabilities), mean_at(T))]
    return simulate_validation(
        "logistic", path, signal_barriers(signals, **kwargs), inputs, NO_ROLLOVER, SPECS, extra_cost_pips=extra
    )


def decisions(sim):
    return [one_lot_decisions(sim.one_lot[0]).tolist(), sim.account[0].decision.tolist()]


def test_value_equal_to_the_extra_cost_does_not_enter():
    # 0,5 × 10 − 0,5 = 4,5 pip di valore atteso, esatto in virgola mobile
    path, p = lane(touches=(T + 30 * MIN,)), [[0.75, 0.25, 0.0]]
    assert decisions(replay(path, p, [T], 4.5)) == [[Decision.NO_CHOICE]] * 2
    assert decisions(replay(path, p, [T], 4.25)) == [[Decision.ENTERED]] * 2


def test_a_skipped_trade_frees_the_position():
    # valori attesi 1,5 e 6,5 pip: con 2 pip in più il primo non entra e il secondo trova la posizione libera
    path, p, signals = lane(touches=(T + 30 * MIN,)), [[0.6, 0.4, 0.0], LONG_P], [T, T + 10 * MIN]
    assert decisions(replay(path, p, signals, 0.0)) == [[Decision.ENTERED, Decision.POSITION_OPEN]] * 2
    assert decisions(replay(path, p, signals, 2.0)) == [[Decision.NO_CHOICE, Decision.ENTERED]] * 2


def test_extra_cost_reaches_both_simulations_and_every_quarter():
    barriers, inputs = two_quarters()
    path = lane(touches=(T + 30 * MIN, T + 75 * MIN))
    base, charged = (
        simulate_validation("logistic", path, barriers, inputs, NO_ROLLOVER, SPECS, extra_cost_pips=c)
        for c in (0.0, 0.2)
    )
    for name in SIMULATIONS:
        before, after = (executed_trades(getattr(sim, name)).net_pips for sim in (base, charged))
        assert (before - after).tolist() == pytest.approx([0.2, 0.2])


def test_zero_extra_cost_changes_nothing():
    # un ingresso saltato (gruppo misto), un ignoto (lacuna), un'uscita al tocco e un segnale senza valore atteso
    signals = [T, T + 10 * MIN, T + 70 * MIN, T + 110 * MIN]
    probabilities = [LONG_P, LONG_P, LONG_P, [0.2, 0.2, 0.6]]
    path = lane(entry=(INSIDE, TOUCH), touches=(T + 60 * MIN, T + 100 * MIN), gap=(T + 20 * MIN, T + 40 * MIN + 1000))
    inputs = [QuarterInputs(np.arange(4), np.array(probabilities), mean_at(T))]
    plain = simulate_validation("logistic", path, signal_barriers(signals), inputs, NO_ROLLOVER, SPECS)
    zero = replay(path, probabilities, signals, 0.0)
    assert repr(zero) == repr(plain)
    expected = [Decision.SKIPPED_ORDER, Decision.ENTERED, Decision.ENTERED, Decision.NO_CHOICE]
    assert decisions(zero) == [expected] * 2
    assert (zero.one_lot[0].unknown, zero.account[0].unknown) == (1, 1)


@pytest.mark.parametrize("extra", [-0.1, math.nan, math.inf])
def test_extra_cost_must_be_finite_and_not_negative(extra):
    with pytest.raises(ValueError, match="costo extra"):
        replay(lane(), [LONG_P], [T], extra)
