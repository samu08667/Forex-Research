"""Percorso dei segnali, costo, rischio e scomposizione degli ingressi (issue #63). Tutti i valori sono sintetici."""

import math
from dataclasses import replace

import numpy as np
import pytest
from trade_paths import MID2, MIN, T, quotes, signal_barriers

from forex_prediction import entry_decisions
from forex_prediction.account import Decision, VolumeSpec, estimated_loss_eur
from forex_prediction.entry_decisions import (
    FACTORS,
    EntryFactors,
    SignalPath,
    SwapEffects,
    VolumeGap,
    by_rank,
    cost_split,
    factor_ratios,
    margin_skips,
    path_factors,
    positive_share,
    risk_gaps,
    signal_path,
    swap_effects,
    value_distribution,
    volume_gap,
    weighted_effects,
)
from forex_prediction.outcomes import SignalBarriers
from forex_prediction.trade import Choice, Direction, ExpiryMean, signal_choices
from forex_prediction.windows import commission_pips

NAN = math.nan


def decisions(*values):
    return {"decision": np.array(values, dtype=np.int8)}


def test_path_separates_open_position_from_no_choice():
    one_each = (Decision.ENTERED, Decision.POSITION_OPEN, Decision.NO_CHOICE, Decision.EXPIRED, Decision.RISK)
    path = signal_path(decisions(*one_each))
    assert (path.admitted, path.flat, path.positive, path.entered) == (5, 4, 3, 1)
    assert path.decisions == {d: int(d in one_each) for d in Decision}


def test_path_counts_a_positive_tie_as_an_opportunity():
    path = signal_path(decisions(Decision.POSITIVE_TIE))
    assert (path.positive, path.entered) == (1, 0)


def test_a_signal_that_cannot_be_evaluated_is_not_an_opportunity():
    path = signal_path(decisions(Decision.NOT_EVALUABLE))
    assert (path.flat, path.positive) == (1, 0)


def test_margin_skips_count_those_entered_at_one_lot():
    margin, entered, busy = Decision.MARGIN_INSUFFICIENT, Decision.ENTERED, Decision.POSITION_OPEN
    account = decisions(margin, margin, margin, entered, busy)
    assert margin_skips(account, decisions(entered, busy, entered, entered, entered)) == (3, 2)


def path_of(admitted, flat, positive, entered):
    return SignalPath(admitted, flat, positive, {Decision.ENTERED: entered})


def test_factor_ratios_multiply_to_the_entry_ratio():
    before, after = path_of(100, 50, 10, 8), path_of(50, 40, 6, 3)
    assert path_factors(before) == (100, 0.5, 0.2, 0.8)
    ratios = factor_ratios(before, after)
    assert ratios == pytest.approx((0.5, 1.6, 0.75, 0.625))
    assert math.prod(ratios) == pytest.approx(3 / 8)


def test_factors_after_a_zero_are_undefined():
    empty = path_of(10, 0, 0, 0)
    assert path_factors(empty) == pytest.approx((10, 0.0, NAN, NAN), nan_ok=True)
    full = path_of(20, 10, 5, 5)
    assert factor_ratios(full, empty) == pytest.approx((0.5, 0.0, NAN, NAN), nan_ok=True)
    assert factor_ratios(empty, full) == pytest.approx((2.0, NAN, NAN, NAN), nan_ok=True)


def test_no_admitted_signals_leave_only_the_count():
    assert path_factors(path_of(0, 0, 0, 0)) == pytest.approx((0, NAN, NAN, NAN), nan_ok=True)
    assert factor_ratios(path_of(0, 0, 0, 0), path_of(4, 2, 1, 1)) == pytest.approx((NAN,) * 4, nan_ok=True)


def test_cost_split_removes_one_component_at_a_time():
    # l'ultimo segnale ha la posizione aperta: senza spread o commissioni il suo valore resta sconosciuto
    mid2 = np.array([MID2, MID2, MID2, 2 * MID2])
    commission = 2 * commission_pips(mid2)
    columns = {
        **decisions(Decision.NO_CHOICE, Decision.NO_CHOICE, Decision.ENTERED, Decision.POSITION_OPEN),
        "ev_long": np.array([-0.1, -0.9, 0.2, NAN]),
        "ev_short": np.array([-0.9, -0.4, -0.9, NAN]),
        "cost_pips": commission + np.array([0.2, 0.2, 0.2, 5.0]),
    }
    found = cost_split(columns, mid2)
    assert (found.positive, found.without_spread, found.without_commission) == (1, 2, 3)
    assert found.mean_spread_pips == pytest.approx(0.2)
    assert found.mean_commission_pips == pytest.approx(commission[0])


def test_cost_split_without_flat_signals_is_undefined():
    columns = {**decisions(Decision.POSITION_OPEN), **{c: np.array([NAN]) for c in ("ev_long", "ev_short")}}
    found = cost_split({**columns, "cost_pips": np.array([1.0])}, np.array([MID2]))
    assert (found.positive, found.without_spread, found.without_commission) == (0, 0, 0)
    assert math.isnan(found.mean_spread_pips) and math.isnan(found.mean_commission_pips)


@pytest.mark.parametrize(
    "losses, gap",
    [
        ([12, 24], VolumeGap.MINIMUM_TOO_LARGE),
        ([2, 8], VolumeGap.MAXIMUM_TOO_SMALL),
        ([4, 8, 12], VolumeGap.BETWEEN_STEPS),
    ],
)
def test_volume_gap_names_the_reason(losses, gap):
    assert volume_gap(np.array(losses, dtype=float)) == gap


@pytest.mark.parametrize("loss", [9.0, 11.0])
def test_a_loss_inside_the_range_is_not_a_gap(loss):
    with pytest.raises(ValueError, match="in fascia"):
        volume_gap(np.array([4.0, loss, 12.0]))


def test_risk_gaps_read_the_entry_tick():
    # spread di 4 pip: con bid e ask scambiati, o con l'altra direzione, almeno una perdita cade in fascia
    bid, ask = 107_980, 108_020
    cases = [(115.0, 1), (117.5, -1), (92.5, -1), (40.0, 1)]
    volumes = np.array([1])
    losses = [estimated_loss_eur(bid, ask, MID2, d, Direction(c), volumes)[0] for d, c in cases[:3]]
    assert losses[0] == pytest.approx(11.1, abs=0.1) and losses[1] == pytest.approx(11.1, abs=0.1)
    assert losses[2] == pytest.approx(8.9, abs=0.1)
    signals = [T + k * 10 * MIN for k in range(5)]
    columns = {
        **decisions(*[Decision.RISK] * 4, Decision.MARGIN_INSUFFICIENT),
        "signal_ms": np.array(signals),
        "choice": np.array([c for _, c in cases] + [1], dtype=np.int8),
    }
    # la prima barriera è di un segnale che la simulazione non ha
    barriers = signal_barriers([T - MIN, *signals], distance=np.array([10.0, *(d for d, _ in cases), 115.0]))
    ticks = quotes([(s + 1000, bid, ask) for s in signals])
    # le specifiche cambiano fra il quarto segnale e il suo ingresso, un secondo dopo: solo lì ci sono tre volumi
    specs = [VolumeSpec(0, 1, 1, 1), VolumeSpec(signals[3] + 500, 1, 3, 1)]
    found = risk_gaps(columns, barriers, ticks, specs)
    assert found == {VolumeGap.MINIMUM_TOO_LARGE: 2, VolumeGap.MAXIMUM_TOO_SMALL: 1, VolumeGap.BETWEEN_STEPS: 1}


def test_distribution_ignores_occupied_signals():
    found = value_distribution(np.array([1.0, NAN, -3.0, -2.0]), np.array([-5.0, NAN, -1.0, -4.0]))
    assert (found.signals, found.positive) == (3, 1)
    assert found.mean == pytest.approx(-2 / 3)  # i migliori sono 1, −1 e −2
    assert found.quantiles == pytest.approx((-2.0, -1.98, -1.5, -1.0, 0.0, 0.96, 1.0))


def test_distribution_without_values_is_undefined():
    found = value_distribution(np.array([NAN]), np.array([NAN]))
    assert (found.signals, found.positive) == (0, 0)
    assert math.isnan(found.mean) and len(found.quantiles) == 7 and all(map(math.isnan, found.quantiles))


def random_factors(rng, n, edge):
    expiry = rng.uniform(0.1, 0.5, n)
    return EntryFactors(rng.normal(edge, 0.2, n), expiry, rng.uniform(5, 40, n), rng.uniform(0.5, 3, n), edge)


def test_positive_share_follows_the_entry_rule():
    rng = np.random.default_rng(3)
    upper, lower = rng.uniform(0.2, 0.45, 10), rng.uniform(0.2, 0.45, 10)
    p = np.column_stack([upper, lower, 1 - upper - lower])
    distance, cost = rng.uniform(5, 40, 10), rng.uniform(0.5, 3, 10)
    barriers = SignalBarriers(np.arange(10), np.full(10, MID2), distance, cost)
    choice, *_ = signal_choices(barriers, p, ExpiryMean(0, 1.5, 1, 1, 1))
    share = positive_share(EntryFactors(p[:, 0] - p[:, 1], p[:, 2], distance, cost, 1.5))
    assert share == (choice != Choice.NONE).mean()
    assert 0 < share < 1


def test_a_value_equal_to_the_cost_is_not_positive():
    one = np.ones(1)
    assert positive_share(EntryFactors(one, 0 * one, 2 * one, 2 * one, 0.0)) == 0


def test_by_rank_keeps_the_order_and_takes_the_other_values():
    assert by_rank(np.array([3.0, 1.0, 2.0]), np.array([10.0, 30.0, 20.0])).tolist() == pytest.approx(
        [80 / 3, 40 / 3, 20.0]
    )


def test_by_rank_breaks_ties_by_signal_order():
    assert by_rank(np.array([5.0, 5.0]), np.array([1.0, 3.0])).tolist() == [1.5, 2.5]
    many = by_rank(np.tile([1.0, 0.0], 50), np.arange(100.0))  # molti pari merito: serve un ordinamento stabile
    assert (np.diff(many[::2]) > 0).all() and (np.diff(many[1::2]) > 0).all()


def test_swap_effects_add_up_to_the_change():
    rng = np.random.default_rng(1)
    start, end = random_factors(rng, 200, 0.5), random_factors(rng, 150, -0.2)
    found = swap_effects(start, end)
    total = found.start + sum(found.spread(name)[0] for name in FACTORS) + found.residual
    assert total == pytest.approx(positive_share(end), abs=1e-12)
    assert (found.start, found.end) == (positive_share(start), positive_share(end))
    assert found.residual != 0


def test_only_the_changed_factor_has_an_effect():
    start = EntryFactors(np.array([0.1, 0.1]), np.zeros(2), np.array([10.0, 10.0]), np.array([0.5, 0.5]), 0.0)
    found = swap_effects(start, replace(start, cost_pips=np.array([2.0, 2.0])))
    assert found.spread("cost") == (-1.0, -1.0, -1.0)
    assert [found.spread(name) for name in ("forecast", "distance", "expiry mean")] == [(0.0, 0.0, 0.0)] * 3
    assert found.residual == 0.0


@pytest.mark.parametrize(
    "name, changes",
    [
        ("forecast", {"edge": np.array([0.4])}),
        ("forecast", {"expiry": np.array([0.9])}),
        ("distance", {"distance_pips": np.array([40.0])}),
        ("expiry mean", {"mean_pips": 9.0}),
    ],
)
def test_each_factor_moves_its_own_inputs(name, changes):
    # lordo 0,1 × 10 + 0,2 × 2 = 1,4 contro un costo di 2: ogni cambiamento da solo lo supera
    start = EntryFactors(np.array([0.1]), np.array([0.2]), np.array([10.0]), np.array([2.0]), 2.0)
    found = swap_effects(start, replace(start, **changes))
    assert {f: found.spread(f) for f in FACTORS} == {f: (float(f == name),) * 3 for f in FACTORS}


def test_effects_average_every_order():
    # servono insieme distanza e costo: il merito va a quello che arriva per secondo, metà degli ordini ciascuno
    start = EntryFactors(np.array([0.1]), np.zeros(1), np.array([10.0]), np.array([3.0]), 0.0)
    found = swap_effects(start, replace(start, distance_pips=np.array([20.0]), cost_pips=np.array([1.5])))
    assert found.spread("distance") == pytest.approx((0.5, 0.0, 1.0))
    assert found.spread("cost") == pytest.approx((0.5, 0.0, 1.0))


def test_effects_need_more_than_two_orders():
    # servono insieme previsione, distanza e costo: un terzo del merito ciascuno solo contando tutti i 24 ordini
    start = EntryFactors(np.array([0.1]), np.zeros(1), np.array([10.0]), np.array([4.0]), 0.0)
    end = replace(start, edge=np.array([0.2]), distance_pips=np.array([15.0]), cost_pips=np.array([2.5]))
    found = swap_effects(start, end)
    assert [found.spread(name)[0] for name in FACTORS] == pytest.approx([1 / 3, 1 / 3, 1 / 3, 0.0])
    assert all(len(found.effects[name]) == 24 for name in FACTORS)


def test_each_column_keeps_its_own_rank():
    # ogni colonna ha un ordine diverso: con i ranghi di un'altra la quota finale non sarebbe quella di `end`
    order = np.array([[0, 1, 2], [2, 0, 1], [1, 2, 0], [2, 1, 0]])
    base = [
        np.array([0.1, 0.2, 0.3]),
        np.array([0.2, 0.3, 0.4]),
        np.array([10.0, 20.0, 30.0]),
        np.array([1.0, 2.0, 3.0]),
    ]
    start = EntryFactors(*(column[rank] for column, rank in zip(base, order)), 1.0)
    seen = []

    def share(factors):
        seen.append(factors)
        return 0.0

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(entry_decisions, "positive_share", share)
        swap_effects(start, EntryFactors(*(2 * column for column in base), 5.0))
    swapped = seen[:-1]  # l'ultima è la quota di `end`, senza scambi
    for name in ("edge", "expiry", "distance_pips", "cost_pips"):
        moved = [f for f in swapped if not np.array_equal(getattr(f, name), getattr(start, name))]
        assert moved
        for f in moved:
            assert np.argsort(getattr(f, name)).tolist() == np.argsort(getattr(start, name)).tolist()


def test_each_combination_is_evaluated_once(monkeypatch):
    calls = []
    original = entry_decisions.positive_share
    monkeypatch.setattr(entry_decisions, "positive_share", lambda factors: calls.append(1) or original(factors))
    rng = np.random.default_rng(1)
    swap_effects(random_factors(rng, 20, 0.5), random_factors(rng, 15, -0.2))
    assert len(calls) == 17  # 2⁴ combinazioni e il periodo d'arrivo


def test_the_residual_includes_interpolation():
    # due campioni identici: il residuo non è zero, quindi non misura solo il legame fra i fattori
    two = EntryFactors(np.array([0.01, 0.09]), np.full(2, 0.2), np.full(2, 10.0), np.full(2, 0.8), 0.0)
    found = swap_effects(two, two)
    assert (found.start, found.end, found.residual) == (0.5, 0.5, 0.5)


def test_weighted_effects_weight_by_signals():
    # i due periodi hanno il minimo in ordini diversi: gli estremi si leggono dopo la media, non prima
    first = SwapEffects(0.4, 0.0, {"cost": (0.4, 1.2)}, 0.2)
    second = SwapEffects(0.8, 0.4, {"cost": (0.4, -0.4)}, -0.2)
    found = weighted_effects([first, second], [1, 3])
    assert (found.start, found.end, found.residual) == pytest.approx((0.7, 0.3, -0.1))
    assert found.effects["cost"] == pytest.approx((0.4, 0.0))
    assert found.spread("cost") == pytest.approx((0.2, 0.0, 0.4))
