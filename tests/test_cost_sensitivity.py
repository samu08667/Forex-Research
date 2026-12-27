"""Costi a lista fissa e confronto fra liste di trade (issue #64). Tutti i valori sono sintetici."""

import dataclasses
import math

import numpy as np
import pytest
from trade_paths import DEFINED_MEAN, LONG_P, MIN, NO_ROLLOVER, T, lane, signal_barriers

from forex_prediction.account import Decision, load_volume_specs
from forex_prediction.analysis_archive import trade_columns
from forex_prediction.cost_sensitivity import (
    CostBreakdown,
    ListChange,
    SeriesResult,
    column_differences,
    cost_breakdown,
    list_change,
    quote_wait_ms,
    series_result,
    with_extra_cost,
)
from forex_prediction.trade import Choice
from forex_prediction.trade_concentration import rows_where
from forex_prediction.validation_simulations import QuarterInputs, simulate_validation

NAN = math.nan
SPECS = load_volume_specs()

SKIPPED = {
    "signal_ms": 0,
    "decision": Decision.NO_CHOICE,
    "choice": Choice.NONE,
    "known": False,
    "entry_ms": -1,
    "entry_price": -1,
    "entry_mid2": -1,
    "exit_ms": -1,
    "exit_price": -1,
    "exit_mid2": -1,
    "gross_pips": NAN,
    "commission_pips": NAN,
    "net_pips": NAN,
    "volume_c": -1,
    "commission_eur": NAN,
    "net_eur": NAN,
}


def trade(**values):
    """Un ingresso con risultato conosciuto; `values` sostituisce i campi."""
    return (
        SKIPPED
        | {
            "decision": Decision.ENTERED,
            "choice": Choice.LONG,
            "known": True,
            "entry_ms": 1000,
            "exit_ms": 2000,
            "exit_mid2": 220_000,
            "net_pips": 1.0,
            "volume_c": 100,
        }
        | values
    )


def unknown(**values):
    return trade(**{"known": False, "net_pips": NAN, "exit_ms": -1, "exit_price": -1, "exit_mid2": -1} | values)


def table(*rows, simulation="account"):
    """Colonne di una serie, un segnale per riga in ordine."""
    rows = [row | {"signal_ms": 10 * k} for k, row in enumerate(rows)]
    columns = {name: np.array([row[name] for row in rows]) for name in SKIPPED}
    return columns | {"simulation": np.full(len(rows), simulation)}


def commission_eur(pips, volume_c, entry_mid2, exit_mid2):
    """Commissione in euro dei due lati che vale `pips` al volume dato (1 pip = `volume_c` / 10 USD)."""
    return 2 * pips * (volume_c / 10) * 200_000 / (entry_mid2 + exit_mid2)


def two_sides(simulation):
    """Long con mezzi spread 0,1 e 0,3 pip, short con 0,2 e 0,5; poi un ignoto e un segnale senza ingresso."""
    one_lot = simulation == "one_lot"
    commissions = (1.2, 1.3) if one_lot else (NAN, NAN)
    volumes = (100, 100) if one_lot else (10, 20)
    euros = (
        (NAN, NAN)
        if one_lot
        else (commission_eur(1.2, 10, 220_002, 220_206), commission_eur(1.3, 20, 220_004, 219_890))
    )
    return table(
        trade(
            entry_price=110_002,
            entry_mid2=220_002,
            exit_price=110_100,
            exit_mid2=220_206,
            gross_pips=9.8,
            commission_pips=commissions[0],
            net_pips=8.6,
            volume_c=volumes[0],
            commission_eur=euros[0],
        ),
        trade(
            choice=Choice.SHORT,
            entry_price=110_000,
            entry_mid2=220_004,
            exit_price=109_950,
            exit_mid2=219_890,
            gross_pips=5.0,
            commission_pips=commissions[1],
            net_pips=3.7,
            volume_c=volumes[1],
            commission_eur=euros[1],
        ),
        unknown(entry_price=110_002, entry_mid2=220_002),
        SKIPPED,
        simulation=simulation,
    )


@pytest.mark.parametrize("simulation", ["one_lot", "account"])
def test_breakdown_counts_the_spread_once(simulation):
    found = cost_breakdown(two_sides(simulation))
    assert isinstance(found, CostBreakdown) and found.known == 2
    values = (found.mid_pips, found.spread_pips, found.gross_pips, found.commission_pips, found.net_pips)
    assert values == pytest.approx((15.9, 1.1, 14.8, 2.5, 12.3))


@pytest.mark.parametrize("simulation", ["one_lot", "account"])
def test_breakdown_rejects_a_spread_charged_twice(simulation):
    columns = two_sides(simulation)
    columns["gross_pips"][0] -= 0.4
    columns["net_pips"][0] -= 0.4
    with pytest.raises(ValueError, match="mid"):
        cost_breakdown(columns)


def test_breakdown_rejects_a_missing_gross():
    columns = two_sides("account")
    columns["gross_pips"][1] = NAN
    with pytest.raises(ValueError, match="mid"):
        cost_breakdown(columns)


@pytest.mark.parametrize("simulation", ["one_lot", "account"])
def test_breakdown_rejects_a_net_that_is_not_gross_minus_commissions(simulation):
    columns = two_sides(simulation)
    columns["net_pips"][1] -= 0.5
    with pytest.raises(ValueError, match="commissioni"):
        cost_breakdown(columns)


@pytest.mark.parametrize(
    "column, row, shift", [("entry_mid2", 0, 4), ("exit_mid2", 0, -7), ("entry_mid2", 1, -5), ("exit_mid2", 1, 11)]
)
def test_breakdown_rejects_a_negative_half_spread(column, row, shift):
    # il mid spostato cambia insieme movimento e spread: a un lotto le due identità tornano ancora, e lo spread totale
    # del trade resta positivo grazie all'altra metà
    columns = two_sides("one_lot")
    columns[column][row] += shift
    with pytest.raises(ValueError, match="mezzo spread negativo in 1 trade"):
        cost_breakdown(columns)


def test_breakdown_accepts_a_zero_half_spread():
    columns = two_sides("one_lot")
    columns["entry_mid2"][0] += 2  # il mid coincide con il prezzo d'ingresso
    assert cost_breakdown(columns).spread_pips == pytest.approx(1.0)


def test_quote_wait_is_measured_on_executed_trades():
    columns = table(trade(entry_ms=250), SKIPPED, unknown(entry_ms=1020))
    assert quote_wait_ms(columns).tolist() == [250, 1000]


def account_trades():
    """Sintetici: la colonna `net_eur` è il doppio dei pip."""
    nets = (4.0, -3.0, 2.0)
    return table(*(trade(net_pips=p, net_eur=2 * p) for p in nets), unknown(), SKIPPED)


def test_fixed_list_charges_each_known_trade_once():
    before = account_trades()
    kept = {name: values.copy() for name, values in before.items()}
    after = with_extra_cost(before, 0.5)
    assert after["net_pips"][:3].tolist() == [3.5, -3.5, 1.5]
    assert np.nansum(after["net_pips"]) == pytest.approx(np.nansum(before["net_pips"]) - 3 * 0.5)
    assert np.isnan(after["net_pips"][3:]).all() and np.isnan(after["net_eur"][3:]).all()
    assert column_differences(before, after) == ["net_eur", "net_pips"]
    assert column_differences(before, kept) == []  # le colonne ricevute restano intatte


def test_unknown_outcome_stays_unknown():
    found = series_result(with_extra_cost(account_trades(), 0.5))
    assert isinstance(found, SeriesResult)
    assert (found.entries, found.known, found.unknown) == (4, 3, 1)
    assert math.isnan(found.net_pips) and math.isnan(found.net_eur)
    assert found.mean_net_pips == pytest.approx(0.5)


def test_series_totals_without_unknowns():
    rows = (trade(net_pips=4.0, net_eur=8.0), trade(net_pips=-1.0, net_eur=-3.0), SKIPPED)
    assert series_result(table(*rows)) == SeriesResult(2, 2, 0, 1.5, 3.0, 5.0)
    assert series_result(table(*rows, simulation="one_lot")).net_eur is None


def test_euro_cost_follows_volume_and_exit_rate():
    columns = table(
        trade(volume_c=5, exit_mid2=220_000, net_pips=6.0, net_eur=3.0),
        trade(volume_c=10, exit_mid2=250_000, net_pips=-4.0, net_eur=-2.0),
    )
    after = with_extra_cost(columns, 0.5)
    # 0,5 pip: 0,25 USD a 0,05 lotti (cambio 1,10) e 0,50 USD a 0,10 lotti (cambio 1,25)
    assert after["net_eur"].tolist() == pytest.approx([3.0 - 0.25 / 1.1, -2.0 - 0.4])
    assert after["net_pips"].tolist() == [5.5, -4.5]


@pytest.mark.parametrize("extra", [-0.1, math.nan, math.inf])
def test_fixed_list_needs_a_finite_and_not_negative_cost(extra):
    with pytest.raises(ValueError, match="costo extra"):
        with_extra_cost(two_sides("one_lot"), extra)


def test_no_entries():
    columns = table(SKIPPED, SKIPPED)
    found = series_result(columns)
    assert (found.entries, found.known, found.unknown, found.net_pips, found.net_eur) == (0, 0, 0, 0.0, 0.0)
    assert math.isnan(found.mean_net_pips)
    assert cost_breakdown(columns) == CostBreakdown(0, 0.0, 0.0, 0.0, 0.0, 0.0)
    assert quote_wait_ms(columns).tolist() == []


def lists(simulation):
    """Segnali in ordine: comune ridimensionato, comune invariato, tolto, aggiunto, mai entrato."""
    account = simulation == "account"

    def row(pips, volume, eur):
        return trade(net_pips=pips, volume_c=volume if account else 100, net_eur=eur if account else NAN)

    before = table(row(5.0, 10, 5.0), row(2.0, 6, 1.0), row(-3.0, 7, -2.0), SKIPPED, SKIPPED, simulation=simulation)
    after = table(row(4.5, 8, 3.5), row(1.75, 6, 0.75), SKIPPED, row(7.0, 9, 6.0), SKIPPED, simulation=simulation)
    return before, after


def test_list_change_adds_up():
    before, after = lists("account")
    found = list_change(before, after)
    assert found == ListChange(2, 1, 1, -0.75, -3.0, 7.0, -1.75, -2.0, 6.0, 1)
    total = series_result(after).net_pips - series_result(before).net_pips
    assert total == pytest.approx(found.common_change_pips - found.removed_pips + found.added_pips)
    total_eur = series_result(after).net_eur - series_result(before).net_eur
    assert total_eur == pytest.approx(found.common_change_eur - found.removed_eur + found.added_eur)


def test_list_change_at_one_lot_has_no_euros_and_no_volumes():
    assert list_change(*lists("one_lot")) == ListChange(2, 1, 1, -0.75, -3.0, 7.0, None, None, None, None)


def test_list_change_with_an_unknown_outcome_stays_unknown():
    before = table(unknown(), trade(net_eur=1.0))
    found = list_change(before, table(unknown(), SKIPPED))
    assert (found.common, found.removed) == (1, 1)
    assert math.isnan(found.common_change_pips) and math.isnan(found.common_change_eur)
    assert found.removed_pips == 1.0 and found.removed_eur == 1.0


def test_list_change_needs_the_same_signals():
    before = table(trade(), SKIPPED)
    after = before | {"signal_ms": before["signal_ms"] + 1}
    with pytest.raises(ValueError, match="segnali"):
        list_change(before, after)


def test_list_change_needs_the_same_simulation():
    before = table(trade(), SKIPPED)
    with pytest.raises(ValueError, match="simulazioni"):
        list_change(before, table(trade(), SKIPPED, simulation="one_lot"))


def test_column_differences_names_every_changed_column():
    before = account_trades()
    after = before | {"volume_c": before["volume_c"] + 1, "simulation": np.full(5, "one_lot")}
    del after["known"]
    assert column_differences(before, after) == ["known", "simulation", "volume_c"]
    assert column_differences(after, before) == ["known", "simulation", "volume_c"]


def synthetic_replay(extra):
    """Due trimestri con ingressi a T e T + 45 min e un segnale a posizione occupata."""
    barriers = signal_barriers([T, T + 15 * MIN, T + 45 * MIN])
    mean = dataclasses.replace(DEFINED_MEAN, boundary_ms=T)
    inputs = [
        QuarterInputs(np.array(rows, dtype=np.int64), np.array([LONG_P] * len(rows)), mean) for rows in ([0], [1, 2])
    ]
    path = lane(touches=(T + 30 * MIN, T + 75 * MIN))
    sim = simulate_validation("logistic", path, barriers, inputs, NO_ROLLOVER, SPECS, extra_cost_pips=extra)
    columns = trade_columns("economic", sim, barriers)
    return {s: rows_where(columns, simulation=s) for s in ("one_lot", "account")}


@pytest.mark.parametrize("simulation", ["one_lot", "account"])
def test_zero_extra_cost_keeps_every_column(simulation):
    original = synthetic_replay(0.0)[simulation]
    assert column_differences(original, with_extra_cost(original, 0.0)) == []
    assert column_differences(original, synthetic_replay(0.0)[simulation]) == []


@pytest.mark.parametrize("simulation", ["one_lot", "account"])
def test_fixed_list_matches_the_replay_on_common_trades(simulation):
    original, replayed = synthetic_replay(0.0)[simulation], synthetic_replay(0.2)[simulation]
    fixed = with_extra_cost(original, 0.2)
    change = list_change(original, replayed)
    assert (change.common, change.removed, change.added) == (2, 0, 0)
    assert change.resized == (0 if simulation == "account" else None)
    assert np.allclose(fixed["net_pips"], replayed["net_pips"], rtol=0, atol=1e-12, equal_nan=True)
    assert np.allclose(fixed["net_eur"], replayed["net_eur"], rtol=0, atol=1e-12, equal_nan=True)
    assert series_result(fixed).net_pips < series_result(original).net_pips
