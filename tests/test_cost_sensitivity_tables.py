"""Tabelle della sensibilità ai costi (issue #64). Tutti i valori sono sintetici."""

import math

import numpy as np
from synth import table_lines

from forex_prediction.account import Decision
from forex_prediction.cost_sensitivity import CostBreakdown, ListChange, SeriesResult
from forex_prediction.cost_sensitivity_tables import (
    Scenario,
    breakdown_table,
    change_table,
    fixed_table,
    path_table,
    replay_table,
    total_changes,
    wait_table,
    weight_table,
)
from forex_prediction.economic_robustness import VolumeEffect
from forex_prediction.entry_decisions import SignalPath

NAN = math.nan


def test_breakdown_table():
    found = breakdown_table({"mlp account": CostBreakdown(7, 12.5, 1.25, 11.25, 4.5, -6.75)})
    assert table_lines(found) == [
        "Series | Known | Mid movement | Spread | Gross | Commissions | Net",
        "mlp account | 7 | 12.5000 | 1.2500 | 11.2500 | 4.5000 | -6.7500",
    ]


def test_wait_table_counts_waits_over_one_second():
    waits = {"mlp one_lot": np.array([100, 200, 300, 1000, 5000]), "mlp account": np.array([], dtype=np.int64)}
    assert table_lines(wait_table(waits)) == [
        "Series | Entries | Median (ms) | P90 (ms) | P99 (ms) | Over 1 s",
        "mlp one_lot | 5 | 300 | 3400 | 4840 | 1",
        "mlp account | 0 | undefined | undefined | undefined | 0",
    ]


def scenarios():
    """Un conto con euro, un lotto con un ignoto e una serie senza ingressi."""
    account = Scenario(SeriesResult(9, 8, 1, 1.5, 12.0, 30.5), SeriesResult(9, 8, 1, 2.0, 16.0, 33.25), 1030.5)
    unknown = Scenario(SeriesResult(3, 2, 1, -0.5, NAN, None), SeriesResult(3, 2, 1, -0.25, NAN, None), None)
    empty = Scenario(SeriesResult(0, 0, 0, NAN, 0.0, 0.0), SeriesResult(1, 1, 0, 4.0, 4.0, 2.0), 1000.0)
    return {("mlp account", 0.2): account, ("mlp one_lot", 0.5): unknown, ("boosting account", 1.0): empty}


def test_the_two_scenario_tables_have_the_same_columns():
    header = "Series | Extra pips | Entries | Known | Unknown | Mean | Total | Change | Account EUR | Change EUR"
    expected = [
        f"{header} | Final balance",
        "mlp account | 0.2 | 9 | 8 | 1 | 1.5000 | 12.0000 | -4.0000 | 30.50 | -2.75 | 1030.50",
        "mlp one_lot | 0.5 | 3 | 2 | 1 | -0.5000 | unknown | unknown | - | - | -",
        "boosting account | 1.0 | 0 | 0 | 0 | undefined | 0.0000 | -4.0000 | 0.00 | -2.00 | 1000.00",
    ]
    assert table_lines(fixed_table(scenarios())) == expected
    assert table_lines(replay_table(scenarios())) == expected


def test_weight_table_gives_the_euro_of_one_extra_pip_per_known_trade():
    effects = {
        ("mlp", 0.5): VolumeEffect(4, 0.0875, -2.0, -1.75, -0.25),
        ("boosting", 0.2): VolumeEffect(0, NAN, 0.0, 0.0, 0.0),
    }
    assert table_lines(weight_table(effects)) == [
        "Family | Mean lots | EUR per extra pip | Extra pips | EUR at mean volume | Volume effect",
        "mlp | 0.0875 | -1.00 | 0.5 | -1.75 | -0.25",
        "boosting | undefined | undefined | 0.2 | 0.00 | 0.00",
    ]


def test_path_table_has_the_reasons_of_each_scenario():
    decisions = {d: 0 for d in Decision} | {
        Decision.POSITION_OPEN: 2,
        Decision.RISK: 3,
        Decision.MARGIN_INSUFFICIENT: 4,
    }
    decisions[Decision.ENTERED] = 5
    assert table_lines(path_table({("mlp account", 0.2): SignalPath(20, 18, 13, decisions)})) == [
        "Series | Extra pips | Position open | Positive value | Risk | Margin | Entered",
        "mlp account | 0.2 | 2 | 13 | 3 | 4 | 5",
    ]


def test_total_change_is_common_minus_removed_plus_added():
    assert total_changes(ListChange(2, 1, 1, -0.75, -3.0, 7.0, -1.75, -2.0, 6.0, 1)) == (9.25, 6.25)
    assert total_changes(ListChange(2, 1, 1, -0.75, -3.0, 7.0, None, None, None, None)) == (9.25, None)


def test_change_table():
    changes = {
        ("mlp account", 0.5): ListChange(8, 2, 1, -0.75, -3.0, 7.0, -1.75, -2.0, 6.0, 4),
        ("mlp one_lot", 1.0): ListChange(5, 0, 3, NAN, 1.0, 2.0, None, None, None, None),
    }
    header = "Series | Extra pips | Common | Removed | Added | Resized | Change on common | Removed pips | Added pips"
    assert table_lines(change_table(changes)) == [
        f"{header} | Total change | Change on common EUR | Removed EUR | Added EUR | Total change EUR",
        "mlp account | 0.5 | 8 | 2 | 1 | 4 | -0.7500 | -3.0000 | 7.0000 | 9.2500 | -1.75 | -2.00 | 6.00 | 6.25",
        "mlp one_lot | 1.0 | 5 | 0 | 3 | - | unknown | 1.0000 | 2.0000 | unknown | - | - | - | -",
    ]
