"""Tabelle della concentrazione dei trade (issue #63). Tutti i valori sono sintetici, diversi in ogni colonna."""

import math

from synth import table_lines

from forex_prediction.account import Decision
from forex_prediction.entry_decisions import (
    CostSplit,
    SignalPath,
    SwapEffects,
    ValueDistribution,
    VolumeGap,
)
from forex_prediction.trade_concentration import DistanceUnits, Exclusion, SelectionQuality, SplitGroup
from forex_prediction.trade_concentration_tables import (
    cost_table,
    distance_table,
    distribution_table,
    drawdown_table,
    exclusion_table,
    factor_table,
    margin_table,
    path_table,
    period_swap_table,
    quality_table,
    risk_table,
    split_table,
    swap_table,
)

NAN = math.nan
KEY = ("economic", "mlp one_lot")


def path(admitted, flat, positive, entered):
    decisions = {d: 20 + d for d in Decision} | {Decision.ENTERED: entered, Decision.POSITION_OPEN: admitted - flat}
    return SignalPath(admitted, flat, positive, decisions)


def test_path_table_names_every_reason():
    empty = path(0, 0, 0, 0)
    table = path_table({KEY: path(2000, 1500, 9, 7), ("validation", "x"): empty}, {"economic": 2.0, "validation": 4.0})
    assert table_lines(table) == [
        "Period | Series | Admitted | Position open | Flat | Positive value | Not evaluable | No choice | "
        "Positive tie | Expired | Skipped order | No quote | Volume unverifiable | Risk | Margin insufficient | "
        "Order dependent | Entered | Entries per 1,000 signals | Entries per week",
        "economic | mlp one_lot | 2000 | 500 | 1500 | 9 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 | 7 | 3.50 | "
        "3.50",
        "validation | x | 0 | 0 | 0 | 0 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 | 0 | undefined | 0.00",
    ]


def test_factor_table_shows_the_product():
    changes = {"mlp one_lot": (path(100, 50, 10, 8), path(50, 40, 6, 3)), "none": (path(9, 3, 0, 0), path(9, 3, 1, 1))}
    assert table_lines(factor_table(changes)) == [
        "Series | Validation entries | Economic entries | Admitted ratio | Flat ratio | Positive ratio | "
        "Entered ratio | Entry ratio",
        "mlp one_lot | 8 | 3 | 0.5000 | 1.6000 | 0.7500 | 0.6250 | 0.3750",
        "none | 0 | 1 | 1.0000 | 1.0000 | undefined | undefined | undefined",
    ]


def test_cost_table():
    costs = {KEY: CostSplit(1, 2, 3, 0.25, 0.75), ("economic", "x"): CostSplit(0, 0, 0, NAN, NAN)}
    assert table_lines(cost_table(costs, {KEY: 9, ("economic", "x"): 0})) == [
        "Period | Series | Flat | Positive | Without spread | Without commission | Mean spread (pips) | "
        "Mean commission (pips)",
        "economic | mlp one_lot | 9 | 1 | 2 | 3 | 0.2500 | 0.7500",
        "economic | x | 0 | 0 | 0 | 0 | undefined | undefined",
    ]


def test_risk_table():
    gaps = {VolumeGap.MINIMUM_TOO_LARGE: 1, VolumeGap.MAXIMUM_TOO_SMALL: 2, VolumeGap.BETWEEN_STEPS: 4}
    assert table_lines(risk_table({KEY: gaps}, {KEY: 8})) == [
        "Period | Family | Risk skips | Minimum volume above range | Maximum volume below range | "
        "Range between two volume steps | Margin skips",
        "economic | mlp one_lot | 7 | 1 | 2 | 4 | 8",
    ]


def test_margin_table():
    assert table_lines(margin_table({("economic", "mlp"): (5, 2)})) == [
        "Period | Family | Margin skips | Entered at one lot",
        "economic | mlp | 5 | 2",
    ]


def test_distribution_table():
    values = {
        KEY: ValueDistribution(9, 0.5, (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0), 8),
        ("economic", "x"): ValueDistribution(0, NAN, (NAN,) * 7, 0),
    }
    assert table_lines(distribution_table(values)) == [
        "Period | Signals of | Signals | Mean | Min | P1 | P25 | Median | P75 | P99 | Max | Positive",
        "economic | mlp one_lot | 9 | 0.5000 | 1.0000 | 2.0000 | 3.0000 | 4.0000 | 5.0000 | 6.0000 | 7.0000 | 8",
        f"economic | x | 0 | {' | '.join(['undefined'] * 8)} | 0",
    ]


def test_swap_table_is_in_percentage_points():
    swap = SwapEffects(0.5, 0.1, {"forecast": (-0.35, -0.25), "cost": (0.01, -0.05)}, -0.08)
    assert table_lines(swap_table({("mlp", "forward"): swap})) == [
        "Family | Direction | Term | Mean over orders | Min | Max",
        "mlp | forward | start | 50.000 | - | -",
        "mlp | forward | forecast | -30.000 | -35.000 | -25.000",
        "mlp | forward | cost | -2.000 | -5.000 | 1.000",
        "mlp | forward | residual | -8.000 | - | -",
        "mlp | forward | end | 10.000 | - | -",
    ]


def test_period_swap_table_shows_the_mean_effects():
    effects = {"forecast": (-0.35, -0.25), "distance": (0.03,), "cost": (0.01, -0.05), "expiry mean": (0.04,)}
    swap = SwapEffects(0.5, 0.1, effects, -0.15)
    assert table_lines(period_swap_table({("mlp", "forward", "first"): (12.5, swap)})) == [
        "Family | Direction | Period | Mean distance (pips) | Start | Forecast | Distance | Cost | Expiry mean | "
        "Residual | End",
        "mlp | forward | first | 12.5000 | 50.000 | -30.000 | 3.000 | -2.000 | 4.000 | -15.000 | 10.000",
    ]


def test_split_table_keeps_unknown_and_empty_groups():
    groups = [
        SplitGroup("2026-02", 5, 4, 1, 6.0, 1.5, 7.0, 2, 3.25),
        SplitGroup("2026-03", 0, 0, 0, 0.0, NAN, 0.0, 0, 0.0),
        SplitGroup("2026-04", 1, 1, 0, 6.5, 7.5, None, None, None),
    ]
    assert table_lines(split_table(groups)) == [
        "Group | Entries | Known | Unknown | Net pips | Mean net pips | Net EUR | Uncovered stretches | "
        "Uncovered hours",
        "2026-02 | 5 | 4 | 1 | unknown | 1.5000 | unknown | 2 | 3.25",
        "2026-03 | 0 | 0 | 0 | 0.0000 | undefined | 0.00 | 0 | 0.00",
        "2026-04 | 1 | 1 | 0 | 6.5000 | 7.5000 | - | - | -",
    ]


def test_exclusion_table():
    found = {
        "mlp account": [Exclusion("only 16 UTC", 1, 2.5, 3, 4, 5.5, 6.5, 7.5)],
        "mlp one_lot": [Exclusion("without March", 1, 2.5, 0, 0, 0.0, NAN, None)],
    }
    assert table_lines(exclusion_table(found)) == [
        "Series | Retrospective exclusion | Removed | Removed pips | Remaining | Unknown | Net pips | Mean net pips | "
        "Net EUR",
        "mlp account | only 16 UTC | 1 | 2.5000 | 3 | 4 | 5.5000 | 6.5000 | 7.50",
        "mlp one_lot | without March | 1 | 2.5000 | 0 | 0 | 0.0000 | undefined | -",
    ]


def test_distance_table():
    units = {KEY: DistanceUnits(9, 1, 2.5, 0.25, 0.125), ("economic", "x"): DistanceUnits(0, 0, NAN, NAN, NAN)}
    assert table_lines(distance_table(units)) == [
        "Period | Series | Known | Excluded | Mean net pips | Mean of ratios | Ratio of means",
        "economic | mlp one_lot | 9 | 1 | 2.5000 | 0.2500 | 0.1250",
        "economic | x | 0 | 0 | undefined | undefined | undefined",
    ]


def test_quality_table_pairs_predicted_and_observed():
    quality = SelectionQuality(9, 0.612346, 8, 0.5, (0.1, 0.2, 0.7), (0.3, 0.4, 0.35), 1.5, 2.5, NAN)
    assert table_lines(quality_table({KEY: quality})) == [
        "Period | Family | Signals | Brier | Entries | Brier on entries | Predicted favourable | Observed favourable | "
        "Predicted adverse | Observed adverse | Predicted expiry | Observed expiry | Expected net pips | Gross pips | "
        "Net pips",
        "economic | mlp one_lot | 9 | 0.61235 | 8 | 0.50000 | 0.1000 | 0.3000 | 0.2000 | 0.4000 | 0.7000 | 0.3500 | "
        "1.5000 | 2.5000 | undefined",
    ]


def test_drawdown_table_has_a_row_per_unit():
    values = {
        "mlp one_lot": {"pips": [3.5, "a", "b", "c", 1.0, False], "uncovered": [2, 4.0]},
        "mlp account": {"eur": [4.5, "d", "e", "f"], "percent": [5.5, "g", "h", "i"], "uncovered": [0, 0.0]},
    }
    assert table_lines(drawdown_table(values)) == [
        "Series | Unit | Maximum drawdown | Peak (UTC) | Trough (UTC) | Uncovered stretches",
        "mlp one_lot | pips | 3.5000 | a | b | 2",
        "mlp account | eur | 4.50 | d | e | 0",
        "mlp account | percent | 5.5000 | g | h | 0",
    ]
