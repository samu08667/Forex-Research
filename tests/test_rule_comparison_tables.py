"""Tabelle del confronto con le regole semplici (issue #65). Tutti i valori sono sintetici."""

import math

from synth import table_lines

from forex_prediction.account import Decision
from forex_prediction.blocks import BlockInterval
from forex_prediction.drawdown import Drawdown
from forex_prediction.entry_decisions import SignalPath
from forex_prediction.predictive_test import INCOMPLETE, PairedComparison
from forex_prediction.rule_comparison import MarketTime, OppositeRules, RuleComparison
from forex_prediction.rule_comparison_tables import (
    SeriesSummary,
    interval_table,
    market_table,
    month_table,
    opportunity_table,
    opposite_table,
    result_table,
    rule_comparison_table,
)
from forex_prediction.trade_concentration import SplitGroup
from forex_prediction.validation_simulations import PeriodCounts

NAN = math.nan
BLOCKS = {1: 26, 2: 13, 4: 7}


def test_opportunity_table_splits_the_flat_signals():
    decisions = {d: 0 for d in Decision} | {
        Decision.POSITION_OPEN: 30,
        Decision.NO_CHOICE: 25,
        Decision.POSITIVE_TIE: 1,
        Decision.EXPIRED: 4,
        Decision.SKIPPED_ORDER: 2,
        Decision.NO_QUOTE: 3,
        Decision.ENTERED: 35,
    }
    assert table_lines(opportunity_table({"mlp": SignalPath(100, 70, 45, decisions)})) == [
        "Series | Eligible signals | Flat eligible | No positive value | Expired | Skipped | Entries",
        "mlp | 100 | 70 | 25 | 4 | 6 | 35",
    ]


def drawdown(depth=12.5, still_open=False, uncertain=False):
    if not depth:
        return Drawdown(0.0, -1, -1, -1, False, 0, False)
    return Drawdown(depth, 1000, 2000, -1 if still_open else 3000, still_open, 2000, uncertain)


def test_result_table_has_the_four_states_of_the_recovery():
    known = PeriodCounts(9, 9, 0, 1.5, 13.5)
    found = {
        "logistic": SeriesSummary(known, 7, 2, 5, drawdown(), 0),
        "boosting": SeriesSummary(PeriodCounts(8, 6, 2, -0.25, NAN), 3, 5, 4, drawdown(20.25, still_open=True), 1),
        "mlp": SeriesSummary(known, 4, 5, 6, drawdown(3.0, uncertain=True), 2),
        "always long": SeriesSummary(PeriodCounts(0, 0, 0, NAN, 0.0), 0, 0, 0, drawdown(0), 0),
        # ancora aperto e con un tratto scoperto dopo il minimo: il recupero può essere caduto lì dentro
        "always short": SeriesSummary(known, 0, 9, 3, drawdown(4.0, still_open=True, uncertain=True), 3),
    }
    header = "Series | Entries | Long | Short | Known | Unknown | Active weeks | Mean net pips | Total net pips"
    assert table_lines(result_table(found)) == [
        f"{header} | Maximum drawdown | Recovered | Uncovered stretches",
        "logistic | 9 | 7 | 2 | 9 | 0 | 5 | 1.5000 | 13.5000 | 12.5000 | yes | 0",
        "boosting | 8 | 3 | 5 | 6 | 2 | 4 | -0.2500 | unknown | 20.2500 | no | 1",
        "mlp | 9 | 4 | 5 | 9 | 0 | 6 | 1.5000 | 13.5000 | 3.0000 | uncertain | 2",
        "always long | 0 | 0 | 0 | 0 | 0 | 0 | undefined | 0.0000 | 0.0000 | - | 0",
        "always short | 9 | 0 | 9 | 9 | 0 | 3 | 1.5000 | 13.5000 | 4.0000 | uncertain | 3",
    ]


def test_market_table():
    found = {"mlp": MarketTime(8, 52.0, 400.0), "always long": MarketTime(0, 0.0, 0.0)}
    assert table_lines(market_table(found)) == [
        "Series | Entries | Hours in market | Open-market hours | Share (%) | Mean hours per entry",
        "mlp | 8 | 52.0 | 400.0 | 13.0 | 6.5",
        "always long | 0 | 0.0 | 0.0 | undefined | undefined",
    ]


def group(label, entries, unknown, known_pips, mean):
    return SplitGroup(label, entries, entries - unknown, unknown, known_pips, mean, None, None, None)


def test_month_table_goes_by_month_then_by_series():
    months = {
        "mlp": [group("2026-02", 4, 1, 6.0, 2.0), group("2026-03", 0, 0, 0.0, NAN)],
        "always long": [group("2026-02", 5, 0, -7.5, -1.5), group("2026-03", 2, 0, 3.0, 1.5)],
    }
    assert table_lines(month_table(months)) == [
        "Month | Series | Entries | Unknown | Net pips | Mean net pips",
        "2026-02 | mlp | 4 | 1 | unknown | 2.0000",
        "2026-02 | always long | 5 | 0 | -7.5000 | -1.5000",
        "2026-03 | mlp | 0 | 0 | 0.0000 | undefined",
        "2026-03 | always long | 2 | 0 | 3.0000 | 1.5000",
    ]


def test_month_table_hides_the_result_of_a_single_known_trade():
    months = {
        "one trade": [group("2026-02", 1, 0, 4.0, 4.0)],
        "one known, one unknown": [group("2026-02", 2, 1, 5.0, 5.0)],
        "one unknown": [group("2026-02", 1, 1, 0.0, NAN)],
        "two trades": [group("2026-02", 2, 0, 6.0, 3.0)],
    }
    assert table_lines(month_table(months))[1:] == [
        "2026-02 | one trade | 1 | 0 | N/S | N/S",
        "2026-02 | one known, one unknown | 2 | 1 | N/S | N/S",
        "2026-02 | one unknown | 1 | 1 | unknown | undefined",
        "2026-02 | two trades | 2 | 0 | 6.0000 | 3.0000",
    ]


def test_interval_table():
    intervals = {
        "mlp": (BlockInterval(1, 1.25, -0.5, 3.0, 12), BlockInterval(4, 1.25, 0.5, 2.0, 0)),
        "always long": (BlockInterval(2, NAN, NAN, NAN, 10_000),),
    }
    assert table_lines(interval_table(intervals, {"mlp": 31, "always long": 0}, BLOCKS)) == [
        "Series | Weeks | Blocks | Known | Mean | Lower | Upper | Undefined draws",
        "mlp | 1 | 26 | 31 | 1.2500 | -0.5000 | 3.0000 | 12",
        "mlp | 4 | 7 | 31 | 1.2500 | 0.5000 | 2.0000 | 0",
        "always long | 2 | 13 | 0 | undefined | undefined | undefined | 10000",
    ]


def test_rule_comparison_table_keeps_mean_and_total_apart():
    mean = PairedComparison(
        "mean per trade",
        (BlockInterval(1, 1.5, 0.25, 2.75, 3), BlockInterval(2, 1.5, -0.5, 3.5, 4)),
        ("model higher", "inconclusive"),
        True,
    )
    total = PairedComparison("total", (BlockInterval(1, NAN, NAN, NAN, 10_000),), (INCOMPLETE,), False)
    empty = PairedComparison("mean per trade", (BlockInterval(4, NAN, NAN, NAN, 10_000),), (INCOMPLETE,), False)
    lower = PairedComparison("total", (BlockInterval(4, -80.0, -95.5, -60.0, 0),), ("rule higher",), False)
    found = [
        RuleComparison("mlp", "always long", mean, total),
        RuleComparison("logistic", "always short", empty, lower),
    ]
    header = "Model | Rule | Quantity | Weeks | Blocks | Difference | Lower | Upper | Undefined draws | Reading"
    assert table_lines(rule_comparison_table(found, BLOCKS)) == [
        header,
        "mlp | always long | mean per trade | 1 | 26 | 1.5000 | 0.2500 | 2.7500 | 3 | model higher",
        "mlp | always long | mean per trade | 2 | 13 | 1.5000 | -0.5000 | 3.5000 | 4 | inconclusive",
        "mlp | always long | total | 1 | 26 | unknown | undefined | undefined | 10000 | incomplete",
        "logistic | always short | mean per trade | 4 | 7 | undefined | undefined | undefined | 10000 | incomplete",
        "logistic | always short | total | 4 | 7 | -80.0000 | -95.5000 | -60.0000 | 0 | rule higher",
    ]


def test_opposite_table():
    header = (
        "Entries long | Entries short | Same signal | Same exit | Combined mid move | Combined spread | "
        "Combined commissions | Combined net pips"
    )
    assert table_lines(opposite_table(OppositeRules((12, 11), 10, 9, -0.5, 4.0, 12.0, -16.5))) == [
        header,
        "12 | 11 | 10 | 9 | -0.5000 | 4.0000 | 12.0000 | -16.5000",
    ]
    assert table_lines(opposite_table(OppositeRules((2, 1), 1, 0, NAN, NAN, NAN, NAN))) == [
        header,
        "2 | 1 | 1 | 0 | unknown | unknown | unknown | unknown",
    ]
