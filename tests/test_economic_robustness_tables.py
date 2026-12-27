"""Tabelle della robustezza economica (issue #62). Tutti i valori sono sintetici, diversi in ogni colonna."""

import math
from dataclasses import replace

import pytest
from synth import table_cells

from forex_prediction import economic_test
from forex_prediction.blocks import BlockInterval
from forex_prediction.economic_robustness import EntryGroup, SeriesRobustness, VolumeEffect
from forex_prediction.economic_robustness_tables import (
    READINGS,
    entry_group_table,
    interval_table,
    removal_table,
    result_table,
    volume_table,
)
from forex_prediction.economic_test import (
    CANNOT_SUPPORT,
    INCOMPLETE_COMPARISON,
    INSUFFICIENT_EVIDENCE,
    NOT_SATISFIED,
    SATISFIED,
    TrimmedTotal,
)
from forex_prediction.validation_simulations import PeriodCounts

NAN = math.nan
KNOWN = SeriesRobustness(
    PeriodCounts(30, 30, 0, 1.23456, 37.0368),
    4,
    (BlockInterval(1, 1.23456, -0.5, 2.75, 145), BlockInterval(2, 1.23456, -0.6, 2.85, 0)),
    NOT_SATISFIED,
    1,
    27.5,
    TrimmedTotal(30, 2, 18.25, SATISFIED),
)
WITH_UNKNOWN = SeriesRobustness(
    PeriodCounts(8, 7, 1, 2.0, NAN), 3, (), SATISFIED, 1, -4.0, TrimmedTotal(7, 1, -5.0, NOT_SATISFIED)
)
EMPTY = SeriesRobustness(
    PeriodCounts(0, 0, 0, NAN, 0.0),
    0,
    (BlockInterval(1, NAN, NAN, NAN, 10_000),),
    INSUFFICIENT_EVIDENCE,
    0,
    0.0,
    TrimmedTotal(0, 0, 0.0, CANNOT_SUPPORT),
)


def test_every_reading_has_an_english_name():
    assert READINGS == {
        economic_test.SATISFIED: "satisfied",
        economic_test.NOT_SATISFIED: "not satisfied",
        economic_test.INSUFFICIENT_EVIDENCE: "insufficient evidence",
        economic_test.CANNOT_SUPPORT: "cannot support an advantage",
        economic_test.INCOMPLETE_COMPARISON: "incomplete comparison",
        economic_test.DEPENDS_ON_DURATION: "depends on block duration",
    }


def test_result_table_marks_every_tied_first_ranked_series():
    found = {
        "mlp one_lot": KNOWN,
        "boosting one_lot": WITH_UNKNOWN,
        "logistic one_lot": EMPTY,
        "mlp account": KNOWN,
    }
    drawdowns = {
        "mlp one_lot": {"pips": [11.5, "a", "b", "c", 1.0, False]},
        "boosting one_lot": {"pips": [12.5, "a", "b", "c", 1.0, False]},
        "logistic one_lot": {"pips": [0.0, "-", "-", "c", 0.0, False]},
        "mlp account": {"eur": [22.5, "a", "b", "c", 1.0, False], "percent": [2.25, "a", "b", "c", 1.0, False]},
    }
    table = result_table(found, drawdowns, {"mlp account": 1008.5}, primary={"mlp one_lot", "boosting one_lot"})
    assert table_cells(table) == [
        ["Series", "Role", "Entries", "Known", "Unknown", "Total net pips", "Mean net pips", "Maximum drawdown"]
        + ["Final balance (EUR)"],
        ["mlp one_lot", "primary", "30", "30", "0", "37.0368", "1.2346", "11.5000 pips", "-"],
        ["boosting one_lot", "primary", "8", "7", "1", "unknown", "2.0000", "12.5000 pips", "-"],
        ["logistic one_lot", "descriptive", "0", "0", "0", "0.0000", "undefined", "0.0000 pips", "-"],
        ["mlp account", "descriptive", "30", "30", "0", "37.0368", "1.2346", "22.50 EUR (2.2500%)", "1008.50"],
    ]


def test_interval_table_has_one_row_per_duration():
    assert table_cells(interval_table({"mlp one_lot": KNOWN, "logistic one_lot": EMPTY}, total_weeks=26)) == [
        ["Series", "Block weeks", "Active weeks", "Total weeks", "Mean", "Lower", "Upper", "Defined draws"]
        + ["Undefined draws", "Criterion 1"],
        ["mlp one_lot", "1", "4", "26", "1.2346", "-0.5000", "2.7500", "9855", "145", "not satisfied"],
        ["mlp one_lot", "2", "4", "26", "1.2346", "-0.6000", "2.8500", "10000", "0", "not satisfied"],
        ["logistic one_lot", "1", "0", "26", *["undefined"] * 3, "0", "10000", "insufficient evidence"],
    ]


def test_a_series_without_intervals_keeps_its_row():
    found = replace(WITH_UNKNOWN, lower_bound=INCOMPLETE_COMPARISON)
    assert table_cells(interval_table({"mlp account": found}, total_weeks=26))[1:] == [
        ["mlp account", "-", "3", "26", "-", "-", "-", "-", "-", "incomplete comparison"]
    ]


def test_removal_table_says_when_only_known_outcomes_remain():
    found = {"mlp one_lot": KNOWN, "mlp account": WITH_UNKNOWN, "logistic one_lot": EMPTY}
    assert table_cells(removal_table(found)) == [
        ["Series", "Known", "Unknown", "Best removed", "Remaining total", "Best 5% removed", "Remaining total"]
        + ["Criterion 2"],
        ["mlp one_lot", "30", "0", "1", "27.5000", "2", "18.2500", "satisfied"],
        ["mlp account", "7", "1", "1", "-4.0000 (known outcomes only)", "1", "-5.0000 (known outcomes only)"]
        + ["not satisfied"],
        ["logistic one_lot", "0", "0", "0", "0.0000", "0", "0.0000", "cannot support an advantage"],
    ]


def test_entry_group_table_separates_unknown_from_not_entered():
    groups = {
        "mlp": {
            "both": EntryGroup(5, 0, 2.5, 2.25, 1.5),
            "one_lot_only": EntryGroup(3, 1, NAN, None, None),
            "account_only": EntryGroup(2, 0, None, 4.0, -0.75),
        }
    }
    reasons = {"mlp": {"account": {"RISK": 2, "NO_QUOTE": 1}, "one_lot": {"POSITION_OPEN": 2}}}
    assert table_cells(entry_group_table(groups, reasons)) == [
        ["Family", "Signals entered by", "Entries", "Unknown", "One-lot net pips", "Account net pips", "Account EUR"]
        + ["Reason the other did not enter"],
        ["mlp", "both", "5", "0", "2.5000", "2.2500", "1.50", "-"],
        ["mlp", "one lot only", "3", "1", "unknown", "-", "-", "risk 2, no quote 1"],
        ["mlp", "account only", "2", "0", "-", "4.0000", "-0.75", "position open 2"],
    ]


@pytest.mark.parametrize(
    "effect, row",
    [
        (VolumeEffect(6, 0.12345, 1.1, 3.5, -2.4), ["6", "0.1235", "1.10", "3.50", "-2.40"]),
        (VolumeEffect(0, NAN, 0.0, 0.0, -0.001), ["0", "undefined", "0.00", "0.00", "0.00"]),  # zero senza segno
    ],
)
def test_volume_table(effect, row):
    assert table_cells(volume_table({"mlp": effect})) == [
        ["Family", "Known trades", "Mean lots", "Account EUR", "EUR at mean volume", "Volume effect"],
        ["mlp", *row],
    ]
