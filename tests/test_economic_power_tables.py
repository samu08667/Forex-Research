"""Tabelle della potenza economica (issue #66). Tutti i valori sono sintetici, diversi in ogni colonna."""

import math
import warnings
from dataclasses import replace

import numpy as np
import pytest
from synth import table_cells

from forex_prediction.blocks import BlockInterval, CheckOutcome, DependenceCheck
from forex_prediction.economic_power import SeriesBlocks, StudyEffects
from forex_prediction.economic_power_tables import (
    SeriesPower,
    dependence_table,
    minimum_table,
    power_table,
    precision_table,
    required_table,
    sample_table,
    study_table,
)

NAN = math.nan
WITHHELD = "too unstable to report"


def series_blocks(sizes, scale=1.0, weeks=1):
    """Trade di valore alterno `scale` e `-scale`, `sizes[k]` nel blocco `k`: media zero se il totale è pari."""
    n = sum(sizes)
    pips = scale * np.where(np.arange(n) % 2, -1.0, 1.0)
    return SeriesBlocks(weeks, pips, np.repeat(np.arange(len(sizes)), sizes), len(sizes))


def effects(periods, base, unanswered=0, undefined=0):
    """100 studi con effetti critici al 95% `base` + 0,01, 0,02, …, 1,00, e quelli del taglio in ordine opposto."""
    lower = base + np.arange(1, 101) / 100
    half_width = np.linspace(2.0, 3.0, 100)
    half_width[0] = NAN  # uno studio senza risposta non conta nella mediana
    return StudyEffects(periods, lower, lower - 0.1, lower[::-1] + 0.1, half_width, unanswered, undefined)


BLOCKS = series_blocks([2, 2, 0, 2, 2, 2, 2], scale=3.0)
STUDIES = {1: effects(1, 1.0, 3, 11), 2: effects(2, 0.4, 4, 20), 4: effects(4, -0.2, 5, 30)}
STABLE = SeriesPower("mlp one_lot", BLOCKS, BlockInterval(1, 0.75, -2.0, 3.0, 17), STUDIES)
SHRINKING = replace(STABLE, studies={1: effects(1, 1.0), 2: effects(2, 0.4)})
UNSTABLE = SeriesPower(
    "logistic account", series_blocks([1, 0, 0, 3], weeks=2), BlockInterval(2, -1.5, -4.0, 5.0, 145), {}
)


def test_sample_table_keeps_the_counts_of_an_unstable_series():
    assert table_cells(sample_table([STABLE, UNSTABLE])) == [
        ["Series", "Weeks", "Blocks", "Active", "Effective", "Known", "Observed mean", "Trade deviation"]
        + ["Undefined draws", "Reported"],
        # deviazione campionaria: 3 * sqrt(12 / 11)
        ["mlp one_lot", "1", "7", "6", "6.0", "12", "0.7500", "3.1334", "17", "yes"],
        ["logistic account", "2", "4", "2", "1.6", "4", "-1.5000", "1.1547", "145"]
        + [f"{WITHHELD}: fewer than 5 effective blocks"],
    ]


@pytest.mark.parametrize("sizes, reported", [([2, 2, 2, 2, 2], True), ([3, 2, 2, 2, 2], False)])
def test_five_effective_blocks_are_enough(sizes, reported):
    assert replace(STABLE, blocks=series_blocks(sizes)).reported is reported


@pytest.mark.parametrize("pips", [[], [0.0]])
def test_sample_table_without_enough_trades(pips):
    blocks = SeriesBlocks(1, np.array(pips), np.zeros(len(pips), dtype=np.int64), 3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # numpy avvisa se divide per zero gradi di libertà
        row = table_cells(sample_table([SeriesPower("x", blocks, BlockInterval(1, NAN, NAN, NAN, 10_000), {})]))[1]
    assert row[5:8] == [str(len(pips)), "undefined", "undefined"]


def test_dependence_table():
    checks = [
        ("all six", DependenceCheck(1, 0.0351, (), 9_999, 0.3812, CheckOutcome.INDEPENDENT)),
        ("all six", DependenceCheck(4, 0.5, ("a", "b"), 9_998, 0.25, CheckOutcome.DEPENDENT)),
        ("logistic account", DependenceCheck(2, NAN, ("logistic account",), 0, NAN, CheckOutcome.INDETERMINATE)),
    ]
    assert table_cells(dependence_table(checks)) == [
        ["Series", "Weeks", "Correlation", "Threshold", "Defined shuffles", "Outcome"],
        ["all six", "1", "0.0351", "0.3812", "9999", "no dependence detected"],
        ["all six", "4", "0.5000 (undefined for a, b)", "0.2500", "9998", "dependence detected"],
        ["logistic account", "2", "undefined", "undefined", "0", "indeterminate"],
    ]


def test_study_table_separates_the_observed_horizon():
    assert table_cells(study_table([STABLE, UNSTABLE])) == [
        ["Series", "Weeks", "Unanswered, observed horizon", "Undefined draws, observed horizon"]
        + ["Unanswered, longer horizons", "Undefined draws, longer horizons"],
        ["mlp one_lot", "1", "3", "11", "9", "50"],
        ["logistic account", "2", *[WITHHELD] * 4],
    ]


def test_precision_table_uses_the_observed_horizon():
    # Due trade opposti per blocco: ogni blocco ha somma zero, quindi errore zero. Con somme ±6: sqrt(6 * 36) / 12.
    aligned = replace(BLOCKS, net_pips=np.repeat([3.0, -3.0, 3.0, -3.0, 3.0, -3.0], 2))
    zero = replace(STUDIES[1], lower_95=np.arange(-3, 97) / 1.0)  # tre studi su 100 sotto zero, uno a zero
    case = replace(STABLE, blocks=aligned, studies=STUDIES | {1: zero})
    assert table_cells(precision_table([case, UNSTABLE])) == [
        ["Series", "Weeks", "Block standard error", "Median half-width", "False positives at zero"],
        # mediana dei 99 valori definiti fra 2 + 1/99 e 3
        ["mlp one_lot", "1", "1.2247", "2.5051", "0.030 (0.010 to 0.085)"],
        ["logistic account", "2", *[WITHHELD] * 3],
    ]


def test_minimum_table_gives_range_and_formula_only_for_the_interval_rules(monkeypatch):
    monkeypatch.setattr("forex_prediction.economic_power_tables.error_ratio_range", lambda blocks: (0.5, 2.0))
    monkeypatch.setattr("forex_prediction.economic_power_tables.cluster_error", lambda blocks: 1.0)
    # 80° valore su 100; i limiti sono il 72° e l'89° (`test_minimum_effect_is_the_power_quantile`)
    assert table_cells(minimum_table([STABLE, UNSTABLE])) == [
        ["Series", "Weeks", "Rule", "Minimum effect", "Simulation interval", "Sampling range", "Formula"],
        ["mlp one_lot", "1", "95%", "1.8000", "1.7200 to 1.8900", "0.9000 to 3.6000", "2.8016"],
        ["mlp one_lot", "1", "90%", "1.7000", "1.6200 to 1.7900", "0.8500 to 3.4000", "2.4865"],
        ["mlp one_lot", "1", "trimmed", "1.9000", "1.8200 to 1.9900", "not estimated", "not estimated"],
        ["mlp one_lot", "1", "both", "1.9500", "1.9100 to 2.0000", "not estimated", "not estimated"],
        ["logistic account", "2", "all", *[WITHHELD] * 4],
    ]


def test_power_table_reads_each_rule_at_the_observed_horizon():
    lower = np.concatenate([np.full(50, 0.75), np.full(50, 1.25)])
    study = StudyEffects(
        1,
        lower,
        np.where(np.arange(100) < 60, 0.0, 9.0),
        np.where(np.arange(100) < 70, 0.0, 9.0),
        np.ones(100),
        0,
        0,
    )
    table = table_cells(power_table([replace(STABLE, studies=STUDIES | {1: study}), UNSTABLE]))
    assert table[0] == ["Series", "Weeks", "Effect", "P(95%)", "P(90%)", "P(near zero)", "P(trimmed)", "P(both)"]
    values = [[cell.split(" ")[0] for cell in row[2:]] for row in table[1:4]]
    assert values == [
        ["0.5", "0.000", "0.600", "0.500", "0.700", "0.000"],
        ["1.0", "0.500", "0.600", "0.500", "0.700", "0.500"],
        ["2.0", "1.000", "0.600", "0.000", "0.700", "0.700"],
    ]
    assert table[2][3] == "0.500 (0.404 to 0.596)"
    assert table[4] == ["logistic account", "2", "all", *[WITHHELD] * 5]


def required_rows(minimum_effects, ratios, monkeypatch, limit=0.0):
    """Righe di `required_table`, senza serie e durata, con gli effetti minimi dati per orizzonte (26 settimane)."""
    tables = "forex_prediction.economic_power_tables"
    monkeypatch.setattr(f"{tables}.error_ratio_range", lambda blocks: ratios)
    monkeypatch.setattr(f"{tables}.trimmed_limit", lambda blocks: limit)
    studies = {}
    for horizon, value in minimum_effects.items():
        same = np.full(100, value)
        studies[horizon] = StudyEffects(horizon, same, same * 2, same, np.ones(100), 0, 0)
    table = table_cells(required_table([replace(STABLE, studies=studies), UNSTABLE], period_weeks=26))
    assert table[0] == ["Series", "Weeks", "Rule", "Effect", "Required weeks", "Required trades", "Sampling range"]
    assert table[-1] == ["logistic account", "2", "all", "all", *[WITHHELD] * 3]
    return {(row[2], row[3]): row[4:] for row in table[1:-1]}


def test_required_table(monkeypatch):
    # L'effetto minimo dimezza quando le settimane quadruplicano: 4 a 26, 2 a 104, 1 a 416, 0,5 a 1.664.
    halving = {1: 4.0, 4: 2.0, 16: 1.0, 64: 0.5}
    rows = required_rows(halving, (0.5, 1.5), monkeypatch, limit=0.7)
    assert list(rows) == [(rule, e) for rule in ("95%", "90%", "trimmed", "both") for e in ("0.5", "1.0", "2.0")]
    # 12 trade conosciuti in 26 settimane
    assert rows["95%", "2.0"] == ["104", "48", "26 to 234"]
    assert rows["95%", "1.0"] == ["416", "192", "104 to 936"]
    # un effetto uguale al minimo dell'ultimo orizzonte non basta; al 90% l'effetto minimo di prova è doppio
    assert rows["95%", "0.5"] == ["more than 1,664", "more than 768", "more than 416 to more than 1,664"]
    assert rows["90%", "1.0"] == ["more than 1,664", "more than 768", "more than 416 to more than 1,664"]
    assert rows["90%", "0.5"] == ["more than 1,664", "more than 768", "more than 416 to more than 1,664"]
    for rule in ("trimmed", "both"):
        assert rows[rule, "0.5"] == ["not reachable", "not reachable", "not estimated"]
        assert rows[rule, "1.0"] == ["416", "192", "not estimated"]


def test_required_table_limits_only_the_sampling_range(monkeypatch):
    # Effetto minimo 1 a 416 settimane e 0,25 a 1.664: 0,5 è a metà in scala logaritmica, 832; per 1,5² fa 1.872.
    rows = required_rows({1: 4.0, 4: 2.0, 16: 1.0, 64: 0.25}, (0.5, 1.5), monkeypatch)
    assert rows["95%", "0.5"] == ["832", "384", "208 to more than 1,664"]
    rows = required_rows({1: 4.0, 4: 1.0}, (0.4, 1.5), monkeypatch)
    assert rows["95%", "2.0"] == ["52", "24", "26 or fewer to more than 104"]


def test_required_table_with_a_tie_at_the_observed_weeks(monkeypatch):
    # Un effetto uguale al minimo osservato non basta: 26 settimane sono un limite da superare, non «or fewer».
    assert required_rows({1: 1.0, 4: 0.6}, (1.0, 1.0), monkeypatch)["95%", "1.0"] == ["26", "12", "26 to 26"]


def test_no_sampling_range_with_zero_error():
    # I trade di `BLOCKS` si annullano in ogni blocco: errore standard zero, rapporto indefinito.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        minimum, required = table_cells(minimum_table([STABLE])), table_cells(required_table([SHRINKING], 26))
    unknown, fixed = ["cannot be estimated"] * 2, ["not estimated"] * 2
    assert [row[5] for row in minimum[1:]] == unknown + fixed
    assert [row[6] for row in required[1:]] == [cell for cell in unknown + fixed for _ in range(3)]


def test_required_table_when_the_observed_weeks_are_enough(monkeypatch):
    rows = required_rows({1: 0.4, 64: 0.05}, (0.5, 1.5), monkeypatch)
    # servono al più 26 settimane, quindi al più 26 * 1,5² con l'errore standard più alto
    assert rows["95%", "1.0"] == ["26 or fewer", "12 or fewer", "26 or fewer to 58 or fewer"]
    assert rows["both", "1.0"] == ["26 or fewer", "12 or fewer", "not estimated"]
