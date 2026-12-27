"""`scripts/trade_concentration.py` su tabelle sintetiche: controlli bloccanti, file scritto e contenuto."""

import importlib.util
import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from synth import assert_stopped, ms, stage, titled_rows
from trade_paths import INSIDE, MIN, quotes, signal_barriers

from forex_prediction.account import Decision, VolumeSpec
from forex_prediction.analysis_archive import join_columns
from forex_prediction.entry_decisions import EntryFactors
from forex_prediction.outcomes import Outcome
from forex_prediction.paths import PROJECT_ROOT
from forex_prediction.trade import Choice, ExpiryMean, expected_values
from forex_prediction.version_choice import FAMILIES

_SPEC = importlib.util.spec_from_file_location(
    "trade_concentration_script", PROJECT_ROOT / "scripts" / "trade_concentration.py"
)
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)

NAN = math.nan
QUARTERS = [ms("2024-08-04 00:00:00"), ms("2024-08-11 00:00:00"), ms("2024-08-25 00:00:00")]  # una e due settimane
ECONOMIC = [ms("2026-03-01 00:00:00"), ms("2026-03-15 00:00:00")]
PERIODS = {"validation": QUARTERS, "economic": ECONOMIC}
MEANS = {QUARTERS[0]: 0.5, QUARTERS[1]: 1.0, ECONOMIC[0]: 1.5}
COSTS = {"validation": 0.8, "economic": 0.9}
DISTANCES = {QUARTERS[0]: 10.0, QUARTERS[1]: 12.0, ECONOMIC[0]: 10.0}
# long forte, posizione occupata, valore atteso negativo, short forte
PROBABILITIES = np.array([[0.8, 0.1, 0.1], [0.8, 0.1, 0.1], [0.34, 0.33, 0.33], [0.1, 0.7, 0.2]])


def signals_of(period):
    """Quattro segnali per confine, a 6 ore l'uno dall'altro dalle 10 del secondo giorno: 10, 16, 22 e 4."""
    return np.concatenate([b + (34 + 6 * np.arange(4)) * 3_600_000 for b in PERIODS[period][:-1]])


def tables():
    forecasts, trades = [], []
    for period, bounds in PERIODS.items():
        for family in FAMILIES:
            for k, boundary in enumerate(bounds[:-1]):
                signal = signals_of(period)[4 * k : 4 * k + 4]
                common = {"period": np.full(4, period), "boundary_ms": np.full(4, boundary), "signal_ms": signal}
                upper, lower, expiry = PROBABILITIES.T
                outcome = np.array([Outcome.UPPER, Outcome.UPPER, Outcome.EXPIRY, Outcome.UPPER])
                forecasts.append(
                    {**common, "forecast": np.full(4, family), "p_upper": upper, "p_lower": lower, "p_expiry": expiry}
                    | {"outcome": outcome}
                )
                cost = np.full(4, COSTS[period])
                ev = np.array(expected_values(PROBABILITIES, np.full(4, DISTANCES[boundary]), MEANS[boundary], cost))
                ev[:, 1] = NAN
                for simulation in ("one_lot", "account"):
                    lot = simulation == "one_lot"
                    # la MLP salta l'ultimo segnale del primo trimestre per il margine, non per il rischio
                    margin = family == "mlp" and boundary == QUARTERS[0]
                    last = Decision.ENTERED if lot else Decision.MARGIN_INSUFFICIENT if margin else Decision.RISK
                    decision = [Decision.ENTERED, Decision.POSITION_OPEN, Decision.NO_CHOICE, last]
                    entered = np.array(decision) == Decision.ENTERED
                    net = np.where(entered, [5.0, NAN, NAN, -3.0], NAN)
                    trades.append(
                        {
                            **common,
                            "family": np.full(4, family),
                            "simulation": np.full(4, simulation),
                            "decision": np.array(decision, dtype=np.int8),
                            "choice": np.array([Choice.LONG, Choice.NONE, Choice.NONE, Choice.SHORT], dtype=np.int8),
                            "ev_long": ev[0],
                            "ev_short": ev[1],
                            "distance_pips": np.full(4, DISTANCES[boundary]),
                            "cost_pips": cost,
                            "entry_ms": np.where(entered, signal + 1000, -1),
                            "busy_until_ms": np.where(entered, signal + 1000 + 60 * MIN, -1),
                            "gross_pips": net + 0.7,
                            "net_pips": net,
                            "net_eur": np.full(4, NAN) if lot else net * 2,
                        }
                    )
    return join_columns(forecasts), join_columns(trades)


def fake_pipeline():
    def sims(period):
        lots = [SimpleNamespace(expiry_mean=ExpiryMean(b, MEANS[b], 1, 1, 1)) for b in PERIODS[period][:-1]]
        return {family: SimpleNamespace(one_lot=lots) for family in FAMILIES}

    def source(period):
        signal = signals_of(period)
        distance = np.repeat([DISTANCES[b] for b in PERIODS[period][:-1]], 4)
        ticks = quotes([(s + 1000, *INSIDE) for s in signal])
        return {"ticks": ticks, "searchable_barriers": signal_barriers(signal, distance, COSTS[period])}

    return SimpleNamespace(
        **source("validation"),
        economic=SimpleNamespace(**source("economic")),
        validation_simulations=sims("validation"),
        economic_simulations=sims("economic"),
        volume_specs=[VolumeSpec(0, 1, 2, 1)],  # due soli volumi: la perdita massima resta sotto 9 €
    )


def curves(ticks, sims, boundaries):
    """Mezz'ora scoperta dentro il primo trade di ogni serie."""
    start = int(signals_of("economic")[0]) + 60_000
    return {
        f"{family} {name}": SimpleNamespace(uncovered=[(start, start + 30 * MIN)])
        for family in FAMILIES
        for name in ("one_lot", "account")
    }


def drawdowns(found):
    return {name: {"pips": [3.5, "a", "b"], "uncovered": [len(c.uncovered), 0.5]} for name, c in found.items()}


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Lo script su tabelle finte; `archive_metadata` è sostituita: la copia delle mutazioni non ha git."""
    output = tmp_path / "artifacts" / "issue63"
    monkeypatch.setattr(script, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(script, "OUTPUT", output)
    monkeypatch.setattr(script, "QUARTER_STARTS_UTC", QUARTERS)
    monkeypatch.setattr(script, "ECONOMIC_BOUNDARIES", ECONOMIC)
    monkeypatch.setattr(script, "archive_metadata", lambda: {"commit": "abc1234"})
    monkeypatch.setattr(script, "Pipeline", lambda *args, **kwargs: fake_pipeline())
    monkeypatch.setattr(script, "economic_stages", lambda p, expected: [stage("S19"), stage("S20", ok=False)])
    monkeypatch.setattr(script, "economic_test_stages", lambda p, expected: [stage("S23"), stage("S26")])
    monkeypatch.setattr(script, "build_tables", lambda p: tables())
    monkeypatch.setattr(script, "economic_curves", curves)
    monkeypatch.setattr(script, "drawdown_values", drawdowns)
    return output


def test_the_header_says_what_was_measured(text, folder):
    for part in (
        "Revision abc1234.",
        "Command: `uv run python scripts/trade_concentration.py`.",
        "validation 2024-08-04 to 2024-08-25 and economic test 2026-03-01 to 2026-03-15 (UTC, end excluded)",
        "retrospective and exploratory",
        "Checks passed: S19, S23, S26.",
    ):
        assert part in text
    assert str(folder.parents[1]) not in text
    for period in PERIODS:
        for signal in signals_of(period):
            for instant in (signal, signal + 1000):
                iso = str(np.datetime64(int(instant), "ms"))
                assert str(instant) not in text and iso[:16] not in text and iso[:16].replace("T", " ") not in text


def test_paths_cover_every_series_and_quarter(text):
    paths = titled_rows(text, "Signals from admitted to entered")
    names = [f"{family} {name}" for family in FAMILIES for name in ("one_lot", "account")]
    assert [row.split(" | ")[:2] for row in paths] == [[period, name] for period in PERIODS for name in names]
    zeros = " | ".join(["0"] * 6)
    assert paths[:2] == [
        f"validation | logistic one_lot | 8 | 2 | 6 | 4 | 0 | 2 | {zeros[4:]} | 0 | 0 | 0 | 4 | 500.00 | 1.33",
        f"validation | logistic account | 8 | 2 | 6 | 4 | 0 | 2 | {zeros[4:]} | 2 | 0 | 0 | 2 | 250.00 | 0.67",
    ]
    quarters = titled_rows(text, "Validation quarters")
    assert len(quarters) == 12
    assert [row.split(" | ")[0] for row in quarters[:3]] == [
        "validation from 2024-08-04",
        "validation from 2024-08-04",
        "validation from 2024-08-11",
    ]
    assert quarters[0].endswith(" | 2 | 500.00 | 2.00") and quarters[2].endswith(" | 2 | 500.00 | 1.00")
    assert titled_rows(text, "Entry factors, economic over validation")[1] == (
        "logistic account | 2 | 1 | 0.5000 | 1.0000 | 1.0000 | 1.0000 | 0.5000"
    )


def test_costs_risk_and_values_come_from_the_right_period(text):
    costs = titled_rows(text, "Cost components of the decision")
    spreads = [float(row.split(" | ")[6]) for row in costs]
    assert spreads[6] - spreads[0] == pytest.approx(0.1, abs=2e-4)  # costi 0,9 e 0,8 allo stesso mid
    assert titled_rows(text, "Risk and margin skips of the account") == [
        "validation | logistic | 2 | 0 | 2 | 0 | 0",
        "validation | boosting | 2 | 0 | 2 | 0 | 0",
        "validation | mlp | 1 | 0 | 1 | 0 | 1",
        *(f"economic | {family} | 1 | 0 | 1 | 0 | 0" for family in FAMILIES),
    ]
    assert titled_rows(text, "Margin skips by validation quarter") == [
        f"validation from {quarter} | {family} | {skips} | {skips}"
        for family in FAMILIES
        for quarter, skips in (("2024-08-04", int(family == "mlp")), ("2024-08-11", 0))
    ]
    values = titled_rows(text, "Best expected net value (pips)")
    assert [row.split(" | ")[:3] for row in values[:3]] == [
        ["validation", "logistic, all admitted", "8"],
        ["validation", "logistic one_lot", "6"],
        ["validation", "logistic account", "6"],
    ]
    # economico: lordo 7,15, 7,15, 0,595 e −5,7 pip, costo 0,9
    assert values[9] == (
        "economic | logistic, all admitted | 4 | 4.2488 | -0.3050 | -0.1518 | 3.5237 | 5.5250 | 6.2500 | 6.2500 | "
        "6.2500 | 3"
    )


def test_swaps_go_both_ways(text):
    rows = [
        row.split(" | ")
        for row in titled_rows(text, "Factor swap: admitted signals with a positive value (percentage points)")
    ]
    assert len(rows) == len(FAMILIES) * 2 * 7
    assert [row[1:3] for row in rows[:14:7]] == [
        ["validation to economic", "start"],
        ["economic to validation", "start"],
    ]
    assert {row[3] for row in rows if row[2] in ("start", "end")} == {"75.000"}
    periods = [row.split(" | ")[1:4] for row in titled_rows(text, "Factor swap by period (percentage points)")]
    names = ("validation to economic", "economic to validation", "with itself")
    quarters = [("2024-08-04", "10.0000"), ("2024-08-11", "12.0000")]
    itself = [["with itself", "economic", "10.0000"]]
    assert periods == ([[name, *quarter] for name in names for quarter in quarters] + itself) * len(FAMILIES)


def test_each_direction_starts_from_its_own_period():
    def factors(*edges):
        n = len(edges)
        return EntryFactors(np.array(edges), np.zeros(n), np.full(n, 10.0), np.full(n, 2.0), 0.0)

    # quota positiva 1 su un segnale e 0 su tre: pesata 0,25; nel test economico 0,5
    quarters = {"first": factors(0.5), "second": factors(0.1, 0.1, 0.1)}
    swaps = script.period_swaps(quarters, factors(0.5, 0.1))
    assert [(*key, swap.start, swap.end) for key, swap in swaps.items()] == [
        ("validation to economic", "first", 1.0, 0.5),
        ("validation to economic", "second", 0.0, 0.5),
        ("economic to validation", "first", 0.5, 1.0),
        ("economic to validation", "second", 0.5, 0.0),
        ("with itself", "first", 1.0, 1.0),
        ("with itself", "second", 0.0, 0.0),
        ("with itself", "economic", 0.5, 0.5),
    ]
    assert [(name, swap.start, swap.end) for name, swap in script.family_swaps(quarters, swaps).items()] == [
        ("validation to economic", 0.25, 0.5),
        ("economic to validation", 0.5, 0.25),
    ]


def test_factors_keep_their_columns():
    forecasts = {"p_upper": np.array([0.5]), "p_lower": np.array([0.2]), "p_expiry": np.array([0.3])}
    columns = {"distance_pips": np.array([10.0]), "cost_pips": np.array([0.8])}
    found = script.entry_factors(forecasts, columns, ExpiryMean(0, 1.5, 1, 1, 1))
    values = (found.edge[0], found.expiry[0], found.distance_pips[0], found.cost_pips[0], found.mean_pips)
    assert values == pytest.approx((0.3, 0.3, 10.0, 0.8, 1.5))


def test_trades_are_measured_per_series(text):
    assert titled_rows(text, "Pips and distance units")[6:8] == [
        "economic | logistic one_lot | 2 | 0 | 1.0000 | 0.1000 | 0.1000",
        "economic | logistic account | 1 | 0 | 5.0000 | 0.5000 | 0.5000",
    ]
    quality = titled_rows(text, "Brier score and return at one lot")
    assert len(quality) == 6
    # Brier 0,06, 0,06, 0,6734 e 1,34; valore atteso 6,25 e 4,8
    assert quality[3] == (
        "economic | logistic | 4 | 0.53335 | 2 | 0.70000 | 0.7500 | 0.5000 | 0.1000 | 0.5000 | 0.1500 | 0.0000 | "
        "5.5250 | 1.7000 | 1.0000"
    )
    removed = titled_rows(text, "Retrospective exclusions, economic test")
    assert len(removed) == 48
    assert (
        removed[4] == "logistic one_lot | without best week (2026-03-01) | 2 | 2.0000 | 0 | 0 | 0.0000 | undefined | -"
    )
    assert len(titled_rows(text, "Drawdown of the whole series, economic test")) == 6


def test_splits_carry_the_coverage_of_the_economic_test_only(text):
    assert titled_rows(text, "Economic, mlp account, by side") == [
        "long | 1 | 1 | 0 | 5.0000 | 5.0000 | 10.00 | 1 | 0.50",
        "short | 0 | 0 | 0 | 0.0000 | undefined | 0.00 | 0 | 0.00",
    ]
    crossed = titled_rows(text, "Economic, mlp account, by 16 UTC and side")
    assert crossed[2] == "other hours, long | 1 | 1 | 0 | 5.0000 | 5.0000 | 10.00 | 1 | 0.50"
    assert titled_rows(text, "Validation, mlp one_lot, by side") == [
        "long | 2 | 2 | 0 | 10.0000 | 5.0000 | - | - | -",
        "short | 2 | 2 | 0 | -6.0000 | -3.0000 | - | - | -",
    ]
    assert titled_rows(text, "Economic, mlp one_lot, by month") == [
        "2026-03 | 2 | 2 | 0 | 2.0000 | 1.0000 | - | 1 | 0.50"
    ]
    assert len(titled_rows(text, "Validation, mlp one_lot, by week")) == 3
    hours = titled_rows(text, "Economic, mlp one_lot, by entry hour (UTC)")
    assert [row for row in hours if not row.split(" | ")[1] == "0"] == [
        "04 | 1 | 1 | 0 | -3.0000 | -3.0000 | - | 0 | 0.00",
        "10 | 1 | 1 | 0 | 5.0000 | 5.0000 | - | 1 | 0.50",
    ]


@pytest.mark.parametrize("name, failed", [("economic_stages", "S19"), ("economic_test_stages", "S25")])
def test_a_failed_stage_stops_before_writing(folder, monkeypatch, capsys, name, failed):
    monkeypatch.setattr(script, name, lambda p, expected: [stage(failed, ok=False)])
    assert_stopped(script, folder, capsys, f"{failed}: osservato {failed}")


@pytest.mark.parametrize(
    "table, column, message",
    [
        (0, "signal_ms", "economic mlp: previsioni e simulazioni hanno segnali diversi"),
        (1, "signal_ms", "economic mlp: previsioni e simulazioni hanno segnali diversi"),
        (1, "ev_long", "economic mlp account: valori attesi ricalcolati"),
        (1, "ev_short", "economic mlp account: valori attesi ricalcolati"),
    ],
)
def test_different_inputs_stop_before_writing(folder, monkeypatch, capsys, table, column, message):
    found = tables()
    found[table][column][-1] += 1  # l'ultima riga è della MLP nel test economico, a posizione libera
    monkeypatch.setattr(script, "build_tables", lambda p: found)
    assert_stopped(script, folder, capsys, message)


def test_wrong_split_sums_stop_before_writing(folder, monkeypatch, capsys):
    original = script.split_by_side

    def wrong(columns, uncovered):
        first, second = original(columns, uncovered)
        return [replace(first, entries=first.entries + 1), second]

    monkeypatch.setattr(script, "split_by_side", wrong)
    assert_stopped(script, folder, capsys, "validation logistic one_lot by side: ingressi")
