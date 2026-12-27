"""Divisioni dei trade, esclusioni a posteriori e misure per trade (issue #63). Tutti i valori sono sintetici."""

import math
from dataclasses import replace

import numpy as np
import pytest
from synth import ms

from forex_prediction.account import Decision
from forex_prediction.blocks import DAY_MS
from forex_prediction.outcomes import Outcome
from forex_prediction.trade import Choice
from forex_prediction.trade_concentration import (
    DistanceUnits,
    distance_units,
    exclusions,
    rows_where,
    selection_quality,
    split_by_checked_hour,
    split_by_hour,
    split_by_month,
    split_by_side,
    split_by_week,
    split_problems,
)

NAN = math.nan
HOUR = 3_600_000
BOUNDARIES = [ms("2026-02-01 00:00:00"), ms("2026-07-28 00:00:00")]  # la prima è una domenica
LONG, SHORT = Choice.LONG, Choice.SHORT


def series(*trades, simulation="account"):
    """Trade `(ingresso, direzione, pip)`, in euro il doppio dei pip; il primo segnale non entra."""
    entry = [ms(t) if isinstance(t, str) else t for t, _, _ in trades]
    pips = np.array([NAN, *(p for _, _, p in trades)])
    return {
        "simulation": np.full(len(pips), simulation),
        "decision": np.array([Decision.NO_CHOICE] + [Decision.ENTERED] * len(trades), dtype=np.int8),
        "signal_ms": np.array([BOUNDARIES[0], *(e - 1000 for e in entry)], dtype=np.int64),
        "entry_ms": np.array([-1, *entry], dtype=np.int64),
        "busy_until_ms": np.array([-1, *(e + 4 * HOUR for e in entry)], dtype=np.int64),
        "choice": np.array([Choice.NONE, *(c for _, c, _ in trades)], dtype=np.int8),
        "net_pips": pips,
        "net_eur": 2 * pips if simulation == "account" else np.full(len(pips), NAN),
    }


def test_rows_where_needs_every_value():
    table = {"family": np.array(["mlp", "mlp", "boosting"]), "simulation": np.array(["one_lot", "account", "account"])}
    table["net_pips"] = np.array([1.0, 2.0, 3.0])
    assert rows_where(table, simulation="account")["net_pips"].tolist() == [2.0, 3.0]
    found = rows_where(table, simulation="account", family="mlp")
    assert {name: values.tolist() for name, values in found.items()} == {
        "family": ["mlp"],
        "simulation": ["account"],
        "net_pips": [2.0],
    }


def filled(groups):
    return {g.label: g for g in groups if g.entries}


def test_groups_use_the_entry_time():
    columns = series(("2026-04-01 17:00:00", LONG, 3.0))
    columns["signal_ms"][1] = ms("2026-03-31 16:59:59")
    assert list(filled(split_by_hour(columns, None))) == ["17"]
    assert list(filled(split_by_month(columns, BOUNDARIES, None))) == ["2026-04"]


def test_week_changes_on_sunday_midnight():
    sunday = ms("2026-03-08 00:00:00")
    groups = split_by_week(series((sunday - 1, LONG, 1.0), (sunday, LONG, 2.0)), BOUNDARIES, None)
    assert {label: g.net_pips for label, g in filled(groups).items()} == {"2026-03-01": 1.0, "2026-03-08": 2.0}


def test_month_changes_on_the_first_midnight():
    first = ms("2026-04-01 00:00:00")
    groups = split_by_month(series((first - 1, LONG, 1.0), (first, LONG, 2.0)), BOUNDARIES, None)
    assert {label: g.net_pips for label, g in filled(groups).items()} == {"2026-03": 1.0, "2026-04": 2.0}


def test_a_period_ending_with_a_month_has_no_extra_group():
    boundaries = [ms("2024-08-15 00:00:00"), ms("2024-10-01 00:00:00"), ms("2024-11-01 00:00:00")]
    groups = split_by_month(series((boundaries[0], LONG, 1.0)), boundaries, [(boundaries[0], boundaries[0] + HOUR)])
    assert [(g.label, g.entries, g.uncovered) for g in groups] == [
        ("2024-08", 1, 1),
        ("2024-09", 0, 0),
        ("2024-10", 0, 0),
    ]


def test_an_entry_outside_the_period_is_an_error():
    with pytest.raises(ValueError, match="fuori"):
        split_by_month(series((BOUNDARIES[1], LONG, 1.0)), BOUNDARIES, None)


def every_split(columns, uncovered=None):
    return [
        split_by_month(columns, BOUNDARIES, uncovered),
        split_by_week(columns, BOUNDARIES, uncovered),
        split_by_hour(columns, uncovered),
        split_by_side(columns, uncovered),
        split_by_checked_hour(columns, uncovered),
    ]


def test_empty_groups_stay():
    splits = every_split(series(("2026-03-04 10:00:00", SHORT, 5.0)))
    assert [len(groups) for groups in splits] == [6, 26, 24, 2, 4]
    assert [g.label for g in splits[0]] == [f"2026-0{m}" for m in range(2, 8)]
    assert [g.label for g in splits[2]] == [f"{h:02d}" for h in range(24)]
    assert [g.label for g in splits[3]] == ["long", "short"]
    for groups in splits:
        assert [(g.net_pips, g.mean_net_pips, g.net_eur) for g in groups if g.entries] == [(5.0, 5.0, 10.0)]
        for g in (g for g in groups if not g.entries):
            assert (g.known, g.unknown, g.net_pips, g.net_eur) == (0, 0, 0.0, 0.0)
            assert math.isnan(g.mean_net_pips)


def test_checked_hour_is_crossed_with_the_side():
    columns = series(
        ("2026-03-04 16:00:00", LONG, 1.0),
        ("2026-03-05 16:59:59", SHORT, 2.0),
        ("2026-03-06 15:59:59", LONG, 4.0),
        ("2026-03-06 17:00:00", SHORT, 8.0),
        ("2026-03-07 17:00:00", SHORT, 16.0),
    )
    assert [(g.label, g.entries, g.net_pips) for g in split_by_checked_hour(columns, None)] == [
        ("16 UTC, long", 1, 1.0),
        ("16 UTC, short", 1, 2.0),
        ("other hours, long", 1, 4.0),
        ("other hours, short", 2, 24.0),
    ]


def test_a_fixed_lot_has_no_euros():
    trades = (("2026-03-04 10:00:00", SHORT, 5.0), ("2026-03-05 10:00:00", LONG, NAN))
    assert [g.net_eur for g in split_by_side(series(*trades, simulation="one_lot"), None)] == [None, None]


def test_unknown_stays_in_its_group():
    columns = series(
        ("2026-03-04 10:00:00", LONG, 4.0), ("2026-03-05 10:00:00", LONG, NAN), ("2026-04-01 11:00:00", SHORT, -1.0)
    )
    for groups in every_split(columns):
        found = list(filled(groups).values())
        assert sorted(g.unknown for g in found) == [0, 1]
        for g in found:
            if g.unknown:
                assert (g.entries, g.known, g.mean_net_pips) == (2, 1, 4.0)
                assert math.isnan(g.net_pips) and math.isnan(g.net_eur)
            else:
                assert (g.known, g.net_pips, g.net_eur) == (1, -1.0, -2.0)


def coverage(groups):
    return {g.label: (g.uncovered, g.uncovered_hours) for g in groups if g.uncovered}


def test_uncovered_stretch_is_split_between_months():
    # la fine del 31 marzo cade dentro una settimana: il tratto resta in una sola
    stretch = [(ms("2026-03-31 22:00:00"), ms("2026-04-01 03:00:00"))]
    columns = series(("2026-03-31 21:00:00", LONG, 1.0))
    months = split_by_month(columns, BOUNDARIES, stretch)
    assert coverage(months) == {"2026-03": (1, 2.0), "2026-04": (1, 3.0)}
    assert [g.uncovered for g in months] == [0, 1, 1, 0, 0, 0]
    assert coverage(split_by_week(columns, BOUNDARIES, stretch)) == {"2026-03-29": (1, 5.0)}


def test_a_stretch_ending_at_midnight_stays_in_its_month():
    stretch = [(ms("2026-03-31 22:00:00"), ms("2026-04-01 00:00:00"))]
    groups = split_by_month(series(("2026-03-31 21:00:00", LONG, 1.0)), BOUNDARIES, stretch)
    assert coverage(groups) == {"2026-03": (1, 2.0)}


def test_uncovered_stretch_follows_its_position():
    columns = series(("2026-03-04 10:00:00", LONG, 1.0), ("2026-03-04 16:00:00", SHORT, 1.0))
    morning = (ms("2026-03-04 11:00:00"), ms("2026-03-04 12:00:00"))
    evening = (ms("2026-03-04 16:00:00"), ms("2026-03-04 18:00:00"))  # comincia con l'ingresso
    both = [morning, evening]
    assert coverage(split_by_hour(columns, both)) == {"10": (1, 1.0), "16": (1, 2.0)}
    assert coverage(split_by_side(columns, both)) == {"long": (1, 1.0), "short": (1, 2.0)}
    assert {(g.uncovered, g.uncovered_hours) for g in split_by_hour(columns, [])} == {(0, 0.0)}
    for groups in every_split(columns):
        assert {(g.uncovered, g.uncovered_hours) for g in groups} == {(None, None)}


@pytest.mark.parametrize("start", ["2026-03-04 09:00:00", "2026-03-04 15:00:00"])
def test_a_stretch_without_a_position_is_an_error(start):
    columns = series(("2026-03-04 10:00:00", LONG, 1.0), ("2026-03-04 16:00:00", SHORT, 1.0))
    with pytest.raises(ValueError, match="senza posizione"):
        split_by_hour(columns, [(ms(start), ms("2026-03-04 17:00:00"))])


@pytest.mark.parametrize("last", [0.2, NAN])
def test_split_problems_detect_each_total(last):
    # anche con un ignoto in un altro gruppo l'errore si vede
    columns = series(("2026-03-04 10:00:00", LONG, 0.1), ("2026-04-01 11:00:00", SHORT, last))
    fields = {
        "entries": "ingressi",
        "known": "conosciuti",
        "unknown": "ignoti",
        "known_pips": "pip",
        "known_eur": "euro",
    }
    first, *others = split_by_month(columns, BOUNDARIES, None)
    assert split_problems([first, *others], columns) == []
    for field, name in fields.items():
        problems = split_problems([replace(first, **{field: getattr(first, field) + 1}), *others], columns)
        assert len(problems) == 1 and name in problems[0]


def test_split_problems_reject_known_pips_without_euros():
    columns = series(("2026-03-04 10:00:00", LONG, 0.1))
    columns["net_eur"][1] = NAN
    assert split_problems(split_by_month(columns, BOUNDARIES, None), columns) == [
        "euro: nan nei gruppi, nan nella serie"
    ]


@pytest.mark.parametrize("simulation", ["one_lot", "account"])
def test_split_problems_accept_unknown_and_empty_series(simulation):
    for trades in ([], [("2026-03-04 10:00:00", LONG, NAN), ("2026-04-01 11:00:00", SHORT, 0.2)]):
        columns = series(*trades, simulation=simulation)
        for groups in every_split(columns):
            assert split_problems(groups, columns) == []


def test_split_problems_accept_rounding():
    # per ora la somma va in un altro ordine: 0,3 + 0,2 + 0,1 non è 0,1 + 0,2 + 0,3 in virgola mobile
    hours = (("2026-03-04 11:00:00", 0.1), ("2026-03-05 10:00:00", 0.2), ("2026-03-06 09:00:00", 0.3))
    columns = series(*((at, LONG, pips) for at, pips in hours))
    assert split_problems(split_by_hour(columns, None), columns) == []


def rows(found):
    return [
        (e.label, e.removed_entries, e.removed_pips, e.entries, e.unknown, e.net_pips, e.mean_net_pips, e.net_eur)
        for e in found
    ]


def test_exclusions_keep_the_other_trades():
    columns = series(
        ("2026-03-04 10:00:00", LONG, 8.0),
        ("2026-03-05 16:59:59", SHORT, -2.0),
        ("2026-04-06 16:00:00", SHORT, -10.0),
        ("2026-04-20 09:00:00", LONG, 1.0),
        ("2026-04-21 09:00:00", LONG, NAN),
        ("2026-05-05 09:00:00", LONG, 1.0),
    )
    assert rows(exclusions(columns, BOUNDARIES)) == [
        ("without 16 UTC", 2, -12.0, 4, 1, 10.0, 10 / 3, 20.0),
        ("only 16 UTC", 4, 10.0, 2, 0, -12.0, -6.0, -24.0),
        ("without March", 2, 6.0, 4, 1, -8.0, -8 / 3, -16.0),
        ("without March and April", 5, -3.0, 1, 0, 1.0, 1.0, 2.0),
        ("without best week (2026-03-01)", 2, 6.0, 4, 1, -8.0, -8 / 3, -16.0),
        ("without worst week (2026-04-05)", 1, -10.0, 5, 1, 8.0, 2.0, 16.0),
        ("without best month (2026-03)", 2, 6.0, 4, 1, -8.0, -8 / 3, -16.0),
        ("without worst month (2026-04)", 3, -9.0, 3, 0, 7.0, 7 / 3, 14.0),
    ]


def test_a_fixed_lot_has_no_euros_after_an_exclusion():
    columns = series(("2026-03-04 10:00:00", LONG, 8.0), simulation="one_lot")
    assert [e.net_eur for e in exclusions(columns, BOUNDARIES)] == [None] * 8


def test_empty_periods_are_neither_best_nor_worst():
    # una sola settimana in perdita: è la migliore e la peggiore, non quelle vuote a zero
    found = exclusions(series(("2026-03-04 10:00:00", LONG, -8.0)), BOUNDARIES)[4:]
    assert [(e.label, e.removed_entries) for e in found] == [
        ("without best week (2026-03-01)", 1),
        ("without worst week (2026-03-01)", 1),
        ("without best month (2026-03)", 1),
        ("without worst month (2026-03)", 1),
    ]


def test_tied_periods_take_the_first():
    start = BOUNDARIES[0] + HOUR
    trades = [(start + k * 35 * DAY_MS, LONG, pips) for k, pips in enumerate((2.0, 2.0, -2.0, -2.0))]
    labels = [e.label for e in exclusions(series(*trades), BOUNDARIES)[4:]]
    assert labels == [
        "without best week (2026-02-01)",
        "without worst week (2026-04-12)",
        "without best month (2026-02)",
        "without worst month (2026-04)",
    ]


@pytest.mark.parametrize("trades, unknown", [([], 0), ([("2026-02-03 10:00:00", LONG, NAN)], 1)])
def test_exclusions_without_known_trades(trades, unknown):
    found = exclusions(series(*trades), BOUNDARIES)[4:]
    assert [e.label for e in found] == [
        f"without {which} {period} (none)" for period in ("week", "month") for which in ("best", "worst")
    ]
    for e in found:
        assert (e.removed_entries, e.removed_pips, e.entries, e.unknown, e.net_pips) == (0, 0.0, unknown, unknown, 0.0)
        assert math.isnan(e.mean_net_pips)


def test_mean_ratio_differs_from_ratio_of_means():
    found = distance_units(np.array([10.0, -10.0, NAN]), np.array([10.0, 40.0, 5.0]))
    assert found == DistanceUnits(2, 1, 0.0, 0.375, 0.0)  # (1 − 0,25) / 2


def test_ratio_of_means_uses_the_known_trades():
    found = distance_units(np.array([30.0, -10.0, NAN]), np.array([10.0, 40.0, 5.0]))
    assert (found.mean_net_pips, found.mean_ratio, found.ratio_of_means) == pytest.approx((10.0, 1.375, 0.4))


def test_distance_units_without_known_trades_are_undefined():
    found = distance_units(np.array([NAN]), np.array([5.0]))
    assert (found.known, found.excluded) == (0, 1)
    assert all(map(math.isnan, (found.mean_net_pips, found.mean_ratio, found.ratio_of_means)))


@pytest.mark.parametrize("distance", [0.0, -1.0, NAN, math.inf])
def test_distance_must_be_positive(distance):
    with pytest.raises(ValueError, match="distanza"):
        distance_units(np.array([1.0, 2.0]), np.array([10.0, distance]))


def quality_case(probabilities, outcomes, choices, net, known=True):
    """Un segnale per riga; `NONE` non entra. Valore atteso 1 per il long e 2 per lo short, lordo = netto + 1."""
    choices, net = np.array(choices, dtype=np.int8), np.array(net, dtype=float)
    entered = choices != Choice.NONE
    columns = {
        "decision": np.where(entered, Decision.ENTERED, Decision.NO_CHOICE).astype(np.int8),
        "choice": choices,
        "ev_long": np.where(entered, np.where(choices == LONG, 1.0, -2.0), -3.0),
        "ev_short": np.where(entered, np.where(choices == LONG, -1.0, 2.0), -3.0),
        "gross_pips": net + 1,
        "net_pips": net,
    }
    return columns, np.array(probabilities), np.array(outcomes)


def sharp_case():
    p = [[0.9, 0.05, 0.05]] * 3 + [[0.4, 0.3, 0.3]]
    outcomes = [Outcome.UPPER] * 3 + [Outcome.LOWER]
    return quality_case(p, outcomes, [Choice.NONE] * 3 + [LONG], [NAN] * 3 + [-10.0])


def rough_case():
    p = [[0.05, 0.9, 0.05]] * 3 + [[0.3, 0.4, 0.3]]
    outcomes = [Outcome.UPPER] * 3 + [Outcome.LOWER]
    return quality_case(p, outcomes, [Choice.NONE] * 3 + [SHORT], [NAN] * 3 + [10.0])


def test_better_brier_can_come_with_a_worse_return():
    # `sharp` prevede bene i segnali che non prende e sbaglia l'unico ingresso; `rough` il contrario
    sharp, rough = selection_quality(*sharp_case()), selection_quality(*rough_case())
    assert sharp.brier < rough.brier
    assert sharp.net_pips < 0 < rough.net_pips


def test_side_decides_the_favourable_outcome():
    p = [[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.1, 0.8]]
    outcomes = [Outcome.UPPER, Outcome.UPPER, Outcome.EXPIRY]
    found = selection_quality(*quality_case(p, outcomes, [LONG, SHORT, Choice.NONE], [4.0, -6.0, NAN]))
    assert (found.signals, found.entries) == (3, 2)
    assert found.predicted == pytest.approx((0.55, 0.25, 0.2))
    assert found.observed == (0.5, 0.5, 0.0)  # il long prende la soglia a favore, lo short la contraria
    assert found.entered_brier == pytest.approx((0.26 + 0.98) / 2)
    assert found.brier == pytest.approx((0.26 + 0.98 + 0.06) / 3)
    assert (found.expected_pips, found.gross_pips, found.net_pips) == (1.5, 0.0, -1.0)


def test_an_expired_short_is_neither_favourable_nor_adverse():
    found = selection_quality(*quality_case([[0.2, 0.5, 0.3]], [Outcome.EXPIRY], [SHORT], [1.0]))
    assert found.observed == (0.0, 0.0, 1.0)


def test_indeterminate_outcomes_and_unknown_results_stay_out_of_means():
    p = [[0.6, 0.3, 0.1], [0.0, 0.0, 1.0]]
    found = selection_quality(*quality_case(p, [Outcome.UPPER, Outcome.INDETERMINATE], [LONG, SHORT], [4.0, NAN]))
    assert (found.signals, found.entries) == (2, 2)
    assert found.brier == found.entered_brier == pytest.approx(0.26)
    assert found.predicted == pytest.approx((0.6, 0.3, 0.1)) and found.observed == (1.0, 0.0, 0.0)
    assert (found.expected_pips, found.gross_pips, found.net_pips) == (1.5, 5.0, 4.0)


def test_quality_without_entries_is_undefined():
    found = selection_quality(*quality_case([[0.6, 0.3, 0.1]], [Outcome.UPPER], [Choice.NONE], [NAN]))
    assert found.entries == 0 and found.brier == pytest.approx(0.26)
    undefined = (found.entered_brier, *found.predicted, *found.observed, found.expected_pips, found.net_pips)
    assert all(map(math.isnan, undefined))
