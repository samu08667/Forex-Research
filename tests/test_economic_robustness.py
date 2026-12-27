"""Calcoli della robustezza economica (issue #62). Tutti i valori sono sintetici e controllati a mano."""

import math

import numpy as np
import pytest
from synth import economic_trades, ms, pip_interval

from forex_prediction.account import Decision
from forex_prediction.brier import ECONOMIC_BOUNDARIES
from forex_prediction.economic_robustness import (
    EntryGroup,
    entry_groups,
    series_robustness,
    volume_effect,
    weekly_columns,
    without_best,
)
from forex_prediction.economic_test import (
    CANNOT_SUPPORT,
    INCOMPLETE_COMPARISON,
    INSUFFICIENT_EVIDENCE,
    NOT_SATISFIED,
    SATISFIED,
    TrimmedTotal,
    trimmed_total,
)

NAN = math.nan
WEEK_1 = ms("2026-02-02 10:00:00")
WEEK_2 = ms("2026-02-09 10:00:00")  # settimana successiva, nello stesso blocco di due settimane
SIGNALS = [WEEK_1, WEEK_1 + 1, WEEK_1 + 2, WEEK_1 + 3]


def signal_columns(one_lot=(2.0, -3.0, None, None), account=(1.9, None, 4.0, None), euros=(1.0, None, 2.0, None)):
    """Le righe di `trade_columns` di una famiglia su quattro segnali; `None` è un segnale senza ingresso."""
    pips, eur = [*one_lot, *account], [*[None] * 4, *euros]
    return {
        "simulation": np.repeat(["one_lot", "account"], 4),
        "signal_ms": np.array(SIGNALS * 2),
        "decision": np.array([Decision.RISK if value is None else Decision.ENTERED for value in pips]),
        "net_pips": np.array([NAN if value is None else value for value in pips]),
        "net_eur": np.array([NAN if value is None else value for value in eur]),
    }


@pytest.mark.parametrize(
    "pips, removed, residual",
    [
        ([], 0, 0.0),
        ([NAN, NAN], 0, 0.0),
        ([5.0], 1, 0.0),
        ([3.0, 3.0, -1.0], 1, 2.0),  # pari merito: se ne toglie uno solo
        ([4.0, 1.0, -1.0], 1, 0.0),
        ([NAN, 10.0, -2.0], 1, -2.0),
    ],
)
def test_without_best_removes_one_known_trade(pips, removed, residual):
    assert without_best(np.array(pips, dtype=float)) == (removed, residual)


def test_tied_trades_at_the_five_percent_cut_do_not_depend_on_order():
    pips = np.array([4.0] * 3 + [0.0] * 18)  # 21 conosciuti: se ne tolgono 2 dei 3 pari
    assert trimmed_total(pips) == trimmed_total(pips[::-1]) == TrimmedTotal(21, 2, 4.0, SATISFIED)


def test_series_with_an_unknown_keeps_it_out_of_the_residuals():
    found = series_robustness(economic_trades([WEEK_1, WEEK_2, WEEK_2 + 1], [10.0, -2.0, NAN]), (pip_interval(0.1),))
    assert (found.counts.entries, found.counts.known, found.counts.unknown) == (3, 2, 1)
    assert math.isnan(found.counts.total_net_pips)
    assert found.counts.mean_net_pips == 4.0
    assert (found.best_removed, found.best_residual) == (1, -2.0)
    assert found.trimmed == TrimmedTotal(2, 1, -2.0, NOT_SATISFIED)
    assert found.active_weeks == 2
    assert found.lower_bound == SATISFIED
    assert found.intervals == (pip_interval(0.1),)


@pytest.mark.parametrize("pips, total", [([], 0.0), ([NAN, NAN], NAN)])
def test_series_without_known_outcomes(pips, total):
    found = series_robustness(economic_trades([WEEK_1, WEEK_2][: len(pips)], pips), (pip_interval(0.1),))
    assert found.counts.total_net_pips == pytest.approx(total, nan_ok=True)
    assert math.isnan(found.counts.mean_net_pips)
    assert (found.active_weeks, found.lower_bound) == (0, INSUFFICIENT_EVIDENCE)
    assert (found.best_removed, found.best_residual) == (0, 0.0)
    assert found.trimmed == TrimmedTotal(0, 0, 0.0, CANNOT_SUPPORT)


@pytest.mark.parametrize("weeks, reading", [(1, SATISFIED), (2, INSUFFICIENT_EVIDENCE)])
def test_series_reads_the_duration_from_the_intervals(weeks, reading):
    trades = economic_trades([WEEK_1, WEEK_2], [1.0, 1.0])
    found = series_robustness(trades, (pip_interval(0.1, weeks),))
    assert (found.lower_bound, found.active_weeks) == (reading, 2)  # le settimane non dipendono dalla durata


def test_series_with_two_durations_counts_the_blocks_of_the_longest():
    trades = economic_trades([WEEK_1, WEEK_2], [1.0, 1.0])
    found = series_robustness(trades, (pip_interval(0.1, 1), pip_interval(0.1, 2)))
    assert found.lower_bound == INSUFFICIENT_EVIDENCE


@pytest.mark.parametrize("entries, reading", [([WEEK_1, WEEK_2], INCOMPLETE_COMPARISON), ([], INSUFFICIENT_EVIDENCE)])
def test_series_without_intervals_is_an_incomplete_comparison(entries, reading):
    assert series_robustness(economic_trades(entries, [1.0] * len(entries)), ()).lower_bound == reading


def test_series_removes_five_percent_rounded_up():
    # 21 conosciuti: il miglior 5% sono 2 trade, uno in più del solo migliore
    pips = [4.0] * 3 + [0.0] * 18
    found = series_robustness(economic_trades([WEEK_1 + k for k in range(21)], pips), (pip_interval(0.1),))
    assert (found.best_removed, found.best_residual) == (1, 8.0)
    assert found.trimmed == TrimmedTotal(21, 2, 4.0, SATISFIED)


def test_zero_residual_is_not_satisfied():
    found = series_robustness(economic_trades([WEEK_1, WEEK_2], [5.0, 0.0]), (pip_interval(0.1),))
    assert (found.trimmed.residual_total, found.trimmed.reading) == (0.0, NOT_SATISFIED)


def test_entry_groups_split_pips_and_euros():
    assert entry_groups(signal_columns()) == {
        "both": EntryGroup(1, 0, 2.0, 1.9, 1.0),
        "one_lot_only": EntryGroup(1, 0, -3.0, None, None),
        "account_only": EntryGroup(1, 0, None, 4.0, 2.0),
    }


def test_entry_group_with_an_unknown_has_no_total():
    found = entry_groups(signal_columns(one_lot=(2.0, NAN, None, None)))["one_lot_only"]
    assert (found.entries, found.unknown, found.account_pips, found.account_eur) == (1, 1, None, None)
    assert math.isnan(found.one_lot_pips)


def test_entry_group_counts_a_signal_once_when_both_outcomes_are_unknown():
    found = entry_groups(signal_columns(one_lot=(NAN, -3.0, None, None), account=(NAN, None, 4.0, None)))["both"]
    assert (found.entries, found.unknown) == (1, 1)


def test_entry_group_counts_an_unknown_of_the_account_alone():
    found = entry_groups(signal_columns(account=(NAN, None, 4.0, None)))["both"]
    assert (found.unknown, found.one_lot_pips) == (1, 2.0)
    assert math.isnan(found.account_pips)


def test_entry_groups_reject_different_signals():
    columns = signal_columns()
    columns["signal_ms"][-1] += 1
    with pytest.raises(ValueError, match="segnali diversi"):
        entry_groups(columns)


def test_volume_effect_can_turn_a_loss_at_mean_volume_into_break_even():
    found = volume_effect(np.array([10, 5]), np.array([10.0, -10.0]))
    assert (found.known, found.eur) == (2, 0.0)
    assert [found.mean_lots, found.eur_at_mean_volume, found.volume_effect] == pytest.approx([0.075, -7.5, 7.5])


def test_volume_effect_ignores_unknowns():
    found = volume_effect(np.array([10, 90, 5]), np.array([10.0, NAN, -10.0]))
    assert found == volume_effect(np.array([10, 5]), np.array([10.0, -10.0]))


def test_volume_effect_without_trades():
    found = volume_effect(np.array([], dtype=np.int64), np.array([]))
    assert math.isnan(found.mean_lots)
    assert (found.known, found.eur, found.eur_at_mean_volume, found.volume_effect) == (0, 0.0, 0.0, 0.0)


def test_weekly_columns_keep_empty_and_partial_weeks():
    trades = economic_trades([WEEK_1, WEEK_2, WEEK_2 + 1], [1.0, 2.0, NAN])
    found = weekly_columns({"mlp one_lot": trades, "mlp account": economic_trades([], [])})
    assert list(found) == ["series", "week_start_ms", "week_end_ms", "entries", "known", "unknown", "net_pips"]
    assert found["series"].tolist() == ["mlp one_lot"] * 26 + ["mlp account"] * 26
    empty = [0] * 24 + [0] * 26
    assert found["entries"].tolist() == [1, 2, *empty]
    assert found["known"].tolist() == [1, 1, *empty]
    assert found["unknown"].tolist() == [0, 1, *empty]
    assert found["net_pips"].tolist() == [1.0, 2.0, *empty]
    # il 1° febbraio 2026 è una domenica: la seconda settimana comincia l'8, l'ultima è parziale
    assert found["week_start_ms"][:2].tolist() == [ECONOMIC_BOUNDARIES[0], ms("2026-02-08 00:00:00")]
    assert found["week_end_ms"][0] == ms("2026-02-08 00:00:00")
    assert found["week_end_ms"][25] == found["week_end_ms"][51] == ECONOMIC_BOUNDARIES[1]
