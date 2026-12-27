"""Pip netti nei blocchi dell'ingresso.

Valori sintetici: il trimestre di prova inizia di giovedì 1 agosto 2024, quindi il primo tratto settimanale
(1-3 agosto) è parziale; i blocchi a una settimana iniziano il 1, 4, 11, 18, 25 agosto e così via (14 in tutto).
"""

import math
import warnings

import numpy as np
import pytest
from synth import ms

from forex_prediction import blocks
from forex_prediction.blocks import (
    N_SHUFFLES,
    BlockInterval,
    CheckOutcome,
    DependenceCheck,
    DurationChoice,
    assign_blocks,
    block_interval,
    block_layout,
    dependence_check,
)
from forex_prediction.pip_blocks import (
    PipBlocks,
    known_series,
    pip_blocks,
    pip_blocks_table,
    pip_contributions,
    total_weeks,
    weeks_with_known,
)
from forex_prediction.validation_simulations import ExecutedTrades

Q3 = [ms("2024-08-01 00:00:00"), ms("2024-11-01 00:00:00")]
LAYOUT = block_layout(Q3, 1)


def trades(entries: list[str], pips: list[float]) -> ExecutedTrades:
    return ExecutedTrades(np.array([ms(t) for t in entries], dtype=np.int64), np.array(pips, dtype=np.float64))


def test_trade_goes_to_the_block_of_its_entry_not_of_its_signal():
    # Ingresso alla domenica 00:00 UTC esatta: blocco della nuova settimana (4 agosto, indice 1). Il segnale è
    # di sabato sera, nel blocco precedente (indice 0): assegnando sul segnale i contributi si scambierebbero.
    t = trades(["2024-08-04 00:00:00.000", "2024-08-11 12:00:00.000"], [5.0, 1.0])
    assert pip_contributions(t, LAYOUT)[:3].tolist() == [0.0, 2.0, -2.0]
    # Un istante appena prima della domenica resta nel blocco precedente.
    before = trades(["2024-08-03 23:59:59.999", "2024-08-11 12:00:00.000"], [5.0, 1.0])
    assert pip_contributions(before, LAYOUT)[:3].tolist() == [2.0, 0.0, -2.0]


def test_unknown_results_stay_out_of_the_block_values():
    # Il nan non entra né nella media (4, 1, 1: media 2) né nei blocchi.
    t = trades(
        ["2024-08-12 00:00:00", "2024-08-13 00:00:00", "2024-08-19 00:00:00", "2024-08-20 00:00:00"],
        [4.0, np.nan, 1.0, 1.0],
    )
    got = pip_contributions(t, LAYOUT)
    assert not np.isnan(got).any()
    assert got[2:4].tolist() == [2.0, -2.0]
    entry_ms, pips = known_series(t)
    assert (entry_ms.tolist(), pips.tolist()) == (
        [ms("2024-08-12 00:00:00"), ms("2024-08-19 00:00:00"), ms("2024-08-20 00:00:00")],
        [4.0, 1.0, 1.0],
    )


def test_each_known_result_weighs_the_same():
    # Pip [3, 1 | 2] in due blocchi, media 2: i due blocchi pesano per quanti trade hanno, non uno per blocco.
    a = trades(["2024-08-12 00:00:00", "2024-08-13 00:00:00", "2024-08-19 00:00:00"], [3.0, 1.0, 2.0])
    assert pip_contributions(a, LAYOUT)[2:4].tolist() == [0.0, 0.0]
    # Pip [4 | 1, 1]: media 2, contributi [2, -2].
    b = trades(["2024-08-12 00:00:00", "2024-08-19 00:00:00", "2024-08-20 00:00:00"], [4.0, 1.0, 1.0])
    assert pip_contributions(b, LAYOUT)[2:4].tolist() == [2.0, -2.0]


def test_partial_and_empty_weeks_keep_their_place():
    # Pip [5 | 1], media 3: il blocco parziale (1-3 agosto, indice 0) vale +2, l'indice 3 (18 agosto) -2; le
    # settimane senza trade (indici 1 e 2, e le altre) valgono 0 e restano nel vettore di 14 posti.
    t = trades(["2024-08-02 10:00:00", "2024-08-20 10:00:00"], [5.0, 1.0])
    got = pip_contributions(t, LAYOUT)
    assert len(got) == 14
    assert got.tolist() == [2.0, 0.0, 0.0, -2.0] + [0.0] * 10


def test_no_known_result_gives_a_zero_vector():
    t = trades(["2024-08-12 00:00:00"], [np.nan])
    assert pip_contributions(t, LAYOUT).tolist() == [0.0] * 14


def test_weeks_with_known_and_total_weeks():
    # Tre blocchi hanno un trade; il quarto ha solo un risultato sconosciuto e non conta.
    t = trades(
        ["2024-08-02 00:00:00", "2024-08-03 00:00:00", "2024-08-12 00:00:00", "2024-08-20 00:00:00"],
        [1.0, 2.0, 3.0, np.nan],
    )
    assert weeks_with_known(t, Q3) == 2
    assert total_weeks(Q3) == 14
    # Due trimestri: il secondo inizia venerdì 1 novembre (tratto parziale fino a sabato) e finisce il 2025-02-01.
    two = [*Q3, ms("2025-02-01 00:00:00")]
    assert total_weeks(two) == 14 + 14


def test_entry_outside_the_quarters_is_rejected():
    with pytest.raises(ValueError, match="fuori dai trimestri"):
        pip_contributions(trades(["2024-07-31 23:59:59"], [1.0]), LAYOUT)


# --- durata comune e intervalli delle sei serie ---

FAMILIES = ("logistic", "boosting", "mlp")
SIX = [f"{family} {simulation}" for family in FAMILIES for simulation in ("one_lot", "account")]


def random_trades(seed: int, n: int = 40, unknown: int = 0, end: int = Q3[1]) -> ExecutedTrades:
    """Trade sintetici da inizio Q3 a `end`: istanti casuali, pip normali e `unknown` risultati sconosciuti."""
    rng = np.random.default_rng(seed)
    entry = rng.integers(Q3[0], end, size=n).astype(np.int64)
    pips = rng.normal(2.0, 8.0, size=n)
    pips[:unknown] = np.nan
    return ExecutedTrades(entry, pips)


def six_series() -> dict[str, ExecutedTrades]:
    return {name: random_trades(seed) for seed, name in enumerate(SIX)}


def contributions_of(series: dict[str, ExecutedTrades], weeks: int) -> dict[str, np.ndarray]:
    layout = block_layout(Q3, weeks)
    return {name: pip_contributions(t, layout) for name, t in series.items()}


def test_six_series_share_one_dependence_check():
    series = six_series()
    result = pip_blocks(series, Q3, n_shuffles=50, n_resamples=50)
    layout = block_layout(Q3, 1)
    assert result.duration.checks[0] == dependence_check(contributions_of(series, 1), layout, 50)
    one = {"logistic one_lot": contributions_of(series, 1)["logistic one_lot"]}
    assert result.duration.checks[0] != dependence_check(one, layout, 50)


def indeterminate_check(contributions, layout, n_shuffles=N_SHUFFLES, seed=42):
    return DependenceCheck(layout.weeks, float("nan"), (), 0, float("nan"), CheckOutcome.INDETERMINATE)


def test_one_interval_per_series_and_duration_in_play(monkeypatch):
    # Verifica finta indeterminata a una settimana: restano in gioco 1 e 2 settimane, due intervalli per serie.
    monkeypatch.setattr(blocks, "dependence_check", indeterminate_check)
    series = six_series()
    result = pip_blocks(series, Q3, n_shuffles=50, n_resamples=50)
    assert result.duration.durations == (1, 2)
    assert list(result.intervals) == SIX
    assert all([i.weeks for i in intervals] == [1, 2] for intervals in result.intervals.values())
    # ogni intervallo viene dalla media e dai blocchi di quella serie, alla durata propria
    for name, trades_ in series.items():
        for interval in result.intervals[name]:
            layout = block_layout(Q3, interval.weeks)
            entry_ms, pips = known_series(trades_)
            expected = block_interval(pips, assign_blocks(layout, entry_ms), layout, 50)
            assert interval == expected
    assert result.known == {name: 40 for name in SIX}
    assert result.weeks_with_known == {name: weeks_with_known(t, Q3) for name, t in series.items()}
    assert result.total_weeks == 14


def test_interval_counts_the_undefined_draws():
    # Un solo trade conosciuto, nel blocco 2 (12 agosto): la media di ogni estrazione che lo contiene vale i
    # suoi pip; le estrazioni senza quel blocco sono indefinite. Il conteggio si ricostruisce con un
    # generatore nuovo, seme 42, come in test_interval_follows_one_pooled_generator_seeded_42.
    only = trades(["2024-08-12 00:00:00"], [7.5])
    result = pip_blocks({"logistic one_lot": only}, Q3, n_shuffles=20, n_resamples=200)
    rng = np.random.default_rng(42)
    missing = sum(2 not in rng.integers(0, 14, size=14) for _ in range(200))
    one_week = result.intervals["logistic one_lot"][0]
    assert 0 < missing < 200
    assert (one_week.weeks, one_week.undefined) == (1, missing)
    assert (one_week.mean, one_week.lower, one_week.upper) == (7.5, 7.5, 7.5)


def test_series_without_known_results_is_undefined_but_kept():
    series = {"logistic one_lot": random_trades(1), "logistic account": random_trades(2, n=5, unknown=5)}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nessun RuntimeWarning di numpy (media di un vettore vuoto)
        result = pip_blocks(series, Q3, n_shuffles=50, n_resamples=50)
    assert "logistic account" in result.duration.checks[0].undefined_series
    assert result.known["logistic account"] == 0
    assert result.weeks_with_known["logistic account"] == 0
    interval = result.intervals["logistic account"][0]
    assert math.isnan(interval.lower) and math.isnan(interval.upper) and math.isnan(interval.mean)
    assert interval.undefined == 50
    assert not math.isnan(result.intervals["logistic one_lot"][0].lower)


def test_stratified_variant_changes_only_the_intervals():
    # Due trimestri: con uno solo, le due estrazioni coinciderebbero.
    two = [*Q3, ms("2025-02-01 00:00:00")]
    series = {name: random_trades(seed, n=60, end=two[-1]) for seed, name in enumerate(SIX)}
    pooled = pip_blocks(series, two, n_shuffles=50, n_resamples=50)
    strat = pip_blocks(series, two, n_shuffles=50, n_resamples=50, stratified=True)
    assert strat.duration == pooled.duration and strat.intervals != pooled.intervals
    for name, trades_ in series.items():
        for interval in strat.intervals[name]:
            layout = block_layout(two, interval.weeks)
            entry_ms, pips = known_series(trades_)
            by_hand = block_interval(pips, assign_blocks(layout, entry_ms), layout, 50, stratified=True)
            assert interval == by_hand


def test_table_reports_indeterminate_checks_and_residual_dependence():
    undefined_check = DependenceCheck(
        1, float("nan"), ("logistic account",), 0, float("nan"), CheckOutcome.INDETERMINATE
    )
    interval = BlockInterval(1, 1.23456, -0.98765, 2.5, 7)

    def table(duration: DurationChoice) -> str:
        result = PipBlocks(
            duration, {"logistic one_lot": (interval,)}, {"logistic one_lot": 40}, {"logistic one_lot": 12}, 14
        )
        return pip_blocks_table(result)

    both = table(DurationChoice((undefined_check,), (1, 2), True))
    assert "controllo indeterminato" in both and "dipendenza persistente a 4 settimane" in both
    assert "| logistic one_lot | 1 | 40 | 12 | 14 | 1.2346 | -0.9877 | 2.5000 | 7 |" in both
    assert "| 1 | nan | nan | 0 | logistic account | indeterminato |" in both
    clean = DependenceCheck(1, 0.2, (), 50, 0.4, CheckOutcome.INDEPENDENT)
    quiet = table(DurationChoice((clean,), (1,), False))
    assert "controllo indeterminato" not in quiet and "dipendenza persistente" not in quiet
    assert "| 1 | 0.2000 | 0.4000 | 50 | nessuna | indipendente |" in quiet
