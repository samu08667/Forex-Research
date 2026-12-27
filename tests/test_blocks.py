"""Blocchi settimanali, contributi e correlazione fra blocchi consecutivi.

Tutti i valori di questo modulo sono sintetici: confini di trimestre scelti per coprire i casi
(inizio di giovedì, di domenica, di sabato) e serie corte calcolabili a mano.
"""

import math
import warnings
from datetime import datetime, timezone

import numpy as np
import pytest
from synth import ms as synth_ms

from forex_prediction import blocks
from forex_prediction.blocks import (
    BLOCK_WEEKS,
    INTERVAL,
    N_RESAMPLES,
    N_SHUFFLES,
    PERCENTILE,
    SEED,
    WEEK_MS,
    BlockInterval,
    BlockLayout,
    CheckOutcome,
    DependenceCheck,
    assign_blocks,
    block_contributions,
    block_interval,
    block_layout,
    block_sums,
    choose_duration,
    dependence_check,
    duration_choice,
    interval_cells,
    lag_correlation,
    max_abs_correlation,
)


def ms(text: str) -> int:
    """Data 'AAAA-MM-GG' (mezzanotte) o data e ora di `synth.ms`, in UTC -> millisecondi."""
    return synth_ms(text if " " in text else f"{text} 00:00:00")


def utc(value: int) -> str:
    """Millisecondi UTC -> 'AAAA-MM-GG'."""
    return datetime.fromtimestamp(int(value) / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


Q3 = [ms("2024-08-01"), ms("2024-11-01")]  # inizia di giovedì
TWO_WEEK_STARTS = ["2024-08-01", "2024-08-11", "2024-08-25", "2024-09-08", "2024-09-22", "2024-10-06", "2024-10-20"]


def test_constants():
    assert (SEED, N_SHUFFLES, N_RESAMPLES) == (42, 10_000, 10_000)
    assert (BLOCK_WEEKS, PERCENTILE, INTERVAL, WEEK_MS) == ((1, 2, 4), 95.0, (2.5, 97.5), 604_800_000)


def test_weekly_layout_cuts_at_the_quarter_boundaries():
    lay = block_layout(Q3, 1)
    assert lay.counts == [14]
    assert [utc(t) for t in lay.start_ms[:3]] == ["2024-08-01", "2024-08-04", "2024-08-11"]
    assert utc(lay.start_ms[-1]) == "2024-10-27"
    assert lay.end_ms == ms("2024-11-01")
    assert lay.quarter.tolist() == [0] * 14


@pytest.mark.parametrize(
    "weeks, starts", [(2, TWO_WEEK_STARTS), (4, ["2024-08-01", "2024-08-25", "2024-09-22", "2024-10-20"])]
)
def test_longer_blocks_group_weeks_from_the_quarter_start(weeks, starts):
    assert [utc(t) for t in block_layout(Q3, weeks).start_ms] == starts


def test_blocks_never_span_two_quarters():
    lay = block_layout([ms("2024-08-01"), ms("2024-11-01"), ms("2025-02-01")], 4)
    assert lay.counts == [4, 4]
    assert lay.quarter.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]
    assert utc(lay.start_ms[4]) == "2024-11-01"  # il primo blocco del secondo trimestre inizia sul confine


def test_quarter_starting_on_saturday_opens_with_a_one_day_block():
    lay = block_layout([ms("2025-02-01"), ms("2025-02-15")], 1)
    assert [utc(t) for t in lay.start_ms] == ["2025-02-01", "2025-02-02", "2025-02-09"]


def test_quarter_starting_on_sunday_has_no_empty_partial_week():
    assert [utc(t) for t in block_layout([ms("2024-09-01"), ms("2024-09-15")], 1).start_ms] == [
        "2024-09-01",
        "2024-09-08",
    ]


def test_unsupported_duration_raises():
    with pytest.raises(ValueError, match="durata dei blocchi 3 non prevista"):
        block_layout(Q3, 3)


def test_sunday_midnight_opens_the_new_block():
    lay = block_layout(Q3, 1)
    assert assign_blocks(lay, np.array([ms("2024-08-03 23:59:59.999"), ms("2024-08-04")])).tolist() == [0, 1]


def test_last_instant_belongs_to_the_last_block():
    lay = block_layout(Q3, 1)
    assert assign_blocks(lay, np.array([ms("2024-08-01"), ms("2024-10-31 23:59:59.999")])).tolist() == [0, 13]


def test_instant_outside_the_quarters_raises():
    lay = block_layout(Q3, 1)
    with pytest.raises(ValueError, match="1 istanti fuori dai trimestri di validazione"):
        assign_blocks(lay, np.array([ms("2024-11-01")]))
    with pytest.raises(ValueError, match="1 istanti fuori dai trimestri di validazione"):
        assign_blocks(lay, np.array([ms("2024-07-31 23:59:59.999")]))


def test_contributions_are_deviations_from_the_overall_mean():
    got = block_contributions(np.array([0.1, 0.3, -0.2, 0.4, 0.0]), np.array([0, 0, 1, 3, 3]), 4)
    assert got == pytest.approx([0.16, -0.32, 0.0, 0.16])


def test_empty_series_contributes_zero_to_every_block():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = block_contributions(np.array([]), np.array([], dtype=np.int64), 3)
    assert got.tolist() == [0.0, 0.0, 0.0]


def test_empty_block_keeps_its_place():
    sums, counts = block_sums(np.array([1.0, 2.0]), np.array([0, 2]), 3)
    assert (sums.tolist(), counts.tolist()) == ([1.0, 0.0, 2.0], [1, 0, 1])


def test_pairs_do_not_cross_quarters():
    r = lag_correlation(np.array([1.0, 2, 3, 3, 1, 2]), np.array([0, 0, 0, 1, 1, 1]))
    assert r == pytest.approx(-0.42640143)


def test_correlation_within_one_quarter():
    assert lag_correlation(np.array([1.0, 2, 3, 4]), np.zeros(4, dtype=np.int64)) == pytest.approx(1.0)


def test_constant_side_or_too_few_pairs_is_undefined():
    assert math.isnan(lag_correlation(np.array([1.0, 1, 1, 2]), np.zeros(4, dtype=np.int64)))  # primo lato costante
    assert math.isnan(lag_correlation(np.array([1.0, 2]), np.zeros(2, dtype=np.int64)))  # una sola coppia


def test_group_maximum_skips_undefined_series():
    q = np.zeros(4, dtype=np.int64)
    got = max_abs_correlation({"a": np.array([4.0, 3, 2, 1]), "b": np.array([1.0, 1, 1, 2])}, q)
    assert got == (pytest.approx(1.0), ("b",))


def test_group_maximum_uses_absolute_values():
    # una sola serie con correlazione negativa: il valore è il suo valore assoluto
    q = np.array([0, 0, 0, 1, 1, 1])
    value, undefined = max_abs_correlation({"a": np.array([1.0, 2, 3, 3, 1, 2])}, q)
    assert (value, undefined) == (pytest.approx(0.42640143), ())


def test_group_maximum_is_the_largest_not_the_first():
    # "a" ha |r| = 0,42640143 e viene per prima; "b" ha r = 1
    q = np.array([0, 0, 0, 1, 1, 1])
    series = {"a": np.array([1.0, 2, 3, 3, 1, 2]), "b": np.array([1.0, 2, 3, 4, 5, 6])}
    assert max_abs_correlation(series, q) == (pytest.approx(1.0), ())


def test_constant_second_side_is_undefined():
    # coppie (1,2) (2,2) (2,2): il primo lato varia, il secondo è costante
    assert math.isnan(lag_correlation(np.array([1.0, 2, 2, 2]), np.zeros(4, dtype=np.int64)))


def test_all_undefined_group_is_not_evaluable():
    value, undefined = max_abs_correlation({"b": np.array([1.0, 1, 1, 2])}, np.zeros(4, dtype=np.int64))
    assert math.isnan(value) and undefined == ("b",)


# --- verifica a rimescolamenti e scala delle durate (valori sintetici) ---


def layout_of(*counts: int) -> BlockLayout:
    """Disposizione sintetica con `counts[q]` blocchi settimanali nel trimestre q (inizi arbitrari ma ordinati)."""
    quarter = np.repeat(np.arange(len(counts)), counts)
    return BlockLayout(1, np.arange(len(quarter), dtype=np.int64) * WEEK_MS, quarter, len(quarter) * WEEK_MS)


def fresh_generator_threshold(series: dict[str, np.ndarray], counts: tuple[int, ...], n_shuffles: int, seed: int):
    """Soglia ricostruita da zero: generatore nuovo, a ogni rimescolamento una permutazione per trimestre."""
    rng = np.random.default_rng(seed)
    offsets = np.cumsum((0, *counts[:-1]))
    quarter = np.repeat(np.arange(len(counts)), counts)
    same = quarter[:-1] == quarter[1:]
    maxima = []
    for _ in range(n_shuffles):
        index = np.concatenate([off + rng.permutation(n) for off, n in zip(offsets, counts)])
        rs = [abs(np.corrcoef(c[index][:-1][same], c[index][1:][same])[0, 1]) for c in series.values()]
        maxima.append(max(rs))
    return float(np.percentile(maxima, 95))


COUNTS = (8, 7)
SERIES = {
    "a": np.array([3.0, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9]),
    "b": np.array([2.0, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9, 0, 4]),
    "c": np.array([-1.5, 0.5, 2.0, -3.0, 1.0, 4.5, -2.5, 0.0, 3.5, -0.5, 2.5, -4.0, 1.5, 3.0, -2.0]),
}


@pytest.mark.parametrize("seed", [42, 7])
def test_shuffles_follow_one_generator_seeded_42(seed):
    # il seme predefinito è 42; un altro seme cambia le estrazioni
    kwargs = {} if seed == 42 else {"seed": seed}
    check = dependence_check(SERIES, layout_of(*COUNTS), n_shuffles=200, **kwargs)
    assert check.threshold == pytest.approx(fresh_generator_threshold(SERIES, COUNTS, 200, seed), abs=1e-12)
    assert check.defined_shuffles == 200


def test_seed_changes_the_threshold():
    lay = layout_of(*COUNTS)
    assert (
        dependence_check(SERIES, lay, n_shuffles=200).threshold
        != dependence_check(SERIES, lay, n_shuffles=200, seed=7).threshold
    )


def test_same_permutation_for_every_series():
    # due serie identiche danno lo stesso massimo della serie singola; con permutazioni indipendenti il massimo cresce
    lay = layout_of(*COUNTS)
    one = dependence_check({"a": SERIES["a"]}, lay, n_shuffles=100)
    two = dependence_check({"a": SERIES["a"], "b": SERIES["a"].copy()}, lay, n_shuffles=100)
    assert one.threshold == two.threshold


def test_check_reports_the_layout_weeks_and_undefined_series():
    base = layout_of(4)
    lay = BlockLayout(2, base.start_ms, base.quarter, base.end_ms)
    check = dependence_check({"a": np.array([1.0, 2, 4, 3]), "b": np.ones(4)}, lay, n_shuffles=20)
    assert (check.weeks, check.undefined_series) == (2, ("b",))


def test_observed_above_threshold_is_dependent():
    # serie a dente di sega: r osservato -1, mentre il 95° percentile dei massimi rimescolati resta sotto 1
    check = dependence_check({"a": np.tile([1.0, -1.0], 6)}, layout_of(12), n_shuffles=300)
    assert (check.observed_max, check.outcome) == (pytest.approx(1.0), CheckOutcome.DEPENDENT)
    assert check.threshold < 1.0


def test_observed_below_threshold_is_independent():
    # 20 blocchi senza struttura (cifre di pi greco); valori sintetici, calcolati con il seme 42 e 300 rimescolamenti
    series = {"a": np.array([3.0, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4])}
    check = dependence_check(series, layout_of(20), n_shuffles=300)
    assert check.outcome == CheckOutcome.INDEPENDENT
    assert check.observed_max == pytest.approx(0.175, abs=1e-3)
    assert check.threshold == pytest.approx(0.448, abs=1e-3)


@pytest.mark.parametrize("delta, outcome", [(0.0, CheckOutcome.INDEPENDENT), (-1e-9, CheckOutcome.DEPENDENT)])
def test_observed_equal_to_threshold_is_not_dependent(monkeypatch, delta, outcome):
    # soglia forzata al massimo osservato: l'uguaglianza non è dipendenza; appena sotto sì
    series = {"a": np.tile([1.0, -1.0], 6)}
    lay = layout_of(12)
    observed, _ = max_abs_correlation(series, lay.quarter)
    monkeypatch.setattr(blocks, "_threshold", lambda maxima: observed + delta)
    check = dependence_check(series, lay, n_shuffles=30)
    assert (check.threshold, check.outcome) == (observed + delta, outcome)


def test_all_undefined_is_indeterminate():
    check = dependence_check({"b": np.ones(8)}, layout_of(8), n_shuffles=50)
    assert (math.isnan(check.observed_max), check.outcome) == (True, CheckOutcome.INDETERMINATE)
    assert (check.undefined_series, check.defined_shuffles, math.isnan(check.threshold)) == (("b",), 0, True)


def test_no_defined_shuffle_is_indeterminate(monkeypatch):
    # massimo osservato definito, ma ogni rimescolamento dà un gruppo indefinito
    answers = iter([(0.9, ())] + [(float("nan"), ("a",))] * 50)
    monkeypatch.setattr(blocks, "max_abs_correlation", lambda series, quarter: next(answers))
    check = dependence_check({"a": np.arange(8.0)}, layout_of(8), n_shuffles=50)
    assert check.observed_max == 0.9
    assert (check.outcome, check.defined_shuffles, math.isnan(check.threshold)) == (CheckOutcome.INDETERMINATE, 0, True)


def test_undefined_shuffles_are_left_out_of_the_threshold(monkeypatch):
    # 10 rimescolamenti: i pari indefiniti, i dispari con massimo 0,1; 0,3; 0,5; 0,7; 0,9
    answers = iter([(0.99, ())] + [(float("nan"), ()) if i % 2 == 0 else (i / 10, ()) for i in range(10)])
    monkeypatch.setattr(blocks, "max_abs_correlation", lambda series, quarter: next(answers))
    check = dependence_check({"a": np.arange(8.0)}, layout_of(8), n_shuffles=10)
    assert check.defined_shuffles == 5
    assert check.threshold == pytest.approx(float(np.percentile([0.1, 0.3, 0.5, 0.7, 0.9], 95)))
    assert check.outcome == CheckOutcome.DEPENDENT


def fake_check(outcomes: dict[int, str]):
    """Verifica finta: risponde con l'esito dato per durata e fallisce se è chiamata su un'altra durata."""

    def check(weeks: int) -> DependenceCheck:
        assert weeks in outcomes, f"verifica non attesa a {weeks} settimane"
        return DependenceCheck(weeks, 0.0, (), 0, 0.0, CheckOutcome(outcomes[weeks]))

    return check


@pytest.mark.parametrize(
    "outcomes, durations, persists",
    [
        ({1: "indipendente"}, (1,), False),
        ({1: "indeterminato"}, (1, 2), False),
        ({1: "dipendente", 2: "indipendente"}, (2,), False),
        ({1: "dipendente", 2: "indeterminato"}, (2, 4), False),
        ({1: "dipendente", 2: "dipendente", 4: "indipendente"}, (4,), False),
        ({1: "dipendente", 2: "dipendente", 4: "dipendente"}, (4,), True),
        ({1: "dipendente", 2: "dipendente", 4: "indeterminato"}, (4,), False),
    ],
)
def test_duration_ladder(outcomes, durations, persists):
    choice = choose_duration(fake_check(outcomes))
    assert ([c.weeks for c in choice.checks], choice.durations, choice.persists_at_max) == (
        list(outcomes),
        durations,
        persists,
    )


def synthetic_instants_and_values(seed: int, n: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Serie sintetica: `n` istanti ordinati dentro Q3 e valori casuali (generatore con seme proprio)."""
    rng = np.random.default_rng(seed)
    instants = np.sort(rng.integers(Q3[0], Q3[1], size=n)).astype(np.int64)
    return instants, rng.normal(size=n)


def test_duration_choice_runs_the_check_on_each_series_blocks():
    series = {"a": synthetic_instants_and_values(1), "b": synthetic_instants_and_values(2)}
    layout = block_layout(Q3, 1)
    by_hand = {
        name: block_contributions(values, assign_blocks(layout, instants), len(layout.start_ms))
        for name, (instants, values) in series.items()
    }
    check = duration_choice(series, Q3, 50).checks[0]
    assert check == dependence_check(by_hand, layout, 50)
    assert check.outcome != CheckOutcome.INDETERMINATE  # il confronto non è vuoto per via dei nan


def test_duration_choice_uses_the_instants_of_each_series():
    # Tre serie con istanti propri; quella di mezzo ha valori che alternano segno a ogni blocco dei propri istanti,
    # così il massimo osservato è il suo. La verifica attesa è ricostruita a mano con gli istanti di ciascuna:
    # usare per tutte gli istanti della prima o dell'ultima darebbe un massimo diverso.
    layout = block_layout(Q3, 1)
    series = {name: synthetic_instants_and_values(seed) for name, seed in (("a", 3), ("b", 4), ("c", 5))}
    middle = series["b"][0]
    series["b"] = (middle, 1.0 - 2.0 * (assign_blocks(layout, middle) % 2))

    def observed_max(instants_of: dict[str, np.ndarray]) -> float:
        contributions = {
            name: block_contributions(values, assign_blocks(layout, instants_of[name]), len(layout.start_ms))
            for name, (_, values) in series.items()
        }
        return dependence_check(contributions, layout, 50).observed_max

    own = {name: instants for name, (instants, _) in series.items()}
    first = {name: series["a"][0] for name in series}
    last = {name: series["c"][0] for name in series}
    assert observed_max(first) != observed_max(own) != observed_max(last)
    assert duration_choice(series, Q3, 50).checks[0].observed_max == observed_max(own)


# --- intervallo appaiato a blocchi (valori sintetici) ---

INTERVAL_VALUES = np.array([0.2, 0.5, -0.1, 0.3, 0.0, 0.4, -0.3, 0.1, 0.6, 0.2])
INTERVAL_BLOCK = np.array([0, 0, 1, 1, 1, 2, 3, 3, 4, 4])
INTERVAL_COUNTS = (3, 2)  # tre blocchi nel primo trimestre, due nel secondo


def fresh_interval(values, block, counts, n_resamples, stratified, seed=42):
    """Limiti e numero di estrazioni indefinite ricostruiti da zero con un generatore nuovo."""
    n_blocks = sum(counts)
    sums = [float(values[block == b].sum()) for b in range(n_blocks)]
    sizes = [int((block == b).sum()) for b in range(n_blocks)]
    offsets = np.cumsum((0, *counts[:-1]))
    rng = np.random.default_rng(seed)
    statistics, undefined = [], 0
    for _ in range(n_resamples):
        if stratified:
            drawn = np.concatenate([off + rng.integers(0, n, size=n) for off, n in zip(offsets, counts)])
        else:
            drawn = rng.integers(0, n_blocks, size=n_blocks)
        size = sum(sizes[b] for b in drawn)
        if size == 0:
            undefined += 1
        else:
            statistics.append(sum(sums[b] for b in drawn) / size)
    if not statistics:
        return float("nan"), float("nan"), undefined
    lower, upper = np.percentile(statistics, [2.5, 97.5])
    return float(lower), float(upper), undefined


def test_interval_follows_one_pooled_generator_seeded_42():
    lay = layout_of(*INTERVAL_COUNTS)
    got = block_interval(INTERVAL_VALUES, INTERVAL_BLOCK, lay, n_resamples=300)
    lower, upper, undefined = fresh_interval(INTERVAL_VALUES, INTERVAL_BLOCK, INTERVAL_COUNTS, 300, stratified=False)
    assert (got.lower, got.upper, got.undefined) == (
        pytest.approx(lower, abs=1e-12),
        pytest.approx(upper, abs=1e-12),
        0,
    )
    assert (got.weeks, got.mean) == (lay.weeks, pytest.approx(INTERVAL_VALUES.mean()))
    # l'estrazione stratificata dà limiti diversi: il test non passerebbe con l'altro schema
    strat = fresh_interval(INTERVAL_VALUES, INTERVAL_BLOCK, INTERVAL_COUNTS, 300, stratified=True)
    assert (lower, upper) != pytest.approx(strat[:2], abs=1e-6)


def test_stratified_variant_follows_one_generator_drawing_per_quarter():
    lay = layout_of(*INTERVAL_COUNTS)
    got = block_interval(INTERVAL_VALUES, INTERVAL_BLOCK, lay, n_resamples=300, stratified=True)
    lower, upper, undefined = fresh_interval(INTERVAL_VALUES, INTERVAL_BLOCK, INTERVAL_COUNTS, 300, stratified=True)
    assert (got.lower, got.upper, got.undefined) == (
        pytest.approx(lower, abs=1e-12),
        pytest.approx(upper, abs=1e-12),
        0,
    )


def test_seed_changes_the_interval():
    lay = layout_of(*INTERVAL_COUNTS)
    got = block_interval(INTERVAL_VALUES, INTERVAL_BLOCK, lay, n_resamples=300, seed=7)
    lower, upper, _ = fresh_interval(INTERVAL_VALUES, INTERVAL_BLOCK, INTERVAL_COUNTS, 300, stratified=False, seed=7)
    assert (got.lower, got.upper) == (pytest.approx(lower, abs=1e-12), pytest.approx(upper, abs=1e-12))
    default = block_interval(INTERVAL_VALUES, INTERVAL_BLOCK, lay, n_resamples=300)
    assert (default.lower, default.upper) != (got.lower, got.upper)


def test_stratified_variant_draws_within_each_quarter():
    # un blocco per trimestre: ogni estrazione stratificata riprende i due blocchi, intervallo degenere
    got = block_interval(np.array([0.1, 0.3]), np.array([0, 1]), layout_of(1, 1), n_resamples=100, stratified=True)
    assert (got.mean, got.lower, got.upper, got.undefined) == (
        pytest.approx(0.2),
        pytest.approx(0.2),
        pytest.approx(0.2),
        0,
    )


def test_pooled_draws_mix_the_quarters():
    # stessi dati senza strati: alcune estrazioni prendono due volte lo stesso blocco
    got = block_interval(np.array([0.1, 0.3]), np.array([0, 1]), layout_of(1, 1), n_resamples=100)
    assert (got.lower, got.upper) == (pytest.approx(0.1), pytest.approx(0.3))


def test_repeated_blocks_count_their_predictions_again():
    # blocchi di 1 e 3 previsioni (0,0 e 1,1,1): la statistica è somma su previsioni, non media dei blocchi
    values, block = np.array([0.0, 1.0, 1.0, 1.0]), np.array([0, 1, 1, 1])
    got = block_interval(values, block, layout_of(2), n_resamples=400)
    # estrazioni possibili: (0,0) -> 0; (0,1) o (1,0) -> 3/4; (1,1) -> 1; la media dei blocchi darebbe 0,5
    assert (got.lower, got.upper, got.mean) == (pytest.approx(0.0), pytest.approx(1.0), pytest.approx(0.75))
    lower, upper, _ = fresh_interval(values, block, (2,), 400, stratified=False)
    assert (got.lower, got.upper) == (pytest.approx(lower), pytest.approx(upper))


def test_empty_block_adds_no_predictions():  # un blocco vuoto estratto non abbassa la media
    got = block_interval(np.array([0.5, 0.5]), np.array([0, 0]), layout_of(2), n_resamples=200)
    assert got.lower == got.upper == pytest.approx(0.5)


def test_draws_with_only_empty_blocks_are_undefined_and_counted():
    # blocchi 1 e 2 vuoti: l'estrazione è indefinita se prende solo quelli (probabilità (2/3)^3)
    values, block = np.array([0.5, 0.5]), np.array([0, 0])
    got = block_interval(values, block, layout_of(3), n_resamples=200)
    lower, upper, undefined = fresh_interval(values, block, (3,), 200, stratified=False)
    assert undefined > 0  # il caso è davvero provato
    assert (got.undefined, got.lower, got.upper) == (undefined, pytest.approx(lower), pytest.approx(upper))


def test_stratified_undefined_draws_are_counted_per_resample():
    # secondo trimestre tutto vuoto: con strati l'estrazione è indefinita solo se anche il primo prende vuoti
    values, block = np.array([0.5, 0.5]), np.array([0, 0])
    got = block_interval(values, block, layout_of(2, 2), n_resamples=200, stratified=True)
    lower, upper, undefined = fresh_interval(values, block, (2, 2), 200, stratified=True)
    assert undefined > 0
    assert (got.undefined, got.lower, got.upper) == (undefined, pytest.approx(lower), pytest.approx(upper))


def test_no_defined_draw_gives_nan_bounds():
    got = block_interval(np.array([]), np.array([], dtype=np.int64), layout_of(2), n_resamples=30)
    assert (math.isnan(got.mean), math.isnan(got.lower), math.isnan(got.upper), got.undefined) == (True, True, True, 30)


def test_interval_cells_round_mean_and_limits_to_the_given_digits():
    # Valori sintetici.
    interval = BlockInterval(weeks=2, mean=0.1234567, lower=float("nan"), upper=-1.5, undefined=3)
    assert interval_cells(interval, 4) == ["0.1235", "nan", "-1.5000"]
    assert interval_cells(interval, 5) == ["0.12346", "nan", "-1.50000"]


def test_correlation_has_the_bits_of_corrcoef_without_calling_it(monkeypatch):
    # valori sintetici: lunghezze da 2 in su, scale diverse, coppie proporzionali (il taglio a ±1)
    rng = np.random.default_rng(3)
    pairs = [(rng.normal(size=n) * 10.0 ** rng.integers(-6, 4), rng.normal(size=n)) for n in range(2, 60)]
    pairs += [(a, k * a) for a, _ in pairs for k in (3.0, -7.0)]
    expected = [float(np.corrcoef(a, b)[0, 1]) for a, b in pairs]
    monkeypatch.setattr(np, "corrcoef", lambda *_: pytest.fail("corrcoef costa più del calcolo (ADR 0028)"))
    assert [blocks._correlation(a, b) for a, b in pairs] == expected
    walk = rng.normal(size=12)
    assert lag_correlation(walk, np.zeros(12, dtype=int)) == blocks._correlation(walk[:-1], walk[1:])
