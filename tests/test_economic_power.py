"""Potenza ed effetto minimo rilevabile dai blocchi economici.

Tutti i valori sono sintetici: nessun test legge i trade reali. Dove serve ricostruire uno studio da capo si usa il
generatore del caso, `default_rng([42, settimane del blocco, orizzonte])`, la cui prima estrazione sono i conteggi.
"""

import math
import warnings
from dataclasses import replace

import numpy as np
import pytest
from synth import economic_trades

from forex_prediction.block_draws import block_draws, draw_means
from forex_prediction.blocks import DAY_MS, BlockLayout, block_interval, block_layout
from forex_prediction.brier import ECONOMIC_BOUNDARIES
from forex_prediction.economic_power import (
    Estimate,
    SeriesBlocks,
    StudyEffects,
    centred_blocks,
    cluster_error,
    detection,
    effective_blocks,
    error_ratio_range,
    independent_trades,
    minimum_effect,
    near_zero,
    normal_minimum_effect,
    required_weeks,
    simulate_studies,
    trimmed_critical,
    trimmed_limit,
)
from forex_prediction.economic_test import trimmed_total


def series(sizes: list[int], seed: int = 7, weeks: int = 1) -> SeriesBlocks:
    """Serie sintetica gaussiana con media zero: `sizes[k]` trade nel blocco `k`."""
    pips = np.random.default_rng(seed).normal(0, 17, sum(sizes))
    centred = pips - pips.mean() if len(pips) else pips
    return SeriesBlocks(weeks, centred, np.repeat(np.arange(len(sizes)), sizes), len(sizes))


def first_study(blocks: SeriesBlocks, periods: int) -> tuple[np.ndarray, np.ndarray, BlockLayout]:
    """Primo studio di `simulate_studies`, con un blocco distinto per ogni ripescaggio: pip, blocchi, disposizione."""
    n = blocks.n_blocks
    own = np.random.default_rng([42, blocks.weeks, periods]).multinomial(periods * n, np.full(n, 1 / n))
    drawn = np.repeat(np.arange(n), own)
    pips = [blocks.net_pips[blocks.block == source] for source in drawn]
    block = np.repeat(np.arange(len(drawn)), [len(p) for p in pips])
    layout = BlockLayout(blocks.weeks, np.arange(len(drawn)), np.zeros(len(drawn), dtype=np.int64), len(drawn))
    return np.concatenate(pips), block, layout


def assert_estimate(found: Estimate, value: float, lower: float, upper: float) -> None:
    assert [found.value, found.lower, found.upper] == pytest.approx([value, lower, upper], abs=1e-6)


def test_centred_blocks_keep_empty_and_partial_weeks():
    first = ECONOMIC_BOUNDARIES[0]
    trades = economic_trades([first, first + 1, first + 30 * DAY_MS, first + 60 * DAY_MS], [4.0, 1.0, math.nan, -2.0])
    for weeks, n_blocks in ((1, 26), (2, 13), (4, 7)):
        found = centred_blocks(trades, weeks, ECONOMIC_BOUNDARIES)
        assert (found.weeks, found.n_blocks) == (weeks, n_blocks)
        assert found.net_pips.tolist() == [3.0, 0.0, -3.0]
        starts = block_layout(ECONOMIC_BOUNDARIES, weeks).start_ms
        assert found.block.tolist() == [0, 0, int((starts <= first + 60 * DAY_MS).sum()) - 1]


def test_effective_blocks():
    assert effective_blocks(series([4, 0, 4, 4])) == 3.0
    assert effective_blocks(series([0, 9, 0])) == 1.0
    assert effective_blocks(series([3, 1])) == pytest.approx(16 / 10)
    assert effective_blocks(series([0, 0])) == 0.0


@pytest.mark.parametrize("periods", [1, 3])
def test_shift_moves_both_critical_effects(periods):
    shift = 1.5
    blocks = series([3, 0, 8, 5, 12, 1, 7, 9])
    plain = simulate_studies(blocks, periods, 1, 10_000)
    moved = simulate_studies(replace(blocks, net_pips=blocks.net_pips + shift), periods, 1, 10_000)
    for name in ("lower_95", "lower_90", "trimmed"):
        assert getattr(moved, name) == pytest.approx(getattr(plain, name) - shift, abs=1e-9)
    assert moved.half_width == pytest.approx(plain.half_width, abs=1e-9)

    pips, block, layout = first_study(blocks, periods)
    interval = block_interval(pips + shift, block, layout)
    assert interval.lower == pytest.approx(shift - plain.lower_95[0], abs=0.25)
    total = trimmed_total(pips + shift)
    assert total.residual_total / (total.known - total.excluded) == pytest.approx(shift - plain.trimmed[0], abs=1e-9)


def test_lower_bound_agrees_with_block_interval():
    blocks = series([3, 0, 8, 5, 12, 1, 7, 9, 4, 6])
    found = simulate_studies(blocks, 2, 1, 40_000)
    pips, block, layout = first_study(blocks, 2)
    interval = block_interval(pips, block, layout, 40_000)
    # L'errore di simulazione di un limite è circa 0,03; fra il 2,5° e il 5° percentile passa più di 0,5.
    assert -found.lower_95[0] == pytest.approx(interval.lower, abs=0.12)
    assert found.half_width[0] == pytest.approx((interval.upper - interval.lower) / 2, abs=0.12)
    fifth = np.percentile(draw_means(block_draws(layout, 40_000), pips, block), 5)
    assert -found.lower_90[0] == pytest.approx(fifth, abs=0.12)
    assert found.lower_95[0] - found.lower_90[0] > 0.5


def test_single_active_block_never_succeeds():
    # 20 trade in un blocco solo: l'intervallo avrebbe ampiezza zero, ma l'evidenza è insufficiente.
    found = simulate_studies(series([0, 20, 0]), 2, 50, 100)
    assert found.unanswered == 50
    for critical in (found.lower_95, found.lower_90, found.both):
        assert np.isposinf(critical).all()
        assert detection(critical, 100.0).value == 0.0
    assert np.isnan(found.half_width).all()


def test_two_active_blocks_are_enough():
    # Un solo trade per blocco, blocchi tutti attivi: senza risposta sono solo gli studi che ripescano un blocco solo.
    blocks = SeriesBlocks(1, np.array([1.0, -1.0]), np.array([0, 1]), 2)
    found = simulate_studies(blocks, 1, 400, 200)
    own = np.random.default_rng([42, 1, 1]).multinomial(2, [0.5, 0.5], size=400)
    single = (own > 0).sum(axis=1) == 1
    assert 0 < found.unanswered == single.sum() < 400
    assert np.isposinf(found.lower_95).tolist() == single.tolist()
    assert np.isnan(found.half_width).tolist() == single.tolist()


def test_undefined_draws_are_counted():
    blocks = series([5, 0, 0, 5, 0, 5])
    pips, block, layout = first_study(blocks, 1)
    active = len(np.unique(block)) / len(layout.start_ms)
    expected = 10_000 * (1 - active) ** len(layout.start_ms)
    assert active < 1
    found = simulate_studies(blocks, 1, 1, 10_000)
    assert found.undefined_draws == pytest.approx(expected, abs=5 * math.sqrt(expected))
    assert math.isfinite(found.lower_95[0])


def test_a_study_without_defined_draws_is_unanswered():
    # Una sola estrazione interna per studio: in circa un terzo degli studi non contiene trade.
    blocks = SeriesBlocks(1, np.arange(5.0) - 2, np.arange(5), 26)
    found = simulate_studies(blocks, 1, 400, 1)
    own = np.random.default_rng([42, 1, 1]).multinomial(26, np.full(26, 1 / 26), size=400)
    few = int((np.count_nonzero(own[:, :5], axis=1) < 2).sum())
    assert found.undefined_draws > 0
    assert found.unanswered == few + found.undefined_draws
    assert np.isposinf(found.lower_95).sum() == np.isposinf(found.lower_90).sum() == found.unanswered
    assert np.isnan(found.half_width).tolist() == np.isposinf(found.lower_95).tolist()


def test_no_known_trades():
    first = ECONOMIC_BOUNDARIES[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for trades in (economic_trades([], []), economic_trades([first], [math.nan])):
            blocks = centred_blocks(trades, 1, ECONOMIC_BOUNDARIES)
            found = simulate_studies(blocks, 2, 10, 100)
            assert (blocks.n_blocks, found.unanswered, found.undefined_draws) == (26, 10, 0)
            for critical in (found.lower_95, found.lower_90, found.trimmed):
                assert np.isposinf(critical).all()
            assert minimum_effect(found.both).value == math.inf
            assert effective_blocks(blocks) == 0.0
            assert math.isnan(cluster_error(blocks))
            assert all(math.isnan(limit) for limit in error_ratio_range(blocks))
            assert trimmed_limit(blocks) == math.inf


def test_exactly_zero_lower_bound_is_not_a_success():
    critical = np.array([1.0, 1.0])
    assert detection(critical, 1.0).value == 0.0
    assert near_zero(critical, 1.0).value == 1.0
    above = math.nextafter(1.0, 2.0)
    assert detection(critical, above).value == 1.0
    assert near_zero(critical, above).value == 0.0


def test_near_zero_includes_both_ends():
    # Con effetto 1 il limite inferiore è 1 meno l'effetto critico: -0,5, 0, -0,51, 0,01, -0,25 e meno infinito.
    critical = np.array([1.5, 1.0, 1.51, 0.99, 1.25, math.inf])
    assert [near_zero(np.array([c]), 1.0).value for c in critical] == [1.0, 1.0, 0.0, 0.0, 1.0, 0.0]
    assert near_zero(critical, 1.0).value == 0.5
    assert near_zero(critical, 1.0, band=0.25).value == pytest.approx(2 / 6)


def test_removal_count_rounds_up():
    # Sette trade per blocco e tre blocchi: ogni studio ha 21 trade e ne perde 2.
    blocks = series([7, 7, 7])
    pips, _, _ = first_study(blocks, 1)
    assert len(pips) == 21
    assert simulate_studies(blocks, 1, 1, 100).trimmed[0] == pytest.approx(-np.sort(pips)[:19].mean(), abs=1e-9)
    assert trimmed_critical(pips) == pytest.approx(-np.sort(pips)[:19].mean(), abs=1e-9)
    assert trimmed_critical(pips[:1]) == trimmed_critical(pips[:0]) == math.inf
    alone = simulate_studies(SeriesBlocks(1, np.array([0.0]), np.array([0]), 1), 1, 5, 100)
    assert np.isposinf(alone.trimmed).all()


def test_both_needs_both_criteria():
    found = StudyEffects(1, np.array([1.0, 3.0, math.inf]), np.zeros(3), np.array([2.0, 2.0, 2.0]), np.zeros(3), 1, 0)
    assert found.both.tolist() == [2.0, 3.0, math.inf]
    assert detection(found.both, 2.5).value == pytest.approx(1 / 3)


def test_minimum_effect_is_the_power_quantile():
    critical = np.random.default_rng(3).permutation(np.arange(1.0, 101.0))
    found = minimum_effect(critical)
    # Binomiale(100, 0,8): P(B <= 71) < 2,5% <= P(B <= 72) e P(B <= 87) < 97,5% <= P(B <= 88), quindi ranghi 72 e 89.
    assert found == Estimate(80.0, 72.0, 89.0)
    assert detection(critical, found.value).value == pytest.approx(0.79)
    assert detection(critical, math.nextafter(found.value, math.inf)).value == pytest.approx(0.80)
    assert minimum_effect(critical, power=0.5).value == 50.0
    # 0,55 * 100 in virgola mobile supera 55 di un soffio: il rango resta 55.
    assert minimum_effect(critical, power=0.55).value == 55.0
    # Con 25 studi su 100 senza risposta l'80% non si raggiunge; con 15 resta incerto solo il limite superiore.
    assert minimum_effect(np.where(critical > 75, math.inf, critical)) == Estimate(math.inf, 72.0, math.inf)
    assert minimum_effect(np.where(critical > 85, math.inf, critical)) == Estimate(80.0, 72.0, math.inf)
    # Pochi studi: nessuna statistica d'ordine limita l'effetto minimo da sopra.
    assert minimum_effect(np.array([1.0, 2.0, 3.0])).upper == math.inf


def test_detection_interval():
    critical = np.arange(100.0)
    # Wilson con z = 1,959964: agli estremi z²/(n + z²) = 0,036994; a metà 0,5 ± 0,096168.
    assert_estimate(detection(critical, 0.0), 0.0, 0.0, 0.036994)
    assert_estimate(detection(critical, 50.0), 0.5, 0.403832, 0.596168)
    assert_estimate(detection(critical, 100.0), 1.0, 0.963006, 1.0)
    # Con 21 e con 9 studi il rumore dell'ultimo bit porterebbe i limiti fuori da 0 e 1.
    assert detection(np.arange(21.0), 0.0).lower == 0.0
    assert detection(np.arange(9.0), 9.0).upper == 1.0


def test_cluster_error():
    # Somme per blocco 3, -1 e -2 su 4 trade: radice di 14 diviso 4.
    blocks = SeriesBlocks(1, np.array([1.0, 2.0, -1.0, -2.0]), np.array([0, 0, 1, 3]), 4)
    assert cluster_error(blocks) == pytest.approx(math.sqrt(14) / 4)


def test_error_ratio_range():
    blocks = series([10] * 26)
    lower, upper = error_ratio_range(blocks)
    # Con conteggi uguali il rapporto è quello fra deviazioni standard delle somme ripescate: lo si ricalcola a parte.
    sums = blocks.net_pips.reshape(26, 10).sum(axis=1)
    drawn = np.random.default_rng(1).choice(sums, size=(10_000, 26))
    assert [lower, upper] == pytest.approx(np.percentile(drawn.std(axis=1) / sums.std(), [2.5, 97.5]), abs=0.02)
    assert lower < 1 < upper


def test_error_ratio_range_without_enough_blocks():
    assert all(math.isnan(limit) for limit in error_ratio_range(series([0, 20, 0])))
    # Due blocchi attivi su quattro: le estrazioni senza trade (circa una su 16) si scartano, non danno `nan`.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert all(math.isfinite(limit) for limit in error_ratio_range(series([5, 0, 0, 5])))


def test_error_ratio_range_with_zero_error():
    # Due trade opposti per blocco: ogni blocco ha somma zero, quindi il rapporto con l'errore osservato non esiste.
    blocks = SeriesBlocks(1, np.array([1.0, -1.0] * 6), np.repeat(np.arange(6), 2), 26)
    assert (effective_blocks(blocks), cluster_error(blocks)) == (6.0, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert all(math.isnan(limit) for limit in error_ratio_range(blocks))


def test_simulation_matches_the_normal_formula():
    blocks = series([10] * 26)
    found = simulate_studies(blocks, 16, 1_000, 1_000)
    expected = normal_minimum_effect(cluster_error(blocks) / math.sqrt(16))
    assert minimum_effect(found.lower_95).value == pytest.approx(expected, rel=0.05)


def test_known_answer_for_a_thousand_trades():
    assert independent_trades(17.1, 1.05, 0.5) == pytest.approx(1_019, abs=1)
    assert independent_trades(17.1, 1.05, 0.8) == pytest.approx(2_082, abs=1)
    assert independent_trades(17.1, 1.05, 0.5, level=0.90) == pytest.approx((1.644854 * 17.1 / 1.05) ** 2, rel=1e-5)
    assert normal_minimum_effect(1.0) == pytest.approx(1.959964 + 0.841621, abs=1e-5)
    assert normal_minimum_effect(2.0, level=0.90, power=0.5) == pytest.approx(2 * 1.644854, abs=1e-5)


def test_trimmed_limit():
    # 30 trade: il 5% esatto è 1,5. Restano i primi 28 interi e metà del 29°, su 28,5.
    pips = np.arange(30.0) - 14.5
    blocks = SeriesBlocks(1, pips[::-1], np.zeros(30, dtype=np.int64), 1)
    assert trimmed_limit(blocks) == pytest.approx(-(pips[:28].sum() + pips[28] / 2) / 28.5)
    # Con molti dati il taglio di uno studio arriva allo stesso valore.
    many = trimmed_total(np.repeat(pips, 10_000))
    assert trimmed_limit(blocks) == pytest.approx(-many.residual_total / (many.known - many.excluded), abs=1e-9)


def test_required_weeks():
    # Effetto minimo 4/√n: per 0,8 servono 25 periodi, fra gli orizzonti 16 e 32.
    minimum = {n: 4 / math.sqrt(n) for n in (1, 2, 4, 8, 16, 32, 64)}
    assert required_weeks(minimum, 0.8, 0.0, 26) == pytest.approx(25 * 26)
    assert required_weeks(minimum, 0.51, 0.0, 26) == pytest.approx((4 / 0.51) ** 2 * 26)
    assert required_weeks(minimum, 4.01, 0.0, 26) == 26
    assert required_weeks(minimum, 9.0, 0.0, 26) == 26
    assert math.isnan(required_weeks(minimum, 0.49, 0.0, 26))
    # Sotto o sul limite del criterio nessuna quantità di dati basta, anche se la simulazione dice altro.
    assert required_weeks(minimum, 1.0, 1.0, 26) == math.inf
    assert required_weeks(minimum, 0.4, 1.0, 26) == math.inf


def test_required_weeks_need_more_than_a_tie():
    # Un effetto uguale al minimo non basta (serve strettamente maggiore): le settimane superano quell'orizzonte.
    minimum = {1: 4.0, 2: 3.0, 4: 2.0}
    assert required_weeks(minimum, 4.0, 0.0, 26) == math.nextafter(26, math.inf)
    assert required_weeks(minimum, 3.0, 0.0, 26) == math.nextafter(52, math.inf)
    # All'ultimo orizzonte nessun orizzonte simulato basta.
    assert math.isnan(required_weeks(minimum, 2.0, 0.0, 26))


def test_required_weeks_after_an_unreachable_horizon():
    # Prima dell'orizzonte che basta l'effetto minimo è infinito: l'interpolazione tende a quell'orizzonte.
    assert required_weeks({1: math.inf, 2: math.inf, 4: 1.5, 8: 1.0}, 2.0, 0.0, 26) == pytest.approx(4 * 26)


def test_studies_are_reproducible_and_separate():
    blocks = series([3, 0, 8, 5, 12, 1])
    first = simulate_studies(blocks, 2, 20, 200)
    again = simulate_studies(blocks, 2, 20, 200)
    for name in ("lower_95", "lower_90", "trimmed", "half_width"):
        np.testing.assert_array_equal(getattr(first, name), getattr(again, name))
    assert (first.periods, first.unanswered, first.undefined_draws) == (2, again.unanswered, again.undefined_draws)
    assert not np.array_equal(simulate_studies(replace(blocks, weeks=2), 2, 20, 200).lower_95, first.lower_95)
    # Che il seme contenga anche l'orizzonte lo provano i test che ricostruiscono lo studio con `first_study`.
    assert not np.array_equal(simulate_studies(blocks, 3, 20, 200).trimmed, first.trimmed)
