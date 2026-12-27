"""Estrazioni a blocchi condivise: stessi bit di `block_interval`, differenze appaiate e casi limite.

Tutti i valori di questo modulo sono sintetici.
"""

import numpy as np
import pytest

from forex_prediction.block_draws import block_draws, draw_interval, draw_means, draw_totals
from forex_prediction.blocks import WEEK_MS, BlockLayout, block_interval, block_layout, block_sums

SUNDAY = 3 * 86_400_000  # domenica 4 gennaio 1970: i trimestri sintetici sono di settimane intere


def quarters(*weeks: int, duration: int = 1) -> BlockLayout:
    """Disposizione con trimestri lunghi `weeks` settimane e blocchi di `duration` settimane."""
    return block_layout([SUNDAY + WEEK_MS * int(n) for n in np.cumsum((0, *weeks))], duration)


def drawn_one_by_one(layout: BlockLayout, n_resamples: int, stratified: bool) -> list[np.ndarray]:
    """Le estrazioni di `block_interval`, una alla volta con lo stesso ordine di consumo del generatore."""
    rng = np.random.default_rng(42)
    groups = layout.counts if stratified else [len(layout.start_ms)]
    starts = [sum(groups[:q]) for q in range(len(groups))]
    return [
        np.concatenate([s + rng.integers(0, n, size=n) for s, n in zip(starts, groups)]) for _ in range(n_resamples)
    ]


LAYOUTS = {
    "un blocco": quarters(1),
    "trimestri dispari e da un blocco": quarters(1, 5, 3),
    "potenza di 2": quarters(8, 8),
    "quattro trimestri": quarters(14, 13, 14, 13),
    "blocchi di 2 settimane": quarters(14, 13, 14, 13, duration=2),
    "blocchi di 4 settimane": quarters(14, 13, 14, 13, duration=4),
    "oltre 128 blocchi": quarters(64, 65, 70),
}


@pytest.mark.parametrize("stratified", [False, True])
@pytest.mark.parametrize("n_values", [3, 2_000], ids=["sparsa", "densa"])
@pytest.mark.parametrize("name", LAYOUTS)
def test_draws_and_interval_have_the_bits_of_block_interval(name, n_values, stratified):
    layout, n_resamples = LAYOUTS[name], 1_000
    n_blocks = len(layout.start_ms)
    rng = np.random.default_rng(7)
    # ordini di grandezza diversi: un altro ordine di somma cambierebbe i bit
    values = rng.normal(size=n_values) * 10.0 ** rng.integers(-6, 6, n_values)
    block = rng.integers(0, n_blocks, n_values)

    draws = block_draws(layout, n_resamples, stratified)
    one_by_one = drawn_one_by_one(layout, n_resamples, stratified)
    np.testing.assert_array_equal(draws, one_by_one)

    statistics = draw_means(draws, values, block)
    sums, sizes = block_sums(values, block, n_blocks)
    expected = [sums[d].sum() / sizes[d].sum() if sizes[d].sum() else np.nan for d in one_by_one]
    np.testing.assert_array_equal(statistics, expected)

    interval = block_interval(values, block, layout, n_resamples, stratified=stratified)
    assert draw_interval(layout.weeks, float(values.mean()), statistics) == interval
    assert interval.undefined > 0 or n_values > 3 or n_blocks < 20  # le serie sparse provano le indefinite


@pytest.mark.parametrize("statistic", [draw_totals, draw_means])
def test_each_statistic_sums_the_blocks_once(monkeypatch, statistic):
    calls = []

    def counted(*args):
        calls.append(args)
        return block_sums(*args)

    monkeypatch.setattr("forex_prediction.block_draws.block_sums", counted)
    statistic(HAND_DRAWS, *FIRST)
    assert len(calls) == 1


def test_row_sums_do_not_depend_on_the_memory_order_of_the_draws():
    rng = np.random.default_rng(7)
    values = rng.normal(size=200) * 10.0 ** rng.integers(-6, 6, 200)
    draws = block_draws(quarters(200), 1_000)
    expected = draw_means(draws, values, np.arange(200))
    np.testing.assert_array_equal(draw_means(np.asfortranarray(draws), values, np.arange(200)), expected)


# Estrazioni scritte a mano su tre blocchi. Primo gruppo: 1 e 3 nel blocco 0, 8 nel blocco 1.
# Secondo gruppo: 2 nel blocco 0, 5 nel blocco 2.
HAND_DRAWS = np.array([[0, 1, 2], [0, 0, 1], [1, 1, 1], [2, 2, 2]])
FIRST = (np.array([1.0, 3.0, 8.0]), np.array([0, 0, 1]))
SECOND = (np.array([2.0, 5.0]), np.array([0, 2]))


def test_paired_difference_is_defined_only_where_both_groups_are():
    first, second = draw_means(HAND_DRAWS, *FIRST), draw_means(HAND_DRAWS, *SECOND)
    np.testing.assert_array_equal(first, [4.0, 16 / 5, 8.0, np.nan])
    np.testing.assert_array_equal(second, [3.5, 2.0, np.nan, 5.0])
    np.testing.assert_array_equal(first - second, [0.5, 16 / 5 - 2, np.nan, np.nan])
    interval = draw_interval(1, 0.5, first - second)
    # due estrazioni definite, 0.5 e 1.2: i limiti stanno al 2,5% e al 97,5% del tratto fra loro
    assert (interval.lower, interval.upper) == pytest.approx((0.5 + 0.025 * 0.7, 0.5 + 0.975 * 0.7))
    assert (interval.weeks, interval.mean, interval.undefined) == (1, 0.5, 2)


def test_series_without_values_has_no_limits():
    draws = block_draws(quarters(3), 50)
    statistics = draw_means(draws, np.array([]), np.array([], dtype=np.int64))
    interval = draw_interval(1, float("nan"), statistics)
    assert np.isnan([interval.mean, interval.lower, interval.upper]).all()
    assert interval.undefined == 50


def test_single_active_block_gives_its_mean_in_every_defined_draw():
    draws = block_draws(quarters(5), 1_000)
    statistics = draw_means(draws, np.array([1.0, 2.0]), np.array([3, 3]))
    without = ~(draws == 3).any(axis=1)
    assert 0 < without.sum() < 1_000
    np.testing.assert_array_equal(statistics, np.where(without, np.nan, 1.5))


def test_unknown_result_is_an_error_and_not_an_undefined_draw():
    with pytest.raises(ValueError, match="non finiti"):
        draw_means(HAND_DRAWS, np.array([1.0, np.nan]), np.array([0, 1]))


def test_draw_totals_count_every_drawn_block():
    # blocco 0: 1 + 3, blocco 1: 8, blocco 2 senza valori; nella seconda estrazione il blocco 0 vale due volte
    np.testing.assert_array_equal(draw_totals(HAND_DRAWS, *FIRST), [12.0, 16.0, 24.0, 0.0])


def test_draw_totals_reject_non_finite_values():
    with pytest.raises(ValueError, match="non finiti"):
        draw_totals(HAND_DRAWS, np.array([1.0, np.inf]), np.array([0, 1]))
