"""Misure per il piano del ticket #66: tempi e rumore su dati sintetici, conteggi per blocco sui dati reali.

Nessuna potenza, media o dispersione delle serie reali: le ipotesi del piano si fissano prima di vederle.

Uso: `uv run python docs/superpowers/plans/2026-12-26-issue-66-misure.py sintetici` (oppure `conteggi`)
"""

import sys
import time

import numpy as np

from forex_prediction.blocks import BLOCK_WEEKS, assign_blocks, block_layout
from forex_prediction.brier import ECONOMIC_BOUNDARIES
from forex_prediction.economic_start import start_economic_analysis
from forex_prediction.parallel import training_map, training_workers
from forex_prediction.pip_blocks import known_series
from forex_prediction.reconcile.economic import pip_series


def critical_effects(
    sums: np.ndarray, sizes: np.ndarray, periods: int, studies: int, resamples: int, seed: int
) -> np.ndarray:
    """Per ogni studio simulato, l'effetto oltre il quale il limite inferiore al 95% è sopra zero."""
    n = len(sums)
    rng = np.random.default_rng([42, seed])
    counts = rng.multinomial(periods * n, np.full(n, 1 / n), size=studies)
    found = np.empty(studies)
    for i, own in enumerate(counts):
        drawn = rng.multinomial(periods * n, own / own.sum(), size=resamples)
        size = drawn @ sizes
        found[i] = -np.percentile((drawn @ sums)[size > 0] / size[size > 0], 2.5)
    return found


def synthetic_case(case: tuple[int, int, int]) -> tuple[float, float, float]:
    """Secondi, effetto minimo all'80% e quota di falsi positivi di 1.000 studi su 26 settimane finte.

    Le settimane hanno da 0 a 20 trade ciascuna, con deviazione standard 17.
    """
    periods, resamples, seed = case
    rng = np.random.default_rng(1)
    sizes = rng.integers(0, 21, size=26).astype(float)
    sums = np.array([rng.normal(0, 17, int(n)).sum() for n in sizes])
    sums -= sizes * sums.sum() / sizes.sum()
    started = time.perf_counter()
    effects = critical_effects(sums, sizes, periods, 1_000, resamples, seed)
    return time.perf_counter() - started, float(np.quantile(effects, 0.8)), float(np.mean(effects < 0))


def synthetic_costs() -> None:
    """Tempi per processo, con tutti i processi al lavoro, e stabilità fra tre semi."""
    cases = [(periods, n, seed) for periods in (1, 64) for n in (1_000, 2_000, 10_000) for seed in range(3)]
    with training_map(training_workers()) as mapper:
        for (periods, n, seed), (seconds, minimum, size) in zip(cases, mapper(synthetic_case, cases)):
            print(f"{periods} periodi, {n} estrazioni, seme {seed}: {seconds:.1f} s; 80% {minimum:.4f}; a 0 {size:.4f}")


def real_counts() -> None:
    """Blocchi con trade conosciuti e numero effettivo di blocchi delle sei serie."""
    _, p, _, failed = start_economic_analysis()
    assert not failed, failed
    for name, trades in pip_series(p.economic_simulations).items():
        entry_ms, _ = known_series(trades)
        for weeks in BLOCK_WEEKS:
            layout = block_layout(ECONOMIC_BOUNDARIES, weeks)
            sizes = np.bincount(assign_blocks(layout, entry_ms), minlength=len(layout.start_ms))
            effective = sizes.sum() ** 2 / (sizes**2).sum()
            print(f"{name}, {weeks}: {len(sizes)} blocchi, {np.count_nonzero(sizes)} attivi, {effective:.1f} effettivi")


if __name__ == "__main__":
    {"sintetici": synthetic_costs, "conteggi": real_counts}[sys.argv[1]]()
