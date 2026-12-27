"""Estrazioni del ricampionamento a blocchi condivise fra più serie.

`blocks.block_interval` dà il solo intervallo di una serie. Qui le estrazioni sono una matrice da riusare: due
serie valutate sulla stessa matrice si sottraggono estrazione per estrazione, anche se hanno denominatori diversi.
Estrazioni, medie e limiti hanno gli stessi bit di `block_interval` (ADR 0009, decisione 7).
"""

from __future__ import annotations

import numpy as np

from forex_prediction.blocks import INTERVAL, N_RESAMPLES, SEED, BlockInterval, BlockLayout, block_sums


def block_draws(layout: BlockLayout, n_resamples: int = N_RESAMPLES, stratified: bool = False) -> np.ndarray:
    """Indici dei blocchi estratti: una riga per estrazione, tante colonne quanti sono i blocchi di `layout`.

    Un generatore `default_rng(SEED)` nuovo per ogni chiamata. Con `stratified=True` ogni colonna pesca nel
    trimestre del blocco che sta in quella posizione: numpy consuma il generatore elemento per elemento, quindi le
    estrazioni sono quelle fatte un trimestre alla volta.
    """
    rng = np.random.default_rng(SEED)
    n_blocks = len(layout.start_ms)
    if not stratified:
        return rng.integers(0, n_blocks, size=(n_resamples, n_blocks))
    counts = np.array(layout.counts)
    offsets = np.cumsum(counts) - counts
    return offsets[layout.quarter] + rng.integers(0, counts[layout.quarter], size=(n_resamples, n_blocks))


def _finite_block_sums(draws: np.ndarray, values: np.ndarray, block: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Somma e numero dei valori di ogni blocco di `draws`; `ValueError` se un valore non è finito.

    Il suo `nan` passerebbe per un'estrazione indefinita.
    """
    if not np.isfinite(values).all():
        raise ValueError("valori non finiti nella serie")
    return block_sums(values, block, draws.shape[1])


def _drawn_sums(draws: np.ndarray, per_block: np.ndarray) -> np.ndarray:
    """Somma dei valori `per_block` sui blocchi di ogni estrazione."""
    # `np.take` dà righe contigue: la somma di ogni riga è quella a coppie di un vettore, con gli stessi bit.
    return np.take(per_block, draws).sum(axis=1)


def draw_totals(draws: np.ndarray, values: np.ndarray, block: np.ndarray) -> np.ndarray:
    """Somma di `values` in ogni estrazione di `draws`; 0 se i blocchi estratti non contengono valori.

    `block` è il blocco di ciascun valore, nella disposizione da cui viene `draws`; un blocco estratto più volte
    conta ogni volta. `ValueError` se un valore non è finito.
    """
    sums, _ = _finite_block_sums(draws, values, block)
    return _drawn_sums(draws, sums)


def draw_means(draws: np.ndarray, values: np.ndarray, block: np.ndarray) -> np.ndarray:
    """Media di `values` in ogni estrazione di `draws`; `nan` se i blocchi estratti non contengono valori.

    Per un gruppo si passano i soli valori del gruppo. La differenza di due serie è `nan` se lo è una delle due; un
    confronto con `nan` è falso, quindi in una probabilità le estrazioni indefinite si contano a parte. `block` e
    `ValueError` come in `draw_totals`.
    """
    sums, sizes = _finite_block_sums(draws, values, block)
    size = _drawn_sums(draws, sizes)
    return np.divide(_drawn_sums(draws, sums), size, out=np.full(len(draws), np.nan), where=size > 0)


def draw_interval(weeks: int, observed: float, statistics: np.ndarray) -> BlockInterval:
    """Limiti al 95% delle estrazioni definite e numero di quelle indefinite, accanto al valore osservato."""
    defined = statistics[~np.isnan(statistics)]
    undefined = len(statistics) - len(defined)
    if len(defined) == 0:
        return BlockInterval(weeks, observed, float("nan"), float("nan"), undefined)
    lower, upper = np.percentile(defined, INTERVAL)
    return BlockInterval(weeks, observed, float(lower), float(upper), undefined)
