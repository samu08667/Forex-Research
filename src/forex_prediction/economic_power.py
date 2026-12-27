"""Potenza ed effetto minimo rilevabile del test economico, da studi simulati con i suoi blocchi.

Uno studio simulato ripesca con reinserimento i blocchi di una serie, parziali e senza trade compresi, e valuta i due
criteri economici (ADR 0019, decisione 9). I pip netti hanno media riportata a zero: un vantaggio di d pip per trade è
la stessa quantità aggiunta a ogni trade, che alza di d sia il limite inferiore della media sia la media dei trade
rimasti dopo il taglio dei migliori. Ogni studio ha quindi, per criterio, un effetto critico: lo supera solo un effetto
strettamente maggiore, e una simulazione sola vale per tutti gli effetti. Uno studio che non può rispondere ha effetto
critico infinito.

Il modulo non legge dati: lavora sui trade che riceve. Limiti e taglio sono quelli del test originale
(`blocks.block_interval`, ADR 0009, decisione 7; `economic_test.trimmed_total`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from scipy.stats import binom

from forex_prediction.blocks import (
    INTERVAL,
    N_RESAMPLES,
    SEED,
    assign_blocks,
    block_contributions,
    block_layout,
    block_sums,
)
from forex_prediction.economic_test import trimmed_total
from forex_prediction.pip_blocks import known_series
from forex_prediction.validation_simulations import ExecutedTrades

LOWER_90 = 5.0  # percentile del limite inferiore dell'intervallo bilaterale al 90%
TRIMMED_PERCENT = 5
CONFIDENCE = 0.95  # livello degli intervalli di `Estimate`


@dataclass(frozen=True)
class SeriesBlocks:
    """Pip conosciuti con media riportata a zero e loro blocco."""

    weeks: int
    net_pips: np.ndarray
    block: np.ndarray
    n_blocks: int


@dataclass(frozen=True)
class Estimate:
    """Valore stimato dagli studi simulati, con l'intervallo al 95% del solo errore di simulazione."""

    value: float
    lower: float
    upper: float


@dataclass(frozen=True)
class StudyEffects:
    """Un valore per studio simulato.

    `unanswered` conta gli studi senza risposta sul primo criterio, `undefined_draws` le estrazioni interne senza trade
    degli studi con almeno due blocchi attivi.
    """

    periods: int
    lower_95: np.ndarray  # effetto critico del limite al 95%
    lower_90: np.ndarray
    trimmed: np.ndarray  # effetto critico del totale senza il miglior 5%
    half_width: np.ndarray  # metà dell'intervallo al 95%; `nan` senza risposta
    unanswered: int
    undefined_draws: int

    @property
    def both(self) -> np.ndarray:
        """Effetto critico dei due criteri insieme: il più alto dei due."""
        return np.maximum(self.lower_95, self.trimmed)


def centred_blocks(trades: ExecutedTrades, weeks: int, boundaries: list[int]) -> SeriesBlocks:
    """Pip netti conosciuti meno la loro media, nei blocchi di `weeks` settimane del loro ingresso."""
    entry_ms, pips = known_series(trades)
    layout = block_layout(boundaries, weeks)
    centred = pips - pips.mean() if len(pips) else pips
    return SeriesBlocks(weeks, centred, assign_blocks(layout, entry_ms), len(layout.start_ms))


def effective_blocks(blocks: SeriesBlocks) -> float:
    """Quadrato dei trade diviso la somma dei quadrati dei trade per blocco; 0 senza trade, 1 con un blocco attivo."""
    _, sizes = block_sums(blocks.net_pips, blocks.block, blocks.n_blocks)
    return float(sizes.sum() ** 2 / (sizes**2).sum()) if sizes.any() else 0.0


def trimmed_critical(study: np.ndarray) -> float:
    """Effetto critico del secondo criterio per i trade di uno studio; infinito se il taglio non ne lascia."""
    total = trimmed_total(study, TRIMMED_PERCENT)
    kept = total.known - total.excluded
    return -total.residual_total / kept if kept else math.inf


def simulate_studies(blocks: SeriesBlocks, periods: int, studies: int, resamples: int) -> StudyEffects:
    """Effetti critici di `studies` studi lunghi `periods` volte il periodo osservato.

    Studi ed estrazioni interne sono conteggi multinomiali sui blocchi: la stessa distribuzione del ripescaggio degli
    indici, con un costo che non cresce con l'orizzonte. Il generatore è `default_rng([SEED, settimane, periods])`, e
    la sua prima estrazione sono i conteggi di tutti gli studi. Uno studio con meno di due blocchi attivi distinti non
    risponde al primo criterio, come nel test originale (ADR 0019, decisione 9), e non ha estrazioni interne. Non
    risponde nemmeno se nessuna estrazione interna contiene trade: il suo intervallo è indefinito.
    """
    sums, sizes = block_sums(blocks.net_pips, blocks.block, blocks.n_blocks)
    n = periods * blocks.n_blocks
    rng = np.random.default_rng([SEED, blocks.weeks, periods])
    limits = np.full((3, studies), -math.inf)  # percentili 2,5, 5 e 97,5 delle medie estratte
    trimmed = np.empty(studies)
    half_width = np.full(studies, math.nan)
    unanswered = undefined = 0
    for i, times in enumerate(rng.multinomial(n, np.full(blocks.n_blocks, 1 / blocks.n_blocks), size=studies)):
        trimmed[i] = trimmed_critical(np.repeat(blocks.net_pips, times[blocks.block]))
        if np.count_nonzero(times * sizes) < 2:
            unanswered += 1
            continue
        drawn = rng.multinomial(n, times / n, size=resamples)
        size = drawn @ sizes
        defined = size > 0
        undefined += resamples - int(defined.sum())
        if not defined.any():
            unanswered += 1
            continue
        means = (drawn @ sums)[defined] / size[defined]
        limits[:, i] = np.percentile(means, [INTERVAL[0], LOWER_90, INTERVAL[1]])
        half_width[i] = (limits[2, i] - limits[0, i]) / 2
    return StudyEffects(periods, -limits[0], -limits[1], trimmed, half_width, unanswered, undefined)


def _normal_quantile(share: float) -> float:
    """Quantile della normale standard."""
    return NormalDist().inv_cdf(share)


def _share(hits: np.ndarray) -> Estimate:
    """Quota di studi veri in `hits`, con l'intervallo di Wilson."""
    n = len(hits)
    share = float(hits.mean())
    z2 = _normal_quantile((1 + CONFIDENCE) / 2) ** 2
    centre = (share + z2 / (2 * n)) / (1 + z2 / n)
    half = math.sqrt(z2 * (share * (1 - share) / n + z2 / (4 * n * n))) / (1 + z2 / n)
    # Alle quote 0 e 1 un limite coincide con la quota: il massimo e il minimo tolgono il rumore dell'ultimo bit.
    return Estimate(share, max(centre - half, 0.0), min(centre + half, 1.0))


def detection(critical: np.ndarray, effect: float) -> Estimate:
    """Potenza: quota di studi che `effect` supera, cioè con effetto critico strettamente minore."""
    return _share(critical < effect)


def near_zero(critical: np.ndarray, effect: float, band: float = 0.5) -> Estimate:
    """Quota di studi con il limite inferiore fra `-band` e 0, estremi compresi. Descrittiva: non è un successo."""
    limit = effect - critical
    return _share((limit >= -band) & (limit <= 0))


def minimum_effect(critical: np.ndarray, power: float = 0.8) -> Estimate:
    """Effetto minimo rilevabile: il valore oltre il quale la quota di studi superati è almeno `power`.

    È una statistica d'ordine degli effetti critici, senza interpolazione, quindi può essere infinito. I limiti sono
    le due statistiche d'ordine che contengono il quantile con probabilità almeno del 95% (binomiale esatta); con
    pochi studi una delle due può mancare e il limite è infinito.
    """
    n = len(critical)
    ordered = np.concatenate([[-math.inf], np.sort(critical), [math.inf]])
    tail = (1 - CONFIDENCE) / 2
    # L'arrotondamento toglie il rumore del prodotto: 0,55 per 100 supera 55 di un soffio.
    rank = math.ceil(round(power * n, 9))
    lower, upper = int(binom.ppf(tail, n, power)), int(binom.ppf(1 - tail, n, power)) + 1
    return Estimate(float(ordered[rank]), float(ordered[lower]), float(ordered[upper]))


def cluster_error(blocks: SeriesBlocks) -> float:
    """Errore standard della media per blocchi: radice della somma dei contributi al quadrato, diviso i trade.

    `nan` senza trade.
    """
    if not len(blocks.net_pips):
        return math.nan
    contributions = block_contributions(blocks.net_pips, blocks.block, blocks.n_blocks)
    return math.sqrt((contributions**2).sum()) / len(blocks.net_pips)


def error_ratio_range(blocks: SeriesBlocks) -> tuple[float, float]:
    """Percentili 2,5 e 97,5 del rapporto fra l'errore standard di un ripescaggio dei blocchi e quello osservato.

    Misura quanto l'errore standard dipende dai soli blocchi osservati. I ripescaggi senza trade non contano; `nan`
    con meno di due blocchi attivi o con errore osservato zero, dove il rapporto non esiste.
    """
    observed = cluster_error(blocks)
    if effective_blocks(blocks) <= 1 or observed == 0:
        return math.nan, math.nan
    sums, sizes = block_sums(blocks.net_pips, blocks.block, blocks.n_blocks)
    rng = np.random.default_rng(SEED)
    drawn = rng.integers(0, blocks.n_blocks, size=(N_RESAMPLES, blocks.n_blocks))
    drawn = drawn[sizes[drawn].any(axis=1)]
    drawn_sums, drawn_sizes = sums[drawn], sizes[drawn]
    trades = drawn_sizes.sum(axis=1, keepdims=True)
    # La stessa formula di `block_contributions` e `cluster_error`, vettoriale su tutti i ripescaggi.
    contributions = drawn_sums - drawn_sizes * (drawn_sums.sum(axis=1, keepdims=True) / trades)
    errors = np.sqrt((contributions**2).sum(axis=1)) / trades[:, 0]
    lower, upper = np.percentile(errors / observed, INTERVAL)
    return float(lower), float(upper)


def _normal_multiple(level: float, power: float) -> float:
    """Errori standard fra zero e l'effetto rilevato con probabilità `power` da un intervallo bilaterale a `level`."""
    return _normal_quantile((1 + level) / 2) + _normal_quantile(power)


def normal_minimum_effect(error: float, level: float = 0.95, power: float = 0.8) -> float:
    """Effetto minimo rilevabile secondo la formula normale, per un errore standard `error`."""
    return error * _normal_multiple(level, power)


def independent_trades(deviation: float, effect: float, power: float, level: float = 0.95) -> float:
    """Trade necessari secondo la formula normale se fossero indipendenti, con deviazione standard `deviation`."""
    return (_normal_multiple(level, power) * deviation / effect) ** 2


def trimmed_limit(blocks: SeriesBlocks) -> float:
    """Effetto critico del secondo criterio con dati illimitati; infinito senza trade.

    Toglie il 5% esatto dei trade, l'ultimo in proporzione: l'arrotondamento per eccesso scompare con molti dati.
    """
    n = len(blocks.net_pips)
    if not n:
        return math.inf
    kept = n * (100 - TRIMMED_PERCENT) / 100
    weights = np.clip(kept - np.arange(n), 0, 1)
    return -float(weights @ np.sort(blocks.net_pips)) / kept


def required_weeks(minimum: dict[int, float], effect: float, limit: float, period_weeks: int) -> float:
    """Settimane perché l'effetto minimo rilevabile scenda sotto `effect`.

    `minimum` dà l'effetto minimo per orizzonte, in periodi di `period_weeks` settimane; `limit` è l'effetto critico
    con dati illimitati. Un orizzonte basta solo se `effect` è strettamente maggiore del suo effetto minimo. `inf` se
    `effect` non supera `limit`, `nan` se non basta l'ultimo orizzonte (anche per un'uguaglianza esatta), il primo
    orizzonte se basta già. Altrimenti si interpola fra il primo orizzonte che basta e il precedente, con effetti e
    settimane in scala logaritmica; se al precedente l'effetto minimo è infinito vale l'orizzonte che basta, a cui
    l'interpolazione tende. Il risultato supera sempre il precedente, che non basta: con `effect` uguale al suo effetto
    minimo è il primo numero rappresentabile dopo quell'orizzonte.
    """
    if effect <= limit:
        return math.inf
    horizons = sorted(minimum)
    if minimum[horizons[-1]] >= effect:
        return math.nan
    enough = next(k for k, horizon in enumerate(horizons) if minimum[horizon] < effect)
    after = horizons[enough]
    if enough == 0 or math.isinf(minimum[horizons[enough - 1]]):
        return float(after * period_weeks)
    before = horizons[enough - 1]
    share = math.log(minimum[before] / effect) / math.log(minimum[before] / minimum[after])
    return max(period_weeks * before * (after / before) ** share, math.nextafter(period_weeks * before, math.inf))
