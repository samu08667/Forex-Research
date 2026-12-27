"""Blocchi settimanali dentro i trimestri di validazione e loro statistiche.

Un blocco è un tratto di una o più settimane consecutive (settimana UTC dalla domenica 00:00) che non
attraversa il confine di un trimestre: i tratti tagliati dal confine restano blocchi parziali, anche
vuoti. Il modulo è generico, non dipende dai modelli: lavora su serie di valori per segnale e sugli
istanti di emissione. Le regole di calcolo stanno nell'ADR 0009, decisioni 2, 3 e 4.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

import numpy as np

from forex_prediction.walkforward import markdown_table

SEED = 42
N_SHUFFLES = 10_000
N_RESAMPLES = 10_000
BLOCK_WEEKS = (1, 2, 4)
PERCENTILE = 95.0
INTERVAL = (2.5, 97.5)

DAY_MS = 86_400_000
WEEK_MS = 7 * DAY_MS
# Il 1° gennaio 1970 è un giovedì: la domenica precedente cade 4 giorni prima dell'epoca.
_SUNDAY_SHIFT_MS = 4 * DAY_MS


@dataclass(frozen=True)
class BlockLayout:
    """Disposizione dei blocchi: inizio e trimestre di ciascuno, in ordine di tempo, e fine dell'ultimo."""

    weeks: int
    start_ms: np.ndarray
    quarter: np.ndarray
    end_ms: int

    @property
    def counts(self) -> list[int]:
        """Numero di blocchi per trimestre."""
        return np.bincount(self.quarter).tolist()


def _sunday_start(t: int) -> int:
    """Domenica 00:00 UTC della settimana che contiene l'istante `t` (millisecondi)."""
    return t - (t + _SUNDAY_SHIFT_MS) % WEEK_MS


def block_layout(boundaries: list[int], weeks: int) -> BlockLayout:
    """Blocchi di `weeks` settimane per i trimestri `[boundaries[q], boundaries[q + 1])`.

    In ogni trimestre i tratti settimanali iniziano al confine e a ogni domenica successiva; un blocco ne
    raggruppa `weeks` consecutivi, l'ultimo può averne meno. Un trimestre che inizia di domenica non ha un
    tratto parziale vuoto.
    """
    if weeks not in BLOCK_WEEKS:
        raise ValueError(f"durata dei blocchi {weeks} non prevista: {BLOCK_WEEKS}")
    starts: list[int] = []
    quarters: list[int] = []
    for q, (begin, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        sundays = range(_sunday_start(begin) + WEEK_MS, end, WEEK_MS)
        segments = [begin, *sundays]
        starts.extend(segments[::weeks])
        quarters.extend([q] * len(segments[::weeks]))
    return BlockLayout(weeks, np.array(starts, dtype=np.int64), np.array(quarters, dtype=np.int64), int(boundaries[-1]))


def assign_blocks(layout: BlockLayout, utc_ms: np.ndarray) -> np.ndarray:
    """Indice del blocco di ciascun istante; `ValueError` fuori da `[start_ms[0], end_ms)`."""
    utc_ms = np.asarray(utc_ms, dtype=np.int64)
    outside = (utc_ms < layout.start_ms[0]) | (utc_ms >= layout.end_ms)
    if outside.any():
        raise ValueError(f"{int(outside.sum())} istanti fuori dai trimestri di validazione")
    return (np.searchsorted(layout.start_ms, utc_ms, side="right") - 1).astype(np.int64)


def block_sums(values: np.ndarray, block: np.ndarray, n_blocks: int) -> tuple[np.ndarray, np.ndarray]:
    """Somma dei valori e numero di previsioni per blocco; un blocco senza segnali vale 0 e 0."""
    sums = np.bincount(block, weights=values, minlength=n_blocks)
    counts = np.bincount(block, minlength=n_blocks)
    return sums, counts


def block_contributions(values: np.ndarray, block: np.ndarray, n_blocks: int) -> np.ndarray:
    """Contributo di ogni blocco: somma degli scarti dei suoi valori dalla media dell'intera serie.

    Una serie vuota non ha media e nessun blocco ha valori: ogni contributo è zero.
    """
    if len(values) == 0:
        return np.zeros(n_blocks)
    sums, counts = block_sums(values, block, n_blocks)
    return sums - counts * values.mean()


def _correlation(first: np.ndarray, second: np.ndarray) -> float:
    """`np.corrcoef(first, second)[0, 1]`: le stesse operazioni nello stesso ordine, quindi gli stessi bit.

    Mancano solo i suoi controlli generici, che nei rimescolamenti costavano più del calcolo (ADR 0028, decisione 1).
    """
    x = np.stack((first, second))
    x -= x.mean(axis=1)[:, None]
    covariance = np.dot(x, x.T)
    covariance *= 1 / (x.shape[1] - 1)
    r = float(covariance[0, 1]) / math.sqrt(covariance[0, 0]) / math.sqrt(covariance[1, 1])
    return min(max(r, -1.0), 1.0)


def lag_correlation(contributions: np.ndarray, quarter: np.ndarray) -> float:
    """Correlazione di Pearson fra blocchi consecutivi, con le coppie dei trimestri messe insieme.

    Le coppie (k, k + 1) sono solo quelle dello stesso trimestre. `nan` con meno di due coppie o se uno
    dei due lati è esattamente costante.
    """
    same_quarter = quarter[:-1] == quarter[1:]
    first = contributions[:-1][same_quarter]
    second = contributions[1:][same_quarter]
    if len(first) < 2 or np.ptp(first) == 0 or np.ptp(second) == 0:
        return float("nan")
    return _correlation(first, second)


def max_abs_correlation(series: dict[str, np.ndarray], quarter: np.ndarray) -> tuple[float, tuple[str, ...]]:
    """Massimo dei valori assoluti delle correlazioni definite e nomi delle serie indefinite.

    Il massimo è `nan` se nessuna serie ha una correlazione definita.
    """
    defined: list[float] = []
    undefined: list[str] = []
    for name, contributions in series.items():
        r = lag_correlation(contributions, quarter)
        if np.isnan(r):
            undefined.append(name)
        else:
            defined.append(abs(r))
    return (max(defined) if defined else float("nan")), tuple(undefined)


class CheckOutcome(StrEnum):
    """Esito della verifica della dipendenza."""

    INDEPENDENT = "indipendente"
    DEPENDENT = "dipendente"
    INDETERMINATE = "indeterminato"


@dataclass(frozen=True)
class DependenceCheck:
    """Esito della verifica a una durata: massimo osservato, soglia dei rimescolamenti ed esito.

    `observed_max` è `nan` se non valutabile; `threshold` è `nan` se nessun rimescolamento ha un massimo
    definito.
    """

    weeks: int
    observed_max: float
    undefined_series: tuple[str, ...]
    defined_shuffles: int
    threshold: float
    outcome: CheckOutcome


def _threshold(maxima: np.ndarray) -> float:
    """95° percentile dei massimi rimescolati (interpolazione lineare, predefinita di numpy)."""
    return float(np.percentile(maxima, PERCENTILE))


def dependence_check(
    contributions: dict[str, np.ndarray], layout: BlockLayout, n_shuffles: int = N_SHUFFLES, seed: int = SEED
) -> DependenceCheck:
    """Verifica della dipendenza fra blocchi consecutivi (ADR 0009, decisione 5).

    Confronta il massimo osservato delle correlazioni con il 95° percentile dei massimi su `n_shuffles`
    rimescolamenti dei blocchi dentro ciascun trimestre. Un generatore `default_rng(seed)` nuovo per ogni
    chiamata; a ogni rimescolamento una permutazione per trimestre, in ordine, uguale per tutte le serie.
    Dipendente solo se il massimo osservato supera strettamente la soglia; indeterminato se il massimo
    osservato non è valutabile o nessun rimescolamento ne ha uno definito.
    """
    observed, undefined = max_abs_correlation(contributions, layout.quarter)
    counts = layout.counts
    offsets = np.cumsum([0, *counts[:-1]])
    rng = np.random.default_rng(seed)
    maxima: list[float] = []
    for _ in range(n_shuffles):
        order = np.concatenate([offset + rng.permutation(n) for offset, n in zip(offsets, counts)])
        shuffled, _ = max_abs_correlation({name: c[order] for name, c in contributions.items()}, layout.quarter)
        if not np.isnan(shuffled):
            maxima.append(shuffled)
    threshold = _threshold(np.array(maxima)) if maxima else float("nan")
    if np.isnan(observed) or not maxima:
        outcome = CheckOutcome.INDETERMINATE
    elif observed > threshold:
        outcome = CheckOutcome.DEPENDENT
    else:
        outcome = CheckOutcome.INDEPENDENT
    return DependenceCheck(layout.weeks, observed, undefined, len(maxima), threshold, outcome)


@dataclass(frozen=True)
class DurationChoice:
    """Durate scelte dalla scala 1, 2, 4 settimane, con le verifiche eseguite nell'ordine."""

    checks: tuple[DependenceCheck, ...]
    durations: tuple[int, ...]
    persists_at_max: bool


def choose_duration(check: Callable[[int], DependenceCheck]) -> DurationChoice:
    """Scala delle durate (ADR 0009, decisione 6): sale solo finché la verifica dà dipendenza.

    Indipendente: una durata. Indeterminato: la durata e la successiva. Dipendente: si sale; a 4 settimane
    la durata resta 4 qualunque sia l'esito e la dipendenza «persiste» solo se anche lì è dipendente.
    """
    first = check(1)
    if first.outcome == CheckOutcome.INDEPENDENT:
        return DurationChoice((first,), (1,), False)
    if first.outcome == CheckOutcome.INDETERMINATE:
        return DurationChoice((first,), (1, 2), False)
    second = check(2)
    if second.outcome == CheckOutcome.INDEPENDENT:
        return DurationChoice((first, second), (2,), False)
    if second.outcome == CheckOutcome.INDETERMINATE:
        return DurationChoice((first, second), (2, 4), False)
    last = check(4)
    return DurationChoice((first, second, last), (4,), last.outcome == CheckOutcome.DEPENDENT)


def duration_choice(
    series: dict[str, tuple[np.ndarray, np.ndarray]], boundaries: list[int], n_shuffles: int = N_SHUFFLES
) -> DurationChoice:
    """Durata comune a un gruppo di serie (ADR 0009, decisioni 4–6).

    Ogni voce di `series` è `(istanti UTC in ms, valori)`: gli istanti sono propri di ogni serie. Per ogni
    durata che la scala chiede, una disposizione sola, i blocchi e i contributi di ciascuna serie, poi la
    verifica della dipendenza su tutte insieme.
    """

    def check(weeks: int) -> DependenceCheck:
        layout = block_layout(boundaries, weeks)
        contributions = {
            name: block_contributions(values, assign_blocks(layout, utc_ms), len(layout.start_ms))
            for name, (utc_ms, values) in series.items()
        }
        return dependence_check(contributions, layout, n_shuffles)

    return choose_duration(check)


@dataclass(frozen=True)
class BlockInterval:
    """Intervallo al 95% della media di una serie, a una durata dei blocchi.

    `lower` e `upper` sono `nan` se nessuna estrazione è definita; `undefined` conta le estrazioni senza
    previsioni.
    """

    weeks: int
    mean: float
    lower: float
    upper: float
    undefined: int


def block_interval(
    values: np.ndarray,
    block: np.ndarray,
    layout: BlockLayout,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
    stratified: bool = False,
) -> BlockInterval:
    """Intervallo della media di `values` con ricampionamento a blocchi (ADR 0009, decisione 7).

    Un generatore `default_rng(seed)` nuovo per ogni chiamata. Senza strati, a ogni estrazione si ripescano
    con reinserimento tanti blocchi quanti sono tutti i blocchi dei trimestri; con `stratified=True`, per
    ciascun trimestre in ordine, tanti quanti ne ha. La statistica è la somma dei valori dei blocchi estratti
    diviso il numero delle loro previsioni, con le ripetizioni: indefinita (e contata) se non ne hanno.
    """
    n_blocks = len(layout.start_ms)
    sums, sizes = block_sums(values, block, n_blocks)
    counts = layout.counts
    offsets = np.cumsum([0, *counts[:-1]])
    rng = np.random.default_rng(seed)
    statistics: list[float] = []
    undefined = 0
    for _ in range(n_resamples):
        if stratified:
            drawn = np.concatenate([offset + rng.integers(0, n, size=n) for offset, n in zip(offsets, counts)])
        else:
            drawn = rng.integers(0, n_blocks, size=n_blocks)
        size = sizes[drawn].sum()
        if size == 0:
            undefined += 1
        else:
            statistics.append(float(sums[drawn].sum() / size))
    mean = float(values.mean()) if len(values) else float("nan")
    if not statistics:
        return BlockInterval(layout.weeks, mean, float("nan"), float("nan"), undefined)
    lower, upper = np.percentile(statistics, INTERVAL)
    return BlockInterval(layout.weeks, mean, float(lower), float(upper), undefined)


def interval_cells(interval: BlockInterval, digits: int) -> list[str]:
    """Media e limiti di un intervallo come celle di tabella, con `digits` decimali; un limite `nan` resta «nan».

    La usano le tabelle dei candidati (Brier, 5 decimali) e dei pip netti (4 decimali).
    """
    return [f"{value:.{digits}f}" for value in (interval.mean, interval.lower, interval.upper)]


def checks_table(checks: tuple[DependenceCheck, ...], digits: int) -> list[str]:
    """Righe del titolo «Verifiche della dipendenza:» e della tabella delle verifiche, con `digits` decimali.

    Una riga per verifica: settimane, massimo osservato, soglia, rimescolamenti definiti, serie indefinite
    (o «nessuna») ed esito. La usano le tabelle dei candidati (Brier) e dei pip netti.
    """
    header = ["Settimane", "Massimo osservato", "Soglia", "Rimescolamenti definiti", "Serie indefinite", "Esito"]
    rows = [
        [
            str(k.weeks),
            f"{k.observed_max:.{digits}f}",
            f"{k.threshold:.{digits}f}",
            str(k.defined_shuffles),
            ", ".join(k.undefined_series) or "nessuna",
            str(k.outcome),
        ]
        for k in checks
    ]
    return ["", "Verifiche della dipendenza:", "", *markdown_table(header, rows)]
