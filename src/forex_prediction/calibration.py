"""Movimento, direzione e confidenza delle previsioni a tre esiti (issue #58).

Una previsione è una riga `(superiore, inferiore, scadenza)` di probabilità, nell'ordine di `Outcome`. Il
movimento è la probabilità di un tocco, U + L; la direzione è la quota superiore U / (U + L); la confidenza
direzionale è la maggiore delle due quote. Qui stanno i soli calcoli: tabelle e resoconto sono di chi chiama.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from forex_prediction.block_draws import block_draws, draw_interval, draw_means
from forex_prediction.blocks import BLOCK_WEEKS, assign_blocks, block_layout
from forex_prediction.brier import DAY_MS, N_BANDS, hour_band
from forex_prediction.distance_references import distance_bin, distance_edges
from forex_prediction.outcomes import Outcome
from forex_prediction.predictive_test import PairedComparison, interval_reading
from forex_prediction.trading_calendar import H4_MS

CLASS_EDGES = (0.52, 0.55, 0.60, 0.70)  # bordi interni delle classi di confidenza
N_FIFTHS = 5
HIGH_CONFIDENCE = 0.55


@dataclass(frozen=True)
class Sides:
    """Il lato chiamato e quello osservato, una riga per segnale, scadenze comprese."""

    touch: np.ndarray  # bool
    upper_first: np.ndarray  # bool
    defined: np.ndarray  # bool: U + L > 0
    upper_share: np.ndarray  # U / (U + L), nan se non definita
    confidence: np.ndarray  # max(U, L) / (U + L), nan se non definita
    called_up: np.ndarray  # bool: U > L
    tied: np.ndarray  # bool: U == L, con somma positiva
    correct: np.ndarray  # bool: tocco, chiamata non pari e lato giusto


@dataclass(frozen=True)
class Matched:
    """I tocchi scelti a confronto con gli altri dello stesso giorno UTC e fascia oraria."""

    selected: int  # tocchi scelti
    matched: int  # quelli in una cella con almeno un altro tocco
    cells: int
    selected_rate: float  # quota di superiore per prima fra gli abbinati
    other_rate: float  # pesata con i tocchi scelti di ogni cella


def sides(probabilities: np.ndarray, labels: np.ndarray) -> Sides:
    """Lato chiamato, confidenza ed esito di ogni segnale; con U + L = 0 non c'è direzione."""
    upper, lower = probabilities[:, Outcome.UPPER], probabilities[:, Outcome.LOWER]
    total = upper + lower
    defined = total > 0
    missing = np.full(len(total), np.nan)
    upper_share = np.divide(upper, total, out=missing.copy(), where=defined)
    confidence = np.divide(np.maximum(upper, lower), total, out=missing, where=defined)
    touch = labels != Outcome.EXPIRY
    upper_first = labels == Outcome.UPPER
    called_up = upper > lower
    tied = (upper == lower) & defined
    correct = touch & defined & ~tied & (called_up == upper_first)
    return Sides(touch, upper_first, defined, upper_share, confidence, called_up, tied, correct)


def movement_errors(probabilities: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Errore quadratico di U + L rispetto al tocco, su tutti i segnali."""
    total = probabilities[:, Outcome.UPPER] + probabilities[:, Outcome.LOWER]
    return (total - (labels != Outcome.EXPIRY)) ** 2


def direction_errors(s: Sides) -> np.ndarray:
    """Errore quadratico di U / (U + L) rispetto a «superiore per prima»; `nan` fuori dai tocchi con U + L > 0."""
    return np.where(s.touch, (s.upper_share - s.upper_first) ** 2, np.nan)


def confidence_fifths(confidence: np.ndarray, groups: np.ndarray | None = None) -> np.ndarray:
    """Quinto di confidenza di ogni segnale, da 0 a 4; -1 se la confidenza è `nan`.

    I bordi sono i quantili delle confidenze definite, di tutti i segnali o, con `groups`, di ogni gruppo
    per conto suo. Una confidenza uguale a un bordo va nel quinto superiore (`distance_bin`).
    """
    if groups is None:
        groups = np.zeros(len(confidence), dtype=np.int64)
    defined = ~np.isnan(confidence)
    fifths = np.full(len(confidence), -1)
    for group in np.unique(groups[defined]):
        rows = defined & (groups == group)
        fifths[rows] = distance_bin(distance_edges(confidence[rows], N_FIFTHS), confidence[rows])
    return fifths


def confidence_class(confidence: np.ndarray) -> np.ndarray:
    """Classe di confidenza da 0 a 4 sui bordi `CLASS_EDGES`, inizio incluso; -1 se `nan`."""
    return np.where(np.isnan(confidence), -1, distance_bin(np.array(CLASS_EDGES), confidence))


def high_confidence_upper(s: Sides) -> np.ndarray:
    """I segnali chiamati verso l'alto con confidenza almeno `HIGH_CONFIDENCE`, scadenze comprese."""
    return s.called_up & (s.confidence >= HIGH_CONFIDENCE)


def non_overlapping(signal_ms: np.ndarray, selected: np.ndarray) -> np.ndarray:
    """I segnali scelti con finestre di quattro ore che non si sovrappongono.

    In ordine di tempo si tiene un segnale scelto a `t` e si saltano quelli fino a `t + 4 h` inclusa, perché
    l'esito comprende la scadenza.
    """
    kept = np.zeros(len(signal_ms), dtype=bool)
    rows = np.flatnonzero(selected)
    end_ms = None
    for row in rows[np.argsort(signal_ms[rows])]:
        if end_ms is None or signal_ms[row] > end_ms:
            kept[row] = True
            end_ms = signal_ms[row] + H4_MS
    return kept


def matched_rates(signal_ms: np.ndarray, selected: np.ndarray, others: np.ndarray, upper_first: np.ndarray) -> Matched:
    """Quota di superiore per prima dei tocchi scelti e degli altri, nelle celle giorno UTC × fascia oraria.

    `selected` e `others` sono maschere di soli tocchi. Contano le celle con almeno un tocco di entrambi; la
    quota degli altri è la media delle quote di cella, pesata con i tocchi scelti della cella.
    """
    cell = signal_ms // DAY_MS * N_BANDS + hour_band(signal_ms)
    _, index = np.unique(cell, return_inverse=True)
    n_selected = np.bincount(index, weights=selected)
    n_others = np.bincount(index, weights=others)
    both = (n_selected > 0) & (n_others > 0)
    total = int(selected.sum())
    matched = int(n_selected[both].sum())
    if not matched:
        return Matched(total, 0, 0, float("nan"), float("nan"))
    selected_up = np.bincount(index, weights=selected & upper_first)[both]
    other_share = np.bincount(index, weights=others & upper_first)[both] / n_others[both]
    return Matched(
        total,
        matched,
        int(both.sum()),
        float(selected_up.sum() / matched),
        float((n_selected[both] * other_share).sum() / matched),
    )


def block_difference(
    name: str,
    statistic: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
    observed: float,
    values: np.ndarray,
    signal_ms: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    readings: tuple[str, str, str],
    boundaries: list[int],
) -> PairedComparison:
    """Differenza fra la statistica di `values[first]` e quella di `values[second]`, con intervallo e lettura.

    `statistic` dà un valore per estrazione, come `draw_means` e `draw_totals`; `observed` è la differenza osservata.
    Per ogni durata di `BLOCK_WEEKS` i due gruppi usano le stesse estrazioni di `block_draws`. Con `observed` a `nan`
    ogni estrazione è indefinita e il confronto è incompleto.
    """
    intervals = []
    for weeks in BLOCK_WEEKS:
        layout = block_layout(boundaries, weeks)
        block = assign_blocks(layout, signal_ms)
        draws = block_draws(layout)
        difference = statistic(draws, values[first], block[first]) - statistic(draws, values[second], block[second])
        if np.isnan(observed):
            difference = np.full(len(draws), np.nan)
        intervals.append(draw_interval(weeks, observed, difference))
    found = tuple(interval_reading(i, readings) for i in intervals)
    return PairedComparison(name, tuple(intervals), found, len(set(found)) > 1)


def group_difference(
    name: str,
    values: np.ndarray,
    signal_ms: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    readings: tuple[str, str, str],
    boundaries: list[int],
) -> PairedComparison:
    """Media di `values[first]` meno media di `values[second]`, con intervallo e lettura per ogni durata.

    Le estrazioni sono quelle di `block_difference`. I valori fuori dai due gruppi non contano. Un gruppo vuoto lascia
    la media `nan` e il confronto incompleto.
    """
    observed = float(values[first].mean() - values[second].mean()) if first.any() and second.any() else float("nan")
    return block_difference(name, draw_means, observed, values, signal_ms, first, second, readings, boundaries)
