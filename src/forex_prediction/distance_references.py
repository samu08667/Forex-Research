"""Riferimenti con la distanza: frequenze degli esiti per classe di distanza, sola o incrociata con la fascia oraria.

Servono al confronto retrospettivo dell'issue #57 e non entrano nella classifica (ADR 0027, decisioni 4 e 5).
Come i due riferimenti di `brier.py`, usano i soli esempi con esito noto strettamente prima del confine
(`training_rows`), sia per i bordi delle classi sia per le frequenze.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from forex_prediction.brier import N_BANDS, hour_band, training_rows
from forex_prediction.outcomes import SignalOutcomes


@dataclass(frozen=True)
class DistanceReference:
    """Un riferimento con la distanza a un confine: probabilità, bordi delle classi ed esempi di ogni cella."""

    probabilities: np.ndarray  # (n, 3): superiore, inferiore, scadenza dei segnali da valutare
    edges: np.ndarray  # i bordi interni, uno meno delle classi
    cells: np.ndarray  # esempi di addestramento, (classi, 6) con le fasce, (classi, 1) senza
    evaluated_cells: np.ndarray  # (n,): esempi della cella di ogni segnale da valutare


def distance_edges(distances: np.ndarray, n_bins: int) -> np.ndarray:
    """Bordi interni di `n_bins` classi: i quantili `k / n_bins`, con l'interpolazione lineare predefinita di numpy."""
    return np.quantile(distances, np.arange(1, n_bins) / n_bins)


def distance_bin(edges: np.ndarray, distances: np.ndarray) -> np.ndarray:
    """Classe di ogni distanza, da 0: inizio incluso e fine esclusa, classi estreme aperte.

    Una distanza uguale a un bordo va nella classe superiore; fra due bordi coincidenti la classe resta vuota.
    """
    return np.searchsorted(edges, distances, side="right")


def distance_reference(
    outcomes: SignalOutcomes,
    distance_pips: np.ndarray,
    boundary_ms: int,
    evaluated: np.ndarray,
    n_bins: int,
    by_band: bool,
) -> DistanceReference:
    """Il riferimento per distanza al confine `boundary_ms`, o per fascia e distanza con `by_band=True`.

    `distance_pips` segue l'ordine di `outcomes` ed `evaluated` ne seleziona i segnali da valutare. I bordi sono gli
    stessi per tutte le fasce. Nessun ripiego: `ValueError` se un segnale cade in una cella senza esempi.
    """
    if len(distance_pips) != len(outcomes.signal_ms):
        raise ValueError(f"{len(distance_pips)} distanze per {len(outcomes.signal_ms)} segnali")
    training = training_rows(outcomes, boundary_ms)
    if not training.any():
        raise ValueError(f"nessun esempio di addestramento al confine {boundary_ms}")
    edges = distance_edges(distance_pips[training], n_bins)
    bins = distance_bin(edges, distance_pips)
    band = hour_band(outcomes.signal_ms) if by_band else np.zeros(len(bins), dtype=np.int64)
    counts = np.zeros((n_bins, N_BANDS if by_band else 1, 3), dtype=np.int64)
    np.add.at(counts, (bins[training], band[training], outcomes.outcome[training]), 1)
    cells = counts.sum(axis=2)
    own, own_band = bins[evaluated], band[evaluated]
    evaluated_cells = cells[own, own_band]
    empty = evaluated_cells == 0
    if empty.any():
        found = sorted({(int(c), int(b)) for c, b in zip(own[empty], own_band[empty])})
        names = ", ".join(f"(classe {c}, fascia {b if by_band else 'tutte'})" for c, b in found)
        raise ValueError(f"celle senza esempi di addestramento al confine {boundary_ms}: {names}")
    return DistanceReference(counts[own, own_band] / evaluated_cells[:, None], edges, cells, evaluated_cells)
