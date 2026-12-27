"""Confronti predittivi fra candidati, versioni con trend e riferimenti (issue #57, ADR 0027).

Ogni confronto è la serie `Brier_A − Brier_B` sugli stessi segnali: una media positiva favorisce B. Gli intervalli
sono quelli esistenti (`paired_comparison`), sempre a 1, 2 e 4 settimane. Il livello di ogni riga separa il
confronto primario e quelli fissati prima del test dai retrospettivi. Nessun confronto cambia la classifica o la
scelta delle versioni. Le tabelle sono in inglese, come il resoconto in `docs/research/`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from forex_prediction.blocks import BLOCK_WEEKS, block_layout, interval_cells
from forex_prediction.brier import (
    N_BANDS,
    band_reference_probabilities,
    hour_band,
    reference_probabilities,
    signal_errors,
)
from forex_prediction.distance_references import distance_reference
from forex_prediction.outcomes import SignalOutcomes
from forex_prediction.predictive_test import INCOMPLETE, PairedComparison, outcome_contributions, paired_comparison
from forex_prediction.version_choice import FAMILIES
from forex_prediction.walkforward import markdown_table, validation_mask

# Livelli di un confronto (ADR 0027, decisione 2).
PRIMARY = "primary"  # riferimento principale meno candidato, sul test predittivo
SECONDARY = "pre-specified secondary"  # base meno trend dei candidati secondari, sul test predittivo
SELECTION = "selection rule"  # base meno trend in validazione, la regola che ha scelto le versioni
RETROSPECTIVE = "retrospective"

OVERALL, BAND = "overall", "band"

# Istanti, esiti e probabilità `(n, 3)` di un previsore.
Forecast = tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class AlignedScores:
    """Previsori di un periodo sugli stessi segnali: probabilità ed errore di ogni segnale, per nome."""

    boundaries: list[int]
    signal_ms: np.ndarray
    labels: np.ndarray
    probabilities: dict[str, np.ndarray]
    errors: dict[str, np.ndarray]


def aligned_scores(forecasts: dict[str, Forecast], boundaries: list[int]) -> AlignedScores:
    """Mette insieme i previsori di un periodo; `ValueError` se istanti, esiti o lunghezze non coincidono."""
    first, (signal_ms, labels, _) = next(iter(forecasts.items()))
    for name, (instants, outcomes, probabilities) in forecasts.items():
        if not np.array_equal(instants, signal_ms):
            raise ValueError(f"{name}: signal times differ from {first}")
        if not np.array_equal(outcomes, labels):
            raise ValueError(f"{name}: outcomes differ from {first}")
        if len(probabilities) != len(signal_ms):
            raise ValueError(f"{name}: {len(probabilities)} forecasts for {len(signal_ms)} signals")
    found = {name: probabilities for name, (_, _, probabilities) in forecasts.items()}
    errors = {name: signal_errors(p, labels) for name, p in found.items()}
    return AlignedScores(boundaries, signal_ms, labels, found, errors)


@dataclass(frozen=True)
class ReferenceCells:
    """Diagnostica di un riferimento con la distanza a un confine."""

    name: str
    boundary_ms: int
    distinct_edges: int
    smallest_cell: int  # esempi della più piccola cella con segnali da valutare


def reference_forecasts(
    outcomes: SignalOutcomes, distance_pips: np.ndarray, boundaries: list[int], bin_counts: tuple[int, ...]
) -> tuple[dict[str, Forecast], list[ReferenceCells]]:
    """I due riferimenti originali e, per ogni numero di classi, i due con la distanza, periodo per periodo.

    I segnali da valutare sono quelli di `validation_mask`; ogni periodo usa il proprio confine per bordi e frequenze.
    """
    periods = [(start, validation_mask(outcomes, start, end)) for start, end in zip(boundaries[:-1], boundaries[1:])]
    parts = {
        OVERALL: [reference_probabilities(outcomes, start, outcomes.signal_ms[mask]) for start, mask in periods],
        BAND: [band_reference_probabilities(outcomes, start, outcomes.signal_ms[mask]) for start, mask in periods],
    }
    cells = []
    for n_bins in bin_counts:
        for name, by_band in ((f"distance ({n_bins} bins)", False), (f"band x distance ({n_bins} bins)", True)):
            parts[name] = []
            for start, mask in periods:
                ref = distance_reference(outcomes, distance_pips, start, mask, n_bins, by_band)
                parts[name].append(ref.probabilities)
                cells.append(ReferenceCells(name, start, len(np.unique(ref.edges)), int(ref.evaluated_cells.min())))
    signal_ms = np.concatenate([outcomes.signal_ms[mask] for _, mask in periods])
    labels = np.concatenate([outcomes.outcome[mask] for _, mask in periods]).astype(np.int64)
    return {name: (signal_ms, labels, np.concatenate(p)) for name, p in parts.items()}, cells


@dataclass(frozen=True)
class Comparison:
    """`left` meno `right`: gli intervalli alle tre durate e il livello di ciascuno."""

    left: str
    right: str
    levels: tuple[str, ...]
    blocks: tuple[int, ...]  # blocchi della disposizione, anche vuoti
    paired: PairedComparison


def compare(scores: AlignedScores, left: str, right: str, level: str, planned: tuple[int, ...] = ()) -> Comparison:
    """Confronto `left − right`; `level` vale per le sole durate `planned`, le altre sono retrospettive."""
    values = scores.errors[left] - scores.errors[right]
    readings = (f"favors {right}", "inconclusive", f"favors {left}")
    paired = paired_comparison(
        f"{left} minus {right}", values, scores.signal_ms, BLOCK_WEEKS, readings, scores.boundaries
    )
    levels = tuple(level if weeks in planned else RETROSPECTIVE for weeks in BLOCK_WEEKS)
    blocks = tuple(len(block_layout(scores.boundaries, weeks).start_ms) for weeks in BLOCK_WEEKS)
    return Comparison(left, right, levels, blocks, paired)


def pair_comparisons(
    scores: AlignedScores,
    primary: bool,
    trend_pairs: Sequence[tuple[str, str, str]] = (),
    planned: tuple[int, ...] = (),
) -> list[Comparison]:
    """I confronti di un periodo: riferimento principale meno candidati, base meno trend, poi gli altri.

    `primary` dice se il primo gruppo è il confronto primario (solo sul test predittivo); `trend_pairs` sono le
    terne (base, trend, livello); `planned` le durate fissate in validazione.
    """
    logistic, boosting, mlp = FAMILIES
    pairs = [(OVERALL, family, PRIMARY if primary else RETROSPECTIVE) for family in FAMILIES]
    pairs += trend_pairs
    others = [(boosting, mlp), (logistic, mlp), (logistic, boosting), *((BAND, f) for f in FAMILIES), (OVERALL, BAND)]
    pairs += [(left, right, RETROSPECTIVE) for left, right in others]
    return [compare(scores, left, right, level, planned) for left, right, level in pairs]


def score_table(scores: AlignedScores) -> str:
    """Brier medio non arrotondato e i tre contributi di ogni previsore."""
    rows = [
        [
            name,
            str(len(scores.labels)),
            repr(float(scores.errors[name].mean())),
            *(f"{v:.5f}" for v in outcome_contributions(p, scores.labels)),
        ]
        for name, p in scores.probabilities.items()
    ]
    return "\n".join(markdown_table(["Forecast", "Signals", "Brier", "Upper", "Lower", "Expiry"], rows))


def comparison_table(comparisons: list[Comparison]) -> str:
    """Una riga per confronto e durata: livello, blocchi, media, limiti, estrazioni indefinite e lettura."""
    rows = [
        [
            c.paired.name,
            level,
            str(interval.weeks),
            str(blocks),
            *interval_cells(interval, 5),
            str(interval.undefined),
            "incomplete" if reading == INCOMPLETE else reading,
        ]
        for c in comparisons
        for level, blocks, interval, reading in zip(c.levels, c.blocks, c.paired.intervals, c.paired.readings)
    ]
    header = ["Difference", "Level", "Weeks", "Blocks", "Mean", "Lower", "Upper", "Undefined draws", "Reading"]
    return "\n".join(markdown_table(header, rows))


def band_table(scores: AlignedScores) -> str:
    """Segnali e Brier medio di ogni previsore nelle sei fasce UTC; «nan» in una fascia senza segnali."""
    band = hour_band(scores.signal_ms)
    rows = []
    for b in range(N_BANDS):
        own = band == b
        briers = [f"{e[own].mean():.5f}" if own.any() else "nan" for e in scores.errors.values()]
        rows.append([f"{4 * b:02d}-{4 * b + 4:02d}", str(int(own.sum())), *briers])
    return "\n".join(markdown_table(["UTC band", "Signals", *scores.errors], rows))
