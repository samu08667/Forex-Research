"""Addestramento crescente e Brier del riferimento storico principale.

Il riferimento assegna a ogni previsione le frequenze complessive dei tre esiti nell'addestramento
precedente al trimestre: i soli esempi con esito osservabile strettamente prima delle 00:00 UTC del
confine. Il Brier di un segnale è la somma dei tre errori quadratici, poi si fa la media sui segnali.

Il secondo riferimento usa le frequenze degli esempi di addestramento emessi nella stessa fascia di
quattro ore UTC del segnale (sei fasce fisse dalle 00:00, inizio incluso e fine esclusa), con lo stesso
limite di osservabilità degli esiti.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np

from forex_prediction.outcomes import Outcome, SignalOutcomes
from forex_prediction.trading_calendar import H4_MS

DAY_MS = 86_400_000
N_BANDS = 6


def utc_ms(text: str) -> int:
    """Testo ISO 8601 senza fuso letto come UTC -> millisecondi."""
    return round(datetime.fromisoformat(text).replace(tzinfo=timezone.utc).timestamp() * 1000)


# Inizio dei quattro trimestri di validazione e fine dello sviluppo (1 agosto 2025, escluso).
QUARTER_STARTS_UTC = [
    utc_ms(d)
    for d in (
        "2024-08-01T00:00:00",
        "2024-11-01T00:00:00",
        "2025-02-01T00:00:00",
        "2025-05-01T00:00:00",
        "2025-08-01T00:00:00",
    )
]
DEV_END_MS = QUARTER_STARTS_UTC[-1]  # fine dello sviluppo, escluso
# Fine del test predittivo (1 febbraio 2026, escluso) e suoi confini: un solo periodo dopo lo sviluppo.
TEST_END_MS = utc_ms("2026-02-01T00:00:00")
TEST_BOUNDARIES = [DEV_END_MS, TEST_END_MS]
# Fine del test economico: un millisecondo dopo l'ultimo tick (28 luglio 2026, 20:58:58.886 UTC), escluso. Un segnale
# è ammesso se la scadenza (4 ore dopo) cade entro l'ultimo tick (ADR 0016, decisione 2: `grid_signals` con `end_ms`).
ECONOMIC_END_MS = utc_ms("2026-07-28T20:58:58.887")
ECONOMIC_BOUNDARIES = [TEST_END_MS, ECONOMIC_END_MS]


@dataclass(frozen=True)
class TrainingSet:
    n: int
    counts: tuple[int, int, int]  # superiore, inferiore, scadenza
    pending: int  # emessi prima del confine con esito non ancora noto


@dataclass(frozen=True)
class QuarterReport:
    quarter_start_ms: int
    n: int
    counts: tuple[int, int, int]
    training: TrainingSet
    brier: float  # nan senza segnali


def training_rows(outcomes: SignalOutcomes, boundary_ms: int) -> np.ndarray:
    """Righe del riferimento storico al confine: esito non indeterminato e noto strettamente prima di `boundary_ms`."""
    observable = outcomes.outcome != Outcome.INDETERMINATE
    return observable & (outcomes.known_ms < boundary_ms)


def training_set(outcomes: SignalOutcomes, boundary_ms: int) -> TrainingSet:
    """Esempi con esito osservabile strettamente prima di `boundary_ms`; ogni esempio pesa uno."""
    observable = outcomes.outcome != Outcome.INDETERMINATE
    known = training_rows(outcomes, boundary_ms)
    pending = observable & (outcomes.signal_ms < boundary_ms) & (outcomes.known_ms >= boundary_ms)
    counts = tuple(int((known & (outcomes.outcome == o)).sum()) for o in (Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY))
    return TrainingSet(int(known.sum()), counts, int(pending.sum()))


def frequencies(ts: TrainingSet) -> np.ndarray:
    """Frequenze non arrotondate dei tre esiti."""
    return np.array(ts.counts, dtype=np.int64) / ts.n


def signal_errors(probabilities: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Somma dei tre errori quadratici di ogni segnale, tra probabilità e indicatori dell'esito.

    `probabilities` ha forma `(3,)`, le stesse per tutti i segnali, oppure `(n, 3)`, una riga per segnale.
    """
    return ((probabilities - np.eye(3)[labels]) ** 2).sum(axis=1)


def brier_reference(freqs: np.ndarray, labels: np.ndarray) -> float:
    """Media sui segnali della somma dei tre errori quadratici tra probabilità e indicatori dell'esito."""
    return float(signal_errors(np.asarray(freqs, dtype=float), np.asarray(labels, dtype=np.int64)).mean())


def validation_report(outcomes: SignalOutcomes) -> tuple[list[QuarterReport], float]:
    """Brier per trimestre (segnali attribuiti al trimestre di emissione) e complessivo pesato per segnale."""
    reports: list[QuarterReport] = []
    total_error, total_n = 0.0, 0
    for start, end in zip(QUARTER_STARTS_UTC[:-1], QUARTER_STARTS_UTC[1:]):
        training = training_set(outcomes, start)
        sel = (outcomes.signal_ms >= start) & (outcomes.signal_ms < end) & (outcomes.outcome != Outcome.INDETERMINATE)
        labels = outcomes.outcome[sel].astype(np.int64)
        errors = signal_errors(frequencies(training), labels)
        counts = tuple(int((labels == o).sum()) for o in (0, 1, 2))
        reports.append(
            QuarterReport(
                start, int(sel.sum()), counts, training, float(errors.mean()) if len(errors) else float("nan")
            )
        )
        total_error += float(errors.sum())
        total_n += len(errors)
    return reports, total_error / total_n


def hour_band(signal_ms: np.ndarray) -> np.ndarray:
    """Fascia UTC di emissione, da 0 (00:00-04:00) a 5 (20:00-24:00)."""
    return (np.asarray(signal_ms, dtype=np.int64) % DAY_MS) // H4_MS


def subset_outcomes(outcomes: SignalOutcomes, mask: np.ndarray) -> SignalOutcomes:
    """Esiti dei soli segnali selezionati da `mask`, nello stesso ordine."""
    return SignalOutcomes(
        outcomes.signal_ms[mask], outcomes.outcome[mask], outcomes.known_ms[mask], outcomes.touch_on_first_quote[mask]
    )


def band_training_sets(outcomes: SignalOutcomes, boundary_ms: int) -> list[TrainingSet]:
    """Addestramento di ciascuna delle sei fasce: esiti noti strettamente prima di `boundary_ms`."""
    band = hour_band(outcomes.signal_ms)
    return [training_set(subset_outcomes(outcomes, band == b), boundary_ms) for b in range(N_BANDS)]


def reference_probabilities(outcomes: SignalOutcomes, boundary_ms: int, signal_ms: np.ndarray) -> np.ndarray:
    """Probabilità `(n, 3)` del riferimento principale per i segnali `signal_ms`, addestrato a `boundary_ms`.

    Ogni segnale riceve le frequenze dei tre esiti fra gli esempi con esito noto strettamente prima del confine.
    """
    return np.tile(frequencies(training_set(outcomes, boundary_ms)), (len(signal_ms), 1))


def _band_frequencies(training: list[TrainingSet]) -> np.ndarray:
    """Frequenze `(6, 3)` delle fasce, `nan` per una fascia senza esempi."""
    return np.array([frequencies(t) if t.n else np.full(3, np.nan) for t in training])


def band_reference_probabilities(outcomes: SignalOutcomes, boundary_ms: int, signal_ms: np.ndarray) -> np.ndarray:
    """Probabilità `(n, 3)` del riferimento per fascia oraria per i segnali `signal_ms`, addestrato a `boundary_ms`.

    Ogni segnale riceve le frequenze degli esempi della propria fascia con esito noto strettamente prima
    del confine. Una fascia con segnali e senza esempi di addestramento non ha un riferimento: `ValueError`.
    """
    training = band_training_sets(outcomes, boundary_ms)
    band = hour_band(signal_ms)
    missing = sorted({int(b) for b in band} & {b for b, t in enumerate(training) if t.n == 0})
    if missing:
        raise ValueError(f"fasce senza esempi di addestramento al confine {boundary_ms}: {missing}")
    return _band_frequencies(training)[band]


@dataclass(frozen=True)
class BandQuarterReport:
    quarter_start_ms: int
    training: list[TrainingSet]  # una per fascia
    probabilities: np.ndarray  # (6, 3): superiore, inferiore, scadenza per fascia (nan senza esempi)
    n: int
    brier: float  # nan senza segnali


def band_validation_report(outcomes: SignalOutcomes) -> tuple[list[BandQuarterReport], float]:
    """Brier del riferimento per fascia oraria per trimestre e complessivo pesato per segnale.

    Ogni segnale riceve le frequenze della propria fascia (`band_reference_probabilities`). Una fascia con
    segnali di validazione e senza esempi di addestramento non ha un riferimento: `ValueError`.
    """
    reports: list[BandQuarterReport] = []
    total_error, total_n = 0.0, 0
    for start, end in zip(QUARTER_STARTS_UTC[:-1], QUARTER_STARTS_UTC[1:]):
        training = band_training_sets(outcomes, start)
        sel = (outcomes.signal_ms >= start) & (outcomes.signal_ms < end) & (outcomes.outcome != Outcome.INDETERMINATE)
        labels = outcomes.outcome[sel].astype(np.int64)
        errors = signal_errors(band_reference_probabilities(outcomes, start, outcomes.signal_ms[sel]), labels)
        reports.append(
            BandQuarterReport(
                start,
                training,
                _band_frequencies(training),
                int(sel.sum()),
                float(errors.mean()) if len(errors) else float("nan"),
            )
        )
        total_error += float(errors.sum())
        total_n += len(errors)
    return reports, total_error / total_n
