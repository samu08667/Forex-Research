"""Dove sta il vantaggio della MLP sulla fascia oraria: divisioni nel tempo, profilo e terzi di distanza (issue #61).

Il vantaggio è il Brier della fascia meno quello della rete, segnale per segnale: positivo favorisce la rete
(ADR 0027, decisione 1). Qui stanno i soli calcoli, su previsioni già archiviate. Ogni lettura è retrospettiva ed
esplorativa; le date economiche servono solo a diagnosticare le previsioni.
"""

from dataclasses import dataclass

import numpy as np

from forex_prediction.analysis_archive import ECONOMIC, PREDICTIVE, VALIDATION, Columns
from forex_prediction.blocks import assign_blocks, block_layout
from forex_prediction.brier import DAY_MS, DEV_END_MS, ECONOMIC_END_MS, QUARTER_STARTS_UTC, TEST_END_MS, utc_ms
from forex_prediction.calibration_tables import (
    PERIOD_BOUNDARIES,
    mean_or_nan,
    outcome_counts,
    period_scores,
    utc_day,
    utc_end,
)
from forex_prediction.distance_references import distance_bin
from forex_prediction.input_study import StudyKey, study_scores
from forex_prediction.input_study_checks import FULL
from forex_prediction.outcomes import Outcome
from forex_prediction.predictive_comparisons import BAND, OVERALL, AlignedScores, aligned_scores
from forex_prediction.simple_rules import HOUR_MS

MLP, WITHOUT_DISTANCE = "mlp", "without distance"  # la rete con tutte le feature e quella senza la distanza
N_THIRDS = 3
# Tagli dei trimestri, fine esclusa. Quelli interni ai due test proseguono la cadenza di tre mesi e sono solo
# descrittivi: non sono confini di addestramento né di ricampionamento, che restano `PERIOD_BOUNDARIES`.
QUARTER_CUTS = {
    VALIDATION: QUARTER_STARTS_UTC,
    PREDICTIVE: [DEV_END_MS, utc_ms("2025-11-01T00:00:00"), TEST_END_MS],
    ECONOMIC: [TEST_END_MS, utc_ms("2026-05-01T00:00:00"), ECONOMIC_END_MS],
}

Groups = list[tuple[str, np.ndarray]]  # etichetta e maschera dei segnali


@dataclass(frozen=True)
class GapSample:
    """Un periodo: i due riferimenti e le due reti sugli stessi segnali, con distanza e variazione M15 al segnale."""

    scores: AlignedScores
    distance_pips: np.ndarray
    change_pips: np.ndarray


@dataclass(frozen=True)
class GroupScore:
    """Fascia e rete su un gruppo di segnali; un gruppo vuoto ha Brier e differenza `nan`."""

    label: str
    signals: int
    touches: int
    band_brier: float
    model_brier: float
    difference: float  # fascia meno rete
    contribution: float  # somma delle differenze del gruppo, divisa per i segnali di tutto il campione


@dataclass(frozen=True)
class Profile:
    """Esiti, volatilità e distanza di un gruppo di segnali."""

    signals: int
    outcomes: tuple[int, int, int]  # superiore, inferiore, scadenza
    touches: int
    touch_weeks: int  # blocchi di una settimana con almeno un tocco
    volatility_pips: float  # deviazione standard campionaria della variazione M15, `nan` con meno di due segnali
    mean_distance_pips: float


def gap_sample(forecasts: Columns, study: Columns, period: str, seed: int) -> GapSample:
    """I segnali valutabili di un periodo: riferimenti da `FORECASTS`, reti con seme `seed` da `STUDY`.

    `ValueError` se istanti o esiti dei due archivi non coincidono (`aligned_scores`): distanza e variazione, lette
    dalle righe della fascia, seguono quindi l'ordine dei segnali di `scores`.
    """
    boundaries = PERIOD_BOUNDARIES[period]
    references = period_scores(forecasts, period)
    keys = {MLP: StudyKey(MLP, FULL, seed), WITHOUT_DISTANCE: StudyKey(MLP, WITHOUT_DISTANCE, seed)}
    networks = study_scores(study, period, boundaries, keys)
    series = {
        name: (source.signal_ms, source.labels, source.probabilities[name])
        for source, names in ((references, (OVERALL, BAND)), (networks, keys))
        for name in names
    }
    rows = (forecasts["period"] == period) & (forecasts["forecast"] == BAND)
    return GapSample(
        aligned_scores(series, boundaries), forecasts["distance_pips"][rows], forecasts["m15_change_pips"][rows]
    )


def advantage(scores: AlignedScores, name: str) -> np.ndarray:
    """Errore della fascia meno errore di `name`, segnale per segnale: positivo favorisce `name`."""
    return scores.errors[BAND] - scores.errors[name]


def cut_groups(signal_ms: np.ndarray, cuts: list[int]) -> Groups:
    """I tratti `[taglio, taglio successivo)` con segnali; un segnale fuori dai tagli non ha gruppo."""
    groups = [
        (f"{utc_day(start)} to {utc_end(end)}", (signal_ms >= start) & (signal_ms < end))
        for start, end in zip(cuts[:-1], cuts[1:])
    ]
    return [(label, rows) for label, rows in groups if rows.any()]


def month_groups(signal_ms: np.ndarray) -> Groups:
    """I mesi UTC con segnali, «AAAA-MM»: lo stesso mese di due anni resta distinto."""
    months = signal_ms.astype("datetime64[ms]").astype("datetime64[M]")
    return [(str(month), months == month) for month in np.unique(months)]


def hour_groups(signal_ms: np.ndarray) -> Groups:
    """Le ore UTC del giorno con segnali, da «00» a «23», su tutti i giorni insieme."""
    hours = signal_ms % DAY_MS // HOUR_MS
    return [(f"{hour:02d}", hours == hour) for hour in np.unique(hours)]


def group_scores(scores: AlignedScores, name: str, groups: Groups) -> list[GroupScore]:
    """Una riga per gruppo; i contributi si sommano alla differenza media di tutto il campione.

    `ValueError` se un segnale di `scores` manca dai gruppi o sta in più di uno.
    """
    covered = np.zeros(len(scores.labels), dtype=np.int64)
    for _, rows in groups:
        covered += rows
    if (covered != 1).any():
        raise ValueError(f"{int((covered != 1).sum())} signals are not in exactly one group")
    values = advantage(scores, name)
    touch = scores.labels != Outcome.EXPIRY
    return [
        GroupScore(
            label,
            int(rows.sum()),
            int(touch[rows].sum()),
            mean_or_nan(scores.errors[BAND][rows]),
            mean_or_nan(scores.errors[name][rows]),
            mean_or_nan(values[rows]),
            float(values[rows].sum() / len(values)),
        )
        for label, rows in groups
    ]


def sample_profile(sample: GapSample, rows: np.ndarray) -> Profile:
    """Il profilo dei segnali della maschera `rows`; le settimane sono i blocchi dentro i confini del periodo."""
    scores = sample.scores
    upper, lower, expiry = outcome_counts(scores.labels[rows])
    weekly = assign_blocks(block_layout(scores.boundaries, 1), scores.signal_ms)
    touches = rows & (scores.labels != Outcome.EXPIRY)
    changes = sample.change_pips[rows]
    return Profile(
        len(changes),
        (upper, lower, expiry),
        upper + lower,
        len(np.unique(weekly[touches])),
        float(changes.std(ddof=1)) if len(changes) > 1 else float("nan"),
        mean_or_nan(sample.distance_pips[rows]),
    )


def distance_thirds(edges: np.ndarray, distances: np.ndarray) -> list[np.ndarray]:
    """Le maschere dei tre terzi, dal più stretto al più largo, sui due bordi `edges` dati da chi chiama.

    I bordi sono quelli di tutta la validazione (`distance_edges`), quindi retrospettivi: non sono le classi calcolate
    sui soli dati di addestramento (ADR 0027, decisione 4).
    """
    thirds = distance_bin(edges, distances)
    return [thirds == k for k in range(N_THIRDS)]
