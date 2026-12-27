"""Quanto il vantaggio sulla fascia dipende da gruppi scelti, finestre sovrapposte, blocchi e aprile 2025 (issue #61).

Le differenze sono quelle di `performance_gap.advantage`: fascia meno rete, positive a favore della rete. I gruppi
sono stati scelti dopo aver visto i risultati e si sovrappongono: le loro quote non si sommano e i loro intervalli
sono solo una sensibilità. Tutto è retrospettivo ed esplorativo.
"""

import dataclasses
from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from forex_prediction.brier import DAY_MS, utc_ms
from forex_prediction.calibration_tables import mean_or_nan
from forex_prediction.outcomes import Outcome
from forex_prediction.performance_gap import MLP, WITHOUT_DISTANCE, GapSample, Groups, distance_thirds
from forex_prediction.predictive_comparisons import BAND, RETROSPECTIVE, AlignedScores, Comparison, compare
from forex_prediction.trading_calendar import H4_MS, M15_MS

FEBRUARY_START_MS = utc_ms("2025-02-01T00:00:00")
APRIL_START_MS = utc_ms("2025-04-01T00:00:00")
APRIL_MIDDLE_MS = utc_ms("2025-04-16T00:00:00")  # inizio della seconda metà
APRIL_END_MS = utc_ms("2025-05-01T00:00:00")  # escluso
SELECTED_DAYS_MS = [utc_ms(f"2025-04-{day}T00:00:00") for day in (18, 25, 29, 30)]
# Quattro ore in passi da 15 minuti, più uno: due segnali della stessa fase distano più di quattro ore.
N_PHASES = H4_MS // M15_MS + 1


@dataclass(frozen=True)
class Share:
    """Quota del vantaggio netto: la somma delle differenze di un gruppo su quella di tutto il campione."""

    signals: int
    net: float
    all_signals: int
    all_net: float
    share: float  # negativa o sopra 1 se il resto del campione ha segno opposto; `nan` se `all_net` è zero


@dataclass(frozen=True)
class PhaseRange:
    """Una statistica calcolata in ogni fase di diradamento, senza sceglierne una."""

    lowest: float  # sulle sole fasi definite, `nan` se non ce ne sono
    highest: float
    positive: int  # fasi con valore strettamente positivo
    defined: int  # fasi con segnali e statistica diversa da `nan`, su `N_PHASES`
    fewest_signals: int  # su tutte le fasi, anche quelle vuote
    most_signals: int


@dataclass(frozen=True)
class AprilHalf:
    """Tocchi osservati e previsti in una metà di aprile; i dizionari hanno una voce per previsore."""

    signals: int
    touches: int
    observed_rate: float
    predicted_rate: dict[str, float]  # media di U + L
    brier: dict[str, float]


@dataclass(frozen=True)
class ScoreChange:
    """Variazioni fra due campioni, il secondo meno il primo: è aritmetica, non una causa."""

    band: float
    model: float
    advantage: float  # variazione della fascia meno variazione della rete


def _between(signal_ms: np.ndarray, start: int, end: int) -> np.ndarray:
    return (signal_ms >= start) & (signal_ms < end)


def in_april(signal_ms: np.ndarray) -> np.ndarray:
    """I segnali emessi in aprile 2025, UTC."""
    return _between(signal_ms, APRIL_START_MS, APRIL_END_MS)


def selected_groups(sample: GapSample, edges: np.ndarray) -> Groups:
    """I quattro gruppi scelti a posteriori: terzo più largo secondo `edges`, febbraio-aprile, aprile e quattro date."""
    signal_ms = sample.scores.signal_ms
    return [
        ("widest third", distance_thirds(edges, sample.distance_pips)[-1]),
        ("February to April 2025", _between(signal_ms, FEBRUARY_START_MS, APRIL_END_MS)),
        ("April 2025", in_april(signal_ms)),
        ("18, 25, 29 and 30 April 2025", np.isin(signal_ms // DAY_MS * DAY_MS, SELECTED_DAYS_MS)),
    ]


def net_share(values: np.ndarray, rows: np.ndarray) -> Share:
    """La quota della maschera `rows` sulla somma di tutti i `values`; gruppo e totale vengono dallo stesso campione."""
    net, all_net = float(values[rows].sum()), float(values.sum())
    return Share(int(rows.sum()), net, len(values), all_net, net / all_net if all_net else float("nan"))


def overlaps(groups: Groups) -> Groups:
    """L'intersezione di ogni coppia di gruppi, anche vuota."""
    return [(f"{first} & {second}", rows & others) for (first, rows), (second, others) in combinations(groups, 2)]


def contribution_interval(scores: AlignedScores, name: str, rows: np.ndarray) -> Comparison:
    """Fascia meno `name` con gli errori posti a zero fuori da `rows`: il contributo del gruppo alla media.

    Segnali, confini e blocchi restano quelli di `scores`, quindi il denominatore di ogni estrazione conta anche i
    segnali fuori dal gruppo.
    """
    errors = {forecast: np.where(rows, scores.errors[forecast], 0.0) for forecast in (BAND, name)}
    return compare(dataclasses.replace(scores, errors=errors), BAND, name, RETROSPECTIVE)


def thinning_phase(signal_ms: np.ndarray) -> np.ndarray:
    """Fase di diradamento di ogni segnale: indice del quarto d'ora UTC modulo `N_PHASES`."""
    return signal_ms // M15_MS % N_PHASES


def phase_range(signal_ms: np.ndarray, statistic: Callable[[np.ndarray], float]) -> PhaseRange:
    """Estremi di `statistic` sulle fasi; riceve la maschera dei segnali di una fase, mai vuota."""
    phase = thinning_phase(signal_ms)
    masks = [phase == k for k in range(N_PHASES)]
    sizes = [int(rows.sum()) for rows in masks]
    found = np.array([statistic(rows) if rows.any() else np.nan for rows in masks])
    defined = found[~np.isnan(found)]
    lowest, highest = (float(defined.min()), float(defined.max())) if len(defined) else (float("nan"), float("nan"))
    return PhaseRange(lowest, highest, int((defined > 0).sum()), len(defined), min(sizes), max(sizes))


def april_half(scores: AlignedScores) -> AprilHalf:
    """Tocchi e Brier di ogni previsore su un campione già ristretto a una metà di aprile."""
    touch = scores.labels != Outcome.EXPIRY
    return AprilHalf(
        len(touch),
        int(touch.sum()),
        mean_or_nan(touch),
        {name: mean_or_nan(p[:, Outcome.UPPER] + p[:, Outcome.LOWER]) for name, p in scores.probabilities.items()},
        {name: mean_or_nan(errors) for name, errors in scores.errors.items()},
    )


def score_change(before: AlignedScores, after: AlignedScores, name: str) -> ScoreChange:
    """Quanto cambiano il Brier della fascia, quello di `name` e il vantaggio da `before` ad `after`."""
    band, model = (mean_or_nan(after.errors[key]) - mean_or_nan(before.errors[key]) for key in (BAND, name))
    return ScoreChange(band, model, band - model)


def reversed_order(first: AlignedScores, second: AlignedScores) -> bool:
    """Se MLP completa meno MLP senza distanza ha segno opposto nei due campioni; una differenza nulla non basta."""
    before, after = (mean_or_nan(s.errors[MLP] - s.errors[WITHOUT_DISTANCE]) for s in (first, second))
    return before * after < 0
