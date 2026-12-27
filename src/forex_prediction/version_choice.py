"""Scelta fra versione base e versione con trend, per famiglia: i nove confronti appaiati.

Per ogni famiglia (logistica, gradient boosting, MLP) il modulo prende la configurazione selezionata di
ciascuna versione e ne ricostruisce il Brier di ogni segnale di validazione. Le serie sono sugli stessi
segnali, nello stesso ordine, e il riferimento storico principale è lo stesso per le due versioni:
le nove differenze (A meno B) sono i confronti appaiati. Le decisioni stanno nell'ADR 0009.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from forex_prediction.blocks import (
    N_RESAMPLES,
    N_SHUFFLES,
    BlockInterval,
    DurationChoice,
    assign_blocks,
    block_interval,
    block_layout,
    checks_table,
    duration_choice,
    interval_cells,
)
from forex_prediction.boosting import BoostingRun
from forex_prediction.boosting import select_configuration as select_boosting
from forex_prediction.brier import QUARTER_STARTS_UTC, frequencies, signal_errors, training_set
from forex_prediction.features import BASE_COLUMNS, TREND_COLUMNS
from forex_prediction.logistic import LogisticRun, select_c
from forex_prediction.mlp import MLPRun, MLPValidation
from forex_prediction.mlp import select_configuration as select_mlp
from forex_prediction.outcomes import SignalOutcomes
from forex_prediction.walkforward import MODEL_LIBRARIES, PINNED_LIBRARIES, VERSIONS, markdown_table

FAMILIES = ("logistic", "boosting", "mlp")
# pacchetto la cui versione fissata (`PINNED_LIBRARIES`) accompagna il nome del modello
# (riga 13: «il nome e la versione esatta della libreria»)
LIBRARY_PACKAGES = {"logistic": "scikit-learn", "boosting": "scikit-learn", "mlp": "numpy"}


@dataclass(frozen=True)
class FamilyScores:
    """Le due versioni di una famiglia: parametri selezionati, Brier per segnale e Brier medio."""

    family: str
    parameters: dict[str, dict[str, int | float]]  # per versione, per esempio {"c": 0.1}
    brier: dict[str, np.ndarray]  # per versione, Brier di ogni segnale di validazione
    mean: dict[str, float]  # per versione, Brier medio della run selezionata, non arrotondato


@dataclass(frozen=True)
class PairedScores:
    """Segnali di validazione, trimestre di emissione, riferimento e punteggi delle tre famiglie."""

    signal_ms: np.ndarray  # int64
    quarter: np.ndarray  # int64, da 0 al numero di trimestri meno uno
    reference: np.ndarray  # Brier del riferimento storico principale di ogni segnale
    families: dict[str, FamilyScores]


@dataclass(frozen=True)
class SelectedRun:
    """Una run selezionata: parametri, Brier medio e, per trimestre, confine, istanti, etichette e probabilità."""

    label: str  # per i messaggi di errore, per esempio «logistic base»
    parameters: dict[str, int | float]
    mean: float
    quarters: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]]


def _logistic(label: str, run: LogisticRun) -> SelectedRun:
    quarters = [(q.quarter_start_ms, q.signal_ms, q.labels, q.probabilities) for q in run.quarters]
    return SelectedRun(label, {"c": run.c}, run.brier, quarters)


def _boosting(label: str, run: BoostingRun) -> SelectedRun:
    quarters = [(q.quarter_start_ms, q.signal_ms, q.labels, q.probabilities[run.n_estimators]) for q in run.quarters]
    return SelectedRun(label, {"depth": run.depth, "n_estimators": run.n_estimators}, run.brier, quarters)


def _mlp(label: str, run: MLPRun) -> SelectedRun:
    quarters = [(q.quarter_start_ms, q.signal_ms, q.labels, q.probabilities[run.epochs]) for q in run.quarters]
    return SelectedRun(label, {"hidden": run.hidden, "epochs": run.epochs}, run.brier, quarters)


def selected_run(
    family: str,
    version: str,
    logistic: dict[str, list[LogisticRun]],
    boosting: dict[str, list[BoostingRun]],
    mlp: MLPValidation,
) -> SelectedRun:
    """La run selezionata di `family` nella versione `version`, con le probabilità della configurazione scelta.

    La run è quella di `select_c` e di `select_configuration` di `boosting.py` e `mlp.py`. `ValueError` se la
    famiglia non è in `FAMILIES`.
    """
    label = f"{family} {version}"
    if family == "logistic":
        return _logistic(label, select_c(logistic[version]))
    if family == "boosting":
        return _boosting(label, select_boosting(boosting[version]))
    if family == "mlp":
        return _mlp(label, select_mlp(mlp.runs[version]))
    raise ValueError(f"famiglia {family!r} sconosciuta, attese {list(FAMILIES)}")


def _check_same_signals(first: SelectedRun, other: SelectedRun, boundaries: list[int]) -> None:
    """`ValueError` se i trimestri, i segnali o le etichette di `other` differiscono da quelli di `first`."""
    if [q[0] for q in other.quarters] != boundaries[:-1]:
        raise ValueError(f"{other.label}: i trimestri della run non coincidono con i confini")
    for k, (reference, candidate) in enumerate(zip(first.quarters, other.quarters)):
        if not np.array_equal(reference[1], candidate[1]):
            raise ValueError(f"{other.label}: segnali diversi da {first.label} nel trimestre {k + 1}")
        if not np.array_equal(reference[2], candidate[2]):
            raise ValueError(f"{other.label}: etichette diverse da {first.label} nel trimestre {k + 1}")


def paired_scores(
    outcomes: SignalOutcomes,
    logistic: dict[str, list[LogisticRun]],
    boosting: dict[str, list[BoostingRun]],
    mlp: MLPValidation,
    boundaries: list[int] = QUARTER_STARTS_UTC,
) -> PairedScores:
    """Brier per segnale delle run selezionate di ogni famiglia e versione, e del riferimento principale.

    La run è quella di `select_c`, `select_configuration` di `boosting.py` e di `mlp.py`, per versione. Le
    probabilità del trimestre sono quelle della configurazione scelta (`QuarterFit.probabilities`,
    `BoostingQuarter.probabilities[n_estimators]`, `MLPQuarter.probabilities[epochs]`). Il riferimento
    di ogni segnale ha le frequenze di `training_set(outcomes, confine)` del suo trimestre.
    `ValueError` se i trimestri, gli istanti o le etichette di una run differiscono da quelli della prima.
    """
    selected = {f: {v: selected_run(f, v, logistic, boosting, mlp) for v in VERSIONS} for f in FAMILIES}
    first = selected[FAMILIES[0]][next(iter(VERSIONS))]
    for family in FAMILIES:
        for run in selected[family].values():
            _check_same_signals(first, run, boundaries)
    lengths = [len(q[1]) for q in first.quarters]
    reference = [
        signal_errors(frequencies(training_set(outcomes, boundary)), labels)
        for boundary, (_, _, labels, _) in zip(boundaries[:-1], first.quarters)
    ]
    families = {
        family: FamilyScores(
            family,
            {v: run.parameters for v, run in selected[family].items()},
            {
                v: np.concatenate([signal_errors(p, labels) for _, _, labels, p in run.quarters])
                for v, run in selected[family].items()
            },
            {v: run.mean for v, run in selected[family].items()},
        )
        for family in FAMILIES
    }
    return PairedScores(
        np.concatenate([q[1] for q in first.quarters]).astype(np.int64),
        np.repeat(np.arange(len(lengths), dtype=np.int64), lengths),
        np.concatenate(reference),
        families,
    )


def comparisons(scores: PairedScores) -> dict[str, np.ndarray]:
    """Le nove serie di differenze di Brier per segnale (A meno B), tre per famiglia.

    Per famiglia, nell'ordine: base meno riferimento, trend meno riferimento, base meno trend. Una differenza
    negativa significa che A prevede meglio di B.
    """
    result: dict[str, np.ndarray] = {}
    for family in FAMILIES:
        f = scores.families[family]
        result[f"{family} base − riferimento"] = f.brier["base"] - scores.reference
        result[f"{family} trend − riferimento"] = f.brier["trend"] - scores.reference
        result[f"{family} base − trend"] = f.brier["base"] - f.brier["trend"]
    return result


@dataclass(frozen=True)
class Candidate:
    """Candidato (della classifica) di una famiglia: versione scelta, feature, parametri e intervalli.

    `intervals` ha un intervallo per ogni durata in gioco (`BlockInterval.weeks`).
    """

    family: str
    version: str
    features: tuple[str, ...]
    parameters: dict[str, int | float]
    library: str
    intervals: tuple[BlockInterval, ...]
    duration_dependent: bool
    incomplete: bool


def choose_version(intervals: tuple[BlockInterval, ...]) -> tuple[str, bool, bool]:
    """Versione, «dipende dalla durata» e «confronto incompleto» (ADR 0009, decisione 8).

    Il trend vince solo se ogni intervallo in gioco esiste e ha il limite inferiore strettamente sopra zero.
    Gli intervalli non concordano se fra quelli definiti alcuni hanno il limite sopra zero e altri no.
    """
    if not intervals:
        raise ValueError("nessun intervallo da confrontare")
    defined = [not np.isnan(i.lower) for i in intervals]
    positive = [d and i.lower > 0 for d, i in zip(defined, intervals)]
    defined_verdicts = {p for d, p in zip(defined, positive) if d}
    return ("trend" if all(positive) else "base"), len(defined_verdicts) > 1, not all(defined)


@dataclass(frozen=True)
class TrendChoice:
    """Durata dei blocchi con le sue verifiche, e il candidato di ciascuna famiglia."""

    duration: DurationChoice
    candidates: dict[str, Candidate]


def _quarter_centred(values: np.ndarray, quarter: np.ndarray) -> np.ndarray:
    """Valori meno la media del proprio trimestre."""
    sizes = np.maximum(np.bincount(quarter), 1)
    return values - (np.bincount(quarter, weights=values) / sizes)[quarter]


def trend_choice(
    scores: PairedScores,
    boundaries: list[int] = QUARTER_STARTS_UTC,
    n_shuffles: int = N_SHUFFLES,
    n_resamples: int = N_RESAMPLES,
    stratified: bool = False,
    quarter_mean: bool = False,
) -> TrendChoice:
    """Durata dei blocchi e versione per famiglia (ADR 0009, decisioni 3, 6, 7 e 8).

    Per ogni durata chiesta dalla scala, i contributi dei nove confronti entrano nella verifica della
    dipendenza. Poi, per famiglia e per ogni durata in gioco, l'intervallo di base meno trend. Con
    `quarter_mean=True` i contributi della verifica usano la media del trimestre invece di quella
    complessiva (variante della decisione 3); l'intervallo non cambia. `stratified=True` ricampiona per
    trimestre (variante della decisione 7).
    """
    series = comparisons(scores)
    checked = {name: _quarter_centred(d, scores.quarter) for name, d in series.items()} if quarter_mean else series
    duration = duration_choice({name: (scores.signal_ms, d) for name, d in checked.items()}, boundaries, n_shuffles)
    candidates: dict[str, Candidate] = {}
    for family in FAMILIES:
        difference = series[f"{family} base − trend"]
        intervals = []
        for weeks in duration.durations:
            layout = block_layout(boundaries, weeks)
            block = assign_blocks(layout, scores.signal_ms)
            intervals.append(block_interval(difference, block, layout, n_resamples, stratified=stratified))
        version, duration_dependent, incomplete = choose_version(tuple(intervals))
        candidates[family] = Candidate(
            family,
            version,
            TREND_COLUMNS if version == "trend" else BASE_COLUMNS,
            scores.families[family].parameters[version],
            MODEL_LIBRARIES[family],
            tuple(intervals),
            duration_dependent,
            incomplete,
        )
    return TrendChoice(duration, candidates)


def candidates_table(choice: TrendChoice) -> str:
    """Tabella markdown dei candidati e delle verifiche della dipendenza.

    Per ogni famiglia una riga per durata in gioco, con feature, parametri, libreria e versione fissata,
    media, limiti, estrazioni indefinite e note; poi una riga per ogni verifica eseguita. Numeri a 5 decimali.
    """
    rows = []
    for c in choice.candidates.values():
        package = LIBRARY_PACKAGES[c.family]
        library = f"{c.library}, {package} {PINNED_LIBRARIES[package]}"
        notes = []
        if c.duration_dependent:
            notes.append("dipende dalla durata")
        if c.incomplete:
            notes.append("confronto incompleto")
        if choice.duration.persists_at_max:
            notes.append("dipendenza persistente a 4 settimane")
        for i in c.intervals:
            rows.append(
                [
                    c.family,
                    c.version,
                    ", ".join(c.features),
                    ", ".join(f"{k}={v}" for k, v in c.parameters.items()),
                    library,
                    str(i.weeks),
                    *interval_cells(i, 5),
                    str(i.undefined),
                    "; ".join(notes),
                ]
            )
    header = [
        "Famiglia",
        "Versione",
        "Feature",
        "Parametri",
        "Libreria",
        "Settimane",
        "Media",
        "Limite inferiore",
        "Limite superiore",
        "Estrazioni indefinite",
        "Note",
    ]
    return "\n".join([*markdown_table(header, rows), *checks_table(choice.duration.checks, 5)])
