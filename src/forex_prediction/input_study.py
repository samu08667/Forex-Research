"""Archivio privato delle previsioni con insiemi di feature ridotti e più semi della MLP (issue #59 e #60).

`scripts/build_input_study.py` addestra una volta sola le chiavi di `study_keys` sugli stessi confini, esiti e
iperparametri della versione base e scrive `STUDY`, fuori da git: una riga per periodo e segnale, con l'esito e tre
colonne di probabilità per chiave. I metadati dicono da quale commit, dati, codice e parametri viene; `read_study`
rifiuta un file di altri dati o di altro codice. Confronti e tabelle stanno in `input_tables`.
"""

import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from forex_prediction.analysis_archive import Columns, fingerprints, join_columns, read_checked, revision, write_archive
from forex_prediction.feature_subsets import INPUT_SETS, ZERO_DISTANCE, subset_forecast
from forex_prediction.features import FeatureTable
from forex_prediction.mlp import SEED
from forex_prediction.outcomes import SignalOutcomes
from forex_prediction.parallel import Mapper
from forex_prediction.paths import PROJECT_ROOT
from forex_prediction.predictive_comparisons import AlignedScores, Forecast, aligned_scores
from forex_prediction.training_cache import import_closure, module_source
from forex_prediction.version_choice import FAMILIES

STUDY = PROJECT_ROOT / "artifacts" / "issue59" / "input_study.parquet"
SEEDS = (42, 43, 44, 45, 46)  # il primo è quello originale
PROBABILITIES = ("p_upper", "p_lower", "p_expiry")  # nell'ordine delle colonne di `Forecast`


class StudyKey(NamedTuple):
    """Una serie di previsioni; `input_set` è una chiave di `INPUT_SETS` oppure `ZERO_DISTANCE`."""

    family: str
    input_set: str
    seed: int


def study_keys() -> list[StudyKey]:
    """Le 24 combinazioni con il seme originale, poi le reti con gli altri semi e il controllo a zero con tutti."""
    keys = [StudyKey(family, name, SEED) for family in FAMILIES for name in INPUT_SETS]
    networks = [StudyKey("mlp", name, seed) for seed in SEEDS for name in (*INPUT_SETS, ZERO_DISTANCE)]
    return keys + [key for key in networks if key not in keys]


def _forecast(job: tuple) -> Forecast:
    return subset_forecast(*job)


def _names(key: StudyKey) -> list[str]:
    """Le colonne di probabilità di una chiave."""
    return [f"{key.family} | {key.input_set} | {key.seed} | {name}" for name in PROBABILITIES]


def study_columns(
    samples: dict[str, tuple[FeatureTable, SignalOutcomes]],
    boundaries: dict[str, list[int]],
    parameters: dict[str, dict[str, int | float]],
    keys: list[StudyKey],
    mapper: Mapper = map,
) -> Columns:
    """Le previsioni di `keys` in ogni periodo di `boundaries`, allineate sugli stessi segnali.

    `mapper` riceve un lavoro per chiave e confine di addestramento, prima il boosting che dura di più. `ValueError`
    se istanti o esiti di due chiavi non coincidono (`aligned_scores`).
    """
    jobs = {
        (period, key, k): (
            *samples[period],
            key.family,
            key.input_set,
            parameters[key.family],
            bounds[k : k + 2],
            key.seed,
        )
        for key in sorted(keys, key=lambda key: key.family != "boosting")
        for period, bounds in boundaries.items()
        for k in range(len(bounds) - 1)
    }
    found = dict(zip(jobs, mapper(_forecast, jobs.values()), strict=True))
    parts = []
    for period, bounds in boundaries.items():
        forecasts = {}
        for key in keys:
            pieces = [found[period, key, k] for k in range(len(bounds) - 1)]
            forecasts[key] = tuple(np.concatenate(column) for column in zip(*pieces))
        scores = aligned_scores(forecasts, bounds)
        part = {
            "period": np.full(len(scores.labels), period),
            "signal_ms": scores.signal_ms,
            "outcome": scores.labels,
        }
        for key, probabilities in scores.probabilities.items():
            part |= dict(zip(_names(key), probabilities.T))
        parts.append(part)
    return join_columns(parts)


def study_scores(columns: Columns, period: str, boundaries: list[int], keys: dict[str, StudyKey]) -> AlignedScores:
    """Le chiavi richieste di un periodo delle colonne di `STUDY`, con il nome scelto da chi chiama."""
    rows = columns["period"] == period
    signal_ms, labels = columns["signal_ms"][rows], columns["outcome"][rows]
    return aligned_scores(
        {
            name: (signal_ms, labels, np.column_stack([columns[column][rows] for column in _names(key)]))
            for name, key in keys.items()
        },
        boundaries,
    )


def study_fingerprints() -> dict[str, str]:
    """Impronte da cui dipende `STUDY`: quelle dell'archivio comune e `study`, i sorgenti di questo modulo.

    `study` copre anche i moduli che questo importa, `feature_subsets` compreso, che `analysis_archive` non importa.
    Configurazione e librerie sono già in `code`.
    """
    digest = hashlib.sha256()
    for name in import_closure(__name__):
        digest.update(f"{name} {hashlib.sha256(module_source(name)).hexdigest()}\n".encode())
    return {**fingerprints(), "study": digest.hexdigest()}


def study_metadata() -> dict[str, str]:
    """Commit e impronte da scrivere in `STUDY`: vanno presi prima di leggere i dati, come `archive_metadata`."""
    return {"commit": revision(), **study_fingerprints()}


def write_study(
    path: Path, columns: Columns, parameters: dict[str, dict[str, int | float]], metadata: dict[str, str]
) -> None:
    """Scrive le colonne con `metadata` e gli iperparametri usati."""
    write_archive(path, columns, {**metadata, "parameters": json.dumps(parameters)})


def read_study(path: Path) -> tuple[str, dict[str, dict[str, int | float]], Columns]:
    """Commit che ha scritto `path`, iperparametri e colonne; `ValueError` se dati o codice non sono più quelli."""
    stored, columns = read_checked(path, study_fingerprints(), "build_input_study.py")
    return stored["commit"], json.loads(stored["parameters"]), columns
