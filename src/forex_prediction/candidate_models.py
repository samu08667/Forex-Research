"""Previsori per trimestre dei modelli riprodotti al segnale: i tre candidati e i due candidati secondari.

Per la riproduzione al segnale (issue #10; riga 532: «ripetiamo il calcolo di alcuni segnali di validazione»)
servono «gli stessi modelli già addestrati»: gli oggetti del walk-forward di S12–S14, non un nuovo
addestramento. Per ciascuno dei cinque modelli riprodotti il modulo prende la run selezionata della sua
versione, con le stesse funzioni di scelta di `version_choice.paired_scores`, e ne ricava un previsore
per trimestre che riceve le feature grezze della versione e restituisce le probabilità (n, 3) nell'ordine
di `Outcome`.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import numpy as np

from forex_prediction.boosting import BoostingQuarter, BoostingRun, predict_stage
from forex_prediction.boosting import select_configuration as select_boosting
from forex_prediction.brier import QUARTER_STARTS_UTC
from forex_prediction.logistic import LogisticRun, QuarterFit, select_c
from forex_prediction.mlp import MLPQuarter, MLPValidation, MLPWeights, predict_weights
from forex_prediction.mlp import select_configuration as select_mlp
from forex_prediction.version_choice import FAMILIES, TrendChoice
from forex_prediction.walkforward import Standardizer

# candidati secondari (famiglia, versione): il gradient boosting e la MLP con trend (ADR 0009, decisione 11)
SECONDARY_CANDIDATES: tuple[tuple[str, str], ...] = (("boosting", "trend"), ("mlp", "trend"))


@dataclass(frozen=True)
class QuarterModel:
    """Il modello addestrato al confine di un trimestre, valido per i segnali in `[quarter_start_ms, quarter_end_ms)`.

    `predict` riceve le feature grezze della versione `(n, k)`, le standardizza se il modello lo richiede
    e restituisce le probabilità `(n, 3)` della configurazione selezionata.
    """

    family: str
    version: str
    quarter_start_ms: int
    quarter_end_ms: int
    predict: Callable[[np.ndarray], np.ndarray]


def model_key(family: str, version: str, choice: TrendChoice) -> str:
    """Chiave del modello: la famiglia per il candidato (della classifica), altrimenti «famiglia versione»."""
    return family if choice.candidates[family].version == version else f"{family} {version}"


# I previsori sono `partial` di funzioni del modulo e non lambda: così passano fra processi e nella cache degli
# addestramenti (ADR 0028, decisioni 2 e 3).
def _predict_logistic(quarter: QuarterFit, X: np.ndarray) -> np.ndarray:
    return quarter.model.predict_proba(quarter.standardizer.transform(X))


def _predict_boosting(quarter: BoostingQuarter, n_estimators: int, X: np.ndarray) -> np.ndarray:
    return predict_stage(quarter.model, X, n_estimators)


def _predict_mlp(weights: MLPWeights, standardizer: Standardizer, X: np.ndarray) -> np.ndarray:
    return predict_weights(weights, standardizer.transform(X))


def logistic_predictor(quarter: QuarterFit) -> Callable[[np.ndarray], np.ndarray]:
    """Previsore della logistica del trimestre: standardizza le feature grezze e dà le probabilità `(n, 3)`."""
    return partial(_predict_logistic, quarter)


def boosting_predictor(quarter: BoostingQuarter, n_estimators: int) -> Callable[[np.ndarray], np.ndarray]:
    """Previsore del gradient boosting del trimestre, letto a `n_estimators` iterazioni: probabilità `(n, 3)`."""
    return partial(_predict_boosting, quarter, n_estimators)


def mlp_predictor(quarter: MLPQuarter, epochs: int) -> Callable[[np.ndarray], np.ndarray]:
    """Previsore della MLP del trimestre, con i pesi dell'istantanea a `epochs` epoche (`snapshots[epochs]`)."""
    return partial(_predict_mlp, quarter.snapshots[epochs], quarter.standardizer)


def _predictors(
    family: str,
    version: str,
    logistic: dict[str, list[LogisticRun]],
    boosting: dict[str, list[BoostingRun]],
    mlp: MLPValidation,
) -> list[tuple[int, Callable[[np.ndarray], np.ndarray]]]:
    """Confine e previsore di ogni trimestre della run selezionata di `family` nella versione `version`."""
    if family == "logistic":
        return [(q.quarter_start_ms, logistic_predictor(q)) for q in select_c(logistic[version]).quarters]
    if family == "boosting":
        run = select_boosting(boosting[version])
        return [(q.quarter_start_ms, boosting_predictor(q, run.n_estimators)) for q in run.quarters]
    if family == "mlp":
        selected = select_mlp(mlp.runs[version])
        return [(q.quarter_start_ms, mlp_predictor(q, selected.epochs)) for q in selected.quarters]
    raise ValueError(f"famiglia {family!r} sconosciuta, attese {list(FAMILIES)}")


def candidate_models(
    choice: TrendChoice,
    logistic: dict[str, list[LogisticRun]],
    boosting: dict[str, list[BoostingRun]],
    mlp: MLPValidation,
    boundaries: list[int] = QUARTER_STARTS_UTC,
) -> dict[str, list[QuarterModel]]:
    """I cinque modelli riprodotti, ciascuno con un `QuarterModel` per trimestre di validazione.

    Le chiavi, in quest'ordine: i tre candidati (della classifica) nella versione di `choice`, poi i
    candidati secondari di `SECONDARY_CANDIDATES` (`model_key`). La run è quella di `select_c` e di
    `select_configuration` di `boosting.py` e `mlp.py`, come in `paired_scores`. `ValueError` se un
    candidato secondario coincide con la versione del candidato della sua famiglia, o se i trimestri
    di una run non coincidono con `boundaries`.
    """
    models = [(family, choice.candidates[family].version) for family in FAMILIES]
    for family, version in SECONDARY_CANDIDATES:
        if choice.candidates[family].version == version:
            raise ValueError(
                f"candidato secondario {family} {version}: coincide con il candidato (della classifica) della famiglia"
            )
        models.append((family, version))
    result: dict[str, list[QuarterModel]] = {}
    for family, version in models:
        predictors = _predictors(family, version, logistic, boosting, mlp)
        if [start for start, _ in predictors] != boundaries[:-1]:
            raise ValueError(f"{family} {version}: i trimestri della run non coincidono con i confini")
        result[model_key(family, version, choice)] = [
            QuarterModel(family, version, start, end, predict)
            for (start, predict), end in zip(predictors, boundaries[1:])
        ]
    return result


def model_at(models: list[QuarterModel], signal_ms: int) -> QuarterModel:
    """Il modello del trimestre di emissione: `quarter_start_ms <= signal_ms < quarter_end_ms`.

    `ValueError` se l'istante cade fuori dai trimestri di validazione.
    """
    for model in models:
        if model.quarter_start_ms <= signal_ms < model.quarter_end_ms:
            return model
    raise ValueError(f"istante {signal_ms} fuori dai trimestri di validazione")
