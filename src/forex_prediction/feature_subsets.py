"""Una famiglia addestrata con un sottoinsieme delle sette feature di base (issue #59 e #60).

Confini, esiti, iperparametri e feature restano quelli originali: cambiano solo le colonne che il modello riceve e,
per la MLP, il seme. L'addestramento è quello delle funzioni esistenti di ogni famiglia; con tutte le feature e il
seme originale le probabilità sono identiche bit per bit a quelle del walk-forward e dei modelli dei due test.
"""

import numpy as np

from forex_prediction.boosting import fit_boosting, predict_stage
from forex_prediction.features import BASE_COLUMNS, FeatureTable
from forex_prediction.logistic import fit_logistic
from forex_prediction.mlp import SEED, MLPTraining
from forex_prediction.outcomes import SignalOutcomes
from forex_prediction.predictive_comparisons import Forecast
from forex_prediction.sessions import CENTERS
from forex_prediction.walkforward import (
    check_library_versions,
    feature_matrix,
    fit_standardizer,
    pip_columns,
    training_mask,
    validation_mask,
)

# Le otto combinazioni dell'issue #59, con le colonne nell'ordine di `BASE_COLUMNS`. I prezzi recenti sono la
# variazione e l'ampiezza M15, le sessioni i quattro indicatori.
INPUT_SETS: dict[str, tuple[str, ...]] = {
    "all inputs": BASE_COLUMNS,
    "without distance": ("m15_change", "m15_range", *CENTERS),
    "sessions": CENTERS,
    "sessions and distance": ("distance", *CENTERS),
    "without change": ("m15_range", "distance", *CENTERS),
    "without range": ("m15_change", "distance", *CENTERS),
    "recent prices and distance": ("m15_change", "m15_range", "distance"),
    "recent prices": ("m15_change", "m15_range"),
}
# Controllo dell'issue #60: tutte e sette le posizioni, quindi la stessa inizializzazione della rete completa.
ZERO_DISTANCE = "distance set to zero"


def input_matrix(features: FeatureTable, input_set: str) -> tuple[np.ndarray, tuple[str, ...]]:
    """Feature grezze di `input_set` (una chiave di `INPUT_SETS` oppure `ZERO_DISTANCE`) e nomi delle colonne.

    Per il controllo la distanza grezza è zero su ogni riga: è costante nell'addestramento, quindi vale zero anche
    dopo la standardizzazione, sia in addestramento sia in valutazione (`Standardizer.transform`).
    """
    X = feature_matrix(features, "base")
    if input_set == ZERO_DISTANCE:
        X[:, BASE_COLUMNS.index("distance")] = 0.0
        return X, BASE_COLUMNS
    columns = INPUT_SETS[input_set]
    return X[:, [BASE_COLUMNS.index(name) for name in columns]], columns


def _fit_predict(
    family: str,
    parameters: dict[str, int | float],
    X: np.ndarray,
    y: np.ndarray,
    X_eval: np.ndarray,
    pips: tuple[int, ...],
    seed: int,
) -> np.ndarray:
    """Addestra la famiglia su `X` e prevede `X_eval`; solo la logistica e la MLP standardizzano le colonne `pips`."""
    if family == "boosting":
        return predict_stage(fit_boosting(X, y, parameters["depth"]), X_eval, parameters["n_estimators"])
    standardizer = fit_standardizer(X, pips)
    X, X_eval = standardizer.transform(X), standardizer.transform(X_eval)
    if family == "logistic":
        return fit_logistic(X, y, parameters["c"])[0].predict_proba(X_eval)
    if family == "mlp":
        network = MLPTraining(X, y, parameters["hidden"], seed)
        network.train_to(parameters["epochs"])
        return network.predict_proba(X_eval)
    raise ValueError(f"famiglia {family!r} sconosciuta")


def subset_forecast(
    features: FeatureTable,
    outcomes: SignalOutcomes,
    family: str,
    input_set: str,
    parameters: dict[str, int | float],
    boundaries: list[int],
    seed: int = SEED,
) -> Forecast:
    """Istanti, esiti e probabilità `(n, 3)` dei segnali fra i confini, pronti per `aligned_scores`.

    A ogni confine tranne l'ultimo il modello si addestra da capo sugli esiti noti strettamente prima e prevede i
    segnali con esito determinato emessi fino al confine dopo: `QUARTER_STARTS_UTC` dà i quattro trimestri di
    validazione, `TEST_BOUNDARIES` ed `ECONOMIC_BOUNDARIES` i due test. `parameters` ha le chiavi di
    `ModelSpec.parameters` della famiglia. `seed` riguarda solo la MLP: la logistica non ne usa e il boosting tiene
    il proprio.
    """
    check_library_versions()
    X, columns = input_matrix(features, input_set)
    y = outcomes.outcome.astype(np.int64)
    evaluated, probabilities = [], []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        train = training_mask(features, outcomes, "base", start)
        rows = validation_mask(outcomes, start, end)
        evaluated.append(np.flatnonzero(rows))
        probabilities.append(_fit_predict(family, parameters, X[train], y[train], X[rows], pip_columns(columns), seed))
    found = np.concatenate(evaluated)
    return outcomes.signal_ms[found], y[found], np.concatenate(probabilities)
