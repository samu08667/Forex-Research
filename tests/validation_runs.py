"""Run di validazione sintetiche condivise: due trimestri da due segnali ciascuno (issue #8 e #12).

Costruite con le dataclass dei moduli di validazione; la probabilità di una run mescola l'indicatore
dell'esito con la distribuzione uniforme (vedi `tests/test_version_choice.py`). La logistica sceglie
C = 0,1 in entrambe le versioni; il boosting profondità 2 e 50 iterazioni (base) e profondità 3 e 50
iterazioni (trend); la MLP 8 neuroni e 25 epoche (base) e 10 epoche (trend).
"""

import numpy as np

from forex_prediction.boosting import DEPTHS, N_ESTIMATORS, BoostingQuarter, BoostingRun
from forex_prediction.brier import training_set
from forex_prediction.logistic import C_VALUES, FitRecord, LogisticRun, QuarterFit
from forex_prediction.mlp import MLPQuarter, MLPRun, MLPValidation
from forex_prediction.outcomes import SignalOutcomes

BOUNDS = [1000, 2000, 3000]
SIGNAL_MS = [[1100, 1200], [2100, 2200]]
LABELS = [[0, 2], [1, 0]]
STEPS = np.array([1.0, 2.0, 3.0, 4.0])  # moltiplicatore di `w` per i quattro segnali, in ordine

# Addestramento sintetico: quattro esiti noti prima del primo confine (superiore, superiore, inferiore,
# scadenza), uno indeterminato che non conta, poi i segnali dei due trimestri, noti entro il trimestre.
OUTCOMES = SignalOutcomes(
    np.array([100, 200, 300, 400, 500, 1100, 1200, 2100, 2200], dtype=np.int64),
    np.array([0, 0, 1, 2, -1, 0, 2, 1, 0], dtype=np.int8),
    np.array([500, 600, 700, 800, -1, 1300, 1400, 2300, 2400], dtype=np.int64),
    np.zeros(9, dtype=bool),
)
# Frequenze di addestramento calcolate a mano: al primo confine (2, 1, 1) / 4; al secondo (3, 1, 2) / 6.
# Errori del riferimento: 0,5² + 0,25² + 0,25² = 0,375; 0,5² + 0,25² + 0,75² = 0,875;
# 0,5² + (5/6)² + (1/3)² = 19/18; 0,5² + (1/6)² + (1/3)² = 7/18.
EXPECTED_REFERENCE = [0.375, 0.875, 19 / 18, 7 / 18]


def _errors(probabilities, labels):
    """Somma dei tre errori quadratici per segnale, scritta qui senza riusare il codice in prova."""
    return ((probabilities - np.eye(3)[labels]) ** 2).sum(axis=1)


def _parts(weight, tamper=None):
    """Per trimestre `(confine, istanti, etichette, probabilità)` di una run con `w = weight * STEPS`.

    `tamper="drop"` toglie l'ultimo segnale dell'ultimo trimestre; `tamper="labels"` ne cambia l'etichetta.
    """
    parts = []
    for k, start in enumerate(BOUNDS[:-1]):
        signals = np.array(SIGNAL_MS[k], dtype=np.int64)
        labels = np.array(LABELS[k], dtype=np.int64)
        w = weight * STEPS[2 * k : 2 * k + 2]
        if k == 1 and tamper == "drop":
            signals, labels, w = signals[:1], labels[:1], w[:1]
        if k == 1 and tamper == "labels":
            labels = np.array([LABELS[k][0], 2], dtype=np.int64)
        probabilities = (1 - w)[:, None] * np.eye(3)[labels] + w[:, None] / 3
        parts.append((start, signals, labels, probabilities))
    return parts


def _brier(probabilities_by_quarter):
    """Brier medio per segnale di una run e Brier per trimestre."""
    errors = [_errors(p, labels) for _, _, labels, p in probabilities_by_quarter]
    return [float(e.mean()) for e in errors], float(np.concatenate(errors).mean())


def _training(start):
    return training_set(OUTCOMES, start)


# ---- logistica: C = 0,1 vince in entrambe le versioni ------------------------------------------

LOGISTIC_WEIGHTS = {
    "base": {0.1: 0.10, 1.0: 0.12, 10.0: 0.14},
    "trend": {0.1: 0.08, 1.0: 0.11, 10.0: 0.13},
}


def logistic_runs(tamper_trend=None):
    runs = {}
    for version, by_c in LOGISTIC_WEIGHTS.items():
        runs[version] = []
        for c in C_VALUES:
            parts = _parts(by_c[c], tamper_trend if version == "trend" else None)
            quarters = [
                QuarterFit(
                    start,
                    _training(start),
                    None,
                    FitRecord(c, 1, 5, True, ""),
                    signals,
                    p,
                    labels,
                    float(_errors(p, labels).mean()),
                    None,  # nessun modello: il trimestre finto non prevede
                )
                for start, signals, labels, p in parts
            ]
            runs[version].append(LogisticRun(version, c, quarters, _brier(parts)[1]))
    return runs


# ---- boosting: base profondità 2 e 50 iterazioni, trend profondità 3 e 50 ---------------------


def _boosting_weight(version, depth, n_estimators):
    best_depth = {"base": 2, "trend": 3}[version]
    base = {"base": 0.11, "trend": 0.09}[version]
    return base + 0.01 * abs(depth - best_depth) + 0.005 * N_ESTIMATORS.index(n_estimators)


def boosting_runs(tamper_trend=None):
    runs = {}
    for version in ("base", "trend"):
        tamper = tamper_trend if version == "trend" else None
        runs[version] = []
        for depth in DEPTHS:
            by_n = {n: _parts(_boosting_weight(version, depth, n), tamper) for n in N_ESTIMATORS}
            quarters = [
                BoostingQuarter(
                    start,
                    _training(start),
                    np.full(3, 1 / 3),
                    np.full(3, 1 / 3),
                    signals,
                    labels,
                    {n: by_n[n][k][3] for n in N_ESTIMATORS},
                    None,  # nessun modello: il trimestre finto non prevede
                )
                for k, (start, signals, labels, _) in enumerate(by_n[N_ESTIMATORS[0]])
            ]
            for n in N_ESTIMATORS:
                by_quarter, total = _brier(by_n[n])
                runs[version].append(BoostingRun(version, depth, n, quarters, by_quarter, total))
    return runs


# ---- MLP: base 8 neuroni e 25 epoche, trend 8 neuroni e 10 epoche -----------------------------

MLP_EPOCHS = (10, 25, 50)


def _mlp_weight(version, hidden, epochs):
    best_epoch = {"base": 25, "trend": 10}[version]
    base = {"base": 0.12, "trend": 0.10}[version]
    return base + 0.01 * abs(MLP_EPOCHS.index(epochs) - MLP_EPOCHS.index(best_epoch)) + 0.02 * (hidden == 16)


def mlp_runs(tamper_trend=None):
    runs = {}
    for version in ("base", "trend"):
        tamper = tamper_trend if version == "trend" else None
        runs[version] = []
        for hidden in (8, 16):
            by_epochs = {e: _parts(_mlp_weight(version, hidden, e), tamper) for e in MLP_EPOCHS}
            quarters = [
                MLPQuarter(
                    start,
                    _training(start),
                    None,
                    None,
                    np.empty((0, 0)),
                    signals,
                    labels,
                    {e: by_epochs[e][k][3] for e in MLP_EPOCHS},
                    version,
                )
                for k, (start, signals, labels, _) in enumerate(by_epochs[MLP_EPOCHS[0]])
            ]
            for e in MLP_EPOCHS:
                by_quarter, total = _brier(by_epochs[e])
                runs[version].append(MLPRun(version, hidden, e, quarters, by_quarter, total))
    return MLPValidation(runs, {"base": [], "trend": []})


LOGISTIC = logistic_runs()
BOOSTING = boosting_runs()
MLP = mlp_runs()
LOGISTIC_MISSING_ONE_SIGNAL = logistic_runs(tamper_trend="drop")  # la versione con trend perde un segnale
