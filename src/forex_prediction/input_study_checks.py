"""Controlli bloccanti comuni agli script di analisi: gli archivi privati devono ridare i valori registrati.

Ogni funzione restituisce una riga per differenza, vuoto se tutto torna; lo script che la chiama si ferma senza
scrivere. `problems` confronta gli esiti solo fra i due archivi: una stessa alterazione in entrambi la trova
`outcome_problems`, che li confronta con i conteggi registrati.
"""

import numpy as np

from forex_prediction.analysis_archive import PREDICTIVE, VALIDATION
from forex_prediction.calibration_tables import outcome_counts, recorded_samples
from forex_prediction.feature_subsets import INPUT_SETS
from forex_prediction.input_tables import GRIDS
from forex_prediction.predictive_comparisons import BAND, AlignedScores
from forex_prediction.predictive_test import REFERENCE_KEYS

FULL = next(iter(INPUT_SETS))  # tutte le feature della versione base


def outcome_problems(expected: dict, scores: dict[str, AlignedScores]) -> list[str]:
    """Segnali ed esiti dei tre periodi diversi da quelli registrati, date economiche comprese."""
    found = []
    for period, (signals, outcomes, _) in recorded_samples(expected).items():
        labels = scores[period].labels
        if len(labels) != signals:
            found.append(f"{period}: {len(labels)} signals, recorded {signals}")
        counts = outcome_counts(labels)
        if counts != outcomes:
            found.append(f"{period}: outcomes {counts}, recorded {outcomes}")
    return found


def recorded_parameters(expected: dict) -> dict[str, dict[str, int | float]]:
    """I parametri registrati della versione base di ogni famiglia."""
    depth, n_estimators = expected["boosting"]["selected"]["base"]
    hidden, epochs = expected["mlp"]["selected"]["base"]
    return {
        "logistic": {"c": expected["logistic"]["selected_c"]["base"]},
        "boosting": {"depth": depth, "n_estimators": n_estimators},
        "mlp": {"hidden": hidden, "epochs": epochs},
    }


def recorded_briers(expected: dict) -> dict[str, dict[str, float]]:
    """I Brier registrati della versione base; in validazione quello della griglia ai parametri scelti."""
    chosen = recorded_parameters(expected)
    c, depth, n_estimators = (
        GRIDS[family][name].index(chosen[family][name])
        for family, name in (("logistic", "c"), ("boosting", "depth"), ("boosting", "n_estimators"))
    )
    hidden = str(chosen["mlp"]["hidden"])
    epochs = expected["mlp"]["epochs"]["base"][hidden].index(chosen["mlp"]["epochs"])
    validation = {
        "logistic": expected["logistic"]["brier"]["base"][c],
        "boosting": expected["boosting"]["brier"]["base"][depth][n_estimators],
        "mlp": expected["mlp"]["brier"]["base"][hidden][epochs],
    }
    return {VALIDATION: validation, PREDICTIVE: expected["predictive_ranking"]["brier"]}


def problems(
    expected: dict,
    parameters: dict,
    originals: dict[str, AlignedScores],
    families: dict[str, dict[str, AlignedScores]],
) -> list[str]:
    """Le differenze dai valori registrati e dall'archivio comune: una riga ciascuna, vuoto se tutto torna."""
    found = []
    if parameters != recorded_parameters(expected):
        found.append(f"parameters {parameters}, recorded {recorded_parameters(expected)}")
    samples = recorded_samples(expected)
    briers = recorded_briers(expected)
    for period, original in originals.items():
        for family, scores in families[period].items():
            label = f"{period} {family}"
            if len(scores.labels) != samples[period][0]:
                found.append(f"{label}: {len(scores.labels)} signals, recorded {samples[period][0]}")
            for name, ours, theirs in (
                ("signal times", scores.signal_ms, original.signal_ms),
                ("outcomes", scores.labels, original.labels),
                ("probabilities", scores.probabilities[FULL], original.probabilities[family]),
            ):
                if not np.array_equal(ours, theirs):
                    found.append(f"{label}: {name} differ from the common archive")
            brier = round(float(scores.errors[FULL].mean()), 5)
            if period in briers and brier != briers[period][family]:
                found.append(f"{label}: Brier {brier}, recorded {briers[period][family]}")
    return found


def band_problems(expected: dict, scores: AlignedScores) -> list[str]:
    """Il Brier della fascia sul test predittivo, a cinque decimali, se è diverso da quello registrato.

    `scores` sono i punteggi del test predittivo: in validazione la fascia non ha un totale registrato.
    """
    brier = round(float(scores.errors[BAND].mean()), 5)
    recorded = expected["predictive_ranking"]["brier"][REFERENCE_KEYS[1]]
    return [f"{PREDICTIVE} {BAND}: Brier {brier}, recorded {recorded}"] if brier != recorded else []
