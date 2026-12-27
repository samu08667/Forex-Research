"""Regressione logistica multinomiale: libreria fissata, standardizzazione, addestramento e walk-forward.

Il modulo riproduce nel walk-forward a quattro trimestri le previsioni della regressione logistica,
nella versione base e in quella con trend, per C = 0,1, 1 e 10. Il modulo standardizza le feature in pip,
addestra con il secondo tentativo per la convergenza e fa il walk-forward. Le librerie fissate e il controllo
delle loro versioni esatte, comuni al gradient boosting, stanno in `walkforward.py`.
"""

import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from forex_prediction.brier import (
    QUARTER_STARTS_UTC,
    QuarterReport,
    TrainingSet,
    signal_errors,
    subset_outcomes,
    training_set,
)
from forex_prediction.features import FeatureTable
from forex_prediction.outcomes import SignalOutcomes
from forex_prediction.walkforward import (
    VERSIONS,
    Standardizer,
    check_library_versions,
    check_same_validation_signals,
    feature_matrix,
    fit_standardizer,
    iso_utc,
    markdown_table,
    pip_columns,
    signal_columns,
    training_count_lines,
    training_mask,
    usable_rows,
    validation_mask,
    write_parquet,
)

C_VALUES = (0.1, 1.0, 10.0)
TOL = 1e-4
MAX_ITER = (200, 1000)  # primo tentativo, secondo tentativo


@dataclass(frozen=True)
class FitRecord:
    """Esito dell'addestramento di una configurazione: C, tentativi, iterazioni e convergenza.

    `message` è il testo del `ConvergenceWarning` del primo tentativo fallito, oppure `""`.
    """

    c: float
    attempts: int
    n_iter: int
    converged: bool
    message: str


class ConvergenceFailure(RuntimeError):
    """L-BFGS non converge nemmeno al secondo tentativo: la configurazione non si valuta."""


def _fit_once(X: np.ndarray, y: np.ndarray, c: float, max_iter: int) -> tuple[LogisticRegression, str]:
    """Un tentativo di addestramento; restituisce il modello e il testo del `ConvergenceWarning` (o `""`).

    Qualsiasi altro warning (per esempio un parametro deprecato) è un errore, non passa in silenzio.
    """
    model = LogisticRegression(C=c, l1_ratio=0.0, solver="lbfgs", tol=TOL, max_iter=max_iter, fit_intercept=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
    messages = []
    for item in caught:
        if issubclass(item.category, ConvergenceWarning):
            messages.append(str(item.message))
        else:
            raise RuntimeError(f"C={c}: warning inatteso {item.category.__name__}: {item.message}")
    return model, " ".join(messages)


def fit_logistic(
    X: np.ndarray, y: np.ndarray, c: float, max_iter: tuple[int, int] = MAX_ITER
) -> tuple[LogisticRegression, FitRecord]:
    """Addestra la logistica multinomiale con C=`c`; senza convergenza ripete da capo con il secondo limite.

    Un tentativo converge se non emette `ConvergenceWarning`. Se anche il secondo non converge
    solleva `ConvergenceFailure` con C e messaggio di scipy: il chiamante aggiunge versione e confine.
    Se in `y` manca una delle classi 0, 1, 2 solleva `ValueError`, perché scikit-learn
    addestrerebbe in silenzio un modello a due classi.
    """
    present = set(np.unique(y).tolist())
    if present != {0, 1, 2}:
        missing = sorted({0, 1, 2} - present)
        raise ValueError(f"classi presenti {sorted(present)}, attese [0, 1, 2]: manca la classe {missing}")
    first_limit, second_limit = max_iter
    model, message = _fit_once(X, y, c, first_limit)
    if not message:
        return model, FitRecord(c, 1, int(model.n_iter_[0]), True, "")
    model, second_message = _fit_once(X, y, c, second_limit)
    if second_message:
        raise ConvergenceFailure(
            f"C={c}: nessuna convergenza con {first_limit} e {second_limit} iterazioni: {second_message}"
        )
    return model, FitRecord(c, 2, int(model.n_iter_[0]), True, message)


@dataclass(frozen=True)
class QuarterFit:
    """Modello addestrato al confine del trimestre e sue previsioni sui segnali emessi nel trimestre."""

    quarter_start_ms: int
    training: TrainingSet
    standardizer: Standardizer
    fit: FitRecord
    signal_ms: np.ndarray
    probabilities: np.ndarray  # (n, 3): superiore, inferiore, scadenza
    labels: np.ndarray
    brier: float  # media per segnale nel trimestre, nan senza segnali
    model: LogisticRegression  # il modello addestrato, per la riproduzione al segnale (issue #10)


@dataclass(frozen=True)
class LogisticRun:
    """Walk-forward di una configurazione (versione, C) sui trimestri di validazione."""

    version: str
    c: float
    quarters: list[QuarterFit]
    brier: float  # media per segnale sui trimestri, non arrotondata


def _fit_quarter(
    features: FeatureTable, outcomes: SignalOutcomes, version: str, c: float, start: int, end: int, X: np.ndarray
) -> tuple[QuarterFit, np.ndarray]:
    """Addestra da capo al confine `start` e prevede i segnali emessi in `[start, end)`."""
    mask = training_mask(features, outcomes, version, start)
    if not mask.any():
        raise ValueError(f"{version}, confine {iso_utc(start)}: nessun esempio di addestramento")
    training = training_set(subset_outcomes(outcomes, usable_rows(features, version)), start)
    columns = pip_columns(VERSIONS[version])
    standardizer = fit_standardizer(X[mask], columns)
    try:
        model, record = fit_logistic(standardizer.transform(X[mask]), outcomes.outcome[mask].astype(np.int64), c)
    except ConvergenceFailure as error:
        raise ConvergenceFailure(f"{version}, confine {iso_utc(start)}: {error}") from error
    except ValueError as error:
        raise ValueError(f"{version}, confine {iso_utc(start)}: {error}") from error
    sel = validation_mask(outcomes, start, end)
    X_val = X[sel]
    if np.isnan(X_val).any():
        raise ValueError(f"{version}, confine {iso_utc(start)}: segnali di validazione senza trend")
    labels = outcomes.outcome[sel].astype(np.int64)
    if len(labels):
        probabilities = model.predict_proba(standardizer.transform(X_val))
    else:
        probabilities = np.empty((0, 3))
    errors = signal_errors(probabilities, labels)
    brier = float(errors.mean()) if len(errors) else float("nan")
    quarter = QuarterFit(
        start, training, standardizer, record, outcomes.signal_ms[sel], probabilities, labels, brier, model
    )
    return quarter, errors


def walk_forward(
    features: FeatureTable, outcomes: SignalOutcomes, version: str, c: float, boundaries: list[int] = QUARTER_STARTS_UTC
) -> LogisticRun:
    """Riaddestra da capo a ogni confine sull'addestramento crescente e valuta il trimestre.

    `boundaries` ha un elemento in più dei trimestri: l'ultimo è la fine dello sviluppo. Ogni segnale
    si attribuisce al trimestre di emissione (`confine_q <= signal_ms < confine_q+1`), anche se il suo
    esito diventa noto dopo. Il Brier complessivo è la media per segnale, non la media dei trimestri.
    Una `ConvergenceFailure` o una classe assente vengono rilanciate con versione e confine nel messaggio.
    """
    X = feature_matrix(features, version)
    quarters: list[QuarterFit] = []
    all_errors: list[np.ndarray] = []
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        quarter, errors = _fit_quarter(features, outcomes, version, c, start, end, X)
        quarters.append(quarter)
        all_errors.append(errors)
    total = np.concatenate(all_errors)
    return LogisticRun(version, c, quarters, float(total.mean()) if len(total) else float("nan"))


def validate_logistic(
    features: FeatureTable, outcomes: SignalOutcomes, boundaries: list[int] = QUARTER_STARTS_UTC
) -> dict[str, list[LogisticRun]]:
    """Walk-forward della versione base e di quella con trend, per ogni C di `C_VALUES`, sugli stessi segnali.

    Restituisce `{"base": [3 run], "trend": [3 run]}`, ciascuna lista nell'ordine di `C_VALUES`.
    Controlla per prima le versioni delle librerie. Le due versioni devono vedere gli stessi segnali
    di validazione: se uno di quelli con esito determinato non ha il trend (`trend_usable()`),
    solleva `ValueError` invece di far scartare qualche segnale alla sola versione con trend.
    """
    check_library_versions()
    check_same_validation_signals(features, outcomes, boundaries)
    return {
        version: [walk_forward(features, outcomes, version, c, boundaries) for c in C_VALUES] for version in VERSIONS
    }


def select_c(runs: list[LogisticRun]) -> LogisticRun:
    """La run con il Brier medio minimo, confrontato prima di arrotondare (ogni segnale pesa uno).

    A parità esatta (`==` sul float) vince la C minore, qualunque sia l'ordine della lista: una
    differenza anche di 1e-12 non è una parità. Va chiamata con le run di una sola versione: la scelta di C
    è separata per versione.
    """
    if not runs:
        raise ValueError("nessuna run tra cui scegliere")
    return min(runs, key=lambda run: (run.brier, run.c))


def brier_table(runs: dict[str, list[LogisticRun]], reference: list[QuarterReport], reference_overall: float) -> str:
    """Tabella markdown dei Brier: una riga per configurazione (versione, C) e una per il riferimento.

    Le colonne sono i Brier dei trimestri (5 decimali), il complessivo, il massimo di tentativi e di
    iterazioni tra i trimestri e «scelta» (`sì`) sulla run di `select_c` di ciascuna versione. Sotto la
    tabella stanno i conteggi di addestramento per versione e confine.
    """
    quarter_headers = [f"T{i + 1}" for i in range(len(reference))]
    header = ["versione", "C", *quarter_headers, "complessivo", "tentativi", "iterazioni max", "scelta"]
    rows = []
    for version_runs in runs.values():
        chosen = select_c(version_runs)
        for run in version_runs:
            rows.append(
                [
                    run.version,
                    f"{run.c:g}",
                    *(f"{q.brier:.5f}" for q in run.quarters),
                    f"{run.brier:.5f}",
                    str(max(q.fit.attempts for q in run.quarters)),
                    str(max(q.fit.n_iter for q in run.quarters)),
                    "sì" if run is chosen else "",
                ]
            )
    rows.append(
        ["riferimento principale", "", *(f"{q.brier:.5f}" for q in reference), f"{reference_overall:.5f}", "", "", ""]
    )
    lines = markdown_table(header, rows)
    lines += training_count_lines(
        {
            version: [(q.quarter_start_ms, q.training) for q in version_runs[0].quarters]
            for version, version_runs in runs.items()
        }
    )
    return "\n".join(lines) + "\n"


PREDICTION_SCHEMA = pa.schema(
    [
        ("version", pa.string()),
        ("c", pa.float64()),
        ("quarter_start_utc", pa.timestamp("ms", tz="UTC")),
        ("signal_utc", pa.timestamp("ms", tz="UTC")),
        ("p_upper", pa.float64()),
        ("p_lower", pa.float64()),
        ("p_expiry", pa.float64()),
        ("outcome", pa.int8()),
    ]
)


def predictions_table(runs: dict[str, list[LogisticRun]]) -> pa.Table:
    """Tabella delle previsioni: una riga per segnale e per configurazione (versione, C).

    Le tre probabilità seguono l'ordine di `Outcome` (superiore, inferiore, scadenza); gli istanti
    sono UTC al millisecondo. Le righe seguono l'ordine di `runs`, poi dei trimestri e dei segnali.
    """
    parts: list[pa.Table] = []
    for version_runs in runs.values():
        for run in version_runs:
            for quarter in run.quarters:
                n = len(quarter.signal_ms)
                parts.append(
                    pa.table(
                        {
                            "version": pa.array([run.version] * n, type=pa.string()),
                            "c": pa.array(np.full(n, run.c, dtype=np.float64)),
                            **signal_columns(
                                quarter.quarter_start_ms, quarter.signal_ms, quarter.probabilities, quarter.labels
                            ),
                        },
                        schema=PREDICTION_SCHEMA,
                    )
                )
    return pa.concat_tables(parts) if parts else PREDICTION_SCHEMA.empty_table()


def write_predictions(runs: dict[str, list[LogisticRun]], path: Path) -> None:
    """Scrive `predictions_table(runs)` in parquet su `path`, creando la cartella se manca."""
    write_parquet(predictions_table(runs), path)
