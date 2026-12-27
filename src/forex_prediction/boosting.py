"""Gradient boosting ad alberi: modello della specifica, addestramento e previsione iniziale.

Il modulo usa `GradientBoostingClassifier` di scikit-learn (divisioni esatte, nessuna discretizzazione)
con i parametri fissati dalla specifica. Un solo addestramento da 200 iterazioni per trimestre,
versione e profondità: le valutazioni a 50 e 100 iterazioni leggono lo stesso modello.
"""

import warnings
from dataclasses import dataclass
from functools import partial
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow as pa
from scipy.special import softmax
from sklearn.ensemble import GradientBoostingClassifier

from forex_prediction.brier import (
    QUARTER_STARTS_UTC,
    QuarterReport,
    TrainingSet,
    frequencies,
    signal_errors,
    subset_outcomes,
    training_set,
)
from forex_prediction.features import FeatureTable
from forex_prediction.outcomes import SignalOutcomes
from forex_prediction.parallel import Mapper
from forex_prediction.walkforward import (
    MODEL_LIBRARIES,
    PINNED_LIBRARIES,
    VERSIONS,
    check_library_versions,
    check_same_validation_signals,
    feature_matrix,
    iso_utc,
    markdown_table,
    signal_columns,
    training_count_lines,
    training_mask,
    usable_rows,
    validation_mask,
    write_parquet,
)

DEPTHS = (2, 3, 4)
N_ESTIMATORS = (50, 100, 200)
LEARNING_RATE = 0.05
MIN_SAMPLES_LEAF = 20
SEED = 42
INITIAL_TOLERANCE = 1e-12


def make_model(depth: int) -> GradientBoostingClassifier:
    """Modello della specifica con profondità `depth` e il massimo delle iterazioni valutate.

    Campione completo (`subsample=1.0`), tutte le feature (`max_features=None`), nessun arresto
    anticipato (`n_iter_no_change=None`) e previsione iniziale uguale alle frequenze di addestramento
    (`init=None`). Gli altri parametri restano ai predefiniti.
    """
    return GradientBoostingClassifier(
        loss="log_loss",
        learning_rate=LEARNING_RATE,
        n_estimators=max(N_ESTIMATORS),
        subsample=1.0,
        max_depth=depth,
        min_samples_leaf=MIN_SAMPLES_LEAF,
        max_features=None,
        random_state=SEED,
    )


def fit_boosting(X: np.ndarray, y: np.ndarray, depth: int) -> GradientBoostingClassifier:
    """Addestra il modello con profondità `depth` sulle feature grezze `X` e sugli esiti `y`.

    Se in `y` manca una delle classi 0, 1, 2 solleva `ValueError`, perché scikit-learn
    addestrerebbe in silenzio un modello a due classi. Qualunque warning durante `fit`
    (per esempio un parametro deprecato) è un errore, non passa in silenzio: `RuntimeError`.
    """
    present = set(np.unique(y).tolist())
    if present != {0, 1, 2}:
        missing = sorted({0, 1, 2} - present)
        raise ValueError(f"classi presenti {sorted(present)}, attese [0, 1, 2]: manca la classe {missing}")
    model = make_model(depth)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
    if caught:
        item = caught[0]
        raise RuntimeError(f"profondità={depth}: warning inatteso {item.category.__name__}: {item.message}")
    return model


def initial_probabilities(model: GradientBoostingClassifier, X: np.ndarray) -> np.ndarray:
    """Probabilità (n, 3) prima del primo albero: il softmax dei punteggi iniziali del modello.

    Coincidono con le frequenze dei tre esiti nell'addestramento. Si usa il metodo privato
    `_raw_predict_init` perché la versione di scikit-learn è fissata (ADR 0005).
    """
    return softmax(model._raw_predict_init(X), axis=1)


@dataclass(frozen=True)
class BoostingQuarter:
    """Addestramento al confine del trimestre e previsioni sui segnali emessi nel trimestre."""

    quarter_start_ms: int
    training: TrainingSet
    initial: np.ndarray  # (3,) previsione iniziale
    frequencies: np.ndarray  # (3,) frequenze dell'addestramento della versione
    signal_ms: np.ndarray
    labels: np.ndarray
    probabilities: dict[int, np.ndarray]  # iterazioni -> (n, 3)
    model: GradientBoostingClassifier  # il modello a 200 iterazioni, per la riproduzione al segnale (issue #10)


def fit_quarter(
    features: FeatureTable, outcomes: SignalOutcomes, version: str, depth: int, start_ms: int, end_ms: int
) -> BoostingQuarter:
    """Addestra da capo al confine `start_ms` e prevede i segnali emessi in `[start_ms, end_ms)`.

    Il modello riceve le feature grezze della versione, senza standardizzazione, e un peso uguale
    per ogni esempio. Le previsioni a 50, 100 e 200 iterazioni vengono dallo stesso addestramento
    (`staged_predict_proba`). `initial` si calcola sul modello e `frequencies` sull'addestramento
    della versione: confrontarli (`INITIAL_TOLERANCE`) spetta alla fase di riconciliazione.
    `ValueError` con versione e confine se manca un esempio, se manca una classe o se un segnale
    di validazione non ha il trend; `RuntimeError` con lo stesso prefisso per un warning inatteso.
    """
    X = feature_matrix(features, version)
    mask = training_mask(features, outcomes, version, start_ms)
    if not mask.any():
        raise ValueError(f"{version}, confine {iso_utc(start_ms)}: nessun esempio di addestramento")
    training = training_set(subset_outcomes(outcomes, usable_rows(features, version)), start_ms)
    sel = validation_mask(outcomes, start_ms, end_ms)
    X_val = X[sel]
    if np.isnan(X_val).any():
        raise ValueError(f"{version}, confine {iso_utc(start_ms)}: segnali di validazione senza trend")
    try:
        model = fit_boosting(X[mask], outcomes.outcome[mask].astype(np.int64), depth)
    except ValueError as error:
        raise ValueError(f"{version}, confine {iso_utc(start_ms)}: {error}") from error
    except RuntimeError as error:  # warning inatteso: stesso prefisso, stesso tipo di errore
        raise RuntimeError(f"{version}, confine {iso_utc(start_ms)}: {error}") from error
    labels = outcomes.outcome[sel].astype(np.int64)
    if len(labels):
        staged = model.staged_predict_proba(X_val)
        probabilities = {k: p for k, p in zip(range(1, max(N_ESTIMATORS) + 1), staged) if k in N_ESTIMATORS}
    else:
        probabilities = {k: np.empty((0, 3)) for k in N_ESTIMATORS}
    initial = initial_probabilities(model, X[mask][:1])[0]
    return BoostingQuarter(
        start_ms, training, initial, frequencies(training), outcomes.signal_ms[sel], labels, probabilities, model
    )


def predict_stage(model: GradientBoostingClassifier, X: np.ndarray, n_estimators: int) -> np.ndarray:
    """Probabilità (n, 3) del modello dopo i primi `n_estimators` alberi.

    È l'elemento `n_estimators` (contando da 1) di `staged_predict_proba`, lo stesso calcolo da cui
    `fit_quarter` registra le probabilità a 50, 100 e 200 iterazioni.
    """
    if not 1 <= n_estimators <= model.n_estimators_:
        raise ValueError(f"iterazioni {n_estimators} fuori da [1, {model.n_estimators_}]")
    return next(islice(model.staged_predict_proba(X), n_estimators - 1, None))


@dataclass(frozen=True)
class BoostingRun:
    """Una configurazione (versione, profondità, iterazioni) sui trimestri di validazione."""

    version: str
    depth: int
    n_estimators: int
    quarters: list[BoostingQuarter]  # condivisi fra le tre iterazioni della stessa profondità
    brier_by_quarter: list[float]  # nan senza segnali
    brier: float  # media per segnale sui trimestri, non arrotondata


def _make_run(version: str, depth: int, n_estimators: int, quarters: list[BoostingQuarter]) -> BoostingRun:
    """Brier per trimestre e complessivo (media per segnale, ogni segnale pesa uno) di una configurazione."""
    errors = [signal_errors(q.probabilities[n_estimators], q.labels) for q in quarters]
    by_quarter = [float(e.mean()) if len(e) else float("nan") for e in errors]
    total = np.concatenate(errors)
    return BoostingRun(
        version, depth, n_estimators, quarters, by_quarter, float(total.mean()) if len(total) else float("nan")
    )


def _fit_job(features: FeatureTable, outcomes: SignalOutcomes, job: tuple[str, int, int, int]) -> BoostingQuarter:
    """`fit_quarter` su un elemento `(versione, profondità, inizio, fine)` della lista degli addestramenti."""
    return fit_quarter(features, outcomes, *job)


def validate_boosting(
    features: FeatureTable,
    outcomes: SignalOutcomes,
    boundaries: list[int] = QUARTER_STARTS_UTC,
    mapper: Mapper = map,
) -> dict[str, list[BoostingRun]]:
    """Walk-forward della versione base e di quella con trend: 9 configurazioni per versione, sugli stessi segnali.

    Restituisce `{"base": [9 run], "trend": [9 run]}`, ciascuna lista nell'ordine `(profondità, iterazioni)`
    di `DEPTHS` per `N_ESTIMATORS`. Si addestra una sola volta per versione, profondità e confine (200
    iterazioni): le tre run della stessa profondità condividono i trimestri e ne leggono le previsioni
    a 50, 100 e 200 iterazioni. Controlla per prima le versioni delle librerie e che le due versioni
    vedano gli stessi segnali di validazione (altrimenti `ValueError`). `mapper` distribuisce gli addestramenti
    (`parallel.training_map`).
    """
    check_library_versions()
    check_same_validation_signals(features, outcomes, boundaries)
    periods = list(zip(boundaries[:-1], boundaries[1:]))
    jobs = [(version, depth, start, end) for version in VERSIONS for depth in DEPTHS for start, end in periods]
    fitted = iter(mapper(partial(_fit_job, features, outcomes), jobs))
    runs: dict[str, list[BoostingRun]] = {}
    for version in VERSIONS:
        version_runs: list[BoostingRun] = []
        for depth in DEPTHS:
            quarters = list(islice(fitted, len(periods)))
            version_runs += [_make_run(version, depth, k, quarters) for k in N_ESTIMATORS]
        runs[version] = version_runs
    return runs


def select_configuration(runs: list[BoostingRun]) -> BoostingRun:
    """La run con il Brier medio minimo, confrontato prima di arrotondare (ogni segnale pesa uno).

    A parità esatta (`==` sul float) vince la profondità minore, poi meno iterazioni, qualunque sia
    l'ordine della lista: una differenza anche di 1e-12 non è una parità. Va chiamata con le run di
    una sola versione: la scelta è separata per versione.
    """
    if not runs:
        raise ValueError("nessuna run tra cui scegliere")
    return min(runs, key=lambda run: (run.brier, run.depth, run.n_estimators))


def _max_initial_gap(runs: list[BoostingRun]) -> float:
    """Scarto massimo fra previsione iniziale e frequenze di addestramento, su tutte le run e i trimestri."""
    return max(float(np.abs(q.initial - q.frequencies).max()) for run in runs for q in run.quarters)


def brier_table(runs: dict[str, list[BoostingRun]], reference: list[QuarterReport], reference_overall: float) -> str:
    """Tabella markdown dei Brier: una riga per configurazione (versione, profondità, iterazioni)
    e una per il riferimento.

    In testa la libreria con la versione di scikit-learn. Le colonne sono i Brier dei trimestri
    (5 decimali), il complessivo e «scelta» (`sì`) sulla run di `select_configuration` di ciascuna
    versione. Sotto la tabella stanno i conteggi di addestramento per versione e confine e lo scarto
    massimo della previsione iniziale per versione.
    """
    quarter_headers = [f"T{i + 1}" for i in range(len(reference))]
    header = ["versione", "profondità", "iterazioni", *quarter_headers, "complessivo", "scelta"]
    rows = []
    for version_runs in runs.values():
        chosen = select_configuration(version_runs)
        for run in version_runs:
            rows.append(
                [
                    run.version,
                    str(run.depth),
                    str(run.n_estimators),
                    *(f"{b:.5f}" for b in run.brier_by_quarter),
                    f"{run.brier:.5f}",
                    "sì" if run is chosen else "",
                ]
            )
    rows.append(
        ["riferimento principale", "", "", *(f"{q.brier:.5f}" for q in reference), f"{reference_overall:.5f}", ""]
    )
    lines = [f"Libreria: {MODEL_LIBRARIES['boosting']} (scikit-learn {PINNED_LIBRARIES['scikit-learn']})", ""]
    lines += markdown_table(header, rows)
    lines += training_count_lines(
        {
            version: [(q.quarter_start_ms, q.training) for q in version_runs[0].quarters]
            for version, version_runs in runs.items()
        }
    )
    lines += ["", "Scarto massimo della previsione iniziale dalle frequenze di addestramento, per versione:", ""]
    lines += [f"- {version}: {_max_initial_gap(version_runs):.2e}" for version, version_runs in runs.items()]
    return "\n".join(lines) + "\n"


PREDICTION_SCHEMA = pa.schema(
    [
        ("version", pa.string()),
        ("depth", pa.int8()),
        ("n_estimators", pa.int16()),
        ("quarter_start_utc", pa.timestamp("ms", tz="UTC")),
        ("signal_utc", pa.timestamp("ms", tz="UTC")),
        ("p_upper", pa.float64()),
        ("p_lower", pa.float64()),
        ("p_expiry", pa.float64()),
        ("outcome", pa.int8()),
    ]
)


def predictions_table(runs: dict[str, list[BoostingRun]]) -> pa.Table:
    """Tabella delle previsioni: una riga per segnale e per configurazione (versione, profondità, iterazioni).

    Le tre probabilità seguono l'ordine di `Outcome` (superiore, inferiore, scadenza); gli istanti
    sono UTC al millisecondo. Le righe seguono l'ordine di `runs`, poi dei trimestri e dei segnali.
    """
    parts: list[pa.Table] = []
    for version_runs in runs.values():
        for run in version_runs:
            for quarter in run.quarters:
                n = len(quarter.signal_ms)
                p = quarter.probabilities[run.n_estimators]
                parts.append(
                    pa.table(
                        {
                            "version": pa.array([run.version] * n, type=pa.string()),
                            "depth": pa.array(np.full(n, run.depth, dtype=np.int8)),
                            "n_estimators": pa.array(np.full(n, run.n_estimators, dtype=np.int16)),
                            **signal_columns(quarter.quarter_start_ms, quarter.signal_ms, p, quarter.labels),
                        },
                        schema=PREDICTION_SCHEMA,
                    )
                )
    return pa.concat_tables(parts) if parts else PREDICTION_SCHEMA.empty_table()


def write_predictions(runs: dict[str, list[BoostingRun]], path: Path) -> None:
    """Scrive `predictions_table(runs)` in parquet su `path`, creando la cartella se manca."""
    write_parquet(predictions_table(runs), path)
