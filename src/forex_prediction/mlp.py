"""Rete neurale multistrato (MLP): modello della specifica, costanti e addestramento.

Il modulo contiene un'implementazione propria in numpy (float64): `sklearn.neural_network.MLPClassifier`
non rispetta la specifica (inizializzazione di pesi e bias, stato di Adam perso nei prolungamenti).
La rete ha input `n_in` (7 base, 9 trend), uno strato nascosto ReLU da 8 o 16 neuroni e tre punteggi
con softmax, nell'ordine di `Outcome` (superiore, inferiore, scadenza). Perdita: entropia incrociata
media sul gruppo, senza dropout, penalità L2 né weight decay. Ottimizzatore: Adam con correzione dei momenti.
"""

from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow as pa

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
from forex_prediction.parallel import Mapper
from forex_prediction.walkforward import (
    MODEL_LIBRARIES,
    PINNED_LIBRARIES,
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

HIDDEN_SIZES = (8, 16)
FIRST_EPOCHS = (10, 25, 50)
EXTENSION_CHECKPOINTS = (50, 100, 200)
MAX_EPOCHS = 400
MIN_IMPROVEMENT = 0.001
BATCH_SIZE = 64
LEARNING_RATE = 0.001
BETA1 = 0.9
BETA2 = 0.999
EPSILON = 1e-8
SEED = 42
CLASSES = (0, 1, 2)


def _softmax(scores: np.ndarray) -> np.ndarray:
    """Softmax per riga, stabile: sottrae il massimo della riga prima dell'esponenziale."""
    shifted = scores - scores.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


class MLPWeights(NamedTuple):
    """Pesi e bias della rete a una durata, nell'ordine W1, b1, W2, b2."""

    W1: np.ndarray
    b1: np.ndarray
    W2: np.ndarray
    b2: np.ndarray


def _forward(weights: MLPWeights, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pre-attivazioni nascoste, attivazioni ReLU e punteggi delle tre classi."""
    pre = X @ weights.W1 + weights.b1
    hidden = np.maximum(pre, 0.0)
    return pre, hidden, hidden @ weights.W2 + weights.b2


def predict_weights(weights: MLPWeights, X: np.ndarray) -> np.ndarray:
    """Probabilità (n, 3) nell'ordine di `Outcome` della rete con i pesi `weights`.

    È lo stesso calcolo di `MLPTraining.predict_proba`, che lo chiama con i pesi attuali.
    """
    return _softmax(_forward(weights, np.asarray(X, dtype=np.float64))[2])


class MLPTraining:
    """Un addestramento della MLP: pesi, stato di Adam e generatore, prolungabile dallo stesso stato.

    Il generatore `np.random.default_rng(seed)` nasce con l'addestramento e resta sull'oggetto:
    estrae prima `W1` (He normale), poi `W2` (Glorot uniforme), poi una permutazione per epoca.
    Così `train_to` prolunga lo stesso flusso e un prolungamento coincide con un addestramento
    ininterrotto. I momenti di Adam `m`, `v` e il contatore `steps` proseguono anch'essi.
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, hidden: int, seed: int = SEED):
        self.X = np.array(X, dtype=np.float64)
        self.y = np.array(y, dtype=np.int64)
        missing = [c for c in CLASSES if not (self.y == c).any()]
        if missing:
            raise ValueError(f"classi assenti dall'addestramento della MLP: {missing}")
        n_in = self.X.shape[1]
        self.rng = np.random.default_rng(seed)
        self.W1 = self.rng.normal(0.0, np.sqrt(2.0 / n_in), (n_in, hidden))
        bound = np.sqrt(6.0 / (hidden + len(CLASSES)))
        self.W2 = self.rng.uniform(-bound, bound, (hidden, len(CLASSES)))
        self.b1 = np.zeros(hidden)
        self.b2 = np.zeros(len(CLASSES))
        self.m = [np.zeros_like(p) for p in self._parameters()]
        self.v = [np.zeros_like(p) for p in self._parameters()]
        self.epochs = 0
        self.steps = 0

    def _parameters(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Pesi e bias nell'ordine W1, b1, W2, b2 (gli stessi oggetti, aggiornati sul posto)."""
        return self.W1, self.b1, self.W2, self.b2

    def _forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Pre-attivazioni nascoste, attivazioni ReLU e punteggi delle tre classi."""
        return _forward(MLPWeights(*self._parameters()), X)

    def weights(self) -> MLPWeights:
        """Copia dei pesi e dei bias attuali: non cambia quando la rete si prolunga."""
        return MLPWeights(*(p.copy() for p in self._parameters()))

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Probabilità (n, 3) nell'ordine di `Outcome`; non consuma il generatore."""
        return predict_weights(MLPWeights(*self._parameters()), X)

    def loss(self, X: np.ndarray, y: np.ndarray) -> float:
        """Entropia incrociata media, dal logaritmo della softmax calcolato in forma stabile."""
        scores = self._forward(np.asarray(X, dtype=np.float64))[2]
        shifted = scores - scores.max(axis=1, keepdims=True)
        log_probabilities = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        y = np.asarray(y, dtype=np.int64)
        return float(-log_probabilities[np.arange(len(y)), y].mean())

    def gradients(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Gradienti dW1, db1, dW2, db2 della perdita media sugli esempi dati (ReLU'(0) = 0)."""
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        pre, hidden, scores = self._forward(X)
        delta = _softmax(scores)
        delta[np.arange(len(y)), y] -= 1.0
        delta /= len(y)
        dW2 = hidden.T @ delta
        db2 = delta.sum(axis=0)
        delta_hidden = (delta @ self.W2.T) * (pre > 0.0)
        dW1 = X.T @ delta_hidden
        db1 = delta_hidden.sum(axis=0)
        return dW1, db1, dW2, db2

    def _adam_step(self, X: np.ndarray, y: np.ndarray) -> None:
        """Un aggiornamento di Adam (Kingma e Ba, con correzione dei momenti) su un gruppo."""
        self.steps += 1
        correction1 = 1.0 - BETA1**self.steps
        correction2 = 1.0 - BETA2**self.steps
        for parameter, gradient, m, v in zip(self._parameters(), self.gradients(X, y), self.m, self.v):
            m *= BETA1
            m += (1.0 - BETA1) * gradient
            v *= BETA2
            v += (1.0 - BETA2) * gradient**2
            parameter -= LEARNING_RATE * (m / correction1) / (np.sqrt(v / correction2) + EPSILON)

    def _all_finite(self) -> bool:
        """Vero se pesi, bias e momenti di Adam sono tutti finiti."""
        return all(np.isfinite(a).all() for a in (*self._parameters(), *self.m, *self.v))

    def train_to(self, epochs: int) -> None:
        """Prolunga l'addestramento fino a `epochs` epoche totali, dallo stesso stato.

        Un'epoca: una permutazione degli esempi, poi un aggiornamento di Adam per ogni gruppo
        da `BATCH_SIZE`, compreso l'ultimo più piccolo. Gli avvisi numerici di numpy sono
        soppressi: la finitezza di pesi e momenti è controllata dopo ogni aggiornamento.
        """
        if epochs < self.epochs:
            raise ValueError(f"l'addestramento è già a {self.epochs} epoche: non può tornare a {epochs}")
        n = len(self.y)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore", under="ignore"):
            while self.epochs < epochs:
                order = self.rng.permutation(n)
                for start in range(0, n, BATCH_SIZE):
                    batch = order[start : start + BATCH_SIZE]
                    self._adam_step(self.X[batch], self.y[batch])
                    if not self._all_finite():
                        raise RuntimeError(f"parametri non finiti della MLP all'epoca {self.epochs + 1}")
                self.epochs += 1


@dataclass
class MLPQuarter:
    """Addestramento al confine del trimestre e previsioni sui segnali emessi nel trimestre, per durata.

    La rete nasce a 0 epoche e si prolunga con `advance_to`: le previsioni di ogni durata raggiunta
    restano in `probabilities` e una copia dei pesi in `snapshots`, per la riproduzione al segnale
    (issue #10). `X_val` è già standardizzata con le statistiche dell'addestramento.
    """

    quarter_start_ms: int
    training: TrainingSet  # conteggi delle tre classi dell'addestramento della versione
    standardizer: Standardizer
    network: MLPTraining
    X_val: np.ndarray  # segnali del trimestre, già standardizzati
    signal_ms: np.ndarray
    labels: np.ndarray
    probabilities: dict[int, np.ndarray]  # epoche -> (n, 3)
    version: str
    snapshots: dict[int, MLPWeights] = field(default_factory=dict)  # epoche -> copia dei pesi

    def advance_to(self, epochs: int) -> None:
        """Porta la rete a `epochs` epoche e registra le previsioni sui segnali del trimestre.

        Una divergenza numerica (`RuntimeError` della rete) è rilanciata con versione, confine e neuroni.
        """
        try:
            self.network.train_to(epochs)
        except RuntimeError as error:
            raise RuntimeError(
                f"{self.version}, confine {iso_utc(self.quarter_start_ms)}, {self.network.W1.shape[1]} neuroni: {error}"
            ) from error
        self.probabilities[epochs] = self.network.predict_proba(self.X_val)
        self.snapshots[epochs] = self.network.weights()


def fit_quarter(
    features: FeatureTable, outcomes: SignalOutcomes, version: str, hidden: int, start_ms: int, end_ms: int
) -> MLPQuarter:
    """Costruisce la rete (0 epoche) al confine `start_ms` e prepara i segnali emessi in `[start_ms, end_ms)`.

    La rete riceve le feature della versione standardizzate sull'addestramento del trimestre e un peso
    uguale per ogni esempio; i segnali del trimestre sono standardizzati con le stesse statistiche.
    `ValueError` con versione e confine se manca un esempio, se manca una classe o se un segnale
    di validazione non ha il trend.
    """
    X = feature_matrix(features, version)
    mask = training_mask(features, outcomes, version, start_ms)
    if not mask.any():
        raise ValueError(f"{version}, confine {iso_utc(start_ms)}: nessun esempio di addestramento")
    training = training_set(subset_outcomes(outcomes, usable_rows(features, version)), start_ms)
    standardizer = fit_standardizer(X[mask], pip_columns(VERSIONS[version]))
    sel = validation_mask(outcomes, start_ms, end_ms)
    X_val = X[sel]
    if np.isnan(X_val).any():
        raise ValueError(f"{version}, confine {iso_utc(start_ms)}: segnali di validazione senza trend")
    try:
        network = MLPTraining(standardizer.transform(X[mask]), outcomes.outcome[mask].astype(np.int64), hidden)
    except ValueError as error:
        raise ValueError(f"{version}, confine {iso_utc(start_ms)}: {error}") from error
    return MLPQuarter(
        start_ms,
        training,
        standardizer,
        network,
        standardizer.transform(X_val),
        outcomes.signal_ms[sel],
        outcomes.outcome[sel].astype(np.int64),
        {},
        version,
    )


@dataclass(frozen=True)
class MLPRun:
    """Una configurazione (versione, neuroni, epoche) sui trimestri di validazione."""

    version: str
    hidden: int
    epochs: int
    quarters: list[MLPQuarter]  # condivisi fra le durate della stessa combinazione
    brier_by_quarter: list[float]  # nan senza segnali
    brier: float  # media per segnale sui trimestri, non arrotondata


@dataclass(frozen=True)
class Extension:
    """Decisione di prolungamento a una durata di controllo (50, 100 o 200 epoche)."""

    version: str
    hidden: int
    checkpoint: int
    best_previous: float  # miglior Brier delle durate precedenti della combinazione
    brier: float  # Brier della durata di controllo
    improvement: float  # best_previous - brier
    extended: bool


@dataclass(frozen=True)
class MLPValidation:
    """Run e decisioni di prolungamento di tutte le combinazioni, per versione."""

    runs: dict[str, list[MLPRun]]  # per versione, nell'ordine (neuroni, epoche)
    extensions: dict[str, list[Extension]]


def extension_decision(previous: list[float], current: float) -> tuple[float, bool]:
    """Miglioramento della durata appena valutata sul miglior Brier precedente, e se autorizza il prolungamento.

    `previous` contiene i Brier di tutte le durate già valutate della combinazione, non solo l'ultima.
    Il miglioramento `min(previous) - current` si calcola una volta e si confronta con `MIN_IMPROVEMENT`.
    """
    improvement = min(previous) - current
    return improvement, improvement >= MIN_IMPROVEMENT


def _make_run(version: str, hidden: int, epochs: int, quarters: list[MLPQuarter]) -> MLPRun:
    """Brier per trimestre e complessivo (media per segnale, ogni segnale pesa uno) di una configurazione."""
    errors = [signal_errors(q.probabilities[epochs], q.labels) for q in quarters]
    by_quarter = [float(e.mean()) if len(e) else float("nan") for e in errors]
    total = np.concatenate(errors)
    return MLPRun(version, hidden, epochs, quarters, by_quarter, float(total.mean()) if len(total) else float("nan"))


def validate_combination(
    features: FeatureTable, outcomes: SignalOutcomes, version: str, hidden: int, boundaries: list[int]
) -> tuple[list[MLPRun], list[Extension]]:
    """Durate valutate di una combinazione (versione, neuroni) e decisioni di prolungamento.

    Una rete per trimestre, portata a 10, 25 e 50 epoche. A 50, 100 e 200 si prosegue (raddoppiando,
    dagli stessi pesi e dallo stesso stato di Adam) solo se il Brier aggregato migliora di almeno
    `MIN_IMPROVEMENT` sul miglior Brier di tutte le durate precedenti. A 400 epoche non c'è altro controllo.
    L'ultima durata valutata resta fra le run, anche quando non ha autorizzato il prolungamento.
    """
    quarters = [
        fit_quarter(features, outcomes, version, hidden, start, end)
        for start, end in zip(boundaries[:-1], boundaries[1:])
    ]
    runs: list[MLPRun] = []
    extensions: list[Extension] = []
    for epochs in FIRST_EPOCHS:
        for quarter in quarters:
            quarter.advance_to(epochs)
        runs.append(_make_run(version, hidden, epochs, quarters))
    epochs = FIRST_EPOCHS[-1]
    while epochs in EXTENSION_CHECKPOINTS:
        best_previous = min(run.brier for run in runs[:-1])
        improvement, extended = extension_decision([run.brier for run in runs[:-1]], runs[-1].brier)
        extensions.append(Extension(version, hidden, epochs, best_previous, runs[-1].brier, improvement, extended))
        if not extended:
            break
        epochs *= 2
        for quarter in quarters:
            quarter.advance_to(epochs)
        runs.append(_make_run(version, hidden, epochs, quarters))
    return runs, extensions


def _validate_job(
    features: FeatureTable, outcomes: SignalOutcomes, boundaries: list[int], job: tuple[str, int]
) -> tuple[list[MLPRun], list[Extension]]:
    """`validate_combination` su un elemento `(versione, neuroni)` della lista delle combinazioni."""
    return validate_combination(features, outcomes, *job, boundaries)


def validate_mlp(
    features: FeatureTable,
    outcomes: SignalOutcomes,
    boundaries: list[int] = QUARTER_STARTS_UTC,
    mapper: Mapper = map,
) -> MLPValidation:
    """Walk-forward della MLP: le combinazioni (versione, neuroni) con le loro durate, sugli stessi segnali.

    Controlla per prime le versioni delle librerie e che le due versioni vedano gli stessi segnali di
    validazione (altrimenti `ValueError`). Poi, per ogni versione di `VERSIONS` e ogni numero di neuroni
    di `HIDDEN_SIZES`, in quest'ordine, chiama `validate_combination`. `mapper` distribuisce le combinazioni
    (`parallel.training_map`).
    """
    check_library_versions()
    check_same_validation_signals(features, outcomes, boundaries)
    runs: dict[str, list[MLPRun]] = {version: [] for version in VERSIONS}
    extensions: dict[str, list[Extension]] = {version: [] for version in VERSIONS}
    jobs = [(version, hidden) for version in VERSIONS for hidden in HIDDEN_SIZES]
    results = mapper(partial(_validate_job, features, outcomes, boundaries), jobs)
    for (version, _), (combination_runs, combination_extensions) in zip(jobs, results):
        runs[version] += combination_runs
        extensions[version] += combination_extensions
    return MLPValidation(runs, extensions)


def select_configuration(runs: list[MLPRun]) -> MLPRun:
    """La run con il Brier medio minimo, confrontato prima di arrotondare (ogni segnale pesa uno).

    A parità esatta (`==` sul float) vince il numero minore di neuroni, poi meno epoche, qualunque
    sia l'ordine della lista: una differenza anche di 1e-12 non è una parità. Va chiamata con le
    run di una sola versione: la scelta è separata per versione.
    """
    if not runs:
        raise ValueError("nessuna run tra cui scegliere")
    return min(runs, key=lambda run: (run.brier, run.hidden, run.epochs))


def _constant_feature_lines(validation: MLPValidation) -> list[str]:
    """Feature in pip costanti nell'addestramento, per versione e confine («nessuna» se mancano).

    La standardizzazione dipende solo da versione e confine: si legge dalla prima run di ciascuna versione.
    """
    lines = ["", "Feature in pip costanti nell'addestramento, per versione e confine:", ""]
    for version, version_runs in validation.runs.items():
        for quarter in version_runs[0].quarters:
            names = [VERSIONS[version][column] for column in quarter.standardizer.constant]
            lines.append(
                f"- {version}, {iso_utc(quarter.quarter_start_ms)}: {', '.join(names) if names else 'nessuna'}"
            )
    return lines


def _extension_lines(validation: MLPValidation) -> list[str]:
    """Una riga per `Extension`: Brier a 6 decimali, miglioramento con segno e decisione di prolungamento."""
    lines = ["", "Prolungamenti (miglior Brier precedente, Brier, miglioramento):", ""]
    for version_extensions in validation.extensions.values():
        for e in version_extensions:
            decision = f"prolunga a {2 * e.checkpoint}" if e.extended else "si ferma"
            lines.append(
                f"- {e.version}, {e.hidden} neuroni, a {e.checkpoint} epoche: "
                f"{e.best_previous:.6f}, {e.brier:.6f}, miglioramento {e.improvement:+.6f} → {decision}"
            )
    return lines


def brier_table(validation: MLPValidation, reference: list[QuarterReport], reference_overall: float) -> str:
    """Tabella markdown dei Brier: una riga per configurazione (versione, neuroni, epoche) e una per il riferimento.

    In testa la libreria con la versione di numpy. Le colonne sono i Brier dei trimestri (5 decimali),
    il complessivo e «scelta» (`sì`) sulla run di `select_configuration` di ciascuna versione. Sotto
    la tabella stanno i prolungamenti con il miglioramento che li ha autorizzati o fermati, i conteggi
    di addestramento e le feature in pip costanti, per versione e confine.
    """
    quarter_headers = [f"T{i + 1}" for i in range(len(reference))]
    header = ["versione", "neuroni", "epoche", *quarter_headers, "complessivo", "scelta"]
    rows = []
    for version_runs in validation.runs.values():
        chosen = select_configuration(version_runs)
        for run in version_runs:
            rows.append(
                [
                    run.version,
                    str(run.hidden),
                    str(run.epochs),
                    *(f"{b:.5f}" for b in run.brier_by_quarter),
                    f"{run.brier:.5f}",
                    "sì" if run is chosen else "",
                ]
            )
    rows.append(
        ["riferimento principale", "", "", *(f"{q.brier:.5f}" for q in reference), f"{reference_overall:.5f}", ""]
    )
    lines = [f"Libreria: {MODEL_LIBRARIES['mlp']} (numpy {PINNED_LIBRARIES['numpy']})", ""]
    lines += markdown_table(header, rows)
    lines += _extension_lines(validation)
    lines += training_count_lines(
        {
            version: [(q.quarter_start_ms, q.training) for q in version_runs[0].quarters]
            for version, version_runs in validation.runs.items()
        }
    )
    lines += _constant_feature_lines(validation)
    return "\n".join(lines) + "\n"


PREDICTION_SCHEMA = pa.schema(
    [
        ("version", pa.string()),
        ("hidden", pa.int8()),
        ("epochs", pa.int16()),
        ("quarter_start_utc", pa.timestamp("ms", tz="UTC")),
        ("signal_utc", pa.timestamp("ms", tz="UTC")),
        ("p_upper", pa.float64()),
        ("p_lower", pa.float64()),
        ("p_expiry", pa.float64()),
        ("outcome", pa.int8()),
    ]
)


def predictions_table(validation: MLPValidation) -> pa.Table:
    """Tabella delle previsioni: una riga per segnale e per configurazione (versione, neuroni, epoche).

    Le tre probabilità seguono l'ordine di `Outcome` (superiore, inferiore, scadenza); gli istanti
    sono UTC al millisecondo. Le righe seguono l'ordine di `validation.runs`, poi dei trimestri e dei segnali.
    """
    parts: list[pa.Table] = []
    for version_runs in validation.runs.values():
        for run in version_runs:
            for quarter in run.quarters:
                n = len(quarter.signal_ms)
                parts.append(
                    pa.table(
                        {
                            "version": pa.array([run.version] * n, type=pa.string()),
                            "hidden": pa.array(np.full(n, run.hidden, dtype=np.int8)),
                            "epochs": pa.array(np.full(n, run.epochs, dtype=np.int16)),
                            **signal_columns(
                                quarter.quarter_start_ms,
                                quarter.signal_ms,
                                quarter.probabilities[run.epochs],
                                quarter.labels,
                            ),
                        },
                        schema=PREDICTION_SCHEMA,
                    )
                )
    return pa.concat_tables(parts) if parts else PREDICTION_SCHEMA.empty_table()


def write_predictions(validation: MLPValidation, path: Path) -> None:
    """Scrive `predictions_table(validation)` in parquet su `path`, creando la cartella se manca."""
    write_parquet(predictions_table(validation), path)
