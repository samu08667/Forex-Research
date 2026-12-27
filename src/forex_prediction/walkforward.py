"""Parti del walk-forward comuni a più famiglie di modelli: librerie fissate, matrice per versione,
maschera di addestramento e segnali di validazione.

Le librerie e le loro versioni esatte sono registrate prima della validazione e restano le stesse
in tutti i trimestri. La versione base e quella con trend scelgono le feature; l'addestramento usa
solo esiti noti strettamente prima del confine, la validazione i segnali emessi nel trimestre.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from forex_prediction.brier import TrainingSet, training_rows
from forex_prediction.features import BASE_COLUMNS, TREND_COLUMNS, FeatureTable
from forex_prediction.outcomes import Outcome, SignalOutcomes
from forex_prediction.sessions import CENTERS

PINNED_LIBRARIES = {"scikit-learn": "1.9.1", "scipy": "1.18.1", "numpy": "2.5.5"}
MODEL_LIBRARIES = {
    "logistic": "sklearn.linear_model.LogisticRegression",
    "boosting": "sklearn.ensemble.GradientBoostingClassifier",
    "mlp": "forex_prediction.mlp.MLPTraining (numpy)",
}
VERSIONS = {"base": BASE_COLUMNS, "trend": TREND_COLUMNS}


def installed_version(name: str) -> str:
    """Versione installata della libreria `name`, letta dai metadati del pacchetto."""
    return metadata.version(name)


def check_library_versions() -> None:
    """Verifica che le librerie installate abbiano esattamente le versioni registrate.

    Solleva `RuntimeError` nominando la libreria, la versione installata e quella registrata.
    """
    for name, pinned in PINNED_LIBRARIES.items():
        installed = installed_version(name)
        if installed != pinned:
            raise RuntimeError(f"{name}: versione installata {installed}, versione registrata {pinned}")


def feature_matrix(features: FeatureTable, version: str) -> np.ndarray:
    """Matrice delle feature della versione: `base()` o `trend()`."""
    if version not in VERSIONS:
        raise ValueError(f"versione {version!r} sconosciuta, attese {sorted(VERSIONS)}")
    return features.trend() if version == "trend" else features.base()


def usable_rows(features: FeatureTable, version: str) -> np.ndarray:
    """Righe utilizzabili nell'addestramento: tutte per la base, `trend_usable()` per il trend."""
    if version not in VERSIONS:
        raise ValueError(f"versione {version!r} sconosciuta, attese {sorted(VERSIONS)}")
    if version == "trend":
        return features.trend_usable()
    return np.ones(len(features.signal_ms), dtype=bool)


def pip_columns(columns: tuple[str, ...]) -> tuple[int, ...]:
    """Indici delle feature in pip: le colonne che non sono indicatori di sessione (`CENTERS`)."""
    return tuple(i for i, name in enumerate(columns) if name not in CENTERS)


@dataclass(frozen=True)
class Standardizer:
    """Media e deviazione standard (`ddof=0`) delle feature in pip, stimate sul solo addestramento."""

    columns: tuple[int, ...]
    mean: np.ndarray
    std: np.ndarray

    @property
    def constant(self) -> tuple[int, ...]:
        """Colonne della matrice con deviazione standard nulla nell'addestramento."""
        return tuple(c for c, s in zip(self.columns, self.std) if s == 0)

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Copia di `X` con le feature in pip standardizzate; gli indicatori di sessione restano invariati.

        Una feature costante nell'addestramento vale 0 anche in previsione: si divide per 1 e poi si azzera.
        """
        out = np.array(X, dtype=float, copy=True)
        columns = list(self.columns)
        zero = self.std == 0
        divisor = np.where(zero, 1.0, self.std)
        scaled = (out[:, columns] - self.mean) / divisor
        scaled[:, zero] = 0.0
        out[:, columns] = scaled
        return out


def fit_standardizer(X_train: np.ndarray, columns: tuple[int, ...]) -> Standardizer:
    """Stima media e deviazione standard (`ddof=0`) delle colonne `columns` sull'addestramento.

    Una colonna è costante se minimo e massimo coincidono: numpy darebbe una deviazione standard
    di circa 1e-17 per valori come 0,1, che non è zero. Per quelle colonne si registra `std = 0`.
    """
    selected = np.asarray(X_train, dtype=float)[:, list(columns)]
    std = selected.std(axis=0, ddof=0)
    std[selected.min(axis=0) == selected.max(axis=0)] = 0.0
    return Standardizer(columns=tuple(columns), mean=selected.mean(axis=0), std=std)


def iso_utc(ms: int) -> str:
    """Istante in ms come istante UTC ISO 8601."""
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()


def training_mask(features: FeatureTable, outcomes: SignalOutcomes, version: str, boundary_ms: int) -> np.ndarray:
    """Righe di addestramento: esito non indeterminato e noto strettamente prima di `boundary_ms`.

    Per la versione con trend si aggiunge `trend_usable()`. `ValueError` se le due tabelle non
    descrivono gli stessi segnali nello stesso ordine.
    """
    if not np.array_equal(features.signal_ms, outcomes.signal_ms):
        raise ValueError("features.signal_ms e outcomes.signal_ms sono diversi")
    return training_rows(outcomes, boundary_ms) & usable_rows(features, version)


def validation_mask(outcomes: SignalOutcomes, start_ms: int, end_ms: int) -> np.ndarray:
    """Segnali di validazione: emessi in `[start_ms, end_ms)` e con esito non indeterminato."""
    return (
        (outcomes.signal_ms >= start_ms) & (outcomes.signal_ms < end_ms) & (outcomes.outcome != Outcome.INDETERMINATE)
    )


def check_same_validation_signals(features: FeatureTable, outcomes: SignalOutcomes, boundaries: list[int]) -> None:
    """Controlla che la versione base e quella con trend vedano gli stessi segnali di validazione.

    Se uno dei segnali di validazione con esito determinato non ha il trend (`trend_usable()`),
    solleva `ValueError` invece di far scartare qualche segnale alla sola versione con trend.
    """
    in_validation = validation_mask(outcomes, boundaries[0], boundaries[-1])
    missing = int((in_validation & ~features.trend_usable()).sum())
    if missing:
        raise ValueError(f"{missing} segnali di validazione senza trend: le due versioni vedrebbero segnali diversi")


def signal_columns(
    quarter_start_ms: int, signal_ms: np.ndarray, probabilities: np.ndarray, labels: np.ndarray
) -> dict[str, pa.Array]:
    """Colonne per segnale comuni alle tabelle di previsioni: confine, istante, tre probabilità, esito.

    Le tre probabilità `probabilities[:, 0..2]` seguono l'ordine di `Outcome` (superiore, inferiore,
    scadenza); i due istanti sono UTC al millisecondo. Le colonne di configurazione (versione, C,
    profondità...) le aggiunge il chiamante davanti a queste.
    """
    n = len(signal_ms)
    return {
        "quarter_start_utc": pa.array(np.full(n, quarter_start_ms, dtype=np.int64)).cast(pa.timestamp("ms", tz="UTC")),
        "signal_utc": pa.array(np.asarray(signal_ms, dtype=np.int64)).cast(pa.timestamp("ms", tz="UTC")),
        "p_upper": pa.array(np.ascontiguousarray(probabilities[:, 0], dtype=np.float64)),
        "p_lower": pa.array(np.ascontiguousarray(probabilities[:, 1], dtype=np.float64)),
        "p_expiry": pa.array(np.ascontiguousarray(probabilities[:, 2], dtype=np.float64)),
        "outcome": pa.array(np.asarray(labels, dtype=np.int8)),
    }


def write_parquet(table: pa.Table, path: Path) -> None:
    """Scrive `table` in parquet su `path`, creando la cartella se manca."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path)


def markdown_table(header: list[str], rows: list[list[str]]) -> list[str]:
    """Righe di una tabella markdown: intestazione, separatore e una riga per ogni lista di celle."""
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(cells) + " |" for cells in rows]
    return lines


def training_count_lines(trainings: dict[str, list[tuple[int, TrainingSet]]]) -> list[str]:
    """Elenco dei conteggi di addestramento (superiore, inferiore, scadenza) per versione e confine.

    `trainings` associa a ogni versione i suoi (confine in ms, addestramento). Le righe, precedute
    da titolo e riga vuota, vanno sotto la tabella dei Brier.
    """
    lines = ["", "Conteggi di addestramento (superiore, inferiore, scadenza) per versione e confine:", ""]
    for version, items in trainings.items():
        for start_ms, t in items:
            lines.append(
                f"- {version}, {iso_utc(start_ms)}: n={t.n}, "
                f"superiore {t.counts[0]}, inferiore {t.counts[1]}, scadenza {t.counts[2]}"
            )
    return lines
