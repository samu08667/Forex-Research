"""Archivio privato di previsioni e trade, comune agli script di analisi dei ticket #58-#66.

`scripts/build_analysis_archive.py` scrive in `artifacts/analysis/`, fuori da git, due tabelle Parquet:

- `FORECASTS`: una riga per periodo, previsore e segnale valutabile, con le tre probabilità, l'esito e le quantità
  note al segnale;
- `TRADES`: una riga per simulazione e segnale, anche senza ingresso (`decision` ne dice il motivo). Un ingresso
  con risultato sconosciuto ha `known` falso e pip netti `nan`: resta contato e non diventa zero.

`outcome`, `decision` e `choice` sono i valori di `Outcome`, `Decision` e `Choice`. I metadati di ogni file dicono da
quale commit, dati e codice viene; `read_archive` rifiuta un file di altri dati o di altro codice.
"""

import hashlib
import math
import os
import subprocess
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from forex_prediction.account import CENTI_LOTS_PER_LOT, one_lot_decisions
from forex_prediction.brier import ECONOMIC_BOUNDARIES, QUARTER_STARTS_UTC, TEST_BOUNDARIES
from forex_prediction.candidate_models import model_key
from forex_prediction.ingest import stat_fingerprint
from forex_prediction.outcomes import Outcome, SignalBarriers
from forex_prediction.paths import CONFIG_DIR, DATASET_DIR, PROJECT_ROOT
from forex_prediction.predictive_comparisons import Forecast, aligned_scores, reference_forecasts
from forex_prediction.reconcile.economic import as_trade_life
from forex_prediction.reconcile.pipeline import Pipeline
from forex_prediction.training_cache import import_closure, library_versions, module_source, normalized_source
from forex_prediction.validation_simulations import ValidationSimulation, barrier_rows
from forex_prediction.version_choice import FAMILIES, selected_run
from forex_prediction.walkforward import VERSIONS, validation_mask, write_parquet

ARCHIVE_DIR = PROJECT_ROOT / "artifacts" / "analysis"
FORECASTS = ARCHIVE_DIR / "forecasts.parquet"
TRADES = ARCHIVE_DIR / "trades.parquet"
VALIDATION, PREDICTIVE, ECONOMIC = "validation", "predictive", "economic"  # valori della colonna `period`

Columns = dict[str, np.ndarray]


def revision() -> str:
    """Commit di HEAD, con «(uncommitted changes)» se il codice non è quello committato."""

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout

    changed = git("status", "--porcelain", "--", "src", "scripts", "config", "pyproject.toml", "uv.lock").strip()
    return git("rev-parse", "HEAD").strip() + (" (uncommitted changes)" if changed else "")


def validation_forecasts(p: Pipeline) -> dict:
    """Le sei configurazioni selezionate in validazione, con le chiavi del test predittivo."""
    found = {}
    for family in FAMILIES:
        for version in VERSIONS:
            quarters = selected_run(family, version, p.logistic, p.boosting, p.mlp).quarters
            found[model_key(family, version, p.trend_choice)] = tuple(
                np.concatenate([q[column] for q in quarters]) for column in (1, 2, 3)
            )
    return found


def fitted_forecasts(fits: dict) -> dict:
    """Istanti, esiti e probabilità dei modelli addestrati a un confine di test."""
    return {key: (fit.signal_ms, fit.labels, fit.probabilities) for key, fit in fits.items()}


def join_columns(parts: list[Columns]) -> Columns:
    """Le tabelle di `parts`, con le stesse colonne, una sotto l'altra."""
    return {name: np.concatenate([part[name] for part in parts]) for name in parts[0]}


def forecast_columns(period: str, source: Pipeline, boundaries: list[int], models: dict[str, Forecast]) -> Columns:
    """Le righe di `FORECASTS` di un periodo: i previsori di `models` e i due riferimenti originali.

    `source` è la `Pipeline` del periodo; `boundary_ms` è il confine di addestramento della riga. `ValueError` se
    istanti o esiti dei previsori non coincidono (`aligned_scores`).
    """
    references, _ = reference_forecasts(source.outcomes, source.features.distance_pips, boundaries, ())
    scores = aligned_scores({**models, **references}, boundaries)
    rows = validation_mask(source.outcomes, boundaries[0], boundaries[-1])
    n, quarter = len(scores.signal_ms), np.searchsorted(boundaries, scores.signal_ms, side="right") - 1
    signals = {
        "boundary_ms": np.asarray(boundaries, dtype=np.int64)[quarter],
        "signal_ms": scores.signal_ms,
        "outcome": scores.labels.astype(np.int8),
        "distance_pips": source.features.distance_pips[rows],
        "m15_change_pips": source.features.m15_change_pips[rows],
    }
    return join_columns(
        [
            {
                "period": np.full(n, period),
                "forecast": np.full(n, name),
                **signals,
                "p_upper": p[:, Outcome.UPPER],
                "p_lower": p[:, Outcome.LOWER],
                "p_expiry": p[:, Outcome.EXPIRY],
            }
            for name, p in scores.probabilities.items()
        ]
    )


def _trade_values(trades: list, signal_ms: np.ndarray) -> Columns:
    """Colonne dei trade eseguiti, una riga per segnale: senza ingresso -1 per gli interi, `nan` per i decimali.

    Le colonne in euro sono `nan` nel lotto fisso. `commission_pips` è solo del lotto fisso: nel conto la commissione
    dipende dal volume, ed è lordo meno netto in pip.
    """
    executed = [(t, as_trade_life(t)) for t in trades if as_trade_life(t).executed]
    at = np.searchsorted(signal_ms, [life.signal_ms for _, life in executed])

    def column(values: list, missing: int | float | bool) -> np.ndarray:
        found = np.full(len(signal_ms), missing)
        found[at] = values
        return found

    return {
        "known": column([t.known for t, _ in executed], False),
        "crosses_rollover": column([life.crosses_rollover for _, life in executed], False),
        "entry_ms": column([life.entry.ms for _, life in executed], -1),
        "entry_price": column([life.entry.price for _, life in executed], -1),
        "entry_mid2": column([life.entry.mid2 for _, life in executed], -1),
        "exit_ms": column([life.exit_ms for _, life in executed], -1),
        "exit_price": column([life.exit_price for _, life in executed], -1),
        "exit_mid2": column([life.exit_mid2 for _, life in executed], -1),
        "busy_until_ms": column([life.busy_until_ms for _, life in executed], -1),
        "gross_pips": column([life.gross_pips for _, life in executed], math.nan),
        "commission_pips": column([life.commission_pips if t is life else math.nan for t, life in executed], math.nan),
        "net_pips": column([t.net_pips for t, _ in executed], math.nan),
        "volume_c": column([getattr(t, "volume_c", CENTI_LOTS_PER_LOT) for t, _ in executed], -1),
        "estimated_loss_eur": column([getattr(t, "estimated_loss_eur", math.nan) for t, _ in executed], math.nan),
        "commission_eur": column([getattr(t, "commission_eur", math.nan) for t, _ in executed], math.nan),
        "net_eur": column([getattr(t, "net_eur", math.nan) for t, _ in executed], math.nan),
    }


def trade_columns(period: str, sim: ValidationSimulation, barriers: SignalBarriers) -> Columns:
    """Le righe di `TRADES` delle due simulazioni di una famiglia; `barriers` ha i segnali in ordine crescente."""
    parts = []
    for signal_ms, one_lot, account in zip(sim.signal_ms, sim.one_lot, sim.account):
        rows, _ = barrier_rows(barriers.signal_ms, signal_ms)
        for name, quarter, decision in (
            ("one_lot", one_lot, one_lot_decisions(one_lot)),
            ("account", account, account.decision),
        ):
            n = len(signal_ms)
            parts.append(
                {
                    "period": np.full(n, period),
                    "family": np.full(n, sim.key),
                    "simulation": np.full(n, name),
                    "boundary_ms": np.full(n, quarter.expiry_mean.boundary_ms),
                    "signal_ms": signal_ms,
                    "decision": decision,
                    "choice": quarter.choice,
                    "ev_long": quarter.ev_long,
                    "ev_short": quarter.ev_short,
                    "distance_pips": barriers.distance_pips[rows],
                    "cost_pips": barriers.cost_pips[rows],
                    **_trade_values(quarter.trades, signal_ms),
                }
            )
    return join_columns(parts)


def build_tables(p: Pipeline) -> tuple[Columns, Columns]:
    """Le due tabelle dell'archivio: previsioni dei tre periodi, simulazioni di validazione ed economiche."""
    forecasts = join_columns(
        [
            forecast_columns(VALIDATION, p, QUARTER_STARTS_UTC, validation_forecasts(p)),
            forecast_columns(PREDICTIVE, p.predictive, TEST_BOUNDARIES, fitted_forecasts(p.predictive_test.fits)),
            forecast_columns(ECONOMIC, p.economic, ECONOMIC_BOUNDARIES, fitted_forecasts(p.economic_fits)),
        ]
    )
    trades = [trade_columns(VALIDATION, s, p.searchable_barriers) for s in p.validation_simulations.values()]
    trades += [trade_columns(ECONOMIC, s, p.economic.searchable_barriers) for s in p.economic_simulations.values()]
    return forecasts, join_columns(trades)


def fingerprints() -> dict[str, str]:
    """Impronte da cui dipende l'archivio: `data`, i file del dataset, e `code`, tutto ciò che li trasforma.

    `data` usa percorso, dimensione e mtime, come la verifica di chiusura. `code` copre i sorgenti di questo modulo e
    di quelli che importa, anche indirettamente (`Pipeline` compresa), i file di `config/` e le versioni di Python e
    delle librerie fissate. Documenti, test, script e moduli che questo non importa non la cambiano.
    """
    digest = hashlib.sha256()
    parts = {name: module_source(name) for name in import_closure(__name__)}
    parts |= {path.name: normalized_source(path) for path in sorted(CONFIG_DIR.iterdir())}
    parts |= {name: version.encode() for name, version in library_versions().items()}
    for name, content in parts.items():
        digest.update(f"{name} {hashlib.sha256(content).hexdigest()}\n".encode())
    return {"data": stat_fingerprint(DATASET_DIR, (DATASET_DIR,)), "code": digest.hexdigest()}


def archive_metadata() -> dict[str, str]:
    """Commit e impronte da scrivere nei file: vanno presi prima di leggere i dati, così descrivono ciò che si legge."""
    return {"commit": revision(), **fingerprints()}


def write_archive(path: Path, columns: Columns, metadata: dict[str, str]) -> None:
    """Scrive la tabella su un file temporaneo accanto a `path` e poi lo sostituisce."""
    temporary = path.with_name(path.name + ".tmp")
    write_parquet(pa.table(columns).replace_schema_metadata(metadata), temporary)
    os.replace(temporary, path)


def read_checked(path: Path, current: dict[str, str], script: str) -> tuple[dict[str, str], Columns]:
    """Metadati e colonne di `path`, dalla stessa lettura; `ValueError` se una delle impronte `current` è cambiata.

    `script` è il nome, in `scripts/`, di quello che riscrive il file: il messaggio dice di rilanciarlo.
    """
    table = pq.read_table(path)
    stored = {key.decode(): value.decode() for key, value in table.schema.metadata.items()}
    changed = [name for name, value in current.items() if stored[name] != value]
    if changed:
        raise ValueError(
            f"{path.name}: impronta diversa ({', '.join(changed)}), l'archivio è vecchio: "
            f"rilancia `uv run python scripts/{script}`"
        )
    return stored, {name: table[name].to_numpy() for name in table.column_names}


def read_archive(path: Path) -> tuple[str, Columns]:
    """Commit che ha scritto `path` e le sue colonne; `ValueError` se dati o codice non sono più quelli.

    Il commit va riportato accanto alle misure: con «(uncommitted changes)» non sono riproducibili.
    """
    stored, columns = read_checked(path, fingerprints(), "build_analysis_archive.py")
    return stored["commit"], columns
