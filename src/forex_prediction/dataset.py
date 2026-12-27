"""Dataset EUR/USD importato nel progetto (data/eurusd): apertura e verifica.

Questo modulo non conosce l'archivio del vecchio progetto: legge solo i Parquet
normalizzati scritti da `ingest` e il loro `manifest.json`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from forex_prediction.paths import DATASET_DIR

DEFAULT_DATASET = DATASET_DIR
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class Ticks:
    """Quotazioni in punti (1 punto = 0,00001). `seq` è la posizione nell'archivio di origine."""

    utc_ms: np.ndarray  # int64
    bid: np.ndarray  # int32
    ask: np.ndarray  # int32
    seq: np.ndarray  # int64

    def __len__(self) -> int:
        return len(self.utc_ms)


@dataclass(frozen=True)
class BrokerBars:
    """Barre M15 del broker, prezzi bid in punti, inizio in UTC."""

    start_ms: np.ndarray  # int64
    open: np.ndarray  # int32
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray


@dataclass
class Manifest:
    source_root: str
    source_partitions: list[dict] = field(default_factory=list)
    broker_files: list[dict] = field(default_factory=list)
    dataset_files: list[dict] = field(default_factory=list)
    total_rows: int = 0
    schema: int = SCHEMA_VERSION

    def to_json(self) -> str:
        return json.dumps(self.__dict__, indent=1, sort_keys=True, ensure_ascii=False) + "\n"

    def write(self, path: Path) -> None:
        path.write_text(self.to_json(), encoding="utf-8")

    @staticmethod
    def read(path: Path) -> "Manifest":
        return Manifest(**json.loads(path.read_text(encoding="utf-8")))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Dataset:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.manifest = Manifest.read(self.root / "manifest.json")

    def ticks(self, start_ms: int | None = None, end_ms: int | None = None) -> Ticks:
        """Tick con `start_ms <= utc_ms < end_ms` (estremi facoltativi)."""
        parts = []
        for entry in self.manifest.dataset_files:
            if not entry["path"].startswith("ticks/"):
                continue
            if start_ms is not None and entry["last_ms"] < start_ms:
                continue
            if end_ms is not None and entry["first_ms"] >= end_ms:
                continue
            t = pq.read_table(self.root / entry["path"])
            utc = t["utc_ms"].to_numpy()
            mask = np.ones(len(utc), dtype=bool)
            if start_ms is not None:
                mask &= utc >= start_ms
            if end_ms is not None:
                mask &= utc < end_ms
            parts.append(
                (utc[mask], t["bid_pts"].to_numpy()[mask], t["ask_pts"].to_numpy()[mask], t["seq"].to_numpy()[mask])
            )
        if not parts:
            return Ticks(np.empty(0, np.int64), np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.int64))
        return Ticks(*(np.concatenate(col) for col in zip(*parts)))

    def broker_m15(self) -> BrokerBars:
        tables = [
            pq.read_table(self.root / e["path"])
            for e in self.manifest.dataset_files
            if e["path"].startswith("broker_m15/")
        ]
        cols = {
            name: np.concatenate([t[name].to_numpy() for t in tables]) if tables else np.empty(0)
            for name in ("start_ms", "open", "high", "low", "close")
        }
        return BrokerBars(
            cols["start_ms"].astype(np.int64), *(cols[k].astype(np.int32) for k in ("open", "high", "low", "close"))
        )


def open_dataset(dataset_root: Path = DEFAULT_DATASET) -> Dataset:
    return Dataset(dataset_root)


def verify_dataset(dataset_root: Path, source_root: Path | None = None) -> list[str]:
    """Problemi trovati rispetto al manifest. Lista vuota = tutto coerente."""
    dataset_root = Path(dataset_root)
    manifest_path = dataset_root / "manifest.json"
    if not manifest_path.exists():
        return [f"manifest mancante: {manifest_path}"]
    manifest = Manifest.read(manifest_path)
    problems: list[str] = []
    for entry in manifest.dataset_files:
        path = dataset_root / entry["path"]
        if not path.exists():
            problems.append(f"file del dataset mancante: {entry['path']}")
        elif sha256_file(path) != entry["sha256"]:
            problems.append(f"hash diverso nel dataset: {entry['path']}")
    if source_root is not None:
        source_root = Path(source_root)
        files = [f for p in manifest.source_partitions for f in p["files"]] + manifest.broker_files
        for f in files:
            path = source_root / f["path"]
            if not path.exists():
                problems.append(f"sorgente: file mancante {f['path']}")
            elif path.stat().st_size != f["size"] or sha256_file(path) != f["sha256"]:
                problems.append(f"sorgente: file cambiato dopo l'importazione {f['path']}")
        listed = {p["date"] for p in manifest.source_partitions}
        ticks_dir = source_root / "ticks" / "symbol=EURUSD"
        present = (
            {d.name.removeprefix("date=") for d in ticks_dir.iterdir() if d.is_dir()} if ticks_dir.exists() else set()
        )
        for date in sorted(present - listed):
            problems.append(f"sorgente: partizione non importata date={date}")
    return problems


def same_ms_conflicts(ticks: Ticks) -> np.ndarray:
    """Millisecondi con almeno due quotazioni diverse nel bid o nell'ask (ordine incerto).

    Le ripetizioni di una quotazione identica non contano. Ogni millisecondo è contato una volta.
    """
    if len(ticks) < 2:
        return np.empty(0, dtype=np.int64)
    same_ms = ticks.utc_ms[1:] == ticks.utc_ms[:-1]
    differs = (ticks.bid[1:] != ticks.bid[:-1]) | (ticks.ask[1:] != ticks.ask[:-1])
    return np.unique(ticks.utc_ms[1:][same_ms & differs])
