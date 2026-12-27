"""Importazione in sola lettura dell'archivio del vecchio progetto Research ML.

È l'unico modulo che conosce l'archivio vecchio. Legge solo con `pq.read_table`
e non scrive mai sotto la radice sorgente: il risultato è il dataset normalizzato
(UTC, prezzi in punti interi, `seq` d'origine) con un manifest di hash.

In questa copia la riga di comando è disabilitata (`main`). `ingest` resta per i test sintetici e per documentazione.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from forex_prediction.clock import ClockError, server_ms_to_utc_ms
from forex_prediction.dataset import DEFAULT_DATASET, Manifest, sha256_file

SYMBOL = "symbol=EURUSD"
_HOUR_MS = 3_600_000


class IngestError(ValueError):
    """L'archivio non rispetta le ipotesi dell'importazione."""


def archive_root() -> Path:
    configured = os.environ.get("FOREX_ARCHIVE_ROOT")
    if not configured:
        raise FileNotFoundError("archivio dei tick non configurato: imposta FOREX_ARCHIVE_ROOT")
    root = Path(configured)
    if not (root / "ticks" / SYMBOL).exists():
        raise FileNotFoundError(f"archivio dei tick non trovato: {root}")
    return root


def stat_fingerprint(root: Path, bases: Iterable[Path]) -> str:
    """Impronta di percorsi (relativi a `root`), dimensioni e mtime dei file sotto ogni cartella di `bases`.

    Le cartelle si leggono nell'ordine dato, i file di ciascuna in ordine di percorso; una cartella assente non dà file.
    """
    h = hashlib.sha256()
    for base in bases:
        for p in sorted(base.rglob("*")):
            if p.is_file():
                st = p.stat()
                h.update(f"{p.relative_to(root).as_posix()}|{st.st_size}|{st.st_mtime_ns}\n".encode())
    return h.hexdigest()


def archive_fingerprint(root: Path) -> str:
    """Impronta di percorsi, dimensioni e mtime dei file EUR/USD (tick e barre del broker)."""
    root = Path(root)
    return stat_fingerprint(root, (root / "ticks" / SYMBOL, root / "broker_m15" / SYMBOL))


def _points(values: np.ndarray, what: str) -> np.ndarray:
    if not np.isfinite(values).all():
        raise IngestError(f"prezzo non finito ({what})")
    pts = np.rint(values * 1e5)
    if np.abs(values * 1e5 - pts).max(initial=0.0) >= 1e-6:
        raise IngestError(f"prezzo non multiplo di 0,00001 ({what})")
    return pts.astype(np.int32)


def _write_parquet(path: Path, columns: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(columns), path, compression="zstd", compression_level=3, use_dictionary=False, write_statistics=False
    )


def _month(utc_ms: np.ndarray) -> np.ndarray:
    return utc_ms.astype("datetime64[ms]").astype("datetime64[M]")


class _MonthWriter:
    """Accumula i tick (già in ordine) e scrive un file per mese UTC."""

    def __init__(self, tmp_root: Path, manifest: Manifest):
        self.tmp_root, self.manifest = tmp_root, manifest
        self.month: str | None = None
        self.buf: list[tuple[np.ndarray, ...]] = []

    def add(self, utc, bid, ask, seq) -> None:
        if len(utc) == 0:
            return
        months = _month(utc)
        cuts = np.flatnonzero(months[1:] != months[:-1]) + 1
        for lo, hi in zip([0, *cuts], [*cuts, len(utc)]):
            name = str(months[lo])
            if name != self.month:
                self.flush()
                self.month = name
            self.buf.append((utc[lo:hi], bid[lo:hi], ask[lo:hi], seq[lo:hi]))

    def flush(self) -> None:
        if self.month is None or not self.buf:
            return
        utc, bid, ask, seq = (np.concatenate(c) for c in zip(*self.buf))
        rel = f"ticks/month={self.month}/ticks.parquet"
        path = self.tmp_root / rel
        _write_parquet(path, {"utc_ms": utc, "bid_pts": bid, "ask_pts": ask, "seq": seq})
        self.manifest.dataset_files.append(
            {
                "path": rel,
                "rows": int(len(utc)),
                "sha256": sha256_file(path),
                "first_ms": int(utc[0]),
                "last_ms": int(utc[-1]),
            }
        )
        self.manifest.total_rows += int(len(utc))
        self.buf, self.month = [], None


def _ingest_ticks(source_root: Path, tmp_root: Path, manifest: Manifest) -> None:
    ticks_dir = source_root / "ticks" / SYMBOL
    dirs = sorted(d for d in ticks_dir.iterdir() if d.is_dir() and d.name.startswith("date="))
    writer = _MonthWriter(tmp_root, manifest)
    last_ms = None
    for ordinal, d in enumerate(dirs):
        date = d.name.removeprefix("date=")
        files = sorted(d.glob("*.parquet"))
        entry = {
            "date": date,
            "ordinal": ordinal,
            "rows": 0,
            "offset_hours": None,
            "files": [
                {"path": f.relative_to(source_root).as_posix(), "size": f.stat().st_size, "sha256": sha256_file(f)}
                for f in files
            ],
        }
        manifest.source_partitions.append(entry)
        if not files:
            continue
        tables = [pq.read_table(f, columns=["time_msc", "bid", "ask"]) for f in files]
        table = pa.concat_tables(tables)
        n = table.num_rows
        entry["rows"] = n
        if n == 0:
            continue
        server_ms = table["time_msc"].to_numpy()
        try:
            utc = server_ms_to_utc_ms(server_ms)
        except ClockError as e:
            raise IngestError(f"date={date}: {e}") from e
        offsets = np.unique(server_ms - utc)
        if len(offsets) != 1:
            raise IngestError(f"date={date}: offset del server non costante")
        entry["offset_hours"] = int(offsets[0] // _HOUR_MS)
        if (np.diff(utc) < 0).any() or (last_ms is not None and utc[0] < last_ms):
            raise IngestError(f"date={date}: ordine dei tick non crescente")
        last_ms = int(utc[-1])
        bid = _points(table["bid"].to_numpy(), f"bid, date={date}")
        ask = _points(table["ask"].to_numpy(), f"ask, date={date}")
        if (bid <= 0).any() or (ask < bid).any():
            raise IngestError(f"prezzo non valido (bid non positivo o ask minore di bid), date={date}")
        seq = (np.int64(ordinal) << 32) | np.arange(n, dtype=np.int64)
        writer.add(utc, bid, ask, seq)
    writer.flush()


def _ingest_broker(source_root: Path, tmp_root: Path, manifest: Manifest) -> None:
    files = sorted((source_root / "broker_m15" / SYMBOL).glob("month=*/broker_m15__*.parquet"))
    cols: dict[str, list[np.ndarray]] = {k: [] for k in ("start_ms", "open", "high", "low", "close")}
    for f in files:
        t = pq.read_table(f, columns=["time", "open", "high", "low", "close"])
        manifest.broker_files.append(
            {
                "path": f.relative_to(source_root).as_posix(),
                "size": f.stat().st_size,
                "sha256": sha256_file(f),
                "rows": t.num_rows,
            }
        )
        if t.num_rows == 0:
            continue
        try:
            cols["start_ms"].append(server_ms_to_utc_ms(t["time"].cast(pa.int64()).to_numpy()))
        except ClockError as e:
            raise IngestError(f"{f.name}: {e}") from e
        for k in ("open", "high", "low", "close"):
            cols[k].append(_points(t[k].to_numpy(), f"{k}, {f.name}"))
    if not cols["start_ms"]:
        return
    data = {k: np.concatenate(v) for k, v in cols.items()}
    if (np.diff(data["start_ms"]) <= 0).any():
        raise IngestError("barre del broker non in ordine strettamente crescente")
    months = _month(data["start_ms"])
    for m in np.unique(months):
        sel = months == m
        rel = f"broker_m15/month={m}/bars.parquet"
        path = tmp_root / rel
        _write_parquet(path, {k: v[sel] for k, v in data.items()})
        manifest.dataset_files.append(
            {
                "path": rel,
                "rows": int(sel.sum()),
                "sha256": sha256_file(path),
                "first_ms": int(data["start_ms"][sel][0]),
                "last_ms": int(data["start_ms"][sel][-1]),
            }
        )


def ingest(source_root: Path, dataset_root: Path = DEFAULT_DATASET) -> Manifest:
    """Importa l'archivio in `dataset_root`. Idempotente. Non scrive mai sotto `source_root`.

    Attenzione: cancella senza chiedere le cartelle accanto a `dataset_root` con suffisso `.tmp` e `.old`, anche se
    esistevano già, e sostituisce `dataset_root`. Usala solo su una destinazione vuota o temporanea.
    """
    source_root, dataset_root = Path(source_root), Path(dataset_root)
    src, dst = source_root.resolve(), dataset_root.resolve()
    if dst == src or src in dst.parents or dst in src.parents:
        raise IngestError(f"il dataset si sovrappone all'archivio sorgente: {dst} / {src}")
    if not (src / "ticks" / SYMBOL).exists():
        raise IngestError(f"la sorgente non contiene ticks/{SYMBOL}: {src}")
    tmp_root = dataset_root.with_name(dataset_root.name + ".tmp")
    old_root = dataset_root.with_name(dataset_root.name + ".old")
    for stale in (tmp_root, old_root):
        shutil.rmtree(stale, ignore_errors=True)
    tmp_root.mkdir(parents=True)
    manifest = Manifest(source_root=str(source_root))
    _ingest_ticks(source_root, tmp_root, manifest)
    _ingest_broker(source_root, tmp_root, manifest)
    manifest.dataset_files.sort(key=lambda e: e["path"])
    manifest.write(tmp_root / "manifest.json")
    if dataset_root.exists():
        dataset_root.rename(old_root)
    tmp_root.rename(dataset_root)
    shutil.rmtree(old_root, ignore_errors=True)
    return manifest


DISABLED = (
    "importazione disabilitata in questa copia: l'archivio sorgente è privato e l'importazione "
    "cancella e sostituisce cartelle esistenti"
)


def main(argv: list[str] | None = None) -> int:
    """Rifiuta sempre e non tocca il disco: in questa copia l'importazione non si avvia dalla riga di comando."""
    print(DISABLED, file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
