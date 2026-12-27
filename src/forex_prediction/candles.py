"""Candele sul prezzo mid, ricostruite dai tick, e riscontro con le barre M15 del broker.

`mid2` = bid + ask in punti, cioè due volte il mid: resta intero e 1 pip = 20 unità di `mid2`.
Le candele hanno inizio incluso e fine esclusa e sono allineate all'epoca (mezzanotte UTC):
valgono per M15, H4 e giornaliere.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum

import numpy as np

from forex_prediction.dataset import BrokerBars, Ticks

M15_MS = 900_000


@dataclass(frozen=True)
class Candles:
    start_ms: np.ndarray  # int64, contigue dal bucket del primo tick a quello dell'ultimo (anche vuote)
    width_ms: int
    n_ticks: np.ndarray  # int64
    close_mid2: np.ndarray  # int64, -1 se la candela non ha tick
    high_mid2: np.ndarray
    low_mid2: np.ndarray
    last_tick_ms: np.ndarray  # int64, -1 se vuota
    close_ambiguous: np.ndarray  # bool: l'ultimo ms contiene mid diversi
    open_bid: np.ndarray  # int32, -1 se vuota
    high_bid: np.ndarray
    low_bid: np.ndarray
    close_bid: np.ndarray

    def index(self, start_ms: int) -> int:
        """Posizione della candela che inizia a `start_ms`, oppure -1 se non esiste."""
        offset = int(start_ms) - int(self.start_ms[0])
        if offset < 0 or offset % self.width_ms:
            return -1
        i = offset // self.width_ms
        return i if i < len(self.start_ms) else -1


class BarStatus(IntEnum):
    OK = 0
    TICKS_ONLY = 1  # tick senza barra del broker
    BROKER_ONLY = 2  # barra del broker senza tick
    DISCORDANT = 3  # entrambe, con massimo o minimo bid diverso
    ABSENT = 4  # nessuna delle due fonti


def build_candles(ticks: Ticks, width_ms: int) -> Candles:
    utc = ticks.utc_ms
    mid2 = ticks.bid.astype(np.int64) + ticks.ask
    first_bucket, last_bucket = int(utc[0]) // width_ms, int(utc[-1]) // width_ms
    starts = np.arange(first_bucket, last_bucket + 1, dtype=np.int64) * width_ms
    edges = np.searchsorted(utc, np.append(starts, starts[-1] + width_ms), side="left")
    lo, hi = edges[:-1], edges[1:]
    n = hi - lo
    ne = n > 0
    seg = lo[ne]
    last = hi[ne] - 1

    def filled(values, dtype, empty=-1):
        out = np.full(len(starts), empty, dtype=dtype)
        out[ne] = values
        return out

    close_ambiguous = np.zeros(len(starts), dtype=bool)
    same_ms_start = np.searchsorted(utc, utc[last], side="left")
    for k in np.flatnonzero(hi[ne] - same_ms_start > 1):
        group = mid2[same_ms_start[k] : hi[ne][k]]
        close_ambiguous[np.flatnonzero(ne)[k]] = bool((group != group[0]).any())

    return Candles(
        start_ms=starts,
        width_ms=width_ms,
        n_ticks=n.astype(np.int64),
        close_mid2=filled(mid2[last], np.int64),
        high_mid2=filled(np.maximum.reduceat(mid2, seg), np.int64),
        low_mid2=filled(np.minimum.reduceat(mid2, seg), np.int64),
        last_tick_ms=filled(utc[last], np.int64),
        close_ambiguous=close_ambiguous,
        open_bid=filled(ticks.bid[seg], np.int32),
        high_bid=filled(np.maximum.reduceat(ticks.bid, seg), np.int32),
        low_bid=filled(np.minimum.reduceat(ticks.bid, seg), np.int32),
        close_bid=filled(ticks.bid[last], np.int32),
    )


def extend_candles(c: Candles, through_ms: int) -> Candles:
    """Aggiunge candele vuote fino a quella che contiene `through_ms`, compresa.

    Serve alla riproduzione al segnale: senza tick dopo il segnale mancherebbero la candela del segnale
    (per esempio la giornaliera di un segnale a mezzanotte). Una candela vuota ha `n_ticks` 0, prezzi e
    `last_tick_ms` pari a -1 e `close_ambiguous` falso. Se la candela c'è già, `c` resta invariata.
    """
    last_start = int(c.start_ms[-1])
    n_new = int(through_ms) // c.width_ms - last_start // c.width_ms
    if n_new <= 0:
        return c
    new_starts = last_start + np.arange(1, n_new + 1, dtype=np.int64) * c.width_ms

    def padded(values: np.ndarray, fill) -> np.ndarray:
        return np.concatenate([values, np.full(n_new, fill, dtype=values.dtype)])

    return Candles(
        start_ms=np.concatenate([c.start_ms, new_starts]),
        width_ms=c.width_ms,
        n_ticks=padded(c.n_ticks, 0),
        close_mid2=padded(c.close_mid2, -1),
        high_mid2=padded(c.high_mid2, -1),
        low_mid2=padded(c.low_mid2, -1),
        last_tick_ms=padded(c.last_tick_ms, -1),
        close_ambiguous=padded(c.close_ambiguous, False),
        open_bid=padded(c.open_bid, -1),
        high_bid=padded(c.high_bid, -1),
        low_bid=padded(c.low_bid, -1),
        close_bid=padded(c.close_bid, -1),
    )


def _broker_aligned(c15: Candles, broker: BrokerBars) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Barre del broker allineate alle candele M15: presenza e quattro prezzi bid."""
    if c15.width_ms != M15_MS:
        raise ValueError("servono candele M15")
    offset = broker.start_ms - c15.start_ms[0]
    pos = offset // M15_MS
    valid = (offset >= 0) & (offset % M15_MS == 0) & (pos < len(c15.start_ms))
    present = np.zeros(len(c15.start_ms), dtype=bool)
    present[pos[valid]] = True
    aligned = {}
    for name in ("open", "high", "low", "close"):
        arr = np.full(len(c15.start_ms), -2, dtype=np.int32)
        arr[pos[valid]] = getattr(broker, name)[valid]
        aligned[name] = arr
    return present, aligned


def classify_bars(c15: Candles, broker: BrokerBars) -> np.ndarray:
    """Uno stato `BarStatus` per ogni candela M15 ricostruita dai tick."""
    present, b = _broker_aligned(c15, broker)
    has_ticks = c15.n_ticks > 0
    # «Estremo» = massimo o minimo, non apertura o chiusura (righe 96 e 330: «almeno un estremo bid discordante»).
    same = (b["high"] == c15.high_bid) & (b["low"] == c15.low_bid)
    status = np.full(len(c15.start_ms), BarStatus.ABSENT, dtype=np.uint8)
    status[has_ticks & ~present] = BarStatus.TICKS_ONLY
    status[~has_ticks & present] = BarStatus.BROKER_ONLY
    status[has_ticks & present & same] = BarStatus.OK
    status[has_ticks & present & ~same] = BarStatus.DISCORDANT
    return status


def resolve_ambiguous_closes(ticks: Ticks, c15: Candles, broker: BrokerBars) -> Candles:
    """Per le chiusure con due mid diversi nell'ultimo ms sceglie la quotazione con il bid di chiusura del broker.

    Se la barra manca o più mid diversi hanno quel bid, la chiusura resta ambigua.
    """
    present, b = _broker_aligned(c15, broker)
    close = c15.close_mid2.copy()
    ambiguous = c15.close_ambiguous.copy()
    mid2 = ticks.bid.astype(np.int64) + ticks.ask
    for i in np.flatnonzero(c15.close_ambiguous & present):
        last_ms = c15.last_tick_ms[i]
        lo = np.searchsorted(ticks.utc_ms, last_ms, side="left")
        hi = np.searchsorted(ticks.utc_ms, last_ms, side="right")
        matching = np.unique(mid2[lo:hi][ticks.bid[lo:hi] == b["close"][i]])
        if len(matching) == 1:
            close[i], ambiguous[i] = matching[0], False
    return replace(c15, close_mid2=close, close_ambiguous=ambiguous)


def close_matches_broker(c15: Candles, broker: BrokerBars) -> np.ndarray:
    """True per le candele M15 con tick e con barra del broker dalla chiusura bid uguale a quella dei tick."""
    present, b = _broker_aligned(c15, broker)
    return present & (c15.n_ticks > 0) & (b["close"] == c15.close_bid)


def bars_match_broker(c15: Candles, broker: BrokerBars) -> np.ndarray:
    """True per le candele M15 con tick e barra del broker uguali su tutte e quattro le quotazioni bid (O, H, L, C)."""
    present, b = _broker_aligned(c15, broker)
    return (
        present
        & (c15.n_ticks > 0)
        & (b["open"] == c15.open_bid)
        & (b["high"] == c15.high_bid)
        & (b["low"] == c15.low_bid)
        & (b["close"] == c15.close_bid)
    )
