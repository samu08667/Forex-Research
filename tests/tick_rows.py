"""Tick sintetici da righe (istante UTC ms, bid, ask), con `seq` crescente."""

import numpy as np

from forex_prediction.dataset import Ticks


def ticks_of(rows):
    a = np.array(rows, dtype=np.int64)
    return Ticks(
        utc_ms=a[:, 0],
        bid=a[:, 1].astype(np.int32),
        ask=a[:, 2].astype(np.int32),
        seq=np.arange(len(rows), dtype=np.int64),
    )
