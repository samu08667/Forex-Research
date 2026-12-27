"""Orologio del server Pepperstone -> UTC.

Il server segue l'ora di New York più sette ore: UTC+2 con l'ora solare di
New York, UTC+3 con l'ora legale, anche nelle settimane in cui l'Europa osserva
un altro orario. Un istante del server è convertibile solo se esattamente uno
dei due offset è coerente con l'ora di New York all'istante UTC risultante.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np

_HOUR_MS = 3_600_000
_FIRST_YEAR, _LAST_YEAR = 2022, 2028  # intervallo coperto (estremo superiore escluso)
# Prima di usare dati dal 1° gennaio 2028 l'intervallo va esteso: fuori dà ClockError.
# Il dataset finisce il 28 luglio 2026. In futuro l'intervallo si potrà calcolare dai dati (ADR 0003, decisione 2).


class ClockError(ValueError):
    """Istante del server non convertibile in modo univoco in UTC."""


@lru_cache(maxsize=1)
def _ny_transitions() -> tuple[np.ndarray, bool]:
    """Istanti UTC (ms) dei cambi d'ora di New York e stato all'inizio (True = ora legale)."""
    ny = ZoneInfo("America/New_York")
    start = datetime(_FIRST_YEAR, 1, 1, tzinfo=timezone.utc)
    end = datetime(_LAST_YEAR, 1, 1, tzinfo=timezone.utc)
    t, previous = start, bool(start.astimezone(ny).dst())
    initial, transitions = previous, []
    while t < end:
        t += timedelta(hours=1)
        current = bool(t.astimezone(ny).dst())
        if current != previous:
            transitions.append(round(t.timestamp() * 1000))
            previous = current
    return np.array(transitions, dtype=np.int64), initial


def _is_ny_dst(utc_ms: np.ndarray) -> np.ndarray:
    transitions, initial = _ny_transitions()
    lo = round(datetime(_FIRST_YEAR, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    hi = round(datetime(_LAST_YEAR, 1, 1, tzinfo=timezone.utc).timestamp() * 1000)
    if utc_ms.size and (utc_ms.min() < lo or utc_ms.max() >= hi):
        raise ClockError("istante fuori dall'intervallo coperto dall'orologio")
    passed = np.searchsorted(transitions, utc_ms, side="right")
    return (passed % 2 == 1) != initial


def server_ms_to_utc_ms(server_ms: np.ndarray) -> np.ndarray:
    """Converte `time_msc` (orologio del server letto come UTC) in millisecondi UTC."""
    server_ms = np.asarray(server_ms, dtype=np.int64)
    winter = server_ms - 2 * _HOUR_MS
    summer = server_ms - 3 * _HOUR_MS
    winter_ok = ~_is_ny_dst(winter)
    summer_ok = _is_ny_dst(summer)
    both = winter_ok & summer_ok
    neither = ~(winter_ok | summer_ok)
    if both.any():
        raise ClockError(f"istante del server non univoco (indice {int(np.argmax(both))})")
    if neither.any():
        raise ClockError(f"istante del server inesistente (indice {int(np.argmax(neither))})")
    return np.where(summer_ok, summer, winter)
