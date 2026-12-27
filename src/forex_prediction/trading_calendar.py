"""Calendario ordinario di EUR/USD, eccezioni documentate e griglia dei candidati.

Sessione ordinaria (UTC): dalle 17:01 di New York del giorno prima alle 16:59 di New York del
giorno lavorativo (la domenica sera per il lunedì). Corrisponde alla pausa 23:59-00:01 del server,
cioè 20:59-21:01 UTC con l'ora legale e 21:59-22:01 UTC con l'ora solare.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from enum import IntEnum
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from forex_prediction.config_files import read_config_rows
from forex_prediction.dataset import Ticks

NY = ZoneInfo("America/New_York")
M15_MS = 900_000
H4_MS = 14_400_000


@dataclass(frozen=True)
class Session:
    open_ms: int
    close_ms: int


class CalendarClass(IntEnum):
    ORDINARY = 0
    DOCUMENTED = 1  # chiusura documentata (anche a consuntivo)
    UNVERIFIABLE = 2  # orario di negoziazione non verificabile


@dataclass(frozen=True)
class CalendarException:
    start_ms: int
    end_ms: int  # esclusa
    kind: CalendarClass
    note: str


def _ny_ms(day: date, hour: int, minute: int) -> int:
    local = datetime(day.year, day.month, day.day, hour, minute, tzinfo=NY)
    return round(local.astimezone(timezone.utc).timestamp() * 1000)


def iso_ms(text: str) -> int:
    """Istante ISO 8601 con fuso (anche «Z») -> millisecondi UTC."""
    return round(datetime.fromisoformat(text.replace("Z", "+00:00")).timestamp() * 1000)


def _ceil15(ms: int) -> int:
    return -(-ms // M15_MS) * M15_MS


def ordinary_sessions(first_day: date, last_day: date) -> list[Session]:
    """Sessioni ordinarie che chiudono tra `first_day` e `last_day` (estremi inclusi, solo giorni lavorativi)."""
    sessions, day = [], first_day
    while day <= last_day:
        if day.weekday() < 5:
            sessions.append(Session(_ny_ms(day - timedelta(days=1), 17, 1), _ny_ms(day, 16, 59)))
        day += timedelta(days=1)
    return sessions


def grid_windows(sessions: list[Session], dev_end_ms: int) -> np.ndarray:
    """Inizi delle finestre di 4 ore.

    Dalla prima chiusura M15 dopo la riapertura, con scadenza nella sessione e prima di `dev_end_ms`.
    """
    starts = []
    for s in sessions:
        first = _ceil15(s.open_ms)
        last = min(s.close_ms - H4_MS, dev_end_ms - 1 - H4_MS)
        if last >= first:
            starts.append(np.arange(first, last // M15_MS * M15_MS + 1, M15_MS, dtype=np.int64))
    return np.concatenate(starts)


def grid_signals(sessions: list[Session], first_signal_ms: int, dev_end_ms: int) -> np.ndarray:
    """Istanti candidati.

    Dalla seconda chiusura M15 dopo la riapertura, con scadenza nella sessione e prima di `dev_end_ms`.
    Vuoto se nessuna sessione ha istanti nell'intervallo (la riproduzione al segnale lo chiede per un solo istante).
    """
    out = []
    for s in sessions:
        first = max(_ceil15(s.open_ms) + M15_MS, _ceil15(first_signal_ms))
        last = min(s.close_ms - H4_MS, dev_end_ms - 1 - H4_MS)
        if last >= first:
            out.append(np.arange(first, last // M15_MS * M15_MS + 1, M15_MS, dtype=np.int64))
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def load_exceptions(path: Path) -> list[CalendarException]:
    """Legge `start_utc,end_utc,kind,source`: la fonte è obbligatoria (ADR 0001, decisione 5)."""
    kinds = {"documented": CalendarClass.DOCUMENTED, "unverifiable": CalendarClass.UNVERIFIABLE}
    columns = {"start_utc": iso_ms, "end_utc": iso_ms, "kind": kinds.__getitem__, "source": str}
    return [
        CalendarException(r["start_utc"], r["end_utc"], r["kind"], r["source"]) for r in read_config_rows(path, columns)
    ]


def signal_exclusions(path: Path) -> set[int]:
    """Istanti singoli esclusi per orario di negoziazione non verificabile: legge `signal_utc,source`."""
    return {r["signal_utc"] for r in read_config_rows(path, {"signal_utc": iso_ms, "source": str})}


def window_calendar_classes(starts: np.ndarray, exceptions: list[CalendarException]) -> np.ndarray:
    """Classe di calendario di ogni finestra [inizio, inizio + 4 h]: interseca o no un'eccezione.

    Se interseca eccezioni di tipo diverso prevale `UNVERIFIABLE` (scelta prudente).
    """
    starts = np.asarray(starts, dtype=np.int64)
    out = np.zeros(len(starts), dtype=np.uint8)
    for kind in (CalendarClass.DOCUMENTED, CalendarClass.UNVERIFIABLE):  # il secondo sovrascrive
        for ex in exceptions:
            if ex.kind == kind:
                out[(starts < ex.end_ms) & (starts + H4_MS > ex.start_ms)] = kind
    return out


def window_calendar_class(start_ms: int, exceptions: list[CalendarException]) -> CalendarClass:
    return CalendarClass(int(window_calendar_classes(np.array([start_ms]), exceptions)[0]))


def find_unlisted_gaps(
    ticks: Ticks, sessions: list[Session], exceptions: list[CalendarException], min_gap_ms: int = M15_MS
) -> list[tuple[int, int]]:
    """Intervalli senza tick, lunghi più di `min_gap_ms`, dentro una sessione ordinaria e fuori da ogni eccezione."""
    utc = ticks.utc_ms
    opens = np.array([s.open_ms for s in sessions], dtype=np.int64)
    closes = np.array([s.close_ms for s in sessions], dtype=np.int64)
    found: list[tuple[int, int]] = []
    for i in np.flatnonzero(np.diff(utc) > min_gap_ms):
        a, b = int(utc[i]), int(utc[i + 1])
        for j in range(int(np.searchsorted(closes, a, side="right")), int(np.searchsorted(opens, b, side="left"))):
            pieces = [(max(a, int(opens[j])), min(b, int(closes[j])))]
            for ex in exceptions:
                nxt = []
                for lo, hi in pieces:
                    if ex.end_ms <= lo or ex.start_ms >= hi:
                        nxt.append((lo, hi))
                        continue
                    if lo < ex.start_ms:
                        nxt.append((lo, ex.start_ms))
                    if ex.end_ms < hi:
                        nxt.append((ex.end_ms, hi))
                pieces = nxt
            found.extend((lo, hi) for lo, hi in pieces if hi - lo > min_gap_ms)
    return found
