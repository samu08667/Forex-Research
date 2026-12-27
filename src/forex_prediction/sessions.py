"""Indicatori delle quattro sessioni valutarie all'istante del segnale.

Ogni sessione è attiva, in ora locale del centro, dall'ora di inizio (inclusa) all'ora di fine (esclusa)
nei giorni lavorativi locali. Una festività bancaria dell'intera giornata locale spegne l'indicatore per
quella data. Una chiusura anticipata documentata lo spegne dall'ora locale indicata (specifica,
righe 243-260: «esattamente all’ora locale prevista»). Le sovrapposizioni attivano più indicatori.

Le festività valgono solo nel periodo in cui sono state verificate sulle fonti, dichiarato per centro in
`config/session_holidays_coverage.csv`: un segnale con data locale fuori da quel periodo è un errore,
perché una festività mancante darebbe in silenzio un indicatore pari a 1 (ADR 0002).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from forex_prediction.config_files import read_config_rows

CENTERS: tuple[str, ...] = ("sydney", "tokyo", "london", "newyork")
SESSION_HOURS: dict[str, tuple[str, int, int]] = {
    "sydney": ("Australia/Sydney", 7, 16),
    "tokyo": ("Asia/Tokyo", 9, 18),
    "london": ("Europe/London", 8, 17),
    "newyork": ("America/New_York", 8, 17),
}


@dataclass(frozen=True)
class SessionClosure:
    """Festività (`end_local` None: tutta la giornata locale) o chiusura anticipata dall'ora locale `end_local`."""

    center: str
    day: date
    end_local: time | None
    source: str


def _known_center(text: str) -> str:
    """Il centro se è uno dei quattro di `SESSION_HOURS`, altrimenti `ValueError`."""
    if text not in SESSION_HOURS:
        raise ValueError(f"centro sconosciuto: {text!r}")
    return text


def load_session_closures(path: Path) -> list[SessionClosure]:
    """Legge `center,date,end_local,source`. Un centro sconosciuto o una data o un orario malformati sono errori.

    `end_local` può restare vuota (festività di tutta la giornata); la fonte è obbligatoria (ADR 0001, decisione 5).
    """
    columns = {"center": _known_center, "date": date.fromisoformat, "end_local": time.fromisoformat, "source": str}
    return [
        SessionClosure(r["center"], r["date"], r["end_local"], r["source"])
        for r in read_config_rows(path, columns, optional=("end_local",))
    ]


def load_session_coverage(path: Path) -> dict[str, tuple[date, date]]:
    """Legge `center,first_day,last_day`: periodo (estremi inclusi) in cui le festività del centro sono complete.

    Ogni centro compare esattamente una volta; un centro sconosciuto o un periodo vuoto sono errori.
    """
    out: dict[str, tuple[date, date]] = {}
    columns = {"center": _known_center, "first_day": date.fromisoformat, "last_day": date.fromisoformat}
    for row in read_config_rows(path, columns):
        center, first, last = row["center"], row["first_day"], row["last_day"]
        if center in out:
            raise ValueError(f"centro ripetuto: {center!r}")
        if first > last:
            raise ValueError(f"periodo vuoto per {center}: {first} > {last}")
        out[center] = (first, last)
    missing = [c for c in CENTERS if c not in out]
    if missing:
        raise ValueError(f"copertura mancante per {missing}")
    return out


def session_flags(
    signal_ms: np.ndarray, closures: list[SessionClosure], coverage: dict[str, tuple[date, date]]
) -> np.ndarray:
    """Matrice `(n, 4)` uint8 degli indicatori, colonne nell'ordine di `CENTERS`.

    Solleva `ValueError` se la data locale di un segnale cade fuori dalla copertura delle festività del centro.
    """
    signal_ms = np.asarray(signal_ms, dtype=np.int64)
    out = np.zeros((len(signal_ms), len(CENTERS)), dtype=np.uint8)
    for k, center in enumerate(CENTERS):
        tz_name, start, end = SESSION_HOURS[center]
        tz = ZoneInfo(tz_name)
        closed = {c.day: c.end_local for c in closures if c.center == center}
        first, last = coverage[center]
        for i, t in enumerate(signal_ms):
            local = datetime.fromtimestamp(int(t) / 1000, tz=timezone.utc).astimezone(tz)
            if not first <= local.date() <= last:
                raise ValueError(
                    f"festività di {center} non verificate per il giorno locale {local.date()} "
                    f"(copertura {first} - {last})"
                )
            if local.weekday() >= 5 or not start <= local.hour < end:
                continue
            if local.date() in closed:
                cutoff = closed[local.date()]
                if cutoff is None or local.time() >= cutoff:
                    continue
            out[i, k] = 1
    return out
