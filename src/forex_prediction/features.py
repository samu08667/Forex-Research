"""Indicatori dei modelli al segnale: sette feature di base, nove con il trend, sugli stessi istanti.

Base: variazione M15, ampiezza dell'ultima M15, distanza delle soglie, quattro indicatori di sessione.
Trend: in più le variazioni H4 e giornaliera.

Le variazioni sono con segno, in pip: chiusura più recente meno chiusura precedente (1 pip = 20 unità di
`mid2`). Il trend H4 usa le due candele che chiudono a `floor4h(t)` e quattro ore prima. Il trend
giornaliero usa le due ultime chiusure giornaliere UTC, oppure il valore conservato secondo lo stato
`DailyTrend` (ADR 0001 §10, ADR 0002).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from forex_prediction.candidates import Candidates, DailyTrend, daily_trend_status, h4_close_observable
from forex_prediction.candles import Candles
from forex_prediction.sessions import CENTERS, SessionClosure, session_flags
from forex_prediction.trading_calendar import H4_MS, M15_MS, CalendarException, Session

PIP_MID2 = 20
DAY_MS = 86_400_000
BASE_COLUMNS = ("m15_change", "m15_range", "distance", *CENTERS)
TREND_COLUMNS = BASE_COLUMNS + ("h4_trend", "daily_trend")


def h4_trend_pips(h4: Candles, sessions: list[Session], signal_ms: np.ndarray) -> np.ndarray:
    """Variazione tra le chiusure H4 a `floor4h(t)` e `floor4h(t) − 4 h`; `nan` se una delle due non è osservabile."""
    signal_ms = np.asarray(signal_ms, dtype=np.int64)
    observable = h4_close_observable(h4, sessions)
    i1 = (signal_ms // H4_MS * H4_MS - H4_MS - int(h4.start_ms[0])) // H4_MS  # candela che chiude a floor4h(t)
    ok = (i1 >= 1) & (i1 < len(h4.start_ms))
    a, b = np.where(ok, i1, 0), np.where(ok, i1 - 1, 0)
    ok &= observable[a] & observable[b]
    return np.where(ok, (h4.close_mid2[a] - h4.close_mid2[b]) / PIP_MID2, np.nan)


def daily_trend_values(d1: Candles, status: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Valore del trend giornaliero in vigore per ogni giorno UTC e istante (00:00 UTC) in cui era stato calcolato.

    Ogni valore `FRESH` entra in vigore, anche se le 00:00 del suo giorno cadono a mercato chiuso: il valore
    calcolato sabato (chiusura di venerdì meno chiusura di giovedì) porta nel fine settimana il movimento del
    venerdì (ADR 0002; riga 318: «trend calcolato alle 00:00 UTC di sabato 11 maggio»). Negli altri stati non
    sospesi resta in vigore il valore del giorno precedente.
    Senza valore: `nan` e −1.
    """
    n = len(d1.start_ms)
    value = np.full(n, np.nan)
    since = np.full(n, -1, dtype=np.int64)
    for k in range(n):
        if status[k] == DailyTrend.SUSPENDED:
            continue
        start = int(d1.start_ms[k])
        if status[k] == DailyTrend.FRESH and k >= 2:
            value[k] = (d1.close_mid2[k - 1] - d1.close_mid2[k - 2]) / PIP_MID2
            since[k] = start
        elif k >= 1:
            value[k], since[k] = value[k - 1], since[k - 1]
    return value, since


@dataclass(frozen=True)
class FeatureTable:
    """Una riga per segnale. `base()` e `trend()` condividono righe e ordine delle colonne iniziali."""

    signal_ms: np.ndarray  # int64
    m15_change_pips: np.ndarray
    m15_range_pips: np.ndarray
    distance_pips: np.ndarray
    sessions: np.ndarray  # (n, 4) uint8, colonne in ordine CENTERS
    h4_trend_pips: np.ndarray  # nan se non disponibile
    daily_trend_pips: np.ndarray  # nan se sospeso o senza valore valido
    daily_state: np.ndarray  # uint8 DailyTrend
    daily_since_ms: (
        np.ndarray
    )  # int64: 00:00 UTC del giorno in cui il trend giornaliero era stato calcolato, −1 se assente

    def base(self) -> np.ndarray:
        """Matrice `(n, 7)` nell'ordine `BASE_COLUMNS`."""
        return np.column_stack(
            [self.m15_change_pips, self.m15_range_pips, self.distance_pips, self.sessions.astype(np.float64)]
        )

    def trend(self) -> np.ndarray:
        """Matrice `(n, 9)` nell'ordine `TREND_COLUMNS`."""
        return np.column_stack([self.base(), self.h4_trend_pips, self.daily_trend_pips])

    def trend_usable(self) -> np.ndarray:
        """Righe utilizzabili dalla versione con trend: entrambe le variazioni disponibili.

        Nei segnali ammessi manca solo il trend giornaliero sospeso (26 dicembre 2023 e 2 gennaio 2024, tutti
        prima del primo confine). La versione con trend li esclude dal proprio addestramento; la versione base
        e il riferimento storico li tengono (ADR 0002, decisione 6).
        """
        return ~(np.isnan(self.h4_trend_pips) | np.isnan(self.daily_trend_pips))

    @property
    def expiry_ms(self) -> np.ndarray:
        return self.signal_ms + H4_MS


def build_features(
    cands: Candidates,
    select: np.ndarray,
    c15: Candles,
    h4: Candles,
    d1: Candles,
    sessions: list[Session],
    exceptions: list[CalendarException],
    closures: list[SessionClosure],
    coverage: dict[str, tuple[date, date]],
) -> FeatureTable:
    """Feature dei candidati selezionati da `select` (la pipeline passa gli ammessi, `reasons == 0`).

    La variazione M15 usa la chiusura della candela precedente anche se la sua ampiezza è indeterminata
    (riga 308: «Alla riapertura del 28 aprile 2024»; +1,40 pip).
    """
    sig = cands.signal_ms[select]
    j1 = (sig - M15_MS - int(c15.start_ms[0])) // M15_MS  # candela che chiude al segnale
    j0 = j1 - 1
    status = daily_trend_status(d1, sessions, exceptions)
    value, since = daily_trend_values(d1, status)
    k = (sig - int(d1.start_ms[0])) // DAY_MS
    return FeatureTable(
        signal_ms=sig,
        m15_change_pips=(c15.close_mid2[j1] - c15.close_mid2[j0]) / PIP_MID2,
        m15_range_pips=(c15.high_mid2[j1] - c15.low_mid2[j1]) / PIP_MID2,
        distance_pips=cands.thresholds.distance_pips[select],
        sessions=session_flags(sig, closures, coverage),
        h4_trend_pips=h4_trend_pips(h4, sessions, sig),
        daily_trend_pips=value[k],
        daily_state=status[k],
        daily_since_ms=since[k],
    )


def constant_session_indicators(flags: np.ndarray) -> list[str]:
    """Centri il cui indicatore vale sempre 0 o sempre 1 su un insieme non vuoto: anomalia da indagare.

    Riga 526: «trattiamo l’indicatore costante come un’anomalia».
    """
    if len(flags) == 0:
        return []
    return [c for k, c in enumerate(CENTERS) if flags[:, k].min() == flags[:, k].max()]
