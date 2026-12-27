"""Candidati all'emissione di un segnale e motivi di esclusione.

Un candidato è un istante della griglia ordinaria. Ogni motivo di esclusione è un bit; il conteggio
per la riconciliazione assegna ogni candidato a una sola causa, con precedenza calendario,
trend H4, prezzi M15, soglie.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, IntFlag

import numpy as np

from forex_prediction.candles import BarStatus, Candles, build_candles, classify_bars
from forex_prediction.dataset import BrokerBars, Ticks
from forex_prediction.trading_calendar import (
    H4_MS,
    M15_MS,
    CalendarClass,
    CalendarException,
    Session,
    grid_signals,
    window_calendar_classes,
)
from forex_prediction.windows import Thresholds, ThresholdStatus, WindowTable, compute_thresholds

MAX_TAIL_OPEN_MS = M15_MS  # coda ammessa tra l'ultimo tick e la fine di una candela H4 con mercato aperto
DAY_MS = 86_400_000
AFTER_GAP_MS = 4 * 3_600_000  # una barra discordante conta «dopo una lacuna» se la lacuna è finita al più 4 ore prima


class Reason(IntFlag):
    CALENDAR = (
        1  # orario di negoziazione non verificabile o chiusura documentata, anche barre vuote in entrambe le fonti
    )
    TREND_H4 = 2  # mancano due chiusure H4 osservabili a distanza di quattro ore
    PRICES_M15 = 4  # chiusura o ampiezza M15 indeterminate
    THRESHOLD = 8  # soglia indeterminabile (copertura sotto il 90% o nessuna finestra)


class DailyTrend(IntEnum):
    """Stato del trend giornaliero.

    `SUSPENDED` non esclude il segnale dal campione comune: sospende solo il confronto del trend.
    """

    FRESH = 0
    RETAINED_SCHEDULED = 1  # conservato dopo una pausa programmata (fine settimana)
    RETAINED_GAP = 2  # conservato per una lacuna o una chiusura non documentata
    SUSPENDED = 3


@dataclass(frozen=True)
class Candidates:
    signal_ms: np.ndarray  # int64, istanti di emissione in ordine
    reasons: np.ndarray  # uint8, maschera di Reason (0 = ammesso)
    thresholds: Thresholds | None
    daily: np.ndarray | None = None  # uint8 DailyTrend per candidato


def _open_time(a: int, b: int, opens: np.ndarray, closes: np.ndarray, documented: list[tuple[int, int]]) -> int:
    """Millisecondi di mercato aperto in (a, b): sessioni ordinarie meno le chiusure documentate."""
    pieces = []
    for j in range(int(np.searchsorted(closes, a, side="right")), int(np.searchsorted(opens, b, side="left"))):
        pieces.append((max(a, int(opens[j])), min(b, int(closes[j]))))
    for lo_d, hi_d in documented:
        nxt = []
        for lo, hi in pieces:
            if hi_d <= lo or lo_d >= hi:
                nxt.append((lo, hi))
                continue
            if lo < lo_d:
                nxt.append((lo, lo_d))
            if hi_d < hi:
                nxt.append((hi_d, hi))
        pieces = nxt
    return sum(hi - lo for lo, hi in pieces)


def _close_observable(c: Candles, sessions: list[Session], documented: list[tuple[int, int]]) -> np.ndarray:
    opens = np.array([s.open_ms for s in sessions], dtype=np.int64)
    closes = np.array([s.close_ms for s in sessions], dtype=np.int64)
    out = np.zeros(len(c.start_ms), dtype=bool)
    for i in np.flatnonzero(c.n_ticks > 0):
        out[i] = (
            _open_time(int(c.last_tick_ms[i]), int(c.start_ms[i]) + c.width_ms, opens, closes, documented)
            <= MAX_TAIL_OPEN_MS
        )
    return out


def h4_close_observable(h4: Candles, sessions: list[Session]) -> np.ndarray:
    """Chiusura di una candela H4 osservabile.

    Ha tick e, con il mercato aperto, la coda finale è al più di 15 minuti.
    """
    return _close_observable(h4, sessions, [])


def daily_trend_status(d1: Candles, sessions: list[Session], exceptions: list[CalendarException]) -> np.ndarray:
    """Stato del trend giornaliero per i segnali di ciascun giorno UTC (un valore per candela giornaliera).

    Servono le chiusure dei due giorni precedenti. Una chiusura anticipata è valida solo se documentata.
    Se ne manca una per una pausa programmata (giornata chiusa) il trend precedente resta valido; se manca per
    una lacuna resta valido finché è mancante una sola chiusura, alla seconda diversa il confronto è sospeso.
    """
    documented = [(e.start_ms, e.end_ms) for e in exceptions if e.kind == CalendarClass.DOCUMENTED]
    observable = _close_observable(d1, sessions, documented)
    opens = np.array([s.open_ms for s in sessions], dtype=np.int64)
    closes = np.array([s.close_ms for s in sessions], dtype=np.int64)
    scheduled_empty = np.zeros(len(d1.start_ms), dtype=bool)
    for i in np.flatnonzero(d1.n_ticks == 0):
        a, b = int(d1.start_ms[i]), int(d1.start_ms[i]) + d1.width_ms
        scheduled_empty[i] = _open_time(a, b, opens, closes, []) == 0
    status = np.full(len(d1.start_ms), DailyTrend.SUSPENDED, dtype=np.uint8)  # i primi due giorni non hanno storico
    missing_gap: set[int] = set()
    for k in range(2, len(d1.start_ms)):
        need = (k - 1, k - 2)
        lost = [i for i in need if not observable[i]]
        if not lost:
            status[k], missing_gap = DailyTrend.FRESH, set()
            continue
        gap_lost = [i for i in lost if not scheduled_empty[i]]
        if not gap_lost:
            status[k] = DailyTrend.RETAINED_SCHEDULED
            continue
        missing_gap.update(gap_lost)
        status[k] = DailyTrend.SUSPENDED if len(missing_gap) > 1 else DailyTrend.RETAINED_GAP
    return status


def _discordant_after_gap(ticks: Ticks, c15: Candles, status: np.ndarray) -> np.ndarray:
    """Barre `DISCORDANT` che seguono una lacuna di più di 15 minuti.

    Riga 96 della specifica: «Dopo una lacuna, se nei tick manca il massimo o il minimo bid».
    """
    gap_idx = np.flatnonzero(np.diff(ticks.utc_ms) > M15_MS)
    gap_start, gap_end = ticks.utc_ms[gap_idx], ticks.utc_ms[gap_idx + 1]
    out = np.zeros(len(status), dtype=bool)
    for j in np.flatnonzero(status == BarStatus.DISCORDANT):
        start, end = int(c15.start_ms[j]), int(c15.start_ms[j]) + M15_MS
        out[j] = bool(((gap_start < end) & (gap_end > start - AFTER_GAP_MS)).any())
    return out


def bars_ending_in_gap(ticks: Ticks, c15: Candles) -> np.ndarray:
    """Candele M15 il cui ultimo tick precede di più di 15 minuti il tick successivo.

    Il segnale alla loro chiusura cade in una lacuna.
    """
    out = np.zeros(len(c15.start_ms), dtype=bool)
    has = c15.n_ticks > 0
    nxt = np.searchsorted(ticks.utc_ms, c15.start_ms + c15.width_ms, side="left")
    ok = has & (nxt < len(ticks.utc_ms))
    out[ok] = ticks.utc_ms[nxt[ok]] - c15.last_tick_ms[ok] > M15_MS
    return out


def closing_candle_index(c15: Candles, sig: np.ndarray) -> np.ndarray:
    """Indice della candela M15 che chiude al segnale, per ciascun istante di `sig`."""
    return (sig - M15_MS - int(c15.start_ms[0])) // M15_MS


def m15_input_loss(ticks: Ticks, c15: Candles, status: np.ndarray, sig: np.ndarray) -> np.ndarray:
    """Input M15 indeterminati per ciascun segnale.

    Chiusura mancante o ambigua, ampiezza indeterminata, segnale dentro una lacuna.
    """
    j1 = closing_candle_index(c15, sig)
    j0 = j1 - 1  # candela precedente
    s1, s0 = status[j1], status[j0]
    close_missing = (s1 == BarStatus.BROKER_ONLY) | (s0 == BarStatus.BROKER_ONLY)
    close_ambiguous = c15.close_ambiguous[j1] | c15.close_ambiguous[j0]  # ordine dei tick non dimostrabile
    range_unknown = (s1 == BarStatus.TICKS_ONLY) | (
        (s1 == BarStatus.DISCORDANT) & _discordant_after_gap(ticks, c15, status)[j1]
    )
    return close_missing | close_ambiguous | range_unknown | bars_ending_in_gap(ticks, c15)[j1]


def build_candidates(
    ticks: Ticks,
    c15: Candles,
    h4: Candles,
    broker: BrokerBars,
    sessions: list[Session],
    exceptions: list[CalendarException],
    excluded_signals: set[int],
    table: WindowTable,
    first_signal_ms: int,
    dev_end_ms: int,
    *,
    d1: Candles | None = None,
) -> Candidates:
    """Candidati della griglia con motivi di esclusione, soglie e trend giornaliero.

    `d1` sono le candele giornaliere: se mancano si costruiscono dai tick, altrimenti si usano quelle date
    (la riproduzione al segnale le estende fino al segnale).
    """
    sig = grid_signals(sessions, first_signal_ms, dev_end_ms)
    status = classify_bars(c15, broker)
    j1 = closing_candle_index(c15, sig)
    j0 = j1 - 1  # candela precedente
    s1, s0 = status[j1], status[j0]

    calendar = window_calendar_classes(sig, exceptions) != 0
    calendar |= np.isin(sig, np.fromiter(excluded_signals, dtype=np.int64, count=len(excluded_signals)))
    calendar |= (s1 == BarStatus.ABSENT) | (s0 == BarStatus.ABSENT)  # vuote in entrambe le fonti

    m15 = m15_input_loss(ticks, c15, status, sig)

    observable = h4_close_observable(h4, sessions)
    i1 = (
        sig // H4_MS * H4_MS - H4_MS - int(h4.start_ms[0])
    ) // H4_MS  # candela H4 che chiude all'ultima frontiera <= segnale
    h4_ok = (i1 >= 1) & observable[np.clip(i1, 0, None)] & observable[np.clip(i1 - 1, 0, None)]

    if d1 is None:
        d1 = build_candles(ticks, DAY_MS)
    daily = daily_trend_status(d1, sessions, exceptions)[(sig - int(d1.start_ms[0])) // DAY_MS]

    th = compute_thresholds(table, ticks, c15, sig)
    reasons = (
        calendar * Reason.CALENDAR
        | ~h4_ok * Reason.TREND_H4
        | m15 * Reason.PRICES_M15
        | (th.status != ThresholdStatus.OK) * Reason.THRESHOLD
    ).astype(np.uint8)
    return Candidates(sig, reasons, th, daily)


def primary_reason_masks(c: Candidates) -> dict[str, np.ndarray]:
    """Maschere dei candidati con una sola causa per candidato (precedenza calendario, H4, M15, soglia)."""
    r = c.reasons
    cal = (r & Reason.CALENDAR) > 0
    h4 = ~cal & ((r & Reason.TREND_H4) > 0)
    m15 = ~cal & ~h4 & ((r & Reason.PRICES_M15) > 0)
    thr = ~cal & ~h4 & ~m15 & ((r & Reason.THRESHOLD) > 0)
    return {
        "grid": np.ones(len(r), dtype=bool),
        "calendar": cal,
        "h4": h4,
        "m15": m15,
        "threshold": thr,
        "admitted": r == 0,
    }


def primary_reason_counts(c: Candidates, quarter_edges_ms: list[int]) -> dict[str, list[int]]:
    """Conteggi per trimestre delle maschere di `primary_reason_masks`."""
    return {
        name: [
            int((mask & (c.signal_ms >= a) & (c.signal_ms < b)).sum())
            for a, b in zip(quarter_edges_ms[:-1], quarter_edges_ms[1:])
        ]
        for name, mask in primary_reason_masks(c).items()
    }
