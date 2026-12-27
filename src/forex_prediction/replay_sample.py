"""Campione dei segnali di validazione da riprodurre al segnale, per categoria (issue #10, criterio 4, D7).

Il campione si sceglie fra i candidati della griglia di validazione, ammessi o esclusi, con
`boundaries[0] <= t < boundaries[-1]`; le categorie «per trimestre» usano i trimestri di `boundaries`.
Ogni categoria dà istanti int64 ordinati e senza ripetizioni; un istante in più categorie si riproduce una
volta sola (`sample_instants`).

Scelte dove D7 lascia libertà:
- `h4_boundary`: il segnale successivo è il primo ammesso dopo il confine fra i candidati di validazione,
  anche se cadesse nel trimestre seguente.
- `weekly_reopen`: la prima sessione dopo un fine settimana è la prima sessione della sua settimana
  (`trade.week_start_ms` dell'apertura diverso da quello della sessione precedente) che apre dal confine del
  trimestre e ha candidati di validazione; i suoi candidati sono quelli con `open_ms < t <= close_ms`.
  L'ultimo escluso per `TREND_H4` si cerca prima del primo ammesso della sessione (in tutta la sessione se non
  ce n'è): un'esclusione dopo il primo ammesso non viene dalla riapertura. Se manca, si omette.
- `dst`: le 24 ore successive al primo ammesso `s` sono `[s, s + 24 h)`; il primo confronto è con `s`.
- `documented_gap`: le sequenze sono voci consecutive di `cands.signal_ms` (anche a cavallo di un fine
  settimana) con il bit `CALENDAR` o `PRICES_M15`; l'ammesso prima o dopo che manca fra i candidati di
  validazione si omette.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np

from forex_prediction.brier import QUARTER_STARTS_UTC
from forex_prediction.candidates import DAY_MS, Candidates, Reason
from forex_prediction.sessions import CENTERS, SESSION_HOURS, SessionClosure, session_flags
from forex_prediction.trade import week_start_ms
from forex_prediction.trading_calendar import H4_MS, Session

CATEGORIES = ("quarter_start", "h4_boundary", "day_boundary", "weekly_reopen", "dst", "documented_gap")
GAP_REASONS = Reason.CALENDAR | Reason.PRICES_M15


def _offset(tz: ZoneInfo, utc_ms: int):
    return datetime.fromtimestamp(utc_ms / 1000, tz=timezone.utc).astimezone(tz).utcoffset()


def dst_transitions(zone: str, start_ms: int, end_ms: int) -> list[int]:
    """Istanti UTC (ms) in `[start_ms, end_ms)` in cui cambia lo scarto da UTC del fuso IANA `zone`.

    Confronta lo scarto un giorno per volta (i cambi d'ora distano mesi) e trova l'istante esatto per bisezione.
    """
    tz = ZoneInfo(zone)
    points = [*range(start_ms - 1, end_ms - 1, DAY_MS), end_ms - 1]
    out = []
    for lo, hi in zip(points, points[1:], strict=False):
        before = _offset(tz, lo)
        if _offset(tz, hi) == before:
            continue
        while hi - lo > 1:  # scarto `before` in `lo`, diverso in `hi`
            mid = (lo + hi) // 2
            lo, hi = (mid, hi) if _offset(tz, mid) == before else (lo, mid)
        out.append(hi)
    return out


def _first(t: np.ndarray, mask: np.ndarray) -> list[int]:
    """Il primo istante di `t` dove `mask` è vero, in una lista (vuota se non ce n'è)."""
    idx = np.flatnonzero(mask)
    return [int(t[idx[0]])] if len(idx) else []


def _weekly_reopen(t: np.ndarray, reasons: np.ndarray, sessions: list[Session], lo: int, hi: int) -> list[int]:
    """Primo candidato, ultimo escluso per `TREND_H4` prima del primo ammesso e primo ammesso della prima sessione
    dopo un fine settimana che apre in `[lo, hi)` e ha candidati in quell'intervallo."""
    admitted = reasons == 0
    for k, s in enumerate(sessions):
        after_weekend = k == 0 or week_start_ms(sessions[k - 1].open_ms) != week_start_ms(s.open_ms)
        if not after_weekend or s.open_ms < lo:
            continue
        inside = (t > s.open_ms) & (t <= s.close_ms) & (t < hi)
        if not inside.any():
            continue
        first_admitted = np.flatnonzero(inside & admitted)
        before = inside & (np.arange(len(t)) < first_admitted[0]) if len(first_admitted) else inside
        h4 = np.flatnonzero(before & ((reasons & Reason.TREND_H4) != 0))
        return _first(t, inside) + ([int(t[h4[-1]])] if len(h4) else []) + _first(t, inside & admitted)
    return []


def _dst(
    t: np.ndarray,
    admitted: np.ndarray,
    closures: list[SessionClosure],
    coverage: dict[str, tuple[date, date]],
    lo: int,
    hi: int,
) -> list[int]:
    """Per ogni cambio d'ora in `[lo, hi)`: il primo ammesso dal cambio e, nelle 24 ore da lui, gli ammessi in cui
    l'indicatore della sessione del centro cambia rispetto all'ammesso precedente."""
    ta = t[admitted]
    out: list[int] = []
    for column, center in enumerate(CENTERS):
        for change in dst_transitions(SESSION_HOURS[center][0], lo, hi):
            window = ta[ta >= change]
            if not len(window):
                continue
            window = window[window < window[0] + DAY_MS]
            flags = session_flags(window, closures, coverage)[:, column]
            out += [int(window[0])] + window[1:][flags[1:] != flags[:-1]].tolist()
    return out


def _documented_gap(t: np.ndarray, reasons: np.ndarray) -> list[int]:
    """Estremi di ogni sequenza di candidati consecutivi esclusi per `CALENDAR` o `PRICES_M15`, l'ultimo ammesso
    prima e il primo dopo; in più ogni candidato escluso per `PRICES_M15`."""
    gap = (reasons & GAP_REASONS) != 0
    admitted = np.flatnonzero(reasons == 0)
    edges = np.diff(np.concatenate([[0], gap.astype(np.int8), [0]]))
    out: list[int] = t[(reasons & Reason.PRICES_M15) != 0].tolist()
    for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1, strict=True):
        out += [int(t[a]), int(t[b])]
        before, after = admitted[admitted < a], admitted[admitted > b]
        out += [int(t[before[-1]])] if len(before) else []
        out += [int(t[after[0]])] if len(after) else []
    return out


def replay_sample(
    cands: Candidates,
    sessions: list[Session],
    closures: list[SessionClosure],
    coverage: dict[str, tuple[date, date]],
    boundaries: list[int] = QUARTER_STARTS_UTC,
) -> dict[str, np.ndarray]:
    """Istanti del campione per categoria (D7), fra i candidati con `boundaries[0] <= t < boundaries[-1]`.

    `closures` e `coverage` servono agli indicatori di sessione della categoria `dst` (`sessions.session_flags`).
    """
    inside = (cands.signal_ms >= boundaries[0]) & (cands.signal_ms < boundaries[-1])
    t, reasons = cands.signal_ms[inside], cands.reasons[inside]
    admitted = reasons == 0
    out: dict[str, list[int]] = {c: [] for c in CATEGORIES}
    for lo, hi in zip(boundaries, boundaries[1:], strict=False):
        quarter = admitted & (t >= lo) & (t < hi)
        out["quarter_start"] += _first(t, quarter)
        h4 = np.flatnonzero(quarter & (t % H4_MS == 0) & (t % DAY_MS != 0))
        if len(h4):
            out["h4_boundary"] += [int(t[h4[0]])] + _first(t, admitted & (np.arange(len(t)) > h4[0]))
        out["day_boundary"] += _first(t, quarter & (t % DAY_MS == 0))
        out["weekly_reopen"] += _weekly_reopen(t, reasons, sessions, lo, hi)
    out["dst"] = _dst(t, admitted, closures, coverage, boundaries[0], boundaries[-1])
    out["documented_gap"] = _documented_gap(t, reasons)
    return {c: np.unique(np.asarray(v, dtype=np.int64)) for c, v in out.items()}


def sample_instants(sample: dict[str, np.ndarray]) -> np.ndarray:
    """Unione ordinata e senza ripetizioni degli istanti di tutte le categorie (int64)."""
    return np.unique(np.concatenate([np.asarray(v, dtype=np.int64) for v in sample.values()]))
