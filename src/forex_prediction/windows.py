"""Finestre storiche di 4 ore, escursioni massime del mid e distanza delle soglie.

Una finestra inizia alla chiusura di una candela M15 e dura quattro ore: tick con
`inizio <= t <= scadenza` (scadenza inclusa). Il valore iniziale `mid0` è il mid di chiusura
della candela M15 che termina all'inizio. Distanze in pip: 1 pip = 20 unità di `mid2`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from forex_prediction.candles import Candles, bars_match_broker, close_matches_broker
from forex_prediction.dataset import BrokerBars, Ticks
from forex_prediction.trading_calendar import (
    H4_MS,
    M15_MS,
    CalendarClass,
    CalendarException,
    Session,
    grid_windows,
    window_calendar_classes,
)

BARS_IN_WINDOW = H4_MS // M15_MS  # 16 barre M15 interne
PIP_MID2 = 20
COMMISSION_EUR_PER_SIDE = 2.60  # un lotto Razor MT5 in EUR, per lato
USD_PER_PIP_PER_LOT = 10.0
MIN_COVERAGE = 0.90
LOOKBACK_MS = 28 * 86_400_000


@dataclass(frozen=True)
class WindowRule:
    """Regola con cui una finestra ha «prezzi utilizzabili» (riga 344: «47.627 con prezzi utilizzabili»)."""

    internal_bars_need_ticks: bool = True  # le 16 barre interne hanno tick
    expiry_bar_must_not_be_empty: bool = True  # la barra che inizia alla scadenza non è un inizio di buco
    start_close_matches_broker: bool = True  # la chiusura iniziale coincide con quella del broker
    internal_bars_match_broker: bool = True  # le 16 barre interne coincidono col broker su O, H, L, C bid


def commission_pips(mid2: int | np.ndarray) -> float | np.ndarray:
    """Commissione di un lato su un lotto, in pip, al mid del tick di quell'esecuzione (anche su array)."""
    return COMMISSION_EUR_PER_SIDE * (mid2 / 2e5) / USD_PER_PIP_PER_LOT


def estimated_cost_pips(spread_points: int | np.ndarray, mid2: int | np.ndarray) -> float | np.ndarray:
    """Spread osservato più commissione di andata e ritorno su un lotto, in pip (anche su array)."""
    return spread_points / 10.0 + 2 * commission_pips(mid2)


def window_max_excursions(ticks: Ticks, starts: np.ndarray, mid0_mid2: np.ndarray) -> np.ndarray:
    """Escursione massima in pip di ogni finestra, `nan` se non ha tick."""
    mid2 = ticks.bid.astype(np.int64) + ticks.ask
    lo = np.searchsorted(ticks.utc_ms, starts, side="left")
    hi = np.searchsorted(ticks.utc_ms, starts + H4_MS, side="right")
    out = np.full(len(starts), np.nan)
    for k in range(len(starts)):
        if hi[k] > lo[k]:
            seg = mid2[lo[k] : hi[k]]
            out[k] = max(int(seg.max()) - int(mid0_mid2[k]), int(mid0_mid2[k]) - int(seg.min())) / PIP_MID2
    return out


def window_price_flags(
    c15: Candles,
    starts: np.ndarray,
    rule: WindowRule,
    close_match: np.ndarray | None = None,
    bar_match: np.ndarray | None = None,
) -> np.ndarray:
    """True se i prezzi della finestra sono utilizzabili secondo `rule`.

    `close_match` e `bar_match` (uno per candela M15, da `close_matches_broker` e `bars_match_broker`)
    servono solo se la regola chiede il riscontro con il broker.
    """
    starts = np.asarray(starts, dtype=np.int64)
    n = len(c15.start_ms)
    first = int(c15.start_ms[0])
    i0 = (starts - M15_MS - first) // M15_MS  # candela che chiude all'inizio
    in_range = (i0 >= 0) & (i0 + 1 + BARS_IN_WINDOW < n)  # serve anche la barra alla scadenza
    safe = np.where(in_range, i0, 0)
    has = (c15.n_ticks > 0).astype(np.int64)
    flags = in_range & (has[safe] == 1) & ~c15.close_ambiguous[safe]  # una chiusura ambigua non puo' essere il centro
    if rule.start_close_matches_broker:
        if close_match is None:
            raise ValueError("serve close_match per la regola start_close_matches_broker")
        flags &= close_match[safe]
    cum = np.concatenate([[0], np.cumsum(has)])
    if rule.internal_bars_need_ticks:
        internal = cum[safe + 1 + BARS_IN_WINDOW] - cum[safe + 1]
        flags &= internal == BARS_IN_WINDOW
    if rule.internal_bars_match_broker:
        if bar_match is None:
            raise ValueError("serve bar_match per la regola internal_bars_match_broker")
        cum_match = np.concatenate([[0], np.cumsum(bar_match.astype(np.int64))])
        flags &= (cum_match[safe + 1 + BARS_IN_WINDOW] - cum_match[safe + 1]) == BARS_IN_WINDOW
    if rule.expiry_bar_must_not_be_empty:
        flags &= has[np.minimum(safe + 1 + BARS_IN_WINDOW, n - 1)] == 1
    return flags


@dataclass(frozen=True)
class WindowTable:
    starts: np.ndarray  # int64, finestre della griglia ordinaria
    calendar: np.ndarray  # uint8 CalendarClass
    price_ok: np.ndarray  # bool: prezzi utilizzabili secondo la regola
    excursion_pips: np.ndarray  # float64, nan se la finestra non è usabile

    @property
    def ordinary(self) -> np.ndarray:
        return self.calendar == CalendarClass.ORDINARY

    @property
    def usable(self) -> np.ndarray:
        return self.ordinary & self.price_ok


def build_window_table(
    ticks: Ticks,
    c15: Candles,
    broker: BrokerBars,
    sessions: list[Session],
    exceptions: list[CalendarException],
    dev_end_ms: int,
    rule: WindowRule = WindowRule(),
) -> WindowTable:
    """Classifica ogni finestra (calendario, prezzi) e calcola l'escursione di quelle usabili."""
    starts = grid_windows(sessions, dev_end_ms)
    calendar = window_calendar_classes(starts, exceptions)
    price_ok = window_price_flags(c15, starts, rule, close_matches_broker(c15, broker), bars_match_broker(c15, broker))
    usable = (calendar == CalendarClass.ORDINARY) & price_ok
    excursion = np.full(len(starts), np.nan)
    mid0 = c15.close_mid2[(starts[usable] - M15_MS - int(c15.start_ms[0])) // M15_MS]
    excursion[usable] = window_max_excursions(ticks, starts[usable], mid0)
    price_ok = price_ok & ~(usable & np.isnan(excursion))  # una finestra senza tick non è usabile
    return WindowTable(starts, calendar, price_ok, excursion)


class ThresholdStatus:
    OK, COVERAGE, NO_WINDOWS = 0, 1, 2


@dataclass(frozen=True)
class Thresholds:
    n_expected: np.ndarray  # finestre previste (ordinarie, nei 28 giorni, scadenza < segnale)
    n_observed: np.ndarray  # con escursione osservabile
    coverage: np.ndarray  # n_observed / n_expected (nan senza finestre)
    median_pips: np.ndarray  # mediana delle escursioni osservabili (nan senza finestre usabili)
    cost_pips: np.ndarray  # costo stimato al segnale: spread dell'ultima quotazione più commissioni
    min_cost_pips: np.ndarray  # doppio del costo stimato
    distance_pips: np.ndarray  # max(mediana, minimo per i costi), nan se non determinabile
    status: np.ndarray  # ThresholdStatus


def _median(values: np.ndarray) -> float:
    """`np.median` di un array non vuoto e senza `nan`, senza i suoi controlli generici: stesso valore."""
    low, high = (len(values) - 1) // 2, len(values) // 2
    ordered = np.partition(values, (low, high))
    return (ordered[low] + ordered[high]) / 2


def compute_thresholds(table: WindowTable, ticks: Ticks, c15: Candles, signal_ms: np.ndarray) -> Thresholds:
    signal_ms = np.asarray(signal_ms, dtype=np.int64)
    lo = np.searchsorted(table.starts, signal_ms - LOOKBACK_MS, side="left")
    hi = np.searchsorted(table.starts, signal_ms - H4_MS, side="left")  # scadenza strettamente precedente
    cum_expected = np.concatenate([[0], np.cumsum(table.ordinary.astype(np.int64))])
    cum_observed = np.concatenate([[0], np.cumsum(table.usable.astype(np.int64))])
    n_expected = cum_expected[hi] - cum_expected[lo]
    n_observed = cum_observed[hi] - cum_observed[lo]
    # Le escursioni usabili stanno in un solo array: `cum_observed` dà il tratto dei 28 giorni di ogni segnale.
    # `table.usable` si calcola una volta, non a ogni segnale (ADR 0028, decisione 1).
    observed = table.excursion_pips[table.usable]
    median = np.full(len(signal_ms), np.nan)
    for k in np.flatnonzero(n_observed > 0):
        median[k] = _median(observed[cum_observed[lo[k]] : cum_observed[hi[k]]])
    last = np.searchsorted(ticks.utc_ms, signal_ms, side="left") - 1  # ultima quotazione strettamente precedente
    spread = (ticks.ask[last] - ticks.bid[last]).astype(np.int64)
    mid2 = ticks.bid[last].astype(np.int64) + ticks.ask[last]
    cost = estimated_cost_pips(spread, mid2)
    min_cost = 2 * cost
    with np.errstate(invalid="ignore", divide="ignore"):
        coverage = np.where(n_expected > 0, n_observed / np.maximum(n_expected, 1), np.nan)
    status = np.where(
        n_expected == 0,
        ThresholdStatus.NO_WINDOWS,
        np.where(coverage >= MIN_COVERAGE, ThresholdStatus.OK, ThresholdStatus.COVERAGE),
    ).astype(np.uint8)
    distance = np.where(status == ThresholdStatus.OK, np.maximum(median, min_cost), np.nan)
    return Thresholds(n_expected, n_observed, coverage, median, cost, min_cost, distance, status)
