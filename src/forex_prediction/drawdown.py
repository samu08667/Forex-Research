"""Curve tick per tick del test economico, drawdown massimo, tempo di recupero e copertura incompleta.

Una curva ha un punto per ogni tick con la posizione aperta, dal tick d'ingresso incluso all'ultimo tick prima
dell'uscita, più un punto all'istante d'uscita con il risultato realizzato; fra due posizioni resta costante e non
aggiunge punti. Il primo punto è l'inizio del periodo con il valore iniziale (riga 473: «con zero pip netti cumulati»
per il lotto fisso, riga 471: «il primo valore della curva è quindi 1.000 €» per il conto), l'ultimo è l'ultimo tick
del periodo con il valore finale (ADR 0019, decisione 6).

Con la posizione aperta il valore è quello di liquidazione, bid per il long e ask per lo short, meno la commissione
d'apertura e la commissione di chiusura stimata al tick, che all'uscita lascia il posto a quella effettiva
(riga 183: «la commissione effettiva sostituisce quella stimata»). Più tick nello stesso millisecondo sono punti
distinti; all'istante d'uscita c'è un solo punto, con il valore realizzato (`net_pips`, `net_eur`), e gli altri tick
di quel millisecondo non entrano.

Tratti scoperti (ADR 0019, decisione 8): una posizione con risultato sconosciuto non dà punti e copre
`[ingresso, busy_until_ms]`, e il valore cumulato (il saldo noto, per il conto) non cambia; due punti consecutivi
della stessa posizione a più di `M15_MS` l'uno dall'altro coprono `[primo, secondo]`. Con un esito noto la
regola dell'esito esclude già queste lacune: il controllo vale per tick diversi da quelli della vita del trade.
Prezzi in punti, mid in unità `mid2 = bid + ask`.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from forex_prediction.account import (
    CENTI_LOTS_PER_LOT,
    INITIAL_BALANCE_EUR,
    MID2_PER_EUR_USD,
    AccountTrade,
    commission_cents,
)
from forex_prediction.dataset import Ticks
from forex_prediction.trade import Direction, TradeLife
from forex_prediction.trading_calendar import M15_MS
from forex_prediction.windows import commission_pips


@dataclass(frozen=True)
class Curve:
    """Curva tick per tick: istanti UTC (int64, non decrescenti), valori (float64), tratti scoperti `[inizio, fine]`."""

    utc_ms: np.ndarray
    value: np.ndarray
    uncovered: list[tuple[int, int]]


@dataclass(frozen=True)
class Drawdown:
    """Drawdown massimo di una curva e suo recupero.

    Senza calo: profondità 0, istanti -1, tempo 0, né aperto né incerto. Senza recupero: `recovery_ms = -1`,
    `still_open` vero e tempo dal picco all'ultimo punto.
    """

    depth: float  # nell'unità della curva, o in percento del picco
    peak_ms: int
    trough_ms: int
    recovery_ms: int
    still_open: bool
    recovery_time_ms: int
    recovery_uncertain: bool


# Valutazione di una posizione aperta: dai tick della posizione (punti lordi al prezzo di liquidazione, mid2) al
# valore della posizione, nell'unità della curva.
Valuation = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _open_ticks(ticks: Ticks, life: TradeLife) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tick con la posizione aperta, dall'ingresso incluso al millisecondo d'uscita escluso: istanti, punti, mid2.

    I punti lordi sono al prezzo di liquidazione: bid meno ingresso per il long, ingresso meno ask per lo short.
    """
    utc = ticks.utc_ms
    lo = int(np.searchsorted(utc, life.entry.ms, side="left"))
    hi = int(np.searchsorted(utc, life.exit_ms, side="left"))
    bid, ask = ticks.bid[lo:hi].astype(np.int64), ticks.ask[lo:hi].astype(np.int64)
    points = bid - life.entry.price if life.direction == Direction.LONG else life.entry.price - ask
    return utc[lo:hi], points, bid + ask


def _gaps(utc: np.ndarray) -> list[tuple[int, int]]:
    """Tratti fra due istanti consecutivi a più di `M15_MS` l'uno dall'altro."""
    k = np.flatnonzero(np.diff(utc) > M15_MS)
    return [(int(utc[i]), int(utc[i + 1])) for i in k]


def _curve(
    ticks: Ticks,
    positions: list[tuple[TradeLife, float, Valuation]],
    start_ms: int,
    last_ms: int,
    initial: float,
) -> Curve:
    """Curva da posizioni `(vita, risultato realizzato, valutazione)`; risultato `nan` per un risultato sconosciuto."""
    times: list[np.ndarray] = [np.array([start_ms], dtype=np.int64)]
    values: list[np.ndarray] = [np.array([initial])]
    uncovered: list[tuple[int, int]] = []
    level = initial
    for life, realized, valuation in positions:
        if not life.executed:
            continue
        if not math.isfinite(realized):  # risultato sconosciuto: tratto scoperto, valore cumulato invariato
            uncovered.append((life.entry.ms, life.busy_until_ms))
            continue
        utc, points, mid2 = _open_ticks(ticks, life)
        utc = np.append(utc, life.exit_ms)
        times.append(utc)
        values.append(np.append(level + valuation(points, mid2), level + realized))
        uncovered += _gaps(utc)
        level += realized
    if times[-1][-1] != last_ms:  # un'uscita sull'ultimo tick è già l'ultimo punto
        times.append(np.array([last_ms], dtype=np.int64))
        values.append(np.array([level]))
    return Curve(np.concatenate(times), np.concatenate(values), uncovered)


def one_lot_curve(ticks: Ticks, trades: list[TradeLife], start_ms: int, last_ms: int) -> Curve:
    """Curva dei pip netti cumulati a un lotto fisso, da `(start_ms, 0.0)` all'ultimo tick `last_ms`.

    Posizione aperta: pip lordi al prezzo di liquidazione meno `commission_pips` al mid d'ingresso e al mid del tick
    (riga 179: «includendo il valore di liquidazione della posizione aperta»; ADR 0007, decisione 4).
    """

    def position(life: TradeLife) -> tuple[TradeLife, float, Valuation]:
        opening = commission_pips(life.entry.mid2)
        return life, life.net_pips, lambda points, mid2: points / 10 - opening - commission_pips(mid2)

    return _curve(ticks, [position(life) for life in trades], start_ms, last_ms, 0.0)


def account_curve(
    ticks: Ticks, trades: list[AccountTrade], start_ms: int, last_ms: int, initial_eur: float = INITIAL_BALANCE_EUR
) -> Curve:
    """Curva del conto in euro: saldo noto più il valore della posizione aperta, da `(start_ms, initial_eur)`.

    Posizione aperta: punti lordi × volume / 100 diviso per l'EUR/USD del tick
    (riga 181: «dividiamo il risultato della posizione in USD prima delle commissioni per il mid EUR/USD»),
    meno apertura e chiusura stimata in euro, `2 × commission_cents(volume) / 100` (ADR 0008, decisione 7).
    """

    def position(trade: AccountTrade) -> tuple[TradeLife, float, Valuation]:
        lots = trade.volume_c / CENTI_LOTS_PER_LOT
        commissions = 2 * int(commission_cents(trade.volume_c)) / 100
        return trade.life, trade.net_eur, lambda points, mid2: points * lots / (mid2 / MID2_PER_EUR_USD) - commissions

    return _curve(ticks, [position(trade) for trade in trades], start_ms, last_ms, initial_eur)


def max_drawdown(curve: Curve, percent: bool = False) -> Drawdown:
    """Drawdown massimo: il calo più ampio da un picco a un minimo successivo e il tempo di recupero.

    Regole: ADR 0019, decisione 7.

    Il picco è il primo punto in cui il massimo corrente prende il suo valore; a parità di profondità vale il primo
    calo nel tempo. Con `percent` il calo è `(picco − valore) / picco × 100` con il proprio picco
    (riga 179: «I due massimi possono cadere in momenti diversi»); richiede picchi positivi, come il conto.
    Recupero: primo punto dopo il minimo con valore ≥ picco; tempo dal picco al recupero, o all'ultimo punto se la
    curva non recupera.
    Il recupero è incerto se un tratto scoperto finisce dopo il minimo e comincia prima del recupero (o dell'ultimo
    punto, se ancora aperto): un tratto fra il minimo e il recupero, o che finisce sul punto del recupero
    (riga 185: «Se una lacuna rende incerto il primo recupero, lo segnaliamo»).
    """
    utc, value = curve.utc_ms, curve.value
    peak = np.maximum.accumulate(value)
    rises = np.ones(len(value), dtype=bool)
    rises[1:] = value[1:] > peak[:-1]
    peak_index = np.maximum.accumulate(np.where(rises, np.arange(len(value)), 0))
    drop = (peak - value) / peak * 100 if percent else peak - value
    trough = int(np.argmax(drop))
    depth = float(drop[trough])
    if depth <= 0:
        return Drawdown(0.0, -1, -1, -1, False, 0, False)
    top = int(peak_index[trough])
    back = np.flatnonzero(value[trough + 1 :] >= value[top])
    still_open = len(back) == 0
    end = len(value) - 1 if still_open else trough + 1 + int(back[0])
    trough_ms, end_ms = int(utc[trough]), int(utc[end])
    uncertain = any(start < end_ms and stop > trough_ms for start, stop in curve.uncovered)
    return Drawdown(
        depth,
        int(utc[top]),
        trough_ms,
        -1 if still_open else end_ms,
        still_open,
        end_ms - int(utc[top]),
        uncertain,
    )
