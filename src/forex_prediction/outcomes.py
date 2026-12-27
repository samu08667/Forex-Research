"""Esito della tripla barriera: primo tocco di una soglia sul mid, oppure scadenza.

Un tocco è `mid2 >= soglia superiore` o `mid2 <= soglia inferiore` su un tick con
`segnale <= t <= scadenza` (scadenza inclusa). L'esito è indeterminato se i tick non coprono la finestra
(lacuna di oltre 15 minuti prima del tocco o fino alla scadenza inclusa) o se due soglie opposte sono toccate
nello stesso millisecondo, perché l'ordine originale dei tick non è dimostrabile. Senza tocchi la finestra è
coperta se non ci sono lacune fino all'ultimo tick <= scadenza e quel tick è alla scadenza, oppure il tick
successivo dista al più 15 minuti: una lacuna dopo un tick alla scadenza non conta.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from forex_prediction.candidates import Candidates
from forex_prediction.candles import Candles
from forex_prediction.dataset import Ticks
from forex_prediction.trading_calendar import H4_MS, M15_MS

PIP_MID2 = 20


class Outcome(IntEnum):
    UPPER = 0
    LOWER = 1
    EXPIRY = 2
    INDETERMINATE = -1


@dataclass(frozen=True)
class SignalOutcomes:
    signal_ms: np.ndarray  # int64
    outcome: np.ndarray  # int8, Outcome
    known_ms: np.ndarray  # int64: istante in cui l'esito diventa osservabile (-1 se indeterminato)
    touch_on_first_quote: np.ndarray  # bool: primo tocco sulla prima quotazione dal segnale


def distance_mid2(distance_pips: float) -> float:
    """Distanza in unità mid2, esatta quando è un intero (le mediane sono multipli di 0,05 pip)."""
    raw = distance_pips * PIP_MID2
    return float(round(raw)) if abs(raw - round(raw)) < 1e-9 else raw


def _first(hits: np.ndarray) -> int | None:
    """Posizione del primo vero, `None` se non ce ne sono."""
    if not len(hits):
        return None
    i = int(hits.argmax())
    return i if hits[i] else None


def compute_outcomes_at(
    ticks: Ticks, signal_ms: np.ndarray, mid2_signal: np.ndarray, distance_pips: np.ndarray, inclusive: bool = True
) -> SignalOutcomes:
    """`inclusive=False` richiede di oltrepassare la soglia: variante solo per la diagnosi (`--variants`)."""
    utc = ticks.utc_ms
    mid2 = ticks.bid.astype(np.int64) + ticks.ask
    n = len(utc)
    # Le lacune si cercano una volta sola: fra i tick `a` e `b` ce n'è una se `gaps` ha una posizione in `[a, b)`
    # (ADR 0028, decisione 1).
    gaps = np.flatnonzero(np.diff(utc) > M15_MS)

    def continuous(a: int, b: int) -> bool:
        return np.searchsorted(gaps, a) == np.searchsorted(gaps, b)

    out = np.empty(len(signal_ms), dtype=np.int8)
    known = np.full(len(signal_ms), -1, dtype=np.int64)
    first_quote = np.zeros(len(signal_ms), dtype=bool)
    for k, t in enumerate(np.asarray(signal_ms, dtype=np.int64)):
        expiry = int(t) + H4_MS
        lo = int(np.searchsorted(utc, t, side="left"))
        hi = int(np.searchsorted(utc, expiry, side="right"))  # ticks fino alla scadenza inclusa
        off = distance_mid2(float(distance_pips[k]))
        upper, lower = int(mid2_signal[k]) + off, int(mid2_signal[k]) - off
        seg = mid2[lo:hi]
        # Il mid è intero: la soglia si arrotonda all'intero equivalente, senza convertire il tratto in float.
        up = _first(seg >= math.ceil(upper) if inclusive else seg > math.floor(upper))
        dn = _first(seg <= math.floor(lower) if inclusive else seg < math.ceil(lower))
        first_up = None if up is None else lo + up
        first_dn = None if dn is None else lo + dn
        out[k] = Outcome.INDETERMINATE
        if first_up is None and first_dn is None:
            # coperte fino alla scadenza inclusa: nessuna lacuna fino all'ultimo tick <= scadenza, e quel tick è
            # alla scadenza oppure il successivo (se c'è) dista al più 15 minuti
            covered = (
                lo >= 1
                and continuous(lo - 1, hi - 1)
                and (utc[hi - 1] == expiry or (hi < n and utc[hi] - utc[hi - 1] <= M15_MS))
            )
            if covered:
                out[k], known[k] = Outcome.EXPIRY, expiry
            continue
        candidates = [(i, o) for i, o in ((first_up, Outcome.UPPER), (first_dn, Outcome.LOWER)) if i is not None]
        if len(candidates) == 2 and utc[first_up] == utc[first_dn]:
            continue  # soglie opposte nello stesso ms: ordine non dimostrabile
        idx, outcome = min(candidates)
        if lo < 1 or not continuous(lo - 1, idx):
            continue  # lacuna prima del tocco accertato
        out[k], known[k], first_quote[k] = outcome, utc[idx], idx == lo
    return SignalOutcomes(np.asarray(signal_ms, dtype=np.int64), out, known, first_quote)


@dataclass(frozen=True)
class SignalBarriers:
    """Segnali ammessi con il mid, la distanza delle soglie e il costo stimato al segnale."""

    signal_ms: np.ndarray  # int64
    mid2: np.ndarray  # int64: mid del segnale
    distance_pips: np.ndarray  # float
    cost_pips: np.ndarray  # float: costo stimato al segnale (spread più commissioni)

    def __len__(self) -> int:
        return len(self.signal_ms)

    def take(self, rows: np.ndarray) -> SignalBarriers:
        """Le barriere delle righe `rows`, nell'ordine dato."""
        return SignalBarriers(self.signal_ms[rows], self.mid2[rows], self.distance_pips[rows], self.cost_pips[rows])


def signal_barriers(c15: Candles, cand: Candidates) -> SignalBarriers:
    """Barriere dei candidati ammessi (nessun motivo di esclusione), nello stesso ordine di `compute_outcomes`."""
    admitted = cand.reasons == 0
    t = cand.signal_ms[admitted]
    j1 = (t - M15_MS - int(c15.start_ms[0])) // M15_MS  # candela che chiude al segnale: il suo mid è il mid del segnale
    th = cand.thresholds
    return SignalBarriers(t, c15.close_mid2[j1], th.distance_pips[admitted], th.cost_pips[admitted])


def compute_outcomes(ticks: Ticks, c15: Candles, cand: Candidates) -> SignalOutcomes:
    """Esiti dei candidati ammessi (nessun motivo di esclusione)."""
    b = signal_barriers(c15, cand)
    return compute_outcomes_at(ticks, b.signal_ms, b.mid2, b.distance_pips)


def first_quote_touch_count(outcomes: SignalOutcomes) -> int:
    return int(outcomes.touch_on_first_quote.sum())
