"""Percorsi sintetici di tick per la vita del trade, condivisi da test_trade e test_reconcile.

Tutti i valori di questo file sono sintetici.
"""

import math

import numpy as np
from synth import ms

from forex_prediction.dataset import Ticks
from forex_prediction.outcomes import SignalBarriers
from forex_prediction.trade import ExpiryMean
from forex_prediction.trading_calendar import H4_MS as H4

MIN = 60_000
T = ms("2024-05-14 10:00:00")
MID2 = 216_000  # mid del segnale 1,08000
D = 10.0  # distanza in pip: soglie mid2 216_200 e 215_800
INSIDE = (108_000, 108_002)  # bid, ask: mid2 216_002, spread 0,2 pip


def quotes(rows) -> Ticks:
    """rows: (utc_ms, bid, ask) in punti, già ordinate; `seq` è la posizione."""
    a = np.array(rows, dtype=np.int64)
    return Ticks(
        utc_ms=a[:, 0],
        bid=a[:, 1].astype(np.int32),
        ask=a[:, 2].astype(np.int32),
        seq=np.arange(len(a), dtype=np.int64),
    )


def steady(start, end, step=5 * MIN, quote=INSIDE):
    """Una quotazione ogni `step` da `start` a `end` inclusi."""
    return [(x, *quote) for x in range(start, end + 1, step)]


# Percorsi della vita del trade: tick INSIDE un attimo prima del segnale, ingresso INSIDE a T + 1000 (long all'ask
# 108_002, short al bid 108_000, mid2 216_002), poi quotazioni INSIDE ogni 5 minuti.
NO_ROLLOVER = np.array([], dtype=np.int64)
TOUCH = (108_100, 108_102)  # mid2 216_202 >= soglia superiore 216_200
WIDER_TOUCH = (108_103, 108_105)  # mid2 216_208, sempre sopra la soglia


def touch_rows(entry=(INSIDE,), touch=(TOUCH,), quiet_from=T + 5 * MIN + 1000, touch_ms=T + 30 * MIN):
    """Ingresso a T + 1000 con le quotazioni `entry`, quotazioni INSIDE da `quiet_from`, tocco a `touch_ms`."""
    return [
        (T - 1000, *INSIDE),
        *((T + 1000, *q) for q in entry),
        *steady(quiet_from, touch_ms - 1),
        *((touch_ms, *q) for q in touch),
        *steady(touch_ms + 5 * MIN, T + H4 + 5 * MIN),
    ]


def touch_path():
    return quotes(touch_rows())


def double_touch_path():
    return quotes(touch_rows(touch=(TOUCH, WIDER_TOUCH)))


def prudential_entry_and_exit_path():
    return quotes(touch_rows(entry=(INSIDE, (107_998, 108_004)), touch=(TOUCH, WIDER_TOUCH)))


def wide_first_quote_rows():
    # la prima quotazione ha due quotazioni distinte, entrambe dentro le soglie: INSIDE e uno spread di 16 punti
    return touch_rows(entry=(INSIDE, (107_994, 108_010)))


def gap_through_lower_rows():
    # long: dopo l'ingresso (ask 108_002) il primo tick sotto la soglia inferiore 215_800 ha bid 107_850 e ask 107_852
    # (mid2 215_702), a 150 punti dalla soglia: il bid d'uscita è lontano dalla soglia, la perdita supera 11 €
    return touch_rows(touch=((107_850, 107_852),))


def gap_then_touch_path():
    # dopo l'ingresso a T + 1000 la quotazione successiva arriva a T + 20 min + 1000: lacuna di 20 minuti
    return quotes(touch_rows(quiet_from=T + 20 * MIN + 1000, touch_ms=T + 60 * MIN))


def gap_no_touch_path():
    return quotes([(T - 1000, *INSIDE), (T + 1000, *INSIDE), *steady(T + 20 * MIN + 1000, T + H4 + 5 * MIN)])


def expiry_path():
    # l'ultima quotazione INSIDE è a T + H4 − 5 min + 1000; l'unico tick alla scadenza o dopo è a T + H4 + 1000
    return quotes([(T - 1000, *INSIDE), *steady(T + 1000, T + H4), (T + H4 + 1000, 108_050, 108_052)])


def expiry_tick_then_gap_path():
    return quotes([(T - 1000, *INSIDE), *steady(T + 1000, T + H4 - 1), (T + H4, *INSIDE), (T + H4 + 40 * MIN, *INSIDE)])


def first_quote_on_threshold_path():
    return quotes([(T - 1000, *INSIDE), (T + 1000, 108_099, 108_101), *steady(T + 5 * MIN + 1000, T + H4 + 5 * MIN)])


def gap_before_first_quote_on_threshold_path():
    # l'ultimo tick prima del segnale è a T − 20 min: lacuna di oltre 15 minuti prima del tocco, esito indeterminato
    return quotes(
        [(T - 20 * MIN, *INSIDE), (T + 1000, 108_099, 108_101), *steady(T + 5 * MIN + 1000, T + H4 + 5 * MIN)]
    )


def with_distant_ticks(path):
    """Lo stesso percorso con un tick due periodi di 4 ore prima e uno tre periodi dopo (fuori dalla vita del trade)."""
    rows = [
        (T - 2 * H4, *INSIDE),
        *zip(path.utc_ms.tolist(), path.bid.tolist(), path.ask.tolist()),
        (T + 3 * H4, *INSIDE),
    ]
    return quotes(rows)


# Simulazione a una posizione (valori sintetici). Quotazioni INSIDE ogni 5 minuti da T + 1000, la prima quotazione
# dal segnale T in `entry`; i tick TOUCH a `touches` portano il mid2 a 216_202, sopra la soglia superiore 216_200.
# Con la distribuzione [0,8, 0,1, 0,1] e la media a scadenza 0,0 il valore atteso netto è +6,5 pip per il long
# (0,7 * 10 - 0,5 di costo) e -7,5 per lo short; con [0,1, 0,8, 0,1] è l'opposto.
LONG_P = [0.8, 0.1, 0.1]
SHORT_P = [0.1, 0.8, 0.1]
DEFINED_MEAN = ExpiryMean(boundary_ms=T, mean_pips=0.0, usable=1, total=1, weeks=1)
UNDEFINED_MEAN = ExpiryMean(boundary_ms=T, mean_pips=math.nan, usable=0, total=0, weeks=0)


def lane(entry=(INSIDE,), touches=(), gap=None, end=T + 2 * H4):
    """Percorso a una corsia: tick INSIDE prima di T, `entry` a T + 1000, INSIDE ogni 5 minuti fino a `end`.

    `touches`: istanti con un tick TOUCH. `gap`: (da, a), toglie i tick INSIDE fra i due istanti, esclusi.
    """
    grid = [row for row in steady(T + 5 * MIN + 1000, end) if gap is None or not gap[0] < row[0] < gap[1]]
    return quotes(
        sorted([(T - 1000, *INSIDE), *((T + 1000, *q) for q in entry), *grid, *((x, *TOUCH) for x in touches)])
    )


def signal_barriers(signals, distance=D, cost=0.5):
    """Barriere sintetiche di segnali tutti al mid `MID2`, con la stessa distanza e lo stesso costo stimato."""
    n = len(signals)
    return SignalBarriers(
        np.array(signals, dtype=np.int64), np.full(n, MID2, dtype=np.int64), np.full(n, distance), np.full(n, cost)
    )
