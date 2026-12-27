"""Curve tick per tick, drawdown massimo, tempo di recupero e copertura incompleta.

Tutti i valori di questo file sono sintetici: tick in punti costruiti a mano, valori attesi calcolati nei commenti.
"""

import numpy as np
import pytest
from synth import ms
from trade_paths import INSIDE, MID2, MIN, NO_ROLLOVER, D, T, first_quote_on_threshold_path, quotes, steady

from forex_prediction.account import VolumeSpec, account_decision, commission_cents
from forex_prediction.drawdown import Curve, Drawdown, account_curve, max_drawdown, one_lot_curve
from forex_prediction.trade import Direction, trade_life
from forex_prediction.trading_calendar import H4_MS as H4
from forex_prediction.trading_calendar import M15_MS
from forex_prediction.windows import commission_pips

SPECS = [VolumeSpec(ms("2023-04-03 00:00:00"), 1, 10_000, 1)]
START = T - 60 * MIN
LAST = T + H4 + 5 * MIN
TAIL = [(LAST, *INSIDE)]  # dopo l'uscita nessuna posizione: la lacuna fino a LAST non è scoperta

# Long: ingresso a T + 1000 all'ask 108_000 (mid2 215_998). Tick a metà vita: bid 108_020 (+2,0 pip lordi) a T + 5 min,
# due tick nello stesso millisecondo a T + 10 min, tocco della soglia superiore 216_200 a T + 30 min (bid 108_100,
# +10,0 pip lordi) con un tick che non tocca nello stesso millisecondo.
LONG_ROWS = [
    (T - 1000, *INSIDE),
    (T + 1000, 107_998, 108_000),
    (T + 5 * MIN, 108_020, 108_022),
    (T + 10 * MIN, 108_020, 108_022),
    (T + 10 * MIN, 108_010, 108_012),
    *steady(T + 15 * MIN, T + 25 * MIN),
    (T + 30 * MIN, 108_050, 108_052),
    (T + 30 * MIN, 108_100, 108_102),
    *TAIL,
]
# Short: ingresso a T + 1000 al bid 107_998 (mid2 215_998); a T + 5 min ask 107_982 (+1,6 pip lordi); tocco della
# soglia inferiore 215_800 a T + 30 min.
SHORT_ROWS = [
    (T - 1000, *INSIDE),
    (T + 1000, 107_998, 108_000),
    (T + 5 * MIN, 107_980, 107_982),
    *steady(T + 10 * MIN, T + 25 * MIN),
    (T + 30 * MIN, 107_898, 107_900),
    *TAIL,
]


def life_of(rows, direction=Direction.LONG, rollovers=NO_ROLLOVER):
    ticks = quotes(rows)
    return ticks, trade_life(ticks, T, MID2, D, direction, rollovers)


def test_one_lot_curve_starts_at_zero_and_ends_at_the_realized_net():
    ticks, long_trade = life_of(LONG_ROWS)
    curve = one_lot_curve(ticks, [long_trade], START, LAST)
    assert (curve.utc_ms[0], curve.value[0]) == (START, 0.0)
    assert curve.value[curve.utc_ms == long_trade.exit_ms].tolist() == [long_trade.net_pips]
    assert curve.value[-1] == long_trade.net_pips and curve.utc_ms[-1] == LAST
    assert curve.uncovered == []


def test_open_long_is_valued_at_bid_minus_both_commissions():
    ticks, long_trade = life_of(LONG_ROWS)
    curve = one_lot_curve(ticks, [long_trade], START, LAST)
    # tick a metà vita: bid 108_020, ingresso ask 108_000 → +2,0 pip lordi, commissioni al mid d'ingresso e del tick
    (k,) = np.flatnonzero(curve.utc_ms == T + 5 * MIN)
    assert curve.value[k] == pytest.approx(2.0 - commission_pips(215_998) - commission_pips(216_042), abs=1e-12)
    # tick d'ingresso: bid 107_998 contro ask 108_000 → −0,2 pip lordi
    assert curve.value[1] == pytest.approx(-0.2 - 2 * commission_pips(215_998), abs=1e-12)


def test_open_short_is_valued_at_ask():
    ticks, short_trade = life_of(SHORT_ROWS, Direction.SHORT)
    curve = one_lot_curve(ticks, [short_trade], START, LAST)
    # ingresso al bid 107_998, ask del tick 107_982 → +1,6 pip lordi
    (k,) = np.flatnonzero(curve.utc_ms == T + 5 * MIN)
    assert curve.value[k] == pytest.approx(1.6 - commission_pips(215_998) - commission_pips(215_962), abs=1e-12)


def test_two_ticks_in_the_same_ms_are_two_points_and_the_exit_ms_is_one():
    ticks, long_trade = life_of(LONG_ROWS)
    curve = one_lot_curve(ticks, [long_trade], START, LAST)
    # punti: inizio, ingresso, T + 5 min, due a T + 10 min, T + 15/20/25 min, uscita, ultimo tick
    assert curve.utc_ms.tolist() == [
        START,
        T + 1000,
        T + 5 * MIN,
        T + 10 * MIN,
        T + 10 * MIN,
        T + 15 * MIN,
        T + 20 * MIN,
        T + 25 * MIN,
        T + 30 * MIN,
        LAST,
    ]
    # i due tick di T + 10 min: bid 108_020 (+2,0 pip) e 108_010 (+1,0 pip)
    assert curve.value[3] - curve.value[4] == pytest.approx(1.0 - commission_pips(216_042) + commission_pips(216_022))


def test_account_curve_converts_at_the_tick_mid_and_ends_at_net_eur():
    ticks, life = life_of(LONG_ROWS)
    _, account_trade = account_decision(ticks, life, MID2, D, SPECS, 1000.0)
    curve = account_curve(ticks, [account_trade], START, LAST)
    assert curve.value[0] == 1000.0
    assert curve.value[-1] == pytest.approx(1000.0 + account_trade.net_eur, abs=1e-9)
    assert curve.value[curve.utc_ms == life.exit_ms].tolist() == [1000.0 + account_trade.net_eur]
    # T + 5 min: +20 punti × volume / 100 diviso per il mid del tick 1,08021, meno apertura e chiusura in euro
    volume = account_trade.volume_c
    expected = 1000.0 + 20 * volume / 100 / (216_042 / 200_000) - 2 * commission_cents(volume) / 100
    (k,) = np.flatnonzero(curve.utc_ms == T + 5 * MIN)
    assert curve.value[k] == pytest.approx(expected, abs=1e-12)


def test_unknown_result_is_an_uncovered_stretch_and_leaves_the_balance():
    # un rollover a T + 12 min fra ingresso e uscita: netto sconosciuto, nessun punto della posizione
    ticks, life = life_of(LONG_ROWS, rollovers=np.array([T + 12 * MIN], dtype=np.int64))
    _, account_trade = account_decision(ticks, life, MID2, D, SPECS, 1000.0)
    one_lot = one_lot_curve(ticks, [life], START, LAST)
    account = account_curve(ticks, [account_trade], START, LAST)
    stretch = [(T + 1000, life.busy_until_ms)]
    assert (one_lot.utc_ms.tolist(), one_lot.value.tolist(), one_lot.uncovered) == ([START, LAST], [0.0, 0.0], stretch)
    assert (account.utc_ms.tolist(), account.value.tolist(), account.uncovered) == (
        [START, LAST],
        [1000.0, 1000.0],
        stretch,
    )


def test_gap_over_15_minutes_inside_a_position_is_uncovered():
    # con un esito noto la regola dell'esito esclude le lacune fra ingresso e uscita: la vita si calcola sui tick
    # completi e la curva su tick diradati. Senza T + 15 e T + 20 min: da T + 10 a T + 25 min, 15 minuti esatti,
    # coperto; senza anche T + 25 min: da T + 10 a T + 30 min, 20 minuti, scoperto.
    ticks, life = life_of(LONG_ROWS)
    exact = quotes([r for r in LONG_ROWS if r[0] not in (T + 15 * MIN, T + 20 * MIN)])
    over = quotes([r for r in LONG_ROWS if r[0] not in (T + 15 * MIN, T + 20 * MIN, T + 25 * MIN)])
    assert (T + 25 * MIN) - (T + 10 * MIN) == M15_MS
    assert one_lot_curve(exact, [life], START, LAST).uncovered == []
    assert one_lot_curve(over, [life], START, LAST).uncovered == [(T + 10 * MIN, T + 30 * MIN)]


def test_max_drawdown_and_recovery_at_equality():
    # valori sintetici 0, 5, 2, 5, 1, 6: picco al primo 5 (t1), calo massimo 4 a t4, recupero a t5 (6 >= 5)
    t = np.arange(6, dtype=np.int64) * 1000
    d = max_drawdown(Curve(t, np.array([0, 5, 2, 5, 1, 6.0]), []))
    assert (d.depth, d.peak_ms, d.trough_ms, d.recovery_ms, d.recovery_time_ms) == (4.0, t[1], t[4], t[5], t[5] - t[1])
    assert (d.still_open, d.recovery_uncertain) == (False, False)
    # valori sintetici 0, 5, 1, 5: il ritorno esattamente al picco (5 >= 5) è un recupero
    d = max_drawdown(Curve(t[:4], np.array([0, 5, 1, 5.0]), []))
    assert (d.recovery_ms, d.still_open) == (t[3], False)


def test_equal_depths_take_the_first_drawdown():
    # valori sintetici 0, 5, 1, 5, 1, 6: due cali di 4, vale il primo (minimo a t2, recupero a t3)
    t = np.arange(6, dtype=np.int64) * 1000
    d = max_drawdown(Curve(t, np.array([0, 5, 1, 5, 1, 6.0]), []))
    assert (d.depth, d.peak_ms, d.trough_ms, d.recovery_ms) == (4.0, t[1], t[2], t[3])


def test_drawdown_still_open_runs_to_the_last_point():
    # valori sintetici 0, 5, 1, 3: nessun ritorno a 5, tempo dal picco t1 all'ultimo punto t3
    t = np.arange(4, dtype=np.int64) * 1000
    d = max_drawdown(Curve(t, np.array([0, 5, 1, 3.0]), []))
    assert d == Drawdown(4.0, t[1], t[2], -1, True, t[3] - t[1], False)


def test_percent_and_euro_maxima_can_differ():
    # valori sintetici 100, 50, 1000, 600: in euro 400 da t2 a t3, in percentuale 50 % da t0 a t1
    t = np.arange(4, dtype=np.int64) * 1000
    curve = Curve(t, np.array([100.0, 50.0, 1000.0, 600.0]), [])
    assert (max_drawdown(curve).depth, max_drawdown(curve).peak_ms) == (400.0, t[2])
    assert (max_drawdown(curve, percent=True).depth, max_drawdown(curve, percent=True).peak_ms) == (50.0, t[0])


def test_recovery_right_after_an_uncovered_stretch_is_uncertain():
    # valori sintetici 0, 5, 1, 2, 6: recupero a t4
    t = np.arange(5, dtype=np.int64) * 1000
    values = np.array([0, 5, 1, 2, 6.0])
    assert max_drawdown(Curve(t, values, [(t[3], t[4])])).recovery_uncertain  # recupero sul primo punto dopo
    assert max_drawdown(Curve(t, values, [(t[2] + 1, t[3] - 1)])).recovery_uncertain  # tratto fra minimo e recupero
    assert not max_drawdown(Curve(t, values, [(t[0], t[1])])).recovery_uncertain  # tratto prima del minimo


def test_flat_curve_has_no_drawdown():
    t = np.arange(3, dtype=np.int64) * 1000
    assert max_drawdown(Curve(t, np.array([1000.0, 1000.0, 1000.0]), [])) == Drawdown(0.0, -1, -1, -1, False, 0, False)
    assert max_drawdown(Curve(t, np.array([0.0, 1.0, 2.0]), [])) == Drawdown(0.0, -1, -1, -1, False, 0, False)


def test_exit_on_the_last_tick_is_the_last_point():
    # senza la coda il tocco a T + 30 min è l'ultimo tick: un solo punto finale, con il netto realizzato
    rows = LONG_ROWS[:-1]
    ticks, life = life_of(rows)
    curve = one_lot_curve(ticks, [life], START, T + 30 * MIN)
    assert (curve.utc_ms[-2:].tolist(), curve.value[-1]) == ([T + 25 * MIN, T + 30 * MIN], life.net_pips)


def test_a_trade_not_entered_adds_no_point():
    # la prima quotazione è già sulla soglia: ingresso scaduto, vita senza ingresso (pip netti 0,0, istanti -1)
    expired = trade_life(first_quote_on_threshold_path(), T, MID2, D, Direction.LONG, NO_ROLLOVER)
    ticks, life = life_of(LONG_ROWS)
    assert not expired.executed
    with_expired = one_lot_curve(ticks, [expired, life], START, LAST)
    alone = one_lot_curve(ticks, [life], START, LAST)
    assert (with_expired.utc_ms.tolist(), with_expired.value.tolist()) == (alone.utc_ms.tolist(), alone.value.tolist())
