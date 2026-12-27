import dataclasses
from datetime import date

import numpy as np
import pytest
from synth import ms

from forex_prediction.candidates import (
    Candidates,
    DailyTrend,
    Reason,
    bars_ending_in_gap,
    build_candidates,
    daily_trend_status,
    h4_close_observable,
    m15_input_loss,
    primary_reason_counts,
)
from forex_prediction.candles import build_candles
from forex_prediction.dataset import BrokerBars, Ticks
from forex_prediction.trading_calendar import (
    CalendarClass,
    CalendarException,
    Session,
    ordinary_sessions,
)
from forex_prediction.windows import WindowRule, build_window_table

H4 = 14_400_000
DEV_END = ms("2025-08-01 00:00:00")
EDGES = [
    ms(d)
    for d in (
        "2024-08-01 00:00:00",
        "2024-11-01 00:00:00",
        "2025-02-01 00:00:00",
        "2025-05-01 00:00:00",
        "2025-08-01 00:00:00",
    )
]


def ticks_of(times):
    a = np.array(times, dtype=np.int64)
    return Ticks(
        utc_ms=a,
        bid=np.full(len(a), 100, np.int32),
        ask=np.full(len(a), 110, np.int32),
        seq=np.arange(len(a), dtype=np.int64),
    )


# ---- sintetici ----------------------------------------------------------------------------


def test_h4_close_observable_tail_rule():
    day = ms("2024-05-14 00:00:00")
    h = 3_600_000
    # candela 0 (00-04): ultimo tick 10 minuti prima della fine
    # candela 1 (04-08): un solo tick all'inizio, poi silenzio
    # candela 2 (08-12): nessun tick
    # candela 3 (12-16): ultimo tick alle 13:00
    times = [day + 1000, day + 4 * h - 600_000, day + 4 * h + 1000, day + 12 * h + 1000, day + 13 * h]
    c = build_candles(ticks_of(times), H4)
    always_open = [Session(day - 3 * h, day + 24 * h)]
    closes_after_13 = [Session(day - 3 * h, day + 13 * h + 30_000)]  # la sessione chiude 30 s dopo l'ultimo tick
    assert h4_close_observable(c, always_open).tolist() == [True, False, False, False]  # buchi non programmati
    assert h4_close_observable(c, closes_after_13).tolist() == [
        True,
        False,
        False,
        True,
    ]  # coda in chiusura programmata


def test_bar_ending_inside_a_gap_has_stale_close():
    """Il segnale emesso quando i tick si sono fermati (e non ripartono per ore) cade dentro la lacuna.

    Riga 398: «Il 13 maggio 2024 l'unico candidato precedente alla lacuna».
    """
    t0 = ms("2024-05-13 21:30:00")
    m = 60_000
    # barra 21:30: ultimo tick alle 21:42, il successivo 10 ore dopo (lacuna)
    # barra 21:45..: vuote. barra 08:00 (+10h30): riprende
    c = build_candles(ticks_of([t0 + 1000, t0 + 12 * m, t0 + 630 * m + 1000, t0 + 631 * m]), 900_000)
    flags = bars_ending_in_gap(ticks_of([t0 + 1000, t0 + 12 * m, t0 + 630 * m + 1000, t0 + 631 * m]), c)
    assert flags[0] and not flags[-1]  # la prima barra termina nella lacuna, l'ultima no
    # una pausa breve (5 minuti) non e' una lacuna
    short = ticks_of([t0 + 1000, t0 + 5 * m, t0 + 18 * m])
    assert not bars_ending_in_gap(short, build_candles(short, 900_000)).any()


def _daily_case(early_close_days, exception_kind=None):
    """Cinque giorni D0..D4 sempre aperti. Nei giorni in `early_close_days` l'ultimo tick e' alle 19:55."""
    d0 = ms("2024-05-13 00:00:00")
    day, h = 86_400_000, 3_600_000
    times = []
    for k in range(5):
        times += [d0 + k * day + 1000, d0 + k * day + (19 * h + 55 * 60_000 if k in early_close_days else day - 1000)]
    d1 = build_candles(ticks_of(times), day)
    sessions = [Session(d0 - 3 * h, d0 + 6 * day)]
    exceptions = (
        [
            CalendarException(d0 + k * day + 19 * h + 55 * 60_000, d0 + (k + 1) * day, exception_kind, "x")
            for k in early_close_days
        ]
        if exception_kind is not None
        else []
    )
    return daily_trend_status(d1, sessions, exceptions)


def test_daily_trend_documented_early_close_keeps_the_close():
    assert _daily_case([2], CalendarClass.DOCUMENTED).tolist()[2:] == [DailyTrend.FRESH] * 3


def test_daily_trend_undocumented_early_close_retains_then_recovers():
    # D2 senza chiusura osservabile: D3 e D4 usano due chiusure di cui una manca -> conservato per lacuna
    assert _daily_case([2], CalendarClass.UNVERIFIABLE).tolist()[2:] == [
        DailyTrend.FRESH,
        DailyTrend.RETAINED_GAP,
        DailyTrend.RETAINED_GAP,
    ]


def test_daily_trend_second_distinct_missing_close_suspends():
    got = _daily_case([1, 3], CalendarClass.UNVERIFIABLE).tolist()[2:]
    assert got == [DailyTrend.RETAINED_GAP, DailyTrend.RETAINED_GAP, DailyTrend.SUSPENDED]


def test_unresolved_ambiguous_close_is_an_m15_loss():
    """Revisione: la chiusura ancora ambigua del segnale o della candela precedente non puo' fissare mid e soglie."""
    from dataclasses import replace

    from forex_prediction.candles import BarStatus

    t0 = ms("2024-05-14 09:00:00")
    ticks = ticks_of([t0 + k * 900_000 + 1000 for k in range(6)])
    c = build_candles(ticks, 900_000)
    status = np.full(len(c.start_ms), BarStatus.OK, dtype=np.uint8)
    sig = np.array([t0 + 3 * 900_000], dtype=np.int64)  # chiude la candela 2, la precedente e' la 1
    assert not m15_input_loss(ticks, c, status, sig).any()
    for k in (1, 2):
        ambiguous = np.zeros(len(c.start_ms), dtype=bool)
        ambiguous[k] = True
        assert m15_input_loss(ticks, replace(c, close_ambiguous=ambiguous), status, sig).all()


def test_build_candidates_uses_the_given_daily_candles():
    """Mondo sintetico (tick ogni 5 minuti, valori inventati): `d1` esplicito uguale a quello interno."""
    from forex_prediction.candles import M15_MS

    start, end = ms("2024-05-12 21:00:00"), ms("2024-05-16 21:00:00")
    times = np.arange(start, end, 300_000, dtype=np.int64)
    bid = (100_000 + (np.arange(len(times)) % 7) * 3).astype(np.int32)
    ticks = Ticks(utc_ms=times, bid=bid, ask=bid + 20, seq=np.arange(len(times), dtype=np.int64))
    c15, h4, d1 = build_candles(ticks, M15_MS), build_candles(ticks, H4), build_candles(ticks, 86_400_000)
    broker = BrokerBars(
        start_ms=c15.start_ms, open=c15.open_bid, high=c15.high_bid, low=c15.low_bid, close=c15.close_bid
    )
    sessions = ordinary_sessions(date(2024, 5, 13), date(2024, 5, 16))
    dev_end = ms("2024-05-16 12:00:00")
    table = build_window_table(ticks, c15, broker, sessions, [], dev_end, WindowRule())
    args = (ticks, c15, h4, broker, sessions, [], set(), table, ms("2024-05-14 00:00:00"), dev_end)
    default = build_candidates(*args)
    given = build_candidates(*args, d1=d1)
    assert len(default.signal_ms) > 0
    assert default.daily is not None
    for field in dataclasses.fields(Candidates):
        a, b = getattr(default, field.name), getattr(given, field.name)
        if field.name == "thresholds":
            for sub in dataclasses.fields(a):
                assert np.array_equal(getattr(a, sub.name), getattr(b, sub.name), equal_nan=True), sub.name
        else:
            assert np.array_equal(a, b), field.name


def test_precedence_counts_each_candidate_once():
    reasons = np.array(
        [
            0,
            Reason.CALENDAR,
            Reason.CALENDAR | Reason.TREND_H4,
            Reason.TREND_H4 | Reason.PRICES_M15,
            Reason.PRICES_M15,
            Reason.THRESHOLD,
        ],
        dtype=np.uint8,
    )
    t = np.array([ms("2024-08-01 00:00:00") + i for i in range(6)], dtype=np.int64)
    got = primary_reason_counts(Candidates(t, reasons, None), [ms("2024-08-01 00:00:00"), ms("2024-08-02 00:00:00")])
    assert got == {"grid": [6], "calendar": [2], "h4": [1], "m15": [1], "threshold": [1], "admitted": [1]}


# ---- archivio reale -----------------------------------------------------------------------


@pytest.mark.archive
def test_reconciliation_by_quarter(cands, expected):
    got = primary_reason_counts(cands, EDGES)
    r = expected["reconciliation"]
    assert got["grid"] == expected["grid"]["grid_quarters"]
    assert sum(got["grid"]) == r["candidates"]
    assert got["calendar"] == r["calendar"]
    assert got["h4"] == r["h4"]
    assert got["m15"] == r["m15"]
    assert got["threshold"] == [0, 0, 0, 0]
    assert got["admitted"] == r["admitted"]
    assert sum(got["admitted"]) == 20348 - 176 - 1324 - 4 == expected["brier"]["signals"]


@pytest.mark.archive
def test_pre_validation_grid(cands):
    assert int((cands.signal_ms < EDGES[0]).sum()) == 25516
    assert len(cands.signal_ms) == 45864


@pytest.mark.archive
def test_m15_input_losses_before_validation(cands):
    """48 candidati con perdita dei soli input M15 prima del 1 agosto 2024.

    Riga 348: «Prima della validazione, fino al 31 luglio 2024».

    28 aprile: 4, 13-14 maggio: 44.
    """
    m15_only = (cands.reasons & Reason.PRICES_M15 > 0) & (cands.reasons & Reason.CALENDAR == 0)
    assert int((m15_only & (cands.signal_ms < EDGES[0])).sum()) == 48


@pytest.mark.archive
def test_aug_5_2024_h4(cands, c15_resolved, dev_ticks):
    i = np.searchsorted(cands.signal_ms, ms("2024-08-05 03:45:00"))
    assert cands.signal_ms[i] == ms("2024-08-05 03:45:00") and cands.reasons[i] & Reason.TREND_H4
    j = i + 1
    assert cands.signal_ms[j] == ms("2024-08-05 04:00:00") and cands.reasons[j] == 0


@pytest.mark.archive
def test_14_may_2024_h4_first_candidate(cands):
    t = cands.signal_ms
    day = (t >= ms("2024-05-14 08:45:00")) & (t <= ms("2024-05-14 15:45:00"))
    assert int(day.sum()) == 29
    assert (cands.reasons[day] & Reason.TREND_H4 > 0).all()  # trend H4 indeterminato per tutti i 29
    i = np.searchsorted(t, ms("2024-05-14 16:00:00"))
    assert not cands.reasons[i] & Reason.TREND_H4  # alle 16:00 tornano due chiusure H4 a distanza di quattro ore


@pytest.mark.archive
def test_admitted_have_ok_thresholds(cands, expected):
    th = cands.thresholds
    in_val = (cands.signal_ms >= EDGES[0]) & (cands.signal_ms < EDGES[-1])
    admitted = in_val & (cands.reasons == 0)
    assert (th.status[admitted] == 0).all()
    mins = [
        int(th.n_expected[admitted & (cands.signal_ms >= a) & (cands.signal_ms < b)].min())
        for a, b in zip(EDGES[:-1], EDGES[1:])
    ]
    assert mins == [1564, 1390, 1560, 1560]
    assert float(th.coverage[admitted].min()) > 0.997


@pytest.mark.archive
def test_daily_trend_retention_counts(cands, expected):
    """Segnali ammessi con trend giornaliero conservato.

    Riga 424: «Trend giornaliero conservato dopo la pausa programmata».

    806 per trimestre dopo la pausa programmata, 124 per lacuna.
    """
    admitted = cands.reasons == 0
    quarter = lambda mask: [
        int((mask & (cands.signal_ms >= a) & (cands.signal_ms < b)).sum()) for a, b in zip(EDGES[:-1], EDGES[1:])
    ]
    assert quarter(admitted & (cands.daily == DailyTrend.RETAINED_SCHEDULED)) == expected["daily_retained"]["scheduled"]
    assert quarter(admitted & (cands.daily == DailyTrend.RETAINED_GAP)) == expected["daily_retained"]["gap"]
    assert quarter(admitted & (cands.daily == DailyTrend.SUSPENDED)) == [0, 0, 0, 0]
