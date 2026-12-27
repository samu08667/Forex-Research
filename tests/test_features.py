from datetime import date
from pathlib import Path

import numpy as np
import pytest
from synth import ms

from forex_prediction.brier import QUARTER_STARTS_UTC
from forex_prediction.candidates import DailyTrend, Reason, daily_trend_status
from forex_prediction.candles import build_candles
from forex_prediction.dataset import Ticks
from forex_prediction.features import (
    BASE_COLUMNS,
    TREND_COLUMNS,
    FeatureTable,
    build_features,
    constant_session_indicators,
    daily_trend_values,
    h4_trend_pips,
)
from forex_prediction.outcomes import Outcome
from forex_prediction.sessions import load_session_closures, load_session_coverage
from forex_prediction.trading_calendar import Session, load_exceptions, ordinary_sessions

H4 = 14_400_000
DAY = 86_400_000


def ticks_of(rows):
    """rows: (istante UTC ms, prezzo in punti) con bid = ask, quindi mid2 = 2 × prezzo."""
    rows = sorted(rows)
    t = np.array([r[0] for r in rows], dtype=np.int64)
    p = np.array([r[1] for r in rows], dtype=np.int32)
    return Ticks(t, p, p.copy(), np.arange(len(t), dtype=np.int64))


# ---- senza archivio -----------------------------------------------------------------------


def _week():
    """Da lunedì 6 a martedì 14 maggio 2024, orario ordinario. Chiusure giornaliere in punti: lun 1000, mar 1100,
    mer 1200, gio 1500, ven 1300, dom 1400, lun 1600, mar 1700. Sabato senza tick."""
    closes = {
        "2024-05-06": 1000,
        "2024-05-07": 1100,
        "2024-05-08": 1200,
        "2024-05-09": 1500,
        "2024-05-10": 1300,
        "2024-05-13": 1600,
        "2024-05-14": 1700,
    }
    rows = []
    for d, p in closes.items():
        start = ms(d + " 00:00:00")
        last = ms(d + " 20:58:00") if d == "2024-05-10" else start + DAY - 1000  # venerdì chiude alle 20:59
        rows += [(start + 1000, p), (last, p)]
    rows += [(ms("2024-05-12 21:30:00"), 1400), (ms("2024-05-12 23:59:59"), 1400)]
    d1 = build_candles(ticks_of(rows), DAY)
    sessions = ordinary_sessions(date(2024, 5, 6), date(2024, 5, 15))
    return d1, sessions, daily_trend_status(d1, sessions, [])


def test_daily_value_carries_saturday_value_over_weekend():
    d1, sessions, status = _week()
    value, since = daily_trend_values(d1, status)
    k = {
        d: (ms(d + " 00:00:00") - int(d1.start_ms[0])) // DAY
        for d in ("2024-05-10", "2024-05-11", "2024-05-13", "2024-05-14")
    }
    # venerdì: chiusure di giovedì e mercoledì (1500 - 1200 punti = 30 pip)
    assert value[k["2024-05-10"]] == pytest.approx(30.0) and since[k["2024-05-10"]] == ms("2024-05-10 00:00:00")
    # sabato: chiusure di venerdì e giovedì (1300 - 1500 = -20 pip), calcolato alle 00:00 a mercato chiuso
    assert status[k["2024-05-11"]] == DailyTrend.FRESH
    assert value[k["2024-05-11"]] == pytest.approx(-20.0) and since[k["2024-05-11"]] == ms("2024-05-11 00:00:00")
    # lunedì: conservato il valore di sabato, che contiene il movimento del venerdì
    assert status[k["2024-05-13"]] == DailyTrend.RETAINED_SCHEDULED
    assert value[k["2024-05-13"]] == pytest.approx(-20.0) and since[k["2024-05-13"]] == ms("2024-05-11 00:00:00")
    # martedì: lunedì meno domenica (1600 - 1400 = 20 pip), il salto del fine settimana resta escluso
    assert status[k["2024-05-14"]] == DailyTrend.FRESH
    assert value[k["2024-05-14"]] == pytest.approx(20.0) and since[k["2024-05-14"]] == ms("2024-05-14 00:00:00")


def test_daily_value_nan_without_previous_valid():
    d0 = ms("2024-05-13 00:00:00")
    d1 = build_candles(ticks_of([(d0 + 1000, 1000), (d0 + DAY + 1000, 1000)]), DAY)
    status = np.array([DailyTrend.SUSPENDED, DailyTrend.RETAINED_SCHEDULED], dtype=np.uint8)
    value, since = daily_trend_values(d1, status)
    assert np.isnan(value).all() and since.tolist() == [-1, -1]


def test_h4_trend_nan_when_previous_close_unobservable():
    d0 = ms("2024-05-14 00:00:00")
    h = 3_600_000
    rows = [
        (d0 + 1000, 900),
        (d0 + 4 * h - 1000, 900),  # candela 00-04; 04-08 vuota
        (d0 + 8 * h + 1000, 1000),
        (d0 + 12 * h - 1000, 1000),
        (d0 + 12 * h + 1000, 1100),
        (d0 + 16 * h - 1000, 1100),
    ]
    h4 = build_candles(ticks_of(rows), H4)
    got = h4_trend_pips(h4, [Session(d0 - DAY, d0 + DAY)], np.array([d0 + 12 * h + 15 * 60_000, d0 + 16 * h]))
    assert np.isnan(got[0])  # chiusure delle 08:00 (mancante) e delle 12:00
    assert got[1] == pytest.approx(10.0)  # (2200 - 2000) / 20


def _table():
    n = 2
    return FeatureTable(
        signal_ms=np.array([1, 2], dtype=np.int64),
        m15_change_pips=np.array([1.0, -2.0]),
        m15_range_pips=np.array([3.0, 4.0]),
        distance_pips=np.array([15.0, 16.0]),
        sessions=np.array([[1, 0, 1, 0], [0, 1, 1, 1]], dtype=np.uint8),
        h4_trend_pips=np.array([5.0, 6.0]),
        daily_trend_pips=np.array([7.0, 8.0]),
        daily_state=np.zeros(n, dtype=np.uint8),
        daily_since_ms=np.zeros(n, dtype=np.int64),
    )


def test_base_and_trend_share_rows():
    t = _table()
    assert t.base().shape == (2, len(BASE_COLUMNS)) == (2, 7)
    assert t.trend().shape == (2, len(TREND_COLUMNS)) == (2, 9)
    assert TREND_COLUMNS[:7] == BASE_COLUMNS
    assert (t.trend()[:, :7] == t.base()).all()
    assert t.base()[1].tolist() == [-2.0, 4.0, 16.0, 0, 1, 1, 1]
    assert t.trend()[1, 7:].tolist() == [6.0, 8.0]
    assert t.expiry_ms.tolist() == [1 + H4, 2 + H4]


def test_trend_usable_excludes_rows_without_trend():
    t = _table()
    assert t.trend_usable().tolist() == [True, True]
    t.daily_trend_pips[0] = np.nan  # trend giornaliero sospeso
    assert t.trend_usable().tolist() == [False, True]
    t.h4_trend_pips[1] = np.nan
    assert t.trend_usable().tolist() == [False, False]


def test_constant_session_indicators():
    assert constant_session_indicators(np.array([[1, 0, 1, 0], [1, 1, 0, 0]], dtype=np.uint8)) == ["sydney", "newyork"]
    assert constant_session_indicators(np.empty((0, 4), dtype=np.uint8)) == []


# ---- archivio -----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def d1(dev_ticks):
    return build_candles(dev_ticks, DAY)


@pytest.mark.archive
def test_aug_5_2024_h4_trend(h4, sessions, expected):
    e = expected["examples"]["aug5"]
    got = h4_trend_pips(h4, sessions, np.array([ms(e["h4_missing_utc"]), ms(e["signal_utc"])]))
    assert np.isnan(got[0])
    assert got[1] == pytest.approx(e["h4_pips"], abs=1e-9)


@pytest.mark.archive
def test_apr_29_2024_h4_trend(h4, sessions, expected):
    e = expected["examples"]["apr29"]
    assert h4_trend_pips(h4, sessions, np.array([ms(e["signal_utc"])]))[0] == pytest.approx(e["h4_pips"], abs=1e-9)


@pytest.mark.archive
def test_may_14_2024_trends(h4, d1, sessions, expected):
    e = expected["examples"]["may14"]
    t = ms(e["signal_utc"])
    assert h4_trend_pips(h4, sessions, np.array([t]))[0] == pytest.approx(e["h4_pips"], abs=1e-9)
    exceptions = load_exceptions(Path("config/calendar_exceptions.csv"))
    status = daily_trend_status(d1, sessions, exceptions)
    value, since = daily_trend_values(d1, status)
    k = (t - int(d1.start_ms[0])) // DAY
    assert status[k] == DailyTrend.RETAINED_GAP
    assert value[k] == pytest.approx(e["daily_pips"], abs=1e-9)
    assert since[k] == ms(e["daily_since_utc"])


@pytest.fixture(scope="module")
def build(cands, c15_resolved, h4, d1, sessions):
    exceptions = load_exceptions(Path("config/calendar_exceptions.csv"))
    closures = load_session_closures(Path("config/session_holidays.csv"))
    coverage = load_session_coverage(Path("config/session_holidays_coverage.csv"))
    return lambda select: build_features(cands, select, c15_resolved, h4, d1, sessions, exceptions, closures, coverage)


@pytest.fixture(scope="module")
def features(build, cands):
    return build(cands.reasons == 0)


def _in_validation(t):
    return (t >= QUARTER_STARTS_UTC[0]) & (t < QUARTER_STARTS_UTC[-1])


@pytest.mark.archive
def test_features_complete_on_admitted(features, expected):
    assert not np.isnan(features.base()).any()
    val = _in_validation(features.signal_ms)
    assert int(val.sum()) == expected["brier"]["signals"]
    assert not np.isnan(features.trend()[val]).any()  # nessun trend giornaliero sospeso nei trimestri


@pytest.mark.archive
def test_trend_version_drops_only_suspended_training_examples(features, expected):
    """ADR 0002: la versione con trend esclude dall'addestramento solo i segnali con trend giornaliero sospeso."""
    e = expected["trend_suspended"]
    dropped = ~features.trend_usable()
    assert (dropped == (features.daily_state == DailyTrend.SUSPENDED)).all()
    assert int(dropped.sum()) == e["signals"]
    days = sorted({str(np.datetime64(int(t), "ms"))[:10] for t in features.signal_ms[dropped]})
    assert days == e["days"]
    assert int(features.signal_ms[dropped].max()) < QUARTER_STARTS_UTC[0]  # tutti nei quattro addestramenti
    assert not (dropped & _in_validation(features.signal_ms)).any()


@pytest.mark.archive
def test_apr_28_and_may_14_m15_features(build, cands, expected):
    e28, e14 = expected["examples"]["apr29"], expected["examples"]["may14"]
    t = [ms(e28["m15_signal_utc"]), ms(e14["signal_utc"])]
    f = build(np.isin(cands.signal_ms, t))
    assert f.signal_ms.tolist() == t
    assert f.m15_change_pips[0] == pytest.approx(e28["m15_change_pips"], abs=1e-9)  # chiusura delle 23:15 conservata
    assert f.m15_change_pips[1] == pytest.approx(e14["m15_change_pips"], abs=1e-9)
    assert f.m15_range_pips[1] == pytest.approx(e14["m15_range_pips"], abs=1e-9)
    assert f.daily_trend_pips[1] == pytest.approx(e14["daily_pips"], abs=1e-9)
    skipped = np.searchsorted(cands.signal_ms, ms(e28["skipped_utc"]))
    assert cands.reasons[skipped] & Reason.PRICES_M15


@pytest.mark.archive
def test_aug_5_expiry(features, expected):
    e = expected["examples"]["aug5"]
    i = int(np.searchsorted(features.signal_ms, ms(e["signal_utc"])))
    assert features.signal_ms[i] == ms(e["signal_utc"])
    assert features.expiry_ms[i] == ms(e["expiry_utc"])
    assert features.h4_trend_pips[i] == pytest.approx(e["h4_pips"], abs=1e-9)


@pytest.mark.archive
def test_no_constant_session_indicator(features, outcomes):
    assert (outcomes.signal_ms == features.signal_ms).all()  # stessi istanti, stesso ordine
    observable = outcomes.outcome != Outcome.INDETERMINATE
    for a, b in zip(QUARTER_STARTS_UTC[:-1], QUARTER_STARTS_UTC[1:]):
        training = observable & (outcomes.known_ms < a)
        quarter = (features.signal_ms >= a) & (features.signal_ms < b)
        assert constant_session_indicators(features.sessions[training]) == []
        assert constant_session_indicators(features.sessions[quarter]) == []
