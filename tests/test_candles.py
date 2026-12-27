import dataclasses

import numpy as np
import pytest
from synth import ms
from tick_rows import ticks_of

from forex_prediction.candles import (
    BarStatus,
    build_candles,
    classify_bars,
    extend_candles,
    resolve_ambiguous_closes,
)

M15 = 900_000


def mid2(price: float) -> int:
    """Prezzo mid -> due volte il mid in punti (intero)."""
    return round(price * 2e5)


# ---- sintetici ----------------------------------------------------------------------------


# Tick sintetici (valori inventati): i test di `extend_candles` non dipendono dall'archivio.
def test_candles_extend_through_the_signal_bucket():
    midnight = ms("2024-05-15 00:00:00")
    day = 86_400_000
    c = build_candles(ticks_of([(midnight - 10 * 60_000, 100, 110), (midnight - 1, 102, 112)]), day)
    assert c.start_ms.tolist() == [midnight - day]
    got = extend_candles(c, midnight)
    assert got.start_ms.tolist() == [midnight - day, midnight]
    assert got.n_ticks.tolist() == [2, 0]
    assert got.close_mid2.tolist() == [214, -1]
    assert got.high_mid2.tolist() == [214, -1]
    assert got.low_mid2.tolist() == [210, -1]
    assert got.last_tick_ms.tolist() == [midnight - 1, -1]
    assert got.close_ambiguous.tolist() == [False, False]
    assert got.open_bid.tolist() == [100, -1]
    assert got.close_bid.tolist() == [102, -1]
    assert got.width_ms == day
    assert got.index(midnight) == 1


def test_extend_candles_adds_every_missing_bucket_up_to_the_one_containing_the_instant():
    t0 = ms("2024-05-14 09:00:00")
    c = build_candles(ticks_of([(t0, 100, 110)]), M15)
    got = extend_candles(c, t0 + 3 * M15 + 5)  # istante a meta' della quarta candela vuota
    assert got.start_ms.tolist() == [t0 + k * M15 for k in range(4)]
    assert got.n_ticks.tolist() == [1, 0, 0, 0]
    assert got.close_mid2.tolist() == [210, -1, -1, -1]


def test_extend_candles_keeps_existing_candles():
    t0 = ms("2024-05-14 09:00:00")
    c = build_candles(ticks_of([(t0, 100, 110), (t0 + M15 + 1, 101, 111)]), M15)
    got = extend_candles(c, t0 + M15 + 7)  # gia' coperto
    assert got.width_ms == c.width_ms
    for field in dataclasses.fields(c):
        assert np.array_equal(getattr(got, field.name), getattr(c, field.name)), field.name


def test_tick_on_boundary_belongs_to_next_candle():
    t0 = ms("2024-05-14 09:15:00")
    c = build_candles(ticks_of([(t0 - 1, 100, 110), (t0, 102, 112)]), M15)
    assert c.start_ms.tolist() == [ms("2024-05-14 09:00:00"), t0]
    assert c.n_ticks.tolist() == [1, 1]
    assert c.close_mid2.tolist() == [210, 214]


def test_empty_candles_are_kept_with_no_close():
    c = build_candles(ticks_of([(ms("2024-05-14 09:00:00"), 100, 110), (ms("2024-05-14 09:45:00"), 100, 110)]), M15)
    assert c.n_ticks.tolist() == [1, 0, 0, 1]
    assert c.close_mid2.tolist() == [210, -1, -1, 210]
    assert c.last_tick_ms[1] == -1


def test_ohlc_and_extremes_use_mid_and_bid():
    t = ms("2024-05-14 09:00:00")
    c = build_candles(ticks_of([(t, 100, 110), (t + 1000, 120, 130), (t + 2000, 90, 100), (t + 3000, 105, 115)]), M15)
    assert (c.high_mid2[0], c.low_mid2[0], c.close_mid2[0]) == (250, 190, 220)
    assert (c.open_bid[0], c.high_bid[0], c.low_bid[0], c.close_bid[0]) == (100, 120, 90, 105)


def test_close_ambiguous_only_when_last_ms_has_different_mids():
    t = ms("2024-05-14 09:14:00")
    same = build_candles(ticks_of([(t, 100, 110), (t, 100, 110)]), M15)
    diff = build_candles(ticks_of([(t, 100, 110), (t, 100, 111)]), M15)
    earlier_diff = build_candles(ticks_of([(t - 5, 100, 110), (t - 5, 100, 111), (t, 100, 110)]), M15)
    assert not same.close_ambiguous[0] and diff.close_ambiguous[0] and not earlier_diff.close_ambiguous[0]


def test_index_of_candle():
    t = ms("2024-05-14 09:00:00")
    c = build_candles(ticks_of([(t, 100, 110), (t + M15 * 3, 100, 110)]), M15)
    assert c.index(t + M15 * 2) == 2 and c.index(t - M15) == -1 and c.index(t + M15 * 4) == -1


def test_bar_status_synthetic():
    t = ms("2024-05-14 09:00:00")
    c = build_candles(
        ticks_of(
            [
                (t, 100, 110),
                (t + 1, 100, 110),
                (t + M15 * 2, 100, 110),
                (t + M15 * 3, 100, 110),
                (t + M15 * 4 + 1, 100, 110),
            ]
        ),
        M15,
    )
    from forex_prediction.dataset import BrokerBars

    arr = lambda v: np.array(v, dtype=np.int32)
    broker = BrokerBars(
        start_ms=np.array([t, t + M15, t + M15 * 3], dtype=np.int64),
        open=arr([100, 100, 100]),
        high=arr([100, 100, 999]),
        low=arr([100, 100, 100]),
        close=arr([100, 100, 100]),
    )
    # candele: 0 ok, 1 solo broker, 2 solo tick, 3 discordante (high), 4 solo tick (senza barra del broker)
    assert classify_bars(c, broker).tolist() == [
        BarStatus.OK,
        BarStatus.BROKER_ONLY,
        BarStatus.TICKS_ONLY,
        BarStatus.DISCORDANT,
        BarStatus.TICKS_ONLY,
    ]


def test_bar_status_discordant_means_extremes_only():
    """Riga 330: «almeno un estremo bid discordante» = massimo o minimo. Apertura e chiusura non contano."""
    t = ms("2024-05-14 09:00:00")
    c = build_candles(ticks_of([(t, 100, 110), (t + 1, 120, 130), (t + 2, 105, 115)]), M15)  # O=100 H=120 L=100 C=105
    from forex_prediction.dataset import BrokerBars

    one = lambda v: np.array([v], dtype=np.int32)
    base = dict(start_ms=np.array([t], dtype=np.int64), open=one(100), high=one(120), low=one(100), close=one(105))
    assert classify_bars(c, BrokerBars(**{**base, "open": one(101), "close": one(104)})).tolist() == [BarStatus.OK]
    assert classify_bars(c, BrokerBars(**{**base, "high": one(121)})).tolist() == [BarStatus.DISCORDANT]
    assert classify_bars(c, BrokerBars(**{**base, "low": one(99)})).tolist() == [BarStatus.DISCORDANT]


# ---- archivio reale -----------------------------------------------------------------------


@pytest.fixture(scope="session")
def c15(dev_ticks):
    return build_candles(dev_ticks, M15)


@pytest.mark.archive
def test_h4_trend_5_aug_2024(h4):
    a = h4.close_mid2[h4.index(ms("2024-08-04 20:00:00"))]  # chiusura delle 00:00 UTC del 5 agosto
    b = h4.close_mid2[h4.index(ms("2024-08-05 00:00:00"))]  # chiusura delle 04:00
    assert (b - a) / 20 == pytest.approx(20.10)


@pytest.mark.archive
def test_14_may_2024_candles(h4, c15):
    a = h4.close_mid2[h4.index(ms("2024-05-14 08:00:00"))]  # chiusura 12:00
    b = h4.close_mid2[h4.index(ms("2024-05-14 12:00:00"))]  # chiusura 16:00
    assert (b - a) / 20 == pytest.approx(25.80)
    i = c15.index(ms("2024-05-14 15:45:00"))
    assert (c15.close_mid2[i] - c15.close_mid2[i - 1]) / 20 == pytest.approx(0.60)
    assert (c15.high_mid2[i] - c15.low_mid2[i]) / 20 == pytest.approx(6.45)
    a = c15.close_mid2[c15.index(ms("2024-05-14 08:00:00"))]  # chiusura 08:15
    b = c15.close_mid2[c15.index(ms("2024-05-14 08:15:00"))]  # chiusura 08:30
    assert (b - a) / 20 == pytest.approx(0.50)


@pytest.mark.archive
def test_28_apr_2024_reopen(c15):
    a = c15.close_mid2[c15.index(ms("2024-04-28 23:00:00"))]
    b = c15.close_mid2[c15.index(ms("2024-04-28 23:15:00"))]
    assert (b - a) / 20 == pytest.approx(1.40)


@pytest.mark.archive
def test_bar_status_counts_dev(c15, dataset, expected):
    broker = dataset.broker_m15()
    status = classify_bars(c15, broker)
    dev = c15.start_ms < ms("2025-08-01 00:00:00")
    counts = {s: int(((status == s) & dev).sum()) for s in BarStatus}
    assert counts[BarStatus.BROKER_ONLY] == expected["bars"]["broker_only"]
    assert counts[BarStatus.TICKS_ONLY] == expected["bars"]["ticks_only"]
    assert counts[BarStatus.DISCORDANT] == expected["bars"]["discordant"]


@pytest.mark.archive
def test_single_ambiguous_close_resolved(c15, dev_ticks, dataset):
    assert int(c15.close_ambiguous.sum()) == 1
    fixed = resolve_ambiguous_closes(dev_ticks, c15, dataset.broker_m15())
    assert not fixed.close_ambiguous.any()
    i = fixed.index(ms("2024-04-08 14:15:00"))  # la candela che chiude alle 14:30
    assert c15.close_ambiguous[i]
