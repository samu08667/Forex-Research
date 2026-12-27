import numpy as np
import pytest
from synth import ms
from tick_rows import ticks_of

from forex_prediction import windows
from forex_prediction.candles import bars_match_broker, build_candles, close_matches_broker
from forex_prediction.dataset import BrokerBars
from forex_prediction.trading_calendar import load_exceptions
from forex_prediction.windows import (
    WindowRule,
    WindowTable,
    build_window_table,
    compute_thresholds,
    estimated_cost_pips,
    window_max_excursions,
    window_price_flags,
)

M15, H4 = 900_000, 14_400_000
TICK_ONLY = WindowRule(start_close_matches_broker=False, internal_bars_match_broker=False)


def test_cost_formula():
    # spread 6 punti = 0,6 pip. Commissione 5,20 EUR x 1,08 / 10 USD per pip = 0,5616 pip.
    assert estimated_cost_pips(6, 216_000) == pytest.approx(0.6 + 5.20 * 1.08 / 10)
    assert 2 * estimated_cost_pips(6, 216_000) == pytest.approx(2.3232)


def test_cost_pips_is_half_the_minimum_distance():
    # valori sintetici: nessuna finestra storica, ultima quotazione prima del segnale
    # bid 107_997, ask 108_003 (spread 6 punti)
    s = ms("2024-05-14 10:00:00")
    ticks = ticks_of([(s - 1000, 107_990, 107_994), (s - 1, 107_997, 108_003), (s, 100, 100)])
    empty = WindowTable(
        np.array([], dtype=np.int64), np.array([], dtype=np.uint8), np.array([], dtype=bool), np.array([])
    )
    th = compute_thresholds(empty, ticks, build_candles(ticks, M15), np.array([s]))
    assert th.cost_pips[0] == pytest.approx(estimated_cost_pips(6, 216_000))
    assert th.min_cost_pips[0] == 2 * th.cost_pips[0]


def test_excursion_includes_start_and_expiry_ticks_and_both_sides():
    s = ms("2024-05-14 09:00:00")
    rows = [
        (s - 1, 100, 100),  # strettamente prima dell'inizio: fuori
        (s, 100, 104),  # mid2 204, esattamente all'inizio: dentro
        (s + 1000, 90, 94),  # mid2 184: sotto mid0 di 16 -> 0,8 pip
        (s + H4, 105, 109),  # mid2 214 esattamente alla scadenza: dentro (+10 -> 0,5 pip)
        (s + H4 + 1, 300, 300),  # dopo la scadenza: fuori
    ]
    exc = window_max_excursions(ticks_of(rows), np.array([s]), np.array([200]))
    assert exc[0] == pytest.approx(0.8)  # |184 - 200| / 20; il rialzo di 14/20 = 0,7 e' minore


def test_excursion_is_nan_when_no_tick_in_window():
    s = ms("2024-05-14 09:00:00")
    exc = window_max_excursions(ticks_of([(s - 5, 100, 100), (s + H4 + 5, 100, 100)]), np.array([s]), np.array([200]))
    assert np.isnan(exc[0])


def _candles_with_empty(empty_index: int):
    """24 candele M15 da 09:00: tutte con un tick tranne `empty_index`."""
    t0 = ms("2024-05-14 09:00:00")
    rows = [(t0 + i * M15, 100, 110) for i in range(24) if i != empty_index]
    return t0, build_candles(ticks_of(rows), M15)


@pytest.mark.parametrize(
    "empty, usable",
    [
        (None, True),  # nessun buco
        (0, False),  # candela di mid0 (quella che chiude all'inizio) vuota
        (1, False),  # prima barra interna vuota
        (16, False),  # ultima barra interna vuota
        (17, False),  # la barra che inizia alla scadenza e' vuota (riga 344: «esattamente alla scadenza»)
        (18, True),  # una barra oltre la scadenza non conta
    ],
)
def test_window_price_flags_synthetic(empty, usable):
    t0, c = _candles_with_empty(-1 if empty is None else empty)
    start = t0 + M15  # mid0 = candela 0, barre interne 1..16, barra alla scadenza 17
    flags = window_price_flags(c, np.array([start]), TICK_ONLY)
    assert bool(flags[0]) is usable


def test_window_price_flags_out_of_range_is_unusable():
    t0, c = _candles_with_empty(-1)
    assert not window_price_flags(c, np.array([t0]), TICK_ONLY)[0]  # nessuna candela prima: niente mid0
    assert not window_price_flags(c, np.array([t0 + 20 * M15]), TICK_ONLY)[0]  # scadenza oltre l'ultima candela


def test_close_must_match_broker_when_rule_requires_it():
    t0, c = _candles_with_empty(-1)
    start = t0 + M15
    arr = lambda v: np.array(v, dtype=np.int32)
    broker = BrokerBars(
        start_ms=np.array([t0], dtype=np.int64), open=arr([100]), high=arr([100]), low=arr([100]), close=arr([101])
    )
    match = close_matches_broker(c, broker)
    assert match.tolist()[:2] == [False, False]  # candela 0: barra con chiusura diversa; candela 1: nessuna barra
    assert window_price_flags(c, np.array([start]), TICK_ONLY, match)[0]
    assert not window_price_flags(
        c, np.array([start]), WindowRule(start_close_matches_broker=True, internal_bars_match_broker=False), match
    )[0]


def test_internal_bars_must_match_all_four_quotes_when_rule_requires_it():
    """Confronto completo delle quattro quotazioni bid di ogni barra della finestra.

    Riga 326: «le quattro quotazioni riepilogative bid di ogni barra M15».
    """
    t0, c = _candles_with_empty(-1)  # ogni candela ha un solo tick: O=H=L=C=100
    start = t0 + M15
    n = 24
    starts = t0 + np.arange(n, dtype=np.int64) * M15
    ones = np.full(n, 100, dtype=np.int32)

    def broker(**override):
        cols = dict(open=ones.copy(), high=ones.copy(), low=ones.copy(), close=ones.copy())
        for k, (i, v) in override.items():
            cols[k][i] = v
        return BrokerBars(start_ms=starts, **cols)

    rule = WindowRule()  # regola adottata: tutto confrontato con il broker
    ok = broker()
    assert window_price_flags(c, np.array([start]), rule, close_matches_broker(c, ok), bars_match_broker(c, ok))[0]
    bad_open = broker(open=(5, 101))  # solo l'apertura di una barra interna differisce: basta per scartare la finestra
    assert not window_price_flags(
        c, np.array([start]), rule, close_matches_broker(c, bad_open), bars_match_broker(c, bad_open)
    )[0]
    outside = broker(open=(20, 101))  # barra fuori dalla finestra: non conta
    assert window_price_flags(
        c, np.array([start]), rule, close_matches_broker(c, outside), bars_match_broker(c, outside)
    )[0]


# ---- archivio reale -----------------------------------------------------------------------

DEV_END = ms("2025-08-01 00:00:00")
PERIODS = [0] + [
    ms(d)
    for d in (
        "2024-08-01 00:00:00",
        "2024-11-01 00:00:00",
        "2025-02-01 00:00:00",
        "2025-05-01 00:00:00",
        "2025-08-01 00:00:00",
    )
]


@pytest.fixture(scope="session")
def table(dev_ticks, c15_resolved, broker, sessions):
    exceptions = load_exceptions("config/calendar_exceptions.csv")
    return build_window_table(dev_ticks, c15_resolved, broker, sessions, exceptions, DEV_END, WindowRule())


def _per_period(starts, mask):
    return [int((mask & (starts >= a) & (starts < b)).sum()) for a, b in zip(PERIODS[:-1], PERIODS[1:])]


@pytest.mark.archive
def test_window_partition_dev(table, expected):
    w = expected["windows"]
    insufficient = table.ordinary & ~table.price_ok
    assert len(table.starts) == expected["grid"]["windows"]
    assert int(table.usable.sum()) == w["usable"]
    assert int(insufficient.sum()) == w["insufficient"]
    assert int((table.calendar == 1).sum()) == w["documented"]
    assert int((table.calendar == 2).sum()) == w["unverifiable"]
    assert _per_period(table.starts, table.usable) == w["usable_by_period"]
    assert _per_period(table.starts, insufficient) == w["insufficient_by_period"]


@pytest.mark.archive
def test_threshold_13_may_2024_2130(table, dev_ticks, c15_resolved):
    t = np.array([ms("2024-05-13 21:30:00")])
    th = compute_thresholds(table, dev_ticks, c15_resolved, t)
    # 1.579 finestre dell'orario ordinario: 4 sono eccezioni di calendario (28 aprile), 4 hanno prezzi insufficienti
    assert int(th.n_expected[0]) + 4 == 1579
    assert int(th.n_observed[0]) == 1571
    assert th.median_pips[0] == pytest.approx(15.35, abs=1e-6)
    assert th.distance_pips[0] == pytest.approx(15.35, abs=1e-6)  # il minimo per i costi e' molto piu' basso
    # nei 158 tick dal segnale alle 21:42:11.674 gli scostamenti dal mid iniziale vanno da -0,40 a +1,75 pip
    lo = np.searchsorted(dev_ticks.utc_ms, t[0], side="left")
    hi = np.searchsorted(dev_ticks.utc_ms, ms("2024-05-13 21:42:11.674"), side="right")
    mid2 = dev_ticks.bid[lo:hi].astype(np.int64) + dev_ticks.ask[lo:hi]
    mid0 = int(dev_ticks.bid[lo - 1]) + int(dev_ticks.ask[lo - 1])
    assert hi - lo == 158
    assert (mid2.min() - mid0) / 20 == pytest.approx(-0.40) and (mid2.max() - mid0) / 20 == pytest.approx(1.75)


@pytest.mark.archive
def test_threshold_14_may_2024_1600_diagnostic(dev_ticks, c15_resolved, broker, sessions):
    t = np.array([ms("2024-05-14 16:00:00")])
    tick_only = build_window_table(dev_ticks, c15_resolved, broker, sessions, [], DEV_END, TICK_ONLY)
    th = compute_thresholds(tick_only, dev_ticks, c15_resolved, t)
    assert int(th.n_expected[0]) == 1564
    assert int(th.n_observed[0]) == 1516  # senza le interruzioni oltre 15 minuti
    assert th.median_pips[0] == pytest.approx(15.175, abs=1e-6)
    full = build_window_table(dev_ticks, c15_resolved, broker, sessions, [], DEV_END, WindowRule())
    th = compute_thresholds(full, dev_ticks, c15_resolved, t)
    assert int(th.n_observed[0]) == 1507 and th.coverage[0] == pytest.approx(1507 / 1564)  # 96,36%
    assert th.median_pips[0] == pytest.approx(15.10, abs=1e-6)


def test_window_with_an_ambiguous_start_close_is_unusable():
    """Revisione: una chiusura iniziale ancora ambigua (ordine non dimostrabile)

    non puo' essere il centro della finestra.
    """
    from dataclasses import replace

    t0, c = _candles_with_empty(-1)
    start = t0 + M15
    assert window_price_flags(c, np.array([start]), TICK_ONLY)[0]
    ambiguous = c.close_ambiguous.copy()
    ambiguous[0] = True  # la candela che chiude all'inizio ha due mid diversi nell'ultimo ms
    assert not window_price_flags(replace(c, close_ambiguous=ambiguous), np.array([start]), TICK_ONLY)[0]


@pytest.mark.parametrize(
    "values", [[3.0], [2.0, 1.0], [5.0, 1.0, 3.0], [0.3, 0.1, 0.1, 0.2], [0.7, 0.7, 0.7, 0.1, 0.7]]
)
def test_median_is_the_numpy_median(values):  # valori sintetici
    assert windows._median(np.array(values)) == np.median(values)


def test_thresholds_read_the_usable_mask_once_and_match_the_direct_median(monkeypatch):
    """Sintetico: finestre ogni 15 minuti per 30 giorni, un terzo non usabile; 40 segnali."""
    start = ms("2024-04-01 00:00:00")
    starts = start + M15 * np.arange(30 * 96, dtype=np.int64)
    price_ok = np.random.default_rng(3).random(len(starts)) > 1 / 3
    excursion = np.where(price_ok, np.random.default_rng(4).integers(1, 400, len(starts)) / 20, np.nan)
    table = WindowTable(starts, np.zeros(len(starts), dtype=np.uint8), price_ok, excursion)
    signals = starts[-1] - M15 * np.arange(40, dtype=np.int64)[::-1]
    ticks = ticks_of([(start - 1, 108_000, 108_006)])
    reads, real = [], WindowTable.usable.fget
    monkeypatch.setattr(WindowTable, "usable", property(lambda self: reads.append(1) or real(self)))
    median = compute_thresholds(table, ticks, build_candles(ticks, M15), signals).median_pips
    assert len(reads) <= 2  # non una lettura per segnale
    for k, signal in enumerate(signals):
        inside = (starts >= signal - windows.LOOKBACK_MS) & (starts < signal - H4) & price_ok
        assert median[k] == np.median(excursion[inside])
