from dataclasses import fields, replace
from datetime import date

import numpy as np
import pytest
from synth import ms
from trade_paths import INSIDE, MID2, D, first_quote_on_threshold_path, quotes

from forex_prediction.account import INITIAL_BALANCE_EUR, Decision, VolumeSpec, simulate_account
from forex_prediction.brier import DEV_END_MS, QUARTER_STARTS_UTC, TEST_END_MS
from forex_prediction.candidate_models import model_at
from forex_prediction.candidates import Reason
from forex_prediction.candles import build_candles, extend_candles, resolve_ambiguous_closes
from forex_prediction.dataset import BrokerBars, Ticks
from forex_prediction.outcomes import SignalBarriers, distance_mid2
from forex_prediction.replay import (
    HISTORY_MS,
    PROBABILITY_TOLERANCE,
    PositionState,
    ReplaySources,
    SignalDecision,
    SignalReplay,
    check_entry,
    decide_at,
    first_quote,
    history_before,
    replay_signal,
)
from forex_prediction.sessions import CENTERS
from forex_prediction.trade import (
    Choice,
    Direction,
    EntryStatus,
    signal_choices,
    simulate_one_lot,
)
from forex_prediction.trading_calendar import H4_MS as H4
from forex_prediction.trading_calendar import ordinary_sessions
from forex_prediction.version_choice import selected_run
from forex_prediction.windows import build_window_table, compute_thresholds

M15 = 900_000
DAY = 86_400_000
T = ms("2024-05-14 10:00:00")

# I tick e le barre di questi test sono sintetici (valori inventati): contano gli istanti, non i prezzi.
Q = (100, 110)


def test_constants_and_initial_position_state():
    assert HISTORY_MS == 35 * DAY
    assert PROBABILITY_TOLERANCE == 1e-12
    assert PositionState() == PositionState(-1, INITIAL_BALANCE_EUR, True)


# sintetici: decisione al segnale con il mid e la distanza di `trade_paths` (soglie mid2 216_200 e 215_800),
# specifiche come la riga reale del file di configurazione
SPECS = [VolumeSpec(ms("2023-04-03 00:00:00"), 1, 10_000, 1)]


def signal_decision(choice: int, model: str = "logistic") -> SignalDecision:
    nan = float("nan")
    return SignalDecision(
        T,
        0,
        MID2,
        D,
        0.2,
        96,
        96,
        np.full(9, nan),
        0,
        {model: np.array([0.4, 0.3, 0.3])},
        {model: choice},
        {model: 1.0},
        {model: -1.0},
    )


def test_tick_at_the_signal_instant_is_the_first_quote_only():
    # sintetico: lo storico finisce a T − 1, il tick a T è dentro le soglie ed è la prima quotazione
    ticks = quotes([(T - 1, 107_000, 107_002), (T, *INSIDE), (T + 1000, 108_050, 108_052)])
    history, _ = history_before(ticks, bars_at([]), T)
    assert history.utc_ms.tolist() == [T - 1]
    got = check_entry(signal_decision(Choice.LONG), "logistic", first_quote(ticks, T), SPECS, PositionState())
    assert (got.one_lot, got.entry.ms, got.entry.price, got.direction) == (
        Decision.ENTERED,
        T,
        INSIDE[1],
        Direction.LONG,
    )
    assert (got.decision, got.volume_c) == (Decision.ENTERED, 10)  # 10,07 € di perdita stimata a 0,10 lotti


def test_short_enters_at_the_bid_of_the_first_quote():
    # sintetico
    ticks = quotes([(T, *INSIDE)])
    got = check_entry(signal_decision(Choice.SHORT), "logistic", first_quote(ticks, T), SPECS, PositionState())
    assert (got.one_lot, got.entry.price, got.direction) == (Decision.ENTERED, INSIDE[0], Direction.SHORT)


def test_first_quote_on_the_threshold_expires_for_both():
    # sintetico: la prima quotazione (108_099, 108_101) ha mid2 216_200, uguale alla soglia superiore
    quote = first_quote(first_quote_on_threshold_path(), T)
    got = check_entry(signal_decision(Choice.LONG), "logistic", quote, SPECS, PositionState())
    assert (got.one_lot, got.decision, got.volume_c, got.entry.status) == (
        Decision.EXPIRED,
        Decision.EXPIRED,
        -1,
        EntryStatus.EXPIRED,
    )


def test_first_quote_after_expiry_is_no_quote():
    # sintetico: il primo tick dopo il segnale è un millisecondo oltre la scadenza
    quote = first_quote(quotes([(T - 1000, *INSIDE), (T + H4 + 1, *INSIDE)]), T)
    assert len(quote) == 0
    got = check_entry(signal_decision(Choice.LONG), "logistic", quote, SPECS, PositionState())
    assert (got.one_lot, got.decision, got.volume_c, got.entry.status) == (
        Decision.NO_QUOTE,
        Decision.NO_QUOTE,
        -1,
        EntryStatus.NO_QUOTE,
    )


def test_busy_position_does_not_read_the_quote():
    # sintetico: posizione occupata fino all'istante del segnale incluso, quotazione vuota
    empty = quotes([(T, *INSIDE)])
    empty = Ticks(empty.utc_ms[:0], empty.bid[:0], empty.ask[:0], empty.seq[:0])
    got = check_entry(signal_decision(Choice.LONG), "logistic", empty, SPECS, PositionState(busy_until_ms=T))
    assert (got.one_lot, got.decision, got.direction, got.entry, got.volume_c) == (
        Decision.POSITION_OPEN,
        Decision.POSITION_OPEN,
        0,
        None,
        -1,
    )


@pytest.mark.parametrize(
    ("choice", "expected"), [(Choice.NONE, Decision.NO_CHOICE), (Choice.TIE, Decision.POSITIVE_TIE)]
)
def test_no_direction_does_not_read_the_quote(choice, expected):
    # sintetico: senza direzione la quotazione vuota non conta
    empty = quotes([(T, *INSIDE)])
    empty = Ticks(empty.utc_ms[:0], empty.bid[:0], empty.ask[:0], empty.seq[:0])
    got = check_entry(signal_decision(choice), "logistic", empty, SPECS, PositionState())
    assert (got.one_lot, got.decision, got.direction, got.entry, got.volume_c) == (expected, expected, 0, None, -1)


def test_low_balance_gives_margin_insufficient():
    # sintetico: con 10 € di saldo nessun volume in fascia ha margine sufficiente (0,10 lotti: 333,33 €)
    got = check_entry(
        signal_decision(Choice.LONG), "logistic", first_quote(quotes([(T, *INSIDE)]), T), SPECS, PositionState(-1, 10.0)
    )
    assert (got.one_lot, got.decision, got.volume_c, got.entry.price) == (
        Decision.ENTERED,
        Decision.MARGIN_INSUFFICIENT,
        -1,
        INSIDE[1],
    )


def test_model_without_a_choice_is_a_key_error():
    # sintetico: il modello con trend non ha voce quando il segnale non ha il trend
    with pytest.raises(KeyError):
        check_entry(signal_decision(Choice.LONG), "mlp trend", quotes([(T, *INSIDE)]), SPECS, PositionState())


def bars_at(starts):
    n = len(starts)
    ones = np.full(n, 100, dtype=np.int32)
    return BrokerBars(start_ms=np.array(starts, dtype=np.int64), open=ones, high=ones, low=ones, close=ones)


def test_history_excludes_the_tick_at_the_signal_instant():
    ticks = quotes([(T - 2, *Q), (T - 1, *Q), (T, *Q), (T + 1, *Q)])
    got, _ = history_before(ticks, bars_at([T - M15]), T)
    assert got.utc_ms.tolist() == [T - 2, T - 1]
    assert got.seq.tolist() == [0, 1]
    assert len(got.bid) == len(got.ask) == 2


def test_history_starts_at_the_history_span():
    rows = [(T - 40 * DAY + k * DAY // 2, *Q) for k in range(81)]  # un tick ogni 12 ore da t - 40 giorni a t
    ticks = quotes(rows)
    got, _ = history_before(ticks, bars_at([T - M15]), T)
    first = int(np.searchsorted(ticks.utc_ms, T - HISTORY_MS, side="left"))
    assert got.utc_ms[0] == ticks.utc_ms[first]
    assert got.utc_ms[0] >= T - HISTORY_MS
    assert got.utc_ms[0] - DAY // 2 < T - HISTORY_MS  # il tick precedente e' stato tagliato
    assert len(got) == len(ticks) - first - int(ticks.utc_ms[-1] >= T)


def test_history_span_can_be_given():
    ticks = quotes([(T - 3 * DAY, *Q), (T - DAY, *Q), (T - 1, *Q)])
    got, _ = history_before(ticks, bars_at([T - M15]), T, span_ms=2 * DAY)
    assert got.utc_ms.tolist() == [T - DAY, T - 1]


def test_history_drops_broker_bars_not_closed_at_the_signal():
    ticks = quotes([(T - 1, *Q)])
    broker = bars_at([T - 30 * 60_000, T - M15, T, T + M15])
    _, got = history_before(ticks, broker, T)
    assert got.start_ms.tolist() == [T - 30 * 60_000, T - M15]
    assert len(got.open) == len(got.high) == len(got.low) == len(got.close) == 2


def test_first_quote_is_the_whole_first_millisecond():
    ticks = quotes([(T - 1, *Q), (T + 5, 100, 110), (T + 5, 101, 111), (T + 5, 100, 110), (T + 6, 102, 112)])
    got = first_quote(ticks, T)
    assert got.utc_ms.tolist() == [T + 5] * 3
    assert got.bid.tolist() == [100, 101, 100]
    assert got.ask.tolist() == [110, 111, 110]


def test_first_quote_includes_the_tick_at_the_signal_instant():
    ticks = quotes([(T - 1, *Q), (T, 100, 110), (T, 101, 111), (T + 1, *Q)])
    assert first_quote(ticks, T).utc_ms.tolist() == [T, T]


def test_first_quote_after_expiry_is_empty():
    assert len(first_quote(quotes([(T - 1, *Q), (T + H4 + 1, *Q)]), T)) == 0
    assert first_quote(quotes([(T - 1, *Q), (T + H4, *Q), (T + H4 + 1, *Q)]), T).utc_ms.tolist() == [T + H4]


def test_first_quote_without_later_ticks_is_empty():
    assert len(first_quote(quotes([(T - 1, *Q)]), T)) == 0


# --- Decisione al segnale sui dati reali: confronto con l'esecuzione completa della `Pipeline` ---

MODEL_KEYS = ["logistic", "boosting", "mlp", "boosting trend", "mlp trend"]


@pytest.fixture(scope="module")
def sources(archive_pipeline):
    return archive_pipeline.replay_sources


def _decide(src: ReplaySources, signal_ms: int, span_ms: int = HISTORY_MS):
    history, broker = history_before(src.ticks, src.broker, signal_ms, span_ms)
    return decide_at(src, history, broker, signal_ms)


def _validation_rows(p, start_ms: int, end_ms: int) -> np.ndarray:
    """Righe di `p.barriers` dei segnali di validazione emessi in `[start_ms, end_ms)`."""
    rows = p.validation_rows
    t = p.barriers.signal_ms[rows]
    return rows[(t >= start_ms) & (t < end_ms)]


def _pipeline_probabilities(p, quarter: int, family: str, version: str, signal_ms: int) -> np.ndarray:
    """Probabilità del segnale nella run selezionata dell'esecuzione completa (D5)."""
    _, signals, _, probabilities = selected_run(family, version, p.logistic, p.boosting, p.mlp).quarters[quarter]
    (k,) = np.flatnonzero(signals == signal_ms)
    return probabilities[k]


def _assert_matches_pipeline(p, src: ReplaySources, row: int):
    b = p.barriers
    t = int(b.signal_ms[row])
    d = _decide(src, t)
    assert d.signal_ms == t
    assert d.reasons == 0
    assert (d.mid2, d.distance_pips, d.cost_pips) == (
        int(b.mid2[row]),
        float(b.distance_pips[row]),
        float(b.cost_pips[row]),
    )
    (k,) = np.flatnonzero(p.cands.signal_ms == t)
    th = p.cands.thresholds
    assert (d.n_expected, d.n_observed) == (int(th.n_expected[k]), int(th.n_observed[k]))
    assert np.array_equal(d.features, p.features.trend()[row], equal_nan=True)
    assert d.daily_state == int(p.features.daily_state[row])
    assert sorted(d.probabilities) == sorted(d.choice) == sorted(MODEL_KEYS)
    one = SignalBarriers(
        b.signal_ms[row : row + 1], b.mid2[row : row + 1], b.distance_pips[row : row + 1], b.cost_pips[row : row + 1]
    )
    for key in MODEL_KEYS:
        model = model_at(src.models[key], t)
        quarter = src.models[key].index(model)
        expected = _pipeline_probabilities(p, quarter, model.family, model.version, t)
        assert np.abs(d.probabilities[key] - expected).max() <= PROBABILITY_TOLERANCE, key
        choice, _, _ = signal_choices(one, expected[None, :], src.expiry_means[key][quarter])
        assert d.choice[key] == int(choice[0]), key
    return d


def _sources_ending_at(ticks: Ticks, broker: BrokerBars, sessions, end_ms: int) -> ReplaySources:
    """Sorgenti sintetiche senza modelli (nessuna probabilità) con la fine del periodo `end_ms`."""
    coverage = {center: (date(2025, 1, 1), date(2026, 12, 31)) for center in CENTERS}
    return ReplaySources(ticks, broker, sessions, [], set(), [], coverage, [], np.empty(0, np.int64), {}, {}, end_ms)


def test_decide_at_builds_windows_up_to_the_end_of_the_sources():
    # Valori sintetici (inventati): il valore atteso non sta in expected_issue2.json ma viene dalla
    # `build_window_table` di produzione chiamata con la stessa fine. Prezzi costanti, un tick ogni 5 minuti
    # in ogni sessione ordinaria, barre del broker coincidenti: ogni finestra ordinaria è usabile.
    sessions = ordinary_sessions(date(2025, 6, 16), date(2025, 8, 8))
    times = np.concatenate(
        [np.arange(-(-s.open_ms // 300_000) * 300_000, s.close_ms, 300_000) + 1000 for s in sessions]
    )
    ticks = Ticks(times, np.full(len(times), 108_000, np.int32), np.full(len(times), 108_010, np.int32), times * 0)
    starts = np.unique(times // M15 * M15)
    price = np.full(len(starts), 108_000, np.int32)
    broker = BrokerBars(starts, price, price, price, price)
    t = DEV_END_MS + 3 * DAY + 10 * 3_600_000  # lunedì dopo lo sviluppo, dentro la sessione
    history, bars = history_before(ticks, broker, t)

    early = decide_at(_sources_ending_at(ticks, broker, sessions, DEV_END_MS), history, bars, t)
    late = decide_at(_sources_ending_at(ticks, broker, sessions, TEST_END_MS), history, bars, t)

    c15 = extend_candles(resolve_ambiguous_closes(history, build_candles(history, M15), bars), t)
    table = build_window_table(history, c15, bars, sessions, [], TEST_END_MS)
    expected = int(compute_thresholds(table, history, c15, np.array([t])).n_expected[0])
    assert late.reasons == 0 and early.reasons == 0
    assert late.n_expected == expected
    assert late.n_expected != early.n_expected


@pytest.mark.archive
@pytest.mark.slow
def test_decision_matches_the_pipeline_on_a_validation_signal(archive_pipeline, sources):
    p = archive_pipeline
    row = int(_validation_rows(p, QUARTER_STARTS_UTC[0], QUARTER_STARTS_UTC[1])[0])
    _assert_matches_pipeline(p, sources, row)


@pytest.mark.archive
@pytest.mark.slow
def test_midnight_signal_matches_the_pipeline(archive_pipeline, sources):
    p = archive_pipeline
    rows = _validation_rows(p, QUARTER_STARTS_UTC[0], QUARTER_STARTS_UTC[1])
    row = int(rows[p.barriers.signal_ms[rows] % DAY == 0][0])
    d = _assert_matches_pipeline(p, sources, row)
    assert np.array_equal(d.features[-1], p.features.daily_trend_pips[row], equal_nan=True)


@pytest.mark.archive
@pytest.mark.slow
def test_excluded_candidate_keeps_its_reasons(archive_pipeline, sources):
    c = archive_pipeline.cands
    in_validation = (c.signal_ms >= QUARTER_STARTS_UTC[0]) & (c.signal_ms < QUARTER_STARTS_UTC[-1])
    (k, *_) = np.flatnonzero(in_validation & ((c.reasons & Reason.CALENDAR) > 0))
    d = _decide(sources, int(c.signal_ms[k]))
    assert d.reasons == int(c.reasons[k])
    assert (d.mid2, d.n_expected, d.n_observed, d.daily_state) == (-1, -1, -1, -1)
    assert np.isnan([d.distance_pips, d.cost_pips, *d.features]).all()
    assert d.probabilities == d.choice == d.ev_long == d.ev_short == {}


@pytest.mark.archive
@pytest.mark.slow
def test_signal_off_the_grid_has_reason_minus_one(sources):
    saturday = ms("2024-05-18 12:00:00")
    d = _decide(sources, saturday)
    assert (d.signal_ms, d.reasons, d.mid2) == (saturday, -1, -1)
    assert d.probabilities == {}


@pytest.mark.archive
@pytest.mark.slow
def test_decide_at_rejects_ticks_at_or_after_the_signal(archive_pipeline, sources):
    p = archive_pipeline
    row = int(_validation_rows(p, QUARTER_STARTS_UTC[0], QUARTER_STARTS_UTC[1])[0])
    t = int(p.barriers.signal_ms[row])
    history, broker = history_before(sources.ticks, sources.broker, t)
    at_t = Ticks(
        np.append(history.utc_ms, t),
        np.append(history.bid, history.bid[-1]),
        np.append(history.ask, history.ask[-1]),
        np.append(history.seq, history.seq[-1] + 1),
    )
    with pytest.raises(ValueError, match="tick a"):
        decide_at(sources, at_t, broker, t)


@pytest.mark.archive
@pytest.mark.slow
def test_longer_history_gives_the_same_decision(archive_pipeline, sources):
    p = archive_pipeline
    row = int(_validation_rows(p, QUARTER_STARTS_UTC[0], QUARTER_STARTS_UTC[1])[0])
    t = int(p.barriers.signal_ms[row])
    short, long = _decide(sources, t), _decide(sources, t, 60 * DAY)
    for f in fields(short):
        a, b = getattr(short, f.name), getattr(long, f.name)
        if isinstance(a, dict):
            assert a.keys() == b.keys(), f.name
            assert all(np.array_equal(a[k], b[k]) for k in a), f.name
        else:
            assert np.array_equal(a, b, equal_nan=True), f.name


# --- Riproduzione al segnale in due tempi: la prima quotazione non cambia la decisione (criterio 3) ---


def _assert_same_decision(a: SignalDecision, b: SignalDecision):
    assert a.probabilities.keys() == b.probabilities.keys()
    assert all(np.array_equal(a.probabilities[k], b.probabilities[k]) for k in a.probabilities)
    assert a.choice == b.choice


def _with_first_quote(ticks: Ticks, signal_ms: int, bid: int, ask: int) -> Ticks:
    """I tick con il primo millisecondo `>= signal_ms` sostituito da un solo tick `(bid, ask)`; il resto invariato."""
    first = int(np.searchsorted(ticks.utc_ms, signal_ms, side="left"))
    end = int(np.searchsorted(ticks.utc_ms, ticks.utc_ms[first], side="right"))
    keep = np.r_[0:first, end : len(ticks)]
    return Ticks(
        np.insert(ticks.utc_ms[keep], first, ticks.utc_ms[first]),
        np.insert(ticks.bid[keep], first, bid).astype(ticks.bid.dtype),
        np.insert(ticks.ask[keep], first, ask).astype(ticks.ask.dtype),
        np.insert(ticks.seq[keep], first, ticks.seq[first]),
    )


def _first_entered(p, src: ReplaySources) -> tuple[SignalReplay, str]:
    """Il primo segnale di validazione, in ordine di tempo, in cui un modello entra sulla prima quotazione."""
    for row in p.validation_rows:
        r = replay_signal(src, int(p.barriers.signal_ms[row]))
        for key, check in r.entries.items():
            if check.one_lot == Decision.ENTERED:
                return r, key
    raise AssertionError("nessun ingresso eseguito nella validazione")


@pytest.mark.archive
@pytest.mark.slow
def test_changing_only_the_first_quote_keeps_the_decision_and_expires_the_entry(archive_pipeline, sources):
    original, key = _first_entered(archive_pipeline, sources)
    d = original.decision
    t = d.signal_ms
    # Prima quotazione con il mid2 esattamente sulla soglia superiore. `entry_quote` fa scadere l'ingresso con il
    # mid sulla soglia o oltre, in entrambe le direzioni: la soglia superiore basta anche per lo short. Il piano
    # diceva spread di 2 punti, ma bid + ask ha la parità dello spread: con una soglia dispari solo uno spread
    # dispari la raggiunge esattamente, quindi 1 punto (2 con una soglia pari).
    offset = distance_mid2(d.distance_pips)
    assert offset == int(offset)  # distanza intera in mid2: la soglia è raggiungibile esattamente
    upper = d.mid2 + int(offset)
    spread = 2 - upper % 2
    bid = (upper - spread) // 2
    changed = replace(sources, ticks=_with_first_quote(sources.ticks, t, bid, bid + spread))
    r = replay_signal(changed, t)
    _assert_same_decision(r.decision, d)
    assert (r.entries[key].one_lot, r.entries[key].decision) == (Decision.EXPIRED, Decision.EXPIRED)
    model = model_at(sources.models[key], t)
    mean = sources.expiry_means[key][sources.models[key].index(model)]
    one = SignalBarriers(
        np.array([t], dtype=np.int64),
        np.array([d.mid2], dtype=np.int64),
        np.array([d.distance_pips]),
        np.array([d.cost_pips]),
    )
    p = d.probabilities[key][None, :]
    # stesso segnale, stessi livelli, probabilità e media: con i tick originali l'ingresso è eseguito, con la
    # sola prima quotazione cambiata scade (criterio 3, da eseguito a scaduto)
    assert original.entries[key].decision == Decision.ENTERED
    original_lot = simulate_one_lot(sources.ticks, one, p, mean, sources.rollovers_ms)
    assert original_lot.entries == 1
    original_account = simulate_account(sources.ticks, one, p, mean, sources.rollovers_ms, sources.specs)
    assert (original_account.entries, original_account.decision[0]) == (1, Decision.ENTERED)
    lot = simulate_one_lot(changed.ticks, one, p, mean, sources.rollovers_ms)
    assert (lot.entries, lot.expired_entries) == (0, 1)
    account = simulate_account(changed.ticks, one, p, mean, sources.rollovers_ms, sources.specs)
    assert (account.entries, account.commission_eur, account.decision[0]) == (0, 0.0, Decision.EXPIRED)


@pytest.mark.archive
@pytest.mark.slow
def test_removing_every_tick_after_the_signal_keeps_the_decision(archive_pipeline, sources):
    original, _ = _first_entered(archive_pipeline, sources)
    t = original.decision.signal_ms
    k = int(np.searchsorted(sources.ticks.utc_ms, t, side="left"))
    s = sources.ticks
    cut = replace(sources, ticks=Ticks(s.utc_ms[:k], s.bid[:k], s.ask[:k], s.seq[:k]))
    r = replay_signal(cut, t)
    _assert_same_decision(r.decision, original.decision)
    assert r.entries.keys() == original.entries.keys()
    # senza tick dopo il segnale i modelli con una direzione non hanno quotazione; gli altri non la leggono
    for key, check in original.entries.items():
        expected = Decision.NO_QUOTE if check.direction else check.one_lot
        assert r.entries[key].one_lot == expected, key
