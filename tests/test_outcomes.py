import numpy as np
import pytest
from synth import ms

from forex_prediction.candidates import Candidates
from forex_prediction.candles import build_candles
from forex_prediction.dataset import Ticks
from forex_prediction.outcomes import (
    Outcome,
    SignalBarriers,
    compute_outcomes,
    compute_outcomes_at,
    distance_mid2,
    first_quote_touch_count,
    signal_barriers,
)
from forex_prediction.windows import Thresholds

H4, M15, MIN = 14_400_000, 900_000, 60_000
T = ms("2024-05-14 10:00:00")
MID2 = 2000  # mid del segnale in unita' mid2; con distanza 1 pip le soglie sono 2020 e 1980


def ticks_of(rows):
    """rows: (istante, mid2) con mid2 pari. bid = ask = mid2 / 2."""
    a = np.array(rows, dtype=np.int64)
    half = (a[:, 1] // 2).astype(np.int32)
    return Ticks(utc_ms=a[:, 0], bid=half, ask=half.copy(), seq=np.arange(len(a), dtype=np.int64))


def steady(extra=(), skip=None):
    """Quotazione ogni 5 minuti da un attimo prima del segnale a poco dopo la scadenza, sempre a 2000."""
    times = [x for x in range(T - 1000, T + H4 + 6 * MIN, 5 * MIN) if skip is None or not (skip[0] <= x < skip[1])]
    return sorted([(x, MID2) for x in times] + list(extra))


def outcome_of(rows, **kwargs):
    out = compute_outcomes_at(ticks_of(rows), np.array([T]), np.array([MID2]), np.array([1.0]), **kwargs)
    return Outcome(out.outcome[0]), int(out.known_ms[0])


def test_same_ms_opposite_touches_are_indeterminate():
    rows = steady([(T + 10 * MIN, 2020), (T + 10 * MIN, 1980)])
    assert outcome_of(rows) == (Outcome.INDETERMINATE, -1)


def test_same_ms_same_threshold_is_observable():
    rows = steady([(T + 10 * MIN, 2020), (T + 10 * MIN, 2024)])
    assert outcome_of(rows) == (Outcome.UPPER, T + 10 * MIN)


def test_opposite_touch_in_a_later_ms_decides_normally():
    rows = steady([(T + 10 * MIN, 1980), (T + 10 * MIN + 1, 2020)])
    assert outcome_of(rows) == (Outcome.LOWER, T + 10 * MIN)


def test_touch_is_inclusive_and_strictly_inside_is_not_a_touch():
    assert outcome_of(steady([(T + 10 * MIN, 2020)])) == (Outcome.UPPER, T + 10 * MIN)
    assert outcome_of(steady([(T + 10 * MIN, 1980)])) == (Outcome.LOWER, T + 10 * MIN)
    assert outcome_of(steady([(T + 10 * MIN, 2018), (T + 20 * MIN, 1982)])) == (Outcome.EXPIRY, T + H4)


def test_strict_touch_variant_needs_to_cross_the_threshold():
    """Variante per la diagnosi (`--variants`): la soglia va oltrepassata, non solo raggiunta."""
    assert outcome_of(steady([(T + 10 * MIN, 2020)]), inclusive=False) == (Outcome.EXPIRY, T + H4)
    assert outcome_of(steady([(T + 10 * MIN, 2022)]), inclusive=False) == (Outcome.UPPER, T + 10 * MIN)
    assert outcome_of(steady([(T + 10 * MIN, 1980)]), inclusive=False) == (Outcome.EXPIRY, T + H4)


def test_ticks_ending_before_the_expiry_are_not_an_expiry():
    """Revisione: senza tick fino alla scadenza (fine dei dati) l'esito non e' osservabile."""
    ends_10_min_early = [r for r in steady() if r[0] <= T + H4 - 10 * MIN]
    assert outcome_of(ends_10_min_early) == (Outcome.INDETERMINATE, -1)
    ends_at_expiry = [r for r in steady() if r[0] <= T + H4 - 1000] + [(T + H4, MID2)]
    assert outcome_of(ends_at_expiry) == (Outcome.EXPIRY, T + H4)


def test_tick_at_signal_ms_is_already_usable_and_tick_before_is_not():
    assert outcome_of(steady([(T, 2020)])) == (Outcome.UPPER, T)
    assert outcome_of(steady([(T - 1, 2100)])) == (Outcome.EXPIRY, T + H4)  # prima del segnale: non conta


def test_tick_exactly_at_expiry_counts():
    assert outcome_of(steady([(T + H4, 1980)])) == (Outcome.LOWER, T + H4)
    assert outcome_of(steady([(T + H4 + 1, 1980)])) == (Outcome.EXPIRY, T + H4)  # un ms dopo: fuori


def test_expiry_requires_continuous_coverage():
    rows = steady(skip=(T + 60 * MIN, T + 120 * MIN))  # un'ora senza quotazioni dentro la finestra
    assert outcome_of(rows) == (Outcome.INDETERMINATE, -1)


def test_gap_straddling_expiry_is_not_an_expiry():
    rows = [r for r in steady() if not (T + H4 - 30 * MIN <= r[0] < T + H4 + 2 * MIN)] + [(T + H4 + 40 * MIN, MID2)]
    assert outcome_of(rows) == (Outcome.INDETERMINATE, -1)


def test_tick_at_expiry_then_gap_is_an_expiry():
    """Le quattro ore sono coperte fino al tick alla scadenza: la lacuna successiva non conta (valori sintetici)."""
    rows = [r for r in steady() if r[0] <= T + H4 - 1000] + [(T + H4, MID2), (T + H4 + 40 * MIN, MID2)]
    assert outcome_of(rows) == (Outcome.EXPIRY, T + H4)


def test_gap_ending_just_after_expiry_without_tick_at_expiry_is_not_an_expiry():
    rows = [r for r in steady() if r[0] <= T + H4 - 1000] + [
        (T + H4 + 20 * MIN, MID2)
    ]  # valori sintetici: lacuna di 20 min a cavallo
    assert outcome_of(rows) == (Outcome.INDETERMINATE, -1)


def test_touch_before_a_later_gap_is_kept():
    rows = steady([(T + 10 * MIN, 2020)], skip=(T + 60 * MIN, T + 120 * MIN))
    assert outcome_of(rows) == (Outcome.UPPER, T + 10 * MIN)


def test_gap_before_the_first_observed_touch_is_indeterminate():
    rows = steady([(T + 150 * MIN, 2020)], skip=(T + 60 * MIN, T + 120 * MIN))
    assert outcome_of(rows) == (Outcome.INDETERMINATE, -1)


def test_first_quote_touch_is_counted():
    rows = steady([(T, 2020)])
    out = compute_outcomes_at(ticks_of(rows), np.array([T]), np.array([MID2]), np.array([1.0]))
    assert first_quote_touch_count(out) == 1 and bool(out.touch_on_first_quote[0])
    out = compute_outcomes_at(
        ticks_of(steady([(T + 30_000, 2000), (T + MIN, 2020)])), np.array([T]), np.array([MID2]), np.array([1.0])
    )
    assert first_quote_touch_count(out) == 0


def test_distance_mid2_is_20_units_per_pip_and_exact_on_multiples_of_a_twentieth():
    assert distance_mid2(10.0) == 200 and distance_mid2(15.35) == 307  # valori sintetici
    assert isinstance(distance_mid2(15.35), float)


def synthetic_candidates():
    """Valori sintetici: tre candidati (il secondo escluso), una candela M15 ogni quarto d'ora con mid crescente."""
    quarter = 900_000
    t0 = T - quarter
    rows = [(t0 + i * quarter, 2000 + 2 * i) for i in range(8)]  # la candela i chiude a 2000 + 2i
    c15 = build_candles(ticks_of(rows), quarter)
    n = 3
    th = Thresholds(
        n_expected=np.zeros(n),
        n_observed=np.zeros(n),
        coverage=np.zeros(n),
        median_pips=np.zeros(n),
        cost_pips=np.array([0.5, 0.6, 0.7]),
        min_cost_pips=np.array([1.0, 1.2, 1.4]),
        distance_pips=np.array([1.0, 2.0, 3.0]),
        status=np.zeros(n, dtype=np.uint8),
    )
    cand = Candidates(
        np.array([T, T + quarter, T + 3 * quarter], dtype=np.int64), np.array([0, 1, 0], dtype=np.uint8), th
    )
    return rows, c15, cand


def test_signal_barriers_match_compute_outcomes():
    rows, c15, cand = synthetic_candidates()
    b = signal_barriers(c15, cand)
    assert len(b) == 2
    assert b.signal_ms.tolist() == [T, T + 3 * 900_000]  # il candidato escluso manca
    assert b.mid2.tolist() == [2000, 2006]  # chiusura della candela che termina al segnale: i-esima con i = 0, 3
    assert b.distance_pips.tolist() == [1.0, 3.0]
    assert b.cost_pips.tolist() == [0.5, 0.7]
    out = compute_outcomes(ticks_of(rows), c15, cand)
    assert np.array_equal(b.signal_ms, out.signal_ms)


# ---- archivio reale -----------------------------------------------------------------------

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


@pytest.mark.archive
def test_outcome_counts_by_quarter(outcomes, expected):
    per = []
    for a, b in zip(EDGES[:-1], EDGES[1:]):
        sel = (outcomes.signal_ms >= a) & (outcomes.signal_ms < b)
        per.append([int((sel & (outcomes.outcome == o)).sum()) for o in (Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY)])
    assert per == expected["outcomes"]
    in_val = (outcomes.signal_ms >= EDGES[0]) & (outcomes.signal_ms < EDGES[-1])
    assert int(in_val.sum()) == expected["brier"]["signals"]
    assert int((in_val & (outcomes.outcome == Outcome.INDETERMINATE)).sum()) == 0  # tutti i 18.844 sono osservabili
    totals = [sum(c) for c in zip(*per)]
    assert totals == [5015, 4906, 8923]


@pytest.mark.archive
def test_pending_signals_are_known_after_the_boundary(outcomes):
    """Segnali emessi prima del confine con esito noto dopo.

    10 al 1 agosto 2024, 10 al 1 novembre, 0 al 1 febbraio, 10 al 1 maggio.
    """
    pending = []
    for edge in EDGES[:-1]:
        pending.append(int(((outcomes.signal_ms < edge) & (outcomes.known_ms >= edge)).sum()))
    assert pending == [10, 10, 0, 10]


def test_take_keeps_the_rows_in_the_given_order():  # valori sintetici
    b = SignalBarriers(
        np.array([T, T + MIN, T + 2 * MIN], dtype=np.int64),
        np.array([2000, 2002, 2004], dtype=np.int64),
        np.array([1.0, 2.0, 3.0]),
        np.array([0.5, 0.6, 0.7]),
    )
    taken = b.take(np.array([2, 0]))
    assert len(b) == 3 and len(taken) == 2
    assert taken.signal_ms.tolist() == [T + 2 * MIN, T]
    assert taken.mid2.tolist() == [2004, 2000]
    assert taken.distance_pips.tolist() == [3.0, 1.0]
    assert taken.cost_pips.tolist() == [0.7, 0.5]


def _direct_outcome(ticks, signal, mid2_signal, distance, inclusive):
    """La regola dell'esito scritta tick per tick, senza ricerche né lacune calcolate prima."""
    utc = ticks.utc_ms.tolist()
    mid2 = (ticks.bid.astype(np.int64) + ticks.ask).tolist()
    offset = distance_mid2(distance)
    upper, lower = mid2_signal + offset, mid2_signal - offset
    inside = [i for i, t in enumerate(utc) if signal <= t <= signal + H4]
    first = inside[0] if inside else None
    up = next((i for i in inside if (mid2[i] >= upper if inclusive else mid2[i] > upper)), None)
    down = next((i for i in inside if (mid2[i] <= lower if inclusive else mid2[i] < lower)), None)
    unknown = (Outcome.INDETERMINATE, -1, False)

    def gap(last):
        before = [first - 1, *range(first, last)]
        return first < 1 or any(utc[i + 1] - utc[i] > M15 for i in before)

    if first is None:
        return unknown
    if up is None and down is None:
        last = inside[-1]
        reached = utc[last] == signal + H4 or (last + 1 < len(utc) and utc[last + 1] - utc[last] <= M15)
        return unknown if gap(last) or not reached else (Outcome.EXPIRY, signal + H4, False)
    if up is not None and down is not None and utc[up] == utc[down]:
        return unknown
    touched = min(i for i in (up, down) if i is not None)
    if gap(touched):
        return unknown
    return (Outcome.UPPER if touched == up else Outcome.LOWER), utc[touched], touched == first


@pytest.mark.parametrize("inclusive", [True, False])
def test_outcomes_match_the_rule_applied_tick_by_tick(monkeypatch, inclusive):
    """Sintetico: cammino casuale con lacune, tick nello stesso millisecondo e soglie non intere."""
    rng = np.random.default_rng(11)
    steps = rng.choice([0, MIN, 3 * MIN, 16 * MIN], size=6000, p=[0.1, 0.44, 0.45, 0.01])
    mid2 = 2000 + np.cumsum(rng.integers(-4, 5, size=6000))
    bid = (mid2 // 2).astype(np.int32)  # il mid può essere dispari: soglia intera e non intera danno esiti diversi
    ticks = Ticks(T + np.cumsum(steps), bid, (mid2 - bid).astype(np.int32), np.arange(6000, dtype=np.int64))
    signals = np.sort(rng.integers(T, ticks.utc_ms[-1], size=300))
    centers = mid2[np.searchsorted(ticks.utc_ms, signals)]
    distances = rng.choice([0.55, 1.0, 1.013, 2.5, 6.0], size=300)
    diffs, real = [], np.diff
    monkeypatch.setattr(np, "diff", lambda *a, **k: diffs.append(1) or real(*a, **k))
    out = compute_outcomes_at(ticks, signals, centers, distances, inclusive=inclusive)
    assert len(diffs) == 1  # le lacune si cercano una volta, non a ogni segnale
    expected = [
        _direct_outcome(ticks, int(t), int(m), float(d), inclusive) for t, m, d in zip(signals, centers, distances)
    ]
    assert list(zip(out.outcome.tolist(), out.known_ms.tolist(), out.touch_on_first_quote.tolist())) == expected
    assert {o for o, _, _ in expected} == set(Outcome)  # ogni esito compare
