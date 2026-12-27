"""Misure prima del piano dell'issue #13: lacune, segnali ed esiti indeterminati nel test economico.

Uso: `uv run python docs/superpowers/plans/2026-12-10-issue-13-misure.py`
"""

import time
from datetime import datetime, timezone

import numpy as np

from forex_prediction.brier import TEST_END_MS
from forex_prediction.outcomes import Outcome
from forex_prediction.paths import DATASET_DIR
from forex_prediction.reconcile import Pipeline
from forex_prediction.trading_calendar import find_unlisted_gaps


def fmt(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat()


t0 = time.perf_counter()
probe = Pipeline(DATASET_DIR, end_ms=int(datetime(2026, 8, 1, tzinfo=timezone.utc).timestamp() * 1000))
last_tick = int(probe.ticks.utc_ms[-1])
print("ultimo tick", fmt(last_tick))
p = Pipeline(DATASET_DIR, end_ms=last_tick + 1)
gaps = [(a, b) for a, b in find_unlisted_gaps(p.ticks, p.sessions, p.exceptions) if b > TEST_END_MS]
print("lacune non elencate nel test economico:", [(fmt(a), fmt(b)) for a, b in gaps])
o = p.outcomes
period = o.signal_ms >= TEST_END_MS
print("segnali ammessi nel periodo:", int(period.sum()))
print("primo / ultimo:", fmt(int(o.signal_ms[period][0])), fmt(int(o.signal_ms[period][-1])))
for k in Outcome:
    print(k.name, int((period & (o.outcome == k)).sum()))
print("tempo ricostruzione s:", round(time.perf_counter() - t0, 1))
missing_trend = int((period & ~p.features.trend_usable()).sum())
print("segnali del periodo senza trend:", missing_trend)
print("tempo totale s:", round(time.perf_counter() - t0, 1))
print("indeterminati, istanti:", [fmt(int(t)) for t in o.signal_ms[period & (o.outcome == Outcome.INDETERMINATE)]][:20])
print("np", np.__version__)

# Rollover attraversati, indipendentemente dal modello: vita forzata long e short su ogni segnale del periodo.
from forex_prediction.trade import Direction, rollover_instants, trade_life  # noqa: E402

b, rollovers = p.barriers, rollover_instants(p.sessions)
crossing = 0
lives = 0
t1 = time.perf_counter()
for k in np.flatnonzero(b.signal_ms >= TEST_END_MS):
    for d in Direction:
        life = trade_life(p.ticks, int(b.signal_ms[k]), int(b.mid2[k]), float(b.distance_pips[k]), d, rollovers)
        lives += 1
        crossing += bool(life.crosses_rollover)
print("vite forzate:", lives, "con rollover attraversato:", crossing, "s:", round(time.perf_counter() - t1, 1))
print("ticks nel periodo:", int((p.ticks.utc_ms >= TEST_END_MS).sum()))
