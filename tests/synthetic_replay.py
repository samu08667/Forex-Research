"""Riproduzioni sintetiche condivise da S18 (issue #10) e dalle fasi S27 e S28 (issue #44).

Valori sintetici: due istanti, mid, distanza, feature, probabilità, prezzi e volumi inventati. A T1 un segnale
ammesso in cui la logistica entra long; a T2 un candidato escluso per PRICES_M15 nell'esecuzione completa e
ammesso dalla riproduzione (la sola discrepanza accettata). I valori attesi costruiti qui non sono quelli di
`expected_issue2.json`: li fissa il test che li usa.
"""

import copy

import numpy as np
from trade_paths import MID2, D, T

from forex_prediction.account import Decision
from forex_prediction.features import TREND_COLUMNS
from forex_prediction.reconcile import fmt
from forex_prediction.replay import EntryCheck, SignalDecision, SignalReplay, excluded_decision
from forex_prediction.replay_sample import CATEGORIES
from forex_prediction.trade import Choice, Direction, Entry, EntryStatus

T1, T2 = T, T + 900_000
SYNTHETIC_PROBABILITIES = (0.5, 0.3, 0.2)
SYNTHETIC_ACCEPTED = [[fmt(T2), "reasons", "", "0", "4"]]


def synthetic_replay(t=T1, reasons=0, probabilities=SYNTHETIC_PROBABILITIES, choice=Choice.LONG, volume_c=10):
    """`SignalReplay` sintetica: escluso con `reasons` diverso da 0, altrimenti la logistica con la scelta data."""
    if reasons:
        return SignalReplay(excluded_decision(t, reasons), {})
    decision = SignalDecision(
        t,
        0,
        MID2,
        D,
        0.2,
        96,
        95,
        np.arange(len(TREND_COLUMNS), dtype=float),
        1,
        {"logistic": np.array(probabilities)},
        {"logistic": int(choice)},
        {"logistic": 1.5},
        {"logistic": -2.5},
    )
    entry = Entry(EntryStatus.ENTERED, t + 1000, 108_002, 216_002, False)
    check = EntryCheck(Decision.ENTERED, Decision.ENTERED, int(Direction.LONG), entry, volume_c)
    return SignalReplay(decision, {"logistic": check})


def synthetic_pairs(replayed_t1=None, replayed_t2=None):
    """Coppie (completa, riproduzione) dei due istanti; per default a T2 la sola discrepanza accettata."""
    return [
        (synthetic_replay(), replayed_t1 or synthetic_replay()),
        (synthetic_replay(T2, 4), replayed_t2 or synthetic_replay(T2)),
    ]


def synthetic_replay_expected(expected, key="replay"):
    """Copia di `expected` con la chiave `key` costruita sui due istanti sintetici, e il campione sintetico."""
    e = copy.deepcopy(expected)
    sample = {c: np.array([], dtype=np.int64) for c in CATEGORIES}
    sample["quarter_start"], sample["documented_gap"] = np.array([T1]), np.array([T2])
    e[key] = {
        "accepted": copy.deepcopy(SYNTHETIC_ACCEPTED),
        "counts": {
            "sample": {c: len(v) for c, v in sample.items()},
            "instants": 2,
            "admitted": 2,  # la riproduzione ammette il segnale a T2
            "choices": {"logistic": {"long": 2, "short": 0, "none": 0}},
            "entries": {"logistic": {"ENTERED": 2}},
        },
    }
    return e, sample
