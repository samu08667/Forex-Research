"""Misure preliminari del piano dell'issue #58: varianti delle regole che il ticket non fissa, sui dati reali.

Legge le previsioni dell'archivio privato (`analysis_archive`) e stampa solo aggregati: identità del movimento,
quinti di confidenza formati in tre modi, finestre senza sovrapposizioni con le due regole a quattro ore esatte,
abbinamento per giorno e fascia, gruppi poco popolati e tempi del ricampionamento.

Uso: `uv run python docs/superpowers/plans/2026-12-23-issue-58-misure.py`
"""

import time

import numpy as np

from forex_prediction.analysis_archive import FORECASTS, read_archive
from forex_prediction.block_draws import block_draws, draw_interval, draw_means
from forex_prediction.blocks import BLOCK_WEEKS, assign_blocks, block_layout
from forex_prediction.brier import DAY_MS, ECONOMIC_BOUNDARIES, QUARTER_STARTS_UTC, TEST_BOUNDARIES, hour_band
from forex_prediction.distance_references import distance_bin, distance_edges
from forex_prediction.outcomes import Outcome

MODELS = ("logistic", "boosting", "mlp")
PERIODS = {"validation": QUARTER_STARTS_UTC, "predictive": TEST_BOUNDARIES, "economic": ECONOMIC_BOUNDARIES}
WINDOW_MS = 4 * 3_600_000
CLASS_EDGES = np.array([0.52, 0.55, 0.60, 0.70])


def percent(values) -> str:
    return f"{100 * np.mean(values):.2f}%" if len(values) else "-"


def fifths(confidence: np.ndarray, boundary: np.ndarray, rule: str) -> np.ndarray:
    """Quinto di ogni segnale: bordi sul periodo, bordi per confine di addestramento, oppure ranghi uguali."""
    if rule == "period edges":
        return distance_bin(distance_edges(confidence, 5), confidence)
    if rule == "equal ranks":
        rank = np.empty(len(confidence), dtype=int)
        rank[np.argsort(confidence, kind="stable")] = np.arange(len(confidence))
        return rank * 5 // len(confidence)
    found = np.empty(len(confidence), dtype=int)
    for start in np.unique(boundary):
        rows = boundary == start
        found[rows] = distance_bin(distance_edges(confidence[rows], 5), confidence[rows])
    return found


started = time.perf_counter()
commit, table = read_archive(FORECASTS)
print(f"archivio scritto dal commit {commit}; lettura {time.perf_counter() - started:.1f} s")
draws = {
    (period, weeks): block_draws(block_layout(boundaries, weeks))
    for period, boundaries in PERIODS.items()
    for weeks in BLOCK_WEEKS
}

for period, boundaries in PERIODS.items():
    for model in MODELS:
        rows = (table["period"] == period) & (table["forecast"] == model)
        signal, label, start = (table[c][rows] for c in ("signal_ms", "outcome", "boundary_ms"))
        up, down, expiry = (table[c][rows] for c in ("p_upper", "p_lower", "p_expiry"))
        total = up + down
        touch = label != Outcome.EXPIRY
        first_up = label == Outcome.UPPER
        gap = np.abs((total - touch) ** 2 - (expiry - ~touch) ** 2).max()
        confidence = np.maximum(up, down) / total
        correct = np.where(up > down, first_up, ~first_up)
        print(f"\n## {period} {model}: {len(signal)} segnali, {touch.sum()} tocchi, somme nulle {(total <= 0).sum()}")
        print(f"scarto massimo dell'identità {gap:.1e}; pareggi sui tocchi {(up == down)[touch].sum()}")
        for rule in ("period edges", "training-boundary edges", "equal ranks"):
            fifth = fifths(confidence, start, rule)
            high, low = touch & (fifth == 4), touch & (fifth == 0)
            cells = []
            for weeks in BLOCK_WEEKS:
                block = assign_blocks(block_layout(boundaries, weeks), signal)
                d = draws[period, weeks]
                found = draw_means(d, correct[high].astype(float), block[high])
                found = found - draw_means(d, correct[low].astype(float), block[low])
                i = draw_interval(weeks, correct[high].mean() - correct[low].mean(), found)
                cells.append(f"{weeks}w {100 * i.mean:+.2f} [{100 * i.lower:.2f}, {100 * i.upper:.2f}] u={i.undefined}")
            sizes = np.bincount(fifth, minlength=5).tolist()
            touches = np.bincount(fifth[touch], minlength=5).tolist()
            print(f"{rule}: segnali {sizes}, tocchi {touches}; " + "; ".join(cells))
        weekly = assign_blocks(block_layout(boundaries, 1), signal)
        classes = distance_bin(CLASS_EDGES, confidence)
        for side, called in (("up", up > down), ("down", up < down)):
            parts = []
            for k in range(5):
                own = touch & called & (classes == k)
                if own.any():
                    parts.append(f"{k}: {correct[own].sum()}/{own.sum()} in {len(np.unique(weekly[own]))} settimane")
            print(f"classi {side}: " + "; ".join(parts))

        if model != "boosting":
            continue
        above = confidence >= 0.55
        for name, chosen in (("solo lato alto", above & (up > down)), ("entrambi i lati", above)):
            others = touch & ~chosen
            selected = chosen & touch
            print(
                f"almeno 55%, {name}: {chosen.sum()} segnali, {correct[selected].sum()}/{selected.sum()} giusti; "
                f"alto per primo {percent(first_up[selected])}, altri tocchi {percent(first_up[others])}"
            )
            for weeks in BLOCK_WEEKS:
                block = assign_blocks(block_layout(boundaries, weeks), signal)
                d = draws[period, weeks]
                found = draw_means(d, first_up[selected].astype(float), block[selected])
                found = found - draw_means(d, first_up[others].astype(float), block[others])
                i = draw_interval(weeks, first_up[selected].mean() - first_up[others].mean(), found)
                print(f"  {weeks}w {100 * i.mean:+.2f} [{100 * i.lower:.2f}, {100 * i.upper:.2f}] u={i.undefined}")
            if period != "validation":
                continue
            quarter = start == QUARTER_STARTS_UTC[2]
            for rule, extra in (("t+4h ammesso", 0), ("t+4h escluso", 1)):
                kept, free = [], -1
                for row in np.flatnonzero(chosen & quarter):
                    if signal[row] >= free:
                        kept.append(row)
                        free = signal[row] + WINDOW_MS + extra
                hit = np.array(kept)[touch[kept]]
                print(f"  finestre, {rule}: {len(kept)} segnali, {len(hit)} tocchi, {correct[hit].sum()} giusti")
            cell = signal // DAY_MS * 10 + hour_band(signal)
            treated, control = quarter & selected, quarter & others
            shared = np.intersect1d(cell[treated], cell[control])
            weight = np.array([(treated & (cell == c)).sum() for c in shared])
            rate = np.array([first_up[control & (cell == c)].mean() for c in shared])
            matched = treated & np.isin(cell, shared)
            print(
                f"  abbinamento: {matched.sum()} di {treated.sum()} in {len(shared)} celle, "
                f"{percent(first_up[matched])}; altri pesati {100 * np.average(rate, weights=weight):.2f}%, "
                f"non pesati {percent(first_up[control & np.isin(cell, shared)])}"
            )
print(f"\ntempo totale {time.perf_counter() - started:.1f} s")
