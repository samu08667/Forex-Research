"""Misure per il piano della #63: varianti della scomposizione, salti per rischio, costo diviso, tempi.

Uso: `uv run python docs/superpowers/plans/2026-12-25-issue-63-misure.py`
"""

import json
import time
from itertools import permutations

import numpy as np

from forex_prediction.account import Decision, estimated_loss_eur, volume_spec_at
from forex_prediction.analysis_archive import ECONOMIC, VALIDATION, build_tables
from forex_prediction.parallel import training_workers
from forex_prediction.paths import DATASET_DIR, EXPECTED_ISSUE2
from forex_prediction.reconcile import Pipeline
from forex_prediction.reconcile.economic import economic_stages
from forex_prediction.reconcile.economic_test import economic_test_stages
from forex_prediction.trade import Direction, entry_quote
from forex_prediction.training_cache import default_cache_root
from forex_prediction.version_choice import FAMILIES
from forex_prediction.windows import commission_pips

FACTORS = ("forecast", "distance", "cost", "mean")


def share(x):
    return float((np.abs(x["edge"] * x["distance"] + x["expiry"] * x["mean"]) - x["cost"] > 0).mean())


def by_rank(base, target):
    """I valori di `target` allo stesso rango che i segnali hanno in `base`: cambia la distribuzione, non l'ordine."""
    rank = np.empty(len(base))
    rank[np.argsort(base, kind="stable")] = (np.arange(len(base)) + 0.5) / len(base)
    return np.quantile(target, rank)


def drawn(base, target, seed=42):
    """Variante: valori di `target` estratti a caso, senza legame con quelli di `base`."""
    return np.random.default_rng(seed).choice(target, len(base))


def swapped(a, b, factors, pick):
    x = dict(a)
    columns = {"forecast": ("edge", "expiry"), "distance": ("distance",), "cost": ("cost",)}
    for f in factors:
        for c in columns.get(f, ()):
            x[c] = pick(a[c], b[c])
        if f == "mean":
            x["mean"] = b["mean"]
    return x


def decomposition(a, b, pick):
    orders, effect = list(permutations(FACTORS)), dict.fromkeys(FACTORS, 0.0)
    low, high = dict.fromkeys(FACTORS, np.inf), dict.fromkeys(FACTORS, -np.inf)
    cache = {}

    def at(done):
        key = frozenset(done)
        if key not in cache:
            cache[key] = share(swapped(a, b, key, pick))
        return cache[key]

    for order in orders:
        for k, f in enumerate(order):
            step = at(order[: k + 1]) - at(order[:k])
            effect[f] += step / len(orders)
            low[f], high[f] = min(low[f], step), max(high[f], step)
    return at(()), effect, share(b) - at(FACTORS), share(b), low, high


def main():
    started = time.perf_counter()
    expected = json.loads(EXPECTED_ISSUE2.read_text(encoding="utf-8"))
    p = Pipeline(DATASET_DIR, cache_root=default_cache_root(), workers=training_workers())
    stages = [economic_stages(p, expected)[0], *economic_test_stages(p, expected)]
    print([(s.id, s.ok) for s in (stage() for stage in stages)], f"{time.perf_counter() - started:.0f} s")
    forecasts, trades = build_tables(p)
    print(f"tabelle {time.perf_counter() - started:.0f} s")
    sources = {VALIDATION: p, ECONOMIC: p.economic}

    def factors(period, family, boundary):
        f = (forecasts["period"] == period) & (forecasts["forecast"] == family) & (forecasts["boundary_ms"] == boundary)
        t = (trades["period"] == period) & (trades["family"] == family) & (trades["simulation"] == "one_lot")
        t &= trades["boundary_ms"] == boundary
        assert np.array_equal(forecasts["signal_ms"][f], trades["signal_ms"][t])
        sims = p.validation_simulations if period == VALIDATION else p.economic_simulations
        mean = next(s.expiry_mean for s in sims[family].one_lot if s.expiry_mean.boundary_ms == boundary)
        return {
            "edge": forecasts["p_upper"][f] - forecasts["p_lower"][f],
            "expiry": forecasts["p_expiry"][f],
            "distance": trades["distance_pips"][t],
            "cost": trades["cost_pips"][t],
            "mean": mean.mean_pips,
        }

    eco_boundary = np.unique(trades["boundary_ms"][trades["period"] == ECONOMIC])[0]
    boundaries = np.unique(trades["boundary_ms"][trades["period"] == VALIDATION])
    for family in FAMILIES:
        economic = factors(ECONOMIC, family, eco_boundary)
        for label, pick in (("rango", by_rank), ("a caso", drawn)):
            for direction in ("avanti", "indietro"):
                rows, weights = [], []
                for boundary in boundaries:
                    quarter = factors(VALIDATION, family, boundary)
                    pair = (quarter, economic) if direction == "avanti" else (economic, quarter)
                    rows.append(decomposition(*pair, pick))
                    weights.append(len(quarter["cost"]))
                w = np.array(weights) / sum(weights)
                mean = {f: 100 * sum(k * r[1][f] for k, r in zip(w, rows)) for f in FACTORS}
                ends = [100 * float(np.dot(w, [r[k] for r in rows])) for k in (0, 2, 3)]
                span = {f: [round(100 * float(np.dot(w, [r[k][f] for r in rows])), 1) for k in (4, 5)] for f in FACTORS}
                print(family, label, direction, "da %.3f%% legame %.3f a %.3f%%" % tuple(ends), end=" ")
                print({f: round(v, 3) for f, v in mean.items()}, "min/max", span)
    print(f"scomposizioni {time.perf_counter() - started:.0f} s")

    for period, source in sources.items():
        b = source.searchable_barriers
        for family in FAMILIES:
            t = (trades["period"] == period) & (trades["family"] == family)
            lot, account = t & (trades["simulation"] == "one_lot"), t & (trades["simulation"] == "account")
            at = np.searchsorted(b.signal_ms, trades["signal_ms"][lot])
            commission = 2 * commission_pips(b.mid2[at])
            spread = trades["cost_pips"][lot] - commission
            ev = np.maximum(trades["ev_long"][lot], trades["ev_short"][lot])
            flat = np.isfinite(ev)
            print(period, family, "liberi", flat.sum(), "positivi", (ev[flat] > 0).sum())
            print(
                "  senza spread", (ev + spread)[flat].__gt__(0).sum(), "spread medio", spread.mean().round(4), end=" "
            )
            print("minimo", spread.min().round(4), "senza commissioni", (ev + commission)[flat].__gt__(0).sum())
            kinds = {}
            for k in np.flatnonzero(account & (trades["decision"] == Decision.RISK)):
                s, row = int(trades["signal_ms"][k]), int(np.searchsorted(b.signal_ms, trades["signal_ms"][k]))
                direction = Direction.LONG if trades["choice"][k] == 1 else Direction.SHORT
                mid2, distance = int(b.mid2[row]), float(trades["distance_pips"][k])
                entry = entry_quote(source.ticks, s, mid2, distance, direction)
                other = entry.mid2 - entry.price  # il prezzo opposto si ricava dal mid del tick
                bid, ask = (other, entry.price) if direction == Direction.LONG else (entry.price, other)
                volumes = volume_spec_at(p.volume_specs, entry.ms).volumes()
                losses = estimated_loss_eur(bid, ask, mid2, distance, direction, volumes)
                kind = "minimo sopra 11" if losses[0] > 11 else "massimo sotto 9" if losses[-1] < 9 else "fra due passi"
                kinds.setdefault(kind, []).append(distance)
            print("  rischio", {k: (len(v), round(min(v), 1), round(max(v), 1)) for k, v in kinds.items()})
    print("riscontri: media, media dei rapporti, rapporto delle medie; ore 16; long e short; mesi")
    for period in sources:
        for family in FAMILIES:
            for simulation in ("one_lot", "account"):
                own = (trades["period"] == period) & (trades["family"] == family) & (trades["simulation"] == simulation)
                own &= trades["known"]
                pips, distance = trades["net_pips"][own], trades["distance_pips"][own]
                entry, short = trades["entry_ms"][own], trades["choice"][own] == -1
                at_16 = entry // 3_600_000 % 24 == 16
                month = entry.astype("datetime64[ms]").astype("datetime64[M]")
                means = [pips.mean(), (pips / distance).mean(), pips.sum() / distance.sum()]
                print(period, family, simulation, [round(float(v), 4) for v in means], end=" ")
                print(int(at_16.sum()), int((at_16 & short).sum()), round(float(pips[at_16].sum()), 2), end=" ")
                print(round(float(pips[~short].sum()), 2), round(float(pips[short].sum()), 2), end=" ")
                print({str(m): round(float(pips[month == m].sum()), 2) for m in np.unique(month)})
    print(f"totale {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
