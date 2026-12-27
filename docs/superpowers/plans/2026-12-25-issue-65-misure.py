"""Misure per il piano della #65: precondizioni e periodo. Nessuna regola semplice viene simulata.

Controlla che le tre strategie originali si rifacciano con una chiamata diretta a `simulate_one_lot`, la stessa che
useranno le regole, e misura segnali, precondizione della regola oraria, ore di mercato aperto e blocchi.

Uso: `uv run python docs/superpowers/plans/2026-12-25-issue-65-misure.py`
"""

import json
import time
from dataclasses import replace

import numpy as np

from forex_prediction.analysis_archive import ECONOMIC, trade_columns
from forex_prediction.blocks import BLOCK_WEEKS, block_layout
from forex_prediction.brier import ECONOMIC_BOUNDARIES
from forex_prediction.candidates import DAY_MS
from forex_prediction.cost_sensitivity import column_differences
from forex_prediction.economic_test import economic_inputs
from forex_prediction.parallel import training_workers
from forex_prediction.paths import DATASET_DIR, EXPECTED_ISSUE2
from forex_prediction.reconcile import Pipeline
from forex_prediction.reconcile.core import run_stages
from forex_prediction.reconcile.economic_test import economic_test_stages
from forex_prediction.simple_rules import HOUR_MS
from forex_prediction.trade import rollover_instants, simulate_one_lot
from forex_prediction.training_cache import default_cache_root


def main():
    started = time.perf_counter()
    expected = json.loads(EXPECTED_ISSUE2.read_text(encoding="utf-8"))
    p = Pipeline(DATASET_DIR, cache_root=default_cache_root(), workers=training_workers())
    stages = run_stages(economic_test_stages(p, expected))
    print([(s.id, s.ok) for s in stages], f"{time.perf_counter() - started:.0f} s")

    test, sims = p.economic, p.economic_simulations
    b, rollovers = test.searchable_barriers, rollover_instants(test.sessions)
    inputs = {
        family: economic_inputs(fit, b.signal_ms, p.economic_expiry_means[fit.spec.version])
        for family, fit in p.economic_fits.items()
    }
    first = next(iter(inputs.values()))
    same = all(np.array_equal(i.rows, first.rows) and i.expiry_mean == first.expiry_mean for i in inputs.values())
    versions = {family: fit.spec.version for family, fit in p.economic_fits.items()}
    print(f"versioni {versions}, stessi segnali e stessa media a scadenza: {same}")
    for family, own in inputs.items():
        again = simulate_one_lot(test.ticks, b.take(own.rows), own.probabilities, own.expiry_mean, rollovers)
        redone = trade_columns(ECONOMIC, replace(sims[family], one_lot=[again]), b)
        different = column_differences(trade_columns(ECONOMIC, sims[family], b), redone)
        print(f"{family}: ingressi {again.entries}, ignoti {again.unknown}, colonne diverse {different}")

    signals = b.take(first.rows)
    mean, cost = first.expiry_mean.mean_pips, signals.cost_pips
    print(
        f"segnali {len(signals)}, media a scadenza {mean:.7f} pip, costo stimato minimo {cost.min():.4f}, "
        f"segnali con |media| > costo {int((abs(mean) > cost).sum())}, "
        f"distanza/costo minimo {(signals.distance_pips / cost).min():.4f}"
    )
    minute = signals.signal_ms % DAY_MS - 16 * HOUR_MS
    hour = (minute >= 0) & (minute < HOUR_MS)
    per_day = np.unique(signals.signal_ms[hour] // DAY_MS, return_counts=True)[1]
    print(f"segnali 16:00-16:59 {int(hour.sum())} in {len(per_day)} giorni, per giorno {np.unique(per_day).tolist()}")

    start, end = ECONOMIC_BOUNDARIES
    opening = np.array([(s.open_ms, s.close_ms) for s in test.sessions])
    print(f"sessioni ordinate e disgiunte: {bool((opening[1:, 0] >= opening[:-1, 1]).all())}")
    inside = np.maximum(np.minimum(opening[:, 1], end) - np.maximum(opening[:, 0], start), 0)
    print(f"sessioni nel periodo {int((inside > 0).sum())}, ore di mercato aperto {inside.sum() / HOUR_MS:.4f}")
    print("blocchi per durata", {w: len(block_layout(ECONOMIC_BOUNDARIES, w).start_ms) for w in BLOCK_WEEKS})
    print(f"totale {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
