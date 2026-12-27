"""Misure del Task 7 dell'issue #44: riproduzione al segnale sui due periodi di test, sui dati reali.

Per ogni periodo stampa gli istanti per categoria, le discrepanze (`format_difference`), lo scarto massimo delle
probabilità e la scansione delle esclusioni per lacuna (`GapScan`). Misura a parte l'addestramento (con le medie a
scadenza e la ricostruzione dei dati) e la riproduzione. La `Pipeline` è senza cache: lanciare lo script in un
processo da solo.

Uso: `$env:FOREX_NO_CACHE = '1'; uv run python docs/superpowers/plans/2026-12-11-issue-44-misure.py`
"""

import json
import time

from forex_prediction.paths import DATASET_DIR
from forex_prediction.reconcile import Pipeline, fmt
from forex_prediction.reconcile.replay import (
    format_difference,
    max_probability_gap,
    replay_counts,
    replay_differences,
    sample_table,
)


def timed(label: str, compute):
    """Valore di `compute()` e tempo in secondi stampato con `label`."""
    t0 = time.perf_counter()
    value = compute()
    print(f"tempo {label}: {time.perf_counter() - t0:.1f} s", flush=True)
    return value


p = Pipeline(DATASET_DIR)
periods = {
    "predittivo": (lambda: (p.predictive_test, p.predictive_expiry_means), lambda: p.predictive_replay),
    "economico": (lambda: (p.economic_fits, p.economic_expiry_means), lambda: p.economic_replay),
}
for title, (fit, replay) in periods.items():
    print(f"\n## Test {title}", flush=True)
    timed(f"addestramento, medie e dati ({title})", fit)
    r = timed(f"riproduzione ({title})", replay)
    print("\nIstanti per categoria:")
    print("\n".join(sample_table(r.sample, r.pairs)))
    for category, instants in r.sample.items():
        print(f"{category}: {[fmt(int(t)) for t in instants]}")
    differences = sorted(d for full, replayed in r.pairs for d in replay_differences(full, replayed))
    print(f"\nDiscrepanze: {len(differences)}")
    for d in differences:
        print(f"- {format_difference(d)}")
    print(f"\nScarto massimo delle probabilità: {max_probability_gap(r.pairs):.3g}")
    print(f"GapScan: esaminati {r.gaps.scanned}, ammessi {[fmt(t) for t in r.gaps.admitted]}")
    counts = replay_counts(r.sample, [replayed for _, replayed in r.pairs]) | {"gap_scanned": r.gaps.scanned}
    print("Conteggi:", json.dumps(counts, ensure_ascii=False))
