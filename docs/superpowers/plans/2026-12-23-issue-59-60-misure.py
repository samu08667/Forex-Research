"""Misure preliminari del piano delle issue #59 e #60: durata degli addestramenti e cifre esplorative già scritte.

Addestra le 24 combinazioni di famiglia e insieme di feature e le reti con i semi 42-46, controllo con distanza a
zero compreso, nei tre periodi. Stampa solo aggregati: tempi, identità con l'archivio delle versioni complete, Brier
del seme 42, aumenti medi sui cinque semi (le cifre di `docs/research/research-plan.md`, sezione 3.5), tocchi con
somma nulla, aprile 2025 diviso in due. Non scrive file.

Uso: `uv run python docs/superpowers/plans/2026-12-23-issue-59-60-misure.py`
"""

import time

import numpy as np

from forex_prediction.analysis_archive import FORECASTS, read_archive, revision
from forex_prediction.brier import signal_errors, utc_ms
from forex_prediction.calibration import direction_errors, sides
from forex_prediction.calibration_tables import PERIOD_BOUNDARIES, period_scores
from forex_prediction.feature_subsets import INPUT_SETS, ZERO_DISTANCE, subset_forecast
from forex_prediction.parallel import training_map, training_workers
from forex_prediction.paths import DATASET_DIR
from forex_prediction.reconcile import Pipeline
from forex_prediction.training_cache import default_cache_root
from forex_prediction.version_choice import FAMILIES, selected_run

SEEDS = (42, 43, 44, 45, 46)
APRIL = [utc_ms(f"2025-{day}T00:00:00") for day in ("04-01", "04-16", "05-01")]


def timed(job):
    """Una previsione e i secondi del suo addestramento."""
    started = time.perf_counter()
    found = subset_forecast(*job)
    return found, time.perf_counter() - started


def main() -> None:
    print("commit", revision())
    started = time.perf_counter()
    p = Pipeline(DATASET_DIR, cache_root=default_cache_root(), workers=training_workers())
    samples = {"validation": p, "predictive": p.predictive, "economic": p.economic}
    parameters = {f: selected_run(f, "base", p.logistic, p.boosting, p.mlp).parameters for f in FAMILIES}
    data = {name: (sample.features, sample.outcomes) for name, sample in samples.items()}
    print(parameters, f"dati pronti in {time.perf_counter() - started:.0f} s")
    keys = [(f, s, 42) for f in FAMILIES for s in INPUT_SETS]
    keys += [
        ("mlp", s, seed)
        for seed in SEEDS
        for s in (*INPUT_SETS, ZERO_DISTANCE)
        if (s, seed) not in {(name, 42) for name in INPUT_SETS}
    ]
    # Un lavoro per confine di addestramento, i più lunghi (il boosting) per primi.
    jobs = {
        (period, family, name, seed, k): (*data[period], family, name, parameters[family], bounds[k : k + 2], seed)
        for family, name, seed in sorted(keys, key=lambda key: key[0] != "boosting")
        for period, bounds in PERIOD_BOUNDARIES.items()
        for k in range(len(bounds) - 1)
    }
    started = time.perf_counter()
    with training_map(training_workers()) as run:
        parts = dict(zip(jobs, run(timed, jobs.values())))
    print(f"{len(jobs)} addestramenti, {training_workers()} processi: {time.perf_counter() - started:.0f} s")
    for f in FAMILIES:
        seconds = [value for key, (_, value) in parts.items() if key[1] == f]
        print(f"  {f}: {len(seconds)} addestramenti, somma {sum(seconds):.0f} s, massimo {max(seconds):.1f} s")
    found = {}
    for period, bounds in PERIOD_BOUNDARIES.items():
        for key in keys:
            pieces = [parts[(period, *key, k)][0] for k in range(len(bounds) - 1)]
            found[(period, *key)] = tuple(np.concatenate(column) for column in zip(*pieces))
    _, columns = read_archive(FORECASTS)
    brier, errors = {}, {}
    for key, (_, labels, probabilities) in found.items():
        errors[key] = signal_errors(probabilities, labels)
        brier[key] = errors[key].mean()
    for period in data:
        original = period_scores(columns, period)
        same = [
            np.array_equal(found[period, f, "all inputs", 42][0], original.signal_ms)
            and np.array_equal(found[period, f, "all inputs", 42][1], original.labels)
            and np.array_equal(found[period, f, "all inputs", 42][2], original.probabilities[f])
            for f in FAMILIES
        ]
        print(period, len(original.labels), "segnali; complete identiche all'archivio:", same)
        band = original.errors["band"].mean()
        print(
            "  riferimento per fascia",
            repr(float(band)),
            "combinazioni sotto:",
            sum(brier[period, f, s, 42] < band for f in FAMILIES for s in INPUT_SETS),
        )
        for s in INPUT_SETS:
            print("  ", s, " / ".join(f"{brier[period, f, s, 42]:.5f}" for f in FAMILIES))
        print("  ", ZERO_DISTANCE, f"{brier[period, 'mlp', ZERO_DISTANCE, 42]:.5f}")
        for s in list(INPUT_SETS)[1:]:
            print(
                f"   aumento medio sui semi, {s}:",
                f"{np.mean([brier[period, 'mlp', s, k] - brier[period, 'mlp', 'all inputs', k] for k in SEEDS]):+.5f}",
            )
        excluded = ties = 0
        for key, (_, labels, probabilities) in found.items():
            if key[0] == period:
                s = sides(probabilities, labels)
                excluded += int((s.touch & ~s.defined).sum())
                ties += int((s.touch & s.tied).sum())
        print("   tocchi con somma nulla:", excluded, "pareggi:", ties)
        _, labels, probabilities = found[period, "logistic", "recent prices and distance", 42]
        direction = np.nanmean(direction_errors(sides(probabilities, labels)))
        print("   direzione, prezzi recenti e distanza, logistica:", f"{direction:.5f}")
    for start, end in zip(APRIL[:-1], APRIL[1:]):
        signal_ms = found["validation", "mlp", "all inputs", 42][0]
        rows = (signal_ms >= start) & (signal_ms < end)
        print(
            "aprile",
            int(rows.sum()),
            [f"{errors['validation', 'mlp', s, 42][rows].mean():.5f}" for s in ("all inputs", "without distance")],
        )


if __name__ == "__main__":
    main()
