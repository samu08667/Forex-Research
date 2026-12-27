"""Prova sui dati reali due moduli comuni dei ticket #58-#66: `feature_subsets` e `block_draws`.

- `subset_forecast` con tutte le feature riaddestra le tre famiglie in versione base sui quattro trimestri di
  validazione: istanti, esiti e probabilità devono essere identici a quelli della configurazione selezionata.
- `block_draws`, `draw_means` e `draw_interval` rifanno gli intervalli delle sei serie economiche: devono essere
  uguali a quelli della `Pipeline`, che usa `block_interval`, e, arrotondati, a `tests/expected_issue2.json`.

I confronti sono esatti, senza tolleranze. Stampa solo aggregati ed esce con 0 se tutto coincide, altrimenti con 1
dopo aver stampato ogni differenza. Non scrive file, salvo la cache degli addestramenti se non è aggiornata.

Uso: `uv run python scripts/check_analysis_modules.py`
"""

import json
import sys
from dataclasses import astuple

import numpy as np

from forex_prediction.analysis_archive import revision
from forex_prediction.block_draws import block_draws, draw_interval, draw_means
from forex_prediction.blocks import BlockInterval, assign_blocks, block_layout
from forex_prediction.brier import ECONOMIC_BOUNDARIES, QUARTER_STARTS_UTC
from forex_prediction.feature_subsets import subset_forecast
from forex_prediction.parallel import training_workers
from forex_prediction.paths import DATASET_DIR, EXPECTED_ISSUE2
from forex_prediction.pip_blocks import known_series
from forex_prediction.predictive_comparisons import Forecast
from forex_prediction.reconcile import Pipeline
from forex_prediction.reconcile.core import interval_rows
from forex_prediction.reconcile.economic import pip_series
from forex_prediction.training_cache import default_cache_root
from forex_prediction.validation_simulations import ExecutedTrades
from forex_prediction.version_choice import FAMILIES, selected_run


def forecast_problems(found: Forecast, original: Forecast, signals: int) -> list[str]:
    """Differenze fra due previsioni, colonna per colonna, e fra il numero di segnali e quello registrato."""
    problems = [] if len(found[0]) == signals else [f"{len(found[0])} segnali, registrati {signals}"]
    for name, ours, theirs in zip(("istanti", "esiti", "probabilità"), found, original, strict=True):
        if ours.shape != theirs.shape:
            problems.append(f"{name}: forma {ours.shape} invece di {theirs.shape}")
        elif not np.array_equal(ours, theirs):
            rows = (ours != theirs).reshape(len(ours), -1).any(axis=1).sum()
            problems.append(f"{name}: {rows} righe diverse, differenza massima {np.abs(ours - theirs).max()}")
    return problems


def check_subsets(p: Pipeline, signals: int) -> list[str]:
    """Le previsioni di `subset_forecast` con tutte le feature contro quelle di validazione, per famiglia."""
    problems = []
    for family in FAMILIES:
        run = selected_run(family, "base", p.logistic, p.boosting, p.mlp)
        original = tuple(np.concatenate([q[column] for q in run.quarters]) for column in (1, 2, 3))
        found = subset_forecast(p.features, p.outcomes, family, "all inputs", run.parameters, QUARTER_STARTS_UTC)
        different = forecast_problems(found, original, signals)
        print(f"{family} {run.parameters}: {len(found[0])} segnali, {'DIVERSI' if different else 'identici'}")
        problems += [f"{family}: {text}" for text in different]
    return problems


def drawn_intervals(series: dict[str, ExecutedTrades], durations: tuple[int, ...]) -> dict[str, list[BlockInterval]]:
    """Gli intervalli di ogni serie da `block_draws`: per ogni durata una sola matrice di estrazioni per tutte."""
    found: dict[str, list[BlockInterval]] = {name: [] for name in series}
    for weeks in durations:
        layout = block_layout(ECONOMIC_BOUNDARIES, weeks)
        draws = block_draws(layout)
        for name, trades in series.items():
            entry_ms, pips = known_series(trades)
            means = draw_means(draws, pips, assign_blocks(layout, entry_ms))
            found[name].append(draw_interval(weeks, float(pips.mean()), means))
    return found


def check_draws(p: Pipeline, registered: dict[str, list]) -> list[str]:
    """Gli intervalli di `block_draws` contro quelli della `Pipeline` e quelli registrati, per serie."""
    original = p.economic_intervals
    drawn = drawn_intervals(pip_series(p.economic_simulations), p.pip_blocks.duration.durations)
    problems = []
    if not drawn.keys() == original.keys() == registered.keys():
        problems.append(f"serie diverse: {list(drawn)}, Pipeline {list(original)}, registrate {list(registered)}")
    for name, intervals in drawn.items():
        ours, theirs = [astuple(i) for i in intervals], [astuple(i) for i in original.get(name, ())]
        different = []
        if not np.array_equal(ours, theirs, equal_nan=True):  # un limite senza estrazioni definite è `nan`
            different.append(f"{name}: {ours}, Pipeline {theirs}")
        for label, observed, expected in zip(*interval_rows(name, intervals, registered.get(name, []), 4)):
            if observed != expected:
                different.append(f"{label}: {observed}, registrato {expected}")
        undefined = [i.undefined for i in intervals]
        print(f"{name}: estrazioni indefinite {undefined}, {'DIVERSO' if different else 'identico'}")
        problems += different
    return problems


def main() -> int:
    if not (DATASET_DIR / "manifest.json").is_file():
        print(f"dataset assente in {DATASET_DIR}: i dati sono privati e non inclusi in questa copia", file=sys.stderr)
        return 1
    commit = revision()
    expected = json.loads(EXPECTED_ISSUE2.read_text(encoding="utf-8"))
    p = Pipeline(DATASET_DIR, cache_root=default_cache_root(), workers=training_workers())
    problems = check_subsets(p, expected["experiment"]["totals"]["admitted"])
    problems += check_draws(p, expected["economic_criteria"]["intervals"])
    for text in problems:
        print(f"  {text}", file=sys.stderr)
    outcome = f"differenze: {len(problems)}" if problems else "tutto coincide"
    print(f"{outcome}; commit {commit}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
