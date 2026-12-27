"""Confronti predittivi dell'issue #57 sui dati reali (ADR 0027): scrive i soli aggregati.

Legge la `Pipeline` (tutti gli addestramenti dalla cache), forma le tabelle di
`forex_prediction.predictive_comparisons` e le scrive in `artifacts/issue57/results.md`, fuori da git. Nessun
rendimento, nessun record individuale. Si ferma se i Brier dei riferimenti e dei modelli non sono quelli del test
predittivo registrato.

Uso: `uv run python scripts/predictive_comparisons.py`
"""

import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime

from forex_prediction.analysis_archive import fitted_forecasts, revision, validation_forecasts
from forex_prediction.blocks import BLOCK_WEEKS, N_RESAMPLES, SEED
from forex_prediction.brier import ECONOMIC_BOUNDARIES, QUARTER_STARTS_UTC, TEST_BOUNDARIES
from forex_prediction.candidate_models import SECONDARY_CANDIDATES, model_key
from forex_prediction.paths import CACHE_DIR, DATASET_DIR, PROJECT_ROOT
from forex_prediction.predictive_comparisons import (
    BAND,
    OVERALL,
    RETROSPECTIVE,
    SECONDARY,
    SELECTION,
    AlignedScores,
    aligned_scores,
    band_table,
    comparison_table,
    pair_comparisons,
    reference_forecasts,
    score_table,
)
from forex_prediction.predictive_test import REFERENCE_KEYS, PredictiveTest, predictive_counts
from forex_prediction.reconcile import Pipeline
from forex_prediction.version_choice import FAMILIES
from forex_prediction.walkforward import markdown_table

BIN_COUNTS = (5, 3, 10)  # cinque classi il confronto principale, tre e dieci la sensibilità
PREDICTIVE = "Predictive test"
OUTPUT = PROJECT_ROOT / "artifacts" / "issue57" / "results.md"


def period_section(
    title: str, source: Pipeline, boundaries: list[int], models: dict, trend_pairs: list, planned: tuple[int, ...]
) -> tuple[list[str], AlignedScores]:
    """Righe di un periodo (conteggi, Brier, confronti, fasce, celle) e i punteggi da cui nascono."""
    references, cells = reference_forecasts(source.outcomes, source.features.distance_pips, boundaries, BIN_COUNTS)
    scores = aligned_scores({**models, **references}, boundaries)
    comparisons = pair_comparisons(scores, title == PREDICTIVE, trend_pairs, planned)
    c = predictive_counts(source.outcomes, [boundaries[0], boundaries[-1]])
    rows = [
        [
            cell.name,
            datetime.fromtimestamp(cell.boundary_ms / 1000, UTC).date().isoformat(),
            str(cell.distinct_edges),
            str(cell.smallest_cell),
        ]
        for cell in cells
    ]
    lines = ["", f"## {title}", ""]
    lines += [f"Evaluable {c.evaluable}, outcomes {c.outcomes}, indeterminate excluded {c.indeterminate}.", ""]
    lines += [score_table(scores), "", comparison_table(comparisons), "", band_table(scores), ""]
    lines += markdown_table(["Reference", "Boundary", "Distinct edges", "Smallest evaluated cell"], rows)
    return lines, scores


def economic_section() -> list[str]:
    """Le date economiche: non dipendono dagli altri periodi, quindi girano in un processo a parte.

    I due processi usano la stessa cache senza pestarsi: questo legge e scrive solo la famiglia `economic`, l'altro le
    altre quattro, e ogni famiglia ha i propri file (`training_cache`).
    """
    p = Pipeline(DATASET_DIR, cache_root=CACHE_DIR)
    models = fitted_forecasts(p.economic_fits)
    return period_section("Economic dates", p.economic, ECONOMIC_BOUNDARIES, models, [], ())[0]


def ranking_section(test: PredictiveTest, scores: AlignedScores) -> list[str]:
    """La classifica originale; `SystemExit` se un Brier non è identico a quello del test predittivo."""
    names = {**{key: key for key in test.fits}, OVERALL: REFERENCE_KEYS[0], BAND: REFERENCE_KEYS[1]}
    for name, key in names.items():
        if float(scores.errors[name].mean()) != test.brier[key]:
            raise SystemExit(f"{name}: Brier diverso da quello del test predittivo")
    rows = [[str(place), key, repr(brier)] for place, key, brier in test.ranking]
    return ["", "## Ranking", "", *markdown_table(["Place", "Candidate", "Brier"], rows)]


def main() -> None:
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=1) as pool:
        economic = pool.submit(economic_section)
        p = Pipeline(DATASET_DIR, cache_root=CACHE_DIR)
        planned = p.trend_choice.duration.durations
        trends = [(f, model_key(f, "base", p.trend_choice), model_key(f, "trend", p.trend_choice)) for f in FAMILIES]
        selection = [(base, trend, SELECTION) for _, base, trend in trends]
        secondary = [
            (base, trend, SECONDARY if (f, "trend") in SECONDARY_CANDIDATES else RETROSPECTIVE)
            for f, base, trend in trends
        ]
        validation, _ = period_section("Validation", p, QUARTER_STARTS_UTC, validation_forecasts(p), selection, planned)
        predictive, scores = period_section(
            PREDICTIVE, p.predictive, TEST_BOUNDARIES, fitted_forecasts(p.predictive_test.fits), secondary, planned
        )
        ranking = ranking_section(p.predictive_test, scores)
        sections = [*validation, *ranking, *predictive, *economic.result()]
    head = f"Revision {revision()}; {N_RESAMPLES} draws, seed {SEED}, blocks of {BLOCK_WEEKS} weeks; planned {planned}."
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Issue 57 predictive comparisons", "", head, *sections]
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"scritto {OUTPUT.relative_to(PROJECT_ROOT)} in {time.perf_counter() - started:.0f} s")


if __name__ == "__main__":
    main()
