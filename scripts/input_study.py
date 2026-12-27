"""Contributo delle feature e tenuta fra i semi della MLP sui dati reali (issue #59 e #60): scrive i soli aggregati.

Legge l'archivio comune (`FORECASTS`) e quello delle combinazioni (`STUDY`), forma le tabelle di
`forex_prediction.input_tables` e le scrive in `artifacts/issue59/results.md`, fuori da git. Nessun modello si
addestra. Si ferma, senza scrivere, se con tutte le feature e il seme originale le previsioni non sono identiche bit
per bit a quelle dell'archivio comune, oppure se segnali, Brier o parametri scelti non sono quelli di
`tests/expected_issue2.json`.

Uso: `uv run python scripts/input_study.py`, dopo `uv run python scripts/build_input_study.py`
"""

import json
import time

from forex_prediction import blocks
from forex_prediction.analysis_archive import ECONOMIC, FORECASTS, PREDICTIVE, VALIDATION, read_archive, revision
from forex_prediction.brier import utc_ms
from forex_prediction.calibration_tables import (
    PERIOD_BOUNDARIES,
    difference_table,
    direction_comparison,
    direction_table,
    even_comparison,
    outcome_counts,
    period_scores,
    restricted,
    titled,
    utc_day,
    utc_end,
)
from forex_prediction.feature_subsets import INPUT_SETS, ZERO_DISTANCE
from forex_prediction.input_study import SEEDS, STUDY, StudyKey, read_study, study_scores
from forex_prediction.input_study_checks import FULL, problems

# Riesportata: i riferimenti esistenti la leggono da questo script.
from forex_prediction.input_study_checks import recorded_briers as recorded_briers
from forex_prediction.input_tables import (
    below_reference,
    boundary_samples,
    case_table,
    grid_table,
    score_grid,
    seed_table,
    spans,
)
from forex_prediction.mlp import SEED
from forex_prediction.parallel import training_map
from forex_prediction.paths import EXPECTED_ISSUE2, PROJECT_ROOT
from forex_prediction.predictive_comparisons import (
    BAND,
    RETROSPECTIVE,
    AlignedScores,
    compare,
    comparison_table,
)
from forex_prediction.version_choice import FAMILIES

OUTPUT = STUDY.with_name("results.md")
TITLES = {VALIDATION: "Validation", PREDICTIVE: "Predictive test", ECONOMIC: "Economic period"}
_, *REDUCED = INPUT_SETS
PAIRS = [(reduced, FULL) for reduced in REDUCED]
CONTROL_PAIRS = [(ZERO_DISTANCE, FULL), ("without distance", ZERO_DISTANCE)]
APRIL_HALVES = [("2025-04-01", "2025-04-16"), ("2025-04-16", "2025-05-01")]


def input_section(job: tuple[str, dict[str, AlignedScores], AlignedScores]) -> list[str]:
    """Issue #59, un periodo: Brier per combinazione, poi differenze e direzione di ogni famiglia; seme 42."""
    period, families, original = job
    scores = families[FAMILIES[0]]
    band = float(original.errors[BAND].mean())
    below = below_reference(families, band)
    lines = ["", f"## {TITLES[period]}", ""]
    lines.append(
        f"Boundaries {', '.join(utc_day(b) for b in scores.boundaries[:-1])}; end {utc_end(scores.boundaries[-1])} "
        f"(excluded). Evaluable signals {len(scores.labels)}; upper first, lower first, expiry "
        f"{outcome_counts(scores.labels)}."
    )
    lines += titled("Mean Brier", score_grid(families))
    lines += ["", f"Hour-band reference {band!r}. Combinations below it: {len(below)} ({'; '.join(below) or 'none'})."]
    parts = {family: spans(period, s) for family, s in families.items()}
    for name in list(parts[FAMILIES[0]])[1:]:
        quarter = {family: found[name] for family, found in parts.items()}
        signals = len(quarter[FAMILIES[0]].labels)
        lines += titled(f"Mean Brier, {name} ({signals} signals)", score_grid(quarter))
    for family, s in families.items():
        differences = [compare(s, reduced, full, RETROSPECTIVE) for reduced, full in PAIRS]
        lines += titled(f"{family}: Brier, reduced minus full inputs", comparison_table(differences))
        lines += titled(f"{family}: direction", direction_table(s))
        direction = [direction_comparison(s, reduced, full) for reduced, full in PAIRS]
        lines += titled(f"{family}: direction Brier, reduced minus full inputs", difference_table(direction, 5))
        even = [even_comparison(s, name) for name in INPUT_SETS]
        lines += titled(f"{family}: direction Brier, 50/50 minus inputs", difference_table(even, 5))
    return lines


def seed_section(networks: dict[str, dict[int, AlignedScores]]) -> list[str]:
    """Issue #60: Brier e aumenti per seme in ogni trimestre e periodo, casi positivi e controllo a zero."""
    boundaries = boundary_samples(networks)
    pairs = PAIRS + CONTROL_PAIRS
    lines = ["", "## MLP seeds", ""]
    lines.append("Every difference uses the network with the full inputs, or the control, of the same seed.")
    groups = {"Seed and period": list(networks.values()), "Seed and training boundary": list(boundaries.values())}
    lines += titled("Positive differences over all cases", case_table(groups, pairs))
    for name, by_seed in (networks | boundaries).items():
        signals = len(by_seed[SEED].labels)
        lines += titled(f"Mean Brier by seed, {name} ({signals} signals)", score_grid(by_seed))
        lines += titled(f"Differences by seed, {name}", seed_table(by_seed, pairs))
    for period, by_seed in networks.items():
        control = [compare(by_seed[SEED], left, right, RETROSPECTIVE) for left, right in CONTROL_PAIRS]
        lines += titled(f"Zero-distance control, seed {SEED}, {period}", comparison_table(control))
    return lines


def april_section(by_seed: dict[int, AlignedScores]) -> list[str]:
    """Le due metà di aprile 2025: solo segnali e Brier per seme, l'analisi è del ticket #61."""
    lines = ["", "## April 2025 halves, MLP"]
    for first, end in APRIL_HALVES:
        start_ms, end_ms = utc_ms(f"{first}T00:00:00"), utc_ms(f"{end}T00:00:00")
        half = {seed: restricted(scores, start_ms, end_ms) for seed, scores in by_seed.items()}
        title = f"From {first} to {end} (excluded), {len(half[SEED].labels)} signals"
        lines += titled(title, score_grid(half))
    return lines


def main() -> None:
    started = time.perf_counter()
    try:
        forecast_commit, forecasts = read_archive(FORECASTS)
        study_commit, parameters, study = read_study(STUDY)
    except FileNotFoundError as error:
        raise SystemExit(
            f"{error}\nRilancia `scripts/build_analysis_archive.py` o `scripts/build_input_study.py`."
        ) from error
    except ValueError as error:  # archivio vecchio: il messaggio dice già quale script rilanciare
        raise SystemExit(str(error)) from error
    originals = {period: period_scores(forecasts, period) for period in TITLES}
    families, networks = {}, {}
    for period, bounds in PERIOD_BOUNDARIES.items():
        families[period] = {
            f: study_scores(study, period, bounds, {name: StudyKey(f, name, SEED) for name in INPUT_SETS})
            for f in FAMILIES
        }
        networks[period] = {
            seed: study_scores(
                study, period, bounds, {name: StudyKey("mlp", name, seed) for name in (*INPUT_SETS, ZERO_DISTANCE)}
            )
            for seed in SEEDS
        }
    expected = json.loads(EXPECTED_ISSUE2.read_text(encoding="utf-8"))
    if found := problems(expected, parameters, originals, families):
        raise SystemExit("\n".join(["Valori diversi da quelli attesi, nessun file scritto:", *found]))
    with training_map(len(TITLES)) as mapper:
        sections = list(mapper(input_section, [(period, families[period], originals[period]) for period in TITLES]))
    lines = [
        "# Issues 59 and 60: input sets and MLP seeds",
        "",
        f"Revision {revision()}; forecast archive written by commit {forecast_commit}; "
        f"study archive written by commit {study_commit}.",
        f"{blocks.N_RESAMPLES} draws, seed {blocks.SEED}, blocks of {blocks.BLOCK_WEEKS} weeks "
        "within quarters, not stratified.",
        "Commands: `uv run python scripts/build_input_study.py`, then `uv run python scripts/input_study.py`. Every "
        "comparison is retrospective and exploratory, with no correction for multiple comparisons. A positive "
        "difference means that removing the inputs makes the score worse.",
        "With all inputs and seed 42 the nine forecast series are bit-for-bit those of the common archive; signals, "
        "selected parameters and recorded Brier scores match `tests/expected_issue2.json`.",
    ]
    lines += titled("Selected parameters and their starting grids", grid_table(parameters))
    lines += [line for section in sections for line in section]
    lines += seed_section(networks) + april_section(networks[VALIDATION])
    seconds = time.perf_counter() - started
    OUTPUT.write_text("\n".join([*lines, "", f"Run time {seconds:.0f} s."]) + "\n", encoding="utf-8", newline="\n")
    print(f"scritto {OUTPUT.relative_to(PROJECT_ROOT)} in {seconds:.0f} s")


if __name__ == "__main__":
    main()
