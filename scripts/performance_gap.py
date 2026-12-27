"""Divario fra validazione e test predittivo della MLP contro la fascia oraria (issue #61): scrive i soli aggregati.

Legge l'archivio comune (`FORECASTS`) e quello delle combinazioni (`STUDY`), forma le tabelle di
`forex_prediction.performance_gap_tables` e le scrive in `artifacts/issue61/results.md`, fuori da git. Nessun modello
si addestra. Si ferma, senza scrivere, se esiti, segnali, parametri o Brier non sono quelli di
`tests/expected_issue2.json`, o se le serie a seme 42 non sono identiche bit per bit nei due archivi.

Uso: `uv run python scripts/performance_gap.py`, dopo `scripts/build_analysis_archive.py` e
`scripts/build_input_study.py`
"""

import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from forex_prediction.analysis_archive import (
    ECONOMIC,
    FORECASTS,
    PREDICTIVE,
    VALIDATION,
    Columns,
    read_archive,
    revision,
)
from forex_prediction.blocks import BLOCK_WEEKS, N_RESAMPLES
from forex_prediction.blocks import SEED as DRAW_SEED
from forex_prediction.brier import QUARTER_STARTS_UTC
from forex_prediction.calibration import non_overlapping
from forex_prediction.calibration_tables import PERIOD_BOUNDARIES, period_scores, restricted, selected_rows, titled
from forex_prediction.distance_references import distance_edges
from forex_prediction.input_study import SEEDS, STUDY, StudyKey, read_study, study_scores
from forex_prediction.input_study_checks import FULL, band_problems, outcome_problems, problems
from forex_prediction.input_tables import seed_table, spans
from forex_prediction.mlp import SEED
from forex_prediction.paths import EXPECTED_ISSUE2, PROJECT_ROOT
from forex_prediction.performance_gap import (
    MLP,
    N_THIRDS,
    WITHOUT_DISTANCE,
    GapSample,
    cut_groups,
    gap_sample,
    hour_groups,
    month_groups,
)
from forex_prediction.performance_gap_sensitivity import (
    APRIL_END_MS,
    APRIL_MIDDLE_MS,
    APRIL_START_MS,
    contribution_interval,
    in_april,
    overlaps,
    score_change,
    selected_groups,
)
from forex_prediction.performance_gap_tables import (
    april_table,
    change_table,
    division_table,
    period_table,
    phase_share_table,
    phase_table,
    profile_table,
    quarter_groups,
    reversal_table,
    share_table,
    side_table,
    third_table,
)
from forex_prediction.predictive_comparisons import (
    BAND,
    OVERALL,
    RETROSPECTIVE,
    AlignedScores,
    compare,
    comparison_table,
)
from forex_prediction.version_choice import FAMILIES

OUTPUT = PROJECT_ROOT / "artifacts" / "issue61" / "results.md"
TITLES = {VALIDATION: "Validation", PREDICTIVE: "Predictive test", ECONOMIC: "Economic dates"}
WITHOUT_APRIL = "Validation without April 2025"
FIRST_HALF, SECOND_HALF, APRIL = "1 to 15 April 2025", "16 to 30 April 2025", "April 2025"
APRIL_SPANS = {
    FIRST_HALF: (APRIL_START_MS, APRIL_MIDDLE_MS),
    SECOND_HALF: (APRIL_MIDDLE_MS, APRIL_END_MS),
    APRIL: (APRIL_START_MS, APRIL_END_MS),
}
NETWORKS = (MLP, WITHOUT_DISTANCE)

Networks = dict[str, dict[int, GapSample]]  # periodo, poi seme


def _scores(by_seed: dict[int, GapSample]) -> dict[int, AlignedScores]:
    return {seed: sample.scores for seed, sample in by_seed.items()}


def division_section(samples: dict[str, GapSample]) -> list[str]:
    """Trimestri, mesi e ore di ogni periodo; per la validazione anche le due metà."""
    lines = ["", "## Differences over time"]
    for period, sample in samples.items():
        signal_ms = sample.scores.signal_ms
        parts = [("Quarter", quarter_groups(signal_ms, period), False)]
        if period == VALIDATION:
            parts.append(("Half", cut_groups(signal_ms, QUARTER_STARTS_UTC[::2]), False))
        parts += [("Month", month_groups(signal_ms), False), ("UTC hour", hour_groups(signal_ms), True)]
        for kind, groups, with_weeks in parts:
            lines += titled(f"{TITLES[period]}, by {kind}", division_table(kind, sample, groups, with_weeks))
    return lines


def profile_section(samples: dict[str, GapSample]) -> list[str]:
    """Volatilità, distanza ed esiti di periodi, trimestri, aprile e sue metà."""
    rows = []
    for period, sample in samples.items():
        rows.append((TITLES[period], sample, np.ones(len(sample.scores.labels), dtype=bool)))
        groups = quarter_groups(sample.scores.signal_ms, period)
        rows += [(f"{TITLES[period]}, {label}", sample, mask) for label, mask in groups]
    validation = samples[VALIDATION]
    signal_ms = validation.scores.signal_ms
    for label, (start, end) in APRIL_SPANS.items():
        rows.append((label, validation, (signal_ms >= start) & (signal_ms < end)))
    return titled("Volatility, distance and outcomes", profile_table(rows))


def third_section(samples: dict[str, GapSample], edges: np.ndarray) -> list[str]:
    """I terzi con i bordi della validazione, applicati senza cambiarli al test predittivo."""
    lines = ["", "## Thirds of barrier distance", ""]
    lines.append(
        f"Edges {', '.join(f'{edge:.2f}' for edge in edges)} pips, from all validation distances and unchanged on the "
        "predictive test. This is a retrospective split, not the reference bins computed on training data only."
    )
    for period in (VALIDATION, PREDICTIVE):
        lines += titled(f"{TITLES[period]}, thirds", third_table(samples[period], edges))
    return lines


def sensitivity_section(samples: dict[str, GapSample], edges: np.ndarray) -> list[str]:
    """Quote, intervalli, punteggio senza aprile, finestre non sovrapposte e fasi."""
    validation = samples[VALIDATION].scores
    groups = selected_groups(samples[VALIDATION], edges)
    without_april = selected_rows(validation, ~in_april(validation.signal_ms))
    full = {
        TITLES[VALIDATION]: validation,
        WITHOUT_APRIL: without_april,
        TITLES[PREDICTIVE]: samples[PREDICTIVE].scores,
    }
    kept = {
        label: non_overlapping(scores.signal_ms, np.ones(len(scores.labels), dtype=bool))
        for label, scores in full.items()
    }
    thin = {label: selected_rows(scores, kept[label]) for label, scores in full.items()}
    thin_groups = [(label, mask[kept[TITLES[VALIDATION]]]) for label, mask in groups]
    lines = ["", "## Shares of the net validation difference", ""]
    lines.append("The groups were chosen after seeing the results. They overlap, so their shares must not be added.")
    lines += titled("Selected groups", share_table(validation, groups))
    lines += titled("Intersections", share_table(validation, overlaps(groups)))
    lines += titled("Selected groups, non-overlapping windows", share_table(thin[TITLES[VALIDATION]], thin_groups))
    lines += titled("Selected groups, 17 thinning phases", phase_share_table(validation, groups))
    lines += ["", "## Scores without April and without overlapping windows", ""]
    lines.append("April is removed from scoring only. The networks are not retrained.")
    lines += titled("All signals", period_table(full))
    lines += titled("Non-overlapping four-hour windows", period_table(thin))
    lines += titled("17 thinning phases", phase_table(full))
    lines += ["", "## Block intervals"]
    for note, chosen in (
        ("all signals", full | {TITLES[ECONOMIC]: samples[ECONOMIC].scores}),
        ("non-overlapping windows", thin),
    ):
        for label, scores in chosen.items():
            table = comparison_table([compare(scores, BAND, MLP, RETROSPECTIVE)])
            lines += titled(f"{label}, {note}: Brier, band minus MLP", table)
    for label, mask in groups:
        table = comparison_table([contribution_interval(validation, MLP, mask)])
        lines += titled(f"Contribution of {label} to the validation difference", table)
    return lines


def april_section(by_seed: dict[int, AlignedScores]) -> list[str]:
    """Aprile e le sue metà per seme, l'inversione e i tocchi per lato chiamato a seme 42."""
    parts = {
        label: {seed: restricted(scores, start, end) for seed, scores in by_seed.items()}
        for label, (start, end) in APRIL_SPANS.items()
    }
    lines = ["", "## April 2025 by seed"]
    for label, found in parts.items():
        lines += titled(label, april_table(found))
    lines += titled("Reversal between the halves", reversal_table(parts[FIRST_HALF], parts[SECOND_HALF]))
    lines += titled(f"April 2025 by side called by the MLP, seed {SEED}", side_table(parts[APRIL][SEED]))
    return lines


def change_section(networks: Networks) -> list[str]:
    """Variazioni di fascia e reti fra i periodi e fra le metà di aprile; il riferimento principale ha una riga."""
    validation, predictive = _scores(networks[VALIDATION]), _scores(networks[PREDICTIVE])
    lines = ["", "## Changes in the reference and in the networks", ""]
    lines.append("Second sample minus first. This is arithmetic, not a cause: the observed outcomes change too.")
    changes = [
        (str(seed), name, score_change(validation[seed], predictive[seed], name)) for seed in SEEDS for name in NETWORKS
    ]
    changes.append(("none", OVERALL, score_change(validation[SEED], predictive[SEED], OVERALL)))
    lines += titled("Validation to predictive test", change_table(changes))
    halves = [
        {seed: restricted(scores, *APRIL_SPANS[label]) for seed, scores in validation.items()}
        for label in (FIRST_HALF, SECOND_HALF)
    ]
    changes = [
        (str(seed), name, score_change(halves[0][seed], halves[1][seed], name)) for seed in SEEDS for name in NETWORKS
    ]
    return lines + titled(f"{FIRST_HALF} to {SECOND_HALF}", change_table(changes))


def seed_section(networks: Networks) -> list[str]:
    """Il vantaggio sulla fascia di ogni rete e seme, nei periodi e nei trimestri di validazione."""
    lines = ["", "## Advantage over the band by seed", ""]
    lines.append("Five seeds on the same history are not five periods, so there is no interval over seeds.")
    for period, by_seed in networks.items():
        parts = {seed: spans(period, scores) for seed, scores in _scores(by_seed).items()}
        for name in parts[SEED]:
            label = TITLES[period] if name == period else f"{TITLES[period]}, {name}"
            found = {seed: part[name] for seed, part in parts.items()}
            lines += titled(f"{label}, by seed", seed_table(found, [(BAND, network) for network in NETWORKS]))
    return lines


def load[T](read: Callable[[Path], T], path: Path, script: str) -> T:
    """`read(path)`; se l'archivio manca o è vecchio esce dicendo quale script rilanciare."""
    try:
        return read(path)
    except FileNotFoundError as error:
        raise SystemExit(f"{path.name} manca: rilancia `uv run python scripts/{script}`") from error
    except ValueError as error:  # archivio vecchio: il messaggio dice già quale script rilanciare
        raise SystemExit(str(error)) from error


def check(forecasts: Columns, study: Columns, parameters: dict) -> None:
    """Esce con i problemi trovati se gli archivi non ridanno i valori registrati."""
    expected = json.loads(EXPECTED_ISSUE2.read_text(encoding="utf-8"))
    originals = {period: period_scores(forecasts, period) for period in TITLES}
    families = {
        period: {
            family: study_scores(study, period, PERIOD_BOUNDARIES[period], {FULL: StudyKey(family, FULL, SEED)})
            for family in FAMILIES
        }
        for period in TITLES
    }
    found = outcome_problems(expected, originals)
    found += problems(expected, parameters, originals, families)
    found += band_problems(expected, originals[PREDICTIVE])
    if found:
        raise SystemExit("\n".join(["Valori diversi da quelli attesi, nessun file scritto:", *found]))


def main() -> None:
    started = time.perf_counter()
    forecast_commit, forecasts = load(read_archive, FORECASTS, "build_analysis_archive.py")
    study_commit, parameters, study = load(read_study, STUDY, "build_input_study.py")
    check(forecasts, study, parameters)
    networks = {period: {seed: gap_sample(forecasts, study, period, seed) for seed in SEEDS} for period in TITLES}
    samples = {period: by_seed[SEED] for period, by_seed in networks.items()}
    edges = distance_edges(samples[VALIDATION].distance_pips, N_THIRDS)
    counts = ", ".join(f"{TITLES[period]} {len(sample.scores.labels)}" for period, sample in samples.items())
    lines = [
        "# Issue 61: validation and predictive test performance gap",
        "",
        f"Revision {revision()}; forecast archive written by commit {forecast_commit}; "
        f"study archive written by commit {study_commit}.",
        "Commands: `uv run python scripts/build_analysis_archive.py`, `uv run python scripts/build_input_study.py`, "
        "then `uv run python scripts/performance_gap.py`.",
        f"Sample: EUR/USD, evaluable signals only. {counts}.",
        f"MLP seeds {', '.join(map(str, SEEDS))}. Tables without a seed column use seed {SEED}.",
        f"{N_RESAMPLES} draws, seed {DRAW_SEED}, blocks of {', '.join(map(str, BLOCK_WEEKS))} weeks within the "
        "original period boundaries, not stratified.",
        "The quarter cuts inside the predictive test and the economic dates are descriptive only. They are neither "
        "training nor resampling boundaries.",
        "Every comparison is retrospective and exploratory, with no correction for multiple comparisons. A positive "
        "difference favors the MLP. Economic dates only diagnose the forecasts.",
    ]
    lines += titled("Periods", period_table({TITLES[period]: sample.scores for period, sample in samples.items()}))
    lines += division_section(samples) + profile_section(samples) + third_section(samples, edges)
    lines += sensitivity_section(samples, edges) + april_section(_scores(networks[VALIDATION]))
    lines += change_section(networks) + seed_section(networks)
    seconds = time.perf_counter() - started
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join([*lines, "", f"Run time {seconds:.0f} s."]) + "\n", encoding="utf-8", newline="\n")
    print(f"scritto {OUTPUT.relative_to(PROJECT_ROOT)} in {seconds:.0f} s")


if __name__ == "__main__":
    main()
