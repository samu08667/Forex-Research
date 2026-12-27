"""Movimento, direzione e calibrazione dell'issue #58 sui dati reali: scrive i soli aggregati.

Legge le previsioni dell'archivio privato (`analysis_archive.read_archive`), forma le tabelle di
`forex_prediction.calibration_tables` e le scrive in `artifacts/issue58/results.md`, fuori da git. Nessun modello si
addestra. Si ferma, senza scrivere, se segnali, esiti per periodo o contributo della scadenza del test predittivo
non sono quelli di `tests/expected_issue2.json`.

Uso: `uv run python scripts/calibration.py`
"""

import json
import time

from forex_prediction.analysis_archive import (
    ECONOMIC,
    FORECASTS,
    PREDICTIVE,
    VALIDATION,
    read_archive,
    revision,
)
from forex_prediction.blocks import BLOCK_WEEKS, N_RESAMPLES, SEED
from forex_prediction.brier import QUARTER_STARTS_UTC, utc_ms
from forex_prediction.calibration_tables import (
    class_table,
    confidence_table,
    difference_table,
    direction_table,
    fifth_table,
    frequency_table,
    matching_table,
    movement_table,
    outcome_counts,
    period_comparisons,
    period_scores,
    recorded_samples,
    restricted,
    selection_table,
    titled,
    utc_day,
    utc_end,
    window_table,
)
from forex_prediction.input_study_checks import outcome_problems
from forex_prediction.outcomes import Outcome
from forex_prediction.paths import EXPECTED_ISSUE2, PROJECT_ROOT
from forex_prediction.predictive_comparisons import BAND, OVERALL, AlignedScores, score_table
from forex_prediction.predictive_test import REFERENCE_KEYS, outcome_contributions
from forex_prediction.version_choice import FAMILIES

OUTPUT = PROJECT_ROOT / "artifacts" / "issue58" / "results.md"
PERIODS = {VALIDATION: "Validation", PREDICTIVE: "Predictive test", ECONOMIC: "Economic period"}
# I quattro trimestri di validazione. Il terzo, febbraio-aprile 2025, ha una sezione propria; aprile ne è l'ultimo mese.
QUARTERS = list(zip(QUARTER_STARTS_UTC[:-1], QUARTER_STARTS_UTC[1:]))
FEBRUARY_APRIL = QUARTERS[2]
APRIL = (utc_ms("2025-04-01T00:00:00"), QUARTER_STARTS_UTC[3])
# Titolo di ogni gruppo di differenze e decimali: 5 per i Brier, 4 per quote e accuratezze.
DIFFERENCES = {
    "movement": ("Movement Brier, reference minus model", 5),
    "direction": ("Direction Brier, reference or 50/50 minus model", 5),
    "accuracy": ("Accuracy on calls, model minus fixed side (fraction)", 4),
    "fifths": ("Accuracy on calls, highest minus lowest confidence fifth (fraction)", 4),
    "selection": ("Upper-first share, selected minus other touches (fraction)", 4),
}


def problems(expected: dict, scores: dict[str, AlignedScores]) -> list[str]:
    """Le differenze dai valori registrati (issue #58): una riga ciascuna, vuoto se tutto torna."""
    found = outcome_problems(expected, scores)
    recorded = expected["predictive_ranking"]["contributions"]
    predictive = scores[PREDICTIVE]
    names = {**{family: family for family in FAMILIES}, OVERALL: REFERENCE_KEYS[0], BAND: REFERENCE_KEYS[1]}
    for name, key in names.items():
        contribution = outcome_contributions(predictive.probabilities[name], predictive.labels)[Outcome.EXPIRY]
        if round(float(contribution), 5) != recorded[key][Outcome.EXPIRY]:
            found.append(f"{name}: expiry contribution {contribution:.5f}, recorded {recorded[key][Outcome.EXPIRY]}")
    return found


def differences(comparisons: dict, keys: tuple[str, ...]) -> list[str]:
    lines = []
    for key in keys:
        title, digits = DIFFERENCES[key]
        lines += titled(title, difference_table(comparisons[key], digits))
    return lines


def period_section(period: str, scores: AlignedScores, indeterminate: int) -> list[str]:
    """Tutte le tabelle di un periodo."""
    last = utc_end(scores.boundaries[-1])
    lines = ["", f"## {PERIODS[period]}", ""]
    lines.append(
        f"Boundaries {', '.join(utc_day(b) for b in scores.boundaries[:-1])}; end {last} (excluded). "
        f"Evaluable signals {len(scores.labels)}; upper first, lower first, expiry {outcome_counts(scores.labels)}; "
        f"recorded indeterminate signals excluded: {indeterminate}."
    )
    lines += titled("Multiclass Brier and contributions", score_table(scores))
    lines += titled("Movement", movement_table(scores))
    lines += titled("Predicted and observed frequencies", frequency_table(scores))
    lines += titled("Direction and accuracy", direction_table(scores))
    lines += titled("Mean confidence and calls at high confidence", confidence_table(scores))
    lines += titled("Confidence fifths, edges from the whole period", fifth_table(scores))
    if len(scores.boundaries) > 2:
        lines += titled("Confidence fifths, edges from each training boundary", fifth_table(scores, by_boundary=True))
    lines += titled("Calibration by called side and confidence class", class_table(scores))
    lines += titled("Confidence classes, both sides together", class_table(scores, by_side=False))
    lines += titled("Gradient boosting upper calls at 55% or above", selection_table(scores))
    lines += differences(period_comparisons(scores), tuple(DIFFERENCES))
    return lines


def quarter_section(validation: AlignedScores) -> list[str]:
    """Movimento e direzione contro i riferimenti in ogni trimestre di validazione, tranne `FEBRUARY_APRIL`.

    Quello è in `window_section`, con le stesse tabelle: qui non si ripete.
    """
    lines = []
    for start, end in QUARTERS:
        if (start, end) == FEBRUARY_APRIL:
            continue
        scores = restricted(validation, start, end)
        lines += ["", f"## Validation quarter from {utc_day(start)}", ""]
        lines.append(f"End {utc_end(end)} (excluded). Evaluable signals {len(scores.labels)}.")
        lines += titled("Movement", movement_table(scores))
        lines += titled("Direction and accuracy", direction_table(scores))
        lines += differences(period_comparisons(scores), ("movement", "direction"))
    return lines


def window_section(validation: AlignedScores) -> list[str]:
    """Febbraio-aprile 2025: movimento, direzione, selezione con finestre e abbinamento; poi il solo aprile."""
    scores = restricted(validation, *FEBRUARY_APRIL)
    lines = ["", "## February to April 2025", ""]
    lines.append(f"Evaluable signals {len(scores.labels)}; third validation quarter.")
    lines += titled("Movement", movement_table(scores))
    lines += titled("Direction and accuracy", direction_table(scores))
    lines += titled("Gradient boosting upper calls at 55% or above", selection_table(scores))
    lines += titled("Non-overlapping four-hour windows", window_table(scores))
    lines += titled("Matched by UTC day and band (no interval)", matching_table(scores))
    lines += differences(period_comparisons(scores), ("movement", "direction", "selection"))
    lines += ["", "## April 2025", ""]
    lines += [selection_table(restricted(validation, *APRIL))]
    return lines


def main() -> None:
    started = time.perf_counter()
    try:
        commit, columns = read_archive(FORECASTS)
    except FileNotFoundError as error:
        raise SystemExit(f"{error}\nRilancia `uv run python scripts/build_analysis_archive.py`.") from error
    except ValueError as error:  # archivio vecchio: il messaggio di `read_archive` dice già di rilanciare
        raise SystemExit(str(error)) from error
    expected = json.loads(EXPECTED_ISSUE2.read_text(encoding="utf-8"))
    scores = {period: period_scores(columns, period) for period in PERIODS}
    if found := problems(expected, scores):
        raise SystemExit("\n".join(["Valori registrati diversi, nessun file scritto:", *found]))
    samples = recorded_samples(expected)
    sections = []
    for period in PERIODS:
        sections += period_section(period, scores[period], samples[period][2])
    sections += quarter_section(scores[VALIDATION])
    sections += window_section(scores[VALIDATION])
    head = [
        "# Issue 58 movement, direction and calibration",
        "",
        f"Revision {revision()}; forecast archive written by commit {commit}.",
        f"{N_RESAMPLES} draws, seed {SEED}, blocks of {BLOCK_WEEKS} weeks within quarters, not stratified.",
        "Command: `uv run python scripts/calibration.py`. Every comparison is retrospective and exploratory, with no "
        "correction for multiple comparisons. Accuracies and shares are fractions.",
    ]
    seconds = time.perf_counter() - started
    lines = [*head, *sections, "", f"Run time {seconds:.0f} s."]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"scritto {OUTPUT.relative_to(PROJECT_ROOT)} in {seconds:.0f} s")


if __name__ == "__main__":
    main()
