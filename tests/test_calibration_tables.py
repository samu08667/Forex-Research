"""Tabelle di movimento, direzione e calibrazione (issue #58): valori sintetici, calcolati a mano."""

import numpy as np
import pytest
from synth import SUNDAY_MS, WEEK_MS, calibration_scores, probability_rows

from forex_prediction.analysis_archive import ECONOMIC, PREDICTIVE, VALIDATION
from forex_prediction.blocks import BLOCK_WEEKS, BlockInterval
from forex_prediction.brier import DAY_MS, ECONOMIC_BOUNDARIES, QUARTER_STARTS_UTC, TEST_BOUNDARIES
from forex_prediction.calibration_tables import (
    class_table,
    confidence_table,
    difference_table,
    direction_comparison,
    direction_table,
    even_comparison,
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
from forex_prediction.outcomes import Outcome
from forex_prediction.predictive_test import INCOMPLETE, PairedComparison

U, L, E = Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY
HOUR = 3_600_000
SIX_WEEKS = [SUNDAY_MS, SUNDAY_MS + 6 * WEEK_MS]
TWO_PERIODS = [SUNDAY_MS, SUNDAY_MS + 3 * WEEK_MS, SUNDAY_MS + 6 * WEEK_MS]
UP = (0.375, 0.125, 0.5)  # chiamata in alto, confidenza 0,75
DOWN = (0.125, 0.375, 0.5)  # chiamata in basso, confidenza 0,75
EVEN = (0.25, 0.25, 0.5)  # pareggio
NONE = (0.0, 0.0, 1.0)  # somma nulla


def mondays(n: int) -> list[int]:
    """Un segnale per settimana, il lunedì, a partire dalla prima."""
    return [SUNDAY_MS + DAY_MS + k * WEEK_MS for k in range(n)]


def rows_of(table: str, name: str) -> list[str]:
    return [line for line in table.splitlines() if line.startswith(f"| {name} |")]


def test_outcome_counts_are_in_the_order_of_the_probabilities():
    assert outcome_counts(np.array([E, L, E, U, E, L])) == [1, 2, 3]


def test_titled_puts_a_subheading_above_the_table():
    assert titled("Movement", "| a |") == ["", "### Movement", "", "| a |"]


def test_utc_day_is_the_day_of_the_instant():
    assert utc_day(SUNDAY_MS) == "2025-02-02" and utc_day(SUNDAY_MS - 1) == "2025-02-01"


def test_utc_end_shows_the_time_only_when_the_end_is_not_midnight():
    assert utc_end(SUNDAY_MS) == "2025-02-02"
    assert utc_end(SUNDAY_MS + 20 * HOUR + 58 * 60_000 + 58_887) == "2025-02-02T20:58:58.887000+00:00"


def test_movement_table_scores_the_sum_and_shows_the_expiry_contribution():
    row = (0.25, 0.125, 0.625)
    scores = calibration_scores(mondays(6), [U, L, U, L, E, E], [row] * 6, SIX_WEEKS)
    table = movement_table(scores).splitlines()
    assert table[0] == "| Forecast | Signals | Touches | Movement Brier | Expiry contribution | Largest gap |"
    assert "| boosting | 6 | 4 | 0.30729 | 0.30729 | 0.0e+00 |" in table


def test_movement_table_measures_the_gap_between_the_two_scores():
    # Probabilità che non sommano a uno: i due punteggi differiscono.
    scores = calibration_scores(mondays(1), [U], [(0.25, 0.125, 0.5)], SIX_WEEKS)
    assert rows_of(movement_table(scores), "mlp") == ["| mlp | 1 | 1 | 0.39062 | 0.25000 | 1.4e-01 |"]


def test_frequency_table_has_a_row_per_boundary_and_one_for_the_period():
    signal_ms = [SUNDAY_MS + DAY_MS, *(SUNDAY_MS + 3 * WEEK_MS + k * DAY_MS for k in (1, 2, 3))]
    rows = [(0.5, 0.25, 0.25), EVEN, EVEN, EVEN]
    table = frequency_table(calibration_scores(signal_ms, [U, E, E, E], rows, TWO_PERIODS))
    assert table.splitlines()[0] == (
        "| Training boundary | Forecast | Signals | Upper predicted | Upper observed | Lower predicted"
        " | Lower observed | Expiry predicted | Expiry observed |"
    )
    assert [line for line in table.splitlines() if " boosting " in line] == [
        "| 2025-02-02 | boosting | 1 | 0.5000 | 1.0000 | 0.2500 | 0.0000 | 0.2500 | 0.0000 |",
        "| 2025-02-23 | boosting | 3 | 0.2500 | 0.0000 | 0.2500 | 0.0000 | 0.5000 | 1.0000 |",
        "| whole period | boosting | 4 | 0.3125 | 0.2500 | 0.2500 | 0.0000 | 0.4375 | 0.7500 |",
    ]


def test_frequency_table_with_one_boundary_has_no_total_row():
    table = frequency_table(calibration_scores(mondays(2), [U, E], [UP, UP], SIX_WEEKS))
    assert "whole period" not in table
    assert len([line for line in table.splitlines() if " boosting " in line]) == 1


def test_direction_table_counts_exclusions_ties_and_calls():
    rows = [UP, DOWN, DOWN, NONE, EVEN, UP]
    table = direction_table(calibration_scores(mondays(6), [U, L, U, L, U, E], rows, SIX_WEEKS)).splitlines()
    assert table[0] == (
        "| Forecast | Touches | Excluded | Ties | Direction Brier | Correct | Calls | Accuracy | Always up"
        " | Always down |"
    )
    assert "| boosting | 5 | 1 | 1 | 0.23438 | 2 | 3 | 0.6667 | 0.6667 | 0.3333 |" in table


def test_direction_table_without_touches_has_nan():
    table = direction_table(calibration_scores(mondays(1), [E], [UP], SIX_WEEKS))
    assert rows_of(table, "band") == ["| band | 0 | 0 | 0 | nan | 0 | 0 | nan | nan | nan |"]


def rising(values) -> list[tuple[float, float, float]]:
    """Previsioni chiamate in alto con le confidenze date."""
    return [(c, 1 - c, 0.0) for c in values]


RISING = rising(np.arange(51, 70, 2) / 100)  # dieci confidenze da 0,51 a 0,69
RISING_LABELS = [U, E, U, L, U, L, U, L, U, L]


def test_fifth_table_reports_counts_accuracy_and_confidence_range():
    signal_ms = [SUNDAY_MS + DAY_MS + k * HOUR for k in range(10)]
    table = fifth_table(calibration_scores(signal_ms, RISING_LABELS, RISING, SIX_WEEKS))
    assert table.splitlines()[0] == (
        "| Forecast | Fifth | Signals | Touches | Correct | Accuracy | Mean confidence | Lowest confidence"
        " | Highest confidence |"
    )
    assert rows_of(table, "boosting")[0] == "| boosting | 1 | 2 | 1 | 1 | 1.0000 | 0.5100 | 0.5100 | 0.5300 |"
    assert len(rows_of(table, "boosting")) == 5
    assert not rows_of(table, "overall") and not rows_of(table, "band")


def test_fifth_table_can_form_the_edges_at_each_boundary():
    signal_ms = [*mondays(1) * 5, *(SUNDAY_MS + 3 * WEEK_MS + DAY_MS,) * 5]
    scores = calibration_scores(signal_ms, RISING_LABELS, RISING, TWO_PERIODS)
    own = rows_of(fifth_table(scores, by_boundary=True), "boosting")[0]
    assert own == "| boosting | 1 | 2 | 2 | 1 | 0.5000 | 0.5600 | 0.5100 | 0.6100 |"
    assert own != rows_of(fifth_table(scores), "boosting")[0]


def test_fifth_table_leaves_a_tie_out_of_accuracy():
    scores = calibration_scores(mondays(2), [U, U], [EVEN, EVEN], SIX_WEEKS)
    assert rows_of(fifth_table(scores), "mlp")[4] == "| mlp | 5 | 2 | 2 | 0 | nan | nan | 0.5000 | 0.5000 |"
    assert rows_of(fifth_table(scores), "mlp")[0] == "| mlp | 1 | 0 | 0 | 0 | nan | nan | nan | nan |"


def class_scores(touches: int, weeks: int):
    """`touches` tocchi in alto distribuiti su `weeks` settimane, e una scadenza."""
    boundaries = [SUNDAY_MS, SUNDAY_MS + 10 * WEEK_MS]
    signal_ms = [SUNDAY_MS + DAY_MS + (i % weeks) * WEEK_MS + i * 1000 for i in range(touches)]
    labels = [U] * touches + [E]
    return calibration_scores([*signal_ms, SUNDAY_MS + DAY_MS], labels, [UP] * (touches + 1), boundaries)


@pytest.mark.parametrize(("touches", "weeks", "note"), [(29, 10, "sparse"), (30, 10, ""), (30, 9, "sparse")])
def test_class_table_marks_sparse_groups(touches, weeks, note):
    table = class_table(class_scores(touches, weeks))
    assert table.splitlines()[0] == (
        "| Forecast | Side | Confidence | Signals | Touches | Correct | Observed share | Mean confidence | Weeks"
        " | Note |"
    )
    # Una sola riga: le classi e il lato senza segnali non compaiono.
    assert rows_of(table, "boosting") == [
        f"| boosting | upper | 70-100% | {touches + 1} | {touches} | {touches} | 1.0000 | 0.7500 | {weeks} | {note} |"
    ]
    assert not rows_of(table, "overall")


def test_class_table_keeps_a_group_of_expiries_and_drops_ties_and_empty_sums():
    scores = calibration_scores(mondays(3), [E, U, U], [DOWN, EVEN, NONE], SIX_WEEKS)
    assert rows_of(class_table(scores), "logistic") == [
        "| logistic | lower | 70-100% | 1 | 0 | 0 | nan | nan | 0 | sparse |"
    ]


def test_class_table_can_join_the_two_sides():
    scores = calibration_scores(mondays(2), [U, L], [UP, DOWN], SIX_WEEKS)
    assert rows_of(class_table(scores, by_side=False), "mlp") == [
        "| mlp | both | 70-100% | 2 | 2 | 2 | 1.0000 | 0.7500 | 2 | sparse |"
    ]


SIDES_ROWS = [UP, UP, DOWN, (0.26, 0.24, 0.5), EVEN, UP, DOWN]  # l'ultima è una scadenza non scelta
SIDES_LABELS = [U, L, L, U, U, E, E]
SIDES_TIMES = [*mondays(6), mondays(6)[-1] + 1000]


def test_confidence_table_gives_mean_confidence_and_high_calls_by_side():
    # In più un tocco con somma nulla, che non ha confidenza.
    signal_ms, labels, rows = [*SIDES_TIMES, SIDES_TIMES[-1] + 1000], [*SIDES_LABELS, U], [*SIDES_ROWS, NONE]
    table = confidence_table(calibration_scores(signal_ms, labels, rows, SIX_WEEKS)).splitlines()
    assert table[0] == (
        "| Forecast | Touches | Mean confidence | Upper calls at 55% or above (correct / touches)"
        " | Lower calls at 55% or above (correct / touches) |"
    )
    assert "| boosting | 5 | 0.6540 | 1 / 2 | 1 / 1 |" in table


def test_selection_table_compares_selected_and_other_touches():
    # La selezione è del boosting: le righe degli altri previsori non contano.
    scores = calibration_scores(SIDES_TIMES, SIDES_LABELS, [DOWN] * 7, SIX_WEEKS, boosting=SIDES_ROWS)
    assert selection_table(scores).splitlines() == [
        "| Selected signals | Selected touches | Upper first | Selected upper rate | Other touches"
        " | Other upper rate |",
        "|---|---|---|---|---|---|",
        "| 3 | 2 | 1 | 0.5000 | 3 | 0.6667 |",
    ]


def test_window_table_filters_touches_after_the_windows():
    signal_ms = [SUNDAY_MS + DAY_MS + h * HOUR for h in (0, 1, 5, 10)]
    scores = calibration_scores(signal_ms, [E, U, L, U], [UP] * 4, SIX_WEEKS)
    assert window_table(scores).splitlines() == [
        "| Selected signals | Non-overlapping signals | Touches | Correct |",
        "|---|---|---|---|",
        "| 4 | 3 | 2 | 1 |",
    ]


def test_matching_table_compares_the_same_day_and_band():
    day = SUNDAY_MS + DAY_MS
    signal_ms = [day, day + 1000, day + 2000, day + DAY_MS, day + 3000, day + 4000]
    scores = calibration_scores(signal_ms, [U, L, U, U, E, E], [UP, UP, DOWN, UP, UP, DOWN], SIX_WEEKS)
    assert matching_table(scores).splitlines() == [
        "| Selected touches | Matched touches | Cells | Matched upper rate | Weighted other upper rate |",
        "|---|---|---|---|---|",
        "| 3 | 2 | 1 | 0.5000 | 1.0000 |",
    ]


def test_difference_table_shows_every_duration_and_incomplete_readings():
    intervals = (BlockInterval(1, 0.25, 0.125, 0.5, 0), BlockInterval(2, float("nan"), float("nan"), float("nan"), 7))
    comparison = PairedComparison("a minus b", intervals, ("favors b", INCOMPLETE), False)
    assert difference_table([comparison], 4).splitlines() == [
        "| Difference | Weeks | Mean | Lower | Upper | Undefined draws | Reading |",
        "|---|---|---|---|---|---|---|",
        "| a minus b | 1 | 0.2500 | 0.1250 | 0.5000 | 0 | favors b |",
        "| a minus b | 2 | nan | nan | nan | 7 | incomplete |",
    ]


def archive_columns(rows):
    """Colonne di `FORECASTS` da righe `(periodo, previsore, istante, esito, probabilità)`."""
    p = probability_rows(*(row[4] for row in rows))
    return {
        "period": np.array([row[0] for row in rows]),
        "forecast": np.array([row[1] for row in rows]),
        "signal_ms": np.array([row[2] for row in rows], dtype=np.int64),
        "outcome": np.array([row[3] for row in rows], dtype=np.int8),
        "p_upper": p[:, Outcome.UPPER],
        "p_lower": p[:, Outcome.LOWER],
        "p_expiry": p[:, Outcome.EXPIRY],
    }


NAMES = ("logistic", "boosting", "mlp", "overall", "band")


@pytest.mark.parametrize(
    ("period", "boundaries"),
    [(VALIDATION, QUARTER_STARTS_UTC), (PREDICTIVE, TEST_BOUNDARIES), (ECONOMIC, ECONOMIC_BOUNDARIES)],
)
def test_period_scores_keeps_the_five_forecasters_of_the_period(period, boundaries):
    other = PREDICTIVE if period == VALIDATION else VALIDATION
    rows = [(period, name, boundaries[0], U, (0.5, 0.25, 0.25)) for name in NAMES]
    rows += [(period, "boosting trend", boundaries[0], U, UP), (other, "boosting", boundaries[0], L, DOWN)]
    scores = period_scores(archive_columns(rows), period)
    assert list(scores.probabilities) == list(NAMES)
    assert scores.boundaries == boundaries
    assert scores.signal_ms.tolist() == [boundaries[0]] and scores.labels.tolist() == [U]
    assert scores.probabilities["boosting"].tolist() == [[0.5, 0.25, 0.25]]


def test_recorded_samples_read_signals_outcomes_and_exclusions_of_each_period():
    expected = {
        "brier": {"signals": 6},
        "outcomes": [[1, 0, 2], [1, 1, 1]],
        "reconciliation": {"admitted": [4, 5]},
        "predictive_signals": {"counts": {"evaluable": 3, "outcomes": [1, 1, 1], "indeterminate": 2}},
        "economic_signals": {"counts": {"evaluable": 4, "outcomes": [2, 1, 1], "indeterminate": 0}},
    }
    assert recorded_samples(expected) == {
        VALIDATION: (6, [2, 1, 3], 3),
        PREDICTIVE: (3, [1, 1, 1], 2),
        ECONOMIC: (4, [2, 1, 1], 0),
    }


def test_period_scores_rejects_outcomes_that_differ():
    start = TEST_BOUNDARIES[0]
    rows = [(PREDICTIVE, name, start, L if name == "band" else U, UP) for name in NAMES]
    with pytest.raises(ValueError, match="band: outcomes differ"):
        period_scores(archive_columns(rows), PREDICTIVE)


def weekly(week_rows, boundaries=SIX_WEEKS, **others):
    """Sei settimane con gli stessi segnali `(esito, riga)`; gli altri previsori hanno una riga fissa per segnale."""
    n = len(week_rows)
    signal_ms = [SUNDAY_MS + DAY_MS + week * WEEK_MS + i * 1000 for week in range(6) for i in range(n)]
    labels = [label for label, _ in week_rows] * 6
    rows = [row for _, row in week_rows] * 6
    return calibration_scores(signal_ms, labels, rows, boundaries, **{k: v * 6 for k, v in others.items()})


def by_name(comparisons):
    """Media e lettura alla prima durata, per nome; tutte le durate hanno la stessa lettura."""
    for c in comparisons:
        assert [i.weeks for i in c.intervals] == list(BLOCK_WEEKS)
        assert len(set(c.readings)) == 1
    return {c.name: (c.intervals[0].mean, c.readings[0]) for c in comparisons}


def informative():
    """Modelli informativi contro riferimenti fissi; la confidenza più bassa sbaglia lato."""
    touches = [(U, 0.55, False), (L, 0.6, True), (U, 0.65, True), (L, 0.7, True), (U, 0.75, True)]
    week = []
    for label, c, right in touches:
        up = (label == U) == right
        share = c if up else 1 - c
        week.append((label, (0.8 * share, 0.8 * (1 - share), 0.2)))
    week.append((E, (0.065, 0.035, 0.9)))  # scelta dalla selezione
    week.append((E, (0.035, 0.065, 0.9)))  # non scelta
    return weekly(week, overall=[EVEN] * 7, band=[EVEN] * 7)


def test_period_comparisons_are_positive_when_the_model_is_better():
    found = period_comparisons(informative())
    assert list(found) == ["movement", "direction", "accuracy", "fifths", "selection"]
    models = ("logistic", "boosting", "mlp")
    expected = {
        "movement": [f"{r} minus {m}" for r in ("overall", "band") for m in models],
        "direction": [f"{r} minus {m}" for r in ("overall", "band", "50/50") for m in models],
        "accuracy": [f"{m} minus {side}" for m in models for side in ("always up", "always down")],
        "fifths": [f"{m} highest minus lowest fifth (period edges)" for m in models],
        "selection": ["boosting selected minus other touches"],
    }
    for key, names in expected.items():
        values = by_name(found[key])
        assert list(values) == names
        for name, (mean, reading) in values.items():
            assert mean > 0 and reading.startswith("favors "), name
    assert by_name(found["movement"])["overall minus mlp"][1] == "favors mlp"
    assert by_name(found["accuracy"])["mlp minus always up"] == (pytest.approx(0.2), "favors mlp")
    assert by_name(found["fifths"])["mlp highest minus lowest fifth (period edges)"] == (1.0, "favors highest fifth")
    selection = by_name(found["selection"])["boosting selected minus other touches"]
    assert selection == (pytest.approx(2 / 3), "favors selected")


def test_period_comparisons_add_the_boundary_edges_with_several_boundaries():
    scores = informative()
    two = period_comparisons(
        calibration_scores(scores.signal_ms, scores.labels, scores.probabilities["mlp"], TWO_PERIODS)
    )
    models = ("logistic", "boosting", "mlp")
    assert [c.name for c in two["fifths"]] == [
        f"{m} highest minus lowest fifth ({edges} edges)" for edges in ("period", "training-boundary") for m in models
    ]


def test_period_comparisons_leave_ties_out_of_accuracy():
    found = period_comparisons(weekly([(U, UP), (L, EVEN)]))
    assert by_name(found["accuracy"])["mlp minus always down"][0] == 1.0


def test_period_comparisons_leave_ties_out_of_the_fifths():
    week = [(U, EVEN), *((U, row) for row in rising((0.52, 0.6, 0.65, 0.7, 0.7, 0.75, 0.75, 0.8, 0.8)))]
    found = period_comparisons(weekly(week))
    assert by_name(found["fifths"])["mlp highest minus lowest fifth (period edges)"][0] == 0.0


def test_period_comparisons_drop_an_empty_sum_from_both_sides():
    scores = weekly([(U, UP), (L, NONE), (L, UP)], overall=[EVEN, UP, NONE])
    found = by_name(period_comparisons(scores)["direction"])
    # Il primo segnale è il solo con somma positiva in entrambi; per il 50/50 contano il primo e il terzo.
    assert found["overall minus logistic"][0] == 0.1875
    assert found["50/50 minus logistic"][0] == -0.0625


def test_period_comparisons_leave_expiries_out_of_the_fifths():
    # Una scadenza nel quinto più basso e una nel più alto: tutte le chiamate sui tocchi sono giuste.
    week = [(U, row) for row in rising((0.52, 0.6, 0.65, 0.7, 0.7, 0.75, 0.75, 0.8, 0.8))]
    week += [(E, rising((c,))[0]) for c in (0.52, 0.8)]
    found = period_comparisons(weekly(week))
    assert by_name(found["fifths"])["mlp highest minus lowest fifth (period edges)"][0] == 0.0


def test_period_comparisons_use_the_edges_of_each_boundary():
    # Le confidenze del secondo confine sono tutte più alte; la sola chiamata sbagliata è la sua più bassa.
    signal_ms = [SUNDAY_MS + DAY_MS + week * WEEK_MS + i * 1000 for week in range(6) for i in range(5)]
    low, high = rising((0.51, 0.53, 0.55, 0.57, 0.59)), rising((0.61, 0.63, 0.65, 0.67, 0.69))
    rows = low * 3 + high * 3
    labels = [U] * 15 + [L, U, U, U, U] * 3
    comparisons = period_comparisons(calibration_scores(signal_ms, labels, rows, TWO_PERIODS))["fifths"]
    found = {c.name: c.intervals[0].mean for c in comparisons}
    # Bordi del periodo: il quinto più basso è tutto del primo confine. Bordi per confine: metà è il segnale sbagliato.
    assert found["mlp highest minus lowest fifth (period edges)"] == 0.0
    assert found["mlp highest minus lowest fifth (training-boundary edges)"] == 0.5


def test_period_comparisons_keep_the_ties_of_the_model_in_the_direction_score():
    found = by_name(period_comparisons(weekly([(U, UP), (L, EVEN)], overall=[EVEN, UP]))["direction"])
    assert found["overall minus logistic"][0] == 0.25
    assert found["50/50 minus logistic"][0] == 0.09375


def test_direction_comparison_is_positive_when_the_left_forecast_is_worse():
    scores = weekly([(U, UP), (L, DOWN)], overall=[DOWN, UP])
    found = direction_comparison(scores, "overall", "logistic")
    assert (found.name, found.intervals[0].mean) == ("overall minus logistic", 0.5)  # 0,5625 - 0,0625
    assert found.readings == ("favors logistic",) * 3
    assert direction_comparison(scores, "logistic", "overall").readings == ("favors logistic",) * 3


@pytest.mark.parametrize("empty", ["overall", "logistic"])
def test_direction_comparison_drops_an_empty_sum_of_either_forecast(empty):
    # Il secondo tocco ha somma nulla in una sola serie; la scadenza non è un tocco.
    full, other = [UP, UP, UP], [UP, NONE, UP]
    rows = {"overall": other if empty == "overall" else full, "logistic": other if empty == "logistic" else full}
    rows["overall"] = [EVEN, *rows["overall"][1:]]
    found = direction_comparison(weekly([(U, UP), (L, UP), (E, UP)], **rows), "overall", "logistic")
    assert found.intervals[0].mean == 0.1875  # 0,25 - 0,0625, il solo primo tocco


def test_even_comparison_is_positive_when_the_forecast_beats_a_coin():
    found = even_comparison(weekly([(U, (0.3, 0.1, 0.6)), (L, NONE), (E, DOWN)]), "mlp")
    assert found.name == "50/50 minus mlp"
    assert found.intervals[0].mean == pytest.approx(0.1875, abs=1e-15)
    assert found.readings == ("favors mlp",) * 3


def test_restricted_keeps_the_start_and_drops_the_end():
    signal_ms = [SUNDAY_MS + k * DAY_MS for k in range(1, 5)]
    scores = calibration_scores(signal_ms, [U, L, E, U], [UP, DOWN, EVEN, NONE], SIX_WEEKS)
    found = restricted(scores, signal_ms[1], signal_ms[3])
    assert found.boundaries == [signal_ms[1], signal_ms[3]]
    assert found.signal_ms.tolist() == signal_ms[1:3]
    assert found.labels.tolist() == [L, E]
    assert found.probabilities["band"].tolist() == [list(DOWN), list(EVEN)]
    assert found.errors["band"].tolist() == scores.errors["band"][1:3].tolist()
