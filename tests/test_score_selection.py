"""Selezione di segnali che conserva i confini e avviso sui gruppi radi (issue #61). Tutti i valori sono sintetici."""

import numpy as np
import pytest
from synth import DAY_MS, SUNDAY_MS, WEEK_MS, calibration_scores

from forex_prediction.blocks import BLOCK_WEEKS, block_layout
from forex_prediction.calibration_tables import restricted, selected_rows, sparse_note
from forex_prediction.outcomes import Outcome

U, L, E = Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY
QUARTERS = [SUNDAY_MS + k * 5 * WEEK_MS for k in range(4)]  # quattro confini, tre trimestri
SIGNAL_MS = [start + day * DAY_MS for start in QUARTERS[:3] for day in (1, 2)]  # due segnali per trimestre
LABELS = [U, L, E, U, L, E]
ROWS = [(0.5, 0.25, 0.25), (0.25, 0.5, 0.25), (0.25, 0.25, 0.5)] * 2
BAND_ROWS = [(0.125, 0.125, 0.75), (0.75, 0.125, 0.125), (0.0, 0.0, 1.0)] * 2
OUTER = np.array([True, True, False, False, True, True])  # il trimestre centrale resta vuoto


def quarterly():
    return calibration_scores(SIGNAL_MS, LABELS, ROWS, QUARTERS, band=BAND_ROWS)


def test_selection_keeps_the_boundaries_of_an_empty_quarter():
    found = selected_rows(quarterly(), OUTER)
    assert found.boundaries == QUARTERS
    for weeks in BLOCK_WEEKS:
        before, after = block_layout(QUARTERS, weeks), block_layout(found.boundaries, weeks)
        for name, values in vars(before).items():
            assert np.array_equal(getattr(after, name), values), name


def test_selection_keeps_rows_probabilities_and_errors_together():
    found = selected_rows(quarterly(), np.array([False, True, True, False, False, False]))
    assert found.signal_ms.tolist() == SIGNAL_MS[1:3]
    assert found.labels.tolist() == [L, E]
    assert set(found.probabilities) == set(found.errors) == {"logistic", "boosting", "mlp", "overall", "band"}
    for name in found.probabilities:
        rows, errors = (BAND_ROWS, [1.34375, 0.0]) if name == "band" else (ROWS, [0.375, 0.375])
        assert found.probabilities[name].tolist() == [list(row) for row in rows[1:3]]
        assert found.errors[name].tolist() == errors


def test_selection_uses_explicit_boundaries():
    assert selected_rows(quarterly(), OUTER, [QUARTERS[0], QUARTERS[3]]).boundaries == [QUARTERS[0], QUARTERS[3]]


def test_empty_selection_has_no_signals():
    found = selected_rows(quarterly(), np.zeros(6, dtype=bool))
    assert found.boundaries == QUARTERS
    assert len(found.signal_ms) == len(found.labels) == 0
    assert all(p.shape == (0, 3) for p in found.probabilities.values())
    assert all(e.shape == (0,) for e in found.errors.values())


def test_restricted_includes_the_start_and_excludes_the_end():
    found = restricted(quarterly(), SIGNAL_MS[1], SIGNAL_MS[4])
    assert found.boundaries == [SIGNAL_MS[1], SIGNAL_MS[4]]
    assert found.signal_ms.tolist() == SIGNAL_MS[1:4]
    assert found.labels.tolist() == LABELS[1:4]
    assert found.probabilities["band"].tolist() == [list(row) for row in BAND_ROWS[1:4]]
    assert found.errors["mlp"].tolist() == [0.375, 0.375, 0.375]


@pytest.mark.parametrize(
    ("touches", "weeks", "note"), [(29, 10, "sparse"), (30, 10, ""), (30, 9, "sparse"), (29, 9, "sparse")]
)
def test_sparse_note_needs_enough_touches_and_weeks(touches, weeks, note):
    assert sparse_note(touches, weeks) == note
