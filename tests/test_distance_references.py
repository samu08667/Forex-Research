"""Classi di distanza e riferimenti con la distanza (ADR 0027): valori sintetici, calcolati a mano."""

import numpy as np
import pytest
from synth import make

from forex_prediction.brier import DAY_MS
from forex_prediction.distance_references import distance_bin, distance_edges, distance_reference
from forex_prediction.outcomes import Outcome
from forex_prediction.trading_calendar import H4_MS

BOUNDARY = 10 * DAY_MS


def test_edges_are_linear_quantiles():
    np.testing.assert_allclose(distance_edges(np.array([4.0, 1.0, 2.0, 3.0]), 3), [2.0, 3.0])
    np.testing.assert_allclose(distance_edges(np.array([0.0, 1.0]), 4), [0.25, 0.5, 0.75])


def test_a_distance_equal_to_an_edge_goes_to_the_upper_bin():
    assert distance_bin(np.array([2.0, 3.0]), np.array([1.9, 2.0, 2.9, 3.0])).tolist() == [0, 1, 1, 2]


def test_outer_bins_are_open():
    assert distance_bin(np.array([2.0, 3.0]), np.array([-100.0, 100.0])).tolist() == [0, 2]


def test_coincident_edges_leave_the_bin_between_them_empty():
    edges = distance_edges(np.array([1.0, 2.0, 2.0, 2.0, 3.0]), 3)
    np.testing.assert_allclose(edges, [2.0, 2.0])
    assert distance_bin(edges, np.array([1.0, 2.0, 3.0])).tolist() == [0, 2, 2]


def rows(training, evaluated):
    """Esiti e distanze da righe (istante, esito, distanza): esito noto un'ora dopo il segnale."""
    signal, outcome, distance = zip(*training, *evaluated)
    outcomes = make(signal, outcome, np.array(signal) + DAY_MS // 24)
    selected = np.arange(len(signal)) >= len(training)
    return outcomes, np.array(distance), selected


def test_distance_reference_gives_the_frequencies_of_the_bin():
    training = [(0, 0, 1.0), (1, 1, 1.0), (2, 2, 5.0), (3, 2, 5.0), (4, 0, 5.0), (5, 0, 1.0)]
    outcomes, distance, selected = rows(training, [(BOUNDARY, 0, 5.0), (BOUNDARY + 1, 1, 0.5)])
    ref = distance_reference(outcomes, distance, BOUNDARY, selected, 2, by_band=False)
    np.testing.assert_allclose(ref.probabilities, [[1 / 3, 0, 2 / 3], [2 / 3, 1 / 3, 0]])
    assert ref.edges.tolist() == [3.0]
    assert ref.cells.tolist() == [[3], [3]]


def test_band_and_distance_reference_gives_the_frequencies_of_the_cell():
    band1 = H4_MS
    training = [(0, 0, 1.0), (1, 1, 5.0), (band1, 2, 1.0), (band1 + 1, 1, 5.0), (band1 + 2, 2, 5.0), (2, 0, 1.0)]
    evaluated = [(BOUNDARY, 0, 1.0), (BOUNDARY + band1, 0, 1.0), (BOUNDARY + band1 + 1, 0, 5.0)]
    outcomes, distance, selected = rows(training, evaluated)
    ref = distance_reference(outcomes, distance, BOUNDARY, selected, 2, by_band=True)
    np.testing.assert_allclose(ref.probabilities, [[1, 0, 0], [0, 0, 1], [0, 0.5, 0.5]])
    assert ref.evaluated_cells.tolist() == [2, 1, 2]
    assert ref.cells.tolist() == [[2, 1, 0, 0, 0, 0], [1, 2, 0, 0, 0, 0]]


def test_outcomes_known_at_the_boundary_and_indeterminate_ones_stay_out():
    """Né i bordi né le frequenze vedono un esito noto proprio al confine o indeterminato."""
    signal = [0, 1, 2, 3, BOUNDARY]
    known = [10, 11, BOUNDARY, 12, BOUNDARY + 10]
    outcomes = make(signal, [0, 1, 2, Outcome.INDETERMINATE, 0], known)
    distance = np.array([1.0, 3.0, 100.0, 200.0, 3.0])
    ref = distance_reference(outcomes, distance, BOUNDARY, np.array([False] * 4 + [True]), 2, by_band=False)
    assert ref.edges.tolist() == [2.0]
    np.testing.assert_allclose(ref.probabilities, [[0, 1, 0]])


def test_an_evaluated_signal_in_an_empty_cell_is_an_error():
    training = [(0, 0, 1.0), (1, 1, 5.0)]
    outcomes, distance, selected = rows(training, [(BOUNDARY + H4_MS, 0, 5.0)])
    with pytest.raises(ValueError, match=r"celle senza esempi di addestramento .*\(classe 1, fascia 1\)"):
        distance_reference(outcomes, distance, BOUNDARY, selected, 2, by_band=True)
    distance_reference(outcomes, distance, BOUNDARY, selected, 2, by_band=False)  # la classe ha un esempio


def test_an_evaluated_signal_in_an_empty_bin_is_an_error():
    training = [(0, 0, 1.0), (1, 1, 2.0), (2, 1, 2.0), (3, 1, 2.0), (4, 1, 2.0)]
    outcomes, distance, selected = rows(training, [(BOUNDARY, 0, 1.9)])
    ref = distance_reference(outcomes, distance, BOUNDARY, selected, 2, by_band=False)
    np.testing.assert_allclose(ref.probabilities, [[1, 0, 0]])
    training = [(0, 0, 2.0), (1, 1, 2.0)]
    outcomes, distance, selected = rows(training, [(BOUNDARY, 0, 1.9)])
    with pytest.raises(ValueError, match=r"\(classe 0, fascia tutte\)"):
        distance_reference(outcomes, distance, BOUNDARY, selected, 2, by_band=False)


def test_no_training_example_is_an_error():
    outcomes, distance, selected = rows([], [(BOUNDARY, 0, 1.0)])
    with pytest.raises(ValueError, match="nessun esempio di addestramento"):
        distance_reference(outcomes, distance, BOUNDARY, selected, 5, by_band=False)


def test_distances_must_match_the_outcomes():
    outcomes, distance, selected = rows([(0, 0, 1.0)], [(BOUNDARY, 0, 1.0)])
    with pytest.raises(ValueError, match="1 distanze per 2 segnali"):
        distance_reference(outcomes, distance[:1], BOUNDARY, selected, 2, by_band=False)
