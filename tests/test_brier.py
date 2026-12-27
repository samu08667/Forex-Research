import numpy as np
import pytest
from synth import make, ms, world

from forex_prediction.brier import (
    N_BANDS,
    QUARTER_STARTS_UTC,
    band_reference_probabilities,
    band_training_sets,
    band_validation_report,
    brier_reference,
    frequencies,
    hour_band,
    reference_probabilities,
    signal_errors,
    training_set,
    validation_report,
)
from forex_prediction.outcomes import Outcome, SignalOutcomes
from forex_prediction.walkforward import validation_mask

H4 = 14_400_000


def closed_form(train_counts, val_counts):
    """Brier medio dalle sole frequenze: somma(p^2) - 2 somma(q p) + 1, indipendente dal calcolo per segnale."""
    p = np.array(train_counts, dtype=float) / sum(train_counts)
    q = np.array(val_counts, dtype=float) / sum(val_counts)
    return float((p**2).sum() - 2 * (q * p).sum() + 1)


def outcomes_from_counts(counts, start_ms=0):
    labels = np.repeat([Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY], counts).astype(np.int8)
    t = start_ms + np.arange(len(labels), dtype=np.int64)
    return SignalOutcomes(t, labels, t + H4, np.zeros(len(labels), dtype=bool))


# ---- senza archivio -----------------------------------------------------------------------


def test_brier_from_expected_counts(expected):
    tr, va = expected["training"]["counts"], expected["outcomes"]
    first = closed_form(tr[0], va[0])
    total = sum(closed_form(t, v) * sum(v) for t, v in zip(tr, va)) / sum(sum(v) for v in va)
    assert round(first, 5) == expected["brier"]["q1"] == 0.63998
    assert round(total, 5) == expected["brier"]["total"] == 0.63775


def test_per_signal_brier_matches_closed_form_on_counts(expected):
    tr, va = expected["training"]["counts"][0], expected["outcomes"][0]
    o = outcomes_from_counts(va)
    freqs = np.array(tr, dtype=float) / sum(tr)
    assert brier_reference(freqs, o.outcome) == pytest.approx(closed_form(tr, va), abs=1e-12)


def test_signal_errors_accepts_shared_and_per_signal_probabilities():
    labels = np.array([0, 2])
    assert signal_errors(np.array([0.5, 0.25, 0.25]), labels).tolist() == [0.375, 0.875]
    assert signal_errors(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), labels).tolist() == [0.0, 0.0]


def test_brier_perfect_and_worst_forecast():
    labels = np.array([0, 1, 2], dtype=np.int8)
    assert brier_reference(np.array([1.0, 0.0, 0.0]), np.array([0, 0, 0], dtype=np.int8)) == 0.0
    assert brier_reference(np.array([1.0, 0.0, 0.0]), np.array([1, 1, 1], dtype=np.int8)) == 2.0  # (1-0)^2 + (0-1)^2
    assert brier_reference(np.array([0.2, 0.3, 0.5]), labels) == pytest.approx(
        np.mean([(0.8**2 + 0.3**2 + 0.5**2), (0.2**2 + 0.7**2 + 0.5**2), (0.2**2 + 0.3**2 + 0.5**2)])
    )


def test_training_boundary_is_strict():
    boundary = ms("2024-08-01 00:00:00")
    o = make(
        [boundary - 5 * H4, boundary - 4 * H4, boundary - 3 * H4],
        [Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY],
        [boundary - 1, boundary, boundary + 1],
    )  # noto 1 ms prima: entra. Esattamente al confine: no. Dopo: no.
    ts = training_set(o, boundary)
    assert (ts.n, ts.counts, ts.pending) == (1, (1, 0, 0), 2)


def test_indeterminate_outcomes_are_neither_training_nor_pending():
    boundary = ms("2024-08-01 00:00:00")
    o = make([boundary - H4, boundary - H4 + 1], [Outcome.INDETERMINATE, Outcome.UPPER], [-1, boundary - 1])
    ts = training_set(o, boundary)
    assert (ts.n, ts.counts, ts.pending) == (1, (1, 0, 0), 0)


def test_signals_emitted_after_the_boundary_are_not_pending():
    boundary = ms("2024-08-01 00:00:00")
    o = make([boundary + 1], [Outcome.UPPER], [boundary + 100])
    assert training_set(o, boundary).pending == 0


def test_frequencies_are_not_rounded(expected):
    c = expected["training"]["counts"][0]
    o = outcomes_from_counts(c)
    f = frequencies(training_set(o, 10**15))
    assert f.tolist() == [5947 / 23649, 6271 / 23649, 11431 / 23649]


def test_validation_report_weights_each_signal_equally():
    # due trimestri di dimensione diversa: il complessivo e' la media per segnale, non la media dei due Brier
    q = QUARTER_STARTS_UTC
    early = outcomes_from_counts(
        [3, 3, 3], start_ms=q[0] - 100 * H4
    )  # addestramento: esiti noti prima del primo trimestre
    first = make([q[0] + i for i in range(4)], [0, 0, 0, 0], [q[0] + H4 + i for i in range(4)])
    second = make([q[1] + i for i in range(1)], [2], [q[1] + H4])
    o = make(
        np.concatenate([early.signal_ms, first.signal_ms, second.signal_ms]),
        np.concatenate([early.outcome, first.outcome, second.outcome]),
        np.concatenate([early.known_ms, first.known_ms, second.known_ms]),
    )
    reports, overall = validation_report(o)
    assert [r.n for r in reports[:2]] == [4, 1]
    assert overall == pytest.approx((reports[0].brier * 4 + reports[1].brier * 1) / 5)
    assert overall != pytest.approx((reports[0].brier + reports[1].brier) / 2)


def concat(*parts):
    return make(
        np.concatenate([p.signal_ms for p in parts]),
        np.concatenate([p.outcome for p in parts]),
        np.concatenate([p.known_ms for p in parts]),
    )


def test_hour_band_edges():
    t = [
        ms(x)
        for x in (
            "2024-08-05 00:00:00",
            "2024-08-05 03:45:00",
            "2024-08-05 04:00:00",
            "2024-08-05 23:45:00",
            "2025-03-10 12:00:00",
            "2025-03-07 12:00:00",
        )
    ]
    assert hour_band(np.array(t)).tolist() == [0, 0, 1, 5, 3, 3]  # i cambi d'ora non spostano le fasce
    assert hour_band(np.array([ms("2024-08-05 03:59:59.999")])).tolist() == [0]  # fine esclusa
    assert N_BANDS == 6


def test_band_training_uses_only_same_band_known_before_boundary():
    b = QUARTER_STARTS_UTC[0]
    s = [ms("2024-07-31 05:00:00"), ms("2024-07-31 06:00:00"), ms("2024-07-31 09:00:00")]  # fasce 1, 1, 2
    o = make(
        s, [Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY], [b - 1, b, s[2] + H4]
    )  # il LOWER e' noto al confine: escluso
    sets = band_training_sets(o, b)
    assert len(sets) == 6
    assert sets[1].counts == (1, 0, 0) and sets[1].pending == 1 and sets[2].counts == (0, 0, 1)
    assert sets[0].n == sets[3].n == sets[4].n == sets[5].n == 0


def test_band_report_matches_closed_form_per_band():
    q = QUARTER_STARTS_UTC
    train0, train3 = [5, 2, 3], [1, 4, 5]
    val0, val3 = [4, 0, 1], [0, 2, 2]
    o = concat(
        outcomes_from_counts(train0, start_ms=ms("2024-07-22 00:00:00")),
        outcomes_from_counts(train3, start_ms=ms("2024-07-22 12:00:00")),
        outcomes_from_counts(val0, start_ms=q[0]),
        outcomes_from_counts(val3, start_ms=q[0] + 12 * 3_600_000),
    )
    reports, overall = band_validation_report(o)
    n0, n3 = sum(val0), sum(val3)
    want = (n0 * closed_form(train0, val0) + n3 * closed_form(train3, val3)) / (n0 + n3)
    assert reports[0].n == n0 + n3
    assert reports[0].brier == pytest.approx(want, abs=1e-12)
    assert reports[0].probabilities[0].tolist() == pytest.approx([0.5, 0.2, 0.3])
    assert reports[0].probabilities[3].tolist() == pytest.approx([0.1, 0.4, 0.5])
    assert overall == pytest.approx(want, abs=1e-12)  # gli altri trimestri non hanno segnali


def test_band_report_raises_on_empty_training_band():
    q = QUARTER_STARTS_UTC
    o = concat(
        outcomes_from_counts([1, 1, 1], start_ms=ms("2024-07-22 00:00:00")),
        outcomes_from_counts([1, 0, 0], start_ms=q[0] + 12 * 3_600_000),
    )  # fascia 3 senza addestramento
    with pytest.raises(ValueError, match="fasce senza esempi di addestramento"):
        band_validation_report(o)


# ---- riferimenti per segnale a un confine (test predittivo, issue #12) ----------------------


def test_references_use_only_outcomes_known_strictly_before_the_boundary():
    # valori sintetici: un esempio noto esattamente al confine non conta, uno noto 1 ms prima sì
    b = QUARTER_STARTS_UTC[0]
    s = [ms("2024-07-31 01:00:00"), ms("2024-07-31 02:00:00"), ms("2024-07-31 03:00:00")]  # tutti in fascia 0
    o = make(s, [Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY], [b - 1, b - 1, b])
    sig = np.array([b + 3_600_000, b + 7_200_000], dtype=np.int64)  # fascia 0
    assert reference_probabilities(o, b, sig).tolist() == [[0.5, 0.5, 0.0]] * len(sig)
    assert band_reference_probabilities(o, b, sig).tolist() == [[0.5, 0.5, 0.0]] * len(sig)
    moved = make(s, [Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY], [b - 1, b - 1, b - 1])
    assert reference_probabilities(moved, b, sig).tolist() == [[1 / 3, 1 / 3, 1 / 3]] * len(sig)
    assert band_reference_probabilities(moved, b, sig).tolist() == [[1 / 3, 1 / 3, 1 / 3]] * len(sig)


def test_band_reference_probabilities_give_each_signal_its_band():
    # valori sintetici: fascia 0 con (2, 1, 1), fascia 3 con (0, 1, 1); segnali in fascia 3, 0, 3
    b = QUARTER_STARTS_UTC[0]
    s = [ms("2024-07-31 01:00:00") + i for i in range(4)] + [ms("2024-07-31 13:00:00") + i for i in range(2)]
    o = make(s, [0, 0, 1, 2, 1, 2], [b - 1] * 6)
    sig = np.array([b + 12 * 3_600_000, b, b + 13 * 3_600_000], dtype=np.int64)
    assert band_reference_probabilities(o, b, sig).tolist() == [[0, 0.5, 0.5], [0.5, 0.25, 0.25], [0, 0.5, 0.5]]
    assert reference_probabilities(o, b, sig).tolist() == [[2 / 6, 2 / 6, 2 / 6]] * 3


def quarter_briers(probabilities_at, outcomes):
    """Brier per trimestre dei segnali di validazione con le probabilità di `probabilities_at`."""
    briers = []
    for start, end in zip(QUARTER_STARTS_UTC[:-1], QUARTER_STARTS_UTC[1:]):
        sel = validation_mask(outcomes, start, end)
        probabilities = probabilities_at(outcomes, start, outcomes.signal_ms[sel])
        briers.append(float(signal_errors(probabilities, outcomes.outcome[sel].astype(np.int64)).mean()))
    return briers


def test_reference_probabilities_reproduce_the_validation_report():
    _, o = world(boundaries=QUARTER_STARTS_UTC)  # sintetico: 60 segnali per periodo, esito noto 100 ms dopo
    reports, _ = validation_report(o)
    assert quarter_briers(reference_probabilities, o) == [r.brier for r in reports]


def test_band_reference_probabilities_reproduce_the_band_report():
    _, o = world(boundaries=QUARTER_STARTS_UTC, per_period=200)  # sintetico: tutte le fasce nell'addestramento
    reports, _ = band_validation_report(o)
    assert quarter_briers(band_reference_probabilities, o) == [r.brier for r in reports]


def test_band_without_training_examples_raises():
    # valori sintetici: addestramento solo in fascia 0, un segnale in fascia 3
    b = QUARTER_STARTS_UTC[0]
    o = outcomes_from_counts([1, 1, 1], start_ms=ms("2024-07-22 00:00:00"))
    with pytest.raises(ValueError, match=r"fasce senza esempi di addestramento .*\[3\]"):
        band_reference_probabilities(o, b, np.array([b + 12 * 3_600_000], dtype=np.int64))
    assert band_reference_probabilities(o, b, np.array([b], dtype=np.int64)).tolist() == [[1 / 3, 1 / 3, 1 / 3]]


# ---- archivio reale -----------------------------------------------------------------------


@pytest.mark.archive
def test_training_sets(outcomes, expected):
    t = expected["training"]
    sets = [training_set(outcomes, b) for b in QUARTER_STARTS_UTC[:4]]
    assert [s.n for s in sets] == t["n"]
    assert [list(s.counts) for s in sets] == t["counts"]
    assert [s.pending for s in sets] == t["pending"]
    assert all(min(s.counts) > 0 for s in sets)  # tutte e tre le classi presenti in ogni addestramento


@pytest.mark.archive
def test_every_training_example_known_strictly_before_boundary(outcomes):
    for boundary in QUARTER_STARTS_UTC[:4]:
        ts = training_set(outcomes, boundary)
        known = (outcomes.outcome != Outcome.INDETERMINATE) & (outcomes.known_ms < boundary)
        assert int(known.sum()) == ts.n
        assert (outcomes.known_ms[known] >= outcomes.signal_ms[known]).all()
        assert (outcomes.known_ms[known] <= outcomes.signal_ms[known] + H4).all()


@pytest.mark.archive
def test_brier_dev(outcomes, expected):
    reports, overall = validation_report(outcomes)
    print("\nBrier trimestrali:", [round(r.brier, 5) for r in reports], "complessivo:", round(overall, 5))
    assert [r.n for r in reports] == expected["reconciliation"]["admitted"]
    assert reports[0].n == 4810 and round(reports[0].brier, 5) == expected["brier"]["q1"]
    assert sum(r.n for r in reports) == expected["brier"]["signals"] == 18844
    assert round(overall, 5) == expected["brier"]["total"]
    assert overall == pytest.approx(sum(r.brier * r.n for r in reports) / 18844, abs=1e-12)


@pytest.mark.archive
def test_band_training_sums_to_overall(outcomes):
    for boundary in QUARTER_STARTS_UTC[:4]:
        total, bands = training_set(outcomes, boundary), band_training_sets(outcomes, boundary)
        assert sum(b.n for b in bands) == total.n
        assert tuple(sum(b.counts[k] for b in bands) for k in range(3)) == total.counts
        assert sum(b.pending for b in bands) == total.pending


@pytest.mark.archive
def test_band_reference_every_band_has_three_outcomes(outcomes, expected):
    reports, overall = band_validation_report(outcomes)
    print("\nBrier per fascia:", [round(r.brier, 5) for r in reports], "complessivo:", round(overall, 5))
    assert all(min(t.counts) > 0 for r in reports for t in r.training)
    assert sum(r.n for r in reports) == expected["brier"]["signals"]
    assert np.isfinite(overall)
