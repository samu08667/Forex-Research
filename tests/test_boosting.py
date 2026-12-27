import warnings

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from reference_quarters import QUARTERS_4, fake_reference
from sklearn.ensemble import GradientBoostingClassifier
from synth import BOUNDARIES, make, synthetic_table, synthetic_xy, world

from forex_prediction import boosting, walkforward
from forex_prediction.boosting import (
    DEPTHS,
    INITIAL_TOLERANCE,
    N_ESTIMATORS,
    BoostingQuarter,
    BoostingRun,
    brier_table,
    fit_boosting,
    fit_quarter,
    initial_probabilities,
    make_model,
    predict_stage,
    predictions_table,
    select_configuration,
    validate_boosting,
    write_predictions,
)
from forex_prediction.brier import TrainingSet, frequencies, training_set
from forex_prediction.walkforward import training_mask

real_fit = fit_boosting


def test_model_parameters_follow_the_spec():
    params = make_model(3).get_params()
    assert params["loss"] == "log_loss" and params["learning_rate"] == 0.05
    assert params["n_estimators"] == 200 and params["subsample"] == 1.0
    assert params["max_depth"] == 3 and params["min_samples_leaf"] == 20
    assert params["max_features"] is None and params["random_state"] == 42
    assert params["init"] is None and params["n_iter_no_change"] is None


def test_initial_probabilities_are_training_frequencies():
    X, y = synthetic_xy(n=600)
    model = fit_boosting(X, y, 2)
    freq = np.bincount(y, minlength=3) / len(y)
    assert np.abs(initial_probabilities(model, X[:5]) - freq).max() <= INITIAL_TOLERANCE


def test_all_iterations_are_trained():
    X, y = synthetic_xy(n=600)
    assert fit_boosting(X, y, 2).n_estimators_ == 200


def test_same_seed_same_probabilities():
    X, y = synthetic_xy(n=600)
    a = fit_boosting(X, y, 3).predict_proba(X)
    b = fit_boosting(X, y, 3).predict_proba(X)
    assert np.array_equal(a, b)


def test_missing_class_is_an_error():
    X, y = synthetic_xy(n=600)
    y = np.where(y == 1, 0, y)
    with pytest.raises(ValueError, match=r"classi presenti \[0, 2\].*manca la classe \[1\]"):
        fit_boosting(X, y, 2)


def test_unexpected_warning_is_an_error(monkeypatch):
    original = GradientBoostingClassifier.fit

    def noisy_fit(self, X, y, *args, **kwargs):
        warnings.warn("parametro deprecato", FutureWarning)
        return original(self, X, y, *args, **kwargs)

    monkeypatch.setattr(GradientBoostingClassifier, "fit", noisy_fit)
    X, y = synthetic_xy(n=600)
    with pytest.raises(RuntimeError, match=r"^profondità=2: warning inatteso FutureWarning: parametro deprecato"):
        fit_boosting(X, y, 2)


def test_model_receives_raw_features(monkeypatch):
    seen = []
    monkeypatch.setattr(boosting, "fit_boosting", lambda X, y, d: seen.append(X.copy()) or real_fit(X, y, d))
    features, outcomes = world(per_period=200)
    fit_quarter(features, outcomes, "base", 2, BOUNDARIES[0], BOUNDARIES[1])
    mask = training_mask(features, outcomes, "base", BOUNDARIES[0])
    assert np.array_equal(seen[0], features.base()[mask])


def test_each_quarter_retrains_on_growing_history():
    features, outcomes = world(per_period=200)
    q1 = fit_quarter(features, outcomes, "base", 2, BOUNDARIES[0], BOUNDARIES[1])
    q2 = fit_quarter(features, outcomes, "base", 2, BOUNDARIES[1], BOUNDARIES[2])
    assert q2.training.n > q1.training.n
    assert q1.training == training_set(outcomes, BOUNDARIES[0])
    assert set(q1.probabilities) == set(N_ESTIMATORS)
    assert q1.probabilities[50].shape == (len(q1.signal_ms), 3) == (200, 3)
    assert np.allclose(q1.probabilities[200].sum(axis=1), 1.0)


def test_example_known_at_the_boundary_is_excluded():
    features, outcomes = world(per_period=200)
    before = fit_quarter(features, outcomes, "base", 2, BOUNDARIES[0], BOUNDARIES[1]).training.n
    outcomes.known_ms[0] = BOUNDARIES[0]  # noto esattamente al confine: fuori
    outcomes.known_ms[1] = BOUNDARIES[0] - 1  # noto un millisecondo prima: dentro
    after = fit_quarter(features, outcomes, "base", 2, BOUNDARIES[0], BOUNDARIES[1]).training.n
    assert after == before - 1


def test_no_sample_weight(monkeypatch):
    seen = []
    original = GradientBoostingClassifier.fit

    def spy(self, X, y, sample_weight=None, **kwargs):
        seen.append(sample_weight)
        return original(self, X, y, sample_weight=sample_weight, **kwargs)

    monkeypatch.setattr(GradientBoostingClassifier, "fit", spy)
    features, outcomes = world(per_period=200)
    fit_quarter(features, outcomes, "base", 2, BOUNDARIES[0], BOUNDARIES[1])
    assert seen == [None]


def test_initial_prediction_matches_frequencies_of_the_version():
    features, outcomes = world(per_period=200)
    features.h4_trend_pips[:30] = np.nan  # segnali di addestramento senza trend: fuori dalla versione trend
    q_base = fit_quarter(features, outcomes, "base", 2, BOUNDARIES[0], BOUNDARIES[1])
    q_trend = fit_quarter(features, outcomes, "trend", 2, BOUNDARIES[0], BOUNDARIES[1])
    assert q_trend.training.n == q_base.training.n - 30
    assert np.abs(q_trend.initial - q_trend.frequencies).max() <= INITIAL_TOLERANCE
    assert np.abs(q_base.initial - q_base.frequencies).max() <= INITIAL_TOLERANCE
    assert not np.allclose(q_trend.frequencies, q_base.frequencies)
    assert np.array_equal(q_base.frequencies, frequencies(q_base.training))


def test_validation_without_trend_is_an_error():
    features, outcomes = world(per_period=200)
    features.daily_trend_pips[250] = np.nan  # un segnale emesso nel primo trimestre
    with pytest.raises(ValueError, match=r"1970-01-01T00:00:10\+00:00.*senza trend"):
        fit_quarter(features, outcomes, "trend", 2, BOUNDARIES[0], BOUNDARIES[1])


def test_missing_class_names_the_boundary():
    features, outcomes = world(per_period=200)
    outcomes.outcome[:] = np.where(outcomes.outcome == 1, 0, outcomes.outcome)
    with pytest.raises(ValueError, match=r"base, confine 1970-01-01T00:00:10\+00:00.*manca la classe \[1\]"):
        fit_quarter(features, outcomes, "base", 2, BOUNDARIES[0], BOUNDARIES[1])


def test_unexpected_warning_names_version_and_boundary(monkeypatch):
    original = GradientBoostingClassifier.fit

    def noisy_fit(self, X, y, *args, **kwargs):
        warnings.warn("parametro deprecato", FutureWarning)
        return original(self, X, y, *args, **kwargs)

    monkeypatch.setattr(GradientBoostingClassifier, "fit", noisy_fit)
    features, outcomes = world(per_period=200)
    with pytest.raises(
        RuntimeError,
        match=r"^trend, confine 1970-01-01T00:00:10\+00:00: profondità=2: warning inatteso "
        r"FutureWarning: parametro deprecato",
    ):
        fit_quarter(features, outcomes, "trend", 2, BOUNDARIES[0], BOUNDARIES[1])


def test_staged_50_equals_a_separate_50_tree_model():
    X, y = synthetic_xy(n=600)
    staged = list(fit_boosting(X, y, 2).staged_predict_proba(X))[49]
    alone = make_model(2).set_params(n_estimators=50).fit(X, y).predict_proba(X)
    assert np.allclose(staged, alone, rtol=0, atol=1e-12)


def test_fit_quarter_staged_index_is_pinned():
    features, outcomes = world(per_period=200)
    quarter = fit_quarter(features, outcomes, "base", 2, BOUNDARIES[0], BOUNDARIES[1])
    mask = training_mask(features, outcomes, "base", BOUNDARIES[0])
    alone = (
        make_model(2).set_params(n_estimators=50).fit(features.base()[mask], outcomes.outcome[mask].astype(np.int64))
    )
    X_val = features.base()[(features.signal_ms >= BOUNDARIES[0]) & (features.signal_ms < BOUNDARIES[1])]
    assert np.allclose(quarter.probabilities[50], alone.predict_proba(X_val), rtol=0, atol=1e-12)
    assert not np.allclose(quarter.probabilities[50], quarter.probabilities[200])


# ---- tutte le configurazioni sugli stessi segnali ---------------------------------------------


@pytest.fixture(scope="module")
def validated():
    features, outcomes = world(per_period=200)
    return features, outcomes, validate_boosting(features, outcomes, BOUNDARIES)


def test_one_fit_per_depth_and_quarter(monkeypatch):
    calls = []
    monkeypatch.setattr(boosting, "fit_boosting", lambda X, y, d: calls.append(d) or real_fit(X, y, d))
    features, outcomes = world(per_period=60)
    validate_boosting(features, outcomes, BOUNDARIES)
    assert len(calls) == 2 * len(DEPTHS) * (len(BOUNDARIES) - 1)


def test_runs_follow_depth_then_iterations(validated):
    _, _, runs = validated
    assert list(runs) == ["base", "trend"]
    for version in ("base", "trend"):
        assert [(r.depth, r.n_estimators) for r in runs[version]] == [(d, k) for d in DEPTHS for k in N_ESTIMATORS]
        assert {r.version for r in runs[version]} == {version}


def test_iterations_of_one_depth_share_the_quarters(validated):
    _, _, runs = validated
    for version_runs in runs.values():
        for i in range(0, len(version_runs), len(N_ESTIMATORS)):
            group = version_runs[i : i + len(N_ESTIMATORS)]
            assert all(run.quarters is group[0].quarters for run in group)


def test_both_versions_use_the_same_signals_and_labels(validated):
    _, _, runs = validated
    assert len(runs["base"]) + len(runs["trend"]) == 18
    for base, trend in zip(runs["base"], runs["trend"]):
        assert (base.depth, base.n_estimators) == (trend.depth, trend.n_estimators)
        for qb, qt in zip(base.quarters, trend.quarters):
            assert np.array_equal(qb.signal_ms, qt.signal_ms)
            assert np.array_equal(qb.labels, qt.labels)


def test_validation_signal_without_trend_is_an_error():
    features, outcomes = world(per_period=60)
    idx = int(np.flatnonzero(features.signal_ms >= BOUNDARIES[0])[0])
    features.daily_trend_pips[idx] = np.nan
    with pytest.raises(ValueError, match="senza trend"):
        validate_boosting(features, outcomes, BOUNDARIES)


def test_validate_checks_library_versions_first(monkeypatch):
    monkeypatch.setattr(walkforward, "installed_version", lambda name: "0.0.0")
    monkeypatch.setattr(boosting, "fit_boosting", lambda *args: pytest.fail("addestramento prima del controllo"))
    features, outcomes = world(per_period=60)
    with pytest.raises(RuntimeError, match="versione installata 0.0.0"):
        validate_boosting(features, outcomes, BOUNDARIES)


def _errors(run, quarter):
    p = quarter.probabilities[run.n_estimators]
    return ((p - np.eye(3)[quarter.labels]) ** 2).sum(axis=1)


def test_brier_is_per_signal_mean_and_unrounded(validated):
    _, _, runs = validated
    for version_runs in runs.values():
        for run in version_runs:
            errors = [_errors(run, q) for q in run.quarters]
            assert run.brier_by_quarter == pytest.approx([e.mean() for e in errors], abs=1e-15)
            assert run.brier == pytest.approx(np.concatenate(errors).mean(), abs=1e-15)
            assert run.brier != round(run.brier, 5)


def test_overall_brier_weights_each_signal():
    features, outcomes = world(per_period=60)
    # primo trimestre di validazione con 1 segnale, il secondo con 3: la media per segnale
    # differisce dalla media dei due Brier trimestrali
    first = np.flatnonzero((features.signal_ms >= BOUNDARIES[0]) & (features.signal_ms < BOUNDARIES[1]))[:1]
    second = np.flatnonzero((features.signal_ms >= BOUNDARIES[1]) & (features.signal_ms < BOUNDARIES[2]))[:3]
    keep = np.concatenate([np.flatnonzero(features.signal_ms < BOUNDARIES[0]), first, second])
    features = synthetic_table(
        features.signal_ms[keep], features.base()[keep], features.h4_trend_pips[keep], features.daily_trend_pips[keep]
    )
    outcomes = make(outcomes.signal_ms[keep], outcomes.outcome[keep], outcomes.known_ms[keep])
    run = validate_boosting(features, outcomes, BOUNDARIES)["base"][0]
    assert [len(q.signal_ms) for q in run.quarters] == [1, 3]
    errors = np.concatenate([_errors(run, q) for q in run.quarters])
    assert run.brier == pytest.approx(errors.mean(), abs=1e-15)
    assert abs(run.brier - np.mean(run.brier_by_quarter)) > 1e-6


def test_quarter_without_signals_has_nan_brier():
    features, outcomes = world(per_period=60)
    keep = np.flatnonzero(features.signal_ms < BOUNDARIES[1])  # nessun segnale nel secondo trimestre
    features = synthetic_table(
        features.signal_ms[keep], features.base()[keep], features.h4_trend_pips[keep], features.daily_trend_pips[keep]
    )
    outcomes = make(outcomes.signal_ms[keep], outcomes.outcome[keep], outcomes.known_ms[keep])
    run = validate_boosting(features, outcomes, BOUNDARIES)["base"][0]
    assert np.isnan(run.brier_by_quarter[1]) and not np.isnan(run.brier_by_quarter[0])
    assert run.brier == pytest.approx(run.brier_by_quarter[0], abs=1e-15)


def test_predictions_table_roundtrip(validated, tmp_path):
    _, _, runs = validated
    table = predictions_table(runs)
    n_signals = sum(len(q.signal_ms) for q in runs["base"][0].quarters)
    assert table.num_rows == 18 * n_signals
    assert table.column_names == [
        "version",
        "depth",
        "n_estimators",
        "quarter_start_utc",
        "signal_utc",
        "p_upper",
        "p_lower",
        "p_expiry",
        "outcome",
    ]
    assert table.schema == boosting.PREDICTION_SCHEMA
    assert table.schema.field("version").type == pa.string()
    assert table.schema.field("depth").type == pa.int8()
    assert table.schema.field("n_estimators").type == pa.int16()
    assert table.schema.field("quarter_start_utc").type == pa.timestamp("ms", tz="UTC")
    assert table.schema.field("signal_utc").type == pa.timestamp("ms", tz="UTC")
    for name in ("p_upper", "p_lower", "p_expiry"):
        assert table.schema.field(name).type == pa.float64()
    assert table.schema.field("outcome").type == pa.int8()
    path = tmp_path / "nuova" / "cartella" / "predictions.parquet"
    write_predictions(runs, path)
    back = pq.read_table(path)
    assert back.schema == table.schema
    assert back.equals(table)
    # la riga della configurazione (trend, 3, 100) nel secondo trimestre coincide con la run
    run = next(r for r in runs["trend"] if (r.depth, r.n_estimators) == (3, 100))
    quarter = run.quarters[1]
    rows = back.filter(
        pc.and_(
            pc.and_(pc.equal(back["version"], "trend"), pc.equal(back["depth"], 3)),
            pc.and_(
                pc.equal(back["n_estimators"], 100),
                pc.equal(back["quarter_start_utc"].cast(pa.int64()), quarter.quarter_start_ms),
            ),
        )
    )
    assert rows["signal_utc"].cast(pa.int64()).to_numpy().tolist() == quarter.signal_ms.tolist()
    p = quarter.probabilities[100]
    assert np.array_equal(rows["p_upper"].to_numpy(), p[:, 0])
    assert np.array_equal(rows["p_lower"].to_numpy(), p[:, 1])
    assert np.array_equal(rows["p_expiry"].to_numpy(), p[:, 2])
    assert rows["outcome"].to_numpy().tolist() == quarter.labels.tolist()
    assert back.column("signal_utc").to_pylist()[0].tzinfo is not None


# ---- scelta per versione e tabella dei Brier -----------------------------------------------------


def fake_quarter(start, n, initial_gap=0.0):
    """Trimestre finto: solo addestramento e previsione iniziale, senza segnali."""
    frequencies_ = np.array([0.5, 0.3, 0.2])
    return BoostingQuarter(
        start,
        TrainingSet(n=n, counts=(n // 2, n // 4, n - n // 2 - n // 4), pending=0),
        frequencies_ + initial_gap,
        frequencies_,
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int64),
        {},
        None,  # nessun modello: il trimestre finto non prevede
    )


def fake_run(version, depth, n_estimators, brier, initial_gap=0.0):
    quarters = [fake_quarter(start, 100 * (i + 1), initial_gap) for i, start in enumerate(QUARTERS_4)]
    by_quarter = [brier + 0.001 * i for i in range(4)]
    return BoostingRun(version, depth, n_estimators, quarters, by_quarter, brier)


@pytest.mark.parametrize("order", [[(3, 50), (2, 200)], [(2, 200), (3, 50)]])
def test_exact_tie_prefers_smaller_depth(order):
    runs = [fake_run("base", d, k, 0.58) for d, k in order]
    chosen = select_configuration(runs)
    assert (chosen.depth, chosen.n_estimators) == (2, 200)


@pytest.mark.parametrize("order", [[(2, 100), (2, 50)], [(2, 50), (2, 100)]])
def test_exact_tie_same_depth_prefers_fewer_iterations(order):
    runs = [fake_run("base", d, k, 0.58) for d, k in order]
    chosen = select_configuration(runs)
    assert (chosen.depth, chosen.n_estimators) == (2, 50)


def test_near_tie_is_not_a_tie():
    runs = [fake_run("base", 2, 50, 0.58 + 1e-12), fake_run("base", 4, 200, 0.58)]
    chosen = select_configuration(runs)
    assert (chosen.depth, chosen.n_estimators) == (4, 200)


def test_lowest_brier_wins_over_smaller_configuration():
    runs = [fake_run("base", 2, 50, 0.59), fake_run("base", 3, 100, 0.57), fake_run("base", 4, 200, 0.58)]
    assert (select_configuration(runs).depth, select_configuration(runs).n_estimators) == (3, 100)


def test_selection_without_runs_is_an_error():
    with pytest.raises(ValueError, match="nessuna"):
        select_configuration([])


def test_selection_is_per_version():
    runs = {
        "base": [fake_run("base", 2, 50, 0.58), fake_run("base", 3, 50, 0.57), fake_run("base", 4, 50, 0.59)],
        "trend": [fake_run("trend", 2, 50, 0.56), fake_run("trend", 3, 50, 0.57), fake_run("trend", 4, 50, 0.58)],
    }
    assert select_configuration(runs["base"]).depth == 3
    assert select_configuration(runs["trend"]).depth == 2


def _table_runs():
    return {
        "base": [fake_run("base", d, k, 0.60 - 0.001 * (d + k / 100)) for d in DEPTHS for k in N_ESTIMATORS],
        "trend": [
            fake_run("trend", d, k, 0.61 - 0.001 * (d + k / 100), initial_gap=1e-10)
            for d in DEPTHS
            for k in N_ESTIMATORS
        ],
    }


def test_brier_table_has_reference_beside_each_quarter():
    runs = _table_runs()
    table = brier_table(runs, fake_reference(), 0.64503)
    lines = table.splitlines()
    assert "sklearn.ensemble.GradientBoostingClassifier" in lines[0] and "1.9.1" in lines[0]
    header = next(line for line in lines if line.startswith("| versione |"))
    assert header == "| versione | profondità | iterazioni | T1 | T2 | T3 | T4 | complessivo | scelta |"
    reference_row = next(line for line in lines if "riferimento principale" in line)
    assert all(v in reference_row for v in ("0.63001", "0.64002", "0.65003", "0.66004", "0.64503"))
    for version, version_runs in runs.items():
        chosen = select_configuration(version_runs)
        for run in version_runs:
            row = next(line for line in lines if line.startswith(f"| {version} | {run.depth} | {run.n_estimators} |"))
            assert all(f"{b:.5f}" in row for b in run.brier_by_quarter)
            assert f"{run.brier:.5f}" in row
            assert row.rstrip("| ").endswith("sì") == (run is chosen)
    assert sum(1 for line in lines if line.rstrip("| ").endswith("sì")) == 2


def test_brier_table_reports_training_counts_and_initial_gap():
    table = brier_table(_table_runs(), fake_reference(), 0.64503)
    first = _table_runs()["base"][0].quarters[0].training
    assert f"n={first.n}, superiore {first.counts[0]}, inferiore {first.counts[1]}, scadenza {first.counts[2]}" in table
    assert "1970-01-01T00:00:10+00:00" in table
    assert "Scarto massimo della previsione iniziale" in table
    assert "base: 0.00e+00" in table and "trend: 1.00e-10" in table


# ---- archivio reale: primo trimestre, un solo addestramento -------------------------------------


@pytest.mark.archive
@pytest.mark.slow
def test_first_boundary_on_the_archive_matches_the_expected_training(archive_pipeline, expected):
    """Il walk-forward intero resta a S13 (minuti): qui un solo addestramento, versione base, profondità 2."""
    from forex_prediction.brier import QUARTER_STARTS_UTC

    quarter = fit_quarter(
        archive_pipeline.features, archive_pipeline.outcomes, "base", 2, QUARTER_STARTS_UTC[0], QUARTER_STARTS_UTC[1]
    )
    n, counts = expected["training"]["n"][0], expected["training"]["counts"][0]
    assert quarter.training.n == n and list(quarter.training.counts) == counts
    assert np.abs(quarter.initial - np.array(counts) / n).max() <= INITIAL_TOLERANCE
    assert len(quarter.signal_ms) == expected["reconciliation"]["admitted"][0]
    assert sorted(quarter.probabilities) == list(N_ESTIMATORS)


def test_predict_stage_matches_the_stored_probabilities():
    # sintetico: primo trimestre di `world()`; ogni stadio rifà le probabilità registrate
    features, outcomes = world(per_period=200)
    q = fit_quarter(features, outcomes, "trend", 2, BOUNDARIES[0], BOUNDARIES[1])
    X_val = features.trend()[(features.signal_ms >= BOUNDARIES[0]) & (features.signal_ms < BOUNDARIES[1])]
    for n in N_ESTIMATORS:
        assert np.array_equal(predict_stage(q.model, X_val, n), q.probabilities[n])
