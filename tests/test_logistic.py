import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from synth import BOUNDARIES, make, synthetic_table, synthetic_xy, world

from forex_prediction import logistic, walkforward
from forex_prediction.brier import QuarterReport, TrainingSet
from forex_prediction.features import BASE_COLUMNS, TREND_COLUMNS
from forex_prediction.logistic import (
    C_VALUES,
    ConvergenceFailure,
    LogisticRun,
    brier_table,
    fit_logistic,
    fit_standardizer,
    pip_columns,
    predictions_table,
    select_c,
    validate_logistic,
    walk_forward,
    write_predictions,
)
from forex_prediction.walkforward import training_mask


def test_pip_columns():
    assert pip_columns(BASE_COLUMNS) == (0, 1, 2)
    assert pip_columns(TREND_COLUMNS) == (0, 1, 2, 7, 8)


def test_statistics_come_from_training_only():
    train = np.array([[0.0], [2.0], [4.0]])
    test = np.array([[100.0]])
    standardizer = fit_standardizer(train, (0,))
    assert standardizer.mean == pytest.approx([2.0])
    assert standardizer.std == pytest.approx([np.sqrt(8 / 3)])
    assert standardizer.transform(test)[0, 0] == pytest.approx((100.0 - 2.0) / np.sqrt(8 / 3))


def test_constant_pip_feature_is_zero_in_training_and_prediction(recwarn):
    train = np.full((4, 1), 5.0)
    test = np.array([[9.0]])
    standardizer = fit_standardizer(train, (0,))
    assert standardizer.constant == (0,)
    assert (standardizer.transform(train) == 0.0).all()
    assert (standardizer.transform(test) == 0.0).all()
    assert len(recwarn) == 0  # nessun warning di divisione


def test_session_indicators_stay_binary():
    rng = np.random.default_rng(0)
    X = np.hstack([rng.normal(size=(20, 3)), rng.integers(0, 2, size=(20, 4)).astype(float)])
    transformed = fit_standardizer(X, pip_columns(BASE_COLUMNS)).transform(X)
    assert (transformed[:, 3:] == X[:, 3:]).all()
    assert not np.allclose(transformed[:, :3], X[:, :3])


def test_transform_does_not_modify_input():
    X = np.array([[0.0, 1.0], [2.0, 0.0], [4.0, 1.0]])
    original = X.copy()
    standardizer = fit_standardizer(X, (0,))
    result = standardizer.transform(X)
    assert (X == original).all()
    assert result is not X


@pytest.mark.parametrize("rows", [3, 6, 7])
def test_non_dyadic_constant_pip_feature_is_zero(rows, recwarn):
    train = np.full((rows, 1), 0.1)
    assert train.std() != 0  # il caso difficile: numpy stima una std di circa 1e-17
    test = np.array([[0.1], [0.7]])
    standardizer = fit_standardizer(train, (0,))
    assert standardizer.constant == (0,)
    assert (standardizer.transform(train) == 0.0).all()
    assert (standardizer.transform(test) == 0.0).all()
    assert len(recwarn) == 0


def test_model_parameters_follow_the_spec():
    X, y = synthetic_xy()
    model, _ = fit_logistic(X, y, 0.1)
    params = model.get_params()
    assert params["C"] == 0.1
    assert params["l1_ratio"] == 0.0
    assert params["solver"] == "lbfgs"
    assert params["tol"] == 1e-4
    assert params["fit_intercept"] is True
    assert params["class_weight"] is None
    assert params["max_iter"] == 200
    assert model.coef_.shape == (3, 3)
    assert model.intercept_.shape == (3,)


def test_converges_on_first_attempt():
    X, y = synthetic_xy()
    _, record = fit_logistic(X, y, 1.0)
    assert record.c == 1.0
    assert record.attempts == 1
    assert record.converged is True
    assert 0 < record.n_iter <= 200
    assert record.message == ""


def test_retries_once_with_the_second_limit():
    X, y = synthetic_xy()
    model, record = fit_logistic(X, y, 1.0, max_iter=(2, 1000))
    assert record.attempts == 2
    assert record.converged is True
    assert "ITERATIONS REACHED LIMIT" in record.message
    assert model.max_iter == 1000


def test_second_failure_raises():
    X, y = synthetic_xy()
    with pytest.raises(ConvergenceFailure, match="C=0.1"):
        fit_logistic(X, y, 0.1, max_iter=(2, 3))


def test_second_failure_message_carries_scipy_text():
    X, y = synthetic_xy()
    with pytest.raises(ConvergenceFailure, match="ITERATIONS REACHED LIMIT"):
        fit_logistic(X, y, 0.1, max_iter=(2, 3))


def test_missing_class_is_an_error():
    X, y = synthetic_xy()
    y = np.where(y == 1, 0, y)
    with pytest.raises(ValueError, match=r"classi presenti \[0, 2\].*manca la classe \[1\]"):
        fit_logistic(X, y, 5.0)


def test_penalty_reduces_weights():
    X, y = synthetic_xy()
    strong, _ = fit_logistic(X, y, 0.1)
    weak, _ = fit_logistic(X, y, 10.0)
    assert np.linalg.norm(strong.coef_) < np.linalg.norm(weak.coef_)


def test_unexpected_warning_is_an_error(monkeypatch):
    import warnings

    from sklearn.linear_model import LogisticRegression

    original = LogisticRegression.fit

    def noisy_fit(self, X, y):
        warnings.warn("parametro deprecato", FutureWarning)
        return original(self, X, y)

    monkeypatch.setattr(LogisticRegression, "fit", noisy_fit)
    X, y = synthetic_xy()
    with pytest.raises(RuntimeError, match="parametro deprecato"):
        fit_logistic(X, y, 1.0)


# ---- walk-forward -------------------------------------------------------------------------


def test_each_quarter_retrains_from_scratch_on_growing_history():
    features, outcomes = world()
    run = walk_forward(features, outcomes, "base", 1.0, BOUNDARIES)
    assert [q.quarter_start_ms for q in run.quarters] == BOUNDARIES[:2]
    first, second = run.quarters
    assert second.training.n > first.training.n
    # entrano nel secondo addestramento il segnale ancora in attesa al primo confine e gli esempi
    # del primo trimestre con esito noto prima del secondo confine
    assert first.training.pending == 1
    in_first_quarter = (features.signal_ms >= BOUNDARIES[0]) & (outcomes.known_ms < BOUNDARIES[1])
    assert second.training.n == first.training.n + first.training.pending + int(
        (in_first_quarter & (features.signal_ms < BOUNDARIES[1])).sum()
    )
    # il secondo modello coincide con un addestramento diretto sugli stessi esempi: nessuno stato precedente
    mask = training_mask(features, outcomes, "base", BOUNDARIES[1])
    X = features.base()
    standardizer = fit_standardizer(X[mask], pip_columns(BASE_COLUMNS))
    model, _ = fit_logistic(standardizer.transform(X[mask]), outcomes.outcome[mask], 1.0)
    validation = (features.signal_ms >= BOUNDARIES[1]) & (features.signal_ms < BOUNDARIES[2])
    expected = model.predict_proba(standardizer.transform(X[validation]))
    np.testing.assert_allclose(second.probabilities, expected)
    assert second.signal_ms.tolist() == features.signal_ms[validation].tolist()


def test_class_counts_are_reported():
    features, outcomes = world()
    run = walk_forward(features, outcomes, "base", 1.0, BOUNDARIES)
    known = outcomes.known_ms < BOUNDARIES[0]
    by_hand = tuple(int((known & (outcomes.outcome == o)).sum()) for o in (0, 1, 2))
    assert run.quarters[0].training.counts == by_hand
    assert (
        run.quarters[0].training.n
        == sum(by_hand)
        == int(training_mask(features, outcomes, "base", BOUNDARIES[0]).sum())
    )


def test_trend_training_counts_follow_the_mask():
    features, outcomes = world()
    features.daily_trend_pips[3] = np.nan  # segnale di addestramento senza trend
    base = walk_forward(features, outcomes, "base", 1.0, BOUNDARIES)
    trend = walk_forward(features, outcomes, "trend", 1.0, BOUNDARIES)
    assert trend.quarters[0].training.n == base.quarters[0].training.n - 1
    assert trend.quarters[0].signal_ms.tolist() == base.quarters[0].signal_ms.tolist()


def test_equal_weight_per_example():
    features, outcomes = world()
    reference = walk_forward(features, outcomes, "base", 1.0, BOUNDARIES)
    # si duplica un esempio di addestramento: stessi segnali di validazione, un esempio in più
    k = 5
    order = np.concatenate([np.arange(k + 1), [k], np.arange(k + 1, len(features.signal_ms))])
    doubled_features = synthetic_table(
        features.signal_ms[order],
        features.base()[order],
        features.h4_trend_pips[order],
        features.daily_trend_pips[order],
    )
    doubled_outcomes = make(outcomes.signal_ms[order], outcomes.outcome[order], outcomes.known_ms[order])
    doubled = walk_forward(doubled_features, doubled_outcomes, "base", 1.0, BOUNDARIES)
    assert doubled.quarters[0].training.n == reference.quarters[0].training.n + 1
    assert not np.allclose(doubled.quarters[0].probabilities, reference.quarters[0].probabilities, rtol=0, atol=1e-12)


def test_validation_is_attributed_to_emission_quarter():
    features, outcomes = world()
    # emesso 1 ms prima del secondo confine, esito noto dopo il confine: resta nel primo trimestre
    signal = np.append(features.signal_ms, BOUNDARIES[1] - 1)
    order = np.argsort(signal, kind="stable")
    X = np.vstack([features.base(), features.base()[-1]])
    extra_features = synthetic_table(
        signal[order],
        X[order],
        np.append(features.h4_trend_pips, 0.0)[order],
        np.append(features.daily_trend_pips, 0.0)[order],
    )
    extra_outcomes = make(
        signal[order], np.append(outcomes.outcome, 1)[order], np.append(outcomes.known_ms, BOUNDARIES[1] + 5)[order]
    )
    run = walk_forward(extra_features, extra_outcomes, "base", 1.0, BOUNDARIES)
    assert BOUNDARIES[1] - 1 in run.quarters[0].signal_ms.tolist()
    assert BOUNDARIES[1] - 1 not in run.quarters[1].signal_ms.tolist()
    # non è nell'addestramento del secondo trimestre (esito non ancora noto)
    plain = walk_forward(features, outcomes, "base", 1.0, BOUNDARIES)
    assert run.quarters[1].training.n == plain.quarters[1].training.n


def test_brier_is_per_signal_mean_and_unrounded():
    features, outcomes = world()
    run = walk_forward(features, outcomes, "base", 1.0, BOUNDARIES)
    errors = []
    for q in run.quarters:
        assert q.probabilities.shape == (len(q.signal_ms), 3)
        np.testing.assert_allclose(q.probabilities.sum(axis=1), 1.0)
        e = ((q.probabilities - np.eye(3)[q.labels]) ** 2).sum(axis=1)
        assert q.brier == pytest.approx(e.mean(), abs=1e-15)
        errors.append(e)
    assert run.brier == pytest.approx(np.concatenate(errors).mean(), abs=1e-15)
    assert (run.version, run.c) == ("base", 1.0)


def test_indeterminate_validation_signals_are_not_scored():
    features, outcomes = world()
    idx = int(np.flatnonzero(features.signal_ms >= BOUNDARIES[0])[0])
    outcomes.outcome[idx] = -1
    outcomes.known_ms[idx] = -1
    run = walk_forward(features, outcomes, "base", 1.0, BOUNDARIES)
    assert features.signal_ms[idx] not in run.quarters[0].signal_ms.tolist()


def test_validation_without_trend_is_an_error():
    features, outcomes = world()
    idx = int(np.flatnonzero(features.signal_ms >= BOUNDARIES[0])[0])
    features.daily_trend_pips[idx] = np.nan
    walk_forward(features, outcomes, "base", 1.0, BOUNDARIES)  # la base non usa il trend
    with pytest.raises(ValueError, match="senza trend"):
        walk_forward(features, outcomes, "trend", 1.0, BOUNDARIES)


def test_missing_class_names_the_boundary():
    features, outcomes = world()
    outcomes.outcome[:] = np.where(outcomes.outcome == 1, 0, outcomes.outcome)
    with pytest.raises(ValueError, match=r"base, confine 1970-01-01T00:00:10.*manca la classe \[1\]"):
        walk_forward(features, outcomes, "base", 1.0, BOUNDARIES)


def test_convergence_failure_names_the_boundary(monkeypatch):
    def failing(X, y, c):
        raise ConvergenceFailure(f"C={c}: nessuna convergenza")

    monkeypatch.setattr(logistic, "fit_logistic", failing)
    features, outcomes = world()
    with pytest.raises(ConvergenceFailure, match=r"trend, confine 1970-01-01T00:00:10.*C=0.1"):
        walk_forward(features, outcomes, "trend", 0.1, BOUNDARIES)


# ---- base e trend sugli stessi segnali ------------------------------------------------------


def test_both_versions_use_the_same_signals_and_labels():
    features, outcomes = world()
    runs = validate_logistic(features, outcomes, BOUNDARIES)
    assert list(runs) == ["base", "trend"]
    for base, trend in zip(runs["base"], runs["trend"]):
        assert base.c == trend.c
        for qb, qt in zip(base.quarters, trend.quarters):
            assert np.array_equal(qb.signal_ms, qt.signal_ms)
            assert np.array_equal(qb.labels, qt.labels)


def test_runs_follow_the_order_of_c_values():
    features, outcomes = world()
    runs = validate_logistic(features, outcomes, BOUNDARIES)
    for version in ("base", "trend"):
        assert [run.c for run in runs[version]] == list(C_VALUES)
        assert {run.version for run in runs[version]} == {version}


def test_validation_signal_without_trend_is_an_error():
    features, outcomes = world()
    idx = int(np.flatnonzero(features.signal_ms >= BOUNDARIES[0])[0])
    features.daily_trend_pips[idx] = np.nan
    with pytest.raises(ValueError, match="senza trend"):
        validate_logistic(features, outcomes, BOUNDARIES)


def test_validate_checks_library_versions_first(monkeypatch):
    monkeypatch.setattr(walkforward, "installed_version", lambda name: "0.0.0")
    features, outcomes = world()
    with pytest.raises(RuntimeError, match="versione installata 0.0.0"):
        validate_logistic(features, outcomes, BOUNDARIES)


def test_probabilities_are_complete():
    features, outcomes = world()
    runs = validate_logistic(features, outcomes, BOUNDARIES)
    for version_runs in runs.values():
        for run in version_runs:
            for quarter in run.quarters:
                p = quarter.probabilities
                assert p.shape == (len(quarter.signal_ms), 3)
                assert len(p) > 0
                assert ((p > 0) & (p < 1)).all()
                assert np.abs(p.sum(axis=1) - 1.0).max() < 1e-12


def test_predictions_table_roundtrip(tmp_path):
    features, outcomes = world()
    runs = validate_logistic(features, outcomes, BOUNDARIES)
    table = predictions_table(runs)
    n_signals = sum(len(q.signal_ms) for q in runs["base"][0].quarters)
    assert table.num_rows == 6 * n_signals
    assert table.schema.field("version").type == pa.string()
    assert table.schema.field("c").type == pa.float64()
    assert table.schema.field("quarter_start_utc").type == pa.timestamp("ms", tz="UTC")
    assert table.schema.field("signal_utc").type == pa.timestamp("ms", tz="UTC")
    for name in ("p_upper", "p_lower", "p_expiry"):
        assert table.schema.field(name).type == pa.float64()
    assert table.schema.field("outcome").type == pa.int8()
    assert table.column_names == [
        "version",
        "c",
        "quarter_start_utc",
        "signal_utc",
        "p_upper",
        "p_lower",
        "p_expiry",
        "outcome",
    ]
    path = tmp_path / "nuova" / "cartella" / "predictions.parquet"
    write_predictions(runs, path)
    back = pq.read_table(path)
    assert back.schema == table.schema
    assert back.equals(table)
    first = runs["base"][0].quarters[0]
    assert back.column("signal_utc").to_pylist()[0].tzinfo is not None
    assert back.column("signal_utc").cast(pa.int64()).to_pylist()[0] == int(first.signal_ms[0])
    assert back.column("version").to_pylist()[0] == "base"
    assert back.column("c").to_pylist()[0] == C_VALUES[0]


# ---- archivio reale -----------------------------------------------------------------------


@pytest.mark.archive
@pytest.mark.slow
def test_logistic_on_the_18844_signals(archive_pipeline, expected):
    runs = validate_logistic(archive_pipeline.features, archive_pipeline.outcomes)
    reference = np.concatenate([q.signal_ms for q in runs["base"][0].quarters])
    for version, version_runs in runs.items():
        assert [run.c for run in version_runs] == list(C_VALUES)
        for run in version_runs:
            assert sum(len(q.labels) for q in run.quarters) == expected["brier"]["signals"]
            assert np.array_equal(np.concatenate([q.signal_ms for q in run.quarters]), reference)


# ---- Brier trimestrali accanto al riferimento e scelta di C ----------------------------------

QUARTERS_4 = [10_000, 20_000, 30_000, 40_000, 50_000]  # quattro trimestri sintetici


def fake_run(version, c, brier):
    return LogisticRun(version, c, [], brier)


def fake_reference(briers=(0.63001, 0.64002, 0.65003, 0.66004)):
    training = TrainingSet(n=10, counts=(5, 3, 2), pending=0)
    return [QuarterReport(start, 3, (1, 1, 1), training, b) for start, b in zip(QUARTERS_4[:-1], briers)]


def test_overall_brier_weights_each_signal():
    features, outcomes = world(QUARTERS_4[:3], per_period=60)
    # primo trimestre di validazione con 1 segnale, il secondo con 3: la media pesata per segnale
    # differisce dalla media dei due Brier trimestrali
    first = np.flatnonzero((features.signal_ms >= QUARTERS_4[0]) & (features.signal_ms < QUARTERS_4[1]))[:1]
    second = np.flatnonzero((features.signal_ms >= QUARTERS_4[1]) & (features.signal_ms < QUARTERS_4[2]))[:3]
    keep = np.concatenate([np.flatnonzero(features.signal_ms < QUARTERS_4[0]), first, second])
    features = synthetic_table(
        features.signal_ms[keep], features.base()[keep], features.h4_trend_pips[keep], features.daily_trend_pips[keep]
    )
    outcomes = make(outcomes.signal_ms[keep], outcomes.outcome[keep], outcomes.known_ms[keep])
    run = walk_forward(features, outcomes, "base", 1.0, QUARTERS_4[:3])
    assert [len(q.signal_ms) for q in run.quarters] == [1, 3]
    errors = np.concatenate([((q.probabilities - np.eye(3)[q.labels]) ** 2).sum(axis=1) for q in run.quarters])
    assert run.brier == pytest.approx(errors.mean(), abs=1e-15)
    mean_of_quarters = (run.quarters[0].brier + run.quarters[1].brier) / 2
    assert abs(run.brier - mean_of_quarters) > 1e-6


def test_select_c_uses_unrounded_minimum():
    runs = [fake_run("base", 0.1, 0.5826181), fake_run("base", 1.0, 0.5826179), fake_run("base", 10.0, 0.59)]
    assert round(runs[0].brier, 5) == round(runs[1].brier, 5)
    assert select_c(runs).c == 1.0


def test_selection_is_per_version():
    runs = {
        "base": [fake_run("base", 0.1, 0.58), fake_run("base", 1.0, 0.57), fake_run("base", 10.0, 0.59)],
        "trend": [fake_run("trend", 0.1, 0.56), fake_run("trend", 1.0, 0.57), fake_run("trend", 10.0, 0.58)],
    }
    assert select_c(runs["base"]).c == 1.0
    assert select_c(runs["trend"]).c == 0.1


def test_brier_table_has_reference_beside_each_quarter():
    features, outcomes = world(QUARTERS_4, per_period=40)
    runs = validate_logistic(features, outcomes, QUARTERS_4)
    reference = fake_reference()
    table = brier_table(runs, reference, 0.64503)
    lines = table.splitlines()
    for value in ("0.63001", "0.64002", "0.65003", "0.66004", "0.64503"):
        assert value in table
    reference_row = next(line for line in lines if "riferimento principale" in line)
    assert all(v in reference_row for v in ("0.63001", "0.64002", "0.65003", "0.66004", "0.64503"))
    for version, version_runs in runs.items():
        for run in version_runs:
            row = next(line for line in lines if line.startswith(f"| {version} | {run.c:g} |"))
            for q in run.quarters:
                assert f"{q.brier:.5f}" in row
            assert f"{run.brier:.5f}" in row
            chosen = run is select_c(version_runs)
            assert row.rstrip("| ").endswith("sì") == chosen
    assert sum(1 for line in lines if line.rstrip("| ").endswith("sì")) == 2
    # conteggi di addestramento per versione e confine sotto la tabella
    first = runs["base"][0].quarters[0].training
    assert f"n={first.n}" in table


# ---- parità esatta ---------------------------------------------------------------------------


@pytest.mark.parametrize("order", [(10.0, 1.0), (1.0, 10.0)])
def test_exact_tie_prefers_smaller_c(order):
    tie = 0.5826181
    runs = [fake_run("base", c, tie) for c in order] + [fake_run("base", 0.1, 0.59)]
    assert select_c(runs).c == 1.0


def test_near_tie_is_not_a_tie():
    x = 0.5826181
    runs = [fake_run("base", 0.1, x + 1e-12), fake_run("base", 10.0, x)]
    assert select_c(runs).c == 10.0
    assert select_c(runs[::-1]).c == 10.0


def test_quarter_fit_keeps_the_model():
    # sintetico: due trimestri di `world()`; il modello conservato rifà le probabilità registrate
    features, outcomes = world()
    run = walk_forward(features, outcomes, "base", 1.0, BOUNDARIES)
    X = features.base()
    for q, start, end in zip(run.quarters, BOUNDARIES[:-1], BOUNDARIES[1:]):
        X_val = X[(features.signal_ms >= start) & (features.signal_ms < end)]
        assert np.array_equal(q.model.predict_proba(q.standardizer.transform(X_val)), q.probabilities)
