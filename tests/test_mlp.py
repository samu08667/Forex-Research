import importlib

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pytest
from reference_quarters import QUARTERS_4, fake_reference
from synth import BOUNDARIES, make, synthetic_table, synthetic_xy, world

from forex_prediction import mlp, walkforward
from forex_prediction.brier import TrainingSet, training_set
from forex_prediction.mlp import (
    BATCH_SIZE,
    BETA1,
    BETA2,
    EPSILON,
    EXTENSION_CHECKPOINTS,
    FIRST_EPOCHS,
    HIDDEN_SIZES,
    LEARNING_RATE,
    MAX_EPOCHS,
    MIN_IMPROVEMENT,
    PREDICTION_SCHEMA,
    SEED,
    Extension,
    MLPQuarter,
    MLPRun,
    MLPTraining,
    MLPValidation,
    brier_table,
    extension_decision,
    fit_quarter,
    predict_weights,
    predictions_table,
    select_configuration,
    validate_combination,
    validate_mlp,
    write_predictions,
)
from forex_prediction.walkforward import (
    MODEL_LIBRARIES,
    PINNED_LIBRARIES,
    VERSIONS,
    Standardizer,
    fit_standardizer,
    pip_columns,
    training_mask,
    usable_rows,
)


def test_mlp_library_is_registered():
    assert MODEL_LIBRARIES["mlp"] == "forex_prediction.mlp.MLPTraining (numpy)"
    assert PINNED_LIBRARIES["numpy"] == "2.5.5"


def test_constants_follow_the_spec():
    assert HIDDEN_SIZES == (8, 16) and FIRST_EPOCHS == (10, 25, 50)
    assert EXTENSION_CHECKPOINTS == (50, 100, 200) and MAX_EPOCHS == 400 and MIN_IMPROVEMENT == 0.001
    assert (BATCH_SIZE, LEARNING_RATE, BETA1, BETA2, EPSILON, SEED) == (64, 0.001, 0.9, 0.999, 1e-8, 42)


def test_mlp_library_resolves_to_the_class():
    module, name = MODEL_LIBRARIES["mlp"].removesuffix(" (numpy)").rsplit(".", 1)
    assert getattr(importlib.import_module(module), name) is mlp.MLPTraining


def test_initialization_follows_the_spec():
    X, y = synthetic_xy(n=200)
    net = MLPTraining(X, y, 8)
    rng = np.random.default_rng(42)
    assert np.array_equal(net.W1, rng.normal(0.0, np.sqrt(2 / 3), (3, 8)))
    bound = np.sqrt(6 / (8 + 3))
    assert np.array_equal(net.W2, rng.uniform(-bound, bound, (8, 3)))
    assert not net.b1.any() and not net.b2.any() and net.epochs == 0 and net.steps == 0


def test_gradients_match_finite_differences():
    X, y = synthetic_xy(n=30)
    net = MLPTraining(X, y, 16)
    analytic = net.gradients(X, y)
    step = 1e-6
    for parameter, gradient in zip((net.W1, net.b1, net.W2, net.b2), analytic):
        numeric = np.empty_like(parameter)
        for index in np.ndindex(parameter.shape):
            saved = parameter[index]
            parameter[index] = saved + step
            up = net.loss(X, y)
            parameter[index] = saved - step
            down = net.loss(X, y)
            parameter[index] = saved
            numeric[index] = (up - down) / (2 * step)
        assert np.allclose(numeric, gradient, rtol=1e-6, atol=1e-9)


def test_first_step_follows_adam():
    X, y = synthetic_xy(n=64)
    net = MLPTraining(X, y, 8)
    before = [p.copy() for p in (net.W1, net.b1, net.W2, net.b2)]
    grads = net.gradients(X, y)  # unico gruppo da 64: la media non dipende dall'ordine
    net.train_to(1)
    for p0, g, p1 in zip(before, grads, (net.W1, net.b1, net.W2, net.b2)):
        assert np.allclose(p1, p0 - 0.001 * g / (np.abs(g) + 1e-8), rtol=0, atol=1e-15)


def test_last_small_batch_is_an_update():
    X, y = synthetic_xy(n=130)
    net = MLPTraining(X, y, 8)
    net.train_to(2)
    assert net.steps == 6 and net.epochs == 2  # 64 + 64 + 2 per epoca


def test_extension_equals_uninterrupted_training():
    X, y = synthetic_xy(n=300)
    a = MLPTraining(X, y, 16)
    a.train_to(50)
    a.predict_proba(X)
    a.train_to(100)
    b = MLPTraining(X, y, 16)
    b.train_to(100)
    for pa_, pb in zip((a.W1, a.b1, a.W2, a.b2), (b.W1, b.b1, b.W2, b.b2)):
        assert np.array_equal(pa_, pb)
    assert a.steps == b.steps


def test_probabilities_are_softmax_and_sum_to_one():
    X, y = synthetic_xy(n=200)
    net = MLPTraining(X, y, 16)
    net.train_to(5)
    for inputs in (X, X * 1e3):
        probabilities = net.predict_proba(inputs)
        assert probabilities.shape == (len(inputs), 3)
        assert np.isfinite(probabilities).all() and (probabilities >= 0).all()
        assert np.allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    hidden = np.maximum(X @ net.W1 + net.b1, 0.0)
    scores = hidden @ net.W2 + net.b2
    expected = np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)
    assert np.allclose(net.predict_proba(X), expected, rtol=0, atol=1e-12)


def test_same_seed_same_weights():
    X, y = synthetic_xy(n=200)
    a = MLPTraining(X, y, 8)
    a.train_to(10)
    b = MLPTraining(X, y, 8)
    b.train_to(10)
    for pa_, pb in zip((a.W1, a.b1, a.W2, a.b2), (b.W1, b.b1, b.W2, b.b2)):
        assert np.array_equal(pa_, pb)


def test_missing_class_is_an_error():
    X, y = synthetic_xy(n=200)
    keep = y != 2
    with pytest.raises(ValueError, match=r"\[2\]"):
        MLPTraining(X[keep], y[keep], 8)


def test_training_cannot_go_back():
    X, y = synthetic_xy(n=200)
    net = MLPTraining(X, y, 8)
    net.train_to(10)
    with pytest.raises(ValueError, match="già a 10 epoche: non può tornare a 5"):
        net.train_to(5)
    assert net.epochs == 10


def test_non_finite_parameters_are_an_error():
    X, y = synthetic_xy(n=200)
    net = MLPTraining(X * 1e300, y, 8)
    with pytest.raises(RuntimeError, match="epoca 1"):
        net.train_to(3)


# ---- un trimestre di walk-forward ----------------------------------------------------------------

real_training = MLPTraining


def test_each_quarter_retrains_on_growing_history():
    features, outcomes = world(per_period=200)
    q1 = fit_quarter(features, outcomes, "base", 8, BOUNDARIES[0], BOUNDARIES[1])
    q2 = fit_quarter(features, outcomes, "base", 8, BOUNDARIES[1], BOUNDARIES[2])
    assert q2.training.n > q1.training.n
    assert q1.training == training_set(outcomes, BOUNDARIES[0])
    assert isinstance(q1, MLPQuarter) and q1.network is not q2.network
    assert q1.network.epochs == 0 and q1.probabilities == {}
    assert q1.X_val.shape == (200, 7) and len(q1.signal_ms) == len(q1.labels) == 200
    assert len(q1.network.y) == q1.training.n and len(q2.network.y) == q2.training.n
    q1.advance_to(10)
    q2.advance_to(10)
    assert q1.probabilities[10].shape == (200, 3)
    assert np.allclose(q1.probabilities[10].sum(axis=1), 1.0)
    assert not np.allclose(q1.network.W1, q2.network.W1)


def test_advance_to_keeps_every_duration_and_continues_the_same_network():
    features, outcomes = world(per_period=200)
    quarter = fit_quarter(features, outcomes, "base", 16, BOUNDARIES[0], BOUNDARIES[1])
    quarter.advance_to(5)
    quarter.advance_to(10)
    assert sorted(quarter.probabilities) == [5, 10] and quarter.network.epochs == 10
    assert not np.allclose(quarter.probabilities[5], quarter.probabilities[10])
    alone = real_training(quarter.network.X, quarter.network.y, 16)
    alone.train_to(10)
    assert np.array_equal(quarter.probabilities[10], alone.predict_proba(quarter.X_val))


def test_example_known_at_the_boundary_is_excluded():
    features, outcomes = world(per_period=200)
    before = fit_quarter(features, outcomes, "base", 8, BOUNDARIES[0], BOUNDARIES[1]).training.n
    outcomes.known_ms[0] = BOUNDARIES[0]  # noto esattamente al confine: fuori
    outcomes.known_ms[1] = BOUNDARIES[0] - 1  # noto un millisecondo prima: dentro
    after = fit_quarter(features, outcomes, "base", 8, BOUNDARIES[0], BOUNDARIES[1])
    assert after.training.n == before - 1 and len(after.network.y) == before - 1


def test_network_receives_standardized_training(monkeypatch):
    seen = []
    monkeypatch.setattr(
        mlp, "MLPTraining", lambda X, y, hidden, *args: seen.append(X.copy()) or real_training(X, y, hidden, *args)
    )
    features, outcomes = world(per_period=200)
    fit_quarter(features, outcomes, "base", 8, BOUNDARIES[0], BOUNDARIES[1])
    mask = training_mask(features, outcomes, "base", BOUNDARIES[0])
    raw = features.base()[mask]
    X = seen[0]
    assert X.shape == raw.shape
    pips = list(pip_columns(VERSIONS["base"]))
    assert pips == [0, 1, 2]
    assert np.allclose(X[:, pips].mean(axis=0), 0.0, atol=1e-12)
    assert np.allclose(X[:, pips].std(axis=0, ddof=0), 1.0, atol=1e-12)
    assert np.array_equal(X[:, 3:], raw[:, 3:])


def test_validation_uses_training_statistics():
    features, outcomes = world(per_period=200)
    quarter = fit_quarter(features, outcomes, "base", 8, BOUNDARIES[0], BOUNDARIES[1])
    mask = training_mask(features, outcomes, "base", BOUNDARIES[0])
    expected = fit_standardizer(features.base()[mask], pip_columns(VERSIONS["base"]))
    assert np.array_equal(quarter.standardizer.mean, expected.mean)
    assert np.array_equal(quarter.standardizer.std, expected.std)
    sel = (features.signal_ms >= BOUNDARIES[0]) & (features.signal_ms < BOUNDARIES[1])
    assert np.array_equal(quarter.X_val, quarter.standardizer.transform(features.base()[sel]))
    assert np.array_equal(quarter.signal_ms, features.signal_ms[sel])
    assert np.array_equal(quarter.labels, outcomes.outcome[sel].astype(np.int64))
    assert not np.allclose(quarter.X_val[:, :3].mean(axis=0), 0.0, atol=1e-12)  # non è ristandardizzata


def test_trend_training_excludes_suspended_daily_trend():
    features, outcomes = world(per_period=200)
    features.daily_trend_pips[:30] = np.nan  # trend giornaliero sospeso in 30 segnali di addestramento
    base = fit_quarter(features, outcomes, "base", 8, BOUNDARIES[0], BOUNDARIES[1])
    trend = fit_quarter(features, outcomes, "trend", 8, BOUNDARIES[0], BOUNDARIES[1])
    assert trend.training.n == base.training.n - 30
    assert len(trend.network.y) == trend.training.n and trend.network.X.shape[1] == 9
    assert not np.isnan(trend.network.X).any()
    assert trend.X_val.shape == (200, 9)
    assert (~usable_rows(features, "trend")).sum() == 30


def test_no_sample_weight_and_counts_are_reported():
    features, outcomes = world(per_period=200)
    quarter = fit_quarter(features, outcomes, "base", 8, BOUNDARIES[0], BOUNDARIES[1])
    mask = training_mask(features, outcomes, "base", BOUNDARIES[0])
    counts = tuple(int((outcomes.outcome[mask] == c).sum()) for c in (0, 1, 2))
    assert quarter.training.counts == counts and quarter.training.n == mask.sum()
    assert np.array_equal(np.bincount(quarter.network.y, minlength=3), counts)  # un esempio, un peso


def test_missing_class_names_version_and_boundary():
    features, outcomes = world(per_period=200)
    outcomes.outcome[:] = np.where(outcomes.outcome == 1, 0, outcomes.outcome)
    with pytest.raises(ValueError, match=r"base, confine 1970-01-01T00:00:10\+00:00.*\[1\]"):
        fit_quarter(features, outcomes, "base", 8, BOUNDARIES[0], BOUNDARIES[1])


def test_no_training_example_is_an_error():
    features, outcomes = world(per_period=200)
    outcomes.known_ms[:] = BOUNDARIES[0] + 1  # nessun esito noto prima del confine
    with pytest.raises(ValueError, match=r"base, confine 1970-01-01T00:00:10\+00:00: nessun esempio"):
        fit_quarter(features, outcomes, "base", 8, BOUNDARIES[0], BOUNDARIES[1])


def test_validation_without_trend_is_an_error():
    features, outcomes = world(per_period=200)
    features.daily_trend_pips[250] = np.nan  # un segnale emesso nel primo trimestre
    with pytest.raises(ValueError, match=r"trend, confine 1970-01-01T00:00:10\+00:00.*senza trend"):
        fit_quarter(features, outcomes, "trend", 8, BOUNDARIES[0], BOUNDARIES[1])


def test_non_finite_parameters_name_version_boundary_hidden_and_epoch():
    features, outcomes = world(per_period=200)
    quarter = fit_quarter(features, outcomes, "base", 16, BOUNDARIES[0], BOUNDARIES[1])
    quarter.network.X *= 1e300  # gli ingressi standardizzati sono finiti: si forza la divergenza
    with pytest.raises(RuntimeError, match=r"^base, confine 1970-01-01T00:00:10\+00:00, 16 neuroni: .*epoca 1") as info:
        quarter.advance_to(3)
    assert isinstance(info.value.__cause__, RuntimeError)
    assert quarter.probabilities == {}


# ---- durate e prolungamenti (criterio 7) ---------------------------------------------------------


def test_improvement_is_against_the_best_previous_duration():
    assert extension_decision([0.60, 0.59], 0.5895)[1] is False  # 0,0005 sul migliore
    imp, ok = extension_decision([0.59, 0.60], 0.5891)  # +0,0109 sull'ultima, 0,0009 sul migliore
    assert ok is False and imp == pytest.approx(0.0009)
    assert extension_decision([0.60], 0.599)[1] is True  # 0,001 basta


def test_extension_decision_returns_the_improvement_it_compares():
    previous, current = [0.62, 0.60], 0.5985
    improvement, extended = extension_decision(previous, current)
    assert improvement == min(previous) - current
    assert extended is (improvement >= MIN_IMPROVEMENT)


class _FakeQuarter:
    """Trimestre finto: registra le durate a cui viene portato, senza addestrare nulla."""

    def __init__(self):
        self.advanced = []

    def advance_to(self, epochs):
        self.advanced.append(epochs)


def _fake_pipeline(monkeypatch, brier_by_epochs):
    """Sostituisce `fit_quarter` e `_make_run`: il Brier di una run dipende solo dalla durata."""
    monkeypatch.setattr(mlp, "fit_quarter", lambda *args: _FakeQuarter())
    monkeypatch.setattr(
        mlp,
        "_make_run",
        lambda version, hidden, epochs, quarters: MLPRun(
            version, hidden, epochs, quarters, [brier_by_epochs[epochs]], brier_by_epochs[epochs]
        ),
    )


def test_durations_stop_without_improvement(monkeypatch):
    _fake_pipeline(monkeypatch, {10: 0.60, 25: 0.59, 50: 0.5895})
    runs, extensions = validate_combination(None, None, "base", 8, BOUNDARIES)
    assert [r.epochs for r in runs] == [10, 25, 50]  # la durata 50 resta in runs
    assert len(extensions) == 1
    extension = extensions[0]
    assert extension == Extension("base", 8, 50, 0.59, 0.5895, 0.59 - 0.5895, False)
    assert all(q.advanced == [10, 25, 50] for q in runs[0].quarters)  # nessun addestramento oltre 50


def test_durations_double_up_to_400(monkeypatch):
    _fake_pipeline(monkeypatch, {10: 0.60, 25: 0.59, 50: 0.58, 100: 0.57, 200: 0.56, 400: 0.55})
    runs, extensions = validate_combination(None, None, "trend", 16, BOUNDARIES)
    assert [r.epochs for r in runs] == [10, 25, 50, 100, 200, 400]
    assert [(e.checkpoint, e.extended) for e in extensions] == [(50, True), (100, True), (200, True)]
    assert [e.best_previous for e in extensions] == [0.59, 0.58, 0.57]  # il migliore delle durate precedenti
    assert [e.brier for e in extensions] == [0.58, 0.57, 0.56]
    assert all(e.version == "trend" and e.hidden == 16 for e in extensions)
    assert all(q.advanced == [10, 25, 50, 100, 200, 400] for q in runs[0].quarters)  # niente controllo a 400


def test_extension_compares_with_all_earlier_durations(monkeypatch):
    # la durata 10 è la migliore: a 50 il Brier migliora sull'ultima (25) di 0,0105 ma sulla migliore di 0,0005
    _fake_pipeline(monkeypatch, {10: 0.59, 25: 0.60, 50: 0.5895, 100: 0.0})
    runs, extensions = validate_combination(None, None, "base", 8, BOUNDARIES)
    assert [r.epochs for r in runs] == [10, 25, 50]
    assert len(extensions) == 1 and extensions[0].best_previous == 0.59 and extensions[0].extended is False
    # il Brier peggiora a 50 rispetto al migliore: nessun prolungamento
    _fake_pipeline(monkeypatch, {10: 0.70, 25: 0.59, 50: 0.5902, 100: 0.0})
    runs, extensions = validate_combination(None, None, "base", 8, BOUNDARIES)
    assert [r.epochs for r in runs] == [10, 25, 50] and extensions[0].improvement < 0


def test_one_training_per_quarter_and_combination(monkeypatch):
    calls = []
    monkeypatch.setattr(
        mlp, "MLPTraining", lambda X, y, hidden, *args: calls.append(hidden) or real_training(X, y, hidden, *args)
    )
    features, outcomes = world(per_period=60)
    validation = validate_mlp(features, outcomes, BOUNDARIES)
    assert len(calls) == 2 * len(HIDDEN_SIZES) * (len(BOUNDARIES) - 1)
    assert isinstance(validation, MLPValidation)


@pytest.fixture(scope="module")
def validated():
    features, outcomes = world(per_period=60)
    return features, outcomes, validate_mlp(features, outcomes, BOUNDARIES)


def test_runs_share_the_quarters_and_follow_epochs(validated):
    _, _, validation = validated
    assert list(validation.runs) == ["base", "trend"] and list(validation.extensions) == ["base", "trend"]
    for version, version_runs in validation.runs.items():
        assert {r.version for r in version_runs} == {version}
        assert [r.hidden for r in version_runs] == sorted(r.hidden for r in version_runs)  # ordine (neuroni, epoche)
        for hidden in HIDDEN_SIZES:
            group = [r for r in version_runs if r.hidden == hidden]
            extended = [e.checkpoint for e in validation.extensions[version] if e.hidden == hidden and e.extended]
            assert [r.epochs for r in group] == [*FIRST_EPOCHS, *(2 * c for c in extended)]
            assert all(run.quarters is group[0].quarters for run in group)
            assert all(run.epochs in q.probabilities for run in group for q in run.quarters)


def test_extensions_follow_the_runs(validated):
    _, _, validation = validated
    for version, extensions in validation.extensions.items():
        for extension in extensions:
            runs = [r for r in validation.runs[version] if r.hidden == extension.hidden]
            at_checkpoint = next(r for r in runs if r.epochs == extension.checkpoint)
            earlier = [r.brier for r in runs if r.epochs < extension.checkpoint]
            assert extension.brier == at_checkpoint.brier and extension.best_previous == min(earlier)
            assert extension.improvement == extension.best_previous - extension.brier
            assert extension.extended is (extension.improvement >= MIN_IMPROVEMENT)
            assert extension.extended == any(r.epochs == 2 * extension.checkpoint for r in runs)


def test_validate_checks_library_versions_first(monkeypatch):
    monkeypatch.setattr(walkforward, "installed_version", lambda name: "0.0.0")
    monkeypatch.setattr(mlp, "fit_quarter", lambda *args: pytest.fail("addestramento prima del controllo"))
    features, outcomes = world(per_period=60)
    with pytest.raises(RuntimeError, match="versione installata 0.0.0"):
        validate_mlp(features, outcomes, BOUNDARIES)


def _errors(run, quarter):
    p = quarter.probabilities[run.epochs]
    return ((p - np.eye(3)[quarter.labels]) ** 2).sum(axis=1)


def test_brier_is_per_signal_mean_and_unrounded(validated):
    _, _, validation = validated
    for version_runs in validation.runs.values():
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
    run = validate_mlp(features, outcomes, BOUNDARIES).runs["base"][0]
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
    run = validate_mlp(features, outcomes, BOUNDARIES).runs["base"][0]
    assert np.isnan(run.brier_by_quarter[1]) and not np.isnan(run.brier_by_quarter[0])
    assert run.brier == pytest.approx(run.brier_by_quarter[0], abs=1e-15)


def test_validation_signal_without_trend_is_an_error():
    features, outcomes = world(per_period=60)
    idx = int(np.flatnonzero(features.signal_ms >= BOUNDARIES[0])[0])
    features.daily_trend_pips[idx] = np.nan
    with pytest.raises(ValueError, match="senza trend"):
        validate_mlp(features, outcomes, BOUNDARIES)


# ---- stessi segnali e probabilità per segnale (criterio 3) -------------------------------------


def test_both_versions_use_the_same_signals_and_labels(validated):
    _, _, validation = validated
    all_runs = [run for version_runs in validation.runs.values() for run in version_runs]
    reference = all_runs[0].quarters
    assert sum(len(q.signal_ms) for q in reference) > 0
    for run in all_runs:
        assert len(run.quarters) == len(reference)
        for quarter, expected in zip(run.quarters, reference):
            assert quarter.quarter_start_ms == expected.quarter_start_ms
            assert np.array_equal(quarter.signal_ms, expected.signal_ms)
            assert np.array_equal(quarter.labels, expected.labels)


def test_predictions_table_roundtrip(validated, tmp_path):
    _, _, validation = validated
    table = predictions_table(validation)
    n_signals = sum(len(q.signal_ms) for q in validation.runs["base"][0].quarters)
    n_runs = sum(len(version_runs) for version_runs in validation.runs.values())
    assert table.num_rows == n_runs * n_signals
    assert table.column_names == [
        "version",
        "hidden",
        "epochs",
        "quarter_start_utc",
        "signal_utc",
        "p_upper",
        "p_lower",
        "p_expiry",
        "outcome",
    ]
    assert table.schema == PREDICTION_SCHEMA
    assert table.schema.field("version").type == pa.string()
    assert table.schema.field("hidden").type == pa.int8()
    assert table.schema.field("epochs").type == pa.int16()
    assert table.schema.field("quarter_start_utc").type == pa.timestamp("ms", tz="UTC")
    assert table.schema.field("signal_utc").type == pa.timestamp("ms", tz="UTC")
    for name in ("p_upper", "p_lower", "p_expiry"):
        assert table.schema.field(name).type == pa.float64()
    assert table.schema.field("outcome").type == pa.int8()
    path = tmp_path / "nuova" / "cartella" / "predictions.parquet"
    write_predictions(validation, path)
    back = pq.read_table(path)
    assert back.schema == table.schema
    assert back.equals(table)
    # ogni run, in ogni trimestre, riappare con istanti, probabilità ed esiti di quel trimestre
    for version, version_runs in validation.runs.items():
        for run in version_runs:
            for quarter in run.quarters:
                rows = back.filter(
                    pc.and_(
                        pc.and_(pc.equal(back["version"], version), pc.equal(back["hidden"], run.hidden)),
                        pc.and_(
                            pc.equal(back["epochs"], run.epochs),
                            pc.equal(back["quarter_start_utc"].cast(pa.int64()), quarter.quarter_start_ms),
                        ),
                    )
                )
                assert rows["signal_utc"].cast(pa.int64()).to_numpy().tolist() == quarter.signal_ms.tolist()
                p = quarter.probabilities[run.epochs]
                assert np.array_equal(rows["p_upper"].to_numpy(), p[:, 0])
                assert np.array_equal(rows["p_lower"].to_numpy(), p[:, 1])
                assert np.array_equal(rows["p_expiry"].to_numpy(), p[:, 2])
                assert rows["outcome"].to_numpy().tolist() == quarter.labels.tolist()


# ---- scelta per versione e tabella dei Brier (criterio 4) ----------------------------------------


def fake_quarter(version, start, n, constant=()):
    """Trimestre finto: solo addestramento e standardizzazione, senza rete né segnali."""
    columns = pip_columns(VERSIONS[version])
    std = np.array([0.0 if c in constant else 1.0 for c in columns])
    return MLPQuarter(
        start,
        TrainingSet(n=n, counts=(n // 2, n // 4, n - n // 2 - n // 4), pending=0),
        Standardizer(columns, np.zeros(len(columns)), std),
        None,
        np.empty((0, 0)),
        np.empty(0, dtype=np.int64),
        np.empty(0, dtype=np.int64),
        {},
        version,
    )


def fake_run(version, hidden, epochs, brier, constant=()):
    quarters = [fake_quarter(version, start, 100 * (i + 1), constant) for i, start in enumerate(QUARTERS_4)]
    return MLPRun(version, hidden, epochs, quarters, [brier + 0.001 * i for i in range(4)], brier)


def test_lowest_brier_wins_over_smaller_configuration():
    runs = [fake_run("base", 8, 10, 0.59), fake_run("base", 16, 50, 0.57), fake_run("base", 8, 25, 0.58)]
    chosen = select_configuration(runs)
    assert (chosen.hidden, chosen.epochs) == (16, 50)


def test_selection_is_per_version():
    runs = {
        "base": [fake_run("base", 8, 10, 0.58), fake_run("base", 16, 10, 0.57), fake_run("base", 16, 25, 0.59)],
        "trend": [fake_run("trend", 8, 10, 0.56), fake_run("trend", 16, 10, 0.57), fake_run("trend", 16, 25, 0.58)],
    }
    assert select_configuration(runs["base"]).hidden == 16
    assert select_configuration(runs["trend"]).hidden == 8


def test_selection_without_runs_is_an_error():
    with pytest.raises(ValueError, match="nessuna"):
        select_configuration([])


def _table_validation(constant=()):
    runs = {
        version: [
            fake_run(version, h, k, base - 0.001 * (h / 8 + k / 100), constant if version == "base" else ())
            for h in HIDDEN_SIZES
            for k in FIRST_EPOCHS
        ]
        for version, base in (("base", 0.60), ("trend", 0.61))
    }
    return MLPValidation(runs, {"base": [], "trend": []})


def test_brier_table_has_reference_beside_each_quarter():
    validation = _table_validation()
    table = brier_table(validation, fake_reference(), 0.64503)
    lines = table.splitlines()
    assert lines[0] == f"Libreria: {MODEL_LIBRARIES['mlp']} (numpy {PINNED_LIBRARIES['numpy']})"
    assert "numpy 2.5.5" in lines[0]
    header = next(line for line in lines if line.startswith("| versione |"))
    assert header == "| versione | neuroni | epoche | T1 | T2 | T3 | T4 | complessivo | scelta |"
    reference_row = next(line for line in lines if "riferimento principale" in line)
    assert all(v in reference_row for v in ("0.63001", "0.64002", "0.65003", "0.66004", "0.64503"))
    for version, version_runs in validation.runs.items():
        chosen = select_configuration(version_runs)
        for run in version_runs:
            row = next(line for line in lines if line.startswith(f"| {version} | {run.hidden} | {run.epochs} |"))
            assert all(f"{b:.5f}" in row for b in run.brier_by_quarter)
            assert f"{run.brier:.5f}" in row
            assert row.rstrip("| ").endswith("sì") == (run is chosen)
    assert sum(1 for line in lines if line.rstrip("| ").endswith("sì")) == 2


def test_brier_table_reports_training_counts():
    table = brier_table(_table_validation(), fake_reference(), 0.64503)
    first = _table_validation().runs["base"][0].quarters[0].training
    assert f"n={first.n}, superiore {first.counts[0]}, inferiore {first.counts[1]}, scadenza {first.counts[2]}" in table
    assert "1970-01-01T00:00:10+00:00" in table


def test_brier_table_lists_constant_pip_features():
    table = brier_table(_table_validation(constant=(0, 2)), fake_reference(), 0.64503)
    lines = table.splitlines()
    assert "Feature in pip costanti nell'addestramento, per versione e confine:" in lines
    names = f"{VERSIONS['base'][0]}, {VERSIONS['base'][2]}"
    for start in QUARTERS_4:
        assert f"- base, {walkforward.iso_utc(start)}: {names}" in lines
        assert f"- trend, {walkforward.iso_utc(start)}: nessuna" in lines


# ---- miglioramenti, parità e riproducibilità (criterio 8) ----------------------------------------


@pytest.mark.parametrize("order", [[(16, 10), (8, 50)], [(8, 50), (16, 10)]])
def test_exact_tie_prefers_fewer_neurons(order):
    runs = [fake_run("base", h, k, 0.58) for h, k in order]
    chosen = select_configuration(runs)
    assert (chosen.hidden, chosen.epochs) == (8, 50)  # meno neuroni, anche con più epoche


def test_exact_tie_same_neurons_prefers_fewer_epochs():
    for order in ([(8, 50), (8, 25)], [(8, 25), (8, 50)]):
        chosen = select_configuration([fake_run("base", h, k, 0.58) for h, k in order])
        assert (chosen.hidden, chosen.epochs) == (8, 25)


def test_near_tie_is_not_a_tie():
    runs = [fake_run("base", 8, 10, 0.58 + 1e-12), fake_run("base", 16, 50, 0.58)]
    chosen = select_configuration(runs)
    assert (chosen.hidden, chosen.epochs) == (16, 50)


def test_brier_table_reports_each_extension():
    validation = _table_validation()
    extensions = {
        "base": [
            Extension("base", 8, 50, 0.59, 0.5895, 0.59 - 0.5895, False),
            Extension("base", 16, 50, 0.60, 0.5988, 0.60 - 0.5988, True),
            Extension("base", 16, 100, 0.5988, 0.5976, 0.5988 - 0.5976, True),
        ],
        "trend": [Extension("trend", 8, 50, 0.61, 0.6, 0.61 - 0.6, True)],
    }
    table = brier_table(MLPValidation(validation.runs, extensions), fake_reference(), 0.64503)
    lines = table.splitlines()
    assert "Prolungamenti (miglior Brier precedente, Brier, miglioramento):" in lines
    assert "- base, 8 neuroni, a 50 epoche: 0.590000, 0.589500, miglioramento +0.000500 → si ferma" in lines
    assert "- base, 16 neuroni, a 50 epoche: 0.600000, 0.598800, miglioramento +0.001200 → prolunga a 100" in lines
    assert "- base, 16 neuroni, a 100 epoche: 0.598800, 0.597600, miglioramento +0.001200 → prolunga a 200" in lines
    assert "- trend, 8 neuroni, a 50 epoche: 0.610000, 0.600000, miglioramento +0.010000 → prolunga a 100" in lines
    assert sum(1 for line in lines if " neuroni, a " in line) == 4  # una riga per prolungamento
    # sotto la tabella: prima i prolungamenti, poi i conteggi e le feature costanti
    position = {
        text: next(i for i, line in enumerate(lines) if line.startswith(text))
        for text in ("| riferimento principale", "Prolungamenti", "Conteggi di addestramento", "Feature in pip")
    }
    assert list(position.values()) == sorted(position.values())


def test_brier_table_reports_a_negative_improvement_with_its_sign():
    extensions = {"base": [Extension("base", 8, 50, 0.59, 0.5902, 0.59 - 0.5902, False)], "trend": []}
    table = brier_table(MLPValidation(_table_validation().runs, extensions), fake_reference(), 0.64503)
    assert "- base, 8 neuroni, a 50 epoche: 0.590000, 0.590200, miglioramento -0.000200 → si ferma" in table


def test_same_data_same_choice():
    a = validate_mlp(*world(), BOUNDARIES)
    b = validate_mlp(*world(), BOUNDARIES)
    assert list(a.runs) == list(b.runs)
    for version in a.runs:
        runs_a, runs_b = a.runs[version], b.runs[version]
        assert [(r.hidden, r.epochs) for r in runs_a] == [(r.hidden, r.epochs) for r in runs_b]  # stesse durate
        assert a.extensions[version] == b.extensions[version]
        for run_a, run_b in zip(runs_a, runs_b):
            assert run_a.brier == run_b.brier and run_a.brier_by_quarter == run_b.brier_by_quarter  # con ==
            for quarter_a, quarter_b in zip(run_a.quarters, run_b.quarters):
                assert np.array_equal(quarter_a.probabilities[run_a.epochs], quarter_b.probabilities[run_b.epochs])
        chosen_a, chosen_b = select_configuration(runs_a), select_configuration(runs_b)
        assert (chosen_a.hidden, chosen_a.epochs) == (chosen_b.hidden, chosen_b.epochs)
    assert predictions_table(a).equals(predictions_table(b))


# ---- archivio reale: primo trimestre, un solo addestramento breve ---------------------------------


@pytest.mark.archive
@pytest.mark.slow
def test_first_boundary_on_the_archive_matches_the_expected_training(archive_pipeline, expected):
    """Il walk-forward intero resta a S14 (minuti): qui una rete base a 8 neuroni, 10 epoche, primo confine."""
    from forex_prediction.brier import QUARTER_STARTS_UTC

    quarter = fit_quarter(
        archive_pipeline.features, archive_pipeline.outcomes, "base", 8, QUARTER_STARTS_UTC[0], QUARTER_STARTS_UTC[1]
    )
    quarter.advance_to(10)
    assert quarter.training.n == expected["training"]["n"][0]
    assert list(quarter.training.counts) == expected["training"]["counts"][0]
    assert len(quarter.signal_ms) == expected["reconciliation"]["admitted"][0]
    p = quarter.probabilities[10]
    assert p.shape == (len(quarter.signal_ms), 3) and np.abs(p.sum(axis=1) - 1).max() <= 1e-9


def test_snapshots_match_the_stored_probabilities():
    # sintetico: primo trimestre di `world()`; i pesi copiati a 10 e 25 epoche rifanno le probabilità registrate
    features, outcomes = world()
    q = fit_quarter(features, outcomes, "base", 8, BOUNDARIES[0], BOUNDARIES[1])
    q.advance_to(10)
    q.advance_to(25)
    assert sorted(q.snapshots) == [10, 25]
    assert np.array_equal(predict_weights(q.snapshots[10], q.X_val), q.probabilities[10])
    assert np.array_equal(predict_weights(q.snapshots[25], q.X_val), q.probabilities[25])
    assert q.snapshots[10].W1 is not q.network.W1
    assert not np.array_equal(q.snapshots[10].W1, q.snapshots[25].W1)  # la copia a 10 non segue la rete
