import importlib
import tomllib

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from synth import make, synthetic_table

from forex_prediction import walkforward
from forex_prediction.outcomes import Outcome
from forex_prediction.paths import PROJECT_ROOT
from forex_prediction.walkforward import (
    MODEL_LIBRARIES,
    PINNED_LIBRARIES,
    check_library_versions,
    fit_standardizer,
    signal_columns,
    training_mask,
    validation_mask,
    write_parquet,
)


def test_pinned_libraries_match_pyproject():
    deps = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    for name, version in PINNED_LIBRARIES.items():
        assert f"{name}=={version}" in deps


def test_installed_versions_match_pins():
    check_library_versions()  # nessuna eccezione


def test_version_mismatch_is_an_error(monkeypatch):
    monkeypatch.setattr(walkforward, "installed_version", lambda name: "0.0.0")
    with pytest.raises(RuntimeError, match="scikit-learn.*0.0.0.*1.9.1"):
        check_library_versions()


def test_example_known_at_the_boundary_is_excluded():
    features = synthetic_table([1, 2, 3], np.zeros((3, 7)), [0, 0, 0], [0, 0, 0])
    outcomes = make([1, 2, 3], [0, 1, 2], [99, 100, 101])
    mask = training_mask(features, outcomes, "base", 100)
    assert mask.tolist() == [True, False, False]  # noto a boundary - 1: dentro; a boundary: fuori


def test_indeterminate_examples_are_excluded():
    features = synthetic_table([1, 2], np.zeros((2, 7)), [0, 0], [0, 0])
    outcomes = make([1, 2], [0, -1], [50, -1])
    assert training_mask(features, outcomes, "base", 100).tolist() == [True, False]


def test_trend_version_excludes_rows_without_trend():
    features = synthetic_table([1, 2], np.zeros((2, 7)), [0, 0], [np.nan, 0])
    outcomes = make([1, 2], [0, 1], [50, 50])
    assert training_mask(features, outcomes, "base", 100).tolist() == [True, True]
    assert training_mask(features, outcomes, "trend", 100).tolist() == [False, True]


def test_mask_rejects_misaligned_signals():
    features = synthetic_table([1, 2], np.zeros((2, 7)), [0, 0], [0, 0])
    outcomes = make([1, 3], [0, 1], [50, 50])
    with pytest.raises(ValueError, match="signal_ms"):
        training_mask(features, outcomes, "base", 100)


def test_unknown_version_is_an_error():
    features = synthetic_table([1], np.zeros((1, 7)), [0], [0])
    with pytest.raises(ValueError, match="versione"):
        training_mask(features, make([1], [0], [5]), "altra", 100)


def test_model_libraries_are_registered():
    assert MODEL_LIBRARIES["boosting"] == "sklearn.ensemble.GradientBoostingClassifier"
    module, name = MODEL_LIBRARIES["boosting"].rsplit(".", 1)
    assert hasattr(importlib.import_module(module), name)
    assert "scikit-learn" in PINNED_LIBRARIES


def test_validation_mask_is_by_emission_and_skips_indeterminate():
    outcomes = make([5, 10, 15, 20], [0, Outcome.INDETERMINATE, 1, 2], [6, 11, 16, 21])
    assert validation_mask(outcomes, 10, 20).tolist() == [False, False, True, False]


def test_signal_columns_types_and_values():
    p = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])
    columns = signal_columns(10_000, np.array([10_001, 10_002]), p, np.array([0, 2]))
    assert list(columns) == ["quarter_start_utc", "signal_utc", "p_upper", "p_lower", "p_expiry", "outcome"]
    assert columns["quarter_start_utc"].type == pa.timestamp("ms", tz="UTC")
    assert columns["signal_utc"].cast(pa.int64()).to_pylist() == [10_001, 10_002]
    assert columns["quarter_start_utc"].cast(pa.int64()).to_pylist() == [10_000, 10_000]
    assert columns["p_upper"].to_pylist() == [0.5, 0.1]
    assert columns["p_lower"].to_pylist() == [0.3, 0.1]
    assert columns["p_expiry"].to_pylist() == [0.2, 0.8]
    assert columns["outcome"].type == pa.int8() and columns["outcome"].to_pylist() == [0, 2]


def test_write_parquet_creates_the_folder(tmp_path):
    table = pa.table({"a": [1, 2]})
    path = tmp_path / "nuova" / "cartella" / "t.parquet"
    write_parquet(table, path)
    assert pq.read_table(path).equals(table)


def test_standardizer_is_fit_on_training_only():
    train = np.array([[1.0, 0], [3.0, 1]])
    later = np.array([[100.0, 1]])
    s = fit_standardizer(train, (0,))
    assert s.mean.tolist() == [2.0] and s.std.tolist() == [1.0]
    assert s.transform(later).tolist() == [[98.0, 1.0]]  # sessione invariata


def test_constant_pip_feature_is_zero_in_validation():
    s = fit_standardizer(np.array([[0.1, 1], [0.1, 0]]), (0,))
    assert s.constant == (0,) and s.transform(np.array([[5.0, 1]])).tolist() == [[0.0, 1.0]]
