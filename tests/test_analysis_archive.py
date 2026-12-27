"""Archivio di previsioni e trade per gli script di analisi. Tutti i valori sono sintetici."""

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from synth import SKIP_SIGNALS, skip_simulation, synthetic_choice
from trade_paths import signal_barriers
from validation_runs import BOOSTING, BOUNDS, LABELS, LOGISTIC, MLP, OUTCOMES, SIGNAL_MS

from forex_prediction import analysis_archive
from forex_prediction.account import Decision
from forex_prediction.analysis_archive import (
    archive_metadata,
    build_tables,
    fingerprints,
    fitted_forecasts,
    forecast_columns,
    read_archive,
    trade_columns,
    validation_forecasts,
    write_archive,
)
from forex_prediction.paths import PROJECT_ROOT
from forex_prediction.trade import Choice

PERIODS = ("validation", "predictive", "economic")
SCRIPT = PROJECT_ROOT / "scripts" / "build_analysis_archive.py"
_SPEC = importlib.util.spec_from_file_location("build_analysis_archive", SCRIPT)
build = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(build)


@pytest.fixture
def dataset(tmp_path, monkeypatch) -> Path:
    """Dataset finto di un solo file: all'impronta basta che i file ci siano."""
    root = tmp_path / "eurusd"
    root.mkdir()
    (root / "manifest.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(analysis_archive, "DATASET_DIR", root)
    return root


def synthetic_source() -> SimpleNamespace:
    """Periodo di due trimestri con le sei configurazioni di `validation_runs`."""
    distance = np.arange(9) + 10.5
    return SimpleNamespace(
        outcomes=OUTCOMES,
        features=SimpleNamespace(distance_pips=distance, m15_change_pips=-distance),
        logistic=LOGISTIC,
        boosting=BOOSTING,
        mlp=MLP,
        trend_choice=synthetic_choice({"logistic": "base", "boosting": "trend", "mlp": "base"}),
    )


def synthetic_forecasts():
    """Le previsioni di `synthetic_source` e la tabella, che aggiunge i due riferimenti."""
    source = synthetic_source()
    models = validation_forecasts(source)
    return models, forecast_columns("validation", source, BOUNDS, models)


def test_forecasts_have_one_row_per_forecast_and_signal():
    models, columns = synthetic_forecasts()
    names = ["logistic", "logistic trend", "boosting base", "boosting", "mlp", "mlp trend", "overall", "band"]
    assert columns["forecast"].tolist() == [name for name in names for _ in range(4)]
    own = columns["forecast"] == "boosting base"
    assert columns["signal_ms"][own].tolist() == [t for quarter in SIGNAL_MS for t in quarter]
    assert columns["outcome"][own].tolist() == [label for quarter in LABELS for label in quarter]
    assert columns["boundary_ms"][own].tolist() == [1000, 1000, 2000, 2000]
    assert columns["distance_pips"][own].tolist() == [15.5, 16.5, 17.5, 18.5]  # i segnali 5-8 di `OUTCOMES`
    assert columns["m15_change_pips"][own].tolist() == [-15.5, -16.5, -17.5, -18.5]
    probabilities = np.column_stack([columns[c][own] for c in ("p_upper", "p_lower", "p_expiry")])
    assert np.array_equal(probabilities, models["boosting base"][2])
    # frequenze di addestramento al primo confine: due superiori, una inferiore, una scadenza su quattro
    first = np.flatnonzero(columns["forecast"] == "overall")[0]
    assert [columns[c][first] for c in ("p_upper", "p_lower", "p_expiry")] == [0.5, 0.25, 0.25]


def test_fitted_forecasts_take_signals_outcomes_and_probabilities():
    fit = SimpleNamespace(signal_ms="istanti", labels="esiti", probabilities="probabilità", spec=None)
    assert fitted_forecasts({"mlp": fit}) == {"mlp": ("istanti", "esiti", "probabilità")}


def synthetic_trades():
    """Quattro segnali per simulazione: ingressi alle 10 e, nel solo lotto fisso con risultato ignoto, alle 12."""
    extra = [int(SKIP_SIGNALS[0]) - 1, *SKIP_SIGNALS]  # una barriera in più, prima dei segnali della simulazione
    barriers = signal_barriers(extra)
    barriers.distance_pips[:] = [1.0, 10.0, 11.0, 12.0, 13.0]
    return trade_columns("economic", skip_simulation(), barriers)


def test_trades_keep_unknown_results_and_missed_entries():
    columns = synthetic_trades()
    one_lot, account = (columns["simulation"] == name for name in ("one_lot", "account"))
    entered, order = Decision.ENTERED, Decision.SKIPPED_ORDER
    assert columns["decision"][one_lot].tolist() == [entered, order, entered, Decision.POSITION_OPEN]
    assert columns["decision"][account].tolist() == [entered, order, Decision.RISK, Decision.RISK]
    assert columns["choice"][one_lot].tolist() == [Choice.LONG, Choice.LONG, Choice.LONG, Choice.NONE]
    assert columns["known"][one_lot].tolist() == [True, False, False, False]
    # l'ingresso saltato e il risultato ignoto non hanno pip netti: `nan`, mai zero
    assert np.array_equal(columns["net_pips"][one_lot], [9.0, math.nan, math.nan, math.nan], equal_nan=True)
    signals = SKIP_SIGNALS.tolist()
    assert columns["entry_ms"][one_lot].tolist() == [signals[0] + 1000, -1, signals[2] + 1000, -1]
    assert columns["busy_until_ms"][one_lot].tolist() == [signals[0] + 1_800_000, -1, signals[3] + 1_800_000, -1]
    assert columns["volume_c"][one_lot].tolist() == [100, -1, 100, -1]
    assert columns["distance_pips"][account].tolist() == [10.0, 11.0, 12.0, 13.0]
    # nel conto pip netti e costi sono quelli del suo volume, non quelli della vita a un lotto
    first = np.flatnonzero(account)[0]
    row = [columns[c][first] for c in ("volume_c", "net_pips", "net_eur", "commission_eur", "estimated_loss_eur")]
    assert row == [10, 8.4, 8.5, 0.7, 10.0]
    assert math.isnan(columns["commission_pips"][first])
    assert columns["commission_pips"][0] == 0.7 and math.isnan(columns["net_eur"][0])


def test_tables_join_the_periods(monkeypatch):
    # tre periodi con gli stessi segnali sintetici: contano i previsori e le simulazioni che finiscono in ciascuno
    for name in ("QUARTER_STARTS_UTC", "TEST_BOUNDARIES", "ECONOMIC_BOUNDARIES"):
        monkeypatch.setattr(analysis_archive, name, BOUNDS)
    p, barriers = synthetic_source(), signal_barriers(SKIP_SIGNALS)
    signal_ms, labels, probabilities = validation_forecasts(p)["mlp"]
    fits = {"mlp": SimpleNamespace(signal_ms=signal_ms, labels=labels, probabilities=probabilities)}
    p.predictive_test, p.economic_fits = SimpleNamespace(fits=fits), fits
    p.predictive, p.economic = synthetic_source(), synthetic_source()
    p.searchable_barriers = p.economic.searchable_barriers = barriers
    p.validation_simulations = {"mlp": skip_simulation("mlp")}
    p.economic_simulations = {"boosting": skip_simulation("boosting")}
    forecasts, trades = build_tables(p)
    periods = [(period, len(np.unique(forecasts["forecast"][forecasts["period"] == period]))) for period in PERIODS]
    assert periods == [("validation", 8), ("predictive", 3), ("economic", 3)]
    assert list(dict.fromkeys(zip(trades["period"], trades["family"]))) == [
        ("validation", "mlp"),
        ("economic", "boosting"),
    ]


def test_round_trip_keeps_every_bit(dataset, tmp_path):
    columns = synthetic_trades()
    columns["ev_long"] = np.array([0.1 + 0.2, -0.0, 5e-324, math.nan, 1 / 3, 1e300, -math.inf, 0.0])
    path = tmp_path / "analysis" / "trades.parquet"
    write_archive(path, columns, archive_metadata())
    commit, found = read_archive(path)
    assert commit == analysis_archive.revision()
    assert list(found) == list(columns)
    for name, values in columns.items():
        if values.dtype.kind == "U":
            assert found[name].tolist() == values.tolist()
        else:
            assert (found[name].dtype, found[name].tobytes()) == (values.dtype, values.tobytes()), name
    assert [p.name for p in path.parent.iterdir()] == ["trades.parquet"]  # nessun file temporaneo rimasto


def test_archive_of_other_data_or_code_is_rejected(dataset, tmp_path, monkeypatch):
    path = tmp_path / "trades.parquet"
    write_archive(path, synthetic_trades(), archive_metadata())
    changed_code = {**fingerprints(), "code": "altro"}
    with monkeypatch.context() as patch:
        patch.setattr(analysis_archive, "fingerprints", lambda: changed_code)
        with pytest.raises(ValueError, match=r"impronta diversa \(code\)"):
            read_archive(path)
    (dataset / "manifest.json").write_text("{ }", encoding="utf-8")
    with pytest.raises(ValueError, match=r"impronta diversa \(data\)"):
        read_archive(path)


def test_code_fingerprint_covers_the_modules_and_the_configuration(dataset, tmp_path, monkeypatch):
    original, source = fingerprints()["code"], analysis_archive.module_source

    def code_with_changed(module: str) -> str:
        with monkeypatch.context() as patch:
            patch.setattr(
                analysis_archive, "module_source", lambda name: source(name) + (b"#" if name == module else b"")
            )
            return fingerprints()["code"]

    for module in ("mlp", "trade", "account", "reconcile.pipeline", "analysis_archive"):
        assert code_with_changed(f"forex_prediction.{module}") != original
    assert code_with_changed("forex_prediction.reconcile.experiment") == original  # non entra nelle tabelle
    config = tmp_path / "config"
    config.mkdir()
    for file in analysis_archive.CONFIG_DIR.iterdir():
        (config / file.name).write_bytes(file.read_bytes())
    monkeypatch.setattr(analysis_archive, "CONFIG_DIR", config)
    assert fingerprints()["code"] == original
    with (config / "volume_specs.csv").open("a", encoding="utf-8") as handle:
        handle.write("#")
    assert fingerprints()["code"] != original


def test_script_counts_the_tables():
    _, forecasts = synthetic_forecasts()
    found = build.forecast_values(forecasts)
    assert found["validation boosting: esiti"] == [2, 1, 1]
    assert found["validation overall: Brier"] == 0.67361  # (0,375 + 0,875 + 19/18 + 7/18) / 4, `validation_runs`
    trades = synthetic_trades()
    trades["family"] = np.full(len(trades["family"]), "mlp")
    counted = build.trade_values(trades)
    assert counted["economic mlp one_lot totale: ingressi"] == [2, 1, 1]
    assert counted["economic mlp one_lot trimestre 1: media"] == 9.0
    assert counted["economic mlp account: saldo"] == 1008.5


def test_script_stops_without_the_dataset(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(build, "DATASET_DIR", tmp_path / "assente")
    assert build.main() == 1
    assert "dataset assente" in capsys.readouterr().err


def test_script_writes_only_the_registered_values(dataset, tmp_path, monkeypatch, capsys):
    tables = synthetic_forecasts()[1], synthetic_trades()
    out = {name: tmp_path / "analysis" / f"{name.lower()}.parquet" for name in ("FORECASTS", "TRADES")}
    for name, path in out.items():
        monkeypatch.setattr(build, name, path)
    monkeypatch.setattr(build, "DATASET_DIR", dataset)
    monkeypatch.setattr(build, "build_tables", lambda p: tables)
    monkeypatch.setattr(build, "registered_values", lambda expected: {"validation overall: Brier": 0.6})
    assert build.main() == 1
    assert "validation overall: Brier: osservato 0.67361, registrato 0.6" in capsys.readouterr().err
    assert not (tmp_path / "analysis").exists()
    monkeypatch.setattr(build, "registered_values", lambda expected: {"validation overall: Brier": 0.67361})
    assert build.main() == 0
    printed = capsys.readouterr().out.splitlines()
    assert [line for line in printed if line.startswith("validation band")] == [
        "validation band: esiti [2, 1, 1] (non registrato)",
        f"validation band: Brier {build.forecast_values(tables[0])['validation band: Brier']} (non registrato)",
    ]
    assert not any(line.startswith("validation overall: Brier") for line in printed)
    assert [len(read_archive(path)[1]["signal_ms"]) for path in out.values()] == [32, 8]
