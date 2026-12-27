"""Avvio comune degli script del test economico su una `Pipeline` finta. Valori sintetici."""

from synth import stage

from forex_prediction import economic_start
from forex_prediction.economic_start import start_economic_analysis
from forex_prediction.paths import DATASET_DIR


def started(monkeypatch, *stages):
    """L'avvio con le fasi date, l'ordine delle chiamate e i valori attesi ricevuti dalle fasi."""
    calls, received = [], []

    def metadata():
        calls.append("metadata")
        return {"commit": "abc1234"}

    def pipeline(*args, **kwargs):
        calls.append("pipeline")
        return args, kwargs

    def economic_test_stages(p, expected):
        received.extend((p, expected))
        return list(stages)

    monkeypatch.setattr(economic_start, "archive_metadata", metadata)
    monkeypatch.setattr(economic_start, "Pipeline", pipeline)
    monkeypatch.setattr(economic_start, "economic_test_stages", economic_test_stages)
    monkeypatch.setattr(economic_start, "default_cache_root", lambda: "cache")
    monkeypatch.setattr(economic_start, "training_workers", lambda: 3)
    return start_economic_analysis(), calls, received


def test_the_metadata_come_before_the_pipeline(monkeypatch, expected):
    start, calls, received = started(monkeypatch, stage("S23"), stage("S26"))
    assert calls == ["metadata", "pipeline"]
    assert start.metadata == {"commit": "abc1234"}
    assert start.pipeline == ((DATASET_DIR,), {"cache_root": "cache", "workers": 3})
    assert received == [start.pipeline, expected]
    assert [s.id for s in start.stages] == ["S23", "S26"]
    assert start.failed == []


def test_a_failed_stage_is_reported_and_stops_the_others(monkeypatch):
    start, _, _ = started(monkeypatch, stage("S23"), stage("S24", ok=False), stage("S25"))
    assert [s.id for s in start.stages] == ["S23", "S24"]
    assert start.failed == ["S24: osservato S24"]
