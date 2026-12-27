"""Riconciliazione del test predittivo: fetta di sviluppo, Brier trimestrali e fasi S21-S22 (issue #12).

Valori sintetici: `Pipeline` finte con esiti, feature e barriere scritti a mano o da `world()`, punteggi di
validazione inventati su quattro trimestri, risultati del test predittivo costruiti da un dizionario nella forma
dei valori attesi. Il solo test con dati reali è quello dell'archivio, senza addestrare.
"""

import copy
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from synth import synthetic_choice, world

from forex_prediction.blocks import BlockInterval, DurationChoice, block_layout
from forex_prediction.brier import DEV_END_MS, TEST_BOUNDARIES
from forex_prediction.candidates import Candidates, Reason
from forex_prediction.outcomes import SignalBarriers
from forex_prediction.predictive_test import (
    ModelSpec,
    PairedComparison,
    PredictiveCounts,
    PredictiveTest,
    load_model_specs,
)
from forex_prediction.reconcile import Pipeline, default_stages, fmt, pipeline
from forex_prediction.reconcile import predictive as stages_module
from forex_prediction.reconcile.core import DAY, H4
from forex_prediction.reconcile.predictive import (
    calendar_split,
    dev_slice_problems,
    development_table,
    predictive_stages,
    signal_values,
)
from forex_prediction.trading_calendar import CalendarClass, CalendarException
from forex_prediction.version_choice import FamilyScores, PairedScores

BOUNDS = [10 * DAY, 20 * DAY, 30 * DAY]  # sintetico: tre periodi di dieci giorni, un segnale ogni quattro ore circa
DEV_END = BOUNDS[1]  # fine dello sviluppo


def fake(end_ms, outcomes, features, barriers, **extra):
    """`Pipeline` finta con i valori dati al posto delle proprietà calcolate dai tick."""
    p = Pipeline("non-usato", end_ms=end_ms)
    p.outcomes, p.features, p.barriers = outcomes, features, barriers
    for name, value in extra.items():
        setattr(p, name, value)
    return p


def slices(bounds=BOUNDS):
    """Sintetico: la `Pipeline` del test copre tre periodi di `world()`, quella di sviluppo i primi due.

    Esito noto alla scadenza (quattro ore); lo sviluppo ammette i segnali con scadenza prima di `bounds[1]`, come
    la griglia: l'ultimo segnale del secondo periodo resta solo nel test.
    """
    features, outcomes = world(bounds, lag=H4)
    n = len(outcomes.signal_ms)
    barriers = SignalBarriers(
        outcomes.signal_ms, np.arange(n, dtype=np.int64) * 7, np.linspace(5.0, 9.0, n), np.full(n, 0.8)
    )
    keep = outcomes.signal_ms <= bounds[1] - 1 - H4

    def cut(table):
        return type(table)(**{f.name: getattr(table, f.name)[keep] for f in dataclasses.fields(table)})

    test = fake(bounds[2], outcomes, features, barriers)
    dev = fake(bounds[1], cut(outcomes), cut(features), cut(barriers))
    return dev, test


def test_dev_slice_problems_is_empty_for_equal_slices():
    dev, test = slices()
    assert len(test.outcomes.signal_ms) > len(dev.outcomes.signal_ms)  # il test ha segnali dopo lo sviluppo
    # e uno emesso prima del confine con scadenza dopo: fuori dalla fetta, con esito noto dopo il confine
    before = test.outcomes.signal_ms < DEV_END
    assert int(before.sum()) == len(dev.outcomes.signal_ms) + 1
    assert dev_slice_problems(dev, test) == []


def test_dev_slice_problems_names_a_signal_outside_the_slice_known_before_the_boundary():
    dev, test = slices()
    (outside,) = np.flatnonzero((test.outcomes.signal_ms > DEV_END - 1 - H4) & (test.outcomes.signal_ms < DEV_END))
    test.outcomes.known_ms[outside] = DEV_END - 1  # sintetico: tocco prima del confine
    assert dev_slice_problems(dev, test) == [
        f"outcomes: 1 segnali del test fuori dalla fetta di sviluppo con esito noto prima del {fmt(DEV_END)}, "
        f"entrerebbero nell'addestramento al confine; il primo {fmt(int(test.outcomes.signal_ms[outside]))}"
    ]
    test.outcomes.known_ms[outside] = DEV_END  # noto al confine: non entra nell'addestramento
    assert dev_slice_problems(dev, test) == []
    test.outcomes.known_ms[outside] = -1  # esito indeterminato: non entra mai
    test.outcomes.outcome[outside] = -1
    assert dev_slice_problems(dev, test) == []


def test_dev_slice_problems_names_the_first_different_field_and_signal():
    dev, test = slices()
    k = 30  # sintetico: una riga dello sviluppo
    signal = int(dev.outcomes.signal_ms[k])
    test.features.h4_trend_pips[k] += 0.5
    test.features.sessions[k + 1, 2] ^= 1
    test.barriers.cost_pips[k + 2] = 1.1
    assert dev_slice_problems(dev, test) == [
        f"features.h4_trend_pips: primo segnale diverso {fmt(signal)}, "
        f"sviluppo {dev.features.h4_trend_pips[k]}, test {test.features.h4_trend_pips[k]}",
        f"barriers.cost_pips: primo segnale diverso {fmt(int(dev.outcomes.signal_ms[k + 2]))}, sviluppo 0.8, test 1.1",
    ]
    # un campo a due dimensioni (sessioni) si confronta riga per riga
    test.features.h4_trend_pips[k] -= 0.5
    (sessions,) = [m for m in dev_slice_problems(dev, test) if m.startswith("features")]
    assert sessions.startswith(f"features.sessions: primo segnale diverso {fmt(int(dev.outcomes.signal_ms[k + 1]))}")


def test_dev_slice_problems_names_a_different_number_of_signals():
    dev, test = slices()
    shorter = SignalBarriers(*(getattr(test.barriers, f.name)[1:] for f in dataclasses.fields(test.barriers)))
    test = fake(test.end_ms, test.outcomes, test.features, shorter)
    n = len(dev.barriers.signal_ms)
    assert dev_slice_problems(dev, test) == [
        f"barriers: {n} segnali nello sviluppo, {n - 1} nella fetta di sviluppo del test"
    ]


def test_dev_slice_problems_names_a_different_outcome():
    dev, test = slices()
    test.outcomes.outcome[0] = (test.outcomes.outcome[0] + 1) % 3
    (message,) = dev_slice_problems(dev, test)
    assert message.startswith(f"outcomes.outcome: primo segnale diverso {fmt(int(dev.outcomes.signal_ms[0]))}")


def test_dev_slice_problems_treats_nan_as_equal_to_nan():
    dev, test = slices()
    dev.features.daily_trend_pips[3] = np.nan
    test.features.daily_trend_pips[3] = np.nan
    assert dev_slice_problems(dev, test) == []
    test.features.daily_trend_pips[4] = np.nan  # nan da una parte sola: differenza
    (message,) = dev_slice_problems(dev, test)
    assert message.startswith("features.daily_trend_pips: primo segnale diverso")
    assert message.endswith(", test nan")


def scores():
    """Sintetico: due segnali per trimestre; il candidato MLP è in versione trend."""
    quarter = np.repeat(np.arange(4, dtype=np.int64), 2)
    reference = np.array([0.6, 0.4, 0.5, 0.5, 0.7, 0.3, 0.6, 0.6])  # trimestri 0,5 0,5 0,5 0,6; media 0,525
    by_version = {
        "logistic": {"base": [0.1, 0.3, 0.2, 0.2, 0.4, 0.4, 0.5, 0.1], "trend": [0.9] * 8},  # 0,2 0,2 0,4 0,3
        "boosting": {"base": [0.45] * 8, "trend": [0.9] * 8},
        "mlp": {"base": [0.8] * 8, "trend": [0.3, 0.5, 0.1, 0.1, 0.2, 0.2, 0.6, 0.6]},  # 0,4 0,1 0,2 0,6
    }
    families = {
        family: FamilyScores(
            family,
            {},
            {v: np.array(b) for v, b in versions.items()},
            {v: float(np.mean(b)) for v, b in versions.items()},
        )
        for family, versions in by_version.items()
    }
    return PairedScores(np.arange(8, dtype=np.int64), quarter, reference, families)


def test_development_table_lists_quarterly_brier_of_candidates_and_reference():
    dev, _ = slices()
    dev.paired_scores = scores()
    dev.trend_choice = synthetic_choice({"logistic": "base", "boosting": "base", "mlp": "trend"})
    dev.predictive_test = SimpleNamespace(
        brier={"logistic": 0.61, "boosting": 0.62, "mlp": 0.63, "reference": 0.64}  # Brier del test sintetici
    )
    lines = development_table(dev).splitlines()
    assert (
        "| Modello | Versione | trimestre 1 | trimestre 2 | trimestre 3 | trimestre 4 | Validazione | Test predittivo |"
        in lines
    )
    assert [line for line in lines if line.startswith("| ") and not line.startswith("| Modello")] == [
        "| logistic | base | 0.20000 | 0.20000 | 0.40000 | 0.30000 | 0.27500 | 0.61000 |",
        "| boosting | base | 0.45000 | 0.45000 | 0.45000 | 0.45000 | 0.45000 | 0.62000 |",
        "| mlp | trend | 0.40000 | 0.10000 | 0.20000 | 0.60000 | 0.32500 | 0.63000 |",
        "| riferimento principale | - | 0.50000 | 0.50000 | 0.50000 | 0.60000 | 0.52500 | 0.64000 |",
    ]


def test_pipeline_predictive_test_uses_the_test_data_and_the_validation_durations(monkeypatch):
    dev, test = slices()
    dev.predictive = test
    dev.trend_choice = dataclasses.replace(
        synthetic_choice({"logistic": "base", "boosting": "base", "mlp": "base"}),
        duration=DurationChoice((), (1, 2), False),  # durate sintetiche
    )
    dev.predictive_fits = object()
    calls = []
    monkeypatch.setattr(pipeline, "run_predictive_test", lambda *args, **kw: calls.append((*args, kw)) or "risultato")
    assert dev.predictive_test == "risultato"
    ((features, outcomes, specs, durations, options),) = calls
    assert options == {"trained": dev.predictive_fits}
    assert features is test.features and outcomes is test.outcomes
    assert specs == load_model_specs() and durations == (1, 2)


@pytest.mark.archive
def test_predictive_pipeline_reproduces_the_development_slice(archive_pipeline):  # D10, senza addestrare
    assert dev_slice_problems(archive_pipeline, archive_pipeline.predictive) == []


# ---- S21 -----------------------------------------------------------------------------------------------

# sintetico: dieci giorni prima del confine reale, dieci dopo; quattro candidati esclusi nel test, uno nello sviluppo
TEST_BOUNDS = [DEV_END_MS - 10 * DAY, DEV_END_MS, DEV_END_MS + 10 * DAY]
DOCUMENTED = DEV_END_MS + 2 * DAY + 1  # sintetico: istante dentro l'eccezione documentata
UNVERIFIABLE = DEV_END_MS + 6 * DAY + 1  # sintetico: istante dentro l'eccezione non verificabile
EXCLUDED_INSTANT = DOCUMENTED - 3 * 3_600_000  # finestra che tocca l'eccezione documentata, ma istante escluso
EXCLUDED = {
    DEV_END_MS - DAY + 1: Reason.CALENDAR,  # nello sviluppo: fuori dai conteggi del test
    DOCUMENTED: Reason.CALENDAR,
    EXCLUDED_INSTANT: Reason.CALENDAR,  # l'istante escluso prevale sulla documentata: non verificabile
    UNVERIFIABLE: Reason.CALENDAR,
    DEV_END_MS + 3 * DAY + 1: Reason.CALENDAR | Reason.TREND_H4,  # calendario senza eccezione: barre vuote
    DEV_END_MS + 4 * DAY + 1: Reason.TREND_H4,
    DEV_END_MS + 5 * DAY + 1: Reason.PRICES_M15 | Reason.THRESHOLD,
}
EXCEPTIONS = [
    CalendarException(DOCUMENTED - 1000, DOCUMENTED + 1000, CalendarClass.DOCUMENTED, "sintetica"),
    CalendarException(UNVERIFIABLE - 1000, UNVERIFIABLE + 1000, CalendarClass.UNVERIFIABLE, "sintetica"),
]
SYNTHETIC_SIGNALS = {  # sintetici: conteggi dei 60 segnali di `world()` nel test e dei sei esclusi
    "reasons": {"grid": 66, "calendar": 4, "h4": 1, "m15": 1, "threshold": 0, "admitted": 60},
    "calendar": {"documented": 1, "unverifiable": 2, "empty_bars": 1},
    "counts": {
        "evaluable": 60,
        "outcomes": [22, 17, 21],
        "indeterminate": 0,
        "first_quote": 0,
        "first_quote_share": 0.0,
    },
    "training": {"n": 119, "counts": [43, 38, 38], "pending": 1},
}


def _s21_pipelines():
    """Sviluppo e test da `slices(TEST_BOUNDS)`, con i candidati di `EXCLUDED`, le eccezioni e l'istante escluso."""
    dev, test = slices(TEST_BOUNDS)
    signal_ms = np.concatenate([test.outcomes.signal_ms, list(EXCLUDED)])
    assert len(np.unique(signal_ms)) == len(signal_ms)  # gli esclusi non coincidono con i segnali di `world()`
    reasons = np.concatenate([np.zeros(len(test.outcomes.signal_ms)), list(EXCLUDED.values())])
    order = np.argsort(signal_ms)
    test.cands = Candidates(signal_ms[order].astype(np.int64), reasons[order].astype(np.uint8), None)
    test.exceptions, test.excluded_signals = EXCEPTIONS, {EXCLUDED_INSTANT}
    test.ticks = test.sessions = "non-usati"
    return dev, test


def _s21(change=None, gaps=(), error=None, alter=None, monkeypatch=None):
    """S21 su `Pipeline` finte (`_s21_pipelines`).

    `change` altera i valori attesi, `alter` la `Pipeline` del test, `gaps` sono le lacune non elencate trovate.
    """
    dev, test = _s21_pipelines()
    if alter:
        alter(test)
    monkeypatch.setattr(stages_module, "find_unlisted_gaps", lambda ticks, sessions, exceptions: list(gaps))

    class Fake(Pipeline):
        @property
        def predictive(self):
            if error is not None:
                raise error
            return test

    p = Fake("non-usato", end_ms=dev.end_ms)
    for name in ("outcomes", "features", "barriers"):
        setattr(p, name, getattr(dev, name))
    e = {"predictive_signals": copy.deepcopy(SYNTHETIC_SIGNALS)}
    if change:
        change(e)
    return predictive_stages(p, e)[0]()


def test_s21_passes_with_the_expected_values(monkeypatch):
    stage = _s21(monkeypatch=monkeypatch)
    assert stage.id == "S21" and stage.ok
    assert stage.report.startswith("## Segnali del test predittivo")
    assert "| esclusi per calendario documented | 1 |" in stage.report


def test_signal_values_counts_the_period_between_the_given_boundaries():
    # sintetico: con la fine a +3 giorni e 1 ms restano fuori la non verificabile e le barre vuote (dal quarto giorno)
    _, test = _s21_pipelines()
    assert signal_values(test, TEST_BOUNDS[1:]) == SYNTHETIC_SIGNALS
    short = signal_values(test, [DEV_END_MS, DEV_END_MS + 3 * DAY + 1])
    assert short["calendar"] == {"documented": 1, "unverifiable": 1, "empty_bars": 0}


def test_calendar_split_counts_each_reason_once():
    test = _s21_pipelines()[1]
    assert calendar_split(test.cands, EXCEPTIONS, {EXCLUDED_INSTANT}, TEST_BOUNDARIES) == {
        "documented": 1,
        "unverifiable": 2,
        "empty_bars": 1,
    }
    # senza l'istante escluso la sua finestra tocca solo la documentata; senza eccezioni restano barre vuote
    assert calendar_split(test.cands, EXCEPTIONS, set(), TEST_BOUNDARIES) == {
        "documented": 2,
        "unverifiable": 1,
        "empty_bars": 1,
    }
    assert calendar_split(test.cands, [], set(), TEST_BOUNDARIES) == {
        "documented": 0,
        "unverifiable": 0,
        "empty_bars": 4,
    }


def test_s21_detail_names_the_differing_count(monkeypatch):
    def change(e):
        e["predictive_signals"]["calendar"]["documented"] = 2
        e["predictive_signals"]["training"]["pending"] = 0

    stage = _s21(change, monkeypatch=monkeypatch)
    assert not stage.ok
    assert stage.drilldown().split("\n")[:2] == [
        "esclusi per calendario documented: osservato 1, atteso 2 (differenza -1)",
        "addestramento al confine pending: osservato 1, atteso 0 (differenza +1)",
    ]


def test_s21_fails_on_a_development_slice_difference(monkeypatch):
    def alter(test):
        test.outcomes.outcome[3] = (test.outcomes.outcome[3] + 1) % 3  # un segnale dello sviluppo

    stage = _s21(alter=alter, monkeypatch=monkeypatch)
    assert not stage.ok and "anomalie 1" in stage.observed
    assert "outcomes.outcome: primo segnale diverso" in stage.drilldown()


def test_s21_fails_on_an_unlisted_gap(monkeypatch):
    in_dev = (DEV_END_MS - DAY, DEV_END_MS - DAY + 3_600_000)  # nello sviluppo: non è del test
    in_test = (DEV_END_MS + DAY, DEV_END_MS + DAY + 3_600_000)
    assert _s21(gaps=[in_dev], monkeypatch=monkeypatch).ok
    stage = _s21(gaps=[in_dev, in_test], monkeypatch=monkeypatch)
    assert not stage.ok and "anomalie 1" in stage.observed
    assert f"lacuna non elencata nel test predittivo: {fmt(in_test[0])} - {fmt(in_test[1])}" in stage.drilldown()
    assert fmt(in_dev[0]) not in stage.drilldown()


def test_s21_without_expected_key_fails_but_prints_the_table(monkeypatch):
    stage = _s21(lambda e: e.pop("predictive_signals"), monkeypatch=monkeypatch)
    assert not stage.ok
    detail = stage.drilldown()
    assert "valori attesi dei segnali del test assenti da expected_issue2.json (chiave `predictive_signals`)" in detail
    assert "| conteggi outcomes | [22, 17, 21] |" in detail


# ---- S22 -----------------------------------------------------------------------------------------------

SYNTHETIC_RANKING = {  # sintetici
    "brier": {
        "logistic": 0.58,
        "boosting": 0.59,
        "mlp": 0.57,
        "logistic trend": 0.581,
        "boosting trend": 0.585,
        "mlp trend": 0.575,
        "reference": 0.6,
        "band reference": 0.61,
    },
    "contributions": {
        "logistic": [0.2, 0.18, 0.2],
        "boosting": [0.2, 0.19, 0.2],
        "mlp": [0.19, 0.18, 0.2],
        "logistic trend": [0.2, 0.181, 0.2],
        "boosting trend": [0.2, 0.185, 0.2],
        "mlp trend": [0.195, 0.18, 0.2],
        "reference": [0.2, 0.2, 0.2],
        "band reference": [0.21, 0.2, 0.2],
    },
    "ranking": [[1, "mlp"], [2, "logistic"], [3, "boosting"]],
    "advantages": {
        "logistic": [[1, 0.02, 0.005, 0.035, 0]],
        "boosting": [[1, 0.01, -0.004, 0.024, 0]],
        "mlp": [[1, 0.03, "nan", "nan", 10000]],
    },
    "secondary": {"boosting trend": [[1, 0.005, -0.001, 0.011, 0]], "mlp trend": [[1, -0.005, -0.012, 0.002, 0]]},
    "readings": {
        "logistic": ["vantaggio supportato"],
        "boosting": ["inconcludente"],
        "mlp": ["confronto incompleto"],
        "boosting trend": ["inconcludente"],
        "mlp trend": ["inconcludente"],
    },
    "trend_differences": {"logistic": -0.001, "boosting": 0.005, "mlp": -0.005},
    "blocks": {"1": block_layout(TEST_BOUNDARIES, 1).counts},  # dipendono solo dai confini
}
ROLES = {"logistic trend": "trend_difference", "boosting trend": "secondary", "mlp trend": "secondary"}


def fake_predictive_test(values: dict) -> PredictiveTest:
    """`PredictiveTest` costruito da un dizionario nella forma di `expected["predictive_ranking"]`."""

    def comparison(key, rows, readings):
        intervals = tuple(BlockInterval(w, float(m), float(lo), float(hi), u) for w, m, lo, hi, u in rows)
        return PairedComparison(key, intervals, tuple(readings), False)

    fits = {
        key: SimpleNamespace(spec=ModelSpec(key, key.split()[0], "trend" if " " in key else "base", role, (), {}))
        for key, role in {"logistic": "candidate", "boosting": "candidate", "mlp": "candidate", **ROLES}.items()
    }
    brier = values["brier"]
    return PredictiveTest(
        np.zeros(0, dtype=np.int64),
        np.zeros(0, dtype=np.int64),
        PredictiveCounts(10, (3, 3, 4), 0, 1, 0.1),
        fits,
        {},
        dict(brier),
        {key: np.array(v) for key, v in values["contributions"].items()},
        [(place, key, brier[key]) for place, key in values["ranking"]],
        {k: comparison(k, rows, values["readings"][k]) for k, rows in values["advantages"].items()},
        {k: comparison(k, rows, values["readings"][k]) for k, rows in values["secondary"].items()},
        dict(values["trend_differences"]),
    )


def _s22(monkeypatch, change=None, shown=None, error=None, problems=()):
    """S22 su una `Pipeline` finta: risultato sintetico (alterato da `shown`) o `error`; `change` altera gli attesi.

    `problems` sono le differenze dei modelli dalla validazione restituite da `model_spec_problems`.
    """
    observed = copy.deepcopy(SYNTHETIC_RANKING)
    if shown:
        shown(observed)
    calls = []
    monkeypatch.setattr(stages_module, "model_spec_problems", lambda *args: calls.append(args) or list(problems))

    class Fake(Pipeline):
        @property
        def predictive_test(self):
            if error is not None:
                raise error
            return fake_predictive_test(observed)

    p = Fake("non-usato")
    p.model_specs, p.logistic, p.boosting, p.mlp = "specifiche", "logistica", "boosting", "mlp"  # segnaposto
    p.trend_choice = synthetic_choice({"logistic": "base", "boosting": "base", "mlp": "base"})
    p.paired_scores = scores()
    e = {"predictive_ranking": copy.deepcopy(SYNTHETIC_RANKING)}
    if change:
        change(e)
    stage = predictive_stages(p, e)[1]()
    assert calls == [("specifiche", p.trend_choice, "logistica", "boosting", "mlp")]
    return stage


def test_s22_passes_with_the_expected_values(monkeypatch):
    stage = _s22(monkeypatch)
    assert stage.id == "S22" and stage.ok
    assert stage.report.startswith("## Classifica del test predittivo")
    assert "| 1 | mlp | 0.57000 |" in stage.report  # classifica (`ranking_table`)
    assert "| logistic | base | 0.20000 | 0.20000 | 0.40000 | 0.30000 | 0.27500 | 0.58000 |" in stage.report  # sviluppo


def test_s22_detail_names_the_differing_brier_rank_and_reading(monkeypatch):
    def change(e):
        e["predictive_ranking"]["brier"]["boosting trend"] = 0.586
        e["predictive_ranking"]["ranking"][1] = [2, "boosting"]
        e["predictive_ranking"]["readings"]["mlp trend"] = ["favorisce la base"]

    lines = _s22(monkeypatch, change).drilldown().split("\n")
    assert lines[:3] == [
        "Brier medio boosting trend: osservato 0.585, atteso 0.586 (differenza -0.001)",
        "classifica: osservato [[1, 'mlp'], [2, 'logistic'], [3, 'boosting']], "
        "atteso [[1, 'mlp'], [2, 'boosting'], [3, 'boosting']]",
        "letture mlp trend: osservato ['inconcludente'], atteso ['favorisce la base']",
    ]


def test_s22_detail_names_the_differing_interval_and_blocks(monkeypatch):
    def change(e):
        e["predictive_ranking"]["advantages"]["boosting"][0][2] = -0.005
        e["predictive_ranking"]["blocks"]["1"] = [99]

    lines = _s22(monkeypatch, change).drilldown().split("\n")
    assert (
        "intervallo vantaggio boosting 1 settimana: osservato [1, 0.01, -0.004, 0.024, 0], "
        "atteso [1, 0.01, -0.005, 0.024, 0]"
    ) in lines
    assert f"blocchi del test 1: osservato {SYNTHETIC_RANKING['blocks']['1']}, atteso [99]" in lines


def test_s22_compares_the_rounded_values_and_accepts_nan(monkeypatch):
    def beyond_fifth(observed):
        observed["brier"]["logistic"] += 4e-6
        observed["secondary"]["mlp trend"][0][2] = -0.012000004

    assert _s22(monkeypatch, shown=beyond_fifth).ok

    def undefine(values):
        values["secondary"]["boosting trend"][0][2:4] = ["nan", "nan"]

    assert _s22(monkeypatch, lambda e: undefine(e["predictive_ranking"]), shown=undefine).ok
    assert not _s22(monkeypatch, shown=undefine).ok


def test_s22_shows_the_model_spec_problems_and_fails(monkeypatch):
    problems = ["mlp: parametri {'hidden': 16} invece di {'hidden': 8}"]
    stage = _s22(monkeypatch, problems=problems, error=AssertionError("non deve addestrare"))
    assert stage.id == "S22" and not stage.ok
    assert stage.observed == "modelli del test predittivo diversi dalla validazione: 1"
    assert stage.drilldown() == problems[0]


def test_s22_without_expected_key_fails_but_prints_the_table(monkeypatch):
    stage = _s22(monkeypatch, lambda e: e.pop("predictive_ranking"))
    assert not stage.ok
    detail = stage.drilldown()
    assert "valori attesi della classifica assenti da expected_issue2.json (chiave `predictive_ranking`)" in detail
    assert "| 1 | mlp | 0.57000 |" in detail
    assert "| riferimento principale | - | 0.50000 | 0.50000 | 0.50000 | 0.60000 | 0.52500 | 0.60000 |" in detail


@pytest.mark.parametrize("error", [RuntimeError("non converge"), ValueError("segnali assenti")])
def test_s21_s22_turn_errors_into_a_failed_stage(monkeypatch, error):
    s21 = _s21(error=error, monkeypatch=monkeypatch)
    s22 = _s22(monkeypatch, error=error)
    for stage, stage_id in ((s21, "S21"), (s22, "S22")):
        assert stage.id == stage_id and not stage.ok
        assert stage.observed == f"{type(error).__name__}: {error}" and stage.drilldown() == str(error)


def test_default_stages_put_s21_and_s22_after_s20():
    stages = default_stages(Pipeline("non-usato"), {})
    assert [s.__name__ for s in stages[19:23]] == ["s19", "s20", "s21", "s22"]
