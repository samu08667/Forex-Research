"""Fasi S29–S32 della specifica madre: totali, confine, 5 agosto, salti, resoconto (issue #1, ADR 0026).

Valori sintetici: la `Pipeline` finta e i valori attesi costruiti qui non sono quelli di `expected_issue2.json`.
Il test d'archivio in fondo legge invece i valori attesi di `expected_issue2.json` sul dataset del progetto.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from synth import make, ms, skip_simulation, skipped_life, synthetic_table

from forex_prediction.account import Decision
from forex_prediction.brier import ECONOMIC_BOUNDARIES, TEST_BOUNDARIES
from forex_prediction.candidates import Candidates, Reason
from forex_prediction.economic_test import EconomicCriteria, TrimmedTotal, first_ranked
from forex_prediction.features import TREND_COLUMNS
from forex_prediction.outcomes import Outcome
from forex_prediction.predictive_test import ADVANTAGE_READINGS
from forex_prediction.reconcile import Pipeline, default_stages, experiment, fmt
from forex_prediction.reconcile.cli import report_title
from forex_prediction.replay import SignalDecision, SignalReplay, excluded_decision

H = 3_600_000
S29_NAME = "Specifica madre: totali del campione, esclusioni ripartite, confine stretto per esempio"
S30_NAME = "Specifica madre: 5 agosto 2024 dallo storico al segnale"
S31_NAME = "Specifica madre: salti senza operazioni né commissioni, sconosciuti contati, casi del criterio 3"
S32_NAME = "Resoconto del primo esperimento: classifica, vantaggio predittivo, rendimento economico"

# candidati sintetici: un trend H4 e un M15 prima della validazione (fuori dai conteggi), uno di domenica, uno nella
# fascia di Natale, un M15 il 4 giugno 2025, un calendario e tre ammessi
CANDIDATES = [
    ("2024-07-01 10:00:00", Reason.TREND_H4),
    ("2024-07-01 12:00:00", 0),
    ("2024-07-02 10:00:00", Reason.PRICES_M15),
    ("2024-08-04 21:15:00", Reason.TREND_H4),
    ("2024-09-02 10:00:00", 0),
    ("2024-10-01 10:00:00", Reason.CALENDAR | Reason.TREND_H4),
    ("2024-12-25 22:30:00", Reason.TREND_H4),
    ("2025-03-03 10:00:00", 0),
    ("2025-06-04 10:00:00", Reason.PRICES_M15),
]


def synthetic_expected(grid=6):
    """Valori attesi sintetici: totali uguali ai dati sintetici e alle somme dei valori per trimestre, salvo `grid` se
    cambiato. S29 non legge i valori per trimestre: ci sono perché un confronto con le loro somme passerebbe."""
    return {
        "grid": {"grid_quarters": [3, 1, 1, 1]},
        "reconciliation": {"calendar": [1, 0, 0, 0], "h4": [1, 1, 0, 0], "m15": [0, 0, 0, 1], "admitted": [1, 0, 1, 0]},
        "outcomes": [[0, 0, 1], [0, 0, 0], [0, 1, 0], [0, 0, 0]],
        "experiment": {
            "totals": {"grid": grid, "calendar": 1, "h4": 2, "m15": 1, "admitted": 2, "outcomes": [0, 1, 1]},
            "h4_split": {"after_weekend": 1, "holidays": 1, "not_sun_mon": 0},
            "m15_days": ["2025-06-04"],
            "boundary_problems": 0,
        },
    }


def run_s29(expected, expiry_known_h=4):
    """S29 su una `Pipeline` finta; la scadenza del segnale di settembre si conosce `expiry_known_h` ore dopo."""
    signal = np.array([ms(t) for t, _ in CANDIDATES], dtype=np.int64)
    reasons = np.array([r for _, r in CANDIDATES], dtype=np.uint8)
    admitted = signal[reasons == 0]
    outcomes = make(
        admitted,
        [Outcome.UPPER, Outcome.EXPIRY, Outcome.LOWER],
        admitted + np.array([1, expiry_known_h, 2]) * H,
    )
    features = synthetic_table(admitted, np.zeros((3, 7)), np.zeros(3), np.zeros(3))

    class Fake(Pipeline):
        cands = Candidates(signal, reasons, None)

        @property
        def outcomes(self):
            return outcomes

        @property
        def features(self):
            return features

    return default_stages(Fake("non-usato"), expected)[29]()


def test_s29_ok_on_a_synthetic_pipeline():
    stage = run_s29(synthetic_expected())
    assert stage.id == "S29" and stage.name == S29_NAME
    assert stage.ok, stage.drilldown()


def test_s29_fails_when_a_total_differs():
    stage = run_s29(synthetic_expected(grid=20_347))
    assert not stage.ok
    assert "griglia: osservato 6, atteso 20347" in stage.drilldown()


def test_s29_compares_the_totals_of_the_data_not_the_sums_of_the_expected_values():
    # totali e valori per trimestre coerenti fra loro, ma con un ammesso e un esito superiore che i dati non hanno
    e = synthetic_expected()
    e["reconciliation"]["admitted"] = [1, 1, 1, 0]
    e["outcomes"] = [[0, 0, 1], [1, 0, 0], [0, 1, 0], [0, 0, 0]]
    e["experiment"]["totals"] |= {"admitted": 3, "outcomes": [1, 1, 1]}
    stage = run_s29(e)
    assert not stage.ok
    detail = stage.drilldown()
    assert "ammessi: osservato 2, atteso 3" in detail
    assert "esiti (superiore, inferiore, scadenza): osservato [0, 1, 1], atteso [1, 1, 1]" in detail


def test_s29_fails_when_the_split_differs():
    e = synthetic_expected()
    e["experiment"]["h4_split"] = {"after_weekend": 2, "holidays": 0, "not_sun_mon": 0}
    stage = run_s29(e)
    assert not stage.ok
    detail = stage.drilldown()
    assert "trend H4 dopo il fine settimana: osservato 1, atteso 2" in detail
    assert "trend H4 nelle fasce festive: osservato 1, atteso 0" in detail


def test_s29_fails_on_an_expiry_known_before_four_hours():
    # la scadenza di settembre nota dopo 3 ore entra in tre confini per tre insiemi: 9 righe sbagliate
    stage = run_s29(synthetic_expected(), expiry_known_h=3)
    assert not stage.ok
    detail = stage.drilldown()
    assert "righe che violano il confine stretto: osservato 9, atteso 0" in detail
    assert f"confine {fmt(ms('2024-11-01 00:00:00'))}, base {fmt(ms('2024-09-02 10:00:00'))}" in detail


# valori dell'esempio del 5 agosto sintetici, costruiti qui: non sono quelli di `expected_issue2.json`
AUG5 = {
    "h4_missing_utc": "2024-08-05 03:45:00",
    "signal_utc": "2024-08-05 04:00:00",
    "h4_pips": 20.10,
    "expiry_utc": "2024-08-05 08:00:00",
}


def admitted_replay(signal_ms, h4_pips, p_upper=0.25):
    """Riproduzione sintetica di un segnale ammesso: solo `h4_trend` e una probabilità variano."""
    features = np.zeros(len(TREND_COLUMNS))
    features[TREND_COLUMNS.index("h4_trend")] = h4_pips
    probabilities = {"base": np.array([p_upper, 0.25, 0.5])}
    return SignalReplay(
        SignalDecision(signal_ms, 0, 2, 10.0, 1.0, 8, 8, features, 0, probabilities, {"base": 1}, {}, {}), {}
    )


def aug5_replays(h4_at_0345=None, h4_pips=20.10, full_p_upper=0.25, full_missing_reasons=Reason.TREND_H4):
    """Le quattro riproduzioni dell'esempio: 03:45 e 04:00 dallo storico, 03:45 e 04:00 dell'esecuzione completa."""
    t0, t1 = ms(AUG5["h4_missing_utc"]), ms(AUG5["signal_utc"])
    missing = excluded_decision(t0, Reason.TREND_H4)
    if h4_at_0345 is not None:
        missing.features[TREND_COLUMNS.index("h4_trend")] = h4_at_0345
    return {
        "missing": SignalReplay(missing, {}),
        "signal": admitted_replay(t1, h4_pips),
        "full_missing": SignalReplay(excluded_decision(t0, full_missing_reasons), {}),
        "full_signal": admitted_replay(t1, 20.10, full_p_upper),
    }


def aug5_outcomes(outcome=Outcome.EXPIRY, known="2024-08-05 08:00:00", signal=AUG5["signal_utc"]):
    """Esiti sintetici con il solo segnale `signal`: per difetto la scadenza nota alle 08:00."""
    return make([ms(signal)], [outcome], [ms(known)])


def aug5_problems(replays, example=AUG5, outcomes=None):
    r, o = replays, aug5_outcomes() if outcomes is None else outcomes
    return experiment.aug5_problems(
        r["missing"], r["full_missing"], r["signal"], r["full_signal"], example=example, outcomes=o
    )


def test_aug5_ok():
    assert aug5_problems(aug5_replays()) == []


def test_aug5_flags_a_trend_seen_at_0345():
    problems = aug5_problems(aug5_replays(h4_at_0345=20.10))
    assert any("03:45" in x and "h4_trend 20.1 invece di nan" in x for x in problems)


def test_aug5_flags_an_admitted_instant_at_0345():
    replays = aug5_replays()
    replays["missing"] = admitted_replay(ms(AUG5["h4_missing_utc"]), float("nan"))
    problems = aug5_problems(replays)
    assert any("03:45" in x and "TREND_H4" in x for x in problems)


def test_aug5_flags_a_wrong_h4_value():
    problems = aug5_problems(aug5_replays(h4_pips=20.05))
    assert any("04:00" in x and "20.05" in x for x in problems)


def test_aug5_flags_an_excluded_instant_at_0400():
    replays = aug5_replays()
    replays["signal"] = SignalReplay(excluded_decision(ms(AUG5["signal_utc"]), Reason.CALENDAR), {})
    assert any("04:00" in x and "motivi" in x for x in aug5_problems(replays))


def test_aug5_flags_a_wrong_expiry():
    # la scadenza attesa alle 07:45 e quella dei dati nota alle 08:00
    problems = aug5_problems(aug5_replays(), AUG5 | {"expiry_utc": "2024-08-05 07:45:00"})
    assert problems == [
        "2024-08-05 04:00:00: esito EXPIRY noto alle 2024-08-05 08:00:00 invece che alla scadenza 2024-08-05 07:45:00"
    ]


def test_aug5_flags_an_expiry_known_before_0800():
    problems = aug5_problems(aug5_replays(), outcomes=aug5_outcomes(known="2024-08-05 07:45:00"))
    assert problems == [
        "2024-08-05 04:00:00: esito EXPIRY noto alle 2024-08-05 07:45:00 invece che alla scadenza 2024-08-05 08:00:00"
    ]


def test_aug5_flags_an_outcome_known_after_0800():
    problems = aug5_problems(aug5_replays(), outcomes=aug5_outcomes(Outcome.UPPER, "2024-08-05 08:15:00"))
    assert problems == [
        "2024-08-05 04:00:00: esito UPPER noto alle 2024-08-05 08:15:00, dopo la scadenza 2024-08-05 08:00:00"
    ]


def test_aug5_accepts_a_barrier_touched_before_0800():
    assert aug5_problems(aug5_replays(), outcomes=aug5_outcomes(Outcome.LOWER, "2024-08-05 06:00:00")) == []


def test_aug5_flags_a_signal_without_outcome():
    problems = aug5_problems(aug5_replays(), outcomes=aug5_outcomes(signal="2024-08-05 04:15:00"))
    assert problems == ["2024-08-05 04:00:00: nessun esito del segnale"]


def test_aug5_flags_a_difference_from_the_full_run():
    problems = aug5_problems(aug5_replays(full_p_upper=0.30))
    assert len(problems) == 1 and "04:00" in problems[0] and "probabilities" in problems[0]


def test_aug5_flags_a_full_run_that_admits_0345():
    problems = aug5_problems(aug5_replays(full_missing_reasons=0))
    assert any("03:45" in x and "completa" in x for x in problems)


def test_aug5_flags_an_off_grid_instant_at_0345():
    # motivi −1 (fuori griglia): `-1 & TREND_H4` non è zero, ma non è il motivo TREND_H4
    replays = aug5_replays()
    replays["missing"] = SignalReplay(excluded_decision(ms(AUG5["h4_missing_utc"]), -1), {})
    problems = aug5_problems(replays)
    assert any("03:45" in x and "riproduzione senza il motivo TREND_H4 (motivi -1)" in x for x in problems)


def test_aug5_flags_an_off_grid_instant_in_the_full_run_at_0345():
    replays = aug5_replays(full_missing_reasons=-1)
    problems = aug5_problems(replays)
    assert any("03:45" in x and "esecuzione completa senza il motivo TREND_H4 (motivi -1)" in x for x in problems)


def test_aug5_flags_a_difference_from_the_full_run_at_0345():
    replays = aug5_replays(full_missing_reasons=Reason.TREND_H4 | Reason.CALENDAR)
    problems = aug5_problems(replays)
    assert len(problems) == 1 and "03:45" in problems[0] and "reasons" in problems[0]


def run_s30(monkeypatch, replays, expected_example=AUG5, outcomes=None):
    """S30 con le riproduzioni di `aug5_replays` al posto di `replay_signal` e `full_replay`, e gli esiti di
    `aug5_outcomes`."""
    by_instant = {
        "replay": {ms(AUG5["h4_missing_utc"]): replays["missing"], ms(AUG5["signal_utc"]): replays["signal"]},
        "full": {ms(AUG5["h4_missing_utc"]): replays["full_missing"], ms(AUG5["signal_utc"]): replays["full_signal"]},
    }
    monkeypatch.setattr(experiment, "replay_signal", lambda src, t: by_instant["replay"][t])
    monkeypatch.setattr(experiment, "full_replay", lambda p, t: by_instant["full"][t])

    class Fake(Pipeline):
        replay_sources = "sorgenti"

        @property
        def outcomes(self):
            return aug5_outcomes() if outcomes is None else outcomes

    expected = {"examples": {"aug5": expected_example}}
    return experiment.experiment_stages(Fake("non-usato"), expected)[1]()


def test_experiment_stages_end_with_s32():
    stages = experiment.experiment_stages(Pipeline("non-usato"), {})
    assert [s.__name__ for s in stages] == ["s29", "s30", "s31", "s32"]


def test_s30_ok_on_synthetic_replays(monkeypatch):
    stage = run_s30(monkeypatch, aug5_replays())
    assert stage.id == "S30" and stage.name == S30_NAME
    assert stage.ok, stage.drilldown()
    assert "03:45" in stage.drilldown() and "04:00" in stage.drilldown()


def test_s30_fails_and_describes_a_difference_from_the_full_run(monkeypatch):
    stage = run_s30(monkeypatch, aug5_replays(full_p_upper=0.30))
    assert not stage.ok
    assert "probabilities [base]" in stage.drilldown()


def test_s30_fails_on_an_expiry_of_the_data_known_before_0800(monkeypatch):
    stage = run_s30(monkeypatch, aug5_replays(), outcomes=aug5_outcomes(known="2024-08-05 07:45:00"))
    assert not stage.ok
    assert "esito EXPIRY noto alle 2024-08-05 07:45:00 invece che alla scadenza 2024-08-05 08:00:00" in (
        stage.drilldown()
    )


def test_report_title_starts_with_issue_1():
    assert report_title().startswith("Riconciliazione issue #1, #2")


# ---- S31 (ADR 0026, decisione 5): valori sintetici, simulazioni di `synth.skip_simulation` ----


def skip_pipeline(monkeypatch, validation_sims, economic_sims, first_quote=(0, 3)):
    """`Pipeline` finta con le simulazioni date; `predictive_counts` dà `first_quote` per il test predittivo e per
    quello economico, riconosciuti dagli esiti e dai confini con cui si chiama."""
    by_call = {
        ("predittivo", TEST_BOUNDARIES[0]): first_quote[0],
        ("economico", ECONOMIC_BOUNDARIES[0]): first_quote[1],
    }
    monkeypatch.setattr(experiment, "predictive_counts", lambda o, b: SimpleNamespace(first_quote=by_call[(o, b[0])]))

    class Fake(Pipeline):
        validation_simulations = validation_sims
        economic_simulations = economic_sims
        predictive = SimpleNamespace(outcomes="predittivo")
        economic = SimpleNamespace(outcomes="economico")

    return Fake("non-usato")


def two_sets(**changes):
    """Validazione con il terzo salto per rischio, test economico con il terzo salto per margine."""
    return (
        {"logistic": skip_simulation(**changes)},
        {"logistic": skip_simulation(third=Decision.MARGIN_INSUFFICIENT, **changes)},
    )


# alle 13 il conto salta per rischio in tutte e due, alle 12 per rischio nella validazione e per margine
# nell'economico, con il lotto fisso entrato; il lotto fisso ha un risultato sconosciuto in ciascuna
SKIP_CASES = {
    "first_quote_predictive": 0,
    "first_quote_economic": 3,
    "risk_skips": 3,
    "margin_skips": 1,
    "unknown": 2,
}


def skip_expected(cases=SKIP_CASES):
    return {"experiment": {"cases": dict(cases)}}


def run_s31(monkeypatch, expected, sets=None, first_quote=(0, 3)):
    p = skip_pipeline(monkeypatch, *(sets or two_sets()), first_quote=first_quote)
    return experiment.experiment_stages(p, expected)[2]()


def test_case_counts_on_synthetic_simulations(monkeypatch):
    p = skip_pipeline(monkeypatch, *two_sets())
    assert experiment.case_counts(p) == SKIP_CASES


def test_s31_ok_on_synthetic_simulations(monkeypatch):
    stage = run_s31(monkeypatch, skip_expected())
    assert stage.id == "S31" and stage.name == S31_NAME
    assert stage.ok, stage.drilldown()


def test_s31_names_the_synthetic_tests_of_the_zero_counts(monkeypatch):
    detail = run_s31(monkeypatch, skip_expected()).drilldown()
    assert "primi tocchi sulla prima quotazione, test predittivo: 0; ramo provato da " in detail
    assert "tests/test_outcomes.py::test_first_quote_touch_is_counted" in detail
    assert "tests/test_account.py::test_expired_entry_is_a_skip_without_trade_and_commission" in detail
    assert "primi tocchi sulla prima quotazione, test economico: 3" in detail
    assert "test_unknown_exit_is_an_executed_trade_with_unknown_net" not in detail  # 2 sconosciuti: nessun rimando


def test_s31_names_the_unknown_tests_without_unknown_results(monkeypatch):
    cases = SKIP_CASES | {"unknown": 0}
    stage = run_s31(monkeypatch, skip_expected(cases), sets=two_sets(unknown=False))
    assert stage.ok, stage.drilldown()
    detail = stage.drilldown()
    assert "tests/test_account.py::test_entered_trades_count_even_with_unknown_result" in detail
    assert "tests/test_account.py::test_unknown_exit_is_an_executed_trade_with_unknown_net" in detail


def test_zero_case_tests_name_existing_tests():
    root = Path(__file__).resolve().parent.parent
    for node in {n for nodes in experiment.ZERO_CASE_TESTS.values() for n in nodes}:
        path, name = node.split("::")
        assert f"def {name}(" in (root / path).read_text(encoding="utf-8"), node


def test_s31_fails_when_a_case_count_differs(monkeypatch):
    stage = run_s31(monkeypatch, skip_expected(SKIP_CASES | {"risk_skips": 4}))
    assert not stage.ok
    assert "salti del conto per rischio: osservato 3, atteso 4" in stage.drilldown()


def test_s31_fails_on_a_skipped_entry_with_a_commission(monkeypatch):
    s1 = int(skip_simulation().signal_ms[0][1])
    sets = two_sets(skipped=skipped_life(s1, commission_pips=0.5))
    stage = run_s31(monkeypatch, skip_expected(), sets=sets)
    assert not stage.ok
    assert f"logistic trimestre 1 {fmt(s1)}: lotto fisso SKIPPED_ORDER con commission_pips 0.5" in stage.drilldown()


# ---- S32 (ADR 0026, decisione 6): classifica, letture e criteri sintetici, valori attesi costruiti qui ----

SUPPORTED, INCONCLUSIVE, UNFAVOURABLE = ADVANTAGE_READINGS


def criteria_of(family, lower_bound, trimmed):
    return EconomicCriteria(family, lower_bound, TrimmedTotal(60, 3, -10.0, trimmed))


def summary_pipeline(monkeypatch, ranking, readings, criteria):
    """`Pipeline` finta con la classifica `ranking` e una tupla di letture per candidato; `criteria` per famiglia
    dei primi classificati. `ranking_values` è quello vero, `first_ranked_criteria` ne rende i criteri dati."""
    comparisons = {key: SimpleNamespace(readings=found) for key, found in readings.items()}
    monkeypatch.setattr(experiment, "pip_series", lambda sims: {})
    monkeypatch.setattr(
        experiment, "first_ranked_criteria", lambda p, series: (first_ranked(p.predictive_test.ranking), criteria, {})
    )

    class Fake(Pipeline):
        predictive_test = SimpleNamespace(
            ranking=ranking,
            brier={},
            contributions={},
            advantages=comparisons,
            secondary={},
            trend_differences={},
        )
        trend_choice = SimpleNamespace(duration=SimpleNamespace(durations=(4,)))
        economic_simulations = {}

    return Fake("non-usato")


FAVOURABLE_SUMMARY = {"ranking": [[1, "mlp"], [2, "boosting"]], "predictive": "favorevole", "economic": "sfavorevole"}


def favourable_pipeline(monkeypatch):
    return summary_pipeline(
        monkeypatch,
        [(1, "mlp", 0.2), (2, "boosting", 0.21)],
        {"mlp": (SUPPORTED,), "boosting": (INCONCLUSIVE,)},
        [criteria_of("mlp", "non soddisfatto", "non soddisfatto")],
    )


def run_s32(monkeypatch, summary=None, p=None):
    p = p or favourable_pipeline(monkeypatch)
    return experiment.experiment_stages(p, {"experiment": {"summary": summary or FAVOURABLE_SUMMARY}})[3]()


def test_experiment_summary_gives_the_ranking_and_the_two_verdicts(monkeypatch):
    assert experiment.experiment_summary(favourable_pipeline(monkeypatch)) == FAVOURABLE_SUMMARY


def test_experiment_summary_reads_only_the_first_ranked(monkeypatch):
    # il secondo classificato ha un vantaggio sfavorevole, il primo no: conta solo il primo
    p = summary_pipeline(
        monkeypatch,
        [(1, "mlp", 0.2), (2, "boosting", 0.21)],
        {"mlp": (SUPPORTED, SUPPORTED), "boosting": (UNFAVOURABLE,)},
        [criteria_of("mlp", "soddisfatto", "soddisfatto")],
    )
    assert experiment.experiment_summary(p)["predictive"] == "favorevole"
    assert experiment.experiment_summary(p)["economic"] == "favorevole"


def test_experiment_summary_is_unfavourable_when_the_first_ranked_favours_the_reference(monkeypatch):
    p = summary_pipeline(
        monkeypatch, [(1, "mlp", 0.2)], {"mlp": (UNFAVOURABLE,)}, [criteria_of("mlp", "soddisfatto", "non soddisfatto")]
    )
    assert experiment.experiment_summary(p) == {
        "ranking": [[1, "mlp"]],
        "predictive": "sfavorevole",
        "economic": "sfavorevole",
    }


def test_experiment_summary_is_inconclusive_with_tied_first_ranked_that_disagree(monkeypatch):
    p = summary_pipeline(
        monkeypatch,
        [(1, "mlp", 0.2), (1, "boosting", 0.2), (3, "logistic", 0.3)],
        {"mlp": (SUPPORTED,), "boosting": (UNFAVOURABLE,), "logistic": (SUPPORTED,)},
        [
            criteria_of("mlp", "soddisfatto", "soddisfatto"),
            criteria_of("boosting", "evidenza insufficiente", "soddisfatto"),
        ],
    )
    assert experiment.experiment_summary(p) == {
        "ranking": [[1, "mlp"], [1, "boosting"], [3, "logistic"]],
        "predictive": "inconcludente",
        "economic": "inconcludente",
    }


def test_experiment_summary_is_inconclusive_when_the_readings_depend_on_the_duration(monkeypatch):
    p = summary_pipeline(
        monkeypatch,
        [(1, "mlp", 0.2)],
        {"mlp": (SUPPORTED, UNFAVOURABLE)},
        [criteria_of("mlp", "soddisfatto", "non può sostenere un vantaggio")],
    )
    summary = experiment.experiment_summary(p)
    assert summary["predictive"] == "inconcludente" and summary["economic"] == "inconcludente"


def test_s32_ok_and_writes_the_report_section(monkeypatch):
    stage = run_s32(monkeypatch)
    assert stage.id == "S32" and stage.name == S32_NAME
    assert stage.ok, stage.drilldown()
    assert stage.report.startswith("## Resoconto del primo esperimento\n")
    assert "- Classifica: 1. mlp; 2. boosting" in stage.report
    assert "- Vantaggio predittivo: favorevole" in stage.report
    assert "- Rendimento economico: sfavorevole" in stage.report


@pytest.mark.parametrize("field, wrong", [("predictive", "sfavorevole"), ("economic", "favorevole")])
def test_s32_fails_when_a_verdict_differs(monkeypatch, field, wrong):
    stage = run_s32(monkeypatch, summary=FAVOURABLE_SUMMARY | {field: wrong})
    assert not stage.ok
    assert f"osservato {FAVOURABLE_SUMMARY[field]}, atteso {wrong}" in stage.drilldown()


def test_s32_fails_when_the_ranking_differs(monkeypatch):
    stage = run_s32(monkeypatch, summary=FAVOURABLE_SUMMARY | {"ranking": [[1, "boosting"], [2, "mlp"]]})
    assert not stage.ok
    assert "classifica: osservato" in stage.drilldown()


def test_s32_fails_without_the_expected_summary_but_shows_the_report(monkeypatch):
    p = favourable_pipeline(monkeypatch)
    stage = experiment.experiment_stages(p, {"experiment": {}})[3]()
    assert not stage.ok
    assert "`summary`" in stage.drilldown()
    assert "- Vantaggio predittivo: favorevole" in stage.report


def test_s32_fails_on_a_first_ranked_without_a_candidate(monkeypatch):
    p = favourable_pipeline(monkeypatch)

    def refuse(p, series):
        raise ValueError("primi classificati senza un candidato in model_specs: ['mlp']")

    monkeypatch.setattr(experiment, "first_ranked_criteria", refuse)
    stage = run_s32(monkeypatch, p=p)
    assert not stage.ok
    assert stage.observed.startswith("ValueError: primi classificati senza un candidato")


@pytest.mark.archive
@pytest.mark.slow
def test_s29_on_the_archive(archive_pipeline, expected):
    stage = default_stages(archive_pipeline, expected)[29]()
    assert stage.id == "S29"
    assert stage.ok, stage.drilldown()


@pytest.mark.archive
@pytest.mark.slow
def test_s30_on_the_archive(archive_pipeline, expected):
    stage = default_stages(archive_pipeline, expected)[30]()
    assert stage.id == "S30" and stage.name == S30_NAME
    assert stage.ok, stage.drilldown()


@pytest.mark.archive
@pytest.mark.slow
def test_s31_on_the_archive(archive_pipeline, expected):
    stage = default_stages(archive_pipeline, expected)[31]()
    assert stage.id == "S31" and stage.name == S31_NAME
    assert stage.ok, stage.drilldown()
    assert experiment.case_counts(archive_pipeline) == expected["experiment"]["cases"]


@pytest.mark.archive
@pytest.mark.slow
def test_s32_on_the_archive(archive_pipeline, expected):
    stage = default_stages(archive_pipeline, expected)[32]()
    assert stage.id == "S32" and stage.name == S32_NAME
    assert stage.ok, stage.drilldown()
    assert experiment.experiment_summary(archive_pipeline) == expected["experiment"]["summary"]
    assert "Vantaggio predittivo: favorevole" in stage.report
