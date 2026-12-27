import contextlib
import copy
import dataclasses
import io
import re

import numpy as np
import pytest
from synth import make
from synthetic_replay import (
    SYNTHETIC_PROBABILITIES,
    T1,
    T2,
    synthetic_pairs,
    synthetic_replay,
    synthetic_replay_expected,
)
from trade_paths import (
    MID2,
    NO_ROLLOVER,
    D,
    T,
    expiry_path,
    first_quote_on_threshold_path,
    gap_before_first_quote_on_threshold_path,
    gap_then_touch_path,
    prudential_entry_and_exit_path,
    touch_path,
)

from forex_prediction import version_choice
from forex_prediction.account import Decision, account_decision, load_volume_specs
from forex_prediction.blocks import BlockInterval, CheckOutcome, DependenceCheck, DurationChoice
from forex_prediction.boosting import DEPTHS, N_ESTIMATORS, BoostingQuarter, BoostingRun
from forex_prediction.brier import QUARTER_STARTS_UTC, TrainingSet
from forex_prediction.features import BASE_COLUMNS, TREND_COLUMNS
from forex_prediction.logistic import LogisticRun, QuarterFit
from forex_prediction.mlp import EXTENSION_CHECKPOINTS, HIDDEN_SIZES, Extension, MLPQuarter, MLPRun, MLPValidation
from forex_prediction.outcomes import Outcome, compute_outcomes_at
from forex_prediction.reconcile import (
    Pipeline,
    Stage,
    account_counts,
    account_problems,
    boosting_problems,
    contiguous_runs,
    default_stages,
    describe_differences,
    first_unordered,
    fmt,
    main,
    mlp_problems,
    run_stages,
    trade_problems,
    trend_choice_problems,
    trend_variants,
)
from forex_prediction.reconcile import cli as reconcile_cli
from forex_prediction.reconcile.cli import format_report, report_title
from forex_prediction.reconcile.replay import (
    ReplayDifference,
    format_difference,
    max_probability_gap,
    replay_counts,
    replay_differences,
)
from forex_prediction.replay import SignalReplay
from forex_prediction.replay_sample import CATEGORIES
from forex_prediction.trade import Choice, Direction, EntryStatus, trade_life
from forex_prediction.version_choice import FAMILIES, Candidate, FamilyScores, PairedScores, TrendChoice
from forex_prediction.walkforward import MODEL_LIBRARIES, VERSIONS, Standardizer, pip_columns

IDS = [f"S{i}" for i in range(15)]


def fake(stage_id, ok=True):
    ran = fake.ran

    def run():
        ran.append(stage_id)
        return Stage(
            stage_id,
            f"controllo {stage_id}",
            "atteso 1",
            "osservato 1" if ok else "osservato 2",
            ok,
            lambda: f"dettaglio di {stage_id}",
        )

    return run


fake.ran = []


def stages(failing=None):
    fake.ran = []
    return [fake(i, ok=(i != failing)) for i in IDS]


def test_ladder_stops_at_first_failure():
    result = run_stages(stages(failing="S6"))
    assert [s.id for s in result] == IDS[:7]
    assert [s.ok for s in result] == [True] * 6 + [False]
    assert fake.ran == IDS[:7]  # le fasi da S7 in poi non vengono eseguite


def test_continue_runs_every_stage():
    result = run_stages(stages(failing="S6"), stop_at_first=False)
    assert [s.id for s in result] == IDS and [s.ok for s in result].count(False) == 1


def test_cli_exit_codes_and_first_divergence_text(capsys, tmp_path):
    report = tmp_path / "report.md"
    assert main(["reconcile", "--report", str(report)], stages_factory=lambda args: stages()) == 0
    out = capsys.readouterr().out
    assert "S11" in out and report.exists() and "Tutte le fasi coincidono" in out
    assert main(["reconcile", "--report", str(report)], stages_factory=lambda args: stages(failing="S6")) == 1
    out = capsys.readouterr().out
    assert "S6" in out and "atteso 1" in out and "osservato 2" in out and "dettaglio di S6" in out
    assert "dettaglio di S5" not in out  # il dettaglio e' solo della prima fase che fallisce
    assert "S7" not in out  # le fasi successive non vengono eseguite


def test_explain_prints_the_detail_of_a_passing_stage(capsys, tmp_path):
    main(["reconcile", "--explain", "S3", "--report", str(tmp_path / "r.md")], stages_factory=lambda args: stages())
    assert "dettaglio di S3" in capsys.readouterr().out


def test_report_appends_stage_report(tmp_path):
    report = tmp_path / "r.md"

    def with_report():
        return Stage("S11", "controllo S11", "atteso", "osservato", True, lambda: "", report="tabella fasce")

    main(["reconcile", "--report", str(report)], stages_factory=lambda args: stages()[:11] + [with_report])
    assert "tabella fasce" in report.read_text(encoding="utf-8")


@pytest.mark.archive
@pytest.mark.slow
def test_reconcile_from_the_project_folder(monkeypatch, archive_pipeline, expected):
    # i walk-forward completi di boosting e MLP (minuti) restano a `forex-issue2 reconcile`:
    # qui S13 e S14 leggono run finte, S17 la scelta costruita dai valori attesi e S18-S22 e S27-S32 sono fasi finte
    _fake_trainings(monkeypatch, expected)
    assert [s.ok for s in run_stages(default_stages(archive_pipeline, expected))] == [True] * 33


@pytest.fixture(scope="module")
def reconcile_elsewhere(tmp_path_factory, expected):
    """`main(["reconcile", …])` lanciato una volta da un'altra cartella: codice, stdout e cartella dei file scritti."""
    folder = tmp_path_factory.mktemp("reconcile")
    paths = {"report": "r.md", "predictions": "p.parquet", "boosting-predictions": "b.parquet"}
    paths["mlp-predictions"] = "m.parquet"
    options = [text for name, file in paths.items() for text in (f"--{name}", str(folder / file))]
    printed = io.StringIO()
    with pytest.MonkeyPatch.context() as patch, contextlib.redirect_stdout(printed):
        _fake_trainings(patch, expected)  # niente walk-forward reale
        patch.chdir(tmp_path_factory.mktemp("altra"))
        code = main(["reconcile", *options])
    return code, printed.getvalue(), folder


@pytest.mark.archive
@pytest.mark.slow
def test_reconcile_from_another_folder_gives_the_same_result(reconcile_elsewhere):
    code, printed, folder = reconcile_elsewhere
    assert code == 0
    assert "Tutte le fasi coincidono" in printed
    assert (folder / "r.md").read_text(encoding="utf-8").count("| OK |") == 33


def test_describe_differences_names_only_the_differing_elements():
    lines = describe_differences(["a", "b", "c"], [1, 5, "x"], [1, 7, "y"])
    assert lines == ["b: osservato 5, atteso 7 (differenza -2)", "c: osservato x, atteso y"]
    assert describe_differences(["a"], [1], [1]) == []
    assert describe_differences(["a"], [1, 2], [1]) == ["lunghezze diverse: osservato 2, atteso 1"]


def test_first_unordered_and_contiguous_runs():
    assert first_unordered(np.array([1, 2, 2, 1, 3])) == 3 and first_unordered(np.array([1, 2])) is None
    assert contiguous_runs(np.array([0, 10, 20, 50, 60]), 10) == [(0, 20, 3), (50, 60, 2)]


# ---- dettaglio delle fasi con un errore forzato (issue #16) ------------------------------------


def forced_detail(pipeline, expected, stage_id, change):
    """Esegue la fase con una copia dei valori attesi modificata da `change`: la fase deve fallire."""
    e = copy.deepcopy(expected)
    change(e)
    stage = default_stages(pipeline, e)[int(stage_id[1:])]()
    assert not stage.ok
    return stage


@pytest.mark.archive
def test_s1_detail_shows_the_tick_difference_and_only_development_months(archive_pipeline, expected):
    n = expected["ticks_dev"]
    d = forced_detail(archive_pipeline, expected, "S1", lambda e: e.update(ticks_dev=n + 5)).drilldown()
    assert f"tick dello sviluppo: osservato {n}, atteso {n + 5} (differenza -5)" in d
    assert "2025-07" in d and "2025-08" not in d


@pytest.mark.archive
def test_s2_detail_names_the_differing_partition_count(archive_pipeline, expected):
    v = expected["partitions"]["utc_plus_3"]
    d = forced_detail(archive_pipeline, expected, "S2", lambda e: e["partitions"].update(utc_plus_3=v + 1)).drilldown()
    assert f"UTC+3: osservato {v}, atteso {v + 1} (differenza -1)" in d


@pytest.mark.archive
def test_s3_detail_names_the_bar_status_and_groups_broker_only_bars(archive_pipeline, expected):
    b = expected["bars"]
    d = forced_detail(
        archive_pipeline, expected, "S3", lambda e: e["bars"].update(discordant=b["discordant"] + 1)
    ).drilldown()
    assert f"discordanti: osservato {b['discordant']}, atteso {b['discordant'] + 1} (differenza -1)" in d
    assert f"({b['broker_only']} barre)" in d  # oggi un solo intervallo con tutte le solo-broker


@pytest.mark.archive
def test_s4_detail_names_the_quarter_and_lists_only_its_weeks(archive_pipeline, expected):
    q3 = expected["grid"]["grid_quarters"][2]
    d = forced_detail(
        archive_pipeline, expected, "S4", lambda e: e["grid"]["grid_quarters"].__setitem__(2, q3 + 4)
    ).drilldown()
    assert f"trimestre 3: osservato {q3}, atteso {q3 + 4} (differenza -4)" in d
    assert "2025-W" in d and "2023-W" not in d and "2024-W" not in d  # trimestre 3 = feb-apr 2025


@pytest.mark.archive
def test_s5_detail_names_the_usable_period(archive_pipeline, expected):
    u = expected["windows"]["usable_by_period"][3]
    d = forced_detail(
        archive_pipeline, expected, "S5", lambda e: e["windows"]["usable_by_period"].__setitem__(3, u + 3)
    ).drilldown()
    assert f"usabili, trimestre 3: osservato {u}, atteso {u + 3} (differenza -3)" in d


@pytest.mark.archive
def test_s9_detail_names_the_signal_difference(archive_pipeline, expected):
    n = expected["brier"]["signals"]
    d = forced_detail(archive_pipeline, expected, "S9", lambda e: e["brier"].update(signals=n + 1)).drilldown()
    assert f"segnali: osservato {n}, atteso {n + 1} (differenza -1)" in d and "segnali per trimestre" in d


@pytest.mark.archive
def test_s10_detail_names_the_retained_quarter_and_its_days(archive_pipeline, expected):
    g = expected["daily_retained"]["gap"][1]
    d = forced_detail(
        archive_pipeline, expected, "S10", lambda e: e["daily_retained"]["gap"].__setitem__(1, g + 1)
    ).drilldown()
    assert f"trend conservato per lacuna, trimestre 2: osservato {g}, atteso {g + 1} (differenza -1)" in d
    assert re.search(r"\n  (2024-1[12]|2025-01)-\d\d \d+", d)  # giorni del trimestre nov 2024-gen 2025


@pytest.mark.archive
@pytest.mark.slow
def test_s12_detail_names_the_difference(archive_pipeline, expected):
    d = forced_detail(
        archive_pipeline, expected, "S12", lambda e: e["logistic"]["selected_c"].update(base=1.0)
    ).drilldown()
    assert "C scelta base: osservato 0.1, atteso 1.0" in d


def _failing_s12(expected, error, predictions=None):
    """Esegue S12 su una `Pipeline` la cui `logistic` solleva `error`."""

    class Failing(Pipeline):
        @property
        def logistic(self):
            raise error

    return default_stages(Failing("non-usato"), expected, predictions=predictions)[12]()


def test_s12_reports_convergence_failure(expected):
    from forex_prediction.logistic import ConvergenceFailure

    stage = _failing_s12(expected, ConvergenceFailure("base, confine 2024-08-01 ...: C=10"))
    assert stage.id == "S12" and not stage.ok and "C=10" in stage.observed


def test_s12_turns_a_value_error_into_a_failed_stage(expected):
    stage = _failing_s12(expected, ValueError("trend, confine 2024-08-01: manca la classe [1]"))
    assert stage.id == "S12" and not stage.ok
    assert "ValueError" in stage.observed and "manca la classe" in stage.observed
    assert "manca la classe" in stage.drilldown()  # il dettaglio resta leggibile dopo l'errore


def test_s12_turns_a_runtime_error_into_a_failed_stage(expected):
    stage = _failing_s12(expected, RuntimeError("scikit-learn: installata 9.9, registrata 1.9.1"))
    assert stage.id == "S12" and not stage.ok
    assert "RuntimeError" in stage.observed and "scikit-learn" in stage.observed
    assert "installata 9.9" in stage.drilldown()


def test_s11_turns_a_value_error_into_a_failed_stage(monkeypatch, expected):
    class Fake(Pipeline):
        @property
        def outcomes(self):
            return fake_outcomes()

    def failing(outcomes):
        raise ValueError("fascia 08-12: nessun esempio per il segnale")

    monkeypatch.setattr("forex_prediction.reconcile.references.band_validation_report", failing)
    stage = default_stages(Fake("non-usato"), expected)[11]()
    assert stage.id == "S11" and not stage.ok and "nessun esempio" in stage.observed
    assert "nessun esempio" in stage.drilldown()  # il dettaglio resta leggibile dopo l'errore


def test_failing_s12_does_not_write_predictions(expected, tmp_path):
    predictions = tmp_path / "p.parquet"
    predictions.write_bytes(b"precedente")
    stage = _failing_s12(expected, RuntimeError("libreria diversa"), predictions)
    assert not stage.ok
    assert predictions.read_bytes() == b"precedente"  # il file verificato precedente resta intatto


@pytest.mark.archive
@pytest.mark.slow
def test_s12_with_wrong_expected_values_does_not_write_predictions(archive_pipeline, expected, tmp_path):
    predictions = tmp_path / "p.parquet"
    e = copy.deepcopy(expected)
    e["logistic"]["selected_c"].update(base=1.0)
    stage = default_stages(archive_pipeline, e, predictions)[12]()
    assert not stage.ok
    assert not predictions.exists()


@pytest.mark.archive
@pytest.mark.slow
def test_reconcile_writes_predictions(reconcile_elsewhere, expected):
    import pyarrow.parquet as pq

    from forex_prediction.logistic import C_VALUES
    from forex_prediction.walkforward import VERSIONS

    code, _, folder = reconcile_elsewhere
    predictions, boosting, report = folder / "p.parquet", folder / "b.parquet", folder / "r.md"
    mlp_predictions = folder / "m.parquet"
    assert code == 0
    assert pq.read_table(predictions).num_rows == len(VERSIONS) * len(C_VALUES) * expected["brier"]["signals"]
    configurations = len(VERSIONS) * len(DEPTHS) * len(N_ESTIMATORS)
    assert pq.read_table(boosting).num_rows == configurations * expected["brier"]["signals"]
    text = report.read_text(encoding="utf-8")
    mlp_runs = sum(
        len(epochs) for combinations in expected["mlp"]["epochs"].values() for epochs in combinations.values()
    )
    assert pq.read_table(mlp_predictions).num_rows == mlp_runs * expected["brier"]["signals"]
    assert "Regressione logistica multinomiale" in text and "## Gradient boosting ad alberi" in text
    assert "## Rete neurale multistrato" in text and "## Vita del trade a un lotto" in text
    assert "## Conto da 1.000 € e lotto fisso" in text and "## Scelta della versione per famiglia" in text
    assert "## Riproduzione al segnale" in text and "## Sei simulazioni di validazione" in text
    assert "## Durata dei blocchi dei pip netti" in text and "## Segnali del test predittivo" in text
    assert "## Classifica del test predittivo" in text and "## Modelli e segnali del test economico" in text
    assert "## Criteri economici dei primi classificati" in text
    assert text.startswith(f"# {report_title()}\n")


@pytest.mark.parametrize(
    ("issues", "title"),
    [  # sintetico
        ((2,), "Riconciliazione issue #2"),
        ((2, 3), "Riconciliazione issue #2 e #3"),
        ((2, 3, 4), "Riconciliazione issue #2, #3 e #4"),
    ],
)
def test_report_title_lists_the_issues(issues, title):
    assert report_title(issues) == title


def test_report_starts_with_the_title_from_issues():
    stage = Stage("S0", "controllo", "atteso", "osservato", True, lambda: "")  # fase sintetica
    assert format_report([stage]).startswith(f"# {report_title()}\n\n| Fase |")


# ---- controlli di S11 senza archivio --------------------------------------------------------


def _band_outcomes(train3):
    """Addestramento nelle fasce 0 e 3 prima del primo confine, un segnale di validazione per fascia."""
    import numpy as np
    from synth import ms

    from forex_prediction.brier import QUARTER_STARTS_UTC
    from forex_prediction.outcomes import SignalOutcomes

    rows = []
    for start, counts in ((ms("2024-07-22 00:00:00"), [2, 2, 2]), (ms("2024-07-22 12:00:00"), train3)):
        rows += [(start + i, k) for i, k in enumerate(np.repeat([0, 1, 2], counts))]
    q = QUARTER_STARTS_UTC[0]
    rows += [(q, 0), (q + 12 * 3_600_000, 2)]
    t = np.array([r[0] for r in rows], dtype=np.int64)
    return SignalOutcomes(
        t, np.array([r[1] for r in rows], dtype=np.int8), t + 14_400_000, np.zeros(len(t), dtype=bool)
    )


def test_band_problems_name_band_and_missing_outcome():
    from forex_prediction.brier import band_validation_report
    from forex_prediction.reconcile import band_reference_problems

    o = _band_outcomes([3, 0, 1])  # fascia 3 senza LOWER nell'addestramento
    reports, _ = band_validation_report(o)
    problems = band_reference_problems(o, reports)
    assert any("fascia 3" in p and "LOWER" in p for p in problems)


def test_band_problems_closed_form_is_independent_of_reported_probabilities():
    from dataclasses import replace

    from forex_prediction.brier import band_validation_report
    from forex_prediction.reconcile import band_reference_problems

    o = _band_outcomes([1, 2, 3])
    reports, _ = band_validation_report(o)
    assert not any(
        "forma chiusa" in p for p in band_reference_problems(o, reports)
    )  # le fasce vuote sono altre anomalie
    wrong = reports[0].probabilities.copy()
    wrong[3] = [1 / 3, 1 / 3, 1 / 3]  # probabilita' riportate diverse dai conteggi, Brier invariato
    # Brier coerente con le probabilita' sbagliate: solo un ricalcolo dai conteggi se ne accorge
    import numpy as np

    labels = {0: 0, 3: 2}  # un segnale di validazione per fascia
    brier = float(np.mean([((wrong[b] - np.eye(3)[k]) ** 2).sum() for b, k in labels.items()]))
    problems = band_reference_problems(o, [replace(reports[0], probabilities=wrong, brier=brier)] + reports[1:])
    assert any("fascia 3" in p and "forma chiusa" in p for p in problems)
    assert any("Brier" in p and "forma chiusa" in p for p in problems)


# ---- S13: gradient boosting, con una Pipeline finta (senza archivio) --------------------------------


def _fake_quarter(start, counts, signals):
    """Trimestre finto con previsione iniziale uguale alle frequenze e probabilità uniformi a ogni iterazione."""
    freq = np.array(counts, dtype=float) / sum(counts)
    return BoostingQuarter(
        start,
        TrainingSet(n=sum(counts), counts=tuple(counts), pending=0),
        freq.copy(),
        freq,
        start + np.arange(signals, dtype=np.int64),
        np.zeros(signals, dtype=np.int64),
        {k: np.full((signals, 3), 1 / 3) for k in N_ESTIMATORS},
        None,  # nessun modello: il trimestre finto non prevede
    )


def fake_boosting(expected):
    """18 run finte con i Brier attesi (più 1e-7, che l'arrotondamento a 5 decimali deve assorbire)."""
    total = expected["brier"]["signals"]
    sizes = [total // 4] * 3 + [total - 3 * (total // 4)]
    runs = {}
    for version, training in (("base", expected["training"]), ("trend", expected["training_trend"])):
        flat = [b for row in expected["boosting"]["brier"][version] for b in row]
        version_runs = []
        for i, depth in enumerate(DEPTHS):
            quarters = [
                _fake_quarter(start, counts, size)
                for start, counts, size in zip(QUARTER_STARTS_UTC[:4], training["counts"], sizes)
            ]
            for j, k in enumerate(N_ESTIMATORS):
                brier = flat[3 * i + j] + 1e-7
                version_runs.append(BoostingRun(version, depth, k, quarters, [brier] * 4, brier))
        runs[version] = version_runs
    return runs


def fake_outcomes():
    """Esiti sintetici con le tre classi prima di ogni confine e un segnale per trimestre.

    Bastano a `validation_report`.
    """
    signal = [1_000, 2_000, 3_000, *(start + 10 for start in QUARTER_STARTS_UTC[:4])]
    return make(signal, [0, 1, 2, 0, 1, 2, 0], [s + 1 for s in signal])


def _s13(expected, change=None, error=None, predictions=None):
    """Esegue S13 su una `Pipeline` finta: `boosting` ha i valori attesi (o solleva `error`) e `change` altera
    solo la copia dei valori attesi data alla fase, che deve quindi fallire."""

    class Fake(Pipeline):
        @property
        def boosting(self):
            if error is not None:
                raise error
            return fake_boosting(expected)

        @property
        def outcomes(self):
            return fake_outcomes()

    e = copy.deepcopy(expected)
    if change:
        change(e)
    return default_stages(Fake("non-usato"), e, boosting_predictions=predictions)[13]()


def test_s13_passes_with_the_expected_values(expected, tmp_path):
    predictions = tmp_path / "b.parquet"
    stage = _s13(expected, predictions=predictions)
    assert stage.id == "S13" and stage.ok, stage.drilldown()
    assert (
        stage.name
        == "Gradient boosting: addestramenti, previsione iniziale, Brier trimestrali, scelta di profondità e iterazioni"
    )
    assert stage.report.startswith("## Gradient boosting ad alberi\n")
    assert "| versione | profondità | iterazioni |" in stage.report
    assert predictions.exists()


def test_s13_detail_names_the_differing_brier(expected, tmp_path):
    predictions = tmp_path / "b.parquet"
    stage = _s13(expected, lambda e: e["boosting"]["brier"]["base"][0].__setitem__(0, 0.5), predictions=predictions)
    assert not stage.ok
    assert re.search(
        r"Brier base profondità 2, 50 iterazioni: osservato 0\.\d+, atteso 0\.5 \(differenza \+0\.\d+\)",
        stage.drilldown(),
    )
    assert not predictions.exists()  # parquet solo se la fase è OK


def test_s13_detail_names_the_differing_selection(expected):
    stage = _s13(expected, lambda e: e["boosting"]["selected"].update(trend=[4, 200]))
    assert not stage.ok
    assert "configurazione scelta trend: osservato [3, 50], atteso [4, 200]" in stage.drilldown()


def test_s13_detail_names_the_differing_training_count(expected):
    stage = _s13(expected, lambda e: e["training_trend"]["counts"][1].__setitem__(2, 13601))
    assert not stage.ok
    assert "addestramento trend, confine 2: EXPIRY: osservato 13600, atteso 13601 (differenza -1)" in stage.drilldown()


def test_failing_s13_does_not_write_predictions_and_keeps_the_previous_file(expected, tmp_path):
    predictions = tmp_path / "b.parquet"
    predictions.write_bytes(b"precedente")
    stage = _s13(expected, error=RuntimeError("libreria diversa"), predictions=predictions)
    assert not stage.ok
    assert predictions.read_bytes() == b"precedente"


@pytest.mark.parametrize(
    "error",
    [
        ValueError("trend, confine 2024-08-01: manca la classe [1]"),
        RuntimeError("scikit-learn: installata 9.9, registrata 1.9.1"),
    ],
)
def test_s13_turns_errors_into_a_failed_stage(expected, error):
    stage = _s13(expected, error=error)
    assert stage.id == "S13" and not stage.ok
    assert type(error).__name__ in stage.observed and str(error) in stage.observed
    assert str(error) in stage.drilldown()  # il dettaglio resta leggibile dopo l'errore


# ---- boosting_problems -------------------------------------------------------------------------


def test_boosting_problems_is_empty_for_consistent_runs(expected):
    assert boosting_problems(fake_boosting(expected), expected) == []


def test_boosting_problems_counts_signals():
    expected = {"brier": {"signals": 10}}
    q = _fake_quarter(QUARTER_STARTS_UTC[0], [5, 3, 2], 4)
    runs = {"base": [BoostingRun("base", 2, 50, [q], [0.5], 0.5)]}
    assert any("4 segnali invece di 10" in p for p in boosting_problems(runs, expected))


def _one_run(quarter, expected_signals):
    return {"base": [BoostingRun("base", 3, 100, [quarter], [0.5], 0.5)]}, {"brier": {"signals": expected_signals}}


def test_boosting_problems_names_initial_gap():
    q = _fake_quarter(QUARTER_STARTS_UTC[1], [5, 3, 2], 4)
    q.initial[0] += 1e-9
    runs, expected = _one_run(q, 4)
    problems = boosting_problems(runs, expected)
    assert len(problems) == 1
    assert "base, profondità 3" in problems[0] and "2024-11-01" in problems[0] and "scarto 1e-09" in problems[0]


def test_boosting_problems_accepts_a_gap_within_tolerance():
    q = _fake_quarter(QUARTER_STARTS_UTC[1], [5, 3, 2], 4)
    q.initial[0] += 1e-13
    runs, expected = _one_run(q, 4)
    assert boosting_problems(runs, expected) == []


def test_boosting_problems_names_a_zero_class():
    q = _fake_quarter(QUARTER_STARTS_UTC[0], [5, 0, 2], 4)
    runs, expected = _one_run(q, 4)
    assert any("classe a zero" in p and "2024-08-01" in p for p in boosting_problems(runs, expected))


def test_boosting_problems_names_non_finite_probabilities():
    q = _fake_quarter(QUARTER_STARTS_UTC[0], [5, 3, 2], 4)
    q.probabilities[100][1, 1] = np.nan
    runs, expected = _one_run(q, 4)
    assert any("probabilità non finite" in p for p in boosting_problems(runs, expected))


def test_boosting_problems_names_probabilities_not_summing_to_one():
    q = _fake_quarter(QUARTER_STARTS_UTC[0], [5, 3, 2], 4)
    q.probabilities[100][2] = [0.5, 0.5, 0.5]
    runs, expected = _one_run(q, 4)
    assert any("non sommano a 1" in p for p in boosting_problems(runs, expected))


def test_boosting_problems_names_different_signals_between_runs():
    a = _fake_quarter(QUARTER_STARTS_UTC[0], [5, 3, 2], 4)
    b = _fake_quarter(QUARTER_STARTS_UTC[0], [5, 3, 2], 4)
    b.signal_ms[0] += 1
    runs = {"base": [BoostingRun("base", 2, 50, [a], [0.5], 0.5), BoostingRun("base", 3, 50, [b], [0.5], 0.5)]}
    assert any(
        "base, profondità 3, 50 iterazioni: segnali diversi" in p
        for p in boosting_problems(runs, {"brier": {"signals": 4}})
    )


# ---- S14: MLP, con una Pipeline finta (senza archivio) ------------------------------------------

# valori attesi sintetici: i test di S14 non dipendono dai Brier reali di `expected_issue2.json`
SYNTHETIC_MLP = {
    "epochs": {
        "base": {"8": [10, 25, 50, 100], "16": [10, 25, 50]},
        "trend": {"8": [10, 25, 50], "16": [10, 25, 50, 100, 200]},
    },
    "brier": {
        "base": {"8": [0.601, 0.595, 0.59, 0.585], "16": [0.6, 0.594, 0.5935]},
        "trend": {"8": [0.602, 0.597, 0.5965], "16": [0.6, 0.59, 0.585, 0.58, 0.5795]},
    },
    "selected": {"base": [8, 100], "trend": [16, 200]},
}


def _mlp_quarter(version, start, counts, signals, durations):
    """Trimestre MLP finto: standardizzazione neutra, nessuna rete, probabilità uniformi a ogni durata."""
    columns = pip_columns(VERSIONS[version])
    return MLPQuarter(
        start,
        TrainingSet(n=sum(counts), counts=tuple(counts), pending=0),
        Standardizer(columns, np.zeros(len(columns)), np.ones(len(columns))),
        None,
        np.empty((0, 0)),
        start + np.arange(signals, dtype=np.int64),
        np.zeros(signals, dtype=np.int64),
        {e: np.full((signals, 3), 1 / 3) for e in durations},
        version,
    )


def _extensions(version, hidden, durations, briers):
    """Decisioni di prolungamento coerenti con le durate: prolunga a un controllo se la durata doppia c'è."""
    result = []
    for i, epochs in enumerate(durations):
        if epochs in EXTENSION_CHECKPOINTS:
            best = min(briers[:i])
            result.append(
                Extension(version, hidden, epochs, best, briers[i], best - briers[i], 2 * epochs in durations)
            )
    return result


def fake_mlp(expected):
    """Run finte con durate e Brier di `expected["mlp"]` (più 1e-7, che l'arrotondamento a 5 decimali assorbe)."""
    total = expected["brier"]["signals"]
    sizes = [total // 4] * 3 + [total - 3 * (total // 4)]
    runs, extensions = {}, {}
    for version, training in (("base", expected["training"]), ("trend", expected["training_trend"])):
        runs[version], extensions[version] = [], []
        for hidden in HIDDEN_SIZES:
            durations = expected["mlp"]["epochs"][version][str(hidden)]
            briers = [b + 1e-7 for b in expected["mlp"]["brier"][version][str(hidden)]]
            quarters = [
                _mlp_quarter(version, start, counts, size, durations)
                for start, counts, size in zip(QUARTER_STARTS_UTC[:4], training["counts"], sizes)
            ]
            runs[version] += [MLPRun(version, hidden, e, quarters, [b] * 4, b) for e, b in zip(durations, briers)]
            extensions[version] += _extensions(version, hidden, durations, briers)
    return MLPValidation(runs, extensions)


def _with_synthetic_mlp(expected):
    e = copy.deepcopy(expected)
    e["mlp"] = copy.deepcopy(SYNTHETIC_MLP)
    return e


def _s14(expected, change=None, error=None, predictions=None):
    """Esegue S14 su una `Pipeline` finta: `mlp` ha i valori attesi sintetici (o solleva `error`) e `change`
    altera solo la copia dei valori attesi data alla fase, che deve quindi fallire."""
    base = _with_synthetic_mlp(expected)

    class Fake(Pipeline):
        @property
        def mlp(self):
            if error is not None:
                raise error
            return fake_mlp(base)

        @property
        def outcomes(self):
            return fake_outcomes()

    e = copy.deepcopy(base)
    if change:
        change(e)
    return default_stages(Fake("non-usato"), e, mlp_predictions=predictions)[14]()


def test_s14_passes_with_the_expected_values(expected, tmp_path):
    predictions = tmp_path / "m.parquet"
    stage = _s14(expected, predictions=predictions)
    assert stage.id == "S14" and stage.ok, stage.drilldown()
    assert stage.name == "MLP: addestramenti, durate e prolungamenti, Brier trimestrali, scelta di neuroni ed epoche"
    assert stage.report.startswith("## Rete neurale multistrato\n")
    assert "| versione | neuroni | epoche |" in stage.report
    assert predictions.exists()


def test_s14_detail_names_the_differing_brier(expected, tmp_path):
    predictions = tmp_path / "m.parquet"
    stage = _s14(expected, lambda e: e["mlp"]["brier"]["base"]["8"].__setitem__(0, 0.5), predictions=predictions)
    assert not stage.ok
    assert re.search(
        r"Brier base 8 neuroni, 10 epoche: osservato 0\.\d+, atteso 0\.5 \(differenza \+0\.\d+\)", stage.drilldown()
    )
    assert not predictions.exists()  # parquet solo se la fase è OK


def test_s14_detail_names_the_differing_durations(expected):
    stage = _s14(expected, lambda e: e["mlp"]["epochs"]["trend"]["8"].append(100))
    assert not stage.ok
    assert "durate trend 8 neuroni: osservato [10, 25, 50], atteso [10, 25, 50, 100]" in stage.drilldown()


def test_s14_detail_names_the_differing_selection(expected):
    stage = _s14(expected, lambda e: e["mlp"]["selected"].update(trend=[8, 50]))
    assert not stage.ok
    assert "configurazione scelta trend: osservato [16, 200], atteso [8, 50]" in stage.drilldown()


def test_s14_detail_names_the_differing_training_count(expected):
    stage = _s14(expected, lambda e: e["training_trend"]["counts"][1].__setitem__(2, 13601))
    assert not stage.ok
    assert "addestramento trend, confine 2: EXPIRY: osservato 13600, atteso 13601 (differenza -1)" in stage.drilldown()


def test_s14_without_expected_values_still_shows_the_table(expected):
    stage = _s14(expected, lambda e: e.pop("mlp"))
    assert not stage.ok
    assert "| versione | neuroni | epoche |" in stage.drilldown()  # i valori osservati restano leggibili


def test_failing_s14_does_not_write_predictions_and_keeps_the_previous_file(expected, tmp_path):
    predictions = tmp_path / "m.parquet"
    predictions.write_bytes(b"precedente")
    stage = _s14(expected, error=RuntimeError("parametri non finiti"), predictions=predictions)
    assert not stage.ok
    assert predictions.read_bytes() == b"precedente"


@pytest.mark.parametrize(
    "error",
    [
        ValueError("trend, confine 2024-08-01: classi assenti [1]"),
        RuntimeError("numpy: installata 9.9, registrata 2.5.5"),
    ],
)
def test_s14_turns_errors_into_a_failed_stage(expected, error):
    stage = _s14(expected, error=error)
    assert stage.id == "S14" and not stage.ok
    assert type(error).__name__ in stage.observed and str(error) in stage.observed
    assert str(error) in stage.drilldown()  # il dettaglio resta leggibile dopo l'errore


# ---- mlp_problems ------------------------------------------------------------------------------


def _mlp_one_combination(durations, extended, counts=(5, 3, 2), signals=4):
    """Una combinazione base a 8 neuroni con un trimestre; `extended` decide il prolungamento a 50 epoche."""
    q = _mlp_quarter("base", QUARTER_STARTS_UTC[0], list(counts), signals, durations)
    runs = [MLPRun("base", 8, e, [q], [0.5], 0.5) for e in durations]
    extension = Extension("base", 8, 50, 0.6, 0.59, 0.01, extended)
    return MLPValidation({"base": runs}, {"base": [extension]}), {"brier": {"signals": signals}}


def test_mlp_problems_is_empty_for_consistent_runs(expected):
    e = _with_synthetic_mlp(expected)
    assert mlp_problems(fake_mlp(e), e) == []
    validation, small = _mlp_one_combination([10, 25, 50, 100], True)
    assert mlp_problems(validation, small) == []


def test_mlp_problems_counts_signals():
    validation, _ = _mlp_one_combination([10, 25, 50], False)
    assert any("4 segnali invece di 10" in p for p in mlp_problems(validation, {"brier": {"signals": 10}}))


def test_mlp_problems_names_a_zero_class():
    validation, small = _mlp_one_combination([10, 25, 50], False, counts=(5, 0, 2))
    problems = mlp_problems(validation, small)
    assert len(problems) == 1  # il trimestre condiviso dalle durate si controlla una volta
    assert "classe a zero" in problems[0] and "base, 8 neuroni" in problems[0] and "2024-08-01" in problems[0]


def test_mlp_problems_names_non_finite_probabilities():
    validation, small = _mlp_one_combination([10, 25, 50], False)
    validation.runs["base"][0].quarters[0].probabilities[25][1, 1] = np.nan
    assert any("25 epoche" in p and "probabilità non finite" in p for p in mlp_problems(validation, small))


def test_mlp_problems_names_probabilities_not_summing_to_one():
    validation, small = _mlp_one_combination([10, 25, 50], False)
    validation.runs["base"][0].quarters[0].probabilities[50][2] = [0.5, 0.5, 0.5]
    assert any("50 epoche" in p and "non sommano a 1" in p for p in mlp_problems(validation, small))


def test_mlp_problems_names_different_signals_between_runs():
    a = _mlp_quarter("base", QUARTER_STARTS_UTC[0], [5, 3, 2], 4, [10])
    b = _mlp_quarter("base", QUARTER_STARTS_UTC[0], [5, 3, 2], 4, [10])
    b.signal_ms[0] += 1
    validation = MLPValidation(
        {"base": [MLPRun("base", 8, 10, [a], [0.5], 0.5), MLPRun("base", 16, 10, [b], [0.5], 0.5)]}, {"base": []}
    )
    assert any(
        "base, 16 neuroni, 10 epoche: segnali diversi" in p for p in mlp_problems(validation, {"brier": {"signals": 4}})
    )


def test_mlp_problems_names_an_unauthorized_duration():
    validation, small = _mlp_one_combination([10, 25, 50, 100], False)  # 100 senza prolungamento autorizzato a 50
    assert any(
        "base, 8 neuroni" in p and "100 epoche" in p and "non autorizzat" in p for p in mlp_problems(validation, small)
    )


def test_mlp_problems_names_a_missing_authorized_duration():
    validation, small = _mlp_one_combination([10, 25, 50], True)  # prolungamento a 100 autorizzato ma non valutato
    assert any(
        "base, 8 neuroni" in p and "100 epoche" in p and "non valutat" in p for p in mlp_problems(validation, small)
    )


# ---- trade_problems e S15 (issue #7) ----------------------------------------------------------
# Vite sintetiche: percorsi di tests/test_trade.py, un segnale a T.


def _lives(path):
    """Vite long e short del segnale T sul percorso, con i suoi esiti."""
    lives = {d: [trade_life(path, T, MID2, D, d, NO_ROLLOVER)] for d in Direction}
    return lives, compute_outcomes_at(path, np.array([T]), np.array([MID2]), np.array([D]))


@pytest.mark.parametrize(
    "path",
    [touch_path, expiry_path, first_quote_on_threshold_path, prudential_entry_and_exit_path, gap_then_touch_path],
)
def test_trade_problems_is_empty_for_consistent_lives(path):
    lives, outcomes = _lives(path())
    assert trade_problems(lives, outcomes) == []


def test_trade_problems_names_swapped_bid_ask():
    lives, outcomes = _lives(touch_path())
    short = lives[Direction.SHORT][0]  # ingresso al bid 108_000, uscita all'ask 108_102
    swapped = dataclasses.replace(short, entry=dataclasses.replace(short.entry, price=108_002), gross_pips=-10.0)
    problems = trade_problems({**lives, Direction.SHORT: [swapped]}, outcomes)
    assert problems == [f"{fmt(T)}: ingresso long 108002 + ingresso short 108002 diverso dal mid 216002 del tick"]
    altered = dataclasses.replace(short, gross_pips=short.gross_pips + 0.1)  # solo il lordo short è alterato
    problems = trade_problems({**lives, Direction.SHORT: [altered]}, outcomes)
    assert len(problems) == 1 and fmt(T) in problems[0] and "lordo long + lordo short" in problems[0]


def test_trade_problems_names_an_exit_different_from_the_outcome():
    lives, outcomes = _lives(touch_path())
    wrong = dataclasses.replace(lives[Direction.LONG][0], outcome=Outcome.LOWER)
    problems = trade_problems({**lives, Direction.LONG: [wrong]}, outcomes)
    assert problems == [f"{fmt(T)} long: esito del trade LOWER, esito del segnale UPPER"]


def test_trade_problems_names_an_expired_entry_without_touch_on_first_quote():
    lives, outcomes = _lives(touch_path())
    long_ = lives[Direction.LONG][0]
    expired = dataclasses.replace(long_, entry=dataclasses.replace(long_.entry, status=EntryStatus.EXPIRED))
    problems = trade_problems({**lives, Direction.LONG: [expired]}, outcomes)
    assert f"{fmt(T)} long: ingresso EXPIRED con tocco alla prima quotazione False" in problems


def test_trade_problems_ignores_the_first_quote_touch_of_an_indeterminate_outcome():
    # valori sintetici: prima quotazione sulla soglia (ingresso scaduto) dopo una lacuna di 20 minuti,
    # esito indeterminato
    lives, outcomes = _lives(gap_before_first_quote_on_threshold_path())
    assert (
        lives[Direction.LONG][0].entry.status,
        Outcome(int(outcomes.outcome[0])),
        bool(outcomes.touch_on_first_quote[0]),
    ) == (EntryStatus.EXPIRED, Outcome.INDETERMINATE, False)
    assert trade_problems(lives, outcomes) == []


@pytest.mark.archive
def test_s15_passes_with_the_expected_values(archive_pipeline, expected):
    stage = default_stages(archive_pipeline, expected)[15]()
    assert stage.id == "S15" and stage.ok, stage.drilldown()
    assert stage.name == "Vita del trade a un lotto: media a scadenza, ingressi, uscite, pip netti"
    assert stage.report.startswith("## Vita del trade a un lotto\n")


@pytest.mark.archive
def test_s15_detail_names_the_differing_count(archive_pipeline, expected):
    n = expected["trade"]["forced"]["long"]["entered"]
    d = forced_detail(
        archive_pipeline, expected, "S15", lambda e: e["trade"]["forced"]["long"].update(entered=n + 1)
    ).drilldown()
    assert d.startswith(f"entered long: osservato {n}, atteso {n + 1} (differenza -1)")


@pytest.mark.archive
def test_s15_without_expected_values_still_shows_the_table(archive_pipeline, expected):
    stage = forced_detail(archive_pipeline, expected, "S15", lambda e: e.pop("trade"))
    d = stage.drilldown()
    assert "| versione | confine | media (pip) |" in d and "| direzione | ingressi |" in d
    assert "valori attesi della vita del trade assenti" in d


# ---- account_problems, account_counts e S16 (issue #8) ----------------------------------------
# Valori sintetici: percorsi di tests/trade_paths.py, un segnale a T, specifiche di config/volume_specs.csv.
# Con D = 10 e la prima quotazione INSIDE il conto entra con 0,10 lotti in entrambe le direzioni (perdita stimata
# 10,0658758 € long, 9,8632007 € short); con D = 40 nessun volume è in fascia (rischio).

SPECS = load_volume_specs()


def _account(path, distance=D):
    """Vite long e short del segnale T e decisioni del conto con saldo 1.000 €, come in `Pipeline.account_forced`."""
    lives = {d: [trade_life(path, T, MID2, distance, d, NO_ROLLOVER)] for d in Direction}
    forced = {}
    for d, direction_lives in lives.items():
        decision, trade = account_decision(path, direction_lives[0], MID2, distance, SPECS, 1000.0)
        forced[d] = (np.array([decision], dtype=np.int8), [] if trade is None else [trade])
    return lives, forced


def test_account_problems_is_empty_for_consistent_trades():
    lives, forced = _account(touch_path())
    assert [len(forced[d][1]) for d in Direction] == [1, 1]
    assert account_problems(lives, forced, SPECS) == []


def test_account_problems_names_a_loss_outside_the_band():
    lives, forced = _account(touch_path())
    decisions, (trade,) = forced[Direction.LONG]
    outside = dataclasses.replace(trade, estimated_loss_eur=11.5)
    problems = account_problems(lives, {**forced, Direction.LONG: (decisions, [outside])}, SPECS)
    assert problems == [f"{fmt(T)} long: perdita stimata 11.5000 € fuori dalla fascia da 9 a 11 €"]


def test_account_problems_names_an_account_only_entry():
    lives, forced = _account(touch_path())
    long_ = lives[Direction.LONG][0]
    expired = dataclasses.replace(long_, entry=dataclasses.replace(long_.entry, status=EntryStatus.EXPIRED))
    problems = account_problems({**lives, Direction.LONG: [expired]}, forced, SPECS)
    assert problems == [f"{fmt(T)} long: il conto entra e il lotto fisso no (EXPIRED)"]


def test_account_problems_names_a_volume_off_the_grid_and_an_excess_margin():
    lives, forced = _account(touch_path())
    decisions, (trade,) = forced[Direction.SHORT]
    off_grid = dataclasses.replace(trade, volume_c=0, margin_eur=1000.01)
    problems = account_problems(lives, {**forced, Direction.SHORT: (decisions, [off_grid])}, SPECS)
    assert problems == [
        f"{fmt(T)} short: volume di 0 centesimi di lotto fuori dalla griglia delle specifiche",
        f"{fmt(T)} short: margine 1000.01 € oltre il saldo di 1.000 €",
    ]


def test_account_problems_names_a_trade_on_a_different_exit():
    lives, forced = _account(touch_path())
    decisions, (trade,) = forced[Direction.LONG]
    moved = dataclasses.replace(trade, life=dataclasses.replace(trade.life, exit_price=trade.life.exit_price + 1))
    problems = account_problems(lives, {**forced, Direction.LONG: (decisions, [moved])}, SPECS)
    assert problems == [f"{fmt(T)} long: abbinamento trade/vita diverso dalla vita a un lotto"]


def test_account_counts_of_a_common_entry():
    lives, forced = _account(touch_path())
    counts = account_counts(*forced[Direction.LONG], lives[Direction.LONG])
    assert {k: counts[k] for k in ("one_lot_entered", "account_entered", "both", "one_lot_only", "account_only")} == {
        "one_lot_entered": 1,
        "account_entered": 1,
        "both": 1,
        "one_lot_only": 0,
        "account_only": 0,
    }
    assert (counts["volume_min_c"], counts["volume_median_c"], counts["volume_max_c"]) == (10, 10, 10)
    assert (counts["loss_min_eur"], counts["loss_max_eur"]) == (10.0659, 10.0659)
    assert (counts["known"], counts["unknown"], counts["losses_over_limit"]) == (1, 0, 0)
    assert counts["mean_net_eur"] == 8.5456


def test_account_counts_of_a_risk_skip():
    # D = 40: la perdita stimata long salta da 7,59 € (0,02 lotti) a 11,40 € (0,03 lotti), nessun volume in fascia
    lives, forced = _account(touch_path(), distance=40.0)
    assert forced[Direction.LONG][0].tolist() == [Decision.RISK]
    counts = account_counts(*forced[Direction.LONG], lives[Direction.LONG])
    assert counts == {
        "one_lot_entered": 1,
        "account_entered": 0,
        "both": 0,
        "one_lot_only": 1,
        "account_only": 0,
        "volume_unverifiable": 0,
        "risk": 1,
        "margin_insufficient": 0,
        "order_dependent": 0,
        "volume_min_c": None,
        "volume_median_c": None,
        "volume_max_c": None,
        "loss_min_eur": None,
        "loss_max_eur": None,
        "known": 0,
        "unknown": 0,
        "losses_over_limit": 0,
        "mean_net_eur": None,
    }


@pytest.mark.archive
def test_s16_passes_with_the_expected_values(archive_pipeline, expected):
    stage = default_stages(archive_pipeline, expected)[16]()
    assert stage.id == "S16" and stage.ok, stage.drilldown()
    assert stage.name == "Conto da 1.000 € e lotto fisso: volumi, motivi, ingressi comuni"
    assert stage.report.startswith("## Conto da 1.000 € e lotto fisso\n")


@pytest.mark.archive
def test_s16_detail_names_the_differing_count(archive_pipeline, expected):
    n = expected["account"]["long"]["risk"]
    d = forced_detail(archive_pipeline, expected, "S16", lambda e: e["account"]["long"].update(risk=n + 1)).drilldown()
    assert d.startswith(f"risk long: osservato {n}, atteso {n + 1} (differenza -1)")


@pytest.mark.archive
def test_s16_without_expected_values_still_shows_the_table(archive_pipeline, expected):
    stage = forced_detail(archive_pipeline, expected, "S16", lambda e: e.pop("account"))
    d = stage.drilldown()
    assert "| direzione | ingressi lotto fisso | ingressi conto |" in d
    assert "valori attesi del conto assenti" in d


# ---- S17: scelta della versione per famiglia, con una Pipeline finta ----------------------------

# valori attesi sintetici: i test di S17 non dipendono dai valori reali di `expected_issue2.json`. I blocchi sono
# quelli dei confini reali (14, 7 e 4 per trimestre); il resto è inventato, coerente con le regole di scelta
# (trend solo con il limite inferiore sopra zero) e con una sola durata in gioco.
SYNTHETIC_TREND = {
    "blocks": {"1": [14, 14, 14, 14], "2": [7, 7, 7, 7], "4": [4, 4, 4, 4]},
    "checks": [[1, 0.31, 0.4, 9990, "indipendente", []]],
    "durations": [1],
    "persists_at_max": False,
    "intervals": {
        "logistic": [[1, 0.00043, -0.00021, 0.00108, 0]],
        "boosting": [[1, 0.00285, 0.00157, 0.00412, 0]],
        "mlp": [[1, 0.00437, 0.00238, 0.00631, 3]],
    },
    "chosen": {"logistic": "base", "boosting": "trend", "mlp": "trend"},
    "notes": {"logistic": [False, False], "boosting": [False, False], "mlp": [False, False]},
}


def fake_trend_choice(expected):
    """`TrendChoice` costruita da `expected["trend_choice"]`; "nan" diventa un numero non definito."""
    tc = expected["trend_choice"]
    checks = tuple(
        DependenceCheck(weeks, float(maximum), tuple(undefined), shuffles, float(threshold), CheckOutcome(outcome))
        for weeks, maximum, threshold, shuffles, outcome, undefined in tc["checks"]
    )
    candidates = {}
    for family in FAMILIES:
        version = tc["chosen"][family]
        intervals = tuple(
            BlockInterval(weeks, float(mean), float(lower), float(upper), undefined)
            for weeks, mean, lower, upper, undefined in tc["intervals"][family]
        )
        features = TREND_COLUMNS if version == "trend" else BASE_COLUMNS
        dependent, incomplete = tc["notes"][family]
        candidates[family] = Candidate(
            family, version, features, {}, MODEL_LIBRARIES[family], intervals, dependent, incomplete
        )
    return TrendChoice(DurationChoice(checks, tuple(tc["durations"]), tc["persists_at_max"]), candidates)


def _fake_trend(monkeypatch, expected):
    """Pipeline con la scelta del trend costruita dai valori attesi e senza anomalie."""
    monkeypatch.setattr(Pipeline, "trend_choice", property(lambda self: fake_trend_choice(expected)))
    monkeypatch.setattr(Pipeline, "trend_problems", property(lambda self: []))


def _fake_replay(monkeypatch):
    """S18 finta e verde: la riproduzione chiede i modelli reali (minuti) e resta a `forex-issue2 reconcile`."""
    stage = Stage(
        "S18",
        "Riproduzione al segnale: decisione e ingresso",
        "-",
        "-",
        True,
        lambda: "",
        "## Riproduzione al segnale\n",
    )
    monkeypatch.setattr(reconcile_cli, "replay_stages", lambda p, e: [lambda: stage])


def _fake_economic(monkeypatch):
    """S19 e S20 finte e verdi: le sei simulazioni chiedono le run reali (minuti) e restano a `reconcile`."""
    fakes = [
        Stage(stage_id, title, "-", "-", True, lambda: "", f"## {title}\n")
        for stage_id, title in (("S19", "Sei simulazioni di validazione"), ("S20", "Durata dei blocchi dei pip netti"))
    ]
    monkeypatch.setattr(reconcile_cli, "economic_stages", lambda p, e: [lambda s=s: s for s in fakes])


def _fake_predictive(monkeypatch):
    """S21 e S22 finte e verdi: il test predittivo addestra sei modelli (minuti) e resta a `reconcile`."""
    fakes = [
        Stage(stage_id, title, "-", "-", True, lambda: "", f"## {title}\n")
        for stage_id, title in (("S21", "Segnali del test predittivo"), ("S22", "Classifica del test predittivo"))
    ]
    monkeypatch.setattr(reconcile_cli, "predictive_stages", lambda p, e: [lambda s=s: s for s in fakes])


def _fake_economic_test(monkeypatch):
    """S23-S26 finte e verdi: il test economico addestra tre modelli (minuti) e resta a `reconcile`."""
    titles = (
        ("S23", "Modelli e segnali del test economico"),
        ("S24", "Sei simulazioni del test economico"),
        ("S25", "Drawdown e tempo di recupero"),
        ("S26", "Criteri economici dei primi classificati"),
    )
    fakes = [Stage(stage_id, title, "-", "-", True, lambda: "", f"## {title}\n") for stage_id, title in titles]
    monkeypatch.setattr(reconcile_cli, "economic_test_stages", lambda p, e: [lambda s=s: s for s in fakes])


def _fake_period_replay(monkeypatch):
    """S27 e S28 finte e verdi: la riproduzione sui due periodi addestra i modelli (minuti) e resta a `reconcile`."""
    titles = (
        ("S27", "Riproduzione al segnale sul test predittivo"),
        ("S28", "Riproduzione al segnale sul test economico"),
    )
    fakes = [Stage(stage_id, title, "-", "-", True, lambda: "", f"## {title}\n") for stage_id, title in titles]
    monkeypatch.setattr(reconcile_cli, "period_replay_stages", lambda p, e: [lambda s=s: s for s in fakes])


def _fake_experiment(monkeypatch):
    """S29-S32 finte e verdi: l'esempio del 5 agosto rilegge le istantanee dell'MLP (minuti) e resta a `reconcile`."""
    titles = (
        ("S29", "Totali di validazione e confine stretto"),
        ("S30", "Esempio del 5 agosto"),
        ("S31", "Salti, sconosciuti e primi tocchi nelle dodici simulazioni"),
        ("S32", "Resoconto del primo esperimento"),
    )
    fakes = [Stage(stage_id, title, "-", "-", True, lambda: "", f"## {title}\n") for stage_id, title in titles]
    monkeypatch.setattr(reconcile_cli, "experiment_stages", lambda p, e: [lambda s=s: s for s in fakes])


# Gruppi di `default_stages` che i test lenti con addestramenti finti eseguono davvero, con boosting, MLP e
# scelta del trend finti.
REAL_STAGE_GROUPS = frozenset(
    {"data_stages", "signal_stages", "reference_stages", "model_stages", "trade_stages", "version_stages"}
)
# Gruppi che chiedono addestramenti reali (minuti): nei test lenti diventano fasi finte e verdi.
FAKE_STAGE_GROUPS = {
    "replay_stages": _fake_replay,
    "economic_stages": _fake_economic,
    "predictive_stages": _fake_predictive,
    "economic_test_stages": _fake_economic_test,
    "period_replay_stages": _fake_period_replay,
    "experiment_stages": _fake_experiment,
}


def _fake_trainings(monkeypatch, expected):
    """`Pipeline` con boosting, MLP e scelta del trend finti e i gruppi lenti sostituiti da fasi finte e verdi."""
    monkeypatch.setattr(Pipeline, "boosting", property(lambda self: fake_boosting(expected)))
    monkeypatch.setattr(Pipeline, "mlp", property(lambda self: fake_mlp(expected)))
    _fake_trend(monkeypatch, expected)
    for fake in FAKE_STAGE_GROUPS.values():
        fake(monkeypatch)


def test_every_stage_group_runs_for_real_or_is_faked():
    # un gruppo nuovo in `default_stages` va messo in uno dei due insiemi: se manca, i test lenti con
    # addestramenti finti lo addestrano davvero e falliscono solo alla verifica di chiusura
    groups = {name for name in default_stages.__code__.co_names if name.endswith("_stages")}
    assert groups == REAL_STAGE_GROUPS | FAKE_STAGE_GROUPS.keys()


def _with_synthetic_trend(expected):
    e = copy.deepcopy(expected)
    e["trend_choice"] = copy.deepcopy(SYNTHETIC_TREND)
    return e


def _s17(expected, change=None, error=None, problems=(), shown=None):
    """Esegue S17 su una `Pipeline` finta: la scelta osservata ha i valori sintetici (alterati da `shown`) o
    `trend_choice` solleva `error`; `change` altera solo la copia dei valori attesi data alla fase."""
    base = _with_synthetic_trend(expected)
    observed = copy.deepcopy(base)
    if shown:
        shown(observed)

    class Fake(Pipeline):
        @property
        def trend_choice(self):
            if error is not None:
                raise error
            return fake_trend_choice(observed)

        @property
        def trend_problems(self):
            return list(problems)

    e = copy.deepcopy(base)
    if change:
        change(e)
    return default_stages(Fake("non-usato"), e)[17]()


def test_s17_passes_with_the_expected_values(expected):
    stage = _s17(expected)
    assert stage.id == "S17" and stage.ok, stage.drilldown()
    assert stage.name == "Scelta della versione per famiglia: confronti appaiati, durata dei blocchi, intervalli"
    assert stage.report.startswith("## Scelta della versione per famiglia\n")
    assert "| Famiglia | Versione | Feature |" in stage.report
    assert "| Settimane | Massimo osservato | Soglia |" in stage.report


def test_s17_detail_names_the_differing_interval(expected):
    stage = _s17(expected, lambda e: e["trend_choice"]["intervals"]["boosting"][0].__setitem__(2, 0.5))
    assert not stage.ok
    assert (
        "intervallo boosting 1 settimana: osservato [1, 0.00285, 0.00157, 0.00412, 0], "
        "atteso [1, 0.00285, 0.5, 0.00412, 0]"
    ) in stage.drilldown()
    assert "intervallo logistic" not in stage.drilldown()  # solo l'intervallo diverso


def test_s17_detail_names_the_differing_check(expected):
    stage = _s17(expected, lambda e: e["trend_choice"]["checks"][0].__setitem__(2, 0.5))
    assert not stage.ok
    assert "verifica 1: soglia: osservato 0.4, atteso 0.5 (differenza -0.1)" in stage.drilldown()


def test_s17_detail_names_a_missing_check(expected):
    stage = _s17(expected, lambda e: e["trend_choice"]["checks"].append([2, 0.2, 0.3, 9980, "indipendente"]))
    assert not stage.ok
    assert "verifica 2: settimane: osservato None, atteso 2" in stage.drilldown()


def test_s17_detail_names_the_differing_blocks_durations_and_choice(expected):
    def change(e):
        e["trend_choice"]["blocks"]["2"][3] = 8
        e["trend_choice"]["durations"] = [1, 2]
        e["trend_choice"]["chosen"]["logistic"] = "x"

    detail = _s17(expected, change).drilldown()
    assert "blocchi per trimestre a 2 settimane: osservato [7, 7, 7, 7], atteso [7, 7, 7, 8]" in detail
    assert "durate dei blocchi in gioco: osservato [1], atteso [1, 2]" in detail
    assert "scelta logistic: osservato base, atteso x" in detail


def test_s17_detail_names_the_differing_undefined_series(expected):
    stage = _s17(expected, shown=lambda e: e["trend_choice"]["checks"][0].__setitem__(5, ["logistic base − trend"]))
    assert not stage.ok
    assert "verifica 1: serie indefinite: osservato ['logistic base − trend'], atteso []" in stage.drilldown()


def test_s17_detail_names_the_differing_persistence(expected):
    stage = _s17(expected, shown=lambda e: e["trend_choice"].update(persists_at_max=True))
    assert not stage.ok
    assert "dipendenza persistente a 4 settimane: osservato True, atteso False" in stage.drilldown()


@pytest.mark.parametrize("flag", [0, 1])
def test_s17_detail_names_the_differing_notes(expected, flag):
    def show(e):
        e["trend_choice"]["notes"]["boosting"][flag] = True

    stage = _s17(expected, shown=show)
    assert not stage.ok
    assert (
        "note boosting (dipende dalla durata, confronto incompleto): osservato "
        + ("[True, False]" if flag == 0 else "[False, True]")
        + ", atteso [False, False]"
    ) in stage.drilldown()
    assert "note logistic" not in stage.drilldown()


def test_s17_reports_a_short_expected_check_row_as_a_difference(expected):
    stage = _s17(expected, lambda e: e["trend_choice"]["checks"].__setitem__(0, [1, 0.31]))
    assert not stage.ok
    detail = stage.drilldown()
    assert "verifica 1: soglia: osservato 0.4, atteso None" in detail
    assert "verifica 1: serie indefinite: osservato [], atteso None" in detail
    assert "verifica 1: settimane" not in detail  # i campi presenti restano allineati alle loro etichette


def test_s17_reports_a_long_expected_check_row_as_a_difference(expected):
    stage = _s17(expected, lambda e: e["trend_choice"]["checks"][0].append("in più"))
    assert not stage.ok
    assert "verifica 1: campo 7: osservato None, atteso in più" in stage.drilldown()


def test_s17_reports_a_malformed_expected_interval_row_as_a_difference(expected):
    stage = _s17(expected, lambda e: e["trend_choice"]["intervals"].update(mlp=[[], [2, 0.1, 0.05, 0.2, 0]]))
    assert not stage.ok
    detail = stage.drilldown()
    assert "intervallo mlp 1 settimana: osservato [1, 0.00437, 0.00238, 0.00631, 3], atteso []" in detail
    assert "intervallo mlp 2 settimane: osservato None, atteso [2, 0.1, 0.05, 0.2, 0]" in detail


def test_s17_names_an_interval_missing_from_the_observed_choice(expected):
    stage = _s17(expected, lambda e: e["trend_choice"]["intervals"]["mlp"].append([2, 0.1, 0.05, 0.2, 0]))
    assert not stage.ok
    assert "intervallo mlp 2 settimane: osservato None, atteso [2, 0.1, 0.05, 0.2, 0]" in stage.drilldown()


def test_s17_compares_the_rounded_values(expected):
    # sintetico: 0,3100004 si arrotonda a 0,31 e coincide con l'atteso a 5 decimali
    stage = _s17(expected, shown=lambda e: e["trend_choice"]["checks"][0].__setitem__(1, 0.3100004))
    assert stage.ok, stage.drilldown()


def test_s17_accepts_a_value_that_is_not_defined(expected):
    # sintetico: nessuna estrazione definita per il MLP, limiti non definiti; nei valori attesi si scrive "nan"
    def undefine(e):
        e["trend_choice"]["intervals"]["mlp"][0][2:4] = ["nan", "nan"]
        e["trend_choice"]["chosen"]["mlp"] = "base"

    stage = _s17(expected, undefine, shown=undefine)
    assert stage.ok, stage.drilldown()


def test_s17_without_expected_key_fails_but_prints_the_table(expected):
    stage = _s17(expected, lambda e: e.pop("trend_choice"))
    assert not stage.ok
    assert "| Famiglia | Versione | Feature |" in stage.drilldown()  # i valori osservati restano leggibili
    assert "valori attesi della scelta del trend assenti" in stage.drilldown()


def test_s17_shows_the_problems_and_fails(expected):
    stage = _s17(expected, problems=["logistic trend: media diversa"])
    assert not stage.ok
    assert "logistic trend: media diversa" in stage.drilldown()
    assert "anomalie 1" in stage.observed


@pytest.mark.parametrize(
    "error",
    [
        ValueError("logistic trend: segnali diversi da logistic base nel trimestre 2"),
        RuntimeError("numpy: installata 9.9, registrata 2.5.5"),
    ],
)
def test_s17_turns_errors_into_a_failed_stage(expected, error):
    stage = _s17(expected, error=error)
    assert stage.id == "S17" and not stage.ok
    assert type(error).__name__ in stage.observed and str(error) in stage.observed
    assert str(error) in stage.drilldown()  # il dettaglio resta leggibile dopo l'errore


# ---- trend_choice_problems -----------------------------------------------------------------------


def _problem_inputs():
    """Due segnali in un trimestre, uguali per le tre famiglie (sintetico): Brier 0,4 e 0,6 con la versione base,
    0,3 e 0,5 con il trend, riferimento 0,5 e 0,7. Le run hanno il Brier medio coerente con le serie."""
    signal_ms = np.array([1100, 1200], dtype=np.int64)
    labels = np.zeros(2, dtype=np.int64)
    series = {"base": np.array([0.4, 0.6]), "trend": np.array([0.3, 0.5])}
    scores = PairedScores(
        signal_ms,
        np.zeros(2, dtype=np.int64),
        np.array([0.5, 0.7]),
        {f: FamilyScores(f, {}, series, {v: float(s.mean()) for v, s in series.items()}) for f in FAMILIES},
    )
    uniform = np.full((2, 3), 1 / 3)
    logistic = {
        v: [
            LogisticRun(
                v, 0.1, [QuarterFit(1000, None, None, None, signal_ms, uniform, labels, 0.0, None)], series[v].mean()
            )
        ]
        for v in VERSIONS
    }
    boosting = {
        v: [
            BoostingRun(
                v,
                2,
                50,
                [BoostingQuarter(1000, None, None, None, signal_ms, labels, {50: uniform}, None)],
                [0.0],
                series[v].mean(),
            )
        ]
        for v in VERSIONS
    }
    mlp = MLPValidation(
        {
            v: [
                MLPRun(
                    v,
                    8,
                    25,
                    [MLPQuarter(1000, None, None, None, np.empty((0, 0)), signal_ms, labels, {25: uniform}, v)],
                    [0.0],
                    series[v].mean(),
                )
            ]
            for v in VERSIONS
        },
        {"base": [], "trend": []},
    )
    return scores, logistic, boosting, mlp


def _with_family_mean(scores, family, version, shift):
    """Copia dei punteggi con il Brier medio di una versione spostato di `shift`."""
    f = scores.families[family]
    shifted = dataclasses.replace(f, mean={**f.mean, version: f.mean[version] + shift})
    return dataclasses.replace(scores, families={**scores.families, family: shifted})


def test_trend_choice_problems_is_empty_for_consistent_runs():
    assert trend_choice_problems(*_problem_inputs()) == []


def test_trend_choice_problems_names_a_mean_mismatch():
    scores, logistic, boosting, mlp = _problem_inputs()
    scores = _with_family_mean(scores, "boosting", "trend", 1e-9)
    problems = trend_choice_problems(scores, logistic, boosting, mlp)
    assert len(problems) == 1
    assert "boosting trend" in problems[0] and "media del Brier meno il riferimento" in problems[0]


def test_trend_choice_problems_accepts_a_gap_below_the_tolerance():
    scores, logistic, boosting, mlp = _problem_inputs()
    scores = _with_family_mean(scores, "mlp", "base", 1e-13)
    assert trend_choice_problems(scores, logistic, boosting, mlp) == []


def test_trend_choice_problems_names_different_signals_in_any_run():
    scores, logistic, boosting, mlp = _problem_inputs()
    other = LogisticRun(  # una C non selezionata, con un segnale spostato
        "base", 1.0, [dataclasses.replace(logistic["base"][0].quarters[0], signal_ms=np.array([1100, 1201]))], 0.9
    )
    logistic["base"].append(other)
    problems = trend_choice_problems(scores, logistic, boosting, mlp)
    assert len(problems) == 1
    assert "logistic base, C=1" in problems[0] and "segnali diversi da quelli di validazione" in problems[0]


# ---- varianti della scelta del trend ----------------------------------------------------------------


def test_trend_variants_report_the_choice_of_each_variant_and_mark_the_changes(monkeypatch):
    adopted = _with_synthetic_trend({})
    flipped_mlp = copy.deepcopy(adopted)
    flipped_mlp["trend_choice"]["chosen"]["mlp"] = "base"
    flipped_boosting = copy.deepcopy(adopted)
    flipped_boosting["trend_choice"]["chosen"]["boosting"] = "base"
    flipped_boosting["trend_choice"]["durations"] = [2]  # sintetico: la variante cambia anche la durata
    calls = []

    def fake_trend(scores, **kwargs):
        calls.append((scores, kwargs))
        return fake_trend_choice(flipped_mlp if kwargs == {"quarter_mean": True} else flipped_boosting)

    monkeypatch.setattr(version_choice, "trend_choice", fake_trend)

    class Fake(Pipeline):
        @property
        def paired_scores(self):
            return "punteggi"

        @property
        def trend_choice(self):
            return fake_trend_choice(adopted)

    # i limiti inferiori sono quelli sintetici di SYNTHETIC_TREND, a 5 decimali, accanto alla scelta
    lower = {"logistic": "-0.00021", "boosting": "0.00157", "mlp": "0.00238"}

    def picks(**versions):
        return ", ".join(f"{f} {v} (limite inferiore {lower[f]})" for f, v in versions.items())

    assert trend_variants(Fake("non-usato")).split("\n") == [
        "Varianti per la scelta del trend (S17), solo da riportare: la regola adottata resta quella dell'ADR 0009",
        f"  adottata: {picks(logistic='base', boosting='trend', mlp='trend')}; durate 1",
        f"  D3 media del trimestre nei contributi: {picks(logistic='base', boosting='trend', mlp='base')}; durate 1"
        "  <- cambia: mlp",
        f"  D7 ricampionamento per trimestre: {picks(logistic='base', boosting='base', mlp='trend')}; durate 2"
        "  <- cambia: boosting, durate",
    ]
    assert calls == [("punteggi", {"quarter_mean": True}), ("punteggi", {"stratified": True})]


def test_trend_variants_say_when_nothing_changes(monkeypatch):
    adopted = _with_synthetic_trend({})
    monkeypatch.setattr(version_choice, "trend_choice", lambda scores, **kwargs: fake_trend_choice(adopted))

    class Fake(Pipeline):
        @property
        def paired_scores(self):
            return None

        @property
        def trend_choice(self):
            return fake_trend_choice(adopted)

    lines = trend_variants(Fake("non-usato")).split("\n")
    assert lines[2].endswith("  <- nessun cambio") and lines[3].endswith("  <- nessun cambio")


# ---- S18: riproduzione al segnale (issue #10) ----------------------------------------------------
# Valori sintetici condivisi con le fasi S27 e S28: `tests/synthetic_replay.py`.


def test_replay_differences_is_empty_for_equal_replays():
    assert replay_differences(synthetic_replay(), synthetic_replay()) == []
    assert replay_differences(synthetic_replay(T2, 4), synthetic_replay(T2, 4)) == []


def test_replay_differences_names_field_and_model():
    full, replayed = synthetic_replay(), synthetic_replay(volume_c=12)
    replayed = SignalReplay(dataclasses.replace(replayed.decision, cost_pips=0.3), replayed.entries)
    assert replay_differences(full, replayed) == [
        ReplayDifference(fmt(T1), "cost_pips", "", "0.3", "0.2"),
        ReplayDifference(fmt(T1), "volume_c", "logistic", "12", "10"),
    ]
    assert [format_difference(d) for d in replay_differences(full, replayed)] == [
        "2024-05-14 10:00:00 cost_pips: riproduzione 0.3, completa 0.2",
        "2024-05-14 10:00:00 volume_c [logistic]: riproduzione 12, completa 10",
    ]


def test_replay_differences_names_a_differing_feature_and_a_missing_model():
    full = synthetic_replay()
    features = full.decision.features.copy()
    features[-1] = np.nan
    replayed = SignalReplay(
        dataclasses.replace(full.decision, features=features, probabilities={}, choice={}, ev_long={}, ev_short={}),
        {},
    )
    diffs = replay_differences(full, replayed)
    assert diffs[0] == ReplayDifference(fmt(T1), "daily_trend", "", "nan", "8.0")
    assert [d.field for d in diffs[1:]] == [
        "probabilities",
        "choice",
        "one_lot",
        "decision",
        "direction",
        "entry_ms",
        "price",
        "volume_c",
    ]
    assert {d.replayed for d in diffs[1:]} == {"-"} and {d.model for d in diffs[1:]} == {"logistic"}


def test_replay_differences_accepts_probabilities_within_tolerance():
    p = SYNTHETIC_PROBABILITIES
    close = synthetic_replay(probabilities=(p[0] + 5e-13, p[1] - 5e-13, p[2]))
    assert replay_differences(synthetic_replay(), close) == []
    far = synthetic_replay(probabilities=(p[0] + 1e-11, p[1] - 1e-11, p[2]))
    (d,) = replay_differences(synthetic_replay(), far)
    assert (d.field, d.model, d.full) == ("probabilities", "logistic", "[0.5, 0.3, 0.2]")


def test_replay_differences_flags_a_changed_choice_within_tolerance():
    p = SYNTHETIC_PROBABILITIES
    replayed = synthetic_replay(probabilities=(p[0] + 5e-13, p[1], p[2]), choice=Choice.SHORT)
    assert replay_differences(synthetic_replay(), replayed) == [
        ReplayDifference(fmt(T1), "choice", "logistic", "SHORT", "LONG")
    ]


def test_replay_differences_reports_only_the_reasons_of_an_excluded_signal():
    assert replay_differences(synthetic_replay(T2, 4), synthetic_replay(T2)) == [
        ReplayDifference(fmt(T2), "reasons", "", "0", "4")
    ]


def test_replay_counts_of_the_synthetic_sample():
    sample = {c: np.array([], dtype=np.int64) for c in CATEGORIES}
    sample["quarter_start"] = np.array([T1])
    sample["documented_gap"] = np.array([T1, T2])
    counts = replay_counts(sample, [synthetic_replay(), synthetic_replay(T2, 4)])
    assert counts == {
        "sample": {
            "quarter_start": 1,
            "h4_boundary": 0,
            "day_boundary": 0,
            "weekly_reopen": 0,
            "dst": 0,
            "documented_gap": 2,
        },
        "instants": 2,
        "admitted": 1,
        "choices": {"logistic": {"long": 1, "short": 0, "none": 0}},
        "entries": {"logistic": {"ENTERED": 1}},
    }


def _s18(expected, replayed_t1=None, replayed_t2=None, change=None):
    """Esegue S18 su una `Pipeline` finta con le repliche sintetiche: per default a T2 la sola discrepanza accettata
    (riproduzione ammessa, completa esclusa per PRICES_M15); `change` altera la copia dei valori attesi."""
    e, sample = synthetic_replay_expected(expected)
    pairs = synthetic_pairs(replayed_t1, replayed_t2)

    class Fake(Pipeline):
        @property
        def replay_sample(self):
            return sample

        @property
        def replay_pairs(self):
            return pairs

    if change:
        change(e)
    return default_stages(Fake("non-usato"), e)[18]()


@pytest.mark.parametrize("error", [RuntimeError("libreria diversa"), ValueError("trimestri incoerenti")])
def test_s18_turns_errors_into_a_failed_stage(expected, error):
    # errori sintetici: il campione della riproduzione non si costruisce
    class Fake(Pipeline):
        @property
        def replay_sample(self):
            raise error

    stage = default_stages(Fake("non-usato"), expected)[18]()
    assert stage.id == "S18" and not stage.ok
    assert stage.observed == f"{type(error).__name__}: {error}" and stage.drilldown() == str(error)


def test_s18_passes_with_exactly_the_accepted_differences(expected):
    stage = _s18(expected)
    assert stage.id == "S18" and stage.ok, stage.drilldown()
    assert stage.name == "Riproduzione al segnale: decisione e ingresso"
    assert stage.report.startswith("## Riproduzione al segnale\n")
    assert "2024-05-14 10:15:00 reasons: riproduzione 0, completa 4 (ADR 0012)" in stage.report
    assert "Scarto massimo delle probabilità: 0" in stage.report


def test_s18_fails_on_a_new_difference(expected):
    # il volume diverso lascia invariati i conteggi: la fase fallisce solo per la discrepanza nuova
    stage = _s18(expected, replayed_t1=synthetic_replay(volume_c=12))
    assert not stage.ok
    assert stage.drilldown().startswith(
        "discrepanza nuova: 2024-05-14 10:00:00 volume_c [logistic]: riproduzione 12, completa 10\n"
    )


def test_s18_fails_when_an_accepted_difference_disappears(expected):
    def counts_without_t2(e):  # conteggi giusti per una riproduzione che esclude anche T2: resta solo l'elenco
        c = e["replay"]["counts"]
        c.update(
            admitted=1, choices={"logistic": {"long": 1, "short": 0, "none": 0}}, entries={"logistic": {"ENTERED": 1}}
        )

    stage = _s18(expected, replayed_t2=synthetic_replay(T2, 4), change=counts_without_t2)
    assert not stage.ok
    assert "discrepanza accettata assente: 2024-05-14 10:15:00 reasons: riproduzione 0, completa 4" in (
        stage.drilldown()
    )
    assert "discrepanza nuova" not in stage.drilldown()


def test_s18_fails_on_a_differing_count(expected):
    stage = _s18(expected, change=lambda e: e["replay"]["counts"].update(instants=3))
    assert not stage.ok
    assert stage.drilldown().startswith("instants: osservato 2, atteso 3 (differenza -1)")


def test_s18_reports_the_maximum_probability_gap(expected):
    p = SYNTHETIC_PROBABILITIES
    stage = _s18(expected, replayed_t1=synthetic_replay(probabilities=(p[0] + 5e-13, p[1] - 5e-13, p[2])))
    assert stage.ok, stage.drilldown()
    gap = abs(p[0] + 5e-13 - p[0])
    assert f"Scarto massimo delle probabilità: {gap:.3g}" in stage.report


def test_max_probability_gap_ignores_models_missing_on_one_side():
    full, replayed = synthetic_replay(), synthetic_replay(probabilities=(0.5, 0.3 + 2e-13, 0.2))
    empty = SignalReplay(dataclasses.replace(full.decision, probabilities={}), {})
    assert max_probability_gap([(full, replayed), (full, empty)]) == abs(0.3 + 2e-13 - 0.3)


@pytest.mark.archive
@pytest.mark.slow
def test_s18_passes_with_the_expected_values(archive_pipeline, expected):
    stage = default_stages(archive_pipeline, expected)[18]()
    assert stage.id == "S18" and stage.ok, stage.drilldown()
    assert stage.report.startswith("## Riproduzione al segnale\n")


@pytest.mark.archive
@pytest.mark.slow
def test_s18_detail_names_the_differing_count(archive_pipeline, expected):
    n = expected["replay"]["counts"]["instants"]
    d = forced_detail(
        archive_pipeline, expected, "S18", lambda e: e["replay"]["counts"].update(instants=n + 1)
    ).drilldown()
    assert d.startswith(f"instants: osservato {n}, atteso {n + 1} (differenza -1)")


@pytest.mark.archive
@pytest.mark.slow
def test_s18_without_expected_values_still_shows_the_table(archive_pipeline, expected):
    stage = forced_detail(archive_pipeline, expected, "S18", lambda e: e.pop("replay"))
    d = stage.drilldown()
    assert "| categoria | istanti | ammessi (completa) | con discrepanze |" in d
    assert "valori attesi della riproduzione al segnale assenti" in d
