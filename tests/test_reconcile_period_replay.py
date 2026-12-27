"""Fasi S27 e S28: riproduzione al segnale sui periodi di test (issue #44).

Valori sintetici: le due `PeriodReplay` della `Pipeline` finta riusano il campione sintetico di S18
(`tests/synthetic_replay.py`); i valori attesi costruiti qui non sono quelli di `expected_issue2.json`.
I test d'archivio in fondo leggono invece i valori attesi di `expected_issue2.json` sul dataset del progetto.
"""

import copy

import numpy as np
import pytest
from synthetic_replay import T1, T2, synthetic_pairs, synthetic_replay, synthetic_replay_expected

from forex_prediction.reconcile import Pipeline, default_stages, fmt
from forex_prediction.reconcile.cli import ISSUES, report_title
from forex_prediction.reconcile.period_replay import GAP_SECTION, GapScan, PeriodReplay
from forex_prediction.replay_sample import CATEGORIES

S27_KEY, S28_KEY = "replay_predictive", "replay_economic"


def period_expected(expected, key=S27_KEY, gap_admitted=(), gap_scanned=0):
    """Valori attesi sintetici della chiave `key`, con le esclusioni per lacuna ammesse e il numero di esaminate."""
    e, sample = synthetic_replay_expected(expected, key)
    e[key]["gap_admitted"] = [fmt(t) for t in gap_admitted]
    e[key]["counts"]["gap_scanned"] = gap_scanned
    return e, sample


def run_stage(stage_id, expected, replay, other=None):
    """Esegue la fase su una `Pipeline` finta: `replay` è la riproduzione della fase, `other` l'altra (o un errore)."""

    def of(value):
        if isinstance(value, Exception):
            raise value
        return value

    class Fake(Pipeline):
        @property
        def predictive_replay(self):
            return of(replay if stage_id == "S27" else other)

        @property
        def economic_replay(self):
            return of(replay if stage_id == "S28" else other)

    return default_stages(Fake("non-usato"), expected)[int(stage_id[1:])]()


def period(sample, gaps=GapScan(0, []), pairs=None):
    return PeriodReplay(sample, synthetic_pairs() if pairs is None else pairs, gaps)


def test_period_stage_passes_with_exactly_the_accepted_differences_and_gaps(expected):
    e, sample = period_expected(expected, gap_admitted=[T2, T1], gap_scanned=3)
    stage = run_stage("S27", e, period(sample, GapScan(3, [T1, T2])))
    assert stage.id == "S27" and stage.ok, stage.drilldown()
    assert stage.name == "Riproduzione al segnale sul test predittivo"
    assert stage.report.startswith("## Riproduzione al segnale sul test predittivo\n")
    assert "2024-05-14 10:15:00 reasons: riproduzione 0, completa 4 (ADR 0012)" in stage.report
    assert "Scarto massimo delle probabilità: 0" in stage.report
    assert "| categoria | istanti | ammessi (completa) | con discrepanze |" in stage.report
    assert GAP_SECTION in stage.report
    assert "- 2024-05-14 10:00:00" in stage.report and "- 2024-05-14 10:15:00" in stage.report


def test_period_stage_report_gives_the_scanned_count_and_no_instants_when_none_admitted(expected):
    e, sample = period_expected(expected, gap_scanned=5)
    stage = run_stage("S27", e, period(sample, GapScan(5, [])))
    assert stage.ok, stage.drilldown()
    section = stage.report.split(GAP_SECTION)[1]
    assert "\nCandidati con la candela M15 del segnale in una lacuna esaminati: 5.\n" in section
    assert "- 2024" not in section


def test_period_stage_fails_on_a_new_difference(expected):
    # il volume diverso lascia invariati i conteggi: la fase fallisce solo per la discrepanza nuova
    e, sample = period_expected(expected)
    stage = run_stage("S27", e, period(sample, pairs=synthetic_pairs(replayed_t1=synthetic_replay(volume_c=12))))
    assert not stage.ok
    assert stage.drilldown().startswith(
        "discrepanza nuova: 2024-05-14 10:00:00 volume_c [logistic]: riproduzione 12, completa 10\n"
    )


def test_period_stage_fails_when_an_accepted_difference_disappears(expected):
    e, sample = period_expected(expected)
    pairs = synthetic_pairs(replayed_t2=synthetic_replay(T2, 4))
    stage = run_stage("S27", e, period(sample, pairs=pairs))
    assert not stage.ok
    assert "discrepanza accettata assente: 2024-05-14 10:15:00 reasons: riproduzione 0, completa 4" in stage.drilldown()


def test_period_stage_fails_on_an_unlisted_gap_case(expected):
    e, sample = period_expected(expected, gap_scanned=1)
    stage = run_stage("S27", e, period(sample, GapScan(1, [T1])))
    assert not stage.ok
    assert f"esclusione per lacuna nuova: {fmt(T1)}" in stage.drilldown()
    assert "assente" not in stage.drilldown()


def test_period_stage_fails_when_a_listed_gap_case_disappears(expected):
    e, sample = period_expected(expected, gap_admitted=[T1], gap_scanned=1)
    stage = run_stage("S27", e, period(sample, GapScan(1, [])))
    assert not stage.ok
    assert f"esclusione per lacuna ammessa assente: {fmt(T1)}" in stage.drilldown()


def test_period_stage_fails_on_a_differing_gap_scanned_count(expected):
    e, sample = period_expected(expected, gap_scanned=1)
    stage = run_stage("S27", e, period(sample, GapScan(2, [])))
    assert not stage.ok
    assert stage.drilldown().startswith("gap_scanned: osservato 2, atteso 1 (differenza +1)")


def test_period_stage_fails_on_a_differing_count(expected):
    e, sample = period_expected(expected)
    e[S27_KEY]["counts"]["instants"] = 3
    stage = run_stage("S27", e, period(sample))
    assert not stage.ok
    assert stage.drilldown().startswith("instants: osservato 2, atteso 3 (differenza -1)")


def test_period_stage_passes_with_an_empty_category(expected):
    # una sola categoria con un istante, `documented_gap` vuota: il conteggio atteso 0 è un valore, non un'assenza
    sample = {c: np.array([], dtype=np.int64) for c in CATEGORIES}
    sample["quarter_start"] = np.array([T1])
    e = dict(expected)
    e[S27_KEY] = {
        "accepted": [],
        "gap_admitted": [],
        "counts": {
            "sample": {c: len(v) for c, v in sample.items()},
            "instants": 1,
            "admitted": 1,
            "choices": {"logistic": {"long": 1, "short": 0, "none": 0}},
            "entries": {"logistic": {"ENTERED": 1}},
            "gap_scanned": 0,
        },
    }
    assert e[S27_KEY]["counts"]["sample"]["documented_gap"] == 0
    stage = run_stage("S27", e, period(sample, pairs=[(synthetic_replay(), synthetic_replay())]))
    assert stage.ok, stage.drilldown()


def test_period_stage_without_expected_values_still_shows_the_table(expected):
    e, sample = period_expected(expected)
    e.pop(S27_KEY)
    stage = run_stage("S27", e, period(sample, GapScan(1, [T1])))
    assert not stage.ok
    d = stage.drilldown()
    assert "| categoria | istanti | ammessi (completa) | con discrepanze |" in d
    assert GAP_SECTION in d
    assert "valori attesi della riproduzione al segnale sul test predittivo assenti" in d
    assert f"`{S27_KEY}`" in d


def test_s28_reads_the_economic_key_and_replay(expected):
    # la riproduzione predittiva dà un errore: S28 non la legge
    e, sample = period_expected(expected, S28_KEY, gap_scanned=1)
    e.pop(S27_KEY)  # S27 non trova la sua chiave e lo dice; S28 non la legge
    gaps = period(sample, GapScan(1, []))
    stage = run_stage("S28", e, gaps, other=RuntimeError("non usata"))
    assert stage.id == "S28" and stage.ok, stage.drilldown()
    assert stage.name == "Riproduzione al segnale sul test economico"
    assert stage.report.startswith("## Riproduzione al segnale sul test economico\n")
    other = run_stage("S27", e, gaps)
    assert other.id == "S27" and not other.ok
    assert f"`{S27_KEY}`" in other.drilldown()


@pytest.mark.parametrize("error", [RuntimeError("non converge"), ValueError("segnali assenti")])
@pytest.mark.parametrize("stage_id", ["S27", "S28"])
def test_period_stage_turns_errors_into_a_failed_stage(expected, stage_id, error):
    stage = run_stage(stage_id, expected, error)
    assert stage.id == stage_id and not stage.ok
    assert stage.observed == f"{type(error).__name__}: {error}"
    assert stage.drilldown() == str(error)


def test_default_stages_put_s27_and_s28_after_s26():
    stages = default_stages(Pipeline("non-usato"), {})
    assert [s.__name__ for s in stages[26:29]] == ["s26", "s27", "s28"]


def test_report_title_includes_issue_44():
    assert ISSUES[-1] == 44
    assert report_title().endswith(", #13 e #44")


def assert_archive_stage_ok(pipeline, expected, stage_id, title):
    """La fase `stage_id` sul dataset del progetto passa con i valori di `expected_issue2.json`."""
    stage = default_stages(pipeline, expected)[int(stage_id[1:])]()
    assert stage.id == stage_id and stage.ok, stage.drilldown()
    assert stage.report.startswith(f"## Riproduzione al segnale sul test {title}\n")


@pytest.mark.archive
@pytest.mark.slow
def test_s27_passes_with_the_expected_values(archive_pipeline, expected):
    assert_archive_stage_ok(archive_pipeline, expected, "S27", "predittivo")


@pytest.mark.archive
@pytest.mark.slow
def test_s28_passes_with_the_expected_values(archive_pipeline, expected):
    assert_archive_stage_ok(archive_pipeline, expected, "S28", "economico")


@pytest.mark.archive
@pytest.mark.slow
def test_s27_detail_names_the_differing_count(archive_pipeline, expected):
    e = copy.deepcopy(expected)
    n = e[S27_KEY]["counts"]["instants"]
    e[S27_KEY]["counts"]["instants"] = n + 1
    stage = default_stages(archive_pipeline, e)[27]()
    assert not stage.ok
    assert stage.drilldown().startswith(f"instants: osservato {n}, atteso {n + 1} (differenza -1)")
