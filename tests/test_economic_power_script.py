"""`scripts/economic_power.py` su serie sintetiche e pochi studi: controlli bloccanti, casi simulati e contenuto."""

import importlib.util
import re
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from synth import assert_stopped, economic_trades, ms, stage, titled_cells

from forex_prediction import economic_start
from forex_prediction.blocks import DAY_MS, WEEK_MS
from forex_prediction.economic_power import centred_blocks, detection, simulate_studies
from forex_prediction.parallel import training_map
from forex_prediction.paths import PROJECT_ROOT
from forex_prediction.pip_blocks import known_series, pip_intervals
from forex_prediction.version_choice import FAMILIES

_SPEC = importlib.util.spec_from_file_location("economic_power_script", PROJECT_ROOT / "scripts" / "economic_power.py")
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)

START = ms("2024-08-04 00:00:00")  # domenica
# 10, 5 e 3 blocchi; come nel periodo reale, la fine non cade a mezzanotte
BOUNDARIES = [START, ms("2024-10-12 20:58:58.887")]
DRAWS, SHUFFLES, STUDIES, LATER_DRAWS = 200, 40, 50, 60
WITHHELD = "too unstable to report"
NAMES = [f"{family} {name}" for family in FAMILIES for name in ("one_lot", "account")]


def fake_series():
    """Trade per settimana: logistica solo nelle prime due, boosting da 1 a 5, MLP sempre 3."""
    per_week = {"logistic": [4, 5] + [0] * 8, "boosting": [1, 2, 3, 4, 5] * 2, "mlp": [3] * 10}
    series = {}
    for k, name in enumerate(NAMES):
        sizes = per_week[name.split()[0]]
        entries = [START + w * WEEK_MS + DAY_MS + 1_000 * i for w, n in enumerate(sizes) for i in range(n)]
        pips = np.random.default_rng(k).normal(0.5, 6, len(entries)).tolist()
        # un esito ignoto in più: non cambia i conosciuti
        series[name] = economic_trades([*entries, entries[-1] + 1_000], [*pips, float("nan")])
    return series


def fake_pipeline(durations=(1,)):
    series = fake_series()
    known = {name: known_series(trades) for name, trades in series.items()}
    return SimpleNamespace(
        economic_simulations=series,  # `pip_series` è sostituita: le serie sono già pronte
        economic_intervals=pip_intervals(known, BOUNDARIES, durations, DRAWS),
        pip_blocks=SimpleNamespace(duration=SimpleNamespace(durations=durations)),
    )


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Lo script su una `Pipeline` finta; `archive_metadata` è sostituita: la copia delle mutazioni non ha git."""
    output = tmp_path / "artifacts" / "issue66"
    constants = {
        "PROJECT_ROOT": tmp_path,
        "OUTPUT": output,
        "ECONOMIC_BOUNDARIES": BOUNDARIES,
        "HORIZONS": (1, 2, 4),
        "STUDIES": STUDIES,
        "N_RESAMPLES": DRAWS,
        "LATER_RESAMPLES": LATER_DRAWS,
        "N_SHUFFLES": SHUFFLES,
        "pip_series": lambda series: series,
        "training_workers": lambda: 1,
    }
    for name, value in constants.items():
        monkeypatch.setattr(script, name, value)
    monkeypatch.setattr(economic_start, "archive_metadata", lambda: {"commit": "abc1234 (uncommitted changes)"})
    monkeypatch.setattr(economic_start, "Pipeline", lambda *args, **kwargs: fake_pipeline())
    monkeypatch.setattr(economic_start, "economic_test_stages", lambda p, expected: [stage("S23"), stage("S26")])
    return output


def written(folder):
    assert script.main() == 0
    assert [path.name for path in folder.iterdir()] == ["results.md"]
    return (folder / "results.md").read_text(encoding="utf-8")


def test_the_header_says_what_was_measured(folder):
    text = written(folder)
    for part in (
        "Revision abc1234 (uncommitted changes).",
        "Command: `uv run python scripts/economic_power.py`.",
        "EUR/USD, 2024-08-04 to 2024-10-12 (UTC days, the last one included only in part), 10 weeks",
        "Unknown outcomes stay out of every number (6 in the six series)",
        "50 simulated studies per case, seed 42",
        "200 draws per study at the observed horizon and 60 at the others",
        "horizons of 1, 2, 4 times the observed 10 weeks",
        "40 shuffles",
        "blocks of 1 week chosen on validation",
        "retrospective and exploratory",
        "The original economic decision does not change",
        "is unanswered: it never counts as a success for the 95%, 90% and both rules, but it can for the trimmed rule",
        "2.5th and 97.5th percentiles of 200 resamples of the observed blocks",
        "Not reachable means that not even an unlimited sample would give the target power",
        "False positives at zero is the share of studies that pass the 95% rule without any advantage: nominally 2.5%",
        "No dependence detected does not prove independence",
        "contains a fixed part that does not shrink with the standard error",
        "Checks passed: S23, S26; recomputed intervals equal to the original ones.",
    ):
        assert part in text


def test_every_series_is_in_every_table(folder):
    text = written(folder)
    cases = [(name, weeks) for name in NAMES for weeks in ("1", "2", "4")]
    for title in ("Sample", "Simulated studies", "Precision", "Minimum effects", "Power", "Required data"):
        assert list(dict.fromkeys((row[0], row[1]) for row in titled_cells(text, title))) == cases
    rows = {(row[0], row[1]): row[2:] for row in titled_cells(text, "Sample")}
    assert rows["logistic one_lot", "1"][:4] == ["10", "2", "2.0", "9"]
    assert rows["boosting account", "1"][:4] == ["10", "10", "8.2", "30"]
    assert rows["mlp one_lot", "2"][:4] == ["5", "5", "5.0", "30"]
    unstable = {case for case, row in rows.items() if row[-1] != "yes"}
    # a 2 settimane il boosting ha 3, 7, 6, 5 e 9 trade per blocco: 4,5 blocchi effettivi
    stable = {(n, "1") for n in NAMES[2:]} | {(n, "2") for n in NAMES[4:]}
    assert unstable == set(cases) - stable
    for title in ("Simulated studies", "Precision", "Minimum effects", "Power", "Required data"):
        assert {(row[0], row[1]) for row in titled_cells(text, title) if WITHHELD in row} == unstable


def test_sample_reports_the_original_interval_of_each_duration(folder):
    rows = {(row[0], row[1]): row for row in titled_cells(written(folder), "Sample")}
    known = {name: known_series(trades) for name, trades in fake_series().items()}
    for name, intervals in pip_intervals(known, BOUNDARIES, (1, 2, 4), DRAWS).items():
        for own in intervals:
            row = rows[name, str(own.weeks)]
            assert (row[6], row[8]) == (f"{own.mean:.4f}", str(own.undefined))
    assert int(rows["logistic one_lot", "1"][8]) > 0


def test_dependence_covers_the_six_series_together_and_alone(folder):
    rows = titled_cells(written(folder), "Dependence between consecutive blocks")
    assert [(row[0], row[1]) for row in rows] == [(n, w) for w in ("1", "2", "4") for n in ("all six", *NAMES)]
    at_one = {row[0]: float(row[2]) for row in rows[:7]}
    assert at_one["all six"] == max(at_one[name] for name in NAMES)
    assert all(0 < int(row[4]) <= SHUFFLES for row in rows[:7])


def test_each_reported_case_is_simulated_once_with_its_draws(folder, monkeypatch, capsys):
    seen = []

    def recording(blocks, periods, studies, resamples):
        seen.append((blocks.weeks, len(blocks.net_pips), periods, studies, resamples))
        return simulate_studies(blocks, periods, studies, resamples)

    monkeypatch.setattr(script, "simulate_studies", recording)
    text = written(folder)
    weeks = [1, 1, 1, 1, 2, 2]  # quattro serie a 1 settimana, la MLP anche a 2
    draws = ((1, DRAWS), (4, LATER_DRAWS), (2, LATER_DRAWS))  # prima i casi più lunghi
    assert sorted(seen[:6]) == [(w, 30, 1, STUDIES, DRAWS) for w in weeks]
    assert sorted(seen) == sorted((w, 30, horizon, STUDIES, n) for w in weeks for horizon, n in draws)
    assert [case[2] for case in seen] == [1] * 6 + [4] * 6 + [2] * 6
    assert [line for line in capsys.readouterr().out.splitlines() if "casi" in line] == ["simulati 10 casi su 18"]

    # la potenza scritta è quella della sua serie, non di un'altra
    rows = {(row[0], row[1], row[2]): row for row in titled_cells(text, "Power")}
    for name in NAMES[4:]:
        for duration in (1, 2):
            blocks = centred_blocks(fake_series()[name], duration, BOUNDARIES)
            power = detection(simulate_studies(blocks, 1, STUDIES, DRAWS).lower_95, 2.0)
            expected = f"{power.value:.3f} ({power.lower:.3f} to {power.upper:.3f})"
            assert rows[name, str(duration), "2.0"][3] == expected


def test_required_trades_use_the_observed_weeks(folder):
    # 30 trade in 10 settimane: l'ultimo orizzonte è di 40 settimane e 120 trade
    rows = titled_cells(written(folder), "Required data")
    assert ["more than 40", "more than 120"] in [row[4:6] for row in rows]


def test_no_private_data_in_the_file(folder):
    text = written(folder)
    assert str(folder.parents[1]) not in text
    assert str(PROJECT_ROOT) not in text and PROJECT_ROOT.as_posix() not in text
    assert not re.search(r"\d{13}|\d{2}:\d{2}:\d{2}\.\d{3}", text)
    for trades in fake_series().values():
        for pips in known_series(trades)[1]:
            assert f"{pips:.4f}" not in text


def test_two_processes_write_the_same_file(folder, monkeypatch):
    alone, seen = written(folder), []

    def recording(workers):
        seen.append(workers)
        return training_map(workers)

    monkeypatch.setattr(script, "training_map", recording)
    monkeypatch.setattr(script, "training_workers", lambda: 2)
    assert written(folder) == alone
    assert seen == [2]


def test_a_failed_stage_stops_before_writing(folder, monkeypatch, capsys):
    monkeypatch.setattr(
        economic_start, "economic_test_stages", lambda p, expected: [stage("S23"), stage("S24", ok=False)]
    )
    assert_stopped(script, folder, capsys, "S24: osservato S24")


def broken_interval(p):
    (own,) = p.economic_intervals["mlp account"]
    p.economic_intervals["mlp account"] = (replace(own, undefined=own.undefined + 1),)


def missing_interval(p):
    p.economic_intervals["mlp account"] = ()


def missing_series(p):
    del p.economic_intervals["mlp account"]


@pytest.mark.parametrize("change", [broken_interval, missing_interval, missing_series])
def test_a_different_interval_stops_before_simulating(folder, monkeypatch, capsys, change):
    p = fake_pipeline()
    change(p)
    monkeypatch.setattr(economic_start, "Pipeline", lambda *args, **kwargs: p)
    monkeypatch.setattr(script, "simulate_studies", lambda *args: pytest.fail("simulazione avviata"))
    assert_stopped(script, folder, capsys, "mlp account: intervalli ricalcolati diversi da quelli originali")


def test_the_original_durations_are_compared_and_named(folder, monkeypatch):
    p = fake_pipeline(durations=(2, 4))
    monkeypatch.setattr(economic_start, "Pipeline", lambda *args, **kwargs: p)
    assert "blocks of 2, 4 weeks chosen on validation" in written(folder)


def test_a_series_without_known_trades_keeps_its_rows(folder, monkeypatch):
    p = fake_pipeline()
    p.economic_simulations["logistic one_lot"] = economic_trades([], [])
    empty = {"logistic one_lot": known_series(p.economic_simulations["logistic one_lot"])}
    p.economic_intervals |= pip_intervals(empty, BOUNDARIES, (1,), DRAWS)  # media e limiti `nan`
    monkeypatch.setattr(economic_start, "Pipeline", lambda *args, **kwargs: p)
    row = titled_cells(written(folder), "Sample")[0]
    assert row[:9] == ["logistic one_lot", "1", "10", "0", "0.0", "0", "undefined", "undefined", str(DRAWS)]
    assert row[9].startswith(WITHHELD)
