"""`scripts/performance_gap.py` su due archivi sintetici: controlli bloccanti, sezioni e valori calcolati a mano."""

import importlib.util
import json
import re

import numpy as np
import pytest
from synth import ms, titled_rows

from forex_prediction.calibration_tables import OUTCOMES
from forex_prediction.outcomes import Outcome
from forex_prediction.paths import PROJECT_ROOT

_SPEC = importlib.util.spec_from_file_location(
    "performance_gap_script", PROJECT_ROOT / "scripts" / "performance_gap.py"
)
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)

U, L, E = Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY
FAMILIES = ("logistic", "boosting", "mlp")
SEEDS = (42, 43, 44, 45, 46)
# Gli ultimi due segnali di validazione distano un'ora: il secondo cade nel diradamento.
SIGNALS = {
    "validation": {
        "2024-08-05 00:00:00": (U, 10.0),
        "2024-12-02 00:00:00": (L, 11.0),
        "2025-02-10 00:00:00": (U, 20.0),
        "2025-04-02 00:00:00": (U, 21.0),
        "2025-04-18 00:00:00": (E, 40.0),
        "2025-06-03 00:00:00": (L, 22.0),
        "2025-06-03 01:00:00": (E, 30.0),
    },
    "predictive": {
        "2025-09-01 00:00:00": (U, 1.0),
        "2025-12-01 00:00:00": (L, 2.0),
        "2026-01-05 00:00:00": (E, 3.0),
    },
    "economic": {"2026-03-02 00:00:00": (U, 1.0), "2026-06-01 00:00:00": (E, 2.0)},
}
EVEN = (0.5, 0.5, 0.0)  # i modelli a seme 42: Brier 0,5 su un tocco e 1,5 su una scadenza
CAUTIOUS = (0.25, 0.25, 0.5)  # la fascia e la rete senza distanza: 0,875 su un tocco e 0,375 su una scadenza
MODEL_BRIER = {"validation": 0.78571, "predictive": 0.83333}  # (5 × 0,5 + 2 × 1,5) / 7 e (2 × 0,5 + 1,5) / 3
PARAMETERS = {
    "logistic": {"c": 1.0},
    "boosting": {"depth": 3, "n_estimators": 100},
    "mlp": {"hidden": 16, "epochs": 25},
}
EXPECTED = {
    "logistic": {"brier": {"base": [MODEL_BRIER["validation"]] * 3}, "selected_c": {"base": 1.0}},
    "boosting": {"brier": {"base": [[MODEL_BRIER["validation"]] * 3] * 3}, "selected": {"base": [3, 100]}},
    "mlp": {
        "brier": {"base": {"16": [MODEL_BRIER["validation"]] * 3}},
        "epochs": {"base": {"16": [10, 25, 50]}},
        "selected": {"base": [16, 25]},
    },
    "brier": {"signals": 7},
    "outcomes": [[3, 2, 2]],
    "reconciliation": {"admitted": [7]},
    # la fascia sul test predittivo: (2 × 0,875 + 0,375) / 3
    "predictive_ranking": {
        "brier": dict.fromkeys(FAMILIES, MODEL_BRIER["predictive"]) | {"band reference": 0.70833},
    },
    "predictive_signals": {"counts": {"evaluable": 3, "outcomes": [1, 1, 1], "indeterminate": 0}},
    "economic_signals": {"counts": {"evaluable": 2, "outcomes": [1, 0, 1], "indeterminate": 0}},
}


def network_row(seed):
    """La rete completa: a ogni seme sposta 0,1 da inferiore a superiore."""
    shift = (seed - 42) / 10
    return (0.5 + shift, 0.5 - shift, 0.0)


def signal_rows():
    return [(period, ms(text), *values) for period, found in SIGNALS.items() for text, values in found.items()]


def forecast_archive():
    rows = [
        (*row, name, *(CAUTIOUS if name == "band" else EVEN))
        for name in (*FAMILIES, "overall", "band")
        for row in signal_rows()
    ]
    names = ("period", "signal_ms", "outcome", "distance_pips", "forecast", *OUTCOMES.values())
    columns = {name: np.array(values) for name, values in zip(names, zip(*rows), strict=True)}
    return columns | {"m15_change_pips": columns["distance_pips"] / 10}


def study_archive():
    period, signal_ms, outcome, _ = map(np.array, zip(*signal_rows()))
    columns = {"period": period, "signal_ms": signal_ms, "outcome": outcome}
    series = {(family, "all inputs", 42): EVEN for family in FAMILIES}
    series |= {("mlp", "all inputs", seed): network_row(seed) for seed in SEEDS}
    series |= {("mlp", "without distance", seed): CAUTIOUS for seed in SEEDS}
    for key, row in series.items():
        for column, p in zip(OUTCOMES.values(), row):
            columns[" | ".join(map(str, (*key, column)))] = np.full(len(period), p)
    return columns


def prepare(patch, folder, forecasts, study):
    """Lo script su archivi in memoria; `revision` è sostituita perché la copia delle mutazioni non è un repository."""
    expected = folder / "expected.json"
    expected.write_text(json.dumps(EXPECTED), encoding="utf-8")
    patch.setattr(script, "EXPECTED_ISSUE2", expected)
    patch.setattr(script, "PROJECT_ROOT", folder)
    patch.setattr(script, "OUTPUT", folder / "artifacts" / "issue61" / "results.md")
    patch.setattr(script, "revision", lambda: "abc1234")
    patch.setattr(script, "read_archive", lambda path: ("forecast1", forecasts))
    patch.setattr(script, "read_study", lambda path: ("study1", PARAMETERS, study))


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    folder = tmp_path_factory.mktemp("performance_gap")
    with pytest.MonkeyPatch.context() as patch:
        prepare(patch, folder, forecast_archive(), study_archive())
        script.main()
    return (folder / "artifacts" / "issue61" / "results.md").read_text(encoding="utf-8")


def test_header_records_how_the_measures_were_made(results):
    head = results.split("\n###")[0]
    for text in (
        "Revision abc1234; forecast archive written by commit forecast1; study archive written by commit study1.",
        "scripts/build_analysis_archive.py`, `uv run python scripts/build_input_study.py`, then `uv run python "
        "scripts/performance_gap.py`",
        "evaluable signals only. Validation 7, Predictive test 3, Economic dates 2.",
        "MLP seeds 42, 43, 44, 45, 46. Tables without a seed column use seed 42.",
        "10000 draws, seed 42, blocks of 1, 2, 4 weeks",
        "quarter cuts inside the predictive test and the economic dates are descriptive only",
        "Every comparison is retrospective and exploratory",
    ):
        assert text in head


def test_periods_are_weighted_by_signal(results):
    assert titled_rows(results, "Periods") == [
        "Validation | 7 | 0.78571 | 0.73214 | 0.78571 | -0.05357",
        "Predictive test | 3 | 0.83333 | 0.70833 | 0.83333 | -0.12500",
        "Economic dates | 2 | 1.00000 | 0.62500 | 1.00000 | -0.37500",
    ]


@pytest.mark.parametrize(
    ("title", "labels"),
    [
        ("Validation, by Half", ["2024-08-01 to 2025-02-01", "2025-02-01 to 2025-08-01", "all signals"]),
        ("Predictive test, by Quarter", ["2025-08-01 to 2025-11-01", "2025-11-01 to 2026-02-01", "all signals"]),
        ("Predictive test, by Month", ["2025-09", "2025-12", "2026-01", "all signals"]),
        ("Validation, by UTC hour", ["00", "01", "all signals"]),
        ("Economic dates, by Month", ["2026-03", "2026-06", "all signals"]),
        ("Economic dates, by UTC hour", ["00", "all signals"]),
    ],
)
def test_every_period_is_divided(results, title, labels):
    assert [row.split(" | ")[0] for row in titled_rows(results, title)] == labels


def test_only_the_hours_have_the_sparse_warning(results):
    assert titled_rows(results, "Validation, by UTC hour")[1].endswith("| 0 | sparse")
    assert "sparse" not in "".join(
        titled_rows(results, "Validation, by Month") + titled_rows(results, "Validation, by Quarter")
    )


def test_profile_covers_periods_quarters_and_april(results):
    rows = {
        row.split(" | ")[0]: row.split(" | ")[1:4] for row in titled_rows(results, "Volatility, distance and outcomes")
    }
    assert list(rows) == [
        "Validation",
        "Validation, 2024-08-01 to 2024-11-01",
        "Validation, 2024-11-01 to 2025-02-01",
        "Validation, 2025-02-01 to 2025-05-01",
        "Validation, 2025-05-01 to 2025-08-01",
        "Predictive test",
        "Predictive test, 2025-08-01 to 2025-11-01",
        "Predictive test, 2025-11-01 to 2026-02-01",
        "Economic dates",
        "Economic dates, 2026-02-01 to 2026-05-01",
        "Economic dates, 2026-05-01 to 2026-07-28T20:58:58.887000+00:00 (partial)",
        "1 to 15 April 2025",
        "16 to 30 April 2025",
        "April 2025",
    ]
    assert rows["1 to 15 April 2025"] == ["1", "nan", "21.00"]
    assert rows["16 to 30 April 2025"] == ["1", "nan", "40.00"]
    assert rows["April 2025"] == ["2", "1.34", "30.50"]


def test_profile_counts_the_first_instant_of_16_april_once(monkeypatch):
    border = {"2025-04-16 00:00:00": (L, 21.0)}
    monkeypatch.setitem(SIGNALS, "validation", dict(sorted((SIGNALS["validation"] | border).items())))
    forecasts, study = forecast_archive(), study_archive()
    samples = {period: script.gap_sample(forecasts, study, period, 42) for period in SIGNALS}
    rows = titled_rows("\n".join(script.profile_section(samples)), "Volatility, distance and outcomes")
    # il segnale al confine sta solo nella seconda metà, e le due metà sommano al mese
    assert [row.split(" | ")[:2] for row in rows[-3:]] == [
        ["1 to 15 April 2025", "1"],
        ["16 to 30 April 2025", "2"],
        ["April 2025", "3"],
    ]


def test_predictive_thirds_use_the_validation_edges(results):
    # distanze ordinate 10, 11, 20, 21, 22, 30, 40: un terzo e due terzi cadono sul terzo e sul quinto valore
    assert "Edges 20.00, 22.00 pips, from all validation distances" in results
    labels = ["below 20.00 pips", "20.00 to below 22.00 pips", "at least 22.00 pips"]
    for title, signals in (("Validation, thirds", ["2", "2", "3"]), ("Predictive test, thirds", ["3", "0", "0"])):
        assert [row.split(" | ")[:2] for row in titled_rows(results, title)] == list(map(list, zip(labels, signals)))


def test_shares_use_all_validation_as_denominator(results):
    # fascia meno rete: 0,875 - 0,5 = +0,375 su un tocco, 0,375 - 1,5 = -1,125 su una scadenza
    assert titled_rows(results, "Selected groups") == [
        "widest third | 3 | 1 | -1.87500 | -0.26786 | 7 | -0.37500 | 500.00%",
        "February to April 2025 | 3 | 2 | -0.37500 | -0.05357 | 7 | -0.37500 | 100.00%",
        "April 2025 | 2 | 1 | -0.75000 | -0.10714 | 7 | -0.37500 | 200.00%",
        "18, 25, 29 and 30 April 2025 | 1 | 0 | -1.12500 | -0.16071 | 7 | -0.37500 | 300.00%",
    ]
    assert len(titled_rows(results, "Intersections")) == 6
    assert (
        titled_rows(results, "Intersections")[1]
        == "widest third & April 2025 | 1 | 0 | -1.12500 | -0.16071 | 7 | -0.37500 | 300.00%"
    )


def test_thinned_shares_take_both_sums_from_the_thinned_sample(results):
    assert titled_rows(results, "Selected groups, non-overlapping windows") == [
        "widest third | 2 | 1 | -0.75000 | -0.12500 | 6 | +0.75000 | -100.00%",
        "February to April 2025 | 3 | 2 | -0.37500 | -0.06250 | 6 | +0.75000 | -50.00%",
        "April 2025 | 2 | 1 | -0.75000 | -0.12500 | 6 | +0.75000 | -100.00%",
        "18, 25, 29 and 30 April 2025 | 1 | 0 | -1.12500 | -0.18750 | 6 | +0.75000 | -150.00%",
    ]


def test_samples_without_april_and_without_overlaps(results):
    assert titled_rows(results, "All signals") == [
        "Validation | 7 | 0.78571 | 0.73214 | 0.78571 | -0.05357",
        "Validation without April 2025 | 5 | 0.70000 | 0.77500 | 0.70000 | +0.07500",
        "Predictive test | 3 | 0.83333 | 0.70833 | 0.83333 | -0.12500",
    ]
    assert titled_rows(results, "Non-overlapping four-hour windows") == [
        "Validation | 6 | 0.66667 | 0.79167 | 0.66667 | +0.12500",
        "Validation without April 2025 | 4 | 0.50000 | 0.87500 | 0.50000 | +0.37500",
        "Predictive test | 3 | 0.83333 | 0.70833 | 0.83333 | -0.12500",
    ]


def test_april_is_removed_before_the_windows_are_thinned(monkeypatch):
    # due ore a cavallo del 1 maggio: il segnale di maggio cade solo se si dirada quando c'è ancora aprile
    border = {
        "2025-04-30 22:00:00": (U, 21.0),
        "2025-05-01 00:00:00": (E, 21.0),
    }
    monkeypatch.setitem(SIGNALS, "validation", dict(sorted((SIGNALS["validation"] | border).items())))
    forecasts, study = forecast_archive(), study_archive()
    samples = {period: script.gap_sample(forecasts, study, period, 42) for period in SIGNALS}
    found = "\n".join(script.sensitivity_section(samples, np.array([20.0, 22.0])))
    # quattro tocchi e la scadenza del 1 maggio: fascia (4 × 0,875 + 0,375) / 5, rete (4 × 0,5 + 1,5) / 5
    assert titled_rows(found, "Non-overlapping four-hour windows")[:2] == [
        "Validation | 7 | 0.64286 | 0.80357 | 0.64286 | +0.16071",
        "Validation without April 2025 | 5 | 0.70000 | 0.77500 | 0.70000 | +0.07500",
    ]


def test_phases_cover_the_three_samples_and_the_four_groups(results):
    assert [row.split(" | ")[0] for row in titled_rows(results, "17 thinning phases")] == [
        "Validation",
        "Validation without April 2025",
        "Predictive test",
    ]
    assert len(titled_rows(results, "Selected groups, 17 thinning phases")) == 4


def interval(results, title):
    """Durata, blocchi e media di ogni riga di un intervallo."""
    return [(row.split(" | ")[2], row.split(" | ")[3], row.split(" | ")[4]) for row in titled_rows(results, title)]


def test_intervals_keep_the_original_boundaries(results):
    whole = interval(results, "Validation, all signals: Brier, band minus MLP")
    without = interval(results, "Validation without April 2025, all signals: Brier, band minus MLP")
    thin = interval(results, "Validation, non-overlapping windows: Brier, band minus MLP")
    assert [weeks for weeks, _, _ in whole] == ["1", "2", "4"]
    assert [blocks for _, blocks, _ in without] == [blocks for _, blocks, _ in whole]
    assert [{mean for _, _, mean in rows} for rows in (whole, without, thin)] == [
        {"-0.05357"},
        {"0.07500"},
        {"0.12500"},
    ]
    # un venerdì e un sabato, poi 26 settimane: con i tagli trimestrali i blocchi sarebbero di più
    assert interval(results, "Predictive test, all signals: Brier, band minus MLP")[0] == ("1", "27", "-0.12500")
    assert interval(results, "Economic dates, all signals: Brier, band minus MLP")[0][2] == "-0.37500"


def test_group_intervals_are_contributions(results):
    for label, mean in (("widest third", "-0.26786"), ("April 2025", "-0.10714")):
        found = interval(results, f"Contribution of {label} to the validation difference")
        assert [value for _, _, value in found] == [mean] * 3


def test_april_rows_hold_the_values_of_their_own_seed(results):
    # un solo segnale, superiore: 2 × (0,5 - spostamento)²
    briers = ["0.50000", "0.32000", "0.18000", "0.08000", "0.02000"]
    rows = titled_rows(results, "1 to 15 April 2025")
    assert rows[:3] == [
        "42 | band | 1 | 1 | 100.00% | 50.00% | 0.87500",
        "42 | mlp | 1 | 1 | 100.00% | 100.00% | 0.50000",
        "42 | without distance | 1 | 1 | 100.00% | 50.00% | 0.87500",
    ]
    assert rows[1::3] == [f"{seed} | mlp | 1 | 1 | 100.00% | 100.00% | {b}" for seed, b in zip(SEEDS, briers)]
    assert titled_rows(results, "16 to 30 April 2025")[1] == "42 | mlp | 1 | 0 | 0.00% | 100.00% | 1.50000"
    assert titled_rows(results, "April 2025")[1] == "42 | mlp | 2 | 1 | 50.00% | 100.00% | 1.00000"
    reversal = titled_rows(results, "Reversal between the halves")
    assert reversal[0] == "42 | -0.37500 | +1.12500 | yes"
    assert reversal[4] == "46 | -0.85500 | +1.44500 | yes"


def test_called_sides_are_those_of_seed_42(results):
    # a seme 42 U = L, quindi nessun lato chiamato; gli altri semi chiamano il lato superiore
    assert titled_rows(results, "April 2025 by side called by the MLP, seed 42") == [
        "upper | 0 | 0 | 0 | 0",
        "lower | 0 | 0 | 0 | 0",
        "none | 2 | 1 | 1 | 0",
    ]


def test_changes_are_second_minus_first(results):
    periods = titled_rows(results, "Validation to predictive test")
    assert periods[:2] == [
        "42 | mlp | -0.02381 | +0.04762 | -0.07143",
        "42 | without distance | -0.02381 | -0.02381 | +0.00000",
    ]
    assert periods[-1] == "none | overall | -0.02381 | +0.04762 | -0.07143"
    halves = titled_rows(results, "1 to 15 April 2025 to 16 to 30 April 2025")
    assert (len(periods), len(halves)) == (11, 10)
    assert halves[0] == "42 | mlp | -0.50000 | +1.00000 | -1.50000"


def test_changes_hold_the_values_of_their_own_seed(results):
    # rete completa, spostamento s: validazione (5,5 - 2s + 14s²) / 7, test predittivo (2,5 + 6s²) / 3
    assert titled_rows(results, "Validation to predictive test")[:10:2] == [
        "42 | mlp | -0.02381 | +0.04762 | -0.07143",
        "43 | mlp | -0.02381 | +0.07619 | -0.10000",
        "44 | mlp | -0.02381 | +0.10476 | -0.12857",
        "45 | mlp | -0.02381 | +0.13333 | -0.15714",
        "46 | mlp | -0.02381 | +0.16190 | -0.18571",
    ]
    # da un tocco superiore a una scadenza: (1,5 + 2s²) - 2(0,5 - s)² = 1 + 2s
    assert titled_rows(results, "1 to 15 April 2025 to 16 to 30 April 2025")[::2] == [
        "42 | mlp | -0.50000 | +1.00000 | -1.50000",
        "43 | mlp | -0.50000 | +1.20000 | -1.70000",
        "44 | mlp | -0.50000 | +1.40000 | -1.90000",
        "45 | mlp | -0.50000 | +1.60000 | -2.10000",
        "46 | mlp | -0.50000 | +1.80000 | -2.30000",
    ]


def test_seed_columns_hold_their_own_seed(results):
    # test predittivo, seme k: (2(0,5-s)² + 2(0,5+s)² + 1,5 + 2s²) / 3 = (2,5 + 6s²) / 3
    full, without = titled_rows(results, "Predictive test, by seed")
    assert full.split(" | ")[:6] == ["band minus mlp", "-0.12500", "-0.14500", "-0.20500", "-0.30500", "-0.44500"]
    assert without.split(" | ")[:2] == ["band minus without distance", "+0.00000"]
    quarters = re.findall(r"^### (Validation, quarter from .*), by seed$", results, flags=re.MULTILINE)
    assert quarters == [
        f"Validation, quarter from {day}" for day in ("2024-08-01", "2024-11-01", "2025-02-01", "2025-05-01")
    ]
    assert len(titled_rows(results, "Validation, by seed")) == len(titled_rows(results, "Economic dates, by seed")) == 2


def test_output_has_no_local_paths_or_signal_rows(results, tmp_path):
    assert not re.search(r"[A-Za-z]:[\\/]|/tmp|/home|\\", results)
    assert str(tmp_path.parent) not in results
    for _, instant, *_ in signal_rows():
        assert str(instant) not in results


def test_console_shows_only_the_relative_path_and_the_run_time(tmp_path, monkeypatch, capsys):
    prepare(monkeypatch, tmp_path, forecast_archive(), study_archive())
    for name in ("sensitivity_section", "division_section"):  # già provate sopra, qui solo lente
        monkeypatch.setattr(script, name, lambda *args: [])
    script.main()
    shown = capsys.readouterr().out.replace("\\", "/")
    assert re.fullmatch(r"scritto artifacts/issue61/results\.md in \d+ s\n", shown)


def change_economic_outcome(forecasts, study):
    for columns in (forecasts, study):
        rows = (columns["period"] == "economic") & (columns["outcome"] == U)
        columns["outcome"][rows] = L


def change_predictive_band(forecasts, study):
    rows = (forecasts["period"] == "predictive") & (forecasts["forecast"] == "band")
    forecasts["p_upper"][rows] = 0.3


def change_study_probability(forecasts, study):
    study["boosting | all inputs | 42 | p_upper"][-1] = np.nextafter(0.5, 1)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (change_economic_outcome, "economic: outcomes [0, 1, 1], recorded [1, 0, 1]"),
        # (0,7² + 0,25² + 0,5²) su superiore, (0,3² + 0,75² + 0,5²) su inferiore, (0,3² + 0,25² + 0,5²) su scadenza
        (change_predictive_band, "predictive band: Brier 0.7025, recorded 0.70833"),
        (change_study_probability, "economic boosting: probabilities differ from the common archive"),
    ],
)
def test_any_difference_stops_without_writing(tmp_path, monkeypatch, change, message):
    forecasts, study = forecast_archive(), study_archive()
    change(forecasts, study)
    prepare(monkeypatch, tmp_path, forecasts, study)
    with pytest.raises(SystemExit) as stopped:
        script.main()
    assert stopped.value.code == f"Valori diversi da quelli attesi, nessun file scritto:\n{message}"
    assert not (tmp_path / "artifacts").exists()


@pytest.mark.parametrize(
    ("reader", "path", "command"),
    [
        ("read_archive", "FORECASTS", "build_analysis_archive.py"),
        ("read_study", "STUDY", "build_input_study.py"),
    ],
)
def test_missing_or_old_archives_name_the_script_to_run(tmp_path, monkeypatch, reader, path, command):
    prepare(monkeypatch, tmp_path, forecast_archive(), study_archive())
    monkeypatch.setattr(script, path, tmp_path / "absent.parquet")

    def missing(path):
        raise FileNotFoundError(path)

    def old(path):
        raise ValueError(f"vecchio: rilancia {command}")

    monkeypatch.setattr(script, reader, missing)
    with pytest.raises(SystemExit) as stopped:
        script.main()
    assert stopped.value.code == f"absent.parquet manca: rilancia `uv run python scripts/{command}`"
    monkeypatch.setattr(script, reader, old)
    with pytest.raises(SystemExit, match=f"^vecchio: rilancia {command}$"):
        script.main()
    assert not (tmp_path / "artifacts").exists()
