"""`scripts/economic_robustness.py` su simulazioni sintetiche: controlli bloccanti, file scritti e contenuto."""

import importlib.util
import math
from dataclasses import replace
from types import SimpleNamespace

import pyarrow.parquet as pq
import pytest
from synth import SKIP_SIGNALS, economic_trades, ms, pip_interval, skip_simulation, stage, titled_rows
from trade_paths import signal_barriers

from forex_prediction import economic_start
from forex_prediction.blocks import BlockInterval
from forex_prediction.economic_robustness import EntryGroup
from forex_prediction.paths import PROJECT_ROOT
from forex_prediction.version_choice import FAMILIES

_SPEC = importlib.util.spec_from_file_location(
    "economic_robustness_script", PROJECT_ROOT / "scripts" / "economic_robustness.py"
)
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)

BOUNDARIES = [ms("2024-08-04 00:00:00"), ms("2024-08-20 00:00:00")]  # tre settimane, l'ultima parziale
METADATA = {"commit": "abc1234", "data": "d", "code": "c"}


def fake_pipeline():
    """Per famiglia: due ingressi a un lotto (9 pip e un ignoto) e uno del conto (8,4 pip, 8,5 €)."""
    sims = {family: skip_simulation(family) for family in FAMILIES}
    names = [f"{family} {name}" for family in FAMILIES for name in ("one_lot", "account")]
    return SimpleNamespace(
        economic_simulations=sims,
        economic=SimpleNamespace(ticks=None, searchable_barriers=signal_barriers(SKIP_SIGNALS)),
        economic_intervals={name: (BlockInterval(1, 9.0, -1.0 - k, 2.0, 145),) for k, name in enumerate(names)},
        pip_blocks=SimpleNamespace(duration=SimpleNamespace(durations=(1,))),
    )


def drawdowns(curves):
    row = [3.5, "a", "b", "c", 1.0, False]
    return {
        f"{family} {name}": {"pips": row} if name == "one_lot" else {"eur": row, "percent": row}
        for family in FAMILIES
        for name in ("one_lot", "account")
    }


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Lo script su una `Pipeline` finta; `archive_metadata` è sostituita: la copia delle mutazioni non ha git."""
    output = tmp_path / "artifacts" / "issue62"
    monkeypatch.setattr(script, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(script, "OUTPUT", output)
    monkeypatch.setattr(script, "ECONOMIC_BOUNDARIES", BOUNDARIES)
    monkeypatch.setattr(economic_start, "archive_metadata", lambda: METADATA)
    monkeypatch.setattr(economic_start, "Pipeline", lambda *args, **kwargs: fake_pipeline())
    monkeypatch.setattr(economic_start, "economic_test_stages", lambda p, expected: [stage("S23"), stage("S26")])
    monkeypatch.setattr(script, "economic_curves", lambda ticks, sims, boundaries: {})
    monkeypatch.setattr(script, "drawdown_values", drawdowns)
    criteria = [SimpleNamespace(family="mlp")]
    monkeypatch.setattr(script, "first_ranked_criteria", lambda p, series: (["mlp"], criteria, {}))
    return output


def old_files(folder):
    folder.mkdir(parents=True)
    for name in ("results.md", "weekly.parquet"):
        (folder / name).write_text("vecchio", encoding="utf-8")


def assert_untouched(folder):
    assert {path.name: path.read_text(encoding="utf-8") for path in folder.iterdir()} == {
        "results.md": "vecchio",
        "weekly.parquet": "vecchio",
    }


def test_writes_the_aggregates_and_the_private_weekly_table(folder):
    assert script.main() == 0
    text = (folder / "results.md").read_text(encoding="utf-8")
    for part in (
        "Revision abc1234.",
        "Command: `uv run python scripts/economic_robustness.py`.",
        "EUR/USD, 2024-08-04 to 2024-08-20 (UTC, end excluded), 4 admitted signals",
        "10000 draws, seed 42, blocks of 1 week",
        "retrospective and exploratory",
        "zero cumulative pips or 1,000 EUR and with no open position",
        "Checks passed: S23, S26.",
        "removals, remaining totals and the volume split",
        "largest euro and percentage drawdowns can fall in different episodes",
    ):
        assert part in text
    assert titled_rows(text, "Results") == [
        line
        for family in FAMILIES
        for line in (
            f"{family} one_lot | {'primary' if family == 'mlp' else 'descriptive'} | 2 | 1 | 1 | unknown | 9.0000 | "
            "3.5000 pips | -",
            f"{family} account | descriptive | 1 | 1 | 0 | 8.4000 | 8.4000 | 3.50 EUR (3.5000%) | 1008.50",
        )
    ]
    assert titled_rows(text, "Block intervals") == [
        f"{family} {name} | 1 | 1 | 3 | 9.0000 | {lower}.0000 | 2.0000 | 9855 | 145 | insufficient evidence"
        for family, name, lower in (
            ("logistic", "one_lot", -1),
            ("logistic", "account", -2),
            ("boosting", "one_lot", -3),
            ("boosting", "account", -4),
            ("mlp", "one_lot", -5),
            ("mlp", "account", -6),
        )
    ]
    assert titled_rows(text, "Best trades removed")[1] == (
        "logistic account | 1 | 0 | 1 | 0.0000 | 1 | 0.0000 | cannot support an advantage"
    )
    assert titled_rows(text, "Entries of the two simulations")[:2] == [
        "logistic | both | 1 | 0 | 9.0000 | 8.4000 | 8.50 | -",
        "logistic | one lot only | 1 | 1 | unknown | - | - | risk 1",
    ]
    assert titled_rows(text, "Pips and euros")[2] == "mlp | 1 | 0.1000 | 8.50 | 8.50 | 0.00"
    assert str(folder.parents[1]) not in text
    assert "weekly" not in text
    table = pq.read_table(folder / "weekly.parquet")
    assert table.num_rows == 18
    assert table["entries"].to_pylist() == [2, 0, 0, 1, 0, 0] * 3
    assert table.schema.metadata[b"commit"] == b"abc1234"


def test_a_failed_stage_stops_before_writing(folder, monkeypatch, capsys):
    old_files(folder)
    monkeypatch.setattr(
        economic_start, "economic_test_stages", lambda p, expected: [stage("S23"), stage("S24", ok=False)]
    )
    assert script.main() == 1
    assert "S24: osservato S24" in capsys.readouterr().err
    assert_untouched(folder)


@pytest.mark.parametrize(
    "name, change, message",
    [
        ("entries", 1, "logistic one_lot: somme settimanali"),
        ("known", 1, "logistic one_lot: somme settimanali"),
        ("unknown", 1, "logistic one_lot: somme settimanali"),
        ("net_pips", 0.5, "logistic one_lot: somme settimanali"),
    ],
)
def test_wrong_weekly_sums_stop_before_writing(folder, monkeypatch, capsys, name, change, message):
    old_files(folder)
    original = script.weekly_columns

    def wrong(series, boundaries):
        columns = original(series, boundaries)
        columns[name] = columns[name] + change
        return columns

    monkeypatch.setattr(script, "weekly_columns", wrong)
    assert script.main() == 1
    assert message in capsys.readouterr().err
    assert_untouched(folder)


@pytest.mark.parametrize(
    "group, field, name",
    [
        ("both", "entries", "account"),
        ("both", "account_pips", "account"),
        ("both", "account_eur", "account"),
        ("one_lot_only", "entries", "one_lot"),
    ],
)
def test_wrong_group_sums_stop_before_writing(folder, monkeypatch, capsys, group, field, name):
    old_files(folder)
    original = script.entry_groups

    def wrong(columns):
        groups = original(columns)
        return groups | {group: replace(groups[group], **{field: getattr(groups[group], field) + 1})}

    monkeypatch.setattr(script, "entry_groups", wrong)
    assert script.main() == 1
    assert f"logistic {name}: somme dei gruppi" in capsys.readouterr().err
    assert_untouched(folder)


def one_series(pips):
    """Una serie della MLP con un trade per valore di `pips`, tutti nella prima settimana."""
    trades = economic_trades([int(SKIP_SIGNALS[0]) + k for k in range(len(pips))], pips)
    return trades, script.series_robustness(trades, (pip_interval(0.1),), BOUNDARIES)


@pytest.mark.parametrize("pips", [[], [math.nan], [2.0, math.nan], [0.1, 0.4, 0.4]])
def test_weekly_sums_accept_few_known_outcomes_and_rounding(pips):
    trades, found = one_series(pips)
    weekly = script.weekly_columns({"mlp account": trades}, BOUNDARIES)
    assert script.weekly_problems(weekly, {"mlp account": found}) == []


def test_an_unknown_in_the_account_leaves_the_balance_out_of_the_check():
    # il saldo tiene solo il trade conosciuto da 1,5 €; con l'ignoto gli euro del gruppo sono `nan`
    account, lot = one_series([2.0, math.nan])[1], one_series([])[1]
    empty = EntryGroup(0, 0, 0.0, 0.0, 0.0)
    groups = {"both": empty, "one_lot_only": empty, "account_only": EntryGroup(2, 1, None, math.nan, math.nan)}
    found = {"mlp one_lot": lot, "mlp account": account}
    assert script.group_problems({"mlp": groups}, found, {"mlp account": 1001.5}) == []


def test_two_durations_are_both_reported(folder, monkeypatch):
    p = fake_pipeline()
    p.pip_blocks.duration.durations = (1, 2)
    p.economic_intervals["mlp one_lot"] += (BlockInterval(2, 9.0, -7.0, 2.0, 0),)
    monkeypatch.setattr(economic_start, "Pipeline", lambda *args, **kwargs: p)
    assert script.main() == 0
    text = (folder / "results.md").read_text(encoding="utf-8")
    assert "blocks of 1, 2 weeks chosen on validation" in text
    rows = [row for row in titled_rows(text, "Block intervals") if row.startswith("mlp one_lot")]
    assert [row.split(" | ")[1] for row in rows] == ["1", "2"]


def test_every_tied_first_ranked_family_is_primary(folder, monkeypatch):
    criteria = [SimpleNamespace(family="mlp"), SimpleNamespace(family="boosting")]
    monkeypatch.setattr(script, "first_ranked_criteria", lambda p, series: (["mlp", "boosting"], criteria, {}))
    assert script.main() == 0
    rows = titled_rows((folder / "results.md").read_text(encoding="utf-8"), "Results")
    assert [row.split(" | ")[0] for row in rows if "| primary |" in row] == ["boosting one_lot", "mlp one_lot"]
