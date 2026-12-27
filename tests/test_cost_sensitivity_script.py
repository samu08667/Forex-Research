"""`scripts/cost_sensitivity.py` su simulazioni sintetiche: controlli bloccanti, file scritto e contenuto."""

import dataclasses
import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest
from synth import assert_stopped, stage, titled_cells
from trade_paths import DEFINED_MEAN, H4, LONG_P, MIN, NO_ROLLOVER, T, lane, signal_barriers

from forex_prediction import economic_start
from forex_prediction.account import load_volume_specs
from forex_prediction.paths import PROJECT_ROOT
from forex_prediction.validation_simulations import QuarterInputs, simulate_validation
from forex_prediction.version_choice import FAMILIES

_SPEC = importlib.util.spec_from_file_location(
    "cost_sensitivity_script", PROJECT_ROOT / "scripts" / "cost_sensitivity.py"
)
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)

SPECS = load_volume_specs()
SIGNALS = [T, T + 15 * MIN, T + 45 * MIN]
NAMES = [f"{family} {name}" for family in FAMILIES for name in ("one_lot", "account")]
# Valore atteso netto del primo segnale: (0,54 - 0,46) * 10 - 0,5 di costo = 0,3 pip. Entra a 0,2 pip in più e non a
# 0,5 né a 1,0: lì la posizione resta libera e il secondo segnale si aggiunge.
WEAK = [0.54, 0.46, 0.0]


def fake_pipeline(end=T + 2 * H4):
    """Il primo segnale della MLP è debole; con `end` corto l'ultimo trade resta senza uscita, quindi ignoto."""
    # distanze diverse, quindi volumi diversi nel conto
    barriers = signal_barriers(SIGNALS, distance=np.array([10.0, 5.0, 5.0]))
    mean = dataclasses.replace(DEFINED_MEAN, boundary_ms=T)
    touches = (T + 30 * MIN, T + 75 * MIN) if end > T + H4 else (T + 30 * MIN,)
    # la prima quotazione del segnale debole è diversa da quella degli altri: i due netti non coincidono
    path = lane(entry=((108_002, 108_004),), touches=touches, end=end)

    def simulations_with(extra):
        found = {}
        for family in FAMILIES:
            probabilities = np.array([WEAK if family == "mlp" else LONG_P, LONG_P, LONG_P])
            inputs = [QuarterInputs(np.arange(3), probabilities, mean)]
            found[family] = simulate_validation(family, path, barriers, inputs, NO_ROLLOVER, SPECS, extra)
        return found

    return SimpleNamespace(
        economic_simulations=simulations_with(0.0),
        economic_simulations_with=simulations_with,
        economic=SimpleNamespace(searchable_barriers=barriers),
    )


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Lo script su una `Pipeline` finta; `archive_metadata` è sostituita: la copia delle mutazioni non ha git."""
    output = tmp_path / "artifacts" / "issue64"
    monkeypatch.setattr(script, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(script, "OUTPUT", output)
    monkeypatch.setattr(economic_start, "archive_metadata", lambda: {"commit": "abc1234"})
    monkeypatch.setattr(economic_start, "Pipeline", lambda *args, **kwargs: fake_pipeline())
    monkeypatch.setattr(economic_start, "economic_test_stages", lambda p, expected: [stage("S23"), stage("S26")])
    return output


def account_columns(p, family):
    """Le colonne della serie del conto di `family` in una `Pipeline` finta."""
    sim, barriers = p.economic_simulations[family], p.economic.searchable_barriers
    return script.series_columns({family: sim}, barriers)[f"{family} account"]


def by_key(text, title):
    return {(row[0], row[1]): row[2:] for row in titled_cells(text, title)}


def test_the_header_says_what_was_measured(text, folder):
    for part in (
        "Revision abc1234.",
        "Command: `uv run python scripts/cost_sensitivity.py`.",
        "3 admitted signals per simulation",
        "Extra costs of 0.2, 0.5 and 1.0 pips",
        "retrospective and exploratory",
        "Checks passed: S23, S26; cost identity and non-negative half-spreads of the original trades.",
        "True by construction, so guards against programming errors and not evidence: zero extra cost equal to the "
        "original; common, removed and added trades adding up to the change of the total.",
        "EUR per extra pip is a mean per known trade; EUR at mean volume and Volume effect are totals.",
        "they do not move the final balance",
    ):
        assert part in text
    assert str(folder.parents[1]) not in text
    for signal in SIGNALS:
        for instant in (signal, signal + 1000):
            assert str(instant) not in text and str(np.datetime64(instant, "ms"))[11:19] not in text
    assert "108002" not in text and "216002" not in text


def test_every_table_has_the_six_series_and_the_three_costs(text):
    assert [row[0] for row in titled_cells(text, "Costs of the original trades (pips)")] == NAMES
    assert [row[0] for row in titled_cells(text, "Wait for the first quote")] == NAMES
    expected = [[name, cost] for name in NAMES for cost in ("0.2", "0.5", "1.0")]
    for title in ("Fixed trade list", "Replayed simulations", "Trades that change"):
        assert [row[:2] for row in titled_cells(text, title)] == expected
    assert [row[:2] for row in titled_cells(text, "Reasons for entries and skips")] == [
        [name, cost] for name in NAMES for cost in ("0.0", "0.2", "0.5", "1.0")
    ]
    weights = titled_cells(text, "Weight of the volumes, fixed list")
    assert [[row[0], row[3]] for row in weights] == [[f, c] for f in FAMILIES for c in ("0.2", "0.5", "1.0")]


def test_the_fixed_list_and_the_replay_stay_apart(text):
    fixed, replayed = by_key(text, "Fixed trade list"), by_key(text, "Replayed simulations")
    changes = by_key(text, "Trades that change")
    # a lista fissa restano gli stessi due trade, ciascuno con 0,5 pip in meno
    assert fixed["mlp one_lot", "0.5"][:3] == ["2", "2", "0"]
    assert float(fixed["mlp one_lot", "0.5"][5]) == pytest.approx(-1.0)
    # rifatta: il debole esce, entra il secondo segnale
    assert changes["mlp one_lot", "0.5"][:3] == ["1", "1", "1"]
    assert changes["mlp one_lot", "0.2"][:3] == ["2", "0", "0"]
    assert replayed["mlp one_lot", "0.5"][4] != fixed["mlp one_lot", "0.5"][4]
    assert replayed["mlp one_lot", "0.2"] == fixed["mlp one_lot", "0.2"]
    # i motivi sono quelli della rifatta: senza il debole nessun segnale trova la posizione aperta
    reasons = by_key(text, "Reasons for entries and skips")
    assert [reasons["mlp one_lot", cost][0] for cost in ("0.0", "0.2", "0.5", "1.0")] == ["1", "1", "0", "0"]
    for name in NAMES:
        for cost in ("0.2", "0.5", "1.0"):
            assert float(changes[name, cost][7]) == pytest.approx(float(replayed[name, cost][5]), abs=2e-4)


def test_replayed_columns_carry_the_cost_used_to_decide(folder, monkeypatch):
    compared = []
    original = script.list_change

    def spy(before, after):
        compared.append((before, after))
        return original(before, after)

    monkeypatch.setattr(script, "list_change", spy)
    assert script.main() == 0
    assert len(compared) == len(NAMES) * 3
    for k, (before, after) in enumerate(compared):
        extra = (0.2, 0.5, 1.0)[k % 3]
        assert before["cost_pips"].tolist() == [0.5] * 3
        assert after["cost_pips"].tolist() == pytest.approx([0.5 + extra] * 3)
        assert after["distance_pips"].tolist() == before["distance_pips"].tolist() == [10.0, 5.0, 5.0]
        if before["family"][0] == "mlp":  # il primo segnale vale 0,8 pip prima dei costi
            assert after["ev_long"][0] == pytest.approx(0.8 - after["cost_pips"][0])


def test_balances_and_weights_come_from_the_account(text):
    sims = fake_pipeline()
    originals = sims.economic_simulations["logistic"].account[0]
    replayed = sims.economic_simulations_with(1.0)["mlp"].account[0]
    fixed = by_key(text, "Fixed trade list")
    # il saldo a lista fissa è quello originale meno gli euro del costo extra
    change_eur = float(fixed["logistic account", "1.0"][7])
    assert change_eur < 0
    assert float(fixed["logistic account", "1.0"][8]) == pytest.approx(originals.balance_eur + change_eur, abs=0.011)
    assert by_key(text, "Replayed simulations")["mlp account", "1.0"][8] == f"{replayed.balance_eur:.2f}"
    assert fixed["logistic one_lot", "1.0"][6:] == ["-", "-", "-"]
    weight = titled_cells(text, "Weight of the volumes, fixed list")[2]
    assert weight[0] == "logistic" and float(weight[4]) + float(weight[5]) == pytest.approx(change_eur, abs=0.011)
    columns = account_columns(sims, "logistic")
    known = columns["known"]
    lots, rate = columns["volume_c"][known] / 100, columns["exit_mid2"][known] / 200_000
    assert len(set(lots.tolist())) > 1
    assert weight[1] == f"{lots.mean():.4f}"
    # il costo per lotto non dipende dal volume: l'effetto del volume resta quello del solo cambio d'uscita
    assert float(weight[4]) == pytest.approx(-1.0 * 10 * lots.mean() * (1 / rate).sum(), abs=0.006)


def test_an_unknown_outcome_stays_unknown_and_keeps_a_balance(folder, monkeypatch):
    short = fake_pipeline(end=T + 50 * MIN)
    monkeypatch.setattr(economic_start, "Pipeline", lambda *args, **kwargs: short)
    assert script.main() == 0
    text = (folder / "results.md").read_text(encoding="utf-8")
    row = by_key(text, "Fixed trade list")["logistic account", "0.2"]
    assert row[2] == "1" and row[4] == row[6] == "unknown"
    # il saldo toglie il costo del solo trade conosciuto: 0,2 pip da 10 USD per lotto, al cambio d'uscita
    columns = account_columns(short, "logistic")
    known = columns["known"]
    lots, rate = columns["volume_c"][known] / 100, columns["exit_mid2"][known] / 200_000
    cost = float((0.2 * 10 * lots / rate).sum())
    assert known.sum() == 1 and cost > 0.1
    balance = short.economic_simulations["logistic"].account[0].balance_eur
    assert float(row[8]) == pytest.approx(balance - cost, abs=0.006)


def test_a_failed_stage_stops_before_writing(folder, monkeypatch, capsys):
    monkeypatch.setattr(
        economic_start, "economic_test_stages", lambda p, expected: [stage("S23"), stage("S24", ok=False)]
    )
    assert_stopped(script, folder, capsys, "S24: osservato S24")


def test_a_replay_that_differs_at_zero_cost_stops(folder, monkeypatch, capsys):
    found = fake_pipeline()
    original = found.economic_simulations_with
    found.economic_simulations_with = lambda extra: original(extra or 0.1)
    monkeypatch.setattr(economic_start, "Pipeline", lambda *args, **kwargs: found)
    assert_stopped(script, folder, capsys, "logistic one_lot, simulazione rifatta a costo zero: colonne diverse")


def test_a_fixed_list_that_differs_at_zero_cost_stops(folder, monkeypatch, capsys):
    original = script.with_extra_cost
    monkeypatch.setattr(script, "with_extra_cost", lambda columns, extra: original(columns, extra or 0.1))
    assert_stopped(script, folder, capsys, "mlp account, lista fissa a costo zero: colonne diverse: net_eur, net_pips")


def test_a_broken_cost_identity_stops(folder, monkeypatch, capsys):
    original = script.trade_columns

    def wrong(period, sim, barriers):
        columns = original(period, sim, barriers)
        return columns | {"gross_pips": columns["gross_pips"] - 0.2}

    monkeypatch.setattr(script, "trade_columns", wrong)
    assert_stopped(script, folder, capsys, "logistic one_lot: movimento del mid meno spread diverso dal lordo")


@pytest.mark.parametrize(
    "field, series",
    [("common_change_pips", "logistic one_lot"), ("added_eur", "logistic account")],
)
def test_wrong_sums_stop_before_writing(folder, monkeypatch, capsys, field, series):
    original = script.list_change

    def wrong(before, after):
        change = original(before, after)
        value = getattr(change, field)
        return change if value is None else dataclasses.replace(change, **{field: value + 1e-3})

    monkeypatch.setattr(script, "list_change", wrong)
    assert_stopped(script, folder, capsys, f"{series}, 0.2 pip: variazione del totale")
