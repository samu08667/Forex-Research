"""`scripts/rule_comparison.py` su simulazioni sintetiche: controlli bloccanti, file scritto e contenuto."""

import dataclasses
import importlib.util
from types import SimpleNamespace

import numpy as np
import pytest
from synth import assert_stopped, ms, stage, titled_cells
from trade_paths import INSIDE, LONG_P, MIN, SHORT_P, T, lane, signal_barriers

from forex_prediction import economic_start
from forex_prediction.account import load_volume_specs
from forex_prediction.brier import TEST_END_MS
from forex_prediction.economic_test import economic_inputs
from forex_prediction.outcomes import Outcome
from forex_prediction.paths import PROJECT_ROOT
from forex_prediction.simple_rules import HOUR_MS
from forex_prediction.trade import ExpiryMean, rollover_instants
from forex_prediction.trading_calendar import Session
from forex_prediction.validation_simulations import simulate_validation
from forex_prediction.version_choice import FAMILIES

_SPEC = importlib.util.spec_from_file_location(
    "rule_comparison_script", PROJECT_ROOT / "scripts" / "rule_comparison.py"
)
script = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(script)

DAY = 24 * HOUR_MS
PERIOD = [ms("2024-05-12 00:00:00"), ms("2024-06-09 00:00:00")]  # quattro settimane intere, a cavallo di due mesi
DAYS = (0, 7, 21)  # giorni da T con segnali: la terza settimana resta vuota
# Ogni giorno: 10:00, 10:15 (posizione aperta per chi è entrato), 16:00 e 16:15 UTC.
SIGNALS = [T + d * DAY + at for d in DAYS for at in (0, 15 * MIN, 6 * HOUR_MS, 6 * HOUR_MS + 15 * MIN)]
BEFORE = T - 7 * DAY  # un segnale delle barriere prima del periodo: le righe non partono da zero
# Tocchi della soglia superiore: alle 10:30 dei primi due giorni e alle 16:05 di tutti; il resto scade.
TOUCHES = [T + d * DAY + 30 * MIN for d in DAYS[:2]] + [T + d * DAY + 365 * MIN for d in DAYS]
WEAK = [0.34, 0.33, 0.33]  # valore atteso negativo
DAILY = {
    "logistic": [LONG_P, WEAK, WEAK, WEAK],
    "boosting": [SHORT_P] * 4,  # le stesse scelte di «always short»
    "mlp": [WEAK, WEAK, LONG_P, SHORT_P],
}
RULES = ["always long", "always short", "short 16:00-16:59"]
SERIES = ["logistic", "boosting", "mlp", *RULES]
SPECS = load_volume_specs()


def daily_sessions():
    """Una sessione al giorno, dalle 21:00 alle 20:59 UTC: nessun trade attraversa il rollover."""
    return [Session(T + d * DAY - 13 * HOUR_MS, T + d * DAY + 11 * HOUR_MS - MIN) for d in range(25)]


def expiry_mean(pips=0.0, usable=1):
    return ExpiryMean(boundary_ms=TEST_END_MS, mean_pips=pips, usable=usable, total=1, weeks=1)


def fake_pipeline(daily=DAILY, sessions=None, mean=None, distance=10.0, entry=(INSIDE,)):
    """I tre modelli con le probabilità `daily`, ripetute ogni giorno; i fit non sono nell'ordine delle tabelle.

    `entry` è la prima quotazione del primo segnale.
    """
    barriers = signal_barriers([BEFORE, *SIGNALS], distance)
    ticks = lane(entry=entry, touches=TOUCHES, end=PERIOD[1] - MIN)
    sessions = sessions or daily_sessions()
    fits = {
        family: SimpleNamespace(
            spec=SimpleNamespace(key=family, version="base"),
            signal_ms=np.array(SIGNALS),
            probabilities=np.array(daily[family] * len(DAYS)),
        )
        for family in reversed(FAMILIES)
    }
    p = SimpleNamespace(
        economic_fits=fits,
        economic_expiry_means={"base": mean or expiry_mean()},
        economic=SimpleNamespace(ticks=ticks, sessions=sessions, searchable_barriers=barriers),
    )
    p.economic_simulations = original_simulations(p)
    return p


def original_simulations(p):
    """Le simulazioni originali, come in `Pipeline.economic_simulations_with`."""
    b = p.economic.searchable_barriers
    return {
        family: simulate_validation(
            family,
            p.economic.ticks,
            b,
            [economic_inputs(fit, b.signal_ms, p.economic_expiry_means[fit.spec.version])],
            rollover_instants(p.economic.sessions),
            SPECS,
        )
        for family, fit in p.economic_fits.items()
    }


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """Lo script su una `Pipeline` finta; `archive_metadata` è sostituita: la copia delle mutazioni non ha git."""
    output = tmp_path / "artifacts" / "issue65"
    monkeypatch.setattr(script, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(script, "OUTPUT", output)
    monkeypatch.setattr(script, "ECONOMIC_BOUNDARIES", PERIOD)
    monkeypatch.setattr(economic_start, "archive_metadata", lambda: {"commit": "abc1234"})
    monkeypatch.setattr(economic_start, "economic_test_stages", lambda p, expected: [stage("S23"), stage("S26")])
    use(monkeypatch, fake_pipeline())
    return output


def use(monkeypatch, p):
    monkeypatch.setattr(economic_start, "Pipeline", lambda *args, **kwargs: p)


def written(folder):
    assert script.main() == 0
    return (folder / "results.md").read_text(encoding="utf-8")


def by_series(text, title):
    return {row[0]: row[1:] for row in titled_cells(text, title)}


def test_the_header_says_what_was_measured(text, folder):
    for part in (
        "Revision abc1234.",
        "Command: `uv run python scripts/rule_comparison.py`.",
        "Sample: EUR/USD, 2024-05-12 to 2024-06-09 (UTC, end excluded), 12 admitted signals",
        "always long: LONG on signals from 00:00 to 24:00",
        "always short: SHORT on signals from 00:00 to 24:00",
        "short 16:00-16:59: SHORT on signals from 16:00 to 17:00",
        "10000 draws, seed 42, calendar blocks of 1, 2 and 4 weeks",
        "Expiry mean 0.0000 pips, lowest estimated cost 0.5000 pips",
        "retrospective and exploratory",
        "The primary economic decision does not change",
        "The period has 4 calendar weeks",
        "A rule always chooses its side on an eligible signal when the position is free, but the entry can still "
        "expire or be skipped",
        '"N/S" (not shown) marks a month with a single known trade, also when other outcomes of that month are unknown',
        "Checks passed: S23, S26;",
        "never outside the eligible signals.\nTrue by construction, so guards against programming errors and not "
        "evidence: curves ending at the sum of the known pips.",
    ):
        assert part in text
    assert str(folder.parents[1]) not in text and str(PROJECT_ROOT) not in text
    for signal in SIGNALS:
        for instant in (signal, signal + 1000):
            assert str(instant) not in text and str(np.datetime64(instant, "ms"))[11:19] not in text
    for price in ("108000", "108002", "1.0800", "216002"):
        assert price not in text


def test_the_lowest_cost_is_the_one_of_the_period(folder, monkeypatch):
    p = fake_pipeline(mean=expiry_mean(0.25))
    # il costo del segnale fuori dal periodo è il più basso di tutti e non conta
    p.economic.searchable_barriers.cost_pips[:3] = [0.125, 0.75, 0.375]
    p.economic_simulations = original_simulations(p)
    use(monkeypatch, p)
    assert "Expiry mean 0.2500 pips, lowest estimated cost 0.3750 pips" in written(folder)


def test_six_series_in_order_and_nine_comparisons(text):
    for title in ("Opportunities", "Results", "Time in the market"):
        assert [row[0] for row in titled_cells(text, title)] == SERIES
    assert [row[:2] for row in titled_cells(text, "Results by entry month")] == [
        [month, name] for month in ("2024-05", "2024-06") for name in SERIES
    ]
    blocks = [["1", "4"], ["2", "2"], ["4", "1"]]
    assert [row[:3] for row in titled_cells(text, "Mean net pips per trade")] == [
        [name, *b] for name in SERIES for b in blocks
    ]
    assert [row[:5] for row in titled_cells(text, "Models against rules")] == [
        [model, rule, quantity, *b]
        for model in FAMILIES
        for rule in RULES
        for quantity in ("mean per trade", "total")
        for b in blocks
    ]
    assert "short at 16:00" not in text


def test_opportunities_count_the_eligible_signals_of_each_rule(text):
    found = by_series(text, "Opportunities")
    assert found["logistic"] == ["12", "9", "6", "0", "0", "3"]
    assert found["mlp"] == ["12", "12", "6", "0", "0", "6"]
    assert found["always long"] == found["always short"] == ["12", "9", "0", "0", "0", "9"]
    assert found["short 16:00-16:59"] == ["6", "6", "0", "0", "0", "6"]


def test_results_and_time_in_the_market(text):
    results = by_series(text, "Results")
    # ingressi, long, short, conosciuti, ignoti, settimane con un trade conosciuto
    assert results["logistic"][:6] == ["3", "3", "0", "3", "0", "3"]
    assert results["mlp"][:6] == ["6", "3", "3", "6", "0", "3"]
    assert results["short 16:00-16:59"][:6] == ["6", "0", "6", "6", "0", "3"]
    p = fake_pipeline()
    for family in FAMILIES:
        sim = p.economic_simulations[family].one_lot[0]
        assert results[family][6:8] == [f"{sim.mean_net_pips:.4f}", f"{sim.total_net_pips:.4f}"]
        curve = script.one_lot_curve(p.economic.ticks, sim.trades, PERIOD[0], PERIOD[1] - 1)
        assert results[family][8] == f"{script.max_drawdown(curve).depth:.4f}"
    # al rialzo ogni perdita si recupera con il tocco dopo; chi vende comincia in perdita e non torna mai a zero
    assert [results[name][9:] for name in RULES[:2]] == [["yes", "0"], ["no", "0"]]
    # due trade fino al tocco dopo mezz'ora e uno di quattro ore, su 25 sessioni di 23 ore e 59 minuti
    assert by_series(text, "Time in the market")["logistic"] == ["3", "5.0", "599.6", "0.8", "1.7"]


def test_comparisons_are_model_minus_rule(text):
    results = by_series(text, "Results")
    for model, rule, quantity, _, _, difference, *_ in titled_cells(text, "Models against rules"):
        column = 6 if quantity == "mean per trade" else 7
        expected = float(results[model][column]) - float(results[rule][column])
        assert float(difference) == pytest.approx(expected, abs=1.1e-4)
        assert (abs(expected) < 1e-9) == (model == "boosting" and rule == "always short")


def test_months_and_intervals_belong_to_their_series(text):
    months, results = titled_cells(text, "Results by entry month"), by_series(text, "Results")
    for name in SERIES:
        own = [row for row in months if row[1] == name]
        assert sum(int(row[2]) for row in own) == int(results[name][0])
        if name == "logistic":  # a giugno ha un solo trade: il suo risultato non si scrive
            assert own[1] == ["2024-06", "logistic", "1", "0", "N/S", "N/S"]
        else:
            assert sum(float(row[4]) for row in own) == pytest.approx(float(results[name][7]), abs=2e-4)
        intervals = [row for row in titled_cells(text, "Mean net pips per trade") if row[0] == name]
        assert [row[3:5] for row in intervals] == [[results[name][3], results[name][6]]] * 3


def test_a_side_without_an_entry_is_not_counted(folder, monkeypatch):
    # la prima quotazione delle 10:00 del primo giorno è già sulla soglia: la direzione è scelta ma l'ingresso scade, e
    # chi vuole entra alle 10:15
    use(monkeypatch, fake_pipeline(entry=((108_099, 108_101),)))
    text = written(folder)
    opportunities, results = by_series(text, "Opportunities"), by_series(text, "Results")
    assert [opportunities[name][3] for name in SERIES] == ["1", "1", "0", "1", "1", "0"]
    # ingressi, long e short: gli scaduti non contano in nessuna delle tre colonne
    assert {name: results[name][:3] for name in SERIES} == {
        "logistic": ["2", "2", "0"],
        "boosting": ["9", "0", "9"],
        "mlp": ["6", "3", "3"],
        "always long": ["9", "9", "0"],
        "always short": ["9", "0", "9"],
        "short 16:00-16:59": ["6", "0", "6"],
    }


def test_opposite_rules_are_long_then_short(text):
    results = by_series(text, "Results")
    [row] = titled_cells(text, "Always long against always short")
    assert row[:4] == ["9", "9", "9", "9"]
    combined = float(results["always long"][7]) + float(results["always short"][7])
    assert float(row[7]) == pytest.approx(combined, abs=1.1e-4)
    # stesse quotazioni nelle due direzioni: il mid si annulla e restano 0,2 pip di spread per ognuno dei 18 trade
    assert row[4:6] == ["0.0000", "3.6000"]
    assert float(row[7]) == pytest.approx(-3.6 - float(row[6]), abs=1.1e-4)


def test_opposite_table_receives_long_first(folder, monkeypatch):
    received = []
    original = script.opposite_rules

    def spy(long, short):
        received.extend((long["family"][0], short["family"][0]))
        return original(long, short)

    monkeypatch.setattr(script, "opposite_rules", spy)
    assert script.main() == 0
    assert received == ["always long", "always short"]


def test_an_unknown_outcome_stays_unknown(folder, monkeypatch):
    # l'ultimo giorno la sessione chiude alle 12:00: i trade delle 10:00, che scadono alle 14:00, attraversano il
    # rollover e restano senza netto; la MLP e la regola oraria non ne hanno
    sessions = daily_sessions()
    sessions[21] = Session(sessions[21].open_ms, T + 21 * DAY + 2 * HOUR_MS)
    use(monkeypatch, fake_pipeline(sessions=sessions))
    text = written(folder)
    results = by_series(text, "Results")
    assert results["always long"][3:6] == ["8", "1", "3"] and results["always long"][7] == "unknown"
    assert results["logistic"][3:6] == ["2", "1", "2"] and results["logistic"][10] == "1"
    assert results["mlp"][4] == "0" and results["mlp"][7] != "unknown"
    readings = {(row[0], row[1], row[2]): row[5:] for row in titled_cells(text, "Models against rules")}
    assert readings["mlp", "always long", "total"][0] == "unknown"
    assert readings["mlp", "always long", "total"][4] == "incomplete"
    assert readings["mlp", "always long", "mean per trade"][4] != "incomplete"
    assert readings["mlp", "short 16:00-16:59", "total"][4] != "incomplete"


def test_a_model_without_entries_leaves_the_mean_incomplete(folder, monkeypatch):
    use(monkeypatch, fake_pipeline(daily=DAILY | {"logistic": [WEAK] * 4}))
    text = written(folder)
    assert by_series(text, "Results")["logistic"] == [*["0"] * 6, "undefined", "0.0000", "0.0000", "-", "0"]
    readings = {(row[0], row[1], row[2]): row[9] for row in titled_cells(text, "Models against rules")}
    assert readings["logistic", "always long", "mean per trade"] == "incomplete"
    assert readings["logistic", "always long", "total"] != "incomplete"


def test_a_failed_stage_stops_before_writing(folder, monkeypatch, capsys):
    monkeypatch.setattr(
        economic_start, "economic_test_stages", lambda p, expected: [stage("S23"), stage("S24", ok=False)]
    )
    assert_stopped(script, folder, capsys, "S24: osservato S24")


def test_different_expiry_means_stop(folder, monkeypatch, capsys):
    p = fake_pipeline()
    p.economic_fits["mlp"].spec.version = "trend"
    p.economic_expiry_means["trend"] = expiry_mean(0.125)
    p.economic_simulations = original_simulations(p)
    use(monkeypatch, p)
    assert_stopped(script, folder, capsys, "mlp: media a scadenza diversa da logistic")


def test_different_signals_stop(folder, monkeypatch, capsys):
    p = fake_pipeline()
    fit = p.economic_fits["boosting"]
    fit.signal_ms, fit.probabilities = fit.signal_ms[:-1], fit.probabilities[:-1]
    p.economic_simulations = original_simulations(p)
    use(monkeypatch, p)
    assert_stopped(script, folder, capsys, "boosting: segnali diversi da logistic")


def test_an_undefined_expiry_mean_stops(folder, monkeypatch, capsys):
    use(monkeypatch, fake_pipeline(mean=expiry_mean(float("nan"), usable=0)))
    assert_stopped(script, folder, capsys, "logistic: media a scadenza indefinita")


def swapped_sessions():
    first, second, *others = daily_sessions()
    return [second, first, *others]


def overlapping_sessions():
    first, second, *others = daily_sessions()
    return [Session(first.open_ms, second.open_ms + MIN), second, *others]


@pytest.mark.parametrize("sessions", [swapped_sessions, overlapping_sessions])
def test_sessions_out_of_order_or_overlapping_stop(folder, monkeypatch, capsys, sessions):
    use(monkeypatch, fake_pipeline(sessions=sessions()))
    assert_stopped(script, folder, capsys, "sessioni non ordinate o sovrapposte")


def test_a_different_model_trade_stops_before_the_rules(folder, monkeypatch, capsys):
    p = fake_pipeline()
    sim = p.economic_simulations["mlp"]
    [one_lot] = sim.one_lot
    trades = [*one_lot.trades[:-1], dataclasses.replace(one_lot.trades[-1], net_pips=1.0)]
    p.economic_simulations["mlp"] = dataclasses.replace(sim, one_lot=[dataclasses.replace(one_lot, trades=trades)])
    use(monkeypatch, p)
    monkeypatch.setattr(script, "rule_probabilities", lambda *args: pytest.fail("regola simulata prima dei modelli"))
    assert_stopped(script, folder, capsys, "mlp: trade rifatti diversi dagli originali: net_pips")


def test_an_expiry_mean_beyond_the_cost_stops(folder, monkeypatch, capsys):
    # 0,6 pip contro 0,5 di costo: fuori dall'ora la regola oraria compra alle 10:00 di ogni giorno, e alle 10:15 la
    # posizione è ancora aperta
    use(monkeypatch, fake_pipeline(mean=expiry_mean(0.6)))
    assert_stopped(script, folder, capsys, "short 16:00-16:59: 3 scelte fuori dai segnali idonei")


def test_a_refused_side_stops(folder, monkeypatch, capsys):
    use(monkeypatch, fake_pipeline(distance=0.4))  # distanza sotto il costo di 0,5 pip
    assert_stopped(script, folder, capsys, "always long: 12 segnali idonei a posizione libera senza il lato richiesto")


def test_a_rule_on_the_opposite_side_stops(folder, monkeypatch, capsys):
    original = script.rule_probabilities

    def reversed_long(rule, signal_ms):
        found = original(rule, signal_ms)
        return found[:, [Outcome.LOWER, Outcome.UPPER, Outcome.EXPIRY]] if rule == "always long" else found

    monkeypatch.setattr(script, "rule_probabilities", reversed_long)
    # vende a ogni segnale a posizione libera, nove su dodici: la direzione c'è, ma è quella sbagliata
    assert_stopped(script, folder, capsys, "always long: 9 segnali idonei a posizione libera senza il lato richiesto")


def test_a_curve_that_does_not_end_at_the_total_stops(folder, monkeypatch, capsys):
    original = script.one_lot_curve

    def wrong(*args):
        curve = original(*args)
        return dataclasses.replace(curve, value=curve.value + 2e-6)

    monkeypatch.setattr(script, "one_lot_curve", wrong)
    assert_stopped(script, folder, capsys, "always short: la curva non finisce sulla somma dei pip conosciuti")
