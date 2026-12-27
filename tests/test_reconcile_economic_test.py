"""Fasi S23-S26: resoconto finale del test economico (issue #13).

Valori sintetici: segnali di `world()` con il test economico sul terzo periodo (S23), un candidato simulato su un
percorso di tick a una corsia di `trade_paths` (S24-S26), intervalli e durate dei blocchi inventati (S26). I confini
del test economico della fase sono sostituiti con quelli sintetici (`ECONOMIC_BOUNDARIES` del modulo delle fasi).
"""

import copy
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from synth import world
from trade_paths import DEFINED_MEAN, LONG_P, MIN, NO_ROLLOVER, T, lane, signal_barriers

from forex_prediction.account import INITIAL_BALANCE_EUR, commission_cents, load_volume_specs
from forex_prediction.blocks import BlockInterval, CheckOutcome, DependenceCheck, DurationChoice
from forex_prediction.brier import training_set
from forex_prediction.candidate_models import QuarterModel
from forex_prediction.candidates import Candidates
from forex_prediction.drawdown import Curve
from forex_prediction.predictive_test import ModelSpec, PredictiveFit
from forex_prediction.reconcile import Pipeline, default_stages, fmt
from forex_prediction.reconcile import economic_test as stages_module
from forex_prediction.reconcile.cli import ISSUES, report_title
from forex_prediction.reconcile.core import DAY, H4
from forex_prediction.reconcile.economic_test import economic_counts, economic_curves, economic_test_stages
from forex_prediction.validation_simulations import QuarterInputs, simulate_validation
from forex_prediction.version_choice import FAMILIES
from forex_prediction.walkforward import iso_utc
from forex_prediction.windows import commission_pips

# ---- S23 -----------------------------------------------------------------------------------------------

BOUNDS = [10 * DAY, 20 * DAY, 30 * DAY]  # sintetico: il test economico è il terzo periodo di `world()`
PERIOD = BOUNDS[1:]


def _s23_parts():
    """`Pipeline` economica finta sui segnali di `world(BOUNDS)`, tutti ammessi, e i tre fit sul terzo periodo."""
    features, outcomes = world(BOUNDS, lag=H4)
    n = len(outcomes.signal_ms)
    economic = Pipeline("non-usato", end_ms=PERIOD[1])
    economic.outcomes, economic.features = outcomes, features
    economic.cands = Candidates(outcomes.signal_ms, np.zeros(n, dtype=np.uint8), None)
    economic.exceptions, economic.excluded_signals = [], set()
    economic.ticks = economic.sessions = "non-usati"
    period = outcomes.signal_ms >= PERIOD[0]
    k = int(period.sum())
    fits = {
        family: PredictiveFit(
            ModelSpec(family, family, "base", "candidate", ("x",), {"c": 0.1}),
            training_set(outcomes, PERIOD[0]),
            outcomes.signal_ms[period],
            outcomes.outcome[period].astype(np.int64),
            np.full((k, 3), 1 / 3),
            QuarterModel(family, "base", PERIOD[0], PERIOD[1], lambda X: np.full((len(X), 3), 1 / 3)),
        )
        for family in FAMILIES
    }
    return economic, fits


def _period_values():
    """Ammessi, primo e ultimo segnale ed esiti del terzo periodo, calcolati qui dagli esiti di `world()`."""
    economic, _ = _s23_parts()
    o = economic.outcomes
    period = o.signal_ms >= PERIOD[0]
    signals = o.signal_ms[period]
    return {
        "admitted": int(period.sum()),
        "first_last": [iso_utc(signals[0]), iso_utc(signals[-1])],
        "outcomes": [int((o.outcome[period] == k).sum()) for k in (0, 1, 2, -1)],
    }


SYNTHETIC_SIGNALS = {  # sintetici: conteggi dei 60 segnali di `world()` nel terzo periodo, come in S21
    "reasons": {"grid": 60, "calendar": 0, "h4": 0, "m15": 0, "threshold": 0, "admitted": 60},
    "calendar": {"documented": 0, "unverifiable": 0, "empty_bars": 0},
    "counts": {
        "evaluable": 60,
        "outcomes": [22, 17, 21],
        "indeterminate": 0,
        "first_quote": 0,
        "first_quote_share": 0.0,
    },
    "training": {"n": 119, "counts": [43, 38, 38], "pending": 1},
    "models": {family: [family, "base", 119, 60] for family in FAMILIES},
}


def _s23(monkeypatch, change=None, gaps=(), dev_problems=(), drop=False, error=None):
    """S23 su `Pipeline` finte; `change` altera gli attesi, `gaps` sono le lacune non elencate trovate,
    `dev_problems` le differenze della fetta predittiva, `drop` toglie l'ultimo segnale previsto del boosting."""
    economic, fits = _s23_parts()
    if drop:
        fits["boosting"] = dataclasses.replace(fits["boosting"], signal_ms=fits["boosting"].signal_ms[:-1])
    monkeypatch.setattr(stages_module, "ECONOMIC_BOUNDARIES", PERIOD)
    monkeypatch.setattr(stages_module, "find_unlisted_gaps", lambda ticks, sessions, exceptions: list(gaps))
    calls = []
    monkeypatch.setattr(stages_module, "dev_slice_problems", lambda dev, test: calls.append(test) or list(dev_problems))

    class Fake(Pipeline):
        predictive = "pipeline-predittiva"

        @property
        def economic(self):
            if error is not None:
                raise error
            return economic

        economic_fits = fits

    e = {"economic_signals": copy.deepcopy(SYNTHETIC_SIGNALS) | _period_values()}
    if change:
        change(e)
    stage = economic_test_stages(Fake("non-usato"), e)[0]()
    assert calls in ([economic], [])  # la fetta di sviluppo si confronta con la `Pipeline` economica
    return stage


def test_s23_passes_with_the_expected_values(monkeypatch):
    stage = _s23(monkeypatch)
    assert stage.id == "S23" and stage.ok, stage.drilldown()
    assert stage.report.startswith("## Modelli e segnali del test economico")
    assert "| boosting | boosting | base | {'c': 0.1} | 119 | [43, 38, 38] | 60 |" in stage.report


def test_s23_detail_names_the_differing_value(monkeypatch):
    def change(e):
        e["economic_signals"]["counts"]["evaluable"] = 61
        e["economic_signals"]["models"]["mlp"][2] = 120

    stage = _s23(monkeypatch, change)
    assert not stage.ok
    assert stage.drilldown().split("\n")[:2] == [
        "conteggi evaluable: osservato 60, atteso 61 (differenza -1)",
        "modello mlp: osservato ['mlp', 'base', 119, 60], atteso ['mlp', 'base', 120, 60]",
    ]


def test_s23_fails_on_an_unlisted_gap_after_the_test_end(monkeypatch):
    before = (PERIOD[0] - DAY, PERIOD[0] - DAY + 3_600_000)  # nel test predittivo: la controlla S21
    after = (PERIOD[0] + DAY, PERIOD[0] + DAY + 3_600_000)
    assert _s23(monkeypatch, gaps=[before]).ok
    stage = _s23(monkeypatch, gaps=[before, after])
    assert not stage.ok and "anomalie 1" in stage.observed
    assert f"lacuna non elencata nel test economico: {fmt(after[0])} - {fmt(after[1])}" in stage.drilldown()
    assert fmt(before[0]) not in stage.drilldown()


def test_s23_fails_on_a_predictive_slice_difference_and_a_missing_prediction(monkeypatch):
    stage = _s23(monkeypatch, dev_problems=["outcomes.outcome: primo segnale diverso"])
    assert not stage.ok and "outcomes.outcome: primo segnale diverso" in stage.drilldown()
    stage = _s23(monkeypatch, drop=True)
    assert not stage.ok and "boosting: 59 segnali previsti su 60 emessi nel periodo" in stage.drilldown()


def test_s23_without_expected_key_fails_but_prints_the_table(monkeypatch):
    stage = _s23(monkeypatch, lambda e: e.pop("economic_signals"))
    assert not stage.ok
    detail = stage.drilldown()
    assert "valori attesi dei segnali del test economico assenti da expected_issue2.json" in detail
    assert "| ammessi | 60 |" in detail


# ---- S24-S26: un candidato su un percorso a una corsia ---------------------------------------------------

SPECS = load_volume_specs()
FIRST_MS = T - 1000  # primo tick di `lane()`


def _sim(rollovers=NO_ROLLOVER):
    """Un segnale long a T con tocco della soglia superiore a T + 30 min; un rollover a T + 12 min lo rende
    sconosciuto. Restituisce i tick e la simulazione."""
    ticks = lane(touches=(T + 30 * MIN,))
    barriers = signal_barriers([T])
    inputs = QuarterInputs(np.array([0], dtype=np.int64), np.array([LONG_P]), DEFINED_MEAN)
    return ticks, simulate_validation("logistic", ticks, barriers, [inputs], rollovers, SPECS)


def _economic(rollovers=NO_ROLLOVER, ranking=((1, "logistic", 0.5),), families=("logistic",)):
    """`Pipeline` finta: la simulazione di `_sim` per ogni famiglia di `families`, durate e intervalli sintetici
    (uguali per famiglia), la classifica `ranking` e un candidato per famiglia. Restituisce anche tick e confini."""
    ticks, sim = _sim(rollovers)
    intervals = {}
    for family in families:
        intervals[f"{family} one_lot"] = (BlockInterval(1, 9.0, 1.5, 12.0, 3),)
        intervals[f"{family} account"] = (BlockInterval(1, 8.0, -0.5, 11.0, 3),)

    class Fake(Pipeline):
        economic = SimpleNamespace(ticks=ticks)
        economic_simulations = {family: sim for family in families}
        economic_intervals = intervals
        pip_blocks = SimpleNamespace(
            duration=DurationChoice((DependenceCheck(1, 0.1, (), 10, 0.3, CheckOutcome.INDEPENDENT),), (1,), False)
        )
        predictive_test = SimpleNamespace(ranking=list(ranking))
        model_specs = tuple(ModelSpec(f, f, "base", "candidate", ("x",), {"c": 0.1}) for f in FAMILIES)

    return Fake("non-usato"), sim, ticks, [FIRST_MS, int(ticks.utc_ms[-1]) + 1]


def _run(monkeypatch, stage_index, expected, **kwargs):
    p, _, _, bounds = _economic(**kwargs)
    monkeypatch.setattr(stages_module, "ECONOMIC_BOUNDARIES", bounds)
    return economic_test_stages(p, expected)[stage_index]()


def _counts_expected(sim):
    """Attesi di S24 scritti dai campi della vita del trade sintetica, senza le funzioni in prova."""
    (life,) = sim.one_lot[0].trades
    (trade,) = sim.account[0].trades
    return {
        "one_lot": {"total": [1, 1, 0, round(life.net_pips, 4)]},
        "account": {
            "total": [1, 1, 0, round(trade.net_pips, 4)],
            "unverified_balance": 0,
            "losses_over_limit": 0,
            "balance_eur": round(INITIAL_BALANCE_EUR + trade.net_eur, 2),
        },
        "comparison": {"total": [1, 0, 0], "reasons": {"account": {}, "one_lot": {}}},
        "expiry_note": "una sola settimana",
        "commissions": {
            "one_lot_pips": round(life.commission_pips, 4),
            "account_eur": round(trade.commission_eur, 2),
        },
        "rollovers": {"one_lot": [0, 0], "account": [0, 0]},
    }


def test_economic_counts_of_one_period():
    _, sim = _sim()
    assert economic_counts(sim) == _counts_expected(sim)


def test_economic_counts_report_a_crossed_rollover_with_unknown_swap():
    _, sim = _sim(np.array([T + 12 * MIN], dtype=np.int64))
    counts = economic_counts(sim)
    assert counts["rollovers"] == {"one_lot": [1, 1], "account": [1, 1]}
    assert counts["one_lot"]["total"] == [1, 0, 1, "nan"]


def test_economic_counts_reject_more_than_one_period():
    _, sim = _sim()
    twice = dataclasses.replace(sim, one_lot=sim.one_lot * 2, account=sim.account * 2, signal_ms=sim.signal_ms * 2)
    with pytest.raises(ValueError, match="un solo periodo, trovati 2"):
        economic_counts(twice)


def test_s24_passes_with_the_expected_values(monkeypatch):
    _, sim = _sim()
    stage = _run(monkeypatch, 1, {"economic_simulations": {"logistic": _counts_expected(sim)}})
    assert stage.id == "S24" and stage.ok, stage.drilldown()
    assert stage.report.startswith("## Sei simulazioni del test economico")


def test_s24_detail_names_the_differing_value(monkeypatch):
    _, sim = _sim()
    counts = _counts_expected(sim)
    counts["rollovers"]["account"] = [1, 1]
    stage = _run(monkeypatch, 1, {"economic_simulations": {"logistic": counts}})
    assert not stage.ok
    assert stage.drilldown().split("\n")[:2] == [
        "logistic account: rollover attraversati: osservato 0, atteso 1 (differenza -1)",
        "logistic account: trade con swap sconosciuto: osservato 0, atteso 1 (differenza -1)",
    ]


def test_s24_without_expected_key_fails_but_prints_the_table(monkeypatch):
    stage = _run(monkeypatch, 1, {})
    assert not stage.ok
    assert "valori attesi delle sei simulazioni del test economico assenti" in stage.drilldown()
    assert "| logistic | lotto fisso | 1 | 1 | 0 |" in stage.drilldown()


def _drawdowns_expected(monkeypatch):
    """Attesi di S25 dai valori di `max_drawdown` sulle curve: il test controlla il confronto, non la curva."""
    p, _, _, bounds = _economic()
    monkeypatch.setattr(stages_module, "ECONOMIC_BOUNDARIES", bounds)
    return stages_module.drawdown_values(economic_curves(p.economic.ticks, p.economic_simulations, bounds))


def test_drawdown_values_of_the_synthetic_trade(monkeypatch):
    values = _drawdowns_expected(monkeypatch)
    # il long entra a T + 1000 al bid 108_000 contro l'ask 108_002 (−0,2 pip lordi, mid2 216_002) meno le due
    # commissioni: è il minimo; il picco è il primo punto (zero) e il recupero il tocco a T + 30 min
    depth = round(0.2 + 2 * commission_pips(216_002), 4)
    hours = round((T + 30 * MIN - FIRST_MS) / 3_600_000, 4)
    assert values["logistic one_lot"] == {
        "pips": [depth, fmt(FIRST_MS), fmt(T + 1000), fmt(T + 30 * MIN), hours, False],
        "uncovered": [0, 0.0],
    }
    # conto: al tick d'ingresso −2 punti × volume / 100 diviso per l'EUR/USD 216_002 / 200_000, meno apertura e
    # chiusura stimata 2 × commission_cents(volume) / 100; picco il primo punto (1.000 €), stesso minimo e recupero.
    # La percentuale è sul picco di 1.000 €: euro / 1.000 × 100.
    (trade,) = _sim()[1].account[0].trades
    loss_eur = 2 * trade.volume_c / 100 / (216_002 / 200_000) + 2 * commission_cents(trade.volume_c) / 100
    instants = [fmt(FIRST_MS), fmt(T + 1000), fmt(T + 30 * MIN), hours, False]
    assert values["logistic account"] == {
        "eur": [round(loss_eur, 2), *instants],
        "percent": [round(loss_eur / 1000 * 100, 4), *instants],
        "uncovered": [0, 0.0],
    }


def test_drawdown_values_without_a_drop_and_still_open():
    # valori sintetici: una curva che sale sempre (nessun calo) e una che non torna al picco 5
    t = np.arange(4, dtype=np.int64) * 3_600_000
    values = stages_module.drawdown_values(
        {
            "logistic one_lot": Curve(t[:3], np.array([0.0, 1.0, 2.0]), []),
            "boosting one_lot": Curve(t, np.array([0.0, 5.0, 1.0, 3.0]), [(int(t[2]), int(t[2]) + 1_800_000)]),
        }
    )
    assert values == {
        "logistic one_lot": {"pips": [0.0, "-", "-", "non applicabile", 0.0, False], "uncovered": [0, 0.0]},
        # picco a t1, minimo a t2, ancora aperto con il tempo fino all'ultimo punto t3: due ore; il tratto scoperto
        # dopo il minimo rende incerto il recupero
        "boosting one_lot": {
            "pips": [4.0, fmt(int(t[1])), fmt(int(t[2])), "ancora aperto", 2.0, True],
            "uncovered": [1, 0.5],
        },
    }


def test_s25_passes_with_the_expected_values(monkeypatch):
    stage = _run(monkeypatch, 2, {"economic_drawdowns": _drawdowns_expected(monkeypatch)})
    assert stage.id == "S25" and stage.ok, stage.drilldown()
    assert stage.report.startswith("## Drawdown e tempo di recupero")
    assert "### Copertura incompleta" in stage.report
    assert "Nessun tratto scoperto" in stage.report


def test_s25_detail_names_the_differing_value(monkeypatch):
    expected = _drawdowns_expected(monkeypatch)
    expected["logistic account"]["uncovered"] = [1, 0.5]
    stage = _run(monkeypatch, 2, {"economic_drawdowns": expected})
    assert not stage.ok
    assert stage.drilldown().split("\n")[:2] == [
        "logistic account copertura: tratti scoperti: osservato 0, atteso 1 (differenza -1)",
        "logistic account copertura: durata scoperta (ore): osservato 0.0, atteso 0.5 (differenza -0.5)",
    ]


def test_s25_lists_the_uncovered_stretch_of_an_unknown_result(monkeypatch):
    rollovers = np.array([T + 12 * MIN], dtype=np.int64)
    p, sim, _, bounds = _economic(rollovers)
    monkeypatch.setattr(stages_module, "ECONOMIC_BOUNDARIES", bounds)
    stage = economic_test_stages(p, {})[2]()
    (life,) = sim.one_lot[0].trades
    assert "### Copertura incompleta" in stage.report and "Nessun tratto scoperto" not in stage.report
    assert f"logistic one_lot: {fmt(life.entry.ms)} - {fmt(life.busy_until_ms)}" in stage.report
    assert "valori attesi dei drawdown del test economico assenti" in stage.drilldown()


def test_s25_fails_when_the_curve_ends_off_the_final_balance(monkeypatch):
    p, sim, _, bounds = _economic()
    monkeypatch.setattr(stages_module, "ECONOMIC_BOUNDARIES", bounds)
    off = dataclasses.replace(sim.account[0], balance_eur=sim.account[0].balance_eur + 1e-6)
    p.economic_simulations = {"logistic": dataclasses.replace(sim, account=[off])}
    curves = economic_curves(p.economic.ticks, {"logistic": sim}, bounds)
    stage = economic_test_stages(p, {"economic_drawdowns": stages_module.drawdown_values(curves)})[2]()
    assert not stage.ok and "anomalie 1" in stage.observed
    assert "logistic account: valore finale della curva" in stage.drilldown()


def _criteria_expected(sim):
    """Attesi di S26 per la serie sintetica: un conosciuto in un solo blocco, quindi evidenza insufficiente."""
    (life,) = sim.one_lot[0].trades
    (trade,) = sim.account[0].trades
    return {
        "first_ranked": ["logistic"],
        "intervals": {
            "logistic one_lot": [[1, 9.0, 1.5, 12.0, 3]],
            "logistic account": [[1, 8.0, -0.5, 11.0, 3]],
        },
        "weeks": {"logistic one_lot": [1, 1], "logistic account": [1, 1]},
        "total_weeks": 1,
        # un trade conosciuto: 5 % di 1 arrotondato per eccesso esclude 1 trade e non resta nulla
        "criteria": {"logistic": ["evidenza insufficiente", 1, 1, 1, 0.0, "non può sostenere un vantaggio"]},
    }


def test_s26_passes_with_the_expected_values(monkeypatch):
    _, sim = _sim()
    stage = _run(monkeypatch, 3, {"economic_criteria": _criteria_expected(sim)})
    assert stage.id == "S26" and stage.ok, stage.drilldown()
    assert stage.report.startswith("## Criteri economici dei primi classificati")
    assert "| logistic one_lot | 1 | 1 | 1 | 1 | 9.0000 | 1.5000 | 12.0000 | 3 |" in stage.report
    assert "| logistic | evidenza insufficiente | 1 | 1 | 1 | 0.0000 | non può sostenere un vantaggio |" in stage.report


def test_s26_detail_names_the_differing_value(monkeypatch):
    _, sim = _sim()
    expected = _criteria_expected(sim)
    expected["intervals"]["logistic account"] = [[1, 8.0, -0.4, 11.0, 3]]
    expected["first_ranked"] = ["logistic", "mlp"]
    stage = _run(monkeypatch, 3, {"economic_criteria": expected})
    assert not stage.ok
    assert stage.drilldown().split("\n")[:2] == [
        "primi classificati: osservato ['logistic'], atteso ['logistic', 'mlp']",
        "intervallo logistic account 1 settimana: osservato [1, 8.0, -0.5, 11.0, 3], atteso [1, 8.0, -0.4, 11.0, 3]",
    ]


def test_s26_evaluates_every_family_tied_at_first_place(monkeypatch):
    tie = ((1, "boosting", 0.5), (1, "logistic", 0.5), (3, "mlp", 0.6))
    stage = _run(monkeypatch, 3, {}, ranking=tie, families=("logistic", "boosting"))
    assert "| boosting | evidenza insufficiente |" in stage.report
    assert "| logistic | evidenza insufficiente |" in stage.report
    assert "| mlp |" not in stage.report  # terzo posto: non è un primo classificato
    assert "valori attesi dei criteri economici assenti da expected_issue2.json" in stage.drilldown()


def test_s26_fails_on_a_first_ranked_key_without_a_candidate(monkeypatch):
    stage = _run(monkeypatch, 3, {}, ranking=((1, "logistic trend", 0.5), (2, "logistic", 0.6)))
    assert stage.id == "S26" and not stage.ok
    message = "primi classificati senza un candidato in model_specs: ['logistic trend']"
    assert stage.observed == f"ValueError: {message}" and stage.drilldown() == message


def test_economic_curves_start_at_the_boundary_and_end_at_the_last_tick():
    ticks, sim = _sim()
    last = int(ticks.utc_ms[-1])
    curves = economic_curves(ticks, {"logistic": sim}, [FIRST_MS, last + 1])
    assert list(curves) == ["logistic one_lot", "logistic account"]
    (life,) = sim.one_lot[0].trades
    one_lot, account = curves.values()
    assert (one_lot.utc_ms[0], one_lot.value[0], one_lot.utc_ms[-1]) == (FIRST_MS, 0.0, last)
    assert one_lot.value[-1] == life.net_pips
    assert (account.value[0], account.value[-1]) == (INITIAL_BALANCE_EUR, sim.account[0].balance_eur)


@pytest.mark.parametrize("error", [RuntimeError("non converge"), ValueError("segnali assenti")])
def test_s23_turns_errors_into_a_failed_stage(monkeypatch, error):
    stage = _s23(monkeypatch, error=error)
    assert stage.id == "S23" and not stage.ok
    assert stage.observed == f"{type(error).__name__}: {error}"


def test_default_stages_put_s23_to_s26_after_s22():
    stages = default_stages(Pipeline("non-usato"), {})
    assert [s.__name__ for s in stages[21:27]] == ["s21", "s22", "s23", "s24", "s25", "s26"]


def test_report_title_includes_issue_13():
    assert ISSUES[-2] == 13
    assert ", #12, #13 e #44" in report_title()
