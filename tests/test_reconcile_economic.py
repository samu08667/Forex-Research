"""Fasi S19 e S20: sei simulazioni di validazione e durata dei blocchi dei pip netti.

Valori sintetici: una simulazione inventata su due trimestri, costruita direttamente dalle sue vite del trade (senza
tick), e una durata dei blocchi con verifiche e intervalli inventati. I soli valori reali sono i blocchi per trimestre,
letti da `expected_issue2.json` come in S17.
"""

import copy
import dataclasses
import math

import numpy as np
import pytest
from synth import ms

from forex_prediction import pip_blocks as net_pips
from forex_prediction import version_choice
from forex_prediction.account import AccountSimulation, AccountTrade, Decision
from forex_prediction.blocks import BlockInterval, CheckOutcome, DependenceCheck, DurationChoice
from forex_prediction.outcomes import Outcome
from forex_prediction.pip_blocks import PipBlocks
from forex_prediction.reconcile import Pipeline, fmt
from forex_prediction.reconcile.economic import (
    economic_stages,
    pip_variants,
    simulation_counts,
    simulation_problems,
)
from forex_prediction.trade import Choice, Direction, Entry, EntryStatus, ExpiryMean, OneLotSimulation, TradeLife
from forex_prediction.validation_simulations import ValidationSimulation
from forex_prediction.version_choice import Candidate, TrendChoice

MIN = 60_000
Q1, Q2 = ms("2024-08-05 10:00:00"), ms("2024-11-05 10:00:00")
S0, S1, S2 = Q1, Q1 + 10 * MIN, Q1 + 60 * MIN  # segnali del trimestre 1
S3, S4 = Q2, Q2 + 60 * MIN  # segnali del trimestre 2
ONE_WEEK = ExpiryMean(boundary_ms=Q1, mean_pips=0.5, usable=3, total=4, weeks=1)
THREE_WEEKS = ExpiryMean(boundary_ms=Q2, mean_pips=-0.2, usable=9, total=10, weeks=3)


def life(signal: int, busy_until: int, net_pips: float, direction=Direction.LONG) -> TradeLife:
    """Vita eseguita: ingresso un secondo dopo il segnale, uscita a `busy_until`; `nan` è un risultato sconosciuto."""
    entry = Entry(EntryStatus.ENTERED, signal + 1000, 108_002, 216_002, False)
    return TradeLife(
        signal, direction, entry, Outcome.UPPER, busy_until, 108_100, False, 10.0, 0.7, False, 9.3, net_pips, busy_until
    )


def account_trade(trade_life: TradeLife, net_eur: float, net_pips: float) -> AccountTrade:
    return AccountTrade(trade_life, 10, True, 10.0, 30.0, 0.7, net_eur, net_eur, net_pips)


def one_lot(mean, open_, choice, trades, busy) -> OneLotSimulation:
    n = len(open_)
    return OneLotSimulation(
        True, mean, np.array(choice, dtype=np.int8), np.array(open_), np.zeros(n), np.zeros(n), trades, busy
    )


def account(mean, open_, choice, decision, trades, busy, balance) -> AccountSimulation:
    n = len(open_)
    return AccountSimulation(
        True,
        mean,
        np.array(choice, dtype=np.int8),
        np.array(open_),
        np.array(decision, dtype=np.int8),
        np.zeros(n),
        np.zeros(n),
        trades,
        busy,
        balance,
        True,
    )


L0 = life(S0, S0 + 30 * MIN, 9.0)  # comune, conosciuto
L2 = life(S2, S3 + 5 * MIN, math.nan)  # solo lotto fisso (il conto salta per rischio), posizione aperta fino a S3
L3 = life(S3, S3 + 30 * MIN, -3.0)  # solo conto (il lotto fisso ha la posizione aperta)
A0 = account_trade(L0, 8.5, 8.4)
A3 = account_trade(L3, -3.0, -3.2)
LONG, NONE = Choice.LONG, Choice.NONE


def chain() -> ValidationSimulation:
    """Catena coerente su due trimestri: S1 a posizione occupata, S2 solo lotto fisso, S3 solo conto, S4 nessuna scelta.

    Il saldo finale è 1.000 € più 8,5 € e meno 3 €."""
    return ValidationSimulation(
        "logistic",
        [np.array([S0, S1, S2], dtype=np.int64), np.array([S3, S4], dtype=np.int64)],
        [
            one_lot(ONE_WEEK, [False, True, False], [LONG, NONE, LONG], [L0, L2], L2.busy_until_ms),
            one_lot(THREE_WEEKS, [True, False], [NONE, NONE], [], L2.busy_until_ms),
        ],
        [
            account(
                ONE_WEEK,
                [False, True, False],
                [LONG, NONE, LONG],
                [Decision.ENTERED, Decision.POSITION_OPEN, Decision.RISK],
                [A0],
                L0.busy_until_ms,
                1008.5,
            ),
            account(
                THREE_WEEKS,
                [False, False],
                [LONG, NONE],
                [Decision.ENTERED, Decision.NO_CHOICE],
                [A3],
                L3.busy_until_ms,
                1005.5,
            ),
        ],
    )


SYNTHETIC_COUNTS = {
    "one_lot": {"quarters": [[2, 1, 1, 9.0], [0, 0, 0, "nan"]], "total": [2, 1, 1, 9.0]},
    "account": {
        "quarters": [[1, 1, 0, 8.4], [1, 1, 0, -3.2]],
        "total": [2, 2, 0, 2.6],
        "unverified_balance": 0,
        "losses_over_limit": 0,
        "balance_eur": 1005.5,
    },
    "comparison": {
        "quarters": [[1, 1, 0], [0, 0, 1]],
        "total": [1, 1, 1],
        "reasons": {"account": {"RISK": 1}, "one_lot": {"POSITION_OPEN": 1}},
    },
    "expiry_notes": ["una sola settimana", ""],
}


def with_quarter(sim: ValidationSimulation, name: str, q: int, **changes) -> ValidationSimulation:
    """Copia di `sim` con la simulazione `name` del trimestre `q` modificata."""
    quarters = list(getattr(sim, name))
    quarters[q] = dataclasses.replace(quarters[q], **changes)
    return dataclasses.replace(sim, **{name: quarters})


# ---- anomalie delle simulazioni ---------------------------------------------------------------------------


def test_simulation_problems_is_empty_for_a_consistent_chain():
    assert simulation_problems(chain()) == []


def test_simulation_counts_of_the_synthetic_chain():
    assert simulation_counts(chain()) == SYNTHETIC_COUNTS


def test_simulation_problems_names_a_trade_opened_on_a_busy_position():
    # il trade comune di S0 occupa ora la posizione del conto fino a dopo S3, a cavallo dei trimestri
    late = account_trade(dataclasses.replace(L0, busy_until_ms=S3 + MIN), 8.5, 8.4)
    sim = with_quarter(chain(), "account", 0, trades=[late])
    assert simulation_problems(sim) == [
        f"logistic account: trade aperto al segnale {fmt(S3)} con la posizione occupata fino a {fmt(S3 + MIN)}"
    ]


def test_simulation_problems_names_a_different_choice_on_a_free_signal():
    sim = with_quarter(chain(), "account", 1, choice=np.array([LONG, Choice.SHORT], dtype=np.int8))
    assert simulation_problems(sim) == [
        f"logistic trimestre 2: scelta diversa al segnale {fmt(S4)} con la posizione libera in entrambe "
        "(lotto fisso NONE, conto SHORT)"
    ]


def test_simulation_problems_ignore_a_different_choice_on_a_busy_position():
    # a S3 il lotto fisso ha la posizione aperta: la sua scelta NONE non si confronta con il LONG del conto
    assert chain().account[1].choice[0] != chain().one_lot[1].choice[0]
    assert simulation_problems(chain()) == []


def test_simulation_problems_names_an_account_life_different_from_the_one_lot():
    moved = account_trade(dataclasses.replace(L0, exit_ms=L0.exit_ms + 1), 8.5, 8.4)
    sim = with_quarter(chain(), "account", 0, trades=[moved])
    assert simulation_problems(sim) == [
        f"logistic: ingresso comune al segnale {fmt(S0)} con la vita del conto diversa dalla vita a un lotto"
    ]


def test_simulation_problems_names_a_balance_off_the_known_results():
    sim = with_quarter(chain(), "account", 1, balance_eur=1006.0)
    assert simulation_problems(sim) == [
        "logistic account: saldo noto finale 1006.000000000 € invece di 1005.500000000 € "
        "(1.000 € più i netti conosciuti)"
    ]


def test_simulation_problems_accept_a_balance_within_the_tolerance():
    sim = with_quarter(chain(), "account", 1, balance_eur=1005.5 + 1e-10)
    assert simulation_problems(sim) == []


# ---- S19 -----------------------------------------------------------------------------------------------


def _s19(change=None, error=None, sim=None):
    """S19 su una `Pipeline` finta con la catena sintetica (o `sim`); `change` altera solo i valori attesi."""

    class Fake(Pipeline):
        @property
        def validation_simulations(self):
            if error is not None:
                raise error
            return {"logistic": sim or chain()}

    e = {"simulations": {"logistic": copy.deepcopy(SYNTHETIC_COUNTS)}}
    if change:
        change(e)
    return economic_stages(Fake("non-usato"), e)[0]()


def test_s19_passes_with_the_expected_values():
    stage = _s19()
    assert stage.id == "S19" and stage.ok
    assert stage.report.startswith("## Sei simulazioni di validazione")
    assert (
        "| logistic | lotto fisso | trimestre 1 | 2 | 1 | 1 | 50.0 | 9.0000 | - | una sola settimana |" in stage.report
    )
    assert (
        "| logistic | conto | totale | 2 | 2 | 0 | 0.0 | 2.6000 | 5.2000 | trimestre 1: una sola settimana |"
        in stage.report
    )


def test_s19_detail_names_the_differing_count():
    stage = _s19(lambda e: e["simulations"]["logistic"]["account"]["quarters"][1].__setitem__(2, 4))
    assert not stage.ok
    assert stage.drilldown().split("\n")[0] == (
        "logistic account trimestre 2: sconosciuti: osservato 0, atteso 4 (differenza -4)"
    )


def test_s19_detail_names_the_differing_reason_and_note():
    def change(e):
        e["simulations"]["logistic"]["comparison"]["reasons"]["account"] = {"MARGIN_INSUFFICIENT": 1}
        e["simulations"]["logistic"]["expiry_notes"][1] = "non valutabile"

    lines = _s19(change).drilldown().split("\n")
    assert "logistic motivi account: RISK: osservato 1, atteso None" in lines
    assert "logistic motivi account: MARGIN_INSUFFICIENT: osservato None, atteso 1" in lines
    assert "logistic media a scadenza trimestre 2: nota: osservato , atteso non valutabile" in lines


def test_s19_shows_the_problems_and_fails():
    stage = _s19(sim=with_quarter(chain(), "account", 1, balance_eur=1006.0))
    assert not stage.ok and "anomalie 1" in stage.observed
    assert "logistic account: saldo noto finale 1006.000000000 €" in stage.drilldown()


def test_s19_without_expected_key_fails_but_prints_the_table():
    stage = _s19(lambda e: e.pop("simulations"))
    assert not stage.ok
    detail = stage.drilldown()
    assert "valori attesi delle sei simulazioni assenti da expected_issue2.json (chiave `simulations`)" in detail
    assert "| logistic | conto | trimestre 2 | 1 | 1 | 0 | 0.0 | -3.2000 | -3.2000 |  |" in detail


@pytest.mark.parametrize("error", [RuntimeError("non converge"), ValueError("segnali assenti")])
def test_s19_and_s20_turn_errors_into_a_failed_stage(error):
    s19 = _s19(error=error)
    s20 = _s20({}, error=error)
    for stage, stage_id in ((s19, "S19"), (s20, "S20")):
        assert stage.id == stage_id and not stage.ok
        assert stage.observed == f"{type(error).__name__}: {error}" and stage.drilldown() == str(error)


# ---- S20 -----------------------------------------------------------------------------------------------

SERIES = ["logistic one_lot", "logistic account"]
SYNTHETIC_PIP_BLOCKS = {
    "checks": [[1, 0.4123, 0.3745, 10000, "dipendente", []], [2, "nan", 0.5012, 9990, "indeterminato", SERIES]],
    "durations": [2, 4],
    "persists_at_max": False,
    "intervals": {
        "logistic one_lot": [[2, 1.25, -0.5, 3.0, 0], [4, 1.25, -0.75, 3.25, 2]],
        "logistic account": [[2, 0.8, 0.1, 1.5, 0], [4, 0.8, -0.2, 1.75, 1]],
    },
    "weeks": {"logistic one_lot": [120, 40], "logistic account": [110, 38]},
    "total_weeks": 56,
}


def fake_pip_blocks(pb: dict) -> PipBlocks:
    """`PipBlocks` costruita da un dizionario nella forma di `expected["pip_blocks"]`; "nan" diventa non definito."""
    checks = tuple(
        DependenceCheck(weeks, float(maximum), tuple(undefined), shuffles, float(threshold), CheckOutcome(outcome))
        for weeks, maximum, threshold, shuffles, outcome, undefined in pb["checks"]
    )
    intervals = {
        name: tuple(BlockInterval(w, float(m), float(lo), float(hi), u) for w, m, lo, hi, u in rows)
        for name, rows in pb["intervals"].items()
    }
    return PipBlocks(
        DurationChoice(checks, tuple(pb["durations"]), pb["persists_at_max"]),
        intervals,
        {name: known for name, (known, _) in pb["weeks"].items()},
        {name: weeks for name, (_, weeks) in pb["weeks"].items()},
        pb["total_weeks"],
    )


def _with_synthetic_pip_blocks(expected):
    pb = copy.deepcopy(SYNTHETIC_PIP_BLOCKS)
    pb["blocks"] = copy.deepcopy(expected["trend_choice"]["blocks"])  # reali: dipendono solo dai confini
    return {"pip_blocks": pb}


def _s20(expected, change=None, error=None, shown=None):
    """S20 su una `Pipeline` finta: risultato sintetico (alterato da `shown`) o `error`; `change` altera gli attesi."""
    base = _with_synthetic_pip_blocks(expected) if expected else {"pip_blocks": copy.deepcopy(SYNTHETIC_PIP_BLOCKS)}
    observed = copy.deepcopy(base)
    if shown:
        shown(observed)

    class Fake(Pipeline):
        @property
        def pip_blocks(self):
            if error is not None:
                raise error
            return fake_pip_blocks(observed["pip_blocks"])

    e = copy.deepcopy(base)
    if change:
        change(e)
    return economic_stages(Fake("non-usato"), e)[1]()


def test_s20_passes_with_the_expected_values(expected):
    stage = _s20(expected)
    assert stage.id == "S20" and stage.ok
    assert stage.report.startswith("## Durata dei blocchi dei pip netti")
    assert "| logistic account | 4 | 110 | 38 | 56 | 0.8000 | -0.2000 | 1.7500 | 1 | controllo indeterminato |" in (
        stage.report
    )


def test_s20_detail_names_the_differing_check_and_interval(expected):
    def change(e):
        e["pip_blocks"]["checks"][0][2] = 0.5
        e["pip_blocks"]["intervals"]["logistic account"][1][2] = 0.3

    lines = _s20(expected, change).drilldown().split("\n")
    assert lines[:2] == [
        "verifica 1: soglia: osservato 0.3745, atteso 0.5 (differenza -0.1255)",
        "intervallo logistic account 4 settimane: osservato [4, 0.8, -0.2, 1.75, 1], atteso [4, 0.8, 0.3, 1.75, 1]",
    ]


def test_s20_detail_names_the_differing_weeks_and_total(expected):
    def change(e):
        e["pip_blocks"]["weeks"]["logistic one_lot"] = [120, 41]
        e["pip_blocks"]["total_weeks"] = 57

    lines = _s20(expected, change).drilldown().split("\n")
    assert lines[:2] == [
        "conosciuti e settimane con risultati logistic one_lot: osservato [120, 40], atteso [120, 41]",
        "settimane totali: osservato 56, atteso 57 (differenza -1)",
    ]


def test_s20_compares_four_decimals(expected):
    stage = _s20(expected, shown=lambda e: e["pip_blocks"]["intervals"]["logistic one_lot"][0].__setitem__(2, -0.50004))
    assert stage.ok


def test_s20_accepts_a_value_that_is_not_defined(expected):
    def undefine(e):
        e["pip_blocks"]["intervals"]["logistic one_lot"][1][2:4] = ["nan", "nan"]

    assert _s20(expected, undefine, shown=undefine).ok
    assert not _s20(expected, shown=undefine).ok


def test_s20_without_expected_key_fails_but_prints_the_table(expected):
    stage = _s20(expected, lambda e: e.pop("pip_blocks"))
    assert not stage.ok
    detail = stage.drilldown()
    assert "valori attesi dei blocchi dei pip netti assenti da expected_issue2.json (chiave `pip_blocks`)" in detail
    assert (
        "| logistic one_lot | 2 | 120 | 40 | 56 | 1.2500 | -0.5000 | 3.0000 | 0 | controllo indeterminato |" in detail
    )


# ---- varianti di S20 ---------------------------------------------------------------------------------------


def _variants(monkeypatch, alternative: dict) -> tuple[list[str], list]:
    adopted = fake_pip_blocks(SYNTHETIC_PIP_BLOCKS)
    calls = []

    def fake(series, **kwargs):
        calls.append((sorted(series), kwargs))
        return fake_pip_blocks(alternative)

    monkeypatch.setattr(net_pips, "pip_blocks", fake)

    class Fake(Pipeline):
        @property
        def validation_simulations(self):
            return {"logistic": chain()}

        @property
        def pip_blocks(self):
            return adopted

    return pip_variants(Fake("non-usato")).split("\n"), calls


def test_pip_variants_report_the_stratified_bounds_and_mark_the_changes(monkeypatch):
    flipped = copy.deepcopy(SYNTHETIC_PIP_BLOCKS)
    flipped["intervals"]["logistic account"][1] = [4, 0.8, 0.05, 1.6, 3]  # sintetico: il limite diventa positivo
    lines, calls = _variants(monkeypatch, flipped)
    assert lines == [
        "Varianti per i blocchi dei pip netti (S20), solo da riportare: la regola adottata resta quella dell'ADR 0015",
        "  adottata: logistic one_lot (limite inferiore -0.5000, -0.7500; estrazioni indefinite 0, 2), "
        "logistic account (limite inferiore 0.1000, -0.2000; estrazioni indefinite 0, 1); durate 2, 4",
        "  D6-bis ricampionamento per trimestre: logistic one_lot (limite inferiore -0.5000, -0.7500; "
        "estrazioni indefinite 0, 2), logistic account (limite inferiore 0.1000, 0.0500; estrazioni indefinite 0, 3); "
        "durate 2, 4  <- cambia segno: logistic account",
    ]
    assert calls == [(sorted(SERIES), {"stratified": True})]


def test_pip_variants_say_when_nothing_changes(monkeypatch):
    lines, _ = _variants(monkeypatch, SYNTHETIC_PIP_BLOCKS)
    assert lines[2].endswith("durate 2, 4  <- nessun cambio")


# ---- `Pipeline.validation_simulations`: run e media di ogni candidato ----------------------------------------


def _chosen_inputs(monkeypatch, versions: dict[str, str], signal_ms: list[int]):
    """`validation_simulations` su una `Pipeline` finta, con le funzioni a valle sostituite da registratori.

    Ogni famiglia riceve la «run» `"<famiglia> <versione>"` e le «medie» `"medie <versione>"` (sintetiche): il
    risultato di `simulate_validation` dice quali ha ricevuto.
    """
    seen = {}

    def selected_run(family, version, logistic, boosting, mlp):
        assert (logistic, boosting, mlp) == ("L", "B", "M")
        return f"{family} {version}"

    def candidate_inputs(run, barrier_signal_ms, means):
        return (run, means)

    def simulate_validation(key, ticks, barriers, inputs, rollovers_ms, specs):
        seen[key] = inputs
        return inputs

    module = "forex_prediction.reconcile.pipeline"
    monkeypatch.setattr(version_choice, "selected_run", selected_run)
    monkeypatch.setattr(f"{module}.candidate_inputs", candidate_inputs)
    monkeypatch.setattr(f"{module}.simulate_validation", simulate_validation)
    monkeypatch.setattr(f"{module}.rollover_instants", lambda sessions: np.array([], dtype=np.int64))
    candidates = {
        family: Candidate(family, version, (), {}, "", (), False, False) for family, version in versions.items()
    }

    class Fake(Pipeline):
        trend_choice = TrendChoice(None, candidates)  # la durata non serve qui
        barriers = type("Barriers", (), {"signal_ms": np.array(signal_ms, dtype=np.int64)})()
        sessions = ticks = volume_specs = None
        logistic, boosting, mlp = "L", "B", "M"
        expiry_means = {"base": "medie base", "trend": "medie trend"}

    return Fake("non-usato").validation_simulations, seen


def test_validation_simulations_use_the_run_and_the_mean_of_each_candidates_version(monkeypatch):
    sims, seen = _chosen_inputs(monkeypatch, {"logistic": "base", "boosting": "trend", "mlp": "base"}, [1, 2, 3])
    assert (
        sims
        == seen
        == {
            "logistic": ("logistic base", "medie base"),
            "boosting": ("boosting trend", "medie trend"),
            "mlp": ("mlp base", "medie base"),
        }
    )


def test_validation_simulations_refuse_barrier_signals_that_are_not_sorted(monkeypatch):
    for signal_ms in ([2, 1, 3], [1, 2, 2]):  # fuori ordine e ripetuto: l'ordine deve essere strettamente crescente
        with pytest.raises(ValueError, match="non in ordine strettamente crescente"):
            _chosen_inputs(monkeypatch, {"logistic": "base", "boosting": "base", "mlp": "base"}, signal_ms)
