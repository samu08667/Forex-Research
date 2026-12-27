"""Funzioni delle fasi S29, S31 e S32 (issue #1, ADR 0026, decisioni 2, 3, 5 e 6).

Valori sintetici, salvo `test_ticket_totals_are_the_sums_of_the_values_by_quarter`, che legge
`expected_issue2.json`.
"""

import dataclasses

import numpy as np
import pytest
from synth import SKIP_SIGNALS, executed_life, make, ms, skip_simulation, skipped_life

from forex_prediction import account as account_module
from forex_prediction.account import Decision
from forex_prediction.brier import training_rows, training_set
from forex_prediction.outcomes import Outcome
from forex_prediction.predictive_test import ADVANTAGE_READINGS, DURATION_DEPENDENT
from forex_prediction.reconcile import economic as economic_module
from forex_prediction.reconcile.core import H4, fmt
from forex_prediction.reconcile.experiment import (
    economic_verdict,
    h4_split,
    predictive_verdict,
    skip_problems,
    strict_boundary_problems,
)

SUPPORTED, INCONCLUSIVE, UNFAVOURABLE = ADVANTAGE_READINGS
UP, LO, EXP, IND = Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY, Outcome.INDETERMINATE


def ms_array(texts):
    return np.array([ms(f"{t}:00") for t in texts], dtype=np.int64)


def test_ticket_totals_are_the_sums_of_the_values_by_quarter(expected):
    # coerenza di `expected_issue2.json`: S29 confronta i totali con i dati, S4, S6 e S7 i valori per trimestre
    r = expected["reconciliation"]
    sums = {
        "grid": sum(expected["grid"]["grid_quarters"]),
        **{k: sum(r[k]) for k in ("calendar", "h4", "m15", "admitted")},
        "outcomes": [int(x) for x in np.sum(expected["outcomes"], axis=0)],
    }
    assert sums == expected["experiment"]["totals"]


def test_h4_split_counts_holiday_edges_inclusive():
    # sintetico: estremi 22:30 e 03:45 inclusi, 22:15 e 04:00 fuori
    got = h4_split(ms_array(["2024-12-25 22:30", "2024-12-26 03:45", "2024-12-25 22:15", "2025-01-02 04:00"]))
    assert got == {"after_weekend": 2, "holidays": 2, "not_sun_mon": 2}


def test_h4_split_counts_sunday_and_monday_outside_the_holidays():
    # sintetico: domenica 4 e lunedì 5 agosto 2024 dopo il fine settimana, fascia del 1° gennaio 2025
    got = h4_split(ms_array(["2024-08-04 21:15", "2024-08-05 03:45", "2025-01-01 22:30", "2025-01-02 03:45"]))
    assert got == {"after_weekend": 2, "holidays": 2, "not_sun_mon": 0}


B = 100 * H4  # confine sintetico


def test_strict_boundary_flags_an_example_known_at_the_boundary():
    # sintetico: una riga con known_ms == boundary, una scadenza con known_ms != signal + 4 h
    outcomes = make([B - H4, 10 * H4, 20 * H4], [UP, EXP, LO], [B, 11 * H4 - 1, 20 * H4 + 5])
    rows = np.array([True, True, True])
    assert strict_boundary_problems(outcomes, {"base": rows}, B) == [
        f"base {fmt(B - H4)}: noto al confine o dopo",
        f"base {fmt(10 * H4)}: scadenza non nota a segnale + 4 h",
    ]


def test_strict_boundary_accepts_rows_known_before_the_boundary():
    # sintetico: la riga sbagliata è fuori dalle righe di addestramento
    outcomes_ok = make([10 * H4, 20 * H4, 30 * H4, B - H4], [UP, EXP, LO, IND], [10 * H4 + 1, 21 * H4, 31 * H4, -1])
    rows_ok = np.array([True, True, True, False])
    assert strict_boundary_problems(outcomes_ok, {"base": rows_ok}, B) == []


@pytest.mark.parametrize(
    ("outcome", "known", "problem"),
    [
        (IND, 10 * H4 + 1, "esito indeterminato"),
        (UP, 10 * H4, "noto fuori da (segnale, segnale + 4 h]"),
        (LO, 11 * H4 + 1, "noto fuori da (segnale, segnale + 4 h]"),
        (EXP, 11 * H4 - 1, "scadenza non nota a segnale + 4 h"),
    ],
)
def test_strict_boundary_flags_each_condition_alone(outcome, known, problem):
    # sintetico: ogni riga viola una sola delle quattro condizioni, nell'insieme indicato
    outcomes = make([10 * H4], [outcome], [known])
    got = strict_boundary_problems(outcomes, {"riferimento": np.array([False]), "trend": np.array([True])}, B)
    assert got == [f"trend {fmt(10 * H4)}: {problem}"]


def test_strict_boundary_lists_every_violated_condition_of_a_row():
    # sintetico: scadenza nota al confine, 5 h dopo il segnale
    outcomes = make([B - 5 * H4 // 4], [EXP], [B])
    got = strict_boundary_problems(outcomes, {"riferimento": np.array([True])}, B)
    assert got == [
        f"riferimento {fmt(B - 5 * H4 // 4)}: noto al confine o dopo, noto fuori da (segnale, segnale + 4 h], "
        "scadenza non nota a segnale + 4 h"
    ]


def test_training_rows_is_the_mask_of_training_set():
    # sintetico: noto prima del confine, indeterminato, scadenza prima del confine, noto al confine
    outcomes = make([0, 10, 20, 30], [UP, IND, EXP, LO], [5, -1, 25, 40])
    assert training_rows(outcomes, 40).tolist() == [True, False, True, False]
    assert training_set(outcomes, 40).n == int(training_rows(outcomes, 40).sum()) == 2


# ---- S31: salti senza operazioni né commissioni (ADR 0026, decisione 5); simulazioni sintetiche di `synth` ----

S1 = int(SKIP_SIGNALS[1])


def with_account(sim, **changes):
    return dataclasses.replace(sim, account=[dataclasses.replace(sim.account[0], **changes)])


def test_skip_problems_ok_on_a_clean_simulation():
    assert skip_problems(skip_simulation()) == []


def test_skip_problems_flags_a_commission_on_a_skipped_one_lot_entry():
    sim = skip_simulation(skipped=skipped_life(S1, commission_pips=0.5))
    assert skip_problems(sim) == [f"logistic trimestre 1 {fmt(S1)}: lotto fisso SKIPPED_ORDER con commission_pips 0.5"]


@pytest.mark.parametrize(
    "field, value", [("gross_pips", 2.0), ("exit_ms", 5), ("busy_until_ms", 7), ("commission_pips", float("nan"))]
)
def test_skip_problems_flags_each_field_of_a_skipped_one_lot_entry(field, value):
    problems = skip_problems(skip_simulation(skipped=skipped_life(S1, **{field: value})))
    assert problems == [f"logistic trimestre 1 {fmt(S1)}: lotto fisso SKIPPED_ORDER con {field} {value}"]


def test_skip_problems_flags_an_account_trade_without_entered_decision():
    sim = skip_simulation(third=Decision.MARGIN_INSUFFICIENT)
    extra = dataclasses.replace(sim.account[0].trades[0], life=executed_life(int(SKIP_SIGNALS[2]), 0, 1.0))
    sim = with_account(sim, trades=[*sim.account[0].trades, extra])
    # anche gli ingressi del conto contati da `simulation_counts` sono 2 contro 1 decisione ENTERED
    assert skip_problems(sim) == [
        "logistic trimestre 1: conto con 2 trade e 1 decisioni ENTERED",
        "logistic conto trimestre 1: 2 ingressi, 1 decisioni ENTERED",
        "logistic conto totale: 2 ingressi, 1 decisioni ENTERED",
    ]


def test_skip_problems_flags_an_account_trade_not_executed():
    sim = skip_simulation()
    trade = dataclasses.replace(sim.account[0].trades[0], life=skipped_life(int(SKIP_SIGNALS[0])))
    sim = with_account(sim, trades=[trade])
    # `simulation_counts` scarta il trade non eseguito: 0 ingressi contro 1 decisione ENTERED
    assert skip_problems(sim) == [
        f"logistic trimestre 1 {fmt(int(SKIP_SIGNALS[0]))}: trade del conto non eseguito",
        "logistic conto trimestre 1: 0 ingressi, 1 decisioni ENTERED",
        "logistic conto totale: 0 ingressi, 1 decisioni ENTERED",
    ]


def drop_unknown_results(monkeypatch):
    """Guasto sintetico: `simulation_counts` perde gli ingressi eseguiti con pip netti `nan` (risultato sconosciuto)."""
    real = economic_module.executed_trades

    def known_only(sims):
        trades = real(sims)
        known = trades.known
        return dataclasses.replace(trades, entry_ms=trades.entry_ms[known], net_pips=trades.net_pips[known])

    monkeypatch.setattr(economic_module, "executed_trades", known_only)


def test_skip_problems_flags_a_one_lot_count_without_the_unknown_result(monkeypatch):
    # il lotto fisso entra alle 10 (conosciuto) e alle 12 (sconosciuto): contato 1 invece di 2
    drop_unknown_results(monkeypatch)
    assert skip_problems(skip_simulation()) == [
        "logistic lotto fisso trimestre 1: 1 ingressi, 2 vite eseguite",
        "logistic lotto fisso totale: 1 ingressi, 2 vite eseguite",
    ]


def test_skip_problems_flags_an_account_count_without_the_unknown_result(monkeypatch):
    # il solo trade del conto, alle 10, ha risultato sconosciuto: contato 0 invece di 1
    drop_unknown_results(monkeypatch)
    sim = skip_simulation(unknown=False)
    trade = dataclasses.replace(sim.account[0].trades[0], net_eur=float("nan"), net_pips=float("nan"))
    assert skip_problems(with_account(sim, trades=[trade])) == [
        "logistic conto trimestre 1: 0 ingressi, 1 decisioni ENTERED",
        "logistic conto totale: 0 ingressi, 1 decisioni ENTERED",
    ]


def test_skip_simulation_matches_the_one_lot_decisions():
    # la simulazione sintetica è coerente: il lotto fisso entra alle 10 e alle 12, salta alle 11, è occupato alle 13
    d = account_module.one_lot_decisions(skip_simulation().one_lot[0])
    assert list(d) == [Decision.ENTERED, Decision.SKIPPED_ORDER, Decision.ENTERED, Decision.POSITION_OPEN]


@pytest.mark.parametrize(
    "readings, verdict",
    [
        ([(SUPPORTED,)], "favorevole"),
        ([(UNFAVOURABLE,)], "sfavorevole"),
        ([(INCONCLUSIVE,)], "inconcludente"),
        ([(DURATION_DEPENDENT,)], "inconcludente"),
        ([(SUPPORTED,), (UNFAVOURABLE,)], "inconcludente"),  # pari merito discordi
        ([(SUPPORTED,), (SUPPORTED,)], "favorevole"),  # pari merito concordi
        ([(UNFAVOURABLE,), (UNFAVOURABLE,)], "sfavorevole"),
        ([(SUPPORTED, SUPPORTED)], "favorevole"),  # una lettura per durata dei blocchi, tutte uguali
        ([(SUPPORTED, UNFAVOURABLE)], "inconcludente"),  # letture diverse fra le durate
        ([(SUPPORTED, INCONCLUSIVE)], "inconcludente"),
        ([(SUPPORTED,), (INCONCLUSIVE,)], "inconcludente"),
        ([], "inconcludente"),  # nessun primo classificato
        ([()], "inconcludente"),  # nessuna lettura
    ],
)
def test_predictive_verdict(readings, verdict):
    assert predictive_verdict(readings) == verdict


@pytest.mark.parametrize(
    "criteria, verdict",
    [
        ([("soddisfatto", "soddisfatto")], "favorevole"),
        ([("non soddisfatto", "soddisfatto")], "sfavorevole"),
        ([("soddisfatto", "non soddisfatto")], "sfavorevole"),
        ([("non soddisfatto", "non soddisfatto")], "sfavorevole"),
        ([("evidenza insufficiente", "soddisfatto")], "inconcludente"),
        ([("soddisfatto", "non può sostenere un vantaggio")], "inconcludente"),
        ([("confronto incompleto", "soddisfatto")], "inconcludente"),
        ([("dipende dalla durata dei blocchi", "non soddisfatto")], "inconcludente"),
        ([("non soddisfatto", "evidenza insufficiente")], "inconcludente"),  # l'inconcludente prevale
        ([("soddisfatto", "soddisfatto"), ("non soddisfatto", "soddisfatto")], "sfavorevole"),  # pari merito
        ([("soddisfatto", "soddisfatto"), ("soddisfatto", "soddisfatto")], "favorevole"),
        ([("soddisfatto", "soddisfatto"), ("evidenza insufficiente", "soddisfatto")], "inconcludente"),
        ([], "inconcludente"),  # nessun primo classificato
    ],
)
def test_economic_verdict(criteria, verdict):
    assert economic_verdict(criteria) == verdict
