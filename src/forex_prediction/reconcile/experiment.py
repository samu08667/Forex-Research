"""Fasi della specifica madre (issue #1, ADR 0026): S29, totali e confine stretto; S30, esempio del 5 agosto; S31,
salti, sconosciuti e primi tocchi nelle dodici simulazioni; S32, resoconto dell'esperimento."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np

from forex_prediction.account import Decision
from forex_prediction.brier import ECONOMIC_BOUNDARIES, QUARTER_STARTS_UTC, TEST_BOUNDARIES, training_rows, utc_ms
from forex_prediction.candidates import Reason, primary_reason_masks
from forex_prediction.economic_test import (
    CANNOT_SUPPORT,
    DEPENDS_ON_DURATION,
    INCOMPLETE_COMPARISON,
    INSUFFICIENT_EVIDENCE,
    SATISFIED,
)
from forex_prediction.features import TREND_COLUMNS
from forex_prediction.outcomes import Outcome, SignalOutcomes
from forex_prediction.predictive_test import ADVANTAGE_READINGS, predictive_counts
from forex_prediction.reconcile.core import DAY, H4, Stage, describe_differences, failed_stage, fmt
from forex_prediction.reconcile.economic import SIMULATION_NAMES, pip_series, simulation_counts
from forex_prediction.reconcile.economic_test import first_ranked_criteria
from forex_prediction.reconcile.predictive import ranking_values
from forex_prediction.reconcile.replay import format_difference, full_replay, replay_differences
from forex_prediction.replay import SignalReplay, replay_signal
from forex_prediction.trade import EntryStatus
from forex_prediction.validation_simulations import SIMULATIONS, ValidationSimulation
from forex_prediction.walkforward import training_mask

if TYPE_CHECKING:
    from forex_prediction.reconcile.pipeline import Pipeline

# Fasce festive dalle 22:30 del 25 dicembre 2024 e del 1° gennaio 2025, estremi inclusi (ADR 0026, decisione 2).
# Riga 416 della specifica: «fino alle 03:45 UTC del giorno seguente».
HOLIDAY_RESUMPTIONS = [
    (utc_ms("2024-12-25T22:30:00"), utc_ms("2024-12-26T03:45:00")),
    (utc_ms("2025-01-01T22:30:00"), utc_ms("2025-01-02T03:45:00")),
]
TOTAL_LABELS = {
    "grid": "griglia",
    "calendar": "calendario",
    "h4": "trend H4",
    "m15": "prezzi M15",
    "admitted": "ammessi",
    "outcomes": "esiti (superiore, inferiore, scadenza)",
}
SPLIT_LABELS = {
    "after_weekend": "trend H4 dopo il fine settimana",
    "holidays": "trend H4 nelle fasce festive",
    "not_sun_mon": "trend H4 fuori dalle fasce festive né di domenica né di lunedì",
}

CASE_LABELS = {
    "first_quote_predictive": "primi tocchi sulla prima quotazione, test predittivo",
    "first_quote_economic": "primi tocchi sulla prima quotazione, test economico",
    "risk_skips": "salti del conto per rischio",
    "margin_skips": "salti del conto per margine",
    "unknown": "risultati sconosciuti",
}
SKIP_DECISIONS = {"risk_skips": Decision.RISK, "margin_skips": Decision.MARGIN_INSUFFICIENT}
FIRST_QUOTE_TESTS = [
    "tests/test_outcomes.py::test_first_quote_touch_is_counted",
    "tests/test_account.py::test_expired_entry_is_a_skip_without_trade_and_commission",
]
UNKNOWN_TESTS = [
    "tests/test_account.py::test_entered_trades_count_even_with_unknown_result",
    "tests/test_account.py::test_unknown_exit_is_an_executed_trade_with_unknown_net",
]
# test sintetici che provano il ramo di un caso a zero sui dati reali (ADR 0026, decisione 5)
ZERO_CASE_TESTS = {
    "first_quote_predictive": FIRST_QUOTE_TESTS,
    "first_quote_economic": FIRST_QUOTE_TESTS,
    "unknown": UNKNOWN_TESTS,
}
# campi di una vita del lotto fisso non eseguita e loro valore (docstring di `TradeLife`)
NOT_EXECUTED_FIELDS = {"commission_pips": 0.0, "gross_pips": 0.0, "exit_ms": -1, "busy_until_ms": -1}

# esiti del resoconto dell'esperimento (ADR 0026, decisione 6)
FAVOURABLE, UNFAVOURABLE, INCONCLUSIVE = "favorevole", "sfavorevole", "inconcludente"
SUPPORTED_ADVANTAGE, FAVOURS_REFERENCE = ADVANTAGE_READINGS[0], ADVANTAGE_READINGS[2]
# letture di un criterio economico che non permettono di concludere
UNDECIDED_ECONOMIC = (INSUFFICIENT_EVIDENCE, CANNOT_SUPPORT, INCOMPLETE_COMPARISON, DEPENDS_ON_DURATION)
SUMMARY_LABELS = {"ranking": "classifica", "predictive": "vantaggio predittivo", "economic": "rendimento economico"}


def in_validation(signal_ms: np.ndarray) -> np.ndarray:
    return (signal_ms >= QUARTER_STARTS_UTC[0]) & (signal_ms < QUARTER_STARTS_UTC[-1])


def validation_totals(masks: dict[str, np.ndarray], in_val: np.ndarray, outcomes: SignalOutcomes) -> dict:
    """Totali osservati nella finestra di validazione, nelle chiavi di `experiment.totals`.

    `masks` sono le maschere di `primary_reason_masks` sui candidati, `in_val` quella dei candidati di validazione;
    gli esiti (superiore, inferiore, scadenza) sono quelli dei segnali ammessi di validazione in `outcomes`.
    """
    o = outcomes.outcome[in_validation(outcomes.signal_ms)]
    return {
        **{k: int((masks[k] & in_val).sum()) for k in ("grid", "calendar", "h4", "m15", "admitted")},
        "outcomes": [int((o == k).sum()) for k in (Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY)],
    }


def h4_split(excluded_ms: np.ndarray) -> dict:
    """Istanti esclusi per il trend H4: nelle due fasce festive, negli altri casi e, fra questi, né domenica né lunedì.

    Riga 416 della specifica: «1.280 precedono la seconda chiusura H4 dopo un fine settimana» (ADR 0026, decisione 2).
    """
    holidays = np.zeros(len(excluded_ms), dtype=bool)
    for a, b in HOLIDAY_RESUMPTIONS:
        holidays |= (excluded_ms >= a) & (excluded_ms <= b)
    weekday = (excluded_ms // DAY + 3) % 7  # 0 = lunedì: il 1° gennaio 1970 era giovedì
    sun_mon = (weekday == 6) | (weekday == 0)
    return {
        "after_weekend": int((~holidays).sum()),
        "holidays": int(holidays.sum()),
        "not_sun_mon": int((~holidays & ~sun_mon).sum()),
    }


def strict_boundary_problems(outcomes: SignalOutcomes, rows: dict[str, np.ndarray], boundary_ms: int) -> list[str]:
    """Una riga di testo per ogni esempio di addestramento che viola una delle quattro condizioni del confine stretto.

    Le chiavi di `rows` sono gli insiemi (`riferimento`, `base`, `trend`), i valori le loro righe di addestramento
    al confine `boundary_ms` (ADR 0026, decisione 3).
    """
    s, k, o = outcomes.signal_ms, outcomes.known_ms, outcomes.outcome
    conditions = [
        ("esito indeterminato", o == Outcome.INDETERMINATE),
        ("noto al confine o dopo", k >= boundary_ms),
        ("noto fuori da (segnale, segnale + 4 h]", (k <= s) | (k > s + H4)),
        ("scadenza non nota a segnale + 4 h", (o == Outcome.EXPIRY) & (k != s + H4)),
    ]
    problems = []
    any_bad = np.logical_or.reduce([bad for _, bad in conditions])
    for name, mask in rows.items():
        for i in np.flatnonzero(mask & any_bad):
            broken = [text for text, bad in conditions if bad[i]]
            problems.append(f"{name} {fmt(int(s[i]))}: {', '.join(broken)}")
    return problems


def h4_trend_of(replay: SignalReplay) -> float:
    return float(replay.decision.features[TREND_COLUMNS.index("h4_trend")])


def expiry_problems(outcomes: SignalOutcomes, signal_ms: int, expiry_utc: str) -> list[str]:
    """Una riga di testo se l'esito del segnale `signal_ms` manca o non è noto entro la scadenza `expiry_utc`.

    L'esito deve essere noto alla scadenza o prima, e alla scadenza esatta se è `EXPIRY` (ADR 0026, decisione 4).
    """
    at, rows = fmt(signal_ms), np.flatnonzero(outcomes.signal_ms == signal_ms)
    if len(rows) == 0:
        return [f"{at}: nessun esito del segnale"]
    i = rows[0]
    outcome, known, expiry = Outcome(int(outcomes.outcome[i])), int(outcomes.known_ms[i]), utc_ms(expiry_utc)
    if outcome == Outcome.EXPIRY and known != expiry:
        return [f"{at}: esito EXPIRY noto alle {fmt(known)} invece che alla scadenza {expiry_utc}"]
    if known > expiry:
        return [f"{at}: esito {outcome.name} noto alle {fmt(known)}, dopo la scadenza {expiry_utc}"]
    return []


def aug5_problems(
    missing: SignalReplay,
    full_missing: SignalReplay,
    signal: SignalReplay,
    full_signal: SignalReplay,
    *,
    example: dict,
    outcomes: SignalOutcomes,
) -> list[str]:
    """Una riga di testo per ogni punto in cui l'esempio del 5 agosto 2024 non torna (ADR 0026, decisione 4).

    `missing` e `signal` sono le riproduzioni alle 03:45 e alle 04:00 dal solo storico al segnale, `full_missing` e
    `full_signal` le esecuzioni complete degli stessi istanti, `example` il blocco `examples.aug5` dei valori attesi,
    `outcomes` gli esiti dei segnali ammessi. Alle 03:45 manca il trend H4 (motivo `TREND_H4`, colonna `nan`) anche
    nell'esecuzione completa; alle 04:00 il segnale è ammesso con trend 20,10 pip, il suo esito è noto entro la
    scadenza attesa (`expiry_problems`) e coincide con l'esecuzione completa.

    Riga 418 della specifica: «Il segnale delle 04:00 usa questa informazione e ha scadenza alle 08:00».
    """
    problems = []
    at_missing, at_signal = fmt(missing.decision.signal_ms), fmt(signal.decision.signal_ms)
    for name, replay in (("riproduzione", missing), ("esecuzione completa", full_missing)):
        d = replay.decision
        if not (d.reasons > 0 and d.reasons & Reason.TREND_H4):
            problems.append(f"{at_missing}: {name} senza il motivo TREND_H4 (motivi {d.reasons})")
    if not np.isnan(h4_trend_of(missing)):
        problems.append(f"{at_missing}: h4_trend {h4_trend_of(missing)} invece di nan")
    if signal.decision.reasons != 0:
        problems.append(f"{at_signal}: segnale non ammesso (motivi {signal.decision.reasons})")
    if not abs(h4_trend_of(signal) - example["h4_pips"]) <= 1e-9:
        problems.append(f"{at_signal}: h4_trend {h4_trend_of(signal)} invece di {example['h4_pips']}")
    problems += expiry_problems(outcomes, signal.decision.signal_ms, example["expiry_utc"])
    for full, replayed in ((full_missing, missing), (full_signal, signal)):
        problems += [f"{format_difference(d)}" for d in replay_differences(full, replayed)]
    return problems


def skip_problems(sim: ValidationSimulation) -> list[str]:
    """Una riga di testo per ogni punto in cui un salto lascia un'operazione o un costo (ADR 0026, decisione 5).

    Per il lotto fisso, una vita non eseguita con commissioni, pip lordi, uscita o posizione; per il conto, un
    numero di trade diverso dalle decisioni `ENTERED` o un trade con l'ingresso non eseguito; per trimestre e nel
    totale, ingressi di `simulation_counts` diversi dalle vite eseguite del lotto fisso, anche con risultato
    sconosciuto, o dalle decisioni `ENTERED` del conto. Criterio 3 del ticket:
    «Ogni segnale saltato comporta zero nuove operazioni e zero nuove commissioni».
    """
    problems = []
    for q, (one_lot, account) in enumerate(zip(sim.one_lot, sim.account)):
        where = f"{sim.key} trimestre {q + 1}"
        for life in one_lot.trades:
            if life.executed:
                continue
            values = {field: getattr(life, field) for field in NOT_EXECUTED_FIELDS}
            problems += [
                f"{where} {fmt(life.signal_ms)}: lotto fisso {EntryStatus(life.entry.status).name} con {field} {v}"
                for field, v in values.items()
                if not v == NOT_EXECUTED_FIELDS[field]  # `nan` è un problema
            ]
        entered = int((account.decision == Decision.ENTERED).sum())
        if len(account.trades) != entered:
            problems.append(f"{where}: conto con {len(account.trades)} trade e {entered} decisioni ENTERED")
        problems += [
            f"{where} {fmt(t.life.signal_ms)}: trade del conto non eseguito"
            for t in account.trades
            if not t.life.executed
        ]
    # «Un'operazione eseguita resta conteggiata anche se il suo risultato è sconosciuto»: gli ingressi di
    # `simulation_counts` contro le vite eseguite del lotto fisso e le decisioni ENTERED del conto, contate qui
    independent = {
        "one_lot": ("vite eseguite", [sum(life.executed for life in q.trades) for q in sim.one_lot]),
        "account": ("decisioni ENTERED", [int((q.decision == Decision.ENTERED).sum()) for q in sim.account]),
    }
    counts = simulation_counts(sim)
    for name, (what, per_quarter) in independent.items():
        rows = [*counts[name]["quarters"], counts[name]["total"]]
        periods = [f"trimestre {q + 1}" for q in range(len(per_quarter))] + ["totale"]
        for period, row, n in zip(periods, rows, [*per_quarter, sum(per_quarter)]):
            if row[0] != n:
                problems.append(f"{sim.key} {SIMULATION_NAMES[name]} {period}: {row[0]} ingressi, {n} {what}")
    return problems


def case_counts(p: Pipeline) -> dict:
    """I casi del criterio 3 sulle dodici serie, nelle chiavi di `experiment.cases` (ADR 0026, decisione 5).

    Primi tocchi sulla prima quotazione dei test predittivo ed economico come in S21 e S23; salti del conto per
    rischio e per margine, cioè tutte le decisioni del conto con quel motivo (i salti in cui il lotto fisso è
    entrato sono i motivi del confronto, già controllati da S13 e S24); risultati sconosciuti contati per
    simulazione, lotto fisso e conto separati: un ingresso sconosciuto in tutte e due conta due volte.
    """
    sims = [*p.validation_simulations.values(), *p.economic_simulations.values()]
    counts = [simulation_counts(sim) for sim in sims]
    accounts = [a for sim in sims for a in sim.account]
    cases = {
        "first_quote_predictive": predictive_counts(p.predictive.outcomes, TEST_BOUNDARIES).first_quote,
        "first_quote_economic": predictive_counts(p.economic.outcomes, ECONOMIC_BOUNDARIES).first_quote,
    }
    for key, decision in SKIP_DECISIONS.items():
        cases[key] = sum(int((a.decision == decision).sum()) for a in accounts)
    cases["unknown"] = sum(c[name]["total"][2] for c in counts for name in SIMULATIONS)
    return {key: cases[key] for key in CASE_LABELS}


def predictive_verdict(readings: list[tuple[str, ...]]) -> str:
    """L'esito del vantaggio predittivo: una tupla di letture per primo classificato, una per durata dei blocchi.

    Favorevole se ogni lettura di ogni primo classificato è «vantaggio supportato», sfavorevole se lo è
    «favorisce il riferimento»; in ogni altro caso inconcludente: una lettura «inconcludente», «dipende dalla
    durata» o incompleta, letture diverse fra le durate o fra i primi a pari merito, nessuna lettura
    (ADR 0026, decisione 6; riga 210: «Sosteniamo una conclusione solo se entrambi gli intervalli la supportano»).
    """
    found = {reading for per_model in readings for reading in per_model}
    if found == {SUPPORTED_ADVANTAGE}:
        return FAVOURABLE
    if found == {FAVOURS_REFERENCE}:
        return UNFAVOURABLE
    return INCONCLUSIVE


def economic_verdict(criteria: list[tuple[str, str]]) -> str:
    """L'esito del rendimento economico: i due criteri (limite inferiore, totale) di ogni primo classificato.

    Inconcludente se un criterio è «evidenza insufficiente», «non può sostenere un vantaggio», «confronto
    incompleto» o «dipende dalla durata dei blocchi» (nessuna conclude:
    riga 210: «Sosteniamo una conclusione solo se entrambi gli intervalli la supportano»), o se non ci sono primi
    classificati; altrimenti favorevole se tutti i criteri sono «soddisfatto», sfavorevole se no
    (ADR 0026, decisione 6).
    """
    readings = [reading for pair in criteria for reading in pair]
    if not readings or any(r in UNDECIDED_ECONOMIC for r in readings):
        return INCONCLUSIVE
    return FAVOURABLE if all(r == SATISFIED for r in readings) else UNFAVOURABLE


def summary_with_basis(p: Pipeline) -> tuple[dict, dict[str, str]]:
    """Il resoconto dell'esperimento e, per esito, le letture su cui poggia.

    La classifica e le letture sono quelle di `ranking_values` (la sezione `predictive_ranking`), i criteri quelli
    di `first_ranked_criteria` (S26): niente è calcolato di nuovo. Le letture sono quelle dei soli primi
    classificati. `ValueError` se un primo classificato non ha un candidato in `model_specs`.
    """
    values = ranking_values(p.predictive_test, p.trend_choice.duration.durations)
    first, criteria, _ = first_ranked_criteria(p, pip_series(p.economic_simulations))
    readings = [tuple(values["readings"][key]) for key in first]
    pairs = [(c.lower_bound, c.trimmed.reading) for c in criteria]
    summary = {
        "ranking": values["ranking"],
        "predictive": predictive_verdict(readings),
        "economic": economic_verdict(pairs),
    }
    basis = {
        "predictive": "; ".join(f"{key}: {', '.join(found)}" for key, found in zip(first, readings)),
        "economic": "; ".join(f"{c.family}: {c.lower_bound}, {c.trimmed.reading}" for c in criteria),
    }
    return summary, basis


def experiment_summary(p: Pipeline) -> dict:
    """`{"ranking": [[posto, chiave], …], "predictive": esito, "economic": esito}` (ADR 0026, decisione 6)."""
    return summary_with_basis(p)[0]


def summary_report(summary: dict, basis: dict[str, str]) -> str:
    """La sezione «Resoconto del primo esperimento»: la classifica, senza un esito, e i due esiti con le letture."""
    ranking = "; ".join(f"{place}. {key}" for place, key in summary["ranking"])
    return "\n".join(
        [
            "## Resoconto del primo esperimento",
            "",
            f"- Classifica: {ranking} (un ordinamento, non un vantaggio)",
            f"- Vantaggio predittivo: {summary['predictive']} (primi classificati, {basis['predictive']})",
            f"- Rendimento economico: {summary['economic']} (criteri economici, {basis['economic']})",
        ]
    )


def experiment_stages(p: Pipeline, expected: dict) -> list[Callable[[], Stage]]:
    def s29() -> Stage:
        e = expected["experiment"]
        masks = primary_reason_masks(p.cands)
        in_val = in_validation(p.cands.signal_ms)
        m15_days = sorted({fmt(int(t))[:10] for t in p.cands.signal_ms[masks["m15"] & in_val]})
        problems = []
        for b in QUARTER_STARTS_UTC[:-1]:
            rows = {
                "riferimento": training_rows(p.outcomes, b),
                "base": training_mask(p.features, p.outcomes, "base", b),
                "trend": training_mask(p.features, p.outcomes, "trend", b),
            }
            problems += [f"confine {fmt(b)}, {x}" for x in strict_boundary_problems(p.outcomes, rows, b)]
        totals = validation_totals(masks, in_val, p.outcomes)
        split = h4_split(p.cands.signal_ms[masks["h4"] & in_val])
        got = [totals, split, m15_days, len(problems)]
        exp = [e["totals"], e["h4_split"], e["m15_days"], e["boundary_problems"]]

        def detail() -> str:
            labels = [*TOTAL_LABELS.values(), *SPLIT_LABELS.values(), "giorni M15"]
            lines = describe_differences(
                [*labels, "righe che violano il confine stretto"],
                [*(totals[k] for k in TOTAL_LABELS), *(split[k] for k in SPLIT_LABELS), m15_days, len(problems)],
                [*(e["totals"][k] for k in TOTAL_LABELS), *(e["h4_split"][k] for k in SPLIT_LABELS), *exp[2:]],
            )
            return "\n".join(lines + problems[:20])

        return Stage(
            "S29",
            "Specifica madre: totali del campione, esclusioni ripartite, confine stretto per esempio",
            f"{exp}",
            f"{got}",
            got == exp,
            detail,
        )

    def s30() -> Stage:
        e = expected["examples"]["aug5"]
        src = p.replay_sources
        t0, t1 = utc_ms(e["h4_missing_utc"]), utc_ms(e["signal_utc"])
        missing, signal = replay_signal(src, t0), replay_signal(src, t1)
        full_missing, full_signal = full_replay(p, t0), full_replay(p, t1)
        problems = aug5_problems(missing, full_missing, signal, full_signal, example=e, outcomes=p.outcomes)

        def detail() -> str:
            lines = [
                f"{fmt(r.decision.signal_ms)}: motivi {r.decision.reasons}, h4_trend {h4_trend_of(r)}, "
                f"differenze dall'esecuzione completa {[format_difference(d) for d in replay_differences(f, r)]}"
                for r, f in ((missing, full_missing), (signal, full_signal))
            ]
            o = p.outcomes
            lines += [
                f"{fmt(t1)}: esito {Outcome(int(o.outcome[i])).name} noto alle {fmt(int(o.known_ms[i]))}"
                for i in np.flatnonzero(o.signal_ms == t1)
            ]
            return "\n".join(lines + problems)

        return Stage(
            "S30",
            "Specifica madre: 5 agosto 2024 dallo storico al segnale",
            f"03:45 senza trend H4, 04:00 ammesso con trend {e['h4_pips']}, scadenza {e['expiry_utc']}, "
            "nessuna differenza dall'esecuzione completa",
            f"{len(problems)} punti che non tornano",
            not problems,
            detail,
        )

    def s31() -> Stage:
        e = expected["experiment"]["cases"]
        sims = [*p.validation_simulations.values(), *p.economic_simulations.values()]
        problems = [x for sim in sims for x in skip_problems(sim)]
        cases = case_counts(p)
        ok = not problems and cases == e

        def detail() -> str:
            lines = [
                f"{label}: {cases[key]}"
                + (
                    f"; ramo provato da {', '.join(ZERO_CASE_TESTS[key])}"
                    if cases[key] == 0 and key in ZERO_CASE_TESTS
                    else ""
                )
                for key, label in CASE_LABELS.items()
            ]
            labels = list(CASE_LABELS.values())
            differences = describe_differences(labels, list(cases.values()), [e.get(k) for k in CASE_LABELS])
            return "\n".join(lines + differences + problems[:20])

        return Stage(
            "S31",
            "Specifica madre: salti senza operazioni né commissioni, sconosciuti contati, casi del criterio 3",
            f"casi {e}; nessun salto con costi",
            f"casi {cases}; {len(problems)} punti che non tornano",
            ok,
            detail,
        )

    def s32() -> Stage:
        name = "Resoconto del primo esperimento: classifica, vantaggio predittivo, rendimento economico"
        exp_text = "classifica, esito del vantaggio predittivo ed esito del rendimento economico attesi"
        try:
            got, basis = summary_with_basis(p)
        except (RuntimeError, ValueError) as err:  # ValueError: anche un primo classificato senza candidato
            return failed_stage("S32", name, exp_text, err)
        # senza la chiave `summary` (prima esecuzione) l'atteso vale None: la fase fallisce ma mostra il resoconto
        exp = expected["experiment"].get("summary")

        def detail() -> str:
            lines = describe_differences(
                list(SUMMARY_LABELS.values()),
                [got[k] for k in SUMMARY_LABELS],
                [(exp or {}).get(k) for k in SUMMARY_LABELS],
            )
            if exp is None:
                lines.append("valori attesi del resoconto assenti da expected_issue2.json (chiave `summary`)")
            return "\n".join(lines + ["", summary_report(got, basis)])

        return Stage(
            "S32",
            name,
            f"{exp}",
            f"{got}",
            got == exp,
            detail,
            report=summary_report(got, basis),
        )

    return [s29, s30, s31, s32]
