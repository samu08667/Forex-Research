"""Fasi S23-S26 della riconciliazione: resoconto finale del test economico (#13).

S23 riporta i segnali del test economico (esclusioni, conteggi, addestramento al confine, periodo) e i tre modelli
del test economico, e controlla che dopo `TEST_END_MS` non ci siano lacune non elencate, che la `Pipeline` economica
ristretta al test predittivo coincida con quella del test predittivo e che ogni modello preveda tutti i segnali
ammessi del periodo (ADR 0019, decisione 3).
S24 riporta le sei simulazioni, un solo periodo da zero: ingressi, risultati conosciuti e sconosciuti, motivi dei
salti, ingressi comuni, perdite oltre 11 €, saldo, commissioni, rollover attraversati e swap sconosciuti.
S25 riporta drawdown massimo e tempo di recupero delle sei curve tick per tick e la copertura incompleta
(riga 185: «Se una lacuna rende incerto il primo recupero, lo segnaliamo»).
S26 riporta fianco a fianco le sei simulazioni
(riga 224: «riportiamo fianco a fianco numero di trade, pip netti medi e drawdown massimo»), gli intervalli delle
sei serie alla durata della validazione e i due criteri economici di ogni primo classificato.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable

from forex_prediction.brier import ECONOMIC_BOUNDARIES
from forex_prediction.dataset import Ticks
from forex_prediction.drawdown import Curve, Drawdown, account_curve, max_drawdown, one_lot_curve
from forex_prediction.economic_test import (
    EconomicCriteria,
    candidate_specs,
    economic_criteria,
    economic_fit_problems,
    first_ranked,
    known_blocks,
)
from forex_prediction.outcomes import Outcome
from forex_prediction.pip_blocks import PipBlocks, pip_blocks_table, total_weeks, weeks_with_known
from forex_prediction.reconcile.core import (
    DAY,
    Comparison,
    Stage,
    describe_differences,
    failed_stage,
    fmt,
    interval_rows,
    rounded,
    weeks_text,
)
from forex_prediction.reconcile.economic import (
    BALANCE_TOLERANCE_EUR,
    SIMULATION_NAMES,
    as_trade_life,
    counts_cells,
    counts_labels,
    labelled_row,
    pip_series,
    simulation_counts,
    simulation_problems,
)
from forex_prediction.reconcile.predictive import (
    SIGNAL_SECTIONS,
    compare_values,
    dev_slice_problems,
    labelled_values,
    signal_values,
    values_table,
)
from forex_prediction.trading_calendar import find_unlisted_gaps
from forex_prediction.validation_simulations import (
    SIMULATIONS,
    ValidationSimulation,
    executed_trades,
    period_counts,
)
from forex_prediction.walkforward import iso_utc, markdown_table

if TYPE_CHECKING:
    from forex_prediction.reconcile.pipeline import Pipeline

HOUR_MS = DAY // 24
PIP_TOLERANCE = 1e-9  # valore finale della curva a un lotto contro il totale netto conosciuto
ECONOMIC_SIGNAL_SECTIONS = {  # sezioni di `economic_signals` e loro etichette nel dettaglio
    **SIGNAL_SECTIONS,
    "admitted": "ammessi",
    "first_last": "primo e ultimo segnale",
    "outcomes": "esiti (superiore, inferiore, scadenza, indeterminato)",
    "models": "modello",
}
EXTRA_FIELDS = {  # campi di `economic_counts` oltre a quelli di `simulation_counts`, per simulazione
    "one_lot": [("commissions", "one_lot_pips", "commissioni (pip)")],
    "account": [("commissions", "account_eur", "commissioni (€)")],
}
ROLLOVER_FIELDS = ("rollover attraversati", "trade con swap sconosciuto")
DRAWDOWN_FIELDS = ("profondità", "picco", "minimo", "recupero", "tempo di recupero (ore)", "recupero incerto")
UNCOVERED_FIELDS = ("tratti scoperti", "durata scoperta (ore)")
DRAWDOWN_UNITS = {"pips": "pip", "eur": "euro", "percent": "percento", "uncovered": "copertura"}
CRITERIA_FIELDS = tuple(
    "lettura del limite inferiore|blocchi con conosciuti|conosciuti|esclusi|totale residuo (pip)|"
    "lettura del totale senza i migliori".split("|")
)


def economic_signals(test: Pipeline, fits: dict, boundaries: list[int]) -> dict:
    """Segnali e modelli del test economico nella forma di `expected_issue2.json` (chiave `economic_signals`).

    Le sezioni di `signal_values`; ammessi, primo e ultimo segnale ed esiti (superiore, inferiore, scadenza,
    indeterminato) dei segnali del periodo; per famiglia chiave, versione, esempi di addestramento e segnali previsti.
    """
    o = test.outcomes
    period = (o.signal_ms >= boundaries[0]) & (o.signal_ms < boundaries[1])
    signals = o.signal_ms[period]
    return signal_values(test, boundaries) | {
        "admitted": int(period.sum()),
        "first_last": [iso_utc(int(signals[0])), iso_utc(int(signals[-1]))] if len(signals) else [],
        "outcomes": [int((o.outcome[period] == k).sum()) for k in Outcome],
        "models": {
            family: [fit.spec.key, fit.spec.version, fit.training.n, len(fit.signal_ms)] for family, fit in fits.items()
        },
    }


def models_table(fits: dict) -> str:
    """Tabella dei tre modelli del test economico: famiglia, chiave, versione, parametri, esempi, segnali previsti."""
    header = ["Famiglia", "Modello", "Versione", "Parametri", "Esempi", "Esiti degli esempi", "Segnali previsti"]
    rows = []
    for family, fit in fits.items():
        cells = (fit.spec.parameters, fit.training.n, list(fit.training.counts), len(fit.signal_ms))
        rows.append([family, fit.spec.key, fit.spec.version, *map(str, cells)])
    return "\n".join(markdown_table(header, rows))


def _rollovers(trades: list) -> list[int]:
    """Trade eseguiti con un rollover attraversato e, fra questi, quelli noti prima dello swap (swap sconosciuto)."""
    crossed = [life for life in (as_trade_life(t) for t in trades) if life.executed and life.crosses_rollover]
    return [len(crossed), sum(math.isfinite(life.pre_swap_pips) for life in crossed)]


def economic_counts(sim: ValidationSimulation) -> dict:
    """Conteggi di un candidato del test economico nella forma di `expected_issue2.json` (`economic_simulations`).

    Quelli di `simulation_counts` del solo totale (il test è un periodo); la nota della media a scadenza; le
    commissioni totali dei trade eseguiti, in pip a un lotto (uscite conosciute) e in euro nel conto; per
    simulazione i rollover attraversati e i trade con swap sconosciuto (ADR 0007, decisione 4: nessuna tabella dei
    tassi). `ValueError` se la simulazione ha più di un periodo.
    """
    if len(sim.one_lot) != 1 or len(sim.account) != 1:
        raise ValueError(f"{sim.key}: il test economico è un solo periodo, trovati {len(sim.one_lot)}")
    counts = simulation_counts(sim)
    for block in (counts["one_lot"], counts["account"], counts["comparison"]):
        del block["quarters"]
    (note,) = counts.pop("expiry_notes")
    one_lot, account = sim.one_lot[0].trades, sim.account[0].trades
    pips = [life.commission_pips for life in one_lot if life.executed and math.isfinite(life.commission_pips)]
    return counts | {
        "expiry_note": note,
        "commissions": {
            "one_lot_pips": rounded(sum(pips), 4),
            "account_eur": round(sum(t.commission_eur for t in account if t.life.executed), 2),
        },
        "rollovers": {"one_lot": _rollovers(one_lot), "account": _rollovers(account)},
    }


def economic_counts_labels(family: str, counts: dict) -> dict[str, object]:
    """Conteggi di `economic_counts` (osservati o attesi) come etichette «logistic one_lot totale: ingressi»."""
    out = counts_labels(family, counts)
    if "expiry_note" in counts:
        out[f"{family} media a scadenza: nota"] = counts["expiry_note"]
    for name, fields in EXTRA_FIELDS.items():
        for section, key, text in fields:
            if key in counts.get(section, {}):
                out[f"{family} {name}: {text}"] = counts[section][key]
    for name, row in counts.get("rollovers", {}).items():
        out |= labelled_row(f"{family} {name}", ROLLOVER_FIELDS, row)
    return out


def economic_simulations_table(sims: dict[str, ValidationSimulation]) -> str:
    """Tabelle di S24: conteggi, costi e rollover per simulazione; conto; confronto per segnale con i motivi."""
    rows, account_rows, comparison_rows = [], [], []
    for family, sim in sims.items():
        counts = economic_counts(sim)
        for name in SIMULATIONS:
            c = period_counts(executed_trades(getattr(sim, name)))
            commissions = counts["commissions"]
            cost = f"{commissions['one_lot_pips']:.4f}" if name == "one_lot" else f"{commissions['account_eur']:.2f}"
            crossed, unknown_swap = counts["rollovers"][name]
            rows.append([family, SIMULATION_NAMES[name], *counts_cells(c), cost, str(crossed), str(unknown_swap)])
        a = counts["account"]
        cells = (a["total"][1], a["losses_over_limit"], a["unverified_balance"], f"{a['balance_eur']:.2f}")
        account_rows.append([family, *map(str, cells), counts["expiry_note"]])
        both, one_lot_only, account_only = counts["comparison"]["total"]
        reasons = "; ".join(
            f"{SIMULATION_NAMES[who]}: " + ", ".join(f"{d} {n}" for d, n in r.items())
            for who, r in counts["comparison"]["reasons"].items()
            if r
        )
        comparison_rows.append([family, str(both), str(one_lot_only), str(account_only), reasons])
    header = "famiglia|simulazione|ingressi|conosciuti|sconosciuti|% sconosciuti|media (pip netti)|totale (pip netti)"
    header += "|commissioni (pip a un lotto, uscite conosciute; € nel conto)|rollover attraversati|swap sconosciuto"
    account_header = "famiglia|conosciuti|perdite oltre 11 € fra i conosciuti|trade a saldo non verificato"
    account_header += "|saldo finale (€)|media a scadenza"
    comparison_header = "famiglia|comuni|solo lotto fisso|solo conto|motivi di chi non entra"
    lines = markdown_table(header.split("|"), rows) + ["", "Conto da 1.000 € dal confine del test:", ""]
    lines += markdown_table(account_header.split("|"), account_rows)
    lines += ["", "Confronto per segnale del lotto fisso e del conto:", ""]
    return "\n".join(lines + markdown_table(comparison_header.split("|"), comparison_rows))


def economic_curves(ticks: Ticks, sims: dict[str, ValidationSimulation], boundaries: list[int]) -> dict[str, Curve]:
    """Le sei curve tick per tick, `"<famiglia> <simulazione>"`, dal primo confine all'ultimo tick, `boundaries[1] − 1`.

    Riga 473: «con zero pip netti cumulati»; riga 471: «il primo valore della curva è quindi 1.000 €».
    """
    start, end = boundaries
    curves = {}
    for family, sim in sims.items():
        curves[f"{family} one_lot"] = one_lot_curve(ticks, sim.one_lot[0].trades, start, end - 1)
        curves[f"{family} account"] = account_curve(ticks, sim.account[0].trades, start, end - 1)
    return curves


def _drawdown_row(d: Drawdown, digits: int) -> list:
    """Profondità, picco, minimo, recupero («ancora aperto»), tempo di recupero in ore e recupero incerto."""
    if d.peak_ms < 0:
        return [rounded(d.depth, digits), "-", "-", "non applicabile", 0.0, False]
    recovery = "ancora aperto" if d.still_open else fmt(d.recovery_ms)
    return [
        rounded(d.depth, digits),
        fmt(d.peak_ms),
        fmt(d.trough_ms),
        recovery,
        rounded(d.recovery_time_ms / HOUR_MS, 4),
        d.recovery_uncertain,
    ]


def drawdown_values(curves: dict[str, Curve]) -> dict:
    """Drawdown delle sei curve nella forma di `expected_issue2.json` (chiave `economic_drawdowns`).

    Lotto fisso in pip (4 decimali); conto in euro (2 decimali) e in percento del proprio picco (4 decimali)
    (riga 179: «I due massimi possono cadere in momenti diversi»); per ogni curva numero e durata totale in ore dei
    tratti scoperti.
    """
    found = {}
    for series, curve in curves.items():
        if series.endswith("account"):
            rows = {
                "eur": _drawdown_row(max_drawdown(curve), 2),
                "percent": _drawdown_row(max_drawdown(curve, True), 4),
            }
        else:
            rows = {"pips": _drawdown_row(max_drawdown(curve), 4)}
        hours = sum(stop - start for start, stop in curve.uncovered) / HOUR_MS
        found[series] = rows | {"uncovered": [len(curve.uncovered), rounded(hours, 4)]}
    return found


def drawdown_labels(values: dict) -> dict[str, object]:
    """Valori di `drawdown_values` (osservati o attesi) come etichette «logistic account euro: picco»."""
    out: dict[str, object] = {}
    for series, units in values.items():
        for unit, row in units.items():
            fields = UNCOVERED_FIELDS if unit == "uncovered" else DRAWDOWN_FIELDS
            out |= labelled_row(f"{series} {DRAWDOWN_UNITS.get(unit, unit)}", fields, row)
    return out


def drawdown_problems(sims: dict[str, ValidationSimulation], curves: dict[str, Curve]) -> list[str]:
    """Curve il cui valore finale non è il totale netto conosciuto (pip) o il saldo finale (euro), oltre 1e-9."""
    problems = []
    for family, sim in sims.items():
        trades = executed_trades(sim.one_lot)
        targets = (
            ("one_lot", float(trades.net_pips[trades.known].sum()), PIP_TOLERANCE, "totale netto conosciuto"),
            ("account", sim.account[-1].balance_eur, BALANCE_TOLERANCE_EUR, "saldo finale"),
        )
        for name, target, tolerance, text in targets:
            final = float(curves[f"{family} {name}"].value[-1])
            if abs(final - target) > tolerance:
                problems.append(
                    f"{family} {name}: valore finale della curva {final:.9f} invece di {target:.9f} ({text})"
                )
    return problems


def _hours(ms: int) -> str:
    return f"{ms / HOUR_MS:.2f} h"


def drawdown_table(curves: dict[str, Curve]) -> str:
    """Tabella di S25 e sezione «Copertura incompleta» con i tratti scoperti di ogni curva, o la frase che non ce ne
    sono."""
    rows = []
    for series, units in drawdown_values(curves).items():
        uncovered = units["uncovered"]
        for unit, row in units.items():
            if unit != "uncovered":
                cells = [str(v) for v in row[:4]] + [f"{row[4]}", "sì" if row[5] else "no"]
                rows.append([series, DRAWDOWN_UNITS[unit], *cells, str(uncovered[0]), str(uncovered[1])])
    header = ["Serie", "Unità", *DRAWDOWN_FIELDS, *UNCOVERED_FIELDS]
    stretches = [
        f"- {series}: {fmt(start)} - {fmt(stop)} ({_hours(stop - start)})"
        for series, curve in curves.items()
        for start, stop in curve.uncovered
    ]
    coverage = stretches or [
        "Nessun tratto scoperto: ogni posizione ha il risultato conosciuto e nessuna ha due tick consecutivi a più "
        "di 15 minuti."
    ]
    return "\n".join([*markdown_table(header, rows), "", "### Copertura incompleta", "", *coverage])


def economic_blocks(p: Pipeline, series: dict) -> PipBlocks:
    """Intervalli delle sei serie con conosciuti, settimane con risultati e settimane totali del test economico.

    Durate e verifiche sono quelle della validazione (ADR 0019, decisione 9): nessuna verifica sui dati del test.
    """
    return PipBlocks(
        p.pip_blocks.duration,
        p.economic_intervals,
        {name: int(trades.known.sum()) for name, trades in series.items()},
        {name: weeks_with_known(trades, ECONOMIC_BOUNDARIES) for name, trades in series.items()},
        total_weeks(ECONOMIC_BOUNDARIES),
    )


def first_ranked_criteria(p: Pipeline, series: dict) -> tuple[list[str], list[EconomicCriteria], dict[str, int]]:
    """Primi classificati del test predittivo, i loro criteri economici e i blocchi con conosciuti per serie.

    Le chiavi della classifica sono quelle dei candidati (`model_specs`); a pari merito si valutano tutti
    (riga 11: «Se più candidati condividono il minimo esatto, restano primi a pari merito»).
    """
    family_of = {spec.key: family for family, spec in candidate_specs(p.model_specs).items()}
    first = first_ranked(p.predictive_test.ranking)
    durations = p.pip_blocks.duration.durations
    block_counts = {name: known_blocks(trades, durations, ECONOMIC_BOUNDARIES) for name, trades in series.items()}
    missing = [key for key in first if key not in family_of]
    if missing:
        raise ValueError(f"primi classificati senza un candidato in model_specs: {missing}")
    families = [family_of[key] for key in first]
    return first, economic_criteria(families, p.economic_intervals, series, block_counts), block_counts


def _criteria_row(c: EconomicCriteria, blocks: int) -> list:
    t = c.trimmed
    return [c.lower_bound, blocks, t.known, t.excluded, rounded(t.residual_total, 4), t.reading]


def criteria_comparison(p: Pipeline, series: dict, blocks: PipBlocks, expected: dict) -> tuple[Comparison, str]:
    """Etichette, osservati e attesi di S26 e le sue tabelle; `expected` è la sezione `economic_criteria`."""
    first, criteria, block_counts = first_ranked_criteria(p, series)
    labels, got, exp = ["primi classificati"], [first], [expected.get("first_ranked")]
    for name, intervals in blocks.intervals.items():
        rows = interval_rows(name, intervals, expected.get("intervals", {}).get(name, []), 4)
        labels, got, exp = labels + rows[0], got + rows[1], exp + rows[2]
    for name in series:
        labels.append(f"conosciuti e settimane con risultati {name}")
        got.append([blocks.known[name], blocks.weeks_with_known[name]])
        exp.append(expected.get("weeks", {}).get(name))
    labels.append("settimane totali")
    got.append(blocks.total_weeks)
    exp.append(expected.get("total_weeks"))
    criteria_rows = []
    for c in criteria:
        row = _criteria_row(c, block_counts[f"{c.family} one_lot"])
        criteria_rows.append([c.family, *(f"{v:.4f}" if isinstance(v, float) else str(v) for v in row)])
        observed = labelled_row(f"criteri {c.family}", CRITERIA_FIELDS, row)
        expected_row = labelled_row(
            f"criteri {c.family}", CRITERIA_FIELDS, expected.get("criteria", {}).get(c.family, [])
        )
        labels, got = labels + list(observed), got + list(observed.values())
        exp += [expected_row.get(label) for label in observed]
    durations = ", ".join(weeks_text(w) for w in p.pip_blocks.duration.durations)
    title = (
        f"Intervalli delle sei serie alle durate dei blocchi ({durations}) e verifiche di dipendenza, "
        "le une e le altre della validazione:"
    )
    criteria_title = "Criteri economici del lotto fisso dei primi classificati:"
    lines = [title, "", pip_blocks_table(blocks), "", criteria_title, ""]
    return (labels, got, exp), "\n".join(lines + markdown_table(["Famiglia", *CRITERIA_FIELDS], criteria_rows))


def side_by_side_table(sims: dict[str, ValidationSimulation], curves: dict[str, Curve]) -> str:
    """Le sei simulazioni fianco a fianco: trade, pip netti medi e drawdown massimo.

    Riga 224: «riportiamo fianco a fianco numero di trade, pip netti medi e drawdown massimo».
    """
    values = drawdown_values(curves)
    rows = []
    for name, trades in pip_series(sims).items():
        c = period_counts(trades)
        v = values[name]
        depth = f"{v['eur'][0]} € ({v['percent'][0]} %)" if "eur" in v else f"{v['pips'][0]} pip"
        rows.append([name, str(c.entries), "-" if math.isnan(c.mean_net_pips) else f"{c.mean_net_pips:.4f}", depth])
    return "\n".join(markdown_table(["Serie", "Trade", "Pip netti medi", "Drawdown massimo"], rows))


def _compared_stage(
    ids: tuple[str, str, str], key: str, what: str, compared: Comparison, problems: list[str], table: str, expected
) -> Stage:
    """Fase che confronta etichette osservate e attese; senza la chiave `key` (prima esecuzione) gli attesi valgono
    None: la fase fallisce ma mostra la tabella. `ids` sono identificativo, nome e testo dell'atteso."""
    stage_id, name, exp_text = ids
    labels, got, exp = compared
    differing = sum(g != e for g, e in zip(got, exp))

    def detail() -> str:
        lines = describe_differences(labels, got, exp, limit=len(labels)) + problems
        if key not in expected:
            lines.append(f"valori attesi {what} assenti da expected_issue2.json (chiave `{key}`)")
        return "\n".join(lines + ["", table])

    return Stage(
        stage_id,
        name,
        f"{exp_text}: {len(labels)} valori",
        f"{len(labels) - differing} valori uguali agli attesi su {len(labels)}; anomalie {len(problems)}",
        got == exp and not problems,
        detail,
        report=f"## {name.split(':')[0]}\n\n{table}",
    )


def economic_test_stages(p: Pipeline, expected: dict) -> list[Callable[[], Stage]]:
    curves_found: dict[str, dict[str, Curve]] = {}

    def curves() -> dict[str, Curve]:
        if not curves_found:  # S25 e S26 usano le stesse curve: si calcolano una volta
            curves_found["all"] = economic_curves(p.economic.ticks, p.economic_simulations, ECONOMIC_BOUNDARIES)
        return curves_found["all"]

    def s23() -> Stage:
        name = "Modelli e segnali del test economico: esclusioni, conteggi, addestramento, segnali previsti"
        exp_text = (
            "segnali e modelli attesi; nessuna lacuna non elencata; fetta predittiva uguale; segnali tutti previsti"
        )
        try:
            test, fits = p.economic, p.economic_fits
            got = labelled_values(economic_signals(test, fits, ECONOMIC_BOUNDARIES), ECONOMIC_SIGNAL_SECTIONS)
            gaps = find_unlisted_gaps(test.ticks, test.sessions, test.exceptions)
            problems = [
                f"lacuna non elencata nel test economico: {fmt(a)} - {fmt(b)}"
                for a, b in gaps
                if b > ECONOMIC_BOUNDARIES[0]  # quelle prima le controllano S21 e `test_no_unlisted_gaps`
            ]
            problems += dev_slice_problems(p.predictive, test) + economic_fit_problems(
                fits, test.outcomes, ECONOMIC_BOUNDARIES
            )
        except (RuntimeError, ValueError) as err:
            return failed_stage("S23", name, exp_text, err)
        compared = compare_values(got, labelled_values(expected.get("economic_signals", {}), ECONOMIC_SIGNAL_SECTIONS))
        table = values_table(got) + "\n\nModelli del test economico:\n\n" + models_table(fits)
        what = "dei segnali del test economico"
        return _compared_stage(("S23", name, exp_text), "economic_signals", what, compared, problems, table, expected)

    def s24() -> Stage:
        name = "Sei simulazioni del test economico: ingressi, motivi, costi, rollover, perdite oltre 11 €, saldo"
        exp_text = "conteggi, motivi, costi e rollover attesi; posizione, scelte, vite comuni e saldo coerenti"
        try:
            sims = p.economic_simulations
            got: dict[str, object] = {}
            for family, sim in sims.items():
                got |= economic_counts_labels(family, economic_counts(sim))
            problems = [m for sim in sims.values() for m in simulation_problems(sim)]
            table = economic_simulations_table(sims)
        except (RuntimeError, ValueError) as err:
            return failed_stage("S24", name, exp_text, err)
        exp: dict[str, object] = {}
        for family, counts in expected.get("economic_simulations", {}).items():
            exp |= economic_counts_labels(family, counts)
        what = "delle sei simulazioni del test economico"
        return _compared_stage(
            ("S24", name, exp_text), "economic_simulations", what, compare_values(got, exp), problems, table, expected
        )

    def s25() -> Stage:
        name = "Drawdown e tempo di recupero: sei curve tick per tick, copertura incompleta"
        exp_text = "drawdown, recuperi e tratti scoperti attesi; valore finale delle curve uguale al risultato"
        try:
            sims, found = p.economic_simulations, curves()
            got = drawdown_labels(drawdown_values(found))
            problems = drawdown_problems(sims, found)
            table = drawdown_table(found)
        except (RuntimeError, ValueError) as err:
            return failed_stage("S25", name, exp_text, err)
        compared = compare_values(got, drawdown_labels(expected.get("economic_drawdowns", {})))
        what = "dei drawdown del test economico"
        return _compared_stage(("S25", name, exp_text), "economic_drawdowns", what, compared, problems, table, expected)

    def s26() -> Stage:
        name = "Criteri economici dei primi classificati: fianco a fianco, intervalli, limite inferiore, totale"
        exp_text = "primi classificati, intervalli, settimane e criteri attesi"
        try:
            sims = p.economic_simulations
            series = pip_series(sims)
            blocks = economic_blocks(p, series)
            compared, criteria = criteria_comparison(p, series, blocks, expected.get("economic_criteria", {}))
            table = "Sei simulazioni fianco a fianco:\n\n" + side_by_side_table(sims, curves()) + "\n\n" + criteria
        except (RuntimeError, ValueError) as err:  # ValueError: anche un primo classificato senza candidato
            return failed_stage("S26", name, exp_text, err)
        what = "dei criteri economici"
        return _compared_stage(("S26", name, exp_text), "economic_criteria", what, compared, [], table, expected)

    return [s23, s24, s25, s26]
