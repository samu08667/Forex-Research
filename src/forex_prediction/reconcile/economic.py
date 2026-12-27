"""Fasi S19-S20 della riconciliazione: sei simulazioni di validazione e durata dei blocchi dei pip netti.

S19 riporta, per famiglia, simulazione e periodo (trimestre e totale), ingressi eseguiti, risultati conosciuti e
sconosciuti e media dei pip netti, con il confronto per segnale delle due simulazioni dello stesso modello.
Riga 191: «distinguendo gli ingressi in entrambe le simulazioni».
S20 riporta la durata comune dei blocchi delle sei serie di pip netti e i loro intervalli, con le regole dell'ADR
0009, decisioni 2–7.
Riga 203: «Usiamo una durata comune alle sei simulazioni».
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable

import numpy as np

from forex_prediction import pip_blocks as net_pips
from forex_prediction.account import INITIAL_BALANCE_EUR, AccountTrade
from forex_prediction.pip_blocks import PipBlocks, pip_blocks_table
from forex_prediction.reconcile.core import (
    Stage,
    describe_differences,
    duration_rows,
    failed_stage,
    fmt,
    interval_rows,
    rounded,
)
from forex_prediction.trade import Choice, ExpiryMean, TradeLife
from forex_prediction.validation_simulations import (
    SIMULATIONS,
    ExecutedTrades,
    PeriodCounts,
    ValidationSimulation,
    executed_trades,
    period_comparison,
    period_counts,
)
from forex_prediction.walkforward import markdown_table

if TYPE_CHECKING:
    from forex_prediction.reconcile.pipeline import Pipeline

BALANCE_TOLERANCE_EUR = 1e-9
SIMULATION_NAMES = {"one_lot": "lotto fisso", "account": "conto"}
COUNT_FIELDS = ("ingressi", "conosciuti", "sconosciuti", "media")
COMPARISON_FIELDS = ("comuni", "solo lotto fisso", "solo conto")
ACCOUNT_FIELDS = {
    "unverified_balance": "trade a saldo non verificato",
    "losses_over_limit": "perdite oltre 11 €",
    "balance_eur": "saldo noto finale",
}


def as_trade_life(trade: TradeLife | AccountTrade) -> TradeLife:
    return trade.life if isinstance(trade, AccountTrade) else trade


def _same_life(a: TradeLife, b: TradeLife) -> bool:
    """Stesso segnale, direzione, ingresso e uscita: il conto e il lotto fisso seguono la stessa vita del trade."""
    return (a.signal_ms, a.direction, a.entry, a.exit_ms, a.exit_price) == (
        b.signal_ms,
        b.direction,
        b.entry,
        b.exit_ms,
        b.exit_price,
    )


def simulation_problems(sim: ValidationSimulation) -> list[str]:
    """Anomalie delle due simulazioni di un candidato che non sono confronti con i valori attesi.

    Un trade eseguito con il segnale non oltre la fine della posizione del trade eseguito precedente, anche nel
    trimestre prima (riga 479: «può aprire un altro trade solo dopo la chiusura della posizione in corso»); una
    scelta diversa fra le due simulazioni su un segnale a posizione libera in entrambe (stesse probabilità e
    stessa media, ADR 0007, decisione 7); un ingresso comune con la vita del conto diversa da quella a un lotto;
    un saldo noto finale diverso da 1.000 € più la somma dei netti conosciuti in euro, oltre 1e-9 €
    (riga 481: «conserva il proprio saldo ai tre passaggi di trimestre»).
    """
    problems = []
    for name in SIMULATIONS:
        busy_until = -1
        for quarter in getattr(sim, name):
            for life in (as_trade_life(t) for t in quarter.trades):
                if not life.executed:
                    continue
                if life.signal_ms <= busy_until:
                    problems.append(
                        f"{sim.key} {name}: trade aperto al segnale {fmt(life.signal_ms)} "
                        f"con la posizione occupata fino a {fmt(busy_until)}"
                    )
                busy_until = life.busy_until_ms
    for q, (one_lot, account) in enumerate(zip(sim.one_lot, sim.account)):
        free = ~np.asarray(one_lot.position_open) & ~np.asarray(account.position_open)
        for k in np.flatnonzero(free & (np.asarray(one_lot.choice) != np.asarray(account.choice))):
            problems.append(
                f"{sim.key} trimestre {q + 1}: scelta diversa al segnale {fmt(int(sim.signal_ms[q][k]))} con la "
                f"posizione libera in entrambe (lotto fisso {Choice(int(one_lot.choice[k])).name}, "
                f"conto {Choice(int(account.choice[k])).name})"
            )
    one_lot_lives = {life.signal_ms: life for q in sim.one_lot for life in q.trades if life.executed}
    for trade in (t for q in sim.account for t in q.trades):
        life = one_lot_lives.get(trade.life.signal_ms)
        if life is not None and not _same_life(life, trade.life):
            problems.append(
                f"{sim.key}: ingresso comune al segnale {fmt(trade.life.signal_ms)} "
                "con la vita del conto diversa dalla vita a un lotto"
            )
    known_eur = sum(t.net_eur for q in sim.account for t in q.trades if t.known)
    final = sim.account[-1].balance_eur if sim.account else INITIAL_BALANCE_EUR
    if abs(final - (INITIAL_BALANCE_EUR + known_eur)) > BALANCE_TOLERANCE_EUR:
        problems.append(
            f"{sim.key} account: saldo noto finale {final:.9f} € invece di "
            f"{INITIAL_BALANCE_EUR + known_eur:.9f} € (1.000 € più i netti conosciuti)"
        )
    return problems


def _count_row(counts: PeriodCounts) -> list:
    """Ingressi, conosciuti, sconosciuti e media dei pip netti a 4 decimali ("nan" se indefinita)."""
    return [counts.entries, counts.known, counts.unknown, rounded(counts.mean_net_pips, 4)]


def _expiry_note(mean: ExpiryMean) -> str:
    """Nota della media a scadenza del trimestre accanto ai risultati che ne dipendono.

    Riga 136: «indichiamo come «non valutabile» ogni simulazione economica che richiede la media».
    Riga 134: «indichiamo che le osservazioni provengono tutte dalla stessa settimana».
    """
    if not mean.defined:
        return "non valutabile"
    return "una sola settimana" if mean.single_week else ""


def simulation_counts(sim: ValidationSimulation) -> dict:
    """Conteggi di un candidato nella forma di `expected_issue2.json` (chiave `simulations.<famiglia>`).

    Per simulazione, per trimestre e nel totale `[ingressi, conosciuti, sconosciuti, media]`
    (riga 187: «il numero di ingressi eseguiti, il numero di risultati conosciuti»); per il conto anche trade a
    saldo non verificato, perdite oltre 11 € e saldo noto finale (2 decimali); il confronto per segnale
    `[comuni, solo lotto fisso, solo conto]` per trimestre e nel totale, con i motivi del totale per simulazione
    che non è entrata; la nota della media a scadenza per trimestre.
    """
    counts: dict = {}
    for name in SIMULATIONS:
        quarters = getattr(sim, name)
        counts[name] = {
            "quarters": [_count_row(period_counts(executed_trades([q]))) for q in quarters],
            "total": _count_row(period_counts(executed_trades(quarters))),
        }
    counts["account"] |= {
        "unverified_balance": sum(a.unverified_balance_entries for a in sim.account),
        "losses_over_limit": sum(a.losses_over_limit for a in sim.account),
        "balance_eur": round(sim.account[-1].balance_eur if sim.account else INITIAL_BALANCE_EUR, 2),
    }
    total = period_comparison(sim)
    counts["comparison"] = {
        "quarters": [
            [c.both, c.one_lot_only, c.account_only]
            for c in (period_comparison(sim, q) for q in range(len(sim.signal_ms)))
        ],
        "total": [total.both, total.one_lot_only, total.account_only],
        "reasons": {who: {d.name: n for d, n in sorted(r.items())} for who, r in total.reasons().items()},
    }
    counts["expiry_notes"] = [_expiry_note(q.expiry_mean) for q in sim.one_lot]
    return counts


def labelled_row(prefix: str, fields: tuple[str, ...], row) -> dict[str, object]:
    """Etichette «prefisso: campo» di una riga; una riga più lunga dei campi aggiunge «campo N»."""
    row = row if isinstance(row, list) else [row]
    names = [*fields, *(f"campo {k + 1}" for k in range(len(fields), len(row)))]
    return {f"{prefix}: {n}": v for n, v in zip(names, row)}


def _periods(prefix: str, fields: tuple[str, ...], block: dict) -> dict[str, object]:
    out: dict[str, object] = {}
    for q, row in enumerate(block.get("quarters", [])):
        out |= labelled_row(f"{prefix} trimestre {q + 1}", fields, row)
    if "total" in block:
        out |= labelled_row(f"{prefix} totale", fields, block["total"])
    return out


def counts_labels(family: str, counts: dict) -> dict[str, object]:
    """Conteggi di `simulation_counts` (osservati o attesi) come etichette «logistic account trimestre 2: …»."""
    out: dict[str, object] = {}
    for name in SIMULATIONS:
        out |= _periods(f"{family} {name}", COUNT_FIELDS, counts.get(name, {}))
    for key, text in ACCOUNT_FIELDS.items():
        if key in counts.get("account", {}):
            out[f"{family} account: {text}"] = counts["account"][key]
    comparison = counts.get("comparison", {})
    out |= _periods(f"{family} confronto", COMPARISON_FIELDS, comparison)
    for who, reasons in comparison.get("reasons", {}).items():
        for reason, n in reasons.items():
            out[f"{family} motivi {who}: {reason}"] = n
    for q, note in enumerate(counts.get("expiry_notes", [])):
        out[f"{family} media a scadenza trimestre {q + 1}: nota"] = note
    return out


def _pips(value: float) -> str:
    return "-" if math.isnan(value) else f"{value:.4f}"


def counts_cells(c: PeriodCounts) -> list[str]:
    share = c.unknown_share
    return [
        str(c.entries),
        str(c.known),
        str(c.unknown),
        "-" if share is None else f"{100 * share:.1f}",
        _pips(c.mean_net_pips),
        _pips(c.total_net_pips),
    ]


def simulations_table(sims: dict[str, ValidationSimulation]) -> str:
    """Tabelle di S19: conteggi per famiglia, simulazione e periodo; conto; confronto per segnale con i motivi."""
    rows, account_rows, comparison_rows = [], [], []
    for family, sim in sims.items():
        notes = [_expiry_note(q.expiry_mean) for q in sim.one_lot]
        total_note = "; ".join(f"trimestre {q + 1}: {n}" for q, n in enumerate(notes) if n)
        for name in SIMULATIONS:
            quarters = getattr(sim, name)
            for q, quarter in enumerate(quarters):
                cells = counts_cells(period_counts(executed_trades([quarter])))
                rows.append([family, SIMULATION_NAMES[name], f"trimestre {q + 1}", *cells, notes[q]])
            cells = counts_cells(period_counts(executed_trades(quarters)))
            rows.append([family, SIMULATION_NAMES[name], "totale", *cells, total_note])
        counts = simulation_counts(sim)["account"]
        account_rows.append(
            [
                family,
                str(counts["unverified_balance"]),
                str(counts["losses_over_limit"]),
                f"{counts['balance_eur']:.2f}",
            ]
        )
        periods = [(f"trimestre {q + 1}", q) for q in range(len(sim.signal_ms))] + [("totale", None)]
        for label, q in periods:
            c = period_comparison(sim, q)
            reasons = "; ".join(
                f"{SIMULATION_NAMES[who]}: " + ", ".join(f"{d.name} {n}" for d, n in sorted(r.items()))
                for who, r in c.reasons().items()
                if r
            )
            comparison_rows.append([family, label, str(c.both), str(c.one_lot_only), str(c.account_only), reasons])
    header = [
        "famiglia",
        "simulazione",
        "periodo",
        "ingressi",
        "conosciuti",
        "sconosciuti",
        "% sconosciuti",
        "media (pip netti)",
        "totale (pip netti)",
        "media a scadenza",
    ]
    lines = [
        *markdown_table(header, rows),
        "",
        "Conto da 1.000 € in catena sui quattro trimestri:",
        "",
        *markdown_table(
            ["famiglia", "trade a saldo non verificato", "perdite oltre 11 €", "saldo noto finale (€)"], account_rows
        ),
        "",
        "Confronto per segnale del lotto fisso e del conto:",
        "",
        *markdown_table(
            ["famiglia", "periodo", "comuni", "solo lotto fisso", "solo conto", "motivi di chi non entra"],
            comparison_rows,
        ),
    ]
    return "\n".join(lines)


def pip_series(sims: dict[str, ValidationSimulation]) -> dict[str, ExecutedTrades]:
    """Le sei serie di pip netti, `"<famiglia> <simulazione>"`, con i trade eseguiti dei quattro trimestri."""
    return {
        f"{family} {name}": executed_trades(getattr(sim, name)) for family, sim in sims.items() for name in SIMULATIONS
    }


def economic_stages(p: Pipeline, expected: dict) -> list[Callable[[], Stage]]:
    def s19() -> Stage:
        name = "Sei simulazioni di validazione: conteggi per trimestre, confronto per segnale, catena"
        exp_text = "conteggi, confronto e motivi attesi; posizione, scelte, vite comuni e saldo coerenti"
        try:
            sims = p.validation_simulations
        except (RuntimeError, ValueError) as err:  # ValueError: segnali o medie incoerenti (`candidate_inputs`)
            return failed_stage("S19", name, exp_text, err)
        # senza la chiave `simulations` (prima esecuzione) gli attesi valgono None: la fase fallisce ma mostra
        # la tabella
        ex = expected.get("simulations", {})
        got: dict[str, object] = {}
        exp: dict[str, object] = {}
        for family, sim in sims.items():
            got |= counts_labels(family, simulation_counts(sim))
        for family, counts in ex.items():
            exp |= counts_labels(family, counts)
        labels = list(got) + [k for k in exp if k not in got]
        got_values, exp_values = [got.get(k) for k in labels], [exp.get(k) for k in labels]
        problems = [m for sim in sims.values() for m in simulation_problems(sim)]
        ok = got_values == exp_values and not problems
        table = simulations_table(sims)
        differing = sum(g != e for g, e in zip(got_values, exp_values))

        def detail() -> str:
            lines = describe_differences(labels, got_values, exp_values, limit=len(labels)) + problems
            if "simulations" not in expected:
                lines.append(
                    "valori attesi delle sei simulazioni assenti da expected_issue2.json (chiave `simulations`)"
                )
            return "\n".join(lines + ["", table])

        return Stage(
            "S19",
            name,
            f"{exp_text}: {len(labels)} valori",
            f"{len(labels) - differing} valori uguali agli attesi su {len(labels)}; anomalie {len(problems)}",
            ok,
            detail,
            report="## Sei simulazioni di validazione\n\n" + table,
        )

    def s20() -> Stage:
        name = "Durata dei blocchi dei pip netti: verifiche della dipendenza e intervalli delle sei serie"
        exp_text = "blocchi, verifiche, durate, intervalli e settimane attesi"
        try:
            result = p.pip_blocks
        except (RuntimeError, ValueError) as err:  # ValueError: ingresso fuori dai trimestri (`assign_blocks`)
            return failed_stage("S20", name, exp_text, err)
        # senza la chiave `pip_blocks` (prima esecuzione) gli attesi valgono None: la fase fallisce ma mostra
        # la tabella
        pb = expected.get("pip_blocks", {})
        labels, got, exp = duration_rows(result.duration, pb, 4)
        for series, intervals in result.intervals.items():
            rows = interval_rows(series, intervals, pb.get("intervals", {}).get(series, []), 4)
            labels, got, exp = labels + rows[0], got + rows[1], exp + rows[2]
        for series, known in result.known.items():
            labels.append(f"conosciuti e settimane con risultati {series}")
            got.append([known, result.weeks_with_known[series]])
            exp.append(pb.get("weeks", {}).get(series))
        labels.append("settimane totali")
        got.append(result.total_weeks)
        exp.append(pb.get("total_weeks"))
        ok = got == exp
        table = pip_blocks_table(result)

        def detail() -> str:
            lines = describe_differences(labels, got, exp, limit=len(labels))
            if "pip_blocks" not in expected:
                lines.append(
                    "valori attesi dei blocchi dei pip netti assenti da expected_issue2.json (chiave `pip_blocks`)"
                )
            return "\n".join(lines + ["", table])

        return Stage(
            "S20",
            name,
            f"{exp_text}; durate {pb.get('durations')}",
            f"durate {list(result.duration.durations)}, esiti {[str(c.outcome) for c in result.duration.checks]}",
            ok,
            detail,
            report="## Durata dei blocchi dei pip netti\n\n" + table,
        )

    return [s19, s20]


def _sign(value: float) -> float | str:
    return "nan" if math.isnan(value) else float(np.sign(value))


def pip_variants(p: Pipeline) -> str:
    """Intervalli dei pip netti con la regola adottata e con la variante con strati per trimestre (D6-bis).

    Solo da riportare: la regola adottata resta quella dell'ADR 0015 e non cambia per l'esito della variante.
    Accanto a ogni serie il limite inferiore e le estrazioni indefinite di ogni durata in gioco (4 decimali); la
    variante segnala le serie in cui il limite inferiore cambia segno.
    """

    def summary(result: PipBlocks) -> str:
        parts = ", ".join(
            f"{name} (limite inferiore {', '.join(f'{i.lower:.4f}' for i in intervals)}; "
            f"estrazioni indefinite {', '.join(str(i.undefined) for i in intervals)})"
            for name, intervals in result.intervals.items()
        )
        return f"{parts}; durate {', '.join(str(d) for d in result.duration.durations)}"

    adopted = p.pip_blocks
    alternative = net_pips.pip_blocks(pip_series(p.validation_simulations), stratified=True)
    changed = [
        name
        for name, intervals in adopted.intervals.items()
        if [_sign(i.lower) for i in intervals] != [_sign(i.lower) for i in alternative.intervals[name]]
    ]
    mark = f"<- cambia segno: {', '.join(changed)}" if changed else "<- nessun cambio"
    return "\n".join(
        [
            "Varianti per i blocchi dei pip netti (S20), solo da riportare: la regola adottata resta quella "
            "dell'ADR 0015",
            f"  adottata: {summary(adopted)}",
            f"  D6-bis ricampionamento per trimestre: {summary(alternative)}  {mark}",
        ]
    )
