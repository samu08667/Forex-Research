"""Fasi S15-S16 della riconciliazione: vita del trade a un lotto e conto da 1.000 € accanto al lotto fisso."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Callable

import numpy as np

from forex_prediction.account import (
    INITIAL_BALANCE_EUR,
    RISK_MAX_EUR,
    RISK_MIN_EUR,
    AccountTrade,
    Decision,
    VolumeSpec,
    volume_spec_at,
)
from forex_prediction.outcomes import Outcome, SignalOutcomes
from forex_prediction.reconcile.core import Stage, describe_differences, fmt
from forex_prediction.simulation_comparison import compare_simulations
from forex_prediction.trade import (
    Direction,
    EntryStatus,
    ExpiryMean,
    TradeLife,
)
from forex_prediction.walkforward import markdown_table

if TYPE_CHECKING:
    from forex_prediction.reconcile.pipeline import Pipeline


def trade_problems(lives: dict[Direction, list[TradeLife]], outcomes: SignalOutcomes) -> list[str]:
    """Anomalie della vita del trade che non sono confronti con i valori attesi.

    Per ogni trade: esito uguale a quello del segnale; con esito noto, ingresso scaduto se e solo se il primo tocco è
    sulla prima quotazione (quando la prima quotazione non è mista o assente). Per ogni segnale eseguito in entrambe
    le direzioni,
    con uscita nota e senza prezzo prudenziale (stessi tick d'ingresso e d'uscita): ask + bid d'ingresso uguale al mid
    del tick, spread non negativi, lordo long + lordo short = −(spread d'ingresso + spread d'uscita) / 10 e
    commissioni uguali. Lo spread d'ingresso è l'ingresso long meno l'ingresso short, quello d'uscita l'uscita short
    meno l'uscita long.
    """
    problems = []
    for direction, direction_lives in lives.items():
        for life in direction_lives:
            at = f"{fmt(life.signal_ms)} {direction.name.lower()}"
            i = int(np.searchsorted(outcomes.signal_ms, life.signal_ms))
            if i >= len(outcomes.signal_ms) or int(outcomes.signal_ms[i]) != life.signal_ms:
                problems.append(f"{at}: segnale assente dagli esiti")
                continue
            signal_outcome = Outcome(int(outcomes.outcome[i]))
            if life.outcome != signal_outcome:
                problems.append(f"{at}: esito del trade {life.outcome.name}, esito del segnale {signal_outcome.name}")
            first_touch = bool(outcomes.touch_on_first_quote[i])
            status = life.entry.status
            # con esito indeterminato il tocco alla prima quotazione non è registrato:
            # il confronto vale solo con esito noto
            if (
                signal_outcome != Outcome.INDETERMINATE
                and status in (EntryStatus.ENTERED, EntryStatus.EXPIRED)
                and (status == EntryStatus.EXPIRED) != first_touch
            ):
                problems.append(f"{at}: ingresso {status.name} con tocco alla prima quotazione {first_touch}")
    for long_, short in zip(lives.get(Direction.LONG, []), lives.get(Direction.SHORT, [])):
        if (
            long_.signal_ms != short.signal_ms
            or not (long_.executed and short.executed)
            or long_.prudential
            or short.prudential
            or min(long_.exit_price, short.exit_price) < 0
        ):
            continue
        at = fmt(long_.signal_ms)
        entry_spread = long_.entry.price - short.entry.price
        exit_spread = short.exit_price - long_.exit_price
        if long_.entry.price + short.entry.price != long_.entry.mid2:
            problems.append(
                f"{at}: ingresso long {long_.entry.price} + ingresso short {short.entry.price} "
                f"diverso dal mid {long_.entry.mid2} del tick"
            )
        if entry_spread < 0 or exit_spread < 0:
            problems.append(f"{at}: spread negativi, ingresso {entry_spread}, uscita {exit_spread} punti")
        gross = long_.gross_pips + short.gross_pips
        if abs(gross + (entry_spread + exit_spread) / 10) > 1e-9:
            problems.append(
                f"{at}: lordo long + lordo short {gross:.6f} diverso da −(spread d'ingresso "
                f"{entry_spread} + spread d'uscita {exit_spread}) / 10"
            )
        if abs(long_.commission_pips - short.commission_pips) > 1e-12:
            problems.append(
                f"{at}: commissioni diverse senza prezzo prudenziale, long {long_.commission_pips:.9f}, "
                f"short {short.commission_pips:.9f}"
            )
    return problems


FORCED_KEYS = (
    "entered",
    "expired",
    "skipped_order",
    "no_quote",
    "upper",
    "lower",
    "expiry",
    "unknown",
    "prudential",
    "rollover",
    "mean_net_pips",
)
FORCED_HEADER = (
    "direzione",
    "ingressi",
    "scaduti",
    "saltati (ordine)",
    "saltati (nessuna quotazione)",
    "superiore",
    "inferiore",
    "scadenza",
    "sconosciuti",
    "prudenziali",
    "rollover",
    "media pip netti",
)


def forced_counts(lives: list[TradeLife]) -> dict:
    """Conteggi delle vite forzate in una direzione, nell'ordine di `FORCED_KEYS`; uscite solo dei trade eseguiti."""
    executed = [life for life in lives if life.executed]
    known = [life.net_pips for life in executed if life.known]
    status = Counter(life.entry.status for life in lives)
    exits = Counter(life.outcome for life in executed)
    values = (
        status[EntryStatus.ENTERED],
        status[EntryStatus.EXPIRED],
        status[EntryStatus.SKIPPED_ORDER],
        status[EntryStatus.NO_QUOTE],
        exits[Outcome.UPPER],
        exits[Outcome.LOWER],
        exits[Outcome.EXPIRY],
        len(executed) - len(known),
        sum(life.prudential for life in executed),
        sum(life.crosses_rollover for life in executed),
        round(sum(known) / len(known), 4) if known else None,
    )
    return dict(zip(FORCED_KEYS, values))


def account_problems(
    lives: dict[Direction, list[TradeLife]],
    forced: dict[Direction, tuple[np.ndarray, list[AccountTrade]]],
    specs: list[VolumeSpec],
) -> list[str]:
    """Anomalie del conto forzato che non sono confronti con i valori attesi.

    Per ogni segnale in cui entra il conto: il lotto fisso entra anch'esso (forzando, un ingresso solo nel conto non
    può esistere); perdita stimata nella fascia da 9 a 11 € inclusi; volume nella griglia della specifica valida
    all'ingresso; margine non oltre il saldo iniziale; abbinamento trade e vita a un lotto coerente (stesso segnale,
    ingresso, uscita e prezzo d'uscita: controlla l'abbinamento, non calcola l'uscita in modo indipendente).
    """
    problems = []
    for direction, (decisions, trades) in forced.items():
        direction_lives = lives[direction]
        entered = np.asarray(decisions) == Decision.ENTERED
        if len(decisions) != len(direction_lives) or int(entered.sum()) != len(trades):
            problems.append(
                f"{direction.name.lower()}: {len(decisions)} decisioni del conto per {len(direction_lives)} vite, "
                f"{int(entered.sum())} ingressi per {len(trades)} trade"
            )
            continue
        for life, trade in zip((life for life, e in zip(direction_lives, entered) if e), trades):
            at = f"{fmt(life.signal_ms)} {direction.name.lower()}"
            if not life.executed:
                problems.append(f"{at}: il conto entra e il lotto fisso no ({life.entry.status.name})")
                continue
            if not RISK_MIN_EUR <= trade.estimated_loss_eur <= RISK_MAX_EUR:
                problems.append(
                    f"{at}: perdita stimata {trade.estimated_loss_eur:.4f} € fuori dalla fascia "
                    f"da {RISK_MIN_EUR:g} a {RISK_MAX_EUR:g} €"
                )
            spec = volume_spec_at(specs, trade.life.entry.ms)
            if (
                spec is None
                or not spec.min_c <= trade.volume_c <= spec.max_c
                or (trade.volume_c - spec.min_c) % spec.step_c
            ):
                problems.append(
                    f"{at}: volume di {trade.volume_c} centesimi di lotto fuori dalla griglia delle specifiche"
                )
            if trade.margin_eur > INITIAL_BALANCE_EUR:
                problems.append(f"{at}: margine {trade.margin_eur:.2f} € oltre il saldo di 1.000 €")
            same = (trade.life.signal_ms, trade.life.entry, trade.life.exit_ms, trade.life.exit_price) == (
                life.signal_ms,
                life.entry,
                life.exit_ms,
                life.exit_price,
            )
            if not same:
                problems.append(f"{at}: abbinamento trade/vita diverso dalla vita a un lotto")
    return problems


ACCOUNT_KEYS = (
    "one_lot_entered",
    "account_entered",
    "both",
    "one_lot_only",
    "account_only",
    "volume_unverifiable",
    "risk",
    "margin_insufficient",
    "order_dependent",
    "volume_min_c",
    "volume_median_c",
    "volume_max_c",
    "loss_min_eur",
    "loss_max_eur",
    "known",
    "unknown",
    "losses_over_limit",
    "mean_net_eur",
)
ACCOUNT_HEADER = (
    "direzione",
    "ingressi lotto fisso",
    "ingressi conto",
    "comuni",
    "solo lotto fisso",
    "solo conto",
    "volume non verificabile",
    "rischio",
    "margine insufficiente",
    "dipende dall'ordine",
    "volume minimo (0,01 lotti)",
    "volume mediano (0,01 lotti)",
    "volume massimo (0,01 lotti)",
    "perdita stimata minima (€)",
    "perdita stimata massima (€)",
    "conosciuti",
    "sconosciuti",
    "perdite oltre 11 €",
    "media netto (€)",
)


def account_counts(decisions: np.ndarray, trades: list[AccountTrade], lives: list[TradeLife]) -> dict:
    """Conteggi del conto forzato in una direzione accanto alle vite a un lotto, nell'ordine di `ACCOUNT_KEYS`.

    Il lotto fisso entra se lo stato d'ingresso della vita è `ENTERED`. I motivi contano i segnali in cui entra solo
    il lotto fisso; il volume mediano è il mediano inferiore (un volume eseguito). Senza trade volumi, perdite e
    media valgono None.
    """
    one_lot = np.array([Decision[life.entry.status.name] for life in lives], dtype=np.int8)
    comparison = compare_simulations(np.array([life.signal_ms for life in lives], dtype=np.int64), one_lot, decisions)
    reasons = comparison.reasons()["account"]
    volumes = sorted(t.volume_c for t in trades)
    losses = [t.estimated_loss_eur for t in trades]
    known = [t.net_eur for t in trades if t.known]
    values = (
        int((one_lot == Decision.ENTERED).sum()),
        int((np.asarray(decisions) == Decision.ENTERED).sum()),
        comparison.both,
        comparison.one_lot_only,
        comparison.account_only,
        reasons.get(Decision.VOLUME_UNVERIFIABLE, 0),
        reasons.get(Decision.RISK, 0),
        reasons.get(Decision.MARGIN_INSUFFICIENT, 0),
        reasons.get(Decision.ORDER_DEPENDENT, 0),
        volumes[0] if volumes else None,
        volumes[(len(volumes) - 1) // 2] if volumes else None,
        volumes[-1] if volumes else None,
        round(min(losses), 4) if losses else None,
        round(max(losses), 4) if losses else None,
        len(known),
        len(trades) - len(known),
        sum(t.loss_over_limit for t in trades),
        round(sum(known) / len(known), 4) if known else None,
    )
    return dict(zip(ACCOUNT_KEYS, values))


def account_table(counts: dict[str, dict]) -> str:
    """Una riga per direzione con i conteggi del conto forzato accanto al lotto fisso."""
    lines = ["Conto da 1.000 € e lotto fisso sui long e short forzati (saldo 1.000 € a ogni segnale):", ""]
    lines += markdown_table(
        list(ACCOUNT_HEADER),
        [[d, *("-" if v is None else str(v) for v in c.values())] for d, c in counts.items()],
    )
    return "\n".join(lines)


def expiry_mean_row(mean: ExpiryMean) -> list:
    """Media a scadenza come in `expected_issue2.json`: media arrotondata (None se indefinita), utilizzabili, totale,
    settimane."""
    return [round(mean.mean_pips, 4) if mean.defined else None, mean.usable, mean.total, mean.weeks]


def trade_table(means: dict[str, list[ExpiryMean]], forced: dict[str, dict]) -> str:
    """Tabelle della media a scadenza per versione e confine e dei conteggi di long e short forzati."""
    rows = []
    for version, version_means in means.items():
        for m in version_means:
            note = "indefinita" if not m.defined else "una sola settimana" if m.single_week else ""
            rows.append(
                [
                    version,
                    fmt(m.boundary_ms)[:10],
                    f"{m.mean_pips:.4f}" if m.defined else "-",
                    str(m.usable),
                    str(m.total),
                    str(m.weeks),
                    note,
                ]
            )
    lines = [
        "Media dei pip a scadenza per confine e versione:",
        "",
        *markdown_table(["versione", "confine", "media (pip)", "utilizzabili", "totale", "settimane", "nota"], rows),
        "",
        "Long e short forzati su ogni segnale di validazione:",
        "",
    ]
    lines += markdown_table(
        list(FORCED_HEADER),
        [[d, *("-" if v is None else str(v) for v in counts.values())] for d, counts in forced.items()],
    )
    return "\n".join(lines)


def trade_stages(p: Pipeline, expected: dict) -> list[Callable[[], Stage]]:
    def s15() -> Stage:
        name = "Vita del trade a un lotto: media a scadenza, ingressi, uscite, pip netti"
        o, means = p.outcomes, p.expiry_means
        lives = p.trade_lives
        forced = {d.name.lower(): forced_counts(lives[d]) for d in Direction}
        # senza la chiave `trade` (prima esecuzione) gli attesi valgono None: la fase fallisce ma mostra la tabella
        tr = expected.get("trade", {})
        exp_mean, exp_forced = tr.get("expiry_mean", {}), tr.get("forced", {})
        labels, got, exp = [], [], []
        for direction, counts in forced.items():
            for key, value in counts.items():
                labels.append(f"{key} {direction}")
                got.append(value)
                exp.append(exp_forced.get(direction, {}).get(key))
        fields = ("media", "utilizzabili", "totale", "settimane")
        for version, version_means in means.items():
            exp_rows = exp_mean.get(version) or []
            for i, m in enumerate(version_means):
                exp_row = exp_rows[i] if i < len(exp_rows) else [None] * len(fields)
                labels += [f"media a scadenza {version}, confine {i + 1}: {f}" for f in fields]
                got += expiry_mean_row(m)
                exp += list(exp_row)
        problems = trade_problems(lives, o)
        ok = got == exp and not problems
        table = trade_table(means, forced)

        def detail() -> str:
            lines = describe_differences(labels, got, exp, limit=len(labels)) + problems
            if "trade" not in expected:
                lines.append("valori attesi della vita del trade assenti da expected_issue2.json (chiave `trade`)")
            return "\n".join(lines + ["", table])

        observed_mean = {v: [expiry_mean_row(m) for m in ms] for v, ms in means.items()}
        return Stage(
            "S15",
            name,
            f"media a scadenza {exp_mean or None}, forzati {exp_forced or None}, identità di prezzi e pip",
            f"media a scadenza {observed_mean}, forzati {forced}; anomalie {len(problems)}",
            ok,
            detail,
            report="## Vita del trade a un lotto\n\n" + table,
        )

    def s16() -> Stage:
        name = "Conto da 1.000 € e lotto fisso: volumi, motivi, ingressi comuni"
        lives, forced = p.trade_lives, p.account_forced
        counts = {d.name.lower(): account_counts(*forced[d], lives[d]) for d in Direction}
        # senza la chiave `account` (prima esecuzione) gli attesi valgono None: la fase fallisce ma mostra la tabella
        exp_account = expected.get("account", {})
        labels, got, exp = [], [], []
        for direction, direction_counts in counts.items():
            for key, value in direction_counts.items():
                labels.append(f"{key} {direction}")
                got.append(value)
                exp.append(exp_account.get(direction, {}).get(key))
        problems = account_problems(lives, forced, p.volume_specs)
        ok = got == exp and not problems
        table = account_table(counts)

        def detail() -> str:
            lines = describe_differences(labels, got, exp, limit=len(labels)) + problems
            if "account" not in expected:
                lines.append("valori attesi del conto assenti da expected_issue2.json (chiave `account`)")
            return "\n".join(lines + ["", table])

        return Stage(
            "S16",
            name,
            f"conto {exp_account or None}, invarianti del conto",
            f"conto {counts}; anomalie {len(problems)}",
            ok,
            detail,
            report="## Conto da 1.000 € e lotto fisso\n\n" + table,
        )

    return [s15, s16]
