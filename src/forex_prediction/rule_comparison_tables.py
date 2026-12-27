"""Tabelle del confronto fra modelli e regole semplici (issue #65), in inglese come il resoconto.

I calcoli sono di `rule_comparison`, `entry_decisions`, `trade_concentration`, `pip_blocks` e `drawdown`; si arrotonda
solo qui. «unknown» è un totale con almeno un esito ignoto, «undefined» una media o un limite senza valori,
«incomplete» un confronto senza intervallo. Le tabelle tengono l'ordine delle serie ricevute; `blocks` dà il numero di
blocchi del periodo per ogni durata in settimane.
"""

from dataclasses import dataclass

from forex_prediction.account import Decision
from forex_prediction.blocks import BlockInterval
from forex_prediction.drawdown import Drawdown
from forex_prediction.economic_robustness_tables import PIP_DIGITS, number
from forex_prediction.entry_decisions import SignalPath
from forex_prediction.predictive_test import INCOMPLETE
from forex_prediction.rule_comparison import MarketTime, OppositeRules, RuleComparison
from forex_prediction.trade_concentration import SplitGroup
from forex_prediction.validation_simulations import PeriodCounts
from forex_prediction.walkforward import markdown_table

HOUR_DIGITS = SHARE_DIGITS = 1
NOT_SHOWN = "N/S"  # totale e media di un solo trade conosciuto ne direbbero il risultato


@dataclass(frozen=True)
class SeriesSummary:
    """Il risultato di una serie a un lotto nel periodo."""

    counts: PeriodCounts
    long: int  # ingressi long, anche con esito ignoto
    short: int
    active_weeks: int  # settimane con almeno un trade conosciuto
    drawdown: Drawdown
    uncovered: int  # tratti scoperti della curva


def opportunity_table(paths: dict[str, SignalPath]) -> str:
    """I segnali idonei di ogni serie: le ultime quattro colonne sommano a quelli a posizione libera."""
    rows = []
    for name, path in paths.items():
        expired = path.decisions[Decision.EXPIRED]
        skipped = path.positive - expired - path.entered  # parità compresa
        counts = (path.admitted, path.flat, path.flat - path.positive, expired, skipped, path.entered)
        rows.append([name, *map(str, counts)])
    header = ["Series", "Eligible signals", "Flat eligible", "No positive value", "Expired", "Skipped", "Entries"]
    return "\n".join(markdown_table(header, rows))


def _recovered(drawdown: Drawdown) -> str:
    """Se la curva torna al picco; un tratto scoperto dopo il minimo lascia incerto anche un calo ancora aperto."""
    if drawdown.peak_ms < 0:
        return "-"
    if drawdown.recovery_uncertain:
        return "uncertain"
    return "no" if drawdown.still_open else "yes"


def result_table(found: dict[str, SeriesSummary]) -> str:
    """Ingressi, pip netti e drawdown massimo, in pip, di ogni serie."""
    rows = []
    for name, series in found.items():
        counts = series.counts
        whole = (counts.entries, series.long, series.short, counts.known, counts.unknown, series.active_weeks)
        rows.append(
            [
                name,
                *map(str, whole),
                number(counts.mean_net_pips, PIP_DIGITS, "undefined"),
                number(counts.total_net_pips, PIP_DIGITS),
                number(series.drawdown.depth, PIP_DIGITS),
                _recovered(series.drawdown),
                str(series.uncovered),
            ]
        )
    header = ["Series", "Entries", "Long", "Short", "Known", "Unknown", "Active weeks", "Mean net pips"]
    header += ["Total net pips", "Maximum drawdown", "Recovered", "Uncovered stretches"]
    return "\n".join(markdown_table(header, rows))


def market_table(found: dict[str, MarketTime]) -> str:
    """Il tempo a mercato di ogni serie, in ore e in quota delle ore di mercato aperto."""
    rows = [
        [
            name,
            str(time.entries),
            number(time.hours, HOUR_DIGITS),
            number(time.open_hours, HOUR_DIGITS),
            number(100 * time.share, SHARE_DIGITS, "undefined"),
            number(time.mean_hours, HOUR_DIGITS, "undefined"),
        ]
        for name, time in found.items()
    ]
    header = ["Series", "Entries", "Hours in market", "Open-market hours", "Share (%)", "Mean hours per entry"]
    return "\n".join(markdown_table(header, rows))


def _month_pips(group: SplitGroup) -> list[str]:
    """Totale e media del mese; con un solo trade conosciuto nessuno dei due, anche se ci sono ignoti."""
    if group.known == 1:
        return [NOT_SHOWN] * 2
    return [number(group.net_pips, PIP_DIGITS), number(group.mean_net_pips, PIP_DIGITS, "undefined")]


def month_table(months: dict[str, list[SplitGroup]]) -> str:
    """Le serie una accanto all'altra in ogni mese d'ingresso; `months` ha gli stessi mesi per ogni serie."""
    rows = [
        [
            group.label,
            name,
            str(group.entries),
            str(group.unknown),
            *_month_pips(group),
        ]
        for same_month in zip(*months.values(), strict=True)
        for name, group in zip(months, same_month)
    ]
    return "\n".join(markdown_table(["Month", "Series", "Entries", "Unknown", "Net pips", "Mean net pips"], rows))


def _limits(interval: BlockInterval) -> list[str]:
    """Limiti dell'intervallo ed estrazioni indefinite."""
    limits = [number(value, PIP_DIGITS, "undefined") for value in (interval.lower, interval.upper)]
    return [*limits, str(interval.undefined)]


def interval_table(
    intervals: dict[str, tuple[BlockInterval, ...]], known: dict[str, int], blocks: dict[int, int]
) -> str:
    """L'intervallo della media dei pip netti conosciuti: una riga per serie e durata dei blocchi."""
    rows = [
        [
            name,
            str(i.weeks),
            str(blocks[i.weeks]),
            str(known[name]),
            number(i.mean, PIP_DIGITS, "undefined"),
            *_limits(i),
        ]
        for name, found in intervals.items()
        for i in found
    ]
    header = ["Series", "Weeks", "Blocks", "Known", "Mean", "Lower", "Upper", "Undefined draws"]
    return "\n".join(markdown_table(header, rows))


def rule_comparison_table(comparisons: list[RuleComparison], blocks: dict[int, int]) -> str:
    """Le differenze modello meno regola: per ogni coppia prima la media per trade, poi il totale del periodo."""
    rows = [
        [
            found.model,
            found.rule,
            quantity.name,
            str(i.weeks),
            str(blocks[i.weeks]),
            number(i.mean, PIP_DIGITS, missing),
            *_limits(i),
            "incomplete" if reading == INCOMPLETE else reading,
        ]
        for found in comparisons
        for quantity, missing in ((found.mean, "undefined"), (found.total, "unknown"))
        for i, reading in zip(quantity.intervals, quantity.readings, strict=True)
    ]
    header = ["Model", "Rule", "Quantity", "Weeks", "Blocks", "Difference", "Lower", "Upper"]
    return "\n".join(markdown_table([*header, "Undefined draws", "Reading"], rows))


def opposite_table(found: OppositeRules) -> str:
    """Quanto «always long» e «always short» sono speculari; il netto è movimento del mid meno spread e commissioni."""
    pips = (found.mid_pips, found.spread_pips, found.commission_pips, found.combined_pips)
    row = [*map(str, (*found.entries, found.same_signal, found.same_exit)), *(number(p, PIP_DIGITS) for p in pips)]
    header = ["Entries long", "Entries short", "Same signal", "Same exit", "Combined mid move", "Combined spread"]
    header += ["Combined commissions", "Combined net pips"]
    return "\n".join(markdown_table(header, [row]))
