"""Tabelle delle decisioni d'ingresso e della concentrazione dei trade (issue #63), in inglese come il resoconto.

I calcoli sono di `entry_decisions` e `trade_concentration`; si arrotonda solo qui. «unknown» è un totale con almeno
un esito ignoto, «undefined» una media o un rapporto senza valori, «-» una quantità che non riguarda la riga.
Le chiavi `(periodo, serie)` danno le prime due colonne di una tabella.
"""

from forex_prediction.account import Decision
from forex_prediction.economic_robustness_tables import EUR_DIGITS, PIP_DIGITS, number
from forex_prediction.entry_decisions import (
    FACTORS,
    CostSplit,
    SignalPath,
    SwapEffects,
    ValueDistribution,
    VolumeGap,
    factor_ratios,
    ratio,
)
from forex_prediction.trade_concentration import DistanceUnits, Exclusion, SelectionQuality, SplitGroup
from forex_prediction.walkforward import markdown_table

RATIO_DIGITS, BRIER_DIGITS, HOUR_DIGITS, POINT_DIGITS, RATE_DIGITS = 4, 5, 2, 3, 2
_SKIPS = tuple(d for d in Decision if d not in (Decision.ENTERED, Decision.POSITION_OPEN))

Key = tuple[str, str]  # periodo e serie


def _means(values: tuple[float, ...], digits: int) -> list[str]:
    """Medie e rapporti: senza valori sono indefiniti, non sconosciuti."""
    return [number(value, digits, "undefined") for value in values]


def _count(value: int | None) -> str:
    return "-" if value is None else str(value)


def path_table(paths: dict[Key, SignalPath], weeks: dict[str, float]) -> str:
    """Il percorso da ammessi a eseguiti; `weeks` sono le settimane di calendario di ogni periodo."""
    rows = []
    for (period, name), path in paths.items():
        skips = [str(path.decisions[d]) for d in _SKIPS]
        rates = (ratio(1000 * path.entered, path.admitted), path.entered / weeks[period])
        counts = [path.admitted, path.decisions[Decision.POSITION_OPEN], path.flat, path.positive]
        rows.append([period, name, *map(str, counts), *skips, str(path.entered), *_means(rates, RATE_DIGITS)])
    header = ["Period", "Series", "Admitted", "Position open", "Flat", "Positive value"]
    header += [d.name.lower().replace("_", " ").capitalize() for d in _SKIPS]
    return "\n".join(markdown_table([*header, "Entered", "Entries per 1,000 signals", "Entries per week"], rows))


def factor_table(changes: dict[str, tuple[SignalPath, SignalPath]]) -> str:
    """I quattro rapporti fra validazione e test economico: il loro prodotto è il rapporto degli ingressi."""
    rows = []
    for name, (before, after) in changes.items():
        ratios = (*factor_ratios(before, after), ratio(after.entered, before.entered))
        rows.append([name, str(before.entered), str(after.entered), *_means(ratios, RATIO_DIGITS)])
    header = ["Series", "Validation entries", "Economic entries", "Admitted ratio", "Flat ratio", "Positive ratio"]
    return "\n".join(markdown_table([*header, "Entered ratio", "Entry ratio"], rows))


def cost_table(costs: dict[Key, CostSplit], flat: dict[Key, int]) -> str:
    """Le occasioni a posizione libera senza una delle due parti del costo stimato."""
    rows = []
    for key, cost in costs.items():
        counts = [flat[key], cost.positive, cost.without_spread, cost.without_commission]
        means = _means((cost.mean_spread_pips, cost.mean_commission_pips), PIP_DIGITS)
        rows.append([*key, *map(str, counts), *means])
    header = ["Period", "Series", "Flat", "Positive", "Without spread", "Without commission", "Mean spread (pips)"]
    return "\n".join(markdown_table([*header, "Mean commission (pips)"], rows))


def risk_table(gaps: dict[Key, dict[VolumeGap, int]], margin: dict[Key, int]) -> str:
    """I salti del conto per rischio, con il motivo, e per margine."""
    rows = [
        [*key, str(sum(found.values())), *(str(found[gap]) for gap in VolumeGap), str(margin[key])]
        for key, found in gaps.items()
    ]
    reasons = [gap.value.capitalize() for gap in VolumeGap]
    return "\n".join(markdown_table(["Period", "Family", "Risk skips", *reasons, "Margin skips"], rows))


def margin_table(skips: dict[Key, tuple[int, int]]) -> str:
    """I salti del conto per margine e quanti di quei segnali sono entrati a un lotto."""
    rows = [[*key, *map(str, counts)] for key, counts in skips.items()]
    return "\n".join(markdown_table(["Period", "Family", "Margin skips", "Entered at one lot"], rows))


def distribution_table(values: dict[Key, ValueDistribution]) -> str:
    """Il migliore valore atteso netto in pip; i quantili sono quelli di `entry_decisions.QUANTILES`."""
    rows = [
        [*key, str(v.signals), *_means((v.mean, *v.quantiles), PIP_DIGITS), str(v.positive)]
        for key, v in values.items()
    ]
    header = ["Period", "Signals of", "Signals", "Mean", "Min", "P1", "P25", "Median", "P75", "P99", "Max", "Positive"]
    return "\n".join(markdown_table(header, rows))


def _points(*values: float) -> list[str]:
    """Quote in punti percentuali."""
    return [number(100 * value, POINT_DIGITS) for value in values]


def swap_table(swaps: dict[Key, SwapEffects]) -> str:
    """La scomposizione per scambio, una riga per fattore; le chiavi sono `(famiglia, verso)`."""
    rows = []
    for key, swap in swaps.items():
        rows.append([*key, "start", *_points(swap.start), "-", "-"])
        rows += [[*key, name, *_points(*swap.spread(name))] for name in swap.effects]
        rows.append([*key, "residual", *_points(swap.residual), "-", "-"])
        rows.append([*key, "end", *_points(swap.end), "-", "-"])
    return "\n".join(markdown_table(["Family", "Direction", "Term", "Mean over orders", "Min", "Max"], rows))


def period_swap_table(swaps: dict[tuple[str, str, str], tuple[float, SwapEffects]]) -> str:
    """Gli effetti medi di ogni periodo prima di mediarli; le chiavi sono `(famiglia, verso, periodo)`.

    Il primo valore è la distanza media delle soglie del periodo.
    """
    rows = []
    for key, (distance, swap) in swaps.items():
        effects = [swap.spread(name)[0] for name in FACTORS]
        rows.append([*key, number(distance, PIP_DIGITS), *_points(swap.start, *effects, swap.residual, swap.end)])
    header = ["Family", "Direction", "Period", "Mean distance (pips)", "Start"]
    header += [name.capitalize() for name in FACTORS]
    return "\n".join(markdown_table([*header, "Residual", "End"], rows))


def split_table(groups: list[SplitGroup]) -> str:
    """I gruppi di una divisione, vuoti compresi."""
    rows = [
        [
            g.label,
            str(g.entries),
            str(g.known),
            str(g.unknown),
            number(g.net_pips, PIP_DIGITS),
            number(g.mean_net_pips, PIP_DIGITS, "undefined"),
            number(g.net_eur, EUR_DIGITS),
            _count(g.uncovered),
            number(g.uncovered_hours, HOUR_DIGITS),
        ]
        for g in groups
    ]
    header = ["Group", "Entries", "Known", "Unknown", "Net pips", "Mean net pips", "Net EUR", "Uncovered stretches"]
    return "\n".join(markdown_table([*header, "Uncovered hours"], rows))


def exclusion_table(found: dict[str, list[Exclusion]]) -> str:
    """Le esclusioni a posteriori di ogni serie; pip ed euro sono dei soli trade conosciuti rimasti."""
    rows = [
        [
            name,
            e.label,
            str(e.removed_entries),
            number(e.removed_pips, PIP_DIGITS),
            str(e.entries),
            str(e.unknown),
            number(e.net_pips, PIP_DIGITS),
            number(e.mean_net_pips, PIP_DIGITS, "undefined"),
            number(e.net_eur, EUR_DIGITS),
        ]
        for name, by_series in found.items()
        for e in by_series
    ]
    header = ["Series", "Retrospective exclusion", "Removed", "Removed pips", "Remaining", "Unknown", "Net pips"]
    return "\n".join(markdown_table([*header, "Mean net pips", "Net EUR"], rows))


def distance_table(units: dict[Key, DistanceUnits]) -> str:
    """Il risultato medio in pip e in unità di distanza."""
    rows = [
        [*key, str(u.known), str(u.excluded), *_means((u.mean_net_pips, u.mean_ratio, u.ratio_of_means), PIP_DIGITS)]
        for key, u in units.items()
    ]
    header = ["Period", "Series", "Known", "Excluded", "Mean net pips", "Mean of ratios", "Ratio of means"]
    return "\n".join(markdown_table(header, rows))


def quality_table(found: dict[Key, SelectionQuality]) -> str:
    """Brier e resa a un lotto; previste e osservate sono medie sugli ingressi."""
    rows = []
    for key, q in found.items():
        shares = [cell for pair in zip(q.predicted, q.observed) for cell in _means(pair, RATIO_DIGITS)]
        brier, entered = _means((q.brier, q.entered_brier), BRIER_DIGITS)
        pips = _means((q.expected_pips, q.gross_pips, q.net_pips), PIP_DIGITS)
        rows.append([*key, str(q.signals), brier, str(q.entries), entered, *shares, *pips])
    header = ["Period", "Family", "Signals", "Brier", "Entries", "Brier on entries"]
    for outcome in ("favourable", "adverse", "expiry"):
        header += [f"Predicted {outcome}", f"Observed {outcome}"]
    return "\n".join(markdown_table([*header, "Expected net pips", "Gross pips", "Net pips"], rows))


def drawdown_table(values: dict[str, dict]) -> str:
    """Il drawdown dell'intera serie, da `drawdown_values`: pip nel lotto fisso, euro e percento nel conto."""
    digits = {"pips": PIP_DIGITS, "eur": EUR_DIGITS, "percent": PIP_DIGITS}
    rows = [
        [name, unit, number(units[unit][0], digits[unit]), *units[unit][1:3], str(units["uncovered"][0])]
        for name, units in values.items()
        for unit in digits
        if unit in units
    ]
    return "\n".join(
        markdown_table(
            ["Series", "Unit", "Maximum drawdown", "Peak (UTC)", "Trough (UTC)", "Uncovered stretches"], rows
        )
    )
