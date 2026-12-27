"""Tabelle della robustezza economica (issue #62), in inglese come il resoconto in `docs/research/`.

I calcoli sono di `economic_robustness`. «unknown» è un totale con almeno un esito ignoto, «undefined» una media o un
limite senza trade conosciuti, «-» una quantità che non riguarda la riga.
"""

import math

from forex_prediction import economic_test
from forex_prediction.blocks import N_RESAMPLES
from forex_prediction.economic_robustness import EntryGroup, SeriesRobustness, VolumeEffect
from forex_prediction.walkforward import markdown_table

READINGS = {
    economic_test.SATISFIED: "satisfied",
    economic_test.NOT_SATISFIED: "not satisfied",
    economic_test.INSUFFICIENT_EVIDENCE: "insufficient evidence",
    economic_test.CANNOT_SUPPORT: "cannot support an advantage",
    economic_test.INCOMPLETE_COMPARISON: "incomplete comparison",
    economic_test.DEPENDS_ON_DURATION: "depends on block duration",
}
PIP_DIGITS, EUR_DIGITS, LOT_DIGITS = 4, 2, 4


def number(value: float | None, digits: int, missing: str = "unknown") -> str:
    """Il valore con `digits` decimali, `missing` se è `nan` e «-» se è `None`; uno zero non ha segno."""
    if value is None:
        return "-"
    return missing if math.isnan(value) else f"{round(value, digits) + 0.0:.{digits}f}"


def _drawdown(units: dict[str, list]) -> str:
    """Il drawdown massimo di una serie di `drawdown_values`: pip nel lotto fisso, euro e percento nel conto."""
    if "pips" in units:
        return f"{number(units['pips'][0], PIP_DIGITS)} pips"
    return f"{number(units['eur'][0], EUR_DIGITS)} EUR ({number(units['percent'][0], PIP_DIGITS)}%)"


def result_table(
    found: dict[str, SeriesRobustness], drawdowns: dict[str, dict], balances: dict[str, float], primary: set[str]
) -> str:
    """Conteggi, pip, drawdown e saldo; `primary` sono le serie a un lotto dei primi classificati, che decidono."""
    rows = [
        [
            name,
            "primary" if name in primary else "descriptive",
            str(series.counts.entries),
            str(series.counts.known),
            str(series.counts.unknown),
            number(series.counts.total_net_pips, PIP_DIGITS),
            number(series.counts.mean_net_pips, PIP_DIGITS, "undefined"),
            _drawdown(drawdowns[name]),
            number(balances.get(name), EUR_DIGITS),
        ]
        for name, series in found.items()
    ]
    header = ["Series", "Role", "Entries", "Known", "Unknown", "Total net pips", "Mean net pips", "Maximum drawdown"]
    return "\n".join(markdown_table([*header, "Final balance (EUR)"], rows))


def interval_table(found: dict[str, SeriesRobustness], total_weeks: int) -> str:
    """Il criterio 1: una riga per serie e durata dei blocchi, con le estrazioni definite e indefinite.

    Una serie senza intervalli resta con una riga, senza durata né limiti.
    """
    rows = []
    for name, series in found.items():
        weeks, reading = [str(series.active_weeks), str(total_weeks)], READINGS[series.lower_bound]
        for i in series.intervals:
            limits = [number(value, PIP_DIGITS, "undefined") for value in (i.mean, i.lower, i.upper)]
            draws = [str(N_RESAMPLES - i.undefined), str(i.undefined)]
            rows.append([name, str(i.weeks), *weeks, *limits, *draws, reading])
        if not series.intervals:
            rows.append([name, "-", *weeks, *["-"] * 5, reading])
    header = ["Series", "Block weeks", "Active weeks", "Total weeks", "Mean", "Lower", "Upper", "Defined draws"]
    return "\n".join(markdown_table([*header, "Undefined draws", "Criterion 1"], rows))


def removal_table(found: dict[str, SeriesRobustness]) -> str:
    """Il totale senza il miglior trade e senza il miglior 5% (criterio 2); con ignoti vale per i soli conosciuti."""
    rows = []
    for name, series in found.items():
        note = " (known outcomes only)" if series.counts.unknown else ""
        rows.append(
            [
                name,
                str(series.counts.known),
                str(series.counts.unknown),
                str(series.best_removed),
                number(series.best_residual, PIP_DIGITS) + note,
                str(series.trimmed.excluded),
                number(series.trimmed.residual_total, PIP_DIGITS) + note,
                READINGS[series.trimmed.reading],
            ]
        )
    header = ["Series", "Known", "Unknown", "Best removed", "Remaining total", "Best 5% removed", "Remaining total"]
    return "\n".join(markdown_table([*header, "Criterion 2"], rows))


def entry_group_table(groups: dict[str, dict[str, EntryGroup]], reasons: dict[str, dict[str, dict[str, int]]]) -> str:
    """I gruppi di `entry_groups` di ogni famiglia; `reasons` sono i motivi di `economic_counts` per simulazione."""
    rows = []
    for family, found in groups.items():
        skipped = {"both": {}, "one_lot_only": reasons[family]["account"], "account_only": reasons[family]["one_lot"]}
        for name, group in found.items():
            why = [f"{reason.lower().replace('_', ' ')} {count}" for reason, count in skipped[name].items()]
            rows.append(
                [
                    family,
                    name.replace("_", " "),
                    str(group.entries),
                    str(group.unknown),
                    number(group.one_lot_pips, PIP_DIGITS),
                    number(group.account_pips, PIP_DIGITS),
                    number(group.account_eur, EUR_DIGITS),
                    ", ".join(why) or "-",
                ]
            )
    header = ["Family", "Signals entered by", "Entries", "Unknown", "One-lot net pips", "Account net pips"]
    return "\n".join(markdown_table([*header, "Account EUR", "Reason the other did not enter"], rows))


def volume_table(effects: dict[str, VolumeEffect]) -> str:
    """Gli euro del conto divisi fra risultato a volume medio ed effetto del volume, una riga per famiglia."""
    rows = [
        [
            family,
            str(effect.known),
            number(effect.mean_lots, LOT_DIGITS, "undefined"),
            *(number(v, EUR_DIGITS) for v in (effect.eur, effect.eur_at_mean_volume, effect.volume_effect)),
        ]
        for family, effect in effects.items()
    ]
    header = ["Family", "Known trades", "Mean lots", "Account EUR", "EUR at mean volume", "Volume effect"]
    return "\n".join(markdown_table(header, rows))
