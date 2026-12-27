"""Tabelle della sensibilità ai costi (issue #64), in inglese come il resoconto.

I calcoli sono di `cost_sensitivity`, `entry_decisions` ed `economic_robustness`; si arrotonda solo qui. «unknown» è un
totale con almeno un esito ignoto, «undefined» una media senza valori, «-» una quantità che a un lotto non esiste.
Le chiavi `(serie o famiglia, costo extra in pip)` danno le prime colonne di una riga.
"""

import math
from dataclasses import dataclass

import numpy as np

from forex_prediction.account import Decision
from forex_prediction.cost_sensitivity import CostBreakdown, ListChange, SeriesResult
from forex_prediction.economic_robustness import VolumeEffect
from forex_prediction.economic_robustness_tables import EUR_DIGITS, LOT_DIGITS, PIP_DIGITS, number
from forex_prediction.entry_decisions import SignalPath
from forex_prediction.walkforward import markdown_table

Key = tuple[str, float]  # serie o famiglia, e costo extra in pip
ONE_SECOND_MS = 1000


@dataclass(frozen=True)
class Scenario:
    """Una serie con un costo extra, accanto alla stessa serie originale."""

    result: SeriesResult
    original: SeriesResult
    balance_eur: float | None  # saldo finale del conto; None a un lotto


def total_changes(change: ListChange) -> tuple[float, float | None]:
    """La variazione del totale in pip e in euro (None a un lotto): sui comuni, meno i tolti, più gli aggiunti."""
    pips = change.common_change_pips - change.removed_pips + change.added_pips
    if change.common_change_eur is None:
        return pips, None
    return pips, change.common_change_eur - change.removed_eur + change.added_eur


def _key(key: Key) -> list[str]:
    name, extra_cost_pips = key
    return [name, number(extra_cost_pips, 1)]


def breakdown_table(breakdowns: dict[str, CostBreakdown]) -> str:
    """Il netto dei trade originali, dal movimento del mid allo spread e alle commissioni."""
    rows = [
        [
            name,
            str(b.known),
            *(number(v, PIP_DIGITS) for v in (b.mid_pips, b.spread_pips, b.gross_pips)),
            *(number(v, PIP_DIGITS) for v in (b.commission_pips, b.net_pips)),
        ]
        for name, b in breakdowns.items()
    ]
    return "\n".join(markdown_table(["Series", "Known", "Mid movement", "Spread", "Gross", "Commissions", "Net"], rows))


def wait_table(waits: dict[str, np.ndarray]) -> str:
    """L'attesa della prima quotazione usata per l'ingresso, in millisecondi, per i soli eseguiti."""
    rows = []
    for name, wait in waits.items():
        quantiles = np.percentile(wait, (50, 90, 99)) if len(wait) else (math.nan,) * 3
        over = int((wait > ONE_SECOND_MS).sum())
        rows.append([name, str(len(wait)), *(number(float(q), 0, "undefined") for q in quantiles), str(over)])
    return "\n".join(markdown_table(["Series", "Entries", "Median (ms)", "P90 (ms)", "P99 (ms)", "Over 1 s"], rows))


def fixed_table(scenarios: dict[Key, Scenario]) -> str:
    """Conteggi e risultato di ogni serie con il costo extra, e la variazione sull'originale."""
    rows = []
    for key, scenario in scenarios.items():
        result, original = scenario.result, scenario.original
        change_eur = None if result.net_eur is None else result.net_eur - original.net_eur
        rows.append(
            [
                *_key(key),
                *map(str, (result.entries, result.known, result.unknown)),
                number(result.mean_net_pips, PIP_DIGITS, "undefined"),
                number(result.net_pips, PIP_DIGITS),
                number(result.net_pips - original.net_pips, PIP_DIGITS),
                *(number(v, EUR_DIGITS) for v in (result.net_eur, change_eur, scenario.balance_eur)),
            ]
        )
    header = ["Series", "Extra pips", "Entries", "Known", "Unknown", "Mean", "Total", "Change", "Account EUR"]
    return "\n".join(markdown_table([*header, "Change EUR", "Final balance"], rows))


replay_table = fixed_table  # le stesse colonne per le simulazioni rifatte


def weight_table(effects: dict[Key, VolumeEffect]) -> str:
    """Il peso dei volumi nel costo extra a lista fissa: `effects` è `volume_effect` sulle variazioni in euro."""
    rows = []
    for (family, extra_cost_pips), effect in effects.items():
        per_pip = effect.eur / effect.known / extra_cost_pips if effect.known else math.nan
        rows.append(
            [
                family,
                number(effect.mean_lots, LOT_DIGITS, "undefined"),
                number(per_pip, EUR_DIGITS, "undefined"),
                number(extra_cost_pips, 1),
                *(number(v, EUR_DIGITS) for v in (effect.eur_at_mean_volume, effect.volume_effect)),
            ]
        )
    header = ["Family", "Mean lots", "EUR per extra pip", "Extra pips", "EUR at mean volume", "Volume effect"]
    return "\n".join(markdown_table(header, rows))


def path_table(paths: dict[Key, SignalPath]) -> str:
    """I motivi d'ingresso e di salto di ogni scenario."""
    rows = [
        [
            *_key(key),
            *map(
                str,
                (
                    path.decisions[Decision.POSITION_OPEN],
                    path.positive,
                    path.decisions[Decision.RISK],
                    path.decisions[Decision.MARGIN_INSUFFICIENT],
                    path.entered,
                ),
            ),
        ]
        for key, path in paths.items()
    ]
    header = ["Series", "Extra pips", "Position open", "Positive value", "Risk", "Margin", "Entered"]
    return "\n".join(markdown_table(header, rows))


def change_table(changes: dict[Key, ListChange]) -> str:
    """Comuni, tolti e aggiunti della simulazione rifatta rispetto all'originale, in pip e in euro."""
    rows = []
    for key, change in changes.items():
        pips, eur = total_changes(change)
        counts = (change.common, change.removed, change.added)
        rows.append(
            [
                *_key(key),
                *map(str, counts),
                "-" if change.resized is None else str(change.resized),
                *(number(v, PIP_DIGITS) for v in (change.common_change_pips, change.removed_pips, change.added_pips)),
                number(pips, PIP_DIGITS),
                *(number(v, EUR_DIGITS) for v in (change.common_change_eur, change.removed_eur, change.added_eur)),
                number(eur, EUR_DIGITS),
            ]
        )
    header = ["Series", "Extra pips", "Common", "Removed", "Added", "Resized", "Change on common", "Removed pips"]
    header += ["Added pips", "Total change", "Change on common EUR", "Removed EUR", "Added EUR", "Total change EUR"]
    return "\n".join(markdown_table(header, rows))
