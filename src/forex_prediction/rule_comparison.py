"""Esposizione delle serie a un lotto e confronti fra modelli e regole semplici (issue #65).

Modelli e regole passano dalla stessa simulazione, ma entrano in momenti e in numero diversi: qui i trade non si
abbinano. Un confronto è sempre modello meno regola, sulla media dei pip netti conosciuti e sul totale del periodo.
L'incertezza viene da blocchi di calendario comuni alle due serie, con le stesse estrazioni.

Un risultato sconosciuto conta fra gli ingressi, occupa la posizione e rende sconosciuto il totale, non la media
(ADR 0007, decisioni 4 e 5). Le colonne sono quelle di `trade_columns` di una sola serie a un lotto. Qui stanno i soli
calcoli: tabelle e resoconto sono di chi chiama.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from forex_prediction.account import Decision
from forex_prediction.analysis_archive import Columns
from forex_prediction.block_draws import draw_totals
from forex_prediction.calibration import block_difference, group_difference
from forex_prediction.cost_sensitivity import cost_breakdown, series_result
from forex_prediction.entry_decisions import SignalPath, ratio, signal_path
from forex_prediction.pip_blocks import known_series
from forex_prediction.predictive_test import PairedComparison
from forex_prediction.simple_rules import HOUR_MS
from forex_prediction.trading_calendar import Session
from forex_prediction.validation_simulations import ExecutedTrades, period_counts

READINGS = ("model higher", "inconclusive", "rule higher")


def eligible_path(columns: Columns, eligible: np.ndarray) -> SignalPath:
    """Il percorso dei soli segnali idonei; `eligible` è un bool per riga di `columns`."""
    return signal_path({"decision": columns["decision"][eligible]})


@dataclass(frozen=True)
class MarketTime:
    """Quanto a lungo una serie ha una posizione aperta, nelle sole ore di mercato aperto del periodo."""

    entries: int
    hours: float  # ore con la posizione aperta
    open_hours: float  # ore delle sessioni dentro il periodo

    @property
    def share(self) -> float:
        """Quota delle ore di mercato aperto con una posizione, `nan` senza sessioni nel periodo."""
        return ratio(self.hours, self.open_hours)

    @property
    def mean_hours(self) -> float:
        """Ore di mercato aperto per ingresso, `nan` senza ingressi."""
        return ratio(self.hours, self.entries)


def market_time(columns: Columns, sessions: list[Session], boundaries: list[int]) -> MarketTime:
    """Le ore di ogni trade dall'ingresso all'uscita, dentro le sessioni e dentro `[boundaries[0], boundaries[-1])`.

    Con l'uscita sconosciuta il trade arriva a `busy_until_ms`. Le sessioni sono disgiunte: se si sovrapponessero le
    ore comuni conterebbero due volte.
    """
    entered = columns["decision"] == Decision.ENTERED
    start, exit_ms = columns["entry_ms"][entered], columns["exit_ms"][entered]
    end = np.where(exit_ms == -1, columns["busy_until_ms"][entered], exit_ms)
    opens = np.array([max(s.open_ms, boundaries[0]) for s in sessions], dtype=np.int64)
    closes = np.array([min(s.close_ms, boundaries[-1]) for s in sessions], dtype=np.int64)
    shared = np.minimum(end[:, None], closes) - np.maximum(start[:, None], opens)
    return MarketTime(
        int(entered.sum()),
        float(np.maximum(shared, 0).sum() / HOUR_MS),
        float(np.maximum(closes - opens, 0).sum() / HOUR_MS),
    )


@dataclass(frozen=True)
class RuleComparison:
    """Un modello contro una regola semplice: differenze modello meno regola, con le letture di `READINGS`."""

    model: str
    rule: str
    mean: PairedComparison  # media dei pip netti conosciuti per trade
    total: PairedComparison  # pip netti del periodo; `nan` e incompleto con un ignoto in una delle due serie


def compare_with_rule(
    model: str, rule: str, own: ExecutedTrades, other: ExecutedTrades, boundaries: list[int]
) -> RuleComparison:
    """Confronto del modello, con i trade `own`, e della regola, con i trade `other`, per ogni durata dei blocchi.

    Nel totale un'estrazione senza trade vale zero; con un ignoto il totale osservato è `nan` e il confronto incompleto.
    Un trade sta nel blocco del suo ingresso; `ValueError` se un ingresso conosciuto è fuori dal periodo.
    """
    (own_ms, own_pips), (other_ms, other_pips) = known_series(own), known_series(other)
    pips, entry_ms = np.concatenate([own_pips, other_pips]), np.concatenate([own_ms, other_ms])
    from_model = np.arange(len(pips)) < len(own_pips)
    groups = (pips, entry_ms, from_model, ~from_model, READINGS, boundaries)
    total = period_counts(own).total_net_pips - period_counts(other).total_net_pips
    return RuleComparison(
        model,
        rule,
        group_difference("mean per trade", *groups),
        block_difference("total", draw_totals, total, *groups),
    )


@dataclass(frozen=True)
class OppositeRules:
    """Quanto due regole di lato opposto sono speculari, e da dove viene la somma dei loro totali.

    Stessi segnali e stesse uscite non bastano a ridurre la somma ai soli costi: con più quotazioni nello stesso
    millisecondo long e short prendono ciascuno la meno favorevole, e il movimento del mid non si annulla. Con almeno un
    ignoto somma e parti sono `nan`.
    """

    entries: tuple[int, int]  # long, short
    same_signal: int  # segnali con ingresso in entrambe
    same_exit: int  # fra questi, stessa uscita conosciuta
    mid_pips: float  # movimento del mid delle due regole insieme
    spread_pips: float  # costo, positivo
    commission_pips: float  # costo, positivo
    combined_pips: float  # somma dei due totali: mid meno spread meno commissioni


def opposite_rules(long: Columns, short: Columns) -> OppositeRules:
    """Ingressi e uscite in comune fra le due regole, per segnale, e scomposizione della somma dei totali.

    `ValueError` se i segnali sono diversi o se i costi di un trade non tornano (`cost_breakdown`).
    """
    if not np.array_equal(long["signal_ms"], short["signal_ms"]):
        raise ValueError("le due regole hanno segnali diversi")
    both = (long["decision"] == Decision.ENTERED) & (short["decision"] == Decision.ENTERED)
    same_exit = both & (long["exit_ms"] == short["exit_ms"]) & (long["exit_ms"] != -1)
    results = series_result(long), series_result(short)
    costs = cost_breakdown(long), cost_breakdown(short)  # solo trade conosciuti
    parts = (sum(getattr(cost, name) for cost in costs) for name in ("mid_pips", "spread_pips", "commission_pips"))
    unknown = any(result.unknown for result in results)
    return OppositeRules(
        (results[0].entries, results[1].entries),
        int(both.sum()),
        int(same_exit.sum()),
        *(math.nan if unknown else part for part in parts),
        results[0].net_pips + results[1].net_pips,
    )
