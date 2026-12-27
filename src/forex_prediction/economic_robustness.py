"""Robustezza economica delle sei simulazioni (issue #62): quanto pesano pochi trade, il volume e gli ingressi saltati.

I due criteri sono quelli originali del test economico e le letture vengono da `economic_test`: qui si applicano a
tutte le serie. Decide solo il lotto fisso dei primi classificati; per le altre serie la lettura è descrittiva.

I trade tolti si scelgono dopo aver visto il risultato: il totale rimasto misura la concentrazione, non un rendimento
atteso. Un risultato sconosciuto conta fra gli ingressi e resta fuori da media, esclusioni e totali rimasti.
"""

import math
from dataclasses import dataclass

import numpy as np

from forex_prediction.account import CENTI_LOTS_PER_LOT, Decision
from forex_prediction.analysis_archive import Columns, join_columns
from forex_prediction.blocks import BlockInterval, assign_blocks, block_layout, block_sums
from forex_prediction.brier import ECONOMIC_BOUNDARIES
from forex_prediction.economic_test import TrimmedTotal, known_blocks, lower_bound_reading, trimmed_total
from forex_prediction.pip_blocks import known_series, weeks_with_known
from forex_prediction.trade_concentration import rows_where
from forex_prediction.validation_simulations import ExecutedTrades, PeriodCounts, period_counts


def without_best(net_pips: np.ndarray) -> tuple[int, float]:
    """Trade tolti (0 o 1) e totale netto dei conosciuti senza il migliore; a pari merito se ne toglie uno solo."""
    known = np.sort(net_pips[np.isfinite(net_pips)])
    return min(len(known), 1), float(known[:-1].sum())


@dataclass(frozen=True)
class SeriesRobustness:
    """Conteggi, intervalli, esclusioni e letture dei due criteri di una serie."""

    counts: PeriodCounts
    active_weeks: int  # settimane con almeno un trade conosciuto
    intervals: tuple[BlockInterval, ...]
    lower_bound: str  # criterio 1
    best_removed: int
    best_residual: float  # senza lettura: la specifica dà una regola solo per il miglior 5%
    trimmed: TrimmedTotal  # criterio 2


def series_robustness(
    trades: ExecutedTrades, intervals: tuple[BlockInterval, ...], boundaries: list[int] = ECONOMIC_BOUNDARIES
) -> SeriesRobustness:
    """I due criteri di una serie; le durate dei blocchi sono quelle di `intervals`, fissate in validazione.

    Senza nessun intervallo i blocchi sono di una settimana e la lettura è quella di `lower_bound_reading`.
    """
    durations = tuple(i.weeks for i in intervals) or (1,)
    return SeriesRobustness(
        period_counts(trades),
        weeks_with_known(trades, boundaries),
        intervals,
        lower_bound_reading(intervals, known_blocks(trades, durations, boundaries)),
        *without_best(trades.net_pips),
        trimmed_total(trades.net_pips),
    )


@dataclass(frozen=True)
class EntryGroup:
    """Segnali con gli stessi ingressi nelle due simulazioni e i loro totali: `nan` con almeno un ignoto."""

    entries: int
    unknown: int  # segnali con almeno un esito ignoto fra le simulazioni entrate
    one_lot_pips: float | None  # None: il lotto fisso non entra in questi segnali
    account_pips: float | None  # None: il conto non entra in questi segnali
    account_eur: float | None


def entry_groups(columns: Columns) -> dict[str, EntryGroup]:
    """I segnali di una famiglia divisi fra entrambe le simulazioni, solo lotto fisso e solo conto.

    `columns` sono le righe di `trade_columns` di una famiglia. `ValueError` se le simulazioni hanno segnali diversi.
    """
    one_lot, account = (rows_where(columns, simulation=name) for name in ("one_lot", "account"))
    if not np.array_equal(one_lot["signal_ms"], account["signal_ms"]):
        raise ValueError("lotto fisso e conto hanno segnali diversi")
    lot_in, account_in = (sim["decision"] == Decision.ENTERED for sim in (one_lot, account))
    unknown = (lot_in & np.isnan(one_lot["net_pips"])) | (account_in & np.isnan(account["net_pips"]))

    def group(rows: np.ndarray, lot_enters: bool, account_enters: bool) -> EntryGroup:
        return EntryGroup(
            int(rows.sum()),
            int(unknown[rows].sum()),
            float(one_lot["net_pips"][rows].sum()) if lot_enters else None,
            float(account["net_pips"][rows].sum()) if account_enters else None,
            float(account["net_eur"][rows].sum()) if account_enters else None,
        )

    return {
        "both": group(lot_in & account_in, True, True),
        "one_lot_only": group(lot_in & ~account_in, True, False),
        "account_only": group(~lot_in & account_in, False, True),
    }


@dataclass(frozen=True)
class VolumeEffect:
    """Risultato in euro del conto diviso in due: gli stessi trade tutti al volume medio, e l'effetto del volume."""

    known: int
    mean_lots: float  # `nan` senza trade conosciuti
    eur: float
    eur_at_mean_volume: float
    volume_effect: float


def volume_effect(volume_c: np.ndarray, net_eur: np.ndarray) -> VolumeEffect:
    """Identità contabile sui trade conosciuti del conto, non una nuova simulazione.

    Con `v` lotti ed `e` euro per lotto di ogni trade: euro = media(v) · somma(e) + somma((v − media(v)) · e).
    """
    known = np.isfinite(net_eur)
    lots, eur = volume_c[known] / CENTI_LOTS_PER_LOT, net_eur[known]
    if not len(eur):
        return VolumeEffect(0, math.nan, 0.0, 0.0, 0.0)
    per_lot, mean = eur / lots, float(lots.mean())
    at_mean, effect = mean * float(per_lot.sum()), float(((lots - mean) * per_lot).sum())
    return VolumeEffect(len(eur), mean, float(eur.sum()), at_mean, effect)


def weekly_columns(series: dict[str, ExecutedTrades], boundaries: list[int] = ECONOMIC_BOUNDARIES) -> Columns:
    """Una riga per serie e settimana d'ingresso, anche vuota o parziale: ingressi, esiti e somma dei pip conosciuti."""
    layout = block_layout(boundaries, 1)
    n = len(layout.start_ms)
    parts = []
    for name, trades in series.items():
        entries = np.bincount(assign_blocks(layout, trades.entry_ms), minlength=n)
        entry_ms, pips = known_series(trades)
        sums, known = block_sums(pips, assign_blocks(layout, entry_ms), n)
        parts.append(
            {
                "series": np.full(n, name),
                "week_start_ms": layout.start_ms,
                "week_end_ms": np.append(layout.start_ms[1:], layout.end_ms),
                "entries": entries,
                "known": known,
                "unknown": entries - known,
                "net_pips": sums,
            }
        )
    return join_columns(parts)
