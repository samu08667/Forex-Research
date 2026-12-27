"""Sensibilità ai costi a lista fissa e confronto fra due liste di trade (issue #64).

Le colonne sono quelle di `trade_columns` di una sola serie, una riga per segnale.
"""

from dataclasses import dataclass

import numpy as np

from forex_prediction.account import Decision, account_commission_pips, extra_cost_eur
from forex_prediction.analysis_archive import Columns
from forex_prediction.trade_concentration import is_account
from forex_prediction.validation_simulations import ExecutedTrades, check_extra_cost, period_counts
from forex_prediction.windows import PIP_MID2

IDENTITY_TOLERANCE_PIPS = 1e-9  # solo l'arrotondamento in virgola mobile


@dataclass(frozen=True)
class CostBreakdown:
    """Totali in pip dei trade conosciuti: movimento del mid, spread, lordo, commissioni e netto."""

    known: int
    mid_pips: float
    spread_pips: float
    gross_pips: float
    commission_pips: float
    net_pips: float


def cost_breakdown(columns: Columns) -> CostBreakdown:
    """Scompone il netto e verifica trade per trade che lo spread sia contato una volta sola.

    Per ogni trade conosciuto: movimento del mid meno i due mezzi spread = lordo; lordo meno commissioni = netto,
    altrimenti `ValueError`. Anche un mezzo spread negativo è `ValueError` (ADR 0007, decisione 8): un mid sbagliato
    cambia insieme movimento e spread, quindi le identità da sole non lo vedono.
    La commissione viene dalla colonna `commission_pips` a un lotto e nel conto si ricalcola da `commission_eur`, volume
    e mid delle due esecuzioni. Vale solo per le simulazioni originali: il netto di una simulazione rifatta con un costo
    extra contiene anche l'extra, che qui non torna.
    """
    trades = {name: values[columns["known"]] for name, values in columns.items()}
    side = trades["choice"].astype(np.int64)  # +1 long, -1 short
    mid = side * (trades["exit_mid2"] - trades["entry_mid2"]) / PIP_MID2
    half_entry = side * (2 * trades["entry_price"] - trades["entry_mid2"]) / PIP_MID2
    half_exit = side * (trades["exit_mid2"] - 2 * trades["exit_price"]) / PIP_MID2
    negative = int(((half_entry < 0) | (half_exit < 0)).sum())
    if negative:
        raise ValueError(f"mezzo spread negativo in {negative} trade")
    spread, gross, net = half_entry + half_exit, trades["gross_pips"], trades["net_pips"]
    account_commission = account_commission_pips(
        trades["commission_eur"] / 2, trades["volume_c"], trades["entry_mid2"], trades["exit_mid2"]
    )
    commission = np.where(trades["simulation"] == "account", account_commission, trades["commission_pips"])
    for left, right, identity in (
        (mid - spread, gross, "movimento del mid meno spread diverso dal lordo"),
        (gross - commission, net, "lordo meno commissioni diverso dal netto"),
    ):
        wrong = int((~(np.abs(left - right) <= IDENTITY_TOLERANCE_PIPS)).sum())  # la negazione rifiuta anche `nan`
        if wrong:
            raise ValueError(f"{identity} in {wrong} trade")
    totals = (float(values.sum()) for values in (mid, spread, gross, commission, net))
    return CostBreakdown(len(net), *totals)


def quote_wait_ms(columns: Columns) -> np.ndarray:
    """Millisecondi dal segnale alla prima quotazione usata per l'ingresso, per i soli trade eseguiti."""
    entered = columns["decision"] == Decision.ENTERED
    return columns["entry_ms"][entered] - columns["signal_ms"][entered]


def with_extra_cost(columns: Columns, extra_cost_pips: float) -> Columns:
    """Lista fissa: stessi trade, volumi e uscite, con `extra_cost_pips` in meno sul netto.

    Cambiano solo `net_pips` e `net_eur`; gli ignoti e i segnali senza ingresso restano `nan`.
    """
    check_extra_cost(extra_cost_pips)
    return columns | {
        "net_pips": columns["net_pips"] - extra_cost_pips,
        "net_eur": columns["net_eur"] - extra_cost_eur(extra_cost_pips, columns["volume_c"], columns["exit_mid2"]),
    }


@dataclass(frozen=True)
class SeriesResult:
    """Conteggi e risultato di una serie; con almeno un ignoto i totali sono `nan`."""

    entries: int
    known: int
    unknown: int
    mean_net_pips: float  # sui conosciuti
    net_pips: float  # `nan` con almeno un ignoto
    net_eur: float | None  # None a un lotto


def series_result(columns: Columns) -> SeriesResult:
    """Ingressi, ignoti e risultato netto di una serie, in pip e, per il conto, in euro."""
    entered = columns["decision"] == Decision.ENTERED
    counts = period_counts(ExecutedTrades(columns["entry_ms"][entered], columns["net_pips"][entered]))
    return SeriesResult(
        counts.entries,
        counts.known,
        counts.unknown,
        counts.mean_net_pips,
        counts.total_net_pips,
        float(columns["net_eur"][entered].sum()) if is_account(columns) else None,
    )


@dataclass(frozen=True)
class ListChange:
    """Differenza fra due liste di trade dei medesimi segnali; con un ignoto fra i sommati il valore è `nan`.

    La variazione del totale è: variazione sui comuni - tolti + aggiunti.
    """

    common: int
    removed: int
    added: int
    common_change_pips: float
    removed_pips: float  # netti originali
    added_pips: float  # netti dello scenario
    common_change_eur: float | None
    removed_eur: float | None
    added_eur: float | None
    resized: int | None  # comuni con volume cambiato; None a un lotto


def list_change(before: Columns, after: Columns) -> ListChange:
    """Divide i trade per segnale in comuni, tolti e aggiunti; `ValueError` se segnali o simulazione sono diversi."""
    if not np.array_equal(before["signal_ms"], after["signal_ms"]):
        raise ValueError("le due liste hanno segnali diversi")
    if not np.array_equal(before["simulation"], after["simulation"]):
        raise ValueError("le due liste sono di simulazioni diverse")
    was, now = (columns["decision"] == Decision.ENTERED for columns in (before, after))
    common, removed, added = was & now, was & ~now, ~was & now

    def changes(name: str) -> tuple[float, float, float]:
        return (
            float((after[name][common] - before[name][common]).sum()),
            float(before[name][removed].sum()),
            float(after[name][added].sum()),
        )

    account = is_account(before)
    return ListChange(
        int(common.sum()),
        int(removed.sum()),
        int(added.sum()),
        *changes("net_pips"),
        *(changes("net_eur") if account else (None, None, None)),
        int((before["volume_c"][common] != after["volume_c"][common]).sum()) if account else None,
    )


def column_differences(before: Columns, after: Columns) -> list[str]:
    """Nomi, in ordine, delle colonne diverse o presenti in una sola tabella; due `nan` sono uguali."""
    return sorted(
        name
        for name in before.keys() | after.keys()
        if name not in before
        or name not in after
        or not np.array_equal(before[name], after[name], equal_nan=before[name].dtype.kind == "f")
    )
