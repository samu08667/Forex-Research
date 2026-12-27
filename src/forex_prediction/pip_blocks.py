"""Pip netti dei trade eseguiti nei blocchi settimanali del loro ingresso.

Un trade appartiene al blocco dell'istante UTC del suo ingresso, anche se la posizione si chiude in un blocco
successivo. Solo i risultati conosciuti entrano nei contributi; i blocchi senza risultati conosciuti, parziali
compresi, restano al loro posto con contributo zero. La durata dei blocchi è comune alle sei serie (tre
candidati, lotto fisso e conto) e l'intervallo della media si stima per ciascuna serie. Le regole stanno
nell'ADR 0009, decisioni 2–7.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from forex_prediction.blocks import (
    N_RESAMPLES,
    N_SHUFFLES,
    BlockInterval,
    BlockLayout,
    CheckOutcome,
    DurationChoice,
    assign_blocks,
    block_contributions,
    block_interval,
    block_layout,
    checks_table,
    duration_choice,
    interval_cells,
)
from forex_prediction.brier import QUARTER_STARTS_UTC
from forex_prediction.validation_simulations import ExecutedTrades
from forex_prediction.walkforward import markdown_table


def known_series(trades: ExecutedTrades) -> tuple[np.ndarray, np.ndarray]:
    """Istanti d'ingresso e pip netti dei soli trade con risultato conosciuto, nell'ordine dei trade."""
    known = trades.known
    return trades.entry_ms[known], trades.net_pips[known]


def pip_contributions(trades: ExecutedTrades, layout: BlockLayout) -> np.ndarray:
    """Contributo di ogni blocco ai pip netti: un valore per blocco, nell'ordine di `layout`.

    Ogni operazione va al blocco dell'istante UTC del suo ingresso, non del segnale
    (riga 195: «assegniamo ogni operazione al blocco temporale dell’ingresso eseguito»).
    Ogni risultato conosciuto pesa uguale: il contributo è la somma degli scarti dei suoi pip netti dalla media
    dei conosciuti. Un blocco senza risultati conosciuti resta al suo posto nel vettore
    (riga 203: «Una settimana senza risultati conosciuti contribuisce zero»).
    """
    entry_ms, net_pips = known_series(trades)
    block = assign_blocks(layout, entry_ms)
    return block_contributions(net_pips, block, len(layout.start_ms))


def weeks_with_known(trades: ExecutedTrades, boundaries: list[int]) -> int:
    """Blocchi di una settimana in cui entra almeno un trade con risultato conosciuto."""
    entry_ms, _ = known_series(trades)
    return blocks_hit(block_layout(boundaries, 1), entry_ms)


def blocks_hit(layout: BlockLayout, entry_ms: np.ndarray) -> int:
    """Blocchi di `layout` che contengono almeno uno degli istanti `entry_ms`."""
    return len(np.unique(assign_blocks(layout, entry_ms)))


def total_weeks(boundaries: list[int]) -> int:
    """Blocchi di una settimana dei trimestri `boundaries`, parziali e senza trade compresi."""
    return len(block_layout(boundaries, 1).start_ms)


@dataclass(frozen=True)
class PipBlocks:
    """Durata comune alle sei serie, intervalli per serie e durata, e conteggi riportati accanto alla media.

    Le chiavi di `intervals`, `known` e `weeks_with_known` sono i nomi delle serie; ogni serie ha un intervallo
    per durata in gioco, nell'ordine di `duration.durations`.
    """

    duration: DurationChoice
    intervals: dict[str, tuple[BlockInterval, ...]]
    known: dict[str, int]
    weeks_with_known: dict[str, int]
    total_weeks: int


def pip_blocks(
    series: dict[str, ExecutedTrades],
    boundaries: list[int] = QUARTER_STARTS_UTC,
    n_shuffles: int = N_SHUFFLES,
    n_resamples: int = N_RESAMPLES,
    stratified: bool = False,
) -> PipBlocks:
    """Durata comune e intervalli al 95% dei pip netti medi di ciascuna serie.

    Le chiavi di `series` sono `"<famiglia> <simulazione>"` (per esempio `"logistic one_lot"`). La durata si
    sceglie con la verifica della dipendenza sulle serie insieme
    (riga 203: «Usiamo una durata comune alle sei simulazioni»); poi, per ogni serie e per ogni durata in gioco,
    l'intervallo della media dei pip netti conosciuti con ricampionamento a blocchi, che conta le estrazioni
    indefinite (riga 218: «quante delle 10.000 estrazioni hanno prodotto un valore indefinito»).
    `stratified` cambia solo gli intervalli (variante della decisione 7), non la verifica della dipendenza.
    """
    known_by_name = {name: known_series(trades) for name, trades in series.items()}
    duration = duration_choice(known_by_name, boundaries, n_shuffles)
    weekly = block_layout(boundaries, 1)
    return PipBlocks(
        duration,
        pip_intervals(known_by_name, boundaries, duration.durations, n_resamples, stratified),
        {name: len(pips) for name, (_, pips) in known_by_name.items()},
        {name: blocks_hit(weekly, entry_ms) for name, (entry_ms, _) in known_by_name.items()},
        total_weeks(boundaries),
    )


def pip_intervals(
    known_by_name: dict[str, tuple[np.ndarray, np.ndarray]],
    boundaries: list[int],
    durations: tuple[int, ...],
    n_resamples: int = N_RESAMPLES,
    stratified: bool = False,
) -> dict[str, tuple[BlockInterval, ...]]:
    """Per ogni serie, un intervallo della media dei pip netti conosciuti per ciascuna durata di `durations`.

    `known_by_name` dà per serie istanti d'ingresso e pip netti dei soli conosciuti (`known_series`). I blocchi
    sono quelli di `block_layout(boundaries, weeks)`, parziali compresi; gli intervalli sono nell'ordine di
    `durations`. La usano la validazione (`pip_blocks`) e il test economico, con la durata della validazione.
    """
    intervals: dict[str, list[BlockInterval]] = {name: [] for name in known_by_name}
    for weeks in durations:
        layout = block_layout(boundaries, weeks)
        for name, (entry_ms, pips) in known_by_name.items():
            block = assign_blocks(layout, entry_ms)
            intervals[name].append(block_interval(pips, block, layout, n_resamples, stratified=stratified))
    return {name: tuple(found) for name, found in intervals.items()}


def pip_blocks_table(result: PipBlocks) -> str:
    """Tabella markdown degli intervalli e delle verifiche della dipendenza, a 4 decimali.

    Una riga per serie e durata in gioco (conosciuti, settimane con risultati, settimane totali, media, limiti,
    estrazioni indefinite, note); poi una riga per ogni verifica eseguita. Se l'ultima verifica è indeterminata
    la nota è «controllo indeterminato» (entrambe le durate in esame restano in tabella); se la dipendenza
    persiste a 4 settimane la nota è «dipendenza persistente a 4 settimane»
    (riga 208: «Quattro settimane sono il massimo»).
    """
    notes = []
    if result.duration.checks[-1].outcome == CheckOutcome.INDETERMINATE:
        notes.append("controllo indeterminato")
    if result.duration.persists_at_max:
        notes.append("dipendenza persistente a 4 settimane")
    rows = [
        [
            name,
            str(i.weeks),
            str(result.known[name]),
            str(result.weeks_with_known[name]),
            str(result.total_weeks),
            *interval_cells(i, 4),
            str(i.undefined),
            "; ".join(notes),
        ]
        for name, intervals in result.intervals.items()
        for i in intervals
    ]
    header = [
        "Serie",
        "Settimane",
        "Conosciuti",
        "Settimane con risultati",
        "Settimane totali",
        "Media",
        "Limite inferiore",
        "Limite superiore",
        "Estrazioni indefinite",
        "Note",
    ]
    return "\n".join([*markdown_table(header, rows), *checks_table(result.duration.checks, 4)])
