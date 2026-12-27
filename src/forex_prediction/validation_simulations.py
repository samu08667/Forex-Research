"""Le sei simulazioni di validazione: un lotto e conto da 1.000 € dei tre candidati, in catena sui quattro trimestri.

Ogni simulazione usa le previsioni fuori addestramento del candidato nei quattro trimestri e passa da un trimestre
al successivo lo stato con cui il trimestre precedente è finito.

Posizione, riga 479: «la mantiene con le soglie e la scadenza fissate al segnale originario».
La posizione aperta al passaggio resta occupata fino alla sua uscita e il nuovo trimestre apre un trade solo dopo.

Saldo, riga 481: «conserva il proprio saldo ai tre passaggi di trimestre».
Il conto porta nel trimestre seguente saldo noto e stato «saldo non verificato».

Un trimestre non valutabile (media dei pip a scadenza indefinita) lascia passare lo stato invariato
(ADR 0007, decisioni 5 e 7; ADR 0008, decisione 4).

Conteggi, riga 187: «Se manca anche un solo risultato, il totale in pip di tutti gli ingressi resta sconosciuto».
Un risultato sconosciuto resta un ingresso eseguito ma non entra nella media dei pip netti.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from forex_prediction.account import (
    INITIAL_BALANCE_EUR,
    AccountSimulation,
    AccountTrade,
    VolumeSpec,
    one_lot_decisions,
    simulate_account,
)
from forex_prediction.dataset import Ticks
from forex_prediction.outcomes import SignalBarriers
from forex_prediction.simulation_comparison import SimulationComparison, compare_simulations
from forex_prediction.trade import ExpiryMean, OneLotSimulation, simulate_one_lot
from forex_prediction.version_choice import SelectedRun

SIMULATIONS: tuple[str, str] = ("one_lot", "account")


@dataclass(frozen=True)
class QuarterInputs:
    """Ingressi di un trimestre per un candidato: righe delle barriere, probabilità e media a scadenza."""

    rows: np.ndarray  # int64: righe di `SignalBarriers`, nell'ordine dei segnali del trimestre
    probabilities: np.ndarray  # (n, 3), nell'ordine di `Outcome`
    expiry_mean: ExpiryMean


def barrier_rows(barrier_signal_ms: np.ndarray, signal_ms: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Righe delle barriere dei segnali dati e segnali assenti dalle barriere (int64, nell'ordine dei segnali).

    `barrier_signal_ms` deve essere ordinato in modo crescente (le righe si cercano con `np.searchsorted`).
    """
    signal_ms = np.asarray(signal_ms, dtype=np.int64)
    rows = np.searchsorted(barrier_signal_ms, signal_ms).astype(np.int64)
    found = rows < len(barrier_signal_ms)
    found[found] = barrier_signal_ms[rows[found]] == signal_ms[found]
    return rows, signal_ms[~found]


def candidate_inputs(run: SelectedRun, barrier_signal_ms: np.ndarray, means: list[ExpiryMean]) -> list[QuarterInputs]:
    """Ingressi dei trimestri della run: segnali mappati sulle righe delle barriere, con media e probabilità.

    `barrier_signal_ms` deve essere ordinato in modo crescente (vedi `barrier_rows`).
    `ValueError` se un segnale della run manca dalle barriere, se le medie non sono una per trimestre o se la media
    di un trimestre è calcolata a un confine diverso dall'inizio del trimestre.
    """
    if len(means) != len(run.quarters):
        raise ValueError(f"{run.label}: {len(means)} medie a scadenza per {len(run.quarters)} trimestri")
    inputs = []
    for q, ((start_ms, signal_ms, _labels, probabilities), mean) in enumerate(zip(run.quarters, means)):
        if mean.boundary_ms != start_ms:
            raise ValueError(f"{run.label}: la media del trimestre {q} è al confine {mean.boundary_ms}, non {start_ms}")
        rows, missing = barrier_rows(barrier_signal_ms, signal_ms)
        if len(missing):
            raise ValueError(f"{run.label}: segnali del trimestre {q} assenti dalle barriere: {missing[:3]}")
        inputs.append(QuarterInputs(rows, np.asarray(probabilities), mean))
    return inputs


@dataclass(frozen=True)
class ValidationSimulation:
    """Le due simulazioni di un candidato, una voce per trimestre, concatenate con lo stato dei passaggi."""

    key: str
    signal_ms: list[np.ndarray]  # int64: segnali di ogni trimestre
    one_lot: list[OneLotSimulation]
    account: list[AccountSimulation]


def check_extra_cost(extra_cost_pips: float) -> None:
    """`ValueError` se il costo extra è negativo o non finito."""
    if not (math.isfinite(extra_cost_pips) and extra_cost_pips >= 0):
        raise ValueError(f"costo extra non ammesso: {extra_cost_pips} pip")


def simulate_validation(
    key: str,
    ticks: Ticks,
    barriers: SignalBarriers,
    inputs: list[QuarterInputs],
    rollovers_ms: np.ndarray,
    specs: list[VolumeSpec],
    extra_cost_pips: float = 0.0,
) -> ValidationSimulation:
    """Un lotto e conto da 1.000 € sui trimestri in ordine, con posizione, saldo e verifica del saldo in catena.

    `extra_cost_pips` è un costo per trade completato, andata e ritorno: qui, e solo qui, si somma al costo stimato
    al segnale; i due simulatori lo tolgono dal risultato. `ValueError` se negativo o non finito.
    """
    check_extra_cost(extra_cost_pips)
    one_lot_busy = account_busy = -1
    balance, verified = INITIAL_BALANCE_EUR, True
    signals: list[np.ndarray] = []
    one_lots: list[OneLotSimulation] = []
    accounts: list[AccountSimulation] = []
    for quarter in inputs:
        taken = barriers.take(quarter.rows)
        taken = replace(taken, cost_pips=taken.cost_pips + extra_cost_pips)
        one_lot = simulate_one_lot(
            ticks,
            taken,
            quarter.probabilities,
            quarter.expiry_mean,
            rollovers_ms,
            busy_until_ms=one_lot_busy,
            extra_cost_pips=extra_cost_pips,
        )
        account = simulate_account(
            ticks,
            taken,
            quarter.probabilities,
            quarter.expiry_mean,
            rollovers_ms,
            specs,
            busy_until_ms=account_busy,
            balance_eur=balance,
            balance_verified=verified,
            extra_cost_pips=extra_cost_pips,
        )
        one_lot_busy, account_busy = one_lot.busy_until_ms, account.busy_until_ms
        balance, verified = account.balance_eur, account.balance_verified
        signals.append(taken.signal_ms)
        one_lots.append(one_lot)
        accounts.append(account)
    return ValidationSimulation(key, signals, one_lots, accounts)


@dataclass(frozen=True)
class ExecutedTrades:
    """I trade eseguiti di uno o più periodi, in ordine: istante d'ingresso e pip netti (`nan` se sconosciuti)."""

    entry_ms: np.ndarray  # int64: istante UTC del tick d'ingresso
    net_pips: np.ndarray  # float: pip netti della simulazione; `nan` se il risultato è sconosciuto

    @property
    def known(self) -> np.ndarray:
        """Per trade, `True` se i pip netti sono conosciuti."""
        return np.isfinite(self.net_pips)


def executed_trades(sims: Sequence[OneLotSimulation | AccountSimulation]) -> ExecutedTrades:
    """I soli trade eseguiti delle simulazioni date, concatenati nell'ordine dei periodi.

    Il lotto fisso tiene anche gli ingressi non eseguiti (scaduti o saltati), che qui si scartano. I pip netti sono
    quelli della simulazione: a un lotto per il lotto fisso, al volume del conto (commissioni comprese) per il conto.
    """
    entry_ms: list[int] = []
    net_pips: list[float] = []
    for sim in sims:
        for trade in sim.trades:
            life = trade.life if isinstance(trade, AccountTrade) else trade
            if life.executed:
                entry_ms.append(life.entry.ms)
                net_pips.append(trade.net_pips)
    return ExecutedTrades(np.array(entry_ms, dtype=np.int64), np.array(net_pips, dtype=np.float64))


@dataclass(frozen=True)
class PeriodCounts:
    """Conteggi di un periodo: ingressi eseguiti, risultati conosciuti e sconosciuti, media e totale dei pip netti."""

    entries: int
    known: int
    unknown: int
    mean_net_pips: float  # somma dei conosciuti / conosciuti; `nan` se nessun risultato è conosciuto
    total_net_pips: float  # `nan` se anche un solo risultato è sconosciuto

    @property
    def unknown_share(self) -> float | None:
        """Quota di risultati sconosciuti sugli ingressi; `None` senza ingressi."""
        return self.unknown / self.entries if self.entries else None


def period_counts(trades: ExecutedTrades) -> PeriodCounts:
    """Conteggi dei trade eseguiti di un periodo; la media è indefinita anche con zero ingressi."""
    known = trades.known
    n_known = int(known.sum())
    total = float(trades.net_pips[known].sum())
    unknown = len(trades.net_pips) - n_known
    return PeriodCounts(
        entries=len(trades.net_pips),
        known=n_known,
        unknown=unknown,
        mean_net_pips=total / n_known if n_known else math.nan,
        total_net_pips=math.nan if unknown else total,
    )


def period_comparison(sim: ValidationSimulation, quarter: int | None = None) -> SimulationComparison:
    """Confronto per segnale del lotto fisso e del conto in un trimestre, o in tutti concatenati con `None`."""
    quarters = range(len(sim.signal_ms)) if quarter is None else [quarter]
    signal_ms = [sim.signal_ms[q] for q in quarters]
    one_lot = [one_lot_decisions(sim.one_lot[q]) for q in quarters]
    account = [sim.account[q].decision for q in quarters]
    return compare_simulations(
        np.concatenate(signal_ms) if signal_ms else np.array([], dtype=np.int64),
        np.concatenate(one_lot) if one_lot else np.array([], dtype=np.int8),
        np.concatenate(account) if account else np.array([], dtype=np.int8),
    )
