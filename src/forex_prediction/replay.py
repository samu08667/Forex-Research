"""Riproduzione al segnale: storico, decisione al segnale e verifica dell'ingresso sulla sola prima quotazione.

La decisione alla chiusura M15 usa solo lo storico al segnale, cioè i tick con `utc_ms` strettamente minore
dell'istante del segnale e le barre M15 del broker già chiuse a quell'istante (ADR 0001, decisione 11).
Il tick marcato esattamente all'istante del segnale non ne fa parte: è la prima quotazione (ADR 0007,
decisione 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from forex_prediction.account import (
    INITIAL_BALANCE_EUR,
    Decision,
    VolumeSpec,
    entry_sizing,
    entry_status_decision,
    no_direction_decision,
)
from forex_prediction.candidate_models import QuarterModel, model_at
from forex_prediction.candidates import DAY_MS, build_candidates
from forex_prediction.candles import M15_MS, build_candles, extend_candles, resolve_ambiguous_closes
from forex_prediction.dataset import BrokerBars, Ticks
from forex_prediction.features import TREND_COLUMNS, build_features
from forex_prediction.outcomes import signal_barriers
from forex_prediction.sessions import SessionClosure
from forex_prediction.trade import Entry, ExpiryMean, choice_direction, entry_quote, signal_choices
from forex_prediction.trading_calendar import H4_MS, CalendarException, Session
from forex_prediction.walkforward import feature_matrix, usable_rows
from forex_prediction.windows import build_window_table

# 28 giorni di finestre (riga 47: «comprese nelle quattro settimane precedenti»), la barra che chiude
# all'inizio della prima finestra e una settimana di margine per il trend giornaliero conservato.
HISTORY_MS = 35 * 86_400_000
PROBABILITY_TOLERANCE = 1e-12  # scarto assoluto ammesso fra probabilità di una riga sola e del lotto del trimestre


@dataclass(frozen=True)
class PositionState:
    """Stato della posizione al segnale: fino a quando è occupata, saldo noto e se il saldo è verificato."""

    busy_until_ms: int = -1
    balance_eur: float = INITIAL_BALANCE_EUR
    balance_verified: bool = True


def history_before(
    ticks: Ticks, broker: BrokerBars, signal_ms: int, span_ms: int = HISTORY_MS
) -> tuple[Ticks, BrokerBars]:
    """Storico al segnale: tick con `signal_ms - span_ms <= utc_ms < signal_ms`, barre del broker chiuse al segnale."""
    lo = int(np.searchsorted(ticks.utc_ms, signal_ms - span_ms, side="left"))
    hi = int(np.searchsorted(ticks.utc_ms, signal_ms, side="left"))
    history = Ticks(ticks.utc_ms[lo:hi], ticks.bid[lo:hi], ticks.ask[lo:hi], ticks.seq[lo:hi])
    closed = int(np.searchsorted(broker.start_ms, signal_ms - M15_MS, side="right"))
    bars = BrokerBars(
        broker.start_ms[:closed], broker.open[:closed], broker.high[:closed], broker.low[:closed], broker.close[:closed]
    )
    return history, bars


def first_quote(ticks: Ticks, signal_ms: int) -> Ticks:
    """Tutti i tick del primo millisecondo con `utc_ms >= signal_ms`, se quel millisecondo è entro la scadenza.

    Il primo millisecondo vale se è al più `signal_ms + H4_MS`; altrimenti, o senza tick dopo il segnale,
    la quotazione è vuota (ingresso `NO_QUOTE`).
    """
    first = int(np.searchsorted(ticks.utc_ms, signal_ms, side="left"))
    if first >= len(ticks) or int(ticks.utc_ms[first]) > signal_ms + H4_MS:
        return Ticks(ticks.utc_ms[:0], ticks.bid[:0], ticks.ask[:0], ticks.seq[:0])
    end = int(np.searchsorted(ticks.utc_ms, ticks.utc_ms[first], side="right"))
    return Ticks(ticks.utc_ms[first:end], ticks.bid[first:end], ticks.ask[first:end], ticks.seq[first:end])


@dataclass(frozen=True)
class ReplaySources:
    """Dati completi e input fissi della riproduzione al segnale.

    `ticks` e `broker` sono i dati completi, da cui si tagliano lo storico al segnale e la prima quotazione.
    Calendario, eccezioni, festività di sessione e specifiche dei volumi sono i file di `config/`: input
    documentati, non ricostruiti dai tick (riga 45: «Usiamo l’orario ordinario documentato»).
    `models` ha, per chiave di modello, un previsore per periodo (`QuarterModel`): uno per trimestre in
    validazione, uno solo sul periodo di test. `expiry_means` ha, per la stessa chiave, la media a scadenza di
    ogni periodo nella versione di quel modello. `end_ms` è la fine del periodo delle sorgenti, esclusa: la
    tabella delle finestre arriva fin lì, così i segnali del test hanno le finestre dei 28 giorni che li
    precedono. È un confine di periodo fissato, non un dato successivo al segnale.
    """

    ticks: Ticks
    broker: BrokerBars
    sessions: list[Session]
    exceptions: list[CalendarException]
    excluded_signals: set[int]
    closures: list[SessionClosure]
    coverage: dict[str, tuple[date, date]]
    specs: list[VolumeSpec]
    rollovers_ms: np.ndarray
    models: dict[str, list[QuarterModel]]
    expiry_means: dict[str, list[ExpiryMean]]
    end_ms: int


@dataclass(frozen=True)
class SignalDecision:
    """Decisione al segnale: ammissione, mid, soglie, costo, feature, probabilità e scelta a posizione libera.

    `reasons` è la maschera di `Reason` (0 = ammesso), −1 se `signal_ms` non è sulla griglia. Per un
    candidato escluso i campi del segnale sono −1 o `nan` e i dizionari sono vuoti. I dizionari sono per
    chiave di modello; un modello con trend non ha voce se il segnale non ha il trend (come nell'esecuzione
    completa, che non addestra né valida la versione con trend su quelle righe).
    """

    signal_ms: int
    reasons: int
    mid2: int
    distance_pips: float
    cost_pips: float
    n_expected: int
    n_observed: int
    features: np.ndarray  # (9,) nell'ordine `TREND_COLUMNS`, nan se assenti
    daily_state: int  # `DailyTrend`, −1 se escluso
    probabilities: dict[str, np.ndarray]  # (3,) nell'ordine di `Outcome`
    choice: dict[str, int]  # `Choice`
    ev_long: dict[str, float]
    ev_short: dict[str, float]


def excluded_decision(signal_ms: int, reasons: int) -> SignalDecision:
    """Decisione di un candidato escluso (o fuori griglia, `reasons` −1): campi −1 o `nan`, dizionari vuoti."""
    nan = float("nan")
    return SignalDecision(
        signal_ms, reasons, -1, nan, nan, -1, -1, np.full(len(TREND_COLUMNS), nan), -1, {}, {}, {}, {}
    )


def decide_at(src: ReplaySources, history: Ticks, broker: BrokerBars, signal_ms: int) -> SignalDecision:
    """Decisione al segnale `signal_ms` dal solo storico al segnale, con le funzioni dell'esecuzione completa.

    Candele M15 (chiusure ambigue risolte con il broker), H4 e giornaliere dello storico, estese con candele
    vuote fino a quella che contiene il segnale; tabella delle finestre, candidato, barriere e feature come
    nella `Pipeline`; probabilità del modello del trimestre sulla riga della sua versione; scelta con
    `signal_choices` e la media a scadenza del modello e del trimestre. `ValueError` se `history` contiene un
    tick con `utc_ms >= signal_ms` o `broker` una barra non ancora chiusa al segnale.
    """
    t = int(signal_ms)
    if (history.utc_ms >= t).any():
        raise ValueError(f"lo storico contiene tick a {t} o dopo: la decisione usa solo i tick precedenti")
    if (broker.start_ms + M15_MS > t).any():
        raise ValueError(f"lo storico contiene barre del broker non chiuse a {t}")
    c15 = extend_candles(resolve_ambiguous_closes(history, build_candles(history, M15_MS), broker), t)
    h4 = extend_candles(build_candles(history, H4_MS), t)
    d1 = extend_candles(build_candles(history, DAY_MS), t)
    table = build_window_table(history, c15, broker, src.sessions, src.exceptions, src.end_ms)
    cands = build_candidates(
        history, c15, h4, broker, src.sessions, src.exceptions, src.excluded_signals, table, t, t + H4_MS + 1, d1=d1
    )
    if len(cands.signal_ms) == 0:
        return excluded_decision(t, -1)
    if cands.reasons[0] != 0:
        return excluded_decision(t, int(cands.reasons[0]))
    admitted = cands.reasons == 0
    barriers = signal_barriers(c15, cands)
    features = build_features(cands, admitted, c15, h4, d1, src.sessions, src.exceptions, src.closures, src.coverage)
    probabilities: dict[str, np.ndarray] = {}
    choice: dict[str, int] = {}
    ev_long: dict[str, float] = {}
    ev_short: dict[str, float] = {}
    for key, models in src.models.items():
        model = model_at(models, t)
        if not usable_rows(features, model.version)[0]:
            continue
        p = model.predict(feature_matrix(features, model.version))
        quarter = next(i for i, m in enumerate(models) if m is model)
        c, long_ev, short_ev = signal_choices(barriers, p, src.expiry_means[key][quarter])
        probabilities[key], choice[key] = p[0], int(c[0])
        ev_long[key], ev_short[key] = float(long_ev[0]), float(short_ev[0])
    th = cands.thresholds
    return SignalDecision(
        t,
        0,
        int(barriers.mid2[0]),
        float(barriers.distance_pips[0]),
        float(barriers.cost_pips[0]),
        int(th.n_expected[0]),
        int(th.n_observed[0]),
        features.trend()[0],
        int(features.daily_state[0]),
        probabilities,
        choice,
        ev_long,
        ev_short,
    )


@dataclass(frozen=True)
class EntryCheck:
    """Verifica dell'ingresso di un modello sulla sola prima quotazione, per il lotto fisso e per il conto.

    `one_lot` è `ENTERED`, `POSITION_OPEN`, `NO_CHOICE`, `POSITIVE_TIE`, `EXPIRED`, `SKIPPED_ORDER` o `NO_QUOTE`;
    `decision` è quella del conto, che dopo un ingresso del lotto fisso può essere anche un motivo 8–11.
    `direction` è la `Direction` scelta, 0 senza direzione; `entry` è `None` quando la prima quotazione non si
    legge (posizione occupata o nessuna direzione); `volume_c` è −1 senza ingresso del conto.
    """

    decision: Decision
    one_lot: Decision
    direction: int
    entry: Entry | None
    volume_c: int


def check_entry(
    decision: SignalDecision, model: str, quote: Ticks, specs: list[VolumeSpec], state: PositionState
) -> EntryCheck:
    """Verifica dell'ingresso del modello `model` sulla prima quotazione `quote`, dopo la decisione al segnale.

    Con la posizione occupata (`state.busy_until_ms >= t`, ADR 0007, decisione 5) il segnale non si valuta e
    `quote` non si legge (D4); senza direzione (`NO_CHOICE`, `POSITIVE_TIE`) neppure. Altrimenti `entry_quote`
    verifica il mid della prima quotazione rispetto alle soglie già fissate (ADR 0007, decisioni 1 e 2) ed
    `entry_sizing` volume e margine sul saldo noto `state.balance_eur` (ADR 0008, decisioni 4, 5 e 6). `quote`
    è la prima quotazione di `first_quote`: i soli tick del primo millisecondo dal segnale, vuota oltre la
    scadenza. `KeyError` se `model` non ha una scelta in `decision` (candidato escluso, o modello con trend
    senza trend al segnale): chi chiama verifica solo le chiavi di `decision.choice`.
    """
    choice = decision.choice[model]
    t = decision.signal_ms
    if state.busy_until_ms >= t:
        return EntryCheck(Decision.POSITION_OPEN, Decision.POSITION_OPEN, 0, None, -1)
    direction = choice_direction(choice)
    if direction is None:
        no_direction = no_direction_decision(choice)
        return EntryCheck(no_direction, no_direction, 0, None, -1)
    entry = entry_quote(quote, t, decision.mid2, decision.distance_pips, direction)
    account, sizing = entry_sizing(
        quote, entry, direction, decision.mid2, decision.distance_pips, specs, state.balance_eur
    )
    volume_c = -1 if sizing is None else sizing.volume_c
    return EntryCheck(account, entry_status_decision(entry.status), int(direction), entry, volume_c)


@dataclass(frozen=True)
class SignalReplay:
    """Riproduzione al segnale: la decisione al segnale e la verifica dell'ingresso di ciascun modello.

    `entries` ha una voce per ogni chiave di `decision.choice` (vuoto se il segnale non è ammesso).
    """

    decision: SignalDecision
    entries: dict[str, EntryCheck]


def replay_signal(src: ReplaySources, signal_ms: int, state: PositionState = PositionState()) -> SignalReplay:
    """Riproduzione del segnale `signal_ms` in due tempi.

    Prima la decisione al segnale con il solo storico al segnale (`history_before`, `decide_at`); solo dopo la
    prima quotazione (`first_quote`), letta da `check_entry` per ciascun modello con una scelta, nello stato
    della posizione `state` (D4). La prima quotazione non entra mai nella decisione.
    """
    t = int(signal_ms)
    history, broker = history_before(src.ticks, src.broker, t)
    decision = decide_at(src, history, broker, t)
    quote = first_quote(src.ticks, t)
    entries = {key: check_entry(decision, key, quote, src.specs, state) for key in decision.choice}
    return SignalReplay(decision, entries)
