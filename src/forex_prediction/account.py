"""Conto da 1.000 €: specifiche dei volumi e dimensionamento dell'ingresso.

Il volume è un intero in centesimi di lotto (`volume_c`, 1 lotto = 100.000 EUR). Sulla prima quotazione si valuta la
perdita stimata di ogni volume ammesso e si sceglie quello più vicino a 10 € dentro la fascia 9–11 € inclusi, purché
il margine (valore nominale diviso per la leva 30) non superi il saldo noto (ADR 0008).
Prezzi in punti (1 punto = 0,00001), mid in unità `mid2 = bid + ask`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from enum import IntEnum
from functools import partial
from pathlib import Path

import numpy as np

from forex_prediction.config_files import read_config_rows
from forex_prediction.dataset import Ticks
from forex_prediction.outcomes import SignalBarriers, distance_mid2
from forex_prediction.paths import VOLUME_SPECS
from forex_prediction.trade import (
    Choice,
    Direction,
    Entry,
    EntryStatus,
    ExpiryMean,
    OneLotSimulation,
    TradeLife,
    choice_direction,
    least_favourable,
    millisecond_quotes,
    signal_choices,
    trade_life,
)
from forex_prediction.trading_calendar import iso_ms
from forex_prediction.windows import COMMISSION_EUR_PER_SIDE, USD_PER_PIP_PER_LOT

INITIAL_BALANCE_EUR = 1000.0
LEVERAGE = 30
RISK_TARGET_EUR = 10.0
RISK_MIN_EUR = 9.0
RISK_MAX_EUR = 11.0  # una perdita realizzata con netto sotto -RISK_MAX_EUR supera il limite

LOT_SIZE_EUR = 100_000  # valore nominale di un lotto standard EUR/USD
CENTI_LOTS_PER_LOT = 100
COMMISSION_CENTS_PER_LOT = round(COMMISSION_EUR_PER_SIDE * 100)  # per lato, su un lotto
MID2_PER_EUR_USD = 200_000  # EUR/USD di un tick = mid2 / 200_000
POINTS_PER_PIP = 10


class Decision(IntEnum):
    """Motivo per segnale di una simulazione: entra o non entra. I valori 1–7 valgono anche per il lotto fisso."""

    ENTERED = 0
    """Il segnale entra: la posizione si apre sulla prima quotazione."""
    POSITION_OPEN = 1
    """Posizione precedente ancora aperta: il segnale non si valuta."""
    NOT_EVALUABLE = 2
    """Segnale non valutabile: mancano le probabilità o il costo stimato per sceglierne la direzione."""
    NO_CHOICE = 3
    """Nessuna direzione ha un valore atteso netto positivo."""
    POSITIVE_TIE = 4
    """Long e short hanno lo stesso valore atteso positivo: ingresso saltato, calcolo da verificare."""
    EXPIRED = 5
    """Ingresso scaduto: la prima quotazione è già sulla soglia o oltre."""
    SKIPPED_ORDER = 6
    """Ingresso saltato: gruppo misto di tick, l'ordine nello stesso millisecondo non è dimostrabile."""
    NO_QUOTE = 7
    """Ingresso saltato: nessuna quotazione fino alla scadenza inclusa."""
    VOLUME_UNVERIFIABLE = 8
    """Nessuna specifica dei volumi valida alla data dell'ingresso: il volume non è verificabile."""
    RISK = 9
    """Nessun volume ammesso ha la perdita stimata nella fascia di rischio da 9 a 11 € inclusi."""
    MARGIN_INSUFFICIENT = 10
    """Ci sono volumi in fascia, ma il margine richiesto di ciascuno supera il saldo noto."""
    ORDER_DEPENDENT = 11
    """Solo alcune quotazioni del gruppo ammettono un volume: l'ammissibilità dipende dall'ordine dei tick."""


@dataclass(frozen=True)
class VolumeSpec:
    """Volumi ammessi dalla data `valid_from_ms`: minimo, massimo e passo in centesimi di lotto."""

    valid_from_ms: int
    min_c: int
    max_c: int
    step_c: int

    def volumes(self) -> np.ndarray:
        """Volumi ammessi `min_c, min_c + step_c, …` fino a `max_c` incluso (int64)."""
        return np.arange(self.min_c, self.max_c + 1, self.step_c, dtype=np.int64)


def _centi_lots(text: str, column: str) -> int:
    """Lotti in testo decimale -> centesimi di lotto; un valore che non è multiplo di 0,01 è un errore."""
    try:
        centi = Decimal(text) * CENTI_LOTS_PER_LOT
    except InvalidOperation as error:  # non è un ValueError: senza questa conversione l'errore perde riga e colonna
        raise ValueError(f"{column} = {text}: non è un numero") from error
    if not centi.is_finite():  # `Decimal("Infinity")` e `Decimal("NaN")` si leggono, ma `int()` su di loro non regge
        raise ValueError(f"{column} = {text}: non è un numero finito")
    if centi != centi.to_integral_value():
        raise ValueError(f"{column} = {text}: non è un multiplo di 0,01 lotti")
    return int(centi)


def load_volume_specs(path: Path = VOLUME_SPECS) -> list[VolumeSpec]:
    """Specifiche dei volumi dal file di configurazione, nell'ordine delle date, che devono crescere."""
    columns = {
        "valid_from_utc": iso_ms,
        "volume_min": partial(_centi_lots, column="volume_min"),
        "volume_max": partial(_centi_lots, column="volume_max"),
        "volume_step": partial(_centi_lots, column="volume_step"),
        "source": str,
    }
    specs: list[VolumeSpec] = []
    for row in read_config_rows(path, columns):
        spec = VolumeSpec(row["valid_from_utc"], row["volume_min"], row["volume_max"], row["volume_step"])
        if spec.step_c <= 0 or spec.min_c <= 0 or spec.max_c < spec.min_c:
            raise ValueError(f"specifiche dei volumi incoerenti: {spec}")
        if specs and spec.valid_from_ms <= specs[-1].valid_from_ms:
            when = datetime.fromtimestamp(spec.valid_from_ms / 1000, tz=timezone.utc).isoformat()
            raise ValueError(f"valid_from_utc non crescente: {when}")
        specs.append(spec)
    return specs


def volume_spec_at(specs: list[VolumeSpec], utc_ms: int) -> VolumeSpec | None:
    """L'ultima specifica con `valid_from_ms <= utc_ms`; `None` prima della prima."""
    valid = [s for s in specs if s.valid_from_ms <= utc_ms]
    return valid[-1] if valid else None


def commission_cents(volume_c: int | np.ndarray) -> int | np.ndarray:
    """Commissione per lato in centesimi di euro, arrotondata al centesimo per lato (non sul totale)."""
    return (COMMISSION_CENTS_PER_LOT * volume_c + CENTI_LOTS_PER_LOT // 2) // CENTI_LOTS_PER_LOT


def margin_eur(volume_c: int | np.ndarray) -> float | np.ndarray:
    """Margine richiesto: valore nominale in euro del volume diviso per la leva."""
    return volume_c * (LOT_SIZE_EUR // CENTI_LOTS_PER_LOT) / LEVERAGE


def extra_cost_eur(
    extra_cost_pips: float, volume_c: int | np.ndarray, rate_mid2: int | np.ndarray
) -> float | np.ndarray:
    """Costo extra in euro al volume dato, convertito al mid `rate_mid2`.

    È il mid d'uscita per il risultato del trade, quello della soglia avversa per la perdita stimata.
    """
    usd = extra_cost_pips * USD_PER_PIP_PER_LOT * volume_c / CENTI_LOTS_PER_LOT
    return usd / (rate_mid2 / MID2_PER_EUR_USD)


def account_commission_pips(
    side_eur: float | np.ndarray,
    volume_c: int | np.ndarray,
    entry_mid2: int | np.ndarray,
    exit_mid2: int | np.ndarray,
) -> float | np.ndarray:
    """Commissioni del conto in pip: ogni lato al mid della sua esecuzione, sul valore del pip al volume."""
    commission_usd = side_eur * entry_mid2 / MID2_PER_EUR_USD + side_eur * exit_mid2 / MID2_PER_EUR_USD
    return commission_usd / (USD_PER_PIP_PER_LOT * volume_c / CENTI_LOTS_PER_LOT)


def estimated_loss_eur(
    bid: int,
    ask: int,
    mid2_signal: int,
    distance_pips: float,
    direction: Direction,
    volume_c: np.ndarray,
    extra_cost_pips: float = 0.0,
) -> np.ndarray:
    """Perdita stimata in euro di ogni volume alla soglia avversa, con lo spread del tick d'ingresso.

    Long: `ask − (soglia inferiore − spread) / 2`; short: `(soglia superiore + spread) / 2 − bid` (punti). In euro:
    punti × volume / 100 / (mid2 della soglia avversa / 200.000), più le commissioni di apertura e chiusura.
    `extra_cost_pips` si aggiunge ai punti di perdita. Float64, non arrotondata.
    """
    offset = distance_mid2(distance_pips)
    spread = ask - bid
    if direction == Direction.LONG:
        adverse_mid2 = mid2_signal - offset
        loss_points = ask - (adverse_mid2 - spread) / 2
    else:
        adverse_mid2 = mid2_signal + offset
        loss_points = (adverse_mid2 + spread) / 2 - bid
    loss_points += extra_cost_pips * POINTS_PER_PIP
    price_eur_usd = adverse_mid2 / MID2_PER_EUR_USD
    volume_c = np.asarray(volume_c)
    return loss_points * volume_c / CENTI_LOTS_PER_LOT / price_eur_usd + 2 * commission_cents(volume_c) / 100


@dataclass(frozen=True)
class Sizing:
    """Esito del dimensionamento: `ENTERED` con volume, perdita stimata e margine, o il motivo (8–11) con -1 e `nan`."""

    decision: Decision
    volume_c: int = -1
    estimated_loss_eur: float = math.nan
    margin_eur: float = math.nan


def select_volume(volumes_c: np.ndarray, losses_eur: np.ndarray, balance_eur: float) -> Sizing:
    """Sceglie il volume in fascia 9–11 € inclusi con margine non oltre il saldo noto, il più vicino a 10 €.

    A parità di distanza vince il volume minore. Nessun volume in fascia -> `RISK`; volumi in fascia ma nessuno
    con margine sufficiente -> `MARGIN_INSUFFICIENT`.
    """
    if math.isnan(balance_eur):
        raise ValueError("il saldo noto è sempre finito: ricevuto nan")
    volumes_c = np.asarray(volumes_c)
    in_band = (losses_eur >= RISK_MIN_EUR) & (losses_eur <= RISK_MAX_EUR)
    if not in_band.any():
        return Sizing(Decision.RISK)
    margins = margin_eur(volumes_c)
    candidates = np.flatnonzero(in_band & (margins <= balance_eur))
    if len(candidates) == 0:
        return Sizing(Decision.MARGIN_INSUFFICIENT)
    distance = np.abs(losses_eur[candidates] - RISK_TARGET_EUR)
    best = candidates[np.lexsort((volumes_c[candidates], distance))[0]]
    return Sizing(Decision.ENTERED, int(volumes_c[best]), float(losses_eur[best]), float(margins[best]))


def size_entry(
    bid: int,
    ask: int,
    mid2_signal: int,
    distance_pips: float,
    direction: Direction,
    spec: VolumeSpec | None,
    balance_eur: float,
    extra_cost_pips: float = 0.0,
) -> Sizing:
    """Dimensiona l'ingresso su una quotazione: senza specifica valida il volume non è verificabile."""
    if spec is None:
        return Sizing(Decision.VOLUME_UNVERIFIABLE)
    volumes = spec.volumes()
    losses = estimated_loss_eur(bid, ask, mid2_signal, distance_pips, direction, volumes, extra_cost_pips)
    return select_volume(volumes, losses, balance_eur)


@dataclass(frozen=True)
class AccountTrade:
    """Trade del conto: la vita a un lotto dello stesso segnale e direzione, il volume e i risultati in euro.

    Con uscita sconosciuta `pre_swap_eur` e `net_eur` sono `nan`; con un rollover attraversato `pre_swap_eur`
    resta noto e `net_eur` è `nan`. Le commissioni sono note in ogni caso (ADR 0008, decisione 7).
    """

    life: TradeLife
    volume_c: int
    balance_verified: bool  # falso se aperto in stato «saldo non verificato»
    estimated_loss_eur: float
    margin_eur: float
    commission_eur: float  # apertura più chiusura
    pre_swap_eur: float
    net_eur: float
    net_pips: float  # lordi meno le commissioni al mid di ciascuna esecuzione, sul valore del pip al volume

    @property
    def known(self) -> bool:
        """Trade eseguito con risultato netto in euro conosciuto."""
        return self.life.executed and math.isfinite(self.net_eur)

    @property
    def loss_over_limit(self) -> bool:
        """Perdita realizzata oltre 11 €: netto conosciuto, swap compreso, strettamente minore di -11 €."""
        return self.known and self.net_eur < -RISK_MAX_EUR


def _account_trade(life: TradeLife, sizing: Sizing, balance_verified: bool, extra_cost_pips: float) -> AccountTrade:
    """Trade del conto dalla vita a un lotto e dal dimensionamento del tick d'ingresso.

    `extra_cost_pips` si toglie solo se il netto è conosciuto: con lo swap ignoto `pre_swap_eur` resta quello originale.
    """
    volume_c = sizing.volume_c
    side_eur = int(commission_cents(volume_c)) / 100
    commission_eur = 2 * side_eur
    if math.isnan(life.gross_pips):  # uscita sconosciuta: nessun risultato, le commissioni restano note
        pre_swap_eur = math.nan
    else:
        gross_points = life.gross_pips * POINTS_PER_PIP
        exit_eur_usd = life.exit_mid2 / MID2_PER_EUR_USD
        pre_swap_eur = gross_points * volume_c / CENTI_LOTS_PER_LOT / exit_eur_usd - commission_eur
    if math.isfinite(life.net_pips):  # solo un netto conosciuto paga il costo extra
        pre_swap_eur -= extra_cost_eur(extra_cost_pips, volume_c, life.exit_mid2)
        commission_pips = account_commission_pips(side_eur, volume_c, life.entry.mid2, life.exit_mid2)
        net_eur, net_pips = pre_swap_eur, life.gross_pips - commission_pips - extra_cost_pips
    else:  # risultato sconosciuto: uscita sconosciuta o rollover attraversato
        net_eur, net_pips = math.nan, math.nan
    return AccountTrade(
        life,
        volume_c,
        balance_verified,
        sizing.estimated_loss_eur,
        sizing.margin_eur,
        commission_eur,
        pre_swap_eur,
        net_eur,
        net_pips,
    )


_ENTRY_DECISION = {
    EntryStatus.EXPIRED: Decision.EXPIRED,
    EntryStatus.SKIPPED_ORDER: Decision.SKIPPED_ORDER,
    EntryStatus.NO_QUOTE: Decision.NO_QUOTE,
}


def entry_status_decision(status: EntryStatus) -> Decision:
    """Decisione del lotto fisso per uno stato d'ingresso: `ENTERED` o il motivo del mancato ingresso."""
    return Decision.ENTERED if status == EntryStatus.ENTERED else _ENTRY_DECISION[status]


def no_direction_decision(choice: int) -> Decision:
    """Decisione di una scelta senza direzione: `POSITIVE_TIE` con la parità positiva, altrimenti `NO_CHOICE`."""
    return Decision.POSITIVE_TIE if choice == Choice.TIE else Decision.NO_CHOICE


def entry_sizing(
    ticks: Ticks,
    entry: Entry,
    direction: Direction,
    mid2_signal: int,
    distance_pips: float,
    specs: list[VolumeSpec],
    balance_eur: float,
    extra_cost_pips: float = 0.0,
) -> tuple[Decision, Sizing | None]:
    """Decisione del conto sulle quotazioni del millisecondo d'ingresso, dato l'ingresso a un lotto.

    Lo stato `EXPIRED`, `SKIPPED_ORDER` o `NO_QUOTE` è quello del lotto fisso. Con ingresso eseguito si dimensiona
    ogni quotazione distinta del millisecondo `entry.ms` con le specifiche valide a quell'istante: se tutte
    ammettono un volume si entra (`ENTERED`) con il `Sizing` del tick meno favorevole del lotto fisso; se solo
    alcune, `ORDER_DEPENDENT` (l'ordine non è dimostrabile, ADR 0001, decisione 11, e ADR 0008, decisione 6);
    se nessuna, il motivo del tick che il lotto fisso sceglierebbe. Il `Sizing` è `None` se non si entra.
    """
    if entry.status != EntryStatus.ENTERED:
        return _ENTRY_DECISION[entry.status], None
    bid, ask = millisecond_quotes(ticks, entry.ms)
    spec = volume_spec_at(specs, entry.ms)
    sizings = {
        quote: size_entry(quote[0], quote[1], mid2_signal, distance_pips, direction, spec, balance_eur, extra_cost_pips)
        for quote in set(zip(bid.tolist(), ask.tolist()))
    }
    worst = least_favourable(bid, ask, buy=direction == Direction.LONG)
    chosen = sizings[int(bid[worst]), int(ask[worst])]
    admitted = [s.decision == Decision.ENTERED for s in sizings.values()]
    if not any(admitted):
        return chosen.decision, None
    if not all(admitted):
        return Decision.ORDER_DEPENDENT, None
    return Decision.ENTERED, chosen


def account_decision(
    ticks: Ticks,
    life: TradeLife,
    mid2_signal: int,
    distance_pips: float,
    specs: list[VolumeSpec],
    balance_eur: float,
    balance_verified: bool = True,
    extra_cost_pips: float = 0.0,
) -> tuple[Decision, AccountTrade | None]:
    """Decisione del conto su un segnale, data la vita a un lotto dello stesso segnale e direzione.

    Il dimensionamento sulla prima quotazione è quello di `entry_sizing`; se si entra, il trade del conto viene
    dalla vita a un lotto e dal `Sizing` del tick scelto.
    """
    decision, sizing = entry_sizing(
        ticks, life.entry, life.direction, mid2_signal, distance_pips, specs, balance_eur, extra_cost_pips
    )
    if sizing is None:
        return decision, None
    return decision, _account_trade(life, sizing, balance_verified, extra_cost_pips)


@dataclass(frozen=True)
class AccountSimulation:
    """Simulazione del conto con saldo noto e una sola posizione: decisioni per segnale, trade e stato finale.

    Con la media a scadenza indefinita il conto non è valutabile: nessuna scelta, nessun trade, valori attesi `nan`,
    stato iniziale invariato e `decision` pari a `NOT_EVALUABLE` a posizione libera. Con la posizione occupata
    `decision` è `POSITION_OPEN` e nulla viene simulato. Un ingresso non eseguito (saltato o scaduto) non cambia
    posizione né saldo e non ha trade né commissioni.
    """

    evaluable: bool
    expiry_mean: ExpiryMean
    choice: np.ndarray  # int8, `Choice`, la stessa del lotto fisso; `NONE` se la posizione è occupata o non valutabile
    position_open: np.ndarray  # bool: posizione ancora aperta al segnale (uscita all'istante del segnale inclusa)
    decision: np.ndarray  # int8, `Decision`, una per segnale
    ev_long: np.ndarray  # float, pip; nan se la posizione è occupata o la simulazione non è valutabile
    ev_short: np.ndarray
    trades: list[AccountTrade]  # solo gli ingressi eseguiti
    busy_until_ms: int  # stato finale: ultimo istante con la posizione aperta
    balance_eur: float  # saldo noto finale: sempre finito
    balance_verified: bool  # stato finale: falso dal primo trade con risultato sconosciuto

    @property
    def entries(self) -> int:
        """Ingressi eseguiti."""
        return len(self.trades)

    @property
    def known(self) -> int:
        """Trade con risultato netto in euro conosciuto."""
        return sum(t.known for t in self.trades)

    @property
    def unknown(self) -> int:
        """Trade eseguiti con risultato sconosciuto: restano conteggiati fra gli ingressi."""
        return self.entries - self.known

    @property
    def unverified_balance_entries(self) -> int:
        """Trade aperti in stato «saldo non verificato»."""
        return sum(not t.balance_verified for t in self.trades)

    @property
    def skipped(self) -> int:
        """Segnali con direzione scelta a posizione libera e nessun ingresso eseguito (ingressi scaduti compresi)."""
        return int((np.asarray(self.decision) >= Decision.EXPIRED).sum())

    @property
    def losses_over_limit(self) -> int:
        """Perdite realizzate oltre 11 €."""
        return sum(t.loss_over_limit for t in self.trades)

    @property
    def commission_eur(self) -> float:
        """Commissioni dei trade eseguiti: gli ingressi non eseguiti non ne pagano."""
        return sum(t.commission_eur for t in self.trades)

    @property
    def mean_net_eur(self) -> float:
        """Media dei netti in euro sui soli trade conosciuti; `nan` se non ce n'è nessuno."""
        net = [t.net_eur for t in self.trades if t.known]
        return sum(net) / len(net) if net else math.nan

    @property
    def mean_net_pips(self) -> float:
        """Media dei pip netti sui soli trade conosciuti; `nan` se non ce n'è nessuno."""
        net = [t.net_pips for t in self.trades if t.known]
        return sum(net) / len(net) if net else math.nan

    @property
    def total_net_eur(self) -> float:
        """Somma dei netti in euro; `nan` se il risultato di un trade eseguito manca."""
        if self.unknown:
            return math.nan
        return sum(t.net_eur for t in self.trades)


def simulate_account(
    ticks: Ticks,
    barriers: SignalBarriers,
    probabilities: np.ndarray,
    mean: ExpiryMean,
    rollovers_ms: np.ndarray,
    specs: list[VolumeSpec],
    busy_until_ms: int = -1,
    balance_eur: float = INITIAL_BALANCE_EUR,
    balance_verified: bool = True,
    extra_cost_pips: float = 0.0,
) -> AccountSimulation:
    """Simulazione del conto sui segnali in ordine, con una sola posizione e il saldo noto.

    La direzione si sceglie come nel lotto fisso (`signal_choices`). Al segnale `t` la posizione è libera se e solo se
    `busy_until_ms < t` (ADR 0007, decisione 5); `busy_until_ms` si aggiorna solo con i trade eseguiti dal conto. Il
    saldo noto cresce del netto in euro di un trade conosciuto; un risultato sconosciuto lo lascia invariato e porta
    `balance_verified` a falso per il resto della simulazione, senza fermare gli ingressi (ADR 0008, decisione 4).
    I valori iniziali di posizione e saldo permettono di conservarli oltre i confini dei trimestri. `extra_cost_pips`
    entra nella perdita stimata, quindi nel volume, e nel risultato; il costo al segnale resta quello di `barriers`.
    """
    n = len(barriers)
    choice = np.full(n, Choice.NONE, dtype=np.int8)
    ev_long = np.full(n, math.nan)
    ev_short = np.full(n, math.nan)
    position_open = np.zeros(n, dtype=bool)
    decision = np.full(n, Decision.NOT_EVALUABLE, dtype=np.int8)
    trades: list[AccountTrade] = []
    if not mean.defined:
        position_open = busy_until_ms >= barriers.signal_ms
        decision[position_open] = Decision.POSITION_OPEN
        return AccountSimulation(
            False,
            mean,
            choice,
            position_open,
            decision,
            ev_long,
            ev_short,
            trades,
            busy_until_ms,
            balance_eur,
            balance_verified,
        )
    all_choice, all_long, all_short = signal_choices(barriers, probabilities, mean)
    for k in range(n):
        signal = int(barriers.signal_ms[k])
        if busy_until_ms >= signal:
            position_open[k] = True
            decision[k] = Decision.POSITION_OPEN
            continue
        choice[k], ev_long[k], ev_short[k] = all_choice[k], all_long[k], all_short[k]
        direction = choice_direction(all_choice[k])
        if direction is None:  # nessuna scelta o parità positiva: nessuna operazione
            decision[k] = no_direction_decision(all_choice[k])
            continue
        mid2_signal, distance_pips = int(barriers.mid2[k]), float(barriers.distance_pips[k])
        life = trade_life(ticks, signal, mid2_signal, distance_pips, direction, rollovers_ms)
        decision[k], trade = account_decision(
            ticks, life, mid2_signal, distance_pips, specs, balance_eur, balance_verified, extra_cost_pips
        )
        if trade is None:  # ingresso saltato o scaduto: posizione e saldo invariati
            continue
        trades.append(trade)
        busy_until_ms = life.busy_until_ms
        if trade.known:
            balance_eur += trade.net_eur
        else:
            balance_verified = False
    return AccountSimulation(
        True,
        mean,
        choice,
        position_open,
        decision,
        ev_long,
        ev_short,
        trades,
        busy_until_ms,
        balance_eur,
        balance_verified,
    )


def one_lot_decisions(sim: OneLotSimulation) -> np.ndarray:
    """Decisione per segnale della simulazione a un lotto (int8, `Decision`), senza rieseguire nulla.

    `POSITION_OPEN` se la posizione è occupata, `NOT_EVALUABLE` se la media a scadenza è indefinita, `NO_CHOICE` e
    `POSITIVE_TIE` dalla scelta; altrimenti lo stato d'ingresso del trade del segnale. I trade stanno in
    `sim.trades` uno per ogni direzione scelta a posizione libera, nell'ordine dei segnali.
    """
    n = len(sim.position_open)
    decision = np.full(n, Decision.NOT_EVALUABLE, dtype=np.int8)
    decision[sim.position_open] = Decision.POSITION_OPEN
    if not sim.evaluable:
        return decision
    trades = iter(sim.trades)
    for k in np.flatnonzero(~sim.position_open):
        if choice_direction(sim.choice[k]) is None:
            decision[k] = no_direction_decision(sim.choice[k])
        else:
            decision[k] = entry_status_decision(next(trades).entry.status)
    return decision
