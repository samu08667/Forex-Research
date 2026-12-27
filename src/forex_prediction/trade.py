"""Vita di un trade a un lotto: ingresso sulla prima quotazione, uscita al primo tocco o alla scadenza, pip netti.

La prima quotazione è l'insieme dei tick del primo millisecondo con `utc_ms >= segnale`. L'ordine dei tick
nello stesso millisecondo non è dimostrabile (ADR 0001, decisione 11): il gruppo è un insieme e `seq` non decide,
quindi fra quotazioni diverse si esegue al prezzo prudenziale, sia all'ingresso sia all'uscita.
Long: ingresso all'ask, uscita al bid. Short: ingresso al bid, uscita all'ask. Prezzi in punti, mid in unità
`mid2 = bid + ask`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import IntEnum

import numpy as np

from forex_prediction.candidates import DAY_MS
from forex_prediction.dataset import Ticks
from forex_prediction.outcomes import (
    PIP_MID2,
    Outcome,
    SignalBarriers,
    SignalOutcomes,
    compute_outcomes_at,
    distance_mid2,
)
from forex_prediction.trading_calendar import H4_MS, Session
from forex_prediction.windows import commission_pips

ROLLOVER_AFTER_CLOSE_MS = 60_000  # la sessione chiude alle 16:59 di New York, il rollover è alle 17:00
WEEK_MS = 7 * DAY_MS
SUNDAY_OFFSET_MS = 3 * DAY_MS  # l'epoca (giovedì 1970-01-01) più tre giorni è una domenica 00:00 UTC


class Direction(IntEnum):
    """Direzione della posizione: long compra all'ask, short vende al bid."""

    LONG = 1
    SHORT = -1


class EntryStatus(IntEnum):
    """Stato dell'ingresso sulla prima quotazione: eseguito, scaduto o saltato."""

    ENTERED = 0
    EXPIRED = 1  # ingresso scaduto: la prima quotazione è già sulla soglia o oltre
    SKIPPED_ORDER = 2  # ingresso saltato: gruppo misto, l'ordine dei tick non è dimostrabile
    NO_QUOTE = 3  # ingresso saltato: nessuna quotazione fino alla scadenza inclusa


@dataclass(frozen=True)
class Entry:
    """Ingresso di un trade: stato, istante, prezzo e mid del tick di esecuzione."""

    status: EntryStatus
    ms: int  # istante del tick di ingresso, -1 se non eseguito
    price: int  # punti: ask per il long, bid per lo short; -1 se non eseguito
    mid2: int  # mid dello stesso tick, per la commissione; -1 se non eseguito
    prudential: bool  # il prezzo è il meno favorevole fra quotazioni diverse dello stesso millisecondo


def millisecond_quotes(ticks: Ticks, ms: int) -> tuple[np.ndarray, np.ndarray]:
    """Bid e ask (int64) di tutti i tick del millisecondo `ms`: un insieme, senza ordine."""
    lo = int(np.searchsorted(ticks.utc_ms, ms, side="left"))
    hi = int(np.searchsorted(ticks.utc_ms, ms, side="right"))
    return ticks.bid[lo:hi].astype(np.int64), ticks.ask[lo:hi].astype(np.int64)


def least_favourable(bid: np.ndarray, ask: np.ndarray, buy: bool) -> int:
    """Indice del tick meno favorevole di un gruppo dello stesso millisecondo.

    Ask più alto per chi compra, bid più basso per chi vende; a parità di prezzo il mid più alto, cioè la
    commissione più alta in pip: la scelta non dipende dall'ordine dei tick.
    """
    return int(np.lexsort((bid + ask, ask if buy else -bid))[-1])


def _execution(bid: np.ndarray, ask: np.ndarray, buy: bool) -> tuple[int, int, bool]:
    """Esecuzione su un gruppo di tick dello stesso millisecondo: prezzo, mid2 e prezzo prudenziale.

    Si sceglie il tick meno favorevole (ask più alto per chi compra, bid più basso per chi vende) e, a parità
    di prezzo, quello con il mid più alto, cioè la commissione più alta in pip: la scelta non dipende dall'ordine.
    Il prezzo è prudenziale solo se il gruppo ha più di una coppia (bid, ask) diversa.
    """
    mid2 = bid + ask
    worst = least_favourable(bid, ask, buy)
    price = int(ask[worst]) if buy else int(bid[worst])
    distinct = len(set(zip(bid.tolist(), ask.tolist()))) > 1
    return price, int(mid2[worst]), distinct


def _not_entered(status: EntryStatus) -> Entry:
    return Entry(status, -1, -1, -1, False)


def entry_quote(ticks: Ticks, signal_ms: int, mid2_signal: int, distance_pips: float, direction: Direction) -> Entry:
    """Ingresso sulla prima quotazione dal segnale, entro la scadenza inclusa.

    Lo stato non dipende dalla direzione. Con `ENTERED` e quotazioni diverse nel gruppo si sceglie un solo tick:
    l'ask più alto per il long, il bid più basso per lo short (a parità, il mid più alto, cioè la commissione
    più alta in pip). Prezzo e mid vengono da quel tick.
    """
    utc = ticks.utc_ms
    first = int(np.searchsorted(utc, signal_ms, side="left"))
    if first >= len(utc) or int(utc[first]) > signal_ms + H4_MS:
        return _not_entered(EntryStatus.NO_QUOTE)
    bid, ask = millisecond_quotes(ticks, int(utc[first]))
    mid2 = bid + ask
    offset = distance_mid2(distance_pips)
    inside = (mid2 > mid2_signal - offset) & (mid2 < mid2_signal + offset)
    if not inside.any():
        return _not_entered(EntryStatus.EXPIRED)
    if not inside.all():
        return _not_entered(EntryStatus.SKIPPED_ORDER)
    price, mid2_fill, prudential = _execution(bid, ask, buy=direction == Direction.LONG)
    return Entry(EntryStatus.ENTERED, int(utc[first]), price, mid2_fill, prudential)


def rollover_instants(sessions: list[Session]) -> np.ndarray:
    """Istanti di rollover (17:00 di New York, un minuto dopo la chiusura della sessione), int64 ordinati."""
    return np.sort(np.array([s.close_ms + ROLLOVER_AFTER_CLOSE_MS for s in sessions], dtype=np.int64))


@dataclass(frozen=True)
class TradeLife:
    """Vita di un trade a un lotto dal segnale: ingresso, esito, uscita, pip e istante in cui la posizione si libera.

    Senza ingresso eseguito: nessuna operazione, pip e commissioni a zero, `busy_until_ms = -1`. Con uscita
    sconosciuta: prezzo -1 e pip `nan`. Un rollover attraversato lascia i pip prima dello swap e il netto `nan`.
    """

    signal_ms: int
    direction: Direction
    entry: Entry
    outcome: Outcome  # esito del segnale, come in `SignalOutcomes`
    exit_ms: int  # -1 se l'ingresso non è eseguito o l'uscita è sconosciuta
    exit_price: int  # punti: bid per il long, ask per lo short; -1 negli stessi casi
    prudential: bool  # prezzo prudenziale all'ingresso o all'uscita, contato una volta
    gross_pips: float
    commission_pips: float  # apertura più chiusura; 0.0 se non eseguito, nan se l'uscita è sconosciuta
    crosses_rollover: bool
    pre_swap_pips: float  # lordo meno commissioni; nan se l'uscita è sconosciuta
    net_pips: float  # nan se il risultato è sconosciuto
    busy_until_ms: int  # ultimo istante con la posizione aperta; -1 se non eseguito
    exit_mid2: int = -1  # mid2 del tick d'uscita scelto, per la commissione di chiusura; -1 se `exit_price` è -1

    @property
    def executed(self) -> bool:
        return self.entry.status == EntryStatus.ENTERED

    @property
    def known(self) -> bool:
        return self.executed and math.isfinite(self.net_pips)


def _expiry_exit(ticks: Ticks, expiry: int) -> tuple[int, np.ndarray, np.ndarray] | None:
    """Uscita a scadenza: istante, bid e ask di tutti i tick del primo millisecondo `>= scadenza`; `None` se manca."""
    first = int(np.searchsorted(ticks.utc_ms, expiry, side="left"))
    if first >= len(ticks.utc_ms):
        return None
    exit_ms = int(ticks.utc_ms[first])
    return (exit_ms, *millisecond_quotes(ticks, exit_ms))


def _touch_exit(
    ticks: Ticks, outcome: Outcome, known_ms: int, upper: float, lower: float
) -> tuple[int, np.ndarray, np.ndarray]:
    """Uscita al tocco: istante, bid e ask dei soli tick del millisecondo del tocco che toccano la soglia dell'esito."""
    bid, ask = millisecond_quotes(ticks, known_ms)
    mid2 = bid + ask
    touch = mid2 >= upper if outcome == Outcome.UPPER else mid2 <= lower
    return known_ms, bid[touch], ask[touch]


def life_window(ticks: Ticks, signal_ms: int) -> Ticks:
    """Tick che decidono la vita del trade.

    Dal tick precedente il segnale (controllo delle lacune) all'ultimo tick della scadenza inclusa, più tutti
    i tick del primo millisecondo dopo la scadenza (uscita a scadenza e lacuna finale).
    """
    utc = ticks.utc_ms
    lo = max(int(np.searchsorted(utc, signal_ms, side="left")) - 1, 0)
    hi = int(np.searchsorted(utc, signal_ms + H4_MS, side="right"))
    if hi < len(utc):
        hi = int(np.searchsorted(utc, utc[hi], side="right"))
    return Ticks(utc[lo:hi], ticks.bid[lo:hi], ticks.ask[lo:hi], ticks.seq[lo:hi])


def trade_life(
    ticks: Ticks, signal_ms: int, mid2_signal: int, distance_pips: float, direction: Direction, rollovers_ms: np.ndarray
) -> TradeLife:
    """Vita del trade aperto al segnale nella direzione data, con uscita al primo tocco o alla scadenza.

    Uscita al tocco: i tick del millisecondo del tocco che toccano la soglia dell'esito. Uscita a scadenza: tutti i
    tick del primo millisecondo `>= scadenza`. Esito indeterminato con ingresso eseguito: risultato sconosciuto, e la
    posizione resta occupata fino al primo mid sulla soglia o oltre dopo l'ingresso, o fino alla scadenza.
    """
    expiry = signal_ms + H4_MS
    ticks = life_window(ticks, signal_ms)  # solo i tick della finestra: il mid non si ricalcola su tutto il periodo
    outcomes = compute_outcomes_at(ticks, np.array([signal_ms]), np.array([mid2_signal]), np.array([distance_pips]))
    outcome, known_ms = Outcome(int(outcomes.outcome[0])), int(outcomes.known_ms[0])
    entry = entry_quote(ticks, signal_ms, mid2_signal, distance_pips, direction)
    offset = distance_mid2(distance_pips)
    upper, lower = mid2_signal + offset, mid2_signal - offset

    def life(
        exit_ms: int = -1,
        exit_price: int = -1,
        prudential: bool = False,
        gross: float = 0.0,
        commission: float = 0.0,
        crosses: bool = False,
        busy: int = -1,
        exit_mid2: int = -1,
    ) -> TradeLife:
        pre_swap = gross - commission
        return TradeLife(
            signal_ms,
            direction,
            entry,
            outcome,
            exit_ms,
            exit_price,
            prudential,
            gross,
            commission,
            crosses,
            pre_swap,
            math.nan if crosses else pre_swap,
            busy,
            exit_mid2,
        )

    if entry.status != EntryStatus.ENTERED:
        return life()  # nessuna operazione: zero pip e zero commissioni
    utc = ticks.utc_ms
    if outcome == Outcome.INDETERMINATE:
        after = int(np.searchsorted(utc, entry.ms, side="right"))
        end = int(np.searchsorted(utc, expiry, side="right"))
        mid2 = ticks.bid[after:end].astype(np.int64) + ticks.ask[after:end]
        touched = np.flatnonzero((mid2 >= upper) | (mid2 <= lower))
        busy = int(utc[after + touched[0]]) if len(touched) else expiry
        return life(prudential=entry.prudential, gross=math.nan, commission=math.nan, busy=busy)
    if outcome == Outcome.EXPIRY:
        leave = _expiry_exit(ticks, expiry)
        if leave is None:  # difensivo: con la regola dell'esito, una scadenza ha sempre un tick alla scadenza o dopo
            return life(prudential=entry.prudential, gross=math.nan, commission=math.nan, busy=expiry)
    else:
        leave = _touch_exit(ticks, outcome, known_ms, upper, lower)
    exit_ms, bid, ask = leave
    exit_price, exit_mid2, exit_prudential = _execution(bid, ask, buy=direction == Direction.SHORT)
    gross = (exit_price - entry.price if direction == Direction.LONG else entry.price - exit_price) / 10
    commission = commission_pips(entry.mid2) + commission_pips(exit_mid2)
    r = int(np.searchsorted(rollovers_ms, entry.ms, side="right"))  # primo rollover dopo l'ingresso
    crosses = r < len(rollovers_ms) and int(rollovers_ms[r]) <= exit_ms
    return life(
        exit_ms, exit_price, entry.prudential or exit_prudential, gross, commission, crosses, exit_ms, exit_mid2
    )


def charge_extra_cost(life: TradeLife, extra_cost_pips: float) -> TradeLife:
    """La vita con il costo extra per trade completato tolto dai pip netti e da quelli prima dello swap.

    Lordo, commissioni, prezzi e uscita restano quelli osservati. Senza un netto conosciuto la vita resta com'è: un
    ingresso non eseguito non paga nulla, e con un rollover attraversato i pip prima dello swap non cambiano.
    """
    if not life.known:
        return life
    return replace(life, pre_swap_pips=life.pre_swap_pips - extra_cost_pips, net_pips=life.net_pips - extra_cost_pips)


def week_start_ms(utc_ms: int) -> int:
    """Inizio della settimana che contiene `utc_ms`: la domenica 00:00 UTC inclusa (la successiva è esclusa)."""
    return utc_ms - (utc_ms - SUNDAY_OFFSET_MS) % WEEK_MS


@dataclass(frozen=True)
class ExpiryMoves:
    """Variazione del mid dall'ingresso all'uscita per ogni segnale, solo per le scadenze utilizzabili."""

    move_pips: np.ndarray  # float: (mid2 d'uscita - mid2 d'ingresso) / 20; nan se la scadenza non è utilizzabile
    entry_ms: np.ndarray  # int64: istante d'ingresso; -1 se non utilizzabile
    exit_ms: np.ndarray  # int64: istante d'uscita; -1 se non utilizzabile


def expiry_moves(ticks: Ticks, barriers: SignalBarriers, outcomes: SignalOutcomes) -> ExpiryMoves:
    """Variazione con segno del mid sulle scadenze utilizzabili: esito `EXPIRY`, ingresso eseguito, uscita nota.

    Né l'ingresso né l'uscita devono avere un prezzo prudenziale: con quotazioni diverse nello stesso millisecondo
    la variazione dipenderebbe dall'ordine dei tick. Con un solo tick distinto per millisecondo il mid non dipende
    dalla direzione, quindi si usa il lato long. Non dipende dal confine dell'addestramento. Barriere ed esiti
    devono riguardare gli stessi segnali, nello stesso ordine: altrimenti `ValueError`.
    """
    if not np.array_equal(barriers.signal_ms, outcomes.signal_ms):
        raise ValueError("le barriere e gli esiti riguardano segnali diversi")
    n = len(barriers)
    move = np.full(n, math.nan)
    entry_ms = np.full(n, -1, dtype=np.int64)
    exit_ms = np.full(n, -1, dtype=np.int64)
    for k in np.flatnonzero(outcomes.outcome == Outcome.EXPIRY):
        signal = int(barriers.signal_ms[k])
        entry = entry_quote(ticks, signal, int(barriers.mid2[k]), float(barriers.distance_pips[k]), Direction.LONG)
        leave = _expiry_exit(ticks, signal + H4_MS)
        if entry.status != EntryStatus.ENTERED or entry.prudential or leave is None:
            continue
        leave_ms, bid, ask = leave
        _, leave_mid2, leave_prudential = _execution(bid, ask, buy=False)
        if leave_prudential:
            continue
        move[k] = (leave_mid2 - entry.mid2) / PIP_MID2
        entry_ms[k], exit_ms[k] = entry.ms, leave_ms
    return ExpiryMoves(move, entry_ms, exit_ms)


@dataclass(frozen=True)
class ExpiryMean:
    """Media dei pip a scadenza di un addestramento: valore, scadenze utilizzabili, totali e settimane distinte."""

    boundary_ms: int
    mean_pips: float  # nan se indefinita
    usable: int
    total: int
    weeks: int

    @property
    def defined(self) -> bool:
        return self.usable > 0

    @property
    def single_week(self) -> bool:
        return self.weeks == 1


def expiry_mean(moves: ExpiryMoves, outcomes: SignalOutcomes, train: np.ndarray, boundary_ms: int) -> ExpiryMean:
    """Media con segno dei pip a scadenza sulle righe di `train`, con uscita strettamente prima del confine.

    `total` conta le scadenze dell'addestramento; `usable` quelle con variazione definita e tick di uscita
    prima del confine (l'esito può essere noto prima del confine anche quando il tick di uscita arriva dopo).
    """
    expiries = train & (outcomes.outcome == Outcome.EXPIRY)
    usable = expiries & np.isfinite(moves.move_pips) & (moves.exit_ms < boundary_ms)
    weeks = len(np.unique(week_start_ms(moves.entry_ms[usable])))
    mean = float(moves.move_pips[usable].mean()) if usable.any() else math.nan
    return ExpiryMean(boundary_ms, mean, int(usable.sum()), int(expiries.sum()), weeks)


def expected_values(
    probabilities: np.ndarray, distance_pips: np.ndarray, expiry_mean_pips: float, cost_pips: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Valore atteso netto di long e short in pip: tre risultati lordi pesati con le probabilità, meno il costo.

    Le colonne delle probabilità seguono l'ordine di `Outcome` (superiore, inferiore, scadenza). Il lordo del long è
    `+d`, `-d` e la media a scadenza `m`; quello dello short è l'opposto.
    """
    p = np.asarray(probabilities, dtype=float)
    gross_long = (p[:, Outcome.UPPER] - p[:, Outcome.LOWER]) * distance_pips + p[:, Outcome.EXPIRY] * expiry_mean_pips
    return gross_long - cost_pips, -gross_long - cost_pips


class Choice(IntEnum):
    """Direzione scelta per un segnale a posizione libera."""

    NONE = 0  # nessun valore atteso positivo
    LONG = 1
    SHORT = -1
    TIE = 2  # long e short uguali e positivi: ingresso saltato e calcolo da verificare


def choose_direction(ev_long: np.ndarray, ev_short: np.ndarray) -> np.ndarray:
    """Sceglie la direzione col valore atteso netto maggiore, purché positivo; `nan` equivale a nessuna scelta."""
    positive = np.maximum(ev_long, ev_short) > 0
    choice = np.full(len(ev_long), Choice.NONE, dtype=np.int8)
    choice[positive & (ev_long > ev_short)] = Choice.LONG
    choice[positive & (ev_short > ev_long)] = Choice.SHORT
    choice[positive & (ev_long == ev_short)] = Choice.TIE
    return choice


_DIRECTION = {Choice.LONG: Direction.LONG, Choice.SHORT: Direction.SHORT}


def signal_choices(
    barriers: SignalBarriers, probabilities: np.ndarray, mean: ExpiryMean
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scelta della direzione e valori attesi netti di ogni segnale, con la stessa regola per ogni simulazione.

    Il lotto fisso e il conto usano le stesse probabilità, la stessa media a scadenza e lo stesso costo stimato su
    1 lotto (ADR 0007, decisione 7). Restituisce `(choice, ev_long, ev_short)`; la media deve essere definita.
    """
    ev_long, ev_short = expected_values(probabilities, barriers.distance_pips, mean.mean_pips, barriers.cost_pips)
    return choose_direction(ev_long, ev_short), ev_long, ev_short


def choice_direction(choice: int) -> Direction | None:
    """Direzione di una scelta; `None` senza scelta o con parità positiva: nessuna operazione."""
    return _DIRECTION.get(Choice(int(choice)))


@dataclass(frozen=True)
class OneLotSimulation:
    """Simulazione a un lotto con una sola posizione: scelte per segnale, trade e stato finale della posizione.

    Con la media a scadenza indefinita la simulazione non è valutabile: nessuna scelta, nessun trade, valori attesi
    `nan`, `busy_until_ms` invariato e `position_open` che riflette solo la posizione iniziale (aperta ai segnali
    con `busy_until_ms >= segnale`). Con la posizione occupata al segnale `choice` è `NONE`, i valori
    attesi sono `nan` e nulla viene simulato.
    """

    evaluable: bool
    expiry_mean: ExpiryMean
    choice: np.ndarray  # int8, `Choice`; `NONE` se la posizione è occupata o la simulazione non è valutabile
    position_open: np.ndarray  # bool: posizione ancora aperta al segnale (uscita all'istante del segnale inclusa)
    ev_long: np.ndarray  # float, pip; nan se la posizione è occupata o la simulazione non è valutabile
    ev_short: np.ndarray
    trades: list[TradeLife]  # uno per ogni direzione scelta a posizione libera, eseguito o no
    busy_until_ms: int  # stato finale: ultimo istante con la posizione aperta

    @property
    def entries(self) -> int:
        """Trade eseguiti."""
        return sum(t.executed for t in self.trades)

    @property
    def expired_entries(self) -> int:
        """Ingressi scaduti: mid della prima quotazione già sulla soglia o oltre; zero operazioni e zero commissioni."""
        return sum(t.entry.status == EntryStatus.EXPIRED for t in self.trades)

    @property
    def skipped_entries(self) -> int:
        """Ingressi saltati: ordine dei tick incerto o nessuna quotazione fino alla scadenza.

        Le parità positive dei valori attesi non entrano qui: si contano a parte in `positive_ties`.
        """
        return sum(t.entry.status in (EntryStatus.SKIPPED_ORDER, EntryStatus.NO_QUOTE) for t in self.trades)

    @property
    def prudential(self) -> int:
        """Trade eseguiti con un prezzo prudenziale all'ingresso o all'uscita, contati una volta."""
        return sum(t.executed and t.prudential for t in self.trades)

    @property
    def known(self) -> int:
        """Trade eseguiti con pip netti noti: niente lacuna nella vita del trade e nessun rollover attraversato."""
        return sum(t.known for t in self.trades)

    @property
    def unknown(self) -> int:
        """Trade eseguiti con risultato sconosciuto: restano conteggiati fra gli ingressi."""
        return self.entries - self.known

    @property
    def positive_ties(self) -> int:
        """Segnali a posizione libera con long e short uguali e positivi: ingresso saltato."""
        return int((self.choice == Choice.TIE).sum())

    @property
    def mean_net_pips(self) -> float:
        """Media dei pip netti sui soli trade con risultato conosciuto; `nan` se non ce n'è nessuno."""
        net = [t.net_pips for t in self.trades if t.known]
        return sum(net) / len(net) if net else math.nan

    @property
    def total_net_pips(self) -> float:
        """Somma dei pip netti; `nan` se il risultato di un trade eseguito manca."""
        if self.unknown:
            return math.nan
        return sum(t.net_pips for t in self.trades if t.known)


def simulate_one_lot(
    ticks: Ticks,
    barriers: SignalBarriers,
    probabilities: np.ndarray,
    mean: ExpiryMean,
    rollovers_ms: np.ndarray,
    busy_until_ms: int = -1,
    extra_cost_pips: float = 0.0,
) -> OneLotSimulation:
    """Simulazione a un lotto con una sola posizione, sui segnali in ordine.

    Al segnale `t` la posizione è libera se e solo se `busy_until_ms < t`: un'uscita esattamente a `t` la lascia
    aperta. Con la posizione occupata un segnale non apre nulla e nulla si calcola; un segnale opposto conserva
    soglie e scadenza della posizione. Un ingresso non eseguito lascia invariato `busy_until_ms`. Il valore iniziale
    permette di conservare la posizione oltre i confini dei trimestri. `extra_cost_pips` si toglie dal risultato di
    ogni trade con netto conosciuto (`charge_extra_cost`); il costo al segnale resta quello di `barriers`.
    """
    n = len(barriers)
    choice = np.full(n, Choice.NONE, dtype=np.int8)
    ev_long = np.full(n, math.nan)
    ev_short = np.full(n, math.nan)
    position_open = np.zeros(n, dtype=bool)
    trades: list[TradeLife] = []
    if not mean.defined:
        position_open = busy_until_ms >= barriers.signal_ms
        return OneLotSimulation(False, mean, choice, position_open, ev_long, ev_short, trades, busy_until_ms)
    all_choice, all_long, all_short = signal_choices(barriers, probabilities, mean)
    for k in range(n):
        signal = int(barriers.signal_ms[k])
        if busy_until_ms >= signal:
            position_open[k] = True
            continue
        choice[k], ev_long[k], ev_short[k] = all_choice[k], all_long[k], all_short[k]
        direction = choice_direction(all_choice[k])
        if direction is None:  # nessuna scelta o parità positiva: nessuna operazione
            continue
        life = trade_life(
            ticks, signal, int(barriers.mid2[k]), float(barriers.distance_pips[k]), direction, rollovers_ms
        )
        trades.append(charge_extra_cost(life, extra_cost_pips))
        if life.executed:
            busy_until_ms = life.busy_until_ms
    return OneLotSimulation(True, mean, choice, position_open, ev_long, ev_short, trades, busy_until_ms)
