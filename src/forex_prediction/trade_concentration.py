"""Quali trade spiegano il risultato di una serie: divisioni, esclusioni a posteriori e misure per trade (issue #63).

Le divisioni usano solo i trade eseguiti e l'istante d'ingresso in UTC (riga 195: «usando l’istante UTC»), anche
quando il segnale è di un altro giorno, e tengono tutti i gruppi, compresi quelli vuoti. Un risultato sconosciuto conta
fra gli ingressi del suo gruppo e ne rende sconosciuto il totale.

Le esclusioni si scelgono dopo aver visto il risultato e tolgono trade completati, senza risimulare: posizioni, volumi
e saldo restano quelli originali. Misurano la concentrazione, non il rendimento di un'altra strategia.

Le colonne sono quelle di `trade_columns` di una sola serie.
"""

import math
from dataclasses import dataclass

import numpy as np

from forex_prediction.account import Decision
from forex_prediction.analysis_archive import Columns
from forex_prediction.blocks import BlockLayout, assign_blocks, block_layout
from forex_prediction.brier import signal_errors
from forex_prediction.calibration_tables import mean_or_nan, utc_day
from forex_prediction.outcomes import Outcome
from forex_prediction.simple_rules import HOUR_MS
from forex_prediction.trade import Choice
from forex_prediction.validation_simulations import ExecutedTrades, period_counts

CHECKED_HOUR = 16  # ora UTC scelta dopo aver visto i risultati (rilievo 4 della revisione di dicembre)
TOLERANCE = 1e-6  # arrotondamenti delle somme in pip e in euro
Uncovered = list[tuple[int, int]]  # `Curve.uncovered`: tratti `[inizio, fine]` in millisecondi UTC


@dataclass(frozen=True)
class SplitGroup:
    """I trade di un gruppo; i totali dei conosciuti restano leggibili anche con un ignoto."""

    label: str
    entries: int
    known: int
    unknown: int
    known_pips: float  # somma dei conosciuti, 0.0 se non ce ne sono
    mean_net_pips: float  # sui conosciuti; `nan` se non ce ne sono
    known_eur: float | None  # None a un lotto
    uncovered: int | None  # None dove la copertura non è calcolata (validazione)
    uncovered_hours: float | None

    @property
    def net_pips(self) -> float:
        """Pip netti del gruppo, `nan` con almeno un ignoto."""
        return math.nan if self.unknown else self.known_pips

    @property
    def net_eur(self) -> float | None:
        """Euro del gruppo: `None` a un lotto, `nan` con almeno un ignoto."""
        return math.nan if self.unknown and self.known_eur is not None else self.known_eur


def _entered(columns: Columns) -> Columns:
    """Le sole righe dei trade eseguiti."""
    entered = columns["decision"] == Decision.ENTERED
    return {name: values[entered] for name, values in columns.items()}


def rows_where(table: Columns, **values) -> Columns:
    """Le righe in cui ogni colonna nominata ha il valore dato."""
    keep = np.logical_and.reduce([table[name] == value for name, value in values.items()])
    return {name: column[keep] for name, column in table.items()}


def is_account(columns: Columns) -> bool:
    """Vero se la serie è del conto, falso a un lotto."""
    return bool((columns["simulation"] == "account").any())


def _groups(columns: Columns, labels: list[str], group: np.ndarray, hours: np.ndarray | None) -> list[SplitGroup]:
    """Un gruppo per etichetta; `group` ha l'indice di ogni trade eseguito.

    `hours` ha le ore di ogni tratto scoperto in ogni gruppo, `(gruppi, tratti)`, zero dove il tratto non lo tocca.
    """
    trades, account, found = _entered(columns), is_account(columns), []
    for k, label in enumerate(labels):
        own = group == k
        known = own & np.isfinite(trades["net_pips"])
        counts = period_counts(ExecutedTrades(trades["entry_ms"][own], trades["net_pips"][own]))
        found.append(
            SplitGroup(
                label,
                counts.entries,
                counts.known,
                counts.unknown,
                float(trades["net_pips"][known].sum()),
                counts.mean_net_pips,
                float(trades["net_eur"][known].sum()) if account else None,
                None if hours is None else int((hours[k] > 0).sum()),
                None if hours is None else float(hours[k].sum()),
            )
        )
    return found


def _months(boundaries: list[int]) -> tuple[BlockLayout, list[str]]:
    """I mesi di calendario del periodo, il primo dal confine: vengono dalle date, quindi un mese vuoto resta."""
    first, last = np.array([boundaries[0], boundaries[-1] - 1], dtype="datetime64[ms]").astype("datetime64[M]")
    months = np.arange(first, last + np.timedelta64(1, "M"))
    starts = np.maximum(months.astype("datetime64[ms]").astype(np.int64), boundaries[0])
    # `assign_blocks` legge solo inizi e fine: la durata in settimane non riguarda i mesi
    return BlockLayout(0, starts, np.zeros(len(starts), dtype=np.int64), boundaries[-1]), months.astype(str).tolist()


def _weeks(boundaries: list[int]) -> tuple[BlockLayout, list[str]]:
    """Le settimane dalla domenica, tagliate ai confini, con il giorno d'inizio come etichetta."""
    layout = block_layout(boundaries, 1)
    return layout, [utc_day(start) for start in layout.start_ms.tolist()]


def _by_calendar(
    columns: Columns, calendar: tuple[BlockLayout, list[str]], uncovered: Uncovered | None
) -> list[SplitGroup]:
    """Divisione in tratti di calendario: un tratto scoperto a cavallo conta in entrambi, con le ore di ciascuno."""
    layout, labels = calendar
    hours = None
    if uncovered is not None:
        start, stop = np.array(uncovered, dtype=np.int64).reshape(-1, 2).T
        ends = np.append(layout.start_ms[1:], layout.end_ms)
        shared = np.minimum(stop, ends[:, None]) - np.maximum(start, layout.start_ms[:, None])
        hours = np.maximum(shared, 0) / HOUR_MS
    return _groups(columns, labels, assign_blocks(layout, _entered(columns)["entry_ms"]), hours)


def split_by_month(columns: Columns, boundaries: list[int], uncovered: Uncovered | None) -> list[SplitGroup]:
    """I trade per mese d'ingresso."""
    return _by_calendar(columns, _months(boundaries), uncovered)


def split_by_week(columns: Columns, boundaries: list[int], uncovered: Uncovered | None) -> list[SplitGroup]:
    """I trade per settimana d'ingresso."""
    return _by_calendar(columns, _weeks(boundaries), uncovered)


def _by_position(
    columns: Columns, labels: list[str], group: np.ndarray, uncovered: Uncovered | None
) -> list[SplitGroup]:
    """Divisione per una proprietà del trade: un tratto scoperto va intero al gruppo della sua posizione.

    La posizione è la sola aperta quando il tratto comincia; `ValueError` se non ce n'è una.
    """
    hours = None
    if uncovered is not None:
        trades = _entered(columns)
        hours = np.zeros((len(labels), len(uncovered)))
        for k, (start, stop) in enumerate(uncovered):
            position = int(np.searchsorted(trades["entry_ms"], start, side="right")) - 1
            if position < 0 or start > trades["busy_until_ms"][position]:
                raise ValueError(f"tratto scoperto {start}-{stop} senza posizione aperta")
            hours[group[position], k] = (stop - start) / HOUR_MS
    return _groups(columns, labels, group, hours)


def entry_hour(columns: Columns) -> np.ndarray:
    """Ora UTC d'ingresso, 0-23, di ogni trade eseguito."""
    return _entered(columns)["entry_ms"] // HOUR_MS % 24


def split_by_hour(columns: Columns, uncovered: Uncovered | None) -> list[SplitGroup]:
    """I trade per ora UTC d'ingresso, sempre 24 gruppi."""
    return _by_position(columns, [f"{hour:02d}" for hour in range(24)], entry_hour(columns), uncovered)


def split_by_side(columns: Columns, uncovered: Uncovered | None) -> list[SplitGroup]:
    """I trade per direzione: long e short."""
    short = (_entered(columns)["choice"] == Choice.SHORT).astype(np.int64)
    return _by_position(columns, ["long", "short"], short, uncovered)


def split_by_checked_hour(columns: Columns, uncovered: Uncovered | None) -> list[SplitGroup]:
    """I trade entrati in `CHECKED_HOUR` e tutti gli altri, ciascuno per direzione."""
    labels = [f"{hour}, {side}" for hour in (f"{CHECKED_HOUR} UTC", "other hours") for side in ("long", "short")]
    other = (entry_hour(columns) != CHECKED_HOUR).astype(np.int64)
    short = (_entered(columns)["choice"] == Choice.SHORT).astype(np.int64)
    return _by_position(columns, labels, 2 * other + short, uncovered)


def split_problems(groups: list[SplitGroup], columns: Columns) -> list[str]:
    """I totali che la somma dei gruppi non ridà: ingressi, conosciuti, ignoti, pip ed euro del conto.

    Pip ed euro si confrontano sui soli conosciuti: con un ignoto i totali sarebbero `nan` e nasconderebbero un errore.
    """
    trades = _entered(columns)
    known = np.isfinite(trades["net_pips"])
    totals = {
        "ingressi": (sum(g.entries for g in groups), len(known)),
        "conosciuti": (sum(g.known for g in groups), int(known.sum())),
        "ignoti": (sum(g.unknown for g in groups), int((~known).sum())),
        "pip": (sum(g.known_pips for g in groups), float(trades["net_pips"][known].sum())),
    }
    if is_account(columns):
        totals["euro"] = (sum(g.known_eur for g in groups), float(trades["net_eur"][known].sum()))
    return [
        f"{name}: {found} nei gruppi, {total} nella serie"
        for name, (found, total) in totals.items()
        if not abs(found - total) <= TOLERANCE  # un `nan` è un problema, non un'uguaglianza
    ]


@dataclass(frozen=True)
class Exclusion:
    """Una serie senza un gruppo di trade scelto a posteriori; pip ed euro sono dei soli conosciuti."""

    label: str
    removed_entries: int
    removed_pips: float
    entries: int
    unknown: int
    net_pips: float
    mean_net_pips: float
    net_eur: float | None  # None a un lotto


def exclusions(columns: Columns, boundaries: list[int]) -> list[Exclusion]:
    """Le stesse otto esclusioni per ogni serie, così non si scelgono serie per serie.

    Il periodo migliore e il peggiore si leggono sui pip conosciuti, fra quelli con almeno un trade conosciuto; a
    parità vale il primo nel tempo. Senza trade conosciuti non si toglie nulla e l'etichetta è `none`.
    """
    trades, account = _entered(columns), is_account(columns)
    pips, known = trades["net_pips"], np.isfinite(trades["net_pips"])
    at_hour = entry_hour(columns) == CHECKED_HOUR
    month = trades["entry_ms"].astype("datetime64[ms]").astype("datetime64[M]").astype(np.int64) % 12 + 1

    def without(label: str, removed: np.ndarray) -> Exclusion:
        kept = ~removed & known
        return Exclusion(
            label,
            int(removed.sum()),
            float(pips[removed & known].sum()),
            int((~removed).sum()),
            int((~removed & ~known).sum()),
            float(pips[kept].sum()),
            mean_or_nan(pips[kept]),
            float(trades["net_eur"][kept].sum()) if account else None,
        )

    found = [
        without(f"without {CHECKED_HOUR} UTC", at_hour),
        without(f"only {CHECKED_HOUR} UTC", ~at_hour),
        without("without March", month == 3),
        without("without March and April", (month == 3) | (month == 4)),
    ]
    for name, (layout, labels) in (("week", _weeks(boundaries)), ("month", _months(boundaries))):
        period = assign_blocks(layout, trades["entry_ms"])
        active = np.unique(period[known])
        sums = np.array([pips[known & (period == k)].sum() for k in active])
        for which, pick in (("best", np.argmax), ("worst", np.argmin)):
            chosen = int(active[pick(sums)]) if len(active) else -1  # -1 non è l'indice di nessun periodo
            label = labels[chosen] if len(active) else "none"
            found.append(without(f"without {which} {name} ({label})", period == chosen))
    return found


@dataclass(frozen=True)
class DistanceUnits:
    """Pip netti medi in pip e in unità di distanza, sui trade conosciuti; `nan` se non ce ne sono."""

    known: int
    excluded: int  # ignoti
    mean_net_pips: float
    mean_ratio: float  # media dei rapporti: ogni trade pesa uguale
    ratio_of_means: float  # rapporto delle medie: pesano di più i trade con la distanza ampia


def distance_units(net_pips: np.ndarray, distance_pips: np.ndarray) -> DistanceUnits:
    """Il risultato di ogni trade diviso per la distanza del suo segnale; `ValueError` se non è positiva e finita."""
    if not (np.isfinite(distance_pips) & (distance_pips > 0)).all():
        raise ValueError("distanza delle soglie non positiva o non finita")
    known = np.isfinite(net_pips)
    pips, distance = net_pips[known], distance_pips[known]
    mean = mean_or_nan(pips)
    ratio = mean / mean_or_nan(distance)
    return DistanceUnits(len(pips), int((~known).sum()), mean, mean_or_nan(pips / distance), ratio)


@dataclass(frozen=True)
class SelectionQuality:
    """Qualità delle probabilità su tutti i segnali e sugli ingressi, accanto alla resa degli ingressi.

    Le terne sono soglia a favore, soglia contraria e scadenza. Le medie senza valori sono `nan`.
    """

    signals: int
    brier: float
    entries: int
    entered_brier: float
    predicted: tuple[float, float, float]
    observed: tuple[float, float, float]
    expected_pips: float  # valore atteso netto della direzione scelta
    gross_pips: float
    net_pips: float


def selection_quality(columns: Columns, probabilities: np.ndarray, outcomes: np.ndarray) -> SelectionQuality:
    """Il Brier valuta tre probabilità su ogni segnale; la resa conta solo gli ingressi, con direzione e costo.

    `probabilities` ha le colonne nell'ordine di `Outcome`, una riga per segnale di `columns`. Un esito indeterminato
    resta fuori da Brier e frequenze, un risultato sconosciuto dai pip medi.
    """
    entered, defined = columns["decision"] == Decision.ENTERED, outcomes != Outcome.INDETERMINATE
    errors = np.full(len(outcomes), math.nan)
    errors[defined] = signal_errors(probabilities[defined], outcomes[defined])
    scored = entered & defined
    short = columns["choice"][scored] == Choice.SHORT
    favourable = np.where(short, Outcome.LOWER, Outcome.UPPER)
    adverse = np.where(short, Outcome.UPPER, Outcome.LOWER)
    sides = (favourable, adverse, np.full(len(short), Outcome.EXPIRY))
    p, labels, rows = probabilities[scored], outcomes[scored], np.arange(len(short))
    expected = np.where(columns["choice"] == Choice.SHORT, columns["ev_short"], columns["ev_long"])
    known = entered & np.isfinite(columns["net_pips"])
    return SelectionQuality(
        len(outcomes),
        mean_or_nan(errors[defined]),
        int(entered.sum()),
        mean_or_nan(errors[scored]),
        tuple(mean_or_nan(p[rows, side]) for side in sides),
        tuple(mean_or_nan(labels == side) for side in sides),
        mean_or_nan(expected[entered]),
        mean_or_nan(columns["gross_pips"][known]),
        mean_or_nan(columns["net_pips"][known]),
    )
