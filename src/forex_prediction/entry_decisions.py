"""Perché un segnale ammesso diventa o no un ingresso, e perché la quota cambia fra due periodi (issue #63).

`Choice.NONE` vale sia per la posizione occupata sia per un valore atteso non positivo: qui decide sempre `decision`.
I valori attesi sono quelli netti della simulazione e il costo è quello stimato al segnale su un lotto, anche per il
conto (ADR 0007, decisione 7).

La scomposizione per scambio è aritmetica sulla regola d'ingresso: dice quale ingresso della regola è cambiato, non
perché. I segnali di due periodi non sono appaiati, quindi un fattore si scambia per rango: ne cambia la distribuzione
e resta il suo legame con gli altri fattori.
"""

import math
from collections import Counter
from dataclasses import dataclass, replace
from enum import StrEnum
from itertools import pairwise, permutations

import numpy as np

from forex_prediction.account import (
    RISK_MAX_EUR,
    RISK_MIN_EUR,
    Decision,
    VolumeSpec,
    estimated_loss_eur,
    volume_spec_at,
)
from forex_prediction.analysis_archive import Columns
from forex_prediction.calibration_tables import mean_or_nan
from forex_prediction.dataset import Ticks
from forex_prediction.outcomes import SignalBarriers
from forex_prediction.trade import Direction, choice_direction, entry_quote
from forex_prediction.validation_simulations import barrier_rows
from forex_prediction.windows import commission_pips

QUANTILES = (0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0)
FACTORS = ("forecast", "distance", "cost", "expiry mean")
_NOT_POSITIVE = (Decision.POSITION_OPEN, Decision.NOT_EVALUABLE, Decision.NO_CHOICE)


@dataclass(frozen=True)
class SignalPath:
    """I segnali ammessi di una serie, dalla posizione libera all'ingresso."""

    admitted: int
    flat: int
    positive: int  # occasioni a posizione libera, parità compresa
    decisions: dict[Decision, int]  # ogni `Decision`, anche a zero: la somma è `admitted`

    @property
    def entered(self) -> int:
        return self.decisions[Decision.ENTERED]


def signal_path(columns: Columns) -> SignalPath:
    """Il percorso dei segnali di una serie di `trade_columns`."""
    counts = Counter(columns["decision"].tolist())
    decisions = {d: counts[d] for d in Decision}
    admitted = len(columns["decision"])
    positive = admitted - sum(decisions[d] for d in _NOT_POSITIVE)
    return SignalPath(admitted, admitted - decisions[Decision.POSITION_OPEN], positive, decisions)


def margin_skips(account: Columns, one_lot: Columns) -> tuple[int, int]:
    """I salti del conto per margine e quanti di quei segnali, gli stessi nelle due serie, entrano a un lotto."""
    skipped = account["decision"] == Decision.MARGIN_INSUFFICIENT
    return int(skipped.sum()), int((skipped & (one_lot["decision"] == Decision.ENTERED)).sum())


def ratio(numerator: float, denominator: float) -> float:
    """Il rapporto, `nan` con un denominatore a zero."""
    return numerator / denominator if denominator else math.nan


def path_factors(path: SignalPath) -> tuple[float, float, float, float]:
    """Ammessi, quota liberi, quota positivi fra i liberi, quota eseguiti fra i positivi: il prodotto è gli ingressi.

    Con un denominatore a zero la quota e quelle dopo sono `nan`.
    """
    steps = (path.admitted, path.flat, path.positive, path.entered)
    return path.admitted, *(ratio(after, before) for before, after in pairwise(steps))


def factor_ratios(before: SignalPath, after: SignalPath) -> tuple[float, float, float, float]:
    """I quattro rapporti fra due percorsi: il prodotto è il rapporto degli ingressi, `nan` se una quota manca."""
    return tuple(ratio(b, a) for a, b in zip(path_factors(before), path_factors(after)))


def best_value(ev_long: np.ndarray, ev_short: np.ndarray) -> np.ndarray:
    """Il migliore dei due valori attesi netti di ogni segnale; `nan` dove non sono calcolati."""
    return np.maximum(ev_long, ev_short)


@dataclass(frozen=True)
class CostSplit:
    """Occasioni a posizione libera con il costo intero e senza una delle sue due parti, e le parti medie in pip."""

    positive: int
    without_spread: int
    without_commission: int
    mean_spread_pips: float
    mean_commission_pips: float


def cost_split(columns: Columns, mid2: np.ndarray) -> CostSplit:
    """Spread e commissioni nella decisione, sui soli segnali a posizione libera; `mid2` è il mid di ogni segnale."""
    flat = columns["decision"] != Decision.POSITION_OPEN
    value = best_value(columns["ev_long"], columns["ev_short"])[flat]
    commission = 2 * commission_pips(mid2[flat])
    spread = columns["cost_pips"][flat] - commission
    return CostSplit(
        int((value > 0).sum()),
        int((value + spread > 0).sum()),
        int((value + commission > 0).sum()),
        mean_or_nan(spread),
        mean_or_nan(commission),
    )


class VolumeGap(StrEnum):
    """Perché nessun volume ammesso ha la perdita stimata nella fascia di rischio."""

    MINIMUM_TOO_LARGE = "minimum volume above range"
    MAXIMUM_TOO_SMALL = "maximum volume below range"
    BETWEEN_STEPS = "range between two volume steps"


def volume_gap(losses_eur: np.ndarray) -> VolumeGap:
    """Il motivo, dalle perdite stimate in ordine di volume; `ValueError` se una perdita è in fascia."""
    if ((losses_eur >= RISK_MIN_EUR) & (losses_eur <= RISK_MAX_EUR)).any():
        raise ValueError("salto per rischio con una perdita stimata in fascia")
    if losses_eur[0] > RISK_MAX_EUR:
        return VolumeGap.MINIMUM_TOO_LARGE
    return VolumeGap.MAXIMUM_TOO_SMALL if losses_eur[-1] < RISK_MIN_EUR else VolumeGap.BETWEEN_STEPS


def risk_gaps(
    columns: Columns, barriers: SignalBarriers, ticks: Ticks, specs: list[VolumeSpec]
) -> dict[VolumeGap, int]:
    """I salti `RISK` del conto per motivo, con le perdite ricalcolate sul tick d'ingresso della simulazione."""
    found = dict.fromkeys(VolumeGap, 0)
    risk = np.flatnonzero(columns["decision"] == Decision.RISK)
    rows, _ = barrier_rows(barriers.signal_ms, columns["signal_ms"][risk])
    for k, row in zip(risk, rows):
        mid2, distance = int(barriers.mid2[row]), float(barriers.distance_pips[row])
        direction = choice_direction(columns["choice"][k])
        entry = entry_quote(ticks, int(columns["signal_ms"][k]), mid2, distance, direction)
        opposite = entry.mid2 - entry.price
        bid, ask = (opposite, entry.price) if direction == Direction.LONG else (entry.price, opposite)
        volumes = volume_spec_at(specs, entry.ms).volumes()
        found[volume_gap(estimated_loss_eur(bid, ask, mid2, distance, direction, volumes))] += 1
    return found


@dataclass(frozen=True)
class ValueDistribution:
    """Distribuzione del migliore valore atteso netto; senza segnali media e quantili sono `nan`."""

    signals: int
    mean: float
    quantiles: tuple[float, ...]  # a `QUANTILES`
    positive: int


def value_distribution(ev_long: np.ndarray, ev_short: np.ndarray) -> ValueDistribution:
    """La distribuzione sui segnali con un valore atteso; quelli a posizione occupata (`nan`) restano fuori."""
    value = best_value(ev_long, ev_short)
    value = value[~np.isnan(value)]
    if not len(value):
        return ValueDistribution(0, math.nan, (math.nan,) * len(QUANTILES), 0)
    quantiles = tuple(np.quantile(value, QUANTILES).tolist())
    return ValueDistribution(len(value), float(value.mean()), quantiles, int((value > 0).sum()))


@dataclass(frozen=True)
class EntryFactors:
    """Gli ingressi della regola su tutti i segnali ammessi di un periodo, con un solo modello e una sola media."""

    edge: np.ndarray  # p_superiore − p_inferiore
    expiry: np.ndarray  # p_scadenza
    distance_pips: np.ndarray
    cost_pips: np.ndarray
    mean_pips: float  # media a scadenza


@dataclass(frozen=True)
class SwapEffects:
    """Quota positiva da un periodo all'altro ed effetto di ogni fattore di `FACTORS` in ogni ordine di scambio.

    `residual` è ciò che manca a `end` con tutti i fattori scambiati: il legame fra i fattori, che lo scambio per rango
    non riproduce, e l'interpolazione dei quantili, che non è zero neanche fra due campioni uguali.
    """

    start: float
    end: float
    effects: dict[str, tuple[float, ...]]  # un effetto per ordine, nella sequenza di `permutations(FACTORS)`
    residual: float  # start + somma degli effetti medi + residual = end

    def spread(self, name: str) -> tuple[float, float, float]:
        """Media, minimo e massimo dell'effetto di un fattore sugli ordini."""
        found = self.effects[name]
        return sum(found) / len(found), min(found), max(found)


def positive_share(factors: EntryFactors) -> float:
    """Quota di segnali con un valore atteso netto positivo: la regola di `expected_values` in una sola formula."""
    gross = factors.edge * factors.distance_pips + factors.expiry * factors.mean_pips
    return float((np.abs(gross) - factors.cost_pips > 0).mean())


def by_rank(base: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per ogni valore di `base` il quantile di `target` allo stesso rango; a pari valore conta l'ordine dei segnali."""
    rank = np.empty(len(base))
    rank[np.argsort(base, kind="stable")] = (np.arange(len(base)) + 0.5) / len(base)
    return np.quantile(target, rank)


def swap_effects(start: EntryFactors, end: EntryFactors) -> SwapEffects:
    """Effetto di ogni fattore portato alla distribuzione di `end`, in media su tutti gli ordini di scambio."""
    swaps = {
        "forecast": {"edge": by_rank(start.edge, end.edge), "expiry": by_rank(start.expiry, end.expiry)},
        "distance": {"distance_pips": by_rank(start.distance_pips, end.distance_pips)},
        "cost": {"cost_pips": by_rank(start.cost_pips, end.cost_pips)},
        "expiry mean": {"mean_pips": end.mean_pips},
    }
    shares: dict[frozenset[str], float] = {}

    def share(swapped: tuple[str, ...]) -> float:
        key = frozenset(swapped)
        if key not in shares:
            changes = {column: values for name in key for column, values in swaps[name].items()}
            shares[key] = positive_share(replace(start, **changes))
        return shares[key]

    steps: dict[str, list[float]] = {name: [] for name in FACTORS}
    for order in permutations(FACTORS):
        for k, name in enumerate(order):
            steps[name].append(share(order[: k + 1]) - share(order[:k]))
    last = positive_share(end)
    return SwapEffects(share(()), last, {name: tuple(found) for name, found in steps.items()}, last - share(FACTORS))


def weighted_effects(parts: list[SwapEffects], signals: list[int]) -> SwapEffects:
    """Le scomposizioni di più periodi in una sola, pesate con i segnali di ciascuno, ordine per ordine."""

    def mean(values: list) -> np.ndarray:
        return np.average(np.array(values), axis=0, weights=signals)

    return SwapEffects(
        float(mean([p.start for p in parts])),
        float(mean([p.end for p in parts])),
        {name: tuple(mean([p.effects[name] for p in parts]).tolist()) for name in parts[0].effects},
        float(mean([p.residual for p in parts])),
    )
