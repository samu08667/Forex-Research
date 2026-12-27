"""Test economico: i tre candidati riaddestrati una sola volta al confine del test (issue #13).

Riga 469: «A quella data riaddestriamo una sola volta il candidato di ciascuna famiglia», con le feature
e i parametri già selezionati, su tutti gli esempi con esito noto strettamente prima delle 00:00 UTC del
1° febbraio 2026. I modelli così ottenuti (i «modelli del test economico») valgono fino alla fine del test.

L'addestramento è quello del test predittivo (`fit_predictive_model`, ADR 0016, decisione 4): cambiano i
modelli (solo i tre candidati, non i secondari né la logistica con trend) e la fine del periodo
(`ECONOMIC_END_MS`). Nella `Pipeline` passano dalla cache degli addestramenti (ADR 0028, decisione 3).

Le sei simulazioni (un lotto e conto da 1.000 € per famiglia) partono dal confine a posizione libera, conto a
`INITIAL_BALANCE_EUR` e nessuna posizione aperta: ogni famiglia è un solo periodo, senza stato dei passaggi di
trimestre (ADR 0007, decisioni 5 e 6; ADR 0015, decisioni 2 e 7).

I criteri economici si valutano sul lotto fisso di ogni primo classificato del test predittivo (ADR 0019, decisione 9).
"""

import math
from dataclasses import dataclass

import numpy as np

from forex_prediction.blocks import BlockInterval, block_layout
from forex_prediction.brier import ECONOMIC_BOUNDARIES, TEST_END_MS
from forex_prediction.features import FeatureTable
from forex_prediction.outcomes import SignalOutcomes
from forex_prediction.parallel import Mapper
from forex_prediction.pip_blocks import blocks_hit, known_series
from forex_prediction.predictive_test import ModelSpec, PredictiveFit, fit_models
from forex_prediction.trade import ExpiryMean
from forex_prediction.validation_simulations import ExecutedTrades, QuarterInputs, barrier_rows
from forex_prediction.version_choice import FAMILIES

# le letture dei due criteri economici: i valori che `lower_bound_reading` e `trimmed_total` restituiscono
SATISFIED = "soddisfatto"
NOT_SATISFIED = "non soddisfatto"
INSUFFICIENT_EVIDENCE = "evidenza insufficiente"
CANNOT_SUPPORT = "non può sostenere un vantaggio"
INCOMPLETE_COMPARISON = "confronto incompleto"
DEPENDS_ON_DURATION = "dipende dalla durata dei blocchi"


def candidate_specs(specs: tuple[ModelSpec, ...]) -> dict[str, ModelSpec]:
    """Il modello di ruolo `candidate` di ogni famiglia; `ValueError` se una famiglia ne ha zero o più di uno."""
    found: dict[str, ModelSpec] = {}
    for family in FAMILIES:
        keys = [s.key for s in specs if s.family == family and s.role == "candidate"]
        if len(keys) != 1:
            raise ValueError(f"{family}: attesi un candidato, trovati {len(keys)} ({keys})")
        found[family] = next(s for s in specs if s.key == keys[0])
    return found


def fit_economic_models(
    specs: tuple[ModelSpec, ...],
    features: FeatureTable,
    outcomes: SignalOutcomes,
    boundaries: list[int] = ECONOMIC_BOUNDARIES,
    mapper: Mapper = map,
) -> dict[str, PredictiveFit]:
    """Addestra una sola volta il candidato di ogni famiglia a `boundaries[0]` e prevede fino a `boundaries[1]`.

    Le feature e i parametri sono quelli della specifica del candidato; gli esempi sono quelli con esito noto
    strettamente prima di `boundaries[0]` (`fit_predictive_model`). Le chiavi sono le famiglie.
    `mapper` distribuisce gli addestramenti (`parallel.training_map`).
    """
    candidates = candidate_specs(specs)
    return dict(zip(candidates, fit_models(candidates.values(), features, outcomes, boundaries, mapper)))


def economic_fit_problems(
    fits: dict[str, PredictiveFit], outcomes: SignalOutcomes, boundaries: list[int] = ECONOMIC_BOUNDARIES
) -> list[str]:
    """Un messaggio per ogni famiglia che non prevede tutti i segnali emessi nel periodo (ADR 0019, decisione 3).

    Un segnale con esito indeterminato esce da `validation_mask` e non avrebbe previsione: il test
    economico lo aprirebbe senza probabilità, quindi lo si segnala invece di scartarlo in silenzio.
    """
    start_ms, end_ms = boundaries
    period = outcomes.signal_ms[(outcomes.signal_ms >= start_ms) & (outcomes.signal_ms < end_ms)]
    return [
        f"{family}: {len(fit.signal_ms)} segnali previsti su {len(period)} emessi nel periodo"
        for family, fit in fits.items()
        if not np.array_equal(fit.signal_ms, period)
    ]


def economic_inputs(fit: PredictiveFit, barrier_signal_ms: np.ndarray, mean: ExpiryMean) -> QuarterInputs:
    """Ingressi del solo periodo del test economico: righe delle barriere, probabilità del fit e media a scadenza.

    `barrier_signal_ms` deve essere ordinato in modo crescente (vedi `barrier_rows`). `ValueError` se un segnale del
    fit manca dalle barriere o se la media non è calcolata al confine del test (`TEST_END_MS`).
    """
    if mean.boundary_ms != TEST_END_MS:
        raise ValueError(f"{fit.spec.key}: la media è al confine {mean.boundary_ms}, non {TEST_END_MS}")
    rows, missing = barrier_rows(barrier_signal_ms, fit.signal_ms)
    if len(missing):
        raise ValueError(f"{fit.spec.key}: segnali del test economico assenti dalle barriere: {missing[:3]}")
    return QuarterInputs(rows, np.asarray(fit.probabilities), mean)


def first_ranked(ranking: list[tuple[int, str, float]]) -> list[str]:
    """Le chiavi al posto 1 della classifica predittiva, nel suo ordine: a pari merito si valutano tutte.

    Riga 11: «Se più candidati condividono il minimo esatto, restano primi a pari merito».
    """
    return [key for place, key, _ in ranking if place == 1]


@dataclass(frozen=True)
class TrimmedTotal:
    """Criterio 2: totale netto in pip dei conosciuti dopo aver tolto i migliori, con la sua lettura."""

    known: int  # trade con risultato conosciuto
    excluded: int  # trade migliori tolti dal conteggio
    residual_total: float  # somma dei pip netti dei conosciuti rimasti; 0.0 se non ne resta nessuno
    reading: str


def trimmed_total(net_pips: np.ndarray, share_percent: int = 5) -> TrimmedTotal:
    """Totale dei pip netti conosciuti senza il `share_percent` % dei trade con il risultato più alto.

    I `nan` (risultati sconosciuti) non contano né nel numero né nella somma. Il numero da togliere si arrotonda
    per eccesso in aritmetica intera (riga 229: «Arrotondiamo per eccesso il numero da escludere»):
    `math.ceil(0.05 * 60)` darebbe 4 invece di 3. Lettura «soddisfatto» se il residuo è maggiore di zero,
    «non soddisfatto» se non lo è, «non può sostenere un vantaggio» se non resta nessun trade
    (riga 229: «Se non restano operazioni, il controllo non può sostenere un vantaggio»).
    """
    known = np.sort(net_pips[np.isfinite(net_pips)])
    excluded = (share_percent * len(known) + 99) // 100
    kept = known[: len(known) - excluded]
    residual = float(kept.sum())
    if not len(kept):
        reading = CANNOT_SUPPORT
    elif residual > 0:
        reading = SATISFIED
    else:
        reading = NOT_SATISFIED
    return TrimmedTotal(len(known), excluded, residual, reading)


def known_blocks(
    trades: ExecutedTrades, durations: tuple[int, ...], boundaries: list[int] = ECONOMIC_BOUNDARIES
) -> int:
    """Blocchi del test economico con almeno un trade conosciuto, alla durata più lunga fra quelle in gioco.

    Il test è un solo periodo, con i blocchi parziali (`block_layout(boundaries, weeks)`). Con più durate conta la
    più lunga, che ha meno blocchi: una conclusione richiede tutti gli intervalli
    (riga 210: «Sosteniamo una conclusione solo se entrambi gli intervalli la supportano»).
    """
    entry_ms, _ = known_series(trades)
    return blocks_hit(block_layout(boundaries, max(durations)), entry_ms)


def lower_bound_reading(intervals: tuple[BlockInterval, ...], blocks_with_known: int) -> str:
    """Criterio 1: il limite inferiore al 95% della media in ogni intervallo in gioco (ADR 0019, decisione 9).

    «evidenza insufficiente» se i conosciuti vengono da al più un blocco
    (riga 226: «Se provengono da un unico blocco temporale»); «confronto incompleto» se manca un intervallo
    (limite `nan`); «soddisfatto» se il limite è maggiore di zero in tutti, «non soddisfatto» se in nessuno
    (riga 228: «maggiore di zero»: zero non basta), «dipende dalla durata dei blocchi» se discordano
    (riga 210: «Se la conclusione cambia, segnaliamo che dipende dalla durata dei blocchi»).
    """
    if blocks_with_known <= 1:
        return INSUFFICIENT_EVIDENCE
    if not intervals or any(math.isnan(i.lower) for i in intervals):
        return INCOMPLETE_COMPARISON
    positive = [i.lower > 0 for i in intervals]
    if all(positive):
        return SATISFIED
    if not any(positive):
        return NOT_SATISFIED
    return DEPENDS_ON_DURATION


@dataclass(frozen=True)
class EconomicCriteria:
    """I due criteri economici del lotto fisso di un primo classificato: lettura del limite inferiore e totale."""

    family: str
    lower_bound: str
    trimmed: TrimmedTotal


def economic_criteria(
    families: list[str],
    intervals: dict[str, tuple[BlockInterval, ...]],
    trades: dict[str, ExecutedTrades],
    block_counts: dict[str, int],
) -> list[EconomicCriteria]:
    """I criteri economici di ogni famiglia di `families`, sulla sua serie `"<famiglia> one_lot"`.

    Le chiavi di `intervals`, `trades` e `block_counts` sono i nomi delle serie (`pip_series`); `block_counts` dà
    per serie i blocchi con conosciuti (`known_blocks`). Si riporta anche un esito sfavorevole o inconcludente.
    """
    found = []
    for family in families:
        series = f"{family} one_lot"
        reading = lower_bound_reading(intervals[series], block_counts[series])
        found.append(EconomicCriteria(family, reading, trimmed_total(trades[series].net_pips)))
    return found
