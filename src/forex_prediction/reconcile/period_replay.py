"""Riproduzione al segnale sui periodi di test (issue #44): riferimento completo, sorgenti e coppie del campione.

Il periodo è una `Pipeline` del test (predittivo o economico) con un solo modello per chiave, addestrato al primo
confine (`PredictiveFit`). Il riferimento completo (`period_full_replay`) prende motivi, barriere, soglie e feature
dalla `Pipeline` del periodo e le probabilità da `fit.probabilities`, le stesse dei Brier e delle simulazioni; la
riproduzione (`replay_signal`) ricalcola tutto dallo storico al segnale con `fit.model` (D5, D6).
"""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, Callable, NamedTuple

import numpy as np

from forex_prediction.candidate_models import QuarterModel
from forex_prediction.candidates import Reason, bars_ending_in_gap, closing_candle_index
from forex_prediction.predictive_test import PredictiveFit
from forex_prediction.reconcile.core import Stage, failed_stage, fmt
from forex_prediction.reconcile.replay import ReferenceModel, compare_replay, grid_position, reference_replay
from forex_prediction.replay import (
    ReplaySources,
    SignalReplay,
    decide_at,
    excluded_decision,
    history_before,
    replay_signal,
)
from forex_prediction.replay_sample import replay_sample, sample_instants
from forex_prediction.trade import Direction, ExpiryMean, TradeLife, rollover_instants, trade_life
from forex_prediction.walkforward import usable_rows

if TYPE_CHECKING:
    from forex_prediction.reconcile.pipeline import Pipeline


GAP_SECTION = "Esclusioni per lacuna ammesse dallo storico al segnale"


class GapScan(NamedTuple):
    """Scansione delle esclusioni per lacuna del periodo: istanti esaminati e istanti ammessi, in ordine crescente."""

    scanned: int
    admitted: list[int]


class PeriodReplay(NamedTuple):
    """Campione per categoria del periodo, coppie (completa, riproduzione) dei suoi istanti e scansione delle
    esclusioni per lacuna."""

    sample: dict[str, np.ndarray]
    pairs: list[tuple[SignalReplay, SignalReplay]]
    gaps: GapScan


def period_full_replay(
    test: Pipeline, fits: dict[str, PredictiveFit], means: dict[str, ExpiryMean], signal_ms: int
) -> SignalReplay:
    """Esecuzione completa del segnale `signal_ms` del periodo nella forma della riproduzione al segnale (D5).

    Fuori griglia ed esclusi come in `full_replay`. Per ogni fit le probabilità di `fit.probabilities` al
    segnale e la media `means[versione]`; la vita a un lotto con `trade_life` sui tick completi del periodo.
    `ValueError` se un fit di versione base, o di versione trend con il trend al segnale, non ha il segnale
    (ADR 0019, decisione 3); un fit trend senza il trend al segnale non ha voce.
    """
    t = int(signal_ms)
    k, reasons = grid_position(test.cands, t)
    if reasons:
        return SignalReplay(excluded_decision(t, reasons), {})
    b = test.barriers
    row = int(np.searchsorted(b.signal_ms, t))
    models: dict[str, ReferenceModel] = {}
    for key, fit in fits.items():
        version = fit.spec.version
        if not np.any(fit.signal_ms == t):
            if usable_rows(test.features, version)[row]:
                raise ValueError(f"{fmt(t)}: {key} senza previsione per un segnale ammesso")
            continue
        models[key] = ReferenceModel(version, fit.signal_ms, fit.probabilities, means[version])
    mid2, distance = int(b.mid2[row]), float(b.distance_pips[row])
    rollovers = rollover_instants(test.sessions)

    @cache
    def life(direction: Direction) -> TradeLife:
        return trade_life(test.ticks, t, mid2, distance, direction, rollovers)

    return reference_replay(test, row, k, models, life)


def pipeline_sources(
    p: Pipeline, models: dict[str, list[QuarterModel]], expiry_means: dict[str, list[ExpiryMean]]
) -> ReplaySources:
    """Sorgenti della riproduzione sui dati della `Pipeline` `p`, fino alla sua fine `p.end_ms`.

    Per chiave i previsori `models` e le medie a scadenza `expiry_means`, uno per periodo: quattro trimestri in
    validazione (S18), uno sul periodo di test (S27, S28).
    """
    return ReplaySources(
        ticks=p.ticks,
        broker=p.broker,
        sessions=p.sessions,
        exceptions=p.exceptions,
        excluded_signals=p.excluded_signals,
        closures=p.closures,
        coverage=p.coverage,
        specs=p.volume_specs,
        rollovers_ms=rollover_instants(p.sessions),
        models=models,
        expiry_means=expiry_means,
        end_ms=p.end_ms,
    )


def period_sources(test: Pipeline, fits: dict[str, PredictiveFit], means: dict[str, ExpiryMean]) -> ReplaySources:
    """Sorgenti della riproduzione sul periodo: un modello per chiave (`fit.model`) e la media della sua versione."""
    return pipeline_sources(
        test,
        {key: [fit.model] for key, fit in fits.items()},
        {key: [means[fit.spec.version]] for key, fit in fits.items()},
    )


def gap_scan(test: Pipeline, src: ReplaySources, start_ms: int, end_ms: int) -> GapScan:
    """Esclusioni per lacuna del periodo `[start_ms, end_ms)` che lo storico al segnale ammetterebbe (D7).

    Esamina tutti i candidati del periodo, non solo il campione, con il bit `PRICES_M15` la cui candela M15 che
    chiude al segnale finisce in una lacuna (`bars_ending_in_gap` sui tick completi). Per ciascuno decide dal
    solo storico al segnale e tiene quelli senza motivi di esclusione: un candidato escluso anche per
    calendario o H4 non compare, perché la riproduzione non lo ammette.
    """
    cands = test.cands
    in_period = (cands.signal_ms >= start_ms) & (cands.signal_ms < end_ms)
    sig = cands.signal_ms[in_period & ((cands.reasons & int(Reason.PRICES_M15)) != 0)]
    in_gap = bars_ending_in_gap(test.ticks, test.c15)[closing_candle_index(test.c15, sig)]
    scanned = sig[in_gap].tolist()
    admitted = [t for t in scanned if decide_at(src, *history_before(src.ticks, src.broker, t), t).reasons == 0]
    return GapScan(len(scanned), admitted)


def period_replay(
    test: Pipeline, fits: dict[str, PredictiveFit], means: dict[str, ExpiryMean], boundaries: list[int]
) -> PeriodReplay:
    """Campione del periodo fra i due confini (`replay_sample`, un solo «trimestre»), coppie dei suoi istanti (D6)
    e scansione delle esclusioni per lacuna (D7)."""
    sample = replay_sample(test.cands, test.sessions, test.closures, test.coverage, boundaries)
    src = period_sources(test, fits, means)
    pairs = [
        (period_full_replay(test, fits, means, t), replay_signal(src, t)) for t in sample_instants(sample).tolist()
    ]
    return PeriodReplay(sample, pairs, gap_scan(test, src, *boundaries))


def period_stage(p: Pipeline, expected: dict, stage_id: str, title: str, key: str, replay_property: str) -> Stage:
    """Fase di riproduzione sul periodo `replay_property` della `Pipeline`, con i valori attesi della chiave `key`.

    Le discrepanze osservate devono coincidere con `accepted`, le esclusioni per lacuna ammesse dallo storico al
    segnale con `gap_admitted` e i conteggi, compresi i candidati esaminati (`gap_scanned`), con `counts` (D8).
    Senza la chiave (prima esecuzione) la fase fallisce ma mostra la tabella e le esclusioni osservate.
    """
    name = f"Riproduzione al segnale sul test {title}"
    exp_text = (
        f"discrepanze uguali all'elenco `{key}.accepted`, esclusioni per lacuna uguali a `{key}.gap_admitted`, "
        "conteggi attesi"
    )
    try:
        replay: PeriodReplay = getattr(p, replay_property)
    except (RuntimeError, ValueError) as err:  # ValueError: fit senza previsione per un segnale ammesso
        return failed_stage(stage_id, name, exp_text, err)
    rp = expected.get(key, {})
    cmp = compare_replay(replay.sample, replay.pairs, rp, {"gap_scanned": replay.gaps.scanned})
    observed_gaps = [fmt(t) for t in replay.gaps.admitted]
    listed_gaps = sorted(rp.get("gap_admitted", []))
    new_gaps = [t for t in observed_gaps if t not in listed_gaps]
    gone_gaps = [t for t in listed_gaps if t not in observed_gaps]
    report = [
        *cmp.report,
        "",
        f"### {GAP_SECTION}",
        "",
        f"Candidati con la candela M15 del segnale in una lacuna esaminati: {replay.gaps.scanned}.",
        *(f"- {t}" for t in observed_gaps),
        *([] if observed_gaps else ["Nessuna esclusione per lacuna ammessa dallo storico al segnale."]),
    ]

    def detail() -> str:
        lines = cmp.detail_lines()
        lines += [f"esclusione per lacuna nuova: {t}" for t in new_gaps]
        lines += [f"esclusione per lacuna ammessa assente: {t}" for t in gone_gaps]
        if key not in expected:
            lines.append(f"valori attesi della riproduzione al segnale sul test {title} assenti (chiave `{key}`)")
        return "\n".join(lines + ["", *report])

    return Stage(
        stage_id,
        name,
        f"{exp_text}: {len(cmp.accepted)} accettate, {len(listed_gaps)} per lacuna, istanti {cmp.instants_expected}",
        f"{len(cmp.observed)} discrepanze ({len(cmp.new)} nuove, {len(cmp.gone)} accettate assenti), "
        f"{len(observed_gaps)} esclusioni per lacuna ({len(new_gaps)} nuove, {len(gone_gaps)} assenti), "
        f"{cmp.counts['instants']} istanti, scarto massimo {cmp.gap:.3g}",
        cmp.ok and not new_gaps and not gone_gaps,
        detail,
        report=f"## {name}\n\n" + "\n".join(report),
    )


def period_replay_stages(p: Pipeline, expected: dict) -> list[Callable[[], Stage]]:
    """Fasi S27 (test predittivo) e S28 (test economico) della riproduzione al segnale (D8)."""

    def s27() -> Stage:
        return period_stage(p, expected, "S27", "predittivo", "replay_predictive", "predictive_replay")

    def s28() -> Stage:
        return period_stage(p, expected, "S28", "economico", "replay_economic", "economic_replay")

    return [s27, s28]
