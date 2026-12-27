"""`Pipeline`: ricostruzione dai tick, calcolata solo quando serve."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
from functools import cached_property
from pathlib import Path
from typing import TypeVar

import numpy as np

from forex_prediction import boosting as gradient_boosting
from forex_prediction import mlp as neural
from forex_prediction import version_choice
from forex_prediction.account import (
    INITIAL_BALANCE_EUR,
    AccountTrade,
    VolumeSpec,
    account_decision,
    load_volume_specs,
)
from forex_prediction.blocks import BlockInterval
from forex_prediction.brier import (
    ECONOMIC_BOUNDARIES,
    ECONOMIC_END_MS,
    QUARTER_STARTS_UTC,
    TEST_BOUNDARIES,
    TEST_END_MS,
)
from forex_prediction.candidate_models import QuarterModel
from forex_prediction.candidate_models import candidate_models as build_candidate_models
from forex_prediction.candidates import Candidates, build_candidates
from forex_prediction.candles import build_candles, classify_bars, resolve_ambiguous_closes
from forex_prediction.dataset import Dataset, open_dataset
from forex_prediction.economic_test import economic_inputs, fit_economic_models
from forex_prediction.features import FeatureTable, build_features
from forex_prediction.logistic import validate_logistic
from forex_prediction.outcomes import SignalBarriers, SignalOutcomes, compute_outcomes, signal_barriers
from forex_prediction.parallel import Mapper, training_map
from forex_prediction.paths import CALENDAR_EXCEPTIONS, SESSION_COVERAGE, SESSION_HOLIDAYS, SIGNAL_EXCLUSIONS
from forex_prediction.pip_blocks import PipBlocks, known_series, pip_intervals
from forex_prediction.pip_blocks import pip_blocks as build_pip_blocks
from forex_prediction.predictive_test import ModelSpec, PredictiveFit, PredictiveTest, fit_models, load_model_specs
from forex_prediction.predictive_test import predictive_test as run_predictive_test
from forex_prediction.reconcile.core import DAY, DEV_END_MS, FIRST_SIGNAL_MS, H4, M15
from forex_prediction.reconcile.economic import pip_series
from forex_prediction.reconcile.period_replay import PeriodReplay, period_replay, pipeline_sources
from forex_prediction.reconcile.replay import full_replay
from forex_prediction.reconcile.version import trend_choice_problems
from forex_prediction.replay import ReplaySources, SignalReplay, replay_signal
from forex_prediction.replay_sample import replay_sample as build_replay_sample
from forex_prediction.replay_sample import sample_instants
from forex_prediction.sessions import load_session_closures, load_session_coverage
from forex_prediction.trade import (
    Direction,
    ExpiryMean,
    TradeLife,
    expiry_mean,
    expiry_moves,
    rollover_instants,
    trade_life,
)
from forex_prediction.trading_calendar import load_exceptions, ordinary_sessions, signal_exclusions
from forex_prediction.training_cache import cached
from forex_prediction.validation_simulations import ValidationSimulation, candidate_inputs, simulate_validation
from forex_prediction.version_choice import FAMILIES, PairedScores, TrendChoice
from forex_prediction.walkforward import VERSIONS, training_mask, validation_mask
from forex_prediction.windows import WindowRule, build_window_table

T = TypeVar("T")
# Le proprietà della `Pipeline` che addestrano, una per famiglia di `FAMILY_MODULES`.
TRAINED_PROPERTIES = ("boosting", "mlp", "logistic", "predictive_fits", "economic_fits")


class Pipeline:
    """Ricostruzione dai tick, calcolata solo quando serve (le fasi iniziali non richiedono le successive)."""

    def __init__(
        self,
        dataset_root: Path,
        source_root: Path | None = None,
        cache_root: Path | None = None,
        cache_refresh: bool = False,
        workers: int = 1,
        end_ms: int = DEV_END_MS,
    ):
        """`cache_root`: cartella della cache degli addestramenti; con `None` la `Pipeline` addestra sempre.

        `cache_refresh`: la `Pipeline` addestra senza leggere la cache e scrive il risultato (ADR 0024, decisione 1).

        `workers`: processi per gli addestramenti (ADR 0028, decisione 2).

        `end_ms`: fine del periodo ricostruito, escluso (lo sviluppo, `TEST_END_MS` per il test predittivo,
        `ECONOMIC_END_MS` per il test economico).
        """
        self.dataset_root, self.source_root, self.cache_root = Path(dataset_root), source_root, cache_root
        self.cache_refresh, self.workers = cache_refresh, workers
        self.end_ms = end_ms
        self.mapper: Mapper | None = None  # il gruppo di processi comune, solo durante `train_families`

    @cached_property
    def predictive(self) -> Pipeline:
        """La `Pipeline` del test predittivo: stesso dataset, fine `TEST_END_MS`.

        I suoi modelli li addestra questa `Pipeline`, con la propria cache (ADR 0028, decisione 3).
        """
        return Pipeline(self.dataset_root, self.source_root, end_ms=TEST_END_MS)

    @cached_property
    def economic(self) -> Pipeline:
        """La `Pipeline` del test economico: stesso dataset, fine `ECONOMIC_END_MS`.

        I suoi modelli li addestra questa `Pipeline`, con la propria cache (ADR 0028, decisione 3).
        """
        return Pipeline(self.dataset_root, self.source_root, end_ms=ECONOMIC_END_MS)

    @cached_property
    def dataset(self) -> Dataset:
        return open_dataset(self.dataset_root)

    @cached_property
    def ticks(self):
        return self.dataset.ticks(end_ms=self.end_ms)

    @cached_property
    def broker(self):
        return self.dataset.broker_m15()

    @cached_property
    def c15(self):
        return resolve_ambiguous_closes(self.ticks, build_candles(self.ticks, M15), self.broker)

    @cached_property
    def status(self) -> np.ndarray:
        return classify_bars(self.c15, self.broker)

    @cached_property
    def sessions(self):
        last_day = datetime.fromtimestamp((self.end_ms - 1) / 1000, tz=timezone.utc).date()
        return ordinary_sessions(date(2023, 4, 4), last_day)

    @cached_property
    def exceptions(self):
        return load_exceptions(CALENDAR_EXCEPTIONS)

    def table(self, rule: WindowRule = WindowRule()):
        return build_window_table(self.ticks, self.c15, self.broker, self.sessions, self.exceptions, self.end_ms, rule)

    @cached_property
    def h4(self):
        return build_candles(self.ticks, H4)

    @cached_property
    def d1(self):
        return build_candles(self.ticks, DAY)

    @cached_property
    def closures(self):
        return load_session_closures(SESSION_HOLIDAYS)

    @cached_property
    def coverage(self):
        return load_session_coverage(SESSION_COVERAGE)

    @cached_property
    def excluded_signals(self) -> set[int]:
        return signal_exclusions(SIGNAL_EXCLUSIONS)

    @cached_property
    def cands(self) -> Candidates:
        return build_candidates(
            self.ticks,
            self.c15,
            self.h4,
            self.broker,
            self.sessions,
            self.exceptions,
            self.excluded_signals,
            self.table(),
            FIRST_SIGNAL_MS,
            self.end_ms,
            d1=self.d1,
        )

    @cached_property
    def outcomes(self):
        return compute_outcomes(self.ticks, self.c15, self.cands)

    @cached_property
    def features(self) -> FeatureTable:
        """Feature dei candidati ammessi: stessi istanti e stesso ordine di `outcomes`."""
        return build_features(
            self.cands,
            self.cands.reasons == 0,
            self.c15,
            self.h4,
            self.d1,
            self.sessions,
            self.exceptions,
            self.closures,
            self.coverage,
        )

    def _trained(
        self,
        family: str,
        train: Callable[[FeatureTable, SignalOutcomes, list[int]], T],
        source: Pipeline | None = None,
        boundaries: list[int] = QUARTER_STARTS_UTC,
        parameters: str = "",
    ) -> T:
        """Addestramento di una famiglia, letto da `cache_root` se l'impronta è la stessa.

        Predefinito: il walk-forward sugli inizi di trimestre con i dati di questa `Pipeline`. I due test danno la
        `Pipeline` del loro periodo (`source`), i loro confini e i loro `parameters`.
        """
        source = source or self
        return cached(
            self.cache_root,
            family,
            train,
            source.features,
            source.outcomes,
            boundaries,
            refresh=self.cache_refresh,
            parameters=parameters,
        )

    def _parallel(self, train: Callable[..., T]) -> Callable[..., T]:
        """`train` con i suoi addestramenti distribuiti su `workers` processi; `train` stessa con uno solo."""
        if self.workers == 1:
            return train

        def run(*args) -> T:
            if self.mapper is not None:
                return train(*args, mapper=self.mapper)
            with training_map(self.workers) as mapper:
                return train(*args, mapper=mapper)

        return run

    def train_families(self) -> None:
        """Addestra insieme le famiglie di `FAMILY_MODULES`, con un solo gruppo di `workers` processi (ADR 0028, 2).

        Nessuna dipende da un'altra. Ogni famiglia ha un thread, che prepara i dati e aspetta i suoi processi; i dati
        dello sviluppo servono a tre famiglie e si preparano prima, perché `cached_property` non ha un lucchetto.
        """
        _ = self.features, self.outcomes, self.model_specs
        with training_map(self.workers) as self.mapper, ThreadPoolExecutor(len(TRAINED_PROPERTIES)) as threads:
            for done in [threads.submit(getattr, self, name) for name in TRAINED_PROPERTIES]:
                done.result()
        self.mapper = None

    @cached_property
    def logistic(self):
        """Walk-forward della logistica: per versione ("base", "trend") le run nell'ordine di `C_VALUES`."""
        return self._trained("logistic", validate_logistic)

    @cached_property
    def boosting(self):
        """Walk-forward del boosting.

        Per versione ("base", "trend") le 9 run nell'ordine `DEPTHS` per `N_ESTIMATORS`.
        """
        return self._trained("boosting", self._parallel(gradient_boosting.validate_boosting))

    @cached_property
    def mlp(self):
        """Walk-forward della MLP: run e prolungamenti per versione, combinazioni nell'ordine (neuroni, epoche)."""
        return self._trained("mlp", self._parallel(neural.validate_mlp))

    @cached_property
    def paired_scores(self) -> PairedScores:
        """Brier per segnale delle configurazioni selezionate e del riferimento principale (ADR 0009, decisione 1)."""
        return version_choice.paired_scores(self.outcomes, self.logistic, self.boosting, self.mlp)

    @cached_property
    def trend_choice(self) -> TrendChoice:
        """Durata dei blocchi e versione scelta per famiglia, con la regola adottata (ADR 0009)."""
        return version_choice.trend_choice(self.paired_scores)

    @cached_property
    def trend_problems(self) -> list[str]:
        """Anomalie dei confronti appaiati rispetto alle run da cui nascono."""
        return trend_choice_problems(self.paired_scores, self.logistic, self.boosting, self.mlp)

    @cached_property
    def barriers(self) -> SignalBarriers:
        """Barriere dei candidati ammessi: stessi istanti e stesso ordine di `outcomes`."""
        return signal_barriers(self.c15, self.cands)

    @cached_property
    def searchable_barriers(self) -> SignalBarriers:
        """Le `barriers` con i segnali in ordine crescente, come richiede `barrier_rows` (`np.searchsorted`)."""
        if np.any(np.diff(self.barriers.signal_ms) <= 0):
            raise ValueError("segnali delle barriere non in ordine strettamente crescente")
        return self.barriers

    @cached_property
    def validation_rows(self) -> np.ndarray:
        """Righe di `barriers` e `outcomes` dei segnali di validazione, nell'ordine dei segnali."""
        return np.flatnonzero(validation_mask(self.outcomes, QUARTER_STARTS_UTC[0], QUARTER_STARTS_UTC[-1]))

    @cached_property
    def trade_lives(self) -> dict[Direction, list[TradeLife]]:
        """Vita del trade long e short forzata su ogni segnale di validazione, nell'ordine dei segnali."""
        b, rollovers = self.barriers, rollover_instants(self.sessions)
        lives: dict[Direction, list[TradeLife]] = {d: [] for d in Direction}
        for k in self.validation_rows:
            signal = int(b.signal_ms[k])
            for d in Direction:
                lives[d].append(trade_life(self.ticks, signal, int(b.mid2[k]), float(b.distance_pips[k]), d, rollovers))
        return lives

    @cached_property
    def volume_specs(self) -> list[VolumeSpec]:
        return load_volume_specs()

    @cached_property
    def account_forced(self) -> dict[Direction, tuple[np.ndarray, list[AccountTrade]]]:
        """Decisione del conto (int8, `Decision`) e trade eseguiti per ogni vita di `trade_lives`.

        Saldo sempre `INITIAL_BALANCE_EUR` e nessuna catena di posizioni: ogni segnale si dimensiona da solo accanto
        alla vita a un lotto dello stesso segnale e direzione (ADR 0007, decisione 8).
        """
        b = self.barriers
        forced = {}
        for d, lives in self.trade_lives.items():
            decisions = np.empty(len(lives), dtype=np.int8)
            trades: list[AccountTrade] = []
            for i, (k, life) in enumerate(zip(self.validation_rows, lives)):
                decisions[i], trade = account_decision(
                    self.ticks, life, int(b.mid2[k]), float(b.distance_pips[k]), self.volume_specs, INITIAL_BALANCE_EUR
                )
                if trade is not None:
                    trades.append(trade)
            forced[d] = (decisions, trades)
        return forced

    @cached_property
    def expiry_means(self) -> dict[str, list[ExpiryMean]]:
        """Media dei pip a scadenza per versione ("base", "trend") ai primi quattro confini (ADR 0007, decisione 6)."""
        return expiry_means_at(self, QUARTER_STARTS_UTC[:4])

    @cached_property
    def candidate_models(self) -> dict[str, list[QuarterModel]]:
        """I cinque modelli riprodotti al segnale, con un previsore per trimestre (`candidate_models`)."""
        return build_candidate_models(self.trend_choice, self.logistic, self.boosting, self.mlp)

    @cached_property
    def replay_sources(self) -> ReplaySources:
        """Dati completi e input fissi della riproduzione; per modello la media a scadenza della sua versione."""
        models = self.candidate_models
        means = {key: self.expiry_means[quarters[0].version] for key, quarters in models.items()}
        return pipeline_sources(self, models, means)

    @cached_property
    def replay_sample(self) -> dict[str, np.ndarray]:
        """Istanti del campione della riproduzione al segnale per categoria (D7)."""
        return build_replay_sample(self.cands, self.sessions, self.closures, self.coverage)

    @cached_property
    def replay_pairs(self) -> list[tuple[SignalReplay, SignalReplay]]:
        """Esecuzione completa e riproduzione al segnale di ogni istante di `sample_instants(replay_sample)`."""
        src = self.replay_sources
        return [(full_replay(self, t), replay_signal(src, t)) for t in sample_instants(self.replay_sample).tolist()]

    @cached_property
    def validation_simulations(self) -> dict[str, ValidationSimulation]:
        """Le due simulazioni di ogni candidato di `trend_choice` (chiavi `FAMILIES`), in catena sui quattro trimestri.

        Ogni famiglia usa la run selezionata nella versione del suo candidato, le stesse probabilità dei Brier di
        S17, e la media a scadenza di quella versione; nessun nuovo addestramento (ADR 0012, decisione 1).
        """
        b, rollovers = self.searchable_barriers, rollover_instants(self.sessions)
        sims = {}
        for family in FAMILIES:
            version = self.trend_choice.candidates[family].version
            run = version_choice.selected_run(family, version, self.logistic, self.boosting, self.mlp)
            inputs = candidate_inputs(run, b.signal_ms, self.expiry_means[version])
            sims[family] = simulate_validation(family, self.ticks, b, inputs, rollovers, self.volume_specs)
        return sims

    @cached_property
    def pip_blocks(self) -> PipBlocks:
        """Durata comune dei blocchi e intervalli dei pip netti medi delle sei serie (ADR 0009, decisioni 2–7)."""
        return build_pip_blocks(pip_series(self.validation_simulations))

    @cached_property
    def model_specs(self) -> tuple[ModelSpec, ...]:
        """I modelli del test predittivo di `config/predictive_models.json` (ADR 0016, decisione 3)."""
        return load_model_specs()

    @cached_property
    def predictive_fits(self) -> list[PredictiveFit]:
        """I modelli di `model_specs` addestrati al confine del test predittivo, sui dati della sua `Pipeline`."""
        specs, fit = self.model_specs, self._parallel(fit_models)
        return self._trained(
            "predictive",
            lambda features, outcomes, boundaries: fit(specs, features, outcomes, boundaries),
            self.predictive,
            TEST_BOUNDARIES,
            repr(specs),
        )

    @cached_property
    def predictive_test(self) -> PredictiveTest:
        """Classifica del test predittivo: i modelli di `predictive_fits` sui dati della `Pipeline` del test.

        Gli intervalli usano le durate dei blocchi in gioco in validazione (ADR 0016, decisione 8).
        """
        test, durations = self.predictive, self.trend_choice.duration.durations
        return run_predictive_test(
            test.features, test.outcomes, self.model_specs, durations, trained=self.predictive_fits
        )

    @cached_property
    def economic_fits(self) -> dict[str, PredictiveFit]:
        """I tre candidati al confine del test economico (riga 469: «riaddestriamo una sola volta»)."""
        specs, fit = self.model_specs, self._parallel(fit_economic_models)
        return self._trained(
            "economic",
            lambda features, outcomes, boundaries: fit(specs, features, outcomes, boundaries),
            self.economic,
            ECONOMIC_BOUNDARIES,
            repr(specs),
        )

    @cached_property
    def economic_expiry_means(self) -> dict[str, ExpiryMean]:
        """Media dei pip a scadenza per versione ("base", "trend") a `TEST_END_MS`, sui dati economici (ADR 0007, 6)."""
        return period_expiry_means(self.economic, TEST_END_MS)

    @cached_property
    def predictive_expiry_means(self) -> dict[str, ExpiryMean]:
        """Media dei pip a scadenza per versione a `DEV_END_MS`, sui dati del test predittivo (D4, ADR 0007, 6)."""
        return period_expiry_means(self.predictive, DEV_END_MS)

    @cached_property
    def predictive_replay(self) -> PeriodReplay:
        """Riproduzione al segnale sul test predittivo: i modelli di `predictive_test`, un solo periodo (D2, D6)."""
        return period_replay(self.predictive, self.predictive_test.fits, self.predictive_expiry_means, TEST_BOUNDARIES)

    @cached_property
    def economic_replay(self) -> PeriodReplay:
        """Riproduzione al segnale sul test economico: i tre candidati di `economic_fits`, un solo periodo (D2, D6)."""
        return period_replay(self.economic, self.economic_fits, self.economic_expiry_means, ECONOMIC_BOUNDARIES)

    @cached_property
    def economic_simulations(self) -> dict[str, ValidationSimulation]:
        """Le sei simulazioni del test economico: per famiglia un lotto e conto da 1.000 €, un solo periodo, da zero.

        Posizione libera e saldo iniziale al confine `TEST_END_MS`, senza stato dalla validazione (criterio 2 del
        ticket #13); probabilità del modello del test economico e media a scadenza della versione del suo candidato.
        """
        return self.economic_simulations_with(0.0)

    def economic_simulations_with(self, extra_cost_pips: float) -> dict[str, ValidationSimulation]:
        """Le `economic_simulations` rifatte con `extra_cost_pips` in più per trade completato."""
        test = self.economic
        b, rollovers = test.searchable_barriers, rollover_instants(test.sessions)
        return {
            family: simulate_validation(
                family,
                test.ticks,
                b,
                [economic_inputs(fit, b.signal_ms, self.economic_expiry_means[fit.spec.version])],
                rollovers,
                test.volume_specs,
                extra_cost_pips,
            )
            for family, fit in self.economic_fits.items()
        }

    @cached_property
    def economic_intervals(self) -> dict[str, tuple[BlockInterval, ...]]:
        """Intervalli dei pip netti medi delle sei serie del test economico, alle durate della validazione.

        Nessuna verifica della dipendenza sui dati del test (ADR 0019, decisione 9):
        riga 201: «usando i quattro trimestri di validazione».
        """
        series = pip_series(self.economic_simulations)
        known = {name: known_series(trades) for name, trades in series.items()}
        return pip_intervals(known, ECONOMIC_BOUNDARIES, self.pip_blocks.duration.durations)


def expiry_means_at(p: Pipeline, boundaries: list[int]) -> dict[str, list[ExpiryMean]]:
    """Media dei pip a scadenza per versione ("base", "trend") a ogni confine di `boundaries`, sui dati di `p`.

    Addestramento e media allo stesso confine (ADR 0007, decisione 6); `expiry_moves` si calcola una volta sola.
    """
    o = p.outcomes
    moves = expiry_moves(p.ticks, p.barriers, o)
    return {v: [expiry_mean(moves, o, training_mask(p.features, o, v, b), b) for b in boundaries] for v in VERSIONS}


def period_expiry_means(test: Pipeline, boundary_ms: int) -> dict[str, ExpiryMean]:
    """Media dei pip a scadenza per versione al solo confine `boundary_ms` del periodo di `test` (D4)."""
    return {v: means[0] for v, means in expiry_means_at(test, [boundary_ms]).items()}
