"""Scala di controlli dai tick al Brier dei due riferimenti storici e comando `forex-issue2`.

S0-S9 riproducono l'issue #2 (dai tick al Brier del riferimento principale), S10-S11 l'issue #3
(indicatori dei modelli e riferimento per fascia oraria), S12 l'issue #4 (regressione logistica
multinomiale nel walk-forward), S13 l'issue #5 (gradient boosting ad alberi), S14 l'issue #6 (rete neurale
multistrato, MLP), S15 l'issue #7 (vita del trade a un lotto: media dei pip a scadenza e long e short forzati
su ogni segnale di validazione), S16 l'issue #8 (conto da 1.000 € accanto al lotto fisso sugli stessi long e short
forzati: volumi, motivi, ingressi comuni), S17 l'issue #9 (scelta della versione per famiglia), S18 l'issue #10
(riproduzione al segnale sul campione di validazione), S19-S20 l'issue #11 (sei simulazioni di validazione in catena
sui quattro trimestri e durata dei blocchi dei pip netti), S21-S22 l'issue #12 (segnali e classifica del test
predittivo, riconciliati con lo sviluppo), S23-S26 l'issue #13 (modelli, sei simulazioni, drawdown e criteri
economici del test economico). Le fasi sono cumulative:
la prima che non coincide con i valori attesi contiene la causa dello scostamento. Il comando si ferma
lì e stampa atteso, osservato e un dettaglio per localizzarlo.
"""

from __future__ import annotations

from forex_prediction.paths import DATASET_DIR
from forex_prediction.reconcile.cli import build_parser, default_stages, main
from forex_prediction.reconcile.core import (
    Stage,
    describe_differences,
    fmt,
    per_quarter,
    run_stages,
)
from forex_prediction.reconcile.data import contiguous_runs, first_unordered
from forex_prediction.reconcile.models import boosting_problems, mlp_problems
from forex_prediction.reconcile.pipeline import Pipeline
from forex_prediction.reconcile.predictive import dev_slice_problems
from forex_prediction.reconcile.references import band_reference_problems
from forex_prediction.reconcile.trading import account_counts, account_problems, trade_problems
from forex_prediction.reconcile.version import trend_choice_problems, trend_variants

__all__ = [
    "DATASET_DIR",
    "Pipeline",
    "Stage",
    "account_counts",
    "account_problems",
    "band_reference_problems",
    "boosting_problems",
    "build_parser",
    "contiguous_runs",
    "default_stages",
    "describe_differences",
    "dev_slice_problems",
    "first_unordered",
    "fmt",
    "main",
    "mlp_problems",
    "per_quarter",
    "run_stages",
    "trade_problems",
    "trend_choice_problems",
    "trend_variants",
]
