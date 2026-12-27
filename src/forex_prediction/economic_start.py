"""Avvio comune degli script che rileggono il test economico: impronte, `Pipeline` e fasi S23-S26.

Che cosa fare se una fase non è verde lo decide lo script: qui non si stampa e non si scrive.
"""

import json
from typing import NamedTuple

from forex_prediction.analysis_archive import archive_metadata
from forex_prediction.parallel import training_workers
from forex_prediction.paths import DATASET_DIR, EXPECTED_ISSUE2
from forex_prediction.reconcile import Pipeline
from forex_prediction.reconcile.core import Stage, run_stages
from forex_prediction.reconcile.economic_test import economic_test_stages
from forex_prediction.training_cache import default_cache_root


class EconomicStart(NamedTuple):
    """La `Pipeline` aperta e l'esito delle fasi che ne controllano il test economico."""

    metadata: dict[str, str]
    pipeline: Pipeline
    stages: list[Stage]  # quelle eseguite: ci si ferma alla prima che fallisce
    failed: list[str]  # «id: osservato» delle fasi non verdi


def start_economic_analysis() -> EconomicStart:
    """Apre la `Pipeline` con la cache degli addestramenti ed esegue S23-S26."""
    metadata = archive_metadata()  # prima di leggere i dati: descrive il codice che gira
    expected = json.loads(EXPECTED_ISSUE2.read_text(encoding="utf-8"))
    p = Pipeline(DATASET_DIR, cache_root=default_cache_root(), workers=training_workers())
    stages = run_stages(economic_test_stages(p, expected))
    return EconomicStart(metadata, p, stages, [f"{s.id}: {s.observed}" for s in stages if not s.ok])
