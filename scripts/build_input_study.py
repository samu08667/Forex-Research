"""Addestra le combinazioni di feature e i semi delle issue #59 e #60 e scrive l'archivio privato `STUDY`.

Le 61 chiavi di `forex_prediction.input_study.study_keys` si addestrano sui quattro trimestri di validazione, sul test
predittivo e sul periodo economico, con gli iperparametri della versione base selezionata. Scrive
`artifacts/issue59/input_study.parquet`, fuori da git; stampa revisione, addestramenti e durata. I controlli contro i
valori registrati li fa `scripts/input_study.py`, che legge l'archivio.

Uso: `uv run python scripts/build_input_study.py`
"""

import sys
import time

from forex_prediction.analysis_archive import ECONOMIC, PREDICTIVE, VALIDATION
from forex_prediction.calibration_tables import PERIOD_BOUNDARIES
from forex_prediction.input_study import STUDY, study_columns, study_keys, study_metadata, write_study
from forex_prediction.parallel import training_map, training_workers
from forex_prediction.paths import DATASET_DIR, PROJECT_ROOT
from forex_prediction.reconcile import Pipeline
from forex_prediction.training_cache import default_cache_root
from forex_prediction.version_choice import FAMILIES, selected_run


def main() -> int:
    if not (DATASET_DIR / "manifest.json").is_file():
        print(f"dataset assente in {DATASET_DIR}: i dati sono privati e non inclusi in questa copia", file=sys.stderr)
        return 1
    started = time.perf_counter()
    metadata = study_metadata()
    workers = training_workers()
    p = Pipeline(DATASET_DIR, cache_root=default_cache_root(), workers=workers)
    parameters = {f: selected_run(f, "base", p.logistic, p.boosting, p.mlp).parameters for f in FAMILIES}
    samples = {
        period: (source.features, source.outcomes)
        for period, source in ((VALIDATION, p), (PREDICTIVE, p.predictive), (ECONOMIC, p.economic))
    }
    keys = study_keys()
    with training_map(workers) as mapper:
        columns = study_columns(samples, PERIOD_BOUNDARIES, parameters, keys, mapper)
    write_study(STUDY, columns, parameters, metadata)
    boundaries = sum(len(bounds) - 1 for bounds in PERIOD_BOUNDARIES.values())
    print(f"scritto {STUDY.relative_to(PROJECT_ROOT)}: {len(columns['signal_ms'])} segnali, {len(keys)} serie")
    print(f"{len(keys) * boundaries} addestramenti con {workers} processi in {time.perf_counter() - started:.0f} s")
    print(f"iperparametri {parameters}; commit {metadata['commit']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
