"""Perché gli intervalli di validazione della sezione 3.5 del piano di ricerca differiscono da quelli del resoconto.

Ricalcola i sei intervalli esplorativi di validazione, a blocchi di una settimana, in tre modi: senza strati, come nel
resoconto; con gli strati per trimestre di `block_interval`; con gli stessi strati ma estraendo prima tutte le
ripetizioni di un trimestre e poi quelle del successivo.
Legge l'archivio delle combinazioni, stampa solo aggregati e non scrive file.

Uso: `uv run python docs/superpowers/plans/2026-12-23-issue-59-60-intervalli.py`
"""

import numpy as np

from forex_prediction.analysis_archive import VALIDATION, revision
from forex_prediction.blocks import (
    N_RESAMPLES,
    SEED,
    BlockLayout,
    assign_blocks,
    block_interval,
    block_layout,
    block_sums,
)
from forex_prediction.brier import QUARTER_STARTS_UTC
from forex_prediction.input_study import STUDY, StudyKey, read_study, study_scores

PAIRS = {  # (insieme ridotto, famiglia): intervallo esplorativo
    ("sessions and distance", "logistic"): (0.00603, 0.01862),
    ("sessions and distance", "boosting"): (0.00242, 0.01212),
    ("sessions and distance", "mlp"): (0.00615, 0.01587),
    ("without distance", "logistic"): (0.00167, 0.01637),
    ("without distance", "boosting"): (-0.00352, 0.00512),
    ("without distance", "mlp"): (-0.00443, 0.01526),
}


def quarter_by_quarter(values: np.ndarray, blocks: np.ndarray, layout: BlockLayout) -> tuple[float, float]:
    """Limiti al 95% con gli strati, un trimestre alla volta dallo stesso generatore."""
    rng = np.random.default_rng(SEED)
    sums, sizes = block_sums(values, blocks, len(layout.start_ms))
    offsets = np.cumsum([0, *layout.counts[:-1]])
    drawn = np.hstack([o + rng.integers(0, n, size=(N_RESAMPLES, n)) for o, n in zip(offsets, layout.counts)])
    lower, upper = np.percentile(sums[drawn].sum(axis=1) / sizes[drawn].sum(axis=1), [2.5, 97.5])
    return round(float(lower), 5), round(float(upper), 5)


def main() -> None:
    print("commit", revision())
    _, _, columns = read_study(STUDY)
    layout = block_layout(QUARTER_STARTS_UTC, 1)
    for (reduced, family), earlier in PAIRS.items():
        keys = {name: StudyKey(family, name, 42) for name in (reduced, "all inputs")}
        scores = study_scores(columns, VALIDATION, QUARTER_STARTS_UTC, keys)
        values = scores.errors[reduced] - scores.errors["all inputs"]
        blocks = assign_blocks(layout, scores.signal_ms)
        found = {s: block_interval(values, blocks, layout, stratified=s) for s in (True, False)}
        limits = {s: (round(i.lower, 5), round(i.upper, 5)) for s, i in found.items()}
        limits["trimestre per trimestre"] = quarter_by_quarter(values, blocks, layout)
        print(f"{family}, {reduced}: prima {earlier}; con strati {limits[True]}; senza {limits[False]}")
        print("  identico estraendo un trimestre alla volta:", limits["trimestre per trimestre"] == earlier)


if __name__ == "__main__":
    main()
