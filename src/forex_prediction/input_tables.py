"""Confronti e tabelle su insiemi di feature, semi e griglie (issue #59 e #60).

Una differenza è l'insieme ridotto meno quello completo: positiva vuol dire che togliere le feature peggiora il Brier.
I contributi di feature diverse non si sommano, perché le feature portano in parte la stessa informazione. Per la MLP
ogni seme si confronta con la rete completa dello stesso seme. Le tabelle sono in inglese, come il resoconto.
"""

from dataclasses import dataclass

import numpy as np

from forex_prediction.boosting import DEPTHS, N_ESTIMATORS
from forex_prediction.calibration_tables import restricted, utc_day
from forex_prediction.logistic import C_VALUES
from forex_prediction.mlp import FIRST_EPOCHS, HIDDEN_SIZES
from forex_prediction.predictive_comparisons import AlignedScores
from forex_prediction.walkforward import markdown_table

# Le griglie di partenza di ogni parametro, nell'ordine delle famiglie. Quella delle epoche si poteva allungare.
GRIDS: dict[str, dict[str, tuple[float, ...]]] = {
    "logistic": {"c": C_VALUES},
    "boosting": {"depth": DEPTHS, "n_estimators": N_ESTIMATORS},
    "mlp": {"hidden": HIDDEN_SIZES, "epochs": FIRST_EPOCHS},
}


@dataclass(frozen=True)
class SeedSummary:
    """Aumenti del Brier di un insieme ridotto, uno per seme."""

    mean: float
    spread: float  # deviazione standard campionaria
    lowest: float
    highest: float
    worse: int  # semi con aumento strettamente positivo


def spans(period: str, scores: AlignedScores) -> dict[str, AlignedScores]:
    """Il periodo intero e, se ha più confini di addestramento, ogni trimestre da solo."""
    found = {period: scores}
    if len(scores.boundaries) > 2:
        for start, end in zip(scores.boundaries[:-1], scores.boundaries[1:]):
            found[f"quarter from {utc_day(start)}"] = restricted(scores, start, end)
    return found


def boundary_samples(networks: dict[str, dict[int, AlignedScores]]) -> dict[str, dict[int, AlignedScores]]:
    """I campioni con un solo confine di addestramento, per seme: i trimestri al posto del periodo che li unisce."""
    found: dict[str, dict[int, AlignedScores]] = {}
    for period, by_seed in networks.items():
        for seed, scores in by_seed.items():
            for name, part in spans(period, scores).items():
                if len(part.boundaries) == 2:
                    found.setdefault(name, {})[seed] = part
    return found


def below_reference(families: dict[str, AlignedScores], reference: float) -> list[str]:
    """Le combinazioni «famiglia with insieme» con Brier medio strettamente sotto `reference`."""
    return [
        f"{family} with {name}"
        for family, scores in families.items()
        for name, errors in scores.errors.items()
        if errors.mean() < reference
    ]


def score_grid(columns: dict[str | int, AlignedScores]) -> str:
    """Brier medio: una riga per insieme di feature, una colonna per famiglia o per seme."""
    names = next(iter(columns.values())).errors
    rows = [[name, *(f"{scores.errors[name].mean():.5f}" for scores in columns.values())] for name in names]
    return "\n".join(markdown_table(["Inputs", *map(str, columns)], rows))


def seed_increases(by_seed: dict[int, AlignedScores], reduced: str, full: str) -> np.ndarray:
    """`reduced` meno `full` per ogni seme, nell'ordine di `by_seed`; le due reti hanno lo stesso seme."""
    return np.array([(scores.errors[reduced] - scores.errors[full]).mean() for scores in by_seed.values()])


def seed_summary(increases: np.ndarray) -> SeedSummary:
    """Media, dispersione, estremi e semi che peggiorano; un aumento nullo non è un peggioramento."""
    return SeedSummary(
        float(increases.mean()),
        float(increases.std(ddof=1)),
        float(increases.min()),
        float(increases.max()),
        int((increases > 0).sum()),
    )


def seed_table(by_seed: dict[int, AlignedScores], pairs: list[tuple[str, str]]) -> str:
    """Una riga per coppia (ridotto, completo): la differenza di ogni seme e il suo riassunto."""
    rows = []
    for reduced, full in pairs:
        increases = seed_increases(by_seed, reduced, full)
        s = seed_summary(increases)
        rows.append(
            [
                f"{reduced} minus {full}",
                *(f"{value:+.5f}" for value in (*increases, s.mean)),
                f"{s.spread:.5f}",
                f"{s.lowest:+.5f}",
                f"{s.highest:+.5f}",
                f"{s.worse} of {len(increases)}",
            ]
        )
    header = ["Difference", *(f"Seed {seed}" for seed in by_seed), "Mean", "SD", "Min", "Max", "Positive seeds"]
    return "\n".join(markdown_table(header, rows))


def case_table(groups: dict[str, list[dict[int, AlignedScores]]], pairs: list[tuple[str, str]]) -> str:
    """Per coppia e gruppo di campioni, quanti casi seme-campione hanno una differenza strettamente positiva."""
    rows = []
    for reduced, full in pairs:
        cells = []
        for samples in groups.values():
            increases = np.concatenate([seed_increases(by_seed, reduced, full) for by_seed in samples])
            cells.append(f"{int((increases > 0).sum())} of {len(increases)}")
        rows.append([f"{reduced} minus {full}", *cells])
    return "\n".join(markdown_table(["Difference", *groups], rows))


def grid_position(value: float, grid: tuple[float, ...]) -> str:
    """Dove sta il valore scelto nella griglia crescente; `ValueError` se non è uno dei suoi valori."""
    if value not in grid:
        raise ValueError(f"{value} is not in the grid {grid}")
    return {grid[0]: "lower boundary", grid[-1]: "upper boundary"}.get(value, "interior")


def grid_table(parameters: dict[str, dict[str, int | float]]) -> str:
    """Una riga per parametro scelto: griglia di partenza e posizione."""
    rows = [
        [family, name, str(chosen[name]), ", ".join(map(str, grid)), grid_position(chosen[name], grid)]
        for family, chosen in parameters.items()
        for name, grid in GRIDS[family].items()
    ]
    return "\n".join(markdown_table(["Model", "Parameter", "Selected", "Starting grid", "Position"], rows))
