"""Decisioni d'ingresso e concentrazione dei trade delle sei simulazioni (issue #63): scrive i soli aggregati.

Apre la `Pipeline` con la cache degli addestramenti ed esegue S19 (validazione) e S23-S26 (test economico). Esce con 1
senza scrivere se una fase non è verde, se previsioni e simulazioni non hanno gli stessi segnali e gli stessi valori
attesi, o se una divisione non ridà i totali della sua serie. Altrimenti scrive `artifacts/issue63/results.md`, fuori
da git. Nessun modello nuovo e nessuna simulazione nuova.

Uso: `uv run python scripts/trade_concentration.py`
"""

import json
import sys
import time

import numpy as np

from forex_prediction.account import Decision
from forex_prediction.analysis_archive import ECONOMIC, VALIDATION, Columns, archive_metadata, build_tables
from forex_prediction.brier import ECONOMIC_BOUNDARIES, QUARTER_STARTS_UTC
from forex_prediction.calibration_tables import titled, utc_day, utc_end
from forex_prediction.entry_decisions import (
    EntryFactors,
    SwapEffects,
    cost_split,
    margin_skips,
    risk_gaps,
    signal_path,
    swap_effects,
    value_distribution,
    weighted_effects,
)
from forex_prediction.parallel import training_workers
from forex_prediction.paths import DATASET_DIR, EXPECTED_ISSUE2, PROJECT_ROOT
from forex_prediction.reconcile import Pipeline
from forex_prediction.reconcile.core import run_stages
from forex_prediction.reconcile.economic import economic_stages
from forex_prediction.reconcile.economic_test import drawdown_values, economic_curves, economic_test_stages
from forex_prediction.trade import ExpiryMean, signal_choices
from forex_prediction.trade_concentration import (
    SplitGroup,
    distance_units,
    exclusions,
    rows_where,
    selection_quality,
    split_by_checked_hour,
    split_by_hour,
    split_by_month,
    split_by_side,
    split_by_week,
    split_problems,
)
from forex_prediction.trade_concentration_tables import (
    cost_table,
    distance_table,
    distribution_table,
    drawdown_table,
    exclusion_table,
    factor_table,
    margin_table,
    path_table,
    period_swap_table,
    quality_table,
    risk_table,
    split_table,
    swap_table,
)
from forex_prediction.training_cache import default_cache_root
from forex_prediction.validation_simulations import barrier_rows
from forex_prediction.version_choice import FAMILIES

OUTPUT = PROJECT_ROOT / "artifacts" / "issue63"
SIMULATIONS = ("one_lot", "account")
FORWARD, BACKWARD = "validation to economic", "economic to validation"
WEEK_MS = 7 * 86_400_000


def expiry_means(p: Pipeline) -> dict[tuple[str, str, int], ExpiryMean]:
    """La media a scadenza di ogni periodo, famiglia e confine di addestramento."""
    return {
        (period, family, sim.expiry_mean.boundary_ms): sim.expiry_mean
        for period, sims in ((VALIDATION, p.validation_simulations), (ECONOMIC, p.economic_simulations))
        for family, found in sims.items()
        for sim in found.one_lot
    }


def probabilities(forecasts: Columns) -> np.ndarray:
    """Le tre probabilità, nell'ordine di `Outcome`."""
    return np.column_stack([forecasts["p_upper"], forecasts["p_lower"], forecasts["p_expiry"]])


def admitted_values(forecasts: Columns, source: Pipeline, means: dict[int, ExpiryMean]) -> tuple[np.ndarray, ...]:
    """Valori attesi netti di long e short su tutti gli ammessi di una famiglia, senza simulare le posizioni."""
    found = np.full((2, len(forecasts["signal_ms"])), np.nan)
    rows, _ = barrier_rows(source.searchable_barriers.signal_ms, forecasts["signal_ms"])
    for boundary, mean in means.items():
        own = forecasts["boundary_ms"] == boundary
        found[:, own] = signal_choices(source.searchable_barriers.take(rows[own]), probabilities(forecasts)[own], mean)[
            1:
        ]
    return tuple(found)


def same_values(columns: Columns, values: tuple[np.ndarray, ...]) -> bool:
    """Vero se a posizione libera i valori attesi ricalcolati sono, bit per bit, quelli della decisione."""
    flat = columns["decision"] != Decision.POSITION_OPEN
    return all(np.array_equal(v[flat], columns[side][flat]) for v, side in zip(values, ("ev_long", "ev_short")))


def entry_factors(forecasts: Columns, columns: Columns, mean: ExpiryMean) -> EntryFactors:
    """Gli ingressi della regola su tutti i segnali di un solo confine; le due tabelle hanno gli stessi segnali."""
    return EntryFactors(
        forecasts["p_upper"] - forecasts["p_lower"],
        forecasts["p_expiry"],
        columns["distance_pips"],
        columns["cost_pips"],
        mean.mean_pips,
    )


def period_swaps(quarters: dict[str, EntryFactors], economic: EntryFactors) -> dict[tuple[str, str], SwapEffects]:
    """La scomposizione di ogni trimestre contro il test economico nei due versi, e di ogni periodo con sé stesso.

    Con sé stesso ogni effetto e il residuo vengono dalla sola interpolazione dei quantili.
    """
    found = {(FORWARD, name): swap_effects(quarter, economic) for name, quarter in quarters.items()}
    found |= {(BACKWARD, name): swap_effects(economic, quarter) for name, quarter in quarters.items()}
    return found | {("with itself", name): swap_effects(x, x) for name, x in {**quarters, ECONOMIC: economic}.items()}


def family_swaps(
    quarters: dict[str, EntryFactors], swaps: dict[tuple[str, str], SwapEffects]
) -> dict[str, SwapEffects]:
    """La media dei trimestri nei due versi, pesata con i segnali di ciascuno."""
    signals = [len(quarter.cost_pips) for quarter in quarters.values()]
    return {
        direction: weighted_effects([swaps[direction, name] for name in quarters], signals)
        for direction in (FORWARD, BACKWARD)
    }


def splits(columns: Columns, boundaries: list[int], uncovered: list | None) -> dict[str, list[SplitGroup]]:
    return {
        "month": split_by_month(columns, boundaries, uncovered),
        "week": split_by_week(columns, boundaries, uncovered),
        "entry hour (UTC)": split_by_hour(columns, uncovered),
        "side": split_by_side(columns, uncovered),
        "16 UTC and side": split_by_checked_hour(columns, uncovered),
    }


def analyse(p: Pipeline) -> tuple[list[str], list[str]]:
    """Problemi trovati e righe delle tabelle, dalle due tabelle dell'archivio costruite in memoria."""
    forecasts, trades = build_tables(p)
    sources = {VALIDATION: (p, QUARTER_STARTS_UTC), ECONOMIC: (p.economic, ECONOMIC_BOUNDARIES)}
    means = expiry_means(p)
    curves = economic_curves(p.economic.ticks, p.economic_simulations, ECONOMIC_BOUNDARIES)
    weeks = {period: (bounds[-1] - bounds[0]) / WEEK_MS for period, (_, bounds) in sources.items()}
    problems: list[str] = []
    paths, quarter_paths, costs, flat, gaps, margin = {}, {}, {}, {}, {}, {}
    values, units, quality, removed, factors, skips, tables = {}, {}, {}, {}, {}, {}, []
    for period, (source, boundaries) in sources.items():
        for family in FAMILIES:
            own = rows_where(forecasts, period=period, forecast=family)
            series = {name: rows_where(trades, period=period, family=family, simulation=name) for name in SIMULATIONS}
            if any(not np.array_equal(own["signal_ms"], columns["signal_ms"]) for columns in series.values()):
                problems.append(f"{period} {family}: previsioni e simulazioni hanno segnali diversi")
                continue
            family_means = {b: mean for (at, name, b), mean in means.items() if (at, name) == (period, family)}
            every = admitted_values(own, source, family_means)
            values[period, f"{family}, all admitted"] = value_distribution(*every)
            for simulation, columns in series.items():
                key = (period, f"{family} {simulation}")
                if not same_values(columns, every):
                    problems.append(f"{' '.join(key)}: valori attesi ricalcolati diversi da quelli della simulazione")
                    continue
                paths[key] = signal_path(columns)
                rows, _ = barrier_rows(source.searchable_barriers.signal_ms, columns["signal_ms"])
                costs[key], flat[key] = cost_split(columns, source.searchable_barriers.mid2[rows]), paths[key].flat
                values[key] = value_distribution(columns["ev_long"], columns["ev_short"])
                entered = columns["decision"] == Decision.ENTERED
                units[key] = distance_units(columns["net_pips"][entered], columns["distance_pips"][entered])
                uncovered = curves[key[1]].uncovered if period == ECONOMIC else None
                for name, groups in splits(columns, boundaries, uncovered).items():
                    problems += [f"{' '.join(key)} by {name}: {text}" for text in split_problems(groups, columns)]
                    tables += titled(f"{period.capitalize()}, {key[1]}, by {name}", split_table(groups))
                if period == ECONOMIC:
                    removed[key[1]] = exclusions(columns, boundaries)
                if simulation == "account":
                    gaps[period, family] = risk_gaps(columns, source.searchable_barriers, source.ticks, p.volume_specs)
                    margin[period, family] = paths[key].decisions[Decision.MARGIN_INSUFFICIENT]
                    continue
                quality[period, family] = selection_quality(columns, probabilities(own), own["outcome"])
                for boundary, mean in family_means.items():
                    at = (rows_where(table, boundary_ms=boundary) for table in (own, columns))
                    factors[period, family, boundary] = entry_factors(*at, mean)
            for boundary in boundaries[:-1] if period == VALIDATION else ():
                quarter = f"validation from {utc_day(boundary)}"
                end = boundaries[boundaries.index(boundary) + 1]
                weeks[quarter] = (end - boundary) / WEEK_MS
                parts = {name: rows_where(columns, boundary_ms=boundary) for name, columns in series.items()}
                for simulation, part in parts.items():
                    quarter_paths[quarter, f"{family} {simulation}"] = signal_path(part)
                skips[quarter, family] = margin_skips(parts["account"], parts["one_lot"])
    if problems:
        return problems, []
    names = [name for period, name in paths if period == ECONOMIC]
    changes = {name: (paths[VALIDATION, name], paths[ECONOMIC, name]) for name in names}
    swaps, by_period = {}, {}
    for family in FAMILIES:
        quarters = {utc_day(b): factors[VALIDATION, family, b] for b in QUARTER_STARTS_UTC[:-1]}
        economic = factors[ECONOMIC, family, ECONOMIC_BOUNDARIES[0]]
        found = period_swaps(quarters, economic)
        for (direction, name), swap in found.items():
            distance = float({**quarters, ECONOMIC: economic}[name].distance_pips.mean())
            by_period[family, direction, name] = (distance, swap)
        swaps |= {(family, direction): swap for direction, swap in family_swaps(quarters, found).items()}
    return [], [
        *titled("Signals from admitted to entered", path_table(paths, weeks)),
        *titled("Validation quarters", path_table(quarter_paths, weeks)),
        *titled("Entry factors, economic over validation", factor_table(changes)),
        *titled("Cost components of the decision", cost_table(costs, flat)),
        *titled("Risk and margin skips of the account", risk_table(gaps, margin)),
        *titled("Margin skips by validation quarter", margin_table(skips)),
        *titled("Best expected net value (pips)", distribution_table(values)),
        *titled("Factor swap: admitted signals with a positive value (percentage points)", swap_table(swaps)),
        *titled("Factor swap by period (percentage points)", period_swap_table(by_period)),
        *titled("Pips and distance units", distance_table(units)),
        *titled("Brier score and return at one lot", quality_table(quality)),
        *titled("Retrospective exclusions, economic test", exclusion_table(removed)),
        *titled("Drawdown of the whole series, economic test", drawdown_table(drawdown_values(curves))),
        *tables,
    ]


def main() -> int:
    started = time.perf_counter()
    metadata = archive_metadata()  # prima di leggere i dati: descrive il codice che gira
    expected = json.loads(EXPECTED_ISSUE2.read_text(encoding="utf-8"))
    p = Pipeline(DATASET_DIR, cache_root=default_cache_root(), workers=training_workers())
    stages = run_stages([economic_stages(p, expected)[0], *economic_test_stages(p, expected)])
    failed = [f"{s.id}: {s.observed}" for s in stages if not s.ok]
    problems, tables = (failed, []) if failed else analyse(p)
    if problems:
        print("\n".join(["Nessun file scritto:", *problems]), file=sys.stderr)
        return 1
    periods = [f"{utc_end(b[0])} to {utc_end(b[-1])}" for b in (QUARTER_STARTS_UTC, ECONOMIC_BOUNDARIES)]
    lines = [
        "# Issue 63: trade concentration and entry decisions",
        "",
        f"Revision {metadata['commit']}.",
        "Command: `uv run python scripts/trade_concentration.py`.",
        f"Sample: EUR/USD, validation {periods[0]} and economic test {periods[1]} (UTC, end excluded).",
        "Splits use the UTC entry time of executed trades. Unknown outcomes count as entries; they make the total of "
        "their group unknown and stay out of means, distance units and exclusions.",
        "Parameters: the estimated cost is that of one lot in both simulations; factor swaps are matched by rank and "
        "averaged over 24 orders, with each validation quarter weighted by its signals.",
        "This analysis is retrospective and exploratory. Exclusions remove completed trades and do not simulate "
        "again: positions, volumes and balance stay the original ones.",
        "Uncovered stretches are measured in the economic test only. Drawdown depth describes a whole series, not a "
        "group.",
        f"Checks passed: {', '.join(s.id for s in stages)}.",
        *tables,
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"scritto {OUTPUT.relative_to(PROJECT_ROOT)} in {time.perf_counter() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
