"""Potenza, effetto minimo rilevabile e dati necessari del test economico (issue #66): scrive i soli aggregati.

Apre la `Pipeline` con la cache degli addestramenti ed esegue S23-S26: se una non è verde, o se gli intervalli
ricalcolati non sono quelli del test economico, stampa il problema ed esce con 1 senza scrivere. Altrimenti simula gli
studi delle sei serie con blocchi di 1, 2 e 4 settimane, saltando i casi con troppo pochi blocchi effettivi, e scrive
`artifacts/issue66/results.md`, fuori da git. Nessun modello nuovo; la decisione economica originale non cambia.

Uso: `uv run python scripts/economic_power.py`
"""

import sys
import time
from dataclasses import astuple, replace
from itertools import repeat

import numpy as np

from forex_prediction.blocks import (
    BLOCK_WEEKS,
    N_RESAMPLES,
    N_SHUFFLES,
    SEED,
    BlockInterval,
    block_layout,
    dependence_check,
)
from forex_prediction.brier import ECONOMIC_BOUNDARIES
from forex_prediction.calibration_tables import titled, utc_day
from forex_prediction.economic_power import centred_blocks, simulate_studies
from forex_prediction.economic_power_tables import (
    MIN_EFFECTIVE_BLOCKS,
    SeriesPower,
    dependence_table,
    minimum_table,
    power_table,
    precision_table,
    required_table,
    sample_table,
    study_table,
)
from forex_prediction.economic_start import start_economic_analysis
from forex_prediction.parallel import Mapper, training_map, training_workers
from forex_prediction.paths import PROJECT_ROOT
from forex_prediction.pip_blocks import known_series, pip_contributions, pip_intervals, total_weeks
from forex_prediction.reconcile.economic import pip_series
from forex_prediction.validation_simulations import ExecutedTrades

OUTPUT = PROJECT_ROOT / "artifacts" / "issue66"
HORIZONS = (1, 2, 4, 8, 16, 32, 64)  # in periodi osservati, crescenti
STUDIES = 4_000
LATER_RESAMPLES = 1_000  # estrazioni per studio oltre il primo orizzonte, che ne ha `N_RESAMPLES`
PROGRESS_EVERY = 10

Intervals = dict[str, tuple[BlockInterval, ...]]


def interval_problems(again: Intervals, original: Intervals, durations: tuple[int, ...]) -> list[str]:
    """Le serie i cui intervalli ricalcolati, alle durate originali, non sono identici a quelli del test economico."""
    problems = []
    for name, own in again.items():
        compared = [[astuple(i) for i in found] for found in (own, original.get(name, ()))]
        compared[0] = [values for values in compared[0] if values[0] in durations]
        if not np.array_equal(*compared, equal_nan=True):
            problems.append(f"{name}: intervalli ricalcolati diversi da quelli originali")
    return problems


def simulated(cases: list[SeriesPower], mapper: Mapper) -> list[SeriesPower]:
    """I casi con i loro studi a ogni orizzonte; quelli non riportabili restano senza.

    Ogni lavoro è un caso a un orizzonte. Partono per primi i più lunghi: il primo orizzonte, con più estrazioni, poi
    dal più lontano; così alla fine nessun processo resta solo con un caso lungo.
    """
    jobs = [(k, h) for h in (HORIZONS[0], *HORIZONS[:0:-1]) for k, case in enumerate(cases) if case.reported]
    found = mapper(
        simulate_studies,
        [cases[k].blocks for k, _ in jobs],
        [h for _, h in jobs],
        repeat(STUDIES),
        [N_RESAMPLES if h == HORIZONS[0] else LATER_RESAMPLES for _, h in jobs],
    )
    studies = [{} for _ in cases]
    for done, ((k, horizon), study) in enumerate(zip(jobs, found), start=1):
        studies[k][horizon] = study
        if done % PROGRESS_EVERY == 0:
            print(f"simulati {done} casi su {len(jobs)}", flush=True)
    return [replace(case, studies=own) for case, own in zip(cases, studies)]


def dependence_checks(series: dict[str, ExecutedTrades], mapper: Mapper) -> str:
    """La tabella della dipendenza a ogni durata, per le serie insieme e per ciascuna da sola."""
    names, contributions, layouts = [], [], []
    for weeks in BLOCK_WEEKS:
        layout = block_layout(ECONOMIC_BOUNDARIES, weeks)
        own = {name: pip_contributions(trades, layout) for name, trades in series.items()}
        groups = {"all six": own} | {name: {name: values} for name, values in own.items()}
        names += groups
        contributions += groups.values()
        layouts += [layout] * len(groups)
    return dependence_table(list(zip(names, mapper(dependence_check, contributions, layouts, repeat(N_SHUFFLES)))))


def main() -> int:
    started = time.perf_counter()
    metadata, p, stages, problems = start_economic_analysis()
    if not problems:
        series = pip_series(p.economic_simulations)
        known = {name: known_series(trades) for name, trades in series.items()}
        intervals = pip_intervals(known, ECONOMIC_BOUNDARIES, BLOCK_WEEKS, N_RESAMPLES)
        durations = p.pip_blocks.duration.durations
        problems = interval_problems(intervals, p.economic_intervals, durations)
    if problems:
        print("\n".join(["Nessun file scritto:", *problems]), file=sys.stderr)
        return 1

    cases = [
        SeriesPower(name, centred_blocks(trades, own.weeks, ECONOMIC_BOUNDARIES), own, {})
        for name, trades in series.items()
        for own in intervals[name]
    ]
    with training_map(training_workers()) as mapper:
        cases = simulated(cases, mapper)
        dependence = dependence_checks(series, mapper)

    start, end = map(utc_day, ECONOMIC_BOUNDARIES)
    period = total_weeks(ECONOMIC_BOUNDARIES)
    unknown = sum(int((~trades.known).sum()) for trades in series.values())
    chosen = f"{', '.join(map(str, durations))} week{'' if durations == (1,) else 's'}"
    lines = [
        "# Issue 66: power and minimum detectable effect of the economic test",
        "",
        f"Revision {metadata['commit']}.",
        "Command: `uv run python scripts/economic_power.py`.",
        f"Sample: EUR/USD, {start} to {end} (UTC days, the last one included only in part), {period} weeks "
        "including partial ones; known trades of the six simulations.",
        f"Exclusions: signals without an entry are not trades. Unknown outcomes stay out of every number ({unknown} in "
        "the six series). Weeks without trades stay in as empty blocks.",
        f"Parameters: {STUDIES} simulated studies per case, seed {SEED}; {N_RESAMPLES} draws per study at the observed "
        f"horizon and {LATER_RESAMPLES} at the others; horizons of {', '.join(map(str, HORIZONS))} times the observed "
        f"{period} weeks; {N_SHUFFLES} shuffles for the dependence check. Minimum effects and required data are for "
        "80% power.",
        f"The original decision uses blocks of {chosen} chosen on validation. Here blocks of 1, 2 and 4 weeks are all "
        "shown; the Weeks column is the block length.",
        "Assumptions: a simulated study draws the observed blocks with replacement, so blocks are independent and "
        "the market, the trade frequency and the spread of results stay those observed. An advantage adds the same "
        "net pips to every trade; a real one would rather change how often each threshold is reached, so the joint "
        "probabilities depend on this choice.",
        "Rules: 95% and 90% mean that the lower limit of the two-sided interval is strictly above zero; trimmed means "
        "a positive total without the best 5% of trades; both means 95% and trimmed together. P(near zero) is the "
        "probability of a 95% lower limit between -0.5 and 0: it is descriptive, not a success.",
        "A study with fewer than two distinct active blocks is unanswered: it never counts as a success for the 95%, "
        "90% and both rules, but it can for the trimmed rule. Undefined draws in the sample table belong to the "
        "interval of the observed data; those of the simulated studies are in their own table.",
        "False positives at zero is the share of studies that pass the 95% rule without any advantage: nominally 2.5%. "
        "A much larger share means that the interval is too narrow and the power is overstated.",
        "Correlation is the absolute correlation between consecutive blocks, the largest one for all six series; "
        "Threshold is the 95th percentile of the shuffled values. No dependence detected does not prove independence.",
        f"Series with fewer than {MIN_EFFECTIVE_BLOCKS} effective blocks are too unstable to report: their counts and "
        "dependence checks stay visible.",
        "Ranges in brackets and Simulation interval are 95% intervals for simulation error only. Sampling range shows "
        f"how much the result depends on having observed only these {period} weeks: the block standard error is "
        f"computed again on each resample, and the 2.5th and 97.5th percentiles of {N_RESAMPLES} resamples of the "
        "observed blocks, relative to the observed error, multiply minimum effects and, squared, required weeks. "
        "Formula is the normal approximation, for comparison.",
        "Sampling range and Formula are not estimated for the trimmed and both rules: their minimum effect contains a "
        "fixed part that does not shrink with the standard error.",
        f"Required weeks are simulated only from {period} to {HORIZONS[-1] * period:,} weeks. Outside, the table gives "
        "a limit, and the ends of its sampling range are limits too. Not reachable means that not even an unlimited "
        "sample would give the target power.",
        "This analysis is retrospective and exploratory. The original economic decision does not change.",
        f"Checks passed: {', '.join(s.id for s in stages)}; recomputed intervals equal to the original ones.",
        *titled("Sample", sample_table(cases)),
        *titled("Dependence between consecutive blocks", dependence),
        *titled("Simulated studies", study_table(cases)),
        *titled("Precision", precision_table(cases)),
        *titled("Minimum effects", minimum_table(cases)),
        *titled("Power", power_table(cases)),
        *titled("Required data", required_table(cases, period)),
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"scritto {OUTPUT.relative_to(PROJECT_ROOT)} in {time.perf_counter() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
