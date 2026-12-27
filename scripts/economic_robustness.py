"""Robustezza economica delle sei simulazioni del test economico (issue #62): scrive aggregati e tabella settimanale.

Apre la `Pipeline` con la cache degli addestramenti ed esegue S23-S26: se una non è verde, o se le somme per settimana
e per gruppo d'ingressi non ridanno i totali delle serie, stampa il problema ed esce con 1 senza scrivere. Altrimenti
scrive in `artifacts/issue62/`, fuori da git, `results.md` (soli aggregati) e `weekly.parquet` (privato, per il #66).
Nessun modello nuovo e nessuna simulazione nuova.

Uso: `uv run python scripts/economic_robustness.py`
"""

import math
import sys
import time

from forex_prediction.account import INITIAL_BALANCE_EUR
from forex_prediction.analysis_archive import ECONOMIC, Columns, trade_columns, write_archive
from forex_prediction.blocks import N_RESAMPLES, SEED
from forex_prediction.brier import ECONOMIC_BOUNDARIES
from forex_prediction.calibration_tables import titled, utc_end
from forex_prediction.economic_robustness import (
    EntryGroup,
    SeriesRobustness,
    entry_groups,
    series_robustness,
    volume_effect,
    weekly_columns,
)
from forex_prediction.economic_robustness_tables import (
    entry_group_table,
    interval_table,
    removal_table,
    result_table,
    volume_table,
)
from forex_prediction.economic_start import start_economic_analysis
from forex_prediction.paths import PROJECT_ROOT
from forex_prediction.pip_blocks import total_weeks
from forex_prediction.reconcile.economic import pip_series
from forex_prediction.reconcile.economic_test import (
    drawdown_values,
    economic_counts,
    economic_curves,
    first_ranked_criteria,
)

OUTPUT = PROJECT_ROOT / "artifacts" / "issue62"
TOLERANCE = 1e-6  # arrotondamenti delle somme in pip e in euro


def _same(first: float, second: float) -> bool:
    """Uguali entro `TOLERANCE`, o entrambi `nan` (totale con ignoti)."""
    return math.isnan(first) and math.isnan(second) or abs(first - second) <= TOLERANCE


def weekly_problems(weekly: Columns, found: dict[str, SeriesRobustness]) -> list[str]:
    """Le serie le cui somme settimanali non ridanno ingressi, conosciuti e pip conosciuti."""
    problems = []
    for name, series in found.items():
        rows, c = weekly["series"] == name, series.counts
        known_pips = c.known * c.mean_net_pips if c.known else 0.0
        counts = [int(weekly[column][rows].sum()) for column in ("entries", "known", "unknown")]
        if counts != [c.entries, c.known, c.unknown] or not _same(float(weekly["net_pips"][rows].sum()), known_pips):
            problems.append(f"{name}: somme settimanali diverse dai totali della serie")
    return problems


def group_problems(
    groups: dict[str, dict[str, EntryGroup]], found: dict[str, SeriesRobustness], balances: dict[str, float]
) -> list[str]:
    """Le serie i cui gruppi d'ingressi non ridanno ingressi, pip e, nel conto, la variazione del saldo.

    Con un ignoto nel conto gli euro sono `nan` e il saldo non è verificabile: quel confronto si salta.
    """
    problems = []
    for family, by_group in groups.items():
        for simulation, field in (("one_lot", "one_lot_pips"), ("account", "account_pips")):
            name = f"{family} {simulation}"
            entered = [by_group["both"], by_group[f"{simulation}_only"]]
            counts = found[name].counts
            same = sum(g.entries for g in entered) == counts.entries
            same &= _same(sum(getattr(g, field) for g in entered), counts.total_net_pips)
            if simulation == "account" and not counts.unknown:
                same &= _same(sum(g.account_eur for g in entered), balances[name] - INITIAL_BALANCE_EUR)
            if not same:
                problems.append(f"{name}: somme dei gruppi d'ingressi diverse dai totali della serie")
    return problems


def stop(problems: list[str]) -> int:
    print("\n".join(["Nessun file scritto:", *problems]), file=sys.stderr)
    return 1


def main() -> int:
    started = time.perf_counter()
    metadata, p, stages, failed = start_economic_analysis()
    if failed:
        return stop(failed)

    sims = p.economic_simulations
    series = pip_series(sims)
    found = {
        name: series_robustness(trades, p.economic_intervals[name], ECONOMIC_BOUNDARIES)
        for name, trades in series.items()
    }
    balances = {f"{family} account": sim.account[-1].balance_eur for family, sim in sims.items()}
    columns = {family: trade_columns(ECONOMIC, sim, p.economic.searchable_barriers) for family, sim in sims.items()}
    groups = {family: entry_groups(own) for family, own in columns.items()}
    # gli euro sono `nan` fuori dagli ingressi del conto: `volume_effect` tiene solo i suoi trade conosciuti
    effects = {family: volume_effect(own["volume_c"], own["net_eur"]) for family, own in columns.items()}
    weekly = weekly_columns(series, ECONOMIC_BOUNDARIES)
    problems = weekly_problems(weekly, found) + group_problems(groups, found, balances)
    if problems:
        return stop(problems)

    drawdowns = drawdown_values(economic_curves(p.economic.ticks, sims, ECONOMIC_BOUNDARIES))
    primary = {f"{c.family} one_lot" for c in first_ranked_criteria(p, series)[1]}
    reasons = {family: economic_counts(sim)["comparison"]["reasons"] for family, sim in sims.items()}
    start, end = map(utc_end, ECONOMIC_BOUNDARIES)
    signals = len(next(iter(sims.values())).signal_ms[0])
    durations = p.pip_blocks.duration.durations
    weeks = f"{', '.join(map(str, durations))} week{'' if durations == (1,) else 's'}"
    lines = [
        "# Issue 62: economic robustness of the six simulations",
        "",
        f"Revision {metadata['commit']}.",
        "Command: `uv run python scripts/economic_robustness.py`.",
        f"Sample: EUR/USD, {start} to {end} (UTC, end excluded), {signals} admitted signals per simulation.",
        "Exclusions: signals without an entry are not trades. Unknown outcomes count as entries and stay out of means, "
        "removals, remaining totals and the volume split.",
        f"Parameters: {N_RESAMPLES} draws, seed {SEED}, blocks of {weeks} chosen on validation; the best 5% of known "
        "trades is rounded up.",
        "Each simulation starts from zero cumulative pips or 1,000 EUR and with no open position. The two simulations "
        "of a family keep separate positions.",
        "This analysis is retrospective and exploratory. Only the primary series decides the original economic "
        "criteria; the others are descriptive.",
        "The largest euro and percentage drawdowns can fall in different episodes.",
        f"Checks passed: {', '.join(s.id for s in stages)}.",
        *titled("Results", result_table(found, drawdowns, balances, primary)),
        *titled("Block intervals", interval_table(found, total_weeks(ECONOMIC_BOUNDARIES))),
        *titled("Best trades removed", removal_table(found)),
        *titled("Entries of the two simulations", entry_group_table(groups, reasons)),
        *titled("Pips and euros", volume_table(effects)),
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_archive(OUTPUT / "weekly.parquet", weekly, metadata)
    (OUTPUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"scritto {OUTPUT.relative_to(PROJECT_ROOT)} in {time.perf_counter() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
