"""Sensibilità ai costi delle sei simulazioni del test economico (issue #64): scrive i soli aggregati.

Apre la `Pipeline` con la cache degli addestramenti ed esegue S23-S26. Esce con 1 senza scrivere se una fase non è
verde, se a costo extra zero la lista fissa o la simulazione rifatta differiscono dall'originale, se i costi di un trade
originale non tornano o hanno un mezzo spread negativo, o se la divisione fra trade comuni, tolti e aggiunti non ridà la
variazione del totale. Altrimenti scrive `artifacts/issue64/results.md`, fuori da git. Nessun modello nuovo.

Uso: `uv run python scripts/cost_sensitivity.py`
"""

import sys
import time
from dataclasses import replace

import numpy as np

from forex_prediction.account import INITIAL_BALANCE_EUR
from forex_prediction.analysis_archive import ECONOMIC, Columns, trade_columns
from forex_prediction.brier import ECONOMIC_BOUNDARIES
from forex_prediction.calibration_tables import titled, utc_end
from forex_prediction.cost_sensitivity import (
    column_differences,
    cost_breakdown,
    list_change,
    quote_wait_ms,
    series_result,
    with_extra_cost,
)
from forex_prediction.cost_sensitivity_tables import (
    Scenario,
    breakdown_table,
    change_table,
    fixed_table,
    path_table,
    replay_table,
    total_changes,
    wait_table,
    weight_table,
)
from forex_prediction.economic_robustness import volume_effect
from forex_prediction.economic_start import start_economic_analysis
from forex_prediction.entry_decisions import signal_path
from forex_prediction.outcomes import SignalBarriers
from forex_prediction.paths import PROJECT_ROOT
from forex_prediction.reconcile import Pipeline
from forex_prediction.trade_concentration import rows_where
from forex_prediction.validation_simulations import ValidationSimulation

OUTPUT = PROJECT_ROOT / "artifacts" / "issue64"
EXTRA_COSTS_PIPS = (0.2, 0.5, 1.0)
SIMULATIONS = ("one_lot", "account")
TOLERANCE = 1e-6  # arrotondamenti delle somme in pip e in euro

Series = dict[str, Columns]  # «famiglia simulazione» e le sue colonne


def series_columns(sims: dict[str, ValidationSimulation], barriers: SignalBarriers) -> Series:
    """Le colonne di `trade_columns` di ogni serie; `barriers` ha il costo stimato con cui `sims` ha deciso."""
    found = {}
    for family, sim in sims.items():
        columns = trade_columns(ECONOMIC, sim, barriers)
        for simulation in SIMULATIONS:
            found[f"{family} {simulation}"] = rows_where(columns, simulation=simulation)
    return found


def final_balances(sims: dict[str, ValidationSimulation]) -> dict[str, float | None]:
    """Il saldo finale di ogni serie del conto, None a un lotto."""
    balances = {f"{family} one_lot": None for family in sims}
    return balances | {f"{family} account": sim.account[-1].balance_eur for family, sim in sims.items()}


def fixed_balance(balance: float | None, before: Columns, after: Columns) -> float | None:
    """Il saldo originale meno gli euro del costo extra; gli ignoti non lo toccano."""
    return None if balance is None else balance - float(np.nansum(before["net_eur"] - after["net_eur"]))


def zero_problems(original: Series, zero: dict[str, Series]) -> list[str]:
    """Le serie che a costo extra zero hanno colonne diverse dall'originale, per ogni modo di calcolarle."""
    return [
        f"{name}, {label} a costo zero: colonne diverse: {', '.join(different)}"
        for label, found in zero.items()
        for name, columns in original.items()
        if (different := column_differences(columns, found[name]))
    ]


def breakdowns(original: Series) -> tuple[dict, list[str]]:
    """La scomposizione dei costi di ogni serie originale e le serie in cui non torna."""
    found, problems = {}, []
    for name, columns in original.items():
        try:
            found[name] = cost_breakdown(columns)
        except ValueError as error:
            problems.append(f"{name}: {error}")
    return found, problems


def sum_problems(changes: dict, replayed: dict) -> list[str]:
    """Gli scenari in cui comuni, tolti e aggiunti non ridanno la variazione del totale della simulazione rifatta."""
    problems = []
    for key, change in changes.items():
        scenario = replayed[key]
        pips, eur = total_changes(change)
        found = [(pips, scenario.result.net_pips - scenario.original.net_pips)]
        if eur is not None:
            found.append((eur, scenario.result.net_eur - scenario.original.net_eur))
        if not all(np.isclose(a, b, rtol=0, atol=TOLERANCE, equal_nan=True) for a, b in found):
            problems.append(f"{key[0]}, {key[1]} pip: variazione del totale diversa da comuni, tolti e aggiunti")
    return problems


def analyse(p: Pipeline) -> tuple[list[str], list[str]]:
    """Problemi trovati e righe delle tabelle."""
    sims, barriers = p.economic_simulations, p.economic.searchable_barriers
    original = series_columns(sims, barriers)
    # Questi confronti riescono per costruzione e restano come protezione da errori di programmazione: la lista fissa
    # toglie zero, e `economic_simulations` è già `economic_simulations_with(0.0)`. Lo stesso vale per `sum_problems`:
    # comuni, tolti e aggiunti sommano le stesse colonne dei totali. Che lo zero riproduca l'originale lo provano
    # S23-S26, che girano prima.
    zero = {
        "lista fissa": {name: with_extra_cost(columns, 0.0) for name, columns in original.items()},
        "simulazione rifatta": series_columns(p.economic_simulations_with(0.0), barriers),
    }
    costs, problems = breakdowns(original)
    problems += zero_problems(original, zero)
    if problems:
        return problems, []
    base = {name: series_result(columns) for name, columns in original.items()}
    balances = final_balances(sims)
    replays = {}
    for extra in EXTRA_COSTS_PIPS:
        replayed = p.economic_simulations_with(extra)
        charged = replace(barriers, cost_pips=barriers.cost_pips + extra)  # come in `simulate_validation`
        replays[extra] = series_columns(replayed, charged), final_balances(replayed)
    fixed, rerun, paths, changes, weights = {}, {}, {}, {}, {}
    for name, columns in original.items():
        family, simulation = name.split()
        paths[name, 0.0] = signal_path(columns)
        for extra, (series, replay_balances) in replays.items():
            key = (name, extra)
            after = with_extra_cost(columns, extra)
            fixed[key] = Scenario(series_result(after), base[name], fixed_balance(balances[name], columns, after))
            rerun[key] = Scenario(series_result(series[name]), base[name], replay_balances[name])
            paths[key] = signal_path(series[name])
            changes[key] = list_change(columns, series[name])
            if simulation == "account":
                # gli euro sono `nan` fuori dagli ingressi conosciuti: `volume_effect` tiene solo quelli
                weights[family, extra] = volume_effect(after["volume_c"], after["net_eur"] - columns["net_eur"])
    problems = sum_problems(changes, rerun)
    if problems:
        return problems, []
    waits = {name: quote_wait_ms(columns) for name, columns in original.items()}
    return [], [
        *titled("Costs of the original trades (pips)", breakdown_table(costs)),
        *titled("Wait for the first quote", wait_table(waits)),
        *titled("Fixed trade list", fixed_table(fixed)),
        *titled("Weight of the volumes, fixed list", weight_table(weights)),
        *titled("Replayed simulations", replay_table(rerun)),
        *titled("Reasons for entries and skips", path_table(paths)),
        *titled("Trades that change", change_table(changes)),
    ]


def main() -> int:
    started = time.perf_counter()
    metadata, p, stages, failed = start_economic_analysis()
    problems, tables = (failed, []) if failed else analyse(p)
    if problems:
        print("\n".join(["Nessun file scritto:", *problems]), file=sys.stderr)
        return 1
    start, end = map(utc_end, ECONOMIC_BOUNDARIES)
    signals = sum(len(own) for own in next(iter(p.economic_simulations.values())).signal_ms)
    first, second, third = EXTRA_COSTS_PIPS
    lines = [
        "# Issue 64: cost sensitivity of the six simulations",
        "",
        f"Revision {metadata['commit']}.",
        "Command: `uv run python scripts/cost_sensitivity.py`.",
        f"Sample: EUR/USD, {start} to {end} (UTC, end excluded), {signals} admitted signals per simulation.",
        "Exclusions: signals without an entry are not trades. Unknown outcomes count as entries, keep no extra cost "
        "and make the total of their series unknown; they stay out of means, the cost split and the volume split, "
        "and they do not move the final balance.",
        f"Parameters: Extra costs of {first}, {second} and {third} pips per completed trade, round trip, on top of the "
        f"original costs; the account starts from {INITIAL_BALANCE_EUR:,.0f} EUR. Thresholds, probabilities, expiry "
        "means and exits stay the original ones, and no delay is simulated.",
        "Observed: bid and ask of the UK demo server and the wait for the first quote. Assumed: commissions, leverage, "
        "risk band, allowed volumes, zero delay and the extra costs.",
        "The fixed trade list keeps trades, volumes and exits; the replayed simulations decide again from a free "
        "position. Changes are against the original simulation; negative euros are money lost.",
        "In the volume table, EUR per extra pip is a mean per known trade; EUR at mean volume and Volume effect "
        "are totals.",
        "This analysis is retrospective and exploratory. No economic criterion applies to these scenarios.",
        f"Checks passed: {', '.join(s.id for s in stages)}; cost identity and non-negative half-spreads of the "
        "original trades.",
        "True by construction, so guards against programming errors and not evidence: zero extra cost equal to the "
        "original; common, removed and added trades adding up to the change of the total.",
        *tables,
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"scritto {OUTPUT.relative_to(PROJECT_ROOT)} in {time.perf_counter() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
