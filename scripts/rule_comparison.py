"""Le tre strategie a un lotto del test economico contro le regole semplici (issue #65): scrive i soli aggregati.

Apre la `Pipeline` con la cache degli addestramenti ed esegue S23-S26. Poi rifà i trade dei tre modelli e, solo se ogni
colonna coincide con l'originale, simula le regole di `SIMPLE_RULES` con la stessa funzione. Esce con 1 senza scrivere
se una fase non è verde, se i modelli non hanno gli stessi segnali e la stessa media a scadenza definita, se le sessioni
non sono ordinate e disgiunte, se un trade rifatto è diverso, se una regola non sceglie il suo lato su ogni segnale
idoneo a posizione libera o sceglie fuori dai segnali idonei, o se una curva non finisce sulla somma dei pip conosciuti.
Altrimenti scrive `artifacts/issue65/results.md`, fuori da git. Nessun modello nuovo.

Uso: `uv run python scripts/rule_comparison.py`
"""

import sys
import time
from dataclasses import dataclass, replace

import numpy as np

from forex_prediction.account import Decision
from forex_prediction.analysis_archive import ECONOMIC, Columns, trade_columns
from forex_prediction.blocks import BLOCK_WEEKS, N_RESAMPLES, SEED, block_layout
from forex_prediction.brier import ECONOMIC_BOUNDARIES
from forex_prediction.calibration_tables import titled, utc_end
from forex_prediction.cost_sensitivity import column_differences
from forex_prediction.drawdown import Curve, max_drawdown, one_lot_curve
from forex_prediction.economic_robustness_tables import PIP_DIGITS, number
from forex_prediction.economic_start import start_economic_analysis
from forex_prediction.economic_test import economic_inputs
from forex_prediction.outcomes import Outcome
from forex_prediction.paths import PROJECT_ROOT
from forex_prediction.pip_blocks import known_series, pip_intervals, total_weeks, weeks_with_known
from forex_prediction.reconcile import Pipeline
from forex_prediction.rule_comparison import compare_with_rule, eligible_path, market_time, opposite_rules
from forex_prediction.rule_comparison_tables import (
    SeriesSummary,
    interval_table,
    market_table,
    month_table,
    opportunity_table,
    opposite_table,
    result_table,
    rule_comparison_table,
)
from forex_prediction.simple_rules import HOUR_MS, SIMPLE_RULES, eligible_signals, rule_probabilities
from forex_prediction.trade import Choice, OneLotSimulation, rollover_instants, simulate_one_lot
from forex_prediction.trade_concentration import rows_where, split_by_month
from forex_prediction.trading_calendar import Session
from forex_prediction.validation_simulations import (
    ExecutedTrades,
    QuarterInputs,
    ValidationSimulation,
    executed_trades,
    period_counts,
)
from forex_prediction.version_choice import FAMILIES

OUTPUT = PROJECT_ROOT / "artifacts" / "issue65"
TOLERANCE = 1e-6  # arrotondamenti delle somme in pip
SIDES = {Outcome.UPPER: Choice.LONG, Outcome.LOWER: Choice.SHORT}  # esito certo di una regola e lato che chiede


@dataclass(frozen=True)
class Series:
    """Una serie a un lotto, di un modello o di una regola."""

    columns: Columns  # le righe a un lotto di `trade_columns`
    eligible: np.ndarray  # bool per riga di `columns`
    trades: ExecutedTrades
    curve: Curve


def run_series(p: Pipeline, inputs: QuarterInputs, probabilities: np.ndarray) -> OneLotSimulation:
    """La simulazione a un lotto del periodo economico da posizione libera, uguale per modelli e regole."""
    return simulate_one_lot(
        p.economic.ticks,
        p.economic.searchable_barriers.take(inputs.rows),
        probabilities,
        inputs.expiry_mean,
        rollover_instants(p.economic.sessions),
    )


def model_inputs(p: Pipeline) -> dict[str, QuarterInputs]:
    """Gli ingressi di ogni modello, nell'ordine di `FAMILIES`."""
    signal_ms, fits = p.economic.searchable_barriers.signal_ms, p.economic_fits
    return {
        family: economic_inputs(fits[family], signal_ms, p.economic_expiry_means[fits[family].spec.version])
        for family in FAMILIES
    }


def input_problems(inputs: dict[str, QuarterInputs]) -> list[str]:
    """I modelli senza media a scadenza, o con segnali o media diversi dal primo: le regole ne usano una sola serie."""
    first, problems = FAMILIES[0], []
    for family, own in inputs.items():
        if not own.expiry_mean.defined:
            problems.append(f"{family}: media a scadenza indefinita")
        elif own.expiry_mean != inputs[first].expiry_mean:
            problems.append(f"{family}: media a scadenza diversa da {first}")
        if not np.array_equal(own.rows, inputs[first].rows):
            problems.append(f"{family}: segnali diversi da {first}")
    return problems


def session_problems(sessions: list[Session]) -> list[str]:
    """Le sessioni devono essere ordinate e disgiunte, come presuppone `market_time`."""
    edges = np.array([(s.open_ms, s.close_ms) for s in sessions], dtype=np.int64).ravel()
    return ["sessioni non ordinate o sovrapposte"] if (np.diff(edges) < 0).any() else []


def one_lot_series(p: Pipeline, sim: ValidationSimulation, rule: str | None = None) -> Series:
    """La serie a un lotto di `sim`; per un modello, senza `rule`, sono idonei tutti i segnali ammessi."""
    columns = rows_where(trade_columns(ECONOMIC, sim, p.economic.searchable_barriers), simulation="one_lot")
    signal_ms = columns["signal_ms"]
    eligible = np.ones(len(signal_ms), dtype=bool) if rule is None else eligible_signals(rule, signal_ms)
    start, end = ECONOMIC_BOUNDARIES
    lives = [life for one_lot in sim.one_lot for life in one_lot.trades]
    curve = one_lot_curve(p.economic.ticks, lives, start, end - 1)
    return Series(columns, eligible, executed_trades(sim.one_lot), curve)


def replay_models(p: Pipeline, inputs: dict[str, QuarterInputs]) -> tuple[dict[str, ValidationSimulation], list[str]]:
    """Le simulazioni dei modelli con il lotto fisso rifatto, e le famiglie con colonne diverse dall'originale."""
    found, problems = {}, []
    for family, own in inputs.items():
        original = p.economic_simulations[family]
        found[family] = replace(original, one_lot=[run_series(p, own, own.probabilities)])
        before, after = (
            trade_columns(ECONOMIC, sim, p.economic.searchable_barriers) for sim in (original, found[family])
        )
        if different := column_differences(before, after):
            problems.append(f"{family}: trade rifatti diversi dagli originali: {', '.join(different)}")
    return found, problems


def rule_series(p: Pipeline, inputs: QuarterInputs, base: ValidationSimulation) -> dict[str, Series]:
    """Le serie delle regole sui segnali di `inputs`; `base` è la simulazione di un modello, che dà gli istanti."""
    signal_ms = p.economic.searchable_barriers.signal_ms[inputs.rows]
    found = {}
    for rule in SIMPLE_RULES:
        simulated = run_series(p, inputs, rule_probabilities(rule, signal_ms))
        found[rule] = one_lot_series(p, replace(base, key=rule, one_lot=[simulated]), rule)
    return found


def choice_problems(rule: str, series: Series) -> list[str]:
    """I segnali su cui la simulazione non ha scelto ciò che la regola chiede.

    Una scelta fuori dai segnali idonei viene da una media a scadenza oltre il costo stimato (`simple_rules`).
    """
    outcome, _, _ = SIMPLE_RULES[rule]
    choice, flat = series.columns["choice"], series.columns["decision"] != Decision.POSITION_OPEN
    refused = int((series.eligible & flat & (choice != SIDES[outcome])).sum())
    outside = int((~series.eligible & (choice != Choice.NONE)).sum())
    problems = []
    if refused:
        problems.append(f"{rule}: {refused} segnali idonei a posizione libera senza il lato richiesto")
    if outside:
        problems.append(f"{rule}: {outside} scelte fuori dai segnali idonei")
    return problems


def curve_problems(found: dict[str, Series]) -> list[str]:
    """Le serie con l'ultimo valore della curva diverso dalla somma dei pip conosciuti."""
    return [
        f"{name}: la curva non finisce sulla somma dei pip conosciuti"
        for name, series in found.items()
        if not abs(series.curve.value[-1] - np.nansum(series.columns["net_pips"])) <= TOLERANCE
    ]


def summary(series: Series) -> SeriesSummary:
    """Conteggi, lati, settimane attive e drawdown di una serie."""
    sides = series.columns["choice"][series.columns["decision"] == Decision.ENTERED]
    return SeriesSummary(
        period_counts(series.trades),
        int((sides == Choice.LONG).sum()),
        int((sides == Choice.SHORT).sum()),
        weeks_with_known(series.trades, ECONOMIC_BOUNDARIES),
        max_drawdown(series.curve),
        len(series.curve.uncovered),
    )


def result_lines(p: Pipeline, found: dict[str, Series]) -> list[str]:
    """Le tabelle delle sei serie e dei nove confronti."""
    summaries = {name: summary(series) for name, series in found.items()}
    blocks = {weeks: len(block_layout(ECONOMIC_BOUNDARIES, weeks).start_ms) for weeks in BLOCK_WEEKS}
    known = {name: known_series(series.trades) for name, series in found.items()}
    comparisons = [
        compare_with_rule(model, rule, found[model].trades, found[rule].trades, ECONOMIC_BOUNDARIES)
        for model in FAMILIES
        for rule in SIMPLE_RULES
    ]
    paths = {name: eligible_path(series.columns, series.eligible) for name, series in found.items()}
    times = {
        name: market_time(series.columns, p.economic.sessions, ECONOMIC_BOUNDARIES) for name, series in found.items()
    }
    months = {name: split_by_month(series.columns, ECONOMIC_BOUNDARIES, None) for name, series in found.items()}
    intervals = pip_intervals(known, ECONOMIC_BOUNDARIES, BLOCK_WEEKS)
    opposite = opposite_rules(found["always long"].columns, found["always short"].columns)
    return [
        *titled("Opportunities", opportunity_table(paths)),
        *titled("Results", result_table(summaries)),
        *titled("Time in the market", market_table(times)),
        *titled("Results by entry month", month_table(months)),
        *titled(
            "Mean net pips per trade",
            interval_table(intervals, {name: s.counts.known for name, s in summaries.items()}, blocks),
        ),
        *titled("Models against rules", rule_comparison_table(comparisons, blocks)),
        *titled("Always long against always short", opposite_table(opposite)),
    ]


def rule_text() -> str:
    """Lato e orario dei segnali idonei di ogni regola."""

    def clock(time_of_day: int) -> str:
        return f"{time_of_day // HOUR_MS:02d}:{time_of_day % HOUR_MS // 60_000:02d}"

    return "; ".join(
        f"{rule}: {SIDES[outcome].name} on signals from {clock(start)} to {clock(end)}"
        for rule, (outcome, start, end) in SIMPLE_RULES.items()
    )


def analyse(p: Pipeline) -> tuple[list[str], list[str], list[str]]:
    """Problemi trovati, righe del campione e dei parametri, righe delle tabelle."""
    inputs = model_inputs(p)
    problems = input_problems(inputs) + session_problems(p.economic.sessions)
    if problems:
        return problems, [], []
    models, problems = replay_models(p, inputs)
    if problems:
        return problems, [], []
    shared = inputs[FAMILIES[0]]  # segnali e media a scadenza sono gli stessi per ogni modello
    rules = rule_series(p, shared, models[FAMILIES[0]])
    found = {family: one_lot_series(p, sim) for family, sim in models.items()} | rules
    problems = [problem for rule, series in rules.items() for problem in choice_problems(rule, series)]
    problems += curve_problems(found)
    if problems:
        return problems, [], []
    start, end = map(utc_end, ECONOMIC_BOUNDARIES)
    lowest_cost = float(p.economic.searchable_barriers.cost_pips[shared.rows].min())
    sample = [
        f"Sample: EUR/USD, {start} to {end} (UTC, end excluded), {len(shared.rows)} admitted signals, the same for "
        f"every series. The period has {total_weeks(ECONOMIC_BOUNDARIES)} calendar weeks.",
        "Exclusions: signals without an entry are not trades. Unknown outcomes count as entries, keep the position "
        "busy and make the total of their series unknown; they stay out of means and intervals.",
        f"Rules (UTC time of the signal, end excluded): {rule_text()}.",
        f"Parameters: {N_RESAMPLES} draws, seed {SEED}, calendar blocks of {BLOCK_WEEKS[0]}, {BLOCK_WEEKS[1]} and "
        f"{BLOCK_WEEKS[2]} weeks, one week being the reference. Expiry mean "
        f"{number(shared.expiry_mean.mean_pips, PIP_DIGITS)} pips, lowest estimated cost "
        f"{number(lowest_cost, PIP_DIGITS)} pips.",
    ]
    return [], sample, result_lines(p, found)


def main() -> int:
    started = time.perf_counter()
    metadata, p, stages, failed = start_economic_analysis()
    problems, sample, tables = (failed, [], []) if failed else analyse(p)
    if problems:
        print("\n".join(["Nessun file scritto:", *problems]), file=sys.stderr)
        return 1
    lines = [
        "# Issue 65: model strategies against simple rules",
        "",
        f"Revision {metadata['commit']}.",
        "Command: `uv run python scripts/rule_comparison.py`.",
        *sample,
        "Every series trades one lot from a free position, with the same ticks, thresholds, expiry, spread, "
        "commissions and rollovers. A rule always chooses its side on an eligible signal when the position is free, "
        "but the entry can still expire or be skipped; a model chooses a side only with a positive "
        "expected value. For the models every admitted signal is eligible.",
        "In the opportunity table, Skipped includes ties. Hours count only ordinary sessions inside the period; "
        "exceptional closures are not subtracted.",
        '"N/S" (not shown) marks a month with a single known trade, also when other outcomes of that month are '
        "unknown: its total and mean would be the result of that trade.",
        "Differences are model minus rule. Trades are not paired; both series use the same draws. In a draw without "
        "trades the mean is undefined and the total is zero. No correction for multiple comparisons.",
        "This analysis is retrospective and exploratory: the hour of the third rule was chosen because it had done "
        "well on these same data. The primary economic decision does not change.",
        f"Checks passed: {', '.join(s.id for s in stages)}; same signals and expiry mean for the three models; "
        "ordered and disjoint sessions; replayed model trades equal to the original ones in every column; rules on "
        "their side at every eligible signal with a free position and never outside the eligible signals.",
        "True by construction, so guards against programming errors and not evidence: curves ending at the sum of the "
        "known pips.",
        *tables,
    ]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f"scritto {OUTPUT.relative_to(PROJECT_ROOT)} in {time.perf_counter() - started:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
