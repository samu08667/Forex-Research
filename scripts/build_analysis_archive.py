"""Scrive l'archivio privato di previsioni e trade dei ticket #58-#66 (`forex_prediction.analysis_archive`).

Apre la `Pipeline` con la cache degli addestramenti, forma le due tabelle e ne ricalcola conteggi, Brier, pip netti
medi e saldi: se uno non è quello di `tests/expected_issue2.json` stampa le differenze ed esce con 1 senza scrivere.
Altrimenti scrive `artifacts/analysis/forecasts.parquet` e `trades.parquet`, fuori da git, e stampa i conteggi e i
Brier senza valore registrato, da confrontare a mano con `docs/research/predictive-comparisons.md`. Solo aggregati.

Uso: `uv run python scripts/build_analysis_archive.py`
"""

import json
import sys

import numpy as np

from forex_prediction.account import INITIAL_BALANCE_EUR, Decision
from forex_prediction.analysis_archive import (
    ECONOMIC,
    FORECASTS,
    PREDICTIVE,
    TRADES,
    VALIDATION,
    Columns,
    archive_metadata,
    build_tables,
    write_archive,
)
from forex_prediction.brier import signal_errors
from forex_prediction.parallel import training_workers
from forex_prediction.paths import DATASET_DIR, EXPECTED_ISSUE2
from forex_prediction.predictive_comparisons import BAND, OVERALL
from forex_prediction.predictive_test import REFERENCE_KEYS
from forex_prediction.reconcile import Pipeline
from forex_prediction.reconcile.core import rounded
from forex_prediction.training_cache import default_cache_root
from forex_prediction.validation_simulations import SIMULATIONS, ExecutedTrades, period_counts
from forex_prediction.version_choice import FAMILIES
from forex_prediction.walkforward import VERSIONS


def forecast_values(forecasts: Columns) -> dict[str, object]:
    """Per periodo e previsore i tre esiti contati nella tabella e il Brier medio a 5 decimali."""
    found: dict[str, object] = {}
    for period in (VALIDATION, PREDICTIVE, ECONOMIC):
        for name in np.unique(forecasts["forecast"][forecasts["period"] == period]).tolist():
            rows = (forecasts["period"] == period) & (forecasts["forecast"] == name)
            labels = forecasts["outcome"][rows]
            probabilities = np.column_stack([forecasts[c][rows] for c in ("p_upper", "p_lower", "p_expiry")])
            found[f"{period} {name}: esiti"] = np.bincount(labels, minlength=3).tolist()
            found[f"{period} {name}: Brier"] = rounded(signal_errors(probabilities, labels).mean())
    return found


def trade_values(trades: Columns) -> dict[str, object]:
    """Per serie, in totale e per confine, `[ingressi, conosciuti, sconosciuti]` e pip netti medi; saldo del conto."""
    found: dict[str, object] = {}
    entered = trades["decision"] == Decision.ENTERED
    for period in (VALIDATION, ECONOMIC):
        for family in FAMILIES:
            for simulation in SIMULATIONS:
                series = f"{period} {family} {simulation}"
                own = (trades["period"] == period) & (trades["family"] == family) & (trades["simulation"] == simulation)
                parts = [own & (trades["boundary_ms"] == b) for b in np.unique(trades["boundary_ms"][own])]
                labels = [f"trimestre {k + 1}" for k in range(len(parts))]
                for label, rows in [("totale", own), *zip(labels, parts)]:
                    executed = rows & entered
                    c = period_counts(ExecutedTrades(trades["entry_ms"][executed], trades["net_pips"][executed]))
                    found[f"{series} {label}: ingressi"] = [c.entries, c.known, c.unknown]
                    found[f"{series} {label}: media"] = rounded(c.mean_net_pips, 4)
                if simulation == "account":
                    balance = INITIAL_BALANCE_EUR + trades["net_eur"][own & trades["known"]].sum()
                    found[f"{series}: saldo"] = rounded(balance, 2)
    return found


def registered_values(expected: dict) -> dict[str, object]:
    """I valori di `expected_issue2.json` con le etichette di `forecast_values` e `trade_values`.

    Il Brier di validazione di una famiglia e versione è il minimo della sua griglia, la configurazione selezionata.
    Il riferimento per fascia oraria in validazione e i Brier economici non sono registrati: `main` li stampa come tali.
    """
    found: dict[str, object] = {f"{VALIDATION} {OVERALL}: Brier": expected["brier"]["total"]}
    keys = [OVERALL, BAND]
    for family in FAMILIES:
        for version in VERSIONS:
            grid = expected[family]["brier"][version]
            key = family if expected["trend_choice"]["chosen"][family] == version else f"{family} {version}"
            keys.append(key)
            found[f"{VALIDATION} {key}: Brier"] = float(np.min(list(grid.values()) if isinstance(grid, dict) else grid))
    names = dict(zip(REFERENCE_KEYS, (OVERALL, BAND)))
    for key, brier in expected["predictive_ranking"]["brier"].items():
        found[f"{PREDICTIVE} {names.get(key, key)}: Brier"] = brier
    for period, models, outcomes in (
        (VALIDATION, keys, expected["experiment"]["totals"]["outcomes"]),
        (PREDICTIVE, keys, expected["predictive_signals"]["counts"]["outcomes"]),
        (ECONOMIC, (*FAMILIES, OVERALL, BAND), expected["economic_signals"]["counts"]["outcomes"]),
    ):
        found |= {f"{period} {key}: esiti": outcomes for key in models}
    for period, section in ((VALIDATION, "simulations"), (ECONOMIC, "economic_simulations")):
        for family, counts in expected[section].items():
            for simulation in SIMULATIONS:
                series, block = f"{period} {family} {simulation}", counts[simulation]
                quarters = block.get("quarters", [block["total"]])  # il test economico è un solo periodo
                rows = [("totale", block["total"]), *((f"trimestre {k + 1}", r) for k, r in enumerate(quarters))]
                for label, (entries, known, unknown, mean) in rows:
                    found[f"{series} {label}: ingressi"] = [entries, known, unknown]
                    found[f"{series} {label}: media"] = mean
            found[f"{period} {family} account: saldo"] = counts["account"]["balance_eur"]
    return found


def main() -> int:
    if not (DATASET_DIR / "manifest.json").is_file():
        print(f"dataset assente in {DATASET_DIR}: i dati sono privati e non inclusi in questa copia", file=sys.stderr)
        return 1
    metadata = archive_metadata()
    forecasts, trades = build_tables(Pipeline(DATASET_DIR, cache_root=default_cache_root(), workers=training_workers()))
    observed = forecast_values(forecasts) | trade_values(trades)
    registered = registered_values(json.loads(EXPECTED_ISSUE2.read_text(encoding="utf-8")))
    different = [label for label, value in registered.items() if observed.get(label) != value]
    if different:
        print("archivio non scritto, valori diversi da quelli registrati:", file=sys.stderr)
        for label in different:
            print(f"  {label}: osservato {observed.get(label)}, registrato {registered[label]}", file=sys.stderr)
        return 1
    write_archive(FORECASTS, forecasts, metadata)
    write_archive(TRADES, trades, metadata)
    for label, value in observed.items():
        if label not in registered:
            print(f"{label} {value} (non registrato)")
        elif isinstance(value, list):
            print(f"{label} {value}")
    print(f"{len(registered)} valori uguali a quelli registrati; commit {metadata['commit']}")
    for path, columns in ((FORECASTS, forecasts), (TRADES, trades)):
        print(f"scritto {path.name}: {len(columns['signal_ms'])} righe")
    return 0


if __name__ == "__main__":
    sys.exit(main())
