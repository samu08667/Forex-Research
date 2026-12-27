"""Riga di comando `forex-issue2`: concatena le fasi dei gruppi, stampa l'esito e scrive il rapporto."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Sequence

from forex_prediction.parallel import training_workers
from forex_prediction.paths import (
    DATASET_DIR,
    EXPECTED_ISSUE2,
    PREDICTIONS_BOOSTING,
    PREDICTIONS_LOGISTIC,
    PREDICTIONS_MLP,
    REPORT_ISSUE2,
)
from forex_prediction.reconcile.core import Stage, run_stages
from forex_prediction.reconcile.data import data_stages
from forex_prediction.reconcile.economic import economic_stages
from forex_prediction.reconcile.economic_test import economic_test_stages
from forex_prediction.reconcile.experiment import experiment_stages
from forex_prediction.reconcile.models import model_stages
from forex_prediction.reconcile.period_replay import period_replay_stages
from forex_prediction.reconcile.pipeline import Pipeline
from forex_prediction.reconcile.predictive import predictive_stages
from forex_prediction.reconcile.references import reference_stages
from forex_prediction.reconcile.replay import replay_stages
from forex_prediction.reconcile.signals import signal_stages
from forex_prediction.reconcile.trading import trade_stages
from forex_prediction.reconcile.version import variants_report, version_stages
from forex_prediction.training_cache import NO_CACHE_ENV, cache_refresh, default_cache_root


def default_stages(
    p: Pipeline,
    expected: dict,
    predictions: Path | None = None,
    boosting_predictions: Path | None = None,
    mlp_predictions: Path | None = None,
) -> list[Callable[[], Stage]]:
    return [
        *data_stages(p, expected),
        *signal_stages(p, expected),
        *reference_stages(p, expected),
        *model_stages(p, expected, predictions, boosting_predictions, mlp_predictions),
        *trade_stages(p, expected),
        *version_stages(p, expected),
        *replay_stages(p, expected),
        *economic_stages(p, expected),
        *predictive_stages(p, expected),
        *economic_test_stages(p, expected),
        *period_replay_stages(p, expected),
        *experiment_stages(p, expected),
    ]


# Ticket coperti dalla riconciliazione: per aggiungerne uno basta aggiungere il suo numero (ADR 0017, decisione 3).
ISSUES: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 44)


def report_title(issues: Sequence[int] = ISSUES) -> str:
    """Titolo del rapporto, senza il `# `: «Riconciliazione issue #2, #3 e #4»."""
    tags = [f"#{n}" for n in issues]
    listed = tags[0] if len(tags) == 1 else f"{', '.join(tags[:-1])} e {tags[-1]}"
    return f"Riconciliazione issue {listed}"


def format_report(stages: list[Stage]) -> str:
    rows = ["| Fase | Controllo | Atteso | Osservato | Esito |", "| --- | --- | --- | --- | --- |"]
    rows += [f"| {s.id} | {s.name} | {s.expected} | {s.observed} | {'OK' if s.ok else 'DISCORDANZA'} |" for s in stages]
    extra = "".join(f"\n{s.report}\n" for s in stages if s.report)
    return f"# {report_title()}\n\n" + "\n".join(rows) + "\n" + extra


def build_parser() -> argparse.ArgumentParser:
    """Opzioni di `forex-issue2`; i predefiniti partono dalla cartella del progetto (modulo `paths`)."""
    parser = argparse.ArgumentParser(prog="forex-issue2")
    sub = parser.add_subparsers(dest="command", required=True)
    ing = sub.add_parser("ingest", help="disabilitato in questa copia: l'archivio sorgente è privato")
    ing.add_argument("--archive", type=Path, default=None)
    ing.add_argument("--dataset", type=Path, default=DATASET_DIR)
    train = sub.add_parser("train", help="addestra da zero tutti i modelli e rinnova la cache (ADR 0028)")
    train.add_argument("--dataset", type=Path, default=DATASET_DIR)
    rec = sub.add_parser("reconcile", help="scala di controlli dai tick al Brier dei due riferimenti")
    rec.add_argument("--dataset", type=Path, default=DATASET_DIR)
    rec.add_argument("--archive", type=Path, default=None, help="abilita il controllo della sorgente in S0")
    rec.add_argument("--expected", type=Path, default=EXPECTED_ISSUE2)
    rec.add_argument("--report", type=Path, default=REPORT_ISSUE2)
    rec.add_argument(
        "--predictions",
        type=Path,
        default=PREDICTIONS_LOGISTIC,
        help="parquet delle probabilità della logistica scritto da S12",
    )
    rec.add_argument(
        "--boosting-predictions",
        type=Path,
        default=PREDICTIONS_BOOSTING,
        help="parquet delle probabilità del boosting scritto da S13",
    )
    rec.add_argument(
        "--mlp-predictions",
        type=Path,
        default=PREDICTIONS_MLP,
        help="parquet delle probabilità della MLP scritto da S14",
    )
    rec.add_argument("--continue", dest="keep_going", action="store_true", help="non si ferma alla prima discordanza")
    rec.add_argument("--explain", metavar="Sn", help="stampa il dettaglio completo della fase indicata")
    rec.add_argument("--variants", action="store_true", help="prova le regole alternative per S5, S7, S17 e S20")
    return parser


def train_cache(dataset: Path) -> int:
    """Addestra da zero le famiglie della cache e ne riscrive le voci; 1 se `FOREX_NO_CACHE` tiene spenta la cache."""
    root = default_cache_root()
    if root is None:
        print(f"{NO_CACHE_ENV} è attiva: train scrive la cache e non può girare con la cache spenta", file=sys.stderr)
        return 1
    Pipeline(dataset, cache_root=root, cache_refresh=True, workers=training_workers()).train_families()
    return 0


def main(argv: list[str] | None = None, stages_factory: Callable[[argparse.Namespace], list] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):  # la console di Windows non è UTF-8: «→» della tabella della MLP
        sys.stdout.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)

    if args.command == "ingest":
        from forex_prediction.ingest import main as ingest_main

        return ingest_main(
            (["--archive", str(args.archive)] if args.archive else []) + ["--dataset", str(args.dataset)]
        )

    if args.command == "train":
        return train_cache(args.dataset)

    expected = json.loads(args.expected.read_text(encoding="utf-8")) if stages_factory is None else {}
    pipeline = (
        Pipeline(
            args.dataset,
            args.archive,
            cache_root=default_cache_root(),
            cache_refresh=cache_refresh(),
            workers=training_workers(),
        )
        if stages_factory is None
        else None
    )
    callables = (
        stages_factory(args)
        if stages_factory
        else default_stages(pipeline, expected, args.predictions, args.boosting_predictions, args.mlp_predictions)
    )
    stages = run_stages(callables, stop_at_first=not args.keep_going and not args.explain, until=args.explain)
    for s in stages:
        print(f"{s.id} {'OK ' if s.ok else 'FAIL'} {s.name}")
    failed = next((s for s in stages if not s.ok), None)
    if failed:
        print(
            f"\nPrimo scostamento: {failed.id} {failed.name}\n"
            f"  atteso:    {failed.expected}\n  osservato: {failed.observed}\n"
        )
        print(failed.drilldown())
    if args.explain:
        target = next((s for s in stages if s.id == args.explain), None)
        if target is not None and target is not failed:
            print(f"\nDettaglio {target.id}:\n{target.drilldown()}")
    if args.variants and pipeline is not None:
        print("\n" + variants_report(pipeline, expected))
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(format_report(stages), encoding="utf-8")
    if not failed and len(stages) == len(callables):
        print("\nTutte le fasi coincidono con i valori attesi.")
    return 1 if failed else 0
