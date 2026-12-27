"""Fasi S12-S14 della riconciliazione: regressione logistica, gradient boosting e rete neurale multistrato."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np

from forex_prediction import boosting as gradient_boosting
from forex_prediction import mlp as neural
from forex_prediction.boosting import DEPTHS, INITIAL_TOLERANCE, N_ESTIMATORS, select_configuration
from forex_prediction.brier import validation_report
from forex_prediction.logistic import C_VALUES, brier_table, select_c, write_predictions
from forex_prediction.outcomes import Outcome
from forex_prediction.reconcile.core import Stage, describe_differences, fmt

if TYPE_CHECKING:
    from pathlib import Path

    from forex_prediction.reconcile.pipeline import Pipeline


def logistic_problems(runs: dict, expected: dict) -> list[str]:
    """Anomalie della logistica che non sono confronti con i valori attesi: classi a zero nell'addestramento,
    segnali diversi tra le run, mancata convergenza, probabilità non finite o che non sommano a 1."""
    problems = []
    all_runs = [run for version_runs in runs.values() for run in version_runs]
    reference = np.concatenate([q.signal_ms for q in all_runs[0].quarters]) if all_runs else np.array([])
    for run in all_runs:
        where = f"{run.version}, C={run.c:g}"
        signals = np.concatenate([q.signal_ms for q in run.quarters])
        if len(signals) != expected["brier"]["signals"]:
            problems.append(f"{where}: {len(signals)} segnali invece di {expected['brier']['signals']}")
        if not np.array_equal(signals, reference):
            problems.append(f"{where}: segnali diversi da quelli della prima run")
        for q in run.quarters:
            at = f"{where}, confine {fmt(q.quarter_start_ms)[:10]}"
            if 0 in q.training.counts:
                problems.append(f"{at}: classe a zero nell'addestramento {list(q.training.counts)}")
            if not q.fit.converged:
                problems.append(f"{at}: non convergente ({q.fit.message})")
            pr = q.probabilities
            if not np.isfinite(pr).all():
                problems.append(f"{at}: probabilità non finite")
            elif len(pr) and np.abs(pr.sum(axis=1) - 1).max() > 1e-9:
                problems.append(
                    f"{at}: probabilità che non sommano a 1 (scarto {np.abs(pr.sum(axis=1) - 1).max():.3g})"
                )
    return problems


def boosting_problems(runs: dict, expected: dict) -> list[str]:
    """Anomalie del boosting che non sono confronti con i valori attesi: segnali diversi dal previsto o tra le
    run, classi a zero nell'addestramento, previsione iniziale oltre `INITIAL_TOLERANCE` dalle frequenze,
    probabilità non finite o che non sommano a 1. I trimestri condivisi da più iterazioni si controllano una volta."""
    problems = []
    all_runs = [run for version_runs in runs.values() for run in version_runs]
    reference = np.concatenate([q.signal_ms for q in all_runs[0].quarters]) if all_runs else np.array([])
    checked = set()
    for run in all_runs:
        where = f"{run.version}, profondità {run.depth}, {run.n_estimators} iterazioni"
        signals = np.concatenate([q.signal_ms for q in run.quarters])
        if len(signals) != expected["brier"]["signals"]:
            problems.append(f"{where}: {len(signals)} segnali invece di {expected['brier']['signals']}")
        if not np.array_equal(signals, reference):
            problems.append(f"{where}: segnali diversi da quelli della prima run")
        for q in run.quarters:
            at = f"{where}, confine {fmt(q.quarter_start_ms)[:10]}"
            if (
                run.version,
                run.depth,
                q.quarter_start_ms,
            ) not in checked:  # addestramento condiviso dalle tre iterazioni
                checked.add((run.version, run.depth, q.quarter_start_ms))
                head = f"{run.version}, profondità {run.depth}, confine {fmt(q.quarter_start_ms)[:10]}"
                if 0 in q.training.counts:
                    problems.append(f"{head}: classe a zero nell'addestramento {list(q.training.counts)}")
                gap = float(np.abs(q.initial - q.frequencies).max())
                if gap > INITIAL_TOLERANCE:
                    problems.append(
                        f"{head}: previsione iniziale lontana dalle frequenze di addestramento "
                        f"(scarto {gap:.3g}, tolleranza {INITIAL_TOLERANCE:g})"
                    )
            pr = q.probabilities[run.n_estimators]
            if not np.isfinite(pr).all():
                problems.append(f"{at}: probabilità non finite")
            elif len(pr) and np.abs(pr.sum(axis=1) - 1).max() > 1e-9:
                problems.append(
                    f"{at}: probabilità che non sommano a 1 (scarto {np.abs(pr.sum(axis=1) - 1).max():.3g})"
                )
    return problems


def mlp_problems(validation: neural.MLPValidation, expected: dict) -> list[str]:
    """Anomalie della MLP che non sono confronti con i valori attesi: segnali diversi dal previsto o tra le run,
    classi a zero nell'addestramento, probabilità non finite o che non sommano a 1, durate incoerenti con i
    prolungamenti. Le durate di una combinazione devono essere `FIRST_EPOCHS` più una durata doppia per ogni
    `Extension` che ha prolungato: una durata in più o una autorizzata e mancante è un'anomalia.
    I trimestri condivisi dalle durate di una combinazione si controllano una volta."""
    problems = []
    all_runs = [run for version_runs in validation.runs.values() for run in version_runs]
    reference = np.concatenate([q.signal_ms for q in all_runs[0].quarters]) if all_runs else np.array([])
    checked = set()
    durations: dict[tuple[str, int], list[int]] = {}
    for run in all_runs:
        where = f"{run.version}, {run.hidden} neuroni, {run.epochs} epoche"
        durations.setdefault((run.version, run.hidden), []).append(run.epochs)
        signals = np.concatenate([q.signal_ms for q in run.quarters])
        if len(signals) != expected["brier"]["signals"]:
            problems.append(f"{where}: {len(signals)} segnali invece di {expected['brier']['signals']}")
        if not np.array_equal(signals, reference):
            problems.append(f"{where}: segnali diversi da quelli della prima run")
        for q in run.quarters:
            at = f"{where}, confine {fmt(q.quarter_start_ms)[:10]}"
            if (run.version, run.hidden, q.quarter_start_ms) not in checked:  # addestramento condiviso dalle durate
                checked.add((run.version, run.hidden, q.quarter_start_ms))
                if 0 in q.training.counts:
                    problems.append(
                        f"{run.version}, {run.hidden} neuroni, confine {fmt(q.quarter_start_ms)[:10]}: "
                        f"classe a zero nell'addestramento {list(q.training.counts)}"
                    )
            pr = q.probabilities[run.epochs]
            if not np.isfinite(pr).all():
                problems.append(f"{at}: probabilità non finite")
            elif len(pr) and np.abs(pr.sum(axis=1) - 1).max() > 1e-9:
                problems.append(
                    f"{at}: probabilità che non sommano a 1 (scarto {np.abs(pr.sum(axis=1) - 1).max():.3g})"
                )
    for (version, hidden), observed in durations.items():
        authorized = list(neural.FIRST_EPOCHS) + [
            2 * e.checkpoint for e in validation.extensions.get(version, []) if e.hidden == hidden and e.extended
        ]
        where = f"{version}, {hidden} neuroni"
        problems += [
            f"{where}: durata di {d} epoche valutata ma non autorizzata da un prolungamento"
            for d in observed
            if d not in authorized
        ]
        problems += [
            f"{where}: durata di {d} epoche autorizzata ma non valutata" for d in authorized if d not in observed
        ]
    return problems


def training_comparison(at: str, trainings: list, expected: dict) -> tuple[list[str], list, list]:
    """Etichette, conteggi osservati e attesi (esempi e tre esiti per confine) di una successione di addestramenti.

    `at` apre ogni etichetta; `expected` ha le chiavi `n` e `counts` di `expected_issue2.json`.
    """
    labels, got, exp = [], [], []
    for i, t in enumerate(trainings):
        label = f"{at}, confine {i + 1}"
        labels += [f"{label}: esempi", *(f"{label}: {o.name}" for o in (Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY))]
        got += [t.n, *t.counts]
        exp += [expected["n"][i], *expected["counts"][i]]
    return labels, got, exp


def model_stages(
    p: Pipeline,
    expected: dict,
    predictions: Path | None = None,
    boosting_predictions: Path | None = None,
    mlp_predictions: Path | None = None,
) -> list[Callable[[], Stage]]:
    def s12() -> Stage:
        name = "Regressione logistica: addestramenti, convergenza, Brier trimestrali, scelta di C"
        exp_text = (
            "addestramenti = S8 e trend, segnali identici, tutte convergenti, Brier e C attesi, probabilità valide"
        )
        try:
            runs = p.logistic
        except (
            RuntimeError,
            ValueError,
        ) as err:  # RuntimeError: ConvergenceFailure, versioni delle librerie, warning inatteso
            message = str(err)  # `err` sparisce all'uscita dell'except: il dettaglio usa il testo già copiato
            return Stage("S12", name, exp_text, f"{type(err).__name__}: {message}", False, lambda: message)
        lg = expected["logistic"]
        training = {"base": expected["training"], "trend": expected["training_trend"]}
        labels, got, exp = [], [], []
        for version, version_runs in runs.items():
            for run in version_runs:
                part = training_comparison(
                    f"addestramento {version} C={run.c:g}", [q.training for q in run.quarters], training[version]
                )
                for target, values in zip((labels, got, exp), part):
                    target += values
        for version, version_runs in runs.items():
            labels += [f"Brier {version} C={c:g}" for c in C_VALUES]
            got += [round(run.brier, 5) for run in version_runs]
            exp += list(lg["brier"][version])
        for version, version_runs in runs.items():
            labels.append(f"C scelta {version}")
            got.append(select_c(version_runs).c)
            exp.append(lg["selected_c"][version])
        problems = logistic_problems(runs, expected)
        ok = got == exp and not problems and list(runs) == ["base", "trend"]
        reference, reference_overall = validation_report(p.outcomes)
        table = brier_table(runs, reference, reference_overall)
        if predictions is not None and ok:
            write_predictions(runs, predictions)  # solo previsioni verificate: se S12 fallisce il file precedente resta
        retried = [
            f"  {run.version}, C={run.c:g}, confine {fmt(q.quarter_start_ms)[:10]}: {q.fit.attempts} tentativi, "
            f"{q.fit.n_iter} iterazioni, {q.fit.message}"
            for version_runs in runs.values()
            for run in version_runs
            for q in run.quarters
            if q.fit.attempts > 1
        ]

        def detail() -> str:
            lines = describe_differences(labels, got, exp, limit=len(labels)) + problems + ["", table]
            lines.append(
                "Configurazioni non convergenti al primo tentativo:"
                if retried
                else "Tutte le configurazioni convergono al primo tentativo."
            )
            return "\n".join(lines + retried)

        brier = {v: [round(r.brier, 5) for r in rs] for v, rs in runs.items()}
        chosen = {v: select_c(rs).c for v, rs in runs.items()}
        return Stage(
            "S12",
            name,
            f"{exp_text}; Brier {lg['brier']}, C {lg['selected_c']}",
            f"Brier {brier}, C {chosen}; anomalie {len(problems)}",
            ok,
            detail,
            report="## Regressione logistica multinomiale\n\n" + table,
        )

    def s13() -> Stage:
        name = (
            "Gradient boosting: addestramenti, previsione iniziale, Brier trimestrali, "
            "scelta di profondità e iterazioni"
        )
        exp_text = (
            "addestramenti = S8 e trend, segnali identici, previsione iniziale = frequenze, "
            "Brier e configurazioni attesi, probabilità valide"
        )
        try:
            runs = p.boosting
        except (RuntimeError, ValueError) as err:  # RuntimeError: versioni delle librerie, warning inatteso
            message = str(err)  # `err` sparisce all'uscita dell'except: il dettaglio usa il testo già copiato
            return Stage("S13", name, exp_text, f"{type(err).__name__}: {message}", False, lambda: message)
        bg = expected["boosting"]
        training = {"base": expected["training"], "trend": expected["training_trend"]}
        labels, got, exp = [], [], []
        for (
            version,
            version_runs,
        ) in runs.items():  # tutte le profondità condividono l'addestramento: basta la prima run
            part = training_comparison(
                f"addestramento {version}", [q.training for q in version_runs[0].quarters], training[version]
            )
            for target, values in zip((labels, got, exp), part):
                target += values
        for version, version_runs in runs.items():
            labels += [f"Brier {version} profondità {run.depth}, {run.n_estimators} iterazioni" for run in version_runs]
            got += [round(run.brier, 5) for run in version_runs]
            exp += [b for row in bg["brier"][version] for b in row]
        chosen = {v: select_configuration(rs) for v, rs in runs.items()}
        for version, run in chosen.items():
            labels.append(f"configurazione scelta {version}")
            got.append([run.depth, run.n_estimators])
            exp.append(bg["selected"][version])
        problems = boosting_problems(runs, expected)
        grid = [(d, k) for d in DEPTHS for k in N_ESTIMATORS]
        shape_ok = list(runs) == ["base", "trend"] and all(
            [(r.depth, r.n_estimators) for r in rs] == grid for rs in runs.values()
        )
        ok = got == exp and not problems and shape_ok
        reference, reference_overall = validation_report(p.outcomes)
        table = gradient_boosting.brier_table(runs, reference, reference_overall)
        if boosting_predictions is not None and ok:
            gradient_boosting.write_predictions(runs, boosting_predictions)  # solo previsioni verificate

        def detail() -> str:
            lines = describe_differences(labels, got, exp, limit=len(labels)) + problems
            if not shape_ok:
                lines.append(f"versioni {list(runs)} o configurazioni per versione diverse da base e trend con {grid}")
            return "\n".join(lines + ["", table])

        brier = {v: [round(r.brier, 5) for r in rs] for v, rs in runs.items()}
        picked = {v: [run.depth, run.n_estimators] for v, run in chosen.items()}
        return Stage(
            "S13",
            name,
            f"{exp_text}; Brier {bg['brier']}, scelte {bg['selected']}",
            f"Brier {brier}, scelte {picked}; anomalie {len(problems)}",
            ok,
            detail,
            report="## Gradient boosting ad alberi\n\n" + table,
        )

    def s14() -> Stage:
        name = "MLP: addestramenti, durate e prolungamenti, Brier trimestrali, scelta di neuroni ed epoche"
        exp_text = (
            "addestramenti = S8 e trend, segnali identici, durate coerenti con i prolungamenti, "
            "Brier e configurazioni attesi, probabilità valide"
        )
        try:
            validation = p.mlp
        except (RuntimeError, ValueError) as err:  # RuntimeError: versioni delle librerie, parametri non finiti
            message = str(err)  # `err` sparisce all'uscita dell'except: il dettaglio usa il testo già copiato
            return Stage("S14", name, exp_text, f"{type(err).__name__}: {message}", False, lambda: message)
        runs = validation.runs
        # senza la chiave `mlp` (prima esecuzione) gli attesi valgono None: la fase fallisce ma mostra la tabella
        ml = expected.get("mlp", {})
        exp_epochs, exp_brier, exp_selected = ml.get("epochs", {}), ml.get("brier", {}), ml.get("selected", {})
        training = {"base": expected["training"], "trend": expected["training_trend"]}
        labels, got, exp = [], [], []
        for version, version_runs in runs.items():  # stessi addestramenti per neuroni e durate: basta la prima run
            part = training_comparison(
                f"addestramento {version}", [q.training for q in version_runs[0].quarters], training[version]
            )
            for target, values in zip((labels, got, exp), part):
                target += values
        combinations = {
            v: {h: [r for r in rs if r.hidden == h] for h in dict.fromkeys(r.hidden for r in rs)}
            for v, rs in runs.items()
        }
        for version, by_hidden in combinations.items():
            for hidden, combination in by_hidden.items():
                labels.append(f"durate {version} {hidden} neuroni")
                got.append([r.epochs for r in combination])
                exp.append(exp_epochs.get(version, {}).get(str(hidden)))
        for version, by_hidden in combinations.items():
            for hidden, combination in by_hidden.items():
                e_epochs = exp_epochs.get(version, {}).get(str(hidden)) or []
                e_brier = exp_brier.get(version, {}).get(str(hidden)) or []
                expected_by_epochs = dict(zip(e_epochs, e_brier))
                observed_by_epochs = {r.epochs: round(r.brier, 5) for r in combination}
                for epochs in [*observed_by_epochs, *(e for e in expected_by_epochs if e not in observed_by_epochs)]:
                    labels.append(f"Brier {version} {hidden} neuroni, {epochs} epoche")
                    got.append(observed_by_epochs.get(epochs))
                    exp.append(expected_by_epochs.get(epochs))
        chosen = {v: neural.select_configuration(rs) for v, rs in runs.items()}
        for version, run in chosen.items():
            labels.append(f"configurazione scelta {version}")
            got.append([run.hidden, run.epochs])
            exp.append(exp_selected.get(version))
        problems = mlp_problems(validation, expected)
        shape_ok = list(runs) == ["base", "trend"] and all(
            list(by_hidden) == list(neural.HIDDEN_SIZES)
            and all(
                [r.epochs for r in c][: len(neural.FIRST_EPOCHS)] == list(neural.FIRST_EPOCHS)
                for c in by_hidden.values()
            )
            for by_hidden in combinations.values()
        )
        ok = got == exp and not problems and shape_ok
        reference, reference_overall = validation_report(p.outcomes)
        table = neural.brier_table(validation, reference, reference_overall)
        if mlp_predictions is not None and ok:
            neural.write_predictions(validation, mlp_predictions)  # solo previsioni verificate

        def detail() -> str:
            lines = describe_differences(labels, got, exp, limit=len(labels)) + problems
            if "mlp" not in expected:
                lines.append("valori attesi della MLP assenti da expected_issue2.json (chiave `mlp`)")
            if not shape_ok:
                lines.append(
                    f"versioni {list(runs)}, neuroni o prime durate diverse da base e trend con "
                    f"{list(neural.HIDDEN_SIZES)} neuroni e {list(neural.FIRST_EPOCHS)} epoche"
                )
            return "\n".join(lines + ["", table])

        brier = {
            v: {h: [round(r.brier, 5) for r in c] for h, c in by_hidden.items()}
            for v, by_hidden in combinations.items()
        }
        picked = {v: [run.hidden, run.epochs] for v, run in chosen.items()}
        return Stage(
            "S14",
            name,
            f"{exp_text}; Brier {exp_brier}, scelte {exp_selected}",
            f"Brier {brier}, scelte {picked}; anomalie {len(problems)}",
            ok,
            detail,
            report="## Rete neurale multistrato\n\n" + table,
        )

    return [s12, s13, s14]
