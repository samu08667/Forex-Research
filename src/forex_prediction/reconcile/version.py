"""Fase S17 della riconciliazione e varianti di `--variants`: confronti appaiati, scelta della versione."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import numpy as np

from forex_prediction import mlp as neural
from forex_prediction import version_choice
from forex_prediction.outcomes import compute_outcomes_at
from forex_prediction.reconcile.core import M15, Stage, describe_differences, duration_rows, interval_rows, per_quarter
from forex_prediction.reconcile.economic import pip_variants
from forex_prediction.version_choice import FAMILIES, PairedScores, TrendChoice, candidates_table, comparisons
from forex_prediction.windows import WindowRule

if TYPE_CHECKING:
    from forex_prediction.reconcile.pipeline import Pipeline


def trend_choice_problems(
    scores: PairedScores,
    logistic: dict[str, list],
    boosting: dict[str, list],
    mlp: neural.MLPValidation,
) -> list[str]:
    """Anomalie dei confronti appaiati che non sono confronti con i valori attesi.

    Ogni run di ogni famiglia (non solo quella selezionata) deve avere i segnali di validazione delle serie.
    La media di ogni serie modello meno riferimento deve valere il Brier medio della run selezionata
    (`FamilyScores.mean`, scelta in `paired_scores`) meno il Brier medio del riferimento sugli stessi segnali,
    con scarto al più 1e-12.
    """
    problems = []
    runs = {
        "logistic": [(f"{r.version}, C={r.c:g}", r) for rs in logistic.values() for r in rs],
        "boosting": [
            (f"{r.version}, profondità {r.depth}, {r.n_estimators} iterazioni", r)
            for rs in boosting.values()
            for r in rs
        ],
        "mlp": [(f"{r.version}, {r.hidden} neuroni, {r.epochs} epoche", r) for rs in mlp.runs.values() for r in rs],
    }
    for family, family_runs in runs.items():
        for where, run in family_runs:
            if not np.array_equal(np.concatenate([q.signal_ms for q in run.quarters]), scores.signal_ms):
                problems.append(f"{family} {where}: segnali diversi da quelli di validazione")
    series = comparisons(scores)
    reference_mean = float(scores.reference.mean())
    for family, family_scores in scores.families.items():
        for version, brier in family_scores.mean.items():
            observed = float(series[f"{family} {version} − riferimento"].mean())
            expected = brier - reference_mean
            if abs(observed - expected) > 1e-12:
                problems.append(
                    f"{family} {version}: media del Brier meno il riferimento {observed:.12f} "
                    f"invece di {expected:.12f} (Brier della run selezionata meno quello del riferimento)"
                )
    return problems


def version_stages(p: Pipeline, expected: dict) -> list[Callable[[], Stage]]:
    def s17() -> Stage:
        name = "Scelta della versione per famiglia: confronti appaiati, durata dei blocchi, intervalli"
        exp_text = (
            "stessi segnali nelle nove serie, medie = Brier delle run, blocchi, verifiche, intervalli e scelte attesi"
        )
        try:
            choice, problems = p.trend_choice, p.trend_problems
        except (RuntimeError, ValueError) as err:  # ValueError: run con segnali o etichette diversi (`paired_scores`)
            message = str(err)  # `err` sparisce all'uscita dell'except: il dettaglio usa il testo già copiato
            return Stage("S17", name, exp_text, f"{type(err).__name__}: {message}", False, lambda: message)
        # senza la chiave `trend_choice` (prima esecuzione) gli attesi valgono None: la fase fallisce ma mostra
        # la tabella
        tc = expected.get("trend_choice", {})
        labels, got, exp = duration_rows(choice.duration, tc, 5)
        for family, candidate in choice.candidates.items():
            rows = interval_rows(family, candidate.intervals, tc.get("intervals", {}).get(family, []), 5)
            labels, got, exp = labels + rows[0], got + rows[1], exp + rows[2]
        for family, candidate in choice.candidates.items():
            labels.append(f"scelta {family}")
            got.append(candidate.version)
            exp.append(tc.get("chosen", {}).get(family))
        for family, candidate in choice.candidates.items():
            labels.append(f"note {family} (dipende dalla durata, confronto incompleto)")
            got.append([candidate.duration_dependent, candidate.incomplete])
            exp.append(tc.get("notes", {}).get(family))
        ok = got == exp and not problems
        table = candidates_table(choice)

        def detail() -> str:
            lines = describe_differences(labels, got, exp, limit=len(labels)) + problems
            if "trend_choice" not in expected:
                lines.append(
                    "valori attesi della scelta del trend assenti da expected_issue2.json (chiave `trend_choice`)"
                )
            return "\n".join(lines + ["", table])

        chosen = {family: c.version for family, c in choice.candidates.items()}
        return Stage(
            "S17",
            name,
            f"{exp_text}; durate {tc.get('durations')}, scelte {tc.get('chosen')}",
            f"durate {list(choice.duration.durations)}, scelte {chosen}; anomalie {len(problems)}",
            ok,
            detail,
            report="## Scelta della versione per famiglia\n\n" + table,
        )

    return [s17]


def trend_variants(p: Pipeline) -> str:
    """Scelta di ogni famiglia con la regola adottata e con le due varianti dell'ADR 0009 (decisioni 3 e 7).

    Solo da riportare: la regola adottata resta quella dell'ADR e non cambia per l'esito delle varianti.
    Accanto alla scelta di ogni famiglia sta il limite inferiore dell'intervallo (uno per durata in gioco,
    5 decimali), per vedere quanto si avvicina a 0.
    """

    def summary(choice: TrendChoice) -> str:
        picks = ", ".join(
            f"{family} {c.version} (limite inferiore {', '.join(f'{i.lower:.5f}' for i in c.intervals)})"
            for family, c in choice.candidates.items()
        )
        return f"{picks}; durate {', '.join(str(d) for d in choice.duration.durations)}"

    adopted = p.trend_choice
    lines = [
        "Varianti per la scelta del trend (S17), solo da riportare: la regola adottata resta quella dell'ADR 0009",
        f"  adottata: {summary(adopted)}",
    ]
    variants = (
        ("D3 media del trimestre nei contributi", {"quarter_mean": True}),
        ("D7 ricampionamento per trimestre", {"stratified": True}),
    )
    for name, options in variants:
        alternative = version_choice.trend_choice(p.paired_scores, **options)
        changed = [f for f in FAMILIES if alternative.candidates[f].version != adopted.candidates[f].version]
        if alternative.duration.durations != adopted.duration.durations:
            changed.append("durate")
        mark = f"<- cambia: {', '.join(changed)}" if changed else "<- nessun cambio"
        lines.append(f"  {name}: {summary(alternative)}  {mark}")
    return "\n".join(lines)


def variants_report(p: Pipeline, expected: dict) -> str:
    """Rilancia S5 e S7 con regole alternative e indica quale riproduce i valori attesi; riporta le varianti di S17
    e di S20."""
    lines = [
        "Varianti per le finestre (S5): finestre con prezzi insufficienti, atteso "
        f"{expected['windows']['insufficient']} {expected['windows']['insufficient_by_period']}"
    ]
    rules = {
        "A solo tick": WindowRule(start_close_matches_broker=False, internal_bars_match_broker=False),
        "B + chiusura iniziale = broker": WindowRule(internal_bars_match_broker=False),
        "C + quattro quotazioni di ogni barra (adottata)": WindowRule(),
    }
    for name, rule in rules.items():
        t = p.table(rule)
        bad = t.ordinary & ~t.price_ok
        lines.append(f"  {name}: {int(bad.sum())} usabili {int(t.usable.sum())}")
    lines.append(f"Varianti per il tocco (S7): esiti per trimestre, atteso {expected['outcomes']}")
    adm = p.cands.reasons == 0
    t_adm = p.cands.signal_ms[adm]
    mid2 = p.c15.close_mid2[(t_adm - M15 - int(p.c15.start_ms[0])) // M15]
    dist = p.cands.thresholds.distance_pips[adm]
    for name, inclusive in (("soglia raggiunta (adottata)", True), ("soglia oltrepassata", False)):
        o = compute_outcomes_at(p.ticks, t_adm, mid2, dist, inclusive=inclusive)
        got = [[per_quarter(o.signal_ms, o.outcome == k)[i] for k in (0, 1, 2)] for i in range(4)]
        lines.append(f"  {name}: {got}" + ("  <- riproduce" if got == expected["outcomes"] else ""))
    lines.append(trend_variants(p))
    lines.append(pip_variants(p))
    return "\n".join(lines)
