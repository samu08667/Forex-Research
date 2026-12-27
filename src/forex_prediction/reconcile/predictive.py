"""Fasi S21-S22 della riconciliazione: segnali e classifica del test predittivo, riconciliati con lo sviluppo (#12).

S21 riporta i segnali del test predittivo (esclusioni per causa principale, esclusi per calendario fra documentati,
non verificabili e barre vuote, conteggi, addestramento al confine) e controlla che il periodo non abbia lacune non
elencate e che la `Pipeline` del test, ristretta ai segnali con scadenza prima del confine, coincida con quella di
sviluppo: stessi esiti, feature e barriere, quindi stessi walk-forward e Brier trimestrali (ADR 0016, decisione 10).
S22 riporta la classifica: Brier e contributi dei modelli e dei riferimenti, posti, intervalli e letture del
vantaggio e del confronto base/trend; `development_table` mette accanto i Brier trimestrali di sviluppo dei
candidati e del riferimento principale e il loro Brier sul test predittivo.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Callable

import numpy as np

from forex_prediction.blocks import block_layout
from forex_prediction.brier import TEST_BOUNDARIES, training_set
from forex_prediction.candidate_models import model_key
from forex_prediction.candidates import Candidates, Reason, primary_reason_counts
from forex_prediction.predictive_test import (
    REFERENCE_KEYS,
    PredictiveTest,
    model_spec_problems,
    predictive_counts,
    ranking_table,
)
from forex_prediction.reconcile.core import (
    H4,
    QUARTER_LABELS,
    Comparison,
    Stage,
    describe_differences,
    failed_stage,
    fmt,
    interval_rows,
    rounded,
)
from forex_prediction.trading_calendar import (
    CalendarClass,
    CalendarException,
    find_unlisted_gaps,
    window_calendar_classes,
)
from forex_prediction.version_choice import FAMILIES
from forex_prediction.walkforward import markdown_table

if TYPE_CHECKING:
    from forex_prediction.reconcile.pipeline import Pipeline


def _different_rows(dev: np.ndarray, test: np.ndarray) -> np.ndarray:
    """Per riga, se i valori differiscono; `nan` è uguale a `nan`, un campo `(n, k)` si confronta riga per riga."""
    differ = dev != test
    if np.issubdtype(dev.dtype, np.floating):
        differ &= ~(np.isnan(dev) & np.isnan(test))
    return differ.reshape(len(dev), -1).any(axis=1)


def _table_problem(name: str, dev, test, keep: np.ndarray) -> str | None:
    """La prima differenza fra una tabella di sviluppo e le righe `keep` della stessa tabella del test.

    La prima è quella del primo segnale diverso e, a parità di segnale, del primo campo nell'ordine della tabella.
    """
    n_dev, n_test = len(dev.signal_ms), int(keep.sum())
    if n_dev != n_test:
        return f"{name}: {n_dev} segnali nello sviluppo, {n_test} nella fetta di sviluppo del test"
    first: tuple[int, str] | None = None
    for field in dataclasses.fields(dev):
        rows = np.flatnonzero(_different_rows(getattr(dev, field.name), getattr(test, field.name)[keep]))
        if len(rows) and (first is None or rows[0] < first[0]):
            first = (int(rows[0]), field.name)
    if first is None:
        return None
    row, field_name = first
    shown = getattr(dev, field_name)[row].tolist(), getattr(test, field_name)[keep][row].tolist()
    return (
        f"{name}.{field_name}: primo segnale diverso {fmt(int(dev.signal_ms[row]))}, "
        f"sviluppo {shown[0]}, test {shown[1]}"
    )


def dev_slice_problems(dev: Pipeline, test: Pipeline) -> list[str]:
    """Differenze fra la `Pipeline` di sviluppo e la fetta di sviluppo della `Pipeline` del test (ADR 0016, dec. 10).

    La fetta di sviluppo sono i segnali del test con scadenza prima di `dev.end_ms`, cioè emessi entro
    `dev.end_ms − 1 − 4 h`: la regola di ammissione della griglia (`grid_signals`). Esiti, feature e barriere
    devono coincidere esattamente, campo per campo, con `nan` uguale a `nan`: allora walk-forward e Brier
    trimestrali dello sviluppo non cambiano. Un messaggio per tabella diversa, con il campo e il primo segnale
    diversi. I segnali del test emessi prima di `dev.end_ms` ma fuori dalla fetta (scadenza dopo il confine)
    non sono dello sviluppo: se uno ha l'esito noto prima di `dev.end_ms` entrerebbe nell'addestramento al
    confine, e lo segnala un messaggio con il conteggio e il primo. Vuota se tutto coincide.
    """
    found = []
    for name in ("outcomes", "features", "barriers"):
        table = getattr(test, name)
        problem = _table_problem(name, getattr(dev, name), table, table.signal_ms <= dev.end_ms - 1 - H4)
        if problem is not None:
            found.append(problem)
    o = test.outcomes
    outside = (o.signal_ms > dev.end_ms - 1 - H4) & (o.signal_ms < dev.end_ms)
    known = outside & (o.known_ms >= 0) & (o.known_ms < dev.end_ms)  # `known_ms` −1: esito indeterminato
    if known.any():
        found.append(
            f"outcomes: {int(known.sum())} segnali del test fuori dalla fetta di sviluppo con esito noto prima del "
            f"{fmt(dev.end_ms)}, entrerebbero nell'addestramento al confine; il primo {fmt(int(o.signal_ms[known][0]))}"
        )
    return found


def development_table(p: Pipeline) -> str:
    """Tabella markdown: Brier trimestrali di sviluppo, Brier di validazione e Brier del test predittivo.

    Una riga per candidato (della classifica), nella versione scelta in validazione, e una per il riferimento
    principale. I Brier di sviluppo sono le medie per trimestre dei Brier per segnale di `paired_scores`, gli
    stessi dei walk-forward (S9–S14, S17); quello del test è `predictive_test.brier`. Numeri a 5 decimali.
    """
    choice, scores = p.trend_choice, p.paired_scores
    series = []  # (nome, versione, Brier per segnale di validazione, chiave nel test predittivo)
    for family in FAMILIES:
        version = choice.candidates[family].version
        key = model_key(family, version, choice)
        series.append((key, version, scores.families[family].brier[version], key))
    series.append(("riferimento principale", "-", scores.reference, REFERENCE_KEYS[0]))
    rows = []
    for name, version, values, test_key in series:
        quarters = [values[scores.quarter == k].mean() for k in range(len(QUARTER_LABELS))]
        cells = [*quarters, values.mean(), p.predictive_test.brier[test_key]]
        rows.append([name, version, *(f"{v:.5f}" for v in cells)])
    header = ["Modello", "Versione", *QUARTER_LABELS, "Validazione", "Test predittivo"]
    return "\n".join(markdown_table(header, rows))


SIGNAL_SECTIONS = {  # sezioni di `predictive_signals` e loro etichette nel dettaglio
    "reasons": "esclusioni (causa principale)",
    "calendar": "esclusi per calendario",
    "counts": "conteggi",
    "training": "addestramento al confine",
}
RANKING_SECTIONS = {  # sezioni di `predictive_ranking` confrontate valore per valore (gli intervalli a parte)
    "brier": "Brier medio",
    "contributions": "contributi (superiore, inferiore, scadenza)",
    "ranking": "classifica",
    "readings": "letture",
    "trend_differences": "base − trend",
    "blocks": "blocchi del test",
}


def calendar_split(
    cands: Candidates, exceptions: list[CalendarException], excluded_signals: set[int], boundaries: list[int]
) -> dict[str, int]:
    """Candidati del periodo esclusi per calendario, divisi in tre motivi che sommano al conteggio `calendar`.

    Non verificabili: la finestra di quattro ore interseca un'eccezione non verificabile, oppure l'istante è fra
    quelli esclusi singolarmente (`signal_exclusions`).
    riga 322: «resta escluso con motivo «orario di negoziazione non verificabile».»
    Documentati: gli altri la cui finestra interseca un'eccezione documentata. Barre vuote: gli altri ancora,
    esclusi perché la barra M15 del segnale o la precedente è vuota in entrambe le fonti (classe ordinaria).
    Il calendario ha la precedenza in `primary_reason_counts`, quindi i tre sommano al suo conteggio
    (ADR 0016).
    """
    start, end = boundaries
    calendar = (cands.signal_ms >= start) & (cands.signal_ms < end) & ((cands.reasons & Reason.CALENDAR) > 0)
    kind = window_calendar_classes(cands.signal_ms, exceptions)
    excluded = np.isin(cands.signal_ms, np.fromiter(excluded_signals, dtype=np.int64, count=len(excluded_signals)))
    unverifiable = calendar & ((kind == CalendarClass.UNVERIFIABLE) | excluded)
    documented = calendar & ~unverifiable & (kind == CalendarClass.DOCUMENTED)
    empty_bars = calendar & ~unverifiable & (kind == CalendarClass.ORDINARY)
    return {
        "documented": int(documented.sum()),
        "unverifiable": int(unverifiable.sum()),
        "empty_bars": int(empty_bars.sum()),
    }


def signal_values(test: Pipeline, boundaries: list[int] = TEST_BOUNDARIES) -> dict:
    """I segnali di un test nella forma di `expected_issue2.json` (chiave `predictive_signals`, o `economic_signals`).

    `boundaries`: i due confini del periodo (di norma `TEST_BOUNDARIES`, del test predittivo).

    Esclusioni per causa principale dei candidati fra i due confini (griglia, calendario, H4, M15, soglia,
    ammessi), esclusi per calendario fra documentati, non verificabili e barre vuote, `PredictiveCounts` (quota a 5
    decimali) e addestramento al confine: esempi, tre esiti e segnali in attesa.
    """
    reasons = primary_reason_counts(test.cands, boundaries)
    c = predictive_counts(test.outcomes, boundaries)
    t = training_set(test.outcomes, boundaries[0])
    return {
        "reasons": {name: counts[0] for name, counts in reasons.items()},
        "calendar": calendar_split(test.cands, test.exceptions, test.excluded_signals, boundaries),
        "counts": {
            "evaluable": c.evaluable,
            "outcomes": list(c.outcomes),
            "indeterminate": c.indeterminate,
            "first_quote": c.first_quote,
            "first_quote_share": rounded(c.first_quote_share),
        },
        "training": {"n": t.n, "counts": list(t.counts), "pending": t.pending},
    }


def ranking_values(result: PredictiveTest, durations: tuple[int, ...]) -> dict:
    """La classifica nella forma di `expected_issue2.json` (chiave `predictive_ranking`), numeri a 5 decimali.

    Brier e contributi dei modelli e dei due riferimenti, posti e chiavi della classifica, letture del vantaggio
    e dei candidati secondari per durata, differenze base − trend, blocchi del test per durata. Gli intervalli
    li confronta `interval_rows`.
    """
    comparisons = {**result.advantages, **result.secondary}
    return {
        "brier": {key: rounded(b) for key, b in result.brier.items()},
        "contributions": {key: [rounded(v) for v in c] for key, c in result.contributions.items()},
        "ranking": [[place, key] for place, key, _ in result.ranking],
        "readings": {key: list(c.readings) for key, c in comparisons.items()},
        "trend_differences": {family: rounded(d) for family, d in result.trend_differences.items()},
        "blocks": {str(weeks): block_layout(TEST_BOUNDARIES, weeks).counts for weeks in durations},
    }


def labelled_values(values: dict, sections: dict[str, str]) -> dict[str, object]:
    """Valori osservati o attesi come etichette «sezione chiave»; una sezione che non è un dizionario resta intera."""
    out: dict[str, object] = {}
    for section, name in sections.items():
        if section not in values:
            continue
        value = values[section]
        if isinstance(value, dict):
            out |= {f"{name} {key}": v for key, v in value.items()}
        else:
            out[name] = value
    return out


def compare_values(got: dict[str, object], exp: dict[str, object]) -> Comparison:
    """Etichette osservate, poi quelle solo attese; il valore mancante da una parte vale None."""
    labels = list(got) + [k for k in exp if k not in got]
    return labels, [got.get(k) for k in labels], [exp.get(k) for k in labels]


def values_table(values: dict[str, object]) -> str:
    return "\n".join(markdown_table(["Valore", "Osservato"], [[label, str(v)] for label, v in values.items()]))


def predictive_stages(p: Pipeline, expected: dict) -> list[Callable[[], Stage]]:
    def s21() -> Stage:
        name = "Segnali del test predittivo: esclusioni, conteggi, addestramento al confine, fetta di sviluppo"
        exp_text = "esclusioni, conteggi e addestramento attesi; nessuna lacuna non elencata; fetta di sviluppo uguale"
        try:
            test = p.predictive
            got = labelled_values(signal_values(test), SIGNAL_SECTIONS)
            gaps = find_unlisted_gaps(test.ticks, test.sessions, test.exceptions)
            problems = [
                f"lacuna non elencata nel test predittivo: {fmt(a)} - {fmt(b)}"
                for a, b in gaps
                if b > TEST_BOUNDARIES[0]  # le due lacune note dello sviluppo le controlla `test_no_unlisted_gaps`
            ] + dev_slice_problems(p, test)
        except (RuntimeError, ValueError) as err:
            return failed_stage("S21", name, exp_text, err)
        # senza la chiave `predictive_signals` (prima esecuzione) gli attesi valgono None: la fase fallisce ma
        # mostra la tabella
        labels, got_values, exp_values = compare_values(
            got, labelled_values(expected.get("predictive_signals", {}), SIGNAL_SECTIONS)
        )
        table = values_table(got)
        differing = sum(g != e for g, e in zip(got_values, exp_values))

        def detail() -> str:
            lines = describe_differences(labels, got_values, exp_values, limit=len(labels)) + problems
            if "predictive_signals" not in expected:
                lines.append(
                    "valori attesi dei segnali del test assenti da expected_issue2.json (chiave `predictive_signals`)"
                )
            return "\n".join(lines + ["", table])

        return Stage(
            "S21",
            name,
            f"{exp_text}: {len(labels)} valori",
            f"{len(labels) - differing} valori uguali agli attesi su {len(labels)}; anomalie {len(problems)}",
            got_values == exp_values and not problems,
            detail,
            report="## Segnali del test predittivo\n\n" + table,
        )

    def s22() -> Stage:
        name = "Classifica del test predittivo: Brier, contributi, posti, vantaggio, confronto base/trend"
        exp_text = "modelli della validazione; Brier, contributi, classifica, intervalli, letture e blocchi attesi"
        try:
            # per primo: `development_table` accoppia le chiavi di sviluppo e del test supponendo che i modelli
            # del file coincidano con la scelta di validazione
            mismatches = model_spec_problems(p.model_specs, p.trend_choice, p.logistic, p.boosting, p.mlp)
            if mismatches:
                observed = f"modelli del test predittivo diversi dalla validazione: {len(mismatches)}"
                return Stage("S22", name, exp_text, observed, False, lambda: "\n".join(mismatches))
            result, durations = p.predictive_test, p.trend_choice.duration.durations
            table = ranking_table(result) + "\n\nBrier trimestrali di sviluppo e Brier del test predittivo:\n\n"
            table += development_table(p)
        except (RuntimeError, ValueError) as err:
            return failed_stage("S22", name, exp_text, err)
        # senza la chiave `predictive_ranking` (prima esecuzione) gli attesi valgono None: la fase fallisce ma
        # mostra la tabella
        pr = expected.get("predictive_ranking", {})
        labels, got, exp = compare_values(
            labelled_values(ranking_values(result, durations), RANKING_SECTIONS), labelled_values(pr, RANKING_SECTIONS)
        )
        for section, title in (("advantages", "vantaggio"), ("secondary", "base − trend")):
            for key, c in getattr(result, section).items():
                rows = interval_rows(f"{title} {key}", c.intervals, pr.get(section, {}).get(key, []), 5)
                labels, got, exp = labels + rows[0], got + rows[1], exp + rows[2]
        differing = sum(g != e for g, e in zip(got, exp))

        def detail() -> str:
            lines = describe_differences(labels, got, exp, limit=len(labels))
            if "predictive_ranking" not in expected:
                lines.append(
                    "valori attesi della classifica assenti da expected_issue2.json (chiave `predictive_ranking`)"
                )
            return "\n".join(lines + ["", table])

        return Stage(
            "S22",
            name,
            f"{exp_text}: {len(labels)} valori",
            f"{len(labels) - differing} valori uguali agli attesi su {len(labels)}; "
            f"classifica {[key for _, key, _ in result.ranking]}",
            got == exp,
            detail,
            report="## Classifica del test predittivo\n\n" + table,
        )

    return [s21, s22]
