"""Nucleo della riconciliazione: costanti comuni, `Stage`, `run_stages` e formattatori condivisi dalle fasi."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

import numpy as np

from forex_prediction.blocks import BLOCK_WEEKS, BlockInterval, DurationChoice, block_layout
from forex_prediction.brier import DEV_END_MS as DEV_END_MS  # riesportato per i moduli di reconcile
from forex_prediction.brier import QUARTER_STARTS_UTC

M15, H4, DAY = 900_000, 14_400_000, 86_400_000
FIRST_SIGNAL_MS = round(datetime(2023, 5, 1, 21, 30, tzinfo=timezone.utc).timestamp() * 1000)


def fmt(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


@dataclass
class Stage:
    id: str
    name: str
    expected: str
    observed: str
    ok: bool
    drilldown: Callable[[], str]
    report: str = ""  # testo aggiunto al report sotto la tabella delle fasi


def failed_stage(stage_id: str, name: str, exp_text: str, err: Exception) -> Stage:
    """Fase fallita per un errore: l'osservato è tipo e testo dell'errore, il dettaglio il testo."""
    message = str(err)  # `err` sparisce all'uscita dell'except: il dettaglio usa il testo già copiato
    return Stage(stage_id, name, exp_text, f"{type(err).__name__}: {message}", False, lambda: message)


def run_stages(
    callables: list[Callable[[], Stage]], stop_at_first: bool = True, until: str | None = None
) -> list[Stage]:
    """Esegue le fasi in ordine. Si ferma alla prima che fallisce, oppure (con `until`) dopo la fase indicata."""
    result: list[Stage] = []
    for run in callables:
        stage = run()
        result.append(stage)
        if until is not None:
            if stage.id == until:
                break
        elif stop_at_first and not stage.ok:
            break
    return result


def per_quarter(values: np.ndarray, mask: np.ndarray | None = None) -> list[int]:
    mask = np.ones(len(values), dtype=bool) if mask is None else mask
    return [
        int((mask & (values >= a) & (values < b)).sum())
        for a, b in zip(QUARTER_STARTS_UTC[:-1], QUARTER_STARTS_UTC[1:])
    ]


def first_difference(observed: list, expected: list) -> int | None:
    return next((i for i, (o, e) in enumerate(zip(observed, expected)) if o != e), None)


QUARTER_LABELS = ["trimestre 1", "trimestre 2", "trimestre 3", "trimestre 4"]
PERIOD_LABELS = ["prima della validazione", *QUARTER_LABELS]


def describe_differences(labels: list[str], observed: list, expected: list, limit: int = 10) -> list[str]:
    """Una riga per ogni elemento diverso tra osservato e atteso, nell'ordine e al più `limit`."""
    if len(observed) != len(expected):
        return [f"lunghezze diverse: osservato {len(observed)}, atteso {len(expected)}"]
    lines = []
    for label, o, e in zip(labels, observed, expected):
        if o == e:
            continue
        numeric = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in (o, e))
        diff = (f"{o - e:+.6g}" if isinstance(o - e, float) else f"{o - e:+}") if numeric else ""
        lines.append(f"{label}: osservato {o}, atteso {e}" + (f" (differenza {diff})" if numeric else ""))
    return lines[:limit]


def weeks_text(weeks: int) -> str:
    """«1 settimana», «2 settimane»."""
    return f"{weeks} settimana" if weeks == 1 else f"{weeks} settimane"


def rounded(value: float, digits: int = 5) -> float | str:
    """Valore a `digits` decimali come nei valori attesi; un numero non definito si scrive "nan" (il JSON non lo
    confronta)."""
    return "nan" if np.isnan(value) else round(float(value), digits)


Comparison = tuple[list[str], list, list]  # etichette, valori osservati e attesi, nello stesso ordine


def duration_rows(duration: DurationChoice, expected: dict, digits: int) -> Comparison:
    """Blocchi per trimestre, verifiche della dipendenza, durate in gioco e persistenza, osservati e attesi.

    `expected` è la sezione dei valori attesi con le chiavi `blocks`, `checks`, `durations` e `persists_at_max`;
    senza una chiave (prima esecuzione) gli attesi valgono None. Massimi e soglie a `digits` decimali.
    """
    labels, got, exp = [], [], []
    for weeks in BLOCK_WEEKS:
        labels.append(f"blocchi per trimestre a {weeks_text(weeks)}")
        got.append(block_layout(QUARTER_STARTS_UTC, weeks).counts)
        exp.append(expected.get("blocks", {}).get(str(weeks)))
    exp_checks = expected.get("checks", [])
    fields = ("settimane", "massimo osservato", "soglia", "rimescolamenti definiti", "esito", "serie indefinite")
    for i in range(max(len(duration.checks), len(exp_checks))):
        check = duration.checks[i] if i < len(duration.checks) else None
        observed_row = (
            [
                check.weeks,
                rounded(check.observed_max, digits),
                rounded(check.threshold, digits),
                check.defined_shuffles,
                str(check.outcome),
                list(check.undefined_series),
            ]
            if check
            else []
        )
        raw = exp_checks[i] if i < len(exp_checks) else []
        expected_row = list(raw) if isinstance(raw, list) else [raw]
        # una riga attesa più corta o più lunga dei campi non sposta le etichette: i campi mancanti valgono None
        width = max(len(fields), len(expected_row))
        names = [*fields, *(f"campo {k + 1}" for k in range(len(fields), width))]
        labels += [f"verifica {i + 1}: {n}" for n in names]
        got += observed_row + [None] * (width - len(observed_row))
        exp += expected_row + [None] * (width - len(expected_row))
    labels.append("durate dei blocchi in gioco")
    got.append(list(duration.durations))
    exp.append(expected.get("durations"))
    labels.append("dipendenza persistente a 4 settimane")
    got.append(duration.persists_at_max)
    exp.append(expected.get("persists_at_max"))
    return labels, got, exp


def interval_rows(name: str, intervals: tuple[BlockInterval, ...], expected_rows: list, digits: int) -> Comparison:
    """Un intervallo per durata in gioco, `[settimane, media, limite inferiore, limite superiore, indefinite]`.

    Media e limiti a `digits` decimali; `expected_rows` sono le righe attese della stessa serie, `[]` se mancano.
    """
    labels, got, exp = [], [], []
    observed_rows = [
        [i.weeks, rounded(i.mean, digits), rounded(i.lower, digits), rounded(i.upper, digits), i.undefined]
        for i in intervals
    ]
    for i in range(max(len(observed_rows), len(expected_rows))):
        observed_row = observed_rows[i] if i < len(observed_rows) else None
        expected_row = expected_rows[i] if i < len(expected_rows) else None
        known = observed_row or (expected_row if isinstance(expected_row, list) and expected_row else None)
        labels.append(f"intervallo {name} " + (weeks_text(known[0]) if known else f"{i + 1}"))
        got.append(observed_row)
        exp.append(expected_row)
    return labels, got, exp
