"""Tabelle di movimento, direzione e calibrazione (issue #58), da previsioni allineate di un periodo.

I calcoli sono di `forex_prediction.calibration`; qui si scelgono i campioni, si formano i confronti e si scrivono
le tabelle markdown, in inglese come il resoconto in `docs/research/`. I modelli sono le versioni scelte delle tre
famiglie (`FAMILIES`), i riferimenti i due originali. Quote e accuratezze sono frazioni; «nan» è un gruppo vuoto.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np

from forex_prediction.analysis_archive import ECONOMIC, PREDICTIVE, VALIDATION, Columns
from forex_prediction.blocks import BLOCK_WEEKS, assign_blocks, block_layout, interval_cells
from forex_prediction.brier import DAY_MS, ECONOMIC_BOUNDARIES, QUARTER_STARTS_UTC, TEST_BOUNDARIES
from forex_prediction.calibration import (
    CLASS_EDGES,
    HIGH_CONFIDENCE,
    N_FIFTHS,
    Sides,
    confidence_class,
    confidence_fifths,
    direction_errors,
    group_difference,
    high_confidence_upper,
    matched_rates,
    movement_errors,
    non_overlapping,
    sides,
)
from forex_prediction.outcomes import Outcome
from forex_prediction.predictive_comparisons import BAND, OVERALL, AlignedScores, aligned_scores
from forex_prediction.predictive_test import INCOMPLETE, PairedComparison, outcome_contributions, paired_comparison
from forex_prediction.version_choice import FAMILIES
from forex_prediction.walkforward import iso_utc, markdown_table

SPARSE_TOUCHES, SPARSE_WEEKS = 30, 10  # sotto uno dei due un gruppo è «sparse»
PERIOD_BOUNDARIES = {VALIDATION: QUARTER_STARTS_UTC, PREDICTIVE: TEST_BOUNDARIES, ECONOMIC: ECONOMIC_BOUNDARIES}
REFERENCES = (OVERALL, BAND)
SELECTION_MODEL = FAMILIES[1]  # il gradient boosting, il modello della selezione ad alta confidenza
EVEN_DIRECTION = 0.25  # Brier della direzione di un 50/50 costante
# I tre esiti di una previsione, nell'ordine delle colonne: `Outcome` ha anche l'indeterminato, qui assente.
OUTCOMES = {Outcome.UPPER: "p_upper", Outcome.LOWER: "p_lower", Outcome.EXPIRY: "p_expiry"}


def _table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join(markdown_table(header, rows))


def titled(title: str, table: str) -> list[str]:
    """Un sottotitolo con la sua tabella."""
    return ["", f"### {title}", "", table]


def utc_day(ms: int) -> str:
    """Giorno UTC di un istante in millisecondi, «AAAA-MM-GG»."""
    return datetime.fromtimestamp(ms / 1000, UTC).date().isoformat()


def utc_end(ms: int) -> str:
    """Fine esclusa di un periodo: il giorno se cade a mezzanotte UTC, altrimenti l'istante con l'ora."""
    return iso_utc(ms) if ms % DAY_MS else utc_day(ms)


def outcome_counts(labels: np.ndarray) -> list[int]:
    """Segnali per esito: superiore, inferiore, scadenza."""
    return [int((labels == outcome).sum()) for outcome in OUTCOMES]


def mean_or_nan(values: np.ndarray) -> float:
    """Media, `nan` senza valori."""
    return float(values.mean()) if len(values) else float("nan")


def _calls(s: Sides) -> np.ndarray:
    """I tocchi con un lato chiamato: somma positiva e nessun pareggio."""
    return s.touch & s.defined & ~s.tied


def recorded_samples(expected: dict) -> dict[str, tuple[int, list[int], int]]:
    """Segnali valutabili, esiti (superiore, inferiore, scadenza) e indeterminati registrati di ogni periodo."""
    validation = expected["brier"]["signals"]
    found = {
        VALIDATION: (
            validation,
            np.sum(expected["outcomes"], axis=0).tolist(),
            sum(expected["reconciliation"]["admitted"]) - validation,
        )
    }
    for period, key in ((PREDICTIVE, "predictive_signals"), (ECONOMIC, "economic_signals")):
        counts = expected[key]["counts"]
        found[period] = (counts["evaluable"], counts["outcomes"], counts["indeterminate"])
    return found


def period_scores(columns: Columns, period: str) -> AlignedScores:
    """I tre modelli scelti e i due riferimenti di un periodo delle colonne di `FORECASTS`."""
    forecasts = {}
    for name in (*FAMILIES, *REFERENCES):
        rows = (columns["period"] == period) & (columns["forecast"] == name)
        probabilities = np.column_stack([columns[column][rows] for column in OUTCOMES.values()])
        labels = columns["outcome"][rows].astype(np.int64)
        forecasts[name] = (columns["signal_ms"][rows], labels, probabilities)
    return aligned_scores(forecasts, PERIOD_BOUNDARIES[period])


def selected_rows(scores: AlignedScores, rows: np.ndarray, boundaries: list[int] | None = None) -> AlignedScores:
    """I soli segnali della maschera `rows`; senza `boundaries` restano i confini di `scores`, anche se vuoti."""
    return AlignedScores(
        scores.boundaries if boundaries is None else boundaries,
        scores.signal_ms[rows],
        scores.labels[rows],
        {name: p[rows] for name, p in scores.probabilities.items()},
        {name: e[rows] for name, e in scores.errors.items()},
    )


def restricted(scores: AlignedScores, start: int, end: int) -> AlignedScores:
    """I soli segnali in `[start, end)`, con `[start, end]` come confini."""
    return selected_rows(scores, (scores.signal_ms >= start) & (scores.signal_ms < end), [start, end])


def sparse_note(touches: int, weeks: int) -> str:
    """«sparse» per un gruppo con pochi tocchi, o con tocchi in poche settimane; altrimenti vuoto."""
    return "sparse" if touches < SPARSE_TOUCHES or weeks < SPARSE_WEEKS else ""


def movement_table(scores: AlignedScores) -> str:
    """Brier di U + L contro il tocco, contributo della scadenza e scarto massimo fra i due, segnale per segnale."""
    expiry = scores.labels == Outcome.EXPIRY
    rows = []
    for name, p in scores.probabilities.items():
        errors = movement_errors(p, scores.labels)
        gap = np.abs(errors - (p[:, Outcome.EXPIRY] - expiry) ** 2).max()
        contribution = outcome_contributions(p, scores.labels)[Outcome.EXPIRY]
        counts = [str(len(expiry)), str(int((~expiry).sum()))]
        rows.append([name, *counts, f"{errors.mean():.5f}", f"{contribution:.5f}", f"{gap:.1e}"])
    header = ["Forecast", "Signals", "Touches", "Movement Brier", "Expiry contribution", "Largest gap"]
    return _table(header, rows)


def frequency_table(scores: AlignedScores) -> str:
    """Probabilità media prevista e frequenza osservata di ogni esito, per confine di addestramento.

    Con più confini c'è anche la riga del periodo intero, media sui segnali.
    """
    periods = [(utc_day(start), start, end) for start, end in zip(scores.boundaries[:-1], scores.boundaries[1:])]
    if len(periods) > 1:
        periods.append(("whole period", scores.boundaries[0], scores.boundaries[-1]))
    rows = []
    for label, start, end in periods:
        own = (scores.signal_ms >= start) & (scores.signal_ms < end)
        for name, p in scores.probabilities.items():
            cells = []
            for outcome in OUTCOMES:
                cells += [f"{mean_or_nan(p[own, outcome]):.4f}", f"{mean_or_nan(scores.labels[own] == outcome):.4f}"]
            rows.append([label, name, str(int(own.sum())), *cells])
    header = ["Training boundary", "Forecast", "Signals"]
    header += [f"{side} {kind}" for side in ("Upper", "Lower", "Expiry") for kind in ("predicted", "observed")]
    return _table(header, rows)


def direction_table(scores: AlignedScores) -> str:
    """Brier della direzione sui tocchi con somma positiva; accuratezze sulle chiamate, senza i pareggi."""
    rows = []
    for name, p in scores.probabilities.items():
        s = sides(p, scores.labels)
        scored, calls = s.touch & s.defined, _calls(s)
        rows.append(
            [
                name,
                str(int(s.touch.sum())),
                str(int((s.touch & ~s.defined).sum())),
                str(int((s.touch & s.tied).sum())),
                f"{mean_or_nan(direction_errors(s)[scored]):.5f}",
                str(int(s.correct.sum())),
                str(int(calls.sum())),
                f"{mean_or_nan(s.correct[calls]):.4f}",
                f"{mean_or_nan(s.upper_first[calls]):.4f}",
                f"{mean_or_nan(~s.upper_first[calls]):.4f}",
            ]
        )
    header = ["Forecast", "Touches", "Excluded", "Ties", "Direction Brier", "Correct", "Calls", "Accuracy"]
    return _table([*header, "Always up", "Always down"], rows)


def confidence_table(scores: AlignedScores) -> str:
    """Confidenza media sui tocchi e chiamate giuste, per lato, con confidenza almeno `HIGH_CONFIDENCE`."""
    rows = []
    for name, p in scores.probabilities.items():
        s = sides(p, scores.labels)
        scored = s.touch & s.defined
        high = _calls(s) & (s.confidence >= HIGH_CONFIDENCE)
        by_side = [f"{int((s.correct & side).sum())} / {int(side.sum())}" for side in _by_side(high, s)]
        rows.append([name, str(int(scored.sum())), f"{mean_or_nan(s.confidence[scored]):.4f}", *by_side])
    level = f"{100 * HIGH_CONFIDENCE:.0f}% or above (correct / touches)"
    header = ["Forecast", "Touches", "Mean confidence", f"Upper calls at {level}", f"Lower calls at {level}"]
    return _table(header, rows)


def _by_side(rows: np.ndarray, s: Sides) -> tuple[np.ndarray, np.ndarray]:
    """Le righe di `rows` chiamate verso l'alto e quelle chiamate verso il basso."""
    return rows & s.called_up, rows & ~s.called_up


def _fifths(scores: AlignedScores, s: Sides, by_boundary: bool) -> np.ndarray:
    """Quinti su tutti i segnali: bordi del periodo, o per ciascun confine di addestramento."""
    groups = np.searchsorted(scores.boundaries, scores.signal_ms, side="right") - 1 if by_boundary else None
    return confidence_fifths(s.confidence, groups)


def fifth_table(scores: AlignedScores, by_boundary: bool = False) -> str:
    """Segnali, tocchi, chiamate giuste e confidenze di ogni quinto di ogni modello (da 1, il meno sicuro, a 5).

    I quinti si formano su tutti i segnali, poi si filtra: accuratezza e confidenza media sono sulle chiamate.
    """
    rows = []
    for name in FAMILIES:
        s = sides(scores.probabilities[name], scores.labels)
        fifths = _fifths(scores, s, by_boundary)
        for k in range(N_FIFTHS):
            own = fifths == k
            calls = own & _calls(s)
            confidence = s.confidence[own]
            limits = (confidence.min(), confidence.max()) if own.any() else (np.nan, np.nan)
            rows.append(
                [
                    name,
                    str(k + 1),
                    str(int(own.sum())),
                    str(int((own & s.touch).sum())),
                    str(int((own & s.correct).sum())),
                    f"{mean_or_nan(s.correct[calls]):.4f}",
                    f"{mean_or_nan(s.confidence[calls]):.4f}",
                    *(f"{v:.4f}" for v in limits),
                ]
            )
    header = ["Forecast", "Fifth", "Signals", "Touches", "Correct", "Accuracy", "Mean confidence"]
    return _table([*header, "Lowest confidence", "Highest confidence"], rows)


def class_table(scores: AlignedScores, by_side: bool = True) -> str:
    """Calibrazione di ogni modello per lato chiamato e classe di confidenza; senza pareggi.

    Una classe senza segnali non ha riga. «Weeks» conta i blocchi di una settimana con tocchi. Con `by_side=False`
    i due lati stanno insieme.
    """
    weekly = assign_blocks(block_layout(scores.boundaries, 1), scores.signal_ms)
    edges = [f"{100 * edge:.0f}" for edge in (0.5, *CLASS_EDGES, 1.0)]
    rows = []
    for name in FAMILIES:
        s = sides(scores.probabilities[name], scores.labels)
        classes = confidence_class(s.confidence)
        called = s.defined & ~s.tied
        groups = zip(("upper", "lower"), _by_side(called, s)) if by_side else [("both", called)]
        for side, chosen in groups:
            for k in range(len(CLASS_EDGES) + 1):
                own = chosen & (classes == k)
                if not own.any():
                    continue
                touches = own & s.touch
                n, weeks = int(touches.sum()), len(np.unique(weekly[touches]))
                rows.append(
                    [
                        name,
                        side,
                        f"{edges[k]}-{edges[k + 1]}%",
                        str(int(own.sum())),
                        str(n),
                        str(int((own & s.correct).sum())),
                        f"{mean_or_nan(s.correct[touches]):.4f}",
                        f"{mean_or_nan(s.confidence[touches]):.4f}",
                        str(weeks),
                        sparse_note(n, weeks),
                    ]
                )
    header = ["Forecast", "Side", "Confidence", "Signals", "Touches", "Correct", "Observed share"]
    return _table([*header, "Mean confidence", "Weeks", "Note"], rows)


def _selection(scores: AlignedScores) -> tuple[Sides, np.ndarray]:
    """I segnali del modello di `SELECTION_MODEL` chiamati in alto con confidenza alta, scadenze comprese."""
    s = sides(scores.probabilities[SELECTION_MODEL], scores.labels)
    return s, high_confidence_upper(s)


def selection_table(scores: AlignedScores) -> str:
    """Quota di superiore per prima dei tocchi scelti e di tutti gli altri tocchi del periodo."""
    s, chosen = _selection(scores)
    selected, others = chosen & s.touch, ~chosen & s.touch
    row = [
        str(int(chosen.sum())),
        str(int(selected.sum())),
        str(int(s.upper_first[selected].sum())),
        f"{mean_or_nan(s.upper_first[selected]):.4f}",
        str(int(others.sum())),
        f"{mean_or_nan(s.upper_first[others]):.4f}",
    ]
    header = ["Selected signals", "Selected touches", "Upper first", "Selected upper rate", "Other touches"]
    return _table([*header, "Other upper rate"], [row])


def window_table(scores: AlignedScores) -> str:
    """La selezione con finestre di quattro ore senza sovrapposizioni; i tocchi si filtrano dopo."""
    s, chosen = _selection(scores)
    kept = non_overlapping(scores.signal_ms, chosen)
    row = [int(chosen.sum()), int(kept.sum()), int((kept & s.touch).sum()), int((kept & s.correct).sum())]
    header = ["Selected signals", "Non-overlapping signals", "Touches", "Correct"]
    return _table(header, [[str(v) for v in row]])


def matching_table(scores: AlignedScores) -> str:
    """La selezione a confronto con gli altri tocchi dello stesso giorno UTC e fascia oraria."""
    s, chosen = _selection(scores)
    found = matched_rates(scores.signal_ms, chosen & s.touch, ~chosen & s.touch, s.upper_first)
    row = [str(found.selected), str(found.matched), str(found.cells)]
    row += [f"{found.selected_rate:.4f}", f"{found.other_rate:.4f}"]
    header = ["Selected touches", "Matched touches", "Cells", "Matched upper rate", "Weighted other upper rate"]
    return _table(header, [row])


def difference_table(comparisons: list[PairedComparison], digits: int) -> str:
    """Una riga per confronto e durata dei blocchi: media, limiti, estrazioni indefinite e lettura."""
    rows = [
        [
            c.name,
            str(interval.weeks),
            *interval_cells(interval, digits),
            str(interval.undefined),
            "incomplete" if reading == INCOMPLETE else reading,
        ]
        for c in comparisons
        for interval, reading in zip(c.intervals, c.readings)
    ]
    header = ["Difference", "Weeks", "Mean", "Lower", "Upper", "Undefined draws", "Reading"]
    return _table(header, rows)


def _paired(
    scores: AlignedScores, first: str, second: str, values: np.ndarray, rows: np.ndarray, favored: str, other: str
) -> PairedComparison:
    """Media di `values` sulle `rows`, con nome «first minus second»; positiva a favore di `favored`."""
    readings = (f"favors {favored}", "inconclusive", f"favors {other}")
    return paired_comparison(
        f"{first} minus {second}", values[rows], scores.signal_ms[rows], BLOCK_WEEKS, readings, scores.boundaries
    )


def direction_comparison(scores: AlignedScores, left: str, right: str) -> PairedComparison:
    """Brier della direzione, `left` meno `right`, sui tocchi in cui entrambi hanno somma positiva."""
    a, b = (sides(scores.probabilities[name], scores.labels) for name in (left, right))
    values = direction_errors(a) - direction_errors(b)
    return _paired(scores, left, right, values, a.touch & a.defined & b.defined, right, left)


def even_comparison(scores: AlignedScores, name: str) -> PairedComparison:
    """Brier della direzione, 50/50 costante meno `name`, sui tocchi in cui `name` ha somma positiva."""
    s = sides(scores.probabilities[name], scores.labels)
    return _paired(scores, "50/50", name, EVEN_DIRECTION - direction_errors(s), s.touch & s.defined, name, "50/50")


def period_comparisons(scores: AlignedScores) -> dict[str, list[PairedComparison]]:
    """Le differenze di un periodo, tutte retrospettive; una media positiva favorisce il modello (o la selezione).

    `movement` e `direction` sono differenze di Brier, riferimento meno modello (per la direzione anche 50/50 meno
    modello), sui tocchi in cui entrambi hanno somma positiva; `accuracy` è modello meno scelta fissa sulle
    chiamate; `fifths` è quinto più alto meno quinto più basso, anche con i bordi per confine se ci sono più
    confini; `selection` sono i tocchi scelti meno gli altri.
    """
    found = {name: sides(p, scores.labels) for name, p in scores.probabilities.items()}
    movement = {name: movement_errors(p, scores.labels) for name, p in scores.probabilities.items()}
    every = np.ones(len(scores.labels), dtype=bool)
    result = {
        "movement": [
            _paired(scores, r, m, movement[r] - movement[m], every, m, r) for r in REFERENCES for m in FAMILIES
        ],
        "direction": [direction_comparison(scores, r, m) for r in REFERENCES for m in FAMILIES],
    }
    result["direction"] += [even_comparison(scores, m) for m in FAMILIES]
    result["accuracy"] = []
    for m in FAMILIES:
        s = found[m]
        for side, right in (("always up", s.upper_first), ("always down", ~s.upper_first)):
            values = s.correct.astype(float) - right
            result["accuracy"].append(_paired(scores, m, side, values, _calls(s), m, side))
    edges = [("period", False)] + ([("training-boundary", True)] if len(scores.boundaries) > 2 else [])
    result["fifths"] = []
    for label, by_boundary in edges:
        for m in FAMILIES:
            s = found[m]
            fifths = _fifths(scores, s, by_boundary)
            result["fifths"].append(
                group_difference(
                    f"{m} highest minus lowest fifth ({label} edges)",
                    s.correct.astype(float),
                    scores.signal_ms,
                    _calls(s) & (fifths == N_FIFTHS - 1),
                    _calls(s) & (fifths == 0),
                    ("favors highest fifth", "inconclusive", "favors lowest fifth"),
                    scores.boundaries,
                )
            )
    s, chosen = _selection(scores)
    result["selection"] = [
        group_difference(
            f"{SELECTION_MODEL} selected minus other touches",
            s.upper_first.astype(float),
            scores.signal_ms,
            chosen & s.touch,
            ~chosen & s.touch,
            ("favors selected", "inconclusive", "favors other"),
            scores.boundaries,
        )
    ]
    return result
