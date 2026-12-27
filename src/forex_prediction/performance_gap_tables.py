"""Tabelle del divario fra validazione e test predittivo (issue #61), da campioni già allineati.

I calcoli sono di `performance_gap` e `performance_gap_sensitivity`; qui si scrivono le tabelle markdown, in inglese
come il resoconto in `docs/research/`. Le differenze sono fascia meno rete: positive a favore della rete (ADR 0027,
decisione 1). Un gruppo rado resta nella sua riga, con tutti i valori e la numerosità.
"""

import numpy as np

from forex_prediction.brier import ECONOMIC_END_MS
from forex_prediction.calibration import sides
from forex_prediction.calibration_tables import outcome_counts, sparse_note, utc_end
from forex_prediction.input_tables import seed_increases
from forex_prediction.outcomes import Outcome
from forex_prediction.performance_gap import (
    MLP,
    QUARTER_CUTS,
    WITHOUT_DISTANCE,
    GapSample,
    Groups,
    GroupScore,
    advantage,
    cut_groups,
    distance_thirds,
    group_scores,
    sample_profile,
)
from forex_prediction.performance_gap_sensitivity import (
    PhaseRange,
    ScoreChange,
    april_half,
    net_share,
    phase_range,
    reversed_order,
)
from forex_prediction.predictive_comparisons import BAND, OVERALL, AlignedScores
from forex_prediction.walkforward import markdown_table

PROFILE_HEADER = ["Signals", "Volatility (pips)", "Mean distance (pips)", "Touches", "Touch rate", "Upper first"]
PROFILE_HEADER += ["Upper rate", "Lower first", "Lower rate", "Expiries", "Expiry rate", "Upper share of touches"]
SCORE_HEADER = ["Band Brier", "MLP Brier", "Band minus MLP"]
PHASE_HEADER = ["Lowest", "Highest", "Positive phases", "Defined phases", "Fewest signals", "Most signals"]


def _percent(value: float) -> str:
    return "nan" if np.isnan(value) else f"{100 * value + 0.0:.2f}%"  # + 0.0: uno zero non ha segno


def _signed(value: float) -> str:
    return "nan" if np.isnan(value) else f"{value:+.5f}"


def _rate(count: int, total: int) -> str:
    return _percent(count / total if total else float("nan"))


def _score_cells(score: GroupScore) -> list[str]:
    """Brier della fascia, Brier della rete e differenza."""
    return [f"{score.band_brier:.5f}", f"{score.model_brier:.5f}", _signed(score.difference)]


def period_table(samples: dict[str, AlignedScores]) -> str:
    """Brier dei due riferimenti e della rete, una riga per campione."""
    rows = []
    for label, scores in samples.items():
        (whole,) = group_scores(scores, MLP, [(label, np.ones(len(scores.labels), dtype=bool))])
        rows.append([label, str(whole.signals), f"{scores.errors[OVERALL].mean():.5f}", *_score_cells(whole)])
    return "\n".join(markdown_table(["Sample", "Signals", "Main reference Brier", *SCORE_HEADER], rows))


def quarter_groups(signal_ms: np.ndarray, period: str) -> Groups:
    """I tratti di `QUARTER_CUTS`; «partial» segna quello che finisce con i dati, non dopo tre mesi."""
    return [
        (f"{label} (partial)" if label.endswith(f" to {utc_end(ECONOMIC_END_MS)}") else label, rows)
        for label, rows in cut_groups(signal_ms, QUARTER_CUTS[period])
    ]


def division_table(kind: str, sample: GapSample, groups: Groups, with_weeks: bool = False) -> str:
    """Una riga per gruppo e il totale; i contributi si sommano alla differenza del totale.

    `with_weeks` aggiunge le settimane con tocchi e l'avviso dei gruppi radi: serve solo dove un gruppo può coprirne
    abbastanza (ore del giorno), non a mesi e date.
    """
    whole = [("all signals", np.ones(len(sample.scores.labels), dtype=bool))]
    rows = []
    for part in (groups, whole):
        for score, (_, mask) in zip(group_scores(sample.scores, MLP, part), part):
            cells = [score.label, str(score.signals), str(score.touches), *_score_cells(score)]
            cells.append(_signed(score.contribution))
            if with_weeks:
                weeks = sample_profile(sample, mask).touch_weeks
                cells += [str(weeks), sparse_note(score.touches, weeks)]
            rows.append(cells)
    header = [kind, "Signals", "Touches", *SCORE_HEADER, "Contribution"]
    return "\n".join(markdown_table(header + (["Weeks with touches", "Note"] if with_weeks else []), rows))


def _profile_cells(sample: GapSample, mask: np.ndarray) -> list[str]:
    """Le celle di `PROFILE_HEADER` per i segnali di `mask`."""
    found = sample_profile(sample, mask)
    cells = [str(found.signals), f"{found.volatility_pips:.2f}", f"{found.mean_distance_pips:.2f}"]
    for count in (found.touches, *found.outcomes):
        cells += [str(count), _rate(count, found.signals)]
    return [*cells, _rate(found.outcomes[Outcome.UPPER], found.touches)]


def profile_table(rows: list[tuple[str, GapSample, np.ndarray]]) -> str:
    """Volatilità, distanza ed esiti; ogni riga è (etichetta, campione, maschera dei suoi segnali)."""
    return "\n".join(
        markdown_table(
            ["Group", *PROFILE_HEADER], [[label, *_profile_cells(sample, mask)] for label, sample, mask in rows]
        )
    )


def third_table(sample: GapSample, edges: np.ndarray) -> str:
    """Profilo e Brier dei tre terzi di distanza sui bordi `edges`, che vengono sempre dalla validazione."""
    lower, upper = (f"{edge:.2f}" for edge in edges)
    labels = [f"below {lower} pips", f"{lower} to below {upper} pips", f"at least {upper} pips"]
    groups = list(zip(labels, distance_thirds(edges, sample.distance_pips), strict=True))
    rows = []
    for score, (label, mask) in zip(group_scores(sample.scores, MLP, groups), groups):
        weeks = sample_profile(sample, mask).touch_weeks
        cells = [*_profile_cells(sample, mask), *_score_cells(score), str(weeks), sparse_note(score.touches, weeks)]
        rows.append([label, *cells])
    return "\n".join(
        markdown_table(["Distance per side", *PROFILE_HEADER, *SCORE_HEADER, "Weeks with touches", "Note"], rows)
    )


def share_table(scores: AlignedScores, groups: Groups) -> str:
    """La quota di ogni gruppo sul vantaggio netto di `scores`, con il denominatore; i gruppi si sovrappongono."""
    values = advantage(scores, MLP)
    rows = []
    for label, mask in groups:
        found = net_share(values, mask)
        rows.append(
            [
                label,
                str(found.signals),
                str(int((scores.labels[mask] != Outcome.EXPIRY).sum())),
                _signed(found.net),
                _signed(found.net / found.all_signals),
                str(found.all_signals),
                _signed(found.all_net),
                _percent(found.share),
            ]
        )
    header = ["Group", "Signals", "Touches", "Summed difference", "Contribution"]
    return "\n".join(
        markdown_table([*header, "All signals", "Summed difference, all signals", "Share of net difference"], rows)
    )


def _phase_cells(found: PhaseRange, limits: list[str]) -> list[str]:
    counts = (found.positive, found.defined, found.fewest_signals, found.most_signals)
    return [*limits, *map(str, counts)]


def phase_table(samples: dict[str, AlignedScores]) -> str:
    """Estremi della differenza media sulle fasi di diradamento, una riga per campione."""
    rows = []
    for label, scores in samples.items():
        values = advantage(scores, MLP)
        found = phase_range(scores.signal_ms, lambda mask, values=values: float(values[mask].mean()))
        rows.append([label, *_phase_cells(found, [_signed(found.lowest), _signed(found.highest)])])
    return "\n".join(markdown_table(["Band minus MLP", *PHASE_HEADER], rows))


def phase_share_table(scores: AlignedScores, groups: Groups) -> str:
    """Estremi delle quote sulle fasi; in ogni fase numeratore e denominatore sono dei suoi soli segnali."""
    values = advantage(scores, MLP)
    rows = []
    for label, group in groups:
        found = phase_range(scores.signal_ms, lambda mask, group=group: net_share(values[mask], group[mask]).share)
        rows.append([label, *_phase_cells(found, [_percent(found.lowest), _percent(found.highest)])])
    return "\n".join(markdown_table(["Share of net difference", *PHASE_HEADER], rows))


def april_table(by_seed: dict[int, AlignedScores]) -> str:
    """Tocchi osservati e previsti e Brier di fascia e reti per seme, su un campione già ristretto."""
    rows = []
    for seed, scores in by_seed.items():
        found = april_half(scores)
        for name in (BAND, MLP, WITHOUT_DISTANCE):
            rates = [_percent(found.observed_rate), _percent(found.predicted_rate[name])]
            rows.append([str(seed), name, str(found.signals), str(found.touches), *rates, f"{found.brier[name]:.5f}"])
    header = ["Seed", "Forecast", "Signals", "Touches", "Observed touch rate", "Predicted touch rate", "Brier"]
    return "\n".join(markdown_table(header, rows))


def reversal_table(first: dict[int, AlignedScores], second: dict[int, AlignedScores]) -> str:
    """MLP completa meno MLP senza distanza nelle due metà, seme per seme, e se il segno si inverte."""
    paired = {seed: second[seed] for seed in first}  # per seme: l'ordine di `second` può essere un altro
    halves = [seed_increases(half, MLP, WITHOUT_DISTANCE) for half in (first, paired)]
    rows = [
        [str(seed), _signed(before), _signed(after), "yes" if reversed_order(first[seed], second[seed]) else "no"]
        for seed, before, after in zip(first, *halves, strict=True)
    ]
    return "\n".join(
        markdown_table(["Seed", "MLP minus without distance, 1-15 April", "16-30 April", "Reversed"], rows)
    )


def side_table(scores: AlignedScores) -> str:
    """Tocchi per lato chiamato dalla MLP; «none» raccoglie pareggi e segnali senza direzione."""
    s = sides(scores.probabilities[MLP], scores.labels)
    called = s.defined & ~s.tied
    rows = []
    for label, mask in (("upper", called & s.called_up), ("lower", called & ~s.called_up), ("none", ~called)):
        upper, lower, _ = outcome_counts(scores.labels[mask])
        rows.append([label, *map(str, (int(mask.sum()), upper + lower, upper, lower))])
    return "\n".join(markdown_table(["Called side", "Signals", "Touches", "Upper first", "Lower first"], rows))


def change_table(changes: list[tuple[str, str, ScoreChange]]) -> str:
    """Variazioni (seme, previsore, valori) dal primo al secondo campione; quella del vantaggio è fascia meno rete."""
    rows = [
        [seed, name, *(_signed(value) for value in (change.band, change.model, change.advantage))]
        for seed, name, change in changes
    ]
    return "\n".join(
        markdown_table(["Seed", "Forecast", "Band change", "Forecast change", "Change in band minus forecast"], rows)
    )
