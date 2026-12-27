"""Tabelle della potenza economica (issue #66), in inglese come il resoconto.

I calcoli sono di `economic_power`; si arrotonda solo qui. «Weeks» è la durata dei blocchi. L'orizzonte osservato è il
più corto fra quelli simulati. Una serie con troppo pochi blocchi effettivi resta in ogni tabella, con i valori che
dipendono dalla potenza o dall'errore standard sostituiti da `WITHHELD`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from forex_prediction.blocks import BlockInterval, CheckOutcome, DependenceCheck
from forex_prediction.economic_power import (
    Estimate,
    SeriesBlocks,
    StudyEffects,
    cluster_error,
    detection,
    effective_blocks,
    error_ratio_range,
    minimum_effect,
    near_zero,
    normal_minimum_effect,
    required_weeks,
    trimmed_limit,
)
from forex_prediction.economic_robustness_tables import PIP_DIGITS, number
from forex_prediction.walkforward import markdown_table

EFFECTS = (0.5, 1.0, 2.0)  # pip netti per trade, fissati prima dell'analisi
MIN_EFFECTIVE_BLOCKS = 5  # scelta di giudizio, fissata prima di calcolare le potenze
RULES = {"95%": "lower_95", "90%": "lower_90", "trimmed": "trimmed", "both": "both"}  # campi di `StudyEffects`
LEVELS = {"95%": 0.95, "90%": 0.90}  # le sole regole il cui effetto minimo è proporzionale all'errore standard
OUTCOMES = {
    CheckOutcome.INDEPENDENT: "no dependence detected",
    CheckOutcome.DEPENDENT: "dependence detected",
    CheckOutcome.INDETERMINATE: "indeterminate",
}
WITHHELD, NOT_REACHABLE, NOT_ESTIMATED = "too unstable to report", "not reachable", "not estimated"
NO_RANGE = "cannot be estimated"  # rapporto fra errori standard indefinito
SHARE_DIGITS = 3


@dataclass(frozen=True)
class SeriesPower:
    """Una serie a una durata dei blocchi: trade, intervallo originale a quella durata e studi per orizzonte.

    `studies` ha per chiave l'orizzonte in periodi osservati; è vuoto se la serie non è riportabile.
    """

    name: str
    blocks: SeriesBlocks
    interval: BlockInterval
    studies: dict[int, StudyEffects]

    @property
    def reported(self) -> bool:
        """Se i blocchi effettivi bastano per riportare potenza, effetto minimo e settimane."""
        return effective_blocks(self.blocks) >= MIN_EFFECTIVE_BLOCKS

    @property
    def observed(self) -> StudyEffects:
        """Gli studi lunghi quanto il periodo osservato."""
        return self.studies[min(self.studies)]

    @property
    def key(self) -> list[str]:
        """Le prime due celle di ogni riga."""
        return [self.name, str(self.blocks.weeks)]


def _interval(lower: float, upper: float, digits: int) -> str:
    return f"{number(lower, digits)} to {number(upper, digits)}"


def _share(share: Estimate) -> str:
    """Una probabilità con il suo intervallo di simulazione."""
    return f"{number(share.value, SHARE_DIGITS)} ({_interval(share.lower, share.upper, SHARE_DIGITS)})"


def sample_table(cases: list[SeriesPower]) -> str:
    """Conteggi, media e dispersione osservate, ed estrazioni indefinite dell'intervallo originale."""
    rows = []
    for case in cases:
        pips = case.blocks.net_pips
        deviation = float(pips.std(ddof=1)) if len(pips) > 1 else math.nan
        reason = f"{WITHHELD}: fewer than {MIN_EFFECTIVE_BLOCKS} effective blocks"
        rows.append(
            [
                *case.key,
                str(case.blocks.n_blocks),
                str(len(np.unique(case.blocks.block))),
                number(effective_blocks(case.blocks), 1),
                str(len(pips)),
                number(case.interval.mean, PIP_DIGITS, "undefined"),
                number(deviation, PIP_DIGITS, "undefined"),
                str(case.interval.undefined),
                "yes" if case.reported else reason,
            ]
        )
    header = ["Series", "Weeks", "Blocks", "Active", "Effective", "Known", "Observed mean", "Trade deviation"]
    return "\n".join(markdown_table([*header, "Undefined draws", "Reported"], rows))


def dependence_table(checks: list[tuple[str, DependenceCheck]]) -> str:
    """Una riga per verifica; accanto al massimo di più serie i nomi di quelle senza correlazione definita."""
    rows = []
    for name, check in checks:
        correlation = number(check.observed_max, PIP_DIGITS, "undefined")
        if check.undefined_series and not math.isnan(check.observed_max):
            correlation += f" (undefined for {', '.join(check.undefined_series)})"
        threshold = number(check.threshold, PIP_DIGITS, "undefined")
        rows.append(
            [name, str(check.weeks), correlation, threshold, str(check.defined_shuffles), OUTCOMES[check.outcome]]
        )
    header = ["Series", "Weeks", "Correlation", "Threshold", "Defined shuffles", "Outcome"]
    return "\n".join(markdown_table(header, rows))


def study_table(cases: list[SeriesPower]) -> str:
    """Studi senza risposta sul primo criterio ed estrazioni indefinite degli altri, all'orizzonte osservato e oltre."""
    rows = []
    for case in cases:
        if not case.reported:
            rows.append([*case.key, *[WITHHELD] * 4])
            continue
        longer = [study for study in case.studies.values() if study is not case.observed]
        counts = [case.observed.unanswered, case.observed.undefined_draws]
        counts += [sum(s.unanswered for s in longer), sum(s.undefined_draws for s in longer)]
        rows.append([*case.key, *map(str, counts)])
    header = ["Series", "Weeks"]
    for horizon in ("observed horizon", "longer horizons"):
        header += [f"Unanswered, {horizon}", f"Undefined draws, {horizon}"]
    return "\n".join(markdown_table(header, rows))


def precision_table(cases: list[SeriesPower]) -> str:
    """Errore standard per blocchi, metà tipica dell'intervallo al 95% e quota di limiti sopra zero senza vantaggio."""
    rows = []
    for case in cases:
        if not case.reported:
            rows.append([*case.key, *[WITHHELD] * 3])
            continue
        error = number(cluster_error(case.blocks), PIP_DIGITS)
        half_width = number(float(np.nanmedian(case.observed.half_width)), PIP_DIGITS)
        rows.append([*case.key, error, half_width, _share(detection(case.observed.lower_95, 0.0))])
    header = ["Series", "Weeks", "Block standard error", "Median half-width", "False positives at zero"]
    return "\n".join(markdown_table(header, rows))


def minimum_table(cases: list[SeriesPower]) -> str:
    """Effetto minimo rilevabile sul periodo osservato, in pip netti per trade, con le due incertezze e la formula."""
    rows = []
    for case in cases:
        if not case.reported:
            rows.append([*case.key, "all", *[WITHHELD] * 4])
            continue
        ratios, error = error_ratio_range(case.blocks), cluster_error(case.blocks)
        for rule, field in RULES.items():
            found = minimum_effect(getattr(case.observed, field))
            sampling = formula = NOT_ESTIMATED
            if rule in LEVELS:
                sampling = NO_RANGE
                if not math.isnan(ratios[0]):
                    sampling = _interval(*(found.value * ratio for ratio in ratios), PIP_DIGITS)
                formula = number(normal_minimum_effect(error, LEVELS[rule]), PIP_DIGITS)
            simulation = _interval(found.lower, found.upper, PIP_DIGITS)
            rows.append([*case.key, rule, number(found.value, PIP_DIGITS), simulation, sampling, formula])
    header = ["Series", "Weeks", "Rule", "Minimum effect", "Simulation interval", "Sampling range", "Formula"]
    return "\n".join(markdown_table(header, rows))


def power_table(cases: list[SeriesPower]) -> str:
    """Probabilità di ogni criterio sul periodo osservato, per gli effetti fissati."""
    rows = []
    for case in cases:
        if not case.reported:
            rows.append([*case.key, "all", *[WITHHELD] * 5])
            continue
        study = case.observed
        for effect in EFFECTS:
            shares = [
                detection(study.lower_95, effect),
                detection(study.lower_90, effect),
                near_zero(study.lower_95, effect),
                detection(study.trimmed, effect),
                detection(study.both, effect),
            ]
            rows.append([*case.key, number(effect, 1), *map(_share, shares)])
    header = ["Series", "Weeks", "Effect", "P(95%)", "P(90%)", "P(near zero)", "P(trimmed)", "P(both)"]
    return "\n".join(markdown_table(header, rows))


@dataclass(frozen=True)
class _Horizons:
    """Settimane del periodo osservato e dell'orizzonte più lungo: fuori da qui le settimane sono solo un limite."""

    first: int
    last: int

    def text(self, weeks: float, per_week: float = 1.0) -> str:
        """Settimane di `required_weeks`, o trade con `per_week` trade alla settimana."""
        if math.isinf(weeks):
            return NOT_REACHABLE
        if weeks <= self.first:
            return f"{self.first * per_week:,.0f} or fewer"
        if weeks <= self.last:
            return f"{weeks * per_week:,.0f}"
        return f"more than {self.last * per_week:,.0f}"  # anche `nan`: non basta l'ultimo orizzonte

    def sampling(self, weeks: float, ratio: float) -> str:
        """Un estremo dell'incertezza campionaria: le settimane vanno con il quadrato dell'errore standard.

        Se `weeks` è solo un limite, anche l'estremo lo è: più di `last` per il quadrato del rapporto, o al più
        `first` per lo stesso quadrato, senza uscire dagli orizzonti simulati.
        """
        if math.isnan(weeks):
            return f"more than {min(self.last * ratio**2, self.last):,.0f}"
        if weeks <= self.first:
            return f"{max(self.first * ratio**2, self.first):,.0f} or fewer"
        return self.text(weeks * ratio**2)


def required_table(cases: list[SeriesPower], period_weeks: int) -> str:
    """Settimane e trade perché ogni regola veda ogni effetto con la potenza obiettivo.

    `period_weeks` sono le settimane del periodo osservato; i trade seguono la frequenza osservata.
    """
    rows = []
    for case in cases:
        if not case.reported:
            rows.append([*case.key, "all", "all", *[WITHHELD] * 3])
            continue
        ratios = error_ratio_range(case.blocks)
        horizons = _Horizons(min(case.studies) * period_weeks, max(case.studies) * period_weeks)
        per_week = len(case.blocks.net_pips) / period_weeks
        for rule, field in RULES.items():
            minimum = {h: minimum_effect(getattr(study, field)).value for h, study in case.studies.items()}
            # con dati illimitati il limite inferiore tende alla media, che senza vantaggio è zero
            limit = 0.0 if rule in LEVELS else trimmed_limit(case.blocks)
            for effect in EFFECTS:
                weeks = required_weeks(minimum, effect, limit, period_weeks)
                sampling = NOT_ESTIMATED
                if rule in LEVELS:
                    sampling = NO_RANGE
                    if not math.isnan(ratios[0]):
                        sampling = " to ".join(horizons.sampling(weeks, ratio) for ratio in ratios)
                needed = [horizons.text(weeks), horizons.text(weeks, per_week)]
                rows.append([*case.key, rule, number(effect, 1), *needed, sampling])
    header = ["Series", "Weeks", "Rule", "Effect", "Required weeks", "Required trades", "Sampling range"]
    return "\n".join(markdown_table(header, rows))
