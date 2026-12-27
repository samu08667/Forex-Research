"""Perché la potenza del #66 si scosta dal caso normale: diagnosi degli studi già simulati, scritta dopo i risultati.

Rifà gli studi di `scripts/economic_power.py` sul solo periodo osservato e li divide secondo la presenza del blocco
peggiore, cioè quello con il contributo più basso (`blocks.block_contributions`). Questa divisione è solo descrittiva:
la prova diretta neutralizza quel blocco nella popolazione, riporta la media a zero e rifà gli studi. Lo fa in due modi:
blocco svuotato (resta fra i blocchi, senza trade) e blocco azzerato (stessi trade meno la loro media). La media della
serie si riporta a zero dopo, quindi quella del blocco azzerato non resta esattamente zero. Scompone poi
lo scarto fra effetto minimo simulato e formula, anche per le popolazioni neutralizzate. Non cambia ipotesi, soglie o
risultati del resoconto: stampa solo aggregati, in inglese.

Uso: `uv run python docs/superpowers/plans/2026-12-26-issue-66-diagnosi.py`
"""

import sys
from dataclasses import replace
from itertools import repeat

import numpy as np

from forex_prediction.blocks import BLOCK_WEEKS, N_RESAMPLES, SEED, block_contributions, block_sums
from forex_prediction.brier import ECONOMIC_BOUNDARIES
from forex_prediction.calibration_tables import titled
from forex_prediction.economic_power import (
    SeriesBlocks,
    StudyEffects,
    centred_blocks,
    cluster_error,
    detection,
    effective_blocks,
    minimum_effect,
    normal_minimum_effect,
    simulate_studies,
    trimmed_critical,
    trimmed_limit,
)
from forex_prediction.economic_power_tables import EFFECTS, MIN_EFFECTIVE_BLOCKS
from forex_prediction.economic_robustness_tables import number
from forex_prediction.economic_start import start_economic_analysis
from forex_prediction.parallel import training_map, training_workers
from forex_prediction.reconcile.economic import pip_series
from forex_prediction.walkforward import markdown_table

# Copia voluta di `STUDIES` di `scripts/economic_power.py`: `scripts/` non è un pacchetto importabile da qui.
STUDIES = 4_000


def drawn_blocks(blocks: SeriesBlocks) -> np.ndarray:
    """Quante volte ogni studio di `simulate_studies` ha estratto ogni blocco: la prima estrazione del generatore."""
    rng = np.random.default_rng([SEED, blocks.weeks, 1])
    return rng.multinomial(blocks.n_blocks, np.full(blocks.n_blocks, 1 / blocks.n_blocks), size=STUDIES)


def worst_block(blocks: SeriesBlocks) -> tuple[int, float]:
    """Il blocco con il contributo più basso e la sua parte del quadrato dell'errore standard per blocchi."""
    contributions = block_contributions(blocks.net_pips, blocks.block, blocks.n_blocks)
    worst = int(np.argmin(contributions))
    return worst, float(contributions[worst] ** 2 / (contributions**2).sum())


def neutralised(blocks: SeriesBlocks) -> dict[str, SeriesBlocks]:
    """La popolazione osservata e le due con il blocco peggiore neutralizzato, tutte con media zero.

    Nel blocco azzerato la media dei trade si toglie prima di ricentrare la serie: alla fine è sotto
    zero, ma meno di prima.
    """
    own = blocks.block == worst_block(blocks)[0]
    emptied = blocks.net_pips[~own]
    level = blocks.net_pips - np.where(own, blocks.net_pips[own].mean(), 0.0)
    return {
        "as observed": blocks,
        "worst block emptied": replace(blocks, net_pips=emptied - emptied.mean(), block=blocks.block[~own]),
        "worst block zeroed, then re-centred": replace(blocks, net_pips=level - level.mean()),
    }


def gap_parts(blocks: SeriesBlocks, study: StudyEffects, times: np.ndarray) -> list[float]:
    """Formula, scarto dell'effetto minimo simulato, e sue parti: medie, braccio inferiore tipico, resto."""
    sums, sizes = block_sums(blocks.net_pips, blocks.block, blocks.n_blocks)
    means = (times @ sums) / (times @ sizes)
    error = cluster_error(blocks)
    formula = normal_minimum_effect(error)
    width = normal_minimum_effect(error, power=0.5)
    centre = float(np.quantile(-means, 0.8)) - (formula - width)
    arm = float(np.median(study.lower_95 + means)) - width
    gap = minimum_effect(study.lower_95).value - formula
    return [formula, gap, centre, arm, gap - centre - arm]


def main() -> int:
    _, p, _, problems = start_economic_analysis()
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1
    cases = [
        ([name, str(weeks)], population, own)
        for name, trades in pip_series(p.economic_simulations).items()
        for weeks in BLOCK_WEEKS
        if effective_blocks(blocks := centred_blocks(trades, weeks, ECONOMIC_BOUNDARIES)) >= MIN_EFFECTIVE_BLOCKS
        for population, own in neutralised(blocks).items()
    ]
    populations = [own for _, _, own in cases]
    with training_map(training_workers()) as mapper:
        studies = list(mapper(simulate_studies, populations, repeat(1), repeat(STUDIES), repeat(N_RESAMPLES)))

    split, powers, gaps, tests = [], [], [], []
    for (key, population, blocks), study in zip(cases, studies):
        times = drawn_blocks(blocks)
        if not np.array_equal(
            study.trimmed, [trimmed_critical(np.repeat(blocks.net_pips, own[blocks.block])) for own in times]
        ):
            print(f"{key}: blocchi estratti non abbinati agli studi", file=sys.stderr)
            return 1
        parts = [number(v, 4) for v in gap_parts(blocks, study, times)]
        passed = detection(study.lower_95, 0.0)
        shares = [number(v, 3) for v in (passed.value, passed.lower, passed.upper)]
        tests.append([*key, population, number(effective_blocks(blocks), 1), *shares, *parts])
        if population != "as observed":
            continue
        worst, share = worst_block(blocks)
        without = times[:, worst] == 0
        groups = (without, ~without)
        split.append(
            [
                *key,
                number(share, 3),
                number(float(without.mean()), 3),
                *[number(float((study.lower_95[g] < 0).mean()), 3) for g in groups],
                *[number(float(np.median(study.half_width[g])), 4) for g in groups],
                number(trimmed_limit(blocks), 4),
            ]
        )
        powers.append([*key, *[number(float((study.lower_95[g] < e).mean()), 3) for e in EFFECTS for g in groups]])
        gaps.append([*key, *parts])
    header = ["Series", "Weeks"]
    columns = ["Worst block share", "Studies without it", "False positives without", "False positives with"]
    columns += ["Half-width without", "Half-width with", "Trimmed limit"]
    print("\n".join(titled("Worst block", "\n".join(markdown_table([*header, *columns], split)))))
    columns = [f"{e} {g}" for e in EFFECTS for g in ("without", "with")]
    print("\n".join(titled("Power at 95%", "\n".join(markdown_table([*header, *columns], powers)))))
    parts = ["Formula", "Gap", "From the means", "From the typical lower arm", "Rest"]
    print("\n".join(titled("Simulated minus formula", "\n".join(markdown_table([*header, *parts], gaps)))))
    columns = ["Population", "Effective", "False positives", "Lower", "Upper", *parts]
    print("\n".join(titled("Worst block neutralised", "\n".join(markdown_table([*header, *columns], tests)))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
