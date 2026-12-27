"""Fase S18 della riconciliazione: riproduzione al segnale sul campione di validazione (issue #10).

Ogni segnale del campione (`replay_sample`) si riproduce in due tempi (`replay.replay_signal`) e si confronta con
l'esecuzione completa della `Pipeline` (`full_replay`). Le discrepanze osservate devono coincidere esattamente con
l'elenco chiuso delle discrepanze accettate di `expected_issue2.json` (chiave `replay.accepted`, ADR 0012).
"""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Callable, NamedTuple

import numpy as np

from forex_prediction.account import (
    INITIAL_BALANCE_EUR,
    Decision,
    account_decision,
    entry_status_decision,
    no_direction_decision,
)
from forex_prediction.candidate_models import model_at
from forex_prediction.features import TREND_COLUMNS
from forex_prediction.outcomes import SignalBarriers
from forex_prediction.reconcile.core import Stage, describe_differences, failed_stage, fmt
from forex_prediction.replay import (
    PROBABILITY_TOLERANCE,
    EntryCheck,
    SignalDecision,
    SignalReplay,
    excluded_decision,
)
from forex_prediction.replay_sample import sample_instants
from forex_prediction.trade import Choice, Direction, ExpiryMean, TradeLife, choice_direction, signal_choices
from forex_prediction.version_choice import selected_run
from forex_prediction.walkforward import markdown_table

if TYPE_CHECKING:
    from forex_prediction.candidates import Candidates
    from forex_prediction.reconcile.pipeline import Pipeline


class ReferenceModel(NamedTuple):
    """Un modello nel riferimento completo: versione, previsioni sui segnali e media a scadenza da usare."""

    version: str
    signal_ms: np.ndarray
    probabilities: np.ndarray  # (n, 3) sui segnali di `signal_ms`, nell'ordine di `Outcome`
    mean: ExpiryMean


def grid_position(cands: Candidates, signal_ms: int) -> tuple[int, int]:
    """Riga di `signal_ms` in `cands` e sua maschera di `Reason`; motivi −1 se l'istante non è sulla griglia."""
    t = int(signal_ms)
    k = int(np.searchsorted(cands.signal_ms, t))
    if k >= len(cands.signal_ms) or int(cands.signal_ms[k]) != t:
        return k, -1
    return k, int(cands.reasons[k])


def reference_replay(
    p: Pipeline, row: int, k: int, models: dict[str, ReferenceModel], life: Callable[[Direction], TradeLife]
) -> SignalReplay:
    """Esecuzione completa di un segnale ammesso nella forma della riproduzione al segnale (D5).

    `row` è la riga del segnale in `p.barriers` e `p.features`, `k` quella in `p.cands`. Barriere di
    `p.barriers`, soglie di `p.cands.thresholds`, feature di `p.features`; per ogni modello la probabilità al
    segnale, la scelta con `signal_choices` e la sua media a scadenza, l'ingresso con la vita a un lotto
    `life(direzione)` e `account_decision` sui tick completi, saldo 1.000 €. Un modello senza il segnale in
    `signal_ms` non ha voce.
    """
    c, b = p.cands, p.barriers
    t = int(c.signal_ms[k])
    one = SignalBarriers(
        b.signal_ms[row : row + 1], b.mid2[row : row + 1], b.distance_pips[row : row + 1], b.cost_pips[row : row + 1]
    )
    mid2, distance = int(b.mid2[row]), float(b.distance_pips[row])
    probabilities: dict[str, np.ndarray] = {}
    choice: dict[str, int] = {}
    ev_long: dict[str, float] = {}
    ev_short: dict[str, float] = {}
    entries: dict[str, EntryCheck] = {}
    for key, model in models.items():
        found = np.flatnonzero(model.signal_ms == t)
        if len(found) == 0:
            continue
        probabilities[key] = model.probabilities[int(found[0])]
        c_, long_ev, short_ev = signal_choices(one, probabilities[key][None, :], model.mean)
        choice[key], ev_long[key], ev_short[key] = int(c_[0]), float(long_ev[0]), float(short_ev[0])
        direction = choice_direction(choice[key])
        if direction is None:
            no_direction = no_direction_decision(choice[key])
            entries[key] = EntryCheck(no_direction, no_direction, 0, None, -1)
            continue
        one_lot = life(direction)
        decision, trade = account_decision(p.ticks, one_lot, mid2, distance, p.volume_specs, INITIAL_BALANCE_EUR)
        volume_c = -1 if trade is None else trade.volume_c
        entries[key] = EntryCheck(
            decision, entry_status_decision(one_lot.entry.status), int(direction), one_lot.entry, volume_c
        )
    th = c.thresholds
    decision = SignalDecision(
        t,
        0,
        mid2,
        distance,
        float(b.cost_pips[row]),
        int(th.n_expected[k]),
        int(th.n_observed[k]),
        p.features.trend()[row],
        int(p.features.daily_state[row]),
        probabilities,
        choice,
        ev_long,
        ev_short,
    )
    return SignalReplay(decision, entries)


def full_replay(p: Pipeline, signal_ms: int) -> SignalReplay:
    """Esecuzione completa del segnale `signal_ms` di validazione nella forma della riproduzione al segnale (D5).

    Motivi di `p.cands` (−1 fuori griglia; un candidato escluso ha la forma di `excluded_decision`); per ogni
    modello di `p.candidate_models` le probabilità della run selezionata (`selected_run`, le stesse dei Brier di
    S17) e la media a scadenza della versione e del trimestre, la vita a un lotto di `p.trade_lives`; il resto in
    `reference_replay`. Un modello senza la riga del segnale (trend sospeso) non ha voce.
    """
    t = int(signal_ms)
    k, reasons = grid_position(p.cands, t)
    if reasons:
        return SignalReplay(excluded_decision(t, reasons), {})
    row = int(np.searchsorted(p.barriers.signal_ms, t))
    life_index = int(np.searchsorted(p.validation_rows, row))
    if life_index >= len(p.validation_rows) or int(p.validation_rows[life_index]) != row:
        raise ValueError(f"{fmt(t)}: segnale ammesso fuori dalla validazione, senza vita del trade")
    models: dict[str, ReferenceModel] = {}
    for key, quarters in p.candidate_models.items():
        model = model_at(quarters, t)
        quarter = quarters.index(model)
        _, signals, _, run_probabilities = selected_run(
            model.family, model.version, p.logistic, p.boosting, p.mlp
        ).quarters[quarter]
        models[key] = ReferenceModel(model.version, signals, run_probabilities, p.expiry_means[model.version][quarter])
    return reference_replay(p, row, k, models, lambda direction: p.trade_lives[direction][life_index])


class ReplayDifference(NamedTuple):
    """Una discrepanza della riproduzione: istante, campo, modello (`""` per i campi del segnale), valori come testo."""

    instant: str
    field: str
    model: str
    replayed: str
    full: str


def _text(value) -> str:
    """Testo di un valore: interi e float con `str` (il float alla rappresentazione esatta, `nan` compreso)."""
    return str(float(value)) if isinstance(value, (float, np.floating)) else str(int(value))


def _probabilities_text(p: np.ndarray | None) -> str:
    return "-" if p is None else str([float(x) for x in p])


def _entry_fields(check: EntryCheck | None) -> list[tuple[str, str]]:
    """Campi confrontati della verifica dell'ingresso, come testo; `-` per un modello assente o senza quotazione."""
    if check is None:
        return [(f, "-") for f in ("one_lot", "decision", "direction", "entry_ms", "price", "volume_c")]
    return [
        ("one_lot", check.one_lot.name),
        ("decision", check.decision.name),
        ("direction", Direction(check.direction).name if check.direction else "NONE"),
        ("entry_ms", "-" if check.entry is None else str(check.entry.ms)),
        ("price", "-" if check.entry is None else str(check.entry.price)),
        ("volume_c", str(check.volume_c)),
    ]


def _signal_fields(d: SignalDecision) -> list[tuple[str, str]]:
    fields = [(f, _text(getattr(d, f))) for f in ("mid2", "distance_pips", "cost_pips", "n_expected", "n_observed")]
    fields += [(name, _text(v)) for name, v in zip(TREND_COLUMNS, d.features)]
    return fields + [("daily_state", _text(d.daily_state))]


def replay_differences(full: SignalReplay, replayed: SignalReplay) -> list[ReplayDifference]:
    """Discrepanze della riproduzione rispetto all'esecuzione completa dello stesso segnale.

    Con motivi diversi si riporta solo `reasons` (un segnale escluso non ha altri campi). Altrimenti un elemento
    per campo diverso: prima i campi del segnale, poi per modello (in ordine di chiave) probabilità, scelta e
    verifica dell'ingresso. Interi, motivi, stati, scelte, feature, distanza e costo si confrontano esattamente
    (D6); le probabilità entro `PROBABILITY_TOLERANCE`. Una scelta diversa resta una discrepanza anche con le
    probabilità entro la tolleranza.
    """
    f, r = full.decision, replayed.decision
    at = fmt(f.signal_ms)
    if f.reasons != r.reasons:
        return [ReplayDifference(at, "reasons", "", str(r.reasons), str(f.reasons))]
    out = [
        ReplayDifference(at, name, "", rv, fv)
        for (name, fv), (_, rv) in zip(_signal_fields(f), _signal_fields(r))
        if fv != rv
    ]
    for key in sorted(set(f.choice) | set(r.choice)):
        fp, rp = f.probabilities.get(key), r.probabilities.get(key)
        same = fp is not None and rp is not None and float(np.abs(fp - rp).max()) <= PROBABILITY_TOLERANCE
        if not same:
            out.append(ReplayDifference(at, "probabilities", key, _probabilities_text(rp), _probabilities_text(fp)))
        fc, rc = f.choice.get(key), r.choice.get(key)
        if fc != rc:
            out.append(
                ReplayDifference(
                    at, "choice", key, "-" if rc is None else Choice(rc).name, "-" if fc is None else Choice(fc).name
                )
            )
        for (name, fv), (_, rv) in zip(_entry_fields(full.entries.get(key)), _entry_fields(replayed.entries.get(key))):
            if fv != rv:
                out.append(ReplayDifference(at, name, key, rv, fv))
    return out


def format_difference(d: ReplayDifference) -> str:
    """«AAAA-MM-GG HH:MM:SS campo [modello]: riproduzione X, completa Y»; senza modello per i campi del segnale."""
    model = f" [{d.model}]" if d.model else ""
    return f"{d.instant} {d.field}{model}: riproduzione {d.replayed}, completa {d.full}"


def max_probability_gap(pairs: list[tuple[SignalReplay, SignalReplay]]) -> float:
    """Scarto assoluto massimo fra le probabilità complete e riprodotte dei modelli presenti in entrambe (0 senza)."""
    gaps = [
        float(np.abs(full.decision.probabilities[key] - replayed.decision.probabilities[key]).max())
        for full, replayed in pairs
        for key in full.decision.probabilities.keys() & replayed.decision.probabilities.keys()
    ]
    return max(gaps, default=0.0)


def replay_counts(sample: dict[str, np.ndarray], replays: list[SignalReplay]) -> dict:
    """Conteggi della riproduzione: campione per categoria, istanti, ammessi, scelte e decisioni del conto per modello.

    `replays` sono le riproduzioni degli istanti di `sample_instants(sample)`. Le scelte `none` contano anche la
    parità positiva; le decisioni sono quelle del conto (`EntryCheck.decision`), per nome di `Decision`.
    """
    choices: dict[str, Counter] = {}
    entries: dict[str, Counter] = {}
    for r in replays:
        for key, c in r.decision.choice.items():
            direction = choice_direction(c)
            choices.setdefault(key, Counter())["none" if direction is None else direction.name.lower()] += 1
            entries.setdefault(key, Counter())[r.entries[key].decision.name] += 1
    return {
        "sample": {category: len(v) for category, v in sample.items()},
        "instants": len(replays),
        "admitted": sum(r.decision.reasons == 0 for r in replays),
        "choices": {k: {name: c[name] for name in ("long", "short", "none")} for k, c in choices.items()},
        "entries": {k: {d.name: c[d.name] for d in Decision if c[d.name]} for k, c in entries.items()},
    }


def flatten_labels(value, prefix: str = "") -> dict[str, object]:
    """Dizionari annidati in etichette «a b c» → valore; un valore non dizionario resta com'è.

    Serve a confrontare i conteggi osservati con quelli attesi voce per voce (`describe_differences`).
    """
    if not isinstance(value, dict):
        return {prefix: value}
    out: dict[str, object] = {}
    for key, v in value.items():
        out |= flatten_labels(v, f"{prefix} {key}".strip())
    return out


def sample_table(sample: dict[str, np.ndarray], pairs: list[tuple[SignalReplay, SignalReplay]]) -> list[str]:
    """Una riga per categoria: istanti, ammessi nell'esecuzione completa e istanti con discrepanze."""
    by_instant = dict(zip(sample_instants(sample).tolist(), pairs))
    rows = []
    for category, instants in sample.items():
        chosen = [by_instant[int(t)] for t in instants]
        admitted = sum(full.decision.reasons == 0 for full, _ in chosen)
        differing = sum(bool(replay_differences(full, replayed)) for full, replayed in chosen)
        rows.append([category, str(len(chosen)), str(admitted), str(differing)])
    return markdown_table(["categoria", "istanti", "ammessi (completa)", "con discrepanze"], rows)


class ReplayComparison(NamedTuple):
    """Confronto di una riproduzione con i valori attesi: discrepanze, conteggi e parte comune del report."""

    observed: list[ReplayDifference]
    accepted: list[ReplayDifference]
    new: list[ReplayDifference]
    gone: list[ReplayDifference]
    counts: dict
    labels: list[str]
    got_values: list
    exp_values: list
    instants_expected: object
    gap: float
    report: list[str]  # tabella del campione, discrepanze accettate e scarto massimo

    @property
    def ok(self) -> bool:
        """Le discrepanze osservate sono esattamente le accettate e i conteggi gli attesi."""
        return self.observed == self.accepted and self.got_values == self.exp_values

    def detail_lines(self) -> list[str]:
        """Conteggi che differiscono, discrepanze nuove e discrepanze accettate assenti."""
        lines = describe_differences(self.labels, self.got_values, self.exp_values, limit=len(self.labels))
        lines += [f"discrepanza nuova: {format_difference(d)}" for d in self.new]
        return lines + [f"discrepanza accettata assente: {format_difference(d)}" for d in self.gone]


def compare_replay(
    sample: dict[str, np.ndarray],
    pairs: list[tuple[SignalReplay, SignalReplay]],
    expected: dict,
    extra_counts: dict | None = None,
) -> ReplayComparison:
    """Confronta le coppie (completa, riproduzione) con `expected` (`accepted` e `counts` di una chiave attesa).

    `extra_counts` si aggiunge ai conteggi osservati. Senza `accepted` l'elenco è vuoto e senza `counts` i
    conteggi attesi sono assenti: la fase fallisce ma mostra la tabella (prima esecuzione).
    """
    observed = sorted(d for full, replayed in pairs for d in replay_differences(full, replayed))
    accepted = sorted(ReplayDifference(*row) for row in expected.get("accepted", []))
    counts = replay_counts(sample, [replayed for _, replayed in pairs]) | (extra_counts or {})
    got, exp = flatten_labels(counts), flatten_labels(expected.get("counts") or {})
    labels = list(got) + [k for k in exp if k not in got]
    gap = max_probability_gap(pairs)
    report = [
        "Campione per categoria (un istante in più categorie si riproduce una volta):",
        "",
        *sample_table(sample, pairs),
        "",
        "Discrepanze accettate:" if accepted else "Nessuna discrepanza accettata.",
        *(f"- {format_difference(d)} (ADR 0012)" for d in accepted),
        "",
        f"Scarto massimo delle probabilità: {gap:.3g} (tolleranza {PROBABILITY_TOLERANCE:g})",
    ]
    return ReplayComparison(
        observed,
        accepted,
        [d for d in observed if d not in accepted],
        [d for d in accepted if d not in observed],
        counts,
        labels,
        [got.get(k) for k in labels],
        [exp.get(k) for k in labels],
        exp.get("instants"),
        gap,
        report,
    )


def replay_stages(p: Pipeline, expected: dict) -> list[Callable[[], Stage]]:
    def s18() -> Stage:
        name = "Riproduzione al segnale: decisione e ingresso"
        exp_text = "discrepanze uguali all'elenco `replay.accepted`, conteggi del campione attesi"
        try:
            sample, pairs = p.replay_sample, p.replay_pairs
        except (RuntimeError, ValueError) as err:  # ValueError: modelli o trimestri incoerenti (`candidate_models`)
            return failed_stage("S18", name, exp_text, err)
        # senza la chiave `replay` (prima esecuzione) l'elenco è vuoto e i conteggi None: la fase fallisce ma mostra
        # la tabella
        cmp = compare_replay(sample, pairs, expected.get("replay", {}))

        def detail() -> str:
            lines = cmp.detail_lines()
            if "replay" not in expected:
                lines.append(
                    "valori attesi della riproduzione al segnale assenti da expected_issue2.json (chiave `replay`)"
                )
            return "\n".join(lines + ["", *cmp.report])

        return Stage(
            "S18",
            name,
            f"{exp_text}: {len(cmp.accepted)} accettate, istanti {cmp.instants_expected}",
            f"{len(cmp.observed)} discrepanze ({len(cmp.new)} nuove, {len(cmp.gone)} accettate assenti), "
            f"{cmp.counts['instants']} istanti, scarto massimo {cmp.gap:.3g}",
            cmp.ok,
            detail,
            report="## Riproduzione al segnale\n\n" + "\n".join(cmp.report),
        )

    return [s18]
