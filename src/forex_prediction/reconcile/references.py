"""Fasi S9-S11 della riconciliazione: riferimento principale, indicatori dei modelli, riferimento per fascia."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Callable
from zoneinfo import ZoneInfo

import numpy as np

from forex_prediction.brier import QUARTER_STARTS_UTC, band_validation_report, training_set, utc_ms, validation_report
from forex_prediction.candidates import DailyTrend
from forex_prediction.features import constant_session_indicators, h4_trend_pips
from forex_prediction.outcomes import Outcome
from forex_prediction.reconcile.core import (
    H4,
    QUARTER_LABELS,
    Stage,
    describe_differences,
    first_difference,
    fmt,
    per_quarter,
)
from forex_prediction.sessions import CENTERS, SESSION_HOURS

if TYPE_CHECKING:
    from forex_prediction.reconcile.pipeline import Pipeline


def band_reference_problems(outcomes, reports) -> list[str]:
    """Anomalie del riferimento per fascia, ricalcolate in modo indipendente dai soli conteggi.

    Per ogni confine: le fasce devono sommare all'addestramento complessivo, ogni fascia deve avere i tre
    esiti, le probabilità riportate devono essere i conteggi divisi per gli esempi e il Brier del trimestre
    deve coincidere con la forma chiusa `Σp² − 2Σq·p + 1`, pesata per i segnali di ciascuna fascia. La fascia
    si ricava qui dall'ora UTC, senza usare `hour_band`.
    """
    band = (outcomes.signal_ms // H4) % 6
    problems = []
    for q_idx, r in enumerate(reports):
        where = f"confine {fmt(r.quarter_start_ms)}"
        total = training_set(outcomes, r.quarter_start_ms)
        summed = (
            sum(t.n for t in r.training),
            tuple(sum(t.counts[k] for t in r.training) for k in range(3)),
            sum(t.pending for t in r.training),
        )
        if summed != (total.n, total.counts, total.pending):
            problems.append(f"{where}: fasce {summed} diverse dall'addestramento complessivo")
        for b, t in enumerate(r.training):
            for k in range(3):
                if t.counts[k] == 0:
                    problems.append(f"{where}: fascia {b} senza esito {Outcome(k).name} nell'addestramento")
        probs = [np.array(t.counts, dtype=float) / t.n if t.n else np.full(3, np.nan) for t in r.training]
        for b, (pr, shown) in enumerate(zip(probs, r.probabilities)):
            if not np.isnan(pr).any() and np.abs(pr - shown).max() > 1e-15:
                problems.append(
                    f"{where}: probabilità della fascia {b} {shown.tolist()} diverse dalla forma chiusa "
                    f"dai conteggi {pr.tolist()}"
                )
        end = QUARTER_STARTS_UTC[q_idx + 1]
        sel = (
            (outcomes.signal_ms >= r.quarter_start_ms)
            & (outcomes.signal_ms < end)
            & (outcomes.outcome != Outcome.INDETERMINATE)
        )
        closed = 0.0
        for b in range(6):
            lab = outcomes.outcome[sel & (band == b)].astype(np.int64)
            if len(lab):
                q = np.bincount(lab, minlength=3) / len(lab)
                closed += len(lab) * float((probs[b] ** 2).sum() - 2 * (q * probs[b]).sum() + 1)
        if r.n and abs(closed / r.n - r.brier) > 1e-12:
            problems.append(f"{where}: Brier {r.brier} diverso dalla forma chiusa dai conteggi {closed / r.n}")
    return problems


def reference_stages(p: Pipeline, expected: dict) -> list[Callable[[], Stage]]:
    def s9() -> Stage:
        reports, overall = validation_report(p.outcomes)
        b = expected["brier"]
        q = [round(r.brier, 5) for r in reports]
        got = (round(reports[0].brier, 5), round(overall, 5), sum(r.n for r in reports))
        exp = (b["q1"], b["total"], b["signals"])

        def detail() -> str:
            lines = describe_differences(
                ["Brier primo trimestre", "Brier complessivo", "segnali"], list(got), list(exp)
            )
            lines.append(f"segnali per trimestre: {[r.n for r in reports]}")
            return (
                "\n".join(lines)
                + "\n"
                + (
                    f"Brier trimestrali {q}; complessivo {overall:.6f} su {sum(r.n for r in reports)} segnali\n"
                    f"differenza dal primo trimestre {reports[0].brier - b['q1']:+.6f}, "
                    f"complessivo {overall - b['total']:+.6f}\n"
                    "Se S8 è OK il problema è solo nel calcolo: "
                    "confrontare con la forma chiusa dai conteggi dell'addestramento."
                )
            )

        return Stage(
            "S9",
            "Brier del riferimento storico: primo trimestre, complessivo, segnali",
            f"Q1 {exp[0]}, totale {exp[1]}, {exp[2]} segnali",
            f"Q1 {got[0]}, totale {got[1]}, {got[2]} segnali; trimestri {q}",
            got == exp,
            detail,
        )

    def s10() -> Stage:
        f = p.features
        e = expected["examples"]["aug5"]
        sessions = [per_quarter(f.signal_ms, f.sessions[:, k] == 1) for k in range(len(CENTERS))]
        retained = [
            per_quarter(f.signal_ms, f.daily_state == DailyTrend.RETAINED_SCHEDULED),
            per_quarter(f.signal_ms, f.daily_state == DailyTrend.RETAINED_GAP),
        ]
        h4 = h4_trend_pips(p.h4, p.sessions, np.array([utc_ms(e["h4_missing_utc"]), utc_ms(e["signal_utc"])]))
        i = int(np.searchsorted(f.signal_ms, utc_ms(e["signal_utc"])))
        admitted = i < len(f.signal_ms) and int(f.signal_ms[i]) == utc_ms(e["signal_utc"])
        aug5 = (bool(np.isnan(h4[0])), round(float(h4[1]), 2), fmt(int(f.expiry_ms[i])) if admitted else "non ammesso")
        exp_sessions = [expected["sessions"][c] for c in CENTERS]
        exp_retained = [expected["daily_retained"]["scheduled"], expected["daily_retained"]["gap"]]
        exp_aug5 = (True, round(e["h4_pips"], 2), e["expiry_utc"])
        in_val = (f.signal_ms >= QUARTER_STARTS_UTC[0]) & (f.signal_ms < QUARTER_STARTS_UTC[-1])
        o = p.outcomes
        groups = [(o.outcome != Outcome.INDETERMINATE) & (o.known_ms < a) for a in QUARTER_STARTS_UTC[:4]]
        groups += [
            (f.signal_ms >= a) & (f.signal_ms < b) for a, b in zip(QUARTER_STARTS_UTC[:-1], QUARTER_STARTS_UTC[1:])
        ]
        constant = [c for g in groups for c in constant_session_indicators(f.sessions[g])]
        checks = {
            "base senza nan": bool(not np.isnan(f.base()).any()),
            "trend senza nan nei trimestri": bool(not np.isnan(f.trend()[in_val]).any()),
            "nessun indicatore costante": not constant,
        }
        ok = sessions == exp_sessions and retained == exp_retained and aug5 == exp_aug5 and all(checks.values())

        def detail() -> str:
            states = (
                (DailyTrend.RETAINED_SCHEDULED, "trend conservato dopo pausa programmata"),
                (DailyTrend.RETAINED_GAP, "trend conservato per lacuna"),
            )
            labels = [f"{name}, {q}" for _, name in states for q in QUARTER_LABELS]
            lines = describe_differences(labels, [*retained[0], *retained[1]], [*exp_retained[0], *exp_retained[1]])
            lines.append(f"controlli: {checks}" + (f" (costanti: {sorted(set(constant))})" if constant else ""))
            for k, center in enumerate(CENTERS):
                q = first_difference(sessions[k], exp_sessions[k])
                if q is None:
                    continue
                a, b = QUARTER_STARTS_UTC[q], QUARTER_STARTS_UTC[q + 1]
                tz = ZoneInfo(SESSION_HOURS[center][0])
                sel = (f.signal_ms >= a) & (f.signal_ms < b) & (f.sessions[:, k] == 1)
                days = Counter(
                    datetime.fromtimestamp(int(t) / 1000, tz=timezone.utc).astimezone(tz).strftime("%Y-%m-%d %a")
                    for t in f.signal_ms[sel]
                )
                lines.append(
                    f"primo scostamento: {center}, trimestre {q + 1}: {sessions[k][q]} contro {exp_sessions[k][q]}\n"
                    "segnali attivi per giorno locale (una festività mancante o in eccesso spicca qui):\n"
                    + "\n".join(f"  {d} {n}" for d, n in sorted(days.items()))
                )
                break
            for k, (state, name) in enumerate(states):
                q = first_difference(retained[k], exp_retained[k])
                if q is None:
                    continue
                sel = (
                    (f.signal_ms >= QUARTER_STARTS_UTC[q])
                    & (f.signal_ms < QUARTER_STARTS_UTC[q + 1])
                    & (f.daily_state == state)
                )
                days = Counter(fmt(int(t))[:10] for t in f.signal_ms[sel])
                lines.append(f"segnali con {name} nel {QUARTER_LABELS[q]} per giorno UTC:")
                lines += [f"  {d} {n}" for d, n in sorted(days.items())]
                break
            lines.append(f"5 agosto {aug5} contro {exp_aug5}")
            return "\n".join(lines)

        return Stage(
            "S10",
            "Indicatori: sessioni per trimestre, trend giornaliero conservato, 5 agosto 2024",
            f"sessioni {exp_sessions}, conservati {exp_retained}, 5 agosto {exp_aug5}",
            f"sessioni {sessions}, conservati {retained}, 5 agosto {aug5}",
            ok,
            detail,
        )

    def s11() -> Stage:
        o = p.outcomes
        name = "Riferimento per fascia oraria UTC"
        try:
            reports, overall = band_validation_report(o)
        except ValueError as err:
            message = str(err)  # `err` sparisce all'uscita dell'except: il dettaglio usa il testo già copiato
            return Stage("S11", name, "una fascia con esempi per ogni segnale", message, False, lambda: message)
        main_reports, main_overall = validation_report(o)
        problems = band_reference_problems(o, reports)
        n = sum(r.n for r in reports)
        if n != expected["brier"]["signals"]:
            problems.append(f"{n} segnali invece di {expected['brier']['signals']}")
        labels = ["00-04", "04-08", "08-12", "12-16", "16-20", "20-24"]
        lines = ["## Riferimento per fascia oraria UTC", ""]
        for r, m in zip(reports, main_reports):
            lines += [
                f"### Trimestre dal {fmt(r.quarter_start_ms)[:10]}: {r.n} segnali, Brier per fascia {r.brier:.5f}, "
                f"riferimento principale {m.brier:.5f}",
                "",
                "| Fascia UTC | Esempi di addestramento | P superiore | P inferiore | P scadenza |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
            lines += [
                f"| {labels[b]} | {t.n} | {pr[0]:.5f} | {pr[1]:.5f} | {pr[2]:.5f} |"
                for b, (t, pr) in enumerate(zip(r.training, r.probabilities))
            ]
            lines.append("")
        lines.append(
            f"Complessivo sui {n} segnali: per fascia {overall:.5f}, riferimento principale {main_overall:.5f}."
        )
        table = "\n".join(lines)
        q5 = [round(r.brier, 5) for r in reports]
        return Stage(
            "S11",
            name,
            f"fasce = S8, tre esiti in ogni fascia, {expected['brier']['signals']} segnali, Brier = forma chiusa",
            f"Brier trimestrali {q5}, complessivo {round(overall, 5)}; anomalie {len(problems)}",
            not problems,
            lambda: "\n".join(problems + [table]),
            report=table,
        )

    return [s9, s10, s11]
