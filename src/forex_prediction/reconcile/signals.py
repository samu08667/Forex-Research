"""Fasi S5-S8 della riconciliazione: finestre, esclusioni, esiti e addestramenti crescenti."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, Callable

import numpy as np

from forex_prediction.brier import QUARTER_STARTS_UTC, training_set
from forex_prediction.candidates import Reason, primary_reason_counts
from forex_prediction.outcomes import Outcome, compute_outcomes_at
from forex_prediction.reconcile.core import (
    M15,
    PERIOD_LABELS,
    Stage,
    describe_differences,
    first_difference,
    fmt,
    per_quarter,
)

if TYPE_CHECKING:
    from forex_prediction.reconcile.pipeline import Pipeline


def signal_stages(p: Pipeline, expected: dict) -> list[Callable[[], Stage]]:
    def s5() -> Stage:
        t = p.table()
        w = expected["windows"]
        insufficient = t.ordinary & ~t.price_ok
        edges = [0, *QUARTER_STARTS_UTC]
        by = lambda m: [int((m & (t.starts >= a) & (t.starts < b)).sum()) for a, b in zip(edges[:-1], edges[1:])]
        got = [
            int(t.usable.sum()),
            int(insufficient.sum()),
            int((t.calendar == 1).sum()),
            int((t.calendar == 2).sum()),
            by(t.usable),
            by(insufficient),
        ]
        exp = [
            w["usable"],
            w["insufficient"],
            w["documented"],
            w["unverifiable"],
            w["usable_by_period"],
            w["insufficient_by_period"],
        ]

        def detail() -> str:
            labels = [
                "usabili",
                "insufficienti",
                "documentate",
                "non verificabili",
                *(f"usabili, {x}" for x in PERIOD_LABELS),
                *(f"insufficienti, {x}" for x in PERIOD_LABELS),
            ]
            lines = describe_differences(labels, [*got[:4], *got[4], *got[5]], [*exp[:4], *exp[4], *exp[5]])
            per_day = lambda m: sorted(Counter(fmt(int(x))[:10] for x in t.starts[m]).items())
            k = next((i for i in range(len(PERIOD_LABELS)) if got[4][i] != exp[4][i] or got[5][i] != exp[5][i]), None)
            mask, where = insufficient, ""
            if k is not None:
                mask = insufficient & (t.starts >= edges[k]) & (t.starts < edges[k + 1])
                where = f", {PERIOD_LABELS[k]}"
            lines.append(f"finestre con prezzi insufficienti per giorno{where}:")
            lines += [f"  {d} {n}" for d, n in per_day(mask)]
            for code, name, i in ((1, "documentate", 2), (2, "non verificabili", 3)):
                if got[i] != exp[i]:
                    lines.append(f"finestre {name} per giorno:")
                    lines += [f"  {d} {n}" for d, n in per_day(t.calendar == code)]
            return "\n".join(lines)

        return Stage(
            "S5",
            "Finestre: usabili, insufficienti, documentate, non verificabili",
            f"{exp}",
            f"{got}",
            got == exp,
            detail,
        )

    def s6() -> Stage:
        r = expected["reconciliation"]
        c = primary_reason_counts(p.cands, QUARTER_STARTS_UTC)
        got = [c["calendar"], c["h4"], c["m15"], c["admitted"]]
        exp = [r["calendar"], r["h4"], r["m15"], r["admitted"]]

        def detail() -> str:
            q = next((i for k in range(4) for i in range(4) if got[k][i] != exp[k][i]), 0)
            a, b = QUARTER_STARTS_UTC[q], QUARTER_STARTS_UTC[q + 1]
            rows = Counter()
            for t, m in zip(p.cands.signal_ms, p.cands.reasons):
                if a <= t < b and m:
                    rows[(fmt(int(t))[:10], "+".join(x.name for x in Reason if m & x))] += 1
            return (
                f"primo trimestre diverso: {q + 1} (da {fmt(a)})\n"
                + "esclusi per giorno e motivo:\n"
                + "\n".join(f"  {d} {why:<28} {n}" for (d, why), n in sorted(rows.items())[:60])
            )

        return Stage(
            "S6",
            "Esclusioni per trimestre: calendario, trend H4, prezzi M15, ammessi",
            f"{exp}",
            f"{got}",
            got == exp,
            detail,
        )

    def s7() -> Stage:
        o = p.outcomes
        in_val = (o.signal_ms >= QUARTER_STARTS_UTC[0]) & (o.signal_ms < QUARTER_STARTS_UTC[-1])
        got = [
            [per_quarter(o.signal_ms, o.outcome == k)[i] for k in (Outcome.UPPER, Outcome.LOWER, Outcome.EXPIRY)]
            for i in range(4)
        ]
        exp = expected["outcomes"]
        indeterminate = int((in_val & (o.outcome == Outcome.INDETERMINATE)).sum())

        def detail() -> str:
            q = first_difference(got, exp) or 0
            a, b = QUARTER_STARTS_UTC[q], QUARTER_STARTS_UTC[q + 1]
            sel = np.flatnonzero((o.signal_ms >= a) & (o.signal_ms < b))
            months = Counter()
            for i in sel:
                months[(fmt(int(o.signal_ms[i]))[:7], Outcome(int(o.outcome[i])).name)] += 1
            # segnali il cui esito cambierebbe spostando la soglia di un punto
            # (un'unità di mid2 = mezzo punto di prezzo)
            admitted = p.cands.reasons == 0
            t_adm = p.cands.signal_ms[admitted]
            idx = np.searchsorted(t_adm, o.signal_ms[sel])
            mid2 = p.c15.close_mid2[(o.signal_ms[sel] - M15 - int(p.c15.start_ms[0])) // M15]
            dist = p.cands.thresholds.distance_pips[admitted][idx]
            shifted = [compute_outcomes_at(p.ticks, o.signal_ms[sel], mid2, dist + d) for d in (-1 / 20, 1 / 20)]
            fragile = [
                fmt(int(o.signal_ms[sel][k]))
                for k in range(len(sel))
                if any(s.outcome[k] != o.outcome[sel][k] for s in shifted)
            ]
            return (
                f"primo trimestre diverso: {q + 1} (da {fmt(a)})\nesiti per mese:\n"
                + "\n".join(f"  {m} {name:<8} {n}" for (m, name), n in sorted(months.items()))
                + f"\nsegnali con esito sensibile a una soglia spostata di 1/20 pip: {len(fragile)}; "
                + f"primi: {fragile[:10]}"
            )

        return Stage(
            "S7",
            "Esiti per trimestre (superiore, inferiore, scadenza), zero indeterminati",
            f"{exp}, indeterminati 0",
            f"{got}, indeterminati {indeterminate}",
            got == exp and indeterminate == 0,
            detail,
        )

    def s8() -> Stage:
        t = expected["training"]
        sets = [training_set(p.outcomes, b) for b in QUARTER_STARTS_UTC[:4]]
        got = [[s.n for s in sets], [list(s.counts) for s in sets], [s.pending for s in sets]]
        exp = [t["n"], t["counts"], t["pending"]]

        def detail() -> str:
            lines = []
            for i, (s, n, c, pend) in enumerate(zip(sets, t["n"], t["counts"], t["pending"])):
                diff = [o - e for o, e in zip(s.counts, c)]
                lines.append(
                    f"  confine {i + 1} ({fmt(QUARTER_STARTS_UTC[i])}): n {s.n} vs {n}; "
                    f"per esito {list(s.counts)} vs {c} "
                    f"(differenza {diff}); in attesa {s.pending} vs {pend}"
                )
            return "primo confine con differenza = la prima riga con differenza non nulla\n" + "\n".join(lines)

        return Stage(
            "S8", "Addestramenti crescenti: esempi, esiti, segnali in attesa", f"{exp}", f"{got}", got == exp, detail
        )

    return [s5, s6, s7, s8]
