"""Fasi S0-S4 della riconciliazione: dataset, tick, partizioni, barre M15 e griglia dei candidati."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Callable
from zoneinfo import ZoneInfo

import numpy as np

from forex_prediction.brier import QUARTER_STARTS_UTC
from forex_prediction.candles import BarStatus
from forex_prediction.dataset import verify_dataset
from forex_prediction.reconcile.core import (
    DEV_END_MS,
    FIRST_SIGNAL_MS,
    M15,
    QUARTER_LABELS,
    Stage,
    describe_differences,
    first_difference,
    fmt,
    per_quarter,
)
from forex_prediction.trading_calendar import grid_signals, grid_windows

if TYPE_CHECKING:
    from forex_prediction.reconcile.pipeline import Pipeline

FIRST_TICK_MS = round(datetime(2023, 4, 3, 21, 0, 31, 896000, tzinfo=timezone.utc).timestamp() * 1000)
NY = ZoneInfo("America/New_York")


def first_unordered(utc_ms: np.ndarray) -> int | None:
    """Primo indice il cui istante precede quello del tick prima, oppure None se l'ordine è rispettato."""
    bad = np.flatnonzero(np.diff(utc_ms) < 0)
    return int(bad[0]) + 1 if len(bad) else None


def contiguous_runs(starts_ms: np.ndarray, step_ms: int) -> list[tuple[int, int, int]]:
    """Inizi ordinati raggruppati in sequenze a passo `step_ms`: (primo inizio, ultimo inizio, numero)."""
    if len(starts_ms) == 0:
        return []
    breaks = np.flatnonzero(np.diff(starts_ms) != step_ms) + 1
    return [(int(r[0]), int(r[-1]), len(r)) for r in np.split(np.asarray(starts_ms), breaks)]


def data_stages(p: Pipeline, expected: dict) -> list[Callable[[], Stage]]:
    def s0() -> Stage:
        problems = verify_dataset(p.dataset_root, p.source_root)
        return Stage(
            "S0",
            "Dataset coerente con il manifest" + (" e sorgente invariata" if p.source_root else ""),
            "nessun problema",
            f"{len(problems)} problemi",
            not problems,
            lambda: "\n".join(problems) or "nessun problema",
        )

    def s1() -> Stage:
        t = p.ticks
        ordered = bool((np.diff(t.utc_ms) >= 0).all())
        ok = len(t) == expected["ticks_dev"] and int(t.utc_ms[0]) == FIRST_TICK_MS and ordered

        def detail() -> str:
            with_ms = lambda x: f"{fmt(x)}.{x % 1000:03d}"
            lines = describe_differences(
                ["tick dello sviluppo", "primo tick"],
                [len(t), with_ms(int(t.utc_ms[0]))],
                [expected["ticks_dev"], with_ms(FIRST_TICK_MS)],
            )
            i = first_unordered(t.utc_ms)
            if i is not None:
                lines.append(
                    f"primo tick fuori ordine: indice {i}, "
                    f"{with_ms(int(t.utc_ms[i - 1]))} poi {with_ms(int(t.utc_ms[i]))}"
                )
            months, counts = np.unique(t.utc_ms.astype("datetime64[ms]").astype("datetime64[M]"), return_counts=True)
            lines.append("tick dello sviluppo per mese UTC:")
            lines += [f"  {m} {n:>9,}" for m, n in zip(months.astype(str), counts.tolist())]
            return "\n".join(lines)

        return Stage(
            "S1",
            "Tick dello sviluppo, primo tick, ordine",
            f"{expected['ticks_dev']} tick dal {fmt(FIRST_TICK_MS)}",
            f"{len(t)} tick dal {fmt(int(t.utc_ms[0]))}, ordinati: {ordered}",
            ok,
            detail,
        )

    def s2() -> Stage:
        parts = [x for x in p.dataset.manifest.source_partitions if x["rows"] > 0]
        offsets = [x["offset_hours"] for x in parts]
        want = expected["partitions"]
        got = (len(parts), offsets.count(2), offsets.count(3))
        exp = (want["with_ticks"], want["utc_plus_2"], want["utc_plus_3"])

        def detail() -> str:
            lines = describe_differences(["partizioni con tick", "UTC+2", "UTC+3"], list(got), list(exp))
            contrasts = []
            for x in parts:
                day = datetime.fromisoformat(x["date"]).replace(hour=12, tzinfo=timezone.utc)
                rule = 3 if day.astimezone(NY).dst() else 2
                if rule != x["offset_hours"]:
                    contrasts.append(f"  {x['date']} offset {x['offset_hours']}, regola di New York {rule}")
            lines.append(f"partizioni in contrasto con la regola di New York: {len(contrasts)}")
            lines += contrasts[:10]
            if got[0] != exp[0]:
                empty = [x["date"] for x in p.dataset.manifest.source_partitions if x["rows"] == 0]
                lines.append(f"partizioni senza tick: {len(empty)}, le prime: {empty[:10]}")
            return "\n".join(lines)

        return Stage(
            "S2",
            "Partizioni con tick e offset UTC+2/UTC+3",
            f"{exp[0]} = {exp[1]} + {exp[2]}",
            f"{got[0]} = {got[1]} + {got[2]}",
            got == exp,
            detail,
        )

    def s3() -> Stage:
        dev = p.c15.start_ms < DEV_END_MS
        counts = {s: int(((p.status == s) & dev).sum()) for s in BarStatus}
        b = expected["bars"]
        got = [counts[BarStatus.BROKER_ONLY], counts[BarStatus.TICKS_ONLY], counts[BarStatus.DISCORDANT]]
        exp = [b["broker_only"], b["ticks_only"], b["discordant"]]

        def detail() -> str:
            lines = describe_differences(["solo broker", "solo tick", "discordanti"], got, exp)
            lines.append("barre non conformi:")
            broker_only = p.c15.start_ms[(p.status == BarStatus.BROKER_ONLY) & dev]
            lines += [f"  BROKER_ONLY {fmt(a)} – {fmt(b)} ({n} barre)" for a, b, n in contiguous_runs(broker_only, M15)]
            for s in (BarStatus.TICKS_ONLY, BarStatus.DISCORDANT):
                for i in np.flatnonzero((p.status == s) & dev):
                    lines.append(f"  {s.name:<11} {fmt(int(p.c15.start_ms[i]))}")
            return "\n".join(lines)

        return Stage("S3", "Barre M15: solo broker / solo tick / discordanti", str(exp), str(got), got == exp, detail)

    def s4() -> Stage:
        w = grid_windows(p.sessions, DEV_END_MS)
        sig = grid_signals(p.sessions, FIRST_SIGNAL_MS, DEV_END_MS)
        g = expected["grid"]
        got = [len(w), len(sig), int((sig < QUARTER_STARTS_UTC[0]).sum()), *per_quarter(sig)]
        exp = [g["windows"], g["grid_dev"], g["pre_validation"], *g["grid_quarters"]]

        def detail() -> str:
            lines = describe_differences(
                ["finestre", "candidati", "prima della validazione", *QUARTER_LABELS], got, exp
            )
            week = lambda x: datetime.fromtimestamp(x / 1000, tz=timezone.utc).strftime("%G-W%V")
            weeks = Counter(week(x) for x in sig)
            typical = Counter(weeks.values()).most_common(1)[0][0]
            q = first_difference(got[3:], exp[3:])
            if q is not None:
                inside = sig[(sig >= QUARTER_STARTS_UTC[q]) & (sig < QUARTER_STARTS_UTC[q + 1])]
                odd = [(wk, weeks[wk]) for wk in sorted({week(x) for x in inside}) if weeks[wk] != typical]
                lines.append(
                    f"candidati per settimana ISO nel {QUARTER_LABELS[q]}: tipico {typical}; settimane diverse: {odd}"
                )
            else:
                odd = [(wk, n) for wk, n in sorted(weeks.items()) if n != typical]
                lines.append(f"candidati per settimana ISO: tipico {typical}; prime settimane diverse: {odd[:10]}")
            return "\n".join(lines)

        return Stage("S4", "Griglia: finestre, candidati, per trimestre", f"{exp}", f"{got}", got == exp, detail)

    return [s0, s1, s2, s3, s4]
