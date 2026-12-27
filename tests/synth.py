"""Sorgente sintetica con la stessa struttura dell'archivio del vecchio progetto."""

import dataclasses
import math
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from forex_prediction.account import AccountSimulation, AccountTrade, Decision
from forex_prediction.blocks import BlockInterval, DurationChoice
from forex_prediction.brier import DAY_MS
from forex_prediction.features import BASE_COLUMNS, TREND_COLUMNS, FeatureTable
from forex_prediction.outcomes import Outcome, SignalOutcomes
from forex_prediction.predictive_comparisons import BAND, OVERALL, AlignedScores, aligned_scores
from forex_prediction.reconcile.core import Stage
from forex_prediction.trade import Choice, Direction, Entry, EntryStatus, ExpiryMean, OneLotSimulation, TradeLife
from forex_prediction.trading_calendar import Session
from forex_prediction.validation_simulations import ExecutedTrades, ValidationSimulation
from forex_prediction.version_choice import FAMILIES, Candidate, TrendChoice

TICK_SCHEMA = pa.schema(
    [
        ("time", pa.timestamp("ms", tz="UTC")),
        ("time_msc", pa.int64()),
        ("bid", pa.float64()),
        ("ask", pa.float64()),
        ("last", pa.float64()),
        ("volume", pa.float64()),
        ("volume_real", pa.float64()),
        ("flags", pa.int64()),
    ]
)
BAR_SCHEMA = pa.schema(
    [
        ("time", pa.timestamp("ms", tz="UTC")),
        ("open", pa.float64()),
        ("high", pa.float64()),
        ("low", pa.float64()),
        ("close", pa.float64()),
        ("tick_volume", pa.int64()),
        ("spread", pa.int64()),
        ("real_volume", pa.int64()),
    ]
)


def ms(text: str) -> int:
    """Testo 'AAAA-MM-GG HH:MM:SS[.mmm]' letto come UTC -> millisecondi dall'epoca."""
    fmt = "%Y-%m-%d %H:%M:%S.%f" if "." in text else "%Y-%m-%d %H:%M:%S"
    return round(datetime.strptime(text, fmt).replace(tzinfo=timezone.utc).timestamp() * 1000)


def session_closing_at(close: str, hours: int = 24) -> Session:
    """Sessione sintetica che chiude all'istante `close` (testo di `ms`) e dura `hours` ore."""
    close_ms = ms(close)
    return Session(close_ms - hours * 3_600_000, close_ms)


def write_ticks(directory: Path, rows: list[tuple[int, float, float]]) -> None:
    """rows: (time_msc del server, bid, ask)."""
    directory.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    table = pa.table(
        {
            "time": pa.array([r[0] - r[0] % 1000 for r in rows], pa.timestamp("ms", tz="UTC")),
            "time_msc": pa.array([r[0] for r in rows], pa.int64()),
            "bid": pa.array([r[1] for r in rows], pa.float64()),
            "ask": pa.array([r[2] for r in rows], pa.float64()),
            "last": pa.array([0.0] * n, pa.float64()),
            "volume": pa.array([0.0] * n, pa.float64()),
            "volume_real": pa.array([0.0] * n, pa.float64()),
            "flags": pa.array([134] * n, pa.int64()),
        },
        schema=TICK_SCHEMA,
    )
    pq.write_table(table, directory / "ticks__synthetic.parquet")


def write_bars(directory: Path, rows: list[tuple[int, float, float, float, float]]) -> None:
    """rows: (time del server, open, high, low, close) con prezzi bid."""
    directory.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    table = pa.table(
        {
            "time": pa.array([r[0] for r in rows], pa.timestamp("ms", tz="UTC")),
            "open": [r[1] for r in rows],
            "high": [r[2] for r in rows],
            "low": [r[3] for r in rows],
            "close": [r[4] for r in rows],
            "tick_volume": [10] * n,
            "spread": [5] * n,
            "real_volume": [0] * n,
        },
        schema=BAR_SCHEMA,
    )
    pq.write_table(table, directory / "broker_m15__synthetic.parquet")
    (directory / "broker_m15_quality__synthetic.json").write_text("{}")


def make_source(
    root: Path, *, swap_order: bool = False, bad_price: bool = False, first_quote: tuple[float, float] | None = None
) -> Path:
    """Cinque partizioni: ven 8/3 (UTC+2), sab vuota, dom a zero righe, lun 11/3 (UTC+3), lun 1/4."""
    ticks = root / "ticks" / "symbol=EURUSD"
    fri = [(ms("2024-03-08 23:58:00.100"), 1.08000, 1.08010), (ms("2024-03-08 23:58:30.000"), 1.08002, 1.08012)]
    mon = [(ms("2024-03-11 00:05:00.000"), 1.08100, 1.08112), (ms("2024-03-11 00:05:00.000"), 1.08100, 1.08113)]
    apr = [(ms("2024-04-01 00:05:00.500"), 1.07900, 1.07911)]
    if bad_price:
        fri[0] = (fri[0][0], 1.080004, 1.08010)
    if first_quote is not None:
        fri[0] = (fri[0][0], *first_quote)
    if swap_order:
        mon = [(ms("2024-03-08 23:00:00.000"), 1.08100, 1.08112)]
    write_ticks(ticks / "date=2024-03-08", fri)
    (ticks / "date=2024-03-09").mkdir(parents=True)
    write_ticks(ticks / "date=2024-03-10", [])
    write_ticks(ticks / "date=2024-03-11", mon)
    write_ticks(ticks / "date=2024-04-01", apr)
    write_bars(
        root / "broker_m15" / "symbol=EURUSD" / "month=2024-03",
        [
            (ms("2024-03-08 23:45:00"), 1.08000, 1.08005, 1.07995, 1.08002),
            (ms("2024-03-11 00:00:00"), 1.08100, 1.08110, 1.08090, 1.08100),
        ],
    )
    return root


# ---- tabelle sintetiche per i test dei modelli --------------------------------------------


def synthetic_table(signal_ms, X_base, h4, daily):
    """`FeatureTable` sintetica: `X_base` ha le sette colonne di `BASE_COLUMNS`."""
    n = len(signal_ms)
    X_base = np.asarray(X_base, dtype=float)
    return FeatureTable(
        signal_ms=np.array(signal_ms, dtype=np.int64),
        m15_change_pips=X_base[:, 0],
        m15_range_pips=X_base[:, 1],
        distance_pips=X_base[:, 2],
        sessions=X_base[:, 3:7].astype(np.uint8),
        h4_trend_pips=np.array(h4, dtype=float),
        daily_trend_pips=np.array(daily, dtype=float),
        daily_state=np.zeros(n, dtype=np.uint8),
        daily_since_ms=np.zeros(n, dtype=np.int64),
    )


def make(signal, outcome, known):
    n = len(signal)
    return SignalOutcomes(
        np.array(signal, dtype=np.int64),
        np.array(outcome, dtype=np.int8),
        np.array(known, dtype=np.int64),
        np.zeros(n, dtype=bool),
    )


BOUNDARIES = [10_000, 20_000, 30_000]  # due trimestri sintetici


def world(boundaries=BOUNDARIES, per_period=60, lag=100, seed=7):
    """Segnali prima del primo confine e in ogni trimestre; esito noto `lag` ms dopo il segnale."""
    rng = np.random.default_rng(seed)
    edges = [0, *boundaries]
    signal = np.concatenate([np.linspace(a, b - 1, per_period).astype(np.int64) for a, b in zip(edges[:-1], edges[1:])])
    n = len(signal)
    X = np.column_stack([rng.normal(size=(n, 3)), rng.integers(0, 2, size=(n, 4))])
    label = (np.arange(n) + (X[:, 0] > 0)) % 3  # tre classi sempre presenti, dipendenti dalla feature
    features = synthetic_table(signal, X, rng.normal(size=n), rng.normal(size=n))
    return features, make(signal, label, signal + lag)


def synthetic_choice(versions: dict[str, str]) -> TrendChoice:
    """`TrendChoice` sintetica: solo la versione di ogni famiglia conta, il resto è riempitivo."""
    candidates = {
        family: Candidate(
            family, version, TREND_COLUMNS if version == "trend" else BASE_COLUMNS, {}, "libreria", (), False, False
        )
        for family, version in versions.items()
    }
    return TrendChoice(DurationChoice((), (1,), False), candidates)


def synthetic_xy(n=600):
    """Dati sintetici: 3 feature, tre classi da un logit noto."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(n, 3))
    weights = np.array([[1.5, -1.0, 0.5], [-1.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    logits = X @ weights.T
    probabilities = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=p) for p in probabilities])
    return X, y


SKIP_SIGNALS = np.array([ms(f"2024-08-05 {h:02d}:00:00") for h in (10, 11, 12, 13)], dtype=np.int64)
SKIP_MEAN = ExpiryMean(boundary_ms=int(SKIP_SIGNALS[0]), mean_pips=0.5, usable=3, total=4, weeks=2)


def executed_life(signal: int, busy_until: int, net_pips: float) -> TradeLife:
    """Vita long eseguita un secondo dopo il segnale, con uscita a `busy_until`; `nan` è un risultato sconosciuto."""
    entry = Entry(EntryStatus.ENTERED, signal + 1000, 108_002, 216_002, False)
    return TradeLife(
        signal,
        Direction.LONG,
        entry,
        Outcome.UPPER,
        busy_until,
        108_100,
        False,
        10.0,
        0.7,
        False,
        9.3,
        net_pips,
        busy_until,
    )


def skipped_life(signal: int, **changes) -> TradeLife:
    """Vita con ingresso saltato (gruppo misto): pip e commissioni a zero, uscita e posizione a -1, salvo `changes`."""
    entry = Entry(EntryStatus.SKIPPED_ORDER, -1, -1, -1, False)
    life = TradeLife(signal, Direction.LONG, entry, Outcome.UPPER, -1, -1, False, 0.0, 0.0, False, 0.0, 0.0, -1)
    return dataclasses.replace(life, **changes)


def skip_simulation(
    key: str = "logistic", third: Decision = Decision.RISK, unknown: bool = True, skipped: TradeLife | None = None
) -> ValidationSimulation:
    """Un trimestre di quattro segnali a un'ora l'uno dall'altro, coerente con le regole dei salti (ADR 0026, dec. 5).

    Alle 10 entrano tutte e due; alle 11 il lotto fisso ha l'ingresso saltato (`skipped`) e il conto lo stesso
    motivo; alle 12 entra il solo lotto fisso, con risultato sconosciuto se `unknown`, e il conto salta per `third`;
    alle 13 il lotto fisso ha la posizione aperta e il conto salta per rischio.
    """
    s0, s1, s2, s3 = (int(s) for s in SKIP_SIGNALS)
    first = executed_life(s0, s0 + 1_800_000, 9.0)
    third_life = executed_life(s2, s3 + 1_800_000, math.nan if unknown else -3.0)
    lives = [first, skipped or skipped_life(s1), third_life]
    long = np.full(4, Choice.LONG, dtype=np.int8)
    zeros = np.zeros(4)
    one_lot = OneLotSimulation(
        True,
        SKIP_MEAN,
        np.array([*long[:3], Choice.NONE], dtype=np.int8),
        np.array([False, False, False, True]),
        zeros,
        zeros,
        lives,
        third_life.busy_until_ms,
    )
    decision = np.array([Decision.ENTERED, Decision.SKIPPED_ORDER, third, Decision.RISK], dtype=np.int8)
    trade = AccountTrade(first, 10, True, 10.0, 30.0, 0.7, 8.5, 8.5, 8.4)
    account = AccountSimulation(
        True,
        SKIP_MEAN,
        long,
        np.zeros(4, dtype=bool),
        decision,
        zeros,
        zeros,
        [trade],
        first.busy_until_ms,
        1008.5,
        True,
    )
    return ValidationSimulation(key, [SKIP_SIGNALS], [one_lot], [account])


def economic_trades(entries: list[int], pips: list[float]) -> ExecutedTrades:
    """Trade eseguiti sintetici: istanti d'ingresso e pip netti; `nan` è un risultato sconosciuto."""
    return ExecutedTrades(np.array(entries, dtype=np.int64), np.array(pips, dtype=np.float64))


def pip_interval(lower: float, weeks: int = 1) -> BlockInterval:
    """Intervallo sintetico con media 1, limite superiore 2 e nessuna estrazione indefinita."""
    return BlockInterval(weeks, 1.0, lower, 2.0, 0)


def stage(stage_id: str, ok: bool = True) -> Callable[[], Stage]:
    """Una fase sintetica di reconcile con l'esito dato."""
    return lambda: Stage(stage_id, "nome", "atteso", f"osservato {stage_id}", ok, str)


def assert_stopped(script, folder: Path, capsys, message: str) -> None:
    """Lo script esce con 1, dice `message` e lascia com'era il file vecchio di `folder`."""
    folder.mkdir(parents=True)
    (folder / "results.md").write_text("vecchio", encoding="utf-8")
    assert script.main() == 1
    assert message in capsys.readouterr().err
    assert [path.read_text(encoding="utf-8") for path in folder.iterdir()] == ["vecchio"]


def table_lines(table: str) -> list[str]:
    """Intestazione e righe di una tabella markdown, senza il separatore e senza le stanghette esterne."""
    header, _, *rows = table.split("\n")
    return [header[2:-2], *(row[2:-2] for row in rows)]


def table_cells(table: str) -> list[list[str]]:
    """Le celle delle righe di `table_lines`."""
    return [line.split(" | ") for line in table_lines(table)]


def titled_rows(text: str, title: str) -> list[str]:
    """Le righe di dati della tabella sotto un titolo di terzo livello, senza intestazione e stanghette esterne."""
    block = text.split(f"\n### {title}\n")[1].split("\n#")[0]
    return [line[2:-2] for line in block.splitlines() if line.startswith("| ")][1:]


def titled_cells(text: str, title: str) -> list[list[str]]:
    """Le celle delle righe di `titled_rows`."""
    return [row.split(" | ") for row in titled_rows(text, title)]


# ---- previsioni sintetiche di movimento e direzione (issue #58) ---------------------------

SUNDAY_MS = ms("2025-02-02 00:00:00")  # una domenica: le settimane dei blocchi cominciano qui
WEEK_MS = 7 * DAY_MS


def probability_rows(*rows) -> np.ndarray:
    """Probabilità sintetiche `(n, 3)`: superiore, inferiore, scadenza."""
    return np.array(rows, dtype=float)


def calibration_scores(signal_ms, labels, default, boundaries, **others) -> AlignedScores:
    """I cinque previsori sugli stessi segnali: ognuno ha le righe `default`, salvo quelli passati per nome."""
    signal_ms, labels = np.array(signal_ms, dtype=np.int64), np.array(labels, dtype=np.int64)
    forecasts = {
        name: (signal_ms, labels, probability_rows(*others.get(name, default))) for name in (*FAMILIES, OVERALL, BAND)
    }
    return aligned_scores(forecasts, boundaries)
