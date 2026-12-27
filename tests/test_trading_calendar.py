from pathlib import Path

import numpy as np
import pytest
from config_helpers import at_row, write_csv
from synth import ms

from forex_prediction.trading_calendar import (
    CalendarClass,
    find_unlisted_gaps,
    grid_signals,
    grid_windows,
    load_exceptions,
    signal_exclusions,
    window_calendar_class,
    window_calendar_classes,
)

H4 = 14_400_000
DEV_END = ms("2025-08-01 00:00:00")
FIRST_SIGNAL = ms("2023-05-01 21:30:00")
CONFIG = Path(__file__).parent.parent / "config"
QUARTERS = [
    ms(d)
    for d in (
        "2024-08-01 00:00:00",
        "2024-11-01 00:00:00",
        "2025-02-01 00:00:00",
        "2025-05-01 00:00:00",
        "2025-08-01 00:00:00",
    )
]


@pytest.fixture(scope="module")
def exceptions():
    return load_exceptions(CONFIG / "calendar_exceptions.csv")


@pytest.fixture(scope="module")
def signals(sessions):
    return grid_signals(sessions, FIRST_SIGNAL, DEV_END)


def per_quarter(values: np.ndarray) -> list[int]:
    return [int(((values >= a) & (values < b)).sum()) for a, b in zip(QUARTERS[:-1], QUARTERS[1:])]


# ---- solo calendario (nessun tick) ---------------------------------------------------------


def test_session_boundaries_summer_and_winter(sessions):
    # ora legale: riapertura 21:01Z, chiusura 20:59Z. Ora solare: 22:01Z e 21:59Z.
    summer = next(s for s in sessions if s.close_ms == ms("2024-07-31 20:59:00"))
    winter = next(s for s in sessions if s.close_ms == ms("2024-12-03 21:59:00"))
    assert summer.open_ms == ms("2024-07-30 21:01:00")
    assert winter.open_ms == ms("2024-12-02 22:01:00")
    monday = next(s for s in sessions if s.close_ms == ms("2024-08-05 20:59:00"))
    assert monday.open_ms == ms("2024-08-04 21:01:00")  # domenica sera


def test_grid_signals_without_instants_is_empty(sessions):
    # la riproduzione al segnale chiede la griglia nel solo istante t: di sabato non ce n'e'
    saturday = ms("2024-05-18 12:00:00")
    got = grid_signals(sessions, saturday, saturday + H4 + 1)
    assert got.dtype == np.int64
    assert got.tolist() == []


def test_grid_counts_from_calendar_only(sessions, signals, expected):
    windows = grid_windows(sessions, DEV_END)
    assert len(windows) == expected["grid"]["windows"]
    assert len(signals) == expected["grid"]["grid_dev"]
    assert per_quarter(signals) == expected["grid"]["grid_quarters"]
    assert int((signals < QUARTERS[0]).sum()) == 25516


def test_first_and_last_signals(signals):
    assert signals[0] == FIRST_SIGNAL
    assert signals[-1] == ms("2025-07-31 16:45:00")  # ora legale: scadenza 20:45
    before_pause = signals[(signals >= ms("2024-12-03 00:00:00")) & (signals < ms("2024-12-03 22:00:00"))]
    assert before_pause[-1] == ms("2024-12-03 17:45:00")  # ora solare: scadenza 21:45
    assert signals[np.searchsorted(signals, ms("2024-12-03 22:00:00"))] == ms(
        "2024-12-03 22:30:00"
    )  # 2ª chiusura dopo la riapertura 22:01


def test_calendar_exclusions_by_quarter(signals, exceptions, expected):
    classes = window_calendar_classes(signals, exceptions)
    excluded = signals[classes != CalendarClass.ORDINARY]
    assert per_quarter(excluded) == expected["reconciliation"]["calendar"]


def test_window_calendar_counts(sessions, exceptions, expected):
    classes = window_calendar_classes(grid_windows(sessions, DEV_END), exceptions)
    assert int((classes == CalendarClass.DOCUMENTED).sum()) == expected["windows"]["documented"]
    assert int((classes == CalendarClass.UNVERIFIABLE).sum()) == expected["windows"]["unverifiable"]


def test_scalar_matches_vector(exceptions):
    assert window_calendar_class(ms("2024-12-24 16:00:00"), exceptions) == CalendarClass.UNVERIFIABLE
    assert window_calendar_class(ms("2024-12-24 15:45:00"), exceptions) == CalendarClass.ORDINARY
    assert window_calendar_class(ms("2025-04-18 16:00:00"), exceptions) == CalendarClass.DOCUMENTED


def test_signal_exclusions_documented_instants():
    assert signal_exclusions(CONFIG / "signal_exclusions.csv") == {ms("2024-05-13 21:30:00"), ms("2024-05-14 16:00:00")}


# ---- file di configurazione malformati (sintetici, col nome del file reale) -------------------


def test_load_exceptions_names_the_missing_column(tmp_path):
    path = write_csv(
        tmp_path, "calendar_exceptions.csv", "start_utc,end_utc,source", "2024-01-01T00:00:00Z,2024-01-02T00:00:00Z,x"
    )
    with pytest.raises(ValueError, match=at_row("calendar_exceptions.csv", 1, ": manca la colonna 'kind'")):
        load_exceptions(path)


def test_load_exceptions_rejects_a_kind_not_admitted(tmp_path):
    path = write_csv(
        tmp_path,
        "calendar_exceptions.csv",
        "start_utc,end_utc,kind,source",
        "2024-01-01T00:00:00Z,2024-01-02T00:00:00Z,holiday,x",
    )
    with pytest.raises(
        ValueError, match=at_row("calendar_exceptions.csv", 2, ", colonna 'kind': valore non ammesso 'holiday'")
    ):
        load_exceptions(path)


def test_signal_exclusions_names_the_missing_column(tmp_path):
    path = write_csv(tmp_path, "signal_exclusions.csv", "signal_utc", "2024-05-13T21:30:00Z")
    with pytest.raises(ValueError, match=at_row("signal_exclusions.csv", 1, ": manca la colonna 'source'")):
        signal_exclusions(path)


def test_signal_exclusions_rejects_a_malformed_instant(tmp_path):
    path = write_csv(tmp_path, "signal_exclusions.csv", "signal_utc,source", "ieri,x")
    with pytest.raises(ValueError, match=at_row("signal_exclusions.csv", 2, ", colonna 'signal_utc'")):
        signal_exclusions(path)


# ---- tick: buchi non elencati -------------------------------------------------------------


@pytest.mark.archive
def test_no_unlisted_gaps(dev_ticks, sessions, exceptions):
    known = [
        (ms("2024-05-13 21:42:11.674"), ms("2024-05-14 08:13:05.595")),  # buco del 13-14 maggio 2024
        (ms("2025-06-04 21:15:19.719"), ms("2025-06-04 21:42:25.633")),
    ]  # pausa del 4 giugno 2025
    found = find_unlisted_gaps(dev_ticks, sessions, exceptions)
    for a, b in known:  # la ricerca non è vuota: trova davvero i due buchi di dati noti
        assert any(a <= g[0] and g[1] <= b for g in found)
    unlisted = [g for g in found if not any(a <= g[0] and g[1] <= b for a, b in known)]
    assert unlisted == []


def test_find_unlisted_gaps_synthetic():
    from forex_prediction.dataset import Ticks
    from forex_prediction.trading_calendar import CalendarException, Session

    t = ms("2024-05-14 10:00:00")
    ticks = Ticks(
        utc_ms=np.array([t, t + 20 * 60_000, t + 60 * 60_000, t + 100 * 60_000], dtype=np.int64),
        bid=np.ones(4, np.int32),
        ask=np.ones(4, np.int32),
        seq=np.arange(4, dtype=np.int64),
    )
    session = [Session(t - 3_600_000, t + 6 * 3_600_000)]
    assert find_unlisted_gaps(ticks, session, []) == [
        (t, t + 20 * 60_000),
        (t + 20 * 60_000, t + 60 * 60_000),
        (t + 60 * 60_000, t + 100 * 60_000),
    ]
    covered = [CalendarException(t + 20 * 60_000, t + 60 * 60_000, CalendarClass.UNVERIFIABLE, "x")]
    assert find_unlisted_gaps(ticks, session, covered) == [(t, t + 20 * 60_000), (t + 60 * 60_000, t + 100 * 60_000)]
    outside = [Session(t + 3 * 3_600_000, t + 4 * 3_600_000)]  # sessione che non contiene i buchi
    assert find_unlisted_gaps(ticks, outside, []) == []
