from datetime import date, time
from pathlib import Path

import numpy as np
import pytest
from config_helpers import at_row, write_csv
from synth import ms

from forex_prediction.reconcile import per_quarter
from forex_prediction.sessions import (
    CENTERS,
    SessionClosure,
    load_session_closures,
    load_session_coverage,
    session_flags,
)

HOLIDAYS = Path("config/session_holidays.csv")
COVERAGE = Path("config/session_holidays_coverage.csv")
EVERYTHING = {c: (date(2000, 1, 1), date(2100, 12, 31)) for c in CENTERS}


def flags(text, closures=(), coverage=EVERYTHING):
    """Indicatori [sydney, tokyo, london, newyork] all'istante UTC `text`."""
    return session_flags(np.array([ms(text)]), list(closures), coverage)[0].tolist()


# ---- senza archivio -----------------------------------------------------------------------


def test_spec_example_new_york_dst():
    """Riga 256: «il 16 marzo 2026 alle 12:00 UTC» e il 30 marzo, Londra e New York attive in entrambi i giorni."""
    assert flags("2026-03-16 12:00:00")[2:] == [1, 1]  # Londra 12:00 GMT, New York 08:00 EDT
    assert flags("2026-03-30 12:00:00")[2:] == [1, 1]  # Londra 13:00 BST, New York 08:00 EDT


def test_start_included_end_excluded():
    assert flags("2024-03-08 13:00:00")[3] == 1  # 08:00 EST
    assert flags("2024-03-08 12:45:00")[3] == 0
    assert flags("2024-03-11 12:00:00")[3] == 1  # 08:00 EDT: gli Stati Uniti hanno già cambiato ora
    assert flags("2024-08-06 00:00:00")[1] == 1  # Tokyo 09:00 JST
    assert flags("2024-08-06 09:00:00")[1] == 0  # Tokyo 18:00, fine esclusa
    assert flags("2025-03-31 07:00:00")[2] == 1  # Londra 08:00 BST
    assert flags("2025-03-28 07:45:00")[2] == 0  # Londra 07:45 GMT


def test_sydney_dst_moves_open_by_one_hour():
    assert flags("2024-09-30 21:00:00")[0] == 1  # mar 1 ottobre 07:00 AEST
    assert flags("2024-09-30 20:45:00")[0] == 0
    assert flags("2024-10-07 20:00:00")[0] == 1  # mar 8 ottobre 07:00 AEDT


def test_local_weekday_and_local_holiday():
    hol = load_session_closures(HOLIDAYS)
    assert flags("2024-08-04 21:30:00", hol)[0] == 0  # lun 5 agosto festivo nel NSW
    assert flags("2024-08-11 21:30:00", hol)[0] == 1  # lun 12 agosto a Sydney
    assert flags("2024-08-03 00:00:00") == [0, 0, 0, 0]  # sabato in tutti i centri


def test_early_close_turns_off_from_local_time():
    early = [SessionClosure("london", date(2024, 12, 24), time(13, 0), "prova")]
    assert flags("2024-12-24 12:45:00", early)[2] == 1
    assert flags("2024-12-24 13:00:00", early)[2] == 0


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("paris,2024-12-24,,x", "centro sconosciuto"),
        ("london,2024-13-01,,x", "month must be in 1..12"),
        ("london,2024-12-24,25:00,x", "hour must be in 0..23"),
    ],
)
def test_loader_rejects_bad_rows(tmp_path, row, message):
    path = tmp_path / "h.csv"
    path.write_text("center,date,end_local,source\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_session_closures(path)


def test_holiday_file_has_only_weekdays_with_source():
    rows = load_session_closures(HOLIDAYS)
    assert rows and all(r.day.weekday() < 5 and r.source and r.end_local is None for r in rows)


def test_signal_outside_holiday_coverage_is_an_error():
    """Un giorno locale senza festività verificate non può dare un indicatore: errore, non 1 silenzioso."""
    year = {c: (date(2024, 1, 1), date(2024, 12, 31)) for c in CENTERS}
    assert flags("2024-12-31 12:00:00", coverage=year) == [0, 0, 1, 0]  # dentro la copertura in tutti i centri
    with pytest.raises(ValueError, match="sydney.*2025-01-01"):
        flags("2024-12-31 20:00:00", coverage=year)  # a Sydney è già il 1° gennaio 2025
    with pytest.raises(ValueError, match="newyork.*2023-12-31"):
        flags("2024-01-01 03:00:00", coverage=year)  # a New York è ancora il 31 dicembre 2023


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        (
            ["sydney,2023-05-01,2026-07-31", "tokyo,2023-05-01,2026-07-31", "london,2023-05-01,2026-07-31"],
            "copertura mancante",
        ),
        (
            [
                "sydney,2023-05-01,2026-07-31",
                "tokyo,2023-05-01,2026-07-31",
                "london,2023-05-01,2026-07-31",
                "newyork,2023-05-01,2026-07-31",
                "newyork,2023-05-01,2026-07-31",
            ],
            "centro ripetuto",
        ),
        (
            [
                "sydney,2023-05-01,2026-07-31",
                "tokyo,2023-05-01,2026-07-31",
                "london,2023-05-01,2026-07-31",
                "newyork,2026-07-31,2023-05-01",
            ],
            "periodo vuoto per newyork",
        ),
        (
            [
                "sydney,2023-05-01,2026-07-31",
                "tokyo,2023-05-01,2026-07-31",
                "london,2023-05-01,2026-07-31",
                "paris,2023-05-01,2026-07-31",
            ],
            "centro sconosciuto",
        ),
    ],
)
def test_coverage_loader_rejects_bad_files(tmp_path, rows, message):
    path = tmp_path / "c.csv"
    path.write_text("center,first_day,last_day\n" + "\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_session_coverage(path)


# ---- file malformati: file, riga e colonna negli errori (sintetici, col nome del file reale) ----


def test_closures_loader_names_the_missing_column(tmp_path):
    path = write_csv(tmp_path, "session_holidays.csv", "center,date,source", "london,2024-12-24,x")
    with pytest.raises(ValueError, match=at_row("session_holidays.csv", 1, ": manca la colonna 'end_local'")):
        load_session_closures(path)


def test_closures_loader_names_the_unknown_center(tmp_path):
    path = write_csv(tmp_path, "session_holidays.csv", "center,date,end_local,source", "paris,2024-12-24,,x")
    with pytest.raises(ValueError, match=at_row("session_holidays.csv", 2, ", colonna 'center': centro sconosciuto")):
        load_session_closures(path)


def test_closures_loader_reads_a_blank_end_as_the_whole_day(tmp_path):
    path = write_csv(
        tmp_path,
        "session_holidays.csv",
        "center,date,end_local,source",
        "london,2024-12-25,,x",
        "london,2024-12-24,13:00,x",
    )
    assert [c.end_local for c in load_session_closures(path)] == [None, time(13, 0)]


def test_closures_loader_requires_the_source(tmp_path):
    path = write_csv(tmp_path, "session_holidays.csv", "center,date,end_local,source", "london,2024-12-25,, ")
    with pytest.raises(ValueError, match=at_row("session_holidays.csv", 2, ": cella vuota nella colonna 'source'")):
        load_session_closures(path)


def test_coverage_loader_names_the_missing_column(tmp_path):
    path = write_csv(tmp_path, "session_holidays_coverage.csv", "center,first_day", "london,2023-05-01")
    with pytest.raises(ValueError, match=at_row("session_holidays_coverage.csv", 1, ": manca la colonna 'last_day'")):
        load_session_coverage(path)


def test_coverage_loader_names_the_unknown_center(tmp_path):
    path = write_csv(
        tmp_path, "session_holidays_coverage.csv", "center,first_day,last_day", "paris,2023-05-01,2026-07-31"
    )
    with pytest.raises(
        ValueError, match=at_row("session_holidays_coverage.csv", 2, ", colonna 'center': centro sconosciuto")
    ):
        load_session_coverage(path)


def test_coverage_spans_development_and_test_period():
    """Dal primo segnale (2 maggio 2023 a Sydney, 1° maggio a New York) a fine luglio 2026 (test predittivo)."""
    coverage = load_session_coverage(COVERAGE)
    assert all(first <= date(2023, 5, 1) and last >= date(2026, 7, 31) for first, last in coverage.values())
    assert all(coverage[r.center][0] <= r.day <= coverage[r.center][1] for r in load_session_closures(HOLIDAYS))


def test_holidays_up_to_test_period():
    hol = load_session_closures(HOLIDAYS)
    assert flags("2025-08-25 10:00:00", hol)[2] == 0  # Londra, Summer bank holiday
    assert flags("2025-12-31 01:00:00", hol)[1] == 0  # Tokyo, chiusura bancaria di fine anno
    assert flags("2026-07-20 01:00:00", hol)[1] == 0  # Tokyo, Marine Day
    assert flags("2026-06-19 14:00:00", hol)[3] == 0  # New York, Juneteenth
    assert flags("2026-06-07 22:00:00", hol)[0] == 0  # Sydney, lun 8 giugno King's Birthday
    # decisione dell'utente del 2026-12-03 (ADR 0002): festivi anche senza conferma dalle fonti
    assert flags("2026-04-26 22:00:00", hol)[0] == 0  # Sydney, lun 27 aprile, giorno aggiuntivo per Anzac Day
    assert flags("2025-12-24 14:00:00", hol)[3] == 0  # New York, 24 dicembre 2025
    assert flags("2025-12-26 14:00:00", hol)[3] == 0  # New York, 26 dicembre 2025
    assert (
        flags("2026-07-03 14:00:00", hol)[3] == 1
    )  # New York: 4 luglio di sabato, il venerdì le Reserve Bank sono aperte


# ---- archivio -----------------------------------------------------------------------------


@pytest.mark.archive
def test_session_counts_per_quarter(cands, expected):
    """Riga 424: «Sydney | Tokyo | Londra | New York»: segnali ammessi con ciascuna sessione attiva, per trimestre."""
    adm = cands.reasons == 0
    f = session_flags(cands.signal_ms[adm], load_session_closures(HOLIDAYS), load_session_coverage(COVERAGE))
    for k, center in enumerate(CENTERS):
        assert per_quarter(cands.signal_ms[adm], f[:, k] == 1) == expected["sessions"][center], center
