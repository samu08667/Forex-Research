from datetime import date

import numpy as np
from synth import ms

from forex_prediction.brier import QUARTER_STARTS_UTC
from forex_prediction.candidates import Candidates, Reason
from forex_prediction.replay_sample import CATEGORIES, dst_transitions, replay_sample, sample_instants
from forex_prediction.sessions import CENTERS
from forex_prediction.trading_calendar import grid_signals, ordinary_sessions

# Griglia sintetica: due «trimestri» di una e di poco più di una settimana, a cavallo dei cambi d'ora
# di Londra (27 ottobre 2024) e di New York (3 novembre 2024). Nessuna festività di sessione.
BOUNDARIES = [ms("2024-10-20 00:00:00"), ms("2024-10-27 00:00:00"), ms("2024-11-05 00:00:00")]
SESSIONS = ordinary_sessions(date(2024, 10, 21), date(2024, 11, 5))
GRID = grid_signals(SESSIONS, BOUNDARIES[0], BOUNDARIES[-1])
COVERAGE = {c: (date(2024, 1, 1), date(2025, 12, 31)) for c in CENTERS}


def sample(excluded: dict[str, Reason]) -> dict[str, np.ndarray]:
    """Campione della griglia sintetica con i candidati di `excluded` esclusi per il motivo dato, gli altri ammessi."""
    reasons = np.zeros(len(GRID), dtype=np.uint8)
    for text, reason in excluded.items():
        (i,) = np.flatnonzero(GRID == ms(text))
        reasons[i] = reason
    return replay_sample(Candidates(GRID, reasons, None), SESSIONS, [], COVERAGE, BOUNDARIES)


def instants(*texts: str) -> list[int]:
    return [ms(t) for t in texts]


def test_dst_transitions_in_validation():
    start, end = QUARTER_STARTS_UTC[0], QUARTER_STARTS_UTC[-1]
    assert dst_transitions("Europe/London", start, end) == instants("2024-10-27 01:00:00", "2025-03-30 01:00:00")
    assert dst_transitions("America/New_York", start, end) == instants("2024-11-03 06:00:00", "2025-03-09 07:00:00")
    assert dst_transitions("Australia/Sydney", start, end) == instants("2024-10-05 16:00:00", "2025-04-05 16:00:00")
    assert dst_transitions("Asia/Tokyo", start, end) == []


def test_dst_transitions_interval_is_half_open():
    t = ms("2024-10-27 01:00:00")
    assert dst_transitions("Europe/London", t, t + 1) == [t]
    assert dst_transitions("Europe/London", t - 1, t) == []


def test_categories_are_the_six_of_d7():
    assert set(sample({})) == set(CATEGORIES)


def test_quarter_start_is_the_first_admitted_signal():
    got = sample({"2024-10-20 21:30:00": Reason.THRESHOLD, "2024-10-20 21:45:00": Reason.TREND_H4})
    assert got["quarter_start"].tolist() == instants("2024-10-20 22:00:00", "2024-10-27 21:30:00")


def test_h4_boundary_takes_the_first_non_midnight_boundary_and_the_next():
    got = sample({"2024-10-21 04:00:00": Reason.TREND_H4, "2024-10-21 08:15:00": Reason.PRICES_M15})
    assert got["h4_boundary"].tolist() == instants(
        "2024-10-21 08:00:00", "2024-10-21 08:30:00", "2024-10-28 04:00:00", "2024-10-28 04:15:00"
    )


def test_day_boundary_takes_the_first_midnight_signal():
    got = sample({"2024-10-21 00:00:00": Reason.CALENDAR})
    assert got["day_boundary"].tolist() == instants("2024-10-22 00:00:00", "2024-10-28 00:00:00")


def test_weekly_reopen_takes_first_candidate_last_h4_exclusion_first_admitted():
    got = sample(
        {
            "2024-10-20 21:30:00": Reason.TREND_H4,
            "2024-10-20 21:45:00": Reason.TREND_H4 | Reason.THRESHOLD,
            "2024-10-20 22:00:00": Reason.CALENDAR,
            # dopo il primo ammesso: non è più l'esclusione della riapertura
            "2024-10-20 23:00:00": Reason.TREND_H4,
        }
    )
    # secondo trimestre: tutto ammesso, nessuna esclusione per TREND_H4 da riportare
    assert got["weekly_reopen"].tolist() == instants(
        "2024-10-20 21:30:00", "2024-10-20 21:45:00", "2024-10-20 22:15:00", "2024-10-27 21:30:00"
    )


def test_weekly_reopen_skips_sessions_of_a_week_already_open():
    # griglia sintetica: il secondo trimestre inizia mercoledì 23 ottobre, la sua prima riapertura è il 27
    reasons = np.zeros(len(GRID), dtype=np.uint8)
    bounds = [BOUNDARIES[0], ms("2024-10-23 00:00:00"), BOUNDARIES[-1]]
    got = replay_sample(Candidates(GRID, reasons, None), SESSIONS, [], COVERAGE, bounds)
    assert got["weekly_reopen"].tolist() == instants("2024-10-20 21:30:00", "2024-10-27 21:30:00")


def test_dst_takes_the_session_flag_changes_after_the_transition():
    got = sample(
        {
            "2024-10-27 21:30:00": Reason.CALENDAR,
            "2024-10-28 08:00:00": Reason.PRICES_M15,
            "2024-10-28 21:30:00": Reason.CALENDAR,
        }
    )
    # Londra (01:00 del 27 ottobre): primo ammesso 21:45; la sessione si accende alle 08:15 (08:00 escluso) e si
    # spegne al primo ammesso dopo le 17:00 locali (= UTC), le 21:45 del 28: sono esattamente 24 ore dopo, fuori.
    # New York (06:00 del 3 novembre): primo ammesso 22:30, la sessione si accende alle 13:00 UTC (08:00 EST).
    assert got["dst"].tolist() == instants(
        "2024-10-27 21:45:00",
        "2024-10-28 08:15:00",
        "2024-11-03 22:30:00",
        "2024-11-04 13:00:00",
    )


def test_documented_gap_takes_run_edges_and_neighbours():
    got = sample(
        {
            "2024-10-22 09:45:00": Reason.THRESHOLD,
            "2024-10-22 10:00:00": Reason.CALENDAR,
            "2024-10-22 10:15:00": Reason.PRICES_M15,
            "2024-10-22 10:30:00": Reason.CALENDAR | Reason.TREND_H4,
            "2024-10-23 03:00:00": Reason.PRICES_M15,
            "2024-10-23 03:15:00": Reason.PRICES_M15,
            "2024-10-23 03:30:00": Reason.PRICES_M15,
            "2024-10-23 03:45:00": Reason.PRICES_M15,
            "2024-10-23 04:00:00": Reason.PRICES_M15,
            "2024-10-29 12:00:00": Reason.CALENDAR,
            "2024-10-29 12:15:00": Reason.TREND_H4,
        }
    )
    assert got["documented_gap"].tolist() == instants(
        "2024-10-22 09:30:00",
        "2024-10-22 10:00:00",
        "2024-10-22 10:15:00",
        "2024-10-22 10:30:00",
        "2024-10-22 10:45:00",
        "2024-10-23 02:45:00",
        "2024-10-23 03:00:00",
        "2024-10-23 03:15:00",
        "2024-10-23 03:30:00",
        "2024-10-23 03:45:00",
        "2024-10-23 04:00:00",
        "2024-10-23 04:15:00",
        "2024-10-29 11:45:00",
        "2024-10-29 12:00:00",
        "2024-10-29 12:30:00",
    )


def test_sample_ignores_candidates_outside_the_boundaries():
    # griglia sintetica: confini più stretti della griglia, il primo ammesso fuori dal primo trimestre non conta
    reasons = np.zeros(len(GRID), dtype=np.uint8)
    bounds = [ms("2024-10-21 12:00:00"), *BOUNDARIES[1:]]
    got = replay_sample(Candidates(GRID, reasons, None), SESSIONS, [], COVERAGE, bounds)
    assert got["quarter_start"].tolist() == instants("2024-10-21 12:00:00", "2024-10-27 21:30:00")


def test_sample_instants_are_unique_and_sorted():
    # valori sintetici
    got = sample_instants({"a": np.array([1, 5], np.int64), "b": np.array([5, 9], np.int64), "c": np.array([0])})
    assert got.dtype == np.int64
    assert got.tolist() == [0, 1, 5, 9]
