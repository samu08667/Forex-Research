from datetime import datetime, timezone

import numpy as np
import pytest

from forex_prediction.clock import ClockError, server_ms_to_utc_ms


def ms(text: str) -> int:
    """Istante 'AAAA-MM-GG HH:MM:SS[.mmm]' come millisecondi dall'epoca (letto come UTC)."""
    fmt = "%Y-%m-%d %H:%M:%S.%f" if "." in text else "%Y-%m-%d %H:%M:%S"
    dt = datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
    return round(dt.timestamp() * 1000)


def utc(server_text: str) -> str:
    out = server_ms_to_utc_ms(np.array([ms(server_text)], dtype=np.int64))[0]
    return datetime.fromtimestamp(int(out) / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def test_summer_offset_first_tick():
    assert utc("2023-04-04 00:00:31.896") == "2023-04-03 21:00:31.896"


def test_us_dst_week_before_europe():
    assert utc("2024-03-08 23:58:00") == "2024-03-08 21:58:00.000"
    assert utc("2024-03-11 00:05:00") == "2024-03-10 21:05:00.000"


def test_fall_back():
    assert utc("2024-11-01 23:58:00") == "2024-11-01 20:58:00.000"
    assert utc("2024-11-04 00:05:00") == "2024-11-03 22:05:00.000"


def test_ambiguous_hour_raises():
    with pytest.raises(ClockError, match="non univoco"):
        utc("2024-11-03 08:30:00")


def test_nonexistent_hour_raises():
    with pytest.raises(ClockError, match="inesistente"):
        utc("2024-03-10 09:30:00")


def test_last_instant_of_2027_is_converted():
    assert utc("2028-01-01 01:59:59.999") == "2027-12-31 23:59:59.999"  # server UTC+2 in inverno


def test_2028_is_outside_the_clock_range():
    with pytest.raises(ClockError, match="fuori dall'intervallo"):
        utc("2028-01-01 02:00:00")
