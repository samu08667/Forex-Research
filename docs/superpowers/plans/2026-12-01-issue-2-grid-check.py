# Pure-calendar check of the grid rule (no ticks). Server day = NY local + 7h; pause 16:59-17:01 NY.
from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

NY = ZoneInfo("America/New_York")
UTC = timezone.utc


def ny(d, h, m):  # NY-local wall time -> UTC
    return datetime(d.year, d.month, d.day, h, m, tzinfo=NY).astimezone(UTC)


M15 = timedelta(minutes=15)
H4 = timedelta(hours=4)


def sessions(d0, d1):
    d = d0
    while d <= d1:
        if d.weekday() < 5:
            prev = d - timedelta(days=1)
            if d.weekday() == 0:
                prev = d - timedelta(days=1)  # Sunday evening
            yield ny(prev, 17, 1), ny(d, 16, 59)
        d += timedelta(days=1)


def ceil15(t):
    s = int(t.timestamp())
    r = s % 900
    return t if r == 0 else t + timedelta(seconds=900 - r)


DEV_END = datetime(2025, 8, 1, tzinfo=UTC)
FIRST_SIG = datetime(2023, 5, 1, 21, 30, tzinfo=UTC)
wins = 0
sig = []
for o, c in sessions(date(2023, 4, 4), date(2025, 7, 31)):
    t = ceil15(o)  # first window start (first M15 close after reopen)
    while t + H4 <= c:
        if t + H4 < DEV_END:
            wins += 1
        if t >= ceil15(o) + M15 and t >= FIRST_SIG and t + H4 < DEV_END:
            sig.append(t)
        t += M15
qs = [
    ("2024-08-01", "2024-11-01"),
    ("2024-11-01", "2025-02-01"),
    ("2025-02-01", "2025-05-01"),
    ("2025-05-01", "2025-08-01"),
]


def P(s):
    return datetime.fromisoformat(s).replace(tzinfo=UTC)


print("windows", wins, "grid total", len(sig))
print([sum(1 for t in sig if P(a) <= t < P(b)) for a, b in qs], "pre-val", sum(1 for t in sig if t < P("2024-08-01")))
