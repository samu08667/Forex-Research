import pytest
from synth import ms
from tick_rows import ticks_of

from forex_prediction.dataset import same_ms_conflicts, verify_dataset
from forex_prediction.ingest import archive_root


def test_same_ms_conflicts():
    t = ticks_of(
        [
            (10, 1, 2),
            (10, 1, 2),
            (10, 1, 3),  # ms 10: ask diverso -> conflitto
            (20, 5, 6),
            (20, 5, 6),  # ms 20: ripetizione identica -> nessun conflitto
            (30, 7, 8),  # ms 30: singola quotazione
            (40, 1, 2),
            (40, 1, 3),
            (40, 1, 2),  # ms 40: A,B,A -> conflitto contato una volta
        ]
    )
    assert same_ms_conflicts(t).tolist() == [10, 40]


@pytest.mark.archive
def test_first_and_last_tick(dataset):
    first = dataset.ticks(end_ms=ms("2023-04-03 21:00:32"))
    assert first.utc_ms[0] == ms("2023-04-03 21:00:31.896")
    last = dataset.ticks(start_ms=ms("2026-07-28 20:58:00"))
    assert last.utc_ms[-1] == ms("2026-07-28 20:58:58.886")


@pytest.mark.archive
def test_tick_count_before_2025_08_01(dev_ticks, expected):
    assert len(dev_ticks) == expected["ticks_dev"]


@pytest.mark.archive
def test_partition_offsets(dataset, expected):
    with_ticks = [p for p in dataset.manifest.source_partitions if p["rows"] > 0]
    offsets = [p["offset_hours"] for p in with_ticks]
    assert len(with_ticks) == expected["partitions"]["with_ticks"]
    assert offsets.count(2) == expected["partitions"]["utc_plus_2"]
    assert offsets.count(3) == expected["partitions"]["utc_plus_3"]


@pytest.mark.archive
def test_dataset_verifies():
    from conftest import DATASET

    assert verify_dataset(DATASET) == []


@pytest.mark.archive
@pytest.mark.source
def test_ingest_matches_source(dataset):
    from conftest import DATASET

    assert verify_dataset(DATASET, archive_root()) == []
    assert dataset.manifest.total_rows == sum(p["rows"] for p in dataset.manifest.source_partitions)


@pytest.mark.archive
def test_month_slice_matches_filter(dataset, dev_ticks):
    lo, hi = ms("2024-05-01 00:00:00"), ms("2024-06-01 00:00:00")
    part = dataset.ticks(start_ms=lo, end_ms=hi)
    mask = (dev_ticks.utc_ms >= lo) & (dev_ticks.utc_ms < hi)
    assert len(part) == int(mask.sum()) > 0
    assert (part.utc_ms == dev_ticks.utc_ms[mask]).all() and (part.seq == dev_ticks.seq[mask]).all()
