import hashlib
import os
from pathlib import Path

import pytest
from synth import make_source, ms

from forex_prediction.dataset import open_dataset, verify_dataset
from forex_prediction.ingest import IngestError, archive_fingerprint, archive_root, ingest, stat_fingerprint
from forex_prediction.ingest import main as ingest_main
from forex_prediction.reconcile import main as reconcile_main


def tree_hashes(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


@pytest.fixture
def source(tmp_path):
    return make_source(tmp_path / "src")


@pytest.fixture
def dataset_root(tmp_path):
    return tmp_path / "ds"


def test_ingest_small_source(source, dataset_root):
    ingest(source, dataset_root)
    t = open_dataset(dataset_root).ticks()
    assert [str(a) for a in (t.utc_ms.dtype, t.bid.dtype, t.ask.dtype, t.seq.dtype)] == [
        "int64",
        "int32",
        "int32",
        "int64",
    ]
    assert t.utc_ms.tolist() == [
        ms("2024-03-08 21:58:00.100"),
        ms("2024-03-08 21:58:30.000"),
        ms("2024-03-10 21:05:00.000"),
        ms("2024-03-10 21:05:00.000"),
        ms("2024-03-31 21:05:00.500"),
    ]
    assert t.bid.tolist() == [108000, 108002, 108100, 108100, 107900]
    assert t.ask.tolist() == [108010, 108012, 108112, 108113, 107911]
    assert (t.seq[1:] > t.seq[:-1]).all()
    assert (t.seq >> 32).tolist() == [0, 0, 3, 3, 4]  # ordinale della partizione di origine


def test_empty_partition_dir_ok(source, dataset_root):
    m = ingest(source, dataset_root)
    assert [p["rows"] for p in m.source_partitions] == [2, 0, 0, 2, 1]
    assert [p["offset_hours"] for p in m.source_partitions] == [2, None, None, 3, 3]


def test_month_is_utc_month(source, dataset_root):
    ingest(source, dataset_root)
    assert (dataset_root / "ticks" / "month=2024-03" / "ticks.parquet").exists()
    assert not (dataset_root / "ticks" / "month=2024-04").exists()  # il tick di aprile del server è marzo UTC


def test_global_order_enforced(tmp_path, dataset_root):
    src = make_source(tmp_path / "bad", swap_order=True)
    with pytest.raises(IngestError, match="ordine"):
        ingest(src, dataset_root)


def test_price_not_integral_raises(tmp_path, dataset_root):
    src = make_source(tmp_path / "bad", bad_price=True)
    with pytest.raises(IngestError, match="prezzo"):
        ingest(src, dataset_root)


def test_ingest_idempotent(source, dataset_root):
    ingest(source, dataset_root)
    first = tree_hashes(dataset_root)
    ingest(source, dataset_root)
    assert tree_hashes(dataset_root) == first


def test_source_untouched(source, dataset_root):
    before = archive_fingerprint(source)
    ingest(source, dataset_root)
    assert archive_fingerprint(source) == before


def test_stat_fingerprint_sees_size_mtime_new_file_and_skips_missing_base(tmp_path):
    # Valori sintetici: file inventati sotto una radice con due cartelle.
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    (a / "x.bin").write_bytes(b"xx")
    (b / "y.bin").write_bytes(b"y")
    first = stat_fingerprint(tmp_path, (a, b))
    assert first == stat_fingerprint(tmp_path, (a, b))
    assert first == stat_fingerprint(tmp_path, (a, tmp_path / "assente", b))
    assert first != stat_fingerprint(tmp_path, (b, a))
    assert first != stat_fingerprint(tmp_path, (a,))
    seen = {first}
    (a / "x.bin").write_bytes(b"xxx")
    seen.add(stat_fingerprint(tmp_path, (a, b)))
    stat = (a / "x.bin").stat()
    os.utime(a / "x.bin", ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    seen.add(stat_fingerprint(tmp_path, (a, b)))
    (b / "z.bin").write_bytes(b"z")
    seen.add(stat_fingerprint(tmp_path, (a, b)))
    assert len(seen) == 4


def test_broker_bars_converted_to_utc(source, dataset_root):
    ingest(source, dataset_root)
    b = open_dataset(dataset_root).broker_m15()
    assert b.start_ms.tolist() == [ms("2024-03-08 21:45:00"), ms("2024-03-10 21:00:00")]
    assert b.close.tolist() == [108002, 108100]
    assert b.high.tolist() == [108005, 108110]


def test_verify_detects_changes(source, dataset_root):
    ingest(source, dataset_root)
    assert verify_dataset(dataset_root, source) == []
    target = dataset_root / "ticks" / "month=2024-03" / "ticks.parquet"
    target.write_bytes(target.read_bytes() + b"x")
    problems = verify_dataset(dataset_root)
    assert any("month=2024-03" in p for p in problems)
    ingest(source, dataset_root)
    victim = next(source.rglob("ticks__synthetic.parquet"))
    victim.write_bytes(victim.read_bytes() + b"x")
    assert any("sorgente" in p for p in verify_dataset(dataset_root, source))


@pytest.mark.parametrize(
    "make_dataset",
    [
        lambda src, tmp: src,  # dataset = archivio
        lambda src, tmp: src / "dataset",  # dataset dentro l'archivio
        lambda src, tmp: src.parent,  # archivio dentro il dataset
    ],
)
def test_dataset_must_not_overlap_the_source(source, tmp_path, make_dataset):
    before = archive_fingerprint(source)
    with pytest.raises(IngestError, match="sovrappone"):
        ingest(source, make_dataset(source, tmp_path))
    assert archive_fingerprint(source) == before and not list(source.parent.glob("*.tmp"))
    assert (source / "ticks").exists()  # niente rinominato ne' cancellato


def test_swapped_arguments_write_nothing(source, tmp_path):
    empty = tmp_path / "ds_vuoto"
    empty.mkdir()
    with pytest.raises(IngestError, match="ticks"):
        ingest(empty, source)  # argomenti scambiati: la sorgente e' una cartella senza tick
    assert not list(tmp_path.glob("*.tmp")) and (source / "ticks").exists()


@pytest.mark.parametrize("quote", [(float("nan"), 1.08010), (1.08000, float("inf")), (0.0, 1.0), (1.08010, 1.08000)])
def test_invalid_prices_raise(tmp_path, dataset_root, quote):
    src = make_source(tmp_path / "bad", first_quote=quote)
    with pytest.raises(IngestError, match="prezzo"):
        ingest(src, dataset_root)


@pytest.mark.parametrize("command", [ingest_main, lambda argv: reconcile_main(["ingest", *argv])])
def test_the_command_line_import_is_disabled(source, tmp_path, capsys, command):
    # Cartelle che l'importazione cancellerebbe o sostituirebbe: con il comando disabilitato restano identiche.
    for name in ("ds", "ds.tmp", "ds.old"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "keep.txt").write_text(name, encoding="utf-8")
    before = tree_hashes(tmp_path)
    assert command(["--archive", str(source), "--dataset", str(tmp_path / "ds")]) == 2
    assert "disabilitata" in capsys.readouterr().err
    assert tree_hashes(tmp_path) == before


def test_archive_root_must_be_configured(monkeypatch):
    monkeypatch.delenv("FOREX_ARCHIVE_ROOT", raising=False)
    with pytest.raises(FileNotFoundError, match="FOREX_ARCHIVE_ROOT"):
        archive_root()
