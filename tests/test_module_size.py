"""Limite di righe dei moduli di `src/forex_prediction` (ADR 0011)."""

from pathlib import Path

from forex_prediction.paths import PROJECT_ROOT

MAX_MODULE_LINES = 600


def long_modules(root: Path, limit: int) -> list[str]:
    """Moduli sotto `root` con più di `limit` righe, come «percorso: righe»."""
    found = []
    for path in sorted(root.rglob("*.py")):
        lines = len(path.read_text(encoding="utf-8").splitlines())
        if lines > limit:
            found.append(f"{path.relative_to(root).as_posix()}: {lines}")
    return found


def test_no_source_module_exceeds_the_line_limit():
    assert long_modules(PROJECT_ROOT / "src" / "forex_prediction", MAX_MODULE_LINES) == []


def test_long_modules_reports_only_the_files_over_the_limit(tmp_path):
    # file sintetici: 3 righe esatte (al limite) e 4 righe (oltre) in una sottocartella
    (tmp_path / "pkg").mkdir()
    (tmp_path / "at_limit.py").write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")
    (tmp_path / "pkg" / "over.py").write_text("a = 1\nb = 2\nc = 3\nd = 4\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("1\n2\n3\n4\n5\n", encoding="utf-8")
    assert long_modules(tmp_path, 3) == ["pkg/over.py: 4"]
