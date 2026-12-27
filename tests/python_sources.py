"""Sorgenti Python del repository lette dalle guardie sul codice (ADR 0018 e ADR 0020)."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("src", "tests", "scripts")


def repository_sources() -> list[tuple[str, str]]:
    """(percorso relativo con «/», testo) di ogni `*.py` sotto src/, tests/ e scripts/."""
    return [
        (path.relative_to(ROOT).as_posix(), path.read_text(encoding="utf-8"))
        for folder in FOLDERS
        for path in sorted((ROOT / folder).rglob("*.py"))
    ]
