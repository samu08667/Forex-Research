"""Elenchi di numeri come si scrivono nei documenti: `96 e 330`, `342, 394–400 e 416`.

Condiviso dai controlli sulle citazioni della specifica (ADR 0013) e sui rimandi del glossario (ADR 0017).
"""

import re

NUM = r"\d+(?:\s*[–-]\s*\d+)?"


def parse(nums: str) -> list[tuple[int, int]]:
    """Intervalli (primo, ultimo) di `96 e 330` o `342, 394–400 e 416`."""
    spans = []
    for part in re.split(r"\s*(?:,|\be\b)\s*", nums):
        ends = [int(x) for x in re.split(r"\s*[–-]\s*", part)]
        spans.append((ends[0], ends[-1]))
    return spans
