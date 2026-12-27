"""Misure dell'ADR 0022: le due guardie nuove lanciate sulle sorgenti di un checkout.

Uso: uv run python docs/superpowers/plans/2026-12-12-retro-44-misure.py <checkout>
Le funzioni delle guardie vengono dai test di questo repository; sorgenti e glossario dal checkout.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tests"))

import test_glossary_quantities as glossary_guard  # noqa: E402
import test_single_constructor as record_guard  # noqa: E402

root = Path(sys.argv[1])
sources = [
    (p.relative_to(root).as_posix(), p.read_text(encoding="utf-8")) for p in sorted((root / "src").rglob("*.py"))
]
for min_fields in (5, 7, record_guard.MIN_FIELDS, 10):
    found = record_guard.shared_records(sources, min_fields, {})
    print(f"record con almeno {min_fields} campi costruiti in più moduli: {len(found)}")
    print(*(f"  {line}" for line in found), sep="\n")
kept = record_guard.shared_records(sources, record_guard.MIN_FIELDS, record_guard.ALLOWED)
print(f"soglia {record_guard.MIN_FIELDS} con le eccezioni {sorted(record_guard.ALLOWED)}: {kept}")

glossary = (root / "docs" / "GLOSSARY.md").read_text(encoding="utf-8")
for label, allowed in (("senza eccezioni", {}), ("con le eccezioni", glossary_guard.ALLOWED)):
    found = glossary_guard.quantities(glossary, allowed)
    print(f"quantità nelle voci del glossario, {label}: {len(found)}")
    print(*(f"  {line}" for line in found), sep="\n")
