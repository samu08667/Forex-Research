"""Guardia: i rimandi «ADR N, decisione M» puntano a decisioni che esistono (ADR 0017, decisione 1; ADR 0025).

Un rimando è `ADR 0002, decisione 3`, `ADR 0004, decisioni 3 e 6`, `ADR 0008, decisioni 1–8` o la forma fra
parentesi `ADR 0008 (Conseguenze e decisione 8)`, `ADR 0016 (decisioni 10 e 12)`. L'ADR esiste in `docs/adr/` e ha
ogni decisione citata fra quelle numerate della sezione `## Decisioni`. Un rimando senza decisioni
(`ADR 0001 (Conseguenze)`) controlla solo l'ADR. Il test sulle righe con un numero di decisione fuori da ogni
rimando segnala le forme che il controllo non legge, invece di lasciarle passare in silenzio.

Oltre al glossario il controllo dei rimandi copre codice, test, script, hook, ADR e documenti per gli agenti
(`REPOSITORY_FILES`, ADR 0025, decisione 2), tranne i file che citano rimandi rotti per esempio
(`SYNTHETIC_REFERENCES`). Le righe con un numero di decisione fuori da un rimando si cercano solo nel glossario: negli
ADR «decisione 3» senza numero dell'ADR rimanda all'ADR stesso.
"""

import re
from pathlib import Path

import pytest
from number_lists import NUM, parse

ROOT = Path(__file__).resolve().parents[1]
GLOSSARY = ROOT / "docs" / "GLOSSARY.md"
ADR_DIR = ROOT / "docs" / "adr"
REPOSITORY_FILES = (
    "src/**/*.py",
    "scripts/*.py",
    "scripts/*.ps1",
    "tests/*.py",
    ".githooks/*",
    "docs/adr/*.md",
    "docs/agents/*.md",
    "CLAUDE.md",
    "CODING_STANDARDS.md",
)
# Citano apposta rimandi rotti: i test sintetici di questo file e le prove di ADR 0017.
SYNTHETIC_REFERENCES = frozenset(
    {"tests/test_glossary_references.py", "docs/adr/0017-controlli-automatici-dalla-retrospettiva-del-12.md"}
)

REFERENCE = re.compile(
    rf"\bADR\s+(?P<adr>\d{{4}})"
    rf"(?:(?:,\s*|\s*\((?:[^()]*?\be\s+)?)decision[ei]\s+(?P<nums>{NUM}(?:\s*(?:,|\be\b)\s*{NUM})*))?"
)
UNPARSED_DECISION = re.compile(r"\bdecision[ei]\s+\d")
NUMBERED_DECISION = re.compile(r"^(\d+)\. \*\*")


def references(text: str) -> list[tuple[int, int, list[int]]]:
    """Per ogni rimando a un ADR: riga (da 1), numero dell'ADR e decisioni citate, vuote se non ne cita."""
    found = []
    for number, line in enumerate(text.splitlines(), start=1):
        for match in REFERENCE.finditer(line):
            nums = match["nums"]
            decisions = [n for first, last in parse(nums) for n in range(first, last + 1)] if nums else []
            found.append((number, int(match["adr"]), decisions))
    return found


def unparsed_decisions(text: str) -> list[int]:
    """Le righe con un `decisione N` che nessun rimando comprende: il controllo non le leggerebbe."""
    return [
        number
        for number, line in enumerate(text.splitlines(), start=1)
        if UNPARSED_DECISION.search(REFERENCE.sub("", line))
    ]


def decision_numbers(adr_text: str) -> set[int]:
    """I numeri delle decisioni di un ADR: gli elenchi numerati `N. **…**` della sola sezione `## Decisioni`."""
    numbers = set()
    in_decisions = False
    for line in adr_text.splitlines():
        if line.startswith("## "):
            in_decisions = line.strip() == "## Decisioni"
        elif in_decisions and (match := NUMBERED_DECISION.match(line)):
            numbers.add(int(match[1]))
    return numbers


def problems(
    refs: list[tuple[int, int, list[int]]], decisions: dict[int, set[int]], name: str = "GLOSSARY.md"
) -> list[str]:
    """Un messaggio per ogni ADR che non esiste e per ogni decisione citata che l'ADR non ha; `name` è il file."""
    messages = []
    for line, adr, cited in refs:
        if adr not in decisions:
            messages.append(f"{name}:{line}: ADR {adr:04d} non esiste")
            continue
        messages += [f"{name}:{line}: ADR {adr:04d} non ha la decisione {n}" for n in cited if n not in decisions[adr]]
    return messages


def adr_decisions() -> dict[int, set[int]]:
    """Le decisioni di ogni ADR in `docs/adr/`, per numero dell'ADR (le prime quattro cifre del nome)."""
    return {
        int(path.name[:4]): decision_numbers(path.read_text(encoding="utf-8"))
        for path in sorted(ADR_DIR.glob("[0-9]*.md"))
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [  # forme reali del glossario
        ("Regole: ADR 0002, decisione 3.", [(1, 2, [3])]),
        ("ADR 0004, decisioni 3 e 6", [(1, 4, [3, 6])]),
        ("ADR 0005, decisioni 1, 2 e 4", [(1, 5, [1, 2, 4])]),
        ("ADR 0012, decisioni 4, 5, 7 e 9", [(1, 12, [4, 5, 7, 9])]),
        ("ADR 0008, decisioni 1–8", [(1, 8, [1, 2, 3, 4, 5, 6, 7, 8])]),
        ("Regole: ADR 0007; ADR 0008.", [(1, 7, []), (1, 8, [])]),
        ("ADR 0001 (Conseguenze)", [(1, 1, [])]),
        ("ADR 0008 (Conseguenze e decisione 8)", [(1, 8, [8])]),
        ("ADR 0016 (decisioni 10 e 12)", [(1, 16, [10, 12])]),
        ("Codice: ADR 0010 (un modulo per gruppo di fasi)", [(1, 10, [])]),
        ("x\nADR 0016, decisione 4; intervallo: ADR 0003, decisione 2", [(2, 16, [4]), (2, 3, [2])]),
    ],
)
def test_reference_forms_are_parsed(text, expected):
    assert references(text) == expected


def test_glossary_references_point_to_existing_decisions():
    refs = references(GLOSSARY.read_text(encoding="utf-8"))
    assert refs, "il glossario non ha rimandi: la regex non legge più nulla"
    assert problems(refs, adr_decisions()) == []


def repository_files() -> list[Path]:
    """I file di `REPOSITORY_FILES` senza `SYNTHETIC_REFERENCES`, una volta sola e in ordine."""
    found = {path for pattern in REPOSITORY_FILES for path in ROOT.glob(pattern) if path.is_file()}
    return sorted(path for path in found if path.relative_to(ROOT).as_posix() not in SYNTHETIC_REFERENCES)


def test_repository_references_point_to_existing_decisions():
    decisions = adr_decisions()
    messages, count = [], 0
    for path in repository_files():
        refs = references(path.read_text(encoding="utf-8"))
        count += len(refs)
        messages += problems(refs, decisions, path.relative_to(ROOT).as_posix())
    assert count > len(references(GLOSSARY.read_text(encoding="utf-8"))), "fuori dal glossario non legge più rimandi"
    assert messages == []


def test_synthetic_reference_files_exist():
    assert all((ROOT / name).is_file() for name in SYNTHETIC_REFERENCES)


def test_reference_problems_name_the_file():
    # Valori sintetici: l'ADR 2 ha la decisione 1, il rimando cita la 4.
    assert problems([(3, 2, [4])], {2: {1}}, "src/m.py") == ["src/m.py:3: ADR 0002 non ha la decisione 4"]


def test_every_decision_number_belongs_to_a_reference():
    assert unparsed_decisions(GLOSSARY.read_text(encoding="utf-8")) == []


def test_decision_outside_a_reference_is_found():
    # Testo sintetico: la decisione 3 del primo rigo sta in un rimando, quella del secondo no.
    assert unparsed_decisions("ok: ADR 0002, decisione 3\nvedi la decisione 3 dell'ADR 0004") == [2]


def test_missing_decision_is_reported():
    # Valori sintetici: l'ADR 2 ha le decisioni 1–3, il rimando ne cita 3 e 7.
    assert problems([(5, 2, [3, 7])], {2: {1, 2, 3}}) == ["GLOSSARY.md:5: ADR 0002 non ha la decisione 7"]


@pytest.mark.parametrize("cited", [[], [3]])
def test_missing_adr_is_reported(cited):
    # Valori sintetici: l'ADR 99 non è fra quelli noti. Con decisioni citate il messaggio resta uno solo.
    assert problems([(5, 99, cited)], {2: {1}}) == ["GLOSSARY.md:5: ADR 0099 non esiste"]


def test_decisions_are_counted_in_the_decisions_section_only():
    # Testo sintetico: contano solo le voci numerate sotto `## Decisioni`, non quelle di Contesto e Prove.
    text = "## Contesto\n\n1. **no**\n\n## Decisioni\n\n1. **a**\n2. **b**\n\n## Prove\n\n3. **no**\n"
    assert decision_numbers(text) == {1, 2}
