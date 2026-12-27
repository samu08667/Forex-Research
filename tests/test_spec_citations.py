"""Guardia: le citazioni «riga N» di codice, test, ADR e glossario puntano a righe vere della specifica.

Una citazione è `riga N`, `righe N–M` o un elenco (`righe 96 e 330`, `righe 342, 394–400 e 416`) e rimanda a
`docs/primo-esperimento.md`. Ogni riga citata (gli estremi, per un intervallo) esiste e non è vuota: uno
scarto di una riga in un paragrafo cade quasi sempre sulla riga vuota che lo separa dal successivo.

Un frammento fra virgolette basse subito dopo la citazione (`riga 532 («…»)`, `riga 330: «…»`, anche dopo
«della specifica»), compare
nella riga citata (o in una dell'intervallo): è il controllo forte, obbligatorio in `src/` e `tests/`.
Le righe di altri file si citano come `file.py:N`, non con la parola «riga»; il codice inline è un esempio.
"""

import hashlib
import re
from pathlib import Path

from number_lists import NUM, parse

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "docs" / "primo-esperimento.md"
# Impronta della specifica: se cambia, le righe citate possono essersi spostate. Si ricontrollano le
# citazioni (questo test le elenca) e solo dopo si aggiorna l'impronta.
SPEC_SHA256 = "cd80352fc8625361beadefbb3b5740cdf14ce20bcb960737541c84c52c12ed04"

CITATION = re.compile(
    rf"\b[Rr]ig(?:a|he)\s+(?P<nums>{NUM}(?:\s*(?:,|\be\b)\s*{NUM})*)"
    r"(?:\s+della\s+specifica)?(?:\s*\(«(?P<paren>[^»]+)»\)|:\s*«(?P<colon>[^»]+)»)?"
)
FRAGMENT_REQUIRED = ("src", "tests")


def spec_lines() -> list[str]:
    return SPEC.read_text(encoding="utf-8").splitlines()


def cited_files() -> list[Path]:
    files = [p for d in ("src", "tests") for p in (ROOT / d).rglob("*.py") if "__pycache__" not in p.parts]
    files += sorted((ROOT / "docs" / "adr").glob("*.md")) + [ROOT / "docs" / "GLOSSARY.md"]
    return [p for p in files if p.name != Path(__file__).name]


def normal(text: str) -> str:
    """Testo confrontabile: senza enfasi markdown e con gli spazi compattati."""
    return " ".join(text.replace("*", "").replace("`", "").split())


def without_inline_code(line: str) -> str:
    """La riga senza il codice inline: `riga 513` fra backtick è un esempio, non una citazione."""
    return re.sub(r"`+[^`]*`+", "", line)


def citations():
    """(posizione, intervalli, frammento o None) di ogni citazione."""
    for path in cited_files():
        rel = path.relative_to(ROOT).as_posix()
        for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            for m in CITATION.finditer(without_inline_code(line)):
                yield f"{rel}:{i}", parse(m.group("nums")), m.group("paren") or m.group("colon")


def problems(lines: list[str], spans, fragment) -> list[str]:
    found = []
    for lo, hi in spans:
        for k in {lo, hi}:
            if not 0 < k <= len(lines):
                found.append(f"riga {k} oltre la fine della specifica ({len(lines)} righe)")
            elif not lines[k - 1].strip() or re.fullmatch(r"[|\-: ]+", lines[k - 1].strip()):
                found.append(f"riga {k} vuota")
    if fragment and not any(normal(fragment) in normal(" ".join(lines[lo - 1 : hi])) for lo, hi in spans):
        found.append(f"«{fragment}» non compare nelle righe citate")
    return found


def test_citations_point_to_lines_of_the_specification():
    lines = spec_lines()
    bad = [f"{where}: {p}" for where, spans, fragment in citations() for p in problems(lines, spans, fragment)]
    assert not bad, (
        "citazioni «riga N» che non tornano con la specifica "
        "(le righe di altri file si citano come `file:N`, senza la parola «riga»):\n" + "\n".join(bad)
    )


def test_code_and_test_citations_carry_a_fragment():
    missing = [where for where, _, fragment in citations() if where.startswith(FRAGMENT_REQUIRED) and not fragment]
    assert not missing, "citazione senza frammento («…»):\n" + "\n".join(missing)


def test_specification_is_the_one_the_citations_were_checked_against():
    digest = hashlib.sha256("\n".join(spec_lines()).encode("utf-8")).hexdigest()  # uguale con CRLF e LF
    assert digest == SPEC_SHA256, (
        "la specifica è cambiata: ricontrolla le citazioni «riga N» (le righe possono essersi spostate), "
        f"poi aggiorna SPEC_SHA256 a {digest}"
    )


# I casi sotto usano una specifica sintetica di cinque righe.
SYNTHETIC = ["# Titolo", "", "Il segnale si emette alla chiusura M15.", "| a | b |", "|---|---|"]


def test_blank_line_is_reported():
    assert problems(SYNTHETIC, [(2, 2)], None) == ["riga 2 vuota"]


def test_line_past_the_end_is_reported():
    assert problems(SYNTHETIC, [(6, 6)], None) == ["riga 6 oltre la fine della specifica (5 righe)"]


def test_table_separator_counts_as_blank():
    assert problems(SYNTHETIC, [(5, 5)], None) == ["riga 5 vuota"]


def test_fragment_must_be_on_the_cited_line():
    assert problems(SYNTHETIC, [(3, 3)], "chiusura M15") == []
    assert problems(SYNTHETIC, [(4, 4)], "chiusura M15") == ["«chiusura M15» non compare nelle righe citate"]


def test_fragment_may_be_anywhere_in_a_range():
    assert problems(SYNTHETIC, [(1, 4)], "chiusura M15") == []


def test_citation_forms_are_parsed():
    found = [
        (m.group("nums"), m.group("paren") or m.group("colon"))
        for m in CITATION.finditer(
            "righe 96 e 330; riga 532 della specifica («ripetere»); Riga 330: «estremo»; righe 342, 394–400 e 416"
        )
    ]
    assert found == [("96 e 330", None), ("532", "ripetere"), ("330", "estremo"), ("342, 394–400 e 416", None)]
    assert parse("342, 394–400 e 416") == [(342, 342), (394, 400), (416, 416)]


def test_inline_code_is_an_example_not_a_citation():
    assert without_inline_code("la `riga 513` era sbagliata, la riga 532 no") == "la  era sbagliata, la riga 532 no"
