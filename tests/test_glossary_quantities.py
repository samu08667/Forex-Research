"""Guardia: il testo di una voce del glossario non porta soglie (ADR 0022, decisione 2).

Le soglie e gli esempi numerici stanno solo negli ADR (`docs/agents/domain.md`). Una quantità è un numero seguito da
un'unità di tempo, da pip, € o %: `oltre 15 minuti`, `20 pip`, `5%`. Passano le quantità che fanno parte del nome di
un termine (`Conto da 1.000 €`) e le coppie (termine, quantità) di `ALLOWED`, ciascuna con il suo motivo.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GLOSSARY = ROOT / "docs" / "GLOSSARY.md"

QUANTITY = re.compile(
    r"\d+(?:[.,]\d+)*\s*(?:%|€|(?:pips?|minut[oi]|or[ae]|second[oi]|giorn[oi]|settiman[ae]|mes[ei])\b)"
)
TERM = re.compile(r"^\*\*(?P<term>.+)\*\*\s*$")

ALLOWED = {
    ("Ricampionamento a blocchi", "95%"): "livello dell'intervallo, che la specifica usa come nome",
    ("Criteri economici", "95%"): "livello dell'intervallo, che la specifica usa come nome",
    ("Criteri economici", "5%"): "la quota tolta è parte del nome del criterio della specifica",
}


def entries(text: str) -> list[tuple[int, str, str]]:
    """(riga del termine da 1, termine, testo della voce): le righe non vuote che seguono `**termine**`."""
    found = []
    lines = text.splitlines()
    for number, line in enumerate(lines, start=1):
        if match := TERM.match(line):
            body = []
            for following in lines[number:]:
                if not following.strip():
                    break
                body.append(following)
            found.append((number, match["term"], " ".join(body)))
    return found


def normalized(quantity: str) -> str:
    """La quantità senza spazi, per confrontarla con i nomi dei termini e con `ALLOWED`."""
    return re.sub(r"\s+", "", quantity)


def quantities(text: str, allowed: dict[tuple[str, str], str]) -> list[str]:
    """Una riga «GLOSSARY.md:N termine: quantità» per ogni quantità non ammessa nel testo di una voce."""
    found = entries(text)
    in_names = {normalized(q) for _, term, _ in found for q in QUANTITY.findall(term)}
    return [
        f"GLOSSARY.md:{line} {term}: {quantity}"
        for line, term, body in found
        for quantity in QUANTITY.findall(body)
        if normalized(quantity) not in in_names and (term, normalized(quantity)) not in allowed
    ]


def test_glossary_entries_carry_no_quantities():
    found = quantities(GLOSSARY.read_text(encoding="utf-8"), ALLOWED)
    assert not found, (
        "quantità nel testo di una voce del glossario: soglie ed esempi numerici stanno solo nell'ADR, "
        "la voce finisce con il rimando (docs/agents/domain.md):\n" + "\n".join(found)
    )


def test_every_allowed_quantity_is_still_in_its_entry():
    # Un'eccezione che non serve più si toglie, invece di restare a coprire un testo futuro.
    text = GLOSSARY.read_text(encoding="utf-8")
    bodies = {term: body for _, term, body in entries(text)}
    stale = [key for key in ALLOWED if key[1] not in {normalized(q) for q in QUANTITY.findall(bodies.get(key[0], ""))}]
    assert stale == []


def test_threshold_in_an_entry_is_found():
    # Testo sintetico: la voce reale «Esclusione per lacuna» del commit eb5dc9e, con la soglia nel testo.
    text = "**Esclusione per lacuna**  \nLa candela finisce in una lacuna di oltre 15 minuti. Regole: ADR 0001.\n"
    assert quantities(text, {}) == ["GLOSSARY.md:1 Esclusione per lacuna: 15 minuti"]


def test_units_are_recognised():
    # Testo sintetico: una quantità per unità; «M15», «ADR 0012» e «decisione 3» non sono quantità.
    body = (
        "dura 2 ore, 30 secondi, 3 giorni, 1 settimana, 6 mesi; 20 pip, 1,5 pips, 11 €, 5%; M15, ADR 0012, decisione 3"
    )
    found = quantities(f"**T**\n{body}\n", {})
    assert [line.split(": ", 1)[1] for line in found] == [
        "2 ore",
        "30 secondi",
        "3 giorni",
        "1 settimana",
        "6 mesi",
        "20 pip",
        "1,5 pips",
        "11 €",
        "5%",
    ]


def test_quantity_in_a_term_name_is_allowed_everywhere():
    # Testo sintetico: «1.000 €» è nel nome di un termine, quindi passa anche nel testo di un'altra voce.
    text = "**Conto da 1.000 €**  \nUn conto.\n\n**Volume**  \nPer il conto da 1.000 € conta il margine.\n"
    assert quantities(text, {}) == []


def test_allowed_pair_covers_only_its_term():
    # Testo sintetico: la coppia ammessa vale per la voce «A», non per la voce «B».
    text = "**A**  \nal 95% della media\n\n**B**  \nal 95% della media\n"
    assert quantities(text, {("A", "95%"): "motivo"}) == ["GLOSSARY.md:4 B: 95%"]


def test_entry_ends_at_the_blank_line():
    # Testo sintetico: la riga dopo la riga vuota non appartiene alla voce.
    assert entries("**A**  \nuno\ndue\n\naltro 5 minuti\n") == [(1, "A", "uno due")]
