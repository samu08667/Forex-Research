"""Completa il brief di un task con i vincoli globali del piano e le decisioni che il task cita (ADR 0022, decisione 3).

Serve all'esecuzione con subagenti (`docs/agents/sdd.md`): il brief estratto dallo script `task-brief` di Superpowers
contiene solo il testo del task, e l'implementatore non legge il piano intero. Il piano ha due sezioni di secondo
livello: `## Global Constraints` e una che comincia con `## Decisioni`, con una voce per decisione (`- **D1 …`).
Il task cita le sue decisioni in una riga `Decisioni: D2, D4–D6.` Il brief ricorda che il codice e gli ADR citano
l'ADR e la decisione in cui la decisione del piano finisce, non il suo numero nel piano; la voce può dirlo con una
freccia facoltativa, `→ ADR NNNN, decisione M` (ADR 0025, decisione 1).

Uso: uv run python scripts/sdd_brief.py PIANO BRIEF
BRIEF è il percorso del brief o la riga `wrote PERCORSO: N lines` che stampa `task-brief`. Riscrive BRIEF
aggiungendo in fondo le due sezioni e stampa il percorso, le righe e le decisioni aggiunte. Esce con 1
se un file manca, se il piano non ha una delle due sezioni o se il brief cita una decisione che il piano non ha.
"""

import re
import sys
from pathlib import Path

DECISION = re.compile(r"^- \*\*D(\d+)\b")
WROTE = re.compile(r"wrote (.+): \d+ lines")
CITE_DESTINATION = (
    "Nel codice, nei test e negli ADR cita la destinazione della decisione (`ADR NNNN, decisione M`), "
    "non il suo numero DN nel piano."
)


def section(plan: str, heading: str) -> str | None:
    """Il testo della sezione `## heading…` fino alla sezione successiva o a una riga `---`; nessuno se manca."""
    match = re.search(rf"^## {re.escape(heading)}.*?$(.*?)(?=^## |^---|\Z)", plan, re.M | re.S)
    return match.group(1).strip() if match else None


def cited(brief: str) -> list[int]:
    """I numeri delle decisioni della riga `Decisioni:` del brief, con gli intervalli `D1–D9` espansi."""
    line = re.search(r"^Decisioni: (.*)$", brief, re.M)
    if not line:
        return []
    numbers = set()
    for first, last in re.findall(r"D(\d+)(?:\s*[–-]\s*D(\d+))?", line.group(1)):
        numbers |= set(range(int(first), int(last or first) + 1))
    return sorted(numbers)


def decisions(text: str) -> dict[int, str]:
    """Le voci della sezione delle decisioni per numero: ogni voce va dalla sua riga `- **DN` alla successiva."""
    blocks = re.split(r"(?m)^(?=- \*\*D\d)", text)
    return {int(match[1]): block.strip() for block in blocks if (match := DECISION.match(block))}


def complete(plan: str, brief: str) -> tuple[str, list[int]]:
    """Il brief con in fondo i vincoli globali e le decisioni citate, e i numeri delle decisioni aggiunte."""
    constraints = section(plan, "Global Constraints")
    decided = section(plan, "Decisioni")
    if constraints is None or decided is None:
        raise ValueError("il piano non ha le sezioni `## Global Constraints` e `## Decisioni…`")
    entries = decisions(decided)
    wanted = cited(brief)
    if missing := [n for n in wanted if n not in entries]:
        raise ValueError(f"il brief cita decisioni che il piano non ha: {', '.join(f'D{n}' for n in missing)}")
    picked = "\n".join([CITE_DESTINATION, *(entries[n] for n in wanted)]) if wanted else "(il task non cita decisioni)"
    text = (
        f"{brief.rstrip()}\n\n## Global Constraints (dal piano)\n\n{constraints}\n\n## Decisioni citate\n\n{picked}\n"
    )
    return text, wanted


def main(argv: list[str]) -> int:
    wrote = WROTE.fullmatch(argv[1].strip())
    plan_path, brief_path = Path(argv[0]), Path(wrote[1] if wrote else argv[1])
    for path in (plan_path, brief_path):
        if not path.is_file():
            print(f"{path}: file non trovato", file=sys.stderr)
            return 1
    try:
        text, wanted = complete(plan_path.read_text(encoding="utf-8"), brief_path.read_text(encoding="utf-8"))
    except ValueError as error:
        print(f"{brief_path}: {error}", file=sys.stderr)
        return 1
    brief_path.write_text(text, encoding="utf-8")
    print(brief_path, len(text.splitlines()), "righe; decisioni", ", ".join(f"D{n}" for n in wanted) or "nessuna")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
