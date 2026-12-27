"""Aiuti dei test sui file di configurazione: il file di prova e il messaggio d'errore per i `match`."""

import re
from pathlib import Path


def at_row(file_name: str, row: int, rest: str) -> str:
    """Espressione regolare di `{file}, riga {row}{rest}`.

    Il numero non sta nel testo del test accanto alla parola «riga»: `tests/test_spec_citations.py` lo leggerebbe come
    una riga della specifica.
    """
    return f"{re.escape(file_name)}, riga {row}{rest}"


def write_csv(tmp_path: Path, name: str, *lines: str) -> Path:
    """File `name` in `tmp_path`, una riga di testo per argomento (la prima è l'intestazione); dati sintetici."""
    path = tmp_path / name
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return path
