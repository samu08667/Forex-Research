"""Lettura comune dei file di configurazione CSV (ADR 0017, decisione 4).

Un file di configurazione sbagliato deve dare un `ValueError` che nomina il file, la riga e la colonna: reconcile
trasforma in fase fallita solo `ValueError` e `RuntimeError`, e un `KeyError` fermava l'intero reconcile senza dire
quale riga fosse sbagliata. I numeri di riga sono quelli del file, con l'intestazione come prima riga (`HEADER_LINE`).
"""

import csv
from collections.abc import Callable, Collection, Mapping
from pathlib import Path

HEADER_LINE = 1


def read_config_rows(
    path: Path, columns: Mapping[str, Callable[[str], object]], optional: Collection[str] = ()
) -> list[dict[str, object]]:
    """Le righe di dati del CSV `path`, una per riga, con i valori convertiti delle sole colonne di `columns`.

    Ogni colonna di `columns` deve comparire nell'intestazione; le altre colonne dell'intestazione si ignorano. Il
    testo di una cella, senza gli spazi ai bordi, passa al convertitore della sua colonna. Una cella vuota è un errore,
    salvo nelle colonne di `optional`, dove vale `None` senza chiamare il convertitore.
    Le righe vuote si saltano; un BOM iniziale (Excel) non fa parte della prima colonna.

    `ValueError` con il nome del file e la riga se manca una colonna (nell'intestazione o in una riga corta), se una
    riga ha campi in più o una cella obbligatoria è vuota; con anche la colonna se il convertitore solleva
    `ValueError` (se ne tiene il testo) o `KeyError` (valore non ammesso).
    """
    path = Path(path)
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        index = {}
        for column in columns:
            if column not in header:
                raise ValueError(f"{path.name}, riga {HEADER_LINE}: manca la colonna {column!r}")
            index[column] = header.index(column)
        rows = []
        for fields in reader:
            if not fields:
                continue
            where = f"{path.name}, riga {reader.line_num}"
            if len(fields) > len(header):
                raise ValueError(f"{where}: campi in più")
            rows.append(
                {column: _cell(where, column, fields, index[column], columns[column], optional) for column in columns}
            )
    return rows


def _cell(
    where: str,
    column: str,
    fields: list[str],
    position: int,
    convert: Callable[[str], object],
    optional: Collection[str],
) -> object:
    """Il valore convertito di una cella; `where` è «file, riga N» per i messaggi."""
    if position >= len(fields):
        raise ValueError(f"{where}: manca la colonna {column!r}")
    text = fields[position].strip()
    if not text:
        if column in optional:
            return None
        raise ValueError(f"{where}: cella vuota nella colonna {column!r}")
    try:
        return convert(text)
    except ValueError as error:
        raise ValueError(f"{where}, colonna {column!r}: {error}") from error
    except KeyError as error:
        raise ValueError(f"{where}, colonna {column!r}: valore non ammesso {error.args[0]!r}") from error
