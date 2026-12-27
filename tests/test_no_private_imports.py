"""Guardia: nessun modulo importa un nome privato (`_nome`) dal pacchetto `forex_prediction` (ADR 0020, decisione 2).

Le sorgenti dei test sulla funzione sono sintetiche: moduli di una o due righe scritti per il caso.
"""

import ast
from collections.abc import Iterable

from python_sources import repository_sources

PACKAGE = "forex_prediction"


def private_imports(sources: Iterable[tuple[str, str]]) -> list[str]:
    """«percorso:riga modulo nome» per ogni nome con `_` iniziale importato dal pacchetto.

    Contano gli `from forex_prediction… import _nome` e gli import relativi (`from .modulo import _nome`).
    """
    found = []
    for path, text in sources:
        for node in ast.walk(ast.parse(text)):
            if not isinstance(node, ast.ImportFrom):
                continue
            module = "." * node.level + (node.module or "")
            if node.level or module == PACKAGE or module.startswith(PACKAGE + "."):
                private = [alias.name for alias in node.names if alias.name.startswith("_")]
                found += [f"{path}:{node.lineno} {module} {name}" for name in private]
    return found


def failure_message(lines: list[str]) -> str:
    return (
        "nome privato importato da un altro modulo (se serve fuori dal suo modulo è pubblico: "
        "si toglie il `_` iniziale e si aggiunge la docstring):\n" + "\n".join(lines)
    )


def test_private_names_from_the_package_are_found():
    sources = [
        ("src/a.py", "from forex_prediction.trading_calendar import H4_MS, _iso\n"),
        ("tests/b.py", "import os\nfrom forex_prediction import _x\n"),
    ]
    assert private_imports(sources) == [
        "src/a.py:1 forex_prediction.trading_calendar _iso",
        "tests/b.py:2 forex_prediction _x",
    ]


def test_relative_imports_are_checked():
    assert private_imports([("src/p/m.py", "from .core import _fmt\nfrom . import _y\n")]) == [
        "src/p/m.py:1 .core _fmt",
        "src/p/m.py:2 . _y",
    ]


def test_public_names_and_other_packages_are_ignored():
    sources = [
        ("a.py", "from forex_prediction.brier import utc_ms\n"),
        ("b.py", "from os import _exit\nfrom forex_prediction_extra import _z\n"),
    ]
    assert private_imports(sources) == []


def test_imports_inside_functions_are_found():
    src = "def f():\n    from forex_prediction.walkforward import _v\n    return _v\n"
    assert private_imports([("a.py", src)]) == ["a.py:2 forex_prediction.walkforward _v"]


def test_no_private_name_is_imported():
    found = private_imports(repository_sources())
    assert not found, failure_message(found)
