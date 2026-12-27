"""Guardia: i valori attesi di `expected_issue2.json` non compaiono come letterali nel codice di produzione."""

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MIN_INT = 1000  # interi piccoli (trimestri, epoche, neuroni) coincidono per caso
# Parametri di una procedura che coincidono con un risultato atteso: i rimescolamenti definiti di S17 sono tutti
# quelli eseguiti (10.000), quindi il risultato vale il parametro. Si esentano per nome, non per valore.
PROCEDURE_PARAMETERS = {"N_SHUFFLES", "N_RESAMPLES"}


def is_result(value):
    """Intero da MIN_INT in su o decimale con almeno tre cifre (un Brier, non un parametro come C = 0.1)."""
    if isinstance(value, float):
        return value != round(value, 2)
    return value >= MIN_INT


def expected_numbers():
    """I numeri del file dei valori attesi che `is_result` considera risultati."""
    found = set()

    def walk(node):
        if isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
        elif isinstance(node, (int, float)) and not isinstance(node, bool) and is_result(node):
            found.add(node)

    walk(json.loads((ROOT / "tests" / "expected_issue2.json").read_text(encoding="utf-8")))
    return found


def literals_in_src():
    """(file, riga, valore) di ogni letterale numerico in `src/`."""
    for path in sorted((ROOT / "src").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        parameters = {
            id(node.value)
            for node in tree.body
            if isinstance(node, ast.Assign)
            and all(isinstance(t, ast.Name) and t.id in PROCEDURE_PARAMETERS for t in node.targets)
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float) and id(node) not in parameters:
                yield path.relative_to(ROOT), node.lineno, node.value


def test_expected_values_live_only_in_tests():
    expected = expected_numbers()
    leaks = [f"{path}:{line} {value}" for path, line, value in literals_in_src() if value in expected]
    assert not leaks, "valori attesi nel codice di produzione:\n" + "\n".join(leaks)
