"""Guardia: un modulo di test non importa da un altro modulo `test_*`.

La regola per gli helper condivisi, che il messaggio ripete, sta in `tests/helper_rule.py` (ADR 0018).
"""

import ast
from pathlib import Path

from helper_rule import SHARED_HELPER_RULE

ROOT = Path(__file__).resolve().parents[1]


def imported_modules(path):
    """(riga, modulo) di ogni import del file."""
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.lineno, node.module


def failure_message(offenders: list[str]) -> str:
    return "import da un altro modulo di test (" + SHARED_HELPER_RULE + "):\n" + "\n".join(offenders)


def test_test_modules_do_not_import_each_other():
    offenders = [
        f"{path.relative_to(ROOT).as_posix()}:{line} {module}"
        for path in sorted((ROOT / "tests").glob("*.py"))
        for line, module in imported_modules(path)
        if module.split(".")[0].startswith("test_")
    ]
    assert not offenders, failure_message(offenders)


def test_failure_message_states_the_shared_rule():
    assert failure_message(["tests/test_a.py:3 test_b"]) == (
        "import da un altro modulo di test (" + SHARED_HELPER_RULE + "):\ntests/test_a.py:3 test_b"
    )
