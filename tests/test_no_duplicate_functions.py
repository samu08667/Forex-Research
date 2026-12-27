"""Guardia: due moduli diversi non definiscono la stessa funzione di primo livello (ADR 0018).

Le sorgenti dei test sulle funzioni sono sintetiche: moduli di poche righe scritti per il caso.
"""

import ast
import copy
from collections.abc import Iterable

from helper_rule import SHARED_HELPER_RULE
from python_sources import repository_sources


def copy_key(node):
    """Chiave di confronto: argomenti e istruzioni del corpo (ADR 0020, decisione 1).

    Nome, decoratori e ritorno restano fuori; la docstring iniziale resta fuori se il corpo ha altre
    istruzioni; ogni argomento si chiama per la sua posizione (`a0`, `a1`, …), nella firma e nel corpo.
    """
    node = copy.deepcopy(node)
    arguments = node.args
    every = [*arguments.posonlyargs, *arguments.args, arguments.vararg, *arguments.kwonlyargs, arguments.kwarg]
    placeholders = {argument.arg: f"a{position}" for position, argument in enumerate(every) if argument}
    body = node.body[1:] if ast.get_docstring(node) is not None and len(node.body) > 1 else node.body
    for child in ast.walk(node):
        if isinstance(child, ast.arg) and child.arg in placeholders:
            child.arg = placeholders[child.arg]
        elif isinstance(child, ast.Name) and child.id in placeholders:
            child.id = placeholders[child.id]
    return ast.dump(arguments) + "".join(ast.dump(statement) for statement in body)


def copied_functions(sources: Iterable[tuple[str, str]]) -> list[str]:
    """Una riga per gruppo di copie, nella forma «percorso:riga nome, percorso:riga nome».

    Contano le funzioni `def` e `async def` di primo livello che non sono `test_*`, con la stessa
    chiave, in almeno due file. Le copie di una riga sono ordinate per percorso e riga, le righe
    in ordine alfabetico.
    """
    groups: dict[str, list[tuple[str, int, str]]] = {}
    for path, text in sources:
        for node in ast.parse(text).body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and not node.name.startswith("test_"):
                groups.setdefault(copy_key(node), []).append((path, node.lineno, node.name))
    return sorted(
        ", ".join(f"{path}:{line} {name}" for path, line, name in sorted(copies))
        for copies in groups.values()
        if len({path for path, _, _ in copies}) > 1
    )


def failure_message(lines: list[str]) -> str:
    return (
        "funzione copiata fra moduli ("
        + SHARED_HELPER_RULE
        + "; in src/ e scripts/ si importa dal modulo che la definisce):\n"
        + "\n".join(lines)
    )


def test_copies_with_other_names_and_decorators_are_found():
    a = "import pytest\n\n@pytest.fixture(scope='session')\ndef h4(x):\n    return f(x, 1)\n"
    b = "\n\ndef other(x):\n    return f(x, 1)\n"
    assert copied_functions([("tests/a.py", a), ("tests/b.py", b)]) == ["tests/a.py:4 h4, tests/b.py:3 other"]


def test_copies_with_other_argument_names_are_found():
    a = "def f(rows, n):\n    return rows[:n] + [len(rows)]\n"
    b = "def g(items, k):\n    return items[:k] + [len(items)]\n"
    assert copied_functions([("a.py", a), ("b.py", b)]) == ["a.py:1 f, b.py:1 g"]


def test_copies_with_other_docstrings_are_found():
    a = 'def f(x):\n    """Primo testo."""\n    return x + 1\n'
    b = 'def g(x):\n    """Altro testo."""\n    return x + 1\n'
    c = "def h(x):\n    return x + 1\n"
    assert copied_functions([("a.py", a), ("b.py", b), ("c.py", c)]) == ["a.py:1 f, b.py:1 g, c.py:1 h"]


def test_argument_order_still_counts():
    a = "def f(x, y):\n    return x - y\n"
    b = "def g(x, y):\n    return y - x\n"
    assert copied_functions([("a.py", a), ("b.py", b)]) == []


def test_other_keyword_names_in_calls_are_not_a_copy():
    a = "def f(x):\n    return g(left=x)\n"
    b = "def h(x):\n    return g(right=x)\n"
    assert copied_functions([("a.py", a), ("b.py", b)]) == []


def test_functions_with_only_a_docstring_keep_it():
    a = 'def f():\n    """Uno."""\n'
    b = 'def g():\n    """Due."""\n'
    assert copied_functions([("a.py", a), ("b.py", b)]) == []


def test_three_copies_share_one_line():
    src = "def g(rows):\n    return len(rows)\n"
    got = copied_functions([("tests/z.py", src), ("src/p/m.py", src), ("scripts/s.py", src)])
    assert got == ["scripts/s.py:1 g, src/p/m.py:1 g, tests/z.py:1 g"]


def test_same_name_with_other_body_is_not_a_copy():
    assert copied_functions([("a.py", "def f(x):\n    return x\n"), ("b.py", "def f(x):\n    return -x\n")]) == []


def test_other_defaults_are_not_a_copy():
    assert copied_functions([("a.py", "def f(x=1):\n    return x\n"), ("b.py", "def f(x=2):\n    return x\n")]) == []


def test_groups_are_sorted_alphabetically():
    # Sorgenti sintetiche: il gruppo di «z» è letto per primo ma viene dopo quello di «a» in ordine alfabetico.
    z = "def z(x):\n    return x + 1\n"
    a = "def a(x):\n    return x + 2\n"
    sources = [("tests/z1.py", z), ("tests/z2.py", z), ("tests/a1.py", a), ("tests/a2.py", a)]
    assert copied_functions(sources) == ["tests/a1.py:1 a, tests/a2.py:1 a", "tests/z1.py:1 z, tests/z2.py:1 z"]


def test_test_functions_are_excluded():
    src = "def test_x():\n    assert f()\n"
    assert copied_functions([("tests/test_a.py", src), ("tests/test_b.py", src)]) == []


def test_async_functions_are_included():
    src = "async def f(x):\n    return x\n"
    assert copied_functions([("a.py", src), ("b.py", src)]) == ["a.py:1 f, b.py:1 f"]


def test_methods_nested_functions_and_one_file_are_ignored():
    method = "class C:\n    def m(self):\n        return 1\n"
    nested_a = "def a():\n    def inner(y):\n        return y\n    return 1\n"
    nested_b = "def b():\n    def inner(y):\n        return y\n    return 2\n"
    same_file = "def f():\n    return 1\n\ndef g():\n    return 1\n"
    sources = [("a.py", method + nested_a), ("b.py", method + nested_b), ("c.py", same_file)]
    assert copied_functions(sources) == []


def test_failure_message_states_the_shared_rule():
    assert failure_message(["a.py:1 f, b.py:1 f"]) == (
        "funzione copiata fra moduli ("
        + SHARED_HELPER_RULE
        + "; in src/ e scripts/ si importa dal modulo che la definisce):\na.py:1 f, b.py:1 f"
    )


def test_no_function_is_copied_between_modules():
    copies = copied_functions(repository_sources())
    assert not copies, failure_message(copies)
