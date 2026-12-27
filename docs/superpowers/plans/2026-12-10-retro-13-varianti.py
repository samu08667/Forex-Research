"""Varianti della chiave della guardia sulle funzioni copiate (ADR 0020, decisione 1).

Uso: uv run python docs/superpowers/plans/2026-12-10-retro-13-varianti.py <radice di un checkout>
Stampa, per ogni variante, i gruppi di copie fra moduli diversi in src/, tests/ e scripts/.
"""

import ast
import copy
import sys
from pathlib import Path


def renamed(node):
    node = copy.deepcopy(node)
    a = node.args
    every = [*a.posonlyargs, *a.args, a.vararg, *a.kwonlyargs, a.kwarg]
    names = {x.arg: f"a{i}" for i, x in enumerate(every) if x}
    for child in ast.walk(node):
        if isinstance(child, ast.arg) and child.arg in names:
            child.arg = names[child.arg]
        elif isinstance(child, ast.Name) and child.id in names:
            child.id = names[child.id]
    return node


def body(node, strip):
    has_doc = ast.get_docstring(node) is not None and len(node.body) > 1
    return node.body[1:] if strip and has_doc else node.body


def key(node, strip_doc, rename):
    if rename:
        node = renamed(node)
    return ast.dump(node.args) + "".join(ast.dump(s) for s in body(node, strip_doc))


VARIANTS = {
    "A chiave dell'ADR 0018": (False, False),
    "B senza docstring": (True, False),
    "C argomenti per posizione": (False, True),
    "D senza docstring e argomenti per posizione": (True, True),
}


def main(root: Path) -> None:
    functions = []
    for folder in ("src", "tests", "scripts"):
        for path in sorted((root / folder).rglob("*.py")):
            for node in ast.parse(path.read_text(encoding="utf-8")).body:
                if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and not node.name.startswith("test_"):
                    functions.append((path.relative_to(root).as_posix(), node))
    for label, (strip_doc, rename) in VARIANTS.items():
        groups = {}
        for path, node in functions:
            groups.setdefault(key(node, strip_doc, rename), []).append(f"{path}:{node.lineno} {node.name}")
        copies = sorted(", ".join(sorted(g)) for g in groups.values() if len({entry.split(":")[0] for entry in g}) > 1)
        print(f"{label}: {len(copies)} gruppi")
        for line in copies:
            print(f"  {line}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
