"""Varianti della chiave di confronto della guardia sulle funzioni copiate (issue #38, ADR 0018).

Per ogni variante stampa i gruppi di funzioni di primo livello (non `test_*`) con la stessa chiave
in più moduli di src/, tests/ e scripts/.
Uso: uv run python docs/superpowers/plans/2026-12-09-issue-38-varianti.py .
"""

import ast
import sys
from collections import defaultdict
from pathlib import Path


def body(node):
    return ast.dump(node.args) + "".join(ast.dump(s) for s in node.body)


VARIANTS = {
    "A argomenti e corpo": body,
    "B con i decoratori": lambda n: body(n) + "".join(ast.dump(d) for d in n.decorator_list),
    "C con il nome": lambda n: n.name + body(n),
    "D con l'annotazione di ritorno": lambda n: body(n) + (ast.dump(n.returns) if n.returns else ""),
    "E nodo intero": ast.dump,
}


def functions(root):
    for folder in ("src", "tests", "scripts"):
        for path in sorted((root / folder).rglob("*.py")):
            for node in ast.parse(path.read_text(encoding="utf-8")).body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith("test_"):
                    yield path.relative_to(root).as_posix(), node


def main(root):
    found = list(functions(root))
    for name, key in VARIANTS.items():
        groups = defaultdict(list)
        for path, node in found:
            groups[key(node)].append((path, node.lineno, node.name))
        copied = [g for g in groups.values() if len({path for path, _, _ in g}) > 1]
        print(name, len(copied))
        for group in copied:
            print("   ", ", ".join(f"{path}:{line} {fn}" for path, line, fn in group))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
