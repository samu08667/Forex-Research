"""Confronto AST fra un file Python di un commit e il codice attuale che lo sostituisce (ADR 0011).

Serve ai ticket che spostano codice senza cambiarne la logica (per esempio #27). Confronta per nome:
- def, class e assegnazioni di primo livello;
- funzioni annidate in una funzione di primo livello (le closure), anche se la funzione esterna
  ha cambiato nome o modulo.

Uso: uv run python scripts/same_code.py COMMIT PERCORSO_VECCHIO PERCORSO_NUOVO... [--rename VECCHIO=NUOVO]...
Ogni PERCORSO_NUOVO è un file o una cartella (si leggono tutti i *.py, sottocartelle comprese): le parti del
codice vecchio che sono rimaste nello stesso file si elencano fra i percorsi nuovi insieme agli altri.
--rename (ripetibile) rinomina VECCHIO in NUOVO nel codice vecchio prima del confronto: la definizione, le chiamate,
gli attributi e i nomi dentro i corpi delle funzioni che la usano (ADR 0017, decisione 2).
Esempio (#27):
    uv run python scripts/same_code.py bedf7a9 src/forex_prediction/reconcile.py src/forex_prediction/reconcile
Esempio (#12, un file diviso in due e tre funzioni rinominate):
    uv run python scripts/same_code.py a7b54fb tests/test_version_choice.py tests/validation_runs.py `
        tests/test_version_choice.py --rename _logistic=logistic_runs --rename _boosting=boosting_runs `
        --rename _mlp=mlp_runs
Codice di uscita: 0 se non ci sono differenze, 1 altrimenti (le differenze attese vanno lette e motivate).
"""

import argparse
import ast
import subprocess
import sys
from collections import defaultdict
from pathlib import Path


def top_level(tree: ast.Module) -> dict[str, list[str]]:
    """Nome -> ast.dump di def, class e assegnazioni di primo livello."""
    found = defaultdict(list)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found[node.name].append(ast.dump(node))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)]
            found[",".join(names)].append(ast.dump(node))
    return found


def closures(tree: ast.Module) -> dict[str, list[str]]:
    """Nome -> ast.dump delle funzioni definite direttamente nel corpo di una funzione di primo livello."""
    found = defaultdict(list)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for inner in node.body:
                if isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    found[inner.name].append(ast.dump(inner))
    return found


def compare(kind: str, old: dict[str, list[str]], new: dict[str, list[str]]) -> list[str]:
    """Righe «tipo nome: esito» per i nomi del vecchio codice mancanti o diversi nel nuovo, e per quelli nuovi."""
    lines = []
    for name in sorted(old):
        if name not in new:
            lines.append(f"{kind} {name}: mancante")
        elif sorted(old[name]) != sorted(new[name]):
            lines.append(f"{kind} {name}: diverso")
    lines += [f"{kind} {name}: solo nel nuovo" for name in sorted(set(new) - set(old))]
    return lines


def merge(target: dict[str, list[str]], part: dict[str, list[str]]) -> None:
    for name, dumps in part.items():
        target[name].extend(dumps)


def parse_rename(text: str) -> tuple[str, str]:
    """Legge `vecchio=nuovo`; ArgumentTypeError (argparse lo stampa ed esce con 2) se la forma è sbagliata.

    Sbagliata vuol dire senza `=`, con un lato vuoto o con più di un `=`.
    """
    old, separator, new = text.partition("=")
    if not separator or not old or not new or "=" in new:
        raise argparse.ArgumentTypeError(f"rinomina «{text}»: la forma è vecchio=nuovo")
    return old, new


class _Renamer(ast.NodeTransformer):
    """Sostituisce i nomi di un AST secondo una tabella vecchio -> nuovo."""

    def __init__(self, renames: dict[str, str]) -> None:
        self.renames = renames

    def visit_Name(self, node: ast.Name) -> ast.Name:
        node.id = self.renames.get(node.id, node.id)
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.Attribute:
        self.generic_visit(node)
        node.attr = self.renames.get(node.attr, node.attr)
        return node

    def _rename_definition(self, node):
        self.generic_visit(node)
        node.name = self.renames.get(node.name, node.name)
        return node

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _rename_definition

    def visit_arg(self, node: ast.arg) -> ast.arg:
        self.generic_visit(node)
        node.arg = self.renames.get(node.arg, node.arg)
        return node

    def visit_keyword(self, node: ast.keyword) -> ast.keyword:
        self.generic_visit(node)
        # `node.arg` è None per `**kw`: `get(None, None)` lo lascia com'è
        node.arg = self.renames.get(node.arg, node.arg)
        return node


def _names(tree: ast.AST) -> set[str | None]:
    """Tutti i nomi che `_Renamer` può cambiare: variabili, attributi, def, class, parametri e parole chiave."""
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            found.add(node.id)
        elif isinstance(node, ast.Attribute):
            found.add(node.attr)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found.add(node.name)
        elif isinstance(node, ast.arg):
            found.add(node.arg)
        elif isinstance(node, ast.keyword):
            found.add(node.arg)  # None per `**kw`: nessuna rinomina lo cerca
    return found


def collect_files(paths: list[Path]) -> list[Path]:
    """I file da leggere: un file com'è, una cartella con tutti i suoi *.py, sottocartelle comprese."""
    files = []
    for path in paths:
        files += sorted(path.rglob("*.py")) if path.is_dir() else [path]
    return files


def differences(old_source: str, new_files: list[Path], renames: list[tuple[str, str]]) -> list[str]:
    """Righe di differenza fra il vecchio sorgente (con le rinomine applicate) e i file nuovi; vuoto se non ce ne sono.

    `renames` è la lista di coppie (vecchio, nuovo) nell'ordine della riga di comando: un dizionario fonderebbe in
    silenzio due `--rename` con lo stesso vecchio nome. Le righe sulle rinomine non applicabili vengono prima delle
    altre, e quelle rinomine non si applicano: nome vecchio già rinominato, nome nuovo già scelto da un'altra
    rinomina, nome vecchio assente dal vecchio codice, nome nuovo già presente.
    """
    old = ast.parse(old_source)
    old_names = _names(old)
    lines = []
    applicable: dict[str, str] = {}
    for before, after in renames:
        taken_by = next((b for b, a in applicable.items() if a == after), None)
        if before in applicable:
            lines.append(f"rinomina {before}={after}: {before} è già rinominato in {applicable[before]}")
        elif taken_by is not None:
            lines.append(f"rinomina {before}={after}: {after} è già il nuovo nome di {taken_by}")
        elif before not in old_names:
            lines.append(f"rinomina {before}={after}: {before} non compare nel vecchio codice")
        elif after in old_names:
            lines.append(f"rinomina {before}={after}: {after} esiste già nel vecchio codice")
        else:
            applicable[before] = after
    old = _Renamer(applicable).visit(old)
    new_top: dict[str, list[str]] = defaultdict(list)
    new_closures: dict[str, list[str]] = defaultdict(list)
    for file in new_files:
        tree = ast.parse(file.read_text(encoding="utf-8"))
        merge(new_top, top_level(tree))
        merge(new_closures, closures(tree))
    # `__all__` compare in più moduli di un pacchetto senza essere un nome duplicato
    duplicates = [n for n, d in new_top.items() if len(d) > 1 and n != "__all__"]
    lines += [f"duplicato {n}" for n in sorted(duplicates)]
    lines += compare("primo livello", top_level(old), new_top)
    lines += compare("closure", closures(old), new_closures)
    return lines


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Confronto AST del codice spostato (ADR 0011, ADR 0017).")
    parser.add_argument("commit")
    parser.add_argument("old_path", help="percorso del file vecchio, al commit")
    parser.add_argument("new_paths", nargs="+", type=Path, help="file o cartelle che lo sostituiscono")
    parser.add_argument(
        "--rename", action="append", default=[], type=parse_rename, metavar="VECCHIO=NUOVO", help="ripetibile"
    )
    args = parser.parse_args(argv)
    source = subprocess.run(
        ["git", "show", f"{args.commit}:{args.old_path}"], capture_output=True, text=True, encoding="utf-8", check=True
    )
    lines = differences(source.stdout, collect_files(args.new_paths), args.rename)
    print("\n".join(lines) if lines else "nessuna differenza")
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main())
