"""Guardia: un record di `src/` con almeno `MIN_FIELDS` campi si costruisce in un solo modulo (ADR 0022, decisione 1).

Un record è una classe `NamedTuple` o `@dataclass` di primo livello; i suoi campi sono le annotazioni del corpo. Una
costruzione è una chiamata al nome della classe (`ReplaySources(...)` o `replay.ReplaySources(...)`) in qualunque
punto del modulo. Due moduli che riempiono gli stessi campi sono una copia quasi uguale che la guardia delle funzioni
copiate non vede: chi ha bisogno del record chiama la funzione che lo costruisce. Le eccezioni stanno in `ALLOWED`,
con il motivo. Le sorgenti dei test sulle funzioni sono sintetiche.
"""

import ast
from collections.abc import Iterable

from python_sources import repository_sources

MIN_FIELDS = 8
ALLOWED = {
    "SignalDecision": "il riferimento completo ricostruisce la decisione per confrontarla con decide_at (ADR 0012)",
}


def is_record(node: ast.ClassDef) -> bool:
    """Vero per le classi che ereditano da `NamedTuple` o hanno un decoratore `dataclass`."""
    named_tuple = any(ast.unparse(base).split(".")[-1] == "NamedTuple" for base in node.bases)
    dataclass = any(
        ast.unparse(decorator).split("(")[0].split(".")[-1] == "dataclass" for decorator in node.decorator_list
    )
    return named_tuple or dataclass


def records(sources: Iterable[tuple[str, str]], min_fields: int) -> set[str]:
    """I nomi dei record con almeno `min_fields` campi."""
    return {
        node.name
        for _, text in sources
        for node in ast.parse(text).body
        if isinstance(node, ast.ClassDef)
        and is_record(node)
        and sum(isinstance(item, ast.AnnAssign) for item in node.body) >= min_fields
    }


def called_name(call: ast.Call) -> str | None:
    """Il nome chiamato: `f` per `f(...)` e `m.f(...)`, nessuno per le altre espressioni."""
    if isinstance(call.func, ast.Name):
        return call.func.id
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    return None


def constructing_modules(sources: list[tuple[str, str]], min_fields: int) -> dict[str, list[str]]:
    """Per ogni record con almeno `min_fields` campi, i moduli che lo costruiscono, in ordine di percorso."""
    names = records(sources, min_fields)
    found: dict[str, set[str]] = {name: set() for name in names}
    for path, text in sources:
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Call) and (name := called_name(node)) in found:
                found[name].add(path)
    return {name: sorted(paths) for name, paths in found.items()}


def shared_records(sources: list[tuple[str, str]], min_fields: int, allowed: dict[str, str]) -> list[str]:
    """Una riga «Record: modulo, modulo» per ogni record fuori da `allowed` costruito in più moduli."""
    return sorted(
        f"{name}: {', '.join(paths)}"
        for name, paths in constructing_modules(sources, min_fields).items()
        if len(paths) > 1 and name not in allowed
    )


def src_sources() -> list[tuple[str, str]]:
    return [(path, text) for path, text in repository_sources() if path.startswith("src/")]


RECORD = "from typing import NamedTuple\n\nclass R(NamedTuple):\n" + "".join(f"    f{i}: int\n" for i in range(10))


def test_record_built_in_two_modules_is_found():
    # Sorgenti sintetiche: lo schema di ReplaySources al commit fd591d8 (Pipeline.replay_sources e period_sources).
    a = RECORD + "\ndef build():\n    return R(*range(10))\n"
    b = "from a import R\n\ndef period():\n    return R(*range(10))\n"
    assert shared_records([("src/a.py", a), ("src/b.py", b)], 10, {}) == ["R: src/a.py, src/b.py"]


def test_two_constructions_in_one_module_pass():
    a = RECORD + "\ndef one():\n    return R(*range(10))\n\ndef two():\n    return R(*range(10))\n"
    assert shared_records([("src/a.py", a)], 10, {}) == []


def test_records_below_the_threshold_are_ignored():
    # Sorgenti sintetiche: R ha 10 campi; con soglia 11 non è un record da controllare.
    b = "import a\n\ndef period():\n    return a.R(*range(10))\n"
    assert shared_records([("src/a.py", RECORD + "\nx = R(*range(10))\n"), ("src/b.py", b)], 11, {}) == []


def test_dataclass_and_attribute_calls_count():
    # Sorgenti sintetiche: una dataclass congelata, costruita da un altro modulo come attributo del modulo.
    fields = "".join(f"    f{i}: int\n" for i in range(10))
    a = f"from dataclasses import dataclass\n\n@dataclass(frozen=True)\nclass D:\n{fields}\nd = D(*range(10))\n"
    b = "import a\n\ndef period():\n    return a.D(*range(10))\n"
    assert shared_records([("src/a.py", a), ("src/b.py", b)], 10, {}) == ["D: src/a.py, src/b.py"]


def test_allowed_record_passes():
    b = "from a import R\n\ndef period():\n    return R(*range(10))\n"
    sources = [("src/a.py", RECORD + "\nx = R(*range(10))\n"), ("src/b.py", b)]
    assert shared_records(sources, 10, {"R": "motivo"}) == []


def test_no_record_is_built_in_two_modules():
    found = shared_records(src_sources(), MIN_FIELDS, ALLOWED)
    assert not found, (
        f"record con almeno {MIN_FIELDS} campi costruito in più moduli: lo costruisce una funzione sola, "
        "che gli altri moduli chiamano (CODING_STANDARDS.md, copie quasi uguali):\n" + "\n".join(found)
    )


def test_every_allowed_record_is_still_built_in_two_modules():
    # Un'eccezione che non serve più si toglie, invece di restare a coprire una copia futura.
    modules = constructing_modules(src_sources(), MIN_FIELDS)
    assert [name for name in ALLOWED if len(modules.get(name, [])) < 2] == []
