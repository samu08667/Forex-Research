"""Impronta dell'addestramento: la chiave della cache degli addestramenti del walk-forward.

L'impronta è lo SHA-256 di tutto ciò che decide il walk-forward di una famiglia: feature ed esiti in
ingresso, confini, sorgenti dei moduli di `forex_prediction` che la famiglia importa (con i fine riga
normalizzati, ADR 0013, decisione 4) e versioni di Python, numpy, scipy e scikit-learn.
"""

import ast
import hashlib
import importlib
import importlib.util
import json
import os
import pickle
import sys
import tempfile
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path

import numpy as np

from forex_prediction.brier import QUARTER_STARTS_UTC
from forex_prediction.features import FeatureTable
from forex_prediction.outcomes import SignalOutcomes
from forex_prediction.paths import CACHE_DIR
from forex_prediction.walkforward import PINNED_LIBRARIES, installed_version

CACHE_FORMAT = 2
NO_CACHE_ENV = "FOREX_NO_CACHE"
REFRESH_ENV = "FOREX_CACHE_REFRESH"
FAMILY_MODULES = {
    "logistic": "forex_prediction.logistic",
    "boosting": "forex_prediction.boosting",
    "mlp": "forex_prediction.mlp",
    "predictive": "forex_prediction.predictive_test",
    "economic": "forex_prediction.economic_test",
}
_SOURCES: dict[str, bytes] = {}  # istantanea dei sorgenti del processo: nome del modulo -> sorgente normalizzato


def normalized_source(path: Path) -> bytes:
    """Byte del file con i fine riga CRLF ridotti a LF: stessa impronta su Windows e in CI."""
    return path.read_bytes().replace(b"\r\n", b"\n")


def _origin(module: str) -> Path:
    """File del sorgente di `module` (`__init__.py` per un pacchetto)."""
    return Path(importlib.util.find_spec(module).origin)


def module_source(module: str) -> bytes:
    """Sorgente normalizzato del modulo `module`, letto dal disco alla prima richiesta del processo.

    Le richieste successive restituiscono la copia in `_SOURCES`: un file modificato durante una corsa non
    cambia la chiave dell'addestramento, che gira con il codice importato all'avvio (ADR 0014, decisione 3).
    """
    if module not in _SOURCES:
        _SOURCES[module] = normalized_source(_origin(module))
    return _SOURCES[module]


def _is_module(name: str) -> bool:
    """Vero se `name` è un modulo: `from pacchetto import nome` può importare un sottomodulo."""
    parent, _, _ = name.rpartition(".")
    if importlib.util.find_spec(parent).submodule_search_locations is None:
        return False
    return importlib.util.find_spec(name) is not None


def _in_package(name: str, package: str) -> bool:
    """Vero se `name` è `package` o un suo sottomodulo."""
    return name == package or name.startswith(package + ".")


def _imported_modules(module: str, package: str) -> set[str]:
    """Moduli di `package` importati da `module`, anche dentro le funzioni."""
    found = set()
    for node in ast.walk(ast.parse(module_source(module))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and _in_package(node.module, package):
            found.add(node.module)
            found.update(
                f"{node.module}.{alias.name}" for alias in node.names if _is_module(f"{node.module}.{alias.name}")
            )
    return {name for name in found if _in_package(name, package)}


def import_closure(module: str, package: str = "forex_prediction") -> tuple[str, ...]:
    """Nomi ordinati di `module`, dei moduli di `package` che importa ricorsivamente e di `package`."""
    closure = set()
    pending = [module]
    while pending:
        name = pending.pop()
        if name not in closure:
            closure.add(name)
            pending.extend(_imported_modules(name, package))
    return tuple(sorted(closure | {package}))


def library_versions() -> dict[str, str]:
    """Versione di Python e versioni installate delle librerie di `PINNED_LIBRARIES`."""
    return {"python": sys.version, **{name: installed_version(name) for name in PINNED_LIBRARIES}}


def _update(digest, part: bytes) -> None:
    """Aggiunge `part` preceduto dalla sua lunghezza, così due sequenze diverse non si confondono."""
    digest.update(len(part).to_bytes(8, "little"))
    digest.update(part)


def fingerprint(
    family: str, features: FeatureTable, outcomes: SignalOutcomes, boundaries: list[int], parameters: str = ""
) -> str:
    """SHA-256 esadecimale dell'addestramento di `family`.

    Parti, in quest'ordine: formato, famiglia, confini; nome, `dtype`, forma e byte di ogni campo di
    `features` e poi di `outcomes`; nome e sorgente di ogni modulo della chiusura della famiglia più questo
    modulo; `parameters`, gli ingressi in più dell'addestramento (i modelli dei due test, ADR 0028, decisione 3);
    versioni di Python e delle librerie fissate. Solleva `ValueError` per una famiglia sconosciuta.
    """
    if family not in FAMILY_MODULES:
        raise ValueError(f"famiglia sconosciuta: {family!r} (attese {sorted(FAMILY_MODULES)})")
    digest = hashlib.sha256()
    _update(digest, str(CACHE_FORMAT).encode())
    _update(digest, family.encode())
    _update(digest, json.dumps([int(b) for b in boundaries]).encode())
    for table in (features, outcomes):
        for field in fields(table):
            array = np.ascontiguousarray(getattr(table, field.name))
            _update(digest, field.name.encode())
            _update(digest, array.dtype.str.encode())
            _update(digest, json.dumps(array.shape).encode())
            _update(digest, array.tobytes())
    modules = sorted({*import_closure(FAMILY_MODULES[family]), __name__})
    for module in modules:
        _update(digest, module.encode())
        _update(digest, module_source(module))
    _update(digest, parameters.encode())
    versions = library_versions()
    for name in ("python", *PINNED_LIBRARIES):
        _update(digest, name.encode())
        _update(digest, versions[name].encode())
    return digest.hexdigest()


def _read(path: Path, key: str) -> tuple[bool, object]:
    """(True, valore) se `path` contiene una voce valida per `key`, altrimenti (False, None)."""
    try:
        with path.open("rb") as handle:
            cache_format, stored_key, value = pickle.load(handle)
    # Qualunque errore (file assente o troncato, non pickle, classe sparita, tupla di forma diversa) deve far
    # riaddestrare, non fallire: la cache è solo un'ottimizzazione e un file illeggibile non è un errore (ADR 0014).
    except Exception:
        return False, None
    if cache_format != CACHE_FORMAT or stored_key != key:
        return False, None
    return True, value


def _write(root: Path, family: str, key: str, value: object) -> None:
    """Scrive la voce su un file temporaneo e lo rinomina; poi cancella gli altri file della famiglia.

    Un errore (disco pieno, permessi) si propaga: la cartella è del progetto.
    """
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{family}-{key}.pkl"
    with tempfile.NamedTemporaryFile(dir=root, suffix=".tmp", delete=False) as handle:
        try:
            pickle.dump((CACHE_FORMAT, key, value), handle, protocol=pickle.HIGHEST_PROTOCOL)
        except BaseException:
            handle.close()
            os.unlink(handle.name)
            raise
    os.replace(handle.name, path)
    for old in root.glob(f"{family}-*.pkl"):
        if old != path:
            old.unlink()


def cached[T](
    root: Path | None,
    family: str,
    train: Callable[[FeatureTable, SignalOutcomes, list[int]], T],
    features: FeatureTable,
    outcomes: SignalOutcomes,
    boundaries: list[int] = QUARTER_STARTS_UTC,
    refresh: bool = False,
    parameters: str = "",
) -> T:
    """Valore di `train(features, outcomes, boundaries)`, letto da `root` se l'impronta è la stessa.

    Con `root=None` addestra senza toccare il disco. Altrimenti legge `root/<famiglia>-<impronta>.pkl`; se
    manca o non è valido addestra, scrive il file (creando `root`), cancella gli altri file della famiglia e
    restituisce il valore addestrato. Ogni chiamata scrive su stderr se ha letto o addestrato.

    Con `refresh` addestra senza leggere, scrive la voce (sostituendo quella presente) e scrive su stderr
    `cache rinnovata: <famiglia> addestrato e salvato` (ADR 0024, decisione 1). Con `root=None` vince la cache
    spenta (ADR 0014, decisione 6): `refresh` non scrive niente.

    Ipotesi: `train` sta nel modulo `FAMILY_MODULES[family]` o nella sua chiusura. L'impronta copre i sorgenti
    della chiusura della famiglia, non quelli di `train`: una funzione definita altrove non entra nella chiave.
    Ogni altro ingresso di `train` va descritto per intero in `parameters`.
    """
    if root is None:
        print(f"cache spenta: {family} addestrato", file=sys.stderr)
        return train(features, outcomes, boundaries)
    key = fingerprint(family, features, outcomes, boundaries, parameters)
    if not refresh:
        valid, value = _read(root / f"{family}-{key}.pkl", key)
        if valid:
            print(f"cache: {family} letto", file=sys.stderr)
            return value
    value = train(features, outcomes, boundaries)
    _write(root, family, key, value)
    label = "cache rinnovata" if refresh else "cache"
    print(f"{label}: {family} addestrato e salvato", file=sys.stderr)
    return value


def default_cache_root() -> Path | None:
    """Cartella della cache per `Pipeline`: `None` (cache spenta) se `FOREX_NO_CACHE` vale altro che `""` o `"0"`.

    La variabile si legge a ogni chiamata, non all'importazione. `FOREX_NO_CACHE` vince su `FOREX_CACHE_REFRESH`:
    con la cache spenta il rinnovo non scrive niente.
    """
    if os.environ.get(NO_CACHE_ENV, "") not in ("", "0"):
        return None
    return CACHE_DIR


def cache_refresh() -> bool:
    """Vero se `FOREX_CACHE_REFRESH` vale altro che `""` o `"0"`: la `Pipeline` addestra senza leggere e scrive.

    La variabile si legge a ogni chiamata, non all'importazione.
    """
    return os.environ.get(REFRESH_ENV, "") not in ("", "0")


def _snapshot_sources() -> None:
    """Importa i moduli delle famiglie e della loro chiusura e ne legge subito il sorgente, con questo modulo.

    All'importazione di `training_cache` l'istantanea coincide così con il codice caricato dal processo.
    """
    for family_module in FAMILY_MODULES.values():
        for module in import_closure(family_module):
            importlib.import_module(module)
            module_source(module)
    module_source(__name__)


_snapshot_sources()
