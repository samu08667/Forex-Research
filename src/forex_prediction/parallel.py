"""Addestramenti indipendenti in più processi (ADR 0028, decisione 2).

Le funzioni di addestramento ricevono una `Mapper`: `map` li esegue uno dopo l'altro, quella di `training_map` li
distribuisce su più processi. L'ordine dei risultati è lo stesso, e ogni addestramento ha il proprio seme e non
condivide stato con gli altri: il numero di processi cambia solo la durata.
"""

import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager

WORKERS_ENV = "FOREX_WORKERS"
SPARE_PROCESSORS = 2  # lasciati liberi, così il computer resta usabile durante l'addestramento
Mapper = Callable[[Callable, Iterable], Iterable]


def training_workers() -> int:
    """Processi per gli addestramenti: `FOREX_WORKERS`, altrimenti i processori logici meno `SPARE_PROCESSORS`.

    `ValueError` se la variabile non è un intero positivo.
    """
    value = os.environ.get(WORKERS_ENV, "")
    if not value:
        return max(1, (os.cpu_count() or 1) - SPARE_PROCESSORS)
    if not value.isdecimal() or int(value) < 1:
        raise ValueError(f"{WORKERS_ENV} deve essere un intero positivo: {value!r}")
    return int(value)


@contextmanager
def training_map(workers: int) -> Iterator[Mapper]:
    """`map` con un solo processo, altrimenti la `map` di un gruppo di `workers` processi, chiuso all'uscita."""
    if workers == 1:
        yield map
        return
    with ProcessPoolExecutor(workers) as pool:
        yield pool.map
