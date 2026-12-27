"""Confronto per segnale fra la simulazione a un lotto e il conto da 1.000 € (ADR 0008)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from forex_prediction.account import Decision


@dataclass(frozen=True)
class SimulationComparison:
    """Confronto per segnale UTC fra la simulazione a un lotto e il conto: ingressi comuni e in una sola simulazione.

    Un segnale è un ingresso di una simulazione se la sua decisione è `ENTERED`, anche con risultato sconosciuto.
    """

    signal_ms: np.ndarray  # int64, un istante UTC per segnale
    one_lot: np.ndarray  # int8, `Decision` del lotto fisso
    account: np.ndarray  # int8, `Decision` del conto

    @property
    def _one_lot_entered(self) -> np.ndarray:
        return np.asarray(self.one_lot) == Decision.ENTERED

    @property
    def _account_entered(self) -> np.ndarray:
        return np.asarray(self.account) == Decision.ENTERED

    @property
    def both(self) -> int:
        """Segnali in cui entrano entrambe le simulazioni."""
        return int((self._one_lot_entered & self._account_entered).sum())

    @property
    def one_lot_only(self) -> int:
        """Segnali in cui entra solo il lotto fisso."""
        return int((self._one_lot_entered & ~self._account_entered).sum())

    @property
    def account_only(self) -> int:
        """Segnali in cui entra solo il conto."""
        return int((~self._one_lot_entered & self._account_entered).sum())

    def differences(self) -> list[tuple[int, str, Decision]]:
        """Segnali con un solo ingresso, in ordine: istante UTC, simulazione che non è entrata e motivo."""
        rows: list[tuple[int, str, Decision]] = []
        one_lot_entered, account_entered = self._one_lot_entered, self._account_entered
        for k in np.flatnonzero(one_lot_entered != account_entered):
            name, decision = ("account", self.account[k]) if one_lot_entered[k] else ("one_lot", self.one_lot[k])
            rows.append((int(self.signal_ms[k]), name, Decision(int(decision))))
        return rows

    def reasons(self) -> dict[str, dict[Decision, int]]:
        """Frequenza dei motivi per simulazione che non è entrata, sui segnali con un solo ingresso."""
        counts: dict[str, dict[Decision, int]] = {"account": {}, "one_lot": {}}
        for _, name, decision in self.differences():
            counts[name][decision] = counts[name].get(decision, 0) + 1
        return counts


def compare_simulations(signal_ms: np.ndarray, one_lot: np.ndarray, account: np.ndarray) -> SimulationComparison:
    """Confronto dei due vettori di decisioni sui segnali di un periodo; lunghezze diverse sono un errore."""
    if not len(signal_ms) == len(one_lot) == len(account):
        raise ValueError(
            f"lunghezze diverse: {len(signal_ms)} segnali, {len(one_lot)} lotto fisso, {len(account)} conto"
        )
    return SimulationComparison(np.asarray(signal_ms, dtype=np.int64), np.asarray(one_lot), np.asarray(account))
